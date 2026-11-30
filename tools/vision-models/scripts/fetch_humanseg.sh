#!/usr/bin/env bash
# Downloads PP-HumanSeg v2 Lite (Apache-2.0) from PaddleSeg's own bucket,
# checks both archives' hashes, lays the training checkpoint's weights out
# as safetensors, and runs PaddleSeg's exported inference program under
# Paddle to write the reference the humanseg test checks cutlass-ml
# against. Everything lands in local-files/models/humanseg beside the
# repository, and the weights are also copied into the desktop app's
# Models/humanseg folder, where a release build looks for them. Set
# CUTLASS_MODELS to put them in another Models folder (a home the user
# chose), or to an empty string to skip the copy.
#
# PaddleSeg publishes the model only for Paddle: the checkpoint is a
# pickle of numpy arrays. humanseg_weights.py reads it with nothing but
# Python's standard library and writes each array's bytes unchanged under
# PyTorch-style names, the file the vision crate (and the app's packages,
# scripts/bundled_models.py) loads. The reference comes from the
# inference program, which is Paddle running the model, not a conversion
# of it.
#
# Needs curl, unzip, python3, and uv (Paddle runs in a throwaway
# environment, for the reference only).
set -euo pipefail

here="$(cd "$(dirname "$0")/.." && pwd)"
repo="$(cd "$here/../.." && pwd)"
# local-files sits beside the checkout; a worktree under .claude/worktrees
# finds the same one further up.
files="$repo/../local-files"
dir="$repo"
while [ "$dir" != "/" ]; do
    if [ -d "$dir/local-files" ]; then files="$dir/local-files"; break; fi
    dir="$(dirname "$dir")"
done
out="$files/models/humanseg"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

bucket="https://paddleseg.bj.bcebos.com/dygraph/pp_humanseg_v2"
checkpoint="human_pp_humansegv2_lite_192x192_pretrained"
program="human_pp_humansegv2_lite_192x192_inference_model_with_softmax"

sha256() {
    if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1
    else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

fetch() {
    curl -fsSL --retry 3 -o "$work/$1.zip" "$bucket/$1.zip"
    got="$(sha256 "$work/$1.zip")"
    if [ "$got" != "$2" ]; then
        echo "$1.zip: hash $got, expected $2" >&2
        exit 1
    fi
    rm -rf "${out:?}/paddle/$1"
    unzip -q -o "$work/$1.zip" "$1/*" -d "$out/paddle"
}

mkdir -p "$out/paddle"
fetch "$checkpoint" 72419ab6ef1bab006d6ada80e365696c0fe690e254a316330ed73f2aca81535b
fetch "$program" 9d86bc9c86c282cc2e92eaa089b96e18d30776c6ca745be18e6251a4e2a00110

# The weights need nothing but Python; the reference runs Paddle itself.
(cd "$here" && python3 -I scripts/humanseg_weights.py \
    "$out/paddle/$checkpoint/model.pdparams" "$out/pphumanseg-lite.safetensors")
paddle=(uv run --no-project --python 3.12 --with paddlepaddle==3.2.0 --with numpy
    --with safetensors --with setuptools python -I)
(cd "$here" && "${paddle[@]}" scripts/humanseg_reference.py \
    "$out/paddle/$program" "$out/reference_frame.safetensors")

# The app's own Models folder, as cutlass-storage's desktop_home names it.
app_models() {
    if [ -n "${CUTLASS_MODELS+set}" ]; then printf '%s' "$CUTLASS_MODELS"; return; fi
    case "$(uname -s)" in
        Darwin) printf '%s' "$HOME/Library/Application Support/Cutlass/Models" ;;
        MINGW*|MSYS*|CYGWIN*) printf '%s' "${APPDATA:-$HOME/AppData/Roaming}/Cutlass/Models" ;;
        *) printf '%s' "${XDG_DATA_HOME:-$HOME/.local/share}/cutlass/Models" ;;
    esac
}

models="$(app_models)"
if [ -n "$models" ]; then
    mkdir -p "$models/humanseg"
    cp "$out/pphumanseg-lite.safetensors" "$models/humanseg/pphumanseg-lite.safetensors.part"
    mv "$models/humanseg/pphumanseg-lite.safetensors.part" "$models/humanseg/pphumanseg-lite.safetensors"
    echo "installed $models/humanseg/pphumanseg-lite.safetensors"
fi
