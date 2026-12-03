#!/usr/bin/env bash
# Downloads SAM 2.1 hiera tiny (Apache-2.0) as transformers publishes it,
# checks its hash, installs it as sam2.1_hiera_tiny.safetensors (the vision
# crate reads the file as it is), and writes the reference its follow test
# checks against. Everything lands in local-files/models/follow beside the
# repository, and the weights are also copied into the desktop app's
# Models/follow folder, where a release build looks for them. Set CUTLASS_MODELS to put it in another Models folder
# (a home the user chose), or to an empty string to skip the copy.
#
# The reference streams frames through transformers' Sam2VideoModel, the
# code the published weights are named for, under PyTorch.
#
# Needs curl and uv (PyTorch runs in a throwaway environment).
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
out="$files/models/follow"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$out/hf"

# The revision pins every file; the hash pins the weights.
base="https://huggingface.co/facebook/sam2.1-hiera-tiny/resolve/de431c4043854a71d8101e17995dfe596bf101a5"
want="48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7"

sha256() {
    if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1
    else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

files_wanted="model.safetensors config.json preprocessor_config.json processor_config.json video_preprocessor_config.json"
for file in $files_wanted; do
    curl -fsSL --retry 3 -o "$work/$file" "$base/$file"
done
got="$(sha256 "$work/model.safetensors")"
if [ "$got" != "$want" ]; then
    echo "model.safetensors: hash $got, expected $want" >&2
    exit 1
fi
for file in $files_wanted; do
    mv "$work/$file" "$out/hf/"
done

cp "$out/hf/model.safetensors" "$out/sam2.1_hiera_tiny.safetensors.part"
mv "$out/sam2.1_hiera_tiny.safetensors.part" "$out/sam2.1_hiera_tiny.safetensors"
(cd "$here" && uv run --no-project --with torch --with torchvision --with pillow --with transformers \
    --with numpy --with safetensors \
    python -I scripts/follow_reference.py "$out/hf" "$out/reference_frames.safetensors")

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
    mkdir -p "$models/follow"
    cp "$out/sam2.1_hiera_tiny.safetensors" "$models/follow/sam2.1_hiera_tiny.safetensors.part"
    mv "$models/follow/sam2.1_hiera_tiny.safetensors.part" "$models/follow/sam2.1_hiera_tiny.safetensors"
    echo "installed $models/follow/sam2.1_hiera_tiny.safetensors"
fi
