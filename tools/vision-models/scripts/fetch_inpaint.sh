#!/usr/bin/env bash
# Downloads MI-GAN 512 Places2 (Picsart AI Research; code and weights MIT),
# checks its hash, keeps it as published (the vision crate reads the file
# as it is), and writes the PyTorch reference its inpaint test checks
# against. Everything lands in local-files/models/inpaint beside the
# repository, and the weights are also copied into the desktop app's
# Models/inpaint folder, where a release build looks for them. Set
# CUTLASS_MODELS to put them in another Models folder (a home the user
# chose), or to an empty string to skip the copy.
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
out="$files/models/inpaint"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$out"

# The weights are only on the authors' Google Drive, linked from their
# README (github.com/Picsart-AI-Research/MI-GAN); the hash pins the file.
url="https://drive.usercontent.google.com/download?id=1D_YCuCgo20S2256sqpedsmENNm2WMtVY&export=download&confirm=t"
want="1d6087eee0aac8923ad2606be5d8caeb4824d3e4de331995e420c74e124a466a"

sha256() {
    if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1
    else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

pt="$work/migan_512_places2.pt"
curl -fsSL --retry 3 -o "$pt" "$url"
got="$(sha256 "$pt")"
if [ "$got" != "$want" ]; then
    echo "migan_512_places2.pt: hash $got, expected $want" >&2
    exit 1
fi

cp "$pt" "$out/migan_512_places2.pt"
(cd "$here" && uv run --no-project --with torch --with numpy --with safetensors \
    python -I scripts/inpaint_reference.py "$pt" "$out/reference.safetensors")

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
    mkdir -p "$models/inpaint"
    cp "$out/migan_512_places2.pt" "$models/inpaint/migan_512_places2.pt.part"
    mv "$models/inpaint/migan_512_places2.pt.part" "$models/inpaint/migan_512_places2.pt"
    echo "installed $models/inpaint/migan_512_places2.pt"
fi
