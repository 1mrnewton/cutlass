#!/usr/bin/env bash
# Downloads MobileSAM's weights (mobile_sam.pt, the image encoder and mask
# decoder in one checkpoint) from its authors' repository at a pinned
# commit, checks their hash and keeps them as published: the vision crate
# reads the checkpoint directly. They land in local-files/models/vision
# beside the repository, where the selection tests look for them beside
# the references tools/ml-bench/scripts/reference.py writes, and are also
# copied into the desktop app's Models/mobile-sam folder, where a release
# build looks for them. Set CUTLASS_MODELS to put them in another Models
# folder (a home the user chose), or to an empty string to skip the copy.
#
# Needs curl.
set -euo pipefail

here="$(cd "$(dirname "$0")/.." && pwd)"
repo="$(cd "$here/../.." && pwd)"
out="$repo/../local-files/models/vision"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$out"

commit="f706ad9c4eb7f219c00d9050e46328518ffb65d2"
url="https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/$commit/weights/mobile_sam.pt"
want="6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"

sha256() {
    if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1
    else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

pt="$work/mobile_sam.pt"
curl -fsSL --retry 3 -o "$pt" "$url"
got="$(sha256 "$pt")"
if [ "$got" != "$want" ]; then
    echo "mobile_sam.pt: hash $got, expected $want" >&2
    exit 1
fi

cp "$pt" "$out/mobile_sam.pt"
echo "wrote $out/mobile_sam.pt"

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
    mkdir -p "$models/mobile-sam"
    cp "$out/mobile_sam.pt" "$models/mobile-sam/mobile_sam.pt.part"
    mv "$models/mobile-sam/mobile_sam.pt.part" "$models/mobile-sam/mobile_sam.pt"
    echo "installed $models/mobile-sam/mobile_sam.pt"
fi
