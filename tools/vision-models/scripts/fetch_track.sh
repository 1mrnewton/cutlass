#!/usr/bin/env bash
# Downloads NanoTrack V3 (HonglinChu/SiamTrackers, Apache-2.0), the learned
# box tracker, as its authors publish it: a backbone and a head, both ONNX,
# pinned by commit and checked by hash. The vision crate runs them on
# cutlass-ml as they are. Writes the reference its tests check against:
# onnxruntime's backbone and head outputs on a template and a search crop
# cut from a stock clip.
#
# Everything lands in local-files/models/track beside the repository, and
# the two files are also copied into the desktop app's Models/track folder,
# where a release build looks for them. Set CUTLASS_MODELS to put them in
# another Models folder, or to an empty string to skip the copy.
#
# Needs curl, ffmpeg and uv (onnxruntime runs in a throwaway environment).
set -euo pipefail

here="$(cd "$(dirname "$0")/.." && pwd)"
repo="$(cd "$here/../.." && pwd)"
files="$repo/../local-files"
dir="$repo"
while [ "$dir" != "/" ]; do
    if [ -d "$dir/local-files" ]; then files="$dir/local-files"; break; fi
    dir="$(dirname "$dir")"
done
out="$files/models/track"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$out"

sha256() {
    if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1
    else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

base="https://raw.githubusercontent.com/HonglinChu/SiamTrackers/248663fde6bf7c40190cf10ee396d5662919ecd3/NanoTrack/models/nanotrackv3"
fetch() {
    curl -fsSL --retry 3 -o "$work/$1" "$base/$1"
    local got
    got="$(sha256 "$work/$1")"
    if [ "$got" != "$2" ]; then
        echo "$1: hash $got, expected $2" >&2
        exit 1
    fi
    cp "$work/$1" "$out/$1"
}
fetch nanotrack_backbone.onnx 50be1320abf9384fd3479ea829f95e244cf3f3838190c5ab60c750fb8c1ce828
fetch nanotrack_head.onnx 75357903be3f4817c965af16cb5a11fd32b1467f597a408405a98635ac63f61d

# A man walking away down a pier: the template from one frame, the search
# window from a second later.
clip="$files/16929689_1920_1080_30fps.mp4"
if [ -f "$clip" ]; then
    ffmpeg -v error -ss 1 -i "$clip" -frames:v 1 -vf "scale=960:-2" -y "$work/a.png"
    ffmpeg -v error -ss 2 -i "$clip" -frames:v 1 -vf "scale=960:-2" -y "$work/b.png"
    (cd "$work" && uv run --no-project --python 3.13 --with opencv-python-headless==4.10.0.84 \
        --with onnxruntime==1.20.1 --with onnx==1.19.1 --with numpy==2.1.3 --with safetensors==0.4.5 \
        python -I "$here/scripts/track_reference.py" "$out" "$out/reference_track.safetensors" \
        "$work/a.png" "$work/b.png")
else
    echo "skipped the reference: $clip is missing" >&2
fi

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
    mkdir -p "$models/track"
    for file in nanotrack_backbone.onnx nanotrack_head.onnx; do
        cp "$out/$file" "$models/track/$file.part"
        mv "$models/track/$file.part" "$models/track/$file"
    done
    echo "installed the tracker in $models/track"
fi
