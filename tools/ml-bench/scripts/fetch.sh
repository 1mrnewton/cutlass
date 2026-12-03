#!/usr/bin/env bash
# Downloads MobileSAM's ONNX files into models/, checks each against its
# hash, and cuts the decoder down to its low-res masks. The bench itself no
# longer runs MobileSAM; `tools/vision-models` reads these files.
#
# Needs curl, and Python 3 with the onnx package for the cut:
#     python3 -m pip install onnx
# or, with uv, nothing to install: the script uses `uv run --with onnx`.
set -euo pipefail

here="$(cd "$(dirname "$0")/.." && pwd)"
models="$here/models"
mkdir -p "$models"

# Pinned revisions, so the bytes never change under the hashes.
acly="https://huggingface.co/Acly/MobileSAM/resolve/0d3b403339b4674a82493d5e97964dd78089ddc8"

sha256() {
    if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1
    else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

fetch() {
    local url="$1" file="$models/$2" want="$3"
    if [ -f "$file" ] && [ "$(sha256 "$file")" = "$want" ]; then
        echo "have $2"
        return
    fi
    echo "fetching $2"
    curl -fsSL --retry 3 -o "$file.part" "$url"
    local got
    got="$(sha256 "$file.part")"
    if [ "$got" != "$want" ]; then
        rm -f "$file.part"
        echo "$2: hash $got, expected $want" >&2
        exit 1
    fi
    mv "$file.part" "$file"
}

fetch "$acly/mobile_sam_image_encoder.onnx" mobile_sam_image_encoder.onnx \
    580f5fb648ea1062c0aabc26217aed56921985f03f0cbbd852bba81d760cc749
fetch "$acly/sam_mask_decoder_multi.onnx" sam_mask_decoder_multi.onnx \
    8976b90a87ba50a6a72217a5ff994f7d25ce16f2229fcc1ed259e1294c622ffe

trim=(python3 -I)
if command -v uv >/dev/null; then trim=(uv run --quiet --no-project --with onnx python -I); fi
"${trim[@]}" "$here/scripts/trim_decoder.py" \
    "$models/sam_mask_decoder_multi.onnx" "$models/sam_mask_decoder_lowres.onnx"
echo "models ready in $models"
