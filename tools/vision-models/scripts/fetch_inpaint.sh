#!/usr/bin/env bash
# Downloads big-lama (Samsung AI Center; code and weights Apache-2.0) as
# its authors' zip, checks its hash, and keeps it with the checkpoint
# unpacked in local-files/models/lama-src beside the repository. Then the
# vision crate's by-hand tests take the generator out of it (read with our
# own zip and checkpoint readers; nothing in the files runs):
# big_lama.safetensors into local-files/models/inpaint, and
# generator.safetensors beside the zip, which the PyTorch reference loads
# to write what the LaMa test checks against. The fill model is also
# copied into the desktop app's Models/inpaint folder, where a release
# build looks for it. Set CUTLASS_MODELS to put it in another Models
# folder (a home the user chose), or to an empty string to skip the copy.
#
# Needs curl, unzip, cargo and uv (PyTorch runs in a throwaway
# environment).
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
src="$files/models/lama-src"
out="$files/models/inpaint"
mkdir -p "$src" "$out"

# The Hugging Face copy of the zip the authors link from their README
# (github.com/advimman/lama), at a pinned commit; the hash pins the file.
url="https://huggingface.co/smartywu/big-lama/resolve/05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a9/big-lama.zip"
want="f1b358ca24093b93a106183b98a3dea6e8ed09f3b43ea7251eb2c81e7b4575f6"

sha256() {
    if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1
    else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

zip="$src/big-lama.zip"
if [ ! -f "$zip" ] || [ "$(sha256 "$zip")" != "$want" ]; then
    curl -fsSL --retry 3 -o "$zip.part" "$url"
    mv "$zip.part" "$zip"
fi
got="$(sha256 "$zip")"
if [ "$got" != "$want" ]; then
    echo "big-lama.zip: hash $got, expected $want" >&2
    exit 1
fi
unzip -oq "$zip" 'big-lama/*' -d "$src"

(cd "$repo" && cargo test --release -p cutlass-vision --lib \
    -- --ignored --exact inpaint::tests::prepare_the_local_model \
    lama::tests::write_the_generator_weights)
(cd "$here" && uv run --no-project --with torch --with numpy --with safetensors \
    python -I scripts/lama_reference.py "$src/generator.safetensors" "$src/reference.safetensors")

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
    cp "$out/big_lama.safetensors" "$models/inpaint/big_lama.safetensors.part"
    mv "$models/inpaint/big_lama.safetensors.part" "$models/inpaint/big_lama.safetensors"
    echo "installed $models/inpaint/big_lama.safetensors"
fi
