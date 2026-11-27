"""The models every package of the app carries, fetched and made ready as
it is packaged.

Usage: python3 scripts/bundled_models.py out/models

The packaging scripts (`macos_bundle.py`, `appimage.py`,
`windows_installer.py`) call `make(folder)`, which fills `folder` with one
subfolder a model, as the app's `Models` folder holds them; the app looks
for that folder beside its program (see the desktop app's
`shell/bundled.rs`). Run alone, it does the same into the folder named.

Today that is one model: PP-HumanSeg v2 Lite (Apache-2.0, PaddleSeg), which
finds the people a body effect lights as each frame is drawn. Its training
checkpoint is downloaded from PaddleSeg's own bucket, checked against a
pinned SHA-256, and its weights written as safetensors by
`tools/vision-models/scripts/humanseg_weights.py`, which needs nothing but
Python's standard library. The archive is kept in a cache folder
(`CUTLASS_MODEL_CACHE`, default `target/bundled-models` in the checkout),
so packaging again downloads nothing.
"""

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

HUMANSEG = {
    "folder": "humanseg",
    "file": "pphumanseg-lite.safetensors",
    "url": "https://paddleseg.bj.bcebos.com/dygraph/pp_humanseg_v2/"
    "human_pp_humansegv2_lite_192x192_pretrained.zip",
    "sha256": "72419ab6ef1bab006d6ada80e365696c0fe690e254a316330ed73f2aca81535b",
    "member": "human_pp_humansegv2_lite_192x192_pretrained/model.pdparams",
    # What the package says beside the weights, over the Apache-2.0 text.
    "notice": "pphumanseg-lite.safetensors holds the weights of PP-HumanSeg v2 Lite from\n"
    "PaddleSeg (https://github.com/PaddlePaddle/PaddleSeg), Copyright (c) PaddlePaddle\n"
    "Authors, licensed under the Apache License, Version 2.0, below. Cutlass changed\n"
    "only the file format and the names of the weights.\n",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cache() -> Path:
    folder = Path(os.environ.get("CUTLASS_MODEL_CACHE", ROOT / "target" / "bundled-models"))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def fetched(model: dict) -> Path:
    """The model's archive in the cache, downloaded when it is not there
    or its hash is not the pinned one."""
    archive = cache() / Path(model["url"]).name
    if archive.is_file() and sha256(archive) == model["sha256"]:
        return archive
    part = archive.with_suffix(".part")
    with urllib.request.urlopen(model["url"], timeout=120) as response, open(part, "wb") as file:
        shutil.copyfileobj(response, file)
    got = sha256(part)
    if got != model["sha256"]:
        part.unlink()
        raise SystemExit(f"{model['url']}: hash {got}, expected {model['sha256']}")
    part.replace(archive)
    return archive


def make(folder: Path) -> list[Path]:
    """Fill `folder` with the bundled models, and give the files made."""
    model = HUMANSEG
    archive = fetched(model)
    out = folder / model["folder"]
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        with zipfile.ZipFile(archive) as unzipped:
            unzipped.extract(model["member"], scratch)
        subprocess.run(
            [sys.executable, "-I", str(ROOT / "tools" / "vision-models" / "scripts" / "humanseg_weights.py"),
             str(Path(scratch) / model["member"]), str(out / model["file"])],
            check=True,
        )
    apache = (ROOT / "LICENSE-APACHE").read_text()
    (out / "LICENSE.txt").write_text(f"{model['notice']}\n{apache}")
    weights = out / model["file"]
    assert weights.stat().st_size > 10_000_000, f"{weights} is too small to be the model"
    return [weights]


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: bundled_models.py out/models")
    for path in make(Path(sys.argv[1]).resolve()):
        print(path)


if __name__ == "__main__":
    main()
