"""The models every package of the app carries, fetched and made ready as
it is packaged.

Usage: python3 scripts/bundled_models.py out/models

The packaging scripts (`macos_bundle.py`, `appimage.py`,
`windows_installer.py`) call `make(folder)`, which fills `folder` with one
subfolder a model, as the app's `Models` folder holds them; the app looks
for that folder beside its program (see the desktop app's
`shell/bundled.rs`). Run alone, it does the same into the folder named.

Today that is two models:

- PP-HumanSeg v2 Lite (Apache-2.0, PaddleSeg), which finds the people a
  body effect lights as each frame is drawn. Its training checkpoint is
  downloaded from PaddleSeg's own bucket, checked against a pinned SHA-256,
  and its weights written as safetensors by
  `tools/vision-models/scripts/humanseg_weights.py`, which needs nothing but
  Python's standard library.
- NanoTrack V3 (Apache-2.0, SiamTrackers), the box finder that steers
  tracking. Its two ONNX files are downloaded from the repository at a
  pinned commit, checked against pinned SHA-256s and carried unchanged.

Downloads are kept in a cache folder (`CUTLASS_MODEL_CACHE`, default
`target/bundled-models` in the checkout), so packaging again downloads
nothing.
"""

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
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
    # The notice and the Apache-2.0 text put beside the weights, which the
    # app's licenses screen shows too.
    "license": "crates/vision/src/humanseg/LICENSE.txt",
}

NANOTRACK_BASE = (
    "https://raw.githubusercontent.com/HonglinChu/SiamTrackers/"
    "248663fde6bf7c40190cf10ee396d5662919ecd3/NanoTrack/models/nanotrackv3/"
)
NANOTRACK = {
    "folder": "track",
    "files": [
        {
            "file": "nanotrack_backbone.onnx",
            "url": NANOTRACK_BASE + "nanotrack_backbone.onnx",
            "sha256": "50be1320abf9384fd3479ea829f95e244cf3f3838190c5ab60c750fb8c1ce828",
        },
        {
            "file": "nanotrack_head.onnx",
            "url": NANOTRACK_BASE + "nanotrack_head.onnx",
            "sha256": "75357903be3f4817c965af16cb5a11fd32b1467f597a408405a98635ac63f61d",
        },
    ],
    "license": "crates/vision/src/nanotrack/LICENSE.txt",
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
    # A slow or far host can cut a download short, which shows as a wrong
    # hash, so a failed try is made again before packaging gives up.
    tries = 4
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(model["url"], timeout=120) as response, open(part, "wb") as file:
                shutil.copyfileobj(response, file)
            got = sha256(part)
            problem = None if got == model["sha256"] else f"hash {got}, expected {model['sha256']}"
        except OSError as error:
            problem = str(error)
        if problem is None:
            part.replace(archive)
            return archive
        part.unlink(missing_ok=True)
        print(f"{model['url']}: try {attempt} of {tries}: {problem}", file=sys.stderr)
        if attempt < tries:
            time.sleep(5 * attempt)
    raise SystemExit(f"{model['url']}: {problem}")


def make(folder: Path) -> list[Path]:
    """Fill `folder` with the bundled models, and give the files made."""
    return make_humanseg(folder) + make_nanotrack(folder)


def make_nanotrack(folder: Path) -> list[Path]:
    model = NANOTRACK
    out = folder / model["folder"]
    out.mkdir(parents=True, exist_ok=True)
    made = []
    for part in model["files"]:
        shutil.copyfile(fetched(part), out / part["file"])
        made.append(out / part["file"])
    shutil.copyfile(ROOT / model["license"], out / "LICENSE.txt")
    return made


def make_humanseg(folder: Path) -> list[Path]:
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
    shutil.copyfile(ROOT / model["license"], out / "LICENSE.txt")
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
