"""Package a built Linux desktop binary as an AppImage.

Usage: python3 scripts/appimage.py path/to/cutlass out/Cutlass.AppImage

It lays out an AppDir (the binary, a launcher, the desktop entry, the
icon, and the models the app carries, from `bundled_models.py`, in
`usr/share/cutlass/models`), checks it, and hands it to appimagetool, which the `APPIMAGETOOL`
variable names (default `appimagetool` on the PATH). The machine's
architecture is the AppImage's.

GTK, Vulkan and ALSA come from the system, as on any Linux desktop: the
file dialogs need GTK 3, the preview a Vulkan or GL driver, and the sound
libasound, which Cutlass loads only when it is there.

On X11 the window library reads the keyboard through libxkbcommon-x11,
which a desktop need not have (GTK 3 does without it), and stops the app
when it is missing. So the image carries it, with the two libraries it goes
with, and the launcher uses these only where the system has none. The
machine that packages needs `libxkbcommon-x11-0` installed.
"""

import os
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import bundled_models

ROOT = Path(__file__).resolve().parent.parent

DESKTOP_ENTRY = """[Desktop Entry]
Type=Application
Name=Cutlass
GenericName=Video editor
Comment=Edit videos
Exec=cutlass %F
Icon=cutlass
Terminal=false
Categories=AudioVideo;Video;AudioVideoEditing;
"""

# The keyboard libraries, which are used together or not at all.
KEYBOARD = ["libxkbcommon-x11.so.0", "libxkbcommon.so.0", "libxcb-xkb.so.1"]
KEYBOARD_DIR = "usr/lib/keyboard"
KEYBOARD_PACKAGES = ["libxkbcommon-x11-0", "libxkbcommon0", "libxcb-xkb1"]

# The launcher: run the binary inside the image with what it was given.
APP_RUN = """#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
if ! PATH="$PATH:/usr/sbin:/sbin" ldconfig -p 2>/dev/null | grep -q 'libxkbcommon-x11\\.so\\.0 .*64'; then
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$HERE/usr/lib/keyboard"
fi
exec "$HERE/usr/bin/cutlass" "$@"
"""

ARCHES = {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64"}


def write(path: Path, text: str, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if executable:
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def library(name: str, listing: str) -> Path:
    """Where this machine keeps the 64-bit library `name`, from what
    `ldconfig -p` lists."""
    for line in listing.splitlines():
        words = line.split()
        if words and words[0] == name and "64" in line.split("=>")[0]:
            return Path(words[-1])
    raise SystemExit(f"{name} is not installed; it is in one of {', '.join(KEYBOARD_PACKAGES)}")


def add_keyboard(app_dir: Path, listing: str, docs: Path = Path("/usr/share/doc")) -> None:
    """The keyboard libraries and their licences."""
    folder = app_dir / KEYBOARD_DIR
    folder.mkdir(parents=True)
    for name in KEYBOARD:
        shutil.copy2(library(name, listing).resolve(), folder / name)
    for package in KEYBOARD_PACKAGES:
        kept = app_dir / "usr" / "share" / "doc" / package / "copyright"
        kept.parent.mkdir(parents=True)
        shutil.copy2(docs / package / "copyright", kept)


def lay_out(binary: Path, app_dir: Path) -> None:
    """The AppDir appimagetool packs."""
    bin_dir = app_dir / "usr" / "bin"
    bin_dir.mkdir(parents=True)
    shutil.copy2(binary, bin_dir / "cutlass")
    write(app_dir / "AppRun", APP_RUN, executable=True)
    write(app_dir / "cutlass.desktop", DESKTOP_ENTRY)
    icon = ROOT / "apps" / "desktop" / "icons" / "square.png"
    shutil.copy2(icon, app_dir / "cutlass.png")
    icons = app_dir / "usr" / "share" / "icons" / "hicolor" / "512x512" / "apps"
    icons.mkdir(parents=True)
    shutil.copy2(icon, icons / "cutlass.png")
    applications = app_dir / "usr" / "share" / "applications"
    applications.mkdir(parents=True)
    shutil.copy2(app_dir / "cutlass.desktop", applications / "cutlass.desktop")
    bundled_models.make(app_dir / "usr" / "share" / "cutlass" / "models")
    listing = subprocess.run(
        ["ldconfig", "-p"], check=True, capture_output=True, text=True,
        env=dict(os.environ, PATH=os.environ.get("PATH", "") + ":/usr/sbin:/sbin"),
    ).stdout
    add_keyboard(app_dir, listing)
    check(app_dir)


def check(app_dir: Path) -> None:
    """What appimagetool and desktop menus need is there and runs."""
    for name in ["AppRun", "cutlass.desktop", "cutlass.png", "usr/bin/cutlass",
                 *(f"{KEYBOARD_DIR}/{library}" for library in KEYBOARD),
                 f"usr/share/cutlass/models/humanseg/{bundled_models.HUMANSEG['file']}",
                 *(f"usr/share/cutlass/models/track/{part['file']}" for part in bundled_models.NANOTRACK["files"])]:
        assert (app_dir / name).is_file(), f"{name} is missing from the AppDir"
    for name in ["AppRun", "usr/bin/cutlass"]:
        assert os.access(app_dir / name, os.X_OK), f"{name} is not executable"
    entry = (app_dir / "cutlass.desktop").read_text()
    assert "Exec=cutlass" in entry and "Icon=cutlass" in entry, entry
    png = (app_dir / "cutlass.png").read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n", "the icon is not a PNG"


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: appimage.py path/to/cutlass out/Cutlass.AppImage")
    binary = Path(sys.argv[1]).resolve()
    output = Path(sys.argv[2]).resolve()
    if not binary.is_file():
        raise SystemExit(f"{binary} is not a file; build it first")
    arch = ARCHES.get(platform.machine().lower())
    if arch is None:
        raise SystemExit(f"no AppImage for {platform.machine()}")
    tool = os.environ.get("APPIMAGETOOL", "appimagetool")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        app_dir = Path(scratch) / "Cutlass.AppDir"
        lay_out(binary, app_dir)
        env = dict(os.environ, ARCH=arch)
        # appimagetool is itself an AppImage; this runs it without FUSE.
        env.setdefault("APPIMAGE_EXTRACT_AND_RUN", "1")
        subprocess.run(
            [tool, "--no-appstream", str(app_dir), str(output)],
            env=env, check=True,
        )
    assert output.is_file(), f"appimagetool wrote no {output}"
    print(output)


if __name__ == "__main__":
    main()
