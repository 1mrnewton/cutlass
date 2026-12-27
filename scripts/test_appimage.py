"""The AppImage's launcher and the keyboard libraries it carries.

Run with `python3 scripts/test_appimage.py`; it needs only a POSIX shell.
"""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import appimage

SYSTEM = "\tlibxkbcommon-x11.so.0 (libc6,x86-64) => /lib/x86_64-linux-gnu/libxkbcommon-x11.so.0\n"
SYSTEM_32 = "\tlibxkbcommon-x11.so.0 (libc6) => /lib/i386-linux-gnu/libxkbcommon-x11.so.0\n"


@unittest.skipIf(os.name == "nt", "the launcher is a shell script, which Windows does not run")
class Launcher(unittest.TestCase):
    def library_path(self, listing, before: str = "") -> tuple[str, str]:
        """The LD_LIBRARY_PATH the app starts with on a system whose
        `ldconfig` lists `listing`, and the image's folder."""
        with tempfile.TemporaryDirectory() as scratch:
            here = Path(scratch).resolve()
            appimage.write(here / "AppRun", appimage.APP_RUN, executable=True)
            appimage.write(here / "usr/bin/cutlass",
                           '#!/bin/sh\nprintf "%s" "$LD_LIBRARY_PATH|$*"\n', executable=True)
            told = f"cat <<'END'\n{listing}END\n" if listing is not None else "exit 127\n"
            appimage.write(here / "bin/ldconfig", "#!/bin/sh\n" + told, executable=True)
            env = dict(os.environ, PATH=f"{here}/bin:{os.environ['PATH']}")
            env.pop("LD_LIBRARY_PATH", None)
            if before:
                env["LD_LIBRARY_PATH"] = before
            out = subprocess.run([str(here / "AppRun"), "a b"], env=env, check=True,
                                 capture_output=True, text=True).stdout
            path, given = out.split("|")
            self.assertEqual(given, "a b")
            return path, str(here)

    def test_the_systems_library_is_used_where_there_is_one(self):
        self.assertEqual(self.library_path(SYSTEM)[0], "")

    def test_the_images_library_is_used_where_there_is_none(self):
        for listing in ["\tlibc.so.6 (libc6,x86-64) => /lib/libc.so.6\n", SYSTEM_32, None]:
            path, here = self.library_path(listing)
            self.assertEqual(path, f"{here}/usr/lib/keyboard", listing)

    def test_a_library_path_already_set_comes_first(self):
        path, here = self.library_path("", before="/opt/lib")
        self.assertEqual(path, f"/opt/lib:{here}/usr/lib/keyboard")


class Carried(unittest.TestCase):
    def test_the_64_bit_libraries_and_licences_are_carried(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            listing = SYSTEM_32
            for name in appimage.KEYBOARD:
                (root / name).write_text(name)
                listing += f"\t{name} (libc6,x86-64) => {root / name}\n"
            for package in appimage.KEYBOARD_PACKAGES:
                appimage.write(root / "doc" / package / "copyright", package)
            appimage.add_keyboard(root / "App", listing, root / "doc")
            for name in appimage.KEYBOARD:
                kept = root / "App" / appimage.KEYBOARD_DIR / name
                self.assertEqual(kept.read_text(), name)

    def test_a_missing_library_stops_the_packaging(self):
        with self.assertRaises(SystemExit):
            appimage.library("libxkbcommon-x11.so.0", SYSTEM_32)


if __name__ == "__main__":
    unittest.main()
