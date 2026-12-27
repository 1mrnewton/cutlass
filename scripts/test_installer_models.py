"""Checks of what the Windows installer deletes, run on any machine:

    python3 -m unittest discover -s scripts -p "test_*.py"
"""

import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bundled_models  # noqa: E402
import windows_installer  # noqa: E402

SCRIPT = windows_installer.ROOT / "installer" / "windows" / "cutlass.nsi"


def bundled() -> list[str]:
    """The files `bundled_models.make` lays out, by its own tables."""
    humanseg, track = bundled_models.HUMANSEG, bundled_models.NANOTRACK
    names = [f"{humanseg['folder']}/{humanseg['file']}", f"{humanseg['folder']}/LICENSE.txt"]
    names += [f"{track['folder']}/{part['file']}" for part in track["files"]]
    return [*names, f"{track['folder']}/LICENSE.txt"]


class Models(unittest.TestCase):
    def macro(self, names: list[str]) -> str:
        with tempfile.TemporaryDirectory() as scratch:
            for name in names:
                path = Path(scratch) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"x")
            return windows_installer.delete_models(Path(scratch))

    def test_every_bundled_file_and_no_other_is_deleted(self) -> None:
        macro = self.macro(bundled())
        deleted = re.findall(r'Delete "\$INSTDIR\\models\\(.+)"', macro)
        self.assertEqual(sorted(name.replace("\\", "/") for name in deleted), sorted(bundled()))

    def test_no_folder_is_deleted_with_what_is_in_it(self) -> None:
        # RMDir /r would take a person's own files along.
        self.assertNotRegex(self.macro(bundled()), r"(?i)rmdir\s+/r")
        self.assertNotRegex(SCRIPT.read_text(), r"(?i)rmdir\s+/r")
        self.assertEqual(SCRIPT.read_text().count("!insertmacro DeleteModels"), 2)

    def test_a_folder_goes_after_what_it_holds(self) -> None:
        lines = self.macro(["a/b/c.bin"]).splitlines()
        self.assertEqual(
            [line.strip() for line in lines[1:-1]],
            ['Delete "$INSTDIR\\models\\a\\b\\c.bin"', 'RMDir "$INSTDIR\\models\\a\\b"',
             'RMDir "$INSTDIR\\models\\a"', 'RMDir "$INSTDIR\\models"'],
        )

    def test_a_name_nsis_would_read_as_something_else_is_refused(self) -> None:
        with self.assertRaises(SystemExit):
            self.macro(["a/$TEMP.bin"])


if __name__ == "__main__":
    unittest.main()
