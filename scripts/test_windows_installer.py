"""Checks of the Windows packaging scripts that run on any machine.

    python3 -m unittest discover -s scripts -p "test_*.py"

A Windows program is made here byte by byte, so the reader of its import
table is held against a table it has not written itself, and the refusal
of a program that needs the Visual C++ runtime is seen without Windows.
"""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pgo  # noqa: E402
import windows_installer  # noqa: E402


def program(loaded: list[str], delayed: list[str] = (), machine: int = 0x8664) -> bytes:
    """A 64-bit Windows program that names `loaded` DLLs in its import
    table and `delayed` ones in its delayed table, and holds nothing else."""
    base = 0x1000  # where the one section is mapped, and its place in the file
    rows = (len(loaded) + 1) * 20
    late = (len(delayed) + 1) * 32
    names = b""
    at = {}
    for name in [*loaded, *delayed]:
        at[name] = base + rows + late + len(names)
        names += name.encode() + b"\0"
    body = b""
    for name in loaded:
        body += struct.pack("<IIIII", 0, 0, 0, at[name], 0)
    body += bytes(20)
    for name in delayed:
        body += struct.pack("<IIIIIIII", 1, at[name], 0, 0, 0, 0, 0, 0)
    body += bytes(32) + names
    body += bytes(-len(body) % 0x200)
    header = 0x80
    optional = bytearray(240)
    struct.pack_into("<H", optional, 0, 0x20B)
    struct.pack_into("<I", optional, 108, 16)
    struct.pack_into("<II", optional, 112 + 8 * 1, base, rows)
    if delayed:
        struct.pack_into("<II", optional, 112 + 8 * 13, base + rows, late)
    section = struct.pack("<8sIIIIIIHHI", b".rdata", len(body), base, len(body), base, 0, 0, 0, 0, 0)
    out = bytearray(base)
    out[:2] = b"MZ"
    struct.pack_into("<I", out, 0x3C, header)
    out[header:header + 4] = b"PE\0\0"
    struct.pack_into("<HHIIIHH", out, header + 4, machine, 1, 0, 0, 0, len(optional), 0x22)
    out[header + 24:header + 24 + len(optional)] = optional
    out[header + 24 + len(optional):header + 24 + len(optional) + len(section)] = section
    return bytes(out) + body


SYSTEM = ["KERNEL32.dll", "api-ms-win-crt-runtime-l1-1-0.dll", "d3d11.dll"]


class Imports(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def write(self, data: bytes) -> Path:
        path = Path(self.folder.name) / "cutlass.exe"
        path.write_bytes(data)
        return path

    def test_the_import_table_is_read_in_order(self) -> None:
        path = self.write(program([*SYSTEM, "VCRUNTIME140.dll"], ["dwmapi.dll"]))
        self.assertEqual(
            windows_installer.imports(path), [*SYSTEM, "VCRUNTIME140.dll", "dwmapi.dll"]
        )
        self.assertEqual(windows_installer.arch(path), "x86_64")

    def test_a_program_with_its_runtime_inside_needs_none(self) -> None:
        self.assertEqual(windows_installer.needs_runtime(self.write(program(SYSTEM))), [])
        self.assertEqual(windows_installer.needs_runtime(self.write(program([]))), [])

    def test_the_visual_cpp_runtime_is_named_however_it_is_written(self) -> None:
        for name in ["VCRUNTIME140.dll", "vcruntime140_1.dll", "MSVCP140.dll", "VCOMP140.DLL"]:
            for arm in (False, True):
                data = program([*SYSTEM, name], machine=0xAA64 if arm else 0x8664)
                self.assertEqual(windows_installer.needs_runtime(self.write(data)), [name])
        delayed = self.write(program(SYSTEM, ["VCRUNTIME140.dll"]))
        self.assertEqual(windows_installer.needs_runtime(delayed), ["VCRUNTIME140.dll"])

    def test_packaging_refuses_a_program_that_needs_the_runtime(self) -> None:
        path = self.write(program([*SYSTEM, "VCRUNTIME140.dll"]))
        out = Path(self.folder.name) / "Cutlass-x86_64-setup.exe"
        argv = sys.argv
        sys.argv = ["windows_installer.py", str(path), str(out)]
        try:
            with self.assertRaises(SystemExit) as refused:
                windows_installer.main()
        finally:
            sys.argv = argv
        self.assertIn("VCRUNTIME140.dll", str(refused.exception))
        self.assertIn("crt-static", str(refused.exception))
        self.assertFalse(out.exists())

    def test_a_file_that_is_not_a_program_or_is_cut_short_is_refused(self) -> None:
        whole = program([*SYSTEM, "VCRUNTIME140.dll"])
        for data in [b"", b"MZ", b"not a program at all", whole[:0x90]]:
            with self.assertRaises(SystemExit):
                windows_installer.imports(self.write(data))
        # A table whose names lie outside the file is an error, not "no imports".
        with self.assertRaises(SystemExit):
            windows_installer.imports(self.write(whole[:0x1000 + 100]))


class StaticRuntime(unittest.TestCase):
    FLAG = "-C target-feature=+crt-static"

    def test_a_windows_msvc_build_links_the_runtime_in(self) -> None:
        for triple in ["x86_64-pc-windows-msvc", "aarch64-pc-windows-msvc"]:
            self.assertEqual(pgo.static_runtime("", triple), self.FLAG)
            self.assertEqual(
                pgo.static_runtime("-C debuginfo=1", triple), "-C debuginfo=1 " + self.FLAG
            )

    def test_the_flag_is_not_given_twice_or_overruled(self) -> None:
        triple = "x86_64-pc-windows-msvc"
        for given in [self.FLAG, "-Ctarget-feature=+crt-static", "-C target-feature=-crt-static"]:
            self.assertEqual(pgo.static_runtime(given, triple), given)

    def test_other_targets_are_left_alone(self) -> None:
        for triple in [
            "aarch64-apple-darwin", "x86_64-unknown-linux-gnu", "x86_64-pc-windows-gnu", "",
        ]:
            self.assertEqual(pgo.static_runtime("", triple), "")
            self.assertEqual(pgo.static_runtime("-C debuginfo=1", triple), "-C debuginfo=1")

    def test_the_host_is_a_target_triple(self) -> None:
        self.assertGreaterEqual(pgo.host().count("-"), 2)

    def test_the_plain_build_is_told_the_same(self) -> None:
        config = (Path(__file__).resolve().parent.parent / ".cargo" / "config.toml").read_text()
        self.assertIn('target_env = "msvc"', config)
        self.assertIn('"target-feature=+crt-static"', config)


if __name__ == "__main__":
    unittest.main()
