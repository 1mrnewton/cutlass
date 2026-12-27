"""Package a built Windows desktop binary as an NSIS installer.

Usage: python3 scripts/windows_installer.py path/to/cutlass.exe out/Cutlass-x86_64-setup.exe

It stages the binary, the icon and the models the app carries
(`bundled_models.py`, into `models` beside the program), runs makensis on
`installer/windows/cutlass.nsi` (`MAKENSIS` names it; default `makensis`
on the PATH), and checks the installer was written. The installer is for
the current user and needs no administrator. It is for the processor the
binary was built for, read from the binary itself (x86_64 or aarch64),
and refuses to install on a machine that cannot run it.

A binary that names VCRUNTIME140.dll or another Visual C++ runtime DLL is
refused: those are not part of Windows, the installer does not carry them,
and the program would install and then not start. The build links the C
runtime into the program instead (`.cargo/config.toml`, `scripts/pgo.py`).

Signing: with `SIGNTOOL_CERT` (a .pfx file) and `SIGNTOOL_PASSWORD` set,
the binary and the installer are signed with signtool and timestamped.
Without them both stay unsigned, and SmartScreen warns on first run.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import bundled_models

ROOT = Path(__file__).resolve().parent.parent
TIMESTAMP = "http://timestamp.digicert.com"


def version() -> str:
    for line in (ROOT / "Cargo.toml").read_text().splitlines():
        if line.startswith("version = "):
            return line.split('"')[1]
    return "0.1.0"


# The PE header's machine field: IMAGE_FILE_MACHINE_AMD64 and _ARM64.
MACHINES = {0x8664: "x86_64", 0xAA64: "aarch64"}


def arch(binary: Path) -> str:
    """The processor a Windows program is built for."""
    data = binary.read_bytes()[:4096]
    if data[:2] != b"MZ":
        raise SystemExit(f"{binary} is not a Windows program")
    header = int.from_bytes(data[0x3C:0x40], "little")
    if data[header:header + 4] != b"PE\0\0":
        raise SystemExit(f"{binary} has no PE header")
    machine = int.from_bytes(data[header + 4:header + 6], "little")
    if machine not in MACHINES:
        raise SystemExit(f"{binary} is built for machine {machine:#x}, not x86_64 or aarch64")
    return MACHINES[machine]


# Model files that only earlier versions carried, as `folder/file`. One taken
# out of `bundled_models.py` goes here, so that an update still removes it.
FORMER_MODELS: tuple[str, ...] = ()


def delete_models(models: Path) -> str:
    """The `DeleteModels` macro for the installer: it deletes the files under
    `models` and `FORMER_MODELS` by name, then the folders they leave empty.
    A folder someone else put a file in stays, with that file."""
    names = sorted({path.relative_to(models).as_posix() for path in models.rglob("*") if path.is_file()}
                   | set(FORMER_MODELS))
    for name in names:
        # A quote or a $ would mean something else to NSIS.
        if not all(letter.isascii() and (letter.isalnum() or letter in "/._-") for letter in name):
            raise SystemExit(f"the model file {name} has a name the installer cannot take")
    folders = {parent.as_posix() for name in names for parent in Path(name).parents} - {"."}
    inside = [f'Delete "$INSTDIR\\models\\{name}"'.replace("/", "\\") for name in names]
    # The deepest first. RMDir without /r takes only an empty folder.
    inside += [f'RMDir "$INSTDIR\\models\\{name}"'.replace("/", "\\")
               for name in sorted(folders, key=lambda name: (-name.count("/"), name))]
    inside.append('RMDir "$INSTDIR\\models"')
    return "\n".join(["!macro DeleteModels", *(f"  {line}" for line in inside), "!macroend", ""])


def imports(binary: Path) -> list[str]:
    """The DLLs a Windows program names, at load and delayed."""
    data = binary.read_bytes()
    header = int.from_bytes(data[0x3C:0x40], "little")
    if data[:2] != b"MZ" or data[header:header + 4] != b"PE\0\0":
        raise SystemExit(f"{binary} is not a Windows program")
    count = int.from_bytes(data[header + 6:header + 8], "little")
    optional = header + 24
    magic = int.from_bytes(data[optional:optional + 2], "little")
    if magic not in (0x10B, 0x20B):
        raise SystemExit(f"{binary} has an optional header of kind {magic:#x}")
    # The data directories follow the fixed fields: 96 bytes of them in a
    # 32-bit program, 112 in a 64-bit one.
    directories = optional + (112 if magic == 0x20B else 96)
    listed = int.from_bytes(data[directories - 4:directories], "little")
    table = optional + int.from_bytes(data[header + 20:header + 22], "little")
    sections = []
    for index in range(count):
        at = table + 40 * index
        size, address, raw_size, raw = (
            int.from_bytes(data[at + field:at + field + 4], "little") for field in (8, 12, 16, 20)
        )
        sections.append((address, max(size, raw_size), raw, raw_size))

    def place(rva: int) -> int | None:
        for address, size, raw, raw_size in sections:
            if address <= rva < address + size and rva - address < raw_size:
                return raw + rva - address
        return None

    def text(rva: int) -> str | None:
        at = place(rva)
        if at is None:
            return None
        end = data.find(b"\0", at)
        return data[at:end].decode("ascii", "replace") if end > at else None

    names = []
    # The import table (directory 1) is rows of 20 bytes with the name at
    # 12; the delayed one (directory 13) rows of 32 with the name at 4.
    # Each ends at a row of zeros.
    for directory, row, name_at in ((1, 20, 12), (13, 32, 4)):
        if directory >= listed:
            continue
        entry = directories + 8 * directory
        at = place(int.from_bytes(data[entry:entry + 4], "little"))
        while at is not None and at + row <= len(data) and any(data[at:at + row]):
            name = text(int.from_bytes(data[at + name_at:at + name_at + 4], "little"))
            if name is None:
                raise SystemExit(f"{binary} has an import table that cannot be read")
            names.append(name)
            at += row
    return names


# The Visual C++ runtime: DLLs that come with Visual Studio or its
# redistributable, not with Windows.
RUNTIME = ("vcruntime", "msvcp", "vcomp", "concrt")


def needs_runtime(binary: Path) -> list[str]:
    """The Visual C++ runtime DLLs `binary` cannot start without."""
    return [name for name in imports(binary) if name.lower().startswith(RUNTIME)]


def sign(path: Path) -> None:
    cert = os.environ.get("SIGNTOOL_CERT")
    if not cert:
        return
    subprocess.run(
        ["signtool", "sign", "/f", cert, "/p", os.environ.get("SIGNTOOL_PASSWORD", ""),
         "/fd", "sha256", "/tr", TIMESTAMP, "/td", "sha256", str(path)],
        check=True,
    )


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: windows_installer.py path/to/cutlass.exe out/Cutlass-x86_64-setup.exe")
    binary = Path(sys.argv[1]).resolve()
    output = Path(sys.argv[2]).resolve()
    if not binary.is_file():
        raise SystemExit(f"{binary} is not a file; build it first")
    built_for = arch(binary)
    missing = needs_runtime(binary)
    if missing:
        raise SystemExit(
            f"{binary.name} needs {', '.join(missing)}, which a clean Windows does not have and "
            "this installer does not carry: build it with the C runtime inside "
            "(-C target-feature=+crt-static, as .cargo/config.toml and scripts/pgo.py set)"
        )
    named = [name for name in MACHINES.values() if name in output.name]
    if named and named != [built_for]:
        raise SystemExit(f"{output.name} names {named[0]}, but {binary.name} is built for {built_for}")
    tool = os.environ.get("MAKENSIS", "makensis")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        stage = Path(scratch)
        shutil.copy2(binary, stage / "cutlass.exe")
        shutil.copy2(ROOT / "apps" / "desktop" / "icons" / "windows.ico", stage / "cutlass.ico")
        bundled_models.make(stage / "models")
        (stage / "models.nsh").write_text(delete_models(stage / "models"))
        sign(stage / "cutlass.exe")
        subprocess.run(
            [tool, "-V2", f"-DVERSION={version()}", f"-DARCH={built_for}", f"-DSOURCE={stage}",
             f"-DOUTFILE={output}", str(ROOT / "installer" / "windows" / "cutlass.nsi")],
            check=True,
        )
    assert output.is_file() and output.stat().st_size > 1000, f"makensis wrote no {output}"
    with open(output, "rb") as file:
        assert file.read(2) == b"MZ", "the installer is not a Windows program"
    sign(output)
    print(f"{output} ({built_for})")


if __name__ == "__main__":
    main()
