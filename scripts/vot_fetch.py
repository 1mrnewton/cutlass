#!/usr/bin/env python3
"""Fetch a VOT challenge dataset for the tracking benchmark.

Reads the dataset's description.json from data.votchallenge.net, then
downloads each sequence's frames and annotations, checks them against the
description (see `same_frames` for why frames are checked by content), and
unpacks them as

    <out>/<sequence>/color/00000001.jpg ...
    <out>/<sequence>/groundtruth.txt and the per-frame *.tag files

A sequence whose folder already holds its frames is skipped, so a stopped
run picks up where it left off. The data is for measuring only: it stays
outside the repository and is never bundled.

    python3 scripts/vot_fetch.py ~/dev/cutlass/track-bench/vot2018
    python3 scripts/vot_fetch.py OUT --stack vot2018/main --only ants1,bolt1
"""

import argparse
import hashlib
import io
import json
import pathlib
import sys
import urllib.parse
import urllib.request
import zipfile

HOST = "https://data.votchallenge.net/"


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as reply:
        return reply.read()


def checked(url: str, sha1: str) -> bytes:
    data = fetch(url)
    got = hashlib.sha1(data).hexdigest()
    if got != sha1:
        sys.exit(f"{url}: SHA-1 {got}, the description says {sha1}")
    return data


def same_frames(url: str, color: dict, length: int) -> bytes:
    """The frame zips were repacked on the server in March 2023, so their
    SHA-1 no longer matches the description. What they hold still must: the
    number of frames, their unpacked bytes to the byte, and each file's CRC."""
    data = fetch(url)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = [m for m in archive.infolist() if not m.is_dir()]
        size = sum(m.file_size for m in members)
        if len(members) < length or size != color["uncompressed"]:
            sys.exit(
                f"{url}: {len(members)} files, {size} bytes; the description says "
                f"{length} frames, {color['uncompressed']} bytes"
            )
        bad = archive.testzip()
        if bad is not None:
            sys.exit(f"{url}: {bad} fails its CRC")
    return data


def unpack(data: bytes, into: pathlib.Path) -> None:
    into.mkdir(parents=True, exist_ok=True)
    root = into.resolve()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for member in archive.infolist():
            target = (into / member.filename).resolve()
            if root not in target.parents and target != root:
                sys.exit(f"{member.filename}: leaves the folder")
        archive.extractall(into)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("--stack", default="vot2018/main")
    parser.add_argument("--only", default="", help="comma-separated names")
    args = parser.parse_args()

    base = urllib.parse.urljoin(HOST, args.stack.strip("/") + "/")
    description = json.loads(fetch(base + "description.json"))
    wanted = {name for name in args.only.split(",") if name}
    out: pathlib.Path = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    (out / "description.json").write_text(json.dumps(description, indent=1))

    # The SHA-256 of each frames zip as first fetched; a later fetch must match.
    pin_file = out / "frames.sha256.json"
    pins = json.loads(pin_file.read_text()) if pin_file.exists() else {}

    sequences = [s for s in description["sequences"] if not wanted or s["name"] in wanted]
    names = []
    for number, sequence in enumerate(sequences, 1):
        name = sequence["name"]
        names.append(name)
        folder = out / name
        color = sequence["channels"]["color"]
        frames = folder / "color"
        if frames.is_dir() and len(list(frames.glob("*.jpg"))) >= sequence["length"]:
            print(f"[{number}/{len(sequences)}] {name}: already here", flush=True)
            continue
        print(f"[{number}/{len(sequences)}] {name}: {color['compressed'] / 1e6:.0f} MB", flush=True)
        notes = sequence["annotations"]
        unpack(checked(urllib.parse.urljoin(base, notes["url"]), notes["checksum"]), folder)
        data = same_frames(urllib.parse.urljoin(base, color["url"]), color, sequence["length"])
        pinned = pins.get(name)
        got = hashlib.sha256(data).hexdigest()
        if pinned and pinned != got:
            sys.exit(f"{name}: frames SHA-256 {got}, pinned {pinned} in {pin_file}")
        pins[name] = got
        unpack(data, frames)
        pin_file.write_text(json.dumps(pins, indent=1, sort_keys=True) + "\n")
    (out / "list.txt").write_text("\n".join(names) + "\n")


if __name__ == "__main__":
    main()
