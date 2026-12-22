#!/usr/bin/env python3
"""Writes a starting corpus for each fuzz target into fuzz/corpus/<target>.

Codec targets get short streams FFmpeg encodes, framed as `cutlass_fuzz`
reads them (header, extradata, length-prefixed packets). Container targets
get the small files FFmpeg muxes, plus any small file of that kind under
the repository's crates. Needs `ffmpeg` and `ffprobe` on the PATH; a codec
FFmpeg cannot encode is skipped with a line saying so.

    python3 fuzz/seeds.py
"""

import json
import pathlib
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent
CORPUS = ROOT / "corpus"

VIDEO = "testsrc2=size=64x48:rate=10"
AUDIO = "sine=frequency=440:sample_rate=48000"

# target: (ffmpeg output args, container, is video, flags byte)
CODECS = {
    "h264": (["-c:v", "libx264", "-bf", "2", "-g", "4"], "h264", True, 0),
    "hevc": (["-c:v", "libx265", "-x265-params", "log-level=none:bframes=2:keyint=4"], "hevc", True, 0),
    "av1": (["-c:v", "libsvtav1", "-g", "4"], "ivf", True, 0),
    "vp8": (["-c:v", "libvpx", "-g", "4"], "ivf", True, 0),
    "vp9": (["-c:v", "libvpx-vp9", "-g", "4"], "ivf", True, 0),
    "mpeg2": (["-c:v", "mpeg2video", "-bf", "2", "-g", "4"], "m2v", True, 0),
    "mpeg4": (["-c:v", "mpeg4", "-bf", "1", "-g", "4"], "m4v", True, 0),
    "mjpeg": (["-c:v", "mjpeg"], "avi", True, 0),
    "prores": (["-c:v", "prores_ks", "-pix_fmt", "yuv422p10le"], "mov", True, 0),
    "aac": (["-c:a", "aac", "-b:a", "64k"], "mp4", False, 0b0000_1110),
    "ac3": (["-c:a", "eac3"], "eac3", False, 0b0000_1110),
    "alac": (["-c:a", "alac"], "mp4", False, 0b0000_1110),
    "flac": (["-c:a", "flac"], "flac", False, 0b0000_1110),
    "mp3": (["-c:a", "libmp3lame"], "mp3", False, 0b0000_1101),
    "opus": (["-c:a", "libopus", "-ar", "48000"], "ogg", False, 0b0000_1110),
    "vorbis": (["-c:a", "vorbis", "-strict", "-2", "-ac", "2"], "ogg", False, 0b0000_1110),
    "pcm": (["-c:a", "pcm_s16le"], "wav", False, 0b0000_1110),
}

STILLS = {
    "png": (["-c:v", "png"], "png"),
    "jpeg": (["-c:v", "mjpeg"], "jpg"),
    "gif": (["-c:v", "gif"], "gif"),
}

# target: (ffmpeg args, extension, repository suffixes)
CONTAINERS = {
    "isobmff": (["-c:v", "libx264", "-c:a", "aac"], "mp4", [".mp4", ".mov", ".m4a"]),
    "matroska": (["-c:v", "libx264", "-c:a", "libopus"], "mkv", [".mkv", ".webm"]),
    "mpegts": (["-c:v", "libx264", "-c:a", "aac"], "ts", [".ts", ".m2ts"]),
    "avi": (["-c:v", "mjpeg", "-c:a", "pcm_s16le"], "avi", [".avi"]),
    "riff": (["-vn", "-c:a", "pcm_s16le"], "wav", [".wav"]),
    "aiff": (["-vn", "-c:a", "pcm_s16be"], "aiff", [".aif", ".aiff"]),
    "caf": (["-vn", "-c:a", "alac"], "caf", [".caf"]),
    "flac-container": (["-vn", "-c:a", "flac"], "flac", [".flac"]),
    "mp3-container": (["-vn", "-c:a", "libmp3lame"], "mp3", [".mp3"]),
    "adts": (["-vn", "-c:a", "aac"], "aac", [".aac", ".adts"]),
    "ogg": (["-vn", "-c:a", "libopus"], "ogg", [".ogg", ".opus", ".oga"]),
    "still": (["-frames:v", "1", "-c:v", "png"], "png", [".png", ".jpg", ".jpeg", ".gif", ".webp"]),
}

MAX_REPO_FILE = 256 * 1024


def run(args):
    return subprocess.run(args, check=True, capture_output=True)


def encode(out, codec_args, video, frames=8):
    source = VIDEO if video else AUDIO
    limit = ["-frames:v", str(frames)] if video else ["-t", "0.3"]
    run(["ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", source, *limit, *codec_args, str(out)])


def mux_both(out, codec_args):
    run([
        "ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", VIDEO, "-f", "lavfi", "-i", AUDIO,
        "-t", "0.5", *codec_args, str(out),
    ])


def packets(path):
    """The first stream's extradata and packets, as FFmpeg demuxes them."""
    probe = run(["ffprobe", "-v", "error", "-select_streams", "0", "-show_streams", "-show_packets", "-show_data", "-of", "json", str(path)])
    info = json.loads(probe.stdout)
    extra = hexdump(info["streams"][0].get("extradata", ""))
    return extra, [hexdump(packet.get("data", "")) for packet in info.get("packets", [])]


def hexdump(text):
    out = bytearray()
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # "00000000: 0000 0001 6764 ...  ascii"
        body = line.split(":", 1)[1] if ":" in line else line
        words = body.strip().split("  ")[0].split()
        for word in words:
            out += bytes.fromhex(word)
    return bytes(out)


def frame(flags, extra, units):
    out = bytearray([flags, 3, 2]) + struct.pack("<H", len(extra)) + extra
    for unit in units:
        out += struct.pack("<H", min(len(unit), 0xFFFF)) + unit[:0xFFFF]
    return bytes(out)


def write(target, name, data):
    folder = CORPUS / target
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(data)


def main():
    with tempfile.TemporaryDirectory() as temp:
        temp = pathlib.Path(temp)
        for target, (args, ext, video, flags) in CODECS.items():
            out = temp / f"{target}.{ext}"
            try:
                encode(out, args, video)
                extra, units = packets(out)
            except (subprocess.CalledProcessError, KeyError, IndexError) as err:
                print(f"skip {target}: {err}", file=sys.stderr)
                continue
            write(target, "ffmpeg", frame(flags, extra, units))
            write(target, "ffmpeg-first", frame(flags, extra, units[:1]))
            print(f"{target}: {len(units)} packets, {len(extra)} bytes of extradata")
        for target, (args, ext) in STILLS.items():
            out = temp / f"{target}.{ext}"
            try:
                encode(out, args + ["-frames:v", "1"], True, 1)
            except subprocess.CalledProcessError as err:
                print(f"skip {target}: {err}", file=sys.stderr)
                continue
            write(target, "ffmpeg", frame(0, b"", [out.read_bytes()]))
            print(f"{target}: one picture")
        for target, (args, ext, suffixes) in CONTAINERS.items():
            out = temp / f"{target}.{ext}"
            try:
                mux_both(out, args)
                write(target, f"ffmpeg.{ext}", out.read_bytes())
            except subprocess.CalledProcessError as err:
                print(f"skip ffmpeg {target}: {err}", file=sys.stderr)
            count = 0
            for path in sorted((ROOT.parent / "crates").rglob("*")):
                if path.suffix.lower() in suffixes and path.is_file() and path.stat().st_size <= MAX_REPO_FILE and "target" not in path.parts:
                    write(target, f"repo-{count}{path.suffix.lower()}", path.read_bytes())
                    count += 1
            print(f"{target}: ffmpeg file and {count} repository files")
        webp = [p for p in (ROOT.parent / "crates").rglob("*.webp") if p.stat().st_size <= MAX_REPO_FILE]
        for index, path in enumerate(webp[:16]):
            write("webp", f"repo-{index}", frame(0, b"", [path.read_bytes()]))
        print(f"webp: {len(webp[:16])} repository files")
    run([
        "cargo", "run", "--manifest-path", str(ROOT.parent / "Cargo.toml"), "-p", "cutlass-glb",
        "--features", "test-support", "--example", "fuzz_seeds", "--", str(CORPUS / "glb"),
    ])
    print("glb: files the crate's own builder makes")


if __name__ == "__main__":
    main()
