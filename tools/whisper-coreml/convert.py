"""Whisper large-v3-turbo's encoder as a Core ML model.

Reads OpenAI's safetensors (Hugging Face openai/whisper-large-v3-turbo at
revision 41f01f3fe87f28c78e2fbf8b568835947dd65ed9, the file Cutlass
downloads), builds the encoder as `crates/transcription/src/whisper/encoder.rs`
runs it, converts it to an ML Program in 16-bit floats and compiles it with
`xcrun coremlcompiler`.

Input `mel`: float32 [batch, 3000, 128], the log-mel window frame by frame
as `Mel::window` lays it out. Output `encoded`: float32 [batch, 1500, 1280],
the rows `Encoder::encode` returns.

Run it from a virtual environment holding `requirements.txt`:

    python convert.py --weights .../model.safetensors --out OUT_DIR

It writes OUT_DIR/WhisperEncoder.mlpackage and OUT_DIR/WhisperEncoder.mlmodelc.
"""

import argparse
import hashlib
import pathlib
import subprocess
import sys

import coremltools as ct
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.numpy import load_file
from torch import nn

SHA256 = "542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1"
MELS = 128
WINDOW = 3000
FRAMES = WINDOW // 2
WIDTH = 1280
HEADS = 20
HEAD = WIDTH // HEADS
BLOCKS = 32
NAME = "WhisperEncoder"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Block(nn.Module):
    """A pre-norm block in the layout [batch, frames, width]."""

    def __init__(self, get, name):
        super().__init__()
        self.attention_norm = norm(get, f"{name}.self_attn_layer_norm")
        self.query = linear(get, f"{name}.self_attn.q_proj", True)
        self.key = linear(get, f"{name}.self_attn.k_proj", False)
        self.value = linear(get, f"{name}.self_attn.v_proj", True)
        self.out = linear(get, f"{name}.self_attn.out_proj", True)
        self.feed_norm = norm(get, f"{name}.final_layer_norm")
        self.up = linear(get, f"{name}.fc1", True)
        self.down = linear(get, f"{name}.fc2", True)

    def forward(self, x):
        batch, frames, _ = x.shape
        normed = self.attention_norm(x)

        def heads(t):
            return t.view(batch, frames, HEADS, HEAD).transpose(1, 2)

        # The scale goes on both sides, as OpenAI's model does, so the
        # products stay small in 16-bit floats.
        scale = HEAD ** -0.25
        q = heads(self.query(normed)) * scale
        k = heads(self.key(normed)) * scale
        v = heads(self.value(normed))
        weights = torch.softmax(q @ k.transpose(-1, -2), dim=-1)
        mixed = (weights @ v).transpose(1, 2).reshape(batch, frames, WIDTH)
        x = x + self.out(mixed)
        x = x + self.down(F.gelu(self.up(self.feed_norm(x))))
        return x


def tensor(array):
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))


def norm(get, name):
    layer = nn.LayerNorm(WIDTH, eps=1e-5)
    layer.weight.data = tensor(get(f"{name}.weight"))
    layer.bias.data = tensor(get(f"{name}.bias"))
    return layer


def linear(get, name, bias):
    weight = get(f"{name}.weight")
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=bias)
    layer.weight.data = tensor(weight)
    if bias:
        layer.bias.data = tensor(get(f"{name}.bias"))
    return layer


def conv(get, name, inputs, stride):
    layer = nn.Conv1d(inputs, WIDTH, 3, stride=stride, padding=1)
    layer.weight.data = tensor(get(f"{name}.weight"))
    layer.bias.data = tensor(get(f"{name}.bias"))
    return layer


class AneNorm(nn.Module):
    """A layer norm over the channels of [batch, width, 1, frames]."""

    def __init__(self, get, name):
        super().__init__()
        self.register_buffer("weight", tensor(get(f"{name}.weight")).view(1, WIDTH, 1, 1))
        self.register_buffer("bias", tensor(get(f"{name}.bias")).view(1, WIDTH, 1, 1))

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        centred = x - mean
        variance = (centred * centred).mean(dim=1, keepdim=True)
        return centred * torch.rsqrt(variance + 1e-5) * self.weight + self.bias


def pointwise(get, name, bias):
    """A linear layer as a 1x1 convolution over [batch, width, 1, frames]."""
    weight = get(f"{name}.weight")
    layer = nn.Conv2d(weight.shape[1], weight.shape[0], 1, bias=bias)
    layer.weight.data = tensor(weight).view(weight.shape[0], weight.shape[1], 1, 1)
    if bias:
        layer.bias.data = tensor(get(f"{name}.bias"))
    return layer


class AneBlock(nn.Module):
    """A block in the layout the Neural Engine prefers, [batch, width, 1,
    frames], with each head's attention on its own."""

    def __init__(self, get, name):
        super().__init__()
        self.attention_norm = AneNorm(get, f"{name}.self_attn_layer_norm")
        self.query = pointwise(get, f"{name}.self_attn.q_proj", True)
        self.key = pointwise(get, f"{name}.self_attn.k_proj", False)
        self.value = pointwise(get, f"{name}.self_attn.v_proj", True)
        self.out = pointwise(get, f"{name}.self_attn.out_proj", True)
        self.feed_norm = AneNorm(get, f"{name}.final_layer_norm")
        self.up = pointwise(get, f"{name}.fc1", True)
        self.down = pointwise(get, f"{name}.fc2", True)

    def forward(self, x):
        normed = self.attention_norm(x)
        scale = HEAD ** -0.25
        q = self.query(normed) * scale
        k = self.key(normed) * scale
        v = self.value(normed)
        mixed = []
        for head in range(HEADS):
            part = slice(head * HEAD, (head + 1) * HEAD)
            # [batch, frames(q), 1, frames(k)]
            scores = torch.einsum("bchq,bchk->bkhq", q[:, part], k[:, part])
            weights = torch.softmax(scores, dim=1)
            mixed.append(torch.einsum("bkhq,bchk->bchq", weights, v[:, part]))
        x = x + self.out(torch.cat(mixed, dim=1))
        x = x + self.down(F.gelu(self.up(self.feed_norm(x))))
        return x


class AneEncoder(nn.Module):
    def __init__(self, get):
        super().__init__()
        self.conv1 = conv(get, "model.encoder.conv1", MELS, 1)
        self.conv2 = conv(get, "model.encoder.conv2", WIDTH, 2)
        self.register_buffer(
            "positions",
            tensor(get("model.encoder.embed_positions.weight")).t().contiguous().view(1, WIDTH, 1, FRAMES),
        )
        self.blocks = nn.ModuleList(
            AneBlock(get, f"model.encoder.layers.{at}") for at in range(BLOCKS)
        )
        self.norm = AneNorm(get, "model.encoder.layer_norm")

    def forward(self, mel):
        x = mel.transpose(1, 2)
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = x.unsqueeze(2) + self.positions
        for block in self.blocks:
            x = block(x)
        return self.norm(x).squeeze(2).transpose(1, 2)


class Encoder(nn.Module):
    def __init__(self, get):
        super().__init__()
        self.conv1 = conv(get, "model.encoder.conv1", MELS, 1)
        self.conv2 = conv(get, "model.encoder.conv2", WIDTH, 2)
        self.register_buffer(
            "positions", tensor(get("model.encoder.embed_positions.weight"))
        )
        self.blocks = nn.ModuleList(
            Block(get, f"model.encoder.layers.{at}") for at in range(BLOCKS)
        )
        self.norm = norm(get, "model.encoder.layer_norm")

    def forward(self, mel):
        x = mel.transpose(1, 2)
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = x.transpose(1, 2) + self.positions
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", required=True, type=pathlib.Path)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    parser.add_argument(
        "--batch",
        default="1",
        help="windows per prediction: one number, or several joined by commas "
        "for a model that takes any of them",
    )
    parser.add_argument(
        "--target",
        default="iOS17",
        choices=["iOS17", "iOS18"],
        help="the oldest system the model loads on (macOS 14 or 15 alike)",
    )
    parser.add_argument(
        "--layout",
        default="ane",
        choices=["rows", "ane"],
        help="ane (the shipped model): [batch, width, 1, frames] with each "
        "head on its own, faster on the Neural Engine; rows: [batch, frames, "
        "width] as OpenAI's model, faster on a Mac's GPU",
    )
    parser.add_argument(
        "--no-check-hash", action="store_true", help="skip the SHA-256 check"
    )
    args = parser.parse_args()

    if not args.no_check_hash:
        found = sha256(args.weights)
        if found != SHA256:
            sys.exit(f"{args.weights} is not the pinned file: SHA-256 {found}")
    stored = load_file(str(args.weights))

    def get(name):
        if name not in stored:
            sys.exit(f"{name} is missing from {args.weights}")
        return stored[name].astype(np.float32)

    model = (AneEncoder if args.layout == "ane" else Encoder)(get).eval()
    del stored
    batches = [int(part) for part in args.batch.split(",")]
    example = torch.zeros(batches[0], WINDOW, MELS)
    with torch.no_grad():
        traced = torch.jit.trace(model, example)

    if len(batches) == 1:
        shape = ct.Shape(shape=(batches[0], WINDOW, MELS))
    else:
        shape = ct.EnumeratedShapes(
            shapes=[(b, WINDOW, MELS) for b in batches], default=(batches[0], WINDOW, MELS)
        )
    target = {"iOS17": ct.target.iOS17, "iOS18": ct.target.iOS18}[args.target]
    converted = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[ct.TensorType(name="mel", shape=shape, dtype=np.float32)],
        outputs=[ct.TensorType(name="encoded", dtype=np.float32)],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=target,
    )
    converted.short_description = (
        "Whisper large-v3-turbo's encoder (OpenAI, MIT License), "
        "revision 41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
    )
    converted.license = "MIT"
    converted.author = "OpenAI; converted for Cutlass"
    args.out.mkdir(parents=True, exist_ok=True)
    package = args.out / f"{NAME}.mlpackage"
    converted.save(str(package))
    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", str(package), str(args.out)],
        check=True,
    )
    print(f"wrote {package} and {args.out / (NAME + '.mlmodelc')}")


if __name__ == "__main__":
    main()
