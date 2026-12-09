"""The reference Cutlass's DeepFilterNet3 port is checked against.

Run once with the official implementation, never by the app or a test:

    uv venv --python 3.11 venv
    VIRTUAL_ENV=$PWD/venv uv pip install "deepfilternet==0.5.6" "torch==2.2.2" \
        "torchaudio==2.2.2" "numpy<2"
    venv/bin/python -I reference.py <DeepFilterNet3 folder> <out folder>

`<DeepFilterNet3 folder>` is `models/DeepFilterNet3.zip` from the
author's repository at tag v0.5.6 (commit 978576aa), unzipped: it holds
`config.ini` and `checkpoints/model_120.ckpt.best`.

The input is made from a formula that `crates/audio/src/voice/tests.rs`
repeats sample for sample (a buzzing vowel that comes and goes, with
hum and hiss under it), so only the output is kept:
`dfn3-reference.f32`, 32-bit little-endian floats at 48 kHz, written by
`df.enhance.enhance` with its default padding and no attenuation limit.
"""

import math
import os
import sys

import numpy as np
import torch
from df.enhance import enhance, init_df

RATE = 48_000
SAMPLES = 36_000


def signal() -> np.ndarray:
    """The test input, computed in 64-bit floats in this exact order."""
    out = np.zeros(SAMPLES, dtype=np.float32)
    phase = 0.0
    state = 12345
    for i in range(SAMPLES):
        t = i / RATE
        f0 = 140.0 + 20.0 * math.sin(2.0 * math.pi * 3.0 * t)
        phase += 2.0 * math.pi * f0 / RATE
        voice = 0.0
        for k in range(1, 31):
            f = k * f0
            gain = (
                math.exp(-(((f - 700.0) / 300.0) ** 2))
                + 0.6 * math.exp(-(((f - 1200.0) / 400.0) ** 2))
                + 0.3 * math.exp(-(((f - 2600.0) / 500.0) ** 2))
                + 0.05
            )
            voice += gain / k * math.sin(k * phase)
        envelope = 0.5 * (1.0 - math.cos(2.0 * math.pi * 2.5 * t))
        state = (state * 1664525 + 1013904223) % (1 << 32)
        hiss = 0.05 * (state / 4294967296.0 - 0.5)
        hum = 0.02 * math.sin(2.0 * math.pi * 50.0 * t)
        out[i] = 0.3 * voice * envelope + hiss + hum
    return out


def main() -> None:
    model_dir, out_dir = sys.argv[1], sys.argv[2]
    torch.set_num_threads(1)
    model, state, _ = init_df(model_dir, log_file=None, log_level="ERROR")
    audio = torch.from_numpy(signal()).unsqueeze(0)
    enhanced = enhance(model, state, audio)
    os.makedirs(out_dir, exist_ok=True)
    signal().astype("<f4").tofile(os.path.join(out_dir, "dfn3-input.f32"))
    enhanced.squeeze(0).numpy().astype("<f4").tofile(os.path.join(out_dir, "dfn3-reference.f32"))
    peak = float(enhanced.abs().max())
    print(f"{SAMPLES} samples, output peak {peak:.4f}")


if __name__ == "__main__":
    main()
