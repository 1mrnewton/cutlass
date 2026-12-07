# whisper-coreml

Converts Whisper large-v3-turbo's encoder into a Core ML model, so Apple's devices can run it on the Neural Engine or the GPU through Core ML. `crates/speech` loads the result from `Models/whisper-large-v3-turbo/coreml/WhisperEncoder.mlmodelc` when it is there, checks it against our own encoder once per device, and uses it only when it passes (`crates/speech/src/fast.rs`). Without it Whisper runs on our engine as before.

The converter reads OpenAI's own safetensors (Hugging Face `openai/whisper-large-v3-turbo`, revision `41f01f3fe87f28c78e2fbf8b568835947dd65ed9`, the file Cutlass downloads, SHA-256 checked), builds the encoder in PyTorch as `crates/transcription/src/whisper/encoder.rs` runs it (two convolutions with GELU, learned positions, 32 pre-norm blocks, a last norm), converts it to an ML Program in 16-bit floats with coremltools, and compiles it with `xcrun coremlcompiler`.

The shipped model uses `--layout ane` (the default): inside, the rows are laid out as `[batch, width, 1, frames]`, the linear layers are 1x1 convolutions and each head's attention runs on its own, the layout Apple's Neural Engine prefers. On the iPhone 16 Pro Max it encodes a window in 0.55 s against 0.74 s for `--layout rows` (OpenAI's own layout, `[batch, frames, width]`), on the M5 Pro's Neural Engine in 0.36 s against 0.47 s. `rows` is faster on a Mac's GPU (0.09 s against 0.16 s a window, warm) and is kept for that.

- Input `mel`: float32 `[1, 3000, 128]`, one 30 s log-mel window frame by frame, as `Mel::window` lays it out.
- Output `encoded`: float32 `[1, 1500, 1280]`, the rows our encoder returns.
- Oldest system: iOS 17, macOS 14 (`--target iOS18` for iOS 18 and macOS 15).

Licenses: the weights are OpenAI's under the MIT License. coremltools is BSD-3-Clause, PyTorch BSD-3-Clause, NumPy BSD-3-Clause, safetensors Apache-2.0. Only the converted model ships; the tools stay on the machine that converts.

## Running it

Python 3.12, in a virtual environment outside the repo:

```text
uv venv --python 3.12 /path/to/venv
VIRTUAL_ENV=/path/to/venv uv pip install -r tools/whisper-coreml/requirements.txt
/path/to/venv/bin/python -I tools/whisper-coreml/convert.py \
    --weights /path/to/whisper-large-v3-turbo/model.safetensors --out OUT_DIR
```

It takes about 40 s on the M5 Pro and writes `OUT_DIR/WhisperEncoder.mlpackage` and `OUT_DIR/WhisperEncoder.mlmodelc`. Copy the `.mlmodelc` folder to `Models/whisper-large-v3-turbo/coreml/` in the Cutlass folder (on an iPhone, into the app container with `xcrun devicectl device copy to`).

The 7 Dec 2026 build (the one pinned in `crates/speech/src/model.rs`, `WHISPER_COREML_FILES`) is 1,277,672,513 bytes (1.28 GB) in five files; the weights are 16-bit floats, twice the size of our engine's bytes. The `.mlpackage` is about the same size and is not needed once compiled.

| File | Bytes | SHA-256 |
| --- | --- | --- |
| `analytics/coremldata.bin` | 243 | `9b39fbaeed1f8f8eceb1a8adddf013952833b28f0e931a744b01a15041f05854` |
| `coremldata.bin` | 516 | `d3037e95f6184863fdab2d22a9f741f3e916059e68a516b3bf7759289a2249bb` |
| `metadata.json` | 2,220 | `201fab20e3befe338aec1f76be52303f24a13f2abdd5f1d975b11b6c55fa9cc1` |
| `model.mil` | 3,695,134 | `7d33b82c780a03ce6cd3245eb35cee0e84aa27b97c594dec1acbbdf3085d420c` |
| `weights/weight.bin` | 1,273,974,400 | `4e8bcac548d96346230de78ee0333a58b1c40fee18b92bdb01ca184aaa8e6b13` |

Converting again gives the same `weight.bin`, `model.mil` and `metadata.json`; the two `coremldata.bin` files come out different from each run of the compiler, so the pins name this build, not every build.

`--batch 2` (or `1,2` for a model that takes either) makes a model that encodes several windows in one prediction. It is not used: Whisper's next window starts where the last one's words end, so windows are not known ahead, and on the M5 Pro two windows in one prediction were no faster on the GPU (0.172 s for two against 0.09 s for one) and three times slower on the Neural Engine (2.86 s against 0.47 s).

## Precision

Core ML runs the model in 16-bit floats. Its rows land as far from ours as our own encoders land from each other: on 60 s of English, against our encoder in 32-bit floats on the CPU, our bytes on the CPU are 0.20 apart (relative length of the difference), our Metal encoder 0.09, Core ML on the Neural Engine 0.12, on its CPU 0.12 and on the M5 Pro's GPU 0.02. On the iPhone 16 Pro Max's GPU, Core ML gave rows that are not finite; the check refuses it there. A few rows differ in direction in every one of them, so the check uses the relative length, not the worst row.

Carrying the residual rows at a power-of-two fraction of their size (to keep a layer norm's squares inside 16 bits, as one channel reaches about 265 from block 20 on) was tried and made the Neural Engine's rows worse, so the model keeps OpenAI's arithmetic.

## Tests

`tests/fixtures/affine.mlmodelc` in `crates/platform-apple` was made with the same coremltools: a model of `y = 2 x + 1` over a float input `x` of shape `[2, 3]`, compiled with `xcrun coremlcompiler`.
