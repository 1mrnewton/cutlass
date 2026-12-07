# whisper-coreml

Converts Whisper large-v3-turbo's encoder into a Core ML model, so Apple's devices can run it on the Neural Engine or the GPU through Core ML. `crates/speech` loads the result from `Models/whisper-large-v3-turbo/coreml/WhisperEncoder.mlmodelc` when it is there, checks it against our own encoder once per device, and uses it only when it passes (`crates/speech/src/fast.rs`). Without it Whisper runs on our engine as before.

The converter reads OpenAI's own safetensors (Hugging Face `openai/whisper-large-v3-turbo`, revision `41f01f3fe87f28c78e2fbf8b568835947dd65ed9`, the file Cutlass downloads, SHA-256 checked), builds the encoder in PyTorch as `crates/transcription/src/whisper/encoder.rs` runs it (two convolutions with GELU, learned positions, 32 pre-norm blocks, a last norm), converts it to an ML Program in 16-bit floats with coremltools, and compiles it with `xcrun coremlcompiler`.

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

The 7 Dec 2026 build is 1,274,348,866 bytes (1.27 GB) in five files; the weights are 16-bit floats, twice the size of our engine's bytes. The `.mlpackage` is about the same size and is not needed once compiled.

| File | Bytes | SHA-256 |
| --- | --- | --- |
| `analytics/coremldata.bin` | 243 | `e2c2da9b86b0ae8a678efb6d2d9c46780398d156e2cab19cc1c01303afce264c` |
| `coremldata.bin` | 516 | `b921797bebf8d718fc809cd7811e17f0b5eddee65e1bf688543421bfedaf8463` |
| `metadata.json` | 2,089 | `98a20b738715989ccae685bd83c74c3dae67a5c7a96d92401cf1f1c89137abfc` |
| `model.mil` | 374,242 | `8d6d7bc1067f4d8d91da83dc6c6b8ab84a34572519e18a5fc5f1b79222f4f13c` |
| `weights/weight.bin` | 1,273,971,776 | `e77bb855473f07c5e56a2343dcf1f3af9c80b6e61ce4247268d67f929e47a1c8` |

`--batch 2` (or `1,2` for a model that takes either) makes a model that encodes several windows in one prediction. It is not used: Whisper's next window starts where the last one's words end, so windows are not known ahead, and on the M5 Pro two windows in one prediction were no faster on the GPU (0.172 s for two against 0.09 s for one) and three times slower on the Neural Engine (2.86 s against 0.47 s).

## Precision

Core ML runs the model in 16-bit floats. Its rows land as far from ours as our own encoders land from each other: on 60 s of English, against our encoder in 32-bit floats on the CPU, our bytes on the CPU are 0.20 apart (relative length of the difference), our Metal encoder 0.09, Core ML on the Neural Engine 0.12 and on the GPU 0.02. A few rows differ in direction in every one of them, so the check uses the relative length, not the worst row.

Carrying the residual rows at a power-of-two fraction of their size (to keep a layer norm's squares inside 16 bits, as one channel reaches about 265 from block 20 on) was tried and made the Neural Engine's rows worse, so the model keeps OpenAI's arithmetic.

## Tests

`tests/fixtures/affine.mlmodelc` in `crates/platform-apple` was made with the same coremltools: a model of `y = 2 x + 1` over a float input `x` of shape `[2, 3]`, compiled with `xcrun coremlcompiler`.
