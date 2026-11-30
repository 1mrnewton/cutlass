# ml-bench

Times Cutlass's own inference kernels on the Parakeet speech encoder (the
"speech spike" below), on the CPU in 32-bit floats and with 8-bit weights,
and the app's recognizer by stage on the CPU and the GPU. It runs on a Mac
from a shell and on an iPhone inside the small `ios/` app.

This crate is its own Cargo workspace, so a bench stays out of the editor's
build, its lockfile, and `cargo test --workspace`.

**History.** Until 30 Nov 2026 this bench also ran two other Rust engines,
candle and burn: MobileSAM (click-to-select segmentation) on both, and
reference speech encoders on both. Cutlass removed candle and burn, and
their code here went with them; the commands that made those numbers are
in git history before that date. Their findings are kept below as a record,
because the rest of the repository cites them (the vision crate's GPU
check, for one).

## Run it

The speech commands are under `speech`:

```bash
cargo run --release -- speech prepare --ckpt model_weights.ckpt
```

```bash
cargo run --release -- speech bench --runs 5
```

| Command | What it does |
| --- | --- |
| `speech prepare --ckpt PATH` | Writes the encoder's tensors from the `.nemo`'s checkpoint to `models/parakeet-encoder.safetensors` (2.4 GB) |
| `speech bench` | One pass of the encoder over made-up mel frames on each `--engine`: `ours` (floats), `ours8` (8-bit weights), or both (the default, `ours,ours8`). The first engine is the reference the others are compared with |
| `speech words --audio FILE --nemo DIR` | Mac only. Real speech through the app's recognizer with its encoder swapped; counts the words that change from the first engine. Engines: `cutlass`, `cutlass8` (the app's own), `ours`, `ours8` |
| `speech pack --nemo DIR` / `speech load --nemo DIR` | Mac only. Writes the app's packed 8-bit weights, or times one load of `cutlass` or `cutlass8` |
| `speech stages --audio FILE --nemo DIR` | Mac and iPhone. The app's recognizer timed by stage, on `cutlass8` (CPU, bytes) or `cutlassgpu` (GPU); `--engine phone` runs both |
| `speech gpu` | Mac and iPhone. Each GPU encoder operation at the shapes of 30 s of speech, timed alone |

`--engine` takes one name or several joined by commas. Other flags:
`--runs N`, `--seconds N` (default 30), `--layers N` (of 24),
`--threads N`, `--start SECONDS` (for `words`), `--models DIR` and `--out DIR`
(default `models` and `out`). Reports are printed; `bench` and `words` also write JSON under
`--out`.

The checkpoint for `prepare` is `model_weights.ckpt` from the `.nemo`
archive, which is a plain tar:
`tar -xf parakeet-unified-en-0.6b.nemo ./model_weights.ckpt`. `prepare`
reads it with `cutlass-ml`'s weight reader.

### On an iPhone

You need Xcode, `xcodegen`, and the Rust `aarch64-apple-ios` target. Build
the library, then the app:

```bash
cargo build --release --target aarch64-apple-ios --lib
```

```bash
cd ios && xcodegen && xcodebuild -project MLBench.xcodeproj -scheme MLBench -configuration Release -destination 'generic/platform=iOS' -derivedDataPath build -allowProvisioningUpdates build
```

The app bundles no models. Copy `parakeet-encoder.safetensors` (and, for
`stages`, the model folder and a 16 kHz WAV) into the app's `Documents/`
with `xcrun devicectl device copy to`, then launch it with `ML_BENCH_SPEECH`
set to the flags, for example `--layers 8 --runs 3`, or
`stages --engine phone --nemo parakeet --audio speech.wav`. Paths in the
flags are read from `Documents/`. With `ML_BENCH_SPEECH` unset it runs
`speech bench` with its defaults. Reports go to the console, and `bench` also writes one to
`Documents/speech/`.

### On Android

Build with the Android NDK and `cargo-ndk`
(`cargo ndk -t arm64-v8a --platform 26 build --release`), push the binary
and `models/parakeet-encoder.safetensors` with `adb push`, and run
`./ml-bench speech bench` in `adb shell`. Only `prepare` and `bench` exist
off Apple devices.

## MobileSAM's files

`scripts/fetch.sh` downloads MobileSAM's ONNX files into `models/`, checks
their hashes, and cuts the decoder down to its low-res masks (it needs
Python with the `onnx` package, or `uv`). `tools/vision-models` reads them.
`scripts/reference.py` runs MobileSAM under onnxruntime on one frame and one
click and saves the answer the vision crate's tests check against:

```bash
python -I scripts/reference.py models frame.png 1010 650 out/ref.safetensors
```

## Historical: MobileSAM on candle and burn (engines removed)

These were measured in November 2026 with code that no longer exists here.
MobileSAM runs in two steps: **encode** reads the whole frame once (the slow
part), and **decode** turns one click into masks. candle ran the model code
in `candle-transformers`; burn ran Rust code that `burn-onnx` wrote from the
ONNX files at build time. The bench checked both against onnxruntime, then
timed them. The cargo features named below (`metal`, `vulkan`, `wgpu`,
`ios`, `cache`) chose those engines' GPU backends and are gone too.

### Findings on an M5 Pro Mac (macOS, Rust 1.99.1)

Two 1080p frames from `../local-files`, one landscape and one portrait, one
click each. Times are the median of 10 encodes and 30 clicks, after a first
warm-up run. The two frames gave the same times to within 10%.

| Engine | Encode a frame | One click | First run of the process |
| --- | --- | --- | --- |
| candle, CPU | 1,050 ms | 34 ms | about 1.1 s |
| burn, CPU (flex) | 1,750 ms | 80 ms | about 1.8 s |
| candle, Metal | 452 ms | 19 ms | up to 8 s |
| burn, wgpu on Metal | **48 ms** | **5.5 ms** | **about 35 s every launch**; about 4 s with `cache` |

Masks:

- burn matched onnxruntime to within 0.000004, and its masks were the same
  pixels.
- candle drifted up to 0.0016 in the frame encoding. Its masks overlapped
  onnxruntime's by 99.7% or more, and it picked the same best mask both
  times.

What this shows:

1. **burn imported both ONNX files with no changes.** That includes the
   decoder's prompt handling, which has some awkward steps. The CPU numbers
   don't depend on that conversion, and the GPU numbers do.
2. **On the GPU, burn is about 10 times faster** than candle on Metal.
   candle's Metal backend is only about twice as fast as its own CPU.
3. **On the CPU, candle is faster**: 1.7 times for encode and 2.3 times per
   click.
4. **burn's warm-up is the catch.** Each launch compiles its GPU kernels.
   Lowering the autotune level (`CUBECL_AUTOTUNE_LEVEL=minimal`) still took
   28 s, and turning fusion off still took 29 s. Only the `cache` feature
   brings it down to about 4 s, and it needs `turso`, which builds C code
   (`aegis`, `simsimd`) that the repo's `deny.toml` does not allow. Without
   `cache`, burn builds no C code. The cache writes to `target/environment/`
   here; in an app it would be pointed at Cutlass's `Cache/` folder.
5. **burn's generated code `unwrap`s and `panic!`s** on bad weights and on
   shapes it does not expect. The editor's own crates may not do that.
6. Not measured yet: a Windows laptop with integrated graphics. The Windows
   build compiles from a Mac without `cache`. With `cache`, its build script
   needs a Windows resource compiler.

### Findings on a Galaxy Note10+ (Snapdragon 855, Adreno 640, Android 12)

A 2019 flagship, about as fast as a mid-range phone today. The same two
frames and clicks as on the Mac. Times are the median of 3 to 5 encodes and
10 to 20 clicks.

| Engine | Encode a frame | One click |
| --- | --- | --- |
| candle, CPU | 15.5 s to 24.8 s (it varied between runs) | 0.80 to 0.85 s |
| burn, CPU (flex) | **11.3 s** (steady) | **0.52 s** |
| burn, GPU | did not run | did not run |

Both engines' masks matched onnxruntime here as well. burn's matched
exactly, and candle's overlapped by 99.7% or more and picked the same best
mask.

What this shows:

1. **On this phone's CPU, burn beats candle**: about 1.4 to 2.2 times faster
   to encode, and 1.6 times faster per click. That is the reverse of the Mac.
2. **Neither is fast enough on the CPU** for a click-to-mask preview: about
   11 seconds per frame before the first mask.
3. **burn could not use this phone's GPU.** It hit three failures:
   - The `vulkan` path aborts the process. The driver lacks
     `buffer_device_address`, a Vulkan 1.2 feature, and burn panics inside a
     function that cannot unwind instead of returning an error.
   - The `wgpu` path then refused the generated code's 64-bit shape integers
     (no `SHADER_INT64`). The `wgpu` build narrows them to 32 bits to get past
     this.
   - Even then, Qualcomm's shader compiler failed on one of burn's kernels
     (`AdrenoVK: Failed to link shaders`, an internal assertion), and the
     device was lost.

   The last failure is a driver bug, so this phone has no GPU route for burn
   without changes inside burn. Newer Adreno drivers may behave differently;
   this was not tested.
4. candle has no Android GPU backend at all, so on Android it is CPU only
   either way.

### Findings on an iPhone 16 Pro Max (A18 Pro, iOS)

The same landscape frame and click as on the Mac. Times are the median of 10
encodes and 30 clicks.

| Engine | Encode a frame | One click | Masks |
| --- | --- | --- | --- |
| candle, CPU | 1,653 ms | 70 ms | correct |
| burn, CPU (flex) | 2,547 ms | 106 ms | correct |
| candle, Metal | 2,021 ms | 100 ms | correct |
| burn, wgpu (WGSL) on Metal | **878 ms** | **35 ms** | **wrong** |

What this shows:

1. **The CPU works for both**, at about 1.7 to 2.5 s a frame. candle is
   faster here, as on the Mac.
2. **candle's Metal backend is slower than its own CPU** on this phone.
3. **burn's GPU path is fast but gives wrong masks.** burn's Metal compiler
   only runs on macOS, and its automatic mode looks for Vulkan on iOS, so the
   `ios` feature uses the portable WGSL compiler with the Metal API pinned.
   On that path the frame encoding matches onnxruntime (to 0.000003), but the
   decoder's masks overlap onnxruntime's by under 6%, and its scores are
   about 0.35 where they should be about 0.98. Keeping the shape integers in
   32 bits did not fix it. The bug is in burn's WGSL kernels for something
   in the decoder; it was not narrowed further.
4. **burn's warm-up is about 28 s for the first encode and 13 to 29 s for the
   first click**, on every launch, without `cache`.

## The speech spike: our own kernels against candle and burn

The candle and burn columns below were measured with reference encoders on
those engines (`src/speech/candle_ref.rs` and `burn_ref.rs`), which were
removed with the engines on 30 Nov 2026. `ours` and `ours8` still run.

Added 29 Nov 2026, to answer one question before Cutlass builds its own
inference engine: can hand-written CPU kernels clearly beat the engines we
already have? The test is one pass of the Parakeet encoder (24 FastConformer
blocks, 0.6B parameters) over 30 seconds of audio, on the same weights and
the same input, on three engines:

- **ours**: `src/speech/kernels.rs` and `ours.rs`. A packed, blocked matrix
  multiply with a NEON micro-kernel (8 by 12 tile, 24 fused multiply-adds a
  step) and a scalar twin that agrees with it to the bit, a branch-free
  `exp` for the activations, and rayon for threads. The one `unsafe` is the
  call into the NEON kernel, as in `crates/simd`.
- **candle**: the encoder code transcription runs today, copied from
  `crates/transcription`.
- **burn**: the same graph on burn's CPU backend (`flex`).

The numbers were made with `speech bench` as described under "Run it",
then with `--engine all` (candle, ours and burn). The input is made-up mel
frames shaped like normalized log-mel, not real audio: the weights are
real, the sound is not.

### Findings on the Mac (Apple M5 Pro, 6 + 12 cores)

Median of 3 to 7 passes, in milliseconds. All three give the same output:
ours is within 0.000003 of candle and burn within 0.000005, on values up to
2.9.

| Threads | candle | burn (flex, with `rayon` and `simd`) | ours |
| --- | --- | --- | --- |
| 1 | 5,253 | 5,037 | 5,323 |
| 6 | 1,389 | 1,255 | 1,228 |
| 18 | 1,478 | 828 | 689 |

What this shows:

1. **On one thread the three are the same speed**, within 6%. A profile of
   ours has 90% of the time inside the multiply's micro-kernel, which runs
   at about 70% of what the core can do in 32-bit floats at all. candle and
   burn both use the `gemm` crate, which is as good. There is no large win
   left in 32-bit float kernels on the CPU.
2. **With every core, ours is 1.2 times faster than burn and 2.1 times
   faster than candle.** That comes from how the work is split across
   threads (a linear layer over a few hundred frames is split by columns,
   so each thread reads its own part of the weight), not from the kernel.
3. **burn's CPU backend was running without threads and without SIMD.**
   This bench, and `crates/vision`, enabled `burn` with
   `["std", "flex", "fusion", "autotune"]`. burn-flex's `rayon` and `simd`
   features are off in that list. With them off this pass took 5,046 ms on
   18 threads; with them on, 828 ms. The MobileSAM CPU numbers above were
   measured with them off, so "candle is faster than burn on the CPU" there
   needs measuring again, and the phones' MobileSAM numbers too.
4. For scale only, whisper.cpp (Homebrew build, Accelerate, `-ng`) takes
   26.6 s on one thread and 4.0 s on 18 for the Whisper large-v3-turbo
   encoder over the same 30 seconds. That is a different and heavier model
   (1,500 frames of 1,280 values through 32 layers), so it does not rank
   the engines; it says Whisper turbo costs about five times what Parakeet
   does on a CPU.

### Findings on the phones

The same pass, the same weights, all 24 layers. Median of 2 to 5 passes, in
seconds. The outputs match candle's to 0.000008 on both phones.

**Galaxy Note10+** (Snapdragon 855, Android 12; battery at 43 °C through
the runs, so the phone was probably holding its clocks down):

| Threads | candle | burn | ours |
| --- | --- | --- | --- |
| 8 (all cores) | 25.3 | 22.1 | 11.2 |

Shorter runs over 4 of the 24 layers, to see how each engine scales:

| Threads | candle | burn | ours |
| --- | --- | --- | --- |
| 1 | 11.4 | 6.3 | 7.1 |
| 4 | 6.6 | 5.8 | 3.6 |
| 7 | 5.9 | 4.7 | 2.6, then 2.2 with the finer split |

**iPhone 16 Pro Max** (A18 Pro):

| Threads | candle | burn | ours |
| --- | --- | --- | --- |
| 1 | 7.56 | 7.84 | 8.27 (best 7.61) |
| 2 | 5.45 | 5.32 | 5.04 |
| 6 (all cores) | 3.29 | 3.06 | 2.81 |

What this shows:

1. **On the Note10+ with every core, ours is twice as fast as burn** and
   2.3 times as fast as candle. On one thread burn is 12% ahead of ours.
   burn and candle gain little from more threads on this phone (burn: 6.3 s
   to 4.7 s from one thread to seven) and ours gains a lot (7.1 s to 2.2 s).
   Each of their threads reads the whole weight, and this phone's memory is
   slow; ours gives each thread its own part of the weight.
2. **Mixed fast and slow cores need small pieces of work.** Cutting each
   thread's share into four, so a fast core can take what a slow core has
   not started, took 9% off on the Note10+. It is now the default
   (`ML_SPLIT`). Changing the cache block sizes (`ML_KC`, `ML_NC`) changed
   nothing on one thread.
3. **On the iPhone the three are close**, as on the Mac: ours is 1.09 times
   faster than burn with all six cores, and level on one.
4. **Half a minute of speech takes 11 s on the Note10+ and 2.8 s on the
   iPhone**, for the encoder alone, in 32-bit floats. That is faster than
   the speech itself but slow for a long video on the older phone.
5. Loading had to change for the iPhone: reading the whole 2.4 GB file and
   then building tensors from it got the app killed for memory. The bench
   now reads one tensor at a time from the file.
6. Not done: the Android build has no single-instruction vector load (its
   target does not turn on the AES extension the trick needs), pinning to
   the Note10+'s one prime core was refused, and nothing was run on a cool
   phone.

What it means for the engine plan: our own 32-bit float kernel is no faster
than the `gemm` crate burn and candle use, so on Apple chips there is little
to win. How the work is split across threads is where ours wins, and on the
older Android phone that is worth a factor of two. A further CPU win has to
come from doing less work per value: 8-bit weights with the dot-product
instructions (`sdot` compiles on stable Rust, and the Note10+ reports
`asimddp`), which would also cut the 2.4 GB of weights to about 0.6 GB.

### 8-bit weights (29 Nov)

`--engine ours8` runs the same encoder with every weight that goes through
the matrix multiply held as signed bytes: the linear layers of the
feed-forward and attention parts, the two 1 by 1 convolutions of each
block, and the subsampling's pointwise convolutions and output layer. The
attention products between two inputs, the depthwise convolutions and the
first convolution stay in 32-bit floats. Each output column of a weight has
its own scale, set when the weight is loaded. Each input row is turned to
bytes on every call by its own largest value. The sums are exact 32-bit
integers on the dot-product instruction (`sdot`): 24 per tile for four
inner steps, where the float kernel takes 24 for one. The kernel is in
`src/speech/kernels8.rs`, with a scalar twin that gives the same integers,
and a run-time check for the instruction, which is not part of Android's
64-bit ARM baseline. `--engine bytes` ran candle, ours and ours8; today
the default `ours,ours8` measures the 8-bit engine against the float one.

One pass over 30 s, all 24 layers, median in milliseconds:

| Device | Threads | candle | ours (float) | ours8 | ours8 against candle |
| --- | --- | --- | --- | --- | --- |
| Mac M5 Pro | 1 | 5,301 | 5,323 | 1,813 | 2.9 times |
| Mac M5 Pro | 6 | 1,352 | 1,158 | 487 | 2.8 times |
| Mac M5 Pro | 18 | 1,513 | 708 | 408 | 3.7 times |
| iPhone 16 Pro Max | 1 | 7,387 | 7,460 | 2,602 | 2.8 times |
| iPhone 16 Pro Max | 2 | 5,081 | 4,872 | 1,633 | 3.1 times |
| iPhone 16 Pro Max | 6 | 3,182 | 2,509 | 985 | 3.2 times |
| Galaxy Note10+ | 7 | 25,359 | 12,499 | 8,148 to 8,349 | 3.1 times |

The Note10+ ran at a battery temperature of 43 °C, so its numbers are those
of a warm phone. On it the 8-bit pass is 1.5 times the float one, against
2.4 to 2.9 times on the Apple chips. Why the gain is smaller there was not
measured.

**The output moves.** Against candle the mean difference is 0.002 and the
largest 0.14, on values up to 2.9. The float engine's largest difference is
0.000003.

**The words barely move.** `speech words` (Mac only) puts real speech
through the app's recognizer, with its own log-mel front end and RNN-T
search, and swaps the encoder; `ParakeetUnified::recognize_with_encoder` is
the hook. Three English recordings from YouTube, five to ten minutes each:

| Recording | Words | ours (float) differs | ours8 differs |
| --- | --- | --- | --- |
| A Fireship video on open source tools, 5 min | 1,079 | 0 | 4 |
| A Better Stack video on a database client, 5 min | 873 | 0 | 8 |
| A video on a Gemini release, 10 min | 1,591 | 0 | 5 |

That is 17 of 3,543 words, 0.5%. Eleven are only a comma, a full stop or a
capital letter. Six are a different word: "core" to "horse", "and" to "in",
"Sol" to "Seoul", "Suite" to "Sui", and "real world" to "real-world". There
is no human transcript for these, so this counts changes, not errors: it
does not say which of the two is right. A fourth clip that is not in
English, which this English model can only guess at, changed in 13 of its
72 words.

Not done: the weights are still read as floats and turned to bytes at load
(9 s on the Note10+), so the file is still 2.4 GB and memory use was not
measured; the count above has no noisy, accented or quiet speech in it; and
nothing was run on x86.

What it means for the engine plan: 8-bit weights are the CPU win that the
float kernel was not. The encoder for half a minute of speech takes 1 s on
the iPhone and 8 s on the Note10+, about three times faster than candle on
every device tried, for half a word in a hundred changed on clean speech.


### Weights kept as bytes (29 Nov)

The app now writes its own weights file from the `.nemo` once
(`ParakeetUnified::pack`, a safetensors file with the encoder's weights as
`I8` and a scale per output) and loads from it. `speech pack --nemo DIR`
writes it; `speech load --nemo DIR --engine cutlass|cutlass8` times one load
(`cutlass8` reads the packed file when the folder has one). Mac, M5 Pro,
peak memory from `/usr/bin/time -l`, one process per row:

| Load | File read | Seconds | Peak memory |
| --- | --- | --- | --- |
| floats from the `.nemo` | 2,474 MB | 0.53 | 2,956 MB |
| bytes made from the `.nemo` | 2,474 MB | 0.47 | 978 MB |
| bytes from the packed file | 650 MB | 0.17 | 744 MB |

Packing takes 1.3 s. The words are the same either way: a test compares
every word and time from the packed file with bytes made from the `.nemo`,
and `speech words` still gives 0 of 1,073 changed in floats and 3 in bytes
on the Fireship recording. Not measured on a phone.

## Licenses

- MobileSAM's code and weights are Apache-2.0.
- The ONNX files from `Acly/MobileSAM` are MIT.
