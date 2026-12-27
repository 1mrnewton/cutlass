<p align="center">
  <img src="assets/app-icon.PNG" alt="Cutlass" width="112">
</p>

<h1 align="center">Cutlass</h1>

<p align="center">
  <b>A free, open-source video editor with an assistant you can talk to.</b><br>
  For macOS, Windows, Linux, iPhone, iPad and Android.
</p>

<p align="center">
  <a href="https://github.com/1mrnewton/cutlass/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/1mrnewton/cutlass?style=flat-square&label=release"></a>
  <a href="https://github.com/1mrnewton/cutlass/actions/workflows/ci.yml"><img alt="Build status" src="https://img.shields.io/github/actions/workflow/status/1mrnewton/cutlass/ci.yml?branch=main&style=flat-square&label=build"></a>
  <a href="#license"><img alt="License: MIT or Apache-2.0" src="https://img.shields.io/badge/license-MIT%20%7C%20Apache--2.0-blue?style=flat-square"></a>
  <a href="https://cutlass.sh/discord"><img alt="Chat on Discord" src="https://img.shields.io/badge/chat-Discord-5865F2?style=flat-square&logo=discord&logoColor=white"></a>
</p>

<p align="center">
  <a href="#download">Download</a> ·
  <a href="#what-you-can-do">Features</a> ·
  <a href="#the-assistant">Assistant</a> ·
  <a href="#formats">Formats</a> ·
  <a href="#build-from-source">Build</a> ·
  <a href="#not-here-yet">Not here yet</a> ·
  <a href="https://cutlass.sh">Website</a>
</p>

**English** · [简体中文](docs/readme/README.zh-CN.md) · [繁體中文](docs/readme/README.zh-TW.md) · [日本語](docs/readme/README.ja.md) · [한국어](docs/readme/README.ko.md) · [Español](docs/readme/README.es.md) · [Português](docs/readme/README.pt-BR.md) · [Français](docs/readme/README.fr.md) · [Deutsch](docs/readme/README.de.md) · [Italiano](docs/readme/README.it.md) · [Русский](docs/readme/README.ru.md) · [العربية](docs/readme/README.ar.md) · [हिन्दी](docs/readme/README.hi.md) · [Bahasa Indonesia](docs/readme/README.id.md)

Cutlass is a timeline video editor. Bring in footage, sound and pictures, cut them on tracks, add text, effects and color, and export a finished video. You can do every step by hand, or describe the edit in plain language and let the assistant make it on the timeline, where you can change it or undo it.

It is free. There is no account, no watermark and no upload. Your footage stays on your disk, and the tools that use machine learning run on your own device.

Under the editor, the codecs are our own. H.264, HEVC, AV1, ProRes, AAC, Opus and the rest are written in Rust in this repository. Cutlass does not bundle FFmpeg.

<p align="center">
  <img src="assets/screenshots/mac-editor.webp" alt="The Cutlass editor on a Mac: effects on the left, the video in the middle, text settings on the right and the timeline below" width="100%">
</p>

<p align="center">
  <img src="assets/screenshots/iphone-home.webp" alt="Cutlass on an iPhone: recent projects above a grid of clips to start from" width="24%">
  <img src="assets/screenshots/iphone-editor.webp" alt="The iPhone editor with video, sound, text and effects on the timeline" width="24%">
  <img src="assets/screenshots/iphone-effects.webp" alt="Choosing a video effect on the iPhone" width="24%">
  <img src="assets/screenshots/iphone-backgrounds.webp" alt="A drawn daisy background behind a clip on the iPhone" width="24%">
</p>

## Download

| System | File |
| --- | --- |
| macOS 11 or later, Apple silicon | [Cutlass-aarch64.dmg](https://github.com/1mrnewton/cutlass/releases/latest/download/Cutlass-aarch64.dmg) |
| macOS 11 or later, Intel | [Cutlass-x86_64.dmg](https://github.com/1mrnewton/cutlass/releases/latest/download/Cutlass-x86_64.dmg) |
| Windows, x64 | [Cutlass-x86_64-setup.exe](https://github.com/1mrnewton/cutlass/releases/latest/download/Cutlass-x86_64-setup.exe) |
| Windows, Arm | [Cutlass-aarch64-setup.exe](https://github.com/1mrnewton/cutlass/releases/latest/download/Cutlass-aarch64-setup.exe) |
| Linux, x86_64 | [Cutlass-x86_64.AppImage](https://github.com/1mrnewton/cutlass/releases/latest/download/Cutlass-x86_64.AppImage) |
| iPhone, iPad (iOS 17 or later) | [App Store](https://apps.apple.com/app/id6835591495) |
| Android 9 or later | [Google Play](https://play.google.com/store/apps/details?id=com.scytheralpha.cutlassapp), or [Cutlass.apk](https://github.com/1mrnewton/cutlass/releases/latest/download/Cutlass.apk) |

Every file has a `.sha256` checksum beside it on the [releases](https://github.com/1mrnewton/cutlass/releases) page. Once installed, the desktop app checks for a newer release itself: **Check for updates…** in the menu.

The Mac builds are signed and notarized by Apple and open like any other app. The others take one more step the first time:

- **Windows:** the installer is not signed yet. If SmartScreen stops it, choose **More info** › **Run anyway**.
- **Linux:** make the file executable with `chmod +x Cutlass-x86_64.AppImage`, then run it.

## What you can do

**Cut on a timeline.** Video, audio and text tracks. Split, trim, close gaps, freeze a frame, reverse, mirror, rotate and crop. Group clips, or fold them into a compound clip and open it later; a frameless compound draws its clips straight onto the canvas. Line up several cameras by their sound into one multi-camera clip, switch between them while it plays, and keep one sound under every cut. Replace a clip and keep its edits, or copy one clip's attributes onto another. Heavy footage can be cut through a proxy. Undo and redo are kept with the project, so they still work after you close it and open it again.

**Speed and motion.** Set a constant speed, or pick a speed curve and reshape it by dragging its points. Animate a clip with keyframes, and move or delete several keyframes at once. In, out and combo animations are ready to apply. Put clips in 3D space with a camera that moves and orbits, give them thickness, bend and wave, and add move blur to anything that moves.

**Color.** Basic adjustments, HSL, curves and color wheels. Load a `.cube` LUT and keep skin tones natural under it. 200 filters, and adjustment layers on the timeline.

**Effects and transitions.** 294 effects, among them particles, fireworks, confetti and patterns, 229 transitions and 13 blend modes. Mask a clip with a line, a mirror, a circle, a rectangle, a heart, a star, text, or a shape you draw with the pen or the brush, and combine several masks. Use one clip as a track matte for another. Key out a green screen, or click an object to cut it out.

**Text, captions and stickers.** Text with fonts, stroke, shadow, gradients, background, bubbles and effects, OpenType features, and colors for single letters, animated in, out or in a loop. Captions are heard from the clip on your device, in English with Parakeet or in 100 languages with Whisper, then edited as a list: retype a line, find and replace, pick a template, style single words, translate the captions into another language with the assistant's model, and export the result as an SRT file. Stickers, shapes and pen or brush drawings sit on the timeline like any other clip, and more sticker sets download from inside the app.

**Tracking.** Text, stickers, shapes and overlays can follow a face, a body, a hand or an area you pick, and a clip's mask can follow its subject. Camera tracking holds a subject still in the frame.

**Picture tools that run on your device.** Remove the background, AI remove an object, stabilize, remove flicker, enhance quality, reduce image noise, optical flow for smooth slow motion, relight, auto reframe and motion blur. Retouch a face: smooth and even the skin, whiten, and clear blemishes, dark circles, wrinkles and smile lines. The models download once, from Cutlass's own mirror or their authors, and your footage is never sent anywhere.

**Sound and voice.** Volume and fades, extract the audio from a video, sync video and audio by their sound, and mark the beat. Reduce noise, enhance a voice, isolate a voice from what is behind it, and normalize a clip's loudness. The voice changer has 21 voice filters and 14 characters. Text to speech reads a text or caption clip aloud in one of 15 English voices, American or British, and places the sound under it. All of it runs on your device.

**Export.** MP4, MOV, MKV, WebM, AVI or MPEG-TS, the whole timeline, a range, or the selected clips. Sound on its own, a GIF, an animated WebP, or a single frame as PNG, JPEG or WebP. A limiter is on by default, and you can set a loudness target. On macOS and Windows the system's hardware codecs do the work when they can, and switches in Settings turn them off.

## The assistant

Say what you want, and the assistant edits the open project with the same requests the timeline sends. Each change it makes is one undo step, and **Undo turn** in its panel takes back everything a turn did in one click.

- **It runs on your machine.** By default the assistant talks to a model runner on your own computer, such as [Ollama](https://ollama.com), the llama.cpp server or LM Studio. Set the address and the model in Settings › Assistant. The prompt does not leave your computer on this path.
- **Or on a cloud model, with your own key.** Turn on **Cloud model** in Settings › Assistant and paste a key for Claude or for any chat-completions service. Messages then go to that service, and the app says so where you turn it on.
- **It asks first.** Anything that would send data off the machine waits for you to allow it.
- **It looks at its work.** The assistant can ask for the frame at a time as a small picture, so it checks where a title sits or whether an effect shows instead of guessing. The model needs to take pictures; one that does not is told there was a picture and carries on.
- **It has skills.** Captions, removing pauses, motion graphics, a product demo, project setup and a multi-camera edit ship with the app, and it can call tools from the MCP servers you add.
- **Other agents can drive Cutlass too.** `cutlass mcp` serves the same tools over stdio with no window, so Claude or any MCP client can list, make, open and edit your Cutlass projects. `cutlass mcp /path/to/project` serves one project folder instead.

## Formats

The decoders and encoders below are Rust code in [`crates/codecs`](crates/codecs) and [`crates/containers`](crates/containers), tested against FFmpeg as an outside reference. Each crate's README says what it supports and how its speed compares with FFmpeg's.

| | Open | Export |
| --- | :---: | :---: |
| **Files** | MP4, MOV, M4V, MKV, WebM, AVI, MPEG-TS, M4A, WAV, AIFF, CAF, FLAC, Ogg, MP3, AAC | MP4, MOV, MKV, WebM, AVI, MPEG-TS, and sound on its own |
| **Video** | H.264, HEVC, AV1, VP9, VP8, ProRes, MPEG-4, MPEG-2, Motion JPEG | H.264, AV1, VP9, VP8, ProRes, MPEG-4, MPEG-2, Motion JPEG. HEVC through the system encoder on macOS and Windows, and through Cutlass's own 8-bit encoder on Linux or when hardware encoding is off |
| **Sound** | AAC, MP3, FLAC, ALAC, Opus, Vorbis, AC-3, E-AC-3, PCM | AAC, MP3, FLAC, ALAC, Opus, Vorbis, AC-3, E-AC-3, PCM |
| **Pictures** | JPEG, PNG, WebP, GIF, animated or still | GIF, animated WebP, and a single frame as PNG, JPEG or WebP |

Each file type takes the codecs it is made for: WebM holds VP8, VP9 or AV1 with Opus or Vorbis, for example, and the export dialog offers only what fits.

## Build from source

You need the stable [Rust](https://rustup.rs) toolchain and a C compiler. On Linux, also the GTK and ALSA headers:

```sh
sudo apt-get install libgtk-3-dev libasound2-dev libxkbcommon-x11-0
```

Then:

```sh
git clone https://github.com/1mrnewton/cutlass
cd cutlass
cargo run --release -p cutlass
```

The checks CI runs (the last one needs [cargo-nextest](https://nexte.st)):

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo nextest run --workspace
```

## Not here yet

Cutlass is young. In the app, a feature that is drawn but not built is dimmed and marked **Later**, so you always know what works. The larger gaps today:

- **Sound.** Recording from the microphone, and separating instruments, drums and other parts of a song. Isolating a voice is built.
- **Timeline.** Splitting a clip into its scenes.
- **Generative tools.** AI expand and stylize.
- **Assistant credits.** The cloud model works with your own key today; a Cutlass account with credits comes later.
- **Phones.** The iOS and Android apps are in [`apps`](apps) and share the same Rust core, but they do less than the desktop for now: enhance quality, noise reduction, optical flow, relight, motion blur, making and switching multi-camera clips, and the assistant are desktop only, and AI remove works on photos only. The voice tools, text to speech, Retouch and stickers are on the phones too.

A bug report with the file that caused it is the most useful thing you can send. [Open an issue](https://github.com/1mrnewton/cutlass/issues).

## How the code is laid out

| Folder | What is in it |
| --- | --- |
| [`apps/desktop`](apps/desktop) | The desktop editor, an egui window. It builds the `cutlass` binary |
| [`apps/ios`](apps/ios), [`apps/android`](apps/android) | The phone apps, in SwiftUI and Kotlin Compose. They reach the Rust core through [`crates/ffi`](crates/ffi) and its Swift and Kotlin bindings in [`crates/ffi-bindings`](crates/ffi-bindings) |
| [`crates/model`](crates/model), [`crates/session`](crates/session), [`crates/editor`](crates/editor) | The project, the edit requests with undo, and editor behavior shared by every app |
| [`crates/eval`](crates/eval), [`crates/engine`](crates/engine), [`crates/render`](crates/render), [`crates/playback`](crates/playback), [`crates/export`](crates/export) | Turning a project and a time into a frame and its sound, for preview and for export |
| [`crates/codecs`](crates/codecs), [`crates/containers`](crates/containers) | One crate per codec and per file format |
| [`crates/platform-apple`](crates/platform-apple), [`crates/platform-windows`](crates/platform-windows), [`crates/platform-android`](crates/platform-android), [`crates/platform-linux`](crates/platform-linux) | The system's hardware codecs and sound output |
| [`crates/effects`](crates/effects), [`crates/text`](crates/text), [`crates/captions`](crates/captions) | Filters, effects, transitions, masks, color, text and captions |
| [`crates/ml`](crates/ml), [`crates/ml-gpu`](crates/ml-gpu) | Cutlass's own inference engine for the on-device models, on the CPU and on the GPU |
| [`crates/vision`](crates/vision), [`crates/ai`](crates/ai), [`crates/picks`](crates/picks), [`crates/motion`](crates/motion) | The picture models, the AI tools shared by the desktop and the phones, and tracking |
| [`crates/transcription`](crates/transcription), [`crates/speech`](crates/speech) | Speech heard into words for captions, and the speech models' downloads |
| [`crates/agent`](crates/agent), [`crates/agent-cloud`](crates/agent-cloud) | The assistant: its tools, skills and MCP, and the cloud model with your own key |
| [`crates/content`](crates/content), [`crates/download`](crates/download), [`crates/update`](crates/update) | Downloadable sticker sets from a signed index, model downloads, and the desktop's update check |

## Contributing

Use Cutlass on real footage and tell us where it breaks. The [issue forms](https://github.com/1mrnewton/cutlass/issues/new/choose) cover bugs, features, performance, and files that will not open.

Sending code? The [contributing guide](CONTRIBUTING.md) has the checks and the rules. Ask questions and show what you made on [Discord](https://cutlass.sh/discord) or in [Discussions](https://github.com/1mrnewton/cutlass/discussions). Bugs and ideas go in an issue, and security problems go through the [security policy](SECURITY.md), not an issue. Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md).

## Star history

<a href="https://star-history.com/#1mrnewton/cutlass&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=1mrnewton/cutlass&type=Date&theme=dark">
    <img alt="A chart of Cutlass's GitHub stars over time" src="https://api.star-history.com/svg?repos=1mrnewton/cutlass&type=Date">
  </picture>
</a>

## License

Cutlass is free under either license. Pick one.

* [Apache License 2.0](LICENSE-APACHE)
* [MIT License](LICENSE-MIT)

Copyright (c) 2026 1mrnewton

The [code signing policy](CODE_SIGNING_POLICY.md) says how releases are built, and which ones are signed.
