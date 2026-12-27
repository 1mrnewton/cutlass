# Contributing to Cutlass

There is something here for you whether or not you write code.

Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md).

## Without code

- **Edit something real and tell us where it breaks.** A [bug report](https://github.com/1mrnewton/cutlass/issues/new/choose) with the file that caused it is the most useful thing you can send. Issues are public, so only attach a file you are happy to share.
- **Suggest something.** Use the Idea form and say what you were trying to make. You do not need to know how the code works.
- **Ask a question** on [Discord](https://cutlass.sh/discord) or in [Discussions](https://github.com/1mrnewton/cutlass/discussions).
- **Fix a translation.** The README is in 13 other languages, in [`docs/readme`](docs/readme). The app's own words, and how to correct one or add a language, are in [`crates/i18n`](crates/i18n/README.md).

Found a security problem? Do not open an issue. Follow the [security policy](SECURITY.md).

## With code

### Before you start

For a small fix, open a pull request. For anything bigger, open an issue first, or comment on the one that exists, so we can agree on the shape before you spend a weekend on it.

### Build it

The [README](README.md#build-from-source) covers the desktop app. The phone apps need the Rust library built first:

- **iPhone:** on a Mac, run `apps/ios/build-rust.sh`, then open `apps/ios/ios.xcodeproj` in Xcode.
- **Android:** run `apps/android/build-rust.sh`, then open [`apps/android`](apps/android) in Android Studio. Each script says at the top what it needs.

### Check it

These run on every pull request:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo nextest run --workspace
```

The whole test suite is large. While you work, test only the crate you are changing, with `cargo test -p <crate>`.

### Rules the code follows

- **Shared code stays shared.** Editing logic goes in a crate under [`crates`](crates), so the desktop and both phones get it. The apps hold only what a person sees and touches.
- **No crash on bad input.** Library code returns an error. `unwrap`, `expect`, `panic!` and printing are refused by the lints.
- **Safe Rust.** `unsafe` is refused everywhere except the few crates that talk to an operating system or hold processor-specific code.
- **A change in behavior comes with a test** that fails without it. Do not weaken a lint or a test to get a pass.
- **Words live in [`crates/i18n`](crates/i18n/README.md).** Text a person reads in the desktop app is a message there, in English with a note for translators. `cargo test -p i18n` fails on new text written into the code.
- **Colors live in [`crates/theme`](crates/theme).** The apps read them from there and keep none of their own.

### Licenses

- New dependencies and models need a permissive license, such as MIT, Apache-2.0 or BSD. GPL, LGPL and non-commercial licenses are not accepted.
- Effects, transitions, templates, stickers and sounds must be your own work. Do not copy them from another editor or a stock site, even when its license would allow it.
- Code from another project needs the same care: say where it came from and under which license.

Unless you say otherwise, anything you send for inclusion in Cutlass is licensed under both the [MIT](LICENSE-MIT) and [Apache 2.0](LICENSE-APACHE) licenses, with no extra terms.

### Open the pull request

- Branch from `main`, and send one change per pull request.
- Write what changed and why. For anything on screen, add a picture or a short recording.
- If you used an AI tool, you are still the author: read the code, run it, and be ready to explain it.
