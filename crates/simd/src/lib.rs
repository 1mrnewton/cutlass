//! Vector kernels for the Rust codecs: the sample loops a decoder spends
//! its time in, written with the CPU's vector instructions. [`ml`] holds
//! the matrix multiply's kernels for the on-device models, under the same
//! rule.
//!
//! This is the one crate outside the platform crates that may write
//! `unsafe`, and for kernels only in one shape. A kernel is a safe
//! function marked `#[target_feature]`. It takes fixed-size arrays and
//! returns values: it has no pointer, no slice index computed from the
//! stream, and no load or store intrinsic. The compiler still requires
//! `unsafe` to call such a function from ordinary code, because the caller
//! must promise the CPU has the feature. Each kernel's entry makes that
//! one call, behind a `cfg` or a run-time check that proves the feature is
//! present. A mistake there can run an instruction the CPU lacks. It
//! cannot read or write out of bounds.
//!
//! One exception, approved for speed: the VP9 loop filter
//! (`vp9::lf::avx2`, and `vp9::lf16::avx2` for 10 and 12 bits),
//! interpolation (`vp9::mc::avx2`, `vp9::mc16::avx2`) and block
//! distortion (`vp9::sad8::avx2`, and `vp9::sad16::avx2` for 10 and 12
//! bits) load and store their rows with
//! vector intrinsics on a region whose bounds they check once per edge or
//! block; each such load or store
//! states the check that proves it in bounds, and the kernel's scalar twin
//! and its test cover it as before.
//!
//! Every kernel has a scalar twin written from the specification, and a
//! test that compares the two on random and edge inputs. A target without
//! a vector kernel runs the twin.
//!
//! The one other `unsafe` is [`shared_rows`]: a picture's final rows that
//! one writer publishes top to bottom while other threads read the rows
//! published so far, without copying them per reader. (`vp9::frame` does
//! the same for VP9's pictures, and views a 16-bit picture's samples as
//! their bytes; `vp9::prefetch` hints the cache with addresses inside a
//! slice, which reads nothing and cannot fault.)

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;

pub mod av1;
pub mod hevc;
pub mod ml;
pub mod shared_rows;
pub mod vp9;
pub mod wide;

/// Whether this build has vector kernels. Without them every entry runs
/// its scalar twin, and a caller with its own fast path may prefer that.
pub const ACCELERATED: bool = cfg!(all(target_arch = "aarch64", target_feature = "neon"));
