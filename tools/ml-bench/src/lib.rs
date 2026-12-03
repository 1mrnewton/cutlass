//! Times Cutlass's own inference kernels on the Parakeet speech encoder,
//! on this machine's CPU and, on Apple devices, its GPU.
//!
//! ```text
//! ml-bench speech bench [--engine ours|ours8|ours,ours8] [--runs N] ...
//! ```
//!
//! See `speech` for the commands. The report goes to stdout and to a JSON
//! file under `--out`.
//!
//! The library is the bench; `main.rs` runs it from a shell, and `ios.rs`
//! runs it inside an iPhone app, which has no shell.

// `deny`, not `forbid`: the iPhone entry point exports one C symbol, which
// the unsafe-code lint counts. Nothing else here is unsafe.
#![deny(unsafe_code)]

mod compare;
#[cfg(target_os = "ios")]
mod ios;
mod speech;
mod stats;

use std::fmt;

const USAGE: &str = "usage: ml-bench speech prepare|bench|gpu|stages|words|pack|load [FLAGS]";

/// Why a run failed.
#[derive(Debug)]
pub enum BenchError {
    /// A file could not be read or written.
    Io(String),
    /// The input or a result had the wrong size or kind.
    Shape(String),
    /// The command line asked for something this build cannot do.
    Usage(String),
}

impl fmt::Display for BenchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(message) | Self::Shape(message) | Self::Usage(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for BenchError {}

/// Runs the bench with command-line style arguments (without the program
/// name) and returns the report.
pub fn run(raw: impl IntoIterator<Item = String>) -> Result<String, BenchError> {
    let mut raw = raw.into_iter();
    match raw.next().as_deref() {
        Some("speech") => speech::run(raw),
        Some(other) => Err(BenchError::Usage(format!(
            "unknown command {other}\n{USAGE}"
        ))),
        None => Err(BenchError::Usage(USAGE.into())),
    }
}
