//! The iPhone entry point. An app has no shell to pass flags, so this runs
//! the speech spike with the flags in `ML_BENCH_SPEECH` from the launch
//! environment (for example `--layers 8 --runs 3`), or `speech bench` with
//! its defaults when that is unset. The report is printed to the console
//! and written under the app's `Documents/`.
//!
//! It reads `parakeet-encoder.safetensors` from the app's `Documents/`,
//! where `devicectl device copy to` puts it; 2.4 GB is too much for the
//! bundle. Flags that start with a command run that one instead of
//! `bench`, with paths read from `Documents/`: `stages --engine phone
//! --nemo parakeet --audio speech.wav` times the app's recognizer on the
//! CPU and the GPU.

use std::io::Write;
use std::path::Path;

use crate::BenchError;

/// Runs the speech spike. Returns 0 when it finished, 1 otherwise.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn ml_bench_run_ios() -> i32 {
    match run_speech() {
        Ok(()) => 0,
        Err(error) => {
            let _ = writeln!(std::io::stdout().lock(), "ml-bench: {error}");
            1
        }
    }
}

fn run_speech() -> Result<(), BenchError> {
    let io = |error: std::io::Error| BenchError::Io(error.to_string());
    let home = std::env::var_os("HOME").ok_or_else(|| BenchError::Io("HOME is not set".into()))?;
    let documents = Path::new(&home).join("Documents");
    let flags = std::env::var("ML_BENCH_SPEECH").unwrap_or_default();
    // Paths in the flags are read from `Documents/`.
    std::env::set_current_dir(&documents).map_err(io)?;
    let mut flags = flags.split_whitespace().peekable();
    let command = match flags.peek() {
        Some(word) if !word.starts_with("--") => flags.next().unwrap_or("bench"),
        _ => "bench",
    };
    let mut args = vec![
        "speech".to_owned(),
        command.to_owned(),
        "--models".to_owned(),
        documents.display().to_string(),
        "--out".to_owned(),
        documents.join("speech").display().to_string(),
    ];
    args.extend(flags.map(str::to_owned));
    let report = crate::run(args)?;
    let _ = writeln!(
        std::io::stdout().lock(),
        "=== ml-bench speech\n{report}\n=== end speech"
    );
    Ok(())
}
