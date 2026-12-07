//! Whether this device may run Whisper's encoder on a platform's fast path
//! (Core ML on Apple's devices): checked once against our own encoder and
//! remembered beside the model.
//!
//! The record (`checked.txt` in the fast path's folder) names the model
//! files it judged, the system, the compute units and this build's
//! version. Any of those changing makes the next load check again. The
//! record is written as `pending` before the check runs, so a check that
//! takes the app down is read as a failure next time and not tried again
//! until something changes.

use std::path::{Path, PathBuf};

use cutlass_download::{Checksum, hash_file};
use cutlass_transcription::EncoderDifference;

/// The folder inside Whisper's that holds the fast path's files.
pub const FOLDER: &str = "coreml";
/// The compiled Core ML encoder inside [`FOLDER`].
pub const MODEL: &str = "WhisperEncoder.mlmodelc";
/// The record of the last check, inside [`FOLDER`].
const RECORD: &str = "checked.txt";
/// Files at most this big are hashed whole for the fingerprint; a bigger
/// one (the weights) by its size and the time it was written.
const HASHED: u64 = 1 << 20;

/// The most a fast encoder's rows may differ from ours, as
/// [`EncoderDifference::relative`] on the probe, for it to be trusted.
///
/// Measured 7 Dec 2026 on the made-up voice of
/// `Whisper::probe_samples`: Core ML on the M5 Pro's Neural Engine 0.29,
/// its GPU 0.11, its CPU 0.18 against our Metal encoder. On real English
/// speech the Neural Engine lands 0.13 from our encoder and our own
/// encoder in bytes 0.20 from ours in floats, with the same words. Wrong
/// rows (another model, values gone to noise) land near 1 or above.
pub const LIMIT: f32 = 0.5;

/// What a check found.
#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    Passed,
    Failed,
    /// Written before the check runs; found later, the check never ended.
    Pending,
}

/// The record of one check.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub fingerprint: String,
    pub system: String,
    pub units: String,
    pub version: String,
    pub verdict: Verdict,
    /// The difference measured; zero while pending.
    pub relative: f32,
}

impl Record {
    /// A record for the same files, system, units and build as `other`.
    #[must_use]
    pub fn same_case(&self, other: &Self) -> bool {
        self.fingerprint == other.fingerprint
            && self.system == other.system
            && self.units == other.units
            && self.version == other.version
    }

    fn to_text(&self) -> String {
        let verdict = match self.verdict {
            Verdict::Passed => "passed",
            Verdict::Failed => "failed",
            Verdict::Pending => "pending",
        };
        format!(
            "fingerprint\t{}\nsystem\t{}\nunits\t{}\nversion\t{}\nverdict\t{verdict}\nrelative\t{}\n",
            self.fingerprint, self.system, self.units, self.version, self.relative
        )
    }

    fn from_text(text: &str) -> Option<Self> {
        let field = |name: &str| {
            text.lines()
                .find_map(|line| line.strip_prefix(name)?.strip_prefix('\t'))
                .map(str::to_owned)
        };
        Some(Self {
            fingerprint: field("fingerprint")?,
            system: field("system")?,
            units: field("units")?,
            version: field("version")?,
            verdict: match field("verdict")?.as_str() {
                "passed" => Verdict::Passed,
                "failed" => Verdict::Failed,
                "pending" => Verdict::Pending,
                _ => return None,
            },
            relative: field("relative")?.parse().ok()?,
        })
    }
}

/// The fast path's folder inside Whisper's folder `dir`.
#[must_use]
pub fn folder(dir: &Path) -> PathBuf {
    dir.join(FOLDER)
}

/// The record in Whisper's folder `dir`, if one reads.
#[must_use]
pub fn read_record(dir: &Path) -> Option<Record> {
    let text = std::fs::read_to_string(folder(dir).join(RECORD)).ok()?;
    Record::from_text(&text)
}

/// Keep `record` in Whisper's folder `dir`. A record that cannot be
/// written means the check runs again next time; nothing else is lost.
pub fn write_record(dir: &Path, record: &Record) {
    let path = folder(dir).join(RECORD);
    let partial = path.with_extension("partial");
    let written =
        std::fs::write(&partial, record.to_text()).and_then(|()| std::fs::rename(&partial, &path));
    if let Err(error) = written {
        cutlass_logger::warn!("the fast path's check was not recorded: {error}");
    }
}

/// A fingerprint of the files under `model`: each one's path inside it,
/// its size, and its SHA-256, or the time it was written when it is over
/// [`HASHED`] bytes. `None` when the folder does not read.
#[must_use]
pub fn fingerprint(model: &Path) -> Option<String> {
    let mut files = Vec::new();
    let mut folders = vec![model.to_path_buf()];
    while let Some(at) = folders.pop() {
        for entry in std::fs::read_dir(&at).ok()? {
            let path = entry.ok()?.path();
            let kind = std::fs::symlink_metadata(&path).ok()?.file_type();
            if kind.is_dir() {
                folders.push(path);
            } else if kind.is_file() {
                files.push(path);
            }
        }
    }
    if files.is_empty() {
        return None;
    }
    files.sort();
    let mut summary = String::new();
    for path in files {
        let metadata = std::fs::metadata(&path).ok()?;
        let name = path
            .strip_prefix(model)
            .ok()?
            .to_string_lossy()
            .into_owned();
        let content = if metadata.len() <= HASHED {
            hash_file(&path).ok()?.0.to_hex()
        } else {
            let written = metadata
                .modified()
                .ok()?
                .duration_since(std::time::UNIX_EPOCH)
                .ok()?;
            format!(
                "written {}.{:09}",
                written.as_secs(),
                written.subsec_nanos()
            )
        };
        summary.push_str(&format!("{name}\t{}\t{content}\n", metadata.len()));
    }
    Some(Checksum::of(summary.as_bytes()).to_hex())
}

/// The cases [`trusted`] checked in this process.
static CHECKED_HERE: std::sync::Mutex<Vec<Record>> = std::sync::Mutex::new(Vec::new());

/// Whether the load ahead is part of this device's first with this model,
/// system, compute units and build: no check is recorded in `dir` for
/// `case`, so the load compiles the model and [`trusted`] checks it; or
/// the check ran in this process. On the iPhone 16 Pro Max, Core ML
/// compiled the encoder again on the next load in the process that first
/// compiled it, without its cache (36 and 40 s, 7 Dec 2026), and loaded
/// it in 0.3 s from the next launch on.
#[must_use]
pub fn first_time(dir: &Path, case: &Record) -> bool {
    let here = CHECKED_HERE
        .lock()
        .is_ok_and(|checked| checked.iter().any(|found| found.same_case(case)));
    here || !read_record(dir).is_some_and(|found| found.same_case(case))
}

/// Whether to use the fast path for `case` (a record with any verdict),
/// running `check` when no record of the same case exists and keeping
/// what it finds when `remember` (a folder Cutlass owns; elsewhere, such
/// as a checkout's test files, nothing is written and every load checks).
/// `check` gives the difference from ours, or `None` when the fast path
/// did not run.
pub fn trusted(
    dir: &Path,
    case: &Record,
    remember: bool,
    check: impl FnOnce() -> Option<EncoderDifference>,
) -> bool {
    let write_record = |dir: &Path, record: &Record| {
        if remember {
            write_record(dir, record);
        }
    };
    if let Some(found) = read_record(dir).filter(|found| found.same_case(case)) {
        match found.verdict {
            Verdict::Passed => return true,
            Verdict::Failed => return false,
            Verdict::Pending => {
                cutlass_logger::warn!("the fast path's last check never finished; not tried again");
                write_record(
                    dir,
                    &Record {
                        verdict: Verdict::Failed,
                        ..found
                    },
                );
                return false;
            }
        }
    }
    write_record(
        dir,
        &Record {
            verdict: Verdict::Pending,
            relative: 0.0,
            ..case.clone()
        },
    );
    let found = check();
    if let Ok(mut checked) = CHECKED_HERE.lock() {
        checked.push(case.clone());
    }
    let relative = found.map_or(f32::INFINITY, |found| found.relative);
    let passed = relative <= LIMIT;
    cutlass_logger::info!(
        "Whisper's encoder on {}: {} our encoder's rows ({relative:.3} apart, at most {LIMIT})",
        case.units,
        if passed { "matches" } else { "does not match" }
    );
    write_record(
        dir,
        &Record {
            verdict: if passed {
                Verdict::Passed
            } else {
                Verdict::Failed
            },
            relative: if relative.is_finite() {
                relative
            } else {
                f32::MAX
            },
            ..case.clone()
        },
    );
    passed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("cutlass-speech-fast-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(folder(&dir)).unwrap();
        dir
    }

    fn case() -> Record {
        Record {
            fingerprint: "abc".to_owned(),
            system: "Version 26.1 (Build 23B85)".to_owned(),
            units: "ane".to_owned(),
            version: "0.8.0".to_owned(),
            verdict: Verdict::Pending,
            relative: 0.0,
        }
    }

    fn apart(relative: f32) -> Option<EncoderDifference> {
        Some(EncoderDifference {
            relative,
            ..EncoderDifference::default()
        })
    }

    #[test]
    fn a_check_runs_once_and_is_remembered() {
        let dir = scratch("once");
        let mut runs = 0;
        assert!(trusted(&dir, &case(), true, || {
            runs += 1;
            apart(0.2)
        }));
        assert!(trusted(&dir, &case(), true, || {
            runs += 1;
            apart(9.0)
        }));
        assert_eq!(runs, 1);
        let record = read_record(&dir).unwrap();
        assert_eq!(record.verdict, Verdict::Passed);
        assert!((record.relative - 0.2).abs() < 1e-6);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn only_a_case_with_no_check_recorded_is_a_first_time() {
        let dir = scratch("first");
        let case = Record {
            fingerprint: "first".to_owned(),
            ..case()
        };
        assert!(first_time(&dir, &case));
        // Checked by an earlier launch: not the first.
        write_record(
            &dir,
            &Record {
                verdict: Verdict::Passed,
                ..case.clone()
            },
        );
        assert!(!first_time(&dir, &case));
        let newer = Record {
            system: "Version 27.0".to_owned(),
            ..case.clone()
        };
        assert!(first_time(&dir, &newer));
        // Checked in this process: still the first launch's work.
        assert!(trusted(&dir, &newer, true, || apart(0.2)));
        assert!(first_time(&dir, &newer));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rows_too_far_apart_or_no_rows_fail_and_stay_failed() {
        for found in [apart(LIMIT * 1.01), apart(f32::NAN), None] {
            let dir = scratch("fail");
            assert!(!trusted(&dir, &case(), true, || found));
            assert!(!trusted(&dir, &case(), true, || apart(0.0)));
            assert_eq!(read_record(&dir).unwrap().verdict, Verdict::Failed);
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn a_new_system_model_units_or_build_checks_again() {
        let dir = scratch("again");
        assert!(!trusted(&dir, &case(), true, || apart(2.0)));
        let changes = [
            Record {
                system: "Version 27.0".to_owned(),
                ..case()
            },
            Record {
                fingerprint: "def".to_owned(),
                ..case()
            },
            Record {
                units: "gpu".to_owned(),
                ..case()
            },
            Record {
                version: "0.9.0".to_owned(),
                ..case()
            },
        ];
        for changed in changes {
            let mut ran = false;
            assert!(trusted(&dir, &changed, true, || {
                ran = true;
                apart(0.1)
            }));
            assert!(ran);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_folder_not_ours_is_checked_every_time_and_not_written() {
        let dir = scratch("theirs");
        let mut runs = 0;
        for _ in 0..2 {
            assert!(trusted(&dir, &case(), false, || {
                runs += 1;
                apart(0.1)
            }));
        }
        assert_eq!(runs, 2);
        assert!(read_record(&dir).is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_check_that_never_finished_is_not_tried_again() {
        let dir = scratch("crash");
        write_record(&dir, &case());
        let mut ran = false;
        assert!(!trusted(&dir, &case(), true, || {
            ran = true;
            apart(0.0)
        }));
        assert!(!ran);
        assert_eq!(read_record(&dir).unwrap().verdict, Verdict::Failed);
        // A record that does not read is no record: the check runs.
        std::fs::write(folder(&dir).join(RECORD), "verdict\tmaybe\n").unwrap();
        assert!(read_record(&dir).is_none());
        assert!(trusted(&dir, &case(), true, || apart(0.0)));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_fingerprint_follows_the_files() {
        let dir = scratch("print");
        let model = folder(&dir).join(MODEL);
        assert_eq!(fingerprint(&model), None);
        std::fs::create_dir_all(model.join("weights")).unwrap();
        assert_eq!(fingerprint(&model), None);
        std::fs::write(model.join("model.mil"), b"program").unwrap();
        std::fs::write(model.join("weights/weight.bin"), b"weights").unwrap();
        let first = fingerprint(&model).unwrap();
        assert_eq!(fingerprint(&model), Some(first.clone()));
        std::fs::write(model.join("model.mil"), b"another program").unwrap();
        let second = fingerprint(&model).unwrap();
        assert_ne!(first, second);
        std::fs::write(model.join("weights/weight.bin"), b"other!!").unwrap();
        assert_ne!(fingerprint(&model).unwrap(), second);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
