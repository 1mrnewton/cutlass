//! The project's limiter and loudness target for the phones' Export sheet,
//! the same choices the desktop's Export dialog offers. Export carries
//! them and playback follows them.

use cutlass_ffi::PhoneMastering;

use crate::{Editor, EditorError};

/// The project's limiter ceiling, in dBTP, and loudness target, in LUFS;
/// `None` for no limiter, or for the mix's own loudness ("As mixed").
#[derive(Clone, Copy, Debug, PartialEq, uniffi::Record)]
pub struct Mastering {
    pub ceiling: Option<f32>,
    pub loudness: Option<f32>,
}

/// How loud a mix measured.
#[derive(Clone, Copy, Debug, PartialEq, uniffi::Record)]
pub struct MixLevels {
    /// Integrated loudness, in LUFS; `None` when too short or quiet to read.
    pub integrated: Option<f64>,
    /// The true peak, in dBTP.
    pub true_peak_db: f64,
    /// The gain, in dB, a loudness target took.
    pub gain_db: f64,
    /// Seconds measured.
    pub seconds: f64,
}

/// The limiter ceilings offered, in dBTP.
#[uniffi::export]
#[must_use]
pub fn limiter_ceilings() -> Vec<f32> {
    cutlass_ffi::LIMITER_CEILINGS.to_vec()
}

/// The loudness targets offered, in LUFS.
#[uniffi::export]
#[must_use]
pub fn loudness_targets() -> Vec<f32> {
    cutlass_ffi::LOUDNESS_TARGETS.to_vec()
}

fn into_phone(mastering: Mastering) -> PhoneMastering {
    PhoneMastering {
        ceiling: mastering.ceiling,
        loudness: mastering.loudness,
    }
}

#[uniffi::export]
impl Editor {
    /// The project's limiter ceiling and loudness target.
    pub fn mastering(&self) -> Result<Mastering, EditorError> {
        self.run(|host| {
            let mastering = host.mastering();
            Mastering {
                ceiling: mastering.ceiling,
                loudness: mastering.loudness,
            }
        })
    }

    /// Set the project's limiter ceiling and loudness target: one undo
    /// step, none when nothing changes.
    pub fn set_mastering(&self, mastering: Mastering) -> Result<(), EditorError> {
        self.edit(move |host| host.set_mastering(into_phone(mastering)))
    }

    /// Measure the whole cut's mix as `mastering` holds it; no limiter and
    /// no target reads it as it sums. Slow: call it off the main thread.
    pub fn measure_mix(&self, mastering: Mastering) -> Result<MixLevels, EditorError> {
        let measured = self.run(move |host| host.measure_mix(into_phone(mastering)))??;
        let levels = measured.levels;
        Ok(MixLevels {
            integrated: levels.integrated,
            true_peak_db: 20.0 * levels.true_peak.max(1e-10).log10(),
            gain_db: measured.gain_db,
            seconds: levels.seconds,
        })
    }
}
