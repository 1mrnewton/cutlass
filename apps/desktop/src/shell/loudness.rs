//! The loudness gain playback plays the project at.
//!
//! A loudness target is met by one gain over the whole mix, which the
//! movie export finds by measuring the mix first. Playback streams a few
//! windows at a time and cannot measure ahead, so the shell measures the
//! whole mix on its own thread, as the movie export would, and keeps the
//! gain for the revision it measured. A newer revision is measured once
//! the running measurement lands; until then the last gain plays.

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, TryRecvError};

use cutlass_eval::ReaderFactory;
use cutlass_model::{Draft, FrameRate, TimeRange};

use super::SoundFormat;

/// The gain playback uses and the measurement under way.
#[derive(Default)]
pub(super) struct PlayGain {
    /// The revision last measured and the gain it took.
    known: Option<(u64, f64)>,
    /// The revision being measured, and where its gain lands.
    running: Option<(u64, Receiver<Option<f64>>)>,
}

/// What a measurement needs: the draft as it stands and where its files
/// are.
pub(super) struct Measure {
    pub(super) revision: u64,
    pub(super) draft: Draft,
    pub(super) range: TimeRange,
    pub(super) readers: ReaderFactory,
    pub(super) root: Option<PathBuf>,
}

impl PlayGain {
    /// The gain to play `revision` at, in dB. A draft with no target plays
    /// at 0 dB. Otherwise the measured gain, the last one while a newer
    /// revision is measured, and a measurement is started when none of
    /// this revision is known or under way: `measure` gives what it needs.
    pub(super) fn gain(
        &mut self,
        revision: u64,
        target: bool,
        measure: impl FnOnce() -> Option<Measure>,
    ) -> f64 {
        if !target {
            return 0.0;
        }
        self.land();
        if self.known.is_some_and(|(known, _)| known == revision) {
            return self.known.map_or(0.0, |(_, gain)| gain);
        }
        if self.running.is_none()
            && let Some(asked) = measure()
        {
            self.running = Some((asked.revision, spawn(asked)));
        }
        self.known.map_or(0.0, |(_, gain)| gain)
    }

    /// Take a measurement that landed.
    fn land(&mut self) {
        let Some((revision, receiver)) = &self.running else {
            return;
        };
        match receiver.try_recv() {
            Ok(gain) => {
                if let Some(gain) = gain {
                    self.known = Some((*revision, gain));
                }
                self.running = None;
            }
            Err(TryRecvError::Disconnected) => self.running = None,
            Err(TryRecvError::Empty) => {}
        }
    }

    /// Whether a measurement is under way.
    #[cfg(test)]
    pub(super) fn measuring(&self) -> bool {
        self.running.is_some()
    }
}

/// Measure on a thread of its own; `None` lands when the mix cannot be
/// read.
fn spawn(asked: Measure) -> Receiver<Option<f64>> {
    let (sender, receiver) = std::sync::mpsc::channel();
    let started = std::thread::Builder::new()
        .name("cutlass-loudness".to_owned())
        .spawn(move || {
            let _ = sender.send(measured_gain(&asked));
        });
    if let Err(error) = started {
        cutlass_logger::warn!("the loudness measurement did not start: {error}");
    }
    receiver
}

/// The gain the movie export of `asked` would take to its target.
fn measured_gain(asked: &Measure) -> Option<f64> {
    let mastering = &asked.draft.mastering;
    let sound = SoundFormat {
        ceiling: mastering.ceiling,
        loudness: mastering.loudness,
        ..SoundFormat::default()
    };
    let request = mix_request(&asked.draft, asked.range.clone(), sound);
    let audio = cutlass_export::file_audio(&asked.readers, &asked.draft, asked.root.as_deref());
    match cutlass_export::measure_sound(&asked.draft, &request, audio, None) {
        Ok(measure) => Some(measure.gain_db),
        Err(error) => {
            cutlass_logger::warn!("the loudness measurement failed: {error}");
            None
        }
    }
}

/// A request that mixes `range` of `draft` as the movie export's `sound`
/// does, to measure it.
pub(super) fn mix_request(
    draft: &Draft,
    range: TimeRange,
    sound: SoundFormat,
) -> cutlass_export::ExportRequest {
    cutlass_export::ExportRequest {
        range,
        short_side: 0,
        codec: cutlass_codec::CodecId::Aac,
        bitrate: 0,
        frame_rate: draft.frame_rate().unwrap_or(FrameRate::FPS_30),
        container: cutlass_codec::ContainerId::Isobmff,
        audio: Some(sound.export()),
        sidecar: None,
        late_by: 0,
        constant_rate: false,
        prores: cutlass_export::ProresProfile::Standard,
    }
}
