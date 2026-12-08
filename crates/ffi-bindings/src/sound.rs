//! A clip's sound tools for the phones, the desktop's Audio panel rows:
//! Normalize loudness, Fill channel and the Voice changer, which need no
//! model, and Reduce noise, Enhance voice and Isolate voice, which run
//! DeepFilterNet3 on the phone once its model is downloaded
//! (`AiModelKind::Voice`).
//!
//! A slow tool runs on the caller's thread (call it off the main thread)
//! while the editor answers other calls; it lands in one undo step, and a
//! stopped one changes nothing.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use cutlass_ffi::{
    AiDevice, AiModel, CleanVoice, FillChannel, Normalize, PhoneVoiceJob, SegmentId, VoiceChange,
    VoicePreset,
};

use crate::ai::{AiProgress, Heard};
use crate::{Editor, EditorError};

/// The side of a clip's sound Fill channel plays in both ears.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum FillSide {
    Left,
    Right,
}

/// A clip's own sound settings.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct ClipSoundSettings {
    /// The loudness the clip was normalized to, in LUFS; nil when it is
    /// not normalized.
    pub normalize_target: Option<f64>,
    /// The gain that brought it there, in dB; 0 when it is not normalized.
    pub normalize_gain_db: f64,
    /// The side played in both ears; nil for each side where it is.
    pub fill: Option<FillSide>,
    /// The voice on the clip, by id; nil for its own.
    pub voice: Option<String>,
    /// How much of the voice, 0 to 1; 1 with none on.
    pub voice_amount: f64,
    /// Whether a voice can go on it: a compound clip's voice is changed
    /// on the clips inside it.
    pub takes_voice: bool,
}

/// One voice the Voice changer offers.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct VoiceEffect {
    pub id: String,
    pub name: String,
}

/// A clip's Reduce noise, Enhance voice and Isolate voice.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct ClipVoiceTools {
    pub reduce_noise: bool,
    /// Enhance voice's intensity, 0 to 100; nil when it is off.
    pub enhance: Option<f64>,
    /// A tool is on and the clip plays its cleaned sound. False with a
    /// tool on, the clip plays its file until the sound is made again.
    pub made: bool,
    /// Why the clip's voice cannot go on a clip of its own; empty when it
    /// can.
    pub isolate_refusal: String,
}

fn choices(presets: &[VoicePreset]) -> Vec<VoiceEffect> {
    presets
        .iter()
        .map(|preset| VoiceEffect {
            id: preset.id.to_owned(),
            name: preset.name.to_owned(),
        })
        .collect()
}

/// The voice filters, a sound put over the voice, in the desktop's order.
#[uniffi::export]
#[must_use]
pub fn voice_filters() -> Vec<VoiceEffect> {
    choices(&cutlass_ffi::VOICE_FILTERS)
}

/// The voice characters, the voice made into someone else's, in the
/// desktop's order.
#[uniffi::export]
#[must_use]
pub fn voice_characters() -> Vec<VoiceEffect> {
    choices(&cutlass_ffi::VOICE_CHARACTERS)
}

/// The loudness targets Normalize offers, in LUFS, the default first.
#[uniffi::export]
#[must_use]
pub fn normalize_targets() -> Vec<f64> {
    Normalize::TARGETS.to_vec()
}

/// Enhance voice's intensity when it is first turned on, 0 to 100.
#[uniffi::export]
#[must_use]
pub fn enhance_voice_default() -> f64 {
    CleanVoice::DEFAULT_INTENSITY
}

impl Editor {
    /// Run a voice job, if there is one, then land it.
    fn run_voice(
        &self,
        job: Option<PhoneVoiceJob>,
        progress: Arc<dyn AiProgress>,
    ) -> Result<(), EditorError> {
        let Some(mut job) = job else {
            return Ok(());
        };
        let model: AiModel = job.model();
        if !cutlass_ffi::ai_model_ready(&self.home, model) {
            return Err(EditorError::Failed {
                message: format!(
                    "the {} model is not on this phone",
                    model.tools_on(AiDevice::Phone)
                ),
            });
        }
        let heard = Heard {
            progress,
            stopped: AtomicBool::new(false),
        };
        job.run(&self.home.models(), &heard)?;
        Ok(self.run(move |host| host.land_voice(&job))??)
    }
}

#[uniffi::export]
impl Editor {
    /// The clip's sound settings; nil for a clip that holds no sound or is
    /// on a locked row.
    pub fn clip_sound(&self, clip_id: String) -> Result<Option<ClipSoundSettings>, EditorError> {
        let sound = self.run(move |host| host.clip_sound(&SegmentId::new(clip_id)))?;
        Ok(sound.map(|sound| ClipSoundSettings {
            normalize_target: sound.normalize.as_ref().map(|normalize| normalize.target),
            normalize_gain_db: sound.normalize.map_or(0.0, |normalize| normalize.gain_db),
            fill: sound.fill.map(|side| match side {
                FillChannel::Left => FillSide::Left,
                FillChannel::Right => FillSide::Right,
            }),
            voice_amount: sound.voice.as_ref().map_or(1.0, |voice| voice.amount),
            voice: sound.voice.map(|voice| voice.id),
            takes_voice: sound.takes_voice,
        }))
    }

    /// Bring the clip to `target` LUFS (from `normalize_targets`): one
    /// undo step. The clip is measured first, which reads its whole sound:
    /// call it off the main thread.
    pub fn normalize(
        &self,
        clip_id: String,
        target: f64,
        progress: Arc<dyn AiProgress>,
    ) -> Result<(), EditorError> {
        let segment = SegmentId::new(clip_id);
        let mut job = self.run(move |host| host.normalizing(&segment, target))??;
        let heard = Heard {
            progress,
            stopped: AtomicBool::new(false),
        };
        job.run(&heard)?;
        Ok(self.run(move |host| host.land_normalize(&job))??)
    }

    /// Take the clip's normalize gain off: one undo step.
    pub fn clear_normalize(&self, clip_id: String) -> Result<(), EditorError> {
        Ok(self.run(move |host| host.clear_normalize(&SegmentId::new(clip_id)))??)
    }

    /// Play `side` of the clip's sound in both ears, or each side where it
    /// is with nil: one undo step.
    pub fn set_fill_channel(
        &self,
        clip_id: String,
        side: Option<FillSide>,
    ) -> Result<(), EditorError> {
        let side = side.map(|side| match side {
            FillSide::Left => FillChannel::Left,
            FillSide::Right => FillChannel::Right,
        });
        Ok(self.run(move |host| host.set_fill_channel(&SegmentId::new(clip_id), side))??)
    }

    /// Change the clip's voice to `voice` (an id from `voice_filters` or
    /// `voice_characters`) at `amount`, 0 to 1, or back to its own with
    /// nil: one undo step.
    pub fn set_voice(
        &self,
        clip_id: String,
        voice: Option<String>,
        amount: f64,
    ) -> Result<(), EditorError> {
        let voice = voice.map(|id| VoiceChange::new(id, amount));
        Ok(self.run(move |host| host.set_voice(&SegmentId::new(clip_id), voice))??)
    }

    /// The clip's Reduce noise, Enhance voice and Isolate voice; nil for a
    /// clip with no sound of its own.
    pub fn voice_tools_of(&self, clip_id: String) -> Result<Option<ClipVoiceTools>, EditorError> {
        let tools = self.run(move |host| host.clean_voice_of(&SegmentId::new(clip_id)))?;
        Ok(tools.map(|tools| ClipVoiceTools {
            reduce_noise: tools.reduce_noise,
            enhance: tools.enhance,
            made: tools.made,
            isolate_refusal: tools.isolate_refusal,
        }))
    }

    /// Turn Reduce noise on or off for the clip, and Enhance voice on at
    /// `enhance` (0 to 100) or off with nil: one undo step. When the
    /// project lacks the clip's cleaned sound it is made first, which is
    /// slow and needs the voice model: call it off the main thread.
    pub fn clean_voice(
        &self,
        clip_id: String,
        reduce_noise: bool,
        enhance: Option<f64>,
        progress: Arc<dyn AiProgress>,
    ) -> Result<(), EditorError> {
        let segment = SegmentId::new(clip_id);
        let job = self.run(move |host| host.cleaning_voice(&segment, reduce_noise, enhance))??;
        self.run_voice(job, progress)
    }

    /// Put the clip's voice, and with `keep_rest` everything else, on
    /// clips of their own under it; the clip goes silent: one undo step.
    /// Slow, and it needs the voice model: call it off the main thread.
    pub fn isolate_voice(
        &self,
        clip_id: String,
        keep_rest: bool,
        progress: Arc<dyn AiProgress>,
    ) -> Result<(), EditorError> {
        let segment = SegmentId::new(clip_id);
        let job = self.run(move |host| host.isolating_voice(&segment, keep_rest))??;
        self.run_voice(Some(job), progress)
    }

    /// How many cleaned sounds the clips ask for that the project lacks:
    /// a clip was trimmed longer, or its Reduce noise or Enhance voice
    /// came from another device. Those clips play their file uncleaned
    /// until [`Self::sweep_voices`] makes the sounds, and an export is
    /// refused meanwhile. After an edit ask with `for_export` false, which
    /// leaves the sounds an earlier sweep failed at or was stopped on;
    /// before an export ask with it true, which counts those again and
    /// closes a compound open for editing, as the export does.
    pub fn voice_sweep_due(&self, for_export: bool) -> Result<u32, EditorError> {
        let job = self.run(move |host| host.sweeping_voices(for_export))??;
        Ok(job.map_or(0, |job| u32::try_from(job.sounds()).unwrap_or(u32::MAX)))
    }

    /// Make the sounds [`Self::voice_sweep_due`] counts, on one job; none
    /// due does nothing. Slow, and it needs the voice model: call it off
    /// the main thread. Nothing in the draft changes: each clip plays its
    /// sound once made. A sweep that fails or is stopped keeps the sounds
    /// it made, and the rest wait for an export or the clip's own Clean
    /// again.
    pub fn sweep_voices(
        &self,
        for_export: bool,
        progress: Arc<dyn AiProgress>,
    ) -> Result<(), EditorError> {
        let Some(job) = self.run(move |host| host.sweeping_voices(for_export))?? else {
            return Ok(());
        };
        if !cutlass_ffi::ai_model_ready(&self.home, AiModel::Voice) {
            return Err(EditorError::Failed {
                message: format!(
                    "the {} model is not on this phone",
                    AiModel::Voice.tools_on(AiDevice::Phone)
                ),
            });
        }
        let heard = Heard {
            progress,
            stopped: AtomicBool::new(false),
        };
        let ran = job.run(&self.home.models(), &heard);
        if ran.is_err() {
            self.run(move |host| host.hold_voices(&job))?;
        }
        Ok(ran?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::{AiModelKind, ai_model_question};

    #[test]
    fn the_voices_and_targets_are_the_desktops() {
        let filters = voice_filters();
        let characters = voice_characters();
        assert_eq!(filters.len(), cutlass_ffi::VOICE_FILTERS.len());
        assert_eq!(characters.len(), cutlass_ffi::VOICE_CHARACTERS.len());
        assert_eq!(filters[0].name, "Deep");
        assert_eq!(characters[0].id, "chipmunk");
        // No id is offered twice, or a clip could not say which it has.
        let mut ids: Vec<&str> = filters
            .iter()
            .chain(&characters)
            .map(|voice| voice.id.as_str())
            .collect();
        ids.sort_unstable();
        let count = ids.len();
        ids.dedup();
        assert_eq!(ids.len(), count);
        assert_eq!(
            normalize_targets().first(),
            Some(&Normalize::DEFAULT_TARGET)
        );
        assert_eq!(enhance_voice_default(), 75.0);
    }

    #[test]
    fn the_voice_model_asks_before_its_download_and_names_its_size() {
        assert_eq!(AiModel::from(AiModelKind::Voice), AiModel::Voice);
        let question = ai_model_question(AiModelKind::Voice);
        assert!(
            question.starts_with("Reduce noise, Enhance voice and Isolate voice needs"),
            "{question}"
        );
        assert!(question.contains("8 MB"), "{question}");
    }
}
