//! A clip's copy: Enhance quality, Reduce image noise, Remove flicker,
//! Optical flow and Motion blur. A clip with more than one on has one copy,
//! evened, denoised, filled, then enhanced, made by
//! [`cutlass_vision::enhance_clip`] into the project's resources, where the
//! preview and export draw the clip from. Trimming or splitting the clip
//! keeps its copy; a wider trim, another level or, with Optical flow,
//! another speed asks for a new one.

use std::path::Path;

use cutlass_encode::EncodeFactory;
use cutlass_engine::ReaderFactory;
use cutlass_eval::{CopyLevels, EnhanceAsk, clip_copy_ask};
use cutlass_model::{Algorithm, Draft, MaterialRef, MotionBlur, SegmentId, TrackAttribute};
use cutlass_store::find_enhanced;
use cutlass_vision::{Compute, CopyModels, Denoiser, Enhancer, Interpolator, enhance_clip};

use crate::{AiModel, Device, Job, JobError, LOADING, ModelDirs, PROCESSING, need};

/// A clip's levels: Enhance quality, Reduce image noise, Remove flicker,
/// the Optical flow frame rate and Motion blur.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClipLevels {
    pub enhance: i64,
    pub denoise: i64,
    pub deflicker: i64,
    pub interpolate: i64,
    pub motion_blur: Option<MotionBlur>,
}

impl ClipLevels {
    /// The models a copy at these levels loads.
    #[must_use]
    pub fn models(&self) -> Vec<AiModel> {
        let mut models = Vec::new();
        if self.enhance > 0 {
            models.push(AiModel::Enhance);
        }
        if self.denoise > 0 {
            models.push(AiModel::Denoise);
        }
        if self.interpolate > 0 || self.motion_blur.is_some() {
            models.push(AiModel::Interpolate);
        }
        models
    }

    /// Whether these levels were set with tools `device` does not offer,
    /// so a copy at them cannot be made there: a clip enhanced on a
    /// computer keeps its levels and its copy on a phone, which leaves
    /// them, and its Remove flicker, as they are.
    #[must_use]
    pub fn made_elsewhere(&self, device: Device) -> bool {
        self.models().into_iter().any(|model| !device.loads(model))
    }

    /// The levels as an ask reads them.
    #[must_use]
    pub fn copy(&self) -> CopyLevels<'_> {
        CopyLevels {
            level: self.enhance,
            denoise: self.denoise,
            deflicker: self.deflicker,
            interpolate: self.interpolate,
            motion_blur: self.motion_blur.as_ref(),
        }
    }

    /// Whether any is on, so the clip draws from a copy.
    #[must_use]
    pub fn any(&self) -> bool {
        self.copy().any()
    }
}

/// The movie clip `segment_id` plays, with its file's material; `None`
/// for a photo, a 3D model, a sound, or a clip that is not in `draft`.
fn movie<'a>(draft: &'a Draft, segment_id: &SegmentId) -> Option<&'a cutlass_model::MaterialVideo> {
    let segment = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == segment_id)?;
    match draft.materials.get(segment.material_id.as_str()) {
        Some(MaterialRef::Video(video)) if video.has_frames() => Some(video),
        _ => None,
    }
}

/// Whether `segment_id` is a movie clip, which can have a copy, depth or
/// subject.
#[must_use]
pub fn is_movie(draft: &Draft, segment_id: &SegmentId) -> bool {
    movie(draft, segment_id).is_some()
}

/// Clip `segment_id`'s levels in `draft`, all 0 when it is not a movie.
#[must_use]
pub fn clip_levels(draft: &Draft, segment_id: &SegmentId) -> ClipLevels {
    let Some(video) = movie(draft, segment_id) else {
        return ClipLevels::default();
    };
    let level = |algorithm: Option<&Algorithm>| algorithm.map_or(0, |algorithm| algorithm.level);
    ClipLevels {
        enhance: level(video.enhance()),
        denoise: level(video.denoise()),
        deflicker: level(video.deflicker()),
        interpolate: level(video.interpolate()),
        motion_blur: video.motion_blur(),
    }
}

/// Every movie clip on an unlocked lane, in lane order.
#[must_use]
pub fn movie_clips(draft: &Draft) -> Vec<SegmentId> {
    draft
        .tracks
        .iter()
        .filter(|track| !track.attribute.contains(TrackAttribute::LOCK))
        .flat_map(|track| &track.segments)
        .filter(|segment| is_movie(draft, &segment.id))
        .map(|segment| segment.id.clone())
        .collect()
}

/// The copies `clips` at their levels ask for that the project at `root`
/// lacks, each once. A clip with no level on asks for none. One clip is
/// refused when its copy cannot be asked for; of several, such a clip is
/// left out (and logged), and refused only when none is left.
///
/// # Errors
///
/// Why the copy could not be asked for, for the user.
pub fn missing_copies(
    draft: &Draft,
    root: &Path,
    clips: &[(SegmentId, ClipLevels)],
) -> Result<Vec<EnhanceAsk>, String> {
    let wanted: Vec<_> = clips.iter().filter(|(_, levels)| levels.any()).collect();
    let mut asks: Vec<EnhanceAsk> = Vec::new();
    let (mut asked, mut refused) = (0, None);
    for (segment_id, levels) in &wanted {
        match clip_copy_ask(draft, Some(root), segment_id, &levels.copy()) {
            Ok(ask) => {
                asked += 1;
                if !asks.contains(&ask) && find_enhanced(root, &ask.key(), &ask.range).is_none() {
                    asks.push(ask);
                }
            }
            Err(error) => {
                cutlass_logger::warn!("{segment_id}: {error}");
                refused = Some(error.to_string());
            }
        }
    }
    if let Some(error) = refused
        && (wanted.len() == 1 || asked == 0)
    {
        return Err(error);
    }
    Ok(asks)
}

/// The models `asks` load. Remove flicker alone loads none.
#[must_use]
pub fn copy_models(asks: &[EnhanceAsk]) -> Vec<AiModel> {
    let mut models = Vec::new();
    if asks.iter().any(|ask| ask.level > 0) {
        models.push(AiModel::Enhance);
    }
    if asks.iter().any(|ask| ask.denoise > 0) {
        models.push(AiModel::Denoise);
    }
    if asks
        .iter()
        .any(|ask| ask.interpolate > 0 || ask.motion_blur.is_some())
    {
        models.push(AiModel::Interpolate);
    }
    models
}

/// Load what `asks` need from `dirs` on `compute`, and make each copy into
/// the project at `root`, one after the other. `job` hears the stages and
/// the share done over all of them. A stopped or failed job leaves no
/// half-made copy behind; copies finished before it stay.
///
/// # Errors
///
/// [`JobError::Stopped`] when `job` asked, or why it failed.
pub fn make_copies(
    readers: &ReaderFactory,
    encoders: &EncodeFactory,
    dirs: ModelDirs<'_>,
    compute: Compute,
    asks: &[EnhanceAsk],
    root: &Path,
    job: &dyn Job,
) -> Result<(), JobError> {
    if asks.is_empty() {
        return Ok(());
    }
    let wanted = copy_models(asks);
    need(dirs, &wanted)?;
    if !wanted.is_empty() {
        job.stage(LOADING);
    }
    let started = std::time::Instant::now();
    let uses = |model: AiModel| wanted.contains(&model);
    let enhancer = uses(AiModel::Enhance)
        .then(|| Enhancer::load(&dirs(AiModel::Enhance), compute))
        .transpose()?;
    let denoiser = uses(AiModel::Denoise)
        .then(|| Denoiser::load(&dirs(AiModel::Denoise), compute))
        .transpose()?;
    let interpolator = uses(AiModel::Interpolate)
        .then(|| Interpolator::load(&dirs(AiModel::Interpolate), compute))
        .transpose()?;
    if !wanted.is_empty() {
        cutlass_logger::info!(
            "{wanted:?} loaded on the {compute:?} in {:.1?}",
            started.elapsed()
        );
    }
    job.stage(PROCESSING);
    let models = CopyModels {
        enhancer: enhancer.as_ref(),
        denoiser: denoiser.as_ref(),
        interpolator: interpolator.as_ref(),
    };
    let share = 1.0 / asks.len() as f32;
    for (index, ask) in asks.iter().enumerate() {
        let started = std::time::Instant::now();
        enhance_clip(readers, encoders, models, ask, root, &mut |done| {
            job.fraction((index as f32 + done) * share);
            !job.cancelled()
        })?;
        cutlass_logger::info!(
            "a copy (enhance {}, denoise {}, deflicker {}, flow {}) of {:.1} s made on the {compute:?} in {:.1?}",
            ask.level,
            ask.denoise,
            ask.deflicker,
            ask.interpolate,
            ask.range.duration.0 as f64 / 1e6,
            started.elapsed()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_off_need_no_copy_and_each_level_loads_its_model() {
        assert!(!ClipLevels::default().any());
        let on = ClipLevels {
            deflicker: 1,
            ..ClipLevels::default()
        };
        assert!(on.any());
        assert!(copy_models(&[]).is_empty());
    }

    #[test]
    fn levels_a_phone_cannot_make_were_made_elsewhere() {
        let flicker = ClipLevels {
            deflicker: 1,
            ..ClipLevels::default()
        };
        assert!(flicker.models().is_empty());
        assert!(!flicker.made_elsewhere(Device::Phone));
        let denoised = ClipLevels {
            denoise: 1,
            ..flicker
        };
        assert_eq!(denoised.models(), [AiModel::Denoise]);
        assert!(denoised.made_elsewhere(Device::Phone));
        assert!(!denoised.made_elsewhere(Device::Desktop));
        let blurred = ClipLevels {
            motion_blur: Some(MotionBlur {
                blur: 0.5,
                blend: 0.0,
                direction: MotionBlur::BOTH,
                times: 4,
            }),
            ..ClipLevels::default()
        };
        assert_eq!(blurred.models(), [AiModel::Interpolate]);
    }

    #[test]
    fn a_missing_model_is_named_before_anything_loads() {
        struct Quiet;
        impl Job for Quiet {
            fn stage(&self, text: &str) {
                panic!("a stage began: {text}");
            }
            fn fraction(&self, _: f32) {}
            fn cancelled(&self) -> bool {
                false
            }
        }
        let nowhere = std::env::temp_dir().join("cutlass-ai-no-models");
        let dirs = |model: AiModel| nowhere.join(model.folder());
        let ask = EnhanceAsk {
            source: nowhere.join("clip.mp4"),
            range: cutlass_model::TimeRange::new(0, 1_000_000),
            rate: 30.0,
            level: 1,
            denoise: 0,
            deflicker: 0,
            interpolate: 0,
            motion_blur: None,
            keyed_blur: Vec::new(),
        };
        assert_eq!(copy_models(std::slice::from_ref(&ask)), [AiModel::Enhance]);
        let error = make_copies(
            &ReaderFactory::new(),
            &EncodeFactory::new(),
            &dirs,
            Compute::Cpu,
            &[ask],
            &nowhere,
            &Quiet,
        )
        .unwrap_err();
        assert_eq!(
            error,
            JobError::Failed("the Enhance quality model is not on this device".to_owned())
        );
    }
}
