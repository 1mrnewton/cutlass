//! The slow jobs picks start, as every shell runs them off its editor's
//! thread: load the models, then make a clip's matte (Remove BG) or its
//! filled video (AI remove) into the project. Neither writes the draft;
//! the preview and export find the file once it is there. `progress`
//! hears the share done and stops the job by answering `false`.
//!
//! The box tracker that steers tracking is loaded once a process and
//! shared by every track after.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use cutlass_effects::MattingMode;
use cutlass_encode::EncodeFactory;
use cutlass_eval::{Finders, MatteAsk, ReaderFactory, RemoveAsk};
use cutlass_vision::{Compute, EnhanceJobError, Follower, Matter, MobileSam};

/// Why a job made nothing: `None` when it was stopped, else what went
/// wrong.
pub type Stopped = Option<String>;

fn stopped_or(error: EnhanceJobError) -> Stopped {
    match error {
        EnhanceJobError::Stopped => None,
        error => Some(error.to_string()),
    }
}

/// Auto removal's model, BiRefNet_lite, from `dir`.
///
/// # Errors
///
/// Why it did not load.
pub fn load_matter(dir: &Path, compute: Compute) -> Result<Box<dyn Matter + Send>, String> {
    let model = cutlass_vision::Matting::load_at(dir, compute, cutlass_vision::MATTING_SIDE)
        .map_err(|error| error.to_string())?;
    Ok(Box::new(model))
}

/// The follower, SAM 2.1 tiny, from `dir`.
///
/// # Errors
///
/// Why it did not load.
pub fn load_follower(dir: &Path, compute: Compute) -> Result<Box<dyn Follower + Send>, String> {
    load_follower_at(dir, compute, FollowAt::TRAINED)
}

/// The side the follower reads frames at and how many frames before each
/// it looks back at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FollowAt {
    pub side: u32,
    pub recent: usize,
    /// In 16-bit floats, on a GPU trusted with them.
    pub half: bool,
}

impl FollowAt {
    /// As SAM 2.1 was trained: 1024 a side, six frames back.
    pub const TRAINED: Self = Self {
        side: cutlass_vision::FOLLOW_SIDE,
        recent: 6,
        half: false,
    };
    /// A phone following a video: 640 a side, three frames back, about a
    /// third of the work. On a real clip it kept what the trained setting
    /// keeps at IoU 0.94 to 0.98; 576 and 512 a side each lost an object.
    /// In 32-bit floats: 16-bit ones were a quarter quicker on a cool
    /// iPhone 16 Pro Max, but once it warmed a whole clip ran at 0.8 s a
    /// frame where 32-bit floats kept 0.47 s.
    pub const PHONE_VIDEO: Self = Self {
        side: 640,
        recent: 3,
        half: false,
    };
}

/// The follower from `dir`, reading frames as `at` says.
///
/// # Errors
///
/// Why it did not load.
pub fn load_follower_at(
    dir: &Path,
    compute: Compute,
    at: FollowAt,
) -> Result<Box<dyn Follower + Send>, String> {
    let model = cutlass_vision::FollowModel::load_sized(dir, compute, at.side, at.recent, at.half)
        .map_err(|error| error.to_string())?;
    Ok(Box::new(model))
}

/// Which model makes Auto removal's mattes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AutoMatter {
    /// BiRefNet_lite, whatever the clip: what a photo is cut with.
    Subject,
    /// Portrait matting (MODNet): many times lighter, made for people.
    /// Its mattes are kept as its own.
    Portrait,
    /// Routed ([`cutlass_vision::route_clip`]): a clip of only people is
    /// cut by the person finder in `people` (PP-HumanSeg), every other by
    /// BiRefNet_lite, after reading up to `samples` of its frames with
    /// both. A photo is always cut by BiRefNet_lite, and so is every clip
    /// when the person finder is not in `people`.
    Routed { people: PathBuf, samples: usize },
    /// BiRefNet_lite read at `side` instead of its own 1024, whatever the
    /// clip: for timing smaller reads on a phone. Its mattes are kept under
    /// that model and size, which eval does not look for yet.
    SubjectAt { side: u32 },
}

/// The share of Auto removal's progress bar routing a clip takes.
const ROUTING_SHARE: f32 = 0.1;

/// Make `ask`'s matte in the project at `root`: Auto removal's model, as
/// `auto` says, from `auto_dir`, or the follower from `follow_dir`, read
/// as `follow_at` says, for Custom removal. `loaded` hears when the model is in and the clip is
/// being read.
///
/// # Errors
///
/// `None` when `progress` stopped it, else why it failed. No matte is
/// left behind.
#[allow(clippy::too_many_arguments)]
pub fn make_matte(
    auto_dir: &Path,
    auto: &AutoMatter,
    follow_dir: &Path,
    follow_at: FollowAt,
    compute: Compute,
    readers: &ReaderFactory,
    encoders: &EncodeFactory,
    ask: &MatteAsk,
    root: &Path,
    loaded: &mut dyn FnMut(),
    progress: &mut dyn FnMut(f32) -> bool,
) -> Result<PathBuf, Stopped> {
    if ask.matting.mode == MattingMode::Custom {
        let mut follower = load_follower_at(follow_dir, compute, follow_at).map_err(Some)?;
        loaded();
        cutlass_vision::follow_clip(readers, encoders, follower.as_mut(), ask, root, progress)
            .map_err(stopped_or)
    } else if let AutoMatter::Routed { people, samples } = auto
        && !ask.still
        && cutlass_vision::HumanSeg::present(people)
    {
        routed(
            auto_dir, people, *samples, compute, readers, encoders, ask, root, loaded, progress,
        )
    } else if let AutoMatter::SubjectAt { side } = auto {
        let mut matter = cutlass_vision::Matting::load_at(auto_dir, compute, *side)
            .map_err(|error| Some(error.to_string()))?;
        loaded();
        let key = ask.key_by(matter.id());
        cutlass_vision::matte_clip_as(readers, encoders, &mut matter, ask, &key, root, progress)
            .map_err(stopped_or)
    } else if *auto == AutoMatter::Portrait {
        let mut matter = cutlass_vision::Portrait::load(auto_dir, compute)
            .map_err(|error| Some(error.to_string()))?;
        loaded();
        let key = ask.key_by(cutlass_eval::MATTE_PORTRAIT_MODEL);
        cutlass_vision::matte_clip_as(readers, encoders, &mut matter, ask, &key, root, progress)
            .map_err(stopped_or)
    } else {
        let mut matter = load_matter(auto_dir, compute).map_err(Some)?;
        loaded();
        cutlass_vision::matte_clip(readers, encoders, matter.as_mut(), ask, root, progress)
            .map_err(stopped_or)
    }
}

/// Auto removal routed: both models from `auto_dir` and `people`, `ask`'s
/// clip read at up to `samples` frames to choose, then its matte made by
/// the one chosen, kept under its own name.
#[allow(clippy::too_many_arguments)]
fn routed(
    auto_dir: &Path,
    people: &Path,
    samples: usize,
    compute: Compute,
    readers: &ReaderFactory,
    encoders: &EncodeFactory,
    ask: &MatteAsk,
    root: &Path,
    loaded: &mut dyn FnMut(),
    progress: &mut dyn FnMut(f32) -> bool,
) -> Result<PathBuf, Stopped> {
    let finder =
        cutlass_vision::HumanSeg::load(people, compute).map_err(|error| Some(error.to_string()))?;
    let mut finder = cutlass_vision::People::new(finder);
    let mut subject = load_matter(auto_dir, compute).map_err(Some)?;
    loaded();
    let route = cutlass_vision::route_clip(
        readers,
        &mut finder,
        subject.as_mut(),
        ask,
        samples,
        &mut |done| progress(done * ROUTING_SHARE),
    )
    .map_err(stopped_or)?;
    cutlass_logger::info!("Remove BG: {route:?} for {}", ask.source.display());
    let mut rest = |done: f32| progress(ROUTING_SHARE + done * (1.0 - ROUTING_SHARE));
    match route {
        cutlass_vision::Route::People => {
            // Its GPU buffers go before the clip is read.
            drop(subject);
            let key = ask.key_by(cutlass_vision::PEOPLE_MODEL);
            cutlass_vision::matte_clip_as(
                readers,
                encoders,
                &mut finder,
                ask,
                &key,
                root,
                &mut rest,
            )
            .map_err(stopped_or)
        }
        cutlass_vision::Route::Subject => {
            drop(finder);
            cutlass_vision::matte_clip(readers, encoders, subject.as_mut(), ask, root, &mut rest)
                .map_err(stopped_or)
        }
    }
}

/// Make `ask`'s filled video in the project at `root`, with the follower
/// from `follow_dir` and LaMa from `fill_dir`.
///
/// # Errors
///
/// `None` when `progress` stopped it, else why it failed.
#[allow(clippy::too_many_arguments)]
pub fn make_removed(
    select_dir: &Path,
    follow_dir: &Path,
    fill_dir: &Path,
    compute: Compute,
    readers: &ReaderFactory,
    encoders: &EncodeFactory,
    ask: &RemoveAsk,
    root: &Path,
    loaded: &mut dyn FnMut(),
    progress: &mut dyn FnMut(f32) -> bool,
) -> Result<PathBuf, Stopped> {
    if ask.still {
        // A photo holds one model at a time beside its full-size picture.
        // Its hole is what the selection model showed while picking, so
        // the fill takes out what the user saw picked: the follower, given
        // the same tap, can find another part of it (a face where the
        // selection was the whole person).
        return cutlass_vision::remove_photo(
            readers,
            &mut || {
                let boxed: Box<dyn Follower + Send> = if select_dir
                    .join(cutlass_vision::MOBILE_SAM_WEIGHTS)
                    .is_file()
                {
                    Box::new(cutlass_vision::Selected(MobileSam::load(
                        select_dir, compute,
                    )?))
                } else {
                    Box::new(cutlass_vision::FollowModel::load(follow_dir, compute)?)
                };
                Ok(boxed)
            },
            &mut || cutlass_vision::Inpainter::load(fill_dir, compute),
            ask,
            root,
            loaded,
            progress,
        )
        .map_err(stopped_or);
    }
    let mut follower = load_follower(follow_dir, compute).map_err(Some)?;
    let fill = cutlass_vision::Inpainter::load(fill_dir, compute)
        .map_err(|error| Some(error.to_string()))?;
    loaded();
    cutlass_vision::remove_clip(
        readers,
        encoders,
        follower.as_mut(),
        &fill,
        ask,
        root,
        progress,
    )
    .map_err(stopped_or)
}

/// The box tracker's network, loaded from `dir` the first time and kept;
/// `None` while its files are missing, when tracking is the points' alone.
fn box_tracker(dir: &Path) -> Option<Arc<cutlass_vision::NanoTrack>> {
    static NET: Mutex<Option<(PathBuf, Arc<cutlass_vision::NanoTrack>)>> = Mutex::new(None);
    let mut net = NET.lock().ok()?;
    if let Some((at, loaded)) = net.as_ref()
        && at == dir
    {
        return Some(Arc::clone(loaded));
    }
    if !crate::PickModel::Track.ready_in(dir) {
        return None;
    }
    match cutlass_vision::NanoTrack::load(dir) {
        Ok(loaded) => {
            let loaded = Arc::new(loaded);
            *net = Some((dir.to_path_buf(), Arc::clone(&loaded)));
            Some(loaded)
        }
        Err(error) => {
            cutlass_logger::warn!("the box tracker did not load: {error}");
            None
        }
    }
}

/// Runs `track` with the box tracker from `dir` steering the points when
/// its files are there.
pub fn with_box_tracker<T>(dir: Option<&Path>, track: impl FnOnce(Option<Finders<'_>>) -> T) -> T {
    match dir.and_then(box_tracker) {
        Some(net) => track(Some(&|| {
            Box::new(cutlass_vision::NanoFinder::new(Arc::clone(&net)))
        })),
        None => track(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_models_fail_with_a_reason_before_any_frame_is_read() {
        let none = std::env::temp_dir().join(format!("cutlass-picks-none-{}", std::process::id()));
        assert!(load_matter(&none, Compute::Cpu).is_err());
        assert!(load_follower(&none, Compute::Cpu).is_err());
        // No box tracker: tracking runs on its points alone.
        assert!(with_box_tracker(Some(&none), |finders| finders.is_none()));
        assert!(with_box_tracker(None, |finders| finders.is_none()));
    }
}
