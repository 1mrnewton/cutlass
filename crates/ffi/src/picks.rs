//! Remove BG and AI remove on a phone, split as Stabilize is so the editor
//! is never held while a model works: [`PhoneHost`] reads and stores what
//! the user picked on the editor's thread, and a [`PhonePickJob`] makes
//! the clip's matte or filled video on any thread. The settings land as
//! one undo step first; the preview cuts or fills the clip as soon as the
//! job's file is in the project, as on the desktop.
//!
//! Taps select the object under them on one frame with MobileSAM, which
//! reads the frame once and answers each later tap at once
//! ([`PhoneSelecting`]); the taps become a pick, followed through the clip.
//! Strokes painted on the preview become a pick too. The shared side is
//! `cutlass_picks`.

use std::path::{Path, PathBuf};

use cutlass_effects::{
    Matting, MattingMode, Pick, PickClick, Removal, Selection, segment_matting, segment_removal,
};
use cutlass_engine::ReaderFactory;
use cutlass_eval::{MatteAsk, Missing, RemoveAsk};
use cutlass_model::{MaterialId, MaterialRef, Micros, TimeRange};
use cutlass_picks::PickModel;
use cutlass_picks::jobs::FollowAt;
use cutlass_picks::pick::{PickRow, clip_point_on, unit_of_clip};
use cutlass_picks::select::{ClipClick, FrameKey, SelectModel};
use cutlass_session::{Request, SegmentId};
use cutlass_storage::Home;
use cutlass_store::find_removed;
use cutlass_vision::Compute;

use crate::{FfiError, PhoneHost, clip, media};

fn refused(reason: impl Into<String>) -> FfiError {
    FfiError::Refused {
        reason: reason.into(),
    }
}

fn from_picks(refused: cutlass_picks::Refused) -> FfiError {
    FfiError::Refused { reason: refused.0 }
}

/// Said by an export while a clip's background is still to be removed.
pub const UNCUT: &str = "a clip's background is still to be removed; finish it in the clip's \
     Remove BG, or turn Remove BG off (a clip in a compound clip is opened there first)";

/// Said by an export while what AI remove takes out of a photo is still in
/// it.
pub const UNFILLED: &str = "a photo still shows what AI remove is to take out; finish it in the \
     clip's AI remove, or turn AI remove off (a clip in a compound clip is opened there first)";

/// Said by an export while what AI remove takes out of a video is still in
/// it: a phone fills photos only, so there is no tool here to send to.
pub const UNFILLED_VIDEO: &str = "a video still shows what AI remove is to take out, and a phone \
     does that for photos only; finish it in Cutlass on a computer, or delete the clip";

/// Which tool picks go to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhonePickFor {
    /// Remove BG's Custom removal: what to keep.
    Keep,
    /// AI remove: what to take out.
    Remove,
}

/// A feature whose models a phone downloads together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhonePickFeature {
    /// Remove BG's Auto removal on a video.
    AutoRemoval,
    /// Remove BG's Auto removal on a photo, by the desktop's model.
    AutoRemovalPhoto,
    /// Remove BG's Custom removal: select by taps, follow through the clip.
    CustomRemoval,
    /// AI remove: select, follow, fill.
    AiRemove,
    /// Tracking: the box tracker, the detectors, select by a tap.
    Tracking,
    /// Retouch: the face detector.
    Retouch,
}

/// Auto removal's models on a phone for a video, routed as on the
/// desktop: a clip of only people is cut by the person finder, 17 ms a
/// frame on an iPhone 16 Pro Max's GPU (MODNet, which cut every phone
/// video before, took 161); any other by the desktop's own model, about
/// 0.86 s a frame there, slow but cut right where MODNet cut a pet or a
/// car as if it were a person.
pub const PHONE_AUTO: &[PickModel] = &[PickModel::People, PickModel::Auto];

/// Auto removal's model on a phone for a photo: the desktop's own
/// (BiRefNet_lite), so a photo is cut as the desktop cuts it, any subject
/// and not only people. One picture is worth its second or so.
pub const PHONE_AUTO_PHOTO: &[PickModel] = &[PickModel::Auto];

/// The most frames of a video a phone reads to route it: about 2.6 s on
/// an iPhone 16 Pro Max.
pub const PHONE_ROUTE_SAMPLES: usize = 3;

/// Auto removal's models on a phone for a clip that is a photo (`still`)
/// or not.
#[must_use]
pub const fn phone_auto(still: bool) -> &'static [PickModel] {
    if still { PHONE_AUTO_PHOTO } else { PHONE_AUTO }
}

/// When not 0, a phone video's Auto removal is BiRefNet_lite read at this
/// side, not routed: set by the bench to time smaller reads on a phone.
static BENCH_AUTO_SIDE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Make a phone video's Auto removal BiRefNet_lite read at `side`, or
/// routed again with 0. For the bench only.
pub fn set_bench_auto_side(side: u32) {
    BENCH_AUTO_SIDE.store(side, std::sync::atomic::Ordering::Relaxed);
}

/// Whether every model in `models` is in `folder`.
fn all_ready(models: &[PickModel], folder: &Path) -> bool {
    models.iter().all(|model| model.ready(folder))
}

/// The most a phone may take to follow one frame of a video, timed cool
/// over a few frames, for Custom removal to be offered on videos there.
/// The rule is a whole clip at 0.4 s a frame (a ten-second clip at 30
/// frames a second in about two minutes), and a whole clip runs slower
/// than a few frames: on an iPhone 16 Pro Max that timed 341 ms, a
/// 391-frame clip ran at 0.47 s a frame at best (1.38 times) and up to
/// 1 s once the phone warmed. So 400 ms over 1.38. Photos are one frame
/// and are always offered.
pub const FOLLOW_LIMIT_MS: f64 = 290.0;

/// Where this phone's follower speed is kept, beside its GPU check: named
/// for the setting it was timed at, so a new setting is timed again.
fn follow_record(folder: &Path) -> PathBuf {
    let device: String = crate::ai::device_name()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    let at = FollowAt::PHONE_VIDEO;
    let floats = if at.half { 16 } else { 32 };
    folder.join(format!(
        "follow-{}-{}-f{floats}-{device}.txt",
        at.side, at.recent
    ))
}

fn read_follow(folder: &Path) -> Option<f64> {
    std::fs::read_to_string(follow_record(folder))
        .ok()?
        .trim()
        .parse()
        .ok()
}

/// How long this phone took to follow a frame of a video, in ms, once it
/// was measured.
#[must_use]
pub fn follow_ms(home: &Home) -> Option<f64> {
    read_follow(&home.gpu_checks())
}

/// Whether Custom removal is offered on a video on this phone: until it
/// is measured it is, and then only within [`FOLLOW_LIMIT_MS`].
#[must_use]
pub fn custom_on_video(home: &Home) -> bool {
    follow_ms(home).is_none_or(|ms| ms <= FOLLOW_LIMIT_MS)
}

/// Measures how long this phone takes to follow a frame of a video, as
/// Custom removal follows one, and keeps it: a few seconds. `None` while
/// the follower is not on the phone.
#[must_use]
pub fn check_follow(home: &Home) -> Option<f64> {
    let models = home.models();
    if !PickModel::Follow.ready(&models) {
        return None;
    }
    measure_follow(&models, &home.gpu_checks(), crate::ai_compute(home))
}

fn measure_follow(models: &Path, folder: &Path, compute: Compute) -> Option<f64> {
    match cutlass_picks::bench::follow_frame_ms(
        models,
        compute,
        FollowAt::PHONE_VIDEO,
        Some(FOLLOW_LIMIT_MS),
    ) {
        Ok(ms) => {
            cutlass_logger::info!(
                "picks: this phone follows a video frame in {ms:.0} ms on the {compute:?}; \
                 Custom removal on videos is {}",
                if ms <= FOLLOW_LIMIT_MS {
                    "offered"
                } else {
                    "not offered"
                }
            );
            let _ = std::fs::create_dir_all(folder);
            let _ = std::fs::write(follow_record(folder), format!("{ms:.1}"));
            Some(ms)
        }
        Err(error) => {
            cutlass_logger::warn!("picks: the follower could not be timed: {error}");
            None
        }
    }
}

impl PhonePickFeature {
    /// The models it needs.
    #[must_use]
    pub fn models(self) -> &'static [PickModel] {
        use cutlass_vision::Part;
        match self {
            Self::AutoRemoval => PHONE_AUTO,
            Self::AutoRemovalPhoto => PHONE_AUTO_PHOTO,
            Self::CustomRemoval => &[PickModel::Select, PickModel::Follow],
            Self::AiRemove => &[PickModel::Select, PickModel::Follow, PickModel::Inpaint],
            Self::Tracking => &[
                PickModel::Track,
                PickModel::Detect(Part::Face),
                PickModel::Detect(Part::Body),
                PickModel::Detect(Part::Hand),
                PickModel::Select,
            ],
            Self::Retouch => &[PickModel::Detect(Part::Face)],
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::AutoRemoval | Self::AutoRemovalPhoto => "Auto removal",
            Self::CustomRemoval => "Custom removal",
            Self::AiRemove => "AI remove",
            Self::Tracking => "Tracking",
            Self::Retouch => "Retouch",
        }
    }
}

/// Whether every model `feature` needs is on this phone.
#[must_use]
pub fn pick_models_ready(home: &Home, feature: PhonePickFeature) -> bool {
    let models = home.models();
    feature.models().iter().all(|model| model.ready(&models))
}

/// What to ask before `feature`'s models download; `None` when they are
/// all here.
#[must_use]
pub fn pick_models_question(home: &Home, feature: PhonePickFeature) -> Option<String> {
    cutlass_picks::models::question(feature.name(), feature.models(), &home.models())
}

/// Download the models `feature` lacks, each from its pinned source and
/// checked, into the `Models` folder. `fraction` hears the share of all
/// the bytes in; `cancelled` stops it, keeping what came in.
///
/// # Errors
///
/// [`FfiError::Refused`] with why; "stopped" when cancelled.
pub fn download_pick_models(
    home: &Home,
    feature: PhonePickFeature,
    cancelled: &dyn Fn() -> bool,
    fraction: &dyn Fn(f32),
) -> Result<(), FfiError> {
    crate::home::measure_free_room();
    let models = home.models();
    let missing: Vec<_> = feature
        .models()
        .iter()
        .map(|model| (*model, model.bytes_to_fetch(&models)))
        .filter(|(_, bytes)| *bytes > 0)
        .collect();
    // Every model the tool lacks or none: asked model by model, the first
    // came in before a later one was refused. But not one another project
    // has in hand, which is waited for below: its room was asked for there,
    // and a download that is in and being unpacked counted as all missing.
    cutlass_download::room_for(
        missing
            .iter()
            .filter(|(model, _)| !cutlass_download::at_work_in(&models.join(model.folder())))
            .flat_map(|(model, _)| model.downloads()),
        &models,
    )
    .map_err(refused)?;
    let total: u64 = missing.iter().map(|(_, bytes)| bytes).sum::<u64>().max(1);
    let mut before = 0_u64;
    for (model, bytes) in missing {
        let share = |part: f32| {
            #[allow(clippy::cast_precision_loss)]
            let done = (before as f32 + part * bytes as f32) / total as f32;
            fraction(done.min(1.0));
        };
        let folder = models.join(model.folder());
        cutlass_download::one_at_a_time(&folder, cancelled, &share, |share| {
            download_pick_model(model, &models, cancelled, share)
        })
        .map_err(|reason| {
            if cancelled() {
                refused("stopped")
            } else {
                refused(reason)
            }
        })?;
        before += bytes;
    }
    fraction(1.0);
    Ok(())
}

/// Download and install `model`, unless another project just did.
fn download_pick_model(
    model: PickModel,
    models: &Path,
    cancelled: &dyn Fn() -> bool,
    fraction: &dyn Fn(f32),
) -> Result<(), String> {
    let total = model.bytes_to_fetch(models);
    if total == 0 {
        return Ok(());
    }
    let mut before = 0_u64;
    for file in model.downloads() {
        let fetched = cutlass_download::fetch_model(file, models, cancelled, &|part| {
            #[allow(clippy::cast_precision_loss)]
            fraction((before as f32 + part * file.bytes as f32) / total as f32);
        })
        .map_err(|reason| format!("the model did not download: {reason}"))?;
        cutlass_picks::models::install(file, &fetched, &models.join(file.folder))
            .map_err(|reason| format!("the model is not usable: {reason}"))?;
        before += file.bytes;
    }
    Ok(())
}

/// One pick as the panel lists it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhonePickRow {
    /// The source time of the picked frame.
    pub frame: Micros,
    /// Where the timeline shows it, when it does.
    pub at: Option<Micros>,
    pub taps: u32,
    pub strokes: u32,
}

impl From<PickRow> for PhonePickRow {
    fn from(row: PickRow) -> Self {
        Self {
            frame: row.frame,
            at: row.at,
            taps: u32::try_from(row.clicks).unwrap_or(u32::MAX),
            strokes: u32::try_from(row.strokes).unwrap_or(u32::MAX),
        }
    }
}

/// A clip's Remove BG as the panel shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct PhoneMatting {
    /// `None` while the background stays.
    pub mode: Option<MattingMode>,
    pub feather: f64,
    pub clean_up: f64,
    pub picks: Vec<PhonePickRow>,
    /// The matte is in the project, so the clip is cut.
    pub made: bool,
    /// The clip is a photo: Custom removal is always offered on one, and
    /// on a video only where [`custom_on_video`] says.
    pub photo: bool,
}

/// A clip's AI remove as the panel shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct PhoneRemoval {
    pub on: bool,
    pub grow: f64,
    pub picks: Vec<PhonePickRow>,
    /// The filled video is in the project.
    pub made: bool,
}

/// A stroke painted on the preview, in canvas pixels, before it is a pick.
#[derive(Clone, Debug, PartialEq)]
pub struct PhoneStroke {
    pub points: Vec<(f64, f64)>,
    /// The brush's size, 0 (smallest) to 1.
    pub size: f64,
    /// Paint in, or erase.
    pub keep: bool,
    /// The model finds the edge of what the brush touches.
    pub smart: bool,
}

/// A tap on the preview, in canvas pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhoneTap {
    pub x: f64,
    pub y: f64,
    /// Keep what is under it, or take it out.
    pub keep: bool,
}

/// What a job makes.
enum Making {
    Matte(MatteAsk),
    Removed(RemoveAsk),
}

/// The models that make `ask`'s matte on a phone.
fn matte_models(ask: &MatteAsk) -> &'static [PickModel] {
    match ask.matting.mode {
        MattingMode::Auto => phone_auto(ask.still),
        MattingMode::Custom => &[PickModel::Follow],
    }
}

/// The feature whose models make `ask`'s matte, to ask for their download.
fn feature_of(ask: &MatteAsk) -> PhonePickFeature {
    match (ask.matting.mode, ask.still) {
        (MattingMode::Auto, true) => PhonePickFeature::AutoRemovalPhoto,
        (MattingMode::Auto, false) => PhonePickFeature::AutoRemoval,
        (MattingMode::Custom, _) => PhonePickFeature::CustomRemoval,
    }
}

/// Whether AI remove can fill a photo from picks already made with the
/// models in `folder`.
fn fill_ready(folder: &Path) -> bool {
    all_ready(&[PickModel::Follow, PickModel::Inpaint], folder)
}

/// What an export has to cut out and fill before its frames.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PhoneMattesDue {
    /// The mattes and photo fills the movie draws with that the project
    /// lacks.
    pub count: usize,
    /// The features whose models are not on this phone yet.
    pub needs: Vec<PhonePickFeature>,
}

/// A clip's matte or filled video to make, off the editor's thread.
pub struct PhonePickJob {
    making: Making,
    root: PathBuf,
    models: PathBuf,
    /// The GPU checks folder, where the follower's speed is kept.
    checks: PathBuf,
    readers: ReaderFactory,
}

impl PhonePickJob {
    /// Whether it makes AI remove's filled video rather than a matte.
    #[must_use]
    pub fn removes(&self) -> bool {
        matches!(self.making, Making::Removed(_))
    }

    /// Whether its file is in the project already, as when a job before
    /// it in a sweep made the same one.
    #[must_use]
    pub fn made(&self) -> bool {
        match &self.making {
            Making::Matte(ask) => cutlass_eval::made_matte(&self.root, ask).is_some(),
            Making::Removed(ask) => find_removed(&self.root, &ask.key(), &ask.range).is_some(),
        }
    }

    /// Make the file, on `compute`. Slow: run it off the editor's thread.
    /// `progress` hears the share done and stops the job by answering
    /// `false`; `loaded` hears when the models are in.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] with why, or "stopped".
    pub fn run(
        &self,
        compute: Compute,
        loaded: &mut dyn FnMut(),
        progress: &mut dyn FnMut(f32) -> bool,
    ) -> Result<(), FfiError> {
        let dir = |model: PickModel| self.models.join(model.folder());
        if let Making::Matte(ask) = &self.making
            && ask.matting.mode == MattingMode::Custom
            && !ask.still
        {
            // Followed once on this phone before its first video: one too
            // slow for it is refused rather than left running for long.
            let ms = read_follow(&self.checks)
                .or_else(|| measure_follow(&self.models, &self.checks, compute));
            if let Some(ms) = ms.filter(|ms| *ms > FOLLOW_LIMIT_MS) {
                return Err(refused(format!(
                    "this phone takes {:.1} s a frame to follow a video, too slow for Custom \
                     removal here; it works on photos, and Auto removal works on videos",
                    ms / 1000.0
                )));
            }
        }
        let encoders = crate::encoders();
        // The GPU's kept buffers go back to the phone before and after:
        // what an earlier job kept, and this one's, would otherwise stay
        // (up to 2 GB), and a full-size photo, or the next job, needs it.
        release_gpu_memory();
        let made = match &self.making {
            Making::Matte(ask) => cutlass_picks::jobs::make_matte(
                &dir(PickModel::Auto),
                &if ask.still {
                    cutlass_picks::jobs::AutoMatter::Subject
                } else if let side @ 1.. =
                    BENCH_AUTO_SIDE.load(std::sync::atomic::Ordering::Relaxed)
                {
                    cutlass_picks::jobs::AutoMatter::SubjectAt { side }
                } else {
                    cutlass_picks::jobs::AutoMatter::Routed {
                        people: dir(PickModel::People),
                        samples: PHONE_ROUTE_SAMPLES,
                    }
                },
                &dir(PickModel::Follow),
                if ask.still {
                    FollowAt::TRAINED
                } else {
                    FollowAt::PHONE_VIDEO
                },
                compute,
                &self.readers,
                &encoders,
                ask,
                &self.root,
                loaded,
                progress,
            ),
            Making::Removed(ask) => cutlass_picks::jobs::make_removed(
                &dir(PickModel::Select),
                &dir(PickModel::Follow),
                &dir(PickModel::Inpaint),
                compute,
                &self.readers,
                &encoders,
                ask,
                &self.root,
                loaded,
                progress,
            ),
        };
        release_gpu_memory();
        let made = kept_if_allowed(made, progress);
        made.map(|_| ()).map_err(|stopped| match stopped {
            None => refused("stopped"),
            Some(reason) if self.removes() => {
                cutlass_logger::error!("AI remove: {reason}");
                refused(format!("the object could not be removed: {reason}"))
            }
            Some(reason) => {
                cutlass_logger::error!("Remove BG: {reason}");
                refused(format!("the background could not be removed: {reason}"))
            }
        })
    }
}

/// Ask `progress` once more whether the file a job made is kept. The jobs
/// ask after their last frame and before the file has its name, so a phone
/// that went to the background in the middle of a frame, where the GPU's
/// work is refused without an error, has said so by now and no file is
/// there. This is the same question once more for a shell that learns
/// late: refused here, the file is removed and the job counts as stopped.
/// A shell may be closed while it thinks about this one, with the file
/// kept, so it is not the place a bad frame is caught.
fn kept_if_allowed<E>(
    made: Result<PathBuf, Option<E>>,
    progress: &mut dyn FnMut(f32) -> bool,
) -> Result<PathBuf, Option<E>> {
    let file = made?;
    if progress(1.0) {
        return Ok(file);
    }
    if let Err(error) = std::fs::remove_file(&file) {
        cutlass_logger::error!("picks: {}: {error}", file.display());
    }
    Err(None)
}

/// Frees the GPU's kept buffers, saying how much went.
fn release_gpu_memory() {
    let freed = cutlass_vision::release_gpu_memory();
    if freed > 0 {
        cutlass_logger::info!("picks: freed {} MB the models kept on the GPU", freed >> 20);
    }
}

/// The frame taps select on, and the taps so far in the clip's own
/// picture: what MobileSAM reads off the editor's thread.
pub struct PhoneSelecting {
    pub segment_id: SegmentId,
    pub key: FrameKey,
    pub taps: Vec<ClipClick>,
    revision: u64,
    readers: ReaderFactory,
}

impl PhoneSelecting {
    /// The selection the taps make, with `model` (loaded once and kept by
    /// the caller). The first tap on a frame reads it, which is the slow
    /// part; later taps there only decode.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] when the frame cannot be read or the model fails.
    pub fn select(&self, model: &mut SelectModel) -> Result<Selection, FfiError> {
        model
            .select(&self.readers, &self.key, &self.taps)
            .map_err(from_picks)
    }

    /// The box around what the taps land on, in the clip's own picture.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] when nothing is found.
    pub fn bounds(
        &self,
        model: &mut SelectModel,
    ) -> Result<cutlass_picks::select::ClipBox, FfiError> {
        model
            .bounds(&self.readers, &self.key, &self.taps)
            .map_err(from_picks)
    }
}

/// Load MobileSAM from the `Models` folder, on `compute`. Slow.
///
/// # Errors
///
/// [`FfiError::Refused`] when it is not downloaded or does not load.
pub fn load_select_model(home: &Home, compute: Compute) -> Result<SelectModel, FfiError> {
    let dir = home.models().join(PickModel::Select.folder());
    if !PickModel::Select.ready_in(&dir) {
        return Err(refused("the selection model is not on this phone"));
    }
    SelectModel::load(&dir, compute).map_err(from_picks)
}

impl PhoneHost {
    /// The clip, when it is a video or a photo that can be cut.
    fn cuttable_clip(&self, segment_id: &SegmentId) -> Result<(), FfiError> {
        let (segment, _) = clip::unlocked(self.draft(), segment_id)?;
        if !matches!(
            self.draft().materials.get(segment.material_id.as_str()),
            Some(MaterialRef::Video(video)) if !video.is_model()
        ) {
            return Err(refused(
                "only a video or photo clip can have its background removed",
            ));
        }
        Ok(())
    }

    /// Clip `segment_id`'s Remove BG; `None` when it is not a video or a
    /// photo.
    #[must_use]
    pub fn matting_of(&self, segment_id: &SegmentId) -> Option<PhoneMatting> {
        let draft = self.draft();
        let (segment, _) = cutlass_picks::placed(draft, segment_id)?;
        if !matches!(
            draft.materials.get(segment.material_id.as_str()),
            Some(MaterialRef::Video(video)) if !video.is_model()
        ) {
            return None;
        }
        let matting = segment_matting(draft, segment);
        let made = matting.as_ref().is_some_and(|matting| {
            matting.ready()
                && cutlass_eval::matte_ask(draft, Some(self.root()), segment_id)
                    .is_ok_and(|ask| cutlass_eval::made_matte(self.root(), &ask).is_some())
        });
        let photo = clip::shows_photo(draft, segment);
        Some(match matting {
            None => PhoneMatting {
                mode: None,
                feather: 0.0,
                clean_up: 0.0,
                picks: Vec::new(),
                made: false,
                photo,
            },
            Some(matting) => PhoneMatting {
                mode: Some(matting.mode),
                feather: matting.feather,
                clean_up: matting.clean_up,
                picks: cutlass_picks::pick::custom_pick_rows(draft, segment_id)
                    .into_iter()
                    .map(PhonePickRow::from)
                    .collect(),
                made,
                photo,
            },
        })
    }

    /// Clip `segment_id`'s AI remove; `None` when it is not a photo: on a
    /// phone AI remove fills photos, since filling every frame of a video
    /// is too heavy for one.
    #[must_use]
    pub fn removal_of(&self, segment_id: &SegmentId) -> Option<PhoneRemoval> {
        let draft = self.draft();
        let (segment, _) = cutlass_picks::placed(draft, segment_id)?;
        if !clip::shows_photo(draft, segment) {
            return None;
        }
        let removal = segment_removal(draft, segment);
        let made = removal.as_ref().is_some_and(|removal| {
            removal.ready()
                && cutlass_eval::removal_ask(draft, Some(self.root()), segment_id)
                    .is_ok_and(|ask| find_removed(self.root(), &ask.key(), &ask.range).is_some())
        });
        Some(PhoneRemoval {
            on: removal.is_some(),
            grow: removal
                .as_ref()
                .map_or(cutlass_effects::removal::DEFAULT_GROW, |r| r.grow),
            picks: cutlass_picks::pick::removal_pick_rows(draft, segment_id)
                .into_iter()
                .map(PhonePickRow::from)
                .collect(),
            made,
        })
    }

    /// A material id no row, clip or material holds yet, the selection,
    /// matting and removal pools included.
    fn fresh_material(&self, prefix: &str) -> MaterialId {
        media::fresh_material(self.draft(), prefix)
    }

    /// Refuse an export while a clip with Remove BG, inside a compound clip
    /// or not, would go out with its background: its matte was stopped,
    /// failed, or was left behind by a wider trim.
    pub(crate) fn refuse_uncut(&self) -> Result<(), FfiError> {
        let end = self.draft().duration.0.max(0);
        let shown = TimeRange::new(0, end);
        let uncut = cutlass_eval::missing_mattes(self.draft(), self.root(), Some(&shown))
            .into_iter()
            .find(|missing| !missing.body);
        match uncut {
            Some(missing) => {
                cutlass_logger::warn!("export: {} has no matte", missing.segment_id);
                Err(refused(UNCUT))
            }
            None => Ok(()),
        }
    }

    /// The mattes the movie draws with that the project lacks, each once,
    /// with those of clips inside compound clips and templates, which have
    /// no Remove BG panel of their own to make them from: a template used
    /// with new media in a cut-out place, or one whose mattes did not come
    /// with it.
    fn uncut(&self) -> Vec<MatteAsk> {
        let end = self.draft().duration.0.max(0);
        let shown = TimeRange::new(0, end);
        let mut asks: Vec<MatteAsk> = Vec::new();
        for missing in cutlass_eval::missing_mattes(self.draft(), self.root(), Some(&shown)) {
            if !missing.body && !asks.contains(&missing.ask) {
                asks.push(missing.ask);
            }
        }
        asks
    }

    /// Refuse an export while an object AI remove takes out, of a clip in a
    /// compound clip or not, would go out in the picture: its fill was
    /// stopped or failed, or its settings changed since.
    pub(crate) fn refuse_unfilled(&self) -> Result<(), FfiError> {
        let Some(missing) = self.unfilled().into_iter().next() else {
            return Ok(());
        };
        cutlass_logger::warn!("export: {} is not filled", missing.segment_id);
        Err(refused(if missing.ask.still {
            UNFILLED
        } else {
            UNFILLED_VIDEO
        }))
    }

    /// The fills AI remove draws the movie with that the project lacks.
    fn unfilled(&self) -> Vec<Missing<RemoveAsk>> {
        let shown = TimeRange::new(0, self.draft().duration.0.max(0));
        cutlass_eval::missing_removed(self.draft(), self.root(), Some(&shown))
    }

    /// [`Self::unfilled`] for photos, each once: a video's is the
    /// desktop's to make.
    fn unfilled_photos(&self) -> Vec<RemoveAsk> {
        let mut asks: Vec<RemoveAsk> = Vec::new();
        for missing in self.unfilled() {
            if missing.ask.still && !asks.contains(&missing.ask) {
                asks.push(missing.ask);
            }
        }
        asks
    }

    /// How many mattes and photo fills an export has to make first, and the
    /// features whose models this phone lacks for them. With `for_export` a
    /// compound open for editing is closed, as the export does; without,
    /// as after a template's places are filled, it counts what is drawn
    /// where the editor is.
    ///
    /// # Errors
    ///
    /// A compound that cannot be closed.
    pub fn mattes_due(
        &mut self,
        home: &Home,
        for_export: bool,
    ) -> Result<PhoneMattesDue, FfiError> {
        if for_export {
            self.close_all_compounds()?;
        }
        let asks = self.uncut();
        let mut needs: Vec<PhonePickFeature> = Vec::new();
        for ask in &asks {
            let feature = feature_of(ask);
            if !needs.contains(&feature) && !all_ready(matte_models(ask), &home.models()) {
                needs.push(feature);
            }
        }
        let fills = self.unfilled_photos();
        if !fills.is_empty() && !fill_ready(&home.models()) {
            needs.push(PhonePickFeature::AiRemove);
        }
        Ok(PhoneMattesDue {
            count: asks.len() + fills.len(),
            needs,
        })
    }

    /// The jobs making every matte and fill [`Self::mattes_due`] counts, for
    /// the export to run before its frames; none when nothing is missing.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] when a model one needs is not on this phone,
    /// or a compound cannot be closed.
    pub fn sweeping_mattes(
        &mut self,
        home: &Home,
        for_export: bool,
    ) -> Result<Vec<PhonePickJob>, FfiError> {
        if for_export {
            self.close_all_compounds()?;
        }
        let asks = self.uncut();
        if asks
            .iter()
            .any(|ask| !all_ready(matte_models(ask), &home.models()))
        {
            return Err(refused("the Remove BG model is not on this phone"));
        }
        let fills = self.unfilled_photos();
        if !fills.is_empty() && !fill_ready(&home.models()) {
            return Err(refused("the AI remove models are not on this phone"));
        }
        let mattes = asks.into_iter().map(Making::Matte);
        Ok(mattes
            .chain(fills.into_iter().map(Making::Removed))
            .map(|making| PhonePickJob {
                making,
                root: self.root().to_path_buf(),
                models: home.models(),
                checks: home.gpu_checks(),
                readers: self.preview.readers().clone(),
            })
            .collect())
    }

    /// The job making clip `segment_id`'s matte when the project lacks it
    /// and its model is on this phone; `None` when there is nothing to
    /// make.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] when the matte is needed and its model is
    /// not here.
    pub fn matte_job(
        &self,
        home: &Home,
        segment_id: &SegmentId,
    ) -> Result<Option<PhonePickJob>, FfiError> {
        let draft = self.draft();
        let Some((segment, _)) = cutlass_picks::placed(draft, segment_id) else {
            return Ok(None);
        };
        if !segment_matting(draft, segment).is_some_and(|matting| matting.ready()) {
            return Ok(None);
        }
        let ask = cutlass_eval::matte_ask(draft, Some(self.root()), segment_id)
            .map_err(|error| refused(error.to_string()))?;
        if cutlass_eval::made_matte(self.root(), &ask).is_some() {
            return Ok(None);
        }
        if !all_ready(matte_models(&ask), &home.models()) {
            return Err(refused("the Remove BG model is not on this phone"));
        }
        Ok(Some(PhonePickJob {
            making: Making::Matte(ask),
            root: self.root().to_path_buf(),
            models: home.models(),
            checks: home.gpu_checks(),
            readers: self.preview.readers().clone(),
        }))
    }

    /// The job making clip `segment_id`'s filled video when the project
    /// lacks it; `None` when there is nothing to make.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] when it is needed and the models are not here.
    pub fn removed_job(
        &self,
        home: &Home,
        segment_id: &SegmentId,
    ) -> Result<Option<PhonePickJob>, FfiError> {
        let draft = self.draft();
        let Some((segment, _)) = cutlass_picks::placed(draft, segment_id) else {
            return Ok(None);
        };
        // A video's fill is the desktop's to make: too heavy for a phone.
        if !clip::shows_photo(draft, segment)
            || !segment_removal(draft, segment).is_some_and(|removal| removal.ready())
        {
            return Ok(None);
        }
        let ask = cutlass_eval::removal_ask(draft, Some(self.root()), segment_id)
            .map_err(|error| refused(error.to_string()))?;
        if find_removed(self.root(), &ask.key(), &ask.range).is_some() {
            return Ok(None);
        }
        let models = home.models();
        if !(PickModel::Follow.ready(&models) && PickModel::Inpaint.ready(&models)) {
            return Err(refused("the AI remove models are not on this phone"));
        }
        Ok(Some(PhonePickJob {
            making: Making::Removed(ask),
            root: self.root().to_path_buf(),
            models,
            checks: home.gpu_checks(),
            readers: self.preview.readers().clone(),
        }))
    }

    /// Store `matting` on the clip with `before`, one undo step, refused
    /// first when it needs a matte whose model is not here; then the job
    /// that makes the matte, if one is missing.
    fn put_matting(
        &mut self,
        home: &Home,
        segment_id: &SegmentId,
        matting: Option<Matting>,
        mut before: Vec<Request>,
    ) -> Result<Option<PhonePickJob>, FfiError> {
        if let Some(matting) = matting.as_ref().filter(|matting| matting.ready()) {
            let ask = cutlass_eval::matte_ask_with(
                self.draft(),
                Some(self.root()),
                segment_id,
                matting.clone(),
            )
            .map_err(|error| refused(error.to_string()))?;
            let models = match matting.mode {
                MattingMode::Auto => phone_auto(ask.still),
                MattingMode::Custom => &[PickModel::Follow],
            };
            if !all_ready(models, &home.models()) {
                return Err(refused("the Remove BG model is not on this phone"));
            }
            if matting.mode == MattingMode::Custom && !ask.still && !custom_on_video(home) {
                return Err(refused(
                    "Custom removal follows a video too slowly on this phone; it works on photos",
                ));
            }
        }
        before.push(Request::SetMatting {
            segment_id: segment_id.clone(),
            material_id: self.fresh_material("matting"),
            matting,
        });
        self.apply(self.revision(), &before)?;
        self.matte_job(home, segment_id)
    }

    /// Store `removal` on the clip with `before`, one undo step; then the
    /// job that fills it, if its video is missing.
    fn put_removal(
        &mut self,
        home: &Home,
        segment_id: &SegmentId,
        removal: Option<Removal>,
        mut before: Vec<Request>,
    ) -> Result<Option<PhonePickJob>, FfiError> {
        if let Some(removal) = removal.as_ref().filter(|removal| removal.ready()) {
            cutlass_eval::removal_ask_with(
                self.draft(),
                Some(self.root()),
                segment_id,
                removal.clone(),
            )
            .map_err(|error| refused(error.to_string()))?;
            let models = home.models();
            if !(PickModel::Follow.ready(&models) && PickModel::Inpaint.ready(&models)) {
                return Err(refused("the AI remove models are not on this phone"));
            }
        }
        before.push(Request::SetRemoval {
            segment_id: segment_id.clone(),
            material_id: self.fresh_material("removal"),
            removal,
        });
        self.apply(self.revision(), &before)?;
        self.removed_job(home, segment_id)
    }

    /// Turn Auto removal on clip `segment_id` on, keeping its edge and
    /// dropping Custom removal's picks, or take Remove BG off. One undo
    /// step; then the job that makes the matte, if one is missing.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] for a clip that cannot be cut, is locked, or
    /// whose model is not here.
    pub fn set_auto_removal(
        &mut self,
        home: &Home,
        segment_id: &SegmentId,
        on: bool,
    ) -> Result<Option<PhonePickJob>, FfiError> {
        self.cuttable_clip(segment_id)?;
        let now = self.matting_of(segment_id).and_then(|state| state.mode);
        let draft = self.draft();
        let kept = cutlass_picks::placed(draft, segment_id)
            .and_then(|(segment, _)| segment_matting(draft, segment));
        if !on {
            if now.is_none() {
                return Ok(None);
            }
            return self.put_matting(home, segment_id, None, Vec::new());
        }
        if now == Some(MattingMode::Auto) {
            return self.matte_job(home, segment_id);
        }
        let matting = Matting {
            mode: MattingMode::Auto,
            picks: Vec::new(),
            ..kept.unwrap_or_default()
        };
        self.put_matting(home, segment_id, Some(matting), Vec::new())
    }

    /// Take Remove BG off clip `segment_id`, one undo step.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] for a locked clip.
    pub fn clear_matting(&mut self, home: &Home, segment_id: &SegmentId) -> Result<(), FfiError> {
        self.cuttable_clip(segment_id)?;
        if self
            .matting_of(segment_id)
            .is_some_and(|m| m.mode.is_some())
        {
            self.put_matting(home, segment_id, None, Vec::new())?;
        }
        Ok(())
    }

    /// Set how much clip `segment_id`'s cut edge is softened and pulled
    /// in, each 0 to 1. Drawn at once: no new matte.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] when the clip has no Remove BG.
    pub fn set_matting_edge(
        &mut self,
        segment_id: &SegmentId,
        feather: f64,
        clean_up: f64,
    ) -> Result<(), FfiError> {
        self.cuttable_clip(segment_id)?;
        let draft = self.draft();
        let Some(matting) = cutlass_picks::placed(draft, segment_id)
            .and_then(|(segment, _)| segment_matting(draft, segment))
        else {
            return Err(refused("turn Auto removal or Custom removal on first"));
        };
        let matting = Matting {
            feather: feather.clamp(0.0, 1.0),
            clean_up: clean_up.clamp(0.0, 1.0),
            ..matting
        };
        self.apply(
            self.revision(),
            &[Request::SetMatting {
                segment_id: segment_id.clone(),
                material_id: self.fresh_material("matting"),
                matting: Some(matting),
            }],
        )?;
        Ok(())
    }

    /// Take AI remove off clip `segment_id`, one undo step.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] for a locked clip.
    pub fn clear_removal(&mut self, home: &Home, segment_id: &SegmentId) -> Result<(), FfiError> {
        self.cuttable_clip(segment_id)?;
        // Asked of the clip itself, not of [`Self::removal_of`], which
        // answers for photos only: a video can carry one from a computer,
        // and it has to come off here too.
        let draft = self.draft();
        let on = cutlass_picks::placed(draft, segment_id)
            .is_some_and(|(segment, _)| segment_removal(draft, segment).is_some());
        if on {
            self.put_removal(home, segment_id, None, Vec::new())?;
        }
        Ok(())
    }

    /// Set how far clip `segment_id`'s hole grows, 0 to 1; the clip is
    /// filled again.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] when nothing is picked to remove.
    pub fn set_removal_grow(
        &mut self,
        home: &Home,
        segment_id: &SegmentId,
        grow: f64,
    ) -> Result<Option<PhonePickJob>, FfiError> {
        self.cuttable_clip(segment_id)?;
        let draft = self.draft();
        let Some(removal) = cutlass_picks::placed(draft, segment_id)
            .and_then(|(segment, _)| segment_removal(draft, segment))
        else {
            return Err(refused("pick something to remove first"));
        };
        let removal = Removal {
            grow: grow.clamp(0.0, 1.0),
            ..removal
        };
        self.put_removal(home, segment_id, Some(removal), Vec::new())
    }

    /// The frame of clip `segment_id` at timeline `time`, to pick on.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] when the playhead is off the clip or it has no
    /// file.
    pub fn pick_frame(&self, segment_id: &SegmentId, time: Micros) -> Result<FrameKey, FfiError> {
        let draft = self.draft();
        let (segment, _) = cutlass_picks::placed(draft, segment_id)
            .ok_or_else(|| refused("the clip is not on the timeline"))?;
        let source = cutlass_picks::pick::source_at(draft, segment, time).map_err(from_picks)?;
        let path = cutlass_engine::media_path(draft, segment)
            .and_then(|stored| {
                if Path::new(stored).is_absolute() {
                    Some(PathBuf::from(stored))
                } else {
                    cutlass_engine::media_in_project(self.root(), stored)
                }
            })
            .ok_or_else(|| refused("the clip has no media file"))?;
        Ok(FrameKey { path, source })
    }

    /// `taps` on clip `segment_id` at `time`, ready to select with off the
    /// editor's thread.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] when a tap is off the clip, or the clip is
    /// not a video under the playhead.
    pub fn selecting(
        &self,
        segment_id: &SegmentId,
        time: Micros,
        taps: &[PhoneTap],
    ) -> Result<PhoneSelecting, FfiError> {
        self.cuttable_clip(segment_id)?;
        let key = self.pick_frame(segment_id, time)?;
        let taps = self.clip_taps(segment_id, time, taps)?;
        Ok(PhoneSelecting {
            segment_id: segment_id.clone(),
            key,
            taps,
            revision: self.revision(),
            readers: self.preview.readers().clone(),
        })
    }

    fn clip_taps(
        &self,
        segment_id: &SegmentId,
        time: Micros,
        taps: &[PhoneTap],
    ) -> Result<Vec<ClipClick>, FfiError> {
        let draft = self.draft();
        let (segment, _) = cutlass_picks::placed(draft, segment_id)
            .ok_or_else(|| refused("the clip is not on the timeline"))?;
        if taps.is_empty() || taps.len() > cutlass_effects::matting::MAX_PICK_CLICKS {
            return Err(refused("tap the object to select it"));
        }
        taps.iter()
            .map(|tap| {
                clip_point_on(draft, segment, time, tap.x, tap.y)
                    .map(|clip| ClipClick {
                        clip,
                        keep: tap.keep,
                    })
                    .ok_or_else(|| refused("tap on the clip"))
            })
            .collect()
    }

    /// Show `selection`, made from `selecting`, on its clip: one undo
    /// step. Dropped when the project changed meanwhile.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] when the project changed.
    pub fn land_selection(
        &mut self,
        selecting: &PhoneSelecting,
        selection: Selection,
    ) -> Result<(), FfiError> {
        if self.revision() != selecting.revision {
            return Err(refused("the project changed while the object was found"));
        }
        self.apply(
            self.revision(),
            &[Request::SetSelection {
                segment_id: selecting.segment_id.clone(),
                material_id: self.fresh_material("selection"),
                selection: Some(selection),
            }],
        )?;
        Ok(())
    }

    /// Add what was tapped (`taps`) and painted (`strokes`) on clip
    /// `segment_id`'s frame at `time` to its Custom removal or AI remove,
    /// with the one-frame selection made while tapping taken off, in one
    /// undo step; then the job that follows it through the clip.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] when nothing lands on the clip, it holds too
    /// many picks, or the models are not here.
    pub fn add_pick(
        &mut self,
        home: &Home,
        segment_id: &SegmentId,
        time: Micros,
        to: PhonePickFor,
        taps: &[PhoneTap],
        strokes: &[PhoneStroke],
    ) -> Result<Option<PhonePickJob>, FfiError> {
        self.cuttable_clip(segment_id)?;
        let draft = self.draft();
        let (segment, _) = cutlass_picks::placed(draft, segment_id)
            .ok_or_else(|| refused("the clip is not on the timeline"))?;
        if to == PhonePickFor::Remove && !clip::shows_photo(draft, segment) {
            return Err(refused("AI remove on a phone is for photos"));
        }
        let frame = cutlass_picks::pick::source_at(draft, segment, time).map_err(from_picks)?;
        let clicks: Vec<PickClick> = if taps.is_empty() {
            Vec::new()
        } else {
            self.clip_taps(segment_id, time, taps)?
                .into_iter()
                .map(|tap| {
                    let (x, y) = unit_of_clip(tap.clip);
                    PickClick {
                        x,
                        y,
                        keep: tap.keep,
                    }
                })
                .collect()
        };
        let brushes: Vec<_> = strokes
            .iter()
            .take(cutlass_effects::matting::MAX_BRUSHES)
            .filter_map(|stroke| {
                cutlass_picks::pick::brush_of_canvas(
                    draft,
                    segment,
                    time,
                    &stroke.points,
                    stroke.size,
                    stroke.keep,
                    stroke.smart,
                )
            })
            .collect();
        if clicks.is_empty() && brushes.is_empty() {
            return Err(refused("tap or paint on the clip"));
        }
        let pick = Pick {
            frame,
            clicks,
            brushes,
        };
        let before = if cutlass_effects::segment_has_selection(draft, segment) {
            vec![Request::SetSelection {
                segment_id: segment_id.clone(),
                material_id: self.fresh_material("selection"),
                selection: None,
            }]
        } else {
            Vec::new()
        };
        match to {
            PhonePickFor::Keep => {
                let matting = cutlass_picks::pick::matting_with_pick(draft, segment_id, pick)
                    .map_err(from_picks)?;
                self.put_matting(home, segment_id, Some(matting), before)
            }
            PhonePickFor::Remove => {
                let removal = cutlass_picks::pick::removal_with_pick(draft, segment_id, pick)
                    .map_err(from_picks)?;
                self.put_removal(home, segment_id, Some(removal), before)
            }
        }
    }

    /// Take the one-frame selection made while tapping off clip
    /// `segment_id`, one undo step, when it has one.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] for a locked clip.
    pub fn clear_selection(&mut self, segment_id: &SegmentId) -> Result<(), FfiError> {
        let (segment, _) = clip::unlocked(self.draft(), segment_id)?;
        if cutlass_effects::segment_has_selection(self.draft(), segment) {
            self.apply(
                self.revision(),
                &[Request::SetSelection {
                    segment_id: segment_id.clone(),
                    material_id: self.fresh_material("selection"),
                    selection: None,
                }],
            )?;
        }
        Ok(())
    }

    /// Take clip `segment_id`'s pick on source frame `frame` out of its
    /// Custom removal or AI remove, one undo step; with none left, that
    /// tool comes off. Then the job that follows what is left.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] when there is no pick on that frame.
    pub fn remove_pick(
        &mut self,
        home: &Home,
        segment_id: &SegmentId,
        from: PhonePickFor,
        frame: Micros,
    ) -> Result<Option<PhonePickJob>, FfiError> {
        self.cuttable_clip(segment_id)?;
        let draft = self.draft();
        let (segment, _) = cutlass_picks::placed(draft, segment_id)
            .ok_or_else(|| refused("the clip is not on the timeline"))?;
        match from {
            PhonePickFor::Keep => {
                let Some(mut matting) = segment_matting(draft, segment)
                    .filter(|matting| matting.mode == MattingMode::Custom)
                else {
                    return Err(refused("the clip has no Custom removal"));
                };
                let before = matting.picks.len();
                matting.picks.retain(|pick| pick.frame != frame);
                if matting.picks.len() == before {
                    return Err(refused("no pick on that frame"));
                }
                let matting = (!matting.picks.is_empty()).then_some(matting);
                self.put_matting(home, segment_id, matting, Vec::new())
            }
            PhonePickFor::Remove => {
                let Some(mut removal) = segment_removal(draft, segment) else {
                    return Err(refused("the clip has no AI remove"));
                };
                let before = removal.picks.len();
                removal.picks.retain(|pick| pick.frame != frame);
                if removal.picks.len() == before {
                    return Err(refused("no pick on that frame"));
                }
                let removal = removal.ready().then_some(removal);
                self.put_removal(home, segment_id, removal, Vec::new())
            }
        }
    }
}

#[cfg(test)]
mod tests;
