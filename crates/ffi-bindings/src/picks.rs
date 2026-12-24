//! Remove BG, AI remove and tracking for the phones: what the user taps and
//! paints on the preview, and the slow jobs that follow it through a clip.
//!
//! The editor reads and stores on its own thread; a job (a matte, a filled
//! video, a selection, a track) runs on the caller's, so these are called
//! off the main thread and the editor answers other calls meanwhile.
//! MobileSAM loads once and keeps the frame it read, so after the first tap
//! on a frame each tap answers at once.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use cutlass_ffi::{
    Compute, Home, Micros, Part, PhonePickFeature, PhonePickFor, PhonePickJob, PhoneStroke,
    PhoneTap, SegmentId, SelectModel,
};

use crate::stable::JobProgress;
use crate::{CanvasPoint, Editor, EditorError, open_home};

fn failed(message: impl Into<String>) -> EditorError {
    EditorError::Failed {
        message: message.into(),
    }
}

/// A feature whose models download together.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum PickFeature {
    /// Remove BG's Auto removal on a video.
    AutoRemoval,
    /// Remove BG's Auto removal on a photo, by the desktop's model.
    AutoRemovalPhoto,
    /// Remove BG's Custom removal: select by taps or paint, followed.
    CustomRemoval,
    /// AI remove: select or paint, follow, fill.
    AiRemove,
    /// Tracking: face, body and hand detectors, the box tracker, a tap.
    Tracking,
    /// Retouch: the face detector.
    Retouch,
}

impl From<PhonePickFeature> for PickFeature {
    fn from(feature: PhonePickFeature) -> Self {
        match feature {
            PhonePickFeature::AutoRemoval => Self::AutoRemoval,
            PhonePickFeature::AutoRemovalPhoto => Self::AutoRemovalPhoto,
            PhonePickFeature::CustomRemoval => Self::CustomRemoval,
            PhonePickFeature::AiRemove => Self::AiRemove,
            PhonePickFeature::Tracking => Self::Tracking,
            PhonePickFeature::Retouch => Self::Retouch,
        }
    }
}

/// What an export has to cut out and fill before its frames.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct MattesDue {
    /// The mattes and AI remove photos the movie draws with that the
    /// project lacks.
    pub count: u32,
    /// The features whose models are not on this phone yet.
    pub needs: Vec<PickFeature>,
}

/// One job's progress as its share of a run of `total` jobs.
struct PartOf {
    whole: Arc<dyn JobProgress>,
    index: usize,
    total: usize,
}

impl JobProgress for PartOf {
    fn fraction(&self, done: f32) -> bool {
        #[allow(clippy::cast_precision_loss)]
        let (index, total) = (self.index as f32, self.total.max(1) as f32);
        self.whole.fraction((index + done.clamp(0.0, 1.0)) / total)
    }
}

impl From<PickFeature> for PhonePickFeature {
    fn from(feature: PickFeature) -> Self {
        match feature {
            PickFeature::AutoRemoval => Self::AutoRemoval,
            PickFeature::AutoRemovalPhoto => Self::AutoRemovalPhoto,
            PickFeature::CustomRemoval => Self::CustomRemoval,
            PickFeature::AiRemove => Self::AiRemove,
            PickFeature::Tracking => Self::Tracking,
            PickFeature::Retouch => Self::Retouch,
        }
    }
}

/// Which tool picks go to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum PickTarget {
    /// Remove BG's Custom removal: what to keep.
    Keep,
    /// AI remove: what to take out.
    Remove,
}

impl From<PickTarget> for PhonePickFor {
    fn from(target: PickTarget) -> Self {
        match target {
            PickTarget::Keep => Self::Keep,
            PickTarget::Remove => Self::Remove,
        }
    }
}

/// What a track starts from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum BodyPart {
    Face,
    Body,
    Hand,
}

impl From<BodyPart> for Part {
    fn from(part: BodyPart) -> Self {
        match part {
            BodyPart::Face => Self::Face,
            BodyPart::Body => Self::Body,
            BodyPart::Hand => Self::Hand,
        }
    }
}

/// A box on the canvas: top left and bottom right, in canvas pixels.
#[derive(Clone, Copy, Debug, PartialEq, uniffi::Record)]
pub struct CanvasRect {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl CanvasRect {
    fn of(((x0, y0), (x1, y1)): ((f64, f64), (f64, f64))) -> Self {
        Self { x0, y0, x1, y1 }
    }
}

/// A tap on the preview: keep what is under it, or take it out.
#[derive(Clone, Copy, Debug, PartialEq, uniffi::Record)]
pub struct PickTap {
    pub x: f64,
    pub y: f64,
    pub keep: bool,
}

/// A stroke painted on the preview, in canvas pixels.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct PickStroke {
    pub points: Vec<CanvasPoint>,
    /// The brush's size, 0 (smallest) to 1.
    pub size: f64,
    /// Paint in, or erase.
    pub keep: bool,
    /// The model finds the edge of what the brush touches.
    pub smart: bool,
}

/// One pick as a panel lists it.
#[derive(Clone, Copy, Debug, PartialEq, uniffi::Record)]
pub struct PickRowInfo {
    /// The source time of the frame picked on.
    pub frame_us: i64,
    /// Where the timeline shows that frame, when it does.
    pub at_us: Option<i64>,
    pub taps: u32,
    pub strokes: u32,
}

fn rows(picks: Vec<cutlass_ffi::PhonePickRow>) -> Vec<PickRowInfo> {
    picks
        .into_iter()
        .map(|row| PickRowInfo {
            frame_us: row.frame.0,
            at_us: row.at.map(|at| at.0),
            taps: row.taps,
            strokes: row.strokes,
        })
        .collect()
}

/// How a clip's background is removed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum RemoveBgMode {
    Off,
    Auto,
    Custom,
}

/// A clip's Remove BG.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct RemoveBgState {
    pub mode: RemoveBgMode,
    pub feather: f64,
    pub clean_up: f64,
    pub picks: Vec<PickRowInfo>,
    /// The matte is in the project: the clip is cut.
    pub made: bool,
    /// Custom removal is offered: always on a photo, and on a video
    /// where this phone follows one quickly enough.
    pub custom_offered: bool,
}

/// A clip's AI remove.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct AiRemoveState {
    pub on: bool,
    pub grow: f64,
    pub picks: Vec<PickRowInfo>,
    /// The filled video is in the project.
    pub made: bool,
}

/// What a clip follows.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct FollowState {
    /// The video clip tracked.
    pub target_id: String,
    pub by_mask: bool,
}

/// Every model `feature` needs is in the Cutlass folder at `root`.
#[uniffi::export]
#[must_use]
pub fn pick_models_ready(root: String, feature: PickFeature) -> bool {
    Home::at(root).is_ok_and(|home| cutlass_ffi::pick_models_ready(&home, feature.into()))
}

/// What to ask before `feature`'s models download; nil when they are in.
#[uniffi::export]
#[must_use]
pub fn pick_models_question(root: String, feature: PickFeature) -> Option<String> {
    Home::at(root)
        .ok()
        .and_then(|home| cutlass_ffi::pick_models_question(&home, feature.into()))
}

/// Download the models `feature` lacks into the Cutlass folder at `root`,
/// each from its pinned source and checked. Call it off the main thread;
/// stopped, it keeps what came in.
#[uniffi::export]
pub fn download_pick_models(
    root: String,
    feature: PickFeature,
    progress: Arc<dyn JobProgress>,
) -> Result<(), EditorError> {
    let home = Home::at(root).map_err(|error| failed(error.to_string()))?;
    let stop = AtomicBool::new(false);
    cutlass_ffi::download_pick_models(
        &home,
        feature.into(),
        &|| stop.load(Ordering::Relaxed),
        &|done| {
            if !progress.fraction(done) {
                stop.store(true, Ordering::Relaxed);
            }
        },
    )?;
    // Once the follower is here, how fast this phone follows a video is
    // measured, so Custom removal is offered on videos only where it is
    // quick enough.
    if matches!(feature, PickFeature::CustomRemoval | PickFeature::AiRemove)
        && cutlass_ffi::follow_ms(&home).is_none()
    {
        let _ = cutlass_ffi::check_follow(&home);
    }
    Ok(())
}

/// How long this phone takes to follow a frame of a video for Custom
/// removal, in ms, measuring it (a few seconds, off the interface's
/// thread) the first time the follower is here; nil while it is not.
#[uniffi::export]
pub fn pick_follow_ms(root: String) -> Option<f64> {
    let home = Home::at(root).ok()?;
    cutlass_ffi::follow_ms(&home).or_else(|| cutlass_ffi::check_follow(&home))
}

/// Whether the picking models are held to the CPU, for benches; else
/// they run where this phone allows (the GPU once it passed the check).
static ON_CPU: AtomicBool = AtomicBool::new(false);

fn compute(home: &Home) -> Compute {
    if ON_CPU.load(Ordering::Relaxed) {
        Compute::Cpu
    } else {
        cutlass_ffi::ai_compute(home)
    }
}

fn compute_name(compute: Compute) -> &'static str {
    match compute {
        Compute::Gpu => "gpu",
        Compute::Cpu => "cpu",
    }
}

/// Hold the picking models to the CPU, or let them run where this phone
/// allows: on its GPU once that passed the check. A selection model
/// already loaded is loaded again.
#[uniffi::export]
pub fn set_picks_on_cpu(cpu: bool) {
    ON_CPU.store(cpu, Ordering::Relaxed);
    if let Ok(mut held) = SELECT.lock() {
        *held = None;
    }
}

/// Where the picking models run now in the Cutlass folder at `root`: "gpu"
/// or "cpu". The first call on a device checks its GPU (a few seconds):
/// call it off the main thread.
#[uniffi::export]
pub fn pick_compute_name(root: String) -> Result<String, EditorError> {
    let home = open_home(&root)?;
    Ok(compute_name(compute(&home)).to_owned())
}

/// MobileSAM, loaded once for the process, with the folder it came from.
static SELECT: Mutex<Option<(std::path::PathBuf, Compute, SelectModel)>> = Mutex::new(None);

/// Let the selection model and the frame it read go, giving their memory
/// back, when the system asks for it. The next tap loads them again. A tap
/// being worked on keeps them.
#[uniffi::export]
pub fn release_select_model() {
    if let Ok(mut held) = SELECT.try_lock() {
        *held = None;
    }
}

/// Run `use_model` with MobileSAM from `home`, loading it the first time.
fn with_select_model<T>(
    home: &Home,
    use_model: impl FnOnce(&mut SelectModel) -> Result<T, EditorError>,
) -> Result<T, EditorError> {
    let mut held = SELECT
        .lock()
        .map_err(|_| failed("the selection model is busy"))?;
    let models = home.models();
    let on = compute(home);
    if held
        .as_ref()
        .is_none_or(|(at, was, _)| at != &models || *was != on)
    {
        let started = Instant::now();
        let model = cutlass_ffi::load_select_model(home, on)?;
        cutlass_logger::info!(
            "picks: MobileSAM loaded on the {} in {} ms",
            compute_name(on),
            started.elapsed().as_millis()
        );
        *held = Some((models, on, model));
    }
    let (_, _, model) = held
        .as_mut()
        .ok_or_else(|| failed("the selection model did not load"))?;
    use_model(model)
}

/// Runs `job` with `progress`; a stopped job is "stopped".
fn run_job(
    home: &Home,
    job: Option<PhonePickJob>,
    progress: &Arc<dyn JobProgress>,
) -> Result<(), EditorError> {
    let Some(job) = job else {
        return Ok(());
    };
    let what = if job.removes() {
        "AI remove"
    } else {
        "Remove BG"
    };
    // The job loads its own models: MobileSAM and the frame it read give
    // their memory back first, as a phone's full-size photo needs it. The
    // next tap loads it again.
    if let Ok(mut held) = SELECT.lock() {
        *held = None;
    }
    let started = Instant::now();
    let on = compute(home);
    let mut loaded_at = None;
    // Each tenth of the way is logged, so a job the phone stops shows
    // how far it came.
    let mut tenths = 0;
    job.run(
        on,
        &mut || {
            loaded_at = Some(started.elapsed());
            cutlass_logger::info!("picks: {what} loaded its models");
        },
        &mut |done| {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let now = (done * 10.0).floor() as u32;
            if now > tenths {
                tenths = now;
                cutlass_logger::info!(
                    "picks: {what} {}% done at {} ms",
                    now * 10,
                    started.elapsed().as_millis()
                );
            }
            progress.fraction(done)
        },
    )?;
    cutlass_logger::info!(
        "picks: {what} on the {} took {} ms ({} ms loading the models)",
        compute_name(on),
        started.elapsed().as_millis(),
        loaded_at.map_or(0, |at| at.as_millis())
    );
    Ok(())
}

fn taps(taps: &[PickTap]) -> Vec<PhoneTap> {
    taps.iter()
        .map(|tap| PhoneTap {
            x: tap.x,
            y: tap.y,
            keep: tap.keep,
        })
        .collect()
}

fn strokes(strokes: &[PickStroke]) -> Vec<PhoneStroke> {
    strokes
        .iter()
        .map(|stroke| PhoneStroke {
            points: stroke.points.iter().map(|p| (p.x, p.y)).collect(),
            size: stroke.size,
            keep: stroke.keep,
            smart: stroke.smart,
        })
        .collect()
}

#[uniffi::export]
impl Editor {
    /// The clip's Remove BG; nil when it is not a video or a photo.
    pub fn remove_bg_state(&self, clip_id: String) -> Result<Option<RemoveBgState>, EditorError> {
        let quick = cutlass_ffi::custom_on_video(&self.home);
        self.run(move |host| {
            host.matting_of(&SegmentId::new(clip_id))
                .map(|state| RemoveBgState {
                    mode: match state.mode {
                        None => RemoveBgMode::Off,
                        Some(cutlass_ffi::MattingMode::Auto) => RemoveBgMode::Auto,
                        Some(cutlass_ffi::MattingMode::Custom) => RemoveBgMode::Custom,
                    },
                    feather: state.feather,
                    clean_up: state.clean_up,
                    picks: rows(state.picks),
                    made: state.made,
                    custom_offered: state.photo || quick,
                })
        })
    }

    /// The clip's AI remove; nil when it is not a video.
    pub fn ai_remove_state(&self, clip_id: String) -> Result<Option<AiRemoveState>, EditorError> {
        self.run(move |host| {
            host.removal_of(&SegmentId::new(clip_id))
                .map(|state| AiRemoveState {
                    on: state.on,
                    grow: state.grow,
                    picks: rows(state.picks),
                    made: state.made,
                })
        })
    }

    /// Turn Auto removal on (one undo step) and make the clip's matte, or
    /// take Remove BG off. Slow the first time: call it off the main
    /// thread. A stopped matte leaves the setting, and the clip uncut.
    pub fn set_auto_removal(
        &self,
        clip_id: String,
        on: bool,
        progress: Arc<dyn JobProgress>,
    ) -> Result<(), EditorError> {
        let home = self.home.clone();
        let job =
            self.run(move |host| host.set_auto_removal(&home, &SegmentId::new(clip_id), on))??;
        run_job(&self.home, job, &progress)
    }

    /// Soften (`feather`) and pull in (`clean_up`) the cut edge, each 0 to 1.
    pub fn set_remove_bg_edge(
        &self,
        clip_id: String,
        feather: f64,
        clean_up: f64,
    ) -> Result<(), EditorError> {
        self.run(move |host| host.set_matting_edge(&SegmentId::new(clip_id), feather, clean_up))??;
        Ok(())
    }

    /// Take Remove BG off the clip, one undo step.
    pub fn clear_remove_bg(&self, clip_id: String) -> Result<(), EditorError> {
        let home = self.home.clone();
        self.run(move |host| host.clear_matting(&home, &SegmentId::new(clip_id)))??;
        Ok(())
    }

    /// Take AI remove off the clip, one undo step.
    pub fn clear_ai_remove(&self, clip_id: String) -> Result<(), EditorError> {
        let home = self.home.clone();
        self.run(move |host| host.clear_removal(&home, &SegmentId::new(clip_id)))??;
        Ok(())
    }

    /// Grow the hole AI remove fills, 0 to 1, and fill the clip again.
    /// Slow: call it off the main thread.
    pub fn set_ai_remove_grow(
        &self,
        clip_id: String,
        grow: f64,
        progress: Arc<dyn JobProgress>,
    ) -> Result<(), EditorError> {
        let home = self.home.clone();
        let job =
            self.run(move |host| host.set_removal_grow(&home, &SegmentId::new(clip_id), grow))??;
        run_job(&self.home, job, &progress)
    }

    /// Select what `taps` land on in the clip's frame at `time_us` and show
    /// it on the clip, one undo step. The first tap on a frame reads it;
    /// later taps there answer at once. Call it off the main thread.
    /// Returns how long the model took, in milliseconds.
    pub fn select_by_taps(
        &self,
        clip_id: String,
        time_us: i64,
        taps: Vec<PickTap>,
    ) -> Result<u64, EditorError> {
        let taps = self::taps(&taps);
        let selecting = self
            .run(move |host| host.selecting(&SegmentId::new(clip_id), Micros(time_us), &taps))??;
        let started = Instant::now();
        let selection = with_select_model(&self.home, |model| Ok(selecting.select(model)?))?;
        let took = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        cutlass_logger::info!(
            "picks: select by {} taps on the {} took {took} ms",
            selecting.taps.len(),
            compute_name(compute(&self.home))
        );
        self.run(move |host| host.land_selection(&selecting, selection))??;
        Ok(took)
    }

    /// Take the selection shown while tapping off the clip, one undo step.
    pub fn clear_pick_selection(&self, clip_id: String) -> Result<(), EditorError> {
        self.run(move |host| host.clear_selection(&SegmentId::new(clip_id)))??;
        Ok(())
    }

    /// Add what was tapped and painted on the clip's frame at `time_us` to
    /// its Custom removal (`Keep`) or AI remove (`Remove`), one undo step,
    /// then follow it through the clip. Slow: call it off the main thread.
    pub fn add_pick(
        &self,
        clip_id: String,
        time_us: i64,
        target: PickTarget,
        taps: Vec<PickTap>,
        strokes: Vec<PickStroke>,
        progress: Arc<dyn JobProgress>,
    ) -> Result<(), EditorError> {
        let home = self.home.clone();
        let taps = self::taps(&taps);
        let strokes = self::strokes(&strokes);
        let job = self.run(move |host| {
            host.add_pick(
                &home,
                &SegmentId::new(clip_id),
                Micros(time_us),
                target.into(),
                &taps,
                &strokes,
            )
        })??;
        run_job(&self.home, job, &progress)
    }

    /// Take the pick on source frame `frame_us` out, one undo step, and
    /// follow what is left. Slow: call it off the main thread.
    pub fn remove_pick(
        &self,
        clip_id: String,
        target: PickTarget,
        frame_us: i64,
        progress: Arc<dyn JobProgress>,
    ) -> Result<(), EditorError> {
        let home = self.home.clone();
        let job = self.run(move |host| {
            host.remove_pick(
                &home,
                &SegmentId::new(clip_id),
                target.into(),
                Micros(frame_us),
            )
        })??;
        run_job(&self.home, job, &progress)
    }

    /// Make the clip's matte and filled video when the project lacks them,
    /// as after a stopped job or a wider trim. Slow: off the main thread.
    pub fn make_picked(
        &self,
        clip_id: String,
        progress: Arc<dyn JobProgress>,
    ) -> Result<(), EditorError> {
        let home = self.home.clone();
        let id = SegmentId::new(clip_id);
        let (matte, removed) =
            self.run(move |host| (host.matte_job(&home, &id), host.removed_job(&home, &id)))?;
        run_job(&self.home, matte?, &progress)?;
        run_job(&self.home, removed?, &progress)
    }

    /// How many mattes and AI remove photos an export has to make before
    /// its frames, and the features whose models to download first: above
    /// all for clips inside a template or a compound clip, which have no
    /// panel to make them from. Before an export ask with `for_export`
    /// true, which closes a compound open for editing, as the export does;
    /// after a template's places are filled, with it false.
    pub fn mattes_due(&self, for_export: bool) -> Result<MattesDue, EditorError> {
        let home = self.home.clone();
        let due = self.run(move |host| host.mattes_due(&home, for_export))??;
        Ok(MattesDue {
            count: u32::try_from(due.count).unwrap_or(u32::MAX),
            needs: due.needs.into_iter().map(PickFeature::from).collect(),
        })
    }

    /// Make what [`Self::mattes_due`] counts, one after another; none due
    /// does nothing. Slow, and it needs their models: call it off the main
    /// thread. Nothing in the draft changes: each clip is cut or filled
    /// once its file is made. Stopped or failed, it keeps those it made.
    pub fn sweep_mattes(
        &self,
        for_export: bool,
        progress: Arc<dyn JobProgress>,
    ) -> Result<(), EditorError> {
        let home = self.home.clone();
        let jobs = self.run(move |host| host.sweeping_mattes(&home, for_export))??;
        let total = jobs.len();
        for (index, job) in jobs.into_iter().enumerate() {
            if job.made() {
                continue;
            }
            // Each job's share of its own work, as its share of them all.
            let part: Arc<dyn JobProgress> = Arc::new(PartOf {
                whole: Arc::clone(&progress),
                index,
                total,
            });
            run_job(&self.home, Some(job), &part)?;
        }
        Ok(())
    }

    /// What the item follows, when it follows a track.
    pub fn following(&self, item_id: String) -> Result<Option<FollowState>, EditorError> {
        self.run(move |host| {
            host.following(&SegmentId::new(item_id))
                .map(|following| FollowState {
                    target_id: following.target.as_str().to_owned(),
                    by_mask: following.by_mask,
                })
        })
    }

    /// The box a new track for the item starts with at `time_us`: around
    /// where it sits, over the video it will follow.
    pub fn track_start(&self, item_id: String, time_us: i64) -> Result<CanvasRect, EditorError> {
        let start =
            self.run(move |host| host.track_start(&SegmentId::new(item_id), Micros(time_us)))??;
        Ok(CanvasRect::of((start.low, start.high)))
    }

    /// Find `part` in the video under the item at `time_us`: the box around
    /// the one nearest the item, nil when there is none. Call it off the
    /// main thread.
    pub fn find_track_part(
        &self,
        item_id: String,
        time_us: i64,
        part: BodyPart,
    ) -> Result<Option<CanvasRect>, EditorError> {
        let finding =
            self.run(move |host| host.finding(&SegmentId::new(item_id), Micros(time_us)))??;
        let started = Instant::now();
        let detector = cutlass_ffi::load_detector(&self.home, part.into())?;
        let found = finding.find(&detector)?;
        cutlass_logger::info!(
            "picks: find a {part:?} took {} ms",
            started.elapsed().as_millis()
        );
        Ok(found.map(CanvasRect::of))
    }

    /// The box around the object tapped at canvas `x`, `y` in the video
    /// under the item, found with MobileSAM. Call it off the main thread.
    pub fn tap_track_box(
        &self,
        item_id: String,
        time_us: i64,
        x: f64,
        y: f64,
    ) -> Result<CanvasRect, EditorError> {
        let item = SegmentId::new(item_id);
        let (selecting, finding) = self.run(move |host| {
            let selecting = host.track_selecting(&item, Micros(time_us), x, y)?;
            let finding = host.finding(&item, Micros(time_us))?;
            Ok::<_, cutlass_ffi::FfiError>((selecting, finding))
        })??;
        let bounds = with_select_model(&self.home, |model| Ok(selecting.bounds(model)?))?;
        finding
            .on_canvas(bounds)
            .map(CanvasRect::of)
            .ok_or_else(|| failed("the video is not drawn here"))
    }

    /// Track what `rect` holds in the video under the item at `time_us`
    /// through that video, and make the item follow it: one undo step.
    /// Slow: call it off the main thread.
    pub fn track_item(
        &self,
        item_id: String,
        time_us: i64,
        rect: CanvasRect,
        progress: Arc<dyn JobProgress>,
    ) -> Result<(), EditorError> {
        let home = self.home.clone();
        let tracking = self.run(move |host| {
            host.tracking(
                &home,
                &SegmentId::new(item_id),
                Micros(time_us),
                (rect.x0, rect.y0),
                (rect.x1, rect.y1),
            )
        })??;
        let started = Instant::now();
        let path = tracking.run(&mut |done| progress.fraction(done))?;
        cutlass_logger::info!(
            "picks: tracked {} frames in {} ms",
            path.samples.len(),
            started.elapsed().as_millis()
        );
        self.run(move |host| host.land_tracking(&tracking, path))??;
        Ok(())
    }

    /// Stop the item following its track, one undo step.
    pub fn stop_following(&self, item_id: String) -> Result<(), EditorError> {
        self.run(move |host| host.stop_following(&SegmentId::new(item_id)))??;
        Ok(())
    }
}

/// A picking model to time on the phone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum PickBenchModel {
    /// Auto removal's model, reading squares of `side` pixels.
    Auto { side: u32 },
    /// Portrait matting, MODNet.
    Portrait,
    /// MobileSAM: reading a frame, and a click.
    Select,
    /// The follower: one frame of a run, reading squares of `side` and
    /// looking back at `recent` frames, in 16-bit floats when `half`.
    Follow { side: u32, recent: u32, half: bool },
    /// LaMa: one frame filled.
    Inpaint,
    /// The face detector.
    Face,
    /// PP-HumanSeg v2 Lite, the person finder, from the `humanseg` folder.
    /// Last, so bindings made before it still name the others alike.
    People,
}

/// Make a phone video's Auto removal BiRefNet_lite read at `side` (a
/// whole number of 32), not routed, for the bench; 0 routes it again.
#[uniffi::export]
pub fn pick_bench_auto_side(side: u32) {
    cutlass_ffi::set_bench_auto_side(side);
}

/// Where a run of Auto removal's model reading a `side` square goes on
/// this phone's GPU, as lines of text for the bench. Slow: call it off
/// the main thread.
#[uniffi::export]
pub fn pick_profile_auto(root: String, side: u32) -> Result<String, EditorError> {
    let home = open_home(&root)?;
    let text = cutlass_ffi::profile_auto(&home.models(), side)
        .map_err(|message| EditorError::Failed { message })?;
    for line in text.lines() {
        cutlass_logger::info!("picks: profile {line}");
    }
    Ok(text)
}

/// Time `model` in the Cutlass folder at `root` on this phone's GPU or
/// CPU, on a `width` by `height` frame, `runs` times: one line for a
/// bench. Slow: call it off the main thread.
#[uniffi::export]
pub fn pick_bench(
    root: String,
    model: PickBenchModel,
    gpu: bool,
    width: u32,
    height: u32,
    runs: u32,
) -> Result<String, EditorError> {
    let home = open_home(&root)?;
    let compute = if gpu {
        match cutlass_ffi::ai_compute(&home) {
            Compute::Gpu => Compute::Gpu,
            Compute::Cpu => return Err(failed("this phone's GPU did not pass the check")),
        }
    } else {
        Compute::Cpu
    };
    let bench = match model {
        PickBenchModel::Auto { side } => cutlass_ffi::PickBench::Auto(side),
        PickBenchModel::Portrait => cutlass_ffi::PickBench::Portrait,
        PickBenchModel::People => cutlass_ffi::PickBench::People,
        PickBenchModel::Select => cutlass_ffi::PickBench::Select,
        PickBenchModel::Follow { side, recent, half } => {
            cutlass_ffi::PickBench::Follow { side, recent, half }
        }
        PickBenchModel::Inpaint => cutlass_ffi::PickBench::Inpaint,
        PickBenchModel::Face => cutlass_ffi::PickBench::Face,
    };
    let line = cutlass_ffi::time_pick_model(
        &home.models(),
        bench,
        compute,
        (width, height),
        runs as usize,
    )
    .map_err(|message| EditorError::Failed { message })?;
    cutlass_logger::info!("picks: bench {line}");
    Ok(line)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Shares(Mutex<Vec<f32>>);

    impl JobProgress for Shares {
        fn fraction(&self, done: f32) -> bool {
            let mut heard = self.0.lock().unwrap();
            heard.push(done);
            heard.len() < 4
        }
    }

    #[test]
    fn each_job_of_a_sweep_reports_its_share_of_them_all_and_passes_a_stop_on() {
        let heard = Arc::new(Shares(Mutex::new(Vec::new())));
        let whole: Arc<dyn JobProgress> = heard.clone();
        let part = |index| PartOf {
            whole: Arc::clone(&whole),
            index,
            total: 2,
        };
        assert!(part(0).fraction(0.0));
        assert!(part(0).fraction(1.0));
        assert!(part(1).fraction(0.5));
        // Past its own end a job cannot run into the next one's share,
        // and the listener's stop is the job's.
        assert!(!part(1).fraction(7.0));
        assert_eq!(*heard.0.lock().unwrap(), [0.0, 0.5, 0.75, 1.0]);
    }

    /// The app asks on its way out of sight, while a tap may still be worked
    /// on: it does not wait for it. (Loading the model needs its download.)
    #[test]
    fn letting_the_selection_model_go_does_not_wait_for_a_tap_in_work() {
        let working = SELECT.lock().unwrap();
        std::thread::spawn(release_select_model).join().unwrap();
        drop(working);
        release_select_model();
        assert!(SELECT.lock().unwrap().is_none());
    }
}
