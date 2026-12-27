//! Video pictures for one evaluated frame.
//!
//! A segment the factory cannot open is omitted. The other layers still draw.
//! Identity fits the decoded picture inside the canvas, keeping its shape,
//! and centers it, so a smaller picture is scaled up and a larger one down.
//! Scale 1 is that fitted picture. The segment
//! clip then scales, rotates, flips, and moves that picture, and multiplies
//! its opacity. Rotation is degrees counterclockwise with positive Y up.
//! A translation of 1 is half the canvas. A file display quarter turn is
//! clockwise and is applied before that fit. The video material's crop quad
//! is in that oriented picture, from the top left, with Y down. An all-zero
//! quad is the whole picture. `crop_ratio` is not read. `crop_scale` above 1
//! shrinks the quad around its center. Alpha, rotation, position, and scale
//! keyframes are measured from the segment start. A line, an empty curve,
//! `none`, and an unknown curve stay straight and ignore their handles. Any
//! other curve is a cubic through the earlier key's right handle and the
//! later key's left handle. A graph id is not sampled. A segment canvas is
//! drawn behind that fitted picture.
//!
//! [`OpenClips`] keeps a file open for one draft revision. A later time seeks
//! that file. A failed open is not kept, so the next time tries again. A
//! clip open at the last revision whose file and timing did not change is
//! used again at the next one, with its decoded pictures and its thread,
//! and so are the matte, depth and subject videos made from it.
//! Besides the clips on screen, only the last few asked for stay open: the
//! others are closed, and open again if a later time shows them. See
//! [`preroll`]. A file that is there and will not open is named by
//! [`OpenClips::take_failed`].

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use cutlass_codec::access::{ColorPrimaries, ColorRange, PixelFormat, Transfer};
use cutlass_color::{Matrix, Signal, SignalCurve};
use cutlass_engine::{
    ClockKind, DecodedFrame, DisplayQuarter, EngineError, ReaderFactory, VideoSource,
    decoded_picture, open_plan, segment_plan_from, segment_plan_in,
};
use cutlass_gpu::{Affine, Placement, Projective, ToneCurve, YuvLayout, YuvMatrix, YuvTone};
use cutlass_model::{
    CAMERA_FRAME_MM, CAMERA_LENS_MM, CameraAt, Clip, Crop, Draft, DraftId, GroupPose,
    MaterialCanvas, MaterialRef, Micros, Segment, SegmentId, TimeRange, TrackAttribute,
    UniformScale,
};
use cutlass_picture::{CpuBytes, Picture, PictureSource, Sample, rgba_len};

use crate::canvas::{Backdrop, cover, image_backdrop, over_backdrop, segment_backdrop};
use crate::gpu::{GpuBackdrop, GpuLayer, GpuSource, YuvSamples};
use crate::worked::{Work, WorkedPhotos};

mod played;
mod preroll;
pub(crate) mod solid;

pub(crate) use preroll::NestKey;

/// Pictures each open clip decodes ahead of the time asked for, unless
/// [`OpenClips::set_read_ahead`] says another number.
const READ_AHEAD: usize = 8;

/// How much of the movie before a title or a caption comes on, and after it
/// goes, its picture is still kept: a drag to and fro over the cut between
/// two of them draws neither again. Each picture is as large as its text,
/// a title's up to 32 MB, so those the movie has passed are let go.
const TEXT_LINGER: i64 = 1_000_000;

/// How a set of open clips reads its files.
#[derive(Clone, Copy)]
struct Reading {
    patient: bool,
    /// Pictures decoded ahead of the time asked for.
    ahead: usize,
}

/// A clip whose file is there and did not open.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FailedOpen {
    pub segment: SegmentId,
    /// The file asked for.
    pub path: std::path::PathBuf,
    /// Why it did not open.
    pub cause: String,
}

/// Why [`open_clip`] has no clip.
enum NotOpened {
    /// The draft names no file to open for it, or the file is not there:
    /// the clip is left out, as it always was.
    Absent,
    /// The file is there and did not open.
    Failed(std::path::PathBuf, EngineError),
}

/// Open one clip and start its decode thread. A clip whose thread cannot
/// start still decodes on the caller's thread.
///
/// `kept` is the clip as the last revision opened it. When it reads the
/// same file with the same timing, it is used again instead.
fn open_clip(
    media: &ReaderFactory,
    draft: &Draft,
    id: &SegmentId,
    root: Option<&Path>,
    reading: Reading,
    still_edge: u32,
    kept: Option<VideoSource>,
) -> Result<VideoSource, NotOpened> {
    // A clip kept at another still size would show its photo at that size.
    let kept = kept.filter(|source| source.still_edge() == still_edge);
    // A clip with an enhanced copy, or else a filled one, draws from it;
    // a copy that will not open leaves the clip its own file.
    let copy = crate::enhance::enhanced_copy(draft, root, id)
        .or_else(|| crate::removal::removed_copy(draft, root, id))
        .and_then(|(path, from)| segment_plan_from(draft, id, path, from).ok());
    if let (Some(plan), Some(source)) = (&copy, &kept)
        && source.reads(media, plan)
    {
        return kept
            .map(|source| patient_as(source, reading.patient))
            .ok_or(NotOpened::Absent);
    }
    if let Some(plan) = copy
        && let Ok(mut source) = open_plan(media, plan, ClockKind::Export, 1)
    {
        source.set_still_edge(still_edge);
        return Ok(started(media, source, reading));
    }
    let own = segment_plan_in(draft, id, root).map_err(|_| NotOpened::Absent)?;
    // An animated sticker's file is drawn by its own reader, never
    // decoded: there is no clip to open for it, and nothing failed.
    if own
        .path
        .to_str()
        .is_some_and(cutlass_lottie::is_lottie_path)
    {
        return Err(NotOpened::Absent);
    }
    if let Some(source) = kept
        && source.reads(media, &own)
    {
        return Ok(patient_as(source, reading.patient));
    }
    let path = own.path.clone();
    let mut source = open_plan(media, own, ClockKind::Export, 1).map_err(|error| match error {
        EngineError::MissingFile { .. } => NotOpened::Absent,
        error => NotOpened::Failed(path, error),
    })?;
    source.set_still_edge(still_edge);
    Ok(started(media, source, reading))
}

/// `source` with its decode thread started, read as `reading` says.
fn started(media: &ReaderFactory, mut source: VideoSource, reading: Reading) -> VideoSource {
    let _ = source.read_ahead(media, reading.ahead);
    patient_as(source, reading.patient)
}

/// Where the file `stored` in a draft is: a relative path stays inside the
/// project folder `root`, and with none is read from the process directory.
/// `None` for one that would leave the folder.
pub(crate) fn stored_file(root: Option<&Path>, stored: &str) -> Option<std::path::PathBuf> {
    let path = Path::new(stored);
    match root {
        Some(root) if !path.is_absolute() => cutlass_engine::media_in_project(root, stored),
        _ => Some(path.to_path_buf()),
    }
}

fn patient_as(source: VideoSource, patient: bool) -> VideoSource {
    source.set_patient(patient);
    source
}

/// Open a video made from clip `id`'s own, its matte or its depth: `made`
/// names the file and where in the clip's file it starts. It decodes ahead
/// like the clip.
///
/// `kept` is that video as the last revision opened it. When it reads the
/// same file with the same timing, it is used again instead.
fn open_made(
    media: &ReaderFactory,
    draft: &Draft,
    id: &SegmentId,
    made: Option<(std::path::PathBuf, Micros)>,
    reading: Reading,
    kept: Option<VideoSource>,
) -> Option<VideoSource> {
    let (path, from) = made?;
    let plan = segment_plan_from(draft, id, path, from).ok()?;
    if let Some(source) = kept
        && source.reads(media, &plan)
    {
        return Some(patient_as(source, reading.patient));
    }
    let source = open_plan(media, plan, ClockKind::Export, 1).ok()?;
    Some(started(media, source, reading))
}

/// The videos that did open.
fn opened(videos: HashMap<SegmentId, Option<VideoSource>>) -> HashMap<SegmentId, VideoSource> {
    videos
        .into_iter()
        .filter_map(|(id, video)| Some((id, video?)))
        .collect()
}

/// A shape drawn once and shown on every frame after: the shape as it was
/// drawn, the density it was asked for, the density it was drawn at, and
/// the picture.
#[derive(Clone)]
pub(crate) struct KeptShape {
    pub(crate) shape: cutlass_model::MaterialShape,
    pub(crate) wanted: f64,
    pub(crate) drawn: f64,
    pub(crate) raster: CpuBytes,
}

/// The videos made from clips' own that the last revision had open.
#[derive(Default)]
struct KeptMade {
    relights: HashMap<SegmentId, VideoSource>,
    mattes: HashMap<SegmentId, VideoSource>,
    subjects: HashMap<SegmentId, VideoSource>,
}

impl KeptMade {
    fn remove(&mut self, id: &SegmentId) {
        self.relights.remove(id);
        self.mattes.remove(id);
        self.subjects.remove(id);
    }

    /// Keep only those of the clips `keep` says.
    fn retain(&mut self, keep: impl Fn(&SegmentId) -> bool) {
        for videos in [&mut self.relights, &mut self.mattes, &mut self.subjects] {
            videos.retain(|id, _| keep(id));
        }
    }
}

/// Open video files for one draft revision.
pub struct OpenClips {
    draft: Option<DraftId>,
    revision: u64,
    bound: bool,
    /// Project folder for a relative media path. An absolute path ignores it.
    root: Option<std::path::PathBuf>,
    sources: HashMap<SegmentId, VideoSource>,
    /// The clips the last revision had open, waiting to be used again. One
    /// whose file or timing changed is dropped when it is asked for.
    kept: HashMap<SegmentId, VideoSource>,
    /// The compounds the last revision had open, waiting the same way.
    kept_nests: HashMap<NestKey, OpenClips>,
    /// The depth, matte and subject videos the last revision had open,
    /// waiting the same way.
    kept_made: KeptMade,
    /// Relit clips' depth videos for this revision; `None` is a clip
    /// whose depth is not made yet.
    relights: HashMap<SegmentId, Option<VideoSource>>,
    /// Cut-out clips' matte videos for this revision; `None` is a clip
    /// whose matte is not made yet.
    mattes: HashMap<SegmentId, Option<VideoSource>>,
    /// How the subject of clips a body effect is bound to is found, for
    /// clips with no Remove BG of their own; `None` is a clip whose subject
    /// cannot be found yet.
    subjects: HashMap<SegmentId, Option<Subject>>,
    nests: HashMap<NestKey, OpenClips>,
    /// The insides of multi-camera clips drawn this revision.
    played: played::KeptInsides,
    images: HashMap<String, CpuBytes>,
    /// Title rasters by segment, with the density each was drawn at. A
    /// title does not change within a revision unless its scale is keyed.
    texts: HashMap<SegmentId, crate::text::KeptTitle>,
    /// Caption rasters by segment: the page last drawn, with a key for
    /// everything that went into it and the density it was drawn at.
    captions: HashMap<SegmentId, (u64, f64, CpuBytes)>,
    /// Shape rasters by segment. A move or another clip's edit leaves a
    /// shape as it was, so these outlive a revision; each is checked
    /// against its shape before it is shown.
    shapes: HashMap<SegmentId, KeptShape>,
    /// Off, a clip whose picture is not decoded yet shows its last one.
    patient: bool,
    /// Pictures each clip decodes ahead. See [`Self::set_read_ahead`].
    ahead: usize,
    /// The longest edge a photo's picture is made at. See
    /// [`Self::set_still_edge`].
    still_edge: u32,
    /// See [`Self::set_shown_scale`].
    shown_scale: f64,
    /// Lottie files by stored path; `None` is a file that did not read.
    lotties: HashMap<String, Option<Arc<cutlass_lottie::Animation>>>,
    /// Steadied clips' plans, by segment.
    steadies: HashMap<SegmentId, Arc<crate::steady::Steady>>,
    /// Reframed clips' planned windows, by segment.
    reframes: HashMap<SegmentId, Arc<crate::reframe::Reframed>>,
    /// The draft with those windows as crops, for the masks and cut-outs
    /// measured over them.
    cut: crate::reframe::Cut,
    /// Retouched clips' kept faces, by segment.
    faces: HashMap<SegmentId, Arc<crate::retouch::Faced>>,
    /// Photos with their own work done, shared with the compounds' clips.
    worked: Arc<WorkedPhotos>,
    /// Compounds this frame may still place, shared with the compounds'
    /// clips.
    compounds_left: Arc<AtomicU32>,
    /// The 3D models the project draws, shared with the compounds' clips.
    models: Arc<crate::model_store::Models>,
    /// These are a compound's clips: its parent's revisions are the ones
    /// `worked` follows.
    nested: bool,
    /// The finder these clips use in place of the process's, if any.
    finder: Option<Arc<dyn crate::subject::SubjectFinder>>,
    /// These are the files of a multi-camera clip's cameras, or of a
    /// compound clip on one: they stay open while another camera is shown.
    cameras: bool,
    /// The frames drawn so far, counted by the project's clips.
    drawn: u64,
    /// When each clip was last wanted. See [`preroll`].
    wanted: HashMap<SegmentId, preroll::Wanted>,
    /// The clips an earlier part of this look ahead has settled, which a
    /// later cut must not send elsewhere, and which look ahead that was.
    claimed: (u64, HashSet<SegmentId>),
    /// How many clips may be open besides those on screen.
    limits: preroll::Limits,
    /// The frame each time of a run that only goes forward starts at, for
    /// the last second of it. See [`Self::forward_to`].
    forward: VecDeque<(u64, Micros)>,
    /// The looks ahead made so far.
    looks: u64,
    /// A camera that has just come on and has no picture is left out and
    /// noted, so the caller can keep the picture before it.
    holding: bool,
    /// The clips whose file is there and did not open this revision.
    failed: HashMap<SegmentId, FailedOpen>,
}

impl OpenClips {
    #[must_use]
    pub fn new() -> Self {
        Self {
            draft: None,
            revision: 0,
            bound: false,
            root: None,
            sources: HashMap::new(),
            kept: HashMap::new(),
            kept_nests: HashMap::new(),
            kept_made: KeptMade::default(),
            relights: HashMap::new(),
            mattes: HashMap::new(),
            subjects: HashMap::new(),
            nests: HashMap::new(),
            played: played::KeptInsides::default(),
            images: HashMap::new(),
            texts: HashMap::new(),
            captions: HashMap::new(),
            shapes: HashMap::new(),
            patient: true,
            ahead: READ_AHEAD,
            still_edge: cutlass_gpu::MAX_EDGE,
            shown_scale: 1.0,
            lotties: HashMap::new(),
            steadies: HashMap::new(),
            reframes: HashMap::new(),
            cut: crate::reframe::Cut::default(),
            faces: HashMap::new(),
            worked: Arc::default(),
            compounds_left: Arc::new(AtomicU32::new(crate::nest::MAX_PLACED_COMPOUNDS)),
            models: Arc::default(),
            nested: false,
            finder: None,
            cameras: false,
            drawn: 0,
            wanted: HashMap::new(),
            claimed: (0, HashSet::new()),
            limits: preroll::Limits::default(),
            forward: VecDeque::new(),
            looks: 0,
            holding: false,
            failed: HashMap::new(),
        }
    }

    /// The clips whose file is there and did not open since the last call,
    /// in these clips and their compounds', in segment order. Such a clip
    /// was left out of the pictures drawn. A caller that must not write a
    /// picture with a clip missing, as export must not, fails on one; a
    /// file that is not there is not named here, and its clip is left out
    /// as before.
    pub fn take_failed(&mut self) -> Vec<FailedOpen> {
        let mut failed: Vec<FailedOpen> = self.failed.drain().map(|(_, failed)| failed).collect();
        for nest in self.nests.values_mut() {
            failed.extend(nest.take_failed());
        }
        failed.sort_by(|a, b| a.segment.as_str().cmp(b.segment.as_str()));
        failed
    }

    /// How many clips are open, those of compounds and those waiting to be
    /// used again among them.
    #[must_use]
    pub fn open_count(&self) -> usize {
        let nests = self.nests.values().chain(self.kept_nests.values());
        self.sources.len() + self.kept.len() + nests.map(Self::open_count).sum::<usize>()
    }

    /// Finds body-effect subjects with `finder` in place of the one
    /// [`crate::set_subject_finder`] set, from the next revision.
    pub fn set_subject_finder(&mut self, finder: Option<Arc<dyn crate::subject::SubjectFinder>>) {
        self.finder = finder;
    }

    /// Make each photo's picture no longer than `edge` on its longer edge.
    /// A 12 megapixel photo is 46 MB as a picture; preview, which shows it
    /// at about the size of a screen, asks for less so a project of photos
    /// stays inside a phone's memory. Export leaves the default, the
    /// GPU's [`cutlass_gpu::MAX_EDGE`], and draws every photo at full size.
    /// A new edge closes the open clips; they open again at it.
    pub fn set_still_edge(&mut self, edge: u32) {
        let edge = edge.clamp(1, cutlass_gpu::MAX_EDGE);
        if edge == self.still_edge {
            return;
        }
        self.still_edge = edge;
        self.sources.clear();
        self.kept.clear();
        self.kept_nests.clear();
        self.nests.clear();
        self.worked.clear();
    }

    /// Decode `pictures` ahead of the time asked for in each clip, at least
    /// one. More rides over a slow stretch; each one is a whole picture held
    /// in memory for every open clip, so a caller with many clips open at
    /// once asks for few. A new number closes the open clips; they open
    /// again with it.
    pub fn set_read_ahead(&mut self, pictures: usize) {
        let pictures = pictures.max(1);
        if pictures == self.ahead {
            return;
        }
        self.ahead = pictures;
        self.sources.clear();
        self.kept.clear();
        self.kept_nests.clear();
        self.kept_made = KeptMade::default();
        self.relights.clear();
        self.mattes.clear();
        self.subjects.clear();
        self.nests.clear();
    }

    /// The pictures each clip decodes ahead of the time asked for.
    #[must_use]
    pub fn read_ahead(&self) -> usize {
        self.ahead
    }

    fn reading(&self) -> Reading {
        Reading {
            patient: self.patient,
            ahead: self.ahead,
        }
    }

    /// How many times its size each way the canvas is shown at, for a
    /// renderer that draws the frame's layers larger than the canvas:
    /// titles, captions and shapes are drawn with that many more pixels, so
    /// they stay sharp. 1, as it starts, for the canvas's own size or less.
    pub fn set_shown_scale(&mut self, scale: f64) {
        self.shown_scale = if scale.is_finite() {
            scale.max(1.0)
        } else {
            1.0
        };
    }

    /// The scale last given to [`Self::set_shown_scale`].
    #[must_use]
    pub fn shown_scale(&self) -> f64 {
        self.shown_scale
    }

    /// The [`Self::set_shown_scale`] for a compound's clips, whose own
    /// canvas is `child` and which is drawn on one of size `canvas`.
    pub(crate) fn shown_scale_in(&self, canvas: (u32, u32), child: (u32, u32)) -> f64 {
        let scale = self.shown_scale;
        let shown = (f64::from(canvas.0) * scale, f64::from(canvas.1) * scale);
        cutlass_gpu::grown_by(scale, shown, child)
    }

    /// The longest edge a photo's picture is made at.
    #[must_use]
    pub fn still_edge(&self) -> u32 {
        self.still_edge
    }

    /// Wait for every clip's picture, as export must, or show a clip's last
    /// picture while the one asked for decodes, as preview does.
    pub fn set_patient(&mut self, patient: bool) {
        self.patient = patient;
        for source in self
            .sources
            .values()
            .chain(self.relights.values().flatten())
            .chain(self.mattes.values().flatten())
            .chain(self.subjects.values().flatten().filter_map(Subject::made))
        {
            source.set_patient(patient);
        }
        for subject in self.subjects.values().flatten() {
            if let Subject::Live(live) = subject {
                live.set_patient(patient);
            }
        }
        for nest in self.nests.values_mut() {
            nest.set_patient(patient);
        }
    }

    /// Leave 3D models out of the frames, and have [`Self::take_stale`] say
    /// so as it does while one is read, until this is called with `false`:
    /// for a preview whose GPU is not ready to draw them. Their files are
    /// read meanwhile. A patient caller has them all the same.
    pub fn hold_models(&mut self, held: bool) {
        self.models.hold(held);
    }

    /// Leave out of a frame each 3D model that `gate` says the GPU has not
    /// got yet, as [`Self::hold_models`] does all of them.
    pub fn set_model_gate(&mut self, gate: Option<crate::ModelGate>) {
        self.models.set_gate(gate);
    }

    /// Whether any clip showed an earlier picture than the one asked for
    /// since the last call. A caller redraws until this is false.
    pub fn take_stale(&mut self) -> bool {
        let mut stale = self.models.take_waiting();
        for source in self
            .sources
            .values()
            .chain(self.relights.values().flatten())
            .chain(self.mattes.values().flatten())
            .chain(self.subjects.values().flatten().filter_map(Subject::made))
        {
            stale |= source.take_stale();
        }
        for subject in self.subjects.values().flatten() {
            if let Subject::Live(live) = subject {
                stale |= live.take_waiting();
            }
        }
        for nest in self.nests.values_mut() {
            stale |= nest.take_stale();
        }
        stale
    }

    /// Drops every open file.
    pub fn clear(&mut self) {
        self.sources.clear();
        self.kept.clear();
        self.kept_nests.clear();
        self.kept_made = KeptMade::default();
        self.relights.clear();
        self.mattes.clear();
        self.subjects.clear();
        self.nests.clear();
        self.played.clear();
        self.wanted.clear();
        self.images.clear();
        self.texts.clear();
        self.captions.clear();
        self.shapes.clear();
        self.lotties.clear();
        self.steadies.clear();
        self.reframes.clear();
        self.faces.clear();
        self.worked.clear();
        self.models.clear();
        self.failed.clear();
        self.forward.clear();
        self.draft = None;
        self.revision = 0;
        self.bound = false;
    }

    /// The Lottie animation stored at `stored`, read once per revision. A
    /// relative path stays inside the project folder. A file past
    /// [`cutlass_lottie::limits::MAX_BYTES`], unreadable or not an animation
    /// is `None`.
    pub(crate) fn lottie(&mut self, stored: &str) -> Option<Arc<cutlass_lottie::Animation>> {
        if let Some(known) = self.lotties.get(stored) {
            return known.clone();
        }
        let read = stored_file(self.root.as_deref(), stored).and_then(|path| {
            let size = std::fs::metadata(&path).ok()?.len();
            if size > cutlass_lottie::limits::MAX_BYTES as u64 {
                return None;
            }
            let bytes = std::fs::read(&path).ok()?;
            cutlass_lottie::Animation::parse(&bytes).ok().map(Arc::new)
        });
        self.lotties.insert(stored.to_owned(), read.clone());
        read
    }

    /// The 3D model stored at `stored`, read once by the whole process and
    /// kept across revisions while the draft uses it. A patient caller
    /// waits for it; another gets `None` while it is read elsewhere, and
    /// [`Self::take_stale`] says so. A file that is not there or does not
    /// read is `None` too.
    pub(crate) fn model(&self, stored: &str) -> Option<Arc<cutlass_glb::Model>> {
        let path = stored_file(self.root.as_deref(), stored)?;
        self.models.get(&path, self.patient)
    }

    /// A frame of the project is about to be drawn from these clips. A
    /// compound clip's frame is part of its parent's.
    pub(crate) fn next_frame(&self) {
        if !self.nested {
            self.models.next_frame();
        }
    }

    /// The models kept, for a test to look at.
    #[cfg(test)]
    pub(crate) fn models(&self) -> &crate::model_store::Models {
        &self.models
    }

    /// The light over `segment` at `time`, opening its depth video the
    /// first time it is lit this revision. `None` when it is not relit.
    fn light(
        &mut self,
        media: &ReaderFactory,
        draft: &Draft,
        segment: &Segment,
        time: Micros,
    ) -> Option<cutlass_effects::Lighting> {
        let lit = crate::relight::light_at(draft, segment, time)?;
        if !self.relights.contains_key(&segment.id) {
            let depth = open_made(
                media,
                draft,
                &segment.id,
                crate::relight::relight_depth(draft, self.root.as_deref(), &segment.id),
                self.reading(),
                self.kept_made.relights.remove(&segment.id),
            );
            self.relights.insert(segment.id.clone(), depth);
        }
        Some(lit)
    }

    /// `segment`'s Remove BG settings, opening its matte video the first
    /// time it is drawn this revision. `None` when it has none.
    fn matting(
        &mut self,
        media: &ReaderFactory,
        draft: &Draft,
        segment: &Segment,
    ) -> Option<cutlass_effects::Matting> {
        let matting = cutlass_effects::segment_matting(draft, segment)?;
        if !self.mattes.contains_key(&segment.id) {
            let matte = open_made(
                media,
                draft,
                &segment.id,
                crate::matte::matte_video(draft, self.root.as_deref(), &segment.id),
                self.reading(),
                self.kept_made.mattes.remove(&segment.id),
            );
            self.mattes.insert(segment.id.clone(), matte);
        }
        Some(matting)
    }

    /// The matte video opened for clip `id`.
    fn matte(&self, id: &SegmentId) -> Option<&VideoSource> {
        self.mattes.get(id).and_then(Option::as_ref)
    }

    /// How the subject of `segment` is found for the body effects bound
    /// to it, opening the matte video that finds it the first time it is
    /// drawn this revision. A clip with Remove BG reads its own matte.
    /// `None` when no body effect is bound to it.
    fn subject(
        &mut self,
        media: &ReaderFactory,
        draft: &Draft,
        segment: &Segment,
    ) -> Option<cutlass_effects::Matting> {
        let matting = crate::matte::subject_matting(draft, segment)?;
        if cutlass_effects::segment_matting(draft, segment).is_some() {
            // Its own matte, opened for the cut.
            self.matting(media, draft, segment);
        } else if !self.subjects.contains_key(&segment.id) {
            // Found as it is drawn when the app gave a finder, else read
            // from the matte a job made.
            let live = self
                .finder
                .clone()
                .or_else(crate::subject::subject_finder)
                .map(|finder| {
                    Subject::Live(crate::subject::LiveSubject::new(finder, self.patient))
                });
            let found = live.or_else(|| {
                open_made(
                    media,
                    draft,
                    &segment.id,
                    crate::matte::subject_video(draft, self.root.as_deref(), &segment.id),
                    self.reading(),
                    self.kept_made.subjects.remove(&segment.id),
                )
                .map(|video| Subject::Made(Box::new(video)))
            });
            self.subjects.insert(segment.id.clone(), found);
        }
        Some(matting)
    }

    /// What finds clip `id`'s subject: its own Remove BG's matte, or the
    /// matte or finder opened for its body effects.
    fn subject_matte(&self, id: &SegmentId) -> Option<MatteFrom<'_>> {
        self.matte(id)
            .map(MatteFrom::Made)
            .or_else(|| match self.subjects.get(id)?.as_ref()? {
                Subject::Made(video) => Some(MatteFrom::Made(video)),
                Subject::Live(live) => Some(MatteFrom::Live(live)),
            })
    }

    /// The depth video opened for clip `id`.
    fn depth(&self, id: &SegmentId) -> Option<&VideoSource> {
        self.relights.get(id).and_then(Option::as_ref)
    }

    /// The project folder, when there is one.
    pub(crate) fn root(&self) -> Option<&Path> {
        self.root.as_deref()
    }

    /// Steadied clips' plans, kept until the clips are dropped.
    pub(crate) fn steadies(&mut self) -> &mut HashMap<SegmentId, Arc<crate::steady::Steady>> {
        &mut self.steadies
    }

    /// Reframed clips' planned windows, kept until the clips are dropped.
    pub(crate) fn reframes(&mut self) -> &mut HashMap<SegmentId, Arc<crate::reframe::Reframed>> {
        &mut self.reframes
    }

    /// The draft as its reframed clips' windows cut it.
    pub(crate) fn cut(&mut self) -> &mut crate::reframe::Cut {
        &mut self.cut
    }

    /// Read retouched clips' faces from the project again: a search
    /// landed.
    pub fn forget_faces(&mut self) {
        self.faces.clear();
    }

    /// Retouched clips' kept faces, read once until the clips are
    /// dropped.
    pub(crate) fn faces(&mut self) -> &mut HashMap<SegmentId, Arc<crate::retouch::Faced>> {
        &mut self.faces
    }

    /// Shape rasters, kept across revisions, and how many times its size the canvas is shown at.
    pub(crate) fn shapes(&mut self) -> (&mut HashMap<SegmentId, KeptShape>, f64) {
        (&mut self.shapes, self.shown_scale)
    }

    /// Title and caption rasters kept for this revision, for a frame of
    /// `draft` at `time`. Only the clips on screen then, and those that end
    /// or start within [`TEXT_LINGER`] of it, keep theirs. The others'
    /// are let go first, as the files of clips that have played are closed,
    /// and are drawn again if a later frame shows them: a movie exported
    /// or looked through held every title and caption it had passed until
    /// its end or the next edit.
    pub(crate) fn texts(&mut self, draft: &Draft, time: Micros) -> crate::text::KeptText<'_> {
        self.drop_passed_texts(draft, time);
        crate::text::KeptText {
            titles: &mut self.texts,
            captions: &mut self.captions,
            shown_scale: self.shown_scale,
        }
    }

    /// Let go of the title and caption pictures of every clip of `draft`
    /// that is not within [`TEXT_LINGER`] of `time`, and of clips it no
    /// longer has. A clip that covers `time` always keeps its own.
    fn drop_passed_texts(&mut self, draft: &Draft, time: Micros) {
        if self.texts.is_empty() && self.captions.is_empty() {
            return;
        }
        let near: HashSet<&SegmentId> = draft
            .tracks
            .iter()
            .flat_map(|row| &row.segments)
            .filter(|clip| {
                let from = clip.target.start.0.saturating_sub(TEXT_LINGER);
                let until = clip.target.end().0.saturating_add(TEXT_LINGER);
                from <= time.0 && time.0 < until
            })
            .map(|clip| &clip.id)
            .collect();
        self.texts.retain(|id, _| near.contains(id));
        self.captions.retain(|id, _| near.contains(id));
    }

    /// A new frame of the whole project: its compounds are counted anew.
    pub(crate) fn start_frame(&self) {
        self.compounds_left
            .store(crate::nest::MAX_PLACED_COMPOUNDS, Ordering::Relaxed);
    }

    /// Count one more compound placed, and whether it may be.
    pub(crate) fn place_compound(&self) -> bool {
        self.compounds_left
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                left.checked_sub(1)
            })
            .is_ok()
    }

    /// Open files for the compound clip `id`.
    ///
    /// Each compound keeps its own child files. A second segment that stores
    /// its own copy of a nest does not share them. The cuts of one
    /// multi-camera clip along a row do: see [`NestKey`].
    pub(crate) fn child(&mut self, id: &NestKey) -> &mut Self {
        let root = self.root.clone();
        let patient = self.patient;
        let (still_edge, ahead) = (self.still_edge, self.ahead);
        let worked = Arc::clone(&self.worked);
        let compounds_left = Arc::clone(&self.compounds_left);
        let models = Arc::clone(&self.models);
        let (cameras, holding, drawn) = (self.cameras, self.holding, self.drawn);
        let limits = self.limits;
        if !self.nests.contains_key(id)
            && let Some(kept) = self.kept_nests.remove(id)
        {
            self.nests.insert(id.clone(), kept);
        }
        let child = self.nests.entry(id.clone()).or_default();
        if child.root.is_none() {
            child.root = root;
        }
        if child.patient != patient {
            child.set_patient(patient);
        }
        child.set_still_edge(still_edge);
        child.set_read_ahead(ahead);
        child.nested = true;
        child.cameras = cameras || matches!(id, NestKey::Cameras { .. });
        child.holding = holding;
        child.drawn = drawn;
        child.limits = limits;
        child.worked = worked;
        child.compounds_left = compounds_left;
        child.models = models;
        child
    }

    /// The folder a relative media path is joined to. `None` opens a relative path from the process directory.
    pub fn set_project(&mut self, root: Option<&Path>) {
        self.root = root.map(Path::to_path_buf);
    }

    /// Open clip `id` unless it is open: used again from the last revision
    /// when it reads the same file the same way. `false` when it will not
    /// open; [`Self::take_failed`] then names it if its file is there.
    fn ensure_clip(&mut self, media: &ReaderFactory, draft: &Draft, id: &SegmentId) -> bool {
        if self.sources.contains_key(id) {
            self.wanted.entry(id.clone()).or_default().last = self.drawn;
            return true;
        }
        let kept = self.kept.remove(id);
        let source = match open_clip(
            media,
            draft,
            id,
            self.root.as_deref(),
            self.reading(),
            self.still_edge,
            kept,
        ) {
            Ok(source) => source,
            Err(NotOpened::Absent) => return false,
            Err(NotOpened::Failed(path, error)) => {
                if !self.failed.contains_key(id) {
                    cutlass_logger::warn!(
                        "clip {} did not open {}: {error}",
                        id.as_str(),
                        path.display()
                    );
                }
                self.failed.insert(
                    id.clone(),
                    FailedOpen {
                        segment: id.clone(),
                        path,
                        cause: error.to_string(),
                    },
                );
                return false;
            }
        };
        self.failed.remove(id);
        self.wanted.entry(id.clone()).or_default().last = self.drawn;
        self.sources.insert(id.clone(), source);
        true
    }

    /// Follow `draft` at `revision`: a new one sets the open clips aside
    /// to be used again.
    pub(crate) fn prepare(&mut self, draft: &Draft, revision: u64) {
        if self.bound && self.draft.as_ref() == Some(&draft.id) && self.revision == revision {
            return;
        }
        self.failed.clear();
        // Clips and compounds wait to be used again; a clip the new
        // revision does not ask for is dropped at the revision after.
        let (sources, nests) = (
            std::mem::take(&mut self.sources),
            std::mem::take(&mut self.nests),
        );
        // So does what was made from a clip's file.
        let made = KeptMade {
            relights: opened(std::mem::take(&mut self.relights)),
            mattes: opened(std::mem::take(&mut self.mattes)),
            subjects: std::mem::take(&mut self.subjects)
                .into_iter()
                .filter_map(|(id, subject)| match subject? {
                    Subject::Made(video) => Some((id, *video)),
                    Subject::Live(_) => None,
                })
                .collect(),
        };
        if self.cameras {
            // A live switch is a revision. The cameras it leaves stay open
            // for the next one, as long as the clip has them.
            self.kept.extend(sources);
            self.kept_nests.extend(nests);
            self.kept_made.relights.extend(made.relights);
            self.kept_made.mattes.extend(made.mattes);
            self.kept_made.subjects.extend(made.subjects);
            self.drop_gone(draft);
        } else {
            self.kept = sources;
            self.kept_nests = nests;
            self.kept_made = made;
            self.wanted.retain(|id, _| self.kept.contains_key(id));
        }
        self.played.clear();
        self.images.clear();
        self.texts.clear();
        self.captions.clear();
        self.lotties.clear();
        if !self.nested {
            self.worked.next_revision();
            self.models.next_revision(self.root.as_deref(), draft);
        }
        self.draft = Some(draft.id.clone());
        self.revision = revision;
        self.bound = true;
    }
}

impl Default for OpenClips {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) struct VideoLayer<'a> {
    pub(crate) paint_layer: i32,
    pub(crate) track_index: usize,
    pub(crate) segment_index: usize,
    pub(crate) placed: Placed<'a>,
}

/// Scale, rotation, flip, translation, and opacity for one picture.
///
/// `scale_x` and `scale_y` are positive. A negative clip scale flips that
/// axis and uses the absolute value. `sin` and `cos` are the counterclockwise
/// rotation, with positive Y up. `dx` is pixels to the right and `dy` is
/// pixels up. One translation unit is half the canvas on that axis.
///
/// The picture turns and is sized about its pivot, a share of its own half
/// size from its middle with Y up. The translation says where the middle
/// sits when the picture is neither turned nor sized, so the pivot leaves
/// such a picture where it is.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PictureTransform {
    scale_x: f64,
    scale_y: f64,
    sin: f64,
    cos: f64,
    flip_h: bool,
    flip_v: bool,
    dx: f64,
    dy: f64,
    pivot_x: f64,
    pivot_y: f64,
    opacity: u8,
    geometry_identity: bool,
    /// Keep the picture's own size instead of fitting it to the canvas.
    native: bool,
    /// Picture pixels to one drawn pixel of a native picture.
    density: f64,
    /// Depth and tilt, for a clip drawn in 3D that is off the canvas plane
    /// or tilted; `None` draws it flat.
    space: Option<Depth>,
    /// Where the frameless compound it is drawn in puts it, before its
    /// camera sees it; `None` outside one. A clip in one always has a
    /// `space`, flat at depth 0 when it is not in 3D itself.
    pose: Option<GroupPose>,
}

/// A clip's depth and tilt as the camera sees it: `z` in canvas pixels
/// toward the viewer, then the sine and cosine of its tilt about its
/// horizontal line (positive tips the top away) and its turn about its
/// vertical line (positive turns the right edge away).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Depth {
    z: f64,
    sin_x: f64,
    cos_x: f64,
    sin_y: f64,
    cos_y: f64,
    /// How far turning about a point off the card moves its pivot, in
    /// canvas pixels with y up ([`cutlass_model::Space::swing`]).
    swing: [f64; 3],
    /// Left out while the camera sees its back.
    hide_back: bool,
    /// Its thickness, bend and wave.
    solid: solid::Solid,
    /// The camera it is seen through.
    camera: Camera,
    /// The lens of a camera of its own, seen through instead: it stands
    /// where [`Card::of`] finds the clip's pivot.
    own_lens: Option<f64>,
}

/// A card's x and y axes in space, turned `spin` (a sine and cosine) in
/// its own plane, tipped `tip` about its horizontal line, then turned
/// `turn` about its vertical one: unscaled, y up, z toward the viewer.
fn card_axes(
    (sin, cos): (f64, f64),
    (sin_x, cos_x): (f64, f64),
    (sin_y, cos_y): (f64, f64),
) -> ([f64; 3], [f64; 3]) {
    let turned = |x: f64, y: f64| {
        // Tipped about x: y' = y cos + z sin, z' = -y sin (z is 0 here).
        let (y1, z1) = (y * cos_x, -y * sin_x);
        // Turned about y: x' = x cos + z sin, z' = -x sin + z cos.
        [x * cos_y + z1 * sin_y, y1, -x * sin_y + z1 * cos_y]
    };
    (turned(cos, sin), turned(-sin, cos))
}

/// The default camera's distance from the canvas, in canvas pixels: a
/// 50 mm lens on a frame 36 mm wide, the canvas width across. It sees the
/// canvas plane pixel for pixel, so a clip in 3D at depth 0 with no tilt
/// lands where it would flat.
pub(crate) fn camera_distance(canvas_w: u32) -> f64 {
    f64::from(canvas_w) * CAMERA_LENS_MM / CAMERA_FRAME_MM
}

/// A camera in canvas pixels: where it stands, from the canvas middle with
/// y up and z toward the viewer; the rows that turn a direction in space
/// into the camera's own, x right, y up, looking down -z; and its focal
/// length.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Camera {
    at: [f64; 3],
    view: [[f64; 3]; 3],
    focal: f64,
    /// Where it draws what is straight ahead, from the canvas middle, right
    /// and up: the middle but for a clip's own camera.
    shift: [f64; 2],
    /// Whether it is the default camera, which leaves a clip at rest flat.
    default: bool,
}

impl Camera {
    /// The camera clip `camera` on a canvas this size, or the default
    /// camera for none. Its depth is from where the default stands; its
    /// lens zooms without moving it.
    pub(crate) fn of(camera: Option<CameraAt>, canvas: (u32, u32)) -> Self {
        let camera = camera.unwrap_or(CameraAt::DEFAULT);
        let (cw, ch) = (f64::from(canvas.0), f64::from(canvas.1));
        // The camera's turn is its pan (about y, positive looks right),
        // after its tilt (about x, positive looks up), after its roll
        // (about its line of sight, counterclockwise): R = Ry(-pan) Rx(tilt)
        // Rz(roll). Its rows turn the camera's directions into space's, so
        // its columns turn space's into the camera's.
        let (sp, cp) = sin_cos((-camera.pan).rem_euclid(360.0));
        let (st, ct) = sin_cos(camera.tilt.rem_euclid(360.0));
        let (sr, cr) = sin_cos(camera.roll.rem_euclid(360.0));
        let yaw = [[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]];
        let pitch = [[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]];
        let roll = [[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]];
        let turn = product(product(yaw, pitch), roll);
        let view = [
            [turn[0][0], turn[1][0], turn[2][0]],
            [turn[0][1], turn[1][1], turn[2][1]],
            [turn[0][2], turn[1][2], turn[2][2]],
        ];
        Self {
            at: [
                camera.x * cw / 2.0,
                camera.y * ch / 2.0,
                camera_distance(canvas.0) + camera.z * cw / 2.0,
            ],
            view,
            focal: cw * camera.lens / CAMERA_FRAME_MM,
            shift: [0.0; 2],
            default: camera == CameraAt::DEFAULT,
        }
    }

    /// A clip's own camera, with a lens `focal` canvas pixels long: square
    /// in front of `at` and far enough back to see it at its size.
    fn own(at: [f64; 3], focal: f64) -> Self {
        Self {
            at: [at[0], at[1], at[2] + focal],
            view: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            focal,
            shift: [at[0], at[1]],
            default: true,
        }
    }

    /// The point `p` in space, in the camera's own frame.
    fn sees(&self, p: [f64; 3]) -> [f64; 3] {
        let d = [p[0] - self.at[0], p[1] - self.at[1], p[2] - self.at[2]];
        self.turned(d)
    }

    /// The direction `d` in space, in the camera's own frame.
    fn turned(&self, d: [f64; 3]) -> [f64; 3] {
        let row = |r: [f64; 3]| r[0] * d[0] + r[1] * d[1] + r[2] * d[2];
        [row(self.view[0]), row(self.view[1]), row(self.view[2])]
    }
}

fn product(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

/// How a clip's body-effect subject is found this revision.
enum Subject {
    /// From the matte video a job made.
    Made(Box<VideoSource>),
    /// By the app's finder as the clip is drawn.
    Live(crate::subject::LiveSubject),
}

impl Subject {
    fn made(&self) -> Option<&VideoSource> {
        match self {
            Self::Made(video) => Some(video),
            Self::Live(_) => None,
        }
    }
}

/// Where a clip's matte comes from as it is drawn.
#[derive(Clone, Copy)]
pub(crate) enum MatteFrom<'a> {
    Made(&'a VideoSource),
    Live(&'a crate::subject::LiveSubject),
}

pub(crate) struct Placed<'a> {
    source: &'a VideoSource,
    width: u32,
    height: u32,
    transform: PictureTransform,
    crop: Crop,
    crop_scale: f64,
    backdrop: Backdrop,
    /// The steadying correction at this frame.
    steady: Option<cutlass_motion::Correction>,
    /// The clip's depth video and the light over it at this frame.
    relight: Option<(&'a VideoSource, cutlass_effects::Lighting)>,
    /// The clip's faces and skin sliders at this frame, when they touch it
    /// up.
    retouch: Option<cutlass_effects::Retouch>,
    /// The clip's matte video and its Remove BG settings.
    matte: Option<(MatteFrom<'a>, cutlass_effects::Matting)>,
    /// What finds the clip's subject for the body effects bound to it, and
    /// how it is cut.
    subject: Option<(MatteFrom<'a>, Box<cutlass_effects::Matting>)>,
    /// Where a photo's worked picture is kept.
    worked: &'a WorkedPhotos,
}

/// `camera` is the camera clip seeing the canvas, `None` for the default;
/// it sees only a clip in 3D.
pub(crate) fn picture_transform(
    clip: &Clip,
    uniform: &UniformScale,
    canvas_w: u32,
    canvas_h: u32,
    camera: Option<CameraAt>,
) -> Option<PictureTransform> {
    clip_transform(clip, uniform, (canvas_w, canvas_h), camera, false)
}

/// [`picture_transform`], or with `model` the one of a 3D model's clip,
/// which is in 3D even at rest and whatever the clip says: a model has a
/// depth of its own for the camera to see.
fn clip_transform(
    clip: &Clip,
    uniform: &UniformScale,
    (canvas_w, canvas_h): (u32, u32),
    camera: Option<CameraAt>,
    model: bool,
) -> Option<PictureTransform> {
    let (mut scale_x, mut scale_y) = if uniform.on {
        (uniform.value, uniform.value)
    } else {
        (clip.scale.x, clip.scale.y)
    };
    if !scale_x.is_finite()
        || !scale_y.is_finite()
        || !clip.rotation.is_finite()
        || !clip.transform.x.is_finite()
        || !clip.transform.y.is_finite()
        || !clip.pivot.x.is_finite()
        || !clip.pivot.y.is_finite()
        || !clip.alpha.is_finite()
        || !clip.space.z.is_finite()
        || !clip.space.rotation_x.is_finite()
        || !clip.space.rotation_y.is_finite()
        || !clip.space.pivot_z.is_finite()
    {
        return None;
    }
    let mut flip_h = clip.flip.horizontal;
    let mut flip_v = clip.flip.vertical;
    if scale_x < 0.0 {
        flip_h = !flip_h;
        scale_x = -scale_x;
    }
    if scale_y < 0.0 {
        flip_v = !flip_v;
        scale_y = -scale_y;
    }
    let degrees = clip.rotation.rem_euclid(360.0);
    let (sin, cos) = sin_cos(degrees);
    let dx = clip.transform.x * f64::from(canvas_w) / 2.0;
    let dy = clip.transform.y * f64::from(canvas_h) / 2.0;
    let opacity = opacity_byte(clip.alpha)?;
    let space = (clip.space.on || model).then(|| {
        let (sin_x, cos_x) = sin_cos(clip.space.rotation_x.rem_euclid(360.0));
        let (sin_y, cos_y) = sin_cos(clip.space.rotation_y.rem_euclid(360.0));
        let half = f64::from(canvas_w) / 2.0;
        Depth {
            z: clip.space.z * half,
            sin_x,
            cos_x,
            sin_y,
            cos_y,
            swing: clip.space.swing().map(|part| part * half),
            // A model has a body and a back of its own.
            hide_back: clip.space.hide_back && !model,
            solid: if model {
                solid::Solid::default()
            } else {
                solid::Solid::of(&clip.space, canvas_w)
            },
            camera: Camera::of(camera, (canvas_w, canvas_h)),
            own_lens: clip.space.lens(),
        }
    });
    // At depth 0 with no tilt the default camera sees the clip as it is
    // flat, unless it is thick, bent or waved.
    let space = space.filter(|depth| {
        model
            || depth.solid.is_solid()
            || !(depth.camera.default || depth.own_lens.is_some())
            || depth.z != 0.0
            || depth.sin_x != 0.0
            || depth.sin_y != 0.0
            || depth.cos_x != 1.0
            || depth.cos_y != 1.0
    });
    let geometry_identity = space.is_none()
        && scale_x == 1.0
        && scale_y == 1.0
        && degrees == 0.0
        && !flip_h
        && !flip_v
        && dx == 0.0
        && dy == 0.0;
    Some(PictureTransform {
        scale_x,
        scale_y,
        sin,
        cos,
        flip_h,
        flip_v,
        dx,
        dy,
        pivot_x: clip.pivot.x,
        pivot_y: clip.pivot.y,
        opacity,
        geometry_identity,
        native: false,
        density: 1.0,
        space,
        pose: None,
    })
}

/// How a flat colour clip of `draft` is placed when `draft` is drawn in a
/// frameless compound: as it fills the canvas anywhere else, here the
/// compound's own canvas, placed by the compound's pose; `None` outside
/// one.
pub(crate) fn group_fill(
    draft: &Draft,
    time: Micros,
    canvas: (u32, u32),
) -> Option<PictureTransform> {
    let pose = draft.group_pose?;
    let at = cutlass_model::camera_at(draft, time);
    Some(PictureTransform::plain(u8::MAX).posed(pose, group_camera(pose, at, canvas)))
}

/// [`picture_transform`] for a clip of `draft` at `time`, seen by its
/// camera, and placed by the frameless compound `draft` is drawn in, if
/// it is (see [`cutlass_model::Draft::group_pose`]).
pub(crate) fn posed_transform(
    draft: &Draft,
    time: Micros,
    clip: &Clip,
    uniform: &UniformScale,
    canvas_w: u32,
    canvas_h: u32,
) -> Option<PictureTransform> {
    let at = cutlass_model::camera_at(draft, time);
    let transform = picture_transform(clip, uniform, canvas_w, canvas_h, at)?;
    Some(in_group(draft, at, (canvas_w, canvas_h), transform))
}

/// [`posed_transform`] for the clip of a 3D model, which always has a depth.
pub(crate) fn model_transform(
    draft: &Draft,
    time: Micros,
    clip: &Clip,
    uniform: &UniformScale,
    canvas: (u32, u32),
) -> Option<PictureTransform> {
    let at = cutlass_model::camera_at(draft, time);
    let transform = clip_transform(clip, uniform, canvas, at, true)?;
    Some(in_group(draft, at, canvas, transform))
}

/// `transform` as the frameless compound `draft` is drawn in places it, if
/// it is in one.
fn in_group(
    draft: &Draft,
    at: Option<CameraAt>,
    canvas: (u32, u32),
    transform: PictureTransform,
) -> PictureTransform {
    match draft.group_pose {
        Some(pose) => transform.posed(pose, group_camera(pose, at, canvas)),
        None => transform,
    }
}

/// The camera that sees a flat clip in a frameless compound placed by
/// `pose`: the one seeing the canvas, `at`, when the compound is in 3D;
/// else the default, which leaves a clip on the canvas plane as it is
/// flat, as the compound's own picture would be.
fn group_camera(pose: GroupPose, at: Option<CameraAt>, canvas: (u32, u32)) -> Camera {
    Camera::of(at.filter(|_| pose.in_space), canvas)
}

fn sin_cos(degrees: f64) -> (f64, f64) {
    if degrees == 0.0 {
        (0.0, 1.0)
    } else if degrees == 90.0 {
        (1.0, 0.0)
    } else if degrees == 180.0 {
        (0.0, -1.0)
    } else if degrees == 270.0 {
        (-1.0, 0.0)
    } else {
        let radians = degrees.to_radians();
        (radians.sin(), radians.cos())
    }
}

pub(crate) fn opacity_byte(alpha: f64) -> Option<u8> {
    if !alpha.is_finite() {
        return None;
    }
    if alpha <= 0.0 {
        return Some(0);
    }
    if alpha >= 1.0 {
        return Some(255);
    }
    let scaled = (alpha * 255.0).round();
    let mut byte = 0_u8;
    let mut cursor = 0.0_f64;
    while cursor + 0.5 < scaled && byte < 255 {
        byte = byte.saturating_add(1);
        cursor += 1.0;
    }
    Some(byte)
}

/// The drawing places at `time` on a canvas this size, for every kind of
/// clip alike: clips in 3D are drawn back to front, each a card through
/// its middle (where it is before it turns; a moved pivot turns it about
/// another point) at its tip and turn, so a card lying just in front of a
/// larger one is drawn over it; flat clips stay where their rows put them.
/// A 3D model is a body around its card's middle, whatever way it is turned.
/// See [`cutlass_model::PaintLayers::in_depth`].
pub(crate) fn painted(
    draft: &Draft,
    time: Micros,
    canvas: (u32, u32),
) -> cutlass_model::PaintLayers {
    let camera_at = cutlass_model::camera_at(draft, time);
    let camera = Camera::of(camera_at, canvas);
    let (cw, ch) = (f64::from(canvas.0), f64::from(canvas.1));
    cutlass_model::PaintLayers::in_depth(draft, time, |segment| {
        let model = crate::model3d::shows_model(draft, segment);
        if !segment.clip.space.on && !model {
            return None;
        }
        let (clip, _) = cutlass_model::animated_at(draft, segment, time)?;
        // Where its middle is once a turn about a point off the card has
        // swung it round.
        let swing = clip.space.swing();
        let middle = [
            (clip.transform.x + swing[0]) * cw / 2.0,
            clip.transform.y * ch / 2.0 + swing[1] * cw / 2.0,
            (clip.space.z + swing[2]) * cw / 2.0,
        ];
        // In a frameless compound, where the compound puts it.
        let middle = draft.group_pose.map_or(middle, |pose| pose.apply(middle));
        let middle = camera.sees(middle);
        if model {
            return Some(cutlass_model::DepthCard::body(middle));
        }
        // Square to its card, as the camera sees it.
        let angle = |degrees: f64| sin_cos(degrees.rem_euclid(360.0));
        let (a, b) = card_axes(
            angle(clip.rotation),
            angle(clip.space.rotation_x),
            angle(clip.space.rotation_y),
        );
        let (a, b) = draft
            .group_pose
            .map_or((a, b), |pose| (pose.turn(a), pose.turn(b)));
        let (a, b) = (camera.turned(a), camera.turned(b));
        let normal = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        // The camera looks down -z.
        Some(cutlass_model::DepthCard {
            far: -middle[2],
            middle,
            normal,
        })
    })
}

/// The widest a camera's lens opens at a blur of 1, as a share of the
/// canvas width: a row 0.4 half widths behind the focus is drawn with a
/// blur about 2.5% of the canvas across.
const DEFOCUS_APERTURE: f64 = 0.2;

/// The most a clip is softened, a blur this share of the canvas width
/// across, however far it is from the focus.
const DEFOCUS_WIDEST: f64 = 0.08;

/// What the camera seeing the canvas at one time keeps sharp, and how
/// soft it draws the rest: a thin lens, focused on a depth in the scene.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Defocus {
    /// One over the distance, along the camera's line of sight, to where
    /// that line meets the depth kept sharp; 0 when it never does ahead,
    /// focusing past everything.
    near: f64,
    /// The lens opening times its focal length, in square canvas pixels.
    spread: f64,
    widest: f64,
    canvas: (u32, u32),
    /// The iris's blades: 0 for round.
    blades: u8,
}

impl Defocus {
    /// The focus of the camera seeing the canvas at `time`, on a canvas
    /// this size; `None` when it draws everything sharp.
    pub(crate) fn at(draft: &Draft, time: Micros, canvas: (u32, u32)) -> Option<Self> {
        let focus = cutlass_model::focus_at(draft, time)?;
        if focus.blur <= 0.0 {
            return None;
        }
        let camera = Camera::of(cutlass_model::camera_at(draft, time), canvas);
        let cw = f64::from(canvas.0);
        // The line of sight in space: the camera's own -z turned back.
        let ahead = -camera.view[2][2];
        let along = (focus.depth * cw / 2.0 - camera.at[2]) / ahead;
        let near = if along.is_finite() && along > 0.0 {
            1.0 / along
        } else {
            0.0
        };
        Some(Self {
            near,
            spread: focus.blur * DEFOCUS_APERTURE * cw * camera.focal,
            widest: DEFOCUS_WIDEST * cw,
            canvas,
            blades: cutlass_model::blades_at(draft, time),
        })
    }

    /// How wide a disc softens `segment` at `time`, pixel by pixel: `None` for a clip drawn sharp all over, flat, or with its
    /// middle at or behind the camera. A point a distance d from a thin
    /// lens focused at s is drawn as a disc A·F·|1/s − 1/d| across, and
    /// across a flat card seen in perspective 1/d changes evenly from
    /// pixel to pixel, so a tilted card is softer where it is farther from
    /// the focus: the round opening of the lens, a point drawn as an even
    /// disc, not a Gaussian smudge.
    /// `drawn` is the clip's own [`depth_row`] as it is drawn, when it
    /// knows it.
    pub(crate) fn field(
        &self,
        draft: &Draft,
        segment: &Segment,
        time: Micros,
        drawn: Option<[f64; 3]>,
    ) -> Option<crate::gpu::DefocusField> {
        // A flat clip in a frameless compound in 3D is a card the camera
        // sees; the compound itself is not, its clips are softened in
        // their own right.
        let carded = draft.group_pose.is_some_and(|pose| pose.in_space);
        let spaced = segment.clip.space.on || crate::model3d::shows_model(draft, segment);
        if (!spaced && !carded) || segment.frameless {
            return None;
        }
        // One with a camera of its own is seen sharp by it.
        if !carded && segment.clip.space.lens().is_some() {
            return None;
        }
        let [g, h, i] = drawn.or_else(|| inverse_depth(draft, segment, time, self.canvas))?;
        let (cw, ch) = (f64::from(self.canvas.0), f64::from(self.canvas.1));
        // Nothing for a card whose plane, where it crosses the middle of
        // the picture, is not ahead of the camera.
        let ahead = g * cw / 2.0 + h * ch / 2.0 + i;
        if ahead.is_nan() || ahead <= 0.0 {
            return None;
        }
        let half = self.spread / 2.0;
        let field = crate::gpu::DefocusField {
            base: (half * (self.near - i)) as f32,
            across: (-half * g) as f32,
            down: (-half * h) as f32,
            most: (self.widest / 2.0) as f32,
            blades: self.blades,
        };
        let [base, across, down] = [field.base, field.across, field.down];
        let parts_read = [base, across, down].iter().all(|part| part.is_finite());
        // Its largest on the canvas is at a corner.
        let largest = [(0.0, 0.0), (cw, 0.0), (0.0, ch), (cw, ch)]
            .into_iter()
            .map(|(x, y)| field.radius(x as f32, y as f32))
            .fold(0.0_f32, f32::max);
        (parts_read && largest * 16.0 >= 0.5).then_some(field)
    }
}

/// [`inverse_depth`] for a card placed by `transform` from a picture this
/// size, as it is drawn: `None` when it is drawn flat.
pub(crate) fn depth_row(
    transform: PictureTransform,
    picture: (u32, u32),
    canvas: (u32, u32),
) -> Option<[f64; 3]> {
    transform.space?;
    let [_, _, _, _, _, _, g, h, i] = gpu_place(transform, picture, canvas)?.0;
    Some([g, h, i])
}

/// A picture `picture` pixels wide and tall placed by `transform`: the
/// card a clip is drawn as.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CardPlace {
    pub(crate) transform: PictureTransform,
    pub(crate) picture: (u32, u32),
}

impl CardPlace {
    /// Canvas pixel centre to the card's own pixels from its middle, y
    /// down, a pixel being one of the canvas's when the clip is at scale
    /// 1; and half the card's width and height in them.
    pub(crate) fn frame(self, canvas: (u32, u32)) -> Option<(Projective, [f64; 2])> {
        let [a, b, c, d, e, f, g, h, i] = gpu_place(self.transform, self.picture, canvas)?.0;
        let (fw, fh) = self.transform.drawn_size(self.picture, canvas)?;
        let half = [f64::from(fw) / 2.0, f64::from(fh) / 2.0];
        let kx = f64::from(fw) / f64::from(self.picture.0);
        let ky = f64::from(fh) / f64::from(self.picture.1);
        let frame = Projective([
            a * kx - g * half[0],
            b * kx - h * half[0],
            c * kx - i * half[0],
            d * ky - g * half[1],
            e * ky - h * half[1],
            f * ky - i * half[1],
            g,
            h,
            i,
        ]);
        frame
            .0
            .iter()
            .all(|value| value.is_finite())
            .then_some((frame, half))
    }

    /// The clip's opacity, 0 to 1, as its picture is faded.
    pub(crate) fn opacity(self) -> f64 {
        f64::from(self.transform.opacity) / 255.0
    }
}

/// One over the distance from the camera, along its line of sight, of the
/// point of clip `segment` drawn at each canvas pixel centre `(x, y)` at
/// `time`: `[g, h, i]` with that `g x + h y + i`. A flat card seen in
/// perspective has one, the bottom row of its canvas-to-picture map. This
/// one guesses the picture's size from the clip's material, which only
/// matters for a moved pivot; a drawn clip knows its own (see
/// [`depth_row`]).
pub(crate) fn inverse_depth(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    canvas: (u32, u32),
) -> Option<[f64; 3]> {
    let (clip, uniform) = cutlass_model::animated_at(draft, segment, time)?;
    let at = cutlass_model::camera_at(draft, time);
    let transform = posed_transform(draft, time, &clip, &uniform, canvas.0, canvas.1)?;
    if transform.space.is_none() {
        // Drawn flat: on the canvas plane, as far as the camera stands.
        let away = Camera::of(at, canvas).at[2] - clip.space.z * f64::from(canvas.0) / 2.0;
        return (away > 0.0).then_some([0.0, 0.0, 1.0 / away]);
    }
    // The picture's size only moves its pivot, so the plane, a little.
    let picture = match draft.materials.get(segment.material_id.as_str()) {
        Some(MaterialRef::Video(video)) => u32::try_from(video.width)
            .ok()
            .zip(u32::try_from(video.height).ok())
            .filter(|&(width, height)| width > 0 && height > 0),
        _ => None,
    }
    .unwrap_or(canvas);
    let [_, _, _, _, _, _, g, h, i] = gpu_place(transform, picture, canvas)?.0;
    Some([g, h, i])
}

/// Visible video segments whose target covers `time`.
///
/// A segment already in `clips` is sampled from that file. A failed open is
/// left out of `clips`.
pub(crate) fn video_layers<'a>(
    draft: &Draft,
    media: &ReaderFactory,
    width: u32,
    height: u32,
    time: Micros,
    clips: &'a mut OpenClips,
) -> Vec<VideoLayer<'a>> {
    let painted = painted(draft, time, (width, height));
    let mut chosen = Vec::new();
    for (track_index, track) in draft.tracks.iter().enumerate() {
        if track.attribute.contains(TrackAttribute::HIDE) {
            continue;
        }
        for (segment_index, segment) in track.segments.iter().enumerate() {
            if !segment.visible || segment.source_range.is_none() {
                continue;
            }
            if !covers(segment.target.start.0, segment.target.duration.0, time.0) {
                continue;
            }
            let Some(MaterialRef::Video(video)) = draft.materials.get(segment.material_id.as_str())
            else {
                continue;
            };
            // A Lottie sticker is drawn from its geometry, and a 3D model
            // from its mesh; neither is decoded.
            if cutlass_lottie::is_lottie_path(&video.path) || video.is_model() {
                continue;
            }
            let crop = crate::reframe::crop_at(clips, draft, segment, time, (width, height))
                .unwrap_or(video.crop);
            let crop_scale = video.crop_scale;
            let Some((clip, uniform)) = cutlass_model::animated_at(draft, segment, time) else {
                continue;
            };
            let Some(transform) = posed_transform(draft, time, &clip, &uniform, width, height)
            else {
                continue;
            };
            if transform.omitted() {
                continue;
            }
            if !clips.ensure_clip(media, draft, &segment.id) {
                continue;
            }
            clips.note_drawn(&segment.id, time);
            let backdrop = backdrop_for(draft, segment, media, clips, width, height, time);
            let steady = crate::steady::steady_at(clips, draft, segment, time);
            let retouch = crate::retouch::retouch_at(clips, draft, segment, time);
            let light = clips.light(media, draft, segment, time);
            let matting = clips.matting(media, draft, segment);
            let subject = clips.subject(media, draft, segment);
            chosen.push((
                painted.at(track_index, segment_index),
                track_index,
                segment_index,
                segment.id.clone(),
                transform,
                (crop, crop_scale, steady, retouch, light, matting, subject),
                backdrop,
            ));
        }
    }
    let mut layers = Vec::with_capacity(chosen.len());
    for (
        paint_layer,
        track_index,
        segment_index,
        id,
        transform,
        (crop, crop_scale, steady, retouch, light, matting, subject),
        backdrop,
    ) in chosen
    {
        let Some(source) = clips.sources.get(&id) else {
            continue;
        };
        let relight = clips.depth(&id).zip(light);
        let matte = clips.matte(&id).map(MatteFrom::Made).zip(matting);
        let subject = clips.subject_matte(&id).zip(subject.map(Box::new));
        layers.push(VideoLayer {
            paint_layer,
            track_index,
            segment_index,
            placed: Placed {
                source,
                width,
                height,
                transform,
                crop,
                crop_scale,
                backdrop,
                steady,
                relight,
                retouch,
                matte,
                subject,
                worked: &clips.worked,
            },
        });
    }
    layers
}

/// The placed picture of one video segment at `time`.
///
/// `time` must fall inside the target. A failed open is not kept. The draft
/// is not changed.
pub(crate) fn video_picture(
    draft: &Draft,
    segment: &Segment,
    media: &ReaderFactory,
    width: u32,
    height: u32,
    time: Micros,
    clips: &mut OpenClips,
) -> Option<CpuBytes> {
    let placed = placed_alone(draft, segment, media, (width, height), time, clips)?;
    match placed.sample(time) {
        Sample::Ready(Picture::Cpu(bytes)) => Some(bytes),
        Sample::Ready(Picture::Platform(_)) | Sample::Miss => None,
    }
}

/// What [`video_picture`] draws, as layers for the GPU: the decoded picture
/// and where it goes, with no pixel read here. A clip the GPU path does not
/// cover is its CPU picture.
pub(crate) fn video_side(
    draft: &Draft,
    segment: &Segment,
    media: &ReaderFactory,
    canvas: (u32, u32),
    time: Micros,
    clips: &mut OpenClips,
) -> Option<Vec<GpuLayer>> {
    let placed = placed_alone(draft, segment, media, canvas, time, clips)?;
    placed.gpu(time).or_else(|| placed.on_cpu(time))
}

/// Where [`video_side`] puts the clip: its card.
pub(crate) fn video_card(
    draft: &Draft,
    segment: &Segment,
    media: &ReaderFactory,
    canvas: (u32, u32),
    time: Micros,
    clips: &mut OpenClips,
) -> Option<CardPlace> {
    placed_alone(draft, segment, media, canvas, time, clips)?.card()
}

/// One video segment placed on the canvas at `time`, whether or not it
/// covers the time being drawn. A failed open is not kept.
fn placed_alone<'a>(
    draft: &Draft,
    segment: &Segment,
    media: &ReaderFactory,
    (width, height): (u32, u32),
    time: Micros,
    clips: &'a mut OpenClips,
) -> Option<Placed<'a>> {
    if !segment.visible || segment.source_range.is_none() {
        return None;
    }
    let Some(MaterialRef::Video(video)) = draft.materials.get(segment.material_id.as_str()) else {
        return None;
    };
    // A 3D model is drawn from its mesh: there is no clip to open for it,
    // and nothing failed.
    if video.is_model() {
        return None;
    }
    let crop =
        crate::reframe::crop_at(clips, draft, segment, time, (width, height)).unwrap_or(video.crop);
    let crop_scale = video.crop_scale;
    let (clip, uniform) = cutlass_model::animated_at(draft, segment, time)?;
    let transform = posed_transform(draft, time, &clip, &uniform, width, height)?;
    if transform.omitted() {
        return None;
    }
    if !clips.ensure_clip(media, draft, &segment.id) {
        return None;
    }
    clips.note_drawn(&segment.id, time);
    let backdrop = backdrop_for(draft, segment, media, clips, width, height, time);
    let steady = crate::steady::steady_at(clips, draft, segment, time);
    let retouch = crate::retouch::retouch_at(clips, draft, segment, time);
    let light = clips.light(media, draft, segment, time);
    let matting = clips.matting(media, draft, segment);
    let source = clips.sources.get(&segment.id)?;
    let relight = clips.depth(&segment.id).zip(light);
    let matte = clips.matte(&segment.id).map(MatteFrom::Made).zip(matting);
    // A picture drawn alone has no body effects run over it.
    let subject = None;
    Some(Placed {
        source,
        width,
        height,
        transform,
        crop,
        crop_scale,
        backdrop,
        steady,
        relight,
        retouch,
        matte,
        subject,
        worked: &clips.worked,
    })
}

pub(crate) fn backdrop_for(
    draft: &Draft,
    segment: &Segment,
    media: &ReaderFactory,
    clips: &mut OpenClips,
    width: u32,
    height: u32,
    time: Micros,
) -> Backdrop {
    let Some(stored) = segment_canvas(draft, segment) else {
        return Backdrop::None;
    };
    // A keyed color fills the letterbox as keyed at `time`.
    let keyed = cutlass_model::hex_color_at(
        segment,
        &draft.keyframe_graph_list,
        &cutlass_model::CANVAS_COLOR_KEYS,
        time,
    )
    .map(|color| MaterialCanvas {
        color,
        ..stored.clone()
    });
    let canvas = keyed.as_ref().unwrap_or(stored);
    if canvas.kind == "canvas_image" {
        let image = canvas_image(canvas, media, clips, width, height);
        return image_backdrop(canvas, image);
    }
    if canvas.kind == "canvas_pattern" {
        let image = canvas_pattern(canvas, clips, width, height);
        return image_backdrop(canvas, image);
    }
    segment_backdrop(canvas, width, height)
}

fn segment_canvas<'a>(draft: &'a Draft, segment: &Segment) -> Option<&'a MaterialCanvas> {
    segment
        .extra_material_refs
        .iter()
        .find_map(|id| match draft.materials.get(id.as_str()) {
            Some(MaterialRef::Canvas(canvas)) => Some(canvas),
            _ => None,
        })
}

fn canvas_image(
    canvas: &MaterialCanvas,
    media: &ReaderFactory,
    clips: &mut OpenClips,
    width: u32,
    height: u32,
) -> Option<CpuBytes> {
    let path = if canvas.image.is_empty() {
        canvas.album_image.as_str()
    } else {
        canvas.image.as_str()
    };
    if path.is_empty() {
        return None;
    }
    let decoded = if let Some(cached) = clips.images.get(path) {
        cached.clone()
    } else {
        // A template carries its background beside its media, named from
        // the project's folder as they are.
        let file = stored_file(clips.root.as_deref(), path)?;
        let decoded = decode_canvas_image(media, &file)?;
        clips.images.insert(path.to_owned(), decoded.clone());
        decoded
    };
    cover(&decoded, width, height)
}

/// The most drawn backgrounds kept at once. Each is a whole canvas of
/// pixels, so trying many in a row must not keep them all.
const KEPT_PATTERNS: usize = 8;

/// A `canvas_pattern`'s background drawn at the canvas size, drawn once and
/// kept: it is a still picture, so playing and dragging reuse it.
fn canvas_pattern(
    canvas: &MaterialCanvas,
    clips: &mut OpenClips,
    width: u32,
    height: u32,
) -> Option<CpuBytes> {
    let pattern = canvas.pattern.as_ref()?;
    // The recipe's debug text names every number in it, so equal recipes
    // share one picture.
    let key = format!("pattern:{width}x{height}:{pattern:?}");
    if let Some(cached) = clips.images.get(&key) {
        return Some(cached.clone());
    }
    let drawn = CpuBytes::new(
        width,
        height,
        cutlass_backgrounds::draw(pattern, width, height),
    )
    .ok()?;
    let kept = clips
        .images
        .keys()
        .filter(|key| key.starts_with("pattern:"))
        .count();
    if kept >= KEPT_PATTERNS {
        clips.images.retain(|key, _| !key.starts_with("pattern:"));
    }
    clips.images.insert(key, drawn.clone());
    Some(drawn)
}

fn decode_canvas_image(media: &ReaderFactory, path: &Path) -> Option<CpuBytes> {
    let mut opened = media.open(path).ok()?;
    let display = opened.info().display;
    let held = opened.decode_at(Micros(0), &TimeRange::new(0, 1)).ok()?;
    let Picture::Cpu(bytes) = decoded_picture(&held.frame).ok()? else {
        return None;
    };
    orient(bytes, display)
}

/// The clip at `time`, eased by the draft's `graphs`; see
/// [`cutlass_model::clip_at`].
#[cfg(test)]
pub(crate) fn segment_clip(
    graphs: &[cutlass_model::KeyframeGraph],
    segment: &Segment,
    time: Micros,
) -> Option<(Clip, UniformScale)> {
    cutlass_model::clip_at(segment, graphs, time)
}

fn covers(start: i64, duration: i64, time: i64) -> bool {
    let Some(end) = start.checked_add(duration) else {
        return false;
    };
    time >= start && time < end
}

impl PictureSource for Placed<'_> {
    fn sample(&self, time: Micros) -> Sample {
        let Sample::Ready(picture) = self.source.sample(time) else {
            return Sample::Miss;
        };
        match picture {
            Picture::Cpu(bytes) => {
                let still = matches!(self.source.decoded_at(time), Ok(DecodedFrame::Still(_)));
                let (bytes, display) = if still {
                    self.worked_photo(bytes, time)
                } else {
                    self.worked(bytes, time)
                };
                finish_picture(
                    (self.width, self.height),
                    bytes,
                    self.transform,
                    display,
                    (self.crop, self.crop_scale),
                    self.steady.as_ref(),
                    &self.backdrop,
                )
            }
            Picture::Platform(_) => Sample::Miss,
        }
    }
}

impl Placed<'_> {
    /// The decoded `picture` with the clip's own work at `time` done:
    /// touched up, lit, then cut out. The turn is what is left to turn it
    /// by, none once any of that is done.
    fn worked(&self, picture: CpuBytes, time: Micros) -> (CpuBytes, DisplayQuarter) {
        let (picture, display) = self.retouched(picture);
        let (picture, display) = self.relit(picture, display, time);
        self.cut_out(picture, display, time)
    }

    /// As [`Self::worked`], for a photo's one `picture`: done once and
    /// kept for as long as the photo, its work, its depth and its matte
    /// stay what they are.
    fn worked_photo(&self, picture: CpuBytes, time: Micros) -> (CpuBytes, DisplayQuarter) {
        let decoded = |video: &VideoSource| {
            let frame = video.decoded_at(time).ok()?;
            Some(frame.on_cpu().ok()?.into_owned())
        };
        let work = Work {
            photo: picture.clone(),
            retouch: self.retouch.clone(),
            light: self
                .relight
                .as_ref()
                .and_then(|(depth, lit)| Some((decoded(depth)?, lit.clone()))),
            cut: self.matte.as_ref().and_then(|(matte, matting)| {
                let frame = match matte {
                    MatteFrom::Made(video) => decoded(video)?,
                    MatteFrom::Live(live) => DecodedFrame::Still(live.matte(self.source, time)?),
                };
                Some((frame, matting.clone()))
            }),
        };
        let plain = (picture.clone(), self.source.display());
        if work.is_none() {
            return plain;
        }
        let made = self.worked.picture(work, || {
            let (made, display) = self.worked(picture, time);
            orient(made, display)
        });
        made.map_or(plain, |made| (made, DisplayQuarter::Zero))
    }

    /// The decoded `picture` and its display turn, or, when the clip is
    /// retouched, the picture turned upright with its faces touched up,
    /// with no turn left.
    fn retouched(&self, picture: CpuBytes) -> (CpuBytes, DisplayQuarter) {
        let display = self.source.display();
        let Some(retouch) = &self.retouch else {
            return (picture, display);
        };
        let Some(upright) = orient(picture.clone(), display) else {
            return (picture, display);
        };
        let (width, height) = (upright.width(), upright.height());
        let mut rgba = upright.rgba().to_vec();
        retouch.apply(&mut rgba, width, height);
        match CpuBytes::new(width, height, rgba) {
            Ok(touched) => (touched, DisplayQuarter::Zero),
            Err(_) => (upright, DisplayQuarter::Zero),
        }
    }

    /// `picture`, turned by `display`, or, when the clip is relit and its
    /// depth at `time` is decoded, the picture turned upright and lit from
    /// that depth, with no turn left.
    fn relit(
        &self,
        picture: CpuBytes,
        display: DisplayQuarter,
        time: Micros,
    ) -> (CpuBytes, DisplayQuarter) {
        let Some((depth, lit)) = &self.relight else {
            return (picture, display);
        };
        let Sample::Ready(Picture::Cpu(near)) = depth.sample(time) else {
            return (picture, display);
        };
        let (Some(upright), Some(near)) = (
            orient(picture.clone(), display),
            orient(near, depth.display()),
        ) else {
            return (picture, display);
        };
        (
            crate::relight::relit(upright, &near, lit),
            DisplayQuarter::Zero,
        )
    }

    /// `picture`, turned by `display`, cut down to the clip's matte at
    /// `time` and turned upright, when the clip has one and it is decoded.
    fn cut_out(
        &self,
        picture: CpuBytes,
        display: DisplayQuarter,
        time: Micros,
    ) -> (CpuBytes, DisplayQuarter) {
        let Some(matte) = self.decoded_matte(time) else {
            return (picture, display);
        };
        let Some((_, matting)) = &self.matte else {
            return (picture, display);
        };
        let Some(upright) = orient(picture.clone(), display) else {
            return (picture, display);
        };
        (
            crate::matte::cut_out(upright, &matte, matting),
            DisplayQuarter::Zero,
        )
    }

    /// The clip's matte at `time`, upright, when it has one and it is
    /// decoded.
    fn decoded_matte(&self, time: Micros) -> Option<CpuBytes> {
        let (matte, _) = self.matte.as_ref()?;
        let grey = match matte {
            MatteFrom::Made(video) => {
                let Sample::Ready(Picture::Cpu(grey)) = video.sample(time) else {
                    return None;
                };
                orient(grey, video.display())?
            }
            MatteFrom::Live(live) => orient(live.matte(self.source, time)?, self.source.display())?,
        };
        (grey.width() > 0 && grey.height() > 0).then_some(grey)
    }

    /// The clip's subject as GPU layers: the clip cut down to the matte
    /// that finds it, with no backdrop, light or outline, so its alpha is
    /// the subject's shape where the clip is placed; drawn on the CPU when
    /// the GPU path cannot draw the clip. `None` until that matte is made
    /// and decoded: its body effects then leave it as it is.
    pub(crate) fn subject_gpu(&self, time: Micros) -> Option<Vec<GpuLayer>> {
        let (video, matting) = self.subject.as_ref()?;
        let cut = Placed {
            source: self.source,
            width: self.width,
            height: self.height,
            transform: self.transform,
            crop: self.crop,
            crop_scale: self.crop_scale,
            backdrop: Backdrop::None,
            steady: self.steady,
            relight: None,
            retouch: None,
            matte: Some((*video, matting.as_ref().clone())),
            subject: None,
            worked: self.worked,
        };
        cut.decoded_matte(time)?;
        cut.gpu(time).or_else(|| cut.on_cpu(time))
    }

    /// This clip drawn on the CPU as one canvas picture, for a clip the
    /// GPU path does not draw; see [`Self::gpu`].
    fn on_cpu(&self, time: Micros) -> Option<Vec<GpuLayer>> {
        match self.sample(time) {
            Sample::Ready(Picture::Cpu(picture)) => Some(vec![GpuLayer::canvas(picture)]),
            Sample::Ready(Picture::Platform(_)) | Sample::Miss => None,
        }
    }

    /// The clip whole and faint, laid over its subject to mark its frame:
    /// see [`cutlass_effects::SUBJECT_FRAME`].
    pub(crate) fn frame_gpu(&self, time: Micros) -> Option<Vec<GpuLayer>> {
        let whole = Placed {
            source: self.source,
            width: self.width,
            height: self.height,
            transform: self.transform,
            crop: self.crop,
            crop_scale: self.crop_scale,
            backdrop: Backdrop::None,
            steady: self.steady,
            relight: None,
            retouch: None,
            matte: None,
            subject: None,
            worked: self.worked,
        };
        let layers = whole
            .gpu(time)
            .or_else(|| whole.on_cpu(time))?
            .into_iter()
            .map(|mut layer| {
                layer.placement.opacity *= f64::from(cutlass_effects::SUBJECT_FRAME);
                layer
            })
            .collect();
        Some(layers)
    }

    /// This clip as GPU layers: a color backdrop, if any, then the decoded
    /// picture with the maps that place it, over a blurred copy of it when
    /// the backdrop is a blur.
    ///
    /// `None` when the GPU path does not reproduce the CPU path: a picture
    /// that is not 8-bit 4:2:0, one whose matrix is not BT.709, BT.601 or
    /// BT.2020, one whose tags the color crate does not map, a crop
    /// quad that is not a parallelogram, an image backdrop, or the blur of
    /// a photo or of a relit or cut-out clip. The caller then uses the CPU
    /// picture. A photo is drawn with its own work already done. A relit
    /// clip whose depth is decoded, or a cut-out clip whose matte is,
    /// is drawn upright on its own canvas, lit and cut there.
    /// See [`depth_row`]: the picture as decoded, turned and cropped.
    pub(crate) fn depth_row(&self) -> Option<[f64; 3]> {
        depth_row(self.transform, self.shown()?, (self.width, self.height))
    }

    /// Where the clip is drawn, and the size of what is drawn there.
    pub(crate) fn card(&self) -> Option<CardPlace> {
        Some(CardPlace {
            transform: self.transform,
            picture: self.shown()?,
        })
    }

    /// The picture's size as decoded, turned and cropped.
    fn shown(&self) -> Option<(u32, u32)> {
        let info = self.source.info();
        let (width, height) = (info.width?, info.height?);
        let oriented = match self.source.display() {
            DisplayQuarter::Zero | DisplayQuarter::Half => (width, height),
            DisplayQuarter::Clockwise90 | DisplayQuarter::Clockwise270 => (height, width),
        };
        gpu_crop(self.crop, self.crop_scale, oriented).map(|(_, picture)| picture)
    }

    pub(crate) fn gpu(&self, time: Micros) -> Option<Vec<GpuLayer>> {
        let (backdrop, blur) = match &self.backdrop {
            Backdrop::None => (None, None),
            Backdrop::Color(pixel) => (
                Some(GpuLayer::fill(CpuBytes::new(1, 1, pixel.to_vec()).ok()?)),
                None,
            ),
            Backdrop::Blur(radius) => (None, Some(*radius)),
            // A picture the size of the canvas, drawn pixel for pixel
            // under the clip, so a video over it stays on the GPU.
            Backdrop::Image(image) => (Some(GpuLayer::canvas_picture(image.clone())), None),
        };
        // `done` is whether the clip's own work is already in the picture.
        let (source, (width, height), display, done) = match self.source.decoded_at(time).ok()? {
            // A still is the RGBA its CPU path draws, converted once and
            // kept by its source, or with its touch-up, light and cut done
            // once and kept: placed on the GPU, a drag no longer reads it
            // again for every canvas pixel each frame, up to 64 reads a
            // pixel for a picture larger than the canvas. Its blurred
            // backdrop stays the CPU's: an RGBA layer has none.
            DecodedFrame::Still(picture) => {
                if blur.is_some() {
                    return None;
                }
                let (picture, display) = self.worked_photo(picture, time);
                let size = (picture.width(), picture.height());
                (GpuSource::Rgba(picture), size, display, true)
            }
            frame => {
                let gpu = gpu_samples(frame)?;
                let tone = yuv_tone(gpu.primaries, gpu.transfer, gpu.matrix, gpu.full_range)?;
                let (width, height, samples) = (gpu.width, gpu.height, gpu.samples);
                if width % 2 != 0 || height % 2 != 0 {
                    return None;
                }
                let source = GpuSource::Yuv {
                    width,
                    height,
                    samples,
                    tone,
                };
                (source, (width, height), self.source.display(), false)
            }
        };
        let oriented = match display {
            DisplayQuarter::Zero | DisplayQuarter::Half => (width, height),
            DisplayQuarter::Clockwise90 | DisplayQuarter::Clockwise270 => (height, width),
        };
        let (to_oriented, picture) = gpu_crop(self.crop, self.crop_scale, oriented)?;
        let to_oriented = match &self.steady {
            Some(correction) => crate::steady::then(
                to_oriented,
                crate::steady::steady_map(correction, oriented)?,
            ),
            None => to_oriented,
        };
        let placing = solid::Placing::of(self.transform, picture, (self.width, self.height))?;
        let placement = Placement {
            to_picture: placing.to_picture(),
            picture,
            to_oriented,
            oriented,
            to_texture: gpu_turn(display, width, height),
            opacity: f64::from(self.transform.opacity) / 255.0,
        };
        let mut layers: Vec<GpuLayer> = backdrop.into_iter().collect();
        let retouch = self.retouch.as_ref().filter(|_| !done);
        let lit = if done { None } else { self.lit_depth(time) };
        let matte = if done { None } else { self.decoded_matte(time) };
        if lit.is_some() || matte.is_some() || retouch.is_some() {
            // A blurred backdrop is a copy of the touched-up, lit or cut
            // picture: the CPU's.
            if blur.is_some() {
                return None;
            }
            let mut passes = Vec::new();
            if let Some(retouch) = retouch {
                passes.push(GpuLayer {
                    source: GpuSource::Retouch(Box::new(retouch.clone())),
                    placement: Placement::canvas(oriented.0, oriented.1),
                    backdrop: None,
                });
            }
            if let Some((depth, lighting)) = lit {
                passes.push(GpuLayer {
                    source: GpuSource::Relight { depth, lighting },
                    placement: Placement::canvas(oriented.0, oriented.1),
                    backdrop: None,
                });
            }
            let mut under = None;
            if let (Some(matte), Some((_, matting))) = (matte, &self.matte) {
                let (cut, stroke) = crate::matte::matte_passes(&matte, matting, oriented)?;
                passes.push(cut);
                under = stroke;
            }
            layers.extend(placing.layers(upright_layer(source, passes, under, placement)));
            return Some(layers);
        }
        let backdrop = match blur {
            Some(radius) => Some(GpuBackdrop {
                cover: Placement {
                    to_picture: gpu_cover(picture, (self.width, self.height))?.into(),
                    opacity: 1.0,
                    ..placement
                },
                radius,
            }),
            None => None,
        };
        layers.extend(placing.layers(GpuLayer {
            source,
            placement,
            backdrop,
        }));
        Some(layers)
    }

    /// The clip's depth at `time`, upright, and the light over it, when it
    /// is relit and that depth is decoded: what [`Self::relit`] lights
    /// from. `None` draws the clip unlit, as the CPU path does then.
    fn lit_depth(&self, time: Micros) -> Option<(CpuBytes, cutlass_effects::Lighting)> {
        let (depth, lit) = self.relight.as_ref()?;
        let Sample::Ready(Picture::Cpu(near)) = depth.sample(time) else {
            return None;
        };
        let near = orient(near, depth.display())?;
        if near.width() == 0 || near.height() == 0 {
            return None;
        }
        Some((near, lit.clone()))
    }
}

/// A relit or cut-out clip as one layer: its decoded picture drawn upright
/// on a canvas of its own oriented size with `passes` over it (lit from
/// its depth, cut to its matte), `under` beneath that (the matte's
/// outline), then that canvas placed as `placement` places the picture,
/// with no turn left.
fn upright_layer(
    source: GpuSource,
    passes: Vec<GpuLayer>,
    under: Option<GpuLayer>,
    placement: Placement,
) -> GpuLayer {
    let oriented = placement.oriented;
    let upright = Placement {
        to_picture: Projective::IDENTITY,
        picture: oriented,
        to_oriented: Affine::IDENTITY,
        oriented,
        to_texture: placement.to_texture,
        opacity: 1.0,
    };
    let picture = GpuLayer {
        source,
        placement: upright,
        backdrop: None,
    };
    let mut child = crate::gpu::FrameLayers {
        width: oriented.0,
        height: oriented.1,
        layers: std::iter::once(picture).chain(passes).collect(),
    };
    // The outline is drawn first on a canvas of its own, the cut picture
    // over it, so the cut does not take the outline with it.
    if let Some(under) = under {
        child = crate::gpu::FrameLayers {
            width: oriented.0,
            height: oriented.1,
            layers: vec![
                under,
                GpuLayer {
                    source: GpuSource::Nested(Box::new(child)),
                    placement: Placement::canvas(oriented.0, oriented.1),
                    backdrop: None,
                },
            ],
        };
    }
    GpuLayer {
        source: GpuSource::Nested(Box::new(child)),
        placement: Placement {
            to_texture: Affine::IDENTITY,
            ..placement
        },
        backdrop: None,
    }
}

/// The 4:2:0 samples the GPU converts, with their size and tags.
struct GpuSamples {
    width: u32,
    height: u32,
    primaries: ColorPrimaries,
    transfer: Transfer,
    matrix: Matrix,
    full_range: bool,
    samples: YuvSamples,
}

/// The planes of a Y′CbCr picture the shader reads as they were decoded,
/// or `None` for a layout it does not: GBR, grey and RGBA.
fn yuv_layout(pixel: PixelFormat) -> Option<YuvLayout> {
    let (half_width, half_height, bits) = match pixel {
        PixelFormat::Yuv420p => (true, true, 8),
        PixelFormat::Yuv420p10 => (true, true, 10),
        PixelFormat::Yuv420p12 => (true, true, 12),
        PixelFormat::Yuv422p => (true, false, 8),
        PixelFormat::Yuv422p10 => (true, false, 10),
        PixelFormat::Yuv422p12 => (true, false, 12),
        PixelFormat::Yuv440p => (false, true, 8),
        PixelFormat::Yuv440p10 => (false, true, 10),
        PixelFormat::Yuv440p12 => (false, true, 12),
        PixelFormat::Yuv444p => (false, false, 8),
        PixelFormat::Yuv444p10 => (false, false, 10),
        PixelFormat::Yuv444p12 => (false, false, 12),
        _ => return None,
    };
    Some(YuvLayout {
        half_width,
        half_height,
        bits,
    })
}

/// The samples of a picture the GPU converts as the CPU does: planar
/// Y′CbCr of any chroma layout and depth decoded here, or a platform
/// surface, whose matrix is BT.709 (or unnamed), BT.601 or BT.2020, in
/// either range. `None` for every other picture, which the CPU converts:
/// at 4K that takes most of a second, on the thread that draws.
fn gpu_samples(frame: DecodedFrame) -> Option<GpuSamples> {
    match frame {
        DecodedFrame::Coded {
            width,
            height,
            pixel,
            primaries,
            transfer,
            matrix,
            range,
            bytes,
        } => {
            let layout = yuv_layout(pixel)?;
            let matrix = match Matrix::from_matrix(matrix).ok()? {
                Matrix::Identity => return None,
                named => named,
            };
            Some(GpuSamples {
                width,
                height,
                primaries,
                transfer,
                matrix,
                full_range: range == ColorRange::Full,
                samples: if layout == YuvLayout::YUV420 {
                    YuvSamples::Bytes(bytes)
                } else {
                    YuvSamples::Planar { bytes, layout }
                },
            })
        }
        DecodedFrame::Surface {
            width,
            height,
            primaries,
            transfer,
            matrix,
            range,
            surface,
        } => {
            let matrix = match Matrix::from_matrix(matrix).ok()? {
                Matrix::Identity => return None,
                named => named,
            };
            Some(GpuSamples {
                width,
                height,
                primaries,
                transfer,
                matrix,
                full_range: range == ColorRange::Full,
                samples: YuvSamples::Surface(surface),
            })
        }
        DecodedFrame::Platform { .. } | DecodedFrame::Still(_) => None,
    }
}

/// The range and matrix of a picture and the step the engine's CPU
/// conversion applies after that matrix, for the draft working space it
/// converts to, or `None` when the color crate does not map these tags.
fn yuv_tone(
    primaries: ColorPrimaries,
    transfer: Transfer,
    matrix: Matrix,
    full_range: bool,
) -> Option<YuvTone> {
    let signal = Signal::for_tags(primaries, transfer, matrix, 0).ok()?;
    let curve = |curve| match curve {
        SignalCurve::Rec709 => ToneCurve::Rec709,
        SignalCurve::Hlg => ToneCurve::Hlg,
        SignalCurve::Pq => ToneCurve::Pq,
    };
    Some(YuvTone {
        matrix: match matrix {
            Matrix::Bt709 => YuvMatrix::Bt709,
            Matrix::Bt601 => YuvMatrix::Bt601,
            Matrix::Bt2020 => YuvMatrix::Bt2020,
            Matrix::Identity => return None,
        },
        full_range,
        source: curve(signal.source),
        dest: curve(signal.dest),
        adapt: signal.adapt,
        nits: signal.nits,
    })
}

/// Oriented-source pixel center to stored pixels, as [`turned_source`].
fn gpu_turn(display: DisplayQuarter, width: u32, height: u32) -> Affine {
    let (w, h) = (f64::from(width), f64::from(height));
    Affine(match display {
        DisplayQuarter::Zero => [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        DisplayQuarter::Clockwise90 => [0.0, 1.0, 0.0, -1.0, 0.0, h],
        DisplayQuarter::Half => [-1.0, 0.0, w, 0.0, -1.0, h],
        DisplayQuarter::Clockwise270 => [0.0, -1.0, w, 1.0, 0.0, 0.0],
    })
}

/// Canvas pixel center to picture pixels for a copy that covers the canvas,
/// as [`crate::canvas::cover`]: scaled with left-edge sampling until both
/// edges reach the canvas, then centered.
pub(crate) fn gpu_cover(picture: (u32, u32), canvas: (u32, u32)) -> Option<Affine> {
    if picture == canvas {
        return Some(Affine::IDENTITY);
    }
    let (dw, dh) = crate::canvas::cover_size(picture.0, picture.1, canvas.0, canvas.1)?;
    let x0 = f64::from(dw.checked_sub(canvas.0)? / 2);
    let y0 = f64::from(dh.checked_sub(canvas.1)? / 2);
    let kx = f64::from(picture.0) / f64::from(dw);
    let ky = f64::from(picture.1) / f64::from(dh);
    Some(Affine([kx, 0.0, kx * x0, 0.0, ky, ky * y0]))
}

/// Picture pixel center to oriented-source pixels, and the picture size,
/// as [`apply_crop`]. A crop that is not a parallelogram is not affine.
pub(crate) fn gpu_crop(
    crop: Crop,
    crop_scale: f64,
    oriented: (u32, u32),
) -> Option<(Affine, (u32, u32))> {
    let uncropped = Some((Affine::IDENTITY, oriented));
    if crop_absent(crop) {
        return uncropped;
    }
    let quad = scale_quad(crop, crop_scale);
    if !quad_finite(quad) {
        return uncropped;
    }
    let (src_w, src_h) = oriented;
    let Some(out_w) = round_edge(edge_len(
        quad.upper_left_x,
        quad.upper_left_y,
        quad.upper_right_x,
        quad.upper_right_y,
        src_w,
        src_h,
    )) else {
        return uncropped;
    };
    let Some(out_h) = round_edge(edge_len(
        quad.upper_left_x,
        quad.upper_left_y,
        quad.lower_left_x,
        quad.lower_left_y,
        src_w,
        src_h,
    )) else {
        return uncropped;
    };
    let across = (
        quad.upper_right_x - quad.upper_left_x,
        quad.upper_right_y - quad.upper_left_y,
    );
    let below = (
        quad.lower_right_x - quad.lower_left_x,
        quad.lower_right_y - quad.lower_left_y,
    );
    if (across.0 - below.0).abs() > 1e-9 || (across.1 - below.1).abs() > 1e-9 {
        return None;
    }
    let down = (
        quad.lower_left_x - quad.upper_left_x,
        quad.lower_left_y - quad.upper_left_y,
    );
    let (w, h) = (f64::from(src_w), f64::from(src_h));
    let (ow, oh) = (f64::from(out_w), f64::from(out_h));
    Some((
        Affine([
            w * across.0 / ow,
            w * down.0 / oh,
            w * quad.upper_left_x,
            h * across.1 / ow,
            h * down.1 / oh,
            h * quad.upper_left_y,
        ]),
        (out_w, out_h),
    ))
}

/// How many canvas pixels the most enlarged pixel of a native picture
/// covers where the camera draws it: the picture `base` pixels wide and
/// tall at density 1, placed by `transform`, measured at its four corners
/// in front of the camera by the longest stretch there. `None` for a clip
/// drawn flat, whose scale says it, or one the camera cannot see.
pub(crate) fn camera_stretch(
    transform: PictureTransform,
    base: (u32, u32),
    canvas: (u32, u32),
) -> Option<f64> {
    transform.space?;
    let place = gpu_place(transform.dense(1.0), base, canvas)?.0;
    // Picture to canvas: the adjugate of canvas to picture.
    let [a, b, c, d, e, f, g, h, i] = place;
    let mut to = [
        e * i - f * h,
        c * h - b * i,
        b * f - c * e,
        f * g - d * i,
        a * i - c * g,
        c * d - a * f,
        d * h - e * g,
        b * g - a * h,
        a * e - b * d,
    ];
    let (w, h) = (f64::from(base.0), f64::from(base.1));
    // The adjugate's sign is the determinant's: the middle is in front.
    if to[6] * w / 2.0 + to[7] * h / 2.0 + to[8] < 0.0 {
        to = to.map(|entry| -entry);
    }
    let mut most: Option<f64> = None;
    for (u, v) in [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)] {
        let weight = to[6] * u + to[7] * v + to[8];
        if weight <= 0.0 || !weight.is_finite() {
            continue;
        }
        let x = (to[0] * u + to[1] * v + to[2]) / weight;
        let y = (to[3] * u + to[4] * v + to[5]) / weight;
        let (j00, j01) = ((to[0] - x * to[6]) / weight, (to[1] - x * to[7]) / weight);
        let (j10, j11) = ((to[3] - y * to[6]) / weight, (to[4] - y * to[7]) / weight);
        // The larger singular value of the corner's 2 by 2 stretch.
        let sum = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;
        let det = j00 * j11 - j01 * j10;
        let longest = f64::midpoint(sum, (sum * sum - 4.0 * det * det).max(0.0).sqrt()).sqrt();
        if longest.is_finite() {
            most = Some(most.map_or(longest, |most| most.max(longest)));
        }
    }
    most
}

/// [`camera_stretch`] where it shows: at the canvas's four corners rather
/// than the picture's own, which may be far off the canvas. `None` when a
/// corner sees past the card's horizon.
pub(crate) fn seen_stretch(
    transform: PictureTransform,
    base: (u32, u32),
    canvas: (u32, u32),
) -> Option<f64> {
    let map = gpu_place(transform.dense(1.0), base, canvas)?;
    let (w, h) = (f64::from(canvas.0), f64::from(canvas.1));
    let mut most = 0.0_f64;
    for (x, y) in [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)] {
        let ((j00, j10), (j01, j11)) = map.slopes(x, y)?;
        // One over the smaller singular value of canvas to picture.
        let sum = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;
        let det = (j00 * j11 - j01 * j10).abs();
        let longest = f64::midpoint(sum, (sum * sum - 4.0 * det * det).max(0.0).sqrt()).sqrt();
        most = most.max(longest / det);
    }
    most.is_finite().then_some(most)
}

/// The part of a picture `size` wide and tall, drawn through `map`, that
/// the canvas shows: left, top, right and bottom in its pixels. `None` when
/// it shows none of it, or sees past its horizon.
pub(crate) fn seen_part(map: Projective, size: (u32, u32), canvas: (u32, u32)) -> Option<[f64; 4]> {
    let (w, h) = (f64::from(canvas.0), f64::from(canvas.1));
    let mut seen = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for (x, y) in [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)] {
        let (u, v) = map.apply(x, y)?;
        seen = [
            seen[0].min(u),
            seen[1].min(v),
            seen[2].max(u),
            seen[3].max(v),
        ];
    }
    let seen = [
        seen[0].max(0.0),
        seen[1].max(0.0),
        seen[2].min(f64::from(size.0)),
        seen[3].min(f64::from(size.1)),
    ];
    (seen[0] < seen[2] && seen[1] < seen[3]).then_some(seen)
}

/// `map`, canvas to a picture's pixels, with those counted from `from`.
pub(crate) fn counted_from(map: Projective, (u, v): (f64, f64)) -> Projective {
    let [a, b, c, d, e, f, g, h, i] = map.0;
    Projective([
        a - u * g,
        b - u * h,
        c - u * i,
        d - v * g,
        e - v * h,
        f - v * i,
        g,
        h,
        i,
    ])
}

/// The density a native picture is drawn at so its most enlarged pixel
/// stays sharp: the `stretch` its camera gives it, up in quarter steps,
/// when that is more than `wanted`, and at most `most`.
pub(crate) fn stretched_density(wanted: f64, stretch: Option<f64>, most: f64) -> f64 {
    match stretch {
        Some(stretch) if stretch.is_finite() && stretch > wanted => {
            ((stretch * 4.0).ceil() / 4.0).min(most).max(wanted)
        }
        _ => wanted,
    }
}

/// Canvas pixel center to placed-picture pixels, as [`place_with`]: flat,
/// or through the camera for a clip in 3D. Nothing for a card seen edge on.
pub(crate) fn gpu_place(
    transform: PictureTransform,
    picture: (u32, u32),
    canvas: (u32, u32),
) -> Option<Projective> {
    match transform.space {
        None => flat_place(transform, picture, canvas).map(Projective::from),
        Some(depth) => space_place(transform, depth, picture, canvas),
    }
}

/// A clip in 3D: picture pixels to the card, in drawn pixels from its
/// pivot with y up; the card spun in its plane, tipped about its
/// horizontal line, turned about its vertical one, and set where the flat
/// clip's pivot would be, `z` toward the viewer; that seen by its
/// camera; and all of it turned round, canvas to picture. A solid card
/// (see [`solid`]) is placed by its plane here, back or not.
fn space_place(
    transform: PictureTransform,
    depth: Depth,
    picture: (u32, u32),
    canvas: (u32, u32),
) -> Option<Projective> {
    let card = Card::of(transform, depth, picture, canvas)?;
    let camera = card.camera;
    let a = camera.turned(card.a);
    let b = camera.turned(card.b);
    let t = camera.sees(card.t);
    if depth.hide_back && !depth.solid.is_solid() && away(a, b, t) >= 0.0 {
        return None;
    }
    card.forward(a, b, t).inverse()
}

/// For the plane through `t` with edges `a` and `b`, all in the camera's
/// frame: below 0 when the camera, at the frame's origin, sees its front
/// (`a × b` points back toward it), and above when it sees its back.
fn away(a: [f64; 3], b: [f64; 3], t: [f64; 3]) -> f64 {
    let front = cross(a, b);
    front[0] * t[0] + front[1] * t[1] + front[2] * t[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// A clip in 3D before its camera: picture pixel `(u, v)` is the card's
/// point `(ku u + cu, kv v + cv)`, in drawn pixels from its pivot with y
/// up, and the card's point `(x, y)` is `t + x a + y b` in space, in
/// canvas pixels from the canvas middle with y up and z toward the viewer.
#[derive(Clone, Copy, Debug)]
struct Card {
    ku: f64,
    cu: f64,
    kv: f64,
    cv: f64,
    a: [f64; 3],
    b: [f64; 3],
    t: [f64; 3],
    canvas: (f64, f64),
    camera: Camera,
}

impl Card {
    fn of(
        transform: PictureTransform,
        depth: Depth,
        picture: (u32, u32),
        canvas: (u32, u32),
    ) -> Option<Self> {
        let (fw, fh) = transform.drawn_size(picture, canvas)?;
        let (fw, fh) = (f64::from(fw), f64::from(fh));
        let (pw, ph) = (f64::from(picture.0), f64::from(picture.1));
        let (cw, ch) = (f64::from(canvas.0), f64::from(canvas.1));
        if pw <= 0.0 || ph <= 0.0 {
            return None;
        }
        let (ox, oy) = transform.pivot_in((fw, fh));
        // Picture to card: u across, v down, flips first.
        let (ku, cu) = if transform.flip_h {
            (-fw / pw, fw / 2.0 - ox)
        } else {
            (fw / pw, -fw / 2.0 - ox)
        };
        let (kv, cv) = if transform.flip_v {
            (fh / ph, -fh / 2.0 - oy)
        } else {
            (-fh / ph, fh / 2.0 - oy)
        };
        let [a, b, t] = transform.card(Some(depth), (ox, oy));
        // A clip in a compound in 3D is a card of its scene, and is seen
        // with the rest of it.
        let own = depth
            .own_lens
            .filter(|_| !transform.pose.is_some_and(|pose| pose.in_space));
        let camera = own.map_or(depth.camera, |lens| {
            let pivot = [transform.dx + ox, transform.dy + oy, 0.0];
            let focal = cw * lens / CAMERA_FRAME_MM;
            match transform.pose {
                None => Camera::own(pivot, focal),
                // As large as the compound shows it.
                Some(pose) => {
                    let grown = pose.turn([1.0, 0.0, 0.0]).map(|part| part * part);
                    let grown = grown.iter().sum::<f64>().sqrt();
                    Camera::own(pose.apply(pivot), focal * grown)
                }
            }
        });
        // In a frameless compound, where the compound puts the card.
        let [a, b, t] = match transform.pose {
            Some(pose) => [pose.turn(a), pose.turn(b), pose.apply(t)],
            None => [a, b, t],
        };
        Some(Self {
            ku,
            cu,
            kv,
            cv,
            a,
            b,
            t,
            canvas: (cw, ch),
            camera,
        })
    }

    /// The point the camera sees at `(x, y)` on the plane through `t` with
    /// edges `a` and `b`, all in the camera's frame, to the canvas.
    fn seen(&self, a: [f64; 3], b: [f64; 3], t: [f64; 3]) -> Projective {
        // A point the camera sees at q in its own frame is drawn at
        // (cw/2 + sx + f qx / -qz, ch/2 - sy - f qy / -qz), s its shift:
        // the point (x, y) is t + x a + y b.
        let [sx, sy] = self.camera.shift;
        let (mx, my) = (self.canvas.0 / 2.0 + sx, self.canvas.1 / 2.0 - sy);
        let f = self.camera.focal;
        Projective([
            -mx * a[2] + f * a[0],
            -mx * b[2] + f * b[0],
            -mx * t[2] + f * t[0],
            -my * a[2] - f * a[1],
            -my * b[2] - f * b[1],
            -my * t[2] - f * t[1],
            -a[2],
            -b[2],
            -t[2],
        ])
    }

    /// Picture pixels to the canvas for the card's own edges `a` and `b`
    /// through `t`, in the camera's frame: [`Self::seen`] after picture to
    /// card.
    fn forward(&self, a: [f64; 3], b: [f64; 3], t: [f64; 3]) -> Projective {
        let [m0, m1, m2, m3, m4, m5, m6, m7, m8] = self.seen(a, b, t).0;
        let (ku, cu, kv, cv) = (self.ku, self.cu, self.kv, self.cv);
        Projective([
            m0 * ku,
            m1 * kv,
            m0 * cu + m1 * cv + m2,
            m3 * ku,
            m4 * kv,
            m3 * cu + m4 * cv + m5,
            m6 * ku,
            m7 * kv,
            m6 * cu + m7 * cv + m8,
        ])
    }
}

/// How much of the picture a 3D model's clip is placed by the model fills,
/// along the side it fills the most, before it is turned.
const MODEL_FILL: f64 = 0.8;

/// How long a unit of a model whose box at rest is `bounds` is on a `card`
/// this wide and tall at scale 1, in what the card is measured in. A side
/// with no size asks for nothing.
pub(crate) fn model_unit(bounds: &cutlass_glb::Bounds, card: [f64; 2]) -> f64 {
    let size = [0, 1, 2].map(|axis| f64::from(bounds.max[axis]) - f64::from(bounds.min[axis]));
    [(card[0], size[0].max(size[2])), (card[1], size[1])]
        .into_iter()
        .filter(|&(_, side)| side > 0.0)
        .map(|(card, side)| card * MODEL_FILL / side)
        .reduce(f64::min)
        .unwrap_or(1.0)
}

/// How a camera sees the 3D model of a clip placed by `transform`, from
/// [`model_transform`]. The middle of `bounds`, the model's box at rest, is
/// the middle of a card `picture` in shape, and the box fills
/// [`MODEL_FILL`] of that card: its height by its height, and the larger of
/// its width and depth by its width, so a long model keeps its size as it
/// turns. Everything that moves, sizes, turns and flips the card does the
/// same to the model, and each point of the model on the card is drawn
/// where [`Card::seen`] draws the card's. Its depth is sized by the mean of
/// the clip's two scales, as a frameless compound's is.
///
/// `None` for a clip scaled to nothing, or numbers too large to hold.
pub(crate) fn model_view(
    transform: PictureTransform,
    picture: (u32, u32),
    bounds: &cutlass_glb::Bounds,
    canvas: (u32, u32),
) -> Option<crate::gpu::ModelView> {
    let depth = transform.space?;
    let card = Card::of(transform, depth, picture, canvas)?;
    let (pw, ph) = (f64::from(picture.0), f64::from(picture.1));
    let (min, max) = (bounds.min.map(f64::from), bounds.max.map(f64::from));
    let middle = [0, 1, 2].map(|axis| (max[axis] + min[axis]) / 2.0);
    let unit = model_unit(bounds, [card.ku.abs() * pw, card.kv.abs() * ph]);

    // The way the card faces, before a compound turns it.
    let mean = (transform.scale_x * transform.scale_y).sqrt();
    if !(mean.is_finite() && mean > 0.0) {
        return None;
    }
    let [a, b, _] = transform.card(Some(depth), (0.0, 0.0));
    let front = cross(a, b).map(|part| part / mean);
    let front = transform.pose.map_or(front, |pose| pose.turn(front));

    // The model's axes in the camera's frame. A flipped card runs its
    // picture backwards; the picture's v is down and the model's y up.
    let camera = card.camera;
    let sized = |axis: [f64; 3], size: f64| camera.turned(axis).map(|part| part * size);
    let axes = [
        sized(card.a, unit * card.ku.signum()),
        sized(card.b, -unit * card.kv.signum()),
        sized(front, unit),
    ];
    // The card's middle, from its pivot.
    let (x, y) = (card.ku * pw / 2.0 + card.cu, card.kv * ph / 2.0 + card.cv);
    let at = camera.sees([0, 1, 2].map(|row| card.t[row] + x * card.a[row] + y * card.b[row]));
    let view = crate::gpu::ModelView {
        to_camera: [0, 1, 2].map(|row| {
            let [a, b, n] = axes.map(|axis| axis[row]);
            let moved = a * middle[0] + b * middle[1] + n * middle[2];
            [a, b, n, at[row] - moved]
        }),
        turn: camera.view,
        focal: camera.focal,
        shift: camera.shift,
        canvas,
    };
    let numbers = view.to_camera.iter().flatten().chain(&view.shift);
    (numbers.copied().all(f64::is_finite) && view.focal.is_finite()).then_some(view)
}

/// The card of a 3D model's clip as move blur follows it, and the canvas of
/// a frameless compound as the masks on a model in it do: through its
/// middle, sized and spun as the clip is but never tipped or
/// turned, for a body has no edge to be seen from. So one that moves,
/// grows, spins in the picture's plane or is passed by the camera leaves a
/// path, and one that only turns on the spot leaves none. The spin of a
/// compound that is itself in 3D is not in it.
fn body_place(
    transform: PictureTransform,
    picture: (u32, u32),
    canvas: (u32, u32),
) -> Option<Projective> {
    let card = Card::of(transform, transform.space?, picture, canvas)?;
    let (pw, ph) = (f64::from(picture.0), f64::from(picture.1));
    let (x, y) = (card.ku * pw / 2.0 + card.cu, card.kv * ph / 2.0 + card.cv);
    let middle = [0, 1, 2].map(|row| card.t[row] + x * card.a[row] + y * card.b[row]);
    let long = |axis: [f64; 3]| axis.iter().map(|part| part * part).sum::<f64>().sqrt();
    let (across, up) = (long(card.a), long(card.b));
    let spin = [transform.cos, transform.sin, 0.0];
    let spin = match transform.pose {
        Some(pose) if !pose.in_space => pose.turn(spin),
        _ => spin,
    };
    let size = spin[0].hypot(spin[1]);
    if !(size.is_finite() && size > 0.0) {
        return None;
    }
    let (cos, sin) = (spin[0] / size, spin[1] / size);
    let camera = card.camera;
    Card {
        cu: -card.ku * pw / 2.0,
        cv: -card.kv * ph / 2.0,
        ..card
    }
    .forward(
        camera.turned([cos * across, sin * across, 0.0]),
        camera.turned([-sin * up, cos * up, 0.0]),
        camera.sees(middle),
    )
    .inverse()
}

/// Canvas pixel center to placed-picture pixels for a clip drawn flat.
pub(crate) fn flat_place(
    transform: PictureTransform,
    picture: (u32, u32),
    canvas: (u32, u32),
) -> Option<Affine> {
    let (pw, ph) = picture;
    let (cw, ch) = canvas;
    if transform.geometry_identity && transform.fits(picture, canvas) {
        let (dw, dh) = transform.drawn_size(picture, canvas)?;
        if (pw, ph) == canvas && (dw, dh) == canvas {
            return Some(Affine::IDENTITY);
        }
        // Stamped at the floored center, each canvas pixel center on the
        // matching point of the picture.
        let x0 = f64::from((cw - dw) / 2);
        let y0 = f64::from((ch - dh) / 2);
        let kx = f64::from(pw) / f64::from(dw);
        let ky = f64::from(ph) / f64::from(dh);
        return Some(Affine([kx, 0.0, -kx * x0, 0.0, ky, -ky * y0]));
    }
    let (fw, fh) = transform.drawn_size(picture, canvas)?;
    let (fw, fh) = (f64::from(fw), f64::from(fh));
    let (pw, ph) = (f64::from(pw), f64::from(ph));
    // The pivot, in drawn pixels from the picture's middle. It stays where
    // it is on the canvas while the picture turns and is sized about it.
    let (ox, oy) = transform.pivot_in((fw, fh));
    let cx = f64::from(cw) / 2.0 + transform.dx + ox;
    let cy = f64::from(ch) / 2.0 - transform.dy - oy;
    let (sin, cos) = (transform.sin, transform.cos);
    let (sx, sy) = (transform.scale_x, transform.scale_y);
    // lx = ox + (cos*(x-cx) + sin*(cy-y)) / sx
    // ly = oy + (-sin*(x-cx) + cos*(cy-y)) / sy
    let lx = [cos / sx, -sin / sx, (-cos * cx + sin * cy) / sx + ox];
    let ly = [-sin / sy, -cos / sy, (sin * cx + cos * cy) / sy + oy];
    // su = lx * pw/fw + pw/2 ; sv = -ly * ph/fh + ph/2
    let mut su = lx.map(|value| value * pw / fw);
    su[2] += pw / 2.0;
    let mut sv = ly.map(|value| -value * ph / fh);
    sv[2] += ph / 2.0;
    if transform.flip_h {
        su = [-su[0], -su[1], pw - su[2]];
    }
    if transform.flip_v {
        sv = [-sv[0], -sv[1], ph - sv[2]];
    }
    Some(Affine([su[0], su[1], su[2], sv[0], sv[1], sv[2]]))
}

/// Canvas pixel centre to the clip's own frame at `time`: -1 to 1 across
/// and up, so a mask follows the clip as it moves, turns and flips. The
/// clip's media size gives its shape; a shape's frame is its outline as it
/// is drawn; without either it fills the canvas. A 3D model's is the canvas
/// itself: a body has no flat card for a mask to lie on, and one that was
/// tipped and turned with it would close to a line as the model turns.
pub(crate) fn clip_frame(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    canvas: (u32, u32),
) -> Option<Projective> {
    if crate::model3d::shows_model(draft, segment) {
        return canvas_frame(draft, time, canvas);
    }
    frame_at(draft, segment, time, canvas, true)
}

/// Canvas pixel centre to `draft`'s own canvas, -1 to 1 across and up. In a
/// frameless compound that is the compound's canvas where the compound puts
/// it, facing the viewer as [`body_place`] has it.
fn canvas_frame(draft: &Draft, time: Micros, canvas: (u32, u32)) -> Option<Projective> {
    let place = match group_fill(draft, time, canvas) {
        Some(whole) => body_place(whole, canvas, canvas)?,
        None => Projective([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
    };
    Some(centred(place, canvas))
}

/// `place`, a map to the pixels of `picture`, as one to -1 to 1 across it
/// and up.
fn centred(place: Projective, picture: (u32, u32)) -> Projective {
    let [a, b, c, d, e, f, g, h, i] = place.0;
    let (kx, ky) = (2.0 / f64::from(picture.0), 2.0 / f64::from(picture.1));
    // Picture pixels (u, v) = (row 0, row 1) / row 2 to -1 to 1 with y up:
    // u kx - 1 and 1 - v ky, over the same divisor.
    Projective([
        a * kx - g,
        b * kx - h,
        c * kx - i,
        g - d * ky,
        h - e * ky,
        i - f * ky,
        g,
        h,
        i,
    ])
}

/// The map from `segment`'s own frame (-1 to 1 over what shows of it, y
/// up) to its media's whole frame (-1 to 1 over every pixel decoded, y up),
/// as `[a, b, c, d, e, f]` with `U = a·u + b·v + c` and `V = d·u + e·v + f`.
/// A fill or a crop by hand shows part of the frame, while a selection is
/// made on the whole of it; without a crop the two are the same.
pub(crate) fn crop_to_whole(draft: &Draft, segment: &Segment) -> [f64; 6] {
    const SAME: [f64; 6] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let Some(MaterialRef::Video(video)) = draft.materials.get(segment.material_id.as_str()) else {
        return SAME;
    };
    let Some(whole) = u32::try_from(video.width)
        .ok()
        .zip(u32::try_from(video.height).ok())
        .filter(|&(width, height)| width > 0 && height > 0)
    else {
        return SAME;
    };
    let Some((crop, shown)) = gpu_crop(video.crop, video.crop_scale, whole) else {
        return SAME;
    };
    let (w, h) = (f64::from(whole.0), f64::from(whole.1));
    let (ow, oh) = (f64::from(shown.0), f64::from(shown.1));
    let [a0, a1, a2, a3, a4, a5] = crop.0;
    // Own frame to shown pixels, through the crop to source pixels, to the
    // whole frame: an affine map, read off at three points.
    let at = |u: f64, v: f64| {
        let (x, y) = ((u + 1.0) * 0.5 * ow, (1.0 - v) * 0.5 * oh);
        let (sx, sy) = (a0 * x + a1 * y + a2, a3 * x + a4 * y + a5);
        (sx * 2.0 / w - 1.0, 1.0 - sy * 2.0 / h)
    };
    let (o, right, up) = (at(0.0, 0.0), at(1.0, 0.0), at(0.0, 1.0));
    let map = [
        right.0 - o.0,
        up.0 - o.0,
        o.0,
        right.1 - o.1,
        up.1 - o.1,
        o.1,
    ];
    if map.iter().all(|value| value.is_finite()) {
        map
    } else {
        SAME
    }
}

/// Canvas pixel centre to `segment`'s media's whole frame at `time`, where
/// its selection is measured: [`clip_frame`] carried through
/// [`crop_to_whole`].
pub(crate) fn selection_frame(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    canvas: (u32, u32),
) -> Option<Projective> {
    let [r0a, r0b, r0c, r1a, r1b, r1c, g, h, i] = clip_frame(draft, segment, time, canvas)?.0;
    let [a, b, c, d, e, f] = crop_to_whole(draft, segment);
    Some(Projective([
        a * r0a + b * r1a + c * g,
        a * r0b + b * r1b + c * h,
        a * r0c + b * r1c + c * i,
        d * r0a + e * r1a + f * g,
        d * r0b + e * r1b + f * h,
        d * r0c + e * r1c + f * i,
        g,
        h,
        i,
    ]))
}

/// As [`clip_frame`], a shape's frame its keyed outline when `keyed`, else
/// the outline it is stored with, so only the clip's own move, turn, scale
/// and camera change it. A 3D model's is the [`body_place`] of its card,
/// which a turntable never shows edge on.
fn frame_at(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    canvas: (u32, u32),
    keyed: bool,
) -> Option<Projective> {
    let (clip, uniform) = cutlass_model::animated_at(draft, segment, time)?;
    let material = draft.materials.get(segment.material_id.as_str());
    let model = crate::model3d::shows_model(draft, segment);
    let transform = if model {
        model_transform(draft, time, &clip, &uniform, canvas)?
    } else {
        posed_transform(draft, time, &clip, &uniform, canvas.0, canvas.1)?
    };
    if let Some(MaterialRef::Shape(stored)) = material {
        let keyed = keyed
            .then(|| {
                cutlass_model::shape_style_at(stored, segment, &draft.keyframe_graph_list, time)
            })
            .flatten();
        let shape = keyed.as_ref().unwrap_or(stored);
        let wanted = crate::lottie::shape_wanted(shape, &clip, &uniform, transform, canvas, 1.0);
        return shape_frame(shape, transform, wanted, canvas);
    }
    // The picture as it is drawn: a cropped clip (a fill, or a crop by
    // hand) is measured over what is left of it, so -1 to 1 spans what
    // shows and not the parts cut away.
    let picture = match material {
        Some(MaterialRef::Video(video)) if model => crate::model3d::picture_of(video),
        Some(MaterialRef::Video(video)) => u32::try_from(video.width)
            .ok()
            .zip(u32::try_from(video.height).ok())
            .filter(|&(width, height)| width > 0 && height > 0)
            .map(|whole| {
                gpu_crop(video.crop, video.crop_scale, whole).map_or(whole, |(_, size)| size)
            }),
        _ => None,
    }
    .unwrap_or(canvas);
    let place = if model {
        body_place(transform, picture, canvas)?
    } else {
        gpu_place(transform, picture, canvas)?
    };
    Some(centred(place, picture))
}

/// `segment`'s move blur at `time` on a `canvas`: where each point of
/// the clip is while the shutter is open, its frames centred on `time` and
/// kept inside the clip. Its keys, its animations and the camera move it;
/// a shape's keyed size and corners do not, as they change its outline,
/// not where it is. `None` with no move blur, or for a clip that moves
/// under a pixel.
pub(crate) fn move_blur_field(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    canvas: (u32, u32),
) -> Option<crate::gpu::MoveBlurField> {
    use crate::gpu::MOVE_BLUR_STEPS;
    let frames = segment.move_blur.min(cutlass_model::MAX_MOVE_BLUR);
    if frames.is_nan() || frames <= 0.0 {
        return None;
    }
    let fps = if draft.fps.is_finite() && draft.fps > 0.0 {
        draft.fps
    } else {
        30.0
    };
    let open = frames * 1_000_000.0 / fps;
    let start = segment.target.start.0;
    let last = start
        .checked_add(segment.target.duration.0)?
        .checked_sub(1)?
        .max(start);
    let frame_then = |step: usize| {
        let offset = open * (step as f64 / MOVE_BLUR_STEPS as f64 - 0.5);
        let at = time
            .0
            .saturating_add(offset.round() as i64)
            .clamp(start, last);
        frame_at(draft, segment, Micros(at), canvas, false)
    };
    let now = frame_at(draft, segment, time, canvas, false)?.inverse()?;
    let mut maps = [[0.0_f32; 9]; MOVE_BLUR_STEPS + 1];
    for (step, map) in maps.iter_mut().enumerate() {
        let then = frame_then(step)?;
        let mut product = times(now, then).0;
        // Kept to scale, so `f32` holds it well.
        let last = product[8];
        if last.is_finite() && last > 0.0 {
            product = product.map(|entry| entry / last);
        }
        *map = product.map(|entry| entry as f32);
    }
    let field = crate::gpu::MoveBlurField { maps };
    // A map moves a canvas point by an amount that changes evenly across
    // a flat clip, so the canvas's corners and middle show the most.
    let (w, h) = (canvas.0 as f32, canvas.1 as f32);
    let farthest = [[0.0, 0.0], [w, 0.0], [0.0, h], [w, h], [w / 2.0, h / 2.0]]
        .into_iter()
        .map(|[x, y]| {
            let (points, _) = field.path(x, y);
            points
                .windows(2)
                .map(|pair| (pair[1][0] - pair[0][0]).hypot(pair[1][1] - pair[0][1]))
                .sum::<f32>()
        })
        .fold(0.0_f32, f32::max);
    (farthest >= MOVE_BLUR_FLOOR).then_some(field)
}

/// The shortest path, in canvas pixels, a move blur smears along.
const MOVE_BLUR_FLOOR: f32 = 1.0;

/// `first` after `second`: the map that applies `second`, then `first`.
fn times(first: Projective, second: Projective) -> Projective {
    let (a, b) = (first.0, second.0);
    let mut out = [0.0; 9];
    for row in 0..3 {
        for column in 0..3 {
            out[row * 3 + column] = (0..3).map(|k| a[row * 3 + k] * b[k * 3 + column]).sum();
        }
    }
    Projective(out)
}

/// A shape clip's frame: -1 to 1 across its outline, placed as the shape's
/// picture is, which has room round the outline for the stroke and shadow
/// and is drawn `wanted` pixels to each canvas pixel.
fn shape_frame(
    shape: &cutlass_model::MaterialShape,
    transform: PictureTransform,
    wanted: f64,
    canvas: (u32, u32),
) -> Option<Projective> {
    let (half_w, half_h) = cutlass_generated::shape_picture_half(shape)?;
    let longest = 2.0 * half_w.max(half_h);
    if !(longest.is_finite() && longest > 0.0) {
        return None;
    }
    // As `shape_scene` sizes the picture.
    let density = wanted.min(cutlass_generated::MAX_SHAPE_EDGE / longest);
    let edge = |half: f64| {
        (2.0 * half * density)
            .ceil()
            .clamp(1.0, cutlass_generated::MAX_SHAPE_EDGE)
    };
    let (pw, ph) = (edge(half_w), edge(half_h));
    let picture = (pw as u32, ph as u32);
    let (width, height) = shape.size();
    let (ow, oh) = (width.abs() * density, height.abs() * density);
    if !(ow.is_finite() && oh.is_finite() && ow > 0.0 && oh > 0.0) {
        return None;
    }
    let [a, b, c, d, e, f, g, h, i] =
        gpu_place(transform.native().dense(density), picture, canvas)?.0;
    let (kx, ky) = (2.0 / ow, 2.0 / oh);
    // (u - pw / 2) kx and (ph / 2 - v) ky, over the picture's divisor.
    Some(Projective([
        (a - g * pw / 2.0) * kx,
        (b - h * pw / 2.0) * kx,
        (c - i * pw / 2.0) * kx,
        (g * ph / 2.0 - d) * ky,
        (h * ph / 2.0 - e) * ky,
        (i * ph / 2.0 - f) * ky,
        g,
        h,
        i,
    ]))
}

impl PictureTransform {
    /// Keep the picture's own size at scale 1: a title, whose raster is cut
    /// tight around its glyphs, or a shape. It keeps that size past the
    /// canvas's edges too, so a title or a shape larger than the canvas is
    /// cut by the canvas, not shrunk to fit it.
    pub(crate) const fn native(mut self) -> Self {
        self.native = true;
        self
    }

    /// A native picture drawn with `density` pixels to each drawn pixel,
    /// so a title scaled up keeps sharp edges. Below 1 is a picture drawn
    /// coarser than it is shown, as a shape too large for a whole picture
    /// is; not a positive number counts as 1.
    pub(crate) fn dense(mut self, density: f64) -> Self {
        self.density = if density.is_finite() && density > 0.0 {
            density
        } else {
            1.0
        };
        self
    }

    /// A native picture `picture` wide and tall placed at its size over its
    /// density as it is, not rounded to whole pixels as [`Self::drawn_size`]
    /// does: scaled far up, that rounding shows.
    pub(crate) fn unrounded(mut self, picture: (u32, u32)) -> Self {
        let own = |edge: u32| {
            let size = f64::from(edge) / self.density;
            size / f64::from(round_edge(size).unwrap_or(1).max(1))
        };
        let (across, down) = (own(picture.0), own(picture.1));
        self.scale_x *= across;
        self.scale_y *= down;
        self.pivot_x *= across;
        self.pivot_y *= down;
        self.geometry_identity = false;
        self
    }

    /// Whether it is a card with a thickness, a bend or a wave.
    pub(crate) fn is_solid(self) -> bool {
        self.space.is_some_and(|depth| depth.solid.is_solid())
    }

    /// The size the picture is drawn at scale 1. Media fits inside the
    /// canvas, keeping its shape; a native picture keeps its own size.
    fn drawn_size(self, picture: (u32, u32), canvas: (u32, u32)) -> Option<(u32, u32)> {
        let (pw, ph) = picture;
        if self.native && pw > 0 && ph > 0 {
            let own = |edge: u32| round_edge(f64::from(edge) / self.density).unwrap_or(1);
            return Some((own(pw), own(ph)));
        }
        contain_size(pw, ph, canvas.0, canvas.1)
    }

    /// Whether the picture at scale 1 fits inside the canvas, so it can be
    /// stamped at the canvas's floored middle.
    fn fits(self, picture: (u32, u32), canvas: (u32, u32)) -> bool {
        self.drawn_size(picture, canvas)
            .is_some_and(|(w, h)| w <= canvas.0 && h <= canvas.1)
    }

    /// The pivot in pixels from the middle of a picture drawn `fitted` wide
    /// and tall at scale 1, right and up.
    fn pivot_in(self, fitted: (f64, f64)) -> (f64, f64) {
        (self.pivot_x * fitted.0 / 2.0, self.pivot_y * fitted.1 / 2.0)
    }

    /// The clip's opacity, 0 to 255.
    pub(crate) const fn opacity(self) -> u8 {
        self.opacity
    }

    /// Depth and tilt, for a clip drawn in 3D; `None` when drawn flat.
    pub(crate) const fn depth(self) -> Option<Depth> {
        self.space
    }

    /// Nothing to draw: the picture is fully transparent or scaled to nothing.
    pub(crate) fn omitted(self) -> bool {
        self.opacity == 0 || self.scale_x == 0.0 || self.scale_y == 0.0
    }

    /// The picture placed as it is, the canvas's own size, at `opacity`.
    pub(crate) const fn plain(opacity: u8) -> Self {
        Self {
            scale_x: 1.0,
            scale_y: 1.0,
            sin: 0.0,
            cos: 1.0,
            flip_h: false,
            flip_v: false,
            dx: 0.0,
            dy: 0.0,
            pivot_x: 0.0,
            pivot_y: 0.0,
            opacity,
            geometry_identity: true,
            native: false,
            density: 1.0,
            space: None,
            pose: None,
        }
    }

    /// This clip in a frameless compound placed by `pose`, seen by
    /// `camera`: a card in the compound's space, at depth 0 when it is
    /// flat itself.
    fn posed(mut self, pose: GroupPose, camera: Camera) -> Self {
        if self.space.is_none() {
            self.space = Some(Depth {
                z: 0.0,
                sin_x: 0.0,
                cos_x: 1.0,
                sin_y: 0.0,
                cos_y: 1.0,
                swing: [0.0; 3],
                hide_back: false,
                solid: solid::Solid::default(),
                camera,
                own_lens: None,
            });
        }
        self.pose = Some(pose);
        self.geometry_identity = false;
        self
    }

    /// The card in space before its camera sees it, in canvas pixels from
    /// the middle with y up: its x and y edges, sized, and where its pivot
    /// is. `(ox, oy)` is the pivot from the picture's middle in drawn
    /// pixels; `depth` is `None` for a clip drawn flat.
    fn card(self, depth: Option<Depth>, (ox, oy): (f64, f64)) -> [[f64; 3]; 3] {
        let (sin, cos) = (self.sin, self.cos);
        let (z, sin_x, cos_x, sin_y, cos_y, swing) =
            depth.map_or((0.0, 0.0, 1.0, 0.0, 1.0, [0.0; 3]), |depth| {
                (
                    depth.z,
                    depth.sin_x,
                    depth.cos_x,
                    depth.sin_y,
                    depth.cos_y,
                    depth.swing,
                )
            });
        // Its two edges, sized: its x axis spun by the clip's turn,
        // tipped, then turned, and likewise its y axis.
        let (a, b) = card_axes((sin, cos), (sin_x, cos_x), (sin_y, cos_y));
        let a = a.map(|part| part * self.scale_x);
        let b = b.map(|part| part * self.scale_y);
        // The pivot, from the canvas middle with y up, swung round the
        // point it turns about when that is off the card.
        let t = [
            self.dx + ox + swing[0],
            self.dy + oy + swing[1],
            z + swing[2],
        ];
        [a, b, t]
    }

    /// Where a frameless compound placed by this puts a point of its own
    /// canvas, which is the size of `canvas`, the one it is drawn on: its
    /// canvas's x and y become the compound's edges, sized and flipped as
    /// it is, and depth goes along the compound's front, sized by its
    /// mean scale. Inside another frameless compound, that one's pose
    /// after it. `in_space` is whether the compound is in 3D itself.
    /// `None` for a compound scaled to nothing.
    pub(crate) fn group_pose(self, canvas: (u32, u32), in_space: bool) -> Option<GroupPose> {
        let (fw, fh) = self.drawn_size(canvas, canvas)?;
        let (ox, oy) = self.pivot_in((f64::from(fw), f64::from(fh)));
        // A clip in another frameless compound always has a depth.
        let [a, b, t] = self.card(self.space, (ox, oy));
        let front = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        let mean = (self.scale_x * self.scale_y).sqrt();
        if !(mean.is_finite() && mean > 0.0) {
            return None;
        }
        let n = front.map(|part| part / mean);
        let fx = if self.flip_h { -1.0 } else { 1.0 };
        let fy = if self.flip_v { -1.0 } else { 1.0 };
        let (x, y) = (a.map(|part| part * fx), b.map(|part| part * fy));
        let own = GroupPose {
            linear: [0, 1, 2].map(|row| [x[row], y[row], n[row]]),
            offset: [0, 1, 2].map(|row| t[row] - ox * a[row] - oy * b[row]),
            in_space,
        };
        let pose = self.pose.map_or(own, |outer| outer.after(&own));
        pose.is_finite().then_some(pose)
    }
}

fn finish_picture(
    canvas: (u32, u32),
    picture: CpuBytes,
    transform: PictureTransform,
    display: DisplayQuarter,
    (crop, crop_scale): (Crop, f64),
    steady: Option<&cutlass_motion::Correction>,
    backdrop: &Backdrop,
) -> Sample {
    let (canvas_w, canvas_h) = canvas;
    let Some(picture) = orient(picture, display) else {
        return Sample::Miss;
    };
    let picture = match steady {
        Some(correction) => {
            let Some(picture) = steadied(&picture, correction, crop, crop_scale) else {
                return Sample::Miss;
            };
            picture
        }
        None => apply_crop(picture, crop, crop_scale),
    };
    let sharp = matches!(backdrop, Backdrop::Blur(_)).then(|| picture.clone());
    let Sample::Ready(Picture::Cpu(placed)) =
        place_with(canvas_w, canvas_h, picture, transform, DisplayQuarter::Zero)
    else {
        return Sample::Miss;
    };
    Sample::Ready(Picture::Cpu(over_backdrop(
        placed,
        sharp.as_ref(),
        backdrop,
    )))
}

/// The oriented `picture` steadied by `correction`, then cropped: one
/// resample through both maps, as the GPU pass draws it. A crop that is not
/// a parallelogram, which the GPU pass does not draw, is cut after.
fn steadied(
    picture: &CpuBytes,
    correction: &cutlass_motion::Correction,
    crop: Crop,
    crop_scale: f64,
) -> Option<CpuBytes> {
    let size = (picture.width(), picture.height());
    let steady = crate::steady::steady_map(correction, size)?;
    match gpu_crop(crop, crop_scale, size) {
        Some((to_oriented, cropped)) => {
            crate::steady::resample(picture, crate::steady::then(to_oriented, steady), cropped)
        }
        None => Some(apply_crop(
            crate::steady::resample(picture, steady, size)?,
            crop,
            crop_scale,
        )),
    }
}

/// Sample `crop` from the oriented picture.
///
/// Coordinates are fractions of the picture. Y grows downward. An all-zero
/// quad, a non-finite corner, or an edge that does not cover a pixel returns
/// `picture`. `crop_scale` above 1 moves each corner toward the quad center.
/// A scale that is not finite or not positive stays 1. A sample that falls
/// outside the picture is clear.
pub(crate) fn apply_crop(picture: CpuBytes, crop: Crop, crop_scale: f64) -> CpuBytes {
    if crop_absent(crop) {
        return picture;
    }
    let quad = scale_quad(crop, crop_scale);
    if !quad_finite(quad) {
        return picture;
    }
    let src_w = picture.width();
    let src_h = picture.height();
    let Some(out_w) = round_edge(edge_len(
        quad.upper_left_x,
        quad.upper_left_y,
        quad.upper_right_x,
        quad.upper_right_y,
        src_w,
        src_h,
    )) else {
        return picture;
    };
    let Some(out_h) = round_edge(edge_len(
        quad.upper_left_x,
        quad.upper_left_y,
        quad.lower_left_x,
        quad.lower_left_y,
        src_w,
        src_h,
    )) else {
        return picture;
    };
    let Some(len) = rgba_len(out_w, out_h) else {
        return picture;
    };
    let mut dst = vec![0_u8; len];
    let built = {
        let src = picture.rgba();
        let mut wrote = true;
        for y in 0..out_h {
            for x in 0..out_w {
                let u = (f64::from(x) + 0.5) / f64::from(out_w);
                let v = (f64::from(y) + 0.5) / f64::from(out_h);
                let nx = bilinear(
                    u,
                    v,
                    quad.upper_left_x,
                    quad.upper_right_x,
                    quad.lower_left_x,
                    quad.lower_right_x,
                );
                let ny = bilinear(
                    u,
                    v,
                    quad.upper_left_y,
                    quad.upper_right_y,
                    quad.lower_left_y,
                    quad.lower_right_y,
                );
                let pixel = sample_norm(src, src_w, src_h, nx, ny);
                let Some(slot) = dst_slot(&mut dst, out_w, x, y) else {
                    wrote = false;
                    break;
                };
                slot.copy_from_slice(&pixel);
            }
            if !wrote {
                break;
            }
        }
        wrote
    };
    if !built {
        return picture;
    }
    CpuBytes::new(out_w, out_h, dst).unwrap_or(picture)
}

fn crop_absent(crop: Crop) -> bool {
    is_zero(crop.upper_left_x)
        && is_zero(crop.upper_left_y)
        && is_zero(crop.upper_right_x)
        && is_zero(crop.upper_right_y)
        && is_zero(crop.lower_left_x)
        && is_zero(crop.lower_left_y)
        && is_zero(crop.lower_right_x)
        && is_zero(crop.lower_right_y)
}

fn is_zero(value: f64) -> bool {
    value.to_bits() == 0.0_f64.to_bits() || value.to_bits() == (-0.0_f64).to_bits()
}

fn scale_quad(crop: Crop, scale: f64) -> Crop {
    if !scale.is_finite() || scale <= 0.0 || scale.to_bits() == 1.0_f64.to_bits() {
        return crop;
    }
    let center_x =
        (crop.upper_left_x + crop.upper_right_x + crop.lower_left_x + crop.lower_right_x) / 4.0;
    let center_y =
        (crop.upper_left_y + crop.upper_right_y + crop.lower_left_y + crop.lower_right_y) / 4.0;
    Crop {
        upper_left_x: toward(crop.upper_left_x, center_x, scale),
        upper_left_y: toward(crop.upper_left_y, center_y, scale),
        upper_right_x: toward(crop.upper_right_x, center_x, scale),
        upper_right_y: toward(crop.upper_right_y, center_y, scale),
        lower_left_x: toward(crop.lower_left_x, center_x, scale),
        lower_left_y: toward(crop.lower_left_y, center_y, scale),
        lower_right_x: toward(crop.lower_right_x, center_x, scale),
        lower_right_y: toward(crop.lower_right_y, center_y, scale),
    }
}

fn toward(value: f64, center: f64, scale: f64) -> f64 {
    center + (value - center) / scale
}

fn quad_finite(crop: Crop) -> bool {
    [
        crop.upper_left_x,
        crop.upper_left_y,
        crop.upper_right_x,
        crop.upper_right_y,
        crop.lower_left_x,
        crop.lower_left_y,
        crop.lower_right_x,
        crop.lower_right_y,
    ]
    .iter()
    .all(|value| value.is_finite())
}

fn edge_len(x0: f64, y0: f64, x1: f64, y1: f64, width: u32, height: u32) -> f64 {
    let dx = (x1 - x0) * f64::from(width);
    let dy = (y1 - y0) * f64::from(height);
    dx.mul_add(dx, dy * dy).sqrt()
}

fn round_edge(value: f64) -> Option<u32> {
    if !value.is_finite() || value < 1.0 {
        return None;
    }
    let rounded = value.round();
    if !(1.0..4_294_967_296.0).contains(&rounded) {
        return None;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Some(rounded as u32)
}

fn bilinear(
    u: f64,
    v: f64,
    upper_left: f64,
    upper_right: f64,
    lower_left: f64,
    lower_right: f64,
) -> f64 {
    let upper = upper_left + (upper_right - upper_left) * u;
    let lower = lower_left + (lower_right - lower_left) * u;
    upper + (lower - upper) * v
}

fn sample_norm(src: &[u8], width: u32, height: u32, nx: f64, ny: f64) -> [u8; 4] {
    let Some(x) = floor_index(nx * f64::from(width), width) else {
        return [0, 0, 0, 0];
    };
    let Some(y) = floor_index(ny * f64::from(height), height) else {
        return [0, 0, 0, 0];
    };
    src_pixel(src, width, x, y).unwrap_or([0, 0, 0, 0])
}

fn dst_slot(dst: &mut [u8], width: u32, x: u32, y: u32) -> Option<&mut [u8]> {
    let stride = usize::try_from(width).ok()?.checked_mul(4)?;
    let index = usize::try_from(y)
        .ok()?
        .checked_mul(stride)?
        .checked_add(usize::try_from(x).ok()?.checked_mul(4)?)?;
    dst.get_mut(index..index + 4)
}

pub(crate) fn place_with(
    canvas_w: u32,
    canvas_h: u32,
    picture: CpuBytes,
    transform: PictureTransform,
    display: DisplayQuarter,
) -> Sample {
    if transform.omitted() {
        return Sample::Miss;
    }
    let Some(picture) = orient(picture, display) else {
        return Sample::Miss;
    };
    if transform.space.is_some() {
        let size = (picture.width(), picture.height());
        if let Some(facets) = solid::facets(transform, size, (canvas_w, canvas_h)) {
            return solid::sample((canvas_w, canvas_h), &picture, &facets, transform.opacity);
        }
        let Some(map) = gpu_place(transform, size, (canvas_w, canvas_h)) else {
            return Sample::Miss;
        };
        return sample_projective(canvas_w, canvas_h, &picture, map, transform.opacity);
    }
    let size = (picture.width(), picture.height());
    if transform.geometry_identity && transform.fits(size, (canvas_w, canvas_h)) {
        let sample = place(canvas_w, canvas_h, picture, transform);
        return if transform.opacity == 255 {
            sample
        } else {
            fade(sample, transform.opacity)
        };
    }
    sample_transformed(canvas_w, canvas_h, &picture, transform)
}

pub(crate) fn orient(picture: CpuBytes, display: DisplayQuarter) -> Option<CpuBytes> {
    if display == DisplayQuarter::Zero {
        return Some(picture);
    }
    let src_w = picture.width();
    let src_h = picture.height();
    let (dst_w, dst_h) = match display {
        DisplayQuarter::Zero | DisplayQuarter::Half => (src_w, src_h),
        DisplayQuarter::Clockwise90 | DisplayQuarter::Clockwise270 => (src_h, src_w),
    };
    let len = rgba_len(dst_w, dst_h)?;
    let src = picture.rgba();
    let mut dst = vec![0_u8; len];
    for y in 0..dst_h {
        for x in 0..dst_w {
            let (sx, sy) = turned_source(display, src_w, src_h, x, y)?;
            let from = pixel_at(src_w, sx, sy)?;
            let to = pixel_at(dst_w, x, y)?;
            dst.get_mut(to..to + 4)?
                .copy_from_slice(src.get(from..from + 4)?);
        }
    }
    CpuBytes::new(dst_w, dst_h, dst).ok()
}

fn turned_source(
    display: DisplayQuarter,
    src_w: u32,
    src_h: u32,
    x: u32,
    y: u32,
) -> Option<(u32, u32)> {
    match display {
        DisplayQuarter::Zero => Some((x, y)),
        DisplayQuarter::Clockwise90 => Some((y, src_h.checked_sub(x)?.checked_sub(1)?)),
        DisplayQuarter::Half => Some((
            src_w.checked_sub(x)?.checked_sub(1)?,
            src_h.checked_sub(y)?.checked_sub(1)?,
        )),
        DisplayQuarter::Clockwise270 => Some((src_w.checked_sub(y)?.checked_sub(1)?, x)),
    }
}

fn pixel_at(width: u32, x: u32, y: u32) -> Option<usize> {
    let stride = usize::try_from(width).ok()?.checked_mul(4)?;
    usize::try_from(y)
        .ok()?
        .checked_mul(stride)?
        .checked_add(usize::try_from(x).ok()?.checked_mul(4)?)
}

fn place(canvas_w: u32, canvas_h: u32, picture: CpuBytes, transform: PictureTransform) -> Sample {
    let src_w = picture.width();
    let src_h = picture.height();
    let Some((draw_w, draw_h)) = transform.drawn_size((src_w, src_h), (canvas_w, canvas_h)) else {
        return Sample::Miss;
    };
    if (src_w, src_h) == (canvas_w, canvas_h) && (draw_w, draw_h) == (canvas_w, canvas_h) {
        return Sample::Ready(Picture::Cpu(picture));
    }
    let Some(pixels) = crate::sample::scale_placed(src_w, src_h, picture.rgba(), draw_w, draw_h)
    else {
        return Sample::Miss;
    };
    let Some(canvas) = stamp(canvas_w, canvas_h, draw_w, draw_h, &pixels) else {
        return Sample::Miss;
    };
    match CpuBytes::new(canvas_w, canvas_h, canvas) {
        Ok(bytes) => Sample::Ready(Picture::Cpu(bytes)),
        Err(_) => Sample::Miss,
    }
}

fn fade(sample: Sample, opacity: u8) -> Sample {
    let Sample::Ready(Picture::Cpu(bytes)) = sample else {
        return sample;
    };
    if opacity == 255 {
        return Sample::Ready(Picture::Cpu(bytes));
    }
    let mut rgba = bytes.rgba().to_vec();
    for pixel in rgba.chunks_mut(4) {
        for channel in pixel {
            *channel = mix_channel(*channel, opacity);
        }
    }
    match CpuBytes::new(bytes.width(), bytes.height(), rgba) {
        Ok(bytes) => Sample::Ready(Picture::Cpu(bytes)),
        Err(_) => Sample::Miss,
    }
}

pub(crate) fn mix_channel(channel: u8, opacity: u8) -> u8 {
    let mixed = u16::from(channel) * u16::from(opacity) + 127;
    u8::try_from(mixed / 255).unwrap_or(0)
}

/// `picture` drawn on a clear canvas through `map`, canvas to picture, as
/// the layer shader draws it: a canvas pixel whose point is off the
/// picture or behind the camera stays clear.
pub(crate) fn sample_projective(
    canvas_w: u32,
    canvas_h: u32,
    picture: &CpuBytes,
    map: Projective,
    opacity: u8,
) -> Sample {
    sample_projective_over(canvas_w, canvas_h, picture, map, opacity, false)
}

/// [`sample_projective`], looking at every canvas pixel with `whole` and
/// else only at those [`drawn_bounds`] leaves.
fn sample_projective_over(
    canvas_w: u32,
    canvas_h: u32,
    picture: &CpuBytes,
    map: Projective,
    opacity: u8,
    whole: bool,
) -> Sample {
    let (src_w, src_h) = (picture.width(), picture.height());
    let Some(canvas_len) = rgba_len(canvas_w, canvas_h) else {
        return Sample::Miss;
    };
    let mut canvas = vec![0_u8; canvas_len];
    let src = picture.rgba();
    let (pw, ph) = (f64::from(src_w), f64::from(src_h));
    let mut wrote = false;
    let ([x0, x1], [y0, y1]) = drawn_bounds(map, (pw, ph), (canvas_w, canvas_h))
        .filter(|_| !whole)
        .unwrap_or(([0, canvas_w], [0, canvas_h]));
    for y in y0..y1 {
        for x in x0..x1 {
            let (px, py) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
            let Some((u, v)) = map.apply(px, py) else {
                continue;
            };
            if !((0.0..pw).contains(&u) && (0.0..ph).contains(&v)) {
                continue;
            }
            let Some((across, down)) = map.slopes(px, py) else {
                continue;
            };
            let step = (across.0.hypot(down.0)).max(across.1.hypot(down.1));
            let Some(pixel) =
                crate::sample::footprint(src, src_w, src_h, (u, v), across, down, step)
            else {
                continue;
            };
            let Some(dest) = canvas_slot(&mut canvas, canvas_w, x, y) else {
                continue;
            };
            for (slot, channel) in dest.iter_mut().zip(pixel) {
                *slot = mix_channel(channel, opacity);
            }
            wrote = true;
        }
    }
    if !wrote {
        return Sample::Miss;
    }
    match CpuBytes::new(canvas_w, canvas_h, canvas) {
        Ok(bytes) => Sample::Ready(Picture::Cpu(bytes)),
        Err(_) => Sample::Miss,
    }
}

/// The canvas columns and rows, each `[from, to)`, that can hold any of a
/// picture `size` wide and tall drawn through `map` (canvas to picture):
/// round its four corners on the canvas, a pixel more each way. `None`
/// when a corner is at or behind the camera, where the picture reaches
/// out without end and the whole canvas is looked at.
fn drawn_bounds(
    map: Projective,
    size: (f64, f64),
    canvas: (u32, u32),
) -> Option<([u32; 2], [u32; 2])> {
    let [a, b, c, d, e, f, g, h, i] = map.0;
    // Picture to canvas: the adjugate, a multiple of the inverse by the
    // determinant, so a point in front has its weight the determinant's
    // sign.
    let to = [
        e * i - f * h,
        c * h - b * i,
        b * f - c * e,
        f * g - d * i,
        a * i - c * g,
        c * d - a * f,
        d * h - e * g,
        b * g - a * h,
        a * e - b * d,
    ];
    let det = a * to[0] + b * to[3] + c * to[6];
    if !det.is_finite() || det == 0.0 {
        return None;
    }
    let mut low = [f64::INFINITY; 2];
    let mut high = [f64::NEG_INFINITY; 2];
    for (u, v) in [(0.0, 0.0), (size.0, 0.0), (0.0, size.1), (size.0, size.1)] {
        let weight = to[6] * u + to[7] * v + to[8];
        let ahead = weight * det > 0.0;
        if !ahead {
            return None;
        }
        let x = (to[0] * u + to[1] * v + to[2]) / weight;
        let y = (to[3] * u + to[4] * v + to[5]) / weight;
        if !(x.is_finite() && y.is_finite()) {
            return None;
        }
        low = [low[0].min(x), low[1].min(y)];
        high = [high[0].max(x), high[1].max(y)];
    }
    let span = |low: f64, high: f64, most: u32| {
        let most = f64::from(most);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let span = [
            (low.floor() - 1.0).clamp(0.0, most) as u32,
            (high.ceil() + 1.0).clamp(0.0, most) as u32,
        ];
        span
    };
    Some((
        span(low[0], high[0], canvas.0),
        span(low[1], high[1], canvas.1),
    ))
}

fn sample_transformed(
    canvas_w: u32,
    canvas_h: u32,
    picture: &CpuBytes,
    transform: PictureTransform,
) -> Sample {
    let src_w = picture.width();
    let src_h = picture.height();
    let Some((fitted_w, fitted_h)) = transform.drawn_size((src_w, src_h), (canvas_w, canvas_h))
    else {
        return Sample::Miss;
    };
    let pivot = transform.pivot_in((f64::from(fitted_w), f64::from(fitted_h)));
    let draw = Draw {
        src_w,
        src_h,
        fitted_w: f64::from(fitted_w),
        fitted_h: f64::from(fitted_h),
        center_x: f64::from(canvas_w) / 2.0 + transform.dx + pivot.0,
        center_y: f64::from(canvas_h) / 2.0 - transform.dy - pivot.1,
        pivot,
        transform,
    };
    if draw.drawn_w() <= 0.0 || draw.drawn_h() <= 0.0 {
        return Sample::Miss;
    }
    let Some(canvas_len) = rgba_len(canvas_w, canvas_h) else {
        return Sample::Miss;
    };
    let mut canvas = vec![0_u8; canvas_len];
    let Some((x0, x1, y0, y1)) = cover_box(&draw, canvas_w, canvas_h) else {
        return Sample::Miss;
    };
    let src = picture.rgba();
    // Picture pixels to one canvas pixel along the coarser axis: the
    // picture is read smoother the larger it is drawn.
    let step = (f64::from(src_w) / (draw.fitted_w * draw.transform.scale_x))
        .max(f64::from(src_h) / (draw.fitted_h * draw.transform.scale_y));
    let (across, down) = draw.slopes();
    let mut wrote = false;
    for y in y0..y1 {
        for x in x0..x1 {
            let Some((u, v)) = source_point(x, y, &draw) else {
                continue;
            };
            let Some(pixel) =
                crate::sample::footprint(src, src_w, src_h, (u, v), across, down, step)
            else {
                continue;
            };
            let Some(dest) = canvas_slot(&mut canvas, canvas_w, x, y) else {
                continue;
            };
            dest[0] = mix_channel(pixel[0], draw.transform.opacity);
            dest[1] = mix_channel(pixel[1], draw.transform.opacity);
            dest[2] = mix_channel(pixel[2], draw.transform.opacity);
            dest[3] = mix_channel(pixel[3], draw.transform.opacity);
            wrote = true;
        }
    }
    if !wrote {
        return Sample::Miss;
    }
    match CpuBytes::new(canvas_w, canvas_h, canvas) {
        Ok(bytes) => Sample::Ready(Picture::Cpu(bytes)),
        Err(_) => Sample::Miss,
    }
}

struct Draw {
    src_w: u32,
    src_h: u32,
    fitted_w: f64,
    fitted_h: f64,
    /// Where the pivot sits on the canvas: the picture turns about it.
    center_x: f64,
    center_y: f64,
    /// The pivot in fitted pixels from the picture's middle, right and up.
    pivot: (f64, f64),
    transform: PictureTransform,
}

impl Draw {
    /// How far the picture point moves for one canvas pixel right and one
    /// down, as [`source_point`] maps them.
    fn slopes(&self) -> ((f64, f64), (f64, f64)) {
        let t = self.transform;
        let flip = |on: bool| if on { -1.0 } else { 1.0 };
        let ku = flip(t.flip_h) * f64::from(self.src_w) / self.fitted_w / t.scale_x;
        let kv = flip(t.flip_v) * f64::from(self.src_h) / self.fitted_h / t.scale_y;
        ((ku * t.cos, kv * t.sin), (-ku * t.sin, kv * t.cos))
    }

    fn drawn_w(&self) -> f64 {
        self.fitted_w * self.transform.scale_x
    }

    fn drawn_h(&self) -> f64 {
        self.fitted_h * self.transform.scale_y
    }
}

fn cover_box(draw: &Draw, canvas_w: u32, canvas_h: u32) -> Option<(u32, u32, u32, u32)> {
    let half_w = draw.drawn_w() / 2.0;
    let half_h = draw.drawn_h() / 2.0;
    // Each corner from the pivot, at the size drawn.
    let (px, py) = (
        draw.pivot.0 * draw.transform.scale_x,
        draw.pivot.1 * draw.transform.scale_y,
    );
    let corners = [
        (half_w - px, half_h - py),
        (half_w - px, -half_h - py),
        (-half_w - px, half_h - py),
        (-half_w - px, -half_h - py),
    ];
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for (x, y) in corners {
        let rotated_x = x * draw.transform.cos - y * draw.transform.sin;
        let rotated_y = x * draw.transform.sin + y * draw.transform.cos;
        let canvas_x = draw.center_x + rotated_x;
        let canvas_y = draw.center_y - rotated_y;
        min_x = min_x.min(canvas_x);
        max_x = max_x.max(canvas_x);
        min_y = min_y.min(canvas_y);
        max_y = max_y.max(canvas_y);
    }
    let x0 = axis_bound(min_x.floor(), canvas_w)?;
    let y0 = axis_bound(min_y.floor(), canvas_h)?;
    let x1 = axis_bound(max_x.ceil(), canvas_w)?;
    let y1 = axis_bound(max_y.ceil(), canvas_h)?;
    if x0 >= x1 || y0 >= y1 {
        None
    } else {
        Some((x0, x1, y0, y1))
    }
}

fn axis_bound(value: f64, limit: u32) -> Option<u32> {
    if !value.is_finite() {
        return None;
    }
    if value <= 0.0 {
        return Some(0);
    }
    if value >= f64::from(limit) {
        return Some(limit);
    }
    u32::try_from(value as u64).ok()
}

/// The continuous point of the picture under canvas pixel `(x, y)`, or none
/// outside the drawn box.
fn source_point(x: u32, y: u32, draw: &Draw) -> Option<(f64, f64)> {
    let rel_x = f64::from(x) + 0.5 - draw.center_x;
    let rel_y = f64::from(y) + 0.5 - draw.center_y;
    let up_y = -rel_y;
    let local_x = draw.pivot.0
        + (rel_x * draw.transform.cos + up_y * draw.transform.sin) / draw.transform.scale_x;
    let local_y = draw.pivot.1
        + (-rel_x * draw.transform.sin + up_y * draw.transform.cos) / draw.transform.scale_y;
    let half_w = draw.fitted_w / 2.0;
    let half_h = draw.fitted_h / 2.0;
    // The covered span is half-open on the right and on the bottom, matching
    // the integer center used when the clip is identity.
    if local_x < -half_w || local_x >= half_w || local_y <= -half_h || local_y > half_h {
        return None;
    }
    let (src_w, src_h) = (f64::from(draw.src_w), f64::from(draw.src_h));
    let mut u = (local_x + half_w) / draw.fitted_w * src_w;
    let mut v = (half_h - local_y) / draw.fitted_h * src_h;
    if draw.transform.flip_h {
        u = src_w - u;
    }
    if draw.transform.flip_v {
        v = src_h - v;
    }
    Some((u, v))
}

fn floor_index(value: f64, limit: u32) -> Option<u32> {
    if !value.is_finite() || value < 0.0 || value >= f64::from(limit) {
        return None;
    }
    u32::try_from(value as u64).ok()
}

fn src_pixel(src: &[u8], src_w: u32, x: u32, y: u32) -> Option<[u8; 4]> {
    let stride = usize::try_from(src_w).ok()?.checked_mul(4)?;
    let index = usize::try_from(y)
        .ok()?
        .checked_mul(stride)?
        .checked_add(usize::try_from(x).ok()?.checked_mul(4)?)?;
    let pixel = src.get(index..index + 4)?;
    Some([pixel[0], pixel[1], pixel[2], pixel[3]])
}

fn canvas_slot(canvas: &mut [u8], canvas_w: u32, x: u32, y: u32) -> Option<&mut [u8]> {
    let stride = usize::try_from(canvas_w).ok()?.checked_mul(4)?;
    let index = usize::try_from(y)
        .ok()?
        .checked_mul(stride)?
        .checked_add(usize::try_from(x).ok()?.checked_mul(4)?)?;
    canvas.get_mut(index..index + 4)
}

/// The size a `src_w` by `src_h` picture is drawn to fit inside the canvas,
/// keeping its shape.
///
/// A picture within a hair of the canvas's own shape fills it: a photo a
/// pixel or two off, or a fill's crop, whose size is rounded to whole
/// pixels, would else stop a pixel short and leave a thin line of what is
/// behind it down one edge. See [`reaches`].
fn contain_size(src_w: u32, src_h: u32, canvas_w: u32, canvas_h: u32) -> Option<(u32, u32)> {
    if src_w == 0 || src_h == 0 || canvas_w == 0 || canvas_h == 0 {
        return None;
    }
    let by_width = u64::from(canvas_w).checked_mul(u64::from(src_h))?;
    let by_height = u64::from(canvas_h).checked_mul(u64::from(src_w))?;
    if by_width <= by_height {
        let draw_h = by_width.checked_div(u64::from(src_w))?;
        let draw_h = u32::try_from(draw_h).ok()?.clamp(1, canvas_h);
        Some((canvas_w, reaches(draw_h, src_h, canvas_h)))
    } else {
        let draw_w = by_height.checked_div(u64::from(src_h))?;
        let draw_w = u32::try_from(draw_w).ok()?.clamp(1, canvas_w);
        Some((reaches(draw_w, src_w, canvas_w), canvas_h))
    }
}

/// `drawn`, an edge a `source`-pixel side is fitted to, or the whole
/// `canvas` edge when it all but reaches it: short by no more than one
/// canvas pixel at each end, or by one of the picture's own pixels, and
/// never by more than a hundredth of the edge, so nothing is seen to
/// stretch.
fn reaches(drawn: u32, source: u32, canvas: u32) -> u32 {
    let short = canvas.saturating_sub(drawn);
    let own_pixel = canvas.div_ceil(source.max(1));
    if short <= own_pixel.max(2).min(canvas / 100) {
        canvas
    } else {
        drawn
    }
}

fn stamp(canvas_w: u32, canvas_h: u32, draw_w: u32, draw_h: u32, pixels: &[u8]) -> Option<Vec<u8>> {
    if draw_w > canvas_w || draw_h > canvas_h || pixels.len() != rgba_len(draw_w, draw_h)? {
        return None;
    }
    let mut canvas = vec![0_u8; rgba_len(canvas_w, canvas_h)?];
    let x0 = canvas_w - draw_w;
    let y0 = canvas_h - draw_h;
    let x0 = x0 / 2;
    let y0 = y0 / 2;
    let canvas_stride = usize::try_from(canvas_w).ok()?.checked_mul(4)?;
    let draw_stride = usize::try_from(draw_w).ok()?.checked_mul(4)?;
    for row in 0..draw_h {
        let y = usize::try_from(y0.checked_add(row)?).ok()?;
        let dest = y
            .checked_mul(canvas_stride)?
            .checked_add(usize::try_from(x0).ok()?.checked_mul(4)?)?;
        let src_at = usize::try_from(row).ok()?.checked_mul(draw_stride)?;
        canvas
            .get_mut(dest..dest + draw_stride)?
            .copy_from_slice(pixels.get(src_at..src_at + draw_stride)?);
    }
    Some(canvas)
}

#[cfg(test)]
mod model_tests;

#[cfg(test)]
mod text_tests;

#[cfg(test)]
mod tests {
    use cutlass_codec::access::{ColorMatrix, ColorPrimaries, ColorRange, PixelFormat, Transfer};
    use cutlass_engine::DecodedFrame;

    fn coded(pixel: PixelFormat, matrix: ColorMatrix, range: ColorRange) -> DecodedFrame {
        DecodedFrame::Coded {
            width: 2,
            height: 2,
            pixel,
            primaries: ColorPrimaries::Bt709,
            transfer: Transfer::Bt709,
            matrix,
            range,
            bytes: vec![0; 6].into(),
        }
    }

    /// A platform surface standing for a 2x2 4:2:0 picture.
    #[derive(Debug)]
    struct HeldSurface;

    impl cutlass_decode::PictureSurface for HeldSurface {
        fn yuv420p(&self) -> Result<Arc<Vec<u8>>, cutlass_codec::access::CodecError> {
            Ok(Arc::new(vec![16, 16, 16, 16, 128, 128]))
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn a_surface_keeps_its_matrix_and_range_on_the_gpu_and_the_cpu() {
        use cutlass_color::Matrix;
        let surface = DecodedFrame::Surface {
            width: 2,
            height: 2,
            primaries: ColorPrimaries::Bt601,
            transfer: Transfer::Bt709,
            matrix: ColorMatrix::Bt601,
            range: ColorRange::Full,
            surface: cutlass_decode::Surface::new(Arc::new(HeldSurface)),
        };
        let cpu = surface.on_cpu().expect("copied out").into_owned();
        let DecodedFrame::Coded { matrix, range, .. } = cpu else {
            panic!("not coded");
        };
        assert_eq!((matrix, range), (ColorMatrix::Bt601, ColorRange::Full));
        let gpu = gpu_samples(surface).expect("taken");
        assert_eq!((gpu.matrix, gpu.full_range), (Matrix::Bt601, true));
    }

    #[test]
    fn the_gpu_takes_the_pictures_it_converts_as_the_cpu_does() {
        use cutlass_color::Matrix;
        // 8-bit 4:2:0 in the three matrices the shader has, either range.
        for (matrix, range, want, full) in [
            (
                ColorMatrix::Unspecified,
                ColorRange::Unspecified,
                Matrix::Bt709,
                false,
            ),
            (
                ColorMatrix::Bt709,
                ColorRange::Limited,
                Matrix::Bt709,
                false,
            ),
            (ColorMatrix::Bt709, ColorRange::Studio, Matrix::Bt709, false),
            (ColorMatrix::Bt709, ColorRange::Full, Matrix::Bt709, true),
            (
                ColorMatrix::Bt601,
                ColorRange::Limited,
                Matrix::Bt601,
                false,
            ),
            (ColorMatrix::Bt2020, ColorRange::Full, Matrix::Bt2020, true),
        ] {
            let gpu = gpu_samples(coded(PixelFormat::Yuv420p, matrix, range)).expect("taken");
            assert_eq!((gpu.matrix, gpu.full_range), (want, full));
            // The tone carries both to the shader.
            let tone =
                yuv_tone(gpu.primaries, gpu.transfer, gpu.matrix, gpu.full_range).expect("tone");
            assert_eq!(tone.full_range, full);
            let shader = match want {
                Matrix::Bt601 => YuvMatrix::Bt601,
                Matrix::Bt2020 => YuvMatrix::Bt2020,
                _ => YuvMatrix::Bt709,
            };
            assert_eq!(tone.matrix, shader);
        }
        // Other depths and chroma layouts go up as they were decoded.
        for (pixel, half_width, half_height, bits) in [
            (PixelFormat::Yuv420p10, true, true, 10),
            (PixelFormat::Yuv420p12, true, true, 12),
            (PixelFormat::Yuv422p, true, false, 8),
            (PixelFormat::Yuv422p10, true, false, 10),
            (PixelFormat::Yuv440p, false, true, 8),
            (PixelFormat::Yuv444p, false, false, 8),
            (PixelFormat::Yuv444p12, false, false, 12),
        ] {
            let frame = coded(pixel, ColorMatrix::Bt2020, ColorRange::Limited);
            let gpu = gpu_samples(frame).expect("taken");
            let YuvSamples::Planar { layout, .. } = gpu.samples else {
                panic!("{pixel:?} is not planar");
            };
            assert_eq!(
                (layout.half_width, layout.half_height, layout.bits),
                (half_width, half_height, bits),
                "{pixel:?}"
            );
            assert_eq!(Some(layout.chroma(6, 4)), pixel.chroma_wh(6, 4));
        }
        // A matrix the shader has no weights for, and GBR planes: the CPU
        // conversion draws those.
        for (pixel, matrix, range) in [
            (
                PixelFormat::Yuv420p,
                ColorMatrix::Ycgco,
                ColorRange::Limited,
            ),
            (
                PixelFormat::Yuv420p,
                ColorMatrix::Identity,
                ColorRange::Full,
            ),
            (
                PixelFormat::Yuv444p10,
                ColorMatrix::Ycgco,
                ColorRange::Limited,
            ),
            (PixelFormat::Gbrp, ColorMatrix::Identity, ColorRange::Full),
        ] {
            assert!(
                gpu_samples(coded(pixel, matrix, range)).is_none(),
                "{pixel:?}"
            );
        }
    }

    use cutlass_model::{
        CommonKeyframe, CommonKeyframeGroup, Crop, Flip, Point, Segment, TimeRange,
    };

    use super::*;

    fn solid(width: u32, height: u32, pixel: [u8; 4]) -> CpuBytes {
        let mut rgba = Vec::new();
        for _ in 0..width * height {
            rgba.extend(pixel);
        }
        CpuBytes::new(width, height, rgba).unwrap()
    }

    #[test]
    fn a_matching_canvas_keeps_the_decoded_bytes() {
        let picture = solid(2, 1, [9, 8, 7, 6]);
        let Sample::Ready(Picture::Cpu(bytes)) = place(2, 1, picture, identity(2, 1)) else {
            panic!("ready");
        };
        assert_eq!(bytes.rgba(), &[9, 8, 7, 6, 9, 8, 7, 6]);
    }

    #[test]
    fn a_smaller_picture_is_scaled_up_to_fit() {
        let picture = solid(1, 1, [1, 2, 3, 4]);
        let Sample::Ready(Picture::Cpu(bytes)) = place(3, 3, picture, identity(3, 3)) else {
            panic!("ready");
        };
        assert!(bytes.rgba().chunks(4).all(|pixel| pixel == [1, 2, 3, 4]));

        let wide = solid(2, 1, [5, 6, 7, 8]);
        let Sample::Ready(Picture::Cpu(bytes)) = place(4, 4, wide, identity(4, 4)) else {
            panic!("ready");
        };
        let rgba = bytes.rgba();
        // 2x1 fits 4x2, centered on rows 1 and 2.
        assert_eq!(&rgba[0..4], &[0, 0, 0, 0]);
        assert!(rgba[16..48].chunks(4).all(|pixel| pixel == [5, 6, 7, 8]));
        assert_eq!(&rgba[48..52], &[0, 0, 0, 0]);
    }

    #[test]
    fn a_larger_picture_is_scaled_down_to_fit() {
        let mut rgba = Vec::new();
        for pixel in [1_u8, 2, 3, 4, 5, 6, 7, 8] {
            rgba.extend([pixel, 0, 0, 255]);
        }
        let picture = CpuBytes::new(4, 2, rgba).unwrap();
        let Sample::Ready(Picture::Cpu(bytes)) = place(2, 2, picture, identity(2, 2)) else {
            panic!("ready");
        };
        let rgba = bytes.rgba();
        // Each output pixel averages a 2x2 block: 3.5 and 5.5, rounded.
        assert_eq!(&rgba[0..8], &[4, 0, 0, 255, 6, 0, 0, 255]);
        assert_eq!(&rgba[8..16], &[0, 0, 0, 0, 0, 0, 0, 0]);
    }

    fn transform_of(
        clip: Clip,
        uniform: UniformScale,
        width: u32,
        height: u32,
    ) -> PictureTransform {
        picture_transform(&clip, &uniform, width, height, None).expect("transform")
    }

    fn identity(width: u32, height: u32) -> PictureTransform {
        transform_of(Clip::default(), UniformScale::default(), width, height)
    }

    fn paint(
        width: u32,
        height: u32,
        picture: CpuBytes,
        clip: Clip,
        uniform: UniformScale,
    ) -> Vec<u8> {
        let transform = transform_of(clip, uniform, width, height);
        let Sample::Ready(Picture::Cpu(bytes)) =
            place_with(width, height, picture, transform, DisplayQuarter::Zero)
        else {
            panic!("ready");
        };
        bytes.into_rgba()
    }

    #[test]
    fn a_default_clip_matches_the_untransformed_placement() {
        let picture = solid(1, 1, [1, 2, 3, 4]);
        let clip = Clip::default();
        let uniform = UniformScale::default();
        let transform = transform_of(clip, uniform, 3, 3);
        assert!(transform.geometry_identity);
        let Sample::Ready(Picture::Cpu(bytes)) =
            place_with(3, 3, picture, transform, DisplayQuarter::Zero)
        else {
            panic!("ready");
        };
        assert_eq!(&bytes.rgba()[16..20], &[1, 2, 3, 4]);
    }

    #[test]
    fn opacity_scales_premultiplied_channels_and_zero_draws_nothing() {
        let clip = Clip {
            alpha: 0.5,
            ..Clip::default()
        };
        let rgba = paint(
            1,
            1,
            solid(1, 1, [200, 0, 0, 255]),
            clip,
            UniformScale::default(),
        );
        assert_eq!(rgba, vec![100, 0, 0, 128]);

        let clear = Clip {
            alpha: 0.0,
            ..Clip::default()
        };
        let transform = transform_of(clear, UniformScale::default(), 1, 1);
        assert!(matches!(
            place_with(
                1,
                1,
                solid(1, 1, [1, 2, 3, 4]),
                transform,
                DisplayQuarter::Zero,
            ),
            Sample::Miss
        ));
    }

    #[test]
    fn flip_scale_and_translation_move_the_source_pixels() {
        let flip = Clip {
            flip: Flip {
                horizontal: true,
                ..Flip::default()
            },
            ..Clip::default()
        };
        let row = CpuBytes::new(2, 1, vec![1, 0, 0, 255, 2, 0, 0, 255]).unwrap();
        assert_eq!(
            &paint(2, 1, row, flip, UniformScale::default())[..8],
            &[2, 0, 0, 255, 1, 0, 0, 255]
        );

        let wide = Clip {
            scale: Point::new(3.0, 1.0),
            ..Clip::default()
        };
        let separate = UniformScale {
            on: false,
            ..UniformScale::default()
        };
        let scaled = paint(3, 1, solid(1, 1, [4, 0, 0, 255]), wide, separate);
        assert_eq!(scaled, vec![4, 0, 0, 255, 4, 0, 0, 255, 4, 0, 0, 255]);

        let shift = Clip {
            transform: Point::new(1.0, 0.0),
            ..Clip::default()
        };
        let moved = paint(
            4,
            1,
            solid(1, 1, [9, 0, 0, 255]),
            shift,
            UniformScale::default(),
        );
        assert_eq!(&moved[0..12], &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(&moved[12..16], &[9, 0, 0, 255]);

        let up = Clip {
            transform: Point::new(0.0, 0.5),
            ..Clip::default()
        };
        let raised = paint(
            1,
            4,
            solid(1, 1, [8, 0, 0, 255]),
            up,
            UniformScale::default(),
        );
        assert_eq!(&raised[0..4], &[8, 0, 0, 255]);
        assert!(raised[4..].iter().all(|byte| *byte == 0));
    }

    #[test]
    fn a_quarter_turn_puts_the_right_pixel_on_top() {
        let clip = Clip {
            rotation: 90.0,
            ..Clip::default()
        };
        let picture = CpuBytes::new(3, 1, vec![1, 0, 0, 255, 2, 0, 0, 255, 3, 0, 0, 255]).unwrap();
        let rgba = paint(3, 3, picture, clip, UniformScale::default());
        let column = [rgba[4], rgba[16], rgba[28]];
        assert_eq!(column, [3, 2, 1]);
        assert_eq!(rgba[0], 0);
        assert_eq!(rgba[8], 0);
    }

    #[test]
    fn uniform_scale_drives_both_axes_and_a_negative_scale_flips() {
        let clip = Clip {
            scale: Point::new(9.0, 1.0),
            ..Clip::default()
        };
        let uniform = UniformScale::default();
        let doubled = UniformScale {
            value: 3.0,
            ..UniformScale::default()
        };
        let wide = paint(3, 1, solid(1, 1, [4, 0, 0, 255]), clip.clone(), doubled);
        assert_eq!(wide, vec![4, 0, 0, 255, 4, 0, 0, 255, 4, 0, 0, 255]);
        let ignored = transform_of(clip, uniform, 3, 1);
        assert_eq!(ignored.scale_x, 1.0);

        let negative = Clip {
            scale: Point::new(-1.0, 1.0),
            ..Clip::default()
        };
        let separate = UniformScale {
            on: false,
            ..UniformScale::default()
        };
        let row = CpuBytes::new(2, 1, vec![1, 0, 0, 255, 2, 0, 0, 255]).unwrap();
        assert_eq!(
            &paint(2, 1, row, negative, separate)[..8],
            &[2, 0, 0, 255, 1, 0, 0, 255]
        );
    }

    #[test]
    fn an_angle_that_is_not_a_quarter_turn_keeps_the_center_pixel() {
        let clip = Clip {
            rotation: 45.0,
            ..Clip::default()
        };
        // A third of the fitted picture keeps it one pixel wide.
        let third = UniformScale {
            value: 1.0 / 3.0,
            ..UniformScale::default()
        };
        let rgba = paint(3, 3, solid(1, 1, [6, 0, 0, 255]), clip, third);
        assert_eq!(&rgba[16..20], &[6, 0, 0, 255]);
        assert_eq!(&rgba[0..4], &[0, 0, 0, 0]);
    }

    /// The canvas pixels of an 8 by 8 frame the clip covers, as (x, y).
    fn covered(clip: Clip, uniform: UniformScale) -> Vec<(u32, u32)> {
        let rgba = paint(8, 8, solid(8, 8, [9, 0, 0, 255]), clip, uniform);
        let mut hit = Vec::new();
        for y in 0..8 {
            for x in 0..8 {
                if rgba[((y * 8 + x) * 4 + 3) as usize] > 0 {
                    hit.push((x, y));
                }
            }
        }
        hit
    }

    fn square(x: std::ops::Range<u32>, y: std::ops::Range<u32>) -> Vec<(u32, u32)> {
        y.flat_map(|y| x.clone().map(move |x| (x, y))).collect()
    }

    #[test]
    fn a_clip_is_sized_and_turned_about_its_pivot() {
        let quarter = UniformScale {
            value: 0.25,
            ..UniformScale::default()
        };
        // The picture fills the frame, moved two pixels right and two up,
        // so its lower left corner is at (2, 6).
        let moved = Clip {
            transform: Point::new(0.5, 0.5),
            ..Clip::default()
        };
        // About its middle, a quarter of its size sits around (6, 2).
        assert_eq!(covered(moved.clone(), quarter.clone()), square(5..7, 1..3));
        // About its lower left corner, the corner stays and the picture
        // shrinks into it.
        let cornered = Clip {
            pivot: Point::new(-1.0, -1.0),
            ..moved.clone()
        };
        assert_eq!(
            covered(cornered.clone(), quarter.clone()),
            square(2..4, 4..6)
        );
        // Turned a quarter counterclockwise about that corner, it swings
        // to the corner's left.
        let swung = Clip {
            rotation: 90.0,
            ..cornered.clone()
        };
        assert_eq!(covered(swung, quarter.clone()), square(0..2, 4..6));
        // A pivot does not move a picture that is neither turned nor sized.
        assert_eq!(
            paint(
                8,
                8,
                solid(8, 8, [9, 0, 0, 255]),
                Clip {
                    scale: Point::new(1.0, 1.0),
                    ..cornered.clone()
                },
                UniformScale::default()
            ),
            paint(
                8,
                8,
                solid(8, 8, [9, 0, 0, 255]),
                moved,
                UniformScale::default()
            )
        );
        // A pivot that is not a number draws nothing, as a bad scale does.
        let broken = Clip {
            pivot: Point::new(f64::NAN, 0.0),
            ..Clip::default()
        };
        assert!(picture_transform(&broken, &UniformScale::default(), 8, 8, None).is_none());
    }

    /// A clip whose space is on, with depth and tilt as given.
    fn in_space(z: f64, rotation_x: f64, rotation_y: f64) -> Clip {
        let mut clip = Clip {
            rotation: 25.0,
            transform: Point::new(0.2, -0.3),
            pivot: Point::new(0.4, -0.5),
            flip: Flip {
                horizontal: true,
                ..Flip::default()
            },
            ..Clip::default()
        };
        clip.space.on = true;
        clip.space.z = z;
        clip.space.rotation_x = rotation_x;
        clip.space.rotation_y = rotation_y;
        clip
    }

    /// A card that hides its back is left out while the camera sees its
    /// back, and drawn as before while it sees its front.
    #[test]
    fn a_card_that_hides_its_back_is_not_drawn_from_behind() {
        let (canvas, picture) = ((160_u32, 90_u32), (64_u32, 48_u32));
        let uniform = UniformScale::default();
        let placed = |turn: f64, tilt: f64, hide: bool| {
            let mut clip = in_space(0.2, tilt, turn);
            clip.space.hide_back = hide;
            let transform = transform_of(clip, uniform.clone(), canvas.0, canvas.1);
            gpu_place(transform, picture, canvas)
        };
        for (turn, tilt) in [
            (150.0, 0.0),
            (0.0, 120.0),
            (-120.0, 0.0),
            (180.0, 180.0 + 150.0),
        ] {
            assert!(placed(turn, tilt, false).is_some(), "{turn} {tilt}: shown");
            assert!(placed(turn, tilt, true).is_none(), "{turn} {tilt}: hidden");
        }
        for (turn, tilt) in [(30.0, 0.0), (0.0, -60.0), (180.0, 180.0)] {
            assert_eq!(
                placed(turn, tilt, true),
                placed(turn, tilt, false),
                "{turn} {tilt}"
            );
        }
    }

    /// A card turned about a point behind it is drawn where a card at
    /// the place the turn swings it to, turned the same about its own
    /// pivot, is: as a carousel's card goes round.
    #[test]
    fn a_card_turned_about_a_point_off_it_is_drawn_where_the_turn_swings_it() {
        let (canvas, picture) = ((160_u32, 90_u32), (64_u32, 48_u32));
        let uniform = UniformScale::default();
        let mut round = in_space(0.5, 30.0, 60.0);
        round.space.pivot_z = -0.5;
        let swing = round.space.swing();
        let mut placed = in_space(0.5 + swing[2], 30.0, 60.0);
        placed.transform.x += swing[0];
        // Up is in half canvas heights, the swing in half widths.
        placed.transform.y += swing[1] * 160.0 / 90.0;
        let seen = |clip: Clip| {
            let transform = transform_of(clip, uniform.clone(), canvas.0, canvas.1);
            gpu_place(transform, picture, canvas).expect("placed")
        };
        let (a, b) = (seen(round), seen(placed));
        for (x, y) in [(3.5, 4.5), (80.5, 45.5), (150.5, 70.5)] {
            let (au, av) = a.apply(x, y).expect("in front");
            let (bu, bv) = b.apply(x, y).expect("in front");
            assert!((au - bu).abs() < 1e-6 && (av - bv).abs() < 1e-6, "{x},{y}");
        }
        assert!(swing[0] > 0.1, "the turn moved it: {swing:?}");
    }

    /// Looking only where a card's corners land draws what looking at
    /// every pixel does: tipped, turned, rolled, far, and reaching past
    /// the camera.
    #[test]
    fn a_card_in_3d_drawn_within_its_corners_is_drawn_whole() {
        let canvas = (96_u32, 54_u32);
        let rgba: Vec<u8> = (0..40 * 30 * 4).map(|i| (i * 7 % 251) as u8).collect();
        let picture = CpuBytes::new(40, 30, rgba).unwrap();
        let mut bounded_some = false;
        for (z, tilt, turn, roll) in [
            (0.3, 0.0, 0.0, 0.0),
            (-0.8, 35.0, -50.0, 12.0),
            (-4.0, 0.0, 20.0, 0.0),
            (2.5, 70.0, 0.0, 0.0),
            (2.7, 0.0, 80.0, 30.0),
        ] {
            let mut clip = in_space(z, tilt, turn);
            clip.rotation = roll;
            let transform = transform_of(clip, UniformScale::default(), canvas.0, canvas.1);
            let size = (picture.width(), picture.height());
            let Some(map) = gpu_place(transform, size, canvas) else {
                continue;
            };
            bounded_some |= drawn_bounds(map, (40.0, 30.0), canvas)
                .is_some_and(|(x, y)| x != [0, 96] || y != [0, 54]);
            let draw =
                |whole| match sample_projective_over(canvas.0, canvas.1, &picture, map, 255, whole)
                {
                    Sample::Ready(Picture::Cpu(bytes)) => Some(bytes.rgba().to_vec()),
                    _ => None,
                };
            assert_eq!(draw(false), draw(true), "{z} {tilt} {turn} {roll}");
        }
        assert!(
            bounded_some,
            "some card was looked at only within its corners"
        );
    }

    /// The camera's stretch is its magnification where the card is: none
    /// for a flat clip, two halfway to the camera, a half as far again
    /// behind the canvas, and more than one at the near edge of a card
    /// tipped back.
    #[test]
    fn the_camera_stretch_is_how_large_it_shows_a_cards_pixels() {
        let canvas = (160_u32, 90_u32);
        let base = (40_u32, 20_u32);
        let card = |z: f64, tilt: f64| {
            let mut clip = Clip::default();
            clip.space.on = true;
            clip.space.z = z;
            clip.space.rotation_x = tilt;
            transform_of(clip, UniformScale::default(), canvas.0, canvas.1).native()
        };
        let flat = transform_of(Clip::default(), UniformScale::default(), 160, 90);
        assert_eq!(camera_stretch(flat.native(), base, canvas), None);
        let stretch = |z, tilt| camera_stretch(card(z, tilt), base, canvas).unwrap();
        // The default camera stands 50/36 canvas widths, so 100/36 half
        // widths, off.
        assert!((stretch(50.0 / 36.0, 0.0) - 2.0).abs() < 1e-9);
        assert!((stretch(-100.0 / 36.0, 0.0) - 0.5).abs() < 1e-9);
        assert!(stretch(0.0, 60.0) > 1.0);
        assert_eq!(stretched_density(1.0, Some(2.0), 8.0), 2.0);
        assert_eq!(stretched_density(1.0, Some(1.1), 8.0), 1.25);
        assert_eq!(stretched_density(1.0, Some(20.0), 8.0), 8.0);
        assert_eq!(stretched_density(1.5, Some(0.5), 8.0), 1.5);
        assert_eq!(stretched_density(1.0, None, 8.0), 1.0);
    }

    /// Through the camera, a card at depth 0 with no tilt is exactly the
    /// flat clip: the camera sees the canvas plane pixel for pixel. Turned
    /// all the way round about both lines it is the flat clip again.
    #[test]
    fn a_clip_in_space_at_rest_lands_where_it_would_flat() {
        let uniform = UniformScale {
            value: 0.7,
            ..UniformScale::default()
        };
        let (canvas, picture) = ((160_u32, 90_u32), (64_u32, 48_u32));
        let at_rest = transform_of(in_space(0.0, 0.0, 0.0), uniform.clone(), canvas.0, canvas.1);
        assert!(at_rest.space.is_none(), "drawn flat");
        let flat = flat_place(at_rest, picture, canvas).expect("flat");
        assert_eq!(gpu_place(at_rest, picture, canvas), Some(flat.into()));
        // The camera's own sums, at rest.
        let still = Depth {
            z: 0.0,
            sin_x: 0.0,
            cos_x: 1.0,
            sin_y: 0.0,
            cos_y: 1.0,
            swing: [0.0; 3],
            hide_back: false,
            solid: solid::Solid::default(),
            camera: Camera::of(None, canvas),
            own_lens: None,
        };
        let seen = space_place(at_rest, still, picture, canvas).expect("seen");
        let affine = Projective::from(flat);
        for (x, y) in [(3.5, 4.5), (80.5, 45.5), (150.5, 70.5)] {
            let (u, v) = seen.apply(x, y).expect("in front");
            let (fu, fv) = affine.apply(x, y).expect("flat");
            assert!((u - fu).abs() < 1e-9 && (v - fv).abs() < 1e-9, "{x} {y}");
        }
        let round = transform_of(in_space(0.0, 360.0, -720.0), uniform, canvas.0, canvas.1);
        assert!(round.space.is_none());
    }

    /// Turned about its vertical line a card keeps its pivot where it was,
    /// and its far edge is drawn shorter than its near one; nearer the
    /// camera it is drawn larger.
    #[test]
    fn a_turned_card_keeps_its_pivot_and_shrinks_its_far_edge() {
        let (canvas, picture) = ((320_u32, 180_u32), (64_u32, 64_u32));
        let mut clip = in_space(0.0, 0.0, 50.0);
        clip.rotation = 0.0;
        clip.flip = Flip::default();
        clip.pivot = Point::new(0.0, 0.0);
        clip.transform = Point::new(0.0, 0.0);
        let transform = transform_of(clip.clone(), UniformScale::default(), canvas.0, canvas.1);
        let map = gpu_place(transform, picture, canvas).expect("placed");
        let back = map.inverse().expect("forward");
        // The picture's middle is the canvas middle.
        let (mx, my) = back.apply(32.0, 32.0).expect("middle");
        assert!(
            (mx - 160.0).abs() < 1e-9 && (my - 90.0).abs() < 1e-9,
            "{mx} {my}"
        );
        // Its right edge turned away is shorter on the canvas than its left.
        let edge = |u: f64| {
            let (_, top) = back.apply(u, 0.0).expect("top");
            let (_, bottom) = back.apply(u, 64.0).expect("bottom");
            bottom - top
        };
        assert!(
            edge(64.0) < edge(0.0) * 0.95,
            "{} {}",
            edge(64.0),
            edge(0.0)
        );
        // Nearer the camera, larger.
        let near = |z: f64| {
            let mut clip = clip.clone();
            clip.space.z = z;
            let transform = transform_of(clip, UniformScale::default(), canvas.0, canvas.1);
            let back = gpu_place(transform, picture, canvas)
                .and_then(Projective::inverse)
                .expect("placed");
            let (left, _) = back.apply(0.0, 32.0).expect("left");
            let (right, _) = back.apply(64.0, 32.0).expect("right");
            right - left
        };
        assert!(near(0.5) > near(0.0) && near(0.0) > near(-0.5));
        // Tipped back, its top edge is shorter than its bottom.
        let mut tipped = clip.clone();
        tipped.space.rotation_y = 0.0;
        tipped.space.rotation_x = 50.0;
        let transform = transform_of(tipped, UniformScale::default(), canvas.0, canvas.1);
        let back = gpu_place(transform, picture, canvas)
            .and_then(Projective::inverse)
            .expect("placed");
        let width = |v: f64| back.apply(64.0, v).unwrap().0 - back.apply(0.0, v).unwrap().0;
        assert!(
            width(0.0) < width(64.0) * 0.95,
            "{} {}",
            width(0.0),
            width(64.0)
        );
    }

    /// Seen edge on, a card is a line: there is nothing to draw, and the
    /// frame draws on without it. Its plane has to hold the camera: a card
    /// turned a quarter off to one side is seen at an angle.
    #[test]
    fn a_card_seen_edge_on_draws_nothing() {
        let (canvas, picture) = ((32_u32, 18_u32), (8_u32, 8_u32));
        let mut clip = in_space(0.0, 0.0, 90.0);
        clip.transform = Point::new(0.0, -0.3);
        clip.pivot = Point::new(0.0, -0.5);
        let transform = transform_of(clip, UniformScale::default(), 32, 18);
        let edge_on = gpu_place(transform, picture, canvas);
        assert!(edge_on.is_none_or(|map| {
            (0..18).all(|y| {
                (0..32).all(|x| {
                    map.apply(f64::from(x) + 0.5, f64::from(y) + 0.5)
                        .is_none_or(|(u, v)| !((0.0..8.0).contains(&u) && (0.0..8.0).contains(&v)))
                })
            })
        }));
        let bytes = CpuBytes::new(8, 8, vec![255; 8 * 8 * 4]).unwrap();
        assert!(matches!(
            place_with(32, 18, bytes, transform, DisplayQuarter::Zero),
            Sample::Miss
        ));
    }

    /// A clip in 3D measures its masks in the frame its picture is drawn
    /// through: each canvas point's clip point is its picture point, -1 to
    /// 1 across and up, through the same divide; the corners of the
    /// picture are the corners of the frame.
    #[test]
    fn a_clip_in_space_has_the_frame_its_picture_is_drawn_through() {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 160;
        draft.canvas_config.height = 90;
        let mut segment = Segment::new("s", "none", TimeRange::new(0, 1_000_000));
        segment.clip = in_space(0.2, -20.0, 35.0);
        let canvas = (160, 90);
        let frame = clip_frame(&draft, &segment, Micros(0), canvas).expect("frame");
        let (clip, uniform) = cutlass_model::animated_at(&draft, &segment, Micros(0)).unwrap();
        let transform = picture_transform(&clip, &uniform, 160, 90, None).unwrap();
        let map = gpu_place(transform, canvas, canvas).expect("placed");
        for (x, y) in [(40.5, 30.5), (80.5, 45.5), (120.5, 60.5)] {
            let (u, v) = map.apply(x, y).expect("picture");
            let (fu, fv) = frame.apply(x, y).expect("frame");
            assert!((fu - (u / 80.0 - 1.0)).abs() < 1e-9, "{x} {y}");
            assert!((fv - (1.0 - v / 45.0)).abs() < 1e-9, "{x} {y}");
        }
        let back = map.inverse().unwrap();
        for (corner, want) in [((0.0, 0.0), (-1.0, 1.0)), ((160.0, 90.0), (1.0, -1.0))] {
            let (x, y) = back.apply(corner.0, corner.1).unwrap();
            let (u, v) = frame.apply(x, y).unwrap();
            assert!((u - want.0).abs() < 1e-9 && (v - want.1).abs() < 1e-9);
        }
    }

    /// Depth or tilt that is not a number refuses the clip, as any other
    /// pose value that is not one does.
    #[test]
    fn a_space_that_is_not_a_number_refuses_the_clip() {
        for clip in [
            in_space(f64::NAN, 0.0, 0.0),
            in_space(0.0, f64::INFINITY, 0.0),
            in_space(0.0, 0.0, f64::NEG_INFINITY),
        ] {
            assert!(picture_transform(&clip, &UniformScale::default(), 16, 9, None).is_none());
        }
    }

    /// The CPU draws a clip in 3D through the same map the GPU reads: every
    /// canvas pixel it fills is one whose point lands on the picture, and
    /// the fill there is the picture's colour.
    #[test]
    fn the_cpu_draws_a_clip_in_space_through_the_gpu_map() {
        let (canvas, picture) = ((96_u32, 54_u32), (32_u32, 32_u32));
        let transform = transform_of(in_space(0.3, 25.0, -40.0), UniformScale::default(), 96, 54);
        let map = gpu_place(transform, picture, canvas).expect("placed");
        let bytes = CpuBytes::new(32, 32, [40_u8, 90, 200, 255].repeat(32 * 32)).unwrap();
        let Sample::Ready(Picture::Cpu(drawn)) =
            place_with(96, 54, bytes, transform, DisplayQuarter::Zero)
        else {
            panic!("drawn");
        };
        let mut filled = 0;
        for y in 0..54 {
            for x in 0..96 {
                let at = 4 * (y * 96 + x) as usize;
                let pixel = &drawn.rgba()[at..at + 4];
                let on = map
                    .apply(f64::from(x) + 0.5, f64::from(y) + 0.5)
                    .is_some_and(|(u, v)| (0.0..32.0).contains(&u) && (0.0..32.0).contains(&v));
                if on {
                    assert_eq!(pixel, [40, 90, 200, 255], "{x} {y}");
                    filled += 1;
                } else {
                    assert_eq!(pixel, [0, 0, 0, 0], "{x} {y}");
                }
            }
        }
        assert!(filled > 200, "{filled}");
    }

    /// A clip in 3D on a 160 by 90 canvas filling it, its middle at `x`,
    /// `y`, seen by `camera`: canvas to picture.
    fn seen_by(camera: Option<CameraAt>, x: f64, y: f64) -> Projective {
        let mut clip = Clip {
            transform: Point::new(x, y),
            ..Clip::default()
        };
        clip.space.on = true;
        let transform =
            picture_transform(&clip, &UniformScale::default(), 160, 90, camera).expect("transform");
        gpu_place(transform, (160, 90), (160, 90)).expect("placed")
    }

    fn camera(change: impl FnOnce(&mut CameraAt)) -> Option<CameraAt> {
        let mut camera = CameraAt::DEFAULT;
        change(&mut camera);
        Some(camera)
    }

    fn near(a: (f64, f64), b: (f64, f64)) -> bool {
        (a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6
    }

    /// A 1920 by 1080 draft with a camera over a card at depth `z`, the
    /// camera keeping `focus` sharp with `blur`.
    fn focused(z: f64, focus: f64, blur: f64) -> Draft {
        use cutlass_session::Request;
        let mut draft = Draft::empty("D");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        draft.tracks[0]
            .segments
            .push(Segment::new("card", "card", TimeRange::new(0, 1_000_000)));
        let mut session = cutlass_session::Session::open(draft);
        session
            .apply(
                0,
                &[
                    Request::AddCamera {
                        track_id: "cameras".into(),
                        segment_id: "camera".into(),
                        material_id: "lens".into(),
                        start: Micros(0),
                        duration: Micros(1_000_000),
                        lens: CAMERA_LENS_MM,
                        preset: None,
                    },
                    Request::SetCameraFocus {
                        segment_id: "camera".into(),
                        depth: focus,
                        blur,
                    },
                ],
            )
            .expect("camera");
        let mut draft = session.draft().clone();
        let card = draft
            .tracks
            .iter_mut()
            .flat_map(|track| &mut track.segments)
            .find(|segment| segment.id.as_str() == "card")
            .expect("card");
        card.clip.space.on = true;
        card.clip.space.z = z;
        draft
    }

    fn field(draft: &Draft) -> Option<crate::gpu::DefocusField> {
        let card = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id.as_str() == "card")
            .expect("card");
        Defocus::at(draft, Micros(0), (1920, 1080))?.field(draft, card, Micros(0), None)
    }

    /// Each box's half width at the middle of the canvas, 0 for none.
    fn soft(draft: &Draft) -> f32 {
        field(draft).map_or(0.0, |field| field.radius(960.0, 540.0))
    }

    #[test]
    fn a_card_off_the_cameras_focus_is_softer_the_farther_it_is() {
        // All sharp with no blur, or no camera at all.
        assert_eq!(
            Defocus::at(&focused(-0.8, 0.0, 0.0), Micros(0), (1920, 1080)),
            None
        );
        assert_eq!(
            Defocus::at(&Draft::empty("D"), Micros(0), (1920, 1080)),
            None
        );
        // At the focus it is sharp; behind it, softer the farther.
        assert_eq!(field(&focused(-0.8, -0.8, 1.0)), None);
        let near = soft(&focused(-0.4, 0.0, 1.0));
        let far = soft(&focused(-1.6, 0.0, 1.0));
        assert!(0.0 < near && near < far, "{near} {far}");
        // About 2.5% of the width across a row behind at full blur, the
        // disc's radius half that.
        assert!((near - 24.0).abs() < 1.0, "{near}");
        // Face on, the same all over.
        let even = field(&focused(-0.4, 0.0, 1.0)).unwrap();
        assert!((even.radius(0.0, 0.0) - near).abs() < 1e-3);
        // Less blur, less soft; in front of the focus is soft too.
        assert!(soft(&focused(-1.6, 0.0, 0.3)) < far);
        assert!(soft(&focused(0.4, 0.0, 1.0)) > 0.0);
        // No more than the widest, however far.
        assert!((soft(&focused(-40.0, 1.0, 1.0)) - 76.8).abs() < 1e-3);
        // A flat card is never softened, nor one behind the camera.
        let mut flat = focused(-0.8, 0.0, 1.0);
        for segment in flat.tracks.iter_mut().flat_map(|track| &mut track.segments) {
            if segment.id.as_str() == "card" {
                segment.clip.space.on = false;
            }
        }
        assert_eq!(field(&flat), None);
        assert_eq!(field(&focused(4.0, 0.0, 1.0)), None);
    }

    #[test]
    fn a_tilted_card_is_softer_where_it_is_farther_from_the_focus() {
        // Tipped back about its middle, which stays at the focus.
        let mut tipped = focused(0.0, 0.0, 1.0);
        for segment in tipped
            .tracks
            .iter_mut()
            .flat_map(|track| &mut track.segments)
        {
            if segment.id.as_str() == "card" {
                segment.clip.space.rotation_x = 60.0;
            }
        }
        let soft_field = field(&tipped).expect("soft away from its middle");
        let middle = soft_field.radius(960.0, 540.0);
        let top = soft_field.radius(960.0, 300.0);
        let bottom = soft_field.radius(960.0, 780.0);
        assert!(middle < 0.05, "{middle}");
        // The top, tipped away, and the bottom, tipped near, both soft;
        // and evenly so across a row.
        assert!(top > 2.0 && bottom > 2.0, "{top} {bottom}");
        assert!((soft_field.radius(200.0, 300.0) - top).abs() < 1e-3);
        // Pulled to the depth its top is at, the top is the sharp part.
        let mut pulled = tipped.clone();
        pulled.materials.cameras[0].focus = -0.4;
        let pulled = field(&pulled).expect("soft");
        let row = (0..1080)
            .min_by(|a, b| {
                let at = |y: i32| pulled.radius(960.0, y as f32 + 0.5);
                at(*a).total_cmp(&at(*b))
            })
            .unwrap();
        assert!(row < 540, "sharpest at row {row}");
    }

    /// A camera clip that has not moved is the default camera, and leaves a
    /// clip in 3D at rest drawn flat.
    #[test]
    fn a_clip_with_its_own_camera_looks_the_same_wherever_it_sits() {
        let (canvas, picture) = ((1920_u32, 1080_u32), (600_u32, 200_u32));
        let placed = |x: f64, y: f64, lens: f64, bend: f64, pose: Option<GroupPose>| {
            let mut clip = in_space(0.0, 10.0, 40.0);
            clip.transform = Point::new(x, y);
            clip.pivot = Point::default();
            clip.space.own_lens = lens;
            clip.space.bend = bend;
            // A camera of the scene off to one side.
            let scene = CameraAt {
                x: 0.4,
                pan: 20.0,
                ..CameraAt::DEFAULT
            };
            let transform = picture_transform(
                &clip,
                &UniformScale::default(),
                canvas.0,
                canvas.1,
                Some(scene),
            )
            .expect("transform")
            .native();
            match pose {
                Some(pose) => transform.posed(pose, Camera::of(None, canvas)),
                None => transform,
            }
        };
        // Where canvas point `(x, y)`, from the clip's middle, is in its
        // picture.
        let at = |place: Projective, middle: (f64, f64), (x, y): (f64, f64)| {
            place.apply(middle.0 + x, middle.1 + y).expect("ahead")
        };
        let near = |a: (f64, f64), b: (f64, f64)| {
            assert!(
                (a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6,
                "{a:?} {b:?}"
            );
        };
        let points = [(0.0, 0.0), (-150.0, 40.0), (120.0, -60.0)];
        let place = |transform| gpu_place(transform, picture, canvas).expect("place");
        let middle = place(placed(0.0, 0.0, 20.0, 0.0, None));
        let corner = place(placed(0.6, -0.5, 20.0, 0.0, None));
        let scene = [
            place(placed(0.0, 0.0, 0.0, 0.0, None)),
            place(placed(0.6, -0.5, 0.0, 0.0, None)),
        ];
        let mut apart = 0.0_f64;
        for point in points {
            let (a, b) = ((960.0, 540.0), (960.0 + 576.0, 540.0 + 270.0));
            near(at(middle, a, point), at(corner, b, point));
            if let (Some(a), Some(b)) = (
                scene[0].apply(a.0 + point.0, a.1 + point.1),
                scene[1].apply(b.0 + point.0, b.1 + point.1),
            ) {
                apart = apart.max((a.0 - b.0).abs());
            }
        }
        assert!(apart > 10.0, "the canvas's camera sees it differently");
        // Its middle is where it is put, and a longer lens bends it less.
        near(at(middle, (960.0, 540.0), (0.0, 0.0)), (300.0, 100.0));
        // Bent, each strip of it is the same too.
        let strips = |x: f64, y: f64| {
            solid::facets(placed(x, y, 20.0, 90.0, None), picture, canvas).expect("solid")
        };
        let (a, b) = (strips(0.0, 0.0), strips(0.6, -0.5));
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(&b) {
            let (solid::Facet::Picture { map: a, .. }, solid::Facet::Picture { map: b, .. }) =
                (a, b)
            else {
                panic!("strips of the picture");
            };
            near(
                at(*a, (960.0, 540.0), (30.0, 10.0)),
                at(*b, (1536.0, 810.0), (30.0, 10.0)),
            );
        }
        // In a compound half the size, it is the same at half the size.
        let half = GroupPose {
            linear: [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
            offset: [100.0, 50.0, 0.0],
            in_space: false,
        };
        let small = place(placed(0.6, -0.5, 20.0, 0.0, Some(half)));
        for point in points {
            near(
                at(middle, (960.0, 540.0), point),
                at(
                    small,
                    (960.0 + 288.0 + 100.0, 540.0 + 135.0 - 50.0),
                    (point.0 / 2.0, point.1 / 2.0),
                ),
            );
        }
        // With no depth or tilt it is drawn flat, whatever its lens.
        let mut flat = in_space(0.0, 0.0, 0.0);
        flat.space.own_lens = 20.0;
        let flat = picture_transform(&flat, &UniformScale::default(), 1920, 1080, None);
        assert!(flat.expect("flat").space.is_none());
    }

    #[test]
    fn a_camera_at_rest_is_the_default_camera() {
        assert_eq!(
            Camera::of(Some(CameraAt::DEFAULT), (160, 90)),
            Camera::of(None, (160, 90))
        );
        let mut clip = Clip::default();
        clip.space.on = true;
        let still = picture_transform(&clip, &UniformScale::default(), 160, 90, camera(|_| ()));
        assert!(still.expect("transform").space.is_none());
        // Moved, it sees the clip at rest through itself.
        let moved = picture_transform(
            &clip,
            &UniformScale::default(),
            160,
            90,
            camera(|c| c.x = 0.5),
        );
        assert!(moved.expect("transform").space.is_some());
        // A flat clip is not seen by any camera.
        let flat = picture_transform(
            &Clip::default(),
            &UniformScale::default(),
            160,
            90,
            camera(|c| c.x = 0.5),
        );
        assert!(flat.expect("transform").space.is_none());
    }

    /// The canvas plane is seen pixel for pixel from where the default
    /// camera stands, so a camera moved across and up moves what it sees
    /// the other way by as many pixels, and a lens twice as long doubles
    /// it about the canvas middle.
    #[test]
    fn a_camera_moves_and_zooms_the_canvas_plane() {
        let flat = seen_by(None, 0.0, 0.0);
        let moved = seen_by(camera(|c| (c.x, c.y) = (0.5, 0.25)), 0.0, 0.0);
        let zoomed = seen_by(camera(|c| c.lens = 100.0), 0.0, 0.0);
        for (x, y) in [(10.5, 20.5), (80.5, 45.5), (150.5, 70.5)] {
            let want = flat.apply(x, y).expect("flat");
            // 40 pixels right and 11.25 up.
            assert!(
                near(moved.apply(x - 40.0, y + 11.25).expect("moved"), want),
                "{x} {y}"
            );
            let far = (80.0 + 2.0 * (x - 80.0), 45.0 + 2.0 * (y - 45.0));
            assert!(
                near(zoomed.apply(far.0, far.1).expect("zoomed"), want),
                "{x} {y}"
            );
        }
    }

    /// Panned right, a camera brings a clip to the right into the middle of
    /// the frame; tilted up, one above; and rolled a quarter turn
    /// counterclockwise, one to the right is seen below the middle.
    #[test]
    fn a_camera_pans_tilts_and_rolls() {
        let d = camera_distance(160);
        let middle = (80.0, 45.0);
        let pan = (40.0 / d).atan().to_degrees();
        let panned = seen_by(camera(|c| c.pan = pan), 0.5, 0.0);
        assert!(near(panned.apply(80.0, 45.0).expect("panned"), middle));
        let tilt = (22.5 / d).atan().to_degrees();
        let tilted = seen_by(camera(|c| c.tilt = tilt), 0.0, 0.5);
        assert!(near(tilted.apply(80.0, 45.0).expect("tilted"), middle));
        let rolled = seen_by(camera(|c| c.roll = 90.0), 0.5, 0.0);
        assert!(near(rolled.apply(80.0, 85.0).expect("rolled"), middle));
        // Turned right round, the camera looks away and sees nothing.
        let behind = seen_by(camera(|c| c.pan = 180.0), 0.0, 0.0);
        assert!(behind.apply(80.0, 45.0).is_none());
    }

    /// A clip set back in depth, made as much larger and its place as much
    /// farther out as the depth makes it look smaller, as a camera preset
    /// spreads a scene, is seen by the camera at rest where it was flat,
    /// turned or not. A moved pivot sits a share of the clip's unscaled
    /// size from its middle, so there it would need the clip's size too.
    #[test]
    fn a_clip_spread_in_depth_and_sized_back_looks_as_it_did_flat() {
        let flat = Clip {
            rotation: 20.0,
            transform: Point::new(0.3, -0.2),
            ..Clip::default()
        };
        let uniform = UniformScale {
            value: 0.6,
            ..UniformScale::default()
        };
        let (canvas, picture) = ((160_u32, 90_u32), (64_u32, 48_u32));
        let before = gpu_place(
            transform_of(flat.clone(), uniform.clone(), 160, 90),
            picture,
            canvas,
        )
        .expect("flat");
        let z = -0.8;
        let wider = 1.0 - z / cutlass_model::CAMERA_REACH;
        let mut deep = flat;
        deep.space.on = true;
        deep.space.z = z;
        deep.transform = Point::new(0.3 * wider, -0.2 * wider);
        let sized = UniformScale {
            value: 0.6 * wider,
            ..uniform
        };
        let after = gpu_place(transform_of(deep, sized, 160, 90), picture, canvas).expect("deep");
        for (x, y) in [(20.5, 10.5), (80.5, 45.5), (140.5, 80.5)] {
            let (a, b) = (before.apply(x, y).unwrap(), after.apply(x, y).unwrap());
            assert!(near(a, b), "{x} {y}: {a:?} {b:?}");
        }
    }

    /// A camera clip in the draft sees its clips in 3D: their frame moves
    /// with it.
    #[test]
    fn the_drafts_camera_clip_sees_its_clips_in_space() {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 160;
        draft.canvas_config.height = 90;
        let mut segment = Segment::new("s", "none", TimeRange::new(0, 1_000_000));
        segment.clip.space.on = true;
        let before = clip_frame(&draft, &segment, Micros(0), (160, 90)).expect("frame");
        let mut row = cutlass_model::Track::main("cameras");
        row.kind = cutlass_model::TrackType::Camera;
        let mut held = Segment::new("cam", "cam", TimeRange::new(0, 1_000_000));
        held.clip.space.on = true;
        held.clip.transform.x = 0.5;
        row.segments.push(held);
        draft.tracks.insert(0, row);
        draft.materials.cameras.push(cutlass_model::MaterialCamera {
            id: "cam".into(),
            ..cutlass_model::MaterialCamera::default()
        });
        let after = clip_frame(&draft, &segment, Micros(0), (160, 90)).expect("frame");
        for (x, y) in [(40.5, 30.5), (120.5, 60.5)] {
            let want = before.apply(x, y).expect("before");
            assert!(
                near(after.apply(x - 40.0, y).expect("after"), want),
                "{x} {y}"
            );
        }
        // Past the camera clip's end the default camera is back.
        let later = clip_frame(&draft, &segment, Micros(1_000_000), (160, 90)).expect("frame");
        assert_eq!(later, before);
    }

    /// The preview's box for a clip in 3D is where this crate draws it:
    /// each corner the editor shows lands on the picture's own corner.
    #[test]
    fn the_stage_box_of_a_clip_in_3d_is_where_it_is_drawn() {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        let mut photo = cutlass_model::MaterialVideo::new("photo");
        photo.kind = "photo".into();
        (photo.width, photo.height) = (800, 600);
        draft.materials.videos.push(photo);
        let mut segment = Segment::new("card", "photo", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        segment.clip.space.on = true;
        segment.clip.space.z = -0.6;
        segment.clip.space.rotation_x = 25.0;
        segment.clip.space.rotation_y = -35.0;
        segment.clip.rotation = 12.0;
        segment.clip.transform = Point::new(0.2, -0.1);
        segment.clip.pivot = Point::new(-0.4, 0.3);
        segment.uniform_scale.value = 0.6;
        let mut row = cutlass_model::Track::main("over");
        row.segments.push(segment.clone());
        draft.tracks.insert(0, row);
        let mut cameras = cutlass_model::Track::main("cameras");
        cameras.kind = cutlass_model::TrackType::Camera;
        let mut camera = Segment::new("cam", "cam", TimeRange::new(0, 1_000_000));
        camera.clip.space.on = true;
        camera.clip.transform.x = -0.2;
        camera.clip.space.z = 0.4;
        camera.clip.space.rotation_y = 10.0;
        camera.clip.space.rotation_x = -6.0;
        camera.clip.rotation = 4.0;
        cameras.segments.push(camera);
        draft.tracks.insert(0, cameras);
        draft.materials.cameras.push(cutlass_model::MaterialCamera {
            id: "cam".into(),
            lens: 35.0,
            ..cutlass_model::MaterialCamera::default()
        });
        let stage =
            cutlass_editor::stage_box(&draft, &segment.id, Micros(0), &cutlass_editor::NoText)
                .expect("a box");
        let corners = stage.shown_corners().expect("all of it ahead");
        let place = clip_frame(&draft, &segment, Micros(0), (1920, 1080)).expect("placed");
        let want = [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)];
        for (corner, want) in corners.into_iter().zip(want) {
            let got = place.apply(corner.0, corner.1).expect("ahead");
            assert!(
                (got.0 - want.0).abs() < 1e-6 && (got.1 - want.1).abs() < 1e-6,
                "{corner:?} drew {got:?}, not {want:?}"
            );
        }
        // And the flat box is somewhere else: the camera moved it.
        assert!((stage.corners()[0].0 - corners[0].0).abs() > 10.0);
    }

    #[test]
    fn a_picture_a_hair_off_the_canvas_shape_reaches_every_edge() {
        use super::contain_size;
        let whole = Some((1080, 1440));
        // A fill's crop of a 791 by 1054 photo, rounded down to 790.
        assert_eq!(contain_size(790, 1054, 1080, 1440), whole);
        // Photos a pixel or two off, either way, small and large.
        for off in 0..=2 {
            assert_eq!(contain_size(1080 - off, 1440, 1080, 1440), whole);
            assert_eq!(contain_size(1080, 1440 - off, 1080, 1440), whole);
            assert_eq!(contain_size(3024 - off, 4032, 1080, 1440), whole);
            assert_eq!(contain_size(3024, 4032 - off, 1080, 1440), whole);
        }
        assert_eq!(contain_size(299, 400, 1080, 1440), whole);
        // One that is really another shape keeps it.
        assert_eq!(contain_size(1070, 1440, 1080, 1440), Some((1070, 1440)));
        assert_eq!(contain_size(1920, 1080, 1080, 1920), Some((1080, 607)));
        assert_eq!(contain_size(3, 4, 4, 4), Some((3, 4)));
        assert_eq!(contain_size(0, 4, 4, 4), None);
    }

    #[test]
    fn the_gpu_places_a_pivoted_clip_where_the_cpu_samples_it() {
        let clip = Clip {
            rotation: 30.0,
            transform: Point::new(0.25, -0.5),
            pivot: Point::new(-0.6, 0.8),
            flip: Flip {
                horizontal: true,
                ..Flip::default()
            },
            ..Clip::default()
        };
        let uniform = UniformScale {
            value: 0.7,
            ..UniformScale::default()
        };
        let (canvas, picture) = ((16_u32, 12_u32), (8_u32, 4_u32));
        let transform = transform_of(clip, uniform, canvas.0, canvas.1);
        let Affine([a, b, c, d, e, f]) = flat_place(transform, picture, canvas).expect("placed");
        let (fitted_w, fitted_h) = transform.drawn_size(picture, canvas).expect("fitted");
        let pivot = transform.pivot_in((f64::from(fitted_w), f64::from(fitted_h)));
        let draw = Draw {
            src_w: picture.0,
            src_h: picture.1,
            fitted_w: f64::from(fitted_w),
            fitted_h: f64::from(fitted_h),
            center_x: f64::from(canvas.0) / 2.0 + transform.dx + pivot.0,
            center_y: f64::from(canvas.1) / 2.0 - transform.dy - pivot.1,
            pivot,
            transform,
        };
        let mut sampled = 0;
        for y in 0..canvas.1 {
            for x in 0..canvas.0 {
                let Some((u, v)) = source_point(x, y, &draw) else {
                    continue;
                };
                let (px, py) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
                assert!((a * px + b * py + c - u).abs() < 1e-9, "{x} {y}");
                assert!((d * px + e * py + f - v).abs() < 1e-9, "{x} {y}");
                // The read's patch follows the same map: one canvas pixel
                // right and one down move the picture point by its slopes.
                let ((ux, vx), (uy, vy)) = draw.slopes();
                assert!((ux - a).abs() < 1e-9 && (vx - d).abs() < 1e-9, "{x} {y}");
                assert!((uy - b).abs() < 1e-9 && (vy - e).abs() < 1e-9, "{x} {y}");
                sampled += 1;
            }
        }
        assert!(sampled > 20, "{sampled}");
        // Every pixel the picture covers is inside the box that is scanned.
        let (x0, x1, y0, y1) = cover_box(&draw, canvas.0, canvas.1).expect("box");
        for y in 0..canvas.1 {
            for x in 0..canvas.0 {
                if source_point(x, y, &draw).is_some() {
                    assert!((x0..x1).contains(&x) && (y0..y1).contains(&y), "{x} {y}");
                }
            }
        }
    }

    #[test]
    fn a_file_quarter_turn_precedes_the_clip() {
        let row = CpuBytes::new(2, 1, vec![1, 0, 0, 255, 2, 0, 0, 255]).unwrap();
        let upright = placed(
            1,
            2,
            row.clone(),
            Clip::default(),
            DisplayQuarter::Clockwise90,
        );
        assert_eq!(upright, vec![1, 0, 0, 255, 2, 0, 0, 255]);

        let half = placed(2, 1, row.clone(), Clip::default(), DisplayQuarter::Half);
        assert_eq!(&half[..8], &[2, 0, 0, 255, 1, 0, 0, 255]);

        let left = placed(
            1,
            2,
            row.clone(),
            Clip::default(),
            DisplayQuarter::Clockwise270,
        );
        assert_eq!(left, vec![2, 0, 0, 255, 1, 0, 0, 255]);

        let flip = Clip {
            flip: Flip {
                horizontal: true,
                ..Flip::default()
            },
            ..Clip::default()
        };
        let after = placed(1, 2, row, flip, DisplayQuarter::Clockwise90);
        assert_eq!(after, vec![1, 0, 0, 255, 2, 0, 0, 255]);
    }

    fn placed(
        width: u32,
        height: u32,
        picture: CpuBytes,
        clip: Clip,
        display: DisplayQuarter,
    ) -> Vec<u8> {
        let transform = transform_of(clip, UniformScale::default(), width, height);
        let Sample::Ready(Picture::Cpu(bytes)) =
            place_with(width, height, picture, transform, display)
        else {
            panic!("ready");
        };
        bytes.into_rgba()
    }

    fn line(property: &str, samples: &[(i64, f64)]) -> CommonKeyframeGroup {
        CommonKeyframeGroup {
            property_type: property.to_owned(),
            keyframe_list: samples
                .iter()
                .map(|(time, value)| CommonKeyframe {
                    time_offset: Micros(*time),
                    values: vec![*value],
                    curve_type: "Line".to_owned(),
                    ..CommonKeyframe::default()
                })
                .collect(),
            ..CommonKeyframeGroup::default()
        }
    }

    fn keyed(start: i64, groups: Vec<CommonKeyframeGroup>) -> Segment {
        let mut segment = Segment::new("segment", "video", TimeRange::new(start, 10_000));
        segment.common_keyframes = groups;
        segment
    }

    #[test]
    fn line_keyframes_move_the_clip_from_the_segment_start() {
        let segment = keyed(1_000, vec![line("KFTypeAlpha", &[(0, 0.0), (1_000, 1.0)])]);
        let (start, _) = segment_clip(&[], &segment, Micros(1_000)).expect("clip");
        assert_eq!(start.alpha, 0.0);
        let (mid, uniform) = segment_clip(&[], &segment, Micros(1_500)).expect("clip");
        assert!((mid.alpha - 0.5).abs() < 1e-9);
        let rgba = paint(1, 1, solid(1, 1, [200, 0, 0, 255]), mid, uniform);
        assert_eq!(rgba, vec![100, 0, 0, 128]);
        let (end, _) = segment_clip(&[], &segment, Micros(3_000)).expect("clip");
        assert_eq!(end.alpha, 1.0);

        let mut curved = line("KFTypeAlpha", &[(0, 0.0), (1_000, 1.0)]);
        curved.keyframe_list[1].curve_type = "CurveIn".to_owned();
        let segment = keyed(0, vec![curved]);
        let (mid, _) = segment_clip(&[], &segment, Micros(500)).expect("clip");
        assert!((mid.alpha - 0.5).abs() < 1e-9);

        let segment = keyed(0, vec![line("alpha", &[(0, 0.25)])]);
        let (held, _) = segment_clip(&[], &segment, Micros(40)).expect("clip");
        assert_eq!(held.alpha, 0.25);

        let later = keyed(
            0,
            vec![
                line("KFTypeAlpha", &[(0, 0.25)]),
                line("KFTypeAlpha", &[(0, 0.75)]),
            ],
        );
        let (clip, _) = segment_clip(&[], &later, Micros(0)).expect("clip");
        assert_eq!(clip.alpha, 0.75);

        let mut blank = line("KFTypeAlpha", &[(0, 0.25)]);
        blank.keyframe_list[0].values.clear();
        let segment = keyed(0, vec![blank]);
        let (clip, _) = segment_clip(&[], &segment, Micros(0)).expect("clip");
        assert_eq!(clip.alpha, 1.0);

        let segment = keyed(0, vec![line("KFTypePositionX", &[(0, 1.0)])]);
        let (moved, uniform) = segment_clip(&[], &segment, Micros(0)).expect("clip");
        let rgba = paint(4, 1, solid(1, 1, [9, 0, 0, 255]), moved, uniform);
        assert_eq!(&rgba[12..16], &[9, 0, 0, 255]);

        let segment = keyed(0, vec![line("KFTypeRotation", &[(0, 90.0)])]);
        let (turned, uniform) = segment_clip(&[], &segment, Micros(0)).expect("clip");
        let picture = CpuBytes::new(3, 1, vec![1, 0, 0, 255, 2, 0, 0, 255, 3, 0, 0, 255]).unwrap();
        let rgba = paint(3, 3, picture, turned, uniform);
        assert_eq!([rgba[4], rgba[16], rgba[28]], [3, 2, 1]);
    }

    #[test]
    fn curve_keyframes_follow_the_handles() {
        let mut raised = line("KFTypeAlpha", &[(0, 0.0), (1_000, 1.0)]);
        raised.keyframe_list[0].curve_type = "CurveOut".to_owned();
        raised.keyframe_list[0].right_control.y = 1.0;
        let segment = keyed(0, vec![raised.clone()]);
        let (mid, _) = segment_clip(&[], &segment, Micros(500)).expect("clip");
        assert!((mid.alpha - 0.875).abs() < 1e-12);
        raised.keyframe_list[0].right_control.y = 2.0;
        let segment = keyed(0, vec![raised.clone()]);
        let (mid, _) = segment_clip(&[], &segment, Micros(500)).expect("clip");
        assert!((mid.alpha - 1.25).abs() < 1e-12);
        raised.keyframe_list[0].right_control.y = 1.0;
        let segment = keyed(0, vec![raised.clone()]);
        let (held, _) = segment_clip(&[], &segment, Micros(0)).expect("clip");
        assert_eq!(held.alpha, 0.0);
        let (end, _) = segment_clip(&[], &segment, Micros(5_000)).expect("clip");
        assert_eq!(end.alpha, 1.0);

        raised.keyframe_list[0].curve_type = "FreeCurveInOut".to_owned();
        raised.keyframe_list[0].graph_id = "missing".to_owned();
        let segment = keyed(0, vec![raised]);
        let (mid, _) = segment_clip(&[], &segment, Micros(500)).expect("clip");
        assert!((mid.alpha - 0.875).abs() < 1e-12);

        let mut straight = line("KFTypeAlpha", &[(0, 0.0), (1_000, 1.0)]);
        straight.keyframe_list[0].right_control.y = 1.0;
        straight.keyframe_list[0].curve_type = "Ease".to_owned();
        let segment = keyed(0, vec![straight.clone()]);
        let (mid, _) = segment_clip(&[], &segment, Micros(500)).expect("clip");
        assert!((mid.alpha - 0.5).abs() < 1e-12);
        straight.keyframe_list[0].curve_type = "none".to_owned();
        straight.keyframe_list[0].right_control.y = f64::NAN;
        let segment = keyed(0, vec![straight]);
        let (mid, _) = segment_clip(&[], &segment, Micros(500)).expect("clip");
        assert!((mid.alpha - 0.5).abs() < 1e-12);

        let mut eased = line("KFTypeAlpha", &[(0, 0.0), (1_000, 1.0)]);
        eased.keyframe_list[0].curve_type = "CurveInOut".to_owned();
        eased.keyframe_list[0].right_control.x = 400.0;
        eased.keyframe_list[1].curve_type = "CurveInOut".to_owned();
        eased.keyframe_list[1].left_control.x = -400.0;
        let segment = keyed(0, vec![eased]);
        let (quarter, _) = segment_clip(&[], &segment, Micros(250)).expect("clip");
        assert!((quarter.alpha - 0.13518434228493398).abs() < 1e-12);
        let (three, _) = segment_clip(&[], &segment, Micros(750)).expect("clip");
        assert!((three.alpha - 0.864_815_657_715_066).abs() < 1e-12);

        let mut replaced = line("KFTypeAlpha", &[(0, 0.0), (0, 0.0), (1_000, 1.0)]);
        replaced.keyframe_list[0].curve_type = "CurveOut".to_owned();
        replaced.keyframe_list[0].right_control.y = 1.0;
        let segment = keyed(0, vec![replaced.clone()]);
        let (mid, _) = segment_clip(&[], &segment, Micros(500)).expect("clip");
        assert!((mid.alpha - 0.5).abs() < 1e-12);
        replaced.keyframe_list[1].curve_type = "CurveOut".to_owned();
        replaced.keyframe_list[1].right_control.y = 1.0;
        let segment = keyed(0, vec![replaced]);
        let (mid, _) = segment_clip(&[], &segment, Micros(500)).expect("clip");
        assert!((mid.alpha - 0.875).abs() < 1e-12);

        let mut broken = line("KFTypeAlpha", &[(0, 0.0), (1_000, 1.0)]);
        broken.keyframe_list[0].curve_type = "CurveIn".to_owned();
        broken.keyframe_list[0].right_control.x = f64::INFINITY;
        assert!(segment_clip(&[], &keyed(0, vec![broken]), Micros(500)).is_none());
    }

    #[test]
    fn scale_keyframes_follow_the_uniform_switch() {
        let segment = keyed(
            0,
            vec![
                line("KFTypeScale", &[(0, 2.0)]),
                line("KFTypeScaleX", &[(0, 9.0)]),
            ],
        );
        let (_, uniform) = segment_clip(&[], &segment, Micros(0)).expect("clip");
        assert_eq!(uniform.value, 2.0);
        let transform = transform_of(Clip::default(), uniform, 3, 1);
        assert_eq!(transform.scale_x, 2.0);

        let mut separate = keyed(
            0,
            vec![
                line("KFTypeScale", &[(0, 4.0)]),
                line("KFTypeScaleX", &[(0, 2.0)]),
            ],
        );
        separate.uniform_scale.on = false;
        let (clip, uniform) = segment_clip(&[], &separate, Micros(0)).expect("clip");
        assert_eq!((clip.scale.x, clip.scale.y), (2.0, 4.0));
        assert!(!uniform.on);

        let broken = keyed(0, vec![line("KFTypeAlpha", &[(0, f64::NAN)])]);
        assert!(segment_clip(&[], &broken, Micros(0)).is_none());
        let unused = keyed(0, vec![line("KFTypeScaleY", &[(0, f64::NAN)])]);
        let (_, uniform) = segment_clip(&[], &unused, Micros(0)).expect("clip");
        assert_eq!(uniform.value, 1.0);
        let axes = keyed(
            0,
            vec![
                line("KFTypeScaleX", &[(0, 3.0)]),
                line("KFTypeScaleY", &[(0, 3.0)]),
            ],
        );
        let (_, uniform) = segment_clip(&[], &axes, Micros(0)).expect("clip");
        assert_eq!(uniform.value, 3.0);
        let other = keyed(0, vec![line("KFTypeGlobalAlpha", &[(0, f64::NAN)])]);
        let (clip, _) = segment_clip(&[], &other, Micros(0)).expect("clip");
        assert_eq!(clip.alpha, 1.0);
    }

    #[test]
    fn a_non_finite_clip_is_not_a_transform() {
        let clip = Clip {
            rotation: f64::NAN,
            ..Clip::default()
        };
        assert!(picture_transform(&clip, &UniformScale::default(), 2, 2, None).is_none());
    }

    fn quad(corners: [f64; 8]) -> Crop {
        Crop {
            upper_left_x: corners[0],
            upper_left_y: corners[1],
            upper_right_x: corners[2],
            upper_right_y: corners[3],
            lower_left_x: corners[4],
            lower_left_y: corners[5],
            lower_right_x: corners[6],
            lower_right_y: corners[7],
        }
    }

    fn full_quad() -> Crop {
        quad([0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    }

    fn colored(width: u32, height: u32, pixels: &[[u8; 4]]) -> CpuBytes {
        let mut rgba = Vec::new();
        for pixel in pixels {
            rgba.extend(pixel);
        }
        CpuBytes::new(width, height, rgba).unwrap()
    }

    fn cropped(picture: CpuBytes, crop: Crop, scale: f64) -> Vec<u8> {
        apply_crop(picture, crop, scale).rgba().to_vec()
    }

    #[test]
    fn an_absent_quad_and_a_full_quad_keep_the_picture() {
        let picture = colored(
            2,
            2,
            &[
                [1, 0, 0, 255],
                [2, 0, 0, 255],
                [3, 0, 0, 255],
                [4, 0, 0, 255],
            ],
        );
        let pixels = picture.rgba().to_vec();
        assert_eq!(cropped(picture.clone(), Crop::default(), 1.0), pixels);
        assert_eq!(cropped(picture.clone(), full_quad(), 1.0), pixels);
        assert_eq!(cropped(picture.clone(), full_quad(), 0.0), pixels);
        let mut broken = full_quad();
        broken.upper_left_x = f64::NAN;
        assert_eq!(cropped(picture, broken, 1.0), pixels);
    }

    #[test]
    fn a_half_quad_keeps_that_side_and_a_reversed_edge_swaps_it() {
        let strip = colored(
            4,
            1,
            &[
                [1, 0, 0, 255],
                [2, 0, 0, 255],
                [3, 0, 0, 255],
                [4, 0, 0, 255],
            ],
        );
        let left = quad([0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.5, 1.0]);
        let right = quad([0.5, 0.0, 1.0, 0.0, 0.5, 1.0, 1.0, 1.0]);
        assert_eq!(
            cropped(strip.clone(), left, 1.0),
            vec![1, 0, 0, 255, 2, 0, 0, 255]
        );
        assert_eq!(
            cropped(strip.clone(), right, f64::NAN),
            vec![3, 0, 0, 255, 4, 0, 0, 255]
        );
        assert_eq!(cropped(strip.clone(), full_quad(), 2.0), strip.rgba());
        let block = colored(
            4,
            2,
            &[
                [1, 0, 0, 255],
                [2, 0, 0, 255],
                [3, 0, 0, 255],
                [4, 0, 0, 255],
                [5, 0, 0, 255],
                [6, 0, 0, 255],
                [7, 0, 0, 255],
                [8, 0, 0, 255],
            ],
        );
        assert_eq!(
            cropped(block, full_quad(), 2.0),
            vec![6, 0, 0, 255, 7, 0, 0, 255]
        );

        let pair = colored(2, 1, &[[9, 0, 0, 255], [8, 0, 0, 255]]);
        let reversed = quad([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
        assert_eq!(
            cropped(pair, reversed, 1.0),
            vec![8, 0, 0, 255, 9, 0, 0, 255]
        );
    }

    #[test]
    fn the_quarter_turn_precedes_the_crop() {
        let picture = colored(
            2,
            2,
            &[
                [255, 0, 0, 255],
                [0, 255, 0, 255],
                [0, 0, 255, 255],
                [255, 255, 0, 255],
            ],
        );
        let transform = picture_transform(&Clip::default(), &UniformScale::default(), 1, 2, None)
            .expect("transform");
        let left = quad([0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.5, 1.0]);
        let Sample::Ready(Picture::Cpu(bytes)) = finish_picture(
            (1, 2),
            picture,
            transform,
            DisplayQuarter::Clockwise90,
            (left, 1.0),
            None,
            &Backdrop::None,
        ) else {
            panic!("ready");
        };
        assert_eq!(bytes.width(), 1);
        assert_eq!(bytes.height(), 2);
        assert_eq!(bytes.rgba(), &[0, 0, 255, 255, 255, 255, 0, 255]);
    }

    #[test]
    fn a_quad_outside_the_picture_is_clear() {
        let picture = colored(2, 1, &[[9, 0, 0, 255], [8, 0, 0, 255]]);
        let outside = quad([1.0, 0.0, 2.0, 0.0, 1.0, 1.0, 2.0, 1.0]);
        assert_eq!(cropped(picture, outside, 1.0), vec![0, 0, 0, 0, 0, 0, 0, 0]);
    }

    mod kept {
        use std::cell::Cell;
        use std::fs::File;
        use std::path::{Path, PathBuf};

        use cutlass_codec::CodecId;
        use cutlass_codec::access::CodecParams;
        use cutlass_container::{Demux, Input, OpenError, Probe, ProbeResult};
        use cutlass_decode::{CodecError, Decoder};
        use cutlass_engine::ReaderFactory;
        use cutlass_model::{Draft, MaterialVideo, Segment, SegmentId, TimeRange};
        use cutlass_png::PngDecoder;
        use cutlass_still::{StillDemux, StillProbe, still_limits};

        use super::super::preroll::{AHEAD_OPEN, IDLE_OPEN};
        use super::super::{NestKey, OpenClips};

        thread_local! {
            /// The files this test opened. Each test runs on a thread of
            /// its own, so another opening a clip meanwhile is not counted.
            static OPENS: Cell<u32> = const { Cell::new(0) };
        }

        fn probe_still(header: &[u8]) -> ProbeResult {
            StillProbe.probe(header)
        }

        fn open_counted(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
            OPENS.set(OPENS.get() + 1);
            let file = File::open(path).map_err(|error| OpenError::Source {
                message: error.to_string(),
            })?;
            let len = file
                .metadata()
                .map_err(|error| OpenError::Source {
                    message: error.to_string(),
                })?
                .len();
            Ok(Box::new(StillDemux::open(Input::random(
                file,
                len,
                still_limits(),
            ))?))
        }

        fn open_png(params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
            Ok(Box::new(PngDecoder::open(params)?))
        }

        fn opens() -> u32 {
            OPENS.replace(0)
        }

        #[test]
        fn an_unchanged_clip_stays_open_from_one_revision_to_the_next() {
            let mut media = ReaderFactory::new();
            media.register_container(probe_still, open_counted);
            media.decoders_mut().register(CodecId::Png, open_png);
            let path =
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../engine/fixtures/pattern.png");
            let mut draft = Draft::empty("kept");
            let mut video = MaterialVideo::new("still");
            video.path = path.display().to_string();
            draft.materials.videos.push(video);
            let mut segment = Segment::new("still", "still", TimeRange::new(0, 100));
            segment.source_range = Some(TimeRange::new(0, 100));
            draft.tracks[0].segments.push(segment);
            let id = SegmentId::new("still");

            let mut clips = OpenClips::new();
            clips.prepare(&draft, 1);
            assert!(clips.ensure_clip(&media, &draft, &id));
            assert!(opens() > 0, "the first revision opens the clip");

            // Another revision that leaves the clip as it was keeps it open.
            clips.prepare(&draft, 2);
            assert!(clips.ensure_clip(&media, &draft, &id));
            assert_eq!(opens(), 0);

            // A trim changes what it shows: it opens again.
            draft.tracks[0].segments[0].source_range = Some(TimeRange::new(10, 90));
            clips.prepare(&draft, 3);
            assert!(clips.ensure_clip(&media, &draft, &id));
            assert!(opens() > 0, "a changed clip opens again");

            // A clip one revision did not ask for is closed at the next.
            clips.prepare(&draft, 4);
            clips.prepare(&draft, 5);
            assert!(clips.ensure_clip(&media, &draft, &id));
            assert!(opens() > 0, "a clip left out is opened again");
        }

        /// A draft of `count` clips of 100 microseconds, one after another,
        /// each showing the fixture photo.
        fn cuts(count: usize) -> Draft {
            cuts_of(count, 100)
        }

        /// The same with each clip `length` microseconds long.
        fn cuts_of(count: usize, length: i64) -> Draft {
            let path =
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../engine/fixtures/pattern.png");
            let mut draft = Draft::empty("cuts");
            let mut video = MaterialVideo::new("still");
            video.path = path.display().to_string();
            draft.materials.videos.push(video);
            for place in 0..count {
                let start = i64::try_from(place).expect("place") * length;
                let mut segment = Segment::new(
                    format!("cut{place}"),
                    "still",
                    TimeRange::new(start, length),
                );
                segment.source_range = Some(TimeRange::new(0, length));
                draft.tracks[0].segments.push(segment);
            }
            draft
        }

        fn counted_media() -> ReaderFactory {
            let mut media = ReaderFactory::new();
            media.register_container(probe_still, open_counted);
            media.decoders_mut().register(CodecId::Png, open_png);
            media
        }

        /// Start a frame of `draft`.
        fn begin(clips: &mut OpenClips, draft: &Draft) {
            clips.begin_frame();
            clips.prepare(draft, 1);
        }

        /// Draw clip `id` in the frame begun. Whether it is open.
        fn draw(
            clips: &mut OpenClips,
            media: &ReaderFactory,
            draft: &Draft,
            id: &SegmentId,
        ) -> bool {
            let open = clips.ensure_clip(media, draft, id);
            clips.note_drawn(id, cutlass_model::Micros(0));
            open
        }

        #[test]
        fn a_long_run_of_cuts_keeps_few_clips_open_and_every_clip_opens() {
            let media = counted_media();
            let draft = cuts(300);
            let mut clips = OpenClips::new();
            let mut most = 0;
            // One revision from end to end, as an export draws it.
            for place in 0..300 {
                begin(&mut clips, &draft);
                let id = SegmentId::new(format!("cut{place}"));
                assert!(draw(&mut clips, &media, &draft, &id), "clip {place}");
                most = most.max(clips.open_count());
            }
            // The one drawn and the one before it are on screen.
            assert_eq!(most, IDLE_OPEN + 2, "clips behind the playhead close");
            assert!(clips.take_failed().is_empty());
            // The latest clips are the ones still open, and one closed
            // long ago opens again when a time shows it.
            opens();
            begin(&mut clips, &draft);
            assert!(draw(&mut clips, &media, &draft, &SegmentId::new("cut299")));
            assert_eq!(opens(), 0, "the clip just drawn is still open");
            assert!(draw(&mut clips, &media, &draft, &SegmentId::new("cut0")));
            assert!(opens() > 0, "a closed clip opens again");
            assert!(clips.open_count() <= IDLE_OPEN + 2);
        }

        #[test]
        fn a_run_of_compounds_keeps_few_of_them_and_few_of_their_clips() {
            let media = counted_media();
            let inside = cuts(3);
            let outer = Draft::empty("outer");
            let mut clips = OpenClips::new();
            for place in 0..60 {
                begin(&mut clips, &outer);
                let nest = NestKey::Clip(format!("nest{place}").as_str().into());
                let child = clips.child(&nest);
                child.prepare(&inside, 1);
                for cut in ["cut0", "cut1", "cut2"] {
                    assert!(draw(child, &media, &inside, &SegmentId::new(cut)));
                }
                assert!(clips.open_count() <= IDLE_OPEN + 6, "compound {place}");
                assert!(clips.nests.len() <= IDLE_OPEN + 2, "compound {place}");
            }
            opens();
        }

        #[test]
        fn a_frame_keeps_every_clip_it_asks_for_past_the_most_kept_open() {
            let media = counted_media();
            let draft = cuts(IDLE_OPEN * 2 + 1);
            let mut clips = OpenClips::new();
            // One frame that draws all but the last: none is closed under it.
            begin(&mut clips, &draft);
            for place in 0..IDLE_OPEN * 2 {
                let id = SegmentId::new(format!("cut{place}"));
                assert!(draw(&mut clips, &media, &draft, &id));
            }
            assert_eq!(clips.open_count(), IDLE_OPEN * 2);
            for place in 0..IDLE_OPEN * 2 {
                assert!(
                    clips
                        .sources
                        .contains_key(&SegmentId::new(format!("cut{place}")))
                );
            }
            // The next frame comes to one more first: the clips the frame
            // before drew are not closed and opened again under it.
            begin(&mut clips, &draft);
            let last = SegmentId::new(format!("cut{}", IDLE_OPEN * 2));
            assert!(draw(&mut clips, &media, &draft, &last));
            assert_eq!(clips.open_count(), IDLE_OPEN * 2 + 1);
            opens();
            for place in 0..IDLE_OPEN * 2 {
                let id = SegmentId::new(format!("cut{place}"));
                assert!(draw(&mut clips, &media, &draft, &id));
            }
            assert_eq!(opens(), 0, "only the new clip was opened");
            // Two frames on they are no longer on screen, and only as many
            // as may wait stay.
            begin(&mut clips, &draft);
            assert!(draw(&mut clips, &media, &draft, &last));
            assert_eq!(clips.open_count(), IDLE_OPEN * 2 + 1);
            begin(&mut clips, &draft);
            assert!(draw(&mut clips, &media, &draft, &last));
            assert_eq!(clips.open_count(), IDLE_OPEN + 1);
            assert!(clips.sources.contains_key(&last));
            opens();
        }

        #[test]
        fn opening_ahead_closes_no_clip_that_is_on_screen_or_coming_up() {
            use cutlass_model::Micros;

            let media = counted_media();
            let draft = cuts(AHEAD_OPEN * 2);
            let mut clips = OpenClips::new();
            begin(&mut clips, &draft);
            let first = SegmentId::new("cut0");
            assert!(draw(&mut clips, &media, &draft, &first));
            // Every later cut starts within the horizon: the soonest open,
            // and none makes room for another.
            for _ in 0..3 {
                clips.preroll(&media, &draft, 1, Micros(0), Micros(1_000_000));
                for place in 0..AHEAD_OPEN * 2 {
                    let id = SegmentId::new(format!("cut{place}"));
                    let open = clips.sources.contains_key(&id);
                    assert_eq!(open, place <= AHEAD_OPEN, "cut{place}");
                }
            }
            opens();
        }

        #[test]
        fn playing_a_long_run_of_cuts_finds_every_next_clip_open_at_its_cut() {
            use cutlass_model::Micros;

            const SECOND: i64 = 1_000_000;
            let media = counted_media();
            let count = IDLE_OPEN * 2 + 8;
            let draft = cuts_of(count, SECOND);
            let mut clips = OpenClips::new();
            let mut cold = Vec::new();
            let mut most = 0;
            // Playback: one revision, and each tick opens ahead, then draws.
            let frames = i64::try_from(count).expect("count") * 30;
            for frame in 0..frames {
                let time = Micros(frame * SECOND / 30);
                let place = usize::try_from(time.0 / SECOND).expect("place");
                let id = SegmentId::new(format!("cut{place}"));
                clips.preroll(&media, &draft, 1, time, Micros(SECOND));
                if !clips.sources.contains_key(&id) && !cold.contains(&place) {
                    cold.push(place);
                }
                begin(&mut clips, &draft);
                assert!(draw(&mut clips, &media, &draft, &id), "clip {place}");
                most = most.max(clips.open_count());
            }
            // Only the clip playback starts on opens on its own frame.
            assert_eq!(cold, [0], "cuts whose clip was not open when they came");
            assert!(most <= IDLE_OPEN + 2, "{most} clips open at once");
            assert!(clips.take_failed().is_empty());
            opens();
        }

        #[test]
        fn opening_ahead_closes_the_clips_passed_longest_ago() {
            use cutlass_model::Micros;

            const SECOND: i64 = 1_000_000;
            let media = counted_media();
            let draft = cuts_of(IDLE_OPEN + 4, SECOND / 4);
            let mut clips = OpenClips::new();
            // Sixteen clips drawn one after another, a quarter second each.
            for place in 0..IDLE_OPEN {
                begin(&mut clips, &draft);
                let id = SegmentId::new(format!("cut{place}"));
                assert!(draw(&mut clips, &media, &draft, &id));
            }
            let time = Micros(i64::try_from(IDLE_OPEN).expect("place") * SECOND / 4 - 1);
            clips.preroll(&media, &draft, 1, time, Micros(SECOND));
            // The two drawn last are on screen, so two of the four ahead
            // took the place of the two passed longest ago.
            for place in 0..IDLE_OPEN + 4 {
                let open = clips
                    .sources
                    .contains_key(&SegmentId::new(format!("cut{place}")));
                assert_eq!(open, place >= 2, "cut{place}");
            }
            opens();
        }

        #[test]
        fn an_animated_sticker_has_no_clip_to_open_and_is_not_a_failure() {
            let sticker = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../lottie/tests/fixtures/sticker.json");
            assert!(sticker.exists());
            let mut draft = cuts(1);
            draft.materials.videos[0].path = sticker.display().to_string();
            let id = SegmentId::new("cut0");
            let mut clips = OpenClips::new();
            clips.prepare(&draft, 0);
            // A transition beside it asks for its clip like any other.
            assert!(!clips.ensure_clip(&counted_media(), &draft, &id));
            assert!(clips.take_failed().is_empty(), "nothing failed to open");
            opens();
        }

        fn open_refused(_: &Path) -> Result<Box<dyn Demux>, OpenError> {
            Err(OpenError::Source {
                message: "too many open files".to_owned(),
            })
        }

        #[test]
        fn a_file_that_is_there_and_does_not_open_is_named_and_a_missing_one_is_not() {
            let mut media = ReaderFactory::new();
            media.register_container(probe_still, open_refused);
            media.decoders_mut().register(CodecId::Png, open_png);
            let mut draft = cuts(2);
            let id = SegmentId::new("cut0");
            let mut clips = OpenClips::new();
            clips.prepare(&draft, 0);
            assert!(!clips.ensure_clip(&media, &draft, &id));
            assert!(!clips.ensure_clip(&media, &draft, &id), "asked for twice");
            let failed = clips.take_failed();
            assert_eq!(failed.len(), 1, "{failed:?}");
            assert_eq!(failed[0].segment, id);
            assert!(failed[0].path.ends_with("pattern.png"), "{failed:?}");
            assert!(
                failed[0].cause.contains("too many open files"),
                "{failed:?}"
            );
            assert!(clips.take_failed().is_empty(), "named once");

            // A file that is not there leaves its clip out, as before.
            draft.materials.videos[0].path = "/no/such/folder/gone.png".to_owned();
            clips.prepare(&draft, 1);
            assert!(!clips.ensure_clip(&media, &draft, &id));
            assert!(clips.take_failed().is_empty());

            // A clip that opens after all is no longer named.
            let draft = cuts(1);
            let mut clips = OpenClips::new();
            clips.prepare(&draft, 0);
            assert!(!clips.ensure_clip(&media, &draft, &id));
            assert!(clips.ensure_clip(&counted_media(), &draft, &id));
            assert!(clips.take_failed().is_empty());
            opens();
        }

        /// A movie of `count` photos, one second each, on one row.
        fn slideshow(count: i64) -> Draft {
            let path =
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../engine/fixtures/pattern.png");
            let mut draft = Draft::empty("slides");
            let mut video = MaterialVideo::new("still");
            video.path = path.display().to_string();
            draft.materials.videos.push(video);
            for place in 0..count {
                let mut segment = Segment::new(
                    format!("photo-{place}"),
                    "still",
                    TimeRange::new(place * 1_000_000, 1_000_000),
                );
                segment.source_range = Some(TimeRange::new(0, 1_000_000));
                draft.tracks[0].segments.push(segment);
            }
            draft
        }

        #[test]
        fn a_run_that_only_goes_forward_closes_the_clips_it_has_passed() {
            use cutlass_model::Micros;

            use super::super::video_layers;

            let mut media = ReaderFactory::new();
            media.register_container(probe_still, open_counted);
            media.decoders_mut().register(CodecId::Png, open_png);
            let draft = slideshow(12);
            // Four frames a second through the whole movie.
            let times = || (0..48).map(|frame| Micros(frame * 250_000));

            // As it was: every photo is still open at the last frame.
            let mut all = OpenClips::new();
            for time in times() {
                begin(&mut all, &draft);
                video_layers(&draft, &media, 16, 16, time, &mut all);
            }
            assert_eq!(all.open_count(), 12);
            opens();

            // Going forward, only the photo on screen and those of the last
            // second stay open, and none is opened twice.
            let mut forward = OpenClips::new();
            let mut most = 0;
            for time in times() {
                forward.forward_to(time);
                begin(&mut forward, &draft);
                let drawn = video_layers(&draft, &media, 16, 16, time, &mut forward).len();
                assert_eq!(drawn, 1, "the photo at {time:?} is drawn");
                most = most.max(forward.open_count());
            }
            assert!(most <= 3, "{most} photos open at once");
            assert_eq!(forward.wanted.len(), forward.open_count());
            let once = opens();

            // A photo drawn again after it was closed opens again.
            forward.forward_to(Micros(12_000_000));
            begin(&mut forward, &draft);
            assert!(forward.ensure_clip(&media, &draft, &SegmentId::new("photo-0")));
            assert!(opens() > 0, "a closed clip opens again");

            // The same walk without closing opens each file as often.
            let mut kept = OpenClips::new();
            for time in times() {
                begin(&mut kept, &draft);
                video_layers(&draft, &media, 16, 16, time, &mut kept);
            }
            assert_eq!(opens(), once);
        }

        #[test]
        fn a_clip_drawn_on_and_off_within_a_second_stays_open() {
            use cutlass_model::Micros;

            let mut media = ReaderFactory::new();
            media.register_container(probe_still, open_counted);
            media.decoders_mut().register(CodecId::Png, open_png);
            let draft = slideshow(1);
            let id = SegmentId::new("photo-0");
            let mut clips = OpenClips::new();
            clips.forward_to(Micros(0));
            begin(&mut clips, &draft);
            assert!(draw(&mut clips, &media, &draft, &id));
            opens();
            // Left out of frames for exactly a second, then drawn.
            clips.forward_to(Micros(500_000));
            begin(&mut clips, &draft);
            clips.forward_to(Micros(1_000_000));
            begin(&mut clips, &draft);
            assert!(draw(&mut clips, &media, &draft, &id));
            assert_eq!(opens(), 0);
            // Left out for longer: closed, with nothing kept about it.
            clips.forward_to(Micros(2_000_001));
            assert_eq!(clips.open_count(), 0);
            assert!(clips.wanted.is_empty());
            opens();
        }

        #[test]
        fn a_compound_and_its_clips_close_by_the_time_of_the_movie() {
            use cutlass_model::Micros;

            let mut media = ReaderFactory::new();
            media.register_container(probe_still, open_counted);
            media.decoders_mut().register(CodecId::Png, open_png);
            let inner = slideshow(3);
            let outer = Draft::empty("outer");
            let nest = NestKey::Clip(SegmentId::new("nest"));
            let mut clips = OpenClips::new();
            clips.forward_to(Micros(0));
            for (place, at) in [(0, 0), (1, 1_000_000), (2, 2_000_000)] {
                clips.forward_to(Micros(at));
                begin(&mut clips, &outer);
                let child = clips.child(&nest);
                child.prepare(&inner, 1);
                let id = SegmentId::new(format!("photo-{place}"));
                assert!(draw(child, &media, &inner, &id));
            }
            // At 2 s the first photo was last drawn two seconds ago.
            clips.forward_to(Micros(2_000_000));
            assert_eq!(clips.open_count(), 2);
            // The compound itself goes once the movie is a second past it.
            clips.forward_to(Micros(3_000_001));
            assert_eq!(clips.open_count(), 0);
            assert!(clips.nests.is_empty());
            opens();
        }

        #[test]
        fn a_long_run_of_cuts_is_opened_ahead_to_its_end() {
            use cutlass_model::Micros;

            use super::super::video_layers;

            let media = counted_media();
            let count = i64::try_from(IDLE_OPEN).expect("count") * 2;
            let draft = slideshow(count);
            let mut clips = OpenClips::new();
            for place in 0..count - 1 {
                let time = Micros(place * 1_000_000 + 500_000);
                begin(&mut clips, &draft);
                video_layers(&draft, &media, 16, 16, time, &mut clips);
                clips.preroll(&media, &draft, 1, time, Micros(1_000_000));
                for id in [place, place + 1] {
                    let id = SegmentId::new(format!("photo-{id}"));
                    assert!(clips.sources.contains_key(&id), "{id:?} at {time:?}");
                }
                assert!(clips.open_count() <= IDLE_OPEN + 2);
            }
            opens();
        }

        /// A movie of photos in rows: each row is `count` clips of
        /// `length` microseconds, one after another from the start.
        fn montage(rows: &[(i64, i64)]) -> Draft {
            let path =
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../engine/fixtures/pattern.png");
            let mut draft = Draft::empty("montage");
            let mut video = MaterialVideo::new("still");
            video.path = path.display().to_string();
            draft.materials.videos.push(video);
            for (row, (length, count)) in rows.iter().enumerate() {
                if row > 0 {
                    draft
                        .tracks
                        .push(cutlass_model::Track::main(format!("row{row}")));
                }
                for place in 0..*count {
                    let mut segment = Segment::new(
                        format!("r{row}c{place}"),
                        "still",
                        TimeRange::new(place * length, *length),
                    );
                    segment.source_range = Some(TimeRange::new(0, *length));
                    draft.tracks[row].segments.push(segment);
                }
            }
            draft
        }

        /// Play `draft` to `end` at 30 frames a second with `most` clips
        /// kept open, as the preview does: each frame is drawn, then the
        /// clips of the next second are opened ahead. Returns the files
        /// that frames after the first had to open themselves, and the
        /// most clips open at once.
        fn played(draft: &Draft, end: i64, most: usize) -> (u32, usize) {
            use cutlass_model::Micros;

            use super::super::video_layers;

            let media = counted_media();
            let mut clips = OpenClips::new();
            clips.keep_open(most);
            opens();
            let (mut late, mut held) = (0, 0);
            for frame in 0.. {
                let time = Micros(frame * 1_000_000 / 30);
                if time.0 >= end {
                    break;
                }
                begin(&mut clips, draft);
                video_layers(draft, &media, 16, 16, time, &mut clips);
                let opened = opens();
                if frame > 0 {
                    late += opened;
                }
                clips.preroll(&media, draft, 1, time, Micros(1_000_000));
                opens();
                held = held.max(clips.open_count());
            }
            (late, held)
        }

        #[test]
        fn rows_of_quick_cuts_are_opened_ahead_at_a_phones_count() {
            // Rows as (clip length, clips), and the clips kept open.
            let cases: [(&[(i64, i64)], usize); 10] = [
                (&[(500_000, 18), (500_000, 18)], 8),
                (&[(300_000, 38), (300_000, 38)], 8),
                (&[(500_000, 12), (500_000, 12), (500_000, 12)], 8),
                (
                    &[
                        (1_000_000, 6),
                        (1_000_000, 6),
                        (1_000_000, 6),
                        (1_000_000, 6),
                    ],
                    8,
                ),
                (&[(100_000, 60)], 8),
                (&[(133_333, 44)], 8),
                (&[(250_000, 24), (500_000, 12)], 8),
                (&[(1_000_000, 40)], 8),
                (&[(200_000, 30), (200_000, 30)], 16),
                (
                    &[(500_000, 12), (500_000, 12), (500_000, 12), (500_000, 12)],
                    16,
                ),
            ];
            for (rows, most) in cases {
                let draft = montage(rows);
                let end = rows[0].0 * rows[0].1;
                let (late, held) = played(&draft, end, most);
                assert_eq!(late, 0, "{rows:?} with {most}: opened on their own frame");
                // No more than the count besides what is on screen, this
                // frame's and the one before's.
                assert!(held <= most + rows.len() * 2, "{rows:?}: {held} open");
            }
        }

        #[test]
        fn layers_that_fill_the_count_stay_open_across_a_cut() {
            for layers in [7_i64, 8, 10] {
                // A main row of two-second photos under layers that stay.
                let mut rows = vec![(2_000_000, 10)];
                rows.extend((0..layers).map(|_| (20_000_000, 1)));
                let draft = montage(&rows);
                let (late, held) = played(&draft, 20_000_000, 8);
                assert_eq!(late, 0, "{layers} layers: opened on their own frame");
                let layers = usize::try_from(layers).expect("layers");
                assert!(held <= 8 + layers + 2, "{layers} layers: {held} open");
            }
        }

        #[test]
        fn a_clip_on_screen_is_not_closed_for_one_drawn_before_it() {
            use cutlass_model::Micros;

            use super::super::video_layers;

            // Nine rows show a photo each, and the frame draws the first
            // row's new clip before it has asked for the others again.
            let mut rows = vec![(1_000_000, 2)];
            rows.extend((0..8).map(|_| (2_000_000, 1)));
            let draft = montage(&rows);
            let media = counted_media();
            let mut clips = OpenClips::new();
            clips.keep_open(8);
            begin(&mut clips, &draft);
            video_layers(&draft, &media, 16, 16, Micros(0), &mut clips);
            assert_eq!(clips.open_count(), 9);
            opens();
            begin(&mut clips, &draft);
            video_layers(&draft, &media, 16, 16, Micros(1_000_000), &mut clips);
            let opened = opens();
            // The new clip alone opens; a still opens its file twice.
            let mut one = OpenClips::new();
            one.prepare(&draft, 1);
            assert!(one.ensure_clip(&media, &draft, &SegmentId::new("r0c1")));
            assert_eq!(opened, opens(), "only the new clip opens");
            for row in 1..9 {
                let id = SegmentId::new(format!("r{row}c0"));
                assert!(clips.sources.contains_key(&id), "{id:?}");
            }
        }

        #[test]
        fn a_preview_keeps_only_the_clips_near_the_time_it_shows() {
            let media = counted_media();
            let draft = cuts(40);
            let mut clips = OpenClips::new();
            // A frame asks for clips it draws; opening ahead is no frame.
            let ahead = |clips: &mut OpenClips, places: std::ops::Range<usize>| {
                for place in places {
                    let id = SegmentId::new(format!("cut{place}"));
                    assert!(clips.ensure_clip(&media, &draft, &id), "clip {place}");
                }
            };
            let ask = |clips: &mut OpenClips, places: std::ops::Range<usize>| {
                begin(clips, &draft);
                for place in places {
                    let id = SegmentId::new(format!("cut{place}"));
                    assert!(draw(clips, &media, &draft, &id), "clip {place}");
                }
            };
            for place in 0..40 {
                ask(&mut clips, place..place + 1);
                clips.close_all_but(4);
                assert!(clips.open_count() <= 4, "{} open", clips.open_count());
            }
            opens();
            // Back over the last cuts finds them open.
            ask(&mut clips, 36..40);
            assert_eq!(opens(), 0);

            // Play draws a frame, then opens ahead for the next: a second of
            // quick cuts is more than are kept, and none is closed only to
            // be opened again on the next frame.
            for _ in 0..3 {
                ask(&mut clips, 10..11);
                clips.close_all_but(4);
                ahead(&mut clips, 10..20);
            }
            assert_eq!(clips.open_count(), 10);
            let once = opens();
            for _ in 0..3 {
                ask(&mut clips, 10..11);
                clips.close_all_but(4);
                ahead(&mut clips, 10..20);
            }
            assert_eq!(opens(), 0, "{once} opens the first time");
            // Once play has stopped they go.
            for _ in 0..3 {
                ask(&mut clips, 10..11);
                clips.close_all_but(4);
            }
            assert_eq!(clips.open_count(), 4);
        }

        #[test]
        fn compounds_on_screen_stay_open_when_a_new_one_comes_in() {
            let media = counted_media();
            let (outer, inner) = (cuts(1), cuts(1));
            let mut clips = OpenClips::new();
            clips.keep_open(8);
            let draw = |clips: &mut OpenClips, nests: &[usize]| {
                begin(clips, &outer);
                for nest in nests {
                    let id = SegmentId::new(format!("nest{nest}"));
                    let child = clips.child(&NestKey::Clip(id));
                    child.prepare(&inner, 1);
                    assert!(draw(child, &media, &inner, &SegmentId::new("cut0")));
                }
            };
            draw(&mut clips, &[0]);
            let one = opens();
            draw(&mut clips, &[0, 1, 2, 3, 4, 5, 6, 7, 8]);
            opens();
            // The new one is asked for before those still on screen.
            draw(&mut clips, &[9, 1, 2, 3, 4, 5, 6, 7, 8]);
            assert_eq!(opens(), one, "only the new compound opens");
            // Compounds shown one after another do not pile up.
            for nest in 10..40 {
                draw(&mut clips, &[nest]);
            }
            // The last two frames' own are open past the count.
            assert!(clips.nests.len() <= 10, "{} open", clips.nests.len());
            opens();
        }

        #[test]
        fn a_compound_out_of_view_closes_with_its_clips() {
            let media = counted_media();
            let inner = cuts(8);
            let mut clips = OpenClips::new();
            let outer = cuts(1);
            let show = |clips: &mut OpenClips, nest: usize, places: usize| {
                begin(clips, &outer);
                let id = SegmentId::new(format!("nest{nest}"));
                let child = clips.child(&NestKey::Clip(id));
                child.prepare(&inner, 1);
                for place in 0..places {
                    let id = SegmentId::new(format!("cut{place}"));
                    assert!(draw(child, &media, &inner, &id));
                }
                clips.close_all_but(2);
            };
            for nest in 0..6 {
                show(&mut clips, nest, 8);
                // Only what the last two frames drew is past the count.
                assert!(clips.nests.len() <= 2);
                assert!(clips.open_count() <= 16);
            }
            // The last compound stays on with one of its clips.
            for _ in 0..2 {
                show(&mut clips, 5, 1);
            }
            assert_eq!(clips.open_count(), 2);
            opens();
        }

        #[test]
        fn a_clip_opens_ahead_of_the_transition_into_it_not_of_its_cut() {
            use cutlass_model::{MaterialTransition, Micros};

            let mut media = ReaderFactory::new();
            media.register_container(probe_still, open_counted);
            media.decoders_mut().register(CodecId::Png, open_png);
            let path =
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../engine/fixtures/pattern.png");
            let mut draft = Draft::empty("ahead");
            let mut video = MaterialVideo::new("still");
            video.path = path.display().to_string();
            draft.materials.videos.push(video);
            for (id, start) in [("first", 0), ("next", 10_000_000)] {
                let mut segment = Segment::new(id, "still", TimeRange::new(start, 10_000_000));
                segment.source_range = Some(TimeRange::new(0, 10_000_000));
                draft.tracks[0].segments.push(segment);
            }
            let next = SegmentId::new("next");
            let opened = |draft: &Draft, time: i64| {
                let mut clips = OpenClips::new();
                clips.preroll(&media, draft, 1, Micros(time), Micros(1_000_000));
                clips.sources.contains_key(&next)
            };
            // A plain cut at 10 s: a second before it.
            assert!(!opened(&draft, 8_900_000));
            assert!(opened(&draft, 9_000_000));
            // Four seconds of blend over the cut first show it at 8 s.
            draft.materials.transitions.push(MaterialTransition {
                id: "blend".into(),
                effect_id: "cutlass-dissolve".to_owned(),
                duration: Micros(4_000_000),
                is_overlap: true,
                ..MaterialTransition::default()
            });
            draft.tracks[0].segments[0]
                .extra_material_refs
                .push("blend".into());
            assert!(!opened(&draft, 6_900_000));
            assert!(opened(&draft, 7_000_000));
            opens();
        }

        #[test]
        fn a_photo_opens_at_the_still_edge_and_again_when_it_changes() {
            use cutlass_model::Micros;
            use cutlass_picture::Picture;

            let mut media = ReaderFactory::new();
            media.register_container(probe_still, open_counted);
            media.decoders_mut().register(CodecId::Png, open_png);
            let path =
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../engine/fixtures/pattern.png");
            let mut draft = Draft::empty("edge");
            let mut video = MaterialVideo::new("still");
            video.path = path.display().to_string();
            draft.materials.videos.push(video);
            let mut segment = Segment::new("still", "still", TimeRange::new(0, 100));
            segment.source_range = Some(TimeRange::new(0, 100));
            draft.tracks[0].segments.push(segment);
            let id = SegmentId::new("still");
            let size = |clips: &OpenClips| {
                let source = clips.sources.get(&id).expect("open");
                source.set_patient(true);
                let Picture::Cpu(bytes) = source.picture_at(Micros(0)).expect("picture") else {
                    panic!("cpu picture");
                };
                (bytes.width(), bytes.height())
            };

            // Export's clips leave a photo at its full size.
            let mut clips = OpenClips::new();
            clips.prepare(&draft, 1);
            assert!(clips.ensure_clip(&media, &draft, &id));
            assert_eq!(size(&clips), (16, 16));

            // A new edge closes the clip; it opens again at that edge, and a
            // later revision keeps it open at it.
            clips.set_still_edge(8);
            clips.prepare(&draft, 2);
            assert!(clips.ensure_clip(&media, &draft, &id));
            assert_eq!(size(&clips), (8, 8));
            opens();
            clips.prepare(&draft, 3);
            assert!(clips.ensure_clip(&media, &draft, &id));
            assert_eq!(opens(), 0);
            assert_eq!(size(&clips), (8, 8));
        }

        #[test]
        fn a_read_ahead_set_on_the_clips_holds_in_nested_ones_too() {
            let mut media = ReaderFactory::new();
            media.register_container(probe_still, open_counted);
            media.decoders_mut().register(CodecId::Png, open_png);
            let path =
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../engine/fixtures/pattern.png");
            let mut draft = Draft::empty("ahead");
            let mut video = MaterialVideo::new("still");
            video.path = path.display().to_string();
            draft.materials.videos.push(video);
            let mut segment = Segment::new("still", "still", TimeRange::new(0, 100));
            segment.source_range = Some(TimeRange::new(0, 100));
            draft.tracks[0].segments.push(segment);
            let id = SegmentId::new("still");
            let nest = NestKey::Clip("nest".into());

            let mut clips = OpenClips::new();
            assert_eq!(clips.read_ahead(), super::super::READ_AHEAD);
            assert_eq!(clips.child(&nest).read_ahead(), super::super::READ_AHEAD);
            clips.prepare(&draft, 1);
            assert!(clips.ensure_clip(&media, &draft, &id));

            // The open clips were reading the old number ahead, so they close.
            clips.set_read_ahead(2);
            assert_eq!(clips.read_ahead(), 2);
            assert!(clips.sources.is_empty() && clips.nests.is_empty());
            assert_eq!(clips.child(&nest).read_ahead(), 2);
            // The same number again leaves them open.
            assert!(clips.ensure_clip(&media, &draft, &id));
            clips.set_read_ahead(2);
            assert!(!clips.sources.is_empty() && !clips.nests.is_empty());
            // None at all would never decode a picture on the thread.
            clips.set_read_ahead(0);
            assert_eq!(clips.read_ahead(), 1);
            assert_eq!(clips.child(&nest).read_ahead(), 1);
            opens();
        }
    }
}
