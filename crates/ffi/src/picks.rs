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
use cutlass_eval::{MatteAsk, RemoveAsk};
use cutlass_model::{MaterialId, MaterialRef, Micros};
use cutlass_picks::PickModel;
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
}

/// Auto removal's model on a phone for a video: portrait matting, which
/// runs on every frame there in a fraction of the time the desktop's
/// model takes (on a Pixel 6 Pro, BiRefNet_lite took 19 s a 720 by 1280
/// frame on its CPU).
pub const PHONE_AUTO: PickModel = PickModel::Portrait;

/// Auto removal's model on a phone for a photo: the desktop's own
/// (BiRefNet_lite), so a photo is cut as the desktop cuts it, any subject
/// and not only people. One picture is worth its second or so.
pub const PHONE_AUTO_PHOTO: PickModel = PickModel::Auto;

/// Auto removal's model on a phone for a clip that is a photo (`still`)
/// or not.
#[must_use]
pub const fn phone_auto(still: bool) -> PickModel {
    if still { PHONE_AUTO_PHOTO } else { PHONE_AUTO }
}

impl PhonePickFeature {
    /// The models it needs.
    #[must_use]
    pub fn models(self) -> &'static [PickModel] {
        use cutlass_vision::Part;
        match self {
            Self::AutoRemoval => &[PHONE_AUTO],
            Self::AutoRemovalPhoto => &[PHONE_AUTO_PHOTO],
            Self::CustomRemoval => &[PickModel::Select, PickModel::Follow],
            Self::AiRemove => &[PickModel::Select, PickModel::Follow, PickModel::Inpaint],
            Self::Tracking => &[
                PickModel::Track,
                PickModel::Detect(Part::Face),
                PickModel::Detect(Part::Body),
                PickModel::Detect(Part::Hand),
                PickModel::Select,
            ],
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::AutoRemoval | Self::AutoRemovalPhoto => "Auto removal",
            Self::CustomRemoval => "Custom removal",
            Self::AiRemove => "AI remove",
            Self::Tracking => "Tracking",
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
    let models = home.models();
    let files: Vec<_> = feature
        .models()
        .iter()
        .filter(|model| !model.ready(&models))
        .flat_map(|model| model.downloads())
        .collect();
    let total: u64 = files.iter().map(|file| file.bytes).sum::<u64>().max(1);
    let mut before = 0_u64;
    for file in files {
        let fetched = cutlass_download::fetch_model(file, &models, cancelled, &|share| {
            #[allow(clippy::cast_precision_loss)]
            let done = (before as f32 + share * file.bytes as f32) / total as f32;
            fraction(done.min(1.0));
        })
        .map_err(|reason| {
            if cancelled() {
                refused("stopped")
            } else {
                refused(format!("the model did not download: {reason}"))
            }
        })?;
        cutlass_picks::models::install(file, &fetched, &models.join(file.folder))
            .map_err(|reason| refused(format!("the model is not usable: {reason}")))?;
        before += file.bytes;
    }
    fraction(1.0);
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

/// A clip's matte or filled video to make, off the editor's thread.
pub struct PhonePickJob {
    making: Making,
    root: PathBuf,
    models: PathBuf,
    readers: ReaderFactory,
}

impl PhonePickJob {
    /// Whether it makes AI remove's filled video rather than a matte.
    #[must_use]
    pub fn removes(&self) -> bool {
        matches!(self.making, Making::Removed(_))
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
        let encoders = crate::encoders();
        // The GPU's kept buffers go back to the phone before and after:
        // what an earlier job kept, and this one's, would otherwise stay
        // (up to 2 GB), and a full-size photo, or the next job, needs it.
        let_go_of_gpu_memory();
        let made = match &self.making {
            Making::Matte(ask) => cutlass_picks::jobs::make_matte(
                &dir(phone_auto(ask.still)),
                if ask.still {
                    cutlass_picks::jobs::AutoMatter::Subject
                } else {
                    cutlass_picks::jobs::AutoMatter::Portrait
                },
                &dir(PickModel::Follow),
                compute,
                &self.readers,
                &encoders,
                ask,
                &self.root,
                loaded,
                progress,
            ),
            Making::Removed(ask) => cutlass_picks::jobs::make_removed(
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
        let_go_of_gpu_memory();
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

/// Frees the GPU's kept buffers, saying how much went.
fn let_go_of_gpu_memory() {
    let freed = cutlass_vision::let_go_of_gpu_memory();
    if freed > 0 {
        cutlass_logger::info!("picks: the GPU let {} MB go", freed >> 20);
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
            Some(MaterialRef::Video(_))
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
            Some(MaterialRef::Video(_))
        ) {
            return None;
        }
        let matting = segment_matting(draft, segment);
        let made = matting.as_ref().is_some_and(|matting| {
            matting.ready()
                && cutlass_eval::matte_ask(draft, Some(self.root()), segment_id)
                    .is_ok_and(|ask| cutlass_eval::made_matte(self.root(), &ask).is_some())
        });
        Some(match matting {
            None => PhoneMatting {
                mode: None,
                feather: 0.0,
                clean_up: 0.0,
                picks: Vec::new(),
                made: false,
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
        let model = match ask.matting.mode {
            MattingMode::Auto => phone_auto(ask.still),
            MattingMode::Custom => PickModel::Follow,
        };
        if !model.ready(&home.models()) {
            return Err(refused("the Remove BG model is not on this phone"));
        }
        Ok(Some(PhonePickJob {
            making: Making::Matte(ask),
            root: self.root().to_path_buf(),
            models: home.models(),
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
            let model = match matting.mode {
                MattingMode::Auto => phone_auto(ask.still),
                MattingMode::Custom => PickModel::Follow,
            };
            if !model.ready(&home.models()) {
                return Err(refused("the Remove BG model is not on this phone"));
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
        if self.removal_of(segment_id).is_some_and(|r| r.on) {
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
