//! Tracking on a phone: a text, sticker or shape follows a face, a body, a
//! hand or a picked region of the video under it. The box around the
//! target starts where the item sits; a detector finds a face, body or
//! hand there ([`PhoneFinding`]), a tap finds the object under it, or the
//! user drags the box. The video is tracked off the editor's thread
//! ([`PhoneTracking`]) and the item made to follow in one undo step, as on
//! the desktop. The shared side is `cutlass_picks::track` and
//! `cutlass_eval::track_clip`.

use std::path::PathBuf;

use cutlass_engine::ReaderFactory;
use cutlass_eval::{TrackAsk, TrackError, TrackSpan};
use cutlass_model::{Draft, FollowWith, MaterialId, Micros, TrackMode, TrackPath};
use cutlass_picks::PickModel;
use cutlass_picks::select::{CanvasBox, ClipBox, FrameKey};
use cutlass_session::{Request, SegmentId};
use cutlass_storage::Home;
use cutlass_vision::{Detector, Part};

use crate::{FfiError, PhoneHost, PhoneTap, clip, media};

fn refused(reason: impl Into<String>) -> FfiError {
    FfiError::Refused {
        reason: reason.into(),
    }
}

fn from_picks(refused: cutlass_picks::Refused) -> FfiError {
    FfiError::Refused { reason: refused.0 }
}

/// What an item follows: the video clip tracked, and whether its mask
/// follows rather than the item.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhoneFollowing {
    pub target: SegmentId,
    pub by_mask: bool,
}

/// Where a new track for an item starts: the video under it, and a box on
/// the canvas around where the item sits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhoneTrackStart {
    pub low: (f64, f64),
    pub high: (f64, f64),
}

/// A face, body or hand to find in the video under an item, off the
/// editor's thread.
pub struct PhoneFinding {
    key: FrameKey,
    draft: Draft,
    target: SegmentId,
    time: Micros,
    /// The item's middle on the canvas: of several found, the nearest.
    hint: Option<(f64, f64)>,
    readers: ReaderFactory,
}

impl PhoneFinding {
    /// The box on the canvas around the `detector`'s part nearest the
    /// item; `None` when there is none at that frame.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] when the frame cannot be read.
    pub fn find(&self, detector: &Detector) -> Result<Option<CanvasBox>, FfiError> {
        let (found, width, height) =
            cutlass_picks::select::find_parts(detector, &self.readers, &self.key)
                .map_err(from_picks)?;
        let Some(back) = self.back() else {
            return Ok(None);
        };
        let boxes: Vec<CanvasBox> = found
            .iter()
            .map(|f| cutlass_picks::select::canvas_box(&back, f, width, height))
            .collect();
        Ok(cutlass_picks::select::nearest(&boxes, self.hint))
    }

    /// A box in the video's own picture as a box on the canvas.
    #[must_use]
    pub fn on_canvas(&self, clip_box: ClipBox) -> Option<CanvasBox> {
        let back = self.back()?;
        Some(cutlass_picks::select::canvas_box_of_clip(&back, clip_box))
    }

    fn back(&self) -> Option<impl Fn((f64, f64)) -> (f64, f64) + use<>> {
        let (segment, _) = cutlass_picks::placed(&self.draft, &self.target)?;
        cutlass_picks::select::canvas_of_clip(
            &self.draft,
            segment,
            self.time,
            cutlass_picks::pick::canvas_pixels(&self.draft),
        )
    }
}

/// Load `part`'s detector from the `Models` folder. Quick: it runs on the
/// CPU.
///
/// # Errors
///
/// [`FfiError::Refused`] when it is not downloaded or does not load.
pub fn load_detector(home: &Home, part: Part) -> Result<Detector, FfiError> {
    let dir = home.models().join(PickModel::Detect(part).folder());
    let name = cutlass_picks::select::part_name(part);
    if !PickModel::Detect(part).ready_in(&dir) {
        return Err(refused(format!("the {name} detector is not on this phone")));
    }
    Detector::load(&dir, part).map_err(|error| {
        cutlass_logger::error!("{name} detector: {error}");
        refused(format!("the {name} detector could not be loaded"))
    })
}

/// A track to follow through the video, off the editor's thread.
pub struct PhoneTracking {
    ask: TrackAsk,
    draft: Draft,
    root: PathBuf,
    readers: ReaderFactory,
    item: SegmentId,
    revision: u64,
    models: PathBuf,
}

impl PhoneTracking {
    /// Follow the box through the video, steered by the box tracker when
    /// it is downloaded. `progress` hears the share done and stops the
    /// job by answering `false`.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] with why, or "stopped".
    pub fn run(&self, progress: &mut dyn FnMut(f32) -> bool) -> Result<TrackPath, FfiError> {
        let dir = self.models.join(PickModel::Track.folder());
        cutlass_picks::jobs::with_box_tracker(Some(&dir), |finders| {
            cutlass_eval::track_clip(
                &self.readers,
                &self.draft,
                Some(&self.root),
                &self.ask,
                finders,
                progress,
            )
        })
        .map_err(|error| match error {
            TrackError::Stopped => refused("stopped"),
            error => {
                cutlass_logger::error!("tracking: {error}");
                refused(format!("the video could not be tracked: {error}"))
            }
        })
    }
}

impl PhoneHost {
    /// What item `item` follows, when it follows a track.
    #[must_use]
    pub fn following(&self, item: &SegmentId) -> Option<PhoneFollowing> {
        let (target, by_mask) = cutlass_picks::track::followed(self.draft(), item)?;
        Some(PhoneFollowing { target, by_mask })
    }

    /// The video item `item` is drawn over at `time`, which a track for it
    /// follows.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] when the item cannot follow or no video is
    /// under it there.
    pub fn track_target(&self, item: &SegmentId, time: Micros) -> Result<SegmentId, FfiError> {
        cutlass_picks::track::video_below(self.draft(), item, time).map_err(from_picks)
    }

    /// The box a new track for `item` starts with at `time`: around where
    /// the item sits.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] when it cannot follow there.
    pub fn track_start(&self, item: &SegmentId, time: Micros) -> Result<PhoneTrackStart, FfiError> {
        clip::unlocked(self.draft(), item)?;
        self.track_target(item, time)?;
        let canvas = cutlass_picks::track::canvas_size(self.draft());
        let (center, size) =
            match cutlass_editor::stage_box(self.draft(), item, time, &self.sizes()) {
                Some(stage) => (
                    (stage.center_x, stage.center_y),
                    (stage.width, stage.height),
                ),
                None => ((f64::NAN, f64::NAN), (f64::NAN, f64::NAN)),
            };
        let (low, high) = cutlass_picks::track::first_box(center, size, canvas);
        Ok(PhoneTrackStart { low, high })
    }

    /// The frame of the video under `item` at `time`, to find a part or a
    /// tapped object in.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] when no video is under it there.
    pub fn finding(&self, item: &SegmentId, time: Micros) -> Result<PhoneFinding, FfiError> {
        let target = self.track_target(item, time)?;
        let key = self.pick_frame(&target, time)?;
        let hint = cutlass_editor::stage_box(self.draft(), item, time, &self.sizes())
            .map(|stage| (stage.center_x, stage.center_y))
            .filter(|(x, y)| x.is_finite() && y.is_finite());
        Ok(PhoneFinding {
            key,
            draft: self.draft().clone(),
            target,
            time,
            hint,
            readers: self.preview.readers().clone(),
        })
    }

    /// The tap at canvas `x`, `y` on the video under `item`, to find the
    /// object there with MobileSAM.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] when the tap is off the video.
    pub fn track_selecting(
        &self,
        item: &SegmentId,
        time: Micros,
        x: f64,
        y: f64,
    ) -> Result<crate::PhoneSelecting, FfiError> {
        let target = self.track_target(item, time)?;
        self.selecting(&target, time, &[PhoneTap { x, y, keep: true }])
    }

    /// The track that makes `item` follow what the canvas box `(low,
    /// high)` holds in the video under it at `time`, to run off the
    /// editor's thread.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] when the box is off the video, or a clip is
    /// locked.
    pub fn tracking(
        &self,
        home: &Home,
        item: &SegmentId,
        time: Micros,
        low: (f64, f64),
        high: (f64, f64),
    ) -> Result<PhoneTracking, FfiError> {
        clip::unlocked(self.draft(), item)?;
        let target = self.track_target(item, time)?;
        clip::unlocked(self.draft(), &target)?;
        let ordered = (
            (low.0.min(high.0), low.1.min(high.1)),
            (low.0.max(high.0), low.1.max(high.1)),
        );
        let corners = cutlass_picks::track::box_corners(self.draft(), &target, time, ordered)
            .map_err(from_picks)?;
        Ok(PhoneTracking {
            ask: TrackAsk {
                segment_id: target,
                at: time,
                corners,
                mode: TrackMode::Object,
                span: TrackSpan::Both,
            },
            draft: self.draft().clone(),
            root: self.root().to_path_buf(),
            readers: self.preview.readers().clone(),
            item: item.clone(),
            revision: self.revision(),
            models: home.models(),
        })
    }

    /// Make the item of `tracking` follow `path`, one undo step. Refused
    /// when the project changed meanwhile.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] with why; the draft is unchanged.
    pub fn land_tracking(
        &mut self,
        tracking: &PhoneTracking,
        path: TrackPath,
    ) -> Result<(), FfiError> {
        if self.revision() != tracking.revision {
            return Err(refused("the project changed while the video was tracked"));
        }
        if path.samples.is_empty() {
            return Err(refused("the target was lost at once; draw the box again"));
        }
        let tracking_id = MaterialId::new(media::fresh(&media::ids(self.draft()), "tracking"));
        self.apply(
            self.revision(),
            &[Request::Track {
                target: tracking.ask.segment_id.clone(),
                followers: vec![tracking.item.clone()],
                tracking_id,
                anchor: tracking.ask.at,
                path,
                masks: Vec::new(),
                with: FollowWith::default(),
            }],
        )?;
        Ok(())
    }

    /// Stop `item` following its track, one undo step.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] when it follows none or is locked.
    pub fn stop_following(&mut self, item: &SegmentId) -> Result<(), FfiError> {
        clip::unlocked(self.draft(), item)?;
        if self.following(item).is_none() {
            return Err(refused("the item follows no track"));
        }
        self.apply(
            self.revision(),
            &[Request::Untrack {
                segment_id: item.clone(),
            }],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
