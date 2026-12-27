//! Click-to-select on the preview: the user clicks the object in the
//! selected clip, and the clip is cut down to it.
//!
//! Picking starts on the frame under the playhead. Each click adds a point
//! (a plain click keeps, a shift-click removes) and runs a job: the model
//! loads once and stays, the clip's own frame is decoded and read once per
//! frame, and the clicks so far become one `SetSelection`. A result for a
//! project that moved meanwhile is dropped.

use std::path::PathBuf;

use cutlass_engine::ReaderFactory;
use cutlass_model::{MaterialId, MaterialRef, Micros, SegmentId};
use cutlass_picks::select::{
    CanvasBox, ClipClick, FrameKey, SelectModel, canvas_box, canvas_of_clip, find_parts, nearest,
};
use cutlass_session::Request;
use cutlass_vision::{Part, SelectJob};

use super::{Landing, Shell, ShellError};

/// The folder inside `Models` that holds the selection model.
pub(crate) use cutlass_picks::models::SELECT_FOLDER as VISION_FOLDER;

/// The selection model, and the frame it last read.
pub(crate) type VisionModel = SelectModel;

/// The object being picked: the clip, the frame, and the clicks so far.
#[derive(Clone, Debug, PartialEq)]
pub struct Picking {
    pub segment_id: SegmentId,
    /// The timeline time picking started at.
    pub time: Micros,
    source: Micros,
    path: PathBuf,
    pub clicks: Vec<PickClick>,
}

impl Picking {
    /// The source time of the frame being picked on.
    #[must_use]
    pub(crate) fn source(&self) -> Micros {
        self.source
    }
}

/// One click: where it is on the canvas, where that is on the media's
/// whole frame (-1 to 1, y up; the clip's own picture unless it is filled
/// or cropped), and whether it keeps or removes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PickClick {
    pub canvas: (f64, f64),
    pub clip: (f64, f64),
    pub keep: bool,
}

/// The folder holding the selection model: the one in `Models`, or in a
/// debug build the checkout's `local-files` copy when `Models` has none.
pub(super) fn vision_model_dir() -> PathBuf {
    let installed = Shell::home().models().join(VISION_FOLDER);
    if has_weights(&installed) {
        return installed;
    }
    #[cfg(debug_assertions)]
    {
        let checkout =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files/models/vision");
        if has_weights(&checkout) {
            return checkout;
        }
    }
    installed
}

fn has_weights(dir: &std::path::Path) -> bool {
    dir.join(cutlass_vision::MOBILE_SAM_WEIGHTS).is_file()
}

/// Whether the selection model is on this machine.
pub(super) fn vision_model_here() -> bool {
    has_weights(&vision_model_dir())
}

impl Shell {
    /// The object being picked, for the preview to mark its clicks.
    pub fn picking(&self) -> Option<&Picking> {
        self.picking.as_ref()
    }

    /// Whether the selection model is on this machine.
    pub fn vision_model_ready(&self) -> bool {
        vision_model_here()
    }

    /// Whether the selected clip can be picked from: a video clip under the
    /// playhead, unlocked, with the selection model on this machine.
    pub fn pick_enabled(&self) -> bool {
        vision_model_here() && self.pick_target().is_ok()
    }

    /// Start picking an object in the selected clip, on the frame under the
    /// playhead.
    pub fn start_picking(&mut self) -> Result<(), ShellError> {
        if !vision_model_here() {
            return Err(ShellError::Unavailable(
                "the selection model is not on this machine".to_owned(),
            ));
        }
        self.picking = Some(self.pick_target()?);
        self.pick_for = super::PickFor::Matting;
        self.pen = None;
        self.drawing = false;
        Ok(())
    }

    /// Stop picking. The selection made so far stays on the clip.
    pub fn stop_picking(&mut self) {
        self.picking = None;
    }

    /// Add a click at canvas pixel `x`, `y`, keeping the object under it or,
    /// with `keep` false, taking it out, and select again.
    pub fn pick_at(&mut self, x: f64, y: f64, keep: bool) -> Result<(), ShellError> {
        let Some(picking) = self.picking.clone() else {
            return Err(ShellError::Unavailable("not picking an object".to_owned()));
        };
        self.refuse_busy()?;
        let draft = self.session_draft()?;
        let canvas = (
            u32::try_from(draft.canvas_config.width.max(1)).unwrap_or(1),
            u32::try_from(draft.canvas_config.height.max(1)).unwrap_or(1),
        );
        let clicked = self.as_drawn(&picking.segment_id, picking.time, |draft, segment| {
            let clip = cutlass_eval::clip_point(draft, segment, picking.time, canvas, x, y)
                .filter(|(u, v)| (-1.0..=1.0).contains(u) && (-1.0..=1.0).contains(v))?;
            // The model reads the media's whole frame, which a fill, a crop
            // or Auto reframe shows only part of.
            Some(cutlass_eval::whole_frame_point(draft, segment, clip))
        });
        let Some(clicked) = clicked else {
            self.picking = None;
            return Err(ShellError::Unavailable(
                "the clip is not on the timeline".to_owned(),
            ));
        };
        let clip =
            clicked.ok_or_else(|| ShellError::Unavailable("click on the clip".to_owned()))?;
        let mut next = picking;
        next.clicks.push(PickClick {
            canvas: (x, y),
            clip,
            keep,
        });
        self.run_pick(next)
    }

    /// Take the selection off the selected clip.
    pub fn clear_selection(&mut self) -> Result<(), ShellError> {
        let segment_id = self.picture_segment("a selection belongs on a video clip")?;
        self.refuse_locked(&segment_id)?;
        if let Some(picking) = self.picking.as_mut() {
            picking.clicks.clear();
        }
        let material_id = MaterialId::new(self.fresh("selection"));
        self.apply(Request::SetSelection {
            segment_id,
            material_id,
            selection: None,
        })
    }

    /// The selected clip as a picking target at the playhead.
    fn pick_target(&self) -> Result<Picking, ShellError> {
        let segment_id = self.picture_segment("a selection belongs on a video clip")?;
        self.refuse_locked(&segment_id)?;
        self.picking_of(segment_id, self.playhead())
    }

    /// `segment_id`'s frame at timeline `time`, with no clicks yet.
    fn picking_of(&self, segment_id: SegmentId, time: Micros) -> Result<Picking, ShellError> {
        let draft = self.session_draft()?;
        let Some(segment) = super::placed(draft, &segment_id).map(|(segment, _)| segment) else {
            return Err(ShellError::Unavailable(
                "the clip is not on the timeline".to_owned(),
            ));
        };
        if !matches!(
            draft.materials.get(segment.material_id.as_str()),
            Some(MaterialRef::Video(video)) if !video.is_model()
        ) {
            return Err(ShellError::Unavailable(
                "a selection belongs on a video clip".to_owned(),
            ));
        }
        let source = cutlass_engine::placement_of(draft, segment)
            .ok()
            .and_then(|map| cutlass_engine::map_timeline(&map, time).ok())
            .ok_or_else(|| ShellError::Unavailable("move the playhead onto the clip".to_owned()))?;
        let path = self
            .media_file(cutlass_engine::media_path(draft, segment))
            .ok_or_else(|| ShellError::Unavailable("the clip has no media file".to_owned()))?;
        Ok(Picking {
            segment_id,
            time,
            source,
            path,
            clicks: Vec::new(),
        })
    }

    /// Select `picking`'s clicks on a job, and store the result.
    fn run_pick(&mut self, picking: Picking) -> Result<(), ShellError> {
        let session = self.session.as_ref().ok_or(ShellError::NoProject)?;
        let job = SelectJob::start(session);
        let loaded = self.vision.take();
        let readers = self.readers.clone();
        let material_id = MaterialId::new(self.fresh("selection"));
        let asked = picking.clone();
        self.picking = Some(picking);
        let started = self.start_job("Select object", move |progress| {
            let model = match loaded {
                Some(model) => Ok(model),
                None => {
                    progress.stage("Loading the selection model");
                    load_vision()
                }
            };
            let (model, selection) = match model {
                Ok(mut model) => {
                    progress.stage("Finding the object");
                    let selection = pick(&mut model, &readers, &job, &asked);
                    (Some(model), selection)
                }
                Err(error) => (None, Err(error)),
            };
            let landing: Landing = Box::new(move |shell: &mut Shell| {
                if model.is_some() {
                    shell.vision = model;
                }
                let selection = selection?;
                if shell.revision() != Some(job.revision()) {
                    return Err(ShellError::Unavailable(
                        "the project changed while the object was found".to_owned(),
                    ));
                }
                shell.apply(Request::SetSelection {
                    segment_id: asked.segment_id,
                    material_id,
                    selection: Some(selection),
                })
            });
            landing
        });
        if started.is_err() {
            // The job did not take the clicks; take this one back.
            if let Some(picking) = self.picking.as_mut() {
                picking.clicks.pop();
            }
        }
        started
    }
}

impl Shell {
    /// Where a crop of `segment_id` that fills the canvas of `draft` should
    /// have its middle to keep the clip's faces in view, as fractions of
    /// the picture from its top left; `None` when it shows none. A few
    /// frames of the part the clip plays are read, none new after `until`.
    pub fn find_clip_faces(
        &self,
        draft: &cutlass_model::Draft,
        segment_id: &SegmentId,
        until: std::time::Instant,
    ) -> Result<Option<(f64, f64)>, ShellError> {
        let refused = |why: &str| ShellError::Unavailable(why.to_owned());
        let (segment, _) = super::placed(draft, segment_id)
            .ok_or_else(|| refused("the clip is not on the timeline"))?;
        let Some(MaterialRef::Video(video)) = draft.materials.get(segment.material_id.as_str())
        else {
            return Err(refused("faces are looked for in a video or a photo"));
        };
        if video.is_model() {
            return Err(refused("faces are looked for in a video or a photo"));
        }
        let size = |(width, height): (i64, i64)| {
            Some((
                f64::from(u32::try_from(width).ok()?),
                f64::from(u32::try_from(height).ok()?),
            ))
        };
        let canvas = &draft.canvas_config;
        let window = size((i64::from(canvas.width), i64::from(canvas.height)))
            .zip(size((i64::from(video.width), i64::from(video.height))))
            .and_then(|(canvas, media)| cutlass_model::Crop::window(canvas, media, (0.0, 0.0)))
            .map(|crop| (crop.upper_right_x, crop.lower_left_y))
            .ok_or_else(|| refused("the clip has no size"))?;
        let path = self
            .media_file(cutlass_engine::media_path(draft, segment))
            .ok_or_else(|| refused("the clip has no media file"))?;
        if !detector_here(Part::Face) {
            return Err(refused("the face model is not on this machine"));
        }
        let detector = load_detector(Part::Face)?;
        let still = video.kind == "photo";
        let range = segment
            .source_range
            .clone()
            .filter(|range| !still && range.duration.0 > 0 && range.start.0 >= 0)
            .unwrap_or_else(|| {
                cutlass_model::TimeRange::new(0, if still { 1 } else { segment.target.duration.0 })
            });
        Ok(cutlass_picks::select::face_focus(
            &range,
            still,
            window,
            until,
            &mut |source| {
                let path = path.clone();
                let key = FrameKey { path, source };
                let (found, width, height) = find_parts(&detector, &self.readers, &key).ok()?;
                let (w, h) = (f64::from(width.max(1)), f64::from(height.max(1)));
                Some(
                    found
                        .iter()
                        .map(|face| {
                            [
                                f64::from(face.x0) / w,
                                f64::from(face.y0) / h,
                                f64::from(face.x1) / w,
                                f64::from(face.y1) / h,
                            ]
                        })
                        .collect(),
                )
            },
        ))
    }

    /// The selection taps and a box make on `segment_id`'s frame at
    /// timeline `time` (its first frame when `None`), for an agent: the
    /// model downloads first when it is not on this machine, and is kept
    /// for the next call. Slow, so only a host with no screen calls it.
    pub fn select_object_now(
        &mut self,
        segment_id: &SegmentId,
        time: Option<Micros>,
        clicks: &[ClipClick],
        area: Option<cutlass_picks::select::ClipBox>,
        snap: bool,
    ) -> Result<cutlass_agent::Selected, ShellError> {
        if !vision_model_here() {
            let model = &cutlass_picks::models::SELECT_DOWNLOAD;
            let root = Shell::home().models();
            let published = cutlass_download::fetch_model(model, &root, &|| false, &|_| {})
                .map_err(|error| {
                    ShellError::Unavailable(format!(
                        "the selection model did not download: {error}"
                    ))
                })?;
            cutlass_picks::models::install(model, &published, &root.join(model.folder)).map_err(
                |error| {
                    ShellError::Unavailable(format!("the selection model did not install: {error}"))
                },
            )?;
        }
        let draft = self.session_draft()?;
        let segment = super::placed(draft, segment_id)
            .map(|(segment, _)| segment)
            .ok_or_else(|| ShellError::Unavailable("the clip is not on the timeline".to_owned()))?;
        let time = time.unwrap_or(segment.target.start);
        // Taps and the box come in the clip's own picture, over what shows
        // of it; the model reads the media's whole frame.
        let (clicks, area, cropped) = self
            .as_drawn(segment_id, time, |draft, segment| {
                let whole = |point| cutlass_eval::whole_frame_point(draft, segment, point);
                let clicks: Vec<ClipClick> = clicks
                    .iter()
                    .map(|click| ClipClick {
                        clip: whole(click.clip),
                        keep: click.keep,
                    })
                    .collect();
                let area = area.map(|(low, high)| boxed(whole(low), whole(high)));
                let cropped = [(-1.0, 1.0), (1.0, -1.0)].into_iter().any(|(x, y)| {
                    let (u, v) = whole((x, y));
                    (u - x).abs().max((v - y).abs()) > 1e-6
                });
                (clicks, area, cropped)
            })
            .ok_or_else(|| ShellError::Unavailable("the clip is not on the timeline".to_owned()))?;
        let picking = self.picking_of(segment_id.clone(), time)?;
        let mut model = match self.vision.take() {
            Some(model) => model,
            None => load_vision()?,
        };
        let found = model.select_in(&self.readers, &frame_key(&picking), &clicks, area, snap);
        self.vision = Some(model);
        let selection = found.map_err(|refused| ShellError::Unavailable(refused.0))?;
        let found = selection
            .alpha()
            .and_then(|alpha| {
                cutlass_picks::select::alpha_bounds(selection.width, selection.height, &alpha)
            })
            .and_then(|(low, high)| {
                self.as_drawn(segment_id, time, |draft, segment| {
                    let own = |point| cutlass_eval::own_picture_point(draft, segment, point);
                    Some(boxed(own(low)?, own(high)?))
                })?
            });
        Ok(cutlass_agent::Selected {
            selection,
            found,
            on_file: area.filter(|_| cropped),
            taps: clicks
                .iter()
                .map(|click| (click.clip, click.keep))
                .collect(),
        })
    }
}

impl Shell {
    /// Whether a click on the preview can find the subject of the track
    /// being set up: the selection model is on this machine.
    pub fn track_subject_enabled(&self) -> bool {
        self.tracking.is_some() && vision_model_here()
    }

    /// Find the object under canvas pixel `x`, `y` in the video being
    /// tracked, at the playhead, and draw the track's box around it. The
    /// selection model runs as a job; the box lands when it is done.
    pub fn pick_track_subject(&mut self, x: f64, y: f64) -> Result<(), ShellError> {
        let Some(segment_id) = self.tracking.as_ref().map(|t| t.segment_id.clone()) else {
            return Err(ShellError::Unavailable("not setting up a track".to_owned()));
        };
        if !vision_model_here() {
            return Err(ShellError::Unavailable(
                "the selection model is not on this machine; drag a box instead".to_owned(),
            ));
        }
        self.refuse_busy()?;
        let time = self.playhead();
        let mut picking = self.picking_of(segment_id.clone(), time)?;
        let draft = self.session_draft()?;
        let canvas = (
            u32::try_from(draft.canvas_config.width.max(1)).unwrap_or(1),
            u32::try_from(draft.canvas_config.height.max(1)).unwrap_or(1),
        );
        let segment = super::placed(draft, &segment_id)
            .map(|(segment, _)| segment)
            .ok_or_else(|| ShellError::Unavailable("the clip is not on the timeline".to_owned()))?;
        let clip = cutlass_eval::clip_point(draft, segment, time, canvas, x, y)
            .filter(|(u, v)| (-1.0..=1.0).contains(u) && (-1.0..=1.0).contains(v))
            .ok_or_else(|| ShellError::Unavailable("click on the video".to_owned()))?;
        // Three points of the clip's picture on the canvas, to take the
        // found object's corners back to the canvas.
        let back = canvas_of_clip(draft, segment, time, canvas)
            .ok_or_else(|| ShellError::Unavailable("the video is not drawn here".to_owned()))?;
        picking.clicks.push(PickClick {
            canvas: (x, y),
            clip,
            keep: true,
        });
        let loaded = self.vision.take();
        let readers = self.readers.clone();
        self.start_job("Find the subject", move |progress| {
            let model = match loaded {
                Some(model) => Ok(model),
                None => {
                    progress.stage("Loading the selection model");
                    load_vision()
                }
            };
            let (model, found) = match model {
                Ok(mut model) => {
                    progress.stage("Finding the subject");
                    let found = subject_bounds(&mut model, &readers, &picking);
                    (Some(model), found)
                }
                Err(error) => (None, Err(error)),
            };
            let landing: Landing = Box::new(move |shell: &mut Shell| {
                if model.is_some() {
                    shell.vision = model;
                }
                let (low, high) = found?;
                let still = shell
                    .tracking
                    .as_ref()
                    .is_some_and(|t| t.segment_id == segment_id);
                if !still || shell.playhead() != time {
                    return Err(ShellError::Unavailable(
                        "the track changed while the subject was found".to_owned(),
                    ));
                }
                let corners = [low, (high.0, low.1), high, (low.0, high.1)].map(back);
                let xs = corners.map(|p| p.0);
                let ys = corners.map(|p| p.1);
                let min = |v: [f64; 4]| v.into_iter().fold(f64::INFINITY, f64::min);
                let max = |v: [f64; 4]| v.into_iter().fold(f64::NEG_INFINITY, f64::max);
                shell.set_track_box((min(xs), min(ys)), (max(xs), max(ys)))
            });
            landing
        })
    }
}

/// The box two opposite corners make: its left top, then its right bottom.
fn boxed(a: (f64, f64), b: (f64, f64)) -> cutlass_picks::select::ClipBox {
    ((a.0.min(b.0), a.1.max(b.1)), (a.0.max(b.0), a.1.min(b.1)))
}

/// The folder inside `Models` that holds the face, body and hand detectors.
pub(crate) const DETECT_FOLDER: &str = "detect";

/// The folder holding the detectors: the one in `Models`, or in a debug
/// build the checkout's `local-files` copy when `Models` has none.
pub(super) fn detect_model_dir() -> PathBuf {
    let installed = Shell::home().models().join(DETECT_FOLDER);
    if installed.join(cutlass_vision::FACE_WEIGHTS).is_file() {
        return installed;
    }
    #[cfg(debug_assertions)]
    {
        let checkout =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files/models/detect");
        if checkout.join(cutlass_vision::FACE_WEIGHTS).is_file() {
            return checkout;
        }
    }
    installed
}

/// Whether `part`'s detector is on this machine.
pub(super) fn detector_here(part: Part) -> bool {
    detect_model_dir().join(part.weights()).is_file()
}

use cutlass_picks::select::part_name;

impl Shell {
    /// Whether `part` can be found for the track being set up: a track is
    /// being set up and `part`'s detector is on this machine.
    pub fn track_part_enabled(&self, part: Part) -> bool {
        self.tracking.is_some() && detector_here(part)
    }

    /// Whether `part`'s detector is on this machine.
    pub fn detector_ready(&self, part: Part) -> bool {
        detector_here(part)
    }

    /// Find a face, a body or a hand in the video being tracked, at the
    /// playhead, and draw the track's box around it: of several, the one
    /// nearest the item that follows, else the surest. The detector runs
    /// as a job; the box lands when it is done.
    pub fn find_track_part(&mut self, part: Part) -> Result<(), ShellError> {
        let Some(tracking) = self.tracking.clone() else {
            return Err(ShellError::Unavailable("not setting up a track".to_owned()));
        };
        let name = part_name(part);
        if !detector_here(part) {
            return Err(ShellError::Unavailable(format!(
                "the {name} detector is not on this machine; draw a box instead"
            )));
        }
        self.refuse_busy()?;
        let segment_id = tracking.segment_id.clone();
        let time = self.playhead();
        let picking = self.picking_of(segment_id.clone(), time)?;
        let hint = tracking
            .followers
            .first()
            .and_then(|id| self.stage_box(id))
            .map(|stage| (stage.center_x, stage.center_y));
        let draft = self.session_draft()?;
        let canvas = (
            u32::try_from(draft.canvas_config.width.max(1)).unwrap_or(1),
            u32::try_from(draft.canvas_config.height.max(1)).unwrap_or(1),
        );
        let segment = super::placed(draft, &segment_id)
            .map(|(segment, _)| segment)
            .ok_or_else(|| ShellError::Unavailable("the clip is not on the timeline".to_owned()))?;
        let back = canvas_of_clip(draft, segment, time, canvas)
            .ok_or_else(|| ShellError::Unavailable("the video is not drawn here".to_owned()))?;
        let at = self
            .detectors
            .iter()
            .position(|detector| detector.part() == part);
        let loaded = at.map(|at| self.detectors.swap_remove(at));
        let readers = self.readers.clone();
        let key = FrameKey {
            path: picking.path.clone(),
            source: picking.source,
        };
        self.start_job(&format!("Find the {name}"), move |progress| {
            let detector = match loaded {
                Some(detector) => Ok(detector),
                None => {
                    progress.stage(&format!("Loading the {name} detector"));
                    load_detector(part)
                }
            };
            let (detector, found) = match detector {
                Ok(detector) => {
                    progress.stage(&format!("Finding the {name}"));
                    let found = find_parts(&detector, &readers, &key)
                        .map_err(|refused| ShellError::Unavailable(refused.0));
                    (Some(detector), found)
                }
                Err(error) => (None, Err(error)),
            };
            let landing: Landing = Box::new(move |shell: &mut Shell| {
                if let Some(detector) = detector {
                    shell.detectors.push(detector);
                }
                let (found, width, height) = found?;
                let still = shell
                    .tracking
                    .as_ref()
                    .is_some_and(|t| t.segment_id == segment_id);
                if !still || shell.playhead() != time {
                    return Err(ShellError::Unavailable(format!(
                        "the track changed while the {name} was found"
                    )));
                }
                let boxes: Vec<CanvasBox> = found
                    .iter()
                    .map(|f| canvas_box(&back, f, width, height))
                    .collect();
                let Some(chosen) = nearest(&boxes, hint) else {
                    return Err(ShellError::Unavailable(format!(
                        "no {name} was found at the playhead; draw a box instead"
                    )));
                };
                shell.set_track_box(chosen.0, chosen.1)?;
                if let Some(tracking) = shell.tracking.as_mut() {
                    tracking.found = Some(part);
                }
                Ok(())
            });
            landing
        })
    }
}

/// Load `part`'s detector; a job does it.
pub(super) fn load_detector(part: Part) -> Result<cutlass_vision::Detector, ShellError> {
    cutlass_vision::Detector::load(&detect_model_dir(), part).map_err(|error| {
        cutlass_logger::error!("{} detector: {error}", part_name(part));
        ShellError::Unavailable(format!(
            "the {} detector could not be loaded",
            part_name(part)
        ))
    })
}

/// Load the selection model; slow, so a job does it.
fn load_vision() -> Result<VisionModel, ShellError> {
    SelectModel::load(&vision_model_dir(), crate::gpu_trust::compute())
        .map_err(|refused| ShellError::Unavailable(refused.0))
}

/// `picking`'s frame.
fn frame_key(picking: &Picking) -> FrameKey {
    FrameKey {
        path: picking.path.clone(),
        source: picking.source,
    }
}

/// `picking`'s clicks in the clip's own picture.
fn clip_clicks(picking: &Picking) -> Vec<ClipClick> {
    picking
        .clicks
        .iter()
        .map(|click| ClipClick {
            clip: click.clip,
            keep: click.keep,
        })
        .collect()
}

/// Read `picking`'s frame unless the model already has, then select its
/// clicks. The job is the revision the selection is stored against.
fn pick(
    model: &mut VisionModel,
    readers: &ReaderFactory,
    _job: &SelectJob,
    picking: &Picking,
) -> Result<cutlass_effects::Selection, ShellError> {
    model
        .select(readers, &frame_key(picking), &clip_clicks(picking))
        .map_err(|refused| ShellError::Unavailable(refused.0))
}

/// The box around the object `picking`'s click lands on, in the clip's
/// own picture (-1 to 1, y up): the low corner then the high one.
#[allow(clippy::type_complexity)]
fn subject_bounds(
    model: &mut VisionModel,
    readers: &ReaderFactory,
    picking: &Picking,
) -> Result<((f64, f64), (f64, f64)), ShellError> {
    model
        .bounds(readers, &frame_key(picking), &clip_clicks(picking))
        .map_err(|refused| ShellError::Unavailable(refused.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cutlass_model::TimeRange;
    use cutlass_settings::Settings;

    #[test]
    fn only_a_video_clip_can_be_picked_and_clicks_need_picking() {
        let temp =
            std::env::temp_dir().join(format!("cutlass-select-object-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp);
        let mut draft = cutlass_model::Draft::empty("draft");
        draft.duration = Micros(1_000_000);
        draft
            .materials
            .material_colors
            .push(cutlass_model::MaterialColorConfig {
                id: "solid".into(),
                is_color_clip: true,
                solid_color: "0xFFFF0000".to_owned(),
                ..cutlass_model::MaterialColorConfig::default()
            });
        draft.tracks[0].segments.push(cutlass_model::Segment::new(
            "solid",
            "solid",
            TimeRange::new(0, 1_000_000),
        ));
        cutlass_store::Folder::new(draft).save(&temp).unwrap();
        let (decoders, encoders) = crate::register_codecs();
        let mut shell = Shell::new(decoders, encoders, Settings::default());
        shell.open_folder(&temp).unwrap();
        assert!(shell.pick_at(1.0, 1.0, true).is_err());
        shell.select(Some("solid".into()));
        assert!(!shell.pick_enabled());
        assert!(shell.pick_target().is_err());
        assert!(shell.picking().is_none());
        let _ = std::fs::remove_dir_all(&temp);
    }
}
