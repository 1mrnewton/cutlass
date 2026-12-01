//! The tracking job: follow a box through a video clip's frames and hand
//! back its path on the canvas, for `Request::Track` to write.
//!
//! The box is drawn on one frame, in the clip's own frame (-1 to 1, y up,
//! as masks read it). Frames are decoded at the project's frame rate from
//! there to the clip's end, then back to its start. Going back, a stretch
//! of frames is decoded forward and kept as small grey copies, then
//! stepped through in reverse, so the decoder never seeks once a frame.
//! Each quad is placed on the canvas through the clip's transform at that
//! time, keys included. Nothing here writes the draft.
//!
//! Given a [`BoxFinder`] (the vision crate's NanoTrack), the points are
//! steered by it ([`Guided`]): each frame is also handed to the finder in
//! colour, shrunk so its short side is at most [`COLOUR_SIDE`], and where
//! the points lose the target or drift from a box the finder is sure of,
//! they start again inside that box.

use std::path::Path;

use cutlass_engine::{ClockKind, DisplayQuarter, ReaderFactory, decoded_picture, open_segment_in};
use cutlass_model::{Draft, Micros, Segment, SegmentId, TrackMode, TrackPath, TrackSample};
use cutlass_motion::{Gray, Guide, Guided, Mode, MotionError, Quad, Step, Tracker};
use cutlass_picture::Picture;

/// Frames decoded forward at a time when tracking back.
const BACK_STRETCH: usize = 32;

/// The longest the short side of a colour frame for a [`BoxFinder`] gets.
pub const COLOUR_SIDE: usize = 720;

/// A frame in colour for a [`BoxFinder`]: red, green and blue bytes, rows
/// top to bottom, upright.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbFrame {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// A second tracker that follows the target's upright box through colour
/// frames, steering the points. Boxes are in unit coordinates of the frame
/// (0 to 1, x right, y down).
pub trait BoxFinder {
    /// Starts on `frame` with the target's box.
    ///
    /// # Errors
    ///
    /// Why it cannot follow that box.
    fn start(&mut self, frame: &RgbFrame, target: Guide) -> Result<(), String>;

    /// The target's box in the next frame (or the one before, tracking
    /// back), and how sure the finder is, 0 to 1.
    ///
    /// # Errors
    ///
    /// Why it could not read the frame.
    fn step(&mut self, frame: &RgbFrame) -> Result<Guide, String>;
}

/// Makes a fresh [`BoxFinder`]: one follows forward from the drawn frame,
/// another back.
pub type Finders<'a> = &'a dyn Fn() -> Box<dyn BoxFinder + 'a>;

/// Why a track has no path.
#[derive(Clone, Debug, PartialEq)]
pub enum TrackError {
    /// The clip is not a video clip on the timeline, or the time is not on it.
    Clip { reason: String },
    /// A frame could not be opened or decoded.
    Frame { reason: String },
    /// The tracker refused the box or a frame.
    Motion(MotionError),
    /// The callback asked to stop.
    Stopped,
}

impl std::fmt::Display for TrackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Clip { reason } | Self::Frame { reason } => f.write_str(reason),
            Self::Motion(error) => write!(f, "{error}"),
            Self::Stopped => f.write_str("tracking was stopped"),
        }
    }
}

impl std::error::Error for TrackError {}

/// Which way from the drawn frame to track.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TrackSpan {
    /// To the clip's end and back to its start.
    #[default]
    Both,
    /// Only to the clip's end.
    After,
    /// Only back to the clip's start.
    Before,
}

/// What to track: a box in a clip's own frame at one timeline time.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackAsk {
    pub segment_id: SegmentId,
    /// The timeline time the box was drawn at.
    pub at: Micros,
    /// The box's corners in the clip's own frame: -1 to 1, y up.
    pub corners: [(f64, f64); 4],
    pub mode: TrackMode,
    pub span: TrackSpan,
}

/// Follow `ask`'s box through its clip. `progress` hears the share of the
/// clip's frames read so far after each one, and stops the job by
/// answering `false`. Frames where the target is hidden have no sample;
/// the path ends where the target was lost, on each side.
pub fn track_clip(
    readers: &ReaderFactory,
    draft: &Draft,
    root: Option<&Path>,
    ask: &TrackAsk,
    finders: Option<Finders<'_>>,
    progress: &mut dyn FnMut(f32) -> bool,
) -> Result<TrackPath, TrackError> {
    let TrackAsk {
        segment_id,
        at,
        corners,
        mode,
        span,
    } = ask;
    let (at, corners, mode) = (*at, *corners, *mode);
    let segment = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == segment_id)
        .ok_or_else(|| TrackError::Clip {
            reason: "the clip is not on the timeline".into(),
        })?;
    let source = open_segment_in(readers, draft, segment_id, ClockKind::Export, 1, root).map_err(
        |error| TrackError::Frame {
            reason: format!("the clip's file could not be opened: {error}"),
        },
    )?;
    let display = source.info().display;
    let colour = finders.is_some();
    let mut frame_at = |time: Micros| -> Result<TrackFrame, TrackError> {
        let unreadable = |what: &str| TrackError::Frame {
            reason: format!("the clip's frame at {} µs {what}", time.0),
        };
        let decoded = source
            .decoded_at(time)
            .map_err(|_| unreadable("could not be decoded"))?;
        let Ok(Picture::Cpu(picture)) = decoded_picture(&decoded) else {
            return Err(unreadable("is not in memory"));
        };
        let gray = Gray::from_rgba(picture.width(), picture.height(), picture.rgba())
            .map_err(TrackError::Motion)?;
        let rgb = colour.then(|| {
            let small = shrink_rgba(
                picture.width() as usize,
                picture.height() as usize,
                picture.rgba(),
            );
            upright_rgb(small, display)
        });
        Ok((upright(gray, display).map_err(TrackError::Motion)?, rgb))
    };
    let canvas = (
        u32::try_from(draft.canvas_config.width.max(1)).unwrap_or(1),
        u32::try_from(draft.canvas_config.height.max(1)).unwrap_or(1),
    );
    let place = |time: Micros, quad: Quad| on_canvas(draft, segment, time, canvas, quad);
    track_frames(
        &frame_times(draft, segment, at)?.only(*span),
        &mut frame_at,
        &place,
        corners,
        mode,
        finders,
        progress,
    )
}

/// A frame in grey for the points and, with a finder, in colour for it.
pub(crate) type TrackFrame = (Gray, Option<RgbFrame>);

/// One direction's follower: points alone, or steered by a finder.
enum Follow<'a> {
    Points(Tracker),
    Guided(Guided, Box<dyn BoxFinder + 'a>),
}

impl<'a> Follow<'a> {
    fn start(
        frame: &TrackFrame,
        quad: Quad,
        mode: Mode,
        finders: Option<Finders<'a>>,
    ) -> Result<Self, TrackError> {
        if let (Some(make), Some(rgb)) = (finders, &frame.1) {
            let (l, t, r, b) = quad.0.iter().fold(
                (
                    f64::INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                ),
                |(l, t, r, b), &(x, y)| (l.min(x), t.min(y), r.max(x), b.max(y)),
            );
            let mut finder = make();
            let target = Guide {
                left: l,
                top: t,
                right: r,
                bottom: b,
                confidence: 1.0,
            };
            match finder.start(rgb, target) {
                Ok(()) => {
                    let guided = Guided::start(&frame.0, quad, mode).map_err(TrackError::Motion)?;
                    return Ok(Self::Guided(guided, finder));
                }
                Err(reason) => cutlass_logger::warn!("tracking without the box finder: {reason}"),
            }
        }
        Tracker::start(&frame.0, quad, mode)
            .map(Self::Points)
            .map_err(TrackError::Motion)
    }

    fn step(&mut self, frame: &TrackFrame) -> Result<Step, TrackError> {
        match self {
            Self::Points(points) => points.step(&frame.0).map_err(TrackError::Motion),
            Self::Guided(guided, finder) => {
                let guide = match &frame.1 {
                    Some(rgb) => finder
                        .step(rgb)
                        .map_err(|reason| cutlass_logger::warn!("box finder: {reason}"))
                        .ok(),
                    None => None,
                };
                guided.step(&frame.0, guide).map_err(TrackError::Motion)
            }
        }
    }
}

/// `rgba` averaged down by a whole factor so its short side is at most
/// [`COLOUR_SIDE`], as red, green and blue.
fn shrink_rgba(width: usize, height: usize, rgba: &[u8]) -> RgbFrame {
    let factor = width.min(height).div_ceil(COLOUR_SIDE).max(1);
    let (out_w, out_h) = ((width / factor).max(1), (height / factor).max(1));
    let mut rgb = Vec::with_capacity(out_w * out_h * 3);
    let area = (factor * factor) as u32;
    for oy in 0..out_h {
        for ox in 0..out_w {
            let mut sums = [0u32; 3];
            for y in oy * factor..((oy + 1) * factor).min(height) {
                let row = y * width;
                for x in ox * factor..((ox + 1) * factor).min(width) {
                    let at = (row + x) * 4;
                    if let Some(pixel) = rgba.get(at..at + 3) {
                        for (sum, value) in sums.iter_mut().zip(pixel) {
                            *sum += u32::from(*value);
                        }
                    }
                }
            }
            rgb.extend(sums.map(|sum| ((sum + area / 2) / area) as u8));
        }
    }
    RgbFrame {
        width: out_w,
        height: out_h,
        rgb,
    }
}

/// `frame` turned by the file's display quarter, so it is upright.
fn upright_rgb(frame: RgbFrame, display: DisplayQuarter) -> RgbFrame {
    if display == DisplayQuarter::Zero {
        return frame;
    }
    let (w, h) = (frame.width, frame.height);
    let (out_w, out_h) = match display {
        DisplayQuarter::Clockwise90 | DisplayQuarter::Clockwise270 => (h, w),
        DisplayQuarter::Zero | DisplayQuarter::Half => (w, h),
    };
    let mut rgb = vec![0; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let (ox, oy) = match display {
                DisplayQuarter::Zero => (x, y),
                DisplayQuarter::Clockwise90 => (h - 1 - y, x),
                DisplayQuarter::Half => (w - 1 - x, h - 1 - y),
                DisplayQuarter::Clockwise270 => (y, w - 1 - x),
            };
            let (from, to) = ((y * w + x) * 3, (oy * out_w + ox) * 3);
            rgb[to..to + 3].copy_from_slice(&frame.rgb[from..from + 3]);
        }
    }
    RgbFrame {
        width: out_w,
        height: out_h,
        rgb,
    }
}

/// The clip's frame times at the project's frame rate, through `at`:
/// those before it, `at` itself, and those after it.
pub(crate) struct FrameTimes {
    pub(crate) before: Vec<Micros>,
    pub(crate) at: Micros,
    pub(crate) after: Vec<Micros>,
}

impl FrameTimes {
    /// These times on `span`'s side of `at`.
    fn only(mut self, span: TrackSpan) -> Self {
        match span {
            TrackSpan::Both => {}
            TrackSpan::After => self.before.clear(),
            TrackSpan::Before => self.after.clear(),
        }
        self
    }
}

fn frame_times(draft: &Draft, segment: &Segment, at: Micros) -> Result<FrameTimes, TrackError> {
    let (start, end) = (segment.target.start.0, segment.target.end().0);
    if !(start..end).contains(&at.0) {
        return Err(TrackError::Clip {
            reason: "move the playhead onto the clip".into(),
        });
    }
    let step = 1_000_000.0 / project_rate(draft);
    let time = |k: i64| Micros(at.0 + (k as f64 * step).round() as i64);
    let after = (1..).map(time).take_while(|t| t.0 < end).collect();
    let before = (1..)
        .map(|k| time(-k))
        .take_while(|t| t.0 >= start)
        .collect();
    Ok(FrameTimes { before, at, after })
}

/// The project's frames per second, or 30 when it names none usable.
pub(crate) fn project_rate(draft: &Draft) -> f64 {
    if draft.fps.is_finite() && (1.0..=240.0).contains(&draft.fps) {
        draft.fps
    } else {
        30.0
    }
}

/// Track through `times`, reading each frame with `frame_at` and placing
/// each quad with `place`.
pub(crate) fn track_frames<'a>(
    times: &FrameTimes,
    frame_at: &mut dyn FnMut(Micros) -> Result<TrackFrame, TrackError>,
    place: &dyn Fn(Micros, Quad) -> Option<[(f64, f64); 4]>,
    corners: [(f64, f64); 4],
    mode: TrackMode,
    finders: Option<Finders<'a>>,
    progress: &mut dyn FnMut(f32) -> bool,
) -> Result<TrackPath, TrackError> {
    let total = (times.before.len() + times.after.len() + 1) as f32;
    let mut read = 1_usize;
    let mut tell = |read: usize| progress(read as f32 / total);
    let unplaced = || TrackError::Clip {
        reason: "the clip is not drawn on the canvas there".into(),
    };
    let first = frame_at(times.at)?;
    let box_quad = Quad(corners.map(|(u, v)| ((u + 1.0) / 2.0, (1.0 - v) / 2.0)));
    let motion_mode = match mode {
        TrackMode::Object => Mode::Object,
        TrackMode::Plane => Mode::Plane,
    };
    let mut forward = Follow::start(&first, box_quad, motion_mode, finders)?;
    let mut backward = Follow::start(&first, box_quad, motion_mode, finders)?;
    let start = place(times.at, box_quad).ok_or_else(unplaced)?;
    if !tell(read) {
        return Err(TrackError::Stopped);
    }

    let mut after = Vec::new();
    for &time in &times.after {
        let frame = frame_at(time)?;
        read += 1;
        match forward.step(&frame)? {
            Step::Tracked { quad, .. } => after.push(TrackSample {
                time,
                corners: place(time, quad).ok_or_else(unplaced)?,
            }),
            Step::Hidden => {}
            Step::Lost => break,
        }
        if !tell(read) {
            return Err(TrackError::Stopped);
        }
    }

    // Back from `at`: decode each stretch forward, then step it in reverse.
    let mut before = Vec::new();
    'back: for stretch in times.before.chunks(BACK_STRETCH) {
        let mut ascending: Vec<Micros> = stretch.to_vec();
        ascending.reverse();
        let mut frames = Vec::with_capacity(ascending.len());
        for &time in &ascending {
            frames.push((time, frame_at(time)?));
        }
        for (time, frame) in frames.into_iter().rev() {
            read += 1;
            match backward.step(&frame)? {
                Step::Tracked { quad, .. } => before.push(TrackSample {
                    time,
                    corners: place(time, quad).ok_or_else(unplaced)?,
                }),
                Step::Hidden => {}
                Step::Lost => break 'back,
            }
            if !tell(read) {
                return Err(TrackError::Stopped);
            }
        }
    }
    before.reverse();
    before.push(TrackSample {
        time: times.at,
        corners: start,
    });
    before.extend(after);
    Ok(TrackPath {
        mode,
        samples: before,
    })
}

/// `path`, in canvas units (1 is half the canvas, y up), in clip
/// `segment`'s own frame at each sample's time: -1 to 1 across and up, the
/// frame its mask is drawn in, over the clip's span only. `None` when the
/// clip is not on the canvas at some sample or the path misses the clip.
#[must_use]
pub fn path_in_clip(draft: &Draft, segment: &Segment, path: &TrackPath) -> Option<TrackPath> {
    let canvas = (
        u32::try_from(draft.canvas_config.width).ok()?,
        u32::try_from(draft.canvas_config.height).ok()?,
    );
    let (hw, hh) = (f64::from(canvas.0) / 2.0, f64::from(canvas.1) / 2.0);
    let mut samples = Vec::with_capacity(path.samples.len());
    let span = segment.target.start.0..segment.target.end().0;
    for sample in path.samples.iter().filter(|s| span.contains(&s.time.0)) {
        let [a, b, c, d, e, f] = crate::media::clip_frame(draft, segment, sample.time, canvas)?.0;
        let corners = sample.corners.map(|(x, y)| {
            let (px, py) = (hw + x * hw, hh - y * hh);
            (a * px + b * py + c, d * px + e * py + f)
        });
        if !corners.iter().all(|p| p.0.is_finite() && p.1.is_finite()) {
            return None;
        }
        samples.push(TrackSample {
            time: sample.time,
            corners,
        });
    }
    (!samples.is_empty()).then_some(TrackPath {
        mode: path.mode,
        samples,
    })
}

/// `quad`, in unit coordinates of the clip's upright picture, on the
/// canvas at `time` in transform units (1 is half the canvas, y up).
fn on_canvas(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    canvas: (u32, u32),
    quad: Quad,
) -> Option<[(f64, f64); 4]> {
    let [a, b, c, d, e, f] = crate::media::clip_frame(draft, segment, time, canvas)?.0;
    // Invert the canvas-pixel-to-clip map.
    let det = a * e - b * d;
    if det.abs() < 1e-12 || !det.is_finite() {
        return None;
    }
    let (hw, hh) = (f64::from(canvas.0) / 2.0, f64::from(canvas.1) / 2.0);
    let mut out = [(0.0, 0.0); 4];
    for (corner, &(x, y)) in out.iter_mut().zip(&quad.0) {
        let (u, v) = (2.0 * x - 1.0, 1.0 - 2.0 * y);
        let (du, dv) = (u - c, v - f);
        let px = (e * du - b * dv) / det;
        let py = (a * dv - d * du) / det;
        *corner = ((px - hw) / hw, (hh - py) / hh);
    }
    out.iter()
        .all(|p| p.0.is_finite() && p.1.is_finite())
        .then_some(out)
}

/// `gray` turned by the file's display quarter, so it is upright.
pub(crate) fn upright(gray: Gray, display: DisplayQuarter) -> Result<Gray, MotionError> {
    let (w, h) = (gray.width() as usize, gray.height() as usize);
    if display == DisplayQuarter::Zero {
        return Ok(gray);
    }
    let (out_w, out_h) = match display {
        DisplayQuarter::Clockwise90 | DisplayQuarter::Clockwise270 => (h, w),
        DisplayQuarter::Zero | DisplayQuarter::Half => (w, h),
    };
    let values = gray.data();
    let mut data = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let (ox, oy) = match display {
                DisplayQuarter::Zero => (x, y),
                DisplayQuarter::Clockwise90 => (h - 1 - y, x),
                DisplayQuarter::Half => (w - 1 - x, h - 1 - y),
                DisplayQuarter::Clockwise270 => (y, w - 1 - x),
            };
            data[oy * out_w + ox] = values[y * w + x];
        }
    }
    Gray::new(out_w as u32, out_h as u32, data)
}

#[cfg(test)]
mod tests;
