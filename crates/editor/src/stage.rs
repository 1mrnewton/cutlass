//! The preview stage: where a picture clip sits on the canvas, which clip a
//! finger lands on, and how a drag, a pinch, and a twist become its
//! position, scale, and rotation.
//!
//! Points are canvas pixels, x to the right and y down, as a screen draws.
//! A turn is degrees clockwise on screen. The draft stores the position as
//! fractions of half the canvas with y up, and rotation counter-clockwise;
//! this module converts both ways. The box is where the clip's keyframes put
//! it at the time asked; a gesture on a keyed clip keys its new pose at that
//! time, as the reference editor does, and on any other clip stores it.
//!
//! A video or photo fits inside the canvas. A title keeps the size its text
//! is drawn at, which only a host with the faces knows: it answers through
//! [`TextSizes`].

use cutlass_model::{
    CameraAt, Crop, Draft, KeyframeGraph, MaterialRef, Segment, TrackAttribute, clip_at,
};
use cutlass_session::{Micros, Request, SegmentId};

use crate::DragKeys;
use crate::stage_space::{Seen, Stand};

/// A centre or an edge snaps within this share of the canvas's short side.
pub const SNAP_REACH: f64 = 0.02;
/// A turn snaps to a quarter within this many degrees.
pub const TURN_REACH: f64 = 5.0;
/// A scale snaps to 1, the fitted size, within this share.
pub const SCALE_REACH: f64 = 0.04;
/// The smallest scale a pinch reaches.
pub const MIN_SCALE: f64 = 0.05;
/// The largest scale a pinch reaches.
pub const MAX_SCALE: f64 = 20.0;

/// A picture clip's box on the canvas.
#[derive(Clone, Debug, PartialEq)]
pub struct StageBox {
    pub segment_id: SegmentId,
    pub center_x: f64,
    pub center_y: f64,
    /// Drawn width before the turn.
    pub width: f64,
    /// Drawn height before the turn.
    pub height: f64,
    /// Degrees clockwise on screen.
    pub turn: f64,
    /// For a clip in 3D, where its camera shows it; the fields above are
    /// the card as it lies flat, before its depth and tilts.
    pub seen: Option<Seen>,
}

impl StageBox {
    /// Whether the canvas point `(x, y)` is on the clip as it is shown:
    /// inside the turned box, or for a clip in 3D the outline its camera
    /// draws.
    #[must_use]
    pub fn contains(&self, x: f64, y: f64) -> bool {
        if let Some(seen) = &self.seen {
            return seen.contains(x, y);
        }
        let (sin, cos) = self.turn.to_radians().sin_cos();
        let (dx, dy) = (x - self.center_x, y - self.center_y);
        // Turn the point back by the box's turn.
        let local_x = dx * cos + dy * sin;
        let local_y = -dx * sin + dy * cos;
        local_x.abs() <= self.width / 2.0 && local_y.abs() <= self.height / 2.0
    }

    /// The corners as shown, top left first: the flat ones, or those the
    /// camera draws for a clip in 3D. `None` for a clip in 3D reaching past
    /// its camera, which has an outline but no corners to hold.
    #[must_use]
    pub fn shown_corners(&self) -> Option<[(f64, f64); 4]> {
        match &self.seen {
            Some(seen) => seen.corners,
            None => Some(self.corners()),
        }
    }

    /// The outline as shown: the four corners, or the cut outline of a
    /// clip in 3D reaching past its camera.
    #[must_use]
    pub fn outline(&self) -> Vec<(f64, f64)> {
        match &self.seen {
            Some(seen) => seen.outline.clone(),
            None => self.corners().to_vec(),
        }
    }

    /// Where the clip's middle is shown.
    #[must_use]
    pub fn middle(&self) -> (f64, f64) {
        self.seen
            .as_ref()
            .map_or((self.center_x, self.center_y), |seen| seen.middle)
    }

    /// The flat move, in canvas pixels, that keeps the clip under a pointer
    /// dragged from `from` to `to`: the same for a flat clip; for one in 3D,
    /// carried out to its depth through its camera. A camera that sees the
    /// clip's plane edge on gives the drag as it is.
    #[must_use]
    pub fn shift(&self, from: (f64, f64), to: (f64, f64)) -> (f64, f64) {
        self.seen
            .as_ref()
            .and_then(|seen| seen.shift(from, to))
            .unwrap_or((to.0 - from.0, to.1 - from.1))
    }

    /// How much a corner drag from `from` to `to` scales the clip: the
    /// pointer's distance from the middle now over at the start. For a
    /// clip in 3D both are read in the card's own plane, so a card turned
    /// far away grows as much as the corner under the pointer moved on it;
    /// seen edge on, on the screen instead.
    #[must_use]
    pub fn pinch(&self, from: (f64, f64), to: (f64, f64)) -> f64 {
        let (middle, from, to) = self.in_plane(from, to);
        let start = (from.0 - middle.0).hypot(from.1 - middle.1);
        let now = (to.0 - middle.0).hypot(to.1 - middle.1);
        if start > f64::EPSILON {
            now / start
        } else {
            1.0
        }
    }

    /// How far, in degrees clockwise, a knob drag from `from` to `to` turns
    /// the clip about its middle: on the screen for a flat clip, in the
    /// card's own plane for one in 3D (on the screen when seen edge on).
    #[must_use]
    pub fn twist(&self, from: (f64, f64), to: (f64, f64)) -> f64 {
        let (middle, from, to) = self.in_plane(from, to);
        let angle = |point: (f64, f64)| (point.1 - middle.1).atan2(point.0 - middle.0);
        let spin = self.seen.as_ref().map_or(1.0, Seen::spin);
        let turned = (angle(to) - angle(from)).to_degrees() * spin;
        // The short way round.
        (turned + 180.0).rem_euclid(360.0) - 180.0
    }

    /// The middle and the two points as the gesture measures them: flat
    /// in the card's plane for a clip in 3D the camera sees both points
    /// on, else as shown.
    fn in_plane(&self, from: (f64, f64), to: (f64, f64)) -> ((f64, f64), (f64, f64), (f64, f64)) {
        self.seen
            .as_ref()
            .and_then(|seen| Some((seen.flat_middle(), seen.flat(from)?, seen.flat(to)?)))
            .unwrap_or((self.middle(), from, to))
    }

    /// Top left, top right, bottom right, bottom left, after the turn, as
    /// the clip lies flat.
    #[must_use]
    pub fn corners(&self) -> [(f64, f64); 4] {
        let (sin, cos) = self.turn.to_radians().sin_cos();
        let (w, h) = (self.width / 2.0, self.height / 2.0);
        [(-w, -h), (w, -h), (w, h), (-w, h)].map(|(x, y)| {
            (
                self.center_x + x * cos - y * sin,
                self.center_y + x * sin + y * cos,
            )
        })
    }
}

/// What the draft stores for a picture's placement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    /// Fractions of half the canvas width, to the right.
    pub x: f64,
    /// Fractions of half the canvas height, up.
    pub y: f64,
    pub scale: f64,
    /// Degrees counter-clockwise, from 0 up to 360.
    pub rotation: f64,
}

/// The canvas centre lines a snapped clip sits on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageGuides {
    /// The clip's centre is on the canvas's upright centre line.
    pub vertical: bool,
    /// The clip's centre is on the canvas's level centre line.
    pub horizontal: bool,
}

/// One moment of a gesture: the placement, its box, and the guides to show.
#[derive(Clone, Debug, PartialEq)]
pub struct StageStep {
    pub pose: Pose,
    pub stage: StageBox,
    pub guides: StageGuides,
}

/// A drag, pinch, and twist on one clip, measured from where it started.
#[derive(Clone, Debug, PartialEq)]
pub struct StageGesture {
    segment_id: SegmentId,
    canvas: (f64, f64),
    /// The clip's size at scale 1: a picture's fitted in the canvas, a
    /// title's or shape's its own.
    fitted: (f64, f64),
    start: Pose,
    /// The point the clip turns and is sized about.
    pivot: Pivot,
    /// The offset from the clip's start to key the pose at, when the clip
    /// has keys.
    keyed: Option<Micros>,
    /// For a 3D model, what its drawn edges are found from.
    solid: Option<Solid>,
}

/// The box a 3D model fills about the middle of its clip's card, as it
/// stands: its low corner, then its high one. Across, and toward the
/// viewer, are in widths of the card, up in heights of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelBody {
    pub low: [f64; 3],
    pub high: [f64; 3],
}

impl ModelBody {
    /// The most a model at rest takes of its card, which a model is boxed
    /// as while its file is not read: eight tenths of it, and as deep as it
    /// may be wide.
    pub const FITTED: Self = Self {
        low: [-0.4; 3],
        high: [0.4; 3],
    };

    /// The body as a clip flipped as `flip` shows it.
    fn flipped(self, flip: &cutlass_model::Flip) -> Self {
        let Self { mut low, mut high } = self;
        for (axis, on) in [(0, flip.horizontal), (1, flip.vertical)] {
            if on {
                (low[axis], high[axis]) = (-high[axis], -low[axis]);
            }
        }
        Self { low, high }
    }

    /// Its eight corners, a corner's place in bits: 1 for its high x, 2 its
    /// high y, 4 its high z.
    fn corners(&self) -> [[f64; 3]; 8] {
        [0, 1, 2, 3, 4, 5, 6, 7].map(|at: usize| {
            [0, 1, 2].map(|axis| {
                if at & (1 << axis) == 0 {
                    self.low[axis]
                } else {
                    self.high[axis]
                }
            })
        })
    }
}

/// What a 3D model's gesture finds its drawn edges from.
#[derive(Clone, Debug, PartialEq)]
struct Solid {
    body: ModelBody,
    space: cutlass_model::Space,
    camera: CameraAt,
}

/// The size a title's or caption's text picture is drawn at `time`, before
/// placement. A caption shows a different page of words as time goes on,
/// so its size depends on the time.
pub trait TextSizes {
    fn text_size(&self, segment: &Segment, time: Micros) -> Option<(f64, f64)>;

    /// How much of its card the 3D model of `segment` fills at `time`, from
    /// a host that has its file read. `None` boxes it as
    /// [`ModelBody::FITTED`].
    fn model_body(&self, segment: &Segment, time: Micros) -> Option<ModelBody> {
        let _ = (segment, time);
        None
    }
}

/// No faces: titles have no box.
pub struct NoText;

impl TextSizes for NoText {
    fn text_size(&self, _segment: &Segment, _time: Micros) -> Option<(f64, f64)> {
        None
    }
}

/// The canvas size from the draft. A size that is not positive is 1920×1080.
#[must_use]
pub fn canvas_size(draft: &Draft) -> (f64, f64) {
    let config = &draft.canvas_config;
    if config.width > 0 && config.height > 0 {
        (f64::from(config.width), f64::from(config.height))
    } else {
        (1920.0, 1080.0)
    }
}

/// The box of the picture, title or shape clip `segment_id` at `time`.
/// Other clips, and ones with no size, have none. A clip in 3D has where
/// its camera shows it too, and none when all of it is behind the camera.
#[must_use]
pub fn stage_box(
    draft: &Draft,
    segment_id: &SegmentId,
    time: Micros,
    sizes: &dyn TextSizes,
) -> Option<StageBox> {
    any_box(draft, segment_id, time, sizes, false)
}

/// [`stage_box`] as the clip lies flat, before any depth or tilt.
pub(crate) fn flat_box(
    draft: &Draft,
    segment_id: &SegmentId,
    time: Micros,
    sizes: &dyn TextSizes,
) -> Option<StageBox> {
    any_box(draft, segment_id, time, sizes, true)
}

fn any_box(
    draft: &Draft,
    segment_id: &SegmentId,
    time: Micros,
    sizes: &dyn TextSizes,
    flat: bool,
) -> Option<StageBox> {
    let placed = placed(draft, segment_id, time, sizes)?;
    let mut stage = placed.stage.clone();
    if flat {
        return Some(stage);
    }
    if placed.space.on {
        let camera = cutlass_model::camera_at(draft, time).unwrap_or(CameraAt::DEFAULT);
        stage.seen = Some(placed.seen(1.0, camera)?);
    }
    Some(stage)
}

/// A clip as it lies at one time: its flat box, the flat point it turns
/// and grows about, its depth and tilts, and the canvas.
struct Placed {
    stage: StageBox,
    pivot: (f64, f64),
    space: cutlass_model::Space,
    canvas: (f64, f64),
    /// What a 3D model fills of the box.
    body: Option<ModelBody>,
    /// The height's scale over the width's.
    stretch: f64,
}

/// A 3D model on the scene's map.
pub(crate) struct Footprint {
    /// The corners of its box in space, in half canvas widths from the
    /// canvas middle, y up and z toward the viewer.
    pub(crate) corners: [[f64; 3]; 8],
    /// The middle of its box, and of its front.
    pub(crate) front: [[f64; 3]; 2],
}

/// What a 3D model takes up in space at `time`; `None` for any other clip.
pub(crate) fn footprint(
    draft: &Draft,
    segment_id: &SegmentId,
    time: Micros,
    sizes: &dyn TextSizes,
) -> Option<Footprint> {
    let placed = placed(draft, segment_id, time, sizes)?;
    let body = placed.body?;
    let stand = Stand::of(placed.pivot, &placed.space, placed.canvas);
    let half = placed.canvas.0 / 2.0;
    let place = |point: [f64; 3]| {
        let (flat, front) = placed.on_card(point);
        stand.place(flat, front).map(|part| part / half)
    };
    let mut middle = [0, 1, 2].map(|axis| (body.low[axis] + body.high[axis]) / 2.0);
    let centre = place(middle);
    middle[2] = body.high[2];
    let found = Footprint {
        corners: body.corners().map(place),
        front: [centre, place(middle)],
    };
    let mut parts = found.corners.iter().chain(&found.front).flatten();
    parts.all(|part| part.is_finite()).then_some(found)
}

impl Placed {
    /// A point of the model's body: the flat canvas point it stands before,
    /// and how far before it, in canvas pixels.
    fn on_card(&self, [x, y, z]: [f64; 3]) -> ((f64, f64), f64) {
        let stage = &self.stage;
        let (sin, cos) = stage.turn.to_radians().sin_cos();
        let (x, y) = (x * stage.width, -y * stage.height);
        let flat = (
            stage.center_x + x * cos - y * sin,
            stage.center_y + x * sin + y * cos,
        );
        // A model's depth takes the mean of its two scales.
        (flat, z * stage.width * self.stretch.sqrt())
    }

    /// The upright box round the clip `(x, y)` flat canvas pixels from
    /// here, as `camera` draws it.
    fn extent_at(&self, (x, y): (f64, f64), camera: CameraAt) -> Option<[(f64, f64); 2]> {
        let mut moved = Self {
            stage: self.stage.clone(),
            space: self.space.clone(),
            ..*self
        };
        moved.stage.center_x += x;
        moved.stage.center_y += y;
        moved.pivot.0 += x;
        moved.pivot.1 += y;
        Some(moved.seen(1.0, camera)?.extent())
    }

    /// How far the clip moves flat along `axis` (0 across, 1 down) for the
    /// edge `camera` draws on its `high` side to come to `target`. Its
    /// depth and the camera make that no plain sum, so it is closed in on.
    /// `None` when the edge does not come there.
    fn meets(&self, camera: CameraAt, axis: usize, high: bool, target: f64) -> Option<f64> {
        let edge = |by: f64| {
            let by = if axis == 0 { (by, 0.0) } else { (0.0, by) };
            let corner = self.extent_at(by, camera)?[usize::from(high)];
            Some(if axis == 0 { corner.0 } else { corner.1 })
        };
        let mut by = 0.0;
        for _ in 0..12 {
            let off = edge(by)? - target;
            if off.abs() < 1e-6 {
                break;
            }
            let slope = edge(by + 1.0)? - edge(by)?;
            if slope.abs() < 1e-3 {
                return None;
            }
            by -= off / slope;
        }
        (by.is_finite() && (edge(by)? - target).abs() < 0.01).then_some(by)
    }

    /// The flat move along `axis` that puts an edge the camera draws within
    /// `reach` of the canvas's on it, the nearer of the two.
    fn edge_snap(&self, camera: CameraAt, axis: usize, reach: f64) -> Option<f64> {
        let [low, high] = self.extent_at((0.0, 0.0), camera)?;
        let (low, high, length) = if axis == 0 {
            (low.0, high.0, self.canvas.0)
        } else {
            (low.1, high.1, self.canvas.1)
        };
        let (high_side, target, _) = [
            (false, 0.0, low.abs()),
            (true, length, (high - length).abs()),
        ]
        .into_iter()
        .filter(|(_, _, off)| *off <= reach)
        .min_by(|a, b| a.2.total_cmp(&b.2))?;
        self.meets(camera, axis, high_side, target)
    }

    /// The clip drawn `grow` times larger about its pivot, as `camera`
    /// sees it.
    fn seen(&self, grow: f64, camera: CameraAt) -> Option<Seen> {
        let pivot = self.pivot;
        if let Some(body) = &self.body {
            return Seen::solid(
                &body.corners().map(|corner| self.on_card(corner)),
                (self.stage.center_x, self.stage.center_y),
                self.stage.turn,
                pivot,
                &self.space,
                camera,
                self.canvas,
            );
        }
        let grown = |(x, y): (f64, f64)| {
            (
                pivot.0 + (x - pivot.0) * grow,
                pivot.1 + (y - pivot.1) * grow,
            )
        };
        Seen::of(
            self.stage.corners().map(grown),
            grown((self.stage.center_x, self.stage.center_y)),
            pivot,
            &self.space,
            camera,
            self.canvas,
        )
    }
}

fn placed(
    draft: &Draft,
    segment_id: &SegmentId,
    time: Micros,
    sizes: &dyn TextSizes,
) -> Option<Placed> {
    let segment = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| segment.id == *segment_id)?;
    let canvas = canvas_size(draft);
    let fitted = stretched(
        fitted(draft, segment, canvas, time, sizes)?,
        segment,
        &draft.keyframe_graph_list,
        time,
    );
    let graphs = &draft.keyframe_graph_list;
    let (pose, pivot) = (
        pose_of(segment, graphs, time),
        pivot_of(segment, graphs, time),
    );
    let clip =
        clip_at(segment, graphs, time).map_or_else(|| segment.clip.clone(), |(clip, _)| clip);
    let body = body_of(draft, segment, time, sizes).map(|body| body.flipped(&clip.flip));
    let space = clip.space;
    let finite = |value: f64| if value.is_finite() { value } else { 0.0 };
    Some(Placed {
        stage: box_at(segment_id, canvas, fitted, pose, pivot),
        pivot: pivot_point(canvas, fitted, pose, pivot),
        space: cutlass_model::Space {
            // A 3D model stands in the scene whatever its clip says, and
            // has no back to hide.
            on: space.on || body.is_some(),
            hide_back: space.hide_back && body.is_none(),
            z: finite(space.z),
            rotation_x: finite(space.rotation_x),
            rotation_y: finite(space.rotation_y),
            ..space
        },
        canvas,
        body,
        stretch: pivot.stretch,
    })
}

/// What the 3D model of `segment` fills of its card at `time`; `None` for a
/// clip that shows none.
fn body_of(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    sizes: &dyn TextSizes,
) -> Option<ModelBody> {
    match draft.materials.get(segment.material_id.as_str()) {
        Some(MaterialRef::Video(video)) if video.is_model() => {}
        _ => return None,
    }
    let read = sizes.model_body(segment, time).filter(|body| {
        body.low
            .iter()
            .chain(&body.high)
            .all(|part| part.is_finite())
            && (0..3).all(|axis| body.low[axis] <= body.high[axis])
    });
    Some(read.unwrap_or(ModelBody::FITTED))
}

/// How far in from each canvas edge, in canvas pixels, a picture must
/// reach to count as filling the frame: past rounding, short of a real
/// gap.
const FILL_SLACK: f64 = 1.0;

/// Whether clip `segment_id`, `grow` times larger about its pivot, fills
/// the whole canvas as `camera` sees it at `time`.
fn fills(placed: &Placed, grow: f64, camera: CameraAt) -> bool {
    let Some(seen) = placed.seen(grow, camera) else {
        return false;
    };
    let (w, h) = placed.canvas;
    let s = FILL_SLACK;
    [(s, s), (w - s, s), (w - s, h - s), (s, h - s)]
        .iter()
        .all(|&(x, y)| seen.contains(x, y))
}

/// The most a cover may grow a clip.
const MOST_GROWTH: f64 = 8.0;

/// How many times larger, about its pivot, clip `segment_id` must be drawn
/// to fill the canvas at each of `times` through the camera seeing it
/// then: 1 when it already does. `None` when it is not in 3D, or does not
/// fill the canvas through the default camera to begin with (it is not a
/// backdrop), or could not fill it at all.
pub(crate) fn cover_growth(
    draft: &Draft,
    segment_id: &SegmentId,
    times: &[Micros],
    sizes: &dyn TextSizes,
) -> Option<f64> {
    let mut most = 1.0_f64;
    let mut backdrop = false;
    for &time in times {
        let Some(placed) = placed(draft, segment_id, time, sizes) else {
            continue;
        };
        // A 3D model stands in the scene and is nobody's backdrop.
        if !placed.space.on || placed.body.is_some() {
            return None;
        }
        if !backdrop {
            if !fills(&placed, 1.0, CameraAt::DEFAULT) {
                return None;
            }
            backdrop = true;
        }
        let camera = cutlass_model::camera_at(draft, time).unwrap_or(CameraAt::DEFAULT);
        if fills(&placed, most, camera) {
            continue;
        }
        if !fills(&placed, MOST_GROWTH, camera) {
            return None;
        }
        // The least growth that fills, found by halving.
        let (mut short, mut enough) = (most, MOST_GROWTH);
        for _ in 0..30 {
            let mid = (short + enough) / 2.0;
            if fills(&placed, mid, camera) {
                enough = mid;
            } else {
                short = mid;
            }
        }
        most = enough;
    }
    backdrop.then_some(most)
}

/// Where an align button puts a clip on the canvas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageAlign {
    /// The clip's left edge on the canvas's left edge.
    Left,
    /// The clip's centre on the canvas's upright centre line.
    Center,
    Right,
    /// The clip's top edge on the canvas's top edge.
    Top,
    /// The clip's centre on the canvas's level centre line.
    Middle,
    Bottom,
}

/// The stored position, fractions of half the canvas with y up, that puts
/// clip `segment_id` where `align` says at `time`. A turned clip's outer
/// bounds are what meet the edge, and a 3D model's as its camera draws them. The other axis keeps its place.
#[must_use]
pub fn stage_align(
    draft: &Draft,
    segment_id: &SegmentId,
    time: Micros,
    sizes: &dyn TextSizes,
    align: StageAlign,
) -> Option<(f64, f64)> {
    let stage = stage_box(draft, segment_id, time, sizes)?;
    let (width, height) = canvas_size(draft);
    let stored = |x: f64, y: f64| {
        (
            (x - width / 2.0) / (width / 2.0),
            -(y - height / 2.0) / (height / 2.0),
        )
    };
    let side = match align {
        StageAlign::Left => Some((0, false, 0.0)),
        StageAlign::Right => Some((0, true, width)),
        StageAlign::Top => Some((1, false, 0.0)),
        StageAlign::Bottom => Some((1, true, height)),
        StageAlign::Center | StageAlign::Middle => None,
    };
    if let Some((axis, high, target)) = side
        && let Some(solid) = placed(draft, segment_id, time, sizes).filter(|it| it.body.is_some())
    {
        let camera = cutlass_model::camera_at(draft, time).unwrap_or(CameraAt::DEFAULT);
        let by = solid.meets(camera, axis, high, target)?;
        let (x, y) = if axis == 0 { (by, 0.0) } else { (0.0, by) };
        return Some(stored(stage.center_x + x, stage.center_y + y));
    }
    let corners = stage.corners();
    let reach = |pick: fn(&(f64, f64)) -> f64, low: bool| {
        corners.iter().map(pick).fold(
            if low {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            },
            |a, b| {
                if low { a.min(b) } else { a.max(b) }
            },
        )
    };
    let (mut center_x, mut center_y) = (stage.center_x, stage.center_y);
    match align {
        StageAlign::Left => center_x -= reach(|c| c.0, true),
        StageAlign::Center => center_x = width / 2.0,
        StageAlign::Right => center_x += width - reach(|c| c.0, false),
        StageAlign::Top => center_y -= reach(|c| c.1, true),
        StageAlign::Middle => center_y = height / 2.0,
        StageAlign::Bottom => center_y += height - reach(|c| c.1, false),
    }
    Some(stored(center_x, center_y))
}

/// The topmost picture or title clip under the canvas point `(x, y)` at
/// `time`. Hidden rows and clips, locked rows, and clear or empty pictures
/// are passed over.
#[must_use]
pub fn stage_pick(
    draft: &Draft,
    time: Micros,
    (x, y): (f64, f64),
    sizes: &dyn TextSizes,
) -> Option<SegmentId> {
    let mut found: Option<(cutlass_model::PaintOrder, SegmentId)> = None;
    let painted = cutlass_model::PaintLayers::of(draft);
    for (track_index, track) in draft.tracks.iter().enumerate() {
        if track.attribute.contains(TrackAttribute::HIDE)
            || track.attribute.contains(TrackAttribute::LOCK)
        {
            continue;
        }
        for (segment_index, segment) in track.segments.iter().enumerate() {
            let start = segment.target.start.0;
            let end = start.saturating_add(segment.target.duration.0);
            if !segment.visible || !(start..end).contains(&time.0) {
                continue;
            }
            let alpha = clip_at(segment, &draft.keyframe_graph_list, time)
                .map_or(segment.clip.alpha, |(clip, _)| clip.alpha);
            // With the Blend switch off a clear clip is drawn solid.
            let alpha = if segment.blend_off { 1.0 } else { alpha };
            if alpha <= 0.0 {
                continue;
            }
            let key = painted.order(track_index, segment_index);
            if found.as_ref().is_some_and(|(top, _)| *top > key) {
                continue;
            }
            if stage_box(draft, &segment.id, time, sizes).is_some_and(|stage| stage.contains(x, y))
            {
                found = Some((key, segment.id.clone()));
            }
        }
    }
    found.map(|(_, id)| id)
}

/// Start a gesture on the picture or title clip `segment_id` at `time`.
/// Other clips, and ones on a locked row, have none.
#[must_use]
pub fn stage_gesture(
    draft: &Draft,
    segment_id: &SegmentId,
    time: Micros,
    sizes: &dyn TextSizes,
) -> Option<StageGesture> {
    let (track, segment) = draft.tracks.iter().find_map(|track| {
        let segment = track.segments.iter().find(|s| s.id == *segment_id)?;
        Some((track, segment))
    })?;
    if track.attribute.contains(TrackAttribute::LOCK) {
        return None;
    }
    let canvas = canvas_size(draft);
    Some(StageGesture {
        segment_id: segment_id.clone(),
        canvas,
        fitted: stretched(
            fitted(draft, segment, canvas, time, sizes)?,
            segment,
            &draft.keyframe_graph_list,
            time,
        ),
        start: pose_of(segment, &draft.keyframe_graph_list, time),
        pivot: pivot_of(segment, &draft.keyframe_graph_list, time),
        keyed: key_at(segment, time),
        solid: placed(draft, segment_id, time, sizes).and_then(|placed| {
            Some(Solid {
                body: placed.body?,
                space: placed.space,
                camera: cutlass_model::camera_at(draft, time).unwrap_or(CameraAt::DEFAULT),
            })
        }),
    })
}

impl StageGesture {
    #[must_use]
    pub fn segment_id(&self) -> &SegmentId {
        &self.segment_id
    }

    /// The placement the clip had when the gesture started.
    #[must_use]
    pub const fn start(&self) -> Pose {
        self.start
    }

    /// Where the clip is after the fingers moved `(shift_x, shift_y)` canvas
    /// pixels, pinched by `pinch` (1 is no change), and turned `turn`
    /// degrees clockwise, all since the start. The centre snaps to the
    /// canvas centre lines, a quarter turn edge to the canvas edges, the
    /// turn to quarters, and the scale to 1. A 3D model's edges are where
    /// its camera draws them, and snap however it is turned.
    #[must_use]
    pub fn step(&self, shift_x: f64, shift_y: f64, pinch: f64, turn: f64) -> StageStep {
        self.step_held(shift_x, shift_y, pinch, turn, DragKeys::default())
    }

    /// [`Self::step`] with `keys` held: Shift keeps the move on the axis it
    /// has gone further along, and the primary key snaps to nothing.
    #[must_use]
    pub fn step_held(
        &self,
        shift_x: f64,
        shift_y: f64,
        pinch: f64,
        turn: f64,
        keys: DragKeys,
    ) -> StageStep {
        let finite = |value: f64| if value.is_finite() { value } else { 0.0 };
        let (shift_x, shift_y) = keys.locked(finite(shift_x), finite(shift_y));
        let snaps = !keys.no_snap;
        let (width, height) = self.canvas;
        let reach = width.min(height) * SNAP_REACH;
        let pinch = if pinch.is_finite() && pinch > 0.0 {
            pinch
        } else {
            1.0
        };
        let mut scale = (self.start.scale * pinch).clamp(MIN_SCALE, MAX_SCALE);
        if snaps && (scale - 1.0).abs() <= SCALE_REACH {
            scale = 1.0;
        }
        let turn = if turn.is_finite() { turn } else { 0.0 };
        let mut rotation = (self.start.rotation - turn).rem_euclid(360.0);
        let quarter = (rotation / 90.0).round() * 90.0;
        let square = snaps && (rotation - quarter).abs() <= TURN_REACH;
        if square {
            rotation = quarter.rem_euclid(360.0);
        }
        let (start_x, start_y) = centre_of(self.canvas, self.start);
        let mut center_x = start_x + shift_x;
        let mut center_y = start_y + shift_y;
        // The drawn half sizes along the canvas axes when the turn is square.
        let (mut half_w, mut half_h) = (self.fitted.0 * scale / 2.0, self.fitted.1 * scale / 2.0);
        if square && (rotation == 90.0 || rotation == 270.0) {
            (half_w, half_h) = (half_h, half_w);
        }
        let mut guides = StageGuides::default();
        // A body's edges are not its card's.
        let square = square && self.solid.is_none();
        let reach = if snaps { reach } else { -1.0 };
        if let Some(snapped) = snap_axis(center_x, width, half_w, square, reach) {
            guides.vertical = snapped == width / 2.0;
            center_x = snapped;
        }
        if let Some(snapped) = snap_axis(center_y, height, half_h, square, reach) {
            guides.horizontal = snapped == height / 2.0;
            center_y = snapped;
        }
        let mut pose = Pose {
            x: (center_x - width / 2.0) / (width / 2.0),
            y: (height / 2.0 - center_y) / (height / 2.0),
            scale,
            rotation,
        };
        let mut stage = box_at(&self.segment_id, self.canvas, self.fitted, pose, self.pivot);
        if let Some(solid) = &self.solid {
            for (axis, free) in [(0, !guides.vertical), (1, !guides.horizontal)] {
                let by = if free {
                    self.placed(solid, pose)
                        .edge_snap(solid.camera, axis, reach)
                } else {
                    None
                };
                match (axis, by) {
                    (0, Some(by)) => pose.x += by / (width / 2.0),
                    (_, Some(by)) => pose.y -= by / (height / 2.0),
                    _ => {}
                }
            }
            let placed = self.placed(solid, pose);
            let seen = placed.seen(1.0, solid.camera);
            stage = placed.stage;
            stage.seen = seen;
        }
        StageStep {
            stage,
            pose,
            guides,
        }
    }

    /// The 3D model held as it lies in `pose`.
    fn placed(&self, solid: &Solid, pose: Pose) -> Placed {
        Placed {
            stage: box_at(&self.segment_id, self.canvas, self.fitted, pose, self.pivot),
            pivot: pivot_point(self.canvas, self.fitted, pose, self.pivot),
            space: solid.space.clone(),
            canvas: self.canvas,
            body: Some(solid.body),
            stretch: self.pivot.stretch,
        }
    }

    /// The requests that store `pose` on the clip, keyed when it has keys.
    #[must_use]
    pub fn requests(&self, pose: Pose) -> Vec<Request> {
        if let Some(offset) = self.keyed {
            return vec![Request::KeyPose {
                segment_id: self.segment_id.clone(),
                offset,
                x: Some(pose.x),
                y: Some(pose.y),
                scale: Some(pose.scale),
                rotation: Some(pose.rotation),
                key: false,
            }];
        }
        vec![
            Request::SetPosition {
                segment_id: self.segment_id.clone(),
                x: pose.x,
                y: pose.y,
            },
            Request::SetScale {
                segment_id: self.segment_id.clone(),
                scale: pose.scale,
            },
            Request::SetRotation {
                segment_id: self.segment_id.clone(),
                degrees: pose.rotation,
            },
        ]
    }
}

/// The nearest snap for a centre at `center` on an axis `length` long: the
/// middle, or with a square turn an edge of the picture on an edge of the
/// canvas.
fn snap_axis(center: f64, length: f64, half: f64, square: bool, reach: f64) -> Option<f64> {
    let mut targets = vec![length / 2.0];
    if square {
        targets.extend([half, length - half]);
    }
    targets
        .into_iter()
        .map(|target| (target, (center - target).abs()))
        .filter(|(_, distance)| *distance <= reach)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(target, _)| target)
}

/// The offset from the clip's start that `time` is at, when the clip has
/// keys and `time` is on it.
/// The clip's pose at `time` and the offset to key it at, when the clip
/// has keys and `time` is on it. A pose edit on such a clip keys the pose
/// there, as a stage drag does, rather than changing the stored one.
#[must_use]
pub fn keyed_pose(draft: &Draft, segment_id: &SegmentId, time: Micros) -> Option<(Micros, Pose)> {
    let segment = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| segment.id == *segment_id)?;
    let offset = key_at(segment, time)?;
    Some((offset, pose_of(segment, &draft.keyframe_graph_list, time)))
}

/// The clip's placement at `time`: keyed there when it keys its pose,
/// else the stored one. `None` for a clip no row holds.
#[must_use]
pub fn clip_pose(draft: &Draft, segment_id: &SegmentId, time: Micros) -> Option<Pose> {
    let segment = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| segment.id == *segment_id)?;
    Some(pose_of(segment, &draft.keyframe_graph_list, time))
}

/// The requests that change the clip's placement by `edit` at `time`, as
/// one undo step: on a clip that keys its pose with `time` on it, a key
/// there, as a stage drag makes; elsewhere the stored position, scale and
/// rotation that changed. Empty when nothing changed; `None` for a clip no
/// row holds.
#[must_use]
pub fn pose_requests(
    draft: &Draft,
    segment_id: &SegmentId,
    time: Micros,
    edit: impl FnOnce(&mut Pose),
) -> Option<Vec<Request>> {
    if let Some((offset, mut pose)) = keyed_pose(draft, segment_id, time) {
        let before = pose;
        edit(&mut pose);
        if pose == before {
            return Some(Vec::new());
        }
        return Some(vec![Request::KeyPose {
            segment_id: segment_id.clone(),
            offset,
            x: Some(pose.x),
            y: Some(pose.y),
            scale: Some(pose.scale),
            rotation: Some(pose.rotation),
            key: false,
        }]);
    }
    let before = clip_pose(draft, segment_id, time)?;
    let mut pose = before;
    edit(&mut pose);
    let mut requests = Vec::new();
    if (pose.x, pose.y) != (before.x, before.y) {
        requests.push(Request::SetPosition {
            segment_id: segment_id.clone(),
            x: pose.x,
            y: pose.y,
        });
    }
    if pose.scale != before.scale {
        requests.push(Request::SetScale {
            segment_id: segment_id.clone(),
            scale: pose.scale,
        });
    }
    if pose.rotation != before.rotation {
        requests.push(Request::SetRotation {
            segment_id: segment_id.clone(),
            degrees: pose.rotation,
        });
    }
    Some(requests)
}

fn key_at(segment: &Segment, time: Micros) -> Option<Micros> {
    let offset = time.0.checked_sub(segment.target.start.0)?;
    let on = (0..=segment.target.duration.0).contains(&offset);
    (on && !cutlass_model::key_offsets_where(segment, cutlass_model::is_pose_key).is_empty())
        .then_some(Micros(offset))
}

/// The size drawn at scale 1, `fitted`, with its height stretched by the
/// clip's height scale over its width scale when uniform scale is off: a
/// pose's one scale is the width's.
fn stretched(
    fitted: (f64, f64),
    segment: &Segment,
    graphs: &[KeyframeGraph],
    time: Micros,
) -> (f64, f64) {
    let (clip, uniform) = clip_at(segment, graphs, time)
        .unwrap_or_else(|| (segment.clip.clone(), segment.uniform_scale.clone()));
    if uniform.on {
        return fitted;
    }
    let stretch = (clip.scale.y / clip.scale.x).abs();
    if stretch.is_finite() && stretch > 0.0 {
        (fitted.0, fitted.1 * stretch)
    } else {
        fitted
    }
}

/// The clip's placement at `time`. Keys that do not read leave the stored one.
fn pose_of(segment: &Segment, graphs: &[KeyframeGraph], time: Micros) -> Pose {
    let (clip, uniform) = clip_at(segment, graphs, time)
        .unwrap_or_else(|| (segment.clip.clone(), segment.uniform_scale.clone()));
    let scale = if uniform.on {
        uniform.value
    } else {
        clip.scale.x
    };
    let finite = |value: f64, default: f64| if value.is_finite() { value } else { default };
    Pose {
        x: finite(clip.transform.x, 0.0),
        y: finite(clip.transform.y, 0.0),
        scale: finite(scale, 1.0).abs(),
        rotation: finite(clip.rotation, 0.0).rem_euclid(360.0),
    }
}

/// Where the clip's middle sits when it is neither turned nor sized.
fn centre_of(canvas: (f64, f64), pose: Pose) -> (f64, f64) {
    let (width, height) = canvas;
    (
        width / 2.0 + pose.x * width / 2.0,
        height / 2.0 - pose.y * height / 2.0,
    )
}

/// The point a clip turns and is sized about, for the box drawn round it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pivot {
    /// Shares of the picture's half size from its middle, right and up.
    x: f64,
    y: f64,
    /// The height's scale over the width's: 1 with uniform scale on.
    stretch: f64,
}

/// The clip's pivot at `time`. One that does not read is the middle.
fn pivot_of(segment: &Segment, graphs: &[KeyframeGraph], time: Micros) -> Pivot {
    let (clip, uniform) = clip_at(segment, graphs, time)
        .unwrap_or_else(|| (segment.clip.clone(), segment.uniform_scale.clone()));
    let finite = |value: f64| if value.is_finite() { value } else { 0.0 };
    let stretch = (clip.scale.y / clip.scale.x).abs();
    Pivot {
        x: finite(clip.pivot.x),
        y: finite(clip.pivot.y),
        stretch: if !uniform.on && stretch.is_finite() && stretch > 0.0 {
            stretch
        } else {
            1.0
        },
    }
}

/// The box round the clip as it is drawn. `fitted` is its size at scale 1
/// with the stretch of its two scales in the height. The pivot stays where
/// it is on the canvas, so a clip turned or sized about a pivot off its
/// middle has its box's middle moved, as its picture is.
fn box_at(
    segment_id: &SegmentId,
    canvas: (f64, f64),
    fitted: (f64, f64),
    pose: Pose,
    pivot: Pivot,
) -> StageBox {
    let (rest_x, rest_y) = centre_of(canvas, pose);
    // The pivot from the middle, right and up: before the clip is sized,
    // and as sized and turned.
    let before = pivot_before(fitted, pivot);
    let sized = (
        pivot.x * fitted.0 / 2.0 * pose.scale,
        pivot.y * fitted.1 / 2.0 * pose.scale,
    );
    let (sin, cos) = pose.rotation.to_radians().sin_cos();
    let turned = (sized.0 * cos - sized.1 * sin, sized.0 * sin + sized.1 * cos);
    let center_x = rest_x + before.0 - turned.0;
    let center_y = rest_y - (before.1 - turned.1);
    StageBox {
        segment_id: segment_id.clone(),
        center_x,
        center_y,
        width: fitted.0 * pose.scale,
        height: fitted.1 * pose.scale,
        // Adding zero turns a negative zero into zero.
        turn: (-pose.rotation).rem_euclid(360.0) + 0.0,
        seen: None,
    }
}

/// The pivot's offset from the clip's middle before it is sized, right and
/// up.
fn pivot_before(fitted: (f64, f64), pivot: Pivot) -> (f64, f64) {
    (
        pivot.x * fitted.0 / 2.0,
        pivot.y * fitted.1 / pivot.stretch / 2.0,
    )
}

/// Where on the canvas the clip turns about, in canvas pixels: it stays
/// put as the clip is sized and turned.
fn pivot_point(canvas: (f64, f64), fitted: (f64, f64), pose: Pose, pivot: Pivot) -> (f64, f64) {
    let (rest_x, rest_y) = centre_of(canvas, pose);
    let before = pivot_before(fitted, pivot);
    (rest_x + before.0, rest_y - before.1)
}

/// The size drawn at scale 1. A picture fits inside the canvas, keeping
/// the cropped shape; a title or a shape keeps its own size, even past the
/// canvas's edges, as the renderer draws it.
fn fitted(
    draft: &Draft,
    segment: &Segment,
    canvas: (f64, f64),
    time: Micros,
    sizes: &dyn TextSizes,
) -> Option<(f64, f64)> {
    let (width, height, native) = match draft.materials.get(segment.material_id.as_str())? {
        MaterialRef::Video(video) => {
            segment.source_range.as_ref()?;
            let (width, height) = (f64::from(video.width), f64::from(video.height));
            if width <= 0.0 || height <= 0.0 {
                return None;
            }
            let (width, height) = cropped(video.crop, width, height);
            (width, height, false)
        }
        // A compound clip is its inside draft's canvas, cropped, placed as
        // a video is; an inside with no canvas draws nothing.
        MaterialRef::Draft(material) => {
            segment.source_range.as_ref()?;
            let config = &material.draft.as_deref()?.canvas_config;
            if config.width <= 0 || config.height <= 0 {
                return None;
            }
            let (width, height) = (f64::from(config.width), f64::from(config.height));
            let (width, height) = cropped(material.crop, width, height);
            (width, height, false)
        }
        MaterialRef::Text(_) => {
            let (width, height) = sizes.text_size(segment, time)?;
            (width, height, true)
        }
        // A shape is its own size in canvas pixels; a line is as tall as
        // its stroke.
        MaterialRef::Shape(shape) => {
            let (width, height) = shape.size();
            (width, height.max(shape.border_width).max(1.0), true)
        }
        _ => return None,
    };
    if !(width.is_finite() && height.is_finite() && width > 0.0 && height > 0.0) {
        return None;
    }
    if native {
        return Some((width, height));
    }
    let fit = (canvas.0 / width).min(canvas.1 / height);
    Some((width * fit, height * fit))
}

/// The shape a crop quad leaves of a `width` by `height` picture. No crop,
/// or a quad with no area, leaves the whole picture.
fn cropped(crop: Crop, width: f64, height: f64) -> (f64, f64) {
    let edge = |x0: f64, y0: f64, x1: f64, y1: f64| {
        let (dx, dy) = ((x1 - x0) * width, (y1 - y0) * height);
        dx.hypot(dy)
    };
    let across = edge(
        crop.upper_left_x,
        crop.upper_left_y,
        crop.upper_right_x,
        crop.upper_right_y,
    );
    let down = edge(
        crop.upper_left_x,
        crop.upper_left_y,
        crop.lower_left_x,
        crop.lower_left_y,
    );
    if across.is_finite() && down.is_finite() && across >= 1.0 && down >= 1.0 {
        (across, down)
    } else {
        (width, height)
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::{MaterialVideo, Point, TimeRange, Track, TrackFlag};

    use super::*;

    const EPS: f64 = 1e-9;

    /// A 1920×1080 canvas with a 1080×1920 picture on main and a 1920×1080
    /// picture over it, both over 0..10.
    fn draft() -> Draft {
        let mut draft = Draft::empty("D");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        for (id, width, height) in [("tall", 1080, 1920), ("wide", 1920, 1080)] {
            let mut video = MaterialVideo::new(id);
            video.width = width;
            video.height = height;
            draft.materials.videos.push(video);
        }
        let clip = |id: &str, material: &str| {
            let mut segment = Segment::new(id, material, TimeRange::new(0, 10));
            segment.source_range = Some(TimeRange::new(0, 10));
            segment
        };
        draft.tracks[0].segments.push(clip("main", "tall"));
        // File order is the row order, top first: the overlay row above main.
        let mut over = Track::main("over");
        over.flag = TrackFlag::SubVideo;
        over.segments.push(clip("over", "wide"));
        draft.tracks.insert(0, over);
        draft
    }

    fn near(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn a_clip_in_3d_is_boxed_and_picked_where_its_camera_shows_it() {
        let mut draft = draft();
        let over = SegmentId::new("over");
        {
            let segment = &mut draft.tracks[0].segments[0];
            segment.uniform_scale.value = 0.5;
            segment.clip.space.on = true;
            // Pushed back as far again as the camera stands: drawn half
            // its flat size, a quarter of the canvas wide.
            segment.clip.space.z = -cutlass_model::CAMERA_REACH;
        }
        let stage = stage_box(&draft, &over, Micros(0), &NoText).unwrap();
        // The flat box is still the card as it lies.
        assert!(near(stage.width, 960.0));
        let corners = stage.shown_corners().unwrap();
        assert!(
            near(corners[0].0, 720.0) && near(corners[0].1, 405.0),
            "{corners:?}"
        );
        assert!(
            near(corners[2].0, 1200.0) && near(corners[2].1, 675.0),
            "{corners:?}"
        );
        assert_eq!(stage.middle(), (960.0, 540.0));
        assert_eq!(stage.outline().len(), 4);
        // Inside the flat box but outside what is drawn: the tall clip
        // under it, which is 607.5 wide in the middle.
        assert!(stage.contains(800.0, 450.0) && !stage.contains(700.0, 350.0));
        assert_eq!(
            stage_pick(&draft, Micros(0), (800.0, 450.0), &NoText),
            Some(over.clone())
        );
        assert_eq!(
            stage_pick(&draft, Micros(0), (700.0, 350.0), &NoText),
            Some(SegmentId::new("main"))
        );
        // A drag moves it twice as far flat, so it keeps up with the pointer.
        let shift = stage.shift((960.0, 540.0), (1010.0, 520.0));
        assert!(near(shift.0, 100.0) && near(shift.1, -40.0), "{shift:?}");
        // A flat clip moves as the pointer does.
        let main = stage_box(&draft, &SegmentId::new("main"), Micros(0), &NoText).unwrap();
        assert_eq!(main.shift((0.0, 0.0), (5.0, 6.0)), (5.0, 6.0));
        assert_eq!(main.seen, None);
        // All of it behind the camera: nothing shown, nothing picked.
        draft.tracks[0].segments[0].clip.space.z = cutlass_model::CAMERA_REACH + 1.0;
        assert_eq!(stage_box(&draft, &over, Micros(0), &NoText), None);
        assert_eq!(
            stage_pick(&draft, Micros(0), (960.0, 540.0), &NoText),
            Some(SegmentId::new("main"))
        );
    }

    #[test]
    fn a_pose_is_keyed_only_on_a_keyed_clip_and_reads_the_keys() {
        let mut draft = draft();
        let main = SegmentId::new("main");
        assert_eq!(keyed_pose(&draft, &main, Micros(5)), None);
        let segment = &mut draft.tracks[1].segments[0];
        cutlass_model::put_key(segment, "KFTypePositionX", Micros(0), 0.0);
        cutlass_model::put_key(segment, "KFTypePositionX", Micros(10), 1.0);
        let (offset, pose) = keyed_pose(&draft, &main, Micros(5)).unwrap();
        assert_eq!(offset, Micros(5));
        assert!(near(pose.x, 0.5), "x {}", pose.x);
        // Off the clip there is nothing to key.
        assert_eq!(keyed_pose(&draft, &main, Micros(11)), None);
    }

    #[test]
    fn a_pose_edit_stores_what_changed_or_keys_a_keyed_clip() {
        let mut draft = draft();
        let main = SegmentId::new("main");
        let pose = clip_pose(&draft, &main, Micros(5)).unwrap();
        assert_eq!((pose.x, pose.y, pose.scale), (0.0, 0.0, 1.0));
        assert_eq!(
            pose_requests(&draft, &main, Micros(5), |_| {}),
            Some(Vec::new())
        );
        let stored = pose_requests(&draft, &main, Micros(5), |pose| pose.scale = 2.0).unwrap();
        assert!(matches!(
            stored.as_slice(),
            [Request::SetScale { scale, .. }] if *scale == 2.0
        ));
        let segment = &mut draft.tracks[1].segments[0];
        cutlass_model::put_key(segment, "KFTypePositionX", Micros(0), 0.0);
        let keyed = pose_requests(&draft, &main, Micros(5), |pose| pose.rotation = 30.0).unwrap();
        assert!(matches!(
            keyed.as_slice(),
            [Request::KeyPose { offset, rotation, .. }] if *offset == Micros(5) && *rotation == Some(30.0)
        ));
        assert!(pose_requests(&draft, &SegmentId::new("gone"), Micros(5), |_| {}).is_none());
    }

    #[test]
    fn a_compound_clip_is_boxed_as_its_inside_canvas() {
        let mut draft = draft();
        let mut inside = Draft::empty("inside");
        inside.canvas_config.width = 1920;
        inside.canvas_config.height = 1080;
        draft.materials.drafts.push(cutlass_model::MaterialDraft {
            id: "nest".into(),
            draft: Some(Box::new(inside)),
            ..cutlass_model::MaterialDraft::default()
        });
        let mut row = Track::main("nests");
        row.flag = TrackFlag::SubVideo;
        let mut nest = Segment::new("nest", "nest", TimeRange::new(0, 10));
        nest.source_range = Some(TimeRange::new(0, 10));
        row.segments.push(nest);
        draft.tracks.insert(0, row);
        let id = SegmentId::new("nest");
        let stage = stage_box(&draft, &id, Micros(0), &NoText).unwrap();
        assert!(near(stage.width, 1920.0) && near(stage.height, 1080.0));
        assert!(near(stage.center_x, 960.0) && near(stage.center_y, 540.0));

        // A crop to the left half is fitted to the canvas as a video is.
        let material = &mut draft.materials.drafts[0];
        material.crop = Crop {
            upper_left_x: 0.0,
            upper_left_y: 0.0,
            upper_right_x: 0.5,
            upper_right_y: 0.0,
            lower_left_x: 0.0,
            lower_left_y: 1.0,
            lower_right_x: 0.5,
            lower_right_y: 1.0,
        };
        let stage = stage_box(&draft, &id, Micros(0), &NoText).unwrap();
        assert!(near(stage.width, 960.0) && near(stage.height, 1080.0));

        // An inside with no canvas draws nothing, so it has no box.
        let inside = draft.materials.drafts[0].draft.as_deref_mut().unwrap();
        inside.canvas_config.width = 0;
        assert_eq!(stage_box(&draft, &id, Micros(0), &NoText), None);
    }

    #[test]
    fn a_shape_is_boxed_at_its_own_size() {
        let mut draft = draft();
        draft
            .materials
            .shapes
            .push(cutlass_model::MaterialShape::preset(
                cutlass_model::MaterialId::new("sq"),
                cutlass_model::ShapeKind::Rectangle,
                320.0,
                200.0,
            ));
        draft
            .materials
            .shapes
            .push(cutlass_model::MaterialShape::preset(
                cutlass_model::MaterialId::new("line"),
                cutlass_model::ShapeKind::Line,
                400.0,
                0.0,
            ));
        let mut row = Track::main("shapes");
        row.kind = cutlass_model::TrackType::Sticker;
        row.segments
            .push(Segment::new("shape", "sq", TimeRange::new(0, 10)));
        row.segments
            .push(Segment::new("line", "line", TimeRange::new(0, 10)));
        draft.tracks.push(row);
        let stage = stage_box(&draft, &SegmentId::new("shape"), Micros(0), &NoText).unwrap();
        assert!(near(stage.width, 320.0) && near(stage.height, 200.0));
        assert!(near(stage.center_x, 960.0) && near(stage.center_y, 540.0));
        let line = stage_box(&draft, &SegmentId::new("line"), Micros(0), &NoText).unwrap();
        assert!(near(line.width, 400.0) && near(line.height, 8.0));
        // Wider than the canvas, it is still its own size.
        draft.materials.shapes[0].shape_size = vec![2400.0, 1200.0];
        let stage = stage_box(&draft, &SegmentId::new("shape"), Micros(0), &NoText).unwrap();
        assert!(near(stage.width, 2400.0) && near(stage.height, 1200.0));
    }

    #[test]
    fn a_picture_fits_the_canvas_and_its_box_follows_the_placement() {
        let mut draft = draft();
        let main = SegmentId::new("main");
        let stage = stage_box(&draft, &main, Micros(0), &NoText).unwrap();
        assert!(near(stage.center_x, 960.0) && near(stage.center_y, 540.0));
        assert!(near(stage.width, 607.5) && near(stage.height, 1080.0));
        let segment = &mut draft.tracks[1].segments[0];
        segment.clip.transform.x = 0.5;
        segment.clip.transform.y = 0.5;
        segment.clip.rotation = 90.0;
        segment.uniform_scale.value = 0.5;
        let stage = stage_box(&draft, &main, Micros(0), &NoText).unwrap();
        assert!(near(stage.center_x, 1440.0) && near(stage.center_y, 270.0));
        assert!(near(stage.width, 303.75) && near(stage.turn, 270.0));
        // A quarter turn counter-clockwise lays the tall box on its side.
        let [top_left, ..] = stage.corners();
        assert!(near(top_left.0, 1440.0 - 270.0) && near(top_left.1, 270.0 + 151.875));
        assert!(stage.contains(1440.0 + 260.0, 270.0));
        assert!(!stage.contains(1440.0, 270.0 + 200.0));
    }

    #[test]
    fn the_box_follows_a_clip_sized_and_turned_about_its_pivot() {
        let mut draft = draft();
        let main = SegmentId::new("main");
        // The tall picture is 607.5 by 1080 on the canvas, its lower left
        // corner at (656.25, 1080). A pivot alone moves nothing.
        draft.tracks[1].segments[0].clip.pivot = Point::new(-1.0, -1.0);
        let stage = stage_box(&draft, &main, Micros(0), &NoText).unwrap();
        assert!(near(stage.center_x, 960.0) && near(stage.center_y, 540.0));
        // At half its size about that corner, the corner stays and the
        // box is the lower left quarter of where the picture was.
        draft.tracks[1].segments[0].uniform_scale.value = 0.5;
        let stage = stage_box(&draft, &main, Micros(0), &NoText).unwrap();
        assert!(near(stage.width, 303.75) && near(stage.height, 540.0));
        assert!(near(stage.center_x, 656.25 + 151.875) && near(stage.center_y, 1080.0 - 270.0));
        // A quarter turn counter-clockwise swings it to the corner's left.
        draft.tracks[1].segments[0].clip.rotation = 90.0;
        let stage = stage_box(&draft, &main, Micros(0), &NoText).unwrap();
        assert!(near(stage.center_x, 656.25 - 270.0) && near(stage.center_y, 1080.0 - 151.875));
        assert!(stage.contains(656.25 - 500.0, 1080.0 - 20.0));
        assert!(!stage.contains(656.25 + 100.0, 1080.0 - 100.0));
        // With each axis on its own, the foot stays put as the height halves.
        let segment = &mut draft.tracks[1].segments[0];
        segment.clip.rotation = 0.0;
        segment.clip.pivot = Point::new(0.0, -1.0);
        segment.uniform_scale.on = false;
        segment.clip.scale = Point::new(1.0, 0.5);
        let stage = stage_box(&draft, &main, Micros(0), &NoText).unwrap();
        assert!(near(stage.width, 607.5) && near(stage.height, 540.0));
        assert!(near(stage.center_x, 960.0) && near(stage.center_y, 1080.0 - 270.0));
        // A gesture's box moves the same way.
        let gesture = stage_gesture(&draft, &main, Micros(0), &NoText).unwrap();
        let step = gesture.step(0.0, 0.0, 1.0, 0.0);
        assert!(near(step.stage.center_y, 1080.0 - 270.0));
    }

    #[test]
    fn with_uniform_scale_off_the_box_takes_each_axis() {
        let mut draft = draft();
        let main = SegmentId::new("main");
        let segment = &mut draft.tracks[1].segments[0];
        segment.uniform_scale.on = false;
        segment.clip.scale.x = 0.5;
        segment.clip.scale.y = 1.5;
        let stage = stage_box(&draft, &main, Micros(0), &NoText).unwrap();
        assert!(near(stage.width, 303.75) && near(stage.height, 1620.0));
        // A pinch scales both axes and keeps the stretch.
        let gesture = stage_gesture(&draft, &main, Micros(0), &NoText).unwrap();
        let step = gesture.step(0.0, 0.0, 2.0, 0.0);
        assert!(near(step.stage.width, 607.5) && near(step.stage.height, 3240.0));
        // On, the uniform value drives both.
        draft.tracks[1].segments[0].uniform_scale.on = true;
        draft.tracks[1].segments[0].uniform_scale.value = 0.5;
        let stage = stage_box(&draft, &main, Micros(0), &NoText).unwrap();
        assert!(near(stage.width, 303.75) && near(stage.height, 540.0));
    }

    #[test]
    fn align_puts_the_clips_edge_on_the_canvas_edge_not_its_centre() {
        let mut draft = draft();
        let main = SegmentId::new("main");
        let at =
            |draft: &Draft, align| stage_align(draft, &main, Micros(0), &NoText, align).unwrap();
        // The tall picture is 607.5 wide on a 1920 canvas: its left edge on
        // the canvas's puts its centre 303.75 in.
        let (x, y) = at(&draft, StageAlign::Left);
        assert!(near(x, (303.75 - 960.0) / 960.0) && near(y, 0.0));
        let (x, _) = at(&draft, StageAlign::Right);
        assert!(near(x, (1920.0 - 303.75 - 960.0) / 960.0));
        // It is as tall as the canvas, so top and bottom leave it centred.
        let (_, y) = at(&draft, StageAlign::Top);
        assert!(near(y, 0.0));
        // Half size and moved, its top sits on the top, x kept.
        let segment = &mut draft.tracks[1].segments[0];
        segment.uniform_scale.value = 0.5;
        segment.clip.transform.x = 0.25;
        let (x, y) = at(&draft, StageAlign::Top);
        assert!(near(x, 0.25) && near(y, (540.0 - 270.0) / 540.0));
        let (x, y) = at(&draft, StageAlign::Bottom);
        assert!(near(x, 0.25) && near(y, -(540.0 - 270.0) / 540.0));
        let (x, _) = at(&draft, StageAlign::Center);
        assert!(near(x, 0.0));
        // Turned a quarter, its long side lies along x.
        draft.tracks[1].segments[0].clip.rotation = 90.0;
        let (x, _) = at(&draft, StageAlign::Left);
        assert!(near(x, (540.0 / 2.0 - 960.0) / 960.0));
    }

    struct Sized(f64, f64);

    impl TextSizes for Sized {
        fn text_size(&self, _segment: &Segment, _time: Micros) -> Option<(f64, f64)> {
            Some((self.0, self.1))
        }
    }

    /// The draft with a title over it on a row of its own.
    fn titled() -> (Draft, SegmentId) {
        let mut draft = draft();
        draft
            .materials
            .texts
            .push(cutlass_model::MaterialText::new("words"));
        let mut words = Track::main("words");
        words.kind = cutlass_model::TrackType::Text;
        words.flag = TrackFlag::SubVideo;
        words
            .segments
            .push(Segment::new("title", "words", TimeRange::new(0, 10)));
        draft.tracks.insert(0, words);
        (draft, SegmentId::new("title"))
    }

    #[test]
    fn a_title_larger_than_the_canvas_is_boxed_dragged_and_snapped_at_its_own_size() {
        let (draft, title) = titled();
        let size = Sized(2400.0, 600.0);
        let stage = stage_box(&draft, &title, Micros(0), &size).unwrap();
        assert!(near(stage.width, 2400.0) && near(stage.height, 600.0));
        // It is picked by letters a box shrunk to fit would leave out.
        let picked = stage_pick(&draft, Micros(5), (20.0, 260.0), &size);
        assert_eq!(picked, Some(title.clone()));
        let gesture = stage_gesture(&draft, &title, Micros(0), &size).unwrap();
        let half = gesture.step(300.0, 0.0, 0.5, 0.0).stage;
        assert!(near(half.width, 1200.0) && near(half.height, 300.0));
        // Its top edge snaps to the canvas's: half its own height down.
        let snapped = gesture.step(0.0, -245.0, 1.0, 0.0).stage;
        assert!(near(snapped.center_y, 300.0), "{}", snapped.center_y);
        let (x, _) = stage_align(&draft, &title, Micros(0), &size, StageAlign::Left).unwrap();
        assert!(near(x, 240.0 / 960.0), "{x}");
    }

    #[test]
    fn a_title_keeps_its_own_size_and_is_picked_above_the_picture() {
        let (draft, title) = titled();
        assert_eq!(stage_box(&draft, &title, Micros(0), &NoText), None);
        let stage = stage_box(&draft, &title, Micros(0), &Sized(300.0, 80.0)).unwrap();
        assert!(near(stage.width, 300.0) && near(stage.height, 80.0));
        let picked = stage_pick(&draft, Micros(5), (960.0, 540.0), &Sized(300.0, 80.0));
        assert_eq!(picked, Some(title.clone()));
        let beside = stage_pick(&draft, Micros(5), (960.0, 300.0), &Sized(300.0, 80.0));
        assert_eq!(beside, Some(SegmentId::new("over")));
        assert!(stage_gesture(&draft, &title, Micros(0), &Sized(300.0, 80.0)).is_some());
    }

    #[test]
    fn a_crop_gives_the_box_its_shape() {
        let mut draft = draft();
        draft.materials.videos[1].crop = Crop {
            upper_left_x: 0.0,
            upper_left_y: 0.0,
            upper_right_x: 0.5,
            upper_right_y: 0.0,
            lower_left_x: 0.0,
            lower_left_y: 1.0,
            lower_right_x: 0.5,
            lower_right_y: 1.0,
        };
        let stage = stage_box(&draft, &SegmentId::new("over"), Micros(0), &NoText).unwrap();
        assert!(near(stage.width, 960.0) && near(stage.height, 1080.0));
    }

    #[test]
    fn the_top_picture_under_a_finger_is_picked() {
        let mut under = draft();
        let mut draft = draft();
        let at = |draft: &Draft, x, y| stage_pick(draft, Micros(5), (x, y), &NoText);
        assert_eq!(at(&draft, 960.0, 540.0), Some(SegmentId::new("over")));
        draft.tracks[0].segments[0].uniform_scale.value = 0.25;
        assert_eq!(at(&draft, 960.0, 540.0), Some(SegmentId::new("over")));
        assert_eq!(at(&draft, 960.0, 100.0), Some(SegmentId::new("main")));
        assert_eq!(at(&draft, 100.0, 100.0), None);
        assert_eq!(
            stage_pick(&draft, Micros(10), (960.0, 540.0), &NoText),
            None
        );
        draft.tracks[0].attribute = TrackAttribute(TrackAttribute::LOCK);
        assert_eq!(at(&draft, 960.0, 540.0), Some(SegmentId::new("main")));
        // The pick follows the drawing: the overlay row moved under main
        // is covered there, and with Free layer on a higher layer is on top
        // from any row.
        let row = under.tracks.remove(0);
        under.tracks.push(row);
        assert_eq!(at(&under, 960.0, 540.0), Some(SegmentId::new("main")));
        under.tracks[1].segments[0].render_index = 1;
        assert_eq!(at(&under, 960.0, 540.0), Some(SegmentId::new("main")));
        under.config.free_layer = true;
        assert_eq!(at(&under, 960.0, 540.0), Some(SegmentId::new("over")));
    }

    #[test]
    fn a_drag_moves_the_centre_and_snaps_to_the_middle() {
        let draft = draft();
        let gesture = stage_gesture(&draft, &SegmentId::new("main"), Micros(0), &NoText).unwrap();
        let step = gesture.step(480.0, -270.0, 1.0, 0.0);
        assert!(near(step.pose.x, 0.5) && near(step.pose.y, 0.5));
        assert_eq!(step.guides, StageGuides::default());
        let step = gesture.step(480.0, 10.0, 1.0, 0.0);
        assert!(near(step.pose.y, 0.0) && step.guides.horizontal && !step.guides.vertical);
        let step = gesture.step(5.0, 5.0, 1.0, 0.0);
        assert!(near(step.pose.x, 0.0) && near(step.pose.y, 0.0));
        assert!(step.guides.horizontal && step.guides.vertical);
    }

    #[test]
    fn shift_keeps_a_move_on_one_axis_and_the_primary_key_lets_go_of_snaps() {
        let draft = draft();
        let gesture = stage_gesture(&draft, &SegmentId::new("main"), Micros(0), &NoText).unwrap();
        let locked = DragKeys {
            lock_axis: true,
            ..DragKeys::default()
        };
        // Mostly across: the small move up or down is dropped.
        let across = gesture.step_held(300.0, 40.0, 1.0, 0.0, locked);
        assert!(near(across.pose.y, gesture.start().y));
        assert!(!near(across.pose.x, gesture.start().x));
        // Mostly down: the clip stays where it was across.
        let down = gesture.step_held(25.0, -300.0, 1.0, 0.0, locked);
        assert!(near(down.pose.x, gesture.start().x));
        assert!(!near(down.pose.y, gesture.start().y));

        // Close to the middle it snaps there, unless the primary key is held;
        // so does a turn near a quarter and a scale near 1.
        let snapped = gesture.step(5.0, 0.0, 1.02, 2.0);
        assert!(snapped.guides.vertical);
        let free = DragKeys {
            no_snap: true,
            ..DragKeys::default()
        };
        let held = gesture.step_held(5.0, 0.0, 1.02, 2.0, free);
        assert!(!held.guides.vertical && !held.guides.horizontal);
        assert!(!near(held.pose.x, snapped.pose.x));
        assert!(!near(held.pose.scale, snapped.pose.scale));
        assert!(!near(held.pose.rotation, snapped.pose.rotation));
    }

    #[test]
    fn a_square_edge_snaps_to_the_canvas_edge() {
        let draft = draft();
        let gesture = stage_gesture(&draft, &SegmentId::new("main"), Micros(0), &NoText).unwrap();
        // The tall box is 607.5 wide; its left edge lands near 0.
        let step = gesture.step(-960.0 + 303.75 + 10.0, 0.0, 1.0, 0.0);
        assert!(near(step.stage.center_x, 303.75));
        assert!(!step.guides.vertical);
        // Turned off square, the edges do not snap.
        let step = gesture.step(-960.0 + 303.75 + 10.0, 0.0, 1.0, 20.0);
        assert!(near(step.stage.center_x, 303.75 + 10.0));
    }

    #[test]
    fn a_pinch_scales_and_a_twist_turns_with_snaps() {
        let mut draft = draft();
        draft.tracks[1].segments[0].clip.rotation = 10.0;
        let gesture = stage_gesture(&draft, &SegmentId::new("main"), Micros(0), &NoText).unwrap();
        let step = gesture.step(0.0, 0.0, 2.0, 30.0);
        assert!(near(step.pose.scale, 2.0) && near(step.pose.rotation, 340.0));
        assert!(near(step.stage.turn, 20.0));
        let step = gesture.step(0.0, 0.0, 1.03, 7.0);
        assert!(near(step.pose.scale, 1.0) && near(step.pose.rotation, 0.0));
        let step = gesture.step(0.0, 0.0, 0.0001, -85.0);
        assert!(near(step.pose.scale, MIN_SCALE) && near(step.pose.rotation, 90.0));
        let step = gesture.step(f64::NAN, 0.0, f64::NAN, f64::NAN);
        assert!(near(step.pose.scale, 1.0) && near(step.pose.rotation, 10.0));
        assert!(step.pose.x.abs() < EPS);
    }

    #[test]
    fn a_step_becomes_the_three_placement_requests() {
        let draft = draft();
        let gesture = stage_gesture(&draft, &SegmentId::new("main"), Micros(0), &NoText).unwrap();
        let mut session = cutlass_session::Session::open(draft);
        let step = gesture.step(480.0, -270.0, 0.5, 45.0);
        session.apply(0, &gesture.requests(step.pose)).unwrap();
        let after = stage_box(session.draft(), gesture.segment_id(), Micros(0), &NoText).unwrap();
        assert_eq!(after, step.stage);
    }

    #[test]
    fn a_keyed_clip_shows_and_keys_its_pose_at_the_playhead() {
        let mut draft = draft();
        let main = SegmentId::new("main");
        let segment = &mut draft.tracks[1].segments[0];
        cutlass_model::add_keys(segment, &[], Micros(0)).unwrap();
        cutlass_model::put_key(segment, "KFTypePositionX", Micros(10), 1.0);
        let middle = stage_box(&draft, &main, Micros(5), &NoText).unwrap();
        assert!(near(middle.center_x, 960.0 + 480.0), "{middle:?}");

        let gesture = stage_gesture(&draft, &main, Micros(5), &NoText).unwrap();
        let step = gesture.step(0.0, -270.0, 1.0, 0.0);
        let requests = gesture.requests(step.pose);
        assert!(matches!(
            requests.as_slice(),
            [Request::KeyPose {
                offset: Micros(5),
                ..
            }]
        ));
        let mut session = cutlass_session::Session::open(draft);
        session.apply(0, &requests).unwrap();
        let after = stage_box(session.draft(), &main, Micros(5), &NoText).unwrap();
        assert_eq!(after, step.stage);
        let start = stage_box(session.draft(), &main, Micros(0), &NoText).unwrap();
        assert!(near(start.center_y, 540.0), "{start:?}");
    }
}
