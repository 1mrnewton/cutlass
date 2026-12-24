//! A mask's handles on the preview, and how a drag on one becomes the
//! mask's new place, size, turn or feather; and how a finger drawing on the
//! preview becomes a pen or brush mask's drawing.
//!
//! The shell hands over the clip's frame at the time shown: the map from a
//! canvas pixel (x right, y down) to the clip's own picture (-1 to 1 each
//! way, y up), as `cutlass_eval::clip_point` gives it. A mask is measured
//! in that frame, turned on the clip's real shape
//! ([`Mask::true_shape`]), so its handles are worked out there and drawn
//! back on
//! the canvas. A drag on a mask whose numbers are keyed keys them at the
//! time shown; on any other mask it changes the mask.

use cutlass_effects::{BrushStroke, COLOR_MASK, MASK, Mask, MaskArt, MaskShape, listed_masks};
use cutlass_model::{Draft, MASK_KEYS, MaterialId, ShapePoint, mask_key};
use cutlass_session::{Micros, Request, SegmentId};

/// How far past the box the turn knob sits, in clip parts.
const KNOB_GAP: f64 = 0.15;
/// The smallest a box side is dragged to, in clip parts.
const MIN_SIDE: f64 = 0.01;
/// The largest, as a mask allows.
const MAX_SIDE: f64 = 4.0;
/// Brush points closer than this many canvas pixels are one point.
const BRUSH_STEP: f64 = 1.5;

/// The map from a canvas pixel to the clip's own picture, as
/// `((a·x + b·y + c) / w, (d·x + e·y + f) / w)` with `w = g·x + h·y + i`:
/// for a clip in 3D the picture is seen through the camera, and a canvas
/// pixel where `w` is not positive shows no point of it (past where its
/// plane runs to the horizon). A flat clip's `w` is 1. With it, the clip's
/// own shape, width over height ([`cutlass_effects::clip_aspect`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipFrame(pub [f64; 9], pub f32);

impl ClipFrame {
    /// The frame from where three clip points land on the canvas: the
    /// clip's middle, `(1, 0)` and `(0, 1)`, its shape being what they
    /// span. `None` when they are in a line, as for a clip squeezed to
    /// nothing.
    #[must_use]
    pub fn from_canvas(middle: (f64, f64), right: (f64, f64), up: (f64, f64)) -> Option<Self> {
        // canvas = middle + u·a + v·b; solve for (u, v).
        let (a, b) = (
            (right.0 - middle.0, right.1 - middle.1),
            (up.0 - middle.0, up.1 - middle.1),
        );
        let det = a.0 * b.1 - b.0 * a.1;
        if !det.is_finite() || det.abs() < 1e-12 {
            return None;
        }
        let (ia, ib, ic, id) = (b.1 / det, -b.0 / det, -a.1 / det, a.0 / det);
        #[allow(clippy::cast_possible_truncation)]
        let aspect = (a.0.hypot(a.1) / b.0.hypot(b.1)) as f32;
        let map = [
            ia,
            ib,
            -(ia * middle.0 + ib * middle.1),
            ic,
            id,
            -(ic * middle.0 + id * middle.1),
            0.0,
            0.0,
            1.0,
        ];
        Some(Self(map, aspect))
    }

    /// The clip point canvas pixel `(x, y)` shows, or `None` where it shows
    /// none (behind the camera, for a clip in 3D).
    #[must_use]
    pub fn clip(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        divided(self.0, x, y)
    }

    /// The canvas pixel clip point `(u, v)` lands on, or `None` for a frame
    /// that squeezes the clip to nothing or a point the camera does not
    /// see.
    #[must_use]
    pub fn canvas(&self, u: f64, v: f64) -> Option<(f64, f64)> {
        // Any multiple of the map is the same map: scaled so its largest
        // number is 1, a squeeze to nothing is told apart from a map that
        // is merely small all over.
        let largest = self
            .0
            .iter()
            .fold(0.0_f64, |most, value| most.max(value.abs()));
        if !(largest.is_finite() && largest > 0.0) {
            return None;
        }
        let [a, b, c, d, e, f, g, h, i] = self.0.map(|value| value / largest);
        let (ca, cb, cc) = (e * i - f * h, f * g - d * i, d * h - e * g);
        let det = a * ca + b * cb + c * cc;
        if !det.is_finite() || det.abs() < 1e-12 {
            return None;
        }
        // The adjugate over the determinant; where the frame's divisor is
        // positive the way back's is too.
        let back = [
            ca / det,
            (c * h - b * i) / det,
            (b * f - c * e) / det,
            cb / det,
            (a * i - c * g) / det,
            (c * d - a * f) / det,
            cc / det,
            (b * g - a * h) / det,
            (a * e - b * d) / det,
        ];
        divided(back, u, v)
    }
}

/// `(x, y)` through the 3×3 map `m`, divided, or `None` where the divisor
/// is not positive.
fn divided(m: [f64; 9], x: f64, y: f64) -> Option<(f64, f64)> {
    let [a, b, c, d, e, f, g, h, i] = m;
    let w = g * x + h * y + i;
    if !(w.is_finite() && w > 0.0) {
        return None;
    }
    let point = ((a * x + b * y + c) / w, (d * x + e * y + f) / w);
    (point.0.is_finite() && point.1.is_finite()).then_some(point)
}

/// A part of a mask a finger can take hold of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskHandle {
    /// The whole mask, by its middle or inside it.
    Move,
    /// A corner of its box, sizing it about its middle: right is `+x` in
    /// the box's own turned frame, up is `+y`.
    Corner { right: bool, up: bool },
    /// The knob past its box that turns it.
    Turn,
    /// The knob below its box that softens its edge.
    Feather,
}

/// Where a mask's handles are on the canvas, in pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct MaskHandles {
    pub middle: (f64, f64),
    /// The box's corners: top left, top right, bottom right, bottom left,
    /// as the mask's own frame has them.
    pub corners: [(f64, f64); 4],
    pub turn: (f64, f64),
    pub feather: (f64, f64),
    /// For a line or a mirror, the line through the middle: two points on
    /// it either side, as far out as the box.
    pub line: Option<[(f64, f64); 2]>,
}

/// Half a clip's width and height in the units `mask` is turned in.
fn halves(mask: &Mask, frame: &ClipFrame) -> (f64, f64) {
    let (across, up) = mask.halves(frame.1);
    (f64::from(across), f64::from(up))
}

/// Half `mask`'s box in those units.
fn half_box(mask: &Mask, frame: &ClipFrame) -> (f64, f64) {
    let (across, up) = halves(mask, frame);
    (f64::from(mask.width) * across, f64::from(mask.height) * up)
}

/// A clip point in `mask`'s own turned frame, in the clip's shorter half.
fn into_mask(mask: &Mask, frame: &ClipFrame, (u, v): (f64, f64)) -> (f64, f64) {
    let (across, up) = halves(mask, frame);
    let (sin, cos) = f64::from(mask.rotation).to_radians().sin_cos();
    let (du, dv) = (
        (u - f64::from(mask.x)) * across,
        (v - f64::from(mask.y)) * up,
    );
    (cos * du + sin * dv, -sin * du + cos * dv)
}

/// A point in `mask`'s own turned frame as a clip point.
fn out_of_mask(mask: &Mask, frame: &ClipFrame, (a, b): (f64, f64)) -> (f64, f64) {
    let (across, up) = halves(mask, frame);
    let (sin, cos) = f64::from(mask.rotation).to_radians().sin_cos();
    (
        f64::from(mask.x) + (cos * a - sin * b) / across,
        f64::from(mask.y) + (sin * a + cos * b) / up,
    )
}

/// `mask`'s handles on the canvas through `frame`.
#[must_use]
pub fn mask_handles(mask: &Mask, frame: &ClipFrame) -> Option<MaskHandles> {
    let (w, h) = half_box(mask, frame);
    let at = |point: (f64, f64)| {
        let (u, v) = out_of_mask(mask, frame, point);
        frame.canvas(u, v)
    };
    let corners = [at((-w, h))?, at((w, h))?, at((w, -h))?, at((-w, -h))?];
    let line = matches!(mask.shape, MaskShape::Linear | MaskShape::Mirror)
        .then(|| Some([at((-w.max(0.5), 0.0))?, at((w.max(0.5), 0.0))?]))
        .flatten();
    Some(MaskHandles {
        middle: at((0.0, 0.0))?,
        corners,
        turn: at((0.0, h + KNOB_GAP))?,
        feather: at((0.0, -(h + KNOB_GAP + f64::from(mask.feather) * 0.5)))?,
        line,
    })
}

/// The handle of `mask` canvas pixel `(x, y)` lands on, within `reach`
/// pixels of a knob or a corner, or inside the box for a move.
#[must_use]
pub fn mask_pick(mask: &Mask, frame: &ClipFrame, x: f64, y: f64, reach: f64) -> Option<MaskHandle> {
    let handles = mask_handles(mask, frame)?;
    let near = |(hx, hy): (f64, f64)| (hx - x).hypot(hy - y) <= reach;
    if near(handles.turn) {
        return Some(MaskHandle::Turn);
    }
    if near(handles.feather) {
        return Some(MaskHandle::Feather);
    }
    let sides = [(false, true), (true, true), (true, false), (false, false)];
    for (corner, (right, up)) in handles.corners.iter().zip(sides) {
        if near(*corner) {
            return Some(MaskHandle::Corner { right, up });
        }
    }
    let inside = frame.clip(x, y).is_some_and(|point| {
        let (a, b) = into_mask(mask, frame, point);
        let (w, h) = half_box(mask, frame);
        a.abs() <= w && b.abs() <= h
    });
    (inside || near(handles.middle)).then_some(MaskHandle::Move)
}

/// A drag on one handle of one mask, measured from where it started.
#[derive(Clone, Debug, PartialEq)]
pub struct MaskGesture {
    segment_id: SegmentId,
    index: usize,
    color: bool,
    frame: ClipFrame,
    start: Mask,
    handle: MaskHandle,
    /// Where the finger came down, as a clip point.
    grab: (f64, f64),
    /// The offset from the clip's start to key the mask at, when it has
    /// keys.
    keyed: Option<Micros>,
    /// The names its keys go under.
    key_record: Option<String>,
}

impl MaskGesture {
    /// A drag on the mask at `index` of `segment_id`'s clip masks, or with
    /// `color` its colour masks, at timeline `time`, from canvas pixel
    /// `(x, y)` on `handle`. `None` when the clip has no such mask.
    #[must_use]
    pub fn begin(
        draft: &Draft,
        segment_id: &SegmentId,
        place: (usize, bool),
        frame: ClipFrame,
        time: Micros,
        handle: MaskHandle,
        (x, y): (f64, f64),
    ) -> Option<Self> {
        let held = Held::read(draft, segment_id, place, time)?;
        Some(Self {
            segment_id: segment_id.clone(),
            index: place.0,
            color: place.1,
            frame,
            start: held.start,
            handle,
            grab: frame.clip(x, y)?,
            keyed: held.keyed,
            key_record: held.key_record,
        })
    }

    /// Whether the drag is on a colour mask.
    #[must_use]
    pub fn color(&self) -> bool {
        self.color
    }

    /// The mask as it was when the drag began.
    #[must_use]
    pub fn start(&self) -> &Mask {
        &self.start
    }

    /// The mask with the finger at canvas pixel `(x, y)`; as it began
    /// where the finger is past what the camera sees of the clip.
    #[must_use]
    pub fn step(&self, x: f64, y: f64) -> Mask {
        let Some(now) = self.frame.clip(x, y) else {
            return self.start;
        };
        let start = self.start;
        let mut mask = start;
        #[allow(clippy::cast_possible_truncation)]
        match self.handle {
            MaskHandle::Move => {
                mask.x = (f64::from(start.x) + now.0 - self.grab.0).clamp(-2.0, 2.0) as f32;
                mask.y = (f64::from(start.y) + now.1 - self.grab.1).clamp(-2.0, 2.0) as f32;
            }
            MaskHandle::Corner { .. } => {
                let (a, b) = into_mask(&start, &self.frame, now);
                let (across, up) = halves(&start, &self.frame);
                mask.width = (a.abs() / across).clamp(MIN_SIDE, MAX_SIDE) as f32;
                mask.height = (b.abs() / up).clamp(MIN_SIDE, MAX_SIDE) as f32;
            }
            MaskHandle::Turn => {
                let middle = (f64::from(start.x), f64::from(start.y));
                let (across, up) = halves(&start, &self.frame);
                let angle =
                    |(u, v): (f64, f64)| ((v - middle.1) * up).atan2((u - middle.0) * across);
                let turned = (angle(now) - angle(self.grab)).to_degrees();
                let rotation = f64::from(start.rotation) + turned;
                // Kept within a half turn either way.
                mask.rotation = ((rotation + 180.0).rem_euclid(360.0) - 180.0) as f32;
            }
            MaskHandle::Feather => {
                // Down and out of the box softens.
                let (_, from) = into_mask(&start, &self.frame, self.grab);
                let (_, to) = into_mask(&start, &self.frame, now);
                mask.feather =
                    (f64::from(start.feather) + 2.0 * (from - to)).clamp(0.0, 1.0) as f32;
            }
        }
        mask
    }

    /// The requests that store `mask` as the drag left it: keys at the
    /// time shown when the mask is keyed, or the mask itself, a shared
    /// record copied to `material_id`.
    #[must_use]
    pub fn requests(&self, mask: &Mask, material_id: &MaterialId) -> Vec<Request> {
        let held = Held {
            start: self.start,
            keyed: self.keyed,
            key_record: self.key_record.clone(),
        };
        held.requests(
            &self.segment_id,
            (self.index, self.color),
            mask,
            material_id,
        )
    }
}

/// A mask as it is at one time, and how its keys are stored.
struct Held {
    start: Mask,
    /// The offset from the clip's start to key the mask at, when it has
    /// keys.
    keyed: Option<Micros>,
    /// The names its keys go under.
    key_record: Option<String>,
}

impl Held {
    fn read(
        draft: &Draft,
        segment_id: &SegmentId,
        (index, color): (usize, bool),
        time: Micros,
    ) -> Option<Self> {
        let segment = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id == *segment_id)?;
        let kind = if color { COLOR_MASK } else { MASK };
        let listed = listed_masks(draft, segment, kind).into_iter().nth(index)?;
        let start = listed.at(segment, &draft.keyframe_graph_list, time);
        let key_record = listed.key_record().map(str::to_owned);
        let names = MASK_KEYS.map(|name| mask_key(name, key_record.as_deref()));
        let has_keys = segment
            .common_keyframes
            .iter()
            .any(|group| names.contains(&group.property_type) && !group.keyframe_list.is_empty());
        let offset = time.0.saturating_sub(segment.target.start.0);
        Some(Self {
            start,
            keyed: has_keys.then_some(Micros(offset)),
            key_record,
        })
    }

    /// Keys for the keyed numbers when the mask has keys, and the mask
    /// itself stored when it has none or a part keys leave out (its shape,
    /// mode or invert) changed.
    fn requests(
        &self,
        segment_id: &SegmentId,
        (index, color): (usize, bool),
        mask: &Mask,
        material_id: &MaterialId,
    ) -> Vec<Request> {
        let mut requests = Vec::new();
        let unkeyed = (mask.shape, mask.mode, mask.invert)
            != (self.start.shape, self.start.mode, self.start.invert);
        if self.keyed.is_none() || unkeyed {
            requests.push(Request::EditMask {
                segment_id: segment_id.clone(),
                index,
                material_id: material_id.clone(),
                mask: *mask,
                art: None,
                color,
            });
        }
        if let Some(offset) = self.keyed {
            let values = [
                mask.x,
                mask.y,
                mask.width,
                mask.height,
                mask.rotation,
                mask.feather,
                mask.round,
            ];
            requests.push(Request::KeyValues {
                segment_id: segment_id.clone(),
                offset,
                values: MASK_KEYS
                    .iter()
                    .zip(values)
                    .map(|(name, value)| {
                        (mask_key(name, self.key_record.as_deref()), f64::from(value))
                    })
                    .collect(),
            });
        }
        requests
    }
}

/// The requests that make the mask at `place` (its index, and whether it
/// is a colour mask) of `segment_id` into `mask` at timeline `time`, as a
/// slider or a tap changes it: keyed at `time` when it has keys, stored
/// otherwise, a shared record copied to `material_id`. `None` when the
/// clip has no such mask.
#[must_use]
pub fn mask_edit_requests(
    draft: &Draft,
    segment_id: &SegmentId,
    place: (usize, bool),
    time: Micros,
    mask: &Mask,
    material_id: &MaterialId,
) -> Option<Vec<Request>> {
    let held = Held::read(draft, segment_id, place, time)?;
    Some(held.requests(segment_id, place, mask, material_id))
}

/// Canvas pixel `(x, y)` as a point in `mask`'s box, -1 to 1 each way
/// with y up, where a pen or brush mask's drawing is measured; `None`
/// where the pixel shows no point of the clip.
#[must_use]
pub fn box_point(mask: &Mask, frame: &ClipFrame, x: f64, y: f64) -> Option<[f32; 2]> {
    let (a, b) = into_mask(mask, frame, frame.clip(x, y)?);
    let (w, h) = half_box(mask, frame);
    #[allow(clippy::cast_possible_truncation)]
    Some([(a / w.max(1e-4)) as f32, (b / h.max(1e-4)) as f32])
}

/// A brush stroke from the canvas pixels a finger went through, `size`
/// pixels wide, in `mask`'s box. Points closer than a pixel and a half
/// are one point, and points that show no part of the clip are left out.
/// `None` with no points.
#[must_use]
pub fn brush_stroke(
    mask: &Mask,
    frame: &ClipFrame,
    trace: &[(f64, f64)],
    size: f64,
    erase: bool,
) -> Option<BrushStroke> {
    let mut kept: Vec<(f64, f64)> = Vec::with_capacity(trace.len());
    let seen = |point: &&(f64, f64)| box_point(mask, frame, point.0, point.1).is_some();
    for &point in trace.iter().filter(seen) {
        if kept
            .last()
            .is_none_or(|last| (last.0 - point.0).hypot(last.1 - point.1) >= BRUSH_STEP)
        {
            kept.push(point);
        }
    }
    let first = *kept.first()?;
    // The width across the box: a pixel step to the side, in box parts.
    let middle = box_point(mask, frame, first.0, first.1)?;
    let side = box_point(mask, frame, first.0 + size, first.1)
        .or_else(|| box_point(mask, frame, first.0 - size, first.1))?;
    // A mask kept to its clip's real shape has a box as wide as it says, so
    // a step up the box is measured in the same parts as one across it.
    let up = if mask.true_shape {
        let (w, h) = half_box(mask, frame);
        h / w.max(1e-4)
    } else {
        1.0
    };
    let across = f64::from(side[0] - middle[0]).hypot(f64::from(side[1] - middle[1]) * up);
    #[allow(clippy::cast_possible_truncation)]
    let size = (across as f32).clamp(1e-3, 2.0);
    Some(BrushStroke {
        points: kept
            .iter()
            .filter_map(|&(x, y)| box_point(mask, frame, x, y))
            .collect(),
        size,
        erase,
    })
}

/// `strokes` as a brush mask's drawing, with `stroke` added at the end.
#[must_use]
pub fn brush_art(art: Option<&MaskArt>, stroke: BrushStroke) -> MaskArt {
    let mut strokes = match art {
        Some(MaskArt::Brush { strokes }) => strokes.clone(),
        _ => Vec::new(),
    };
    strokes.push(stroke);
    MaskArt::Brush { strokes }
}

/// A pen mask's drawing through the canvas pixels of `points`, each with
/// its handles as canvas pixel offsets, as [`crate::PenPath`] gives them.
/// `None` with fewer than three points, or one the clip is not seen at.
#[must_use]
pub fn pen_art(mask: &Mask, frame: &ClipFrame, points: &[ShapePoint]) -> Option<MaskArt> {
    if points.len() < 3 {
        return None;
    }
    let to_box = |(x, y): (f64, f64)| {
        let [a, b] = box_point(mask, frame, x, y)?;
        Some([f64::from(a), f64::from(b)])
    };
    let points = points
        .iter()
        .map(|point| {
            let at = to_box((point.at[0], point.at[1]))?;
            let handle = |offset: [f64; 2]| {
                let end = to_box((point.at[0] + offset[0], point.at[1] + offset[1]))?;
                Some([end[0] - at[0], end[1] - at[1]])
            };
            Some(ShapePoint {
                at,
                handle_in: handle(point.handle_in)?,
                handle_out: handle(point.handle_out)?,
                round: 0.0,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let art = MaskArt::Pen { points };
    art.is_valid().then_some(art)
}

/// A text mask's box for words `aspect` times as wide as they are tall on
/// a clip `clip` pixels in size: `width` of the clip across, tall enough
/// that the letters keep their shape.
#[must_use]
pub fn text_box(aspect: f32, clip: (f64, f64), width: f32) -> (f32, f32) {
    let (cw, ch) = (clip.0.max(1.0), clip.1.max(1.0));
    let pixels_across = f64::from(width) * cw;
    #[allow(clippy::cast_possible_truncation)]
    let height = (pixels_across / f64::from(aspect.max(1e-3)) / ch) as f32;
    (width, height.clamp(0.01, 4.0))
}

#[cfg(test)]
mod tests;
