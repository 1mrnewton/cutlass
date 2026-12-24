//! A clip's round corners and border ([`cutlass_model::ClipEdge`]) worked
//! out on the canvas: how much of each canvas pixel the card covers, how
//! much of that is border, from the distance to its edge.
//!
//! The card is measured in canvas pixels as the clip is drawn at scale 1,
//! and every canvas pixel is taken back to it, so the corners and the
//! border size, turn and tilt with the clip and are smooth at any size.
//! The renderer's `clip_edge.wgsl` is the same arithmetic.

use cutlass_effects::MaskFrame;
use cutlass_model::{ClipEdgeLook, Draft, MaterialRef, Micros, Segment};
use cutlass_picture::CpuBytes;

use crate::media::CardPlace;

/// The least change of the distance across a canvas pixel, below which a
/// pixel is wholly in or out.
const FLAT: f32 = 1e-4;

/// A clip's edge as one frame draws it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeField {
    /// Canvas pixel to the point of the card it shows, in the card's own
    /// pixels from its middle, y down; row-major, projective.
    pub frame: MaskFrame,
    /// Half the card's width and height.
    pub half: [f32; 2],
    /// The corner radius, no more than the shorter half.
    pub corners: f32,
    /// The border's width inside the edge; 0 for none.
    pub border: f32,
    /// The border's colour, premultiplied by the clip's opacity.
    pub color: [f32; 4],
}

impl EdgeField {
    /// `look` round a clip placed as `card` on a `canvas`.
    pub(crate) fn of(look: ClipEdgeLook, card: CardPlace, canvas: (u32, u32)) -> Option<Self> {
        let (frame, half) = card.frame(canvas)?;
        let alpha = card.opacity();
        let [r, g, b] = look.border_color.map(|channel| (channel * alpha) as f32);
        Some(Self {
            frame: frame.0.map(|value| value as f32),
            half: half.map(|side| side as f32),
            corners: look.corners.min(half[0]).min(half[1]) as f32,
            border: look.border_width as f32,
            color: [r, g, b, alpha as f32],
        })
    }

    /// The field for a canvas `scale` times this one's size each way.
    #[must_use]
    pub fn scaled(self, scale: (f64, f64)) -> Self {
        if scale == (1.0, 1.0) {
            return self;
        }
        let frame = cutlass_effects::scaled_frame(self.frame, scale.0 as f32, scale.1 as f32);
        Self { frame, ..self }
    }

    /// The same edge with nothing drawn where its border is, for a pass
    /// that reads what of the clip shows.
    #[must_use]
    pub(crate) fn unlit(self) -> Self {
        Self {
            color: [0.0; 4],
            ..self
        }
    }

    fn point(&self, x: f32, y: f32) -> Option<[f32; 2]> {
        let [a, b, c, d, e, f, g, h, i] = self.frame;
        let w = g * x + h * y + i;
        (w > 0.0).then_some([(a * x + b * y + c) / w, (d * x + e * y + f) / w])
    }

    /// How much of canvas point `(x, y)`'s pixel is inside the card with
    /// `inset` taken off each side.
    fn inside(&self, x: f32, y: f32, inset: f32) -> f32 {
        let half = self.half.map(|side| side - inset);
        if half[0] <= 0.0 || half[1] <= 0.0 {
            return 0.0;
        }
        let round = (self.corners - inset).max(0.0);
        let away = |x: f32, y: f32| {
            self.point(x, y).map(|[u, v]| {
                let (qx, qy) = (u.abs() - half[0] + round, v.abs() - half[1] + round);
                qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - round
            })
        };
        let (Some(here), Some(left), Some(right), Some(up), Some(down)) = (
            away(x, y),
            away(x - 0.5, y),
            away(x + 0.5, y),
            away(x, y - 0.5),
            away(x, y + 0.5),
        ) else {
            return 0.0;
        };
        let step = (right - left).hypot(down - up).max(FLAT);
        (0.5 - here / step).clamp(0.0, 1.0)
    }

    /// `input`, a canvas-sized premultiplied picture of the clip, cut to
    /// the card with its border over it.
    pub(crate) fn apply(&self, input: CpuBytes) -> CpuBytes {
        let (width, height) = (input.width(), input.height());
        let mut rgba = input.rgba().to_vec();
        let row = (width as usize).max(1);
        for (index, pixel) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let (x, y) = ((index % row) as f32 + 0.5, (index / row) as f32 + 0.5);
            let card = self.inside(x, y, 0.0);
            let picture = if card > 0.0 && self.border > 0.0 {
                self.inside(x, y, self.border)
            } else {
                1.0
            };
            for (channel, border) in pixel.iter_mut().zip(self.color) {
                let mixed = f32::from(*channel) * picture + border * 255.0 * (1.0 - picture);
                *channel = (mixed * card).round().clamp(0.0, 255.0) as u8;
            }
        }
        CpuBytes::new(width, height, rgba).unwrap_or(input)
    }
}

/// `segment`'s edge at `time` when it has one to draw: a video, photo or
/// compound clip's. A frameless compound and a 3D model have no box, so no
/// edge.
pub(crate) fn look(draft: &Draft, segment: &Segment, time: Micros) -> Option<ClipEdgeLook> {
    // Most clips have none: nothing more is looked up for them.
    let keyed = segment
        .common_keyframes
        .iter()
        .any(|group| cutlass_model::ClipEdgeKey::of(&group.property_type).is_some());
    if segment.frameless || (segment.edge.is_none() && !keyed) {
        return None;
    }
    if !matches!(
        draft.materials.get(segment.material_id.as_str()),
        Some(MaterialRef::Video(_) | MaterialRef::Draft(_))
    ) {
        return None;
    }
    if crate::model3d::shows_model(draft, segment) {
        return None;
    }
    let look = cutlass_model::clip_edge_at(segment, &draft.keyframe_graph_list, time);
    (!look.is_none()).then_some(look)
}
