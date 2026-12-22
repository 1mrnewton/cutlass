//! Where a title's letters land on the canvas: its picture's box, the box
//! its ink fills and its lines' baselines, and the size and place that put
//! the ink in a box asked for. The letters are measured by whoever holds
//! the faces; the sums are here, for a reader and an edit to share.

use serde::{Deserialize, Serialize};

use crate::clip::Clip;
use crate::keyframe::clip_at;
use crate::{Draft, KeyframeGraph, Micros, Segment};

/// A title's letters measured at scale 1, in canvas pixels, right and down
/// from the middle the title is placed by.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextInk {
    /// The picture's width and height, with its room round the letters.
    pub size: [f64; 2],
    /// Left, top, right and bottom of what the letters and their outline
    /// cover; no shadow, glow or box behind them.
    pub ink: [f64; 4],
    /// Each straight line's baseline, down from the middle.
    pub baselines: Vec<f64>,
}

/// A title's boxes on the canvas, in canvas pixels from its top left:
/// left, top, right and bottom, as it lies flat before it is turned.
#[derive(Clone, Debug, PartialEq)]
pub struct TextBox {
    pub frame: [f64; 4],
    pub ink: [f64; 4],
    /// How far down each line's baseline is.
    pub baselines: Vec<f64>,
    /// Degrees clockwise the clip is then turned, about `pivot`.
    pub turn: f64,
    pub pivot: [f64; 2],
}

/// How a clip places its picture: its scale on each axis, negative when it
/// is mirrored, and the middle and the pivot at rest, in canvas pixels.
struct Placing {
    scale: [f64; 2],
    middle: [f64; 2],
    /// The pivot from the middle at scale 1, right and down.
    pivot: [f64; 2],
}

impl Placing {
    /// Where `point`, measured from the middle at scale 1, is drawn.
    fn at(&self, axis: usize, point: f64) -> f64 {
        let [scale, middle, pivot] = [self.scale, self.middle, self.pivot].map(|pair| pair[axis]);
        middle + pivot + (point - pivot) * scale
    }

    fn edges(&self, axis: usize, low: f64, high: f64) -> (f64, f64) {
        let (a, b) = (self.at(axis, low), self.at(axis, high));
        (a.min(b), a.max(b))
    }

    fn area(&self, [left, top, right, bottom]: [f64; 4]) -> [f64; 4] {
        let (left, right) = self.edges(0, left, right);
        let (top, bottom) = self.edges(1, top, bottom);
        [left, top, right, bottom]
    }
}

fn canvas(draft: &Draft) -> [f64; 2] {
    [draft.canvas_config.width, draft.canvas_config.height].map(|edge| f64::from(edge.max(1)))
}

/// Where a pivot stored as shares of the half size, y up, is from the
/// middle, right and down.
fn pivot(clip: &Clip, size: [f64; 2]) -> [f64; 2] {
    [clip.pivot.x * size[0] / 2.0, -clip.pivot.y * size[1] / 2.0]
}

/// The boxes of the title `segment`, measured as `measured`, at `time`.
/// Its keys count; its in and out animations do not. `None` when its keys
/// do not read.
#[must_use]
pub fn text_box(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    measured: &TextInk,
) -> Option<TextBox> {
    let graphs: &[KeyframeGraph] = &draft.keyframe_graph_list;
    let (clip, uniform) = clip_at(segment, graphs, time)?;
    let [width, height] = canvas(draft);
    let mirror = |on: bool| if on { -1.0 } else { 1.0 };
    let (across, down) = if uniform.on {
        (uniform.value, uniform.value)
    } else {
        (clip.scale.x, clip.scale.y)
    };
    let placing = Placing {
        scale: [
            across * mirror(clip.flip.horizontal),
            down * mirror(clip.flip.vertical),
        ],
        middle: [
            width / 2.0 * (1.0 + clip.transform.x),
            height / 2.0 * (1.0 - clip.transform.y),
        ],
        pivot: pivot(&clip, measured.size),
    };
    let half = measured.size.map(|edge| edge / 2.0);
    Some(TextBox {
        frame: placing.area([-half[0], -half[1], half[0], half[1]]),
        ink: placing.area(measured.ink),
        baselines: measured
            .baselines
            .iter()
            .map(|baseline| placing.at(1, *baseline))
            .collect(),
        turn: (-clip.rotation).rem_euclid(360.0) + 0.0,
        pivot: [
            placing.middle[0] + placing.pivot[0],
            placing.middle[1] + placing.pivot[1],
        ],
    })
}

/// The scale of each axis and the position, as a clip stores it, that put
/// the ink of a title measured as `measured` in the box `left`, `top`,
/// `width`, `height`: filling it both ways when `stretch`, else as large as
/// fits with the letters' own shape, in its middle. The clip's mirroring
/// and pivot stay. `None` for a box or letters with no size.
#[must_use]
pub fn text_fit(
    draft: &Draft,
    clip: &Clip,
    measured: &TextInk,
    [left, top, width, height]: [f64; 4],
    stretch: bool,
) -> Option<[[f64; 2]; 2]> {
    let [ink_left, ink_top, ink_right, ink_bottom] = measured.ink;
    let mut scale = [
        width / (ink_right - ink_left),
        height / (ink_bottom - ink_top),
    ];
    if !stretch {
        scale = [scale[0].min(scale[1]); 2];
    }
    let good = |value: &f64| value.is_finite() && *value > 0.0;
    if !(scale.iter().all(good) && good(&width) && good(&height)) {
        return None;
    }
    let mirrored = [clip.flip.horizontal, clip.flip.vertical];
    let pivot = pivot(clip, measured.size);
    let ink = [(ink_left + ink_right) / 2.0, (ink_top + ink_bottom) / 2.0];
    let wanted = [left + width / 2.0, top + height / 2.0];
    let mut middle = [0.0; 2];
    for axis in 0..2 {
        let sized = if mirrored[axis] {
            -scale[axis]
        } else {
            scale[axis]
        };
        middle[axis] = wanted[axis] - pivot[axis] - (ink[axis] - pivot[axis]) * sized;
    }
    let canvas = canvas(draft);
    let place = [
        middle[0] / (canvas[0] / 2.0) - 1.0,
        1.0 - middle[1] / (canvas[1] / 2.0),
    ];
    place
        .iter()
        .all(|at| at.is_finite())
        .then_some([scale, place])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SegmentId, TimeRange};

    fn measured() -> TextInk {
        TextInk {
            size: [200.0, 100.0],
            ink: [-80.0, -10.0, 90.0, 30.0],
            baselines: vec![24.0],
        }
    }

    fn put(point: &mut crate::Point, [x, y]: [f64; 2]) {
        (point.x, point.y) = (x, y);
    }

    fn close(a: &[f64], b: &[f64]) {
        assert!(
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-6),
            "{a:?} is not {b:?}"
        );
    }

    #[test]
    fn a_titles_boxes_follow_its_place_size_and_mirror() {
        let mut draft = Draft::empty("d");
        draft.canvas_config.width = 1000;
        draft.canvas_config.height = 500;
        let mut segment = Segment::new(SegmentId::new("a"), "m", TimeRange::new(0, 10));
        let at = |segment: &Segment| text_box(&draft, segment, Micros(0), &measured()).unwrap();
        close(&at(&segment).frame, &[400.0, 200.0, 600.0, 300.0]);
        close(&at(&segment).ink, &[420.0, 240.0, 590.0, 280.0]);
        close(&at(&segment).baselines, &[274.0]);
        segment.uniform_scale.value = 2.0;
        put(&mut segment.clip.transform, [0.1, 0.2]);
        close(&at(&segment).ink, &[390.0, 180.0, 730.0, 260.0]);
        segment.clip.flip.horizontal = true;
        close(&at(&segment).ink, &[370.0, 180.0, 710.0, 260.0]);
    }

    #[test]
    fn a_fitted_titles_ink_fills_its_box_whatever_its_pivot_and_mirror() {
        let mut draft = Draft::empty("d");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        let mut segment = Segment::new(SegmentId::new("a"), "m", TimeRange::new(0, 10));
        for (pivot, mirrored) in [
            ([0.0, 0.0], false),
            ([-1.0, 1.0], false),
            ([0.5, 0.0], true),
        ] {
            put(&mut segment.clip.pivot, pivot);
            segment.clip.flip.horizontal = mirrored;
            for stretch in [true, false] {
                let [scale, place] = text_fit(
                    &draft,
                    &segment.clip,
                    &measured(),
                    [100.0, 50.0, 1700.0, 800.0],
                    stretch,
                )
                .unwrap();
                segment.uniform_scale.on = false;
                put(&mut segment.clip.scale, scale);
                put(&mut segment.clip.transform, place);
                let ink = text_box(&draft, &segment, Micros(0), &measured())
                    .unwrap()
                    .ink;
                if stretch {
                    close(&ink, &[100.0, 50.0, 1800.0, 850.0]);
                } else {
                    close(&scale, &[10.0, 10.0]);
                    close(&ink, &[100.0, 250.0, 1800.0, 650.0]);
                }
            }
        }
        for flat in [[0.0, 0.0, 0.0, 10.0], [0.0, 0.0, 10.0, f64::NAN]] {
            assert!(text_fit(&draft, &segment.clip, &measured(), flat, true).is_none());
        }
    }
}
