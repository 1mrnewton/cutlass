//! The order clips are drawn in, bottom first.
//!
//! The rows decide it, for every kind: the track list is the row order with
//! index 0 the top row, so the bottom row is drawn first and the top row
//! last, on top, as the timeline shows it. Clips on one row are drawn in
//! their order on it. An effect, filter or adjustment then changes only the
//! rows under it, and a clip on a row above covers it.
//!
//! With Free layer on, the pictures of one kind (videos; or titles and
//! stickers, which share a layer band) are stacked by their own
//! `render_index` instead: they trade places among the places their kind
//! holds in the row order, so the other clips keep theirs.

use std::cmp::Reverse;

use crate::{Draft, Micros, Segment, TrackAttribute, TrackType};

/// A clip's place in the drawing order. Sorting keys ascending gives the
/// order to draw in, bottom first.
pub type PaintOrder = (i32, Reverse<usize>, usize);

/// The drawing order of the clip at `segment_index` on the track at
/// `track_index` in the draft's track list, at `layer`: the clip's
/// [`PaintLayers::at`], which comes first.
#[must_use]
pub fn paint_order(layer: i32, track_index: usize, segment_index: usize) -> PaintOrder {
    (layer, Reverse(track_index), segment_index)
}

/// Whether clips of `kind` are pictures Free layer stacks by their own
/// `render_index`.
#[must_use]
pub fn is_free_picture(kind: &TrackType) -> bool {
    matches!(
        kind,
        TrackType::Video | TrackType::Sticker | TrackType::Text
    )
}

/// A clip in 3D as the drawing order sees it, in the camera's own frame
/// (the camera at the origin, looking down -z), in canvas pixels: how far
/// ahead of the camera its middle is, that middle, and a line square to
/// its card, either way out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthCard {
    pub far: f64,
    pub middle: [f64; 3],
    pub normal: [f64; 3],
}

impl DepthCard {
    /// A card `far` ahead of the camera, facing it square on.
    #[must_use]
    pub const fn facing(far: f64) -> Self {
        Self {
            far,
            middle: [0.0, 0.0, -far],
            normal: [0.0, 0.0, 1.0],
        }
    }

    /// A body of its own, such as a 3D model, around `middle`: it has no
    /// plane, so a card goes behind or before it by the card's plane alone,
    /// and two bodies by how far their middles are.
    #[must_use]
    pub fn body(middle: [f64; 3]) -> Self {
        Self {
            far: -middle[2],
            middle,
            normal: [0.0; 3],
        }
    }

    fn is_body(&self) -> bool {
        self.normal == [0.0; 3]
    }

    /// Which side of this card's plane `point` is: 1 the camera's side, -1
    /// the far side, 0 on it, within [`PLANE_SLACK`] canvas pixels. 0 for
    /// a card seen edge on, whose plane passes the camera.
    fn side(&self, point: [f64; 3]) -> i8 {
        let n = self.normal;
        let length = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if !(length.is_finite() && length > 0.0) {
            return 0;
        }
        let along = |p: [f64; 3]| {
            ((p[0] - self.middle[0]) * n[0]
                + (p[1] - self.middle[1]) * n[1]
                + (p[2] - self.middle[2]) * n[2])
                / length
        };
        let (camera, point) = (along([0.0; 3]), along(point));
        if !(camera.is_finite() && point.is_finite())
            || camera.abs() <= PLANE_SLACK
            || point.abs() <= PLANE_SLACK
        {
            return 0;
        }
        if (camera > 0.0) == (point > 0.0) {
            1
        } else {
            -1
        }
    }
}

/// How far off a card's plane, in canvas pixels, a point still counts as
/// on it.
pub const PLANE_SLACK: f64 = 1e-3;

/// Whether the card `lower` on the lower row is drawn before `upper` (in
/// the first place), after it, or either: drawn first is the card behind
/// the other's plane while the other is not behind its own; cards on one
/// plane keep their rows' order; cards that cross or face each other say
/// nothing.
fn plane_order(lower: &DepthCard, upper: &DepthCard) -> Option<bool> {
    let (upper_side, lower_side) = (lower.side(upper.middle), upper.side(lower.middle));
    if lower.is_body() && upper.is_body() && lower.far != upper.far {
        return None;
    }
    match (upper_side, lower_side) {
        (0, 0) => Some(true),
        (1.., ..=0) | (0, -1) => Some(true),
        (..=0, 1..) | (-1, 0) => Some(false),
        _ => None,
    }
}

/// The layer each clip of a draft is drawn at, the first part of its
/// [`paint_order`].
#[derive(Clone, Debug, Default)]
pub struct PaintLayers {
    /// By track, then segment: the clip's place, bottom first. Empty with
    /// Free layer off, where every clip is at layer 0 and its row decides.
    places: Vec<Vec<i32>>,
}

impl PaintLayers {
    #[must_use]
    pub fn of(draft: &Draft) -> Self {
        if !draft.config.free_layer {
            return Self::default();
        }
        // Every clip in row order, bottom first.
        let mut slots: Vec<(usize, usize)> = Vec::new();
        for (track, row) in draft.tracks.iter().enumerate().rev() {
            slots.extend((0..row.segments.len()).map(|at| (track, at)));
        }
        let mut places: Vec<Vec<i32>> = draft
            .tracks
            .iter()
            .map(|row| vec![0; row.segments.len()])
            .collect();
        let place = |at: usize| i32::try_from(at).unwrap_or(i32::MAX);
        // A kind's band, by its floor; anything else keeps its slot.
        let band = |track: usize| {
            let kind = &draft.tracks[track].kind;
            is_free_picture(kind).then(|| kind.clone().render_floor().unwrap_or(0))
        };
        let mut bands: Vec<i32> = slots.iter().filter_map(|&(t, _)| band(t)).collect();
        bands.sort_unstable();
        bands.dedup();
        for (at, &(track, segment)) in slots.iter().enumerate() {
            if band(track).is_none() {
                places[track][segment] = place(at);
            }
        }
        for floor in bands {
            let held: Vec<usize> = (0..slots.len())
                .filter(|&at| band(slots[at].0) == Some(floor))
                .collect();
            let mut pictures: Vec<(usize, usize)> = held.iter().map(|&at| slots[at]).collect();
            pictures.sort_by_key(|&(track, segment)| {
                paint_order(
                    draft.tracks[track].segments[segment].render_index,
                    track,
                    segment,
                )
            });
            for (&at, (track, segment)) in held.iter().zip(pictures) {
                places[track][segment] = place(at);
            }
        }
        Self { places }
    }

    /// The places at `time`, with clips in 3D drawn back to front.
    ///
    /// `depth` gives a clip in 3D its card as the camera sees it, and
    /// nothing for a flat clip. Walking the drawing order bottom first,
    /// over the clips drawn at `time` (a camera, a sound, a hidden row or
    /// clip and a clip not at `time` are not drawn), each run of clips in
    /// 3D with no flat clip between them trades places so what is behind
    /// is drawn first. Of two cards, the one whose middle is behind the
    /// other's plane, the other's middle not behind its own, is drawn
    /// first, so a card lying on a larger one just in front of it is drawn
    /// over it wherever on it it lies and however the two are tipped;
    /// cards on one plane keep their rows' order; cards that cross or face
    /// each other go by how far ahead of the camera their middles are, the
    /// farthest first. Among cards free to go next, the farthest goes
    /// first, equal ones in their rows' order; where the planes go round
    /// in a ring, the farthest of the rest breaks it. A flat clip stays
    /// where its row puts it, above or below the run. With nothing to
    /// trade, these are [`PaintLayers::of`].
    #[must_use]
    pub fn in_depth(
        draft: &Draft,
        time: Micros,
        depth: impl Fn(&Segment) -> Option<DepthCard>,
    ) -> Self {
        let base = Self::of(draft);
        let mut slots: Vec<(usize, usize)> = draft
            .tracks
            .iter()
            .enumerate()
            .flat_map(|(track, row)| (0..row.segments.len()).map(move |at| (track, at)))
            .collect();
        slots.sort_by_key(|&(track, segment)| base.order(track, segment));
        // Each run: its clips' slots in the order, and their cards.
        let mut runs: Vec<Vec<(usize, DepthCard)>> = Vec::new();
        let mut run: Vec<(usize, DepthCard)> = Vec::new();
        for (at, &(track, index)) in slots.iter().enumerate() {
            let row = &draft.tracks[track];
            let segment = &row.segments[index];
            let drawn = !matches!(
                row.kind,
                TrackType::Camera | TrackType::Audio | TrackType::TextToVideoTextAudio
            ) && !row.attribute.contains(TrackAttribute::HIDE)
                && segment.visible
                && covers(segment, time);
            if !drawn {
                continue;
            }
            match depth(segment) {
                Some(card) if card.far.is_finite() => run.push((at, card)),
                _ => runs.push(std::mem::take(&mut run)),
            }
        }
        runs.push(run);
        let mut places: Vec<(usize, usize)> = (0..slots.len()).map(|at| (at, at)).collect();
        let mut traded = false;
        for run in runs.into_iter().filter(|run| run.len() > 1) {
            let sorted = back_to_front(&run);
            for (&(place, _), &slot) in run.iter().zip(&sorted) {
                traded |= place != slot;
                places[slot].1 = place;
            }
        }
        if !traded {
            return base;
        }
        let mut layers: Vec<Vec<i32>> = draft
            .tracks
            .iter()
            .map(|row| vec![0; row.segments.len()])
            .collect();
        for (slot, place) in places {
            let (track, segment) = slots[slot];
            layers[track][segment] = i32::try_from(place).unwrap_or(i32::MAX);
        }
        Self { places: layers }
    }

    /// The layer of the clip at `segment_index` on track `track_index`.
    #[must_use]
    pub fn at(&self, track_index: usize, segment_index: usize) -> i32 {
        self.places
            .get(track_index)
            .and_then(|row| row.get(segment_index))
            .copied()
            .unwrap_or(0)
    }

    /// The clip's whole [`paint_order`].
    #[must_use]
    pub fn order(&self, track_index: usize, segment_index: usize) -> PaintOrder {
        paint_order(
            self.at(track_index, segment_index),
            track_index,
            segment_index,
        )
    }
}

/// The slots of a run of cards, given bottom first, in the order to draw
/// them: see [`PaintLayers::in_depth`].
fn back_to_front(run: &[(usize, DepthCard)]) -> Vec<usize> {
    let count = run.len();
    // before[i][j]: card i is drawn before card j.
    let mut before = vec![vec![false; count]; count];
    for lower in 0..count {
        for upper in lower + 1..count {
            match plane_order(&run[lower].1, &run[upper].1) {
                Some(true) => before[lower][upper] = true,
                Some(false) => before[upper][lower] = true,
                None => {}
            }
        }
    }
    let mut placed = vec![false; count];
    let mut order = Vec::with_capacity(count);
    // The farthest of `pick`, the lowest row first among equals.
    let farthest = |pick: &dyn Fn(usize) -> bool, placed: &[bool]| {
        (0..count)
            .filter(|&at| !placed[at] && pick(at))
            .fold(None, |best: Option<usize>, at| match best {
                Some(best) if run[best].1.far.total_cmp(&run[at].1.far).is_ge() => Some(best),
                _ => Some(at),
            })
    };
    while order.len() < count {
        let free = |at: usize| (0..count).all(|other| placed[other] || !before[other][at]);
        let Some(next) = farthest(&free, &placed).or_else(|| farthest(&|_| true, &placed)) else {
            break;
        };
        placed[next] = true;
        order.push(run[next].0);
    }
    order
}

fn covers(segment: &Segment, time: Micros) -> bool {
    let start = segment.target.start.0;
    time.0 >= start && time.0.saturating_sub(start) < segment.target.duration.0
}

#[cfg(test)]
mod tests {
    use super::{DepthCard, PaintLayers, paint_order};
    use crate::{Draft, Micros, Segment, TimeRange, Track, TrackAttribute, TrackType};

    #[test]
    fn on_one_layer_the_upper_row_is_drawn_over_the_lower() {
        // Row 0 is the top of the timeline, so it comes later in the order.
        assert!(paint_order(0, 0, 0) > paint_order(0, 1, 0));
    }

    #[test]
    fn clips_on_one_row_keep_their_order_on_it() {
        assert!(paint_order(0, 3, 1) > paint_order(0, 3, 0));
    }

    #[test]
    fn a_clip_starting_at_the_least_time_there_is_covers_nothing_now() {
        // A file may hold any start; the time since this one is no number.
        let segment = Segment::new("s", "m", TimeRange::new(i64::MIN, 1_000));
        assert!(!super::covers(&segment, Micros(0)));
        assert!(super::covers(&segment, Micros(i64::MIN + 999)));
    }

    /// Rows, top first, each with one clip named as the row's kind and
    /// carrying the layer given.
    fn rows(free: bool, rows: &[(&str, TrackType, i32)]) -> Draft {
        let mut draft = Draft::empty("D");
        draft.tracks.clear();
        draft.config.free_layer = free;
        for (id, kind, layer) in rows {
            let mut track = Track::main(*id);
            track.kind = kind.clone();
            let mut segment = Segment::new(*id, "m", TimeRange::new(0, 1_000_000));
            segment.render_index = *layer;
            track.segments.push(segment);
            draft.tracks.push(track);
        }
        draft
    }

    fn drawn(draft: &Draft) -> Vec<String> {
        let layers = PaintLayers::of(draft);
        let mut keys: Vec<_> = (0..draft.tracks.len())
            .map(|t| {
                (
                    layers.order(t, 0),
                    draft.tracks[t].segments[0].id.to_string(),
                )
            })
            .collect();
        keys.sort();
        keys.into_iter().map(|(_, id)| id).collect()
    }

    #[test]
    fn the_rows_decide_for_every_kind_bottom_first() {
        let draft = rows(
            false,
            &[
                ("overlay", TrackType::Video, 0),
                ("effect", TrackType::Effect, 11_000),
                ("title", TrackType::Text, 14_000),
                ("main", TrackType::Video, 0),
            ],
        );
        // The effect sits under the overlay's row, so it is drawn before it
        // and changes only the title and the main clip; the overlay covers.
        assert_eq!(drawn(&draft), ["main", "title", "effect", "overlay"]);
    }

    #[test]
    fn a_shape_row_over_a_title_row_covers_the_title() {
        let draft = rows(
            false,
            &[
                ("door", TrackType::Sticker, 14_000),
                ("title", TrackType::Text, 14_000),
                ("main", TrackType::Video, 0),
            ],
        );
        assert_eq!(drawn(&draft), ["main", "title", "door"]);
    }

    #[test]
    fn free_layer_trades_places_within_a_kind_and_keeps_the_rest() {
        let draft = rows(
            true,
            &[
                ("high", TrackType::Video, 0),
                ("effect", TrackType::Effect, 11_000),
                ("title", TrackType::Text, 14_000),
                ("main", TrackType::Video, 2),
            ],
        );
        // Main is brought to the front of the videos: it takes the top
        // video place, high takes main's, and the effect and the title
        // stay where their rows put them.
        assert_eq!(drawn(&draft), ["high", "title", "effect", "main"]);
        // Off, the same layers mean nothing.
        let mut off = draft.clone();
        off.config.free_layer = false;
        assert_eq!(drawn(&off), ["main", "title", "effect", "high"]);
    }

    /// Clips named for their rows, top first, each at depth `far` when it
    /// is in 3D, drawn at time 0 with the depth `far` gives.
    fn deep(draft: &Draft, far: &[(&str, f64)]) -> Vec<String> {
        let layers = PaintLayers::in_depth(draft, Micros(0), |segment| {
            far.iter()
                .find(|(id, _)| *id == segment.id.as_str())
                .map(|(_, far)| DepthCard::facing(*far))
        });
        let mut keys: Vec<_> = (0..draft.tracks.len())
            .flat_map(|t| (0..draft.tracks[t].segments.len()).map(move |s| (t, s)))
            .map(|(t, s)| {
                (
                    layers.order(t, s),
                    draft.tracks[t].segments[s].id.to_string(),
                )
            })
            .collect();
        keys.sort();
        keys.into_iter().map(|(_, id)| id).collect()
    }

    #[test]
    fn clips_in_3d_are_drawn_farthest_first_and_flat_ones_where_their_rows_are() {
        let draft = rows(
            false,
            &[
                ("title", TrackType::Text, 14_000),
                ("near", TrackType::Video, 0),
                ("far", TrackType::Video, 0),
                ("middle", TrackType::Sticker, 0),
                ("main", TrackType::Video, 0),
            ],
        );
        let far = [("near", 100.0), ("far", 900.0), ("middle", 500.0)];
        assert_eq!(
            deep(&draft, &far),
            ["main", "far", "middle", "near", "title"]
        );
        // Nothing in 3D: the rows decide, as `of` does.
        assert_eq!(deep(&draft, &[]), drawn(&draft));
        // A flat clip between them splits the run: each side sorts alone.
        let split = rows(
            false,
            &[
                ("near", TrackType::Video, 0),
                ("far", TrackType::Video, 0),
                ("flat", TrackType::Video, 0),
                ("close", TrackType::Video, 0),
                ("away", TrackType::Video, 0),
            ],
        );
        let depths = [("near", 1.0), ("far", 9.0), ("close", 2.0), ("away", 8.0)];
        assert_eq!(
            deep(&split, &depths),
            ["away", "close", "flat", "far", "near"]
        );
        // Equal depths keep the rows' order.
        let tied = [("near", 5.0), ("far", 5.0), ("middle", 5.0)];
        assert_eq!(deep(&draft, &tied), drawn(&draft));
    }

    /// As [`deep`], with each clip's own card.
    fn carded(draft: &Draft, cards: &[(&str, DepthCard)]) -> Vec<String> {
        let layers = PaintLayers::in_depth(draft, Micros(0), |segment| {
            cards
                .iter()
                .find(|(id, _)| *id == segment.id.as_str())
                .map(|(_, card)| *card)
        });
        let mut keys: Vec<_> = (0..draft.tracks.len())
            .flat_map(|t| (0..draft.tracks[t].segments.len()).map(move |s| (t, s)))
            .map(|(t, s)| {
                (
                    layers.order(t, s),
                    draft.tracks[t].segments[s].id.to_string(),
                )
            })
            .collect();
        keys.sort();
        keys.into_iter().map(|(_, id)| id).collect()
    }

    #[test]
    fn a_card_just_in_front_of_a_larger_one_is_drawn_over_it_wherever_it_lies() {
        // A large picture tipped back 60 degrees, its middle 1000 ahead;
        // a small card a pixel in front of it near its far edge, so its
        // middle is farther from the camera than the picture's.
        let (sin, cos) = 60_f64.to_radians().sin_cos();
        let normal = [0.0, cos, sin];
        let picture = DepthCard {
            far: 1000.0,
            middle: [0.0, 0.0, -1000.0],
            normal,
        };
        let on = |along: f64, off: f64| {
            let middle = [
                0.0,
                along * sin + off * normal[1],
                -1000.0 - along * cos + off * normal[2],
            ];
            DepthCard {
                far: -middle[2],
                middle,
                normal,
            }
        };
        let overlay = on(300.0, 1.0);
        assert!(overlay.far > picture.far);
        let draft = rows(
            false,
            &[
                ("overlay", TrackType::Sticker, 0),
                ("picture", TrackType::Video, 0),
            ],
        );
        let cards = [("overlay", overlay), ("picture", picture)];
        assert_eq!(carded(&draft, &cards), ["picture", "overlay"]);
        // On the picture's own plane, the rows decide: on its row above,
        // it is drawn over; below, under.
        let flush = [("overlay", on(300.0, 0.0)), ("picture", picture)];
        assert_eq!(carded(&draft, &flush), ["picture", "overlay"]);
        let under = rows(
            false,
            &[
                ("picture", TrackType::Video, 0),
                ("overlay", TrackType::Sticker, 0),
            ],
        );
        assert_eq!(carded(&under, &flush), ["overlay", "picture"]);
        // Just behind it, it is drawn under, though its middle is nearer.
        let behind = on(-300.0, -1.0);
        assert!(behind.far < picture.far);
        assert_eq!(
            carded(&draft, &[("overlay", behind), ("picture", picture)]),
            ["overlay", "picture"]
        );
        // Two cards opening toward the camera like a book, each in front of
        // the other's plane, go by their middles, farthest first.
        let left = DepthCard {
            far: 1000.0,
            middle: [-100.0, 0.0, -1000.0],
            normal: [1.0, 0.0, 1.0],
        };
        let right = DepthCard {
            far: 1010.0,
            middle: [100.0, 0.0, -1010.0],
            normal: [-1.0, 0.0, 1.0],
        };
        assert_eq!(
            carded(&draft, &[("overlay", right), ("picture", left)]),
            ["overlay", "picture"]
        );
        assert_eq!(
            carded(&draft, &[("overlay", left), ("picture", right)]),
            ["picture", "overlay"]
        );
    }

    #[test]
    fn a_body_stands_on_the_side_of_a_card_its_middle_is_on() {
        // A floor tipped back, its middle 1000 ahead, and a body standing
        // on its far half: farther than the floor's middle, but over it.
        let (sin, cos) = 10_f64.to_radians().sin_cos();
        let floor = DepthCard {
            far: 1000.0,
            middle: [0.0, 0.0, -1000.0],
            normal: [0.0, cos, sin],
        };
        let over = DepthCard::body([0.0, 200.0, -1100.0]);
        let under = DepthCard::body([0.0, -400.0, -1000.0]);
        for order in [["body", "floor"], ["floor", "body"]] {
            let draft = rows(
                false,
                &[
                    (order[0], TrackType::Video, 0),
                    (order[1], TrackType::Video, 0),
                ],
            );
            assert_eq!(
                carded(&draft, &[("body", over), ("floor", floor)]),
                ["floor", "body"]
            );
            assert_eq!(
                carded(&draft, &[("body", under), ("floor", floor)]),
                ["body", "floor"]
            );
            // Two bodies go by how far their middles are, and as far as
            // each other by their rows.
            let near = DepthCard::body([300.0, 0.0, -900.0]);
            assert_eq!(
                carded(&draft, &[("body", near), ("floor", over)]),
                ["floor", "body"]
            );
            assert_eq!(
                carded(&draft, &[("body", near), ("floor", near)]),
                [order[1], order[0]]
            );
        }
    }

    #[test]
    fn only_clips_drawn_now_split_a_run() {
        // The top row's clip is the farther, so in 3D it goes under.
        let mut draft = rows(
            false,
            &[
                ("top", TrackType::Video, 0),
                ("gone", TrackType::Video, 0),
                ("cam", TrackType::Camera, 0),
                ("bottom", TrackType::Video, 0),
            ],
        );
        let depths = [("top", 9.0), ("bottom", 1.0)];
        let below = |order: &[String], a: &str, b: &str| {
            let at = |id: &str| order.iter().position(|o| o == id);
            at(a) < at(b)
        };
        // A clip that is over, and a camera, do not split the run.
        draft.tracks[1].segments[0].target = TimeRange::new(5_000_000, 1_000_000);
        assert!(below(&deep(&draft, &depths), "top", "bottom"));
        // Nor does a hidden row.
        draft.tracks[1].segments[0].target = TimeRange::new(0, 1_000_000);
        draft.tracks[1].attribute.0 |= TrackAttribute::HIDE;
        assert!(below(&deep(&draft, &depths), "top", "bottom"));
        // Shown and drawn, the flat clip splits it: the rows decide.
        draft.tracks[1].attribute.0 = 0;
        assert_eq!(deep(&draft, &depths), drawn(&draft));
        assert!(below(&deep(&draft, &depths), "bottom", "top"));
    }

    #[test]
    fn free_layer_places_are_traded_in_depth_too() {
        let draft = rows(
            true,
            &[("high", TrackType::Video, 0), ("main", TrackType::Video, 2)],
        );
        // Free layer puts main on top; in 3D the far one goes under.
        assert_eq!(drawn(&draft), ["high", "main"]);
        assert_eq!(
            deep(&draft, &[("high", 9.0), ("main", 1.0)]),
            ["high", "main"]
        );
        assert_eq!(
            deep(&draft, &[("high", 1.0), ("main", 9.0)]),
            ["main", "high"]
        );
    }
}
