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
    /// `depth` gives a clip in 3D its distance ahead of the camera, and
    /// nothing for a flat clip. Walking the drawing order bottom first,
    /// over the clips drawn at `time` (a camera, a sound, a hidden row or
    /// clip and a clip not at `time` are not drawn), each run of clips in
    /// 3D with no flat clip between them trades places so the farthest
    /// is drawn first; equal depths keep their order. A flat clip stays
    /// where its row puts it, above or below the run. With nothing to
    /// trade, these are [`PaintLayers::of`].
    #[must_use]
    pub fn in_depth(draft: &Draft, time: Micros, depth: impl Fn(&Segment) -> Option<f64>) -> Self {
        let base = Self::of(draft);
        let mut slots: Vec<(usize, usize)> = draft
            .tracks
            .iter()
            .enumerate()
            .flat_map(|(track, row)| (0..row.segments.len()).map(move |at| (track, at)))
            .collect();
        slots.sort_by_key(|&(track, segment)| base.order(track, segment));
        // Each run: its clips' slots in the order, and their depths.
        let mut runs: Vec<Vec<(usize, f64)>> = Vec::new();
        let mut run: Vec<(usize, f64)> = Vec::new();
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
                Some(far) if far.is_finite() => run.push((at, far)),
                _ => runs.push(std::mem::take(&mut run)),
            }
        }
        runs.push(run);
        let mut places: Vec<(usize, usize)> = (0..slots.len()).map(|at| (at, at)).collect();
        let mut traded = false;
        for run in runs.into_iter().filter(|run| run.len() > 1) {
            let mut sorted = run.clone();
            // Farthest first; a stable sort keeps equal depths in order.
            sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (&(place, _), &(slot, _)) in run.iter().zip(&sorted) {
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

fn covers(segment: &Segment, time: Micros) -> bool {
    let start = segment.target.start.0;
    time.0 >= start && time.0 - start < segment.target.duration.0
}

#[cfg(test)]
mod tests {
    use super::{PaintLayers, paint_order};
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
                .map(|(_, far)| *far)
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
