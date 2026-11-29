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

use crate::{Draft, TrackType};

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

#[cfg(test)]
mod tests {
    use super::{PaintLayers, paint_order};
    use crate::{Draft, Segment, TimeRange, Track, TrackType};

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
}
