//! Remove BG's Custom removal and AI remove are told what to keep or take
//! out on some frames of a clip, by taps (Select object) or by painting
//! (Paint by hand). A pick is one frame's taps and strokes, in unit
//! coordinates of that frame (0 to 1, x right, y down), and is followed
//! through the clip by a model. This is how a tap or a stroke on the
//! canvas becomes a pick, and how picks are kept on a clip.

use cutlass_effects::{
    Brush, Matting, MattingMode, Pick, Removal, segment_matting, segment_removal,
};
use cutlass_model::{Draft, Micros, Segment, SegmentId};

use crate::{Refused, placed};

/// The smallest and largest brush, as a share of the frame's short side.
pub const BRUSH_SMALLEST: f64 = 0.005;
pub const BRUSH_LARGEST: f64 = 0.1;

/// A brush's radius as a share of the frame's short side, for a size from
/// 0 (smallest) to 1 (largest).
#[must_use]
pub fn brush_radius(size: f64) -> f64 {
    BRUSH_SMALLEST + (BRUSH_LARGEST - BRUSH_SMALLEST) * size.clamp(0.0, 1.0)
}

/// Map a point of a clip's picture, -1 to 1 with y up, to unit coordinates
/// of its frame, 0 to 1 with y down.
#[must_use]
pub fn unit_of_clip((u, v): (f64, f64)) -> (f64, f64) {
    (
        ((u + 1.0) * 0.5).clamp(0.0, 1.0),
        ((1.0 - v) * 0.5).clamp(0.0, 1.0),
    )
}

/// The canvas's size in pixels, at least one each way.
#[must_use]
pub fn canvas_pixels(draft: &Draft) -> (u32, u32) {
    (
        u32::try_from(draft.canvas_config.width.max(1)).unwrap_or(1),
        u32::try_from(draft.canvas_config.height.max(1)).unwrap_or(1),
    )
}

/// Where canvas pixel `x`, `y` falls in `segment`'s own picture at
/// timeline `time` (-1 to 1, y up), when it falls on the picture.
#[must_use]
pub fn clip_point_on(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    x: f64,
    y: f64,
) -> Option<(f64, f64)> {
    cutlass_eval::clip_point(draft, segment, time, canvas_pixels(draft), x, y)
        .filter(|(u, v)| (-1.0..=1.0).contains(u) && (-1.0..=1.0).contains(v))
}

/// The source time of `segment`'s frame at timeline `time`.
///
/// # Errors
///
/// [`Refused`] when the time is not on the clip.
pub fn source_at(draft: &Draft, segment: &Segment, time: Micros) -> Result<Micros, Refused> {
    cutlass_engine::placement_of(draft, segment)
        .ok()
        .and_then(|map| cutlass_engine::map_timeline(&map, time).ok())
        .ok_or_else(|| Refused::new("move the playhead onto the clip"))
}

/// A stroke painted on the canvas, as a brush on clip `segment`'s frame at
/// timeline `time`: points off the picture are left out, and a brush with
/// no point on it is `None`. `size` is 0 to 1.
#[must_use]
pub fn brush_of_canvas(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    points: &[(f64, f64)],
    size: f64,
    keep: bool,
    smart: bool,
) -> Option<Brush> {
    let canvas = canvas_pixels(draft);
    let mut unit: Vec<[f64; 2]> = Vec::new();
    for &(x, y) in points {
        if unit.len() >= cutlass_effects::matting::MAX_BRUSH_POINTS {
            break;
        }
        let Some(point) = cutlass_eval::clip_point(draft, segment, time, canvas, x, y)
            .filter(|(u, v)| u.is_finite() && v.is_finite())
            .map(unit_of_clip)
        else {
            continue;
        };
        let point = [point.0, point.1];
        if unit.last() != Some(&point) {
            unit.push(point);
        }
    }
    (!unit.is_empty()).then(|| Brush {
        points: unit,
        radius: brush_radius(size),
        keep,
        smart,
    })
}

/// Put `pick` among `picks` in source time order. A pick on a frame that
/// already has one adds its clicks and strokes to it.
pub fn merge_pick(picks: &mut Vec<Pick>, pick: Pick) {
    match picks.binary_search_by_key(&pick.frame, |kept| kept.frame) {
        Ok(at) => {
            let kept = &mut picks[at];
            kept.clicks.extend(pick.clicks);
            kept.clicks
                .truncate(cutlass_effects::matting::MAX_PICK_CLICKS);
            kept.brushes.extend(pick.brushes);
            kept.brushes.truncate(cutlass_effects::matting::MAX_BRUSHES);
        }
        Err(at) => picks.insert(at, pick),
    }
}

/// Clip `segment_id`'s Remove BG with `pick` added to its Custom removal:
/// a clip on Auto, or with none, starts Custom removal and keeps its edge
/// and outline.
///
/// # Errors
///
/// [`Refused`] when the clip is gone or holds too many picks.
pub fn matting_with_pick(
    draft: &Draft,
    segment_id: &SegmentId,
    pick: Pick,
) -> Result<Matting, Refused> {
    let (segment, _) =
        placed(draft, segment_id).ok_or_else(|| Refused::new("the clip is not on the timeline"))?;
    let mut matting = match segment_matting(draft, segment) {
        Some(matting) if matting.mode == MattingMode::Custom => matting,
        Some(matting) => Matting {
            mode: MattingMode::Custom,
            picks: Vec::new(),
            ..matting
        },
        None => Matting {
            mode: MattingMode::Custom,
            ..Matting::default()
        },
    };
    merge_pick(&mut matting.picks, pick);
    if !matting.is_valid() {
        return Err(Refused::new("too many picks on this clip"));
    }
    Ok(matting)
}

/// Clip `segment_id`'s AI remove with `pick` added.
///
/// # Errors
///
/// [`Refused`] when the clip is gone or holds too many picks.
pub fn removal_with_pick(
    draft: &Draft,
    segment_id: &SegmentId,
    pick: Pick,
) -> Result<Removal, Refused> {
    let (segment, _) =
        placed(draft, segment_id).ok_or_else(|| Refused::new("the clip is not on the timeline"))?;
    let mut removal = segment_removal(draft, segment).unwrap_or_default();
    merge_pick(&mut removal.picks, pick);
    if !removal.is_valid() {
        return Err(Refused::new("too many picks on this clip"));
    }
    Ok(removal)
}

/// One pick as a page lists it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PickRow {
    /// The source time of the picked frame.
    pub frame: Micros,
    /// Where the timeline shows that frame, when it does.
    pub at: Option<Micros>,
    pub clicks: usize,
    pub strokes: usize,
}

/// `picks` of `segment` in the order they are in the clip: the frame each
/// is on, where the timeline shows it (`None` when a trim or speed change
/// left it out), and how much is on it.
#[must_use]
pub fn pick_rows(draft: &Draft, segment: &Segment, picks: &[Pick]) -> Vec<PickRow> {
    let map = cutlass_engine::placement_of(draft, segment).ok();
    picks
        .iter()
        .map(|pick| PickRow {
            frame: pick.frame,
            at: map
                .as_ref()
                .and_then(|map| cutlass_engine::timeline_for_source(map, pick.frame)),
            clicks: pick.clicks.len(),
            strokes: pick.brushes.len(),
        })
        .collect()
}

/// Clip `segment_id`'s Custom removal picks, listed.
#[must_use]
pub fn custom_pick_rows(draft: &Draft, segment_id: &SegmentId) -> Vec<PickRow> {
    let Some((segment, _)) = placed(draft, segment_id) else {
        return Vec::new();
    };
    segment_matting(draft, segment)
        .filter(|matting| matting.mode == MattingMode::Custom)
        .map_or_else(Vec::new, |matting| {
            pick_rows(draft, segment, &matting.picks)
        })
}

/// Clip `segment_id`'s AI remove picks, listed.
#[must_use]
pub fn removal_pick_rows(draft: &Draft, segment_id: &SegmentId) -> Vec<PickRow> {
    let Some((segment, _)) = placed(draft, segment_id) else {
        return Vec::new();
    };
    segment_removal(draft, segment).map_or_else(Vec::new, |removal| {
        pick_rows(draft, segment, &removal.picks)
    })
}

#[cfg(test)]
mod tests {
    use cutlass_effects::PickClick;
    use cutlass_model::{MaterialVideo, TimeRange};

    use super::*;

    fn click(x: f64) -> PickClick {
        PickClick {
            x,
            y: 0.5,
            keep: true,
        }
    }

    fn pick(frame: i64, clicks: usize) -> Pick {
        Pick {
            frame: Micros(frame),
            clicks: (0..clicks).map(|_| click(0.5)).collect(),
            brushes: Vec::new(),
        }
    }

    fn movie() -> Draft {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        draft.materials.videos.push(MaterialVideo {
            id: "m".into(),
            width: 1920,
            height: 1080,
            path: "movie.mp4".to_owned(),
            duration: Micros(10_000_000),
            ..MaterialVideo::default()
        });
        draft.tracks[0]
            .segments
            .push(Segment::new("v", "m", TimeRange::new(0, 4_000_000)));
        draft
    }

    #[test]
    fn picks_stay_in_time_order_and_a_second_pick_on_a_frame_joins_the_first() {
        let mut picks = Vec::new();
        merge_pick(&mut picks, pick(500, 1));
        merge_pick(&mut picks, pick(100, 1));
        merge_pick(&mut picks, pick(500, 2));
        assert_eq!(
            picks
                .iter()
                .map(|p| (p.frame.0, p.clicks.len()))
                .collect::<Vec<_>>(),
            vec![(100, 1), (500, 3)]
        );
        // A frame never holds more than the most clicks one pick keeps.
        merge_pick(&mut picks, pick(500, 40));
        assert_eq!(
            picks[1].clicks.len(),
            cutlass_effects::matting::MAX_PICK_CLICKS
        );
    }

    #[test]
    fn a_pick_turns_auto_removal_into_custom_keeping_its_edge() {
        let draft = movie();
        let id = SegmentId::new("v");
        let matting = matting_with_pick(&draft, &id, pick(0, 1)).unwrap();
        assert_eq!(matting.mode, MattingMode::Custom);
        assert_eq!(matting.picks.len(), 1);
        assert!(matting_with_pick(&draft, &SegmentId::new("gone"), pick(0, 1)).is_err());
        let removal = removal_with_pick(&draft, &id, pick(0, 1)).unwrap();
        assert_eq!(removal.picks.len(), 1);
        assert_eq!(removal.grow, cutlass_effects::removal::DEFAULT_GROW);
    }

    #[test]
    fn too_many_picks_are_refused() {
        let draft = movie();
        let mut matting = Matting {
            mode: MattingMode::Custom,
            ..Matting::default()
        };
        for frame in 0..cutlass_effects::matting::MAX_PICKS as i64 {
            merge_pick(&mut matting.picks, pick(frame, 1));
        }
        assert!(matting.is_valid());
        merge_pick(&mut matting.picks, pick(1_000, 1));
        assert!(!matting.is_valid());
        // The draft has no picks, so one is fine there.
        assert!(matting_with_pick(&draft, &SegmentId::new("v"), pick(1_000, 1)).is_ok());
    }

    #[test]
    fn a_canvas_stroke_lands_on_the_frame_in_unit_coordinates() {
        let draft = movie();
        let segment = &draft.tracks[0].segments[0];
        let brush = brush_of_canvas(
            &draft,
            segment,
            Micros(0),
            &[(0.0, 0.0), (0.0, 0.0), (960.0, 540.0), (1920.0, 1080.0)],
            0.0,
            true,
            false,
        )
        .unwrap();
        assert_eq!(brush.points.len(), 3, "{:?}", brush.points);
        for (got, want) in brush
            .points
            .iter()
            .zip([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]])
        {
            assert!((got[0] - want[0]).abs() < 1e-9 && (got[1] - want[1]).abs() < 1e-9);
        }
        assert!((brush.radius - BRUSH_SMALLEST).abs() < 1e-12);
        assert!((brush_radius(2.0) - BRUSH_LARGEST).abs() < 1e-12);
        assert!(brush_of_canvas(&draft, segment, Micros(0), &[], 0.5, true, false).is_none());
    }

    #[test]
    fn picks_are_listed_where_the_timeline_shows_them() {
        let mut draft = movie();
        draft.tracks[0].segments[0].source_range = Some(TimeRange::new(1_000_000, 4_000_000));
        let segment = draft.tracks[0].segments[0].clone();
        let rows = pick_rows(&draft, &segment, &[pick(2_000_000, 2), pick(9_000_000, 1)]);
        assert_eq!(rows[0].at, Some(Micros(1_000_000)));
        assert_eq!(rows[0].clicks, 2);
        assert_eq!(rows[1].at, None);
        assert_eq!(
            source_at(&draft, &segment, Micros(500_000)).unwrap(),
            Micros(1_500_000)
        );
        assert!(source_at(&draft, &segment, Micros(9_000_000)).is_err());
    }
}
