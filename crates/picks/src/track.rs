//! What a track starts from: the video an item is drawn over, the box
//! drawn, tapped or found around the target on the canvas, and that box in
//! the video's own picture for [`cutlass_eval::track_clip`]; and what an
//! item already follows, read back from its `video_tracking` record.

use cutlass_model::{
    Draft, FollowWith, MaterialRef, Micros, RawMaterial, SegmentId, TrackMode, TrackPath,
    TrackSample, TrackType, VIDEO_TRACKING,
};

use crate::select::CanvasBox;
use crate::{Refused, placed};

/// The canvas's size, at least one pixel each way.
#[must_use]
pub fn canvas_size(draft: &Draft) -> (f64, f64) {
    (
        f64::from(draft.canvas_config.width.max(1)),
        f64::from(draft.canvas_config.height.max(1)),
    )
}

/// The video clip drawn nearest below clip `id` at `time`, in the order
/// clips are drawn ([`cutlass_model::PaintLayers`]): what a text, sticker
/// or shape follows.
///
/// # Errors
///
/// [`Refused`] when `id` cannot follow or no video is under it.
pub fn video_below(draft: &Draft, id: &SegmentId, time: Micros) -> Result<SegmentId, Refused> {
    let painted = cutlass_model::PaintLayers::of(draft);
    let key = |t: usize, s: usize| painted.order(t, s);
    let mut own = None;
    for (t, track) in draft.tracks.iter().enumerate() {
        if let Some(s) = track.segments.iter().position(|segment| &segment.id == id) {
            own = Some((t, s));
        }
    }
    let (t, s) = own.ok_or_else(|| Refused::new("the clip is not on the timeline"))?;
    if !matches!(
        draft.tracks[t].kind,
        TrackType::Text | TrackType::Sticker | TrackType::Video
    ) {
        return Err(Refused::new("only a text, sticker or shape can follow"));
    }
    let on = |segment: &cutlass_model::Segment| {
        (segment.target.start.0..segment.target.end().0).contains(&time.0)
    };
    if !on(&draft.tracks[t].segments[s]) {
        return Err(Refused::new("move the playhead onto the clip"));
    }
    let mine = key(t, s);
    draft
        .tracks
        .iter()
        .enumerate()
        .filter(|(_, track)| track.kind == TrackType::Video)
        .flat_map(|(ti, track)| {
            track
                .segments
                .iter()
                .enumerate()
                .map(move |(si, seg)| (ti, si, seg))
        })
        .filter(|(ti, si, segment)| {
            &segment.id != id
                && on(segment)
                && key(*ti, *si) < mine
                && matches!(
                    draft.materials.get(segment.material_id.as_str()),
                    Some(MaterialRef::Video(video)) if video.kind != "photo"
                )
        })
        .max_by_key(|(ti, si, _)| key(*ti, *si))
        .map(|(_, _, segment)| segment.id.clone())
        .ok_or_else(|| Refused::new("put it over a video clip at the playhead"))
}

/// The box a new motion track starts with, where the item sits (its
/// middle and size in canvas pixels, which may be unknown): a square a
/// side as long as the item's shorter side, kept between an eighth and a
/// third of the canvas's short side and inside the canvas, so it can be
/// dragged onto the subject.
#[must_use]
pub fn first_box(center: (f64, f64), size: (f64, f64), canvas: (f64, f64)) -> CanvasBox {
    let short = canvas.0.min(canvas.1);
    let own = size.0.abs().min(size.1.abs());
    let side = if own.is_finite() {
        own.clamp(short / 8.0, short / 3.0)
    } else {
        short / 5.0
    };
    let centre = |at: f64, side: f64| if at.is_finite() { at } else { side / 2.0 };
    let stage_x = centre(center.0, canvas.0);
    let stage_y = centre(center.1, canvas.1);
    let half = side / 2.0;
    let middle = (
        stage_x.clamp(half, (canvas.0 - half).max(half)),
        stage_y.clamp(half, (canvas.1 - half).max(half)),
    );
    (
        (middle.0 - half, middle.1 - half),
        (middle.0 + half, middle.1 + half),
    )
}

/// The corners of the canvas box `(low, high)` in clip `target`'s own
/// picture (-1 to 1, y up) at timeline `time`, as a track asks for them:
/// top left, top right, bottom right, bottom left.
///
/// # Errors
///
/// [`Refused`] when the clip is gone or the box's middle is off it.
pub fn box_corners(
    draft: &Draft,
    target: &SegmentId,
    time: Micros,
    (low, high): CanvasBox,
) -> Result<[(f64, f64); 4], Refused> {
    let (segment, _) =
        placed(draft, target).ok_or_else(|| Refused::new("the clip is not on the timeline"))?;
    let canvas = crate::pick::canvas_pixels(draft);
    let mut corners = [(0.0, 0.0); 4];
    for (corner, (x, y)) in corners.iter_mut().zip([
        (low.0, low.1),
        (high.0, low.1),
        (high.0, high.1),
        (low.0, high.1),
    ]) {
        *corner = cutlass_eval::clip_point(draft, segment, time, canvas, x, y)
            .ok_or_else(|| Refused::new("the clip is not drawn there"))?;
    }
    let (u, v) = corners
        .iter()
        .fold((0.0, 0.0), |s, p| (s.0 + p.0 / 4.0, s.1 + p.1 / 4.0));
    if !((-1.0..=1.0).contains(&u) && (-1.0..=1.0).contains(&v)) {
        return Err(Refused::new("draw the box on the clip"));
    }
    Ok(corners)
}

/// The `video_tracking` record clip `id` lists: the track it follows.
#[must_use]
pub fn followed_record<'a>(draft: &'a Draft, id: &SegmentId) -> Option<&'a RawMaterial> {
    let (segment, _) = placed(draft, id)?;
    draft
        .materials
        .video_trackings
        .iter()
        .find(|raw| raw.kind == VIDEO_TRACKING && segment.extra_material_refs.contains(&raw.id))
}

/// The video clip `id` follows, and whether its mask follows rather than
/// the clip.
#[must_use]
pub fn followed(draft: &Draft, id: &SegmentId) -> Option<(SegmentId, bool)> {
    let record = followed_record(draft, id)?;
    let target = SegmentId::new(record.fields.get("segment_id")?.as_str()?);
    let by_mask = record
        .fields
        .get("masks")
        .and_then(|v| v.as_array())
        .is_some_and(|ids| ids.iter().any(|v| v.as_str() == Some(id.as_str())));
    Some((target, by_mask))
}

/// What a `video_tracking` record's followers take from the target: both
/// when it does not say.
#[must_use]
pub fn record_with(record: &RawMaterial) -> FollowWith {
    let on = |key: &str| {
        record
            .fields
            .get(key)
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true)
    };
    FollowWith {
        scale: on("enable_scale"),
        distance: on("enable_relative_distance"),
    }
}

/// A `video_tracking` record's path, in canvas units.
#[must_use]
pub fn record_path(record: &RawMaterial) -> Option<TrackPath> {
    let mode = match record.fields.get("tracker_type").and_then(|v| v.as_i64()) {
        Some(1) => TrackMode::Plane,
        _ => TrackMode::Object,
    };
    let samples = record
        .fields
        .get("path")?
        .as_array()?
        .iter()
        .filter_map(|row| {
            let row = row.as_array()?;
            let time = Micros(row.first()?.as_i64()?);
            let mut corners = [(0.0, 0.0); 4];
            for (i, corner) in corners.iter_mut().enumerate() {
                *corner = (row.get(1 + 2 * i)?.as_f64()?, row.get(2 + 2 * i)?.as_f64()?);
            }
            Some(TrackSample { time, corners })
        })
        .collect::<Vec<_>>();
    (!samples.is_empty()).then_some(TrackPath { mode, samples })
}

#[cfg(test)]
mod tests {
    use cutlass_model::{MaterialVideo, Segment, TimeRange, Track};

    use super::*;

    fn over_a_video() -> Draft {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        draft.materials.videos.push(MaterialVideo {
            id: "m".into(),
            width: 1920,
            height: 1080,
            kind: "video".to_owned(),
            ..MaterialVideo::default()
        });
        draft.tracks[0]
            .segments
            .push(Segment::new("v", "m", TimeRange::new(0, 2_000_000)));
        let mut text = Track::main("t");
        text.kind = TrackType::Text;
        text.flag = cutlass_model::TrackFlag::default();
        text.segments.push(Segment::new(
            "words",
            "text",
            TimeRange::new(500_000, 1_000_000),
        ));
        // The first row is drawn on top.
        draft.tracks.insert(0, text);
        draft
    }

    #[test]
    fn a_text_follows_the_video_under_it_only_while_both_are_on() {
        let draft = over_a_video();
        let words = SegmentId::new("words");
        assert_eq!(
            video_below(&draft, &words, Micros(600_000)).unwrap(),
            SegmentId::new("v")
        );
        assert!(video_below(&draft, &words, Micros(100_000)).is_err());
        assert!(video_below(&draft, &SegmentId::new("gone"), Micros(600_000)).is_err());
    }

    #[test]
    fn the_first_box_sits_on_the_item_inside_the_canvas() {
        let canvas = (1920.0, 1080.0);
        let ((x0, y0), (x1, y1)) = first_box((960.0, 540.0), (400.0, 300.0), canvas);
        assert_eq!((x1 - x0, y1 - y0), (300.0, 300.0));
        assert_eq!(((x0 + x1) / 2.0, (y0 + y1) / 2.0), (960.0, 540.0));
        // Unknown: a fifth of the short side, in the middle.
        let ((x0, y0), (x1, _)) = first_box((f64::NAN, f64::NAN), (f64::NAN, f64::NAN), canvas);
        assert_eq!(x1 - x0, 216.0);
        assert_eq!((x0 + x1) / 2.0, 960.0);
        assert!(y0 >= 0.0);
        // At the corner: pulled inside.
        let ((x0, y0), _) = first_box((0.0, 0.0), (10.0, 10.0), canvas);
        assert_eq!((x0, y0), (0.0, 0.0));
    }

    #[test]
    fn a_box_on_the_video_becomes_its_corners_and_one_off_it_is_refused() {
        let draft = over_a_video();
        let v = SegmentId::new("v");
        let corners = box_corners(&draft, &v, Micros(0), ((0.0, 0.0), (960.0, 540.0))).unwrap();
        assert_eq!(corners[0], (-1.0, 1.0));
        assert_eq!(corners[2], (0.0, 0.0));
        assert!(box_corners(&draft, &v, Micros(0), ((3000.0, 3000.0), (4000.0, 4000.0))).is_err());
        assert!(box_corners(&draft, &SegmentId::new("gone"), Micros(0), corners_box()).is_err());
    }

    fn corners_box() -> CanvasBox {
        ((0.0, 0.0), (1.0, 1.0))
    }

    #[test]
    fn a_record_reads_back_its_path_and_choices() {
        let record = RawMaterial {
            id: "r".into(),
            kind: VIDEO_TRACKING.to_owned(),
            fields: serde_json::json!({
                "segment_id": "v",
                "tracker_type": 0,
                "enable_scale": false,
                "path": [[0, -1.0, 1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0]],
                "masks": [],
            })
            .as_object()
            .cloned()
            .unwrap(),
        };
        let path = record_path(&record).unwrap();
        assert_eq!(path.mode, TrackMode::Object);
        assert_eq!(path.samples[0].corners[1], (0.0, 1.0));
        let with = record_with(&record);
        assert!(!with.scale && with.distance);
        let mut empty = record.clone();
        empty.fields.insert("path".into(), serde_json::json!([]));
        assert!(record_path(&empty).is_none());
    }
}
