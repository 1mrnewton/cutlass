//! The camera shelf: the Cutlass camera moves as cards, the request that
//! puts one on a camera row, the sketch a card draws of its move, and the
//! little scene it plays the move over while the pointer rests on it.
//!
//! A camera move dropped on a flat scene spreads its rows in depth first
//! (see the session's `add_camera`), so dropping one already looks good.

use cutlass_model::{
    CAMERA_PRESETS, CAMERA_REACH, CameraAt, CameraMotion, CameraPreset, Draft, MaterialCamera,
    MaterialId, Micros, SCALE_KEYS, Segment, SegmentId, Space, TrackAttribute, TrackId, TrackType,
    camera_preset, has_keys,
};

use crate::stage::{TextSizes, cover_growth};
use crate::stage_space::Seen;
use cutlass_session::Request;

/// A camera card's id starts with this, then the preset's id.
pub const CAMERA_CARD_PREFIX: &str = "camera:";

/// The lens a camera from the shelf starts with, in mm on a 36 mm frame:
/// the one the canvas is seen through 1:1.
const SHELF_LENS: f64 = 50.0;

/// The camera moves as `(card id, preset)`, in shelf order.
#[must_use]
pub fn camera_cards() -> Vec<(String, &'static CameraPreset)> {
    CAMERA_PRESETS
        .iter()
        .map(|preset| (format!("{CAMERA_CARD_PREFIX}{}", preset.id), preset))
        .collect()
}

/// The camera move a card id names.
#[must_use]
pub fn camera_of_card(card_id: &str) -> Option<&'static CameraPreset> {
    camera_preset(card_id.strip_prefix(CAMERA_CARD_PREFIX)?)
}

/// The request that puts card `card_id`'s camera on `track_id` at `start`
/// for the move's own length, or `None` for a card that is not a camera.
#[must_use]
pub fn camera_request(
    card_id: &str,
    track_id: TrackId,
    segment_id: SegmentId,
    material_id: MaterialId,
    start: Micros,
) -> Option<Request> {
    let preset = camera_of_card(card_id)?;
    Some(Request::AddCamera {
        track_id,
        segment_id,
        material_id,
        start: Micros(start.0.max(0)),
        duration: preset.duration,
        lens: SHELF_LENS,
        preset: Some(preset.id.to_owned()),
    })
}

/// Where a camera move takes the camera, drawn from one side: the canvas
/// plane is a line through `(0, 0)` and the camera starts at
/// `(0, CAMERA_REACH)`.
#[derive(Clone, Debug, PartialEq)]
pub struct CameraSketch {
    /// Seen from the side, so `across` is up; else from above, so it is
    /// right.
    pub from_side: bool,
    /// The camera's place along the move, `[across, away from the plane]`
    /// in half canvas widths, start first.
    pub path: Vec<[f64; 2]>,
    /// How far the lens has zoomed at each point, 1 at the start.
    pub zoom: Vec<f64>,
}

/// The sketch of `preset` in `points` steps (at least two) on a canvas
/// `aspect` times as wide as it is high.
#[must_use]
pub fn camera_sketch(preset: &CameraPreset, points: usize, aspect: f64) -> CameraSketch {
    let from_side = matches!(preset.motion, CameraMotion::Crane { .. });
    let points = points.max(2);
    let mut path = Vec::with_capacity(points);
    let mut zoom = Vec::with_capacity(points);
    for step in 0..points {
        let share = step as f64 / (points - 1) as f64;
        let at = preset.at(share, aspect);
        let mut z = at.z;
        if preset.hold_size {
            // As the camera works it out: back as far as the lens zooms.
            z = at.zoom * (CAMERA_REACH + z) - CAMERA_REACH;
        }
        // Up is in half canvas heights; the sketch is in half widths.
        let across = if from_side { at.y / aspect } else { at.x };
        path.push([across, CAMERA_REACH + z]);
        zoom.push(at.zoom);
    }
    CameraSketch {
        from_side,
        path,
        zoom,
    }
}

/// How many times across a camera clip a cover looks.
const COVER_SAMPLES: i64 = 24;

/// The requests that grow each picture filling the frame under camera clip
/// `camera_id` just enough, about its pivot, that it keeps filling the
/// frame through the camera's whole move. A scene is spread for the move
/// first dropped on it; a wider move picked later, or a second camera over
/// the same scene, would otherwise show a backdrop's edges. A picture is
/// only ever grown. Pictures not in 3D, keyed in size, flipped, or on
/// hidden or locked rows are left as they are.
#[must_use]
pub fn cover_requests(draft: &Draft, camera_id: &SegmentId, sizes: &dyn TextSizes) -> Vec<Request> {
    let Some(camera) = draft
        .tracks
        .iter()
        .filter(|track| track.kind == TrackType::Camera)
        .flat_map(|track| &track.segments)
        .find(|segment| segment.id == *camera_id)
    else {
        return Vec::new();
    };
    let (start, length) = (camera.target.start.0, camera.target.duration.0.max(1));
    let mut requests = Vec::new();
    for track in &draft.tracks {
        let picture = matches!(
            track.kind,
            TrackType::Video | TrackType::Mixed | TrackType::Sticker | TrackType::Text
        );
        if !picture
            || track.attribute.contains(TrackAttribute::HIDE)
            || track.attribute.contains(TrackAttribute::LOCK)
        {
            continue;
        }
        for segment in &track.segments {
            let from = segment.target.start.0;
            let to = from.saturating_add(segment.target.duration.0);
            let times: Vec<Micros> = (0..=COVER_SAMPLES)
                .map(|step| start + (length - 1) * step / COVER_SAMPLES)
                .filter(|&time| from <= time && time < to)
                .map(Micros)
                .collect();
            let now = if segment.uniform_scale.on {
                segment.uniform_scale.value
            } else {
                segment.clip.scale.x
            };
            if !segment.visible
                || times.is_empty()
                || has_keys(segment, &SCALE_KEYS)
                || now <= 0.0
                || segment.clip.scale.y <= 0.0
            {
                continue;
            }
            let Some(grow) = cover_growth(draft, &segment.id, &times, sizes) else {
                continue;
            };
            // Past what rounding would ask for.
            if grow > 1.0 + 1e-6 {
                requests.push(Request::SetScale {
                    segment_id: segment.id.clone(),
                    scale: now * grow,
                });
            }
        }
    }
    requests
}

/// A draft's camera clips and their cameras, taken before an edit so what
/// it changed about them can be told after.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CameraShots(Vec<(Segment, Option<MaterialCamera>)>);

/// The camera clips of `draft` as they are now.
#[must_use]
pub fn camera_shots(draft: &Draft) -> CameraShots {
    CameraShots(
        draft
            .tracks
            .iter()
            .filter(|track| track.kind == TrackType::Camera)
            .flat_map(|track| &track.segments)
            .map(|segment| {
                let camera = draft
                    .materials
                    .cameras
                    .iter()
                    .find(|camera| camera.id == segment.material_id)
                    .cloned();
                (segment.clone(), camera)
            })
            .collect(),
    )
}

/// [`cover_requests`] for each camera clip an edit added or changed, its
/// keys, lens, move or span, `before` being [`camera_shots`] from before
/// the edit and `after` the draft it left: what a host adds to an edit so
/// a camera changed in any way keeps its scene filling the frame.
#[must_use]
pub fn camera_covers(before: &CameraShots, after: &Draft, sizes: &dyn TextSizes) -> Vec<Request> {
    let now = camera_shots(after);
    let cameras: Vec<&SegmentId> = now
        .0
        .iter()
        .filter(|shot| !before.0.contains(shot))
        .map(|(segment, _)| &segment.id)
        .collect();
    let mut covers: Vec<Request> = Vec::new();
    for camera in cameras {
        for cover in cover_requests(after, camera, sizes) {
            // A picture two cameras grow takes the larger size.
            let Request::SetScale { segment_id, scale } = &cover else {
                continue;
            };
            let kept = covers.iter_mut().find_map(|kept| match kept {
                Request::SetScale {
                    segment_id: id,
                    scale: was,
                } if id == segment_id => Some(was),
                _ => None,
            });
            match kept {
                Some(was) => *was = was.max(*scale),
                None => covers.push(cover),
            }
        }
    }
    covers
}

/// The pieces of the little scene a camera card plays its move over, back
/// first: each one's middle and size as shares of a flat canvas, and its
/// depth in half canvas widths, as a spread lays three rows (the top one
/// on the canvas plane, each lower one 0.4 farther). The back row is a
/// backdrop with a small sun on it, so a move shows it sliding too.
const PEEK_ROWS: [([f64; 2], [f64; 2], f64); 4] = [
    ([0.5, 0.5], [1.0, 1.0], PEEK_BACK),
    ([0.42, 0.16], [0.08, 0.12], PEEK_BACK),
    ([0.3, 0.56], [0.42, 0.6], -0.4),
    ([0.7, 0.64], [0.3, 0.44], 0.0),
];

/// The back row's depth.
const PEEK_BACK: f64 = -0.8;

/// The canvas height the peek works in, in its own pixels; only shares of
/// it come out.
const PEEK_HIGH: f64 = 1000.0;

/// How long a camera card's hover loop holds still before the move, plays
/// it, and holds its end.
const PEEK_REST: Micros = Micros(400_000);
const PEEK_MOVE: Micros = Micros(2_400_000);
const PEEK_HOLD: Micros = Micros(600_000);

/// How far through its move a camera card is `elapsed` into its hover
/// loop, 0 to 1: still a moment, the move, its end held, and again.
#[must_use]
pub fn camera_peek_share(elapsed: Micros) -> f64 {
    let whole = PEEK_REST.0 + PEEK_MOVE.0 + PEEK_HOLD.0;
    let into = elapsed.0.max(0) % whole - PEEK_REST.0;
    #[allow(clippy::cast_precision_loss)]
    let share = into as f64 / PEEK_MOVE.0 as f64;
    share.clamp(0.0, 1.0)
}

/// The little scene of `preset` at `share` of its move on a canvas
/// `aspect` times as wide as it is high: each piece's outline as the move's
/// camera sees it, back row first, in shares of the canvas from its top
/// left. Each piece is made as much larger, and set as much farther out, as
/// its depth makes it look smaller, and the back row's `overscan` larger
/// again, as a spread does, so at rest the scene looks flat. A piece
/// wholly behind the camera is left out.
#[must_use]
pub fn camera_peek(preset: &CameraPreset, share: f64, aspect: f64) -> Vec<Vec<[f64; 2]>> {
    let canvas = (PEEK_HIGH * aspect, PEEK_HIGH);
    let camera = preset.moved(CameraAt::DEFAULT, share, aspect);
    PEEK_ROWS
        .iter()
        .filter_map(|&(middle, size, z)| {
            let wider = 1.0 - z / CAMERA_REACH;
            #[allow(clippy::float_cmp)]
            let larger = if z == PEEK_BACK {
                wider * preset.overscan
            } else {
                wider
            };
            let at = (
                canvas.0 * (0.5 + (middle[0] - 0.5) * wider),
                canvas.1 * (0.5 + (middle[1] - 0.5) * wider),
            );
            let (half_w, half_h) = (
                canvas.0 * size[0] * larger / 2.0,
                canvas.1 * size[1] * larger / 2.0,
            );
            let corners = [
                (at.0 - half_w, at.1 - half_h),
                (at.0 + half_w, at.1 - half_h),
                (at.0 + half_w, at.1 + half_h),
                (at.0 - half_w, at.1 + half_h),
            ];
            let space = Space {
                on: true,
                z,
                ..Space::default()
            };
            let seen = Seen::of(corners, at, at, &space, camera, canvas)?;
            Some(
                seen.outline
                    .iter()
                    .map(|&(x, y)| [x / canvas.0, y / canvas.1])
                    .collect(),
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cutlass_model::{Draft, TrackType};
    use cutlass_session::Session;

    const WIDE: f64 = 16.0 / 9.0;

    /// A backdrop filling the frame under a card, both 4 s long, with a
    /// Push In camera over them, spread for it.
    fn pushed_scene() -> Session {
        let mut draft = Draft::empty("D");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        let mut video = cutlass_model::MaterialVideo::new("wide");
        (video.width, video.height) = (1920, 1080);
        draft.materials.videos.push(video);
        let clip = |id: &str| {
            let mut segment = Segment::new(id, "wide", cutlass_model::TimeRange::new(0, 4_000_000));
            segment.source_range = Some(cutlass_model::TimeRange::new(0, 4_000_000));
            segment
        };
        draft.tracks[0].segments.push(clip("back"));
        let mut over = cutlass_model::Track::main("over");
        over.flag = cutlass_model::TrackFlag::SubVideo;
        let mut card = clip("card");
        card.uniform_scale.value = 0.4;
        card.clip.scale.x = 0.4;
        card.clip.scale.y = 0.4;
        over.segments.push(card);
        draft.tracks.insert(0, over);
        let mut session = Session::open(draft);
        let request = camera_request(
            "camera:cutlass-camera-push-in",
            TrackId::new("cam"),
            SegmentId::new("camera"),
            MaterialId::new("camera-1"),
            Micros(0),
        )
        .unwrap();
        session.apply(0, &[request]).unwrap();
        session
    }

    fn scale_of(draft: &Draft, id: &str) -> f64 {
        let segment = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id.as_str() == id)
            .unwrap();
        segment.uniform_scale.value
    }

    #[test]
    fn a_wider_move_picked_later_grows_the_backdrop_just_enough() {
        let mut session = pushed_scene();
        let camera = SegmentId::new("camera");
        let sizes = crate::stage::NoText;
        // Pushing in never shows the backdrop's edges.
        assert!(cover_requests(session.draft(), &camera, &sizes).is_empty());
        let spread = scale_of(session.draft(), "back");
        assert!(spread > 1.0, "spread in depth: {spread}");
        // Orbiting does: the scene was spread for Push In.
        let shots = camera_shots(session.draft());
        let revision = session.revision();
        session
            .apply(
                revision,
                &[Request::SetCameraPreset {
                    segment_id: camera.clone(),
                    preset: Some("cutlass-camera-orbit-right".to_owned()),
                }],
            )
            .unwrap();
        let covers = cover_requests(session.draft(), &camera, &sizes);
        // A host reads the same from the camera as it was before the edit,
        // and nothing when no camera changed.
        assert_eq!(camera_covers(&shots, session.draft(), &sizes), covers);
        let now = camera_shots(session.draft());
        assert!(camera_covers(&now, session.draft(), &sizes).is_empty());
        let [Request::SetScale { segment_id, scale }] = covers.as_slice() else {
            panic!("{covers:?}");
        };
        // Only the backdrop; the card does not fill the frame.
        assert_eq!(segment_id.as_str(), "back");
        let grow = scale / spread;
        assert!(grow > 1.01 && grow < 1.25, "{grow}");
        let revision = session.revision();
        session.apply(revision, &covers).unwrap();
        // Now it fills through the whole orbit, and asks for no more.
        assert!(cover_requests(session.draft(), &camera, &sizes).is_empty());
        // The camera's own pose changed too: standing off to the side, it
        // asks for more again.
        let shots = camera_shots(session.draft());
        let revision = session.revision();
        session
            .apply(
                revision,
                &[Request::SetPosition {
                    segment_id: camera.clone(),
                    x: 0.3,
                    y: 0.0,
                }],
            )
            .unwrap();
        let more = camera_covers(&shots, session.draft(), &sizes);
        assert!(
            matches!(more.as_slice(), [Request::SetScale { segment_id, .. }] if segment_id.as_str() == "back"),
            "{more:?}"
        );
        session.undo().unwrap();
        // Just enough: a hundredth less shows an edge somewhere.
        let times: Vec<Micros> = (0..=24).map(|step| Micros(step * 3_999_999 / 24)).collect();
        let mut short = session.draft().clone();
        for segment in short
            .tracks
            .iter_mut()
            .flat_map(|track| &mut track.segments)
        {
            if segment.id.as_str() == "back" {
                segment.uniform_scale.value *= 0.99;
                segment.clip.scale.x *= 0.99;
                segment.clip.scale.y *= 0.99;
            }
        }
        let regrow = cover_growth(&short, &SegmentId::new("back"), &times, &sizes).unwrap();
        assert!(regrow > 1.0 + 1e-6, "{regrow}");
        // A locked row is left as it is.
        let mut locked = session.draft().clone();
        let row = locked
            .tracks
            .iter()
            .position(|track| {
                track
                    .segments
                    .iter()
                    .any(|segment| segment.id.as_str() == "back")
            })
            .unwrap();
        locked.tracks[row].attribute = TrackAttribute(TrackAttribute::LOCK);
        for segment in locked
            .tracks
            .iter_mut()
            .flat_map(|track| &mut track.segments)
        {
            if segment.id.as_str() == "back" {
                segment.uniform_scale.value = spread;
                segment.clip.scale.x = spread;
                segment.clip.scale.y = spread;
            }
        }
        assert!(cover_requests(&locked, &camera, &sizes).is_empty());
        locked.tracks[row].attribute = TrackAttribute(0);
        assert_eq!(cover_requests(&locked, &camera, &sizes).len(), 1);
    }

    #[test]
    fn a_peek_at_rest_looks_flat_and_the_move_changes_it() {
        let push = camera_preset("cutlass-camera-push-in").unwrap();
        let rest = camera_peek(push, 0.0, WIDE);
        assert_eq!(rest.len(), 4);
        // The back row fills the canvas; the front row is where it lies
        // on the flat canvas.
        let near =
            |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9;
        assert!(near(rest[0][0], [0.0, 0.0]), "{:?}", rest[0]);
        assert!(near(rest[0][2], [1.0, 1.0]), "{:?}", rest[0]);
        assert!(near(rest[3][0], [0.55, 0.42]), "{:?}", rest[3]);
        assert!(near(rest[2][0], [0.09, 0.26]), "{:?}", rest[2]);
        assert!(near(rest[1][0], [0.38, 0.1]), "{:?}", rest[1]);
        // Pushed in, everything grows, the front row most.
        let end = camera_peek(push, 1.0, WIDE);
        let wide = |outline: &[[f64; 2]]| outline[1][0] - outline[0][0];
        let grew = |row: usize| wide(&end[row]) / wide(&rest[row]);
        assert!(grew(0) > 1.0 && grew(2) > grew(0) && grew(3) > grew(2));
        // An orbit swings round the canvas plane, looking at it: the row
        // on the plane stays nearly put and the far row slides behind it.
        let orbit = camera_preset("cutlass-camera-orbit-right").unwrap();
        let swung = camera_peek(orbit, 1.0, WIDE);
        let shift = |row: usize| swung[row][0][0] - camera_peek(orbit, 0.0, WIDE)[row][0][0];
        assert!(
            shift(0).abs() > shift(3).abs() * 3.0,
            "{} {}",
            shift(0),
            shift(3)
        );
        assert!(shift(0).abs() > 0.05, "{}", shift(0));
        // Every move keeps every row in sight along the way.
        for preset in CAMERA_PRESETS {
            for step in 0..=10 {
                assert_eq!(camera_peek(preset, f64::from(step) / 10.0, WIDE).len(), 4);
            }
        }
    }

    #[test]
    fn a_peek_holds_then_moves_then_holds_and_loops() {
        assert_eq!(camera_peek_share(Micros(0)), 0.0);
        assert_eq!(camera_peek_share(Micros(400_000)), 0.0);
        assert_eq!(camera_peek_share(Micros(1_600_000)), 0.5);
        assert_eq!(camera_peek_share(Micros(2_800_000)), 1.0);
        assert_eq!(camera_peek_share(Micros(3_300_000)), 1.0);
        assert_eq!(camera_peek_share(Micros(3_400_000 + 1_600_000)), 0.5);
        assert_eq!(camera_peek_share(Micros(-5)), 0.0);
    }

    #[test]
    fn every_card_names_its_move() {
        let cards = camera_cards();
        assert_eq!(cards.len(), CAMERA_PRESETS.len());
        for (id, preset) in cards {
            assert_eq!(camera_of_card(&id).map(|found| found.id), Some(preset.id));
        }
        assert!(camera_of_card("camera:cutlass-camera-spin").is_none());
        assert!(camera_of_card("cutlass-camera-push-in").is_none());
    }

    #[test]
    fn a_card_asks_for_a_camera_that_plays_its_move() {
        let Some(Request::AddCamera {
            track_id,
            start,
            duration,
            lens,
            preset,
            ..
        }) = camera_request(
            "camera:cutlass-camera-orbit-left",
            TrackId::new("cam-row"),
            SegmentId::new("cam"),
            MaterialId::new("cam-camera"),
            Micros(-5),
        )
        else {
            panic!("an orbit card is a camera");
        };
        assert_eq!(track_id.as_str(), "cam-row");
        assert_eq!(start, Micros(0));
        assert_eq!(
            Some(duration),
            camera_preset("cutlass-camera-orbit-left").map(|p| p.duration)
        );
        assert!((lens - 50.0).abs() < 1e-12);
        assert_eq!(preset.as_deref(), Some("cutlass-camera-orbit-left"));
        assert!(
            camera_request(
                "filter:noir",
                TrackId::new("t"),
                SegmentId::new("s"),
                MaterialId::new("m"),
                Micros(0),
            )
            .is_none()
        );
    }

    #[test]
    fn the_request_puts_a_camera_on_the_draft() {
        let mut session = Session::open(Draft::empty("D"));
        let request = camera_request(
            "camera:cutlass-camera-push-in",
            TrackId::new("cam-row"),
            SegmentId::new("cam"),
            MaterialId::new("cam-camera"),
            Micros(0),
        );
        let Some(request) = request else {
            panic!("push in is a camera");
        };
        assert!(session.apply(0, &[request]).is_ok());
        let draft = session.draft();
        let camera = draft
            .tracks
            .iter()
            .find(|track| track.kind == TrackType::Camera);
        assert_eq!(camera.map(|track| track.segments.len()), Some(1));
        assert_eq!(
            draft
                .materials
                .cameras
                .first()
                .map(|camera| camera.preset.as_str()),
            Some("cutlass-camera-push-in")
        );
    }

    fn sketch(id: &str) -> CameraSketch {
        let Some(preset) = camera_preset(id) else {
            panic!("{id} is a preset");
        };
        camera_sketch(preset, 9, WIDE)
    }

    fn ends(sketch: &CameraSketch) -> ([f64; 2], [f64; 2]) {
        match (sketch.path.first(), sketch.path.last()) {
            (Some(first), Some(last)) => (*first, *last),
            _ => panic!("a sketch has two ends at least"),
        }
    }

    #[test]
    fn a_push_in_heads_for_the_plane_and_a_pull_out_leaves_it() {
        let push = sketch("cutlass-camera-push-in");
        let (start, end) = ends(&push);
        assert!(!push.from_side);
        assert!((start[1] - CAMERA_REACH).abs() < 1e-12);
        assert!(end[1] < start[1] && end[0].abs() < 1e-12);
        let (start, end) = ends(&sketch("cutlass-camera-pull-out"));
        assert!(end[1] > start[1]);
    }

    #[test]
    fn an_orbit_swings_round_the_middle_to_its_side() {
        let (_, left) = ends(&sketch("cutlass-camera-orbit-left"));
        let (_, right) = ends(&sketch("cutlass-camera-orbit-right"));
        assert!(left[0] < 0.0 && right[0] > 0.0);
        assert!((left[0] + right[0]).abs() < 1e-12);
    }

    #[test]
    fn a_crane_is_seen_from_the_side_rising_to_level() {
        let crane = sketch("cutlass-camera-tilt-reveal");
        let (start, end) = ends(&crane);
        assert!(crane.from_side);
        // It starts below, looking up, and ends level.
        assert!(start[0] < 0.0);
        assert!(end[0].abs() < 1e-12);
        // On an arc round the middle, in half widths whatever the canvas.
        let tall = camera_preset("cutlass-camera-tilt-reveal")
            .map(|preset| camera_sketch(preset, 9, 9.0 / 16.0));
        assert_eq!(tall.map(|tall| ends(&tall).0), Some(start));
        let radius = start[0].hypot(start[1]);
        assert!((radius - CAMERA_REACH).abs() < 1e-9);
    }

    #[test]
    fn a_dolly_zoom_backs_off_as_far_as_it_zooms() {
        let dolly = sketch("cutlass-camera-dolly-zoom");
        let (start, end) = ends(&dolly);
        let zoom = dolly.zoom.last().copied().unwrap_or(1.0);
        assert!(zoom > 1.5);
        assert!((end[1] / start[1] - zoom).abs() < 1e-9);
        assert_eq!(dolly.zoom.len(), dolly.path.len());
    }
}
