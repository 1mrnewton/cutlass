//! The camera shelf: the Cutlass camera moves as cards, the request that
//! puts one on a camera row, the sketch a card draws of its move, and the
//! little scene it plays the move over while the pointer rests on it.
//!
//! A camera move dropped on a flat scene spreads its rows in depth first
//! (see the session's `add_camera`), so dropping one already looks good.

use cutlass_model::{
    CAMERA_PRESETS, CAMERA_REACH, CameraAt, CameraMotion, CameraPreset, MaterialId, Micros,
    SegmentId, Space, TrackId, camera_preset,
};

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
