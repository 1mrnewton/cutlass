//! The camera shelf: the Cutlass camera moves as cards, the request that
//! puts one on a camera row, and the sketch a card draws of its move.
//!
//! A camera move dropped on a flat scene spreads its rows in depth first
//! (see the session's `add_camera`), so dropping one already looks good.

use cutlass_model::{
    CAMERA_PRESETS, CAMERA_REACH, CameraMotion, CameraPreset, MaterialId, Micros, SegmentId,
    TrackId, camera_preset,
};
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

#[cfg(test)]
mod tests {
    use super::*;
    use cutlass_model::{Draft, TrackType};
    use cutlass_session::Session;

    const WIDE: f64 = 16.0 / 9.0;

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
