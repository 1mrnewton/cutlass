//! Camera moves that come with Cutlass, as data.
//!
//! A preset is a move added to its camera clip's own pose, played across
//! the clip whatever its length, so a trim stretches it. Positions are in
//! a clip's units (half the canvas across and up, half canvas widths in
//! depth), turns in degrees, and the lens is multiplied. Each move rests
//! at one end, where the camera is the clip's own, so a preset dropped
//! over a scene starts or ends on the picture as it is flat.

use crate::camera::CameraAt;
use crate::materials::{CAMERA_FRAME_MM, CAMERA_LENS_MM};
use crate::time::Micros;

/// How far the default camera stands from the canvas, in half canvas
/// widths.
pub const CAMERA_REACH: f64 = 2.0 * CAMERA_LENS_MM / CAMERA_FRAME_MM;

/// A change to a camera's pose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraMove {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub tilt: f64,
    pub pan: f64,
    pub roll: f64,
    /// The lens is multiplied by this.
    pub zoom: f64,
}

impl CameraMove {
    /// No change.
    pub const REST: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        tilt: 0.0,
        pan: 0.0,
        roll: 0.0,
        zoom: 1.0,
    };

    fn toward(self, to: Self, share: f64) -> Self {
        let mix = |a: f64, b: f64| a + (b - a) * share;
        Self {
            x: mix(self.x, to.x),
            y: mix(self.y, to.y),
            z: mix(self.z, to.z),
            tilt: mix(self.tilt, to.tilt),
            pan: mix(self.pan, to.pan),
            roll: mix(self.roll, to.roll),
            zoom: mix(self.zoom, to.zoom),
        }
    }
}

/// How a preset moves, eased in and out across the clip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CameraMotion {
    /// From one move to the other.
    Line(CameraMove, CameraMove),
    /// Round the middle of the canvas plane from `from` to `to` degrees
    /// (positive is to the right), turning to keep looking at it, moving
    /// in by `push`.
    Orbit { from: f64, to: f64, push: f64 },
    /// The same over and under it: positive is above, looking down.
    Crane { from: f64, to: f64, push: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraPreset {
    pub id: &'static str,
    pub name: &'static str,
    pub motion: CameraMotion,
    /// Move the camera back as the lens grows (and in as it shrinks) so
    /// the canvas plane keeps its size: a dolly zoom.
    pub hold_size: bool,
    /// How much larger the farthest layer is made when a scene is spread
    /// in depth under this preset, so a move to the side or a tilt does
    /// not show its edges.
    pub overscan: f64,
    /// The length a new camera with this preset starts with.
    pub duration: Micros,
}

const REST: CameraMove = CameraMove::REST;
const FOUR: Micros = Micros(4_000_000);
const SIDE_OVERSCAN: f64 = 1.25;

/// The presets, in the order the shelf shows them.
pub const CAMERA_PRESETS: &[CameraPreset] = &[
    CameraPreset {
        id: "cutlass-camera-push-in",
        name: "Push In",
        motion: CameraMotion::Line(REST, CameraMove { z: -0.5, ..REST }),
        hold_size: false,
        overscan: 1.0,
        duration: FOUR,
    },
    CameraPreset {
        id: "cutlass-camera-pull-out",
        name: "Pull Out",
        motion: CameraMotion::Line(CameraMove { z: -0.5, ..REST }, REST),
        hold_size: false,
        overscan: 1.0,
        duration: FOUR,
    },
    CameraPreset {
        id: "cutlass-camera-orbit-left",
        name: "Orbit Left",
        motion: CameraMotion::Orbit {
            from: 0.0,
            to: -10.0,
            push: -0.15,
        },
        hold_size: false,
        overscan: SIDE_OVERSCAN,
        duration: FOUR,
    },
    CameraPreset {
        id: "cutlass-camera-orbit-right",
        name: "Orbit Right",
        motion: CameraMotion::Orbit {
            from: 0.0,
            to: 10.0,
            push: -0.15,
        },
        hold_size: false,
        overscan: SIDE_OVERSCAN,
        duration: FOUR,
    },
    CameraPreset {
        id: "cutlass-camera-tilt-reveal",
        name: "Tilt Reveal",
        // Rising from below to look at the scene straight on.
        motion: CameraMotion::Crane {
            from: -8.0,
            to: 0.0,
            push: 0.0,
        },
        hold_size: false,
        overscan: SIDE_OVERSCAN,
        duration: FOUR,
    },
    CameraPreset {
        id: "cutlass-camera-fly-through",
        name: "Fly Through",
        motion: CameraMotion::Line(REST, CameraMove { z: -1.0, ..REST }),
        hold_size: false,
        overscan: 1.0,
        duration: FOUR,
    },
    CameraPreset {
        id: "cutlass-camera-dolly-zoom",
        name: "Dolly Zoom",
        motion: CameraMotion::Line(REST, CameraMove { zoom: 1.8, ..REST }),
        hold_size: true,
        overscan: 1.0,
        duration: FOUR,
    },
];

/// The preset named `id`.
#[must_use]
pub fn camera_preset(id: &str) -> Option<&'static CameraPreset> {
    CAMERA_PRESETS.iter().find(|preset| preset.id == id)
}

impl CameraPreset {
    /// `camera` with this move on top at `share` of the way through its
    /// clip, on a canvas `aspect` times as wide as it is high.
    #[must_use]
    pub fn moved(&self, mut camera: CameraAt, share: f64, aspect: f64) -> CameraAt {
        let step = self.at(share, aspect);
        camera.x += step.x;
        camera.y += step.y;
        camera.z += step.z;
        camera.tilt += step.tilt;
        camera.pan += step.pan;
        camera.roll += step.roll;
        camera.lens *= step.zoom;
        if self.hold_size {
            // The canvas plane is seen at lens over distance: the
            // distance grows with the lens.
            camera.z = step.zoom * (CAMERA_REACH + camera.z) - CAMERA_REACH;
        }
        camera
    }

    /// The move at `share` of the way through its clip, 0 to 1, on a
    /// canvas `aspect` times as wide as it is high.
    #[must_use]
    pub fn at(&self, share: f64, aspect: f64) -> CameraMove {
        let share = share.clamp(0.0, 1.0);
        // Eased in and out.
        let eased = share * share * (3.0 - 2.0 * share);
        match self.motion {
            CameraMotion::Line(from, to) => from.toward(to, eased),
            CameraMotion::Orbit { from, to, push } => {
                let degrees = from + (to - from) * eased;
                let turn = degrees.to_radians();
                CameraMove {
                    x: CAMERA_REACH * turn.sin(),
                    z: CAMERA_REACH * (turn.cos() - 1.0) + push * eased,
                    // Looking back at the middle: a camera to the right
                    // looks left.
                    pan: -degrees,
                    ..REST
                }
            }
            CameraMotion::Crane { from, to, push } => {
                let degrees = from + (to - from) * eased;
                let turn = degrees.to_radians();
                CameraMove {
                    // Up is in half canvas heights, depth in half widths.
                    y: CAMERA_REACH * turn.sin() * aspect,
                    z: CAMERA_REACH * (turn.cos() - 1.0) + push * eased,
                    // A camera above looks down.
                    tilt: -degrees,
                    ..REST
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_preset_rests_at_one_end_and_has_its_own_id() {
        for preset in CAMERA_PRESETS {
            let (start, end) = (preset.at(0.0, 16.0 / 9.0), preset.at(1.0, 16.0 / 9.0));
            assert!(start == REST || end == REST, "{}", preset.id);
            assert!(preset.id.starts_with("cutlass-camera-"));
            assert_eq!(camera_preset(preset.id), Some(preset));
            assert!(preset.overscan >= 1.0);
        }
        assert_eq!(camera_preset("no-such"), None);
    }

    #[test]
    fn a_move_eases_in_and_out_and_holds_past_its_ends() {
        let push = camera_preset("cutlass-camera-push-in").unwrap();
        assert_eq!(push.at(0.5, 1.0).z, -0.25);
        assert!(push.at(0.1, 1.0).z > -0.05 * 0.5, "slow at the start");
        assert_eq!(push.at(-1.0, 1.0), REST);
        assert_eq!(push.at(2.0, 1.0).z, -0.5);
    }

    #[test]
    fn an_orbit_keeps_looking_at_the_middle() {
        let orbit = camera_preset("cutlass-camera-orbit-right").unwrap();
        let end = orbit.at(1.0, 16.0 / 9.0);
        assert!(end.x > 0.0 && end.pan < 0.0);
        // From where it stands, the middle of the canvas plane is
        // straight ahead: across x, back by the distance it stands at.
        let away = CAMERA_REACH + end.z + 0.15;
        let looking = (end.x / away).atan().to_degrees();
        assert!((looking + end.pan).abs() < 1e-9, "{looking} {}", end.pan);
        // A crane does the same up and down; up is in half heights.
        let aspect = 16.0 / 9.0;
        let crane = camera_preset("cutlass-camera-tilt-reveal").unwrap();
        let start = crane.at(0.0, aspect);
        assert!(start.y < 0.0 && start.tilt > 0.0, "below, looking up");
        let below = start.y / aspect;
        let looking = (below / (CAMERA_REACH + start.z)).atan().to_degrees();
        assert!(
            (looking + start.tilt).abs() < 1e-9,
            "{looking} {}",
            start.tilt
        );
    }
}
