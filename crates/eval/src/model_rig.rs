//! The light 3D models stand in: a room made in code.
//!
//! A room is a sky, a floor, and bright panels as a photographer sets them:
//! one main light, and fainter ones that lift the shaded side and draw an
//! edge. A surface is lit by, and mirrors, all of it, so metal has something
//! to show. No picture is involved: the renderer draws each room into small
//! cube maps, once.
//!
//! Directions are the canvas's: x right, y up, z toward the viewer. The room
//! stands still while the model turns in it. A clip's light angle turns the
//! whole room round the model; its light height raises the main light alone,
//! so the floor stays below.

/// A bright rectangle far away. Angles are in degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelPanel {
    /// Where its middle is: round the model, from the viewer's side to the
    /// right, and up from the horizon.
    pub round: f32,
    pub up: f32,
    /// How far it reaches from its middle, sideways and up.
    pub half: [f32; 2],
    /// How round its corners are: 0 for square, 1 for as round as it goes.
    pub corners: f32,
    /// How much of it fades out toward its edge, over 0 to 1.
    pub fade: f32,
    /// Its brightness in linear light, where 1 all round shows a surface in
    /// its own colour.
    pub light: [f32; 3],
}

/// Everything round a model that lights it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelRoom {
    /// The preset's id in [`cutlass_model::MODEL_LIGHTS`].
    pub id: &'static str,
    /// The light from straight above, from the horizon and from straight
    /// below, in linear light.
    pub sky: [f32; 3],
    pub horizon: [f32; 3],
    pub floor: [f32; 3],
    /// How much of its shine a surface that is no metal keeps: 1 for all of
    /// it, 0 for its bare colour.
    pub shine: f32,
    /// The main light, the one the light height raises.
    pub key: ModelPanel,
    /// At most [`ModelRoom::MOST_FILLS`] are used.
    pub fills: &'static [ModelPanel],
}

/// A large softbox up on the left, a tall fainter one on the right, a strip
/// behind each shoulder that draws the edges, and a faint glow from above and
/// from the floor, so a mirror has no empty half.
const STUDIO: ModelRoom = ModelRoom {
    id: "studio",
    sky: [0.4, 0.41, 0.43],
    horizon: [0.62, 0.62, 0.63],
    floor: [0.2, 0.196, 0.19],
    shine: 1.0,
    key: ModelPanel {
        round: -36.0,
        up: 38.0,
        half: [26.0, 18.0],
        corners: 0.25,
        fade: 0.35,
        light: [6.4, 6.2, 5.95],
    },
    fills: &[
        ModelPanel {
            round: 66.0,
            up: 10.0,
            half: [9.0, 30.0],
            corners: 0.3,
            fade: 0.4,
            light: [1.3, 1.38, 1.52],
        },
        ModelPanel {
            round: -140.0,
            up: 25.0,
            half: [9.0, 32.0],
            corners: 0.3,
            fade: 0.3,
            light: [2.6, 2.7, 2.9],
        },
        ModelPanel {
            round: 145.0,
            up: 30.0,
            half: [8.0, 32.0],
            corners: 0.3,
            fade: 0.3,
            light: [2.2, 2.3, 2.5],
        },
        ModelPanel {
            round: 10.0,
            up: 84.0,
            half: [50.0, 42.0],
            corners: 1.0,
            fade: 1.0,
            light: [0.7, 0.7, 0.7],
        },
        ModelPanel {
            round: 8.0,
            up: -58.0,
            half: [62.0, 40.0],
            corners: 1.0,
            fade: 1.0,
            light: [0.28, 0.275, 0.27],
        },
    ],
};

/// An overcast day: one very large light above, and a bright room.
const SOFT: ModelRoom = ModelRoom {
    id: "soft",
    sky: [0.95, 0.96, 0.98],
    horizon: [0.8, 0.8, 0.81],
    floor: [0.55, 0.545, 0.54],
    shine: 0.8,
    key: ModelPanel {
        round: -20.0,
        up: 58.0,
        half: [48.0, 36.0],
        corners: 0.6,
        fade: 0.9,
        light: [1.1, 1.085, 1.06],
    },
    fills: &[],
};

/// One small lamp up on the left in a dark room, and a faint strip behind.
const HARD: ModelRoom = ModelRoom {
    id: "hard",
    sky: [0.09, 0.095, 0.11],
    horizon: [0.12, 0.125, 0.14],
    floor: [0.05, 0.05, 0.05],
    shine: 1.0,
    key: ModelPanel {
        round: -36.0,
        up: 38.0,
        half: [4.5, 4.5],
        corners: 1.0,
        fade: 0.35,
        light: [235.0, 226.0, 212.0],
    },
    fills: &[ModelPanel {
        round: 140.0,
        up: 25.0,
        half: [8.0, 34.0],
        corners: 0.3,
        fade: 0.4,
        light: [2.2, 2.4, 2.8],
    }],
};

/// The same light from everywhere, but for a little less from below, so a
/// model shows its own colours and its shape can still be read.
const FLAT: ModelRoom = ModelRoom {
    id: "flat",
    sky: [1.12, 1.12, 1.12],
    horizon: [1.07, 1.07, 1.07],
    floor: [0.9, 0.9, 0.9],
    shine: 0.0,
    key: ModelPanel {
        round: -30.0,
        up: 35.0,
        half: [55.0, 45.0],
        corners: 1.0,
        fade: 1.0,
        light: [0.08, 0.08, 0.08],
    },
    fills: &[],
};

const ROOMS: [&ModelRoom; 4] = [&STUDIO, &SOFT, &HARD, &FLAT];

impl ModelRoom {
    /// Panels besides the main one that the renderer draws.
    pub const MOST_FILLS: usize = 6;

    /// The room of the preset `id`; the first one for an id this build does
    /// not know.
    #[must_use]
    pub fn named(id: &str) -> &'static Self {
        ROOMS
            .into_iter()
            .find(|room| room.id == id)
            .unwrap_or(&STUDIO)
    }

    /// Whether its light comes so evenly from all round that turning the
    /// room or raising its main light changes nothing anyone can see.
    #[must_use]
    pub fn is_even(&self) -> bool {
        let brightest = self.key.light.into_iter().fold(0.0, f32::max);
        let round = self.horizon.into_iter().fold(f32::INFINITY, f32::min);
        self.fills.is_empty() && brightest < 0.1 * round
    }
}

/// A room as one clip has it: turned, and its main light raised.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelRig {
    pub room: &'static ModelRoom,
    /// How far the room is turned round the model, to the right, degrees.
    round: f64,
    /// How far up the main light is, degrees from the horizon.
    up: f64,
}

impl ModelRig {
    /// `room` turned `angle` degrees to the right round the model, with its
    /// main light raised `height` degrees, no farther than straight above or
    /// below. A number that is none counts as 0.
    #[must_use]
    pub fn turned(room: &'static ModelRoom, angle: f64, height: f64) -> Self {
        let part = |value: f64| if value.is_finite() { value } else { 0.0 };
        Self {
            room,
            round: part(angle) % 360.0,
            up: (f64::from(room.key.up) + part(height)).clamp(-90.0, 90.0),
        }
    }

    /// Toward the main light's middle, of length one.
    #[must_use]
    pub fn toward(&self) -> [f64; 3] {
        self.key_rows()[2]
    }

    /// Rows that take a direction in the canvas's space to the room's own,
    /// where nothing is turned.
    #[must_use]
    pub fn room_rows(&self) -> [[f64; 3]; 3] {
        let (sin, cos) = self.round.to_radians().sin_cos();
        [[cos, 0.0, -sin], [0.0, 1.0, 0.0], [sin, 0.0, cos]]
    }

    /// Rows that take a direction in the canvas's space to one where the
    /// main light is at +z, upright.
    #[must_use]
    pub fn key_rows(&self) -> [[f64; 3]; 3] {
        let (sin, cos) = (self.round + f64::from(self.room.key.round))
            .to_radians()
            .sin_cos();
        let (rise, level) = self.up.to_radians().sin_cos();
        [
            [cos, 0.0, -sin],
            [-sin * rise, level, -cos * rise],
            [sin * level, rise, cos * level],
        ]
    }
}

impl Default for ModelRig {
    /// The first preset as it comes.
    fn default() -> Self {
        Self::turned(&STUDIO, 0.0, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn there_is_a_room_for_each_preset_and_no_two_are_alike() {
        let listed = cutlass_model::MODEL_LIGHTS.map(|light| light.id);
        assert_eq!(ROOMS.map(|room| room.id), listed);
        for (at, room) in ROOMS.iter().enumerate() {
            assert!(room.fills.len() <= ModelRoom::MOST_FILLS);
            for other in &ROOMS[at + 1..] {
                assert_ne!((room.sky, room.key), (other.sky, other.key));
            }
        }
        assert_eq!(ModelRoom::named("neon").id, listed[0]);
        assert_eq!(ModelRig::default().room.id, listed[0]);
    }

    #[test]
    fn only_the_flat_room_is_the_same_whichever_way_it_is_turned() {
        let even: Vec<_> = ROOMS.into_iter().filter(|room| room.is_even()).collect();
        assert_eq!(even, [&FLAT]);
    }

    #[test]
    fn the_rows_are_turns_that_put_the_main_light_ahead() {
        for (angle, height) in [(0.0, 0.0), (75.0, -20.0), (-180.0, 90.0), (33.0, -90.0)] {
            let rig = ModelRig::turned(&HARD, angle, height);
            for rows in [rig.room_rows(), rig.key_rows()] {
                for a in 0..3 {
                    for b in 0..3 {
                        let dot: f64 = (0..3).map(|at| rows[a][at] * rows[b][at]).sum();
                        let wanted = if a == b { 1.0 } else { 0.0 };
                        assert!((dot - wanted).abs() < 1e-12);
                    }
                }
                let [a, b, c] = rows;
                let side = a[1] * b[2] - a[2] * b[1];
                let up = a[2] * b[0] - a[0] * b[2];
                let ahead = a[0] * b[1] - a[1] * b[0];
                let whole = side * c[0] + up * c[1] + ahead * c[2];
                assert!((whole - 1.0).abs() < 1e-12, "mirrored: {whole}");
            }
            // Unturned, the room has the main light where the preset says.
            let [x, y, z] = rig.toward();
            assert!(((y.asin().to_degrees()) - rig.up).abs() < 1e-6);
            if rig.up.abs() < 89.0 {
                let own = rig
                    .room_rows()
                    .map(|row| row[0] * x + row[1] * y + row[2] * z);
                let round = own[0].atan2(own[2]).to_degrees();
                assert!((round - f64::from(HARD.key.round)).abs() < 1e-6);
            }
        }
    }
}
