//! A clip in 3D on the preview stage: where its camera shows it. The flat
//! box is the card as it lies before its depth and tilts; each of its
//! points is set off the canvas plane as the renderer sets it, seen through
//! the camera, and drawn where that camera puts it. A press lands on the
//! outline the camera shows, and a drag moves the card across its own
//! depth so it stays under the pointer.
//!
//! The math is the renderer's (eval's `Camera` and `space_place`): space is
//! canvas pixels from the canvas middle with y up and z toward the viewer;
//! the default camera stands `CAMERA_REACH` half widths back with a 50 mm
//! lens on a 36 mm frame, so it sees the canvas plane pixel for pixel.

use cutlass_model::{CAMERA_FRAME_MM, CAMERA_REACH, CameraAt, Space};

/// How near the camera, in canvas pixels along its line of sight, a point
/// may be and still be drawn. The outline is cut there.
const NEAR: f64 = 1.0;

/// A camera in canvas pixels: where it stands, the rows that turn a
/// direction in space into its own frame (x right, y up, looking down −z),
/// its focal length, and the canvas it draws.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Lens {
    at: [f64; 3],
    view: [[f64; 3]; 3],
    focal: f64,
    /// Where it draws what is straight ahead, from the top left: the
    /// canvas middle but for a clip's own camera.
    ahead: (f64, f64),
}

impl Lens {
    fn of(camera: CameraAt, canvas: (f64, f64)) -> Self {
        let (cw, ch) = canvas;
        // R = Ry(−pan) Rx(tilt) Rz(roll); its columns turn space's
        // directions into the camera's.
        let (sp, cp) = (-camera.pan).to_radians().sin_cos();
        let (st, ct) = camera.tilt.to_radians().sin_cos();
        let (sr, cr) = camera.roll.to_radians().sin_cos();
        let yaw = [[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]];
        let pitch = [[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]];
        let roll = [[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]];
        let turn = product(product(yaw, pitch), roll);
        let view = [0, 1, 2].map(|row| [turn[0][row], turn[1][row], turn[2][row]]);
        Self {
            at: [
                camera.x * cw / 2.0,
                camera.y * ch / 2.0,
                (CAMERA_REACH + camera.z) * cw / 2.0,
            ],
            view,
            focal: cw * camera.lens / CAMERA_FRAME_MM,
            ahead: (cw / 2.0, ch / 2.0),
        }
    }

    /// A clip's own camera of `mm`, square in front of the flat point
    /// `pivot`, in canvas pixels from the top left ([`Space::own_lens`]).
    fn own(mm: f64, pivot: (f64, f64), (cw, ch): (f64, f64)) -> Self {
        let focal = cw * mm / CAMERA_FRAME_MM;
        Self {
            at: [pivot.0 - cw / 2.0, ch / 2.0 - pivot.1, focal],
            view: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            focal,
            ahead: pivot,
        }
    }

    /// The point `p` in space, in the camera's own frame.
    fn sees(&self, p: [f64; 3]) -> [f64; 3] {
        let d = [p[0] - self.at[0], p[1] - self.at[1], p[2] - self.at[2]];
        self.view
            .map(|row| row[0] * d[0] + row[1] * d[1] + row[2] * d[2])
    }

    /// Where a point in the camera's frame is drawn, in canvas pixels from
    /// the top left; `None` behind the near cut.
    fn draw(&self, q: [f64; 3]) -> Option<(f64, f64)> {
        let ahead = -q[2];
        (ahead >= NEAR * 0.999).then(|| {
            (
                self.ahead.0 + self.focal * q[0] / ahead,
                self.ahead.1 - self.focal * q[1] / ahead,
            )
        })
    }

    /// How squarely the camera sees the front of a clip at `stand`: 1
    /// straight on, 0 edge on, −1 straight from behind.
    fn before(&self, stand: &Stand) -> f64 {
        let toward = [0, 1, 2].map(|axis| self.at[axis] - stand.pivot[axis]);
        let far = toward.iter().map(|part| part * part).sum::<f64>().sqrt();
        let ahead: f64 = (0..3).map(|axis| stand.facing[axis] * toward[axis]).sum();
        if far > 0.0 { ahead / far } else { 0.0 }
    }

    /// The direction in space through canvas point `(x, y)`.
    fn ray(&self, (x, y): (f64, f64)) -> [f64; 3] {
        let d = [
            (x - self.ahead.0) / self.focal,
            -(y - self.ahead.1) / self.focal,
            -1.0,
        ];
        // The view's rows are orthonormal, so its transpose turns back.
        [0, 1, 2].map(|i| self.view[0][i] * d[0] + self.view[1][i] * d[1] + self.view[2][i] * d[2])
    }
}

fn product(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

/// How a clip in 3D stands in space: the point it turns about, there and
/// flat, and its own right, up and front.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Stand {
    pivot: [f64; 3],
    flat_pivot: (f64, f64),
    right: [f64; 3],
    up: [f64; 3],
    facing: [f64; 3],
}

impl Stand {
    /// A clip turning about the flat point `pivot`, in canvas pixels from
    /// the top left, set off the plane of a canvas `canvas` big by `space`.
    pub(crate) fn of(pivot: (f64, f64), space: &Space, canvas: (f64, f64)) -> Self {
        let (cw, ch) = canvas;
        let (sin_x, cos_x) = space.rotation_x.to_radians().sin_cos();
        let (sin_y, cos_y) = space.rotation_y.to_radians().sin_cos();
        // Swung round the point it turns about when that is off the card.
        let swing = space.swing().map(|part| part * cw / 2.0);
        // Tipped about the card's level line, then turned about its upright
        // one, as the renderer does.
        Self {
            pivot: [
                pivot.0 - cw / 2.0 + swing[0],
                ch / 2.0 - pivot.1 + swing[1],
                space.z * cw / 2.0 + swing[2],
            ],
            flat_pivot: pivot,
            right: [cos_y, 0.0, -sin_y],
            up: [-sin_x * sin_y, cos_x, -sin_x * cos_y],
            facing: [cos_x * sin_y, sin_x, cos_x * cos_y],
        }
    }

    /// Where in space the clip's flat point `(x, y)` is, `front` canvas
    /// pixels before its card: canvas pixels from the canvas middle, y up
    /// and z toward the viewer.
    pub(crate) fn place(&self, (x, y): (f64, f64), front: f64) -> [f64; 3] {
        let (u, v) = (x - self.flat_pivot.0, self.flat_pivot.1 - y);
        [0, 1, 2].map(|axis| {
            self.pivot[axis] + u * self.right[axis] + v * self.up[axis] + front * self.facing[axis]
        })
    }
}

/// A clip in 3D as its camera shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct Seen {
    /// The card's outline on the canvas, cut where it passes the camera:
    /// four corners, top left first, when all of it is ahead.
    pub outline: Vec<(f64, f64)>,
    /// Its four corners, top left first, when all of it is ahead.
    pub corners: Option<[(f64, f64); 4]>,
    /// Where its middle is drawn, or the outline's middle when that is
    /// behind the camera.
    pub middle: (f64, f64),
    lens: Lens,
    /// Where it stands; a move slides it at its pivot's depth.
    stand: Stand,
    /// The flat box's middle.
    flat_middle: (f64, f64),
    /// A body with a depth of its own, a 3D model's, rather than a card.
    solid: bool,
}

impl Seen {
    /// The card whose flat box has `corners` and middle `middle` and turns
    /// about the flat point `pivot` (all canvas pixels from the top left),
    /// set off the canvas plane by `space`, seen by `camera` on a canvas
    /// `canvas` big. `None` when none of it is ahead of the camera.
    pub(crate) fn of(
        corners: [(f64, f64); 4],
        middle: (f64, f64),
        pivot: (f64, f64),
        space: &Space,
        camera: CameraAt,
        canvas: (f64, f64),
    ) -> Option<Self> {
        let lens = lens_of(pivot, space, camera, canvas);
        let stand = Stand::of(pivot, space, canvas);
        let placed = |point: (f64, f64)| lens.sees(stand.place(point, 0.0));
        let seen = corners.map(placed);
        if !seen.iter().flatten().all(|value| value.is_finite()) {
            return None;
        }
        let outline: Vec<(f64, f64)> = cut(&seen)
            .into_iter()
            .filter_map(|q| lens.draw(q))
            .collect();
        if outline.len() < 3 {
            return None;
        }
        let drawn = seen.map(|q| lens.draw(q));
        let corners = match drawn {
            [Some(a), Some(b), Some(c), Some(d)] => Some([a, b, c, d]),
            _ => None,
        };
        let drawn_middle = lens
            .draw(placed(middle))
            .unwrap_or_else(|| middle_of(&outline));
        // A card that hides its back is not drawn, so it has no box, while
        // the camera is behind it.
        if space.hide_back && lens.before(&stand) <= 0.0 {
            return None;
        }
        Some(Self {
            outline,
            corners,
            middle: drawn_middle,
            lens,
            stand,
            flat_middle: middle,
            solid: false,
        })
    }

    /// A body whose box has the flat points `corners` (canvas pixels from
    /// the top left, and before the card), its card's middle at `middle`
    /// and spun `turn` degrees clockwise, seen as [`Self::of`] sees a card.
    /// Its outline is the upright box round what the camera draws, leaning
    /// as the body does on the screen. `None` when none of it is ahead.
    pub(crate) fn solid(
        corners: &[((f64, f64), f64); 8],
        middle: (f64, f64),
        turn: f64,
        pivot: (f64, f64),
        space: &Space,
        camera: CameraAt,
        canvas: (f64, f64),
    ) -> Option<Self> {
        let lens = lens_of(pivot, space, camera, canvas);
        let stand = Stand::of(pivot, space, canvas);
        let seen = corners.map(|(point, front)| lens.sees(stand.place(point, front)));
        if !seen.iter().flatten().all(|value| value.is_finite()) {
            return None;
        }
        let drawn: Vec<(f64, f64)> = cut_box(&seen)
            .into_iter()
            .filter_map(|q| lens.draw(q))
            .collect();
        if drawn.is_empty() {
            return None;
        }
        // Spun in its own plane, which leans the less on the screen the
        // more it is turned away, and the other way from behind.
        let (sin, cos) = turn.to_radians().sin_cos();
        let lean = (sin * lens.before(&stand)).atan2(cos);
        let outline = leaning_box(&drawn, lean);
        let whole = seen.iter().all(|q| -q[2] >= NEAR);
        let drawn_middle = lens
            .draw(lens.sees(stand.place(middle, 0.0)))
            .unwrap_or_else(|| middle_of(&outline));
        Some(Self {
            outline: outline.to_vec(),
            corners: whole.then_some(outline),
            middle: drawn_middle,
            lens,
            stand,
            flat_middle: middle,
            solid: true,
        })
    }

    /// Which way a clockwise turn on the screen spins the clip: −1 for a
    /// body seen from behind, whose spin runs backwards there. A card's is
    /// read in its own plane, which is turned already.
    pub(crate) fn spin(&self) -> f64 {
        if self.solid && self.lens.before(&self.stand) < 0.0 {
            -1.0
        } else {
            1.0
        }
    }

    /// The upright box round the outline: its least and greatest corner.
    pub(crate) fn extent(&self) -> [(f64, f64); 2] {
        let far = f64::INFINITY;
        self.outline
            .iter()
            .fold([(far, far), (-far, -far)], |[low, high], point| {
                [
                    (low.0.min(point.0), low.1.min(point.1)),
                    (high.0.max(point.0), high.1.max(point.1)),
                ]
            })
    }

    /// The flat point (canvas pixels from the top left, as the card lies
    /// before its depth and tilts) under canvas point `point`: where the
    /// camera's ray through it meets the card's own plane. `None` when it
    /// meets it behind the camera or the camera sees the card edge on, and
    /// for a 3D model, whose body is not on its card.
    #[must_use]
    pub fn flat(&self, point: (f64, f64)) -> Option<(f64, f64)> {
        if self.solid {
            return None;
        }
        let Stand {
            pivot,
            flat_pivot,
            right,
            up,
            facing,
        } = self.stand;
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let ray = self.lens.ray(point);
        let length = dot(ray, ray).sqrt();
        let across = dot(facing, ray);
        // Within about half a degree of edge on, nothing is read.
        let seen_on = across.abs() > 1e-2 * length;
        let to_pivot = [0, 1, 2].map(|k| pivot[k] - self.lens.at[k]);
        let reach = dot(facing, to_pivot) / across;
        let ahead = reach > 0.0 && reach.is_finite();
        if !(seen_on && ahead) {
            return None;
        }
        let off = [0, 1, 2].map(|k| self.lens.at[k] + ray[k] * reach - pivot[k]);
        let (u, v) = (dot(off, right), dot(off, up));
        Some((flat_pivot.0 + u, flat_pivot.1 - v))
    }

    /// The flat box's middle, in canvas pixels from the top left.
    #[must_use]
    pub fn flat_middle(&self) -> (f64, f64) {
        self.flat_middle
    }

    /// Whether the canvas point `(x, y)` is inside the outline.
    #[must_use]
    pub fn contains(&self, x: f64, y: f64) -> bool {
        let points = &self.outline;
        let mut inside = false;
        let mut j = points.len() - 1;
        for i in 0..points.len() {
            let (a, b) = (points[i], points[j]);
            if (a.1 > y) != (b.1 > y) && x < (b.0 - a.0) * (y - a.1) / (b.1 - a.1) + a.0 {
                inside = !inside;
            }
            j = i;
        }
        inside
    }

    /// How far, in flat canvas pixels (x right, y down), a drag from canvas
    /// point `from` to `to` moves the card so that what was under the
    /// pointer stays under it: both points are carried out along the
    /// camera's rays to the plane at the card's depth. `None` when the
    /// camera sees that plane edge on or from behind.
    #[must_use]
    pub fn shift(&self, from: (f64, f64), to: (f64, f64)) -> Option<(f64, f64)> {
        let depth = self.stand.pivot[2];
        let hit = |point: (f64, f64)| {
            let ray = self.lens.ray(point);
            // Edge on: the ray runs along the plane.
            if ray[2].abs() < 1e-3 {
                return None;
            }
            let reach = (depth - self.lens.at[2]) / ray[2];
            (reach > 0.0 && reach.is_finite()).then(|| {
                (
                    self.lens.at[0] + ray[0] * reach,
                    self.lens.at[1] + ray[1] * reach,
                )
            })
        };
        let (a, b) = (hit(from)?, hit(to)?);
        Some((b.0 - a.0, -(b.1 - a.1)))
    }
}

/// The camera that sees a clip turning about the flat point `pivot`: its
/// own when it has one, else the scene's.
fn lens_of(pivot: (f64, f64), space: &Space, camera: CameraAt, canvas: (f64, f64)) -> Lens {
    space.lens().map_or_else(
        || Lens::of(camera, canvas),
        |mm| Lens::own(mm, pivot, canvas),
    )
}

/// The mean of `points`.
fn middle_of(points: &[(f64, f64)]) -> (f64, f64) {
    let n = points.len() as f64;
    let sum = points
        .iter()
        .fold((0.0, 0.0), |sum, point| (sum.0 + point.0, sum.1 + point.1));
    (sum.0 / n, sum.1 / n)
}

/// The smallest box round `points` leaning `lean` radians clockwise on the
/// screen, its top left corner first.
fn leaning_box(points: &[(f64, f64)], lean: f64) -> [(f64, f64); 4] {
    let (sin, cos) = lean.sin_cos();
    let far = f64::INFINITY;
    let [low, high] = points
        .iter()
        .map(|&(x, y)| (x * cos + y * sin, y * cos - x * sin))
        .fold([(far, far), (-far, -far)], |[low, high], (x, y)| {
            [(low.0.min(x), low.1.min(y)), (high.0.max(x), high.1.max(y))]
        });
    [low, (high.0, low.1), high, (low.0, high.1)]
        .map(|(x, y)| (x * cos - y * sin, x * sin + y * cos))
}

/// The corners of the box `points` (in the camera's frame, a corner's place
/// in bits: 1 for its high x, 2 its high y, 4 its high z) ahead of the near
/// cut, and where its edges cross that.
fn cut_box(points: &[[f64; 3]; 8]) -> Vec<[f64; 3]> {
    let ahead = |q: &[f64; 3]| -q[2] - NEAR;
    let mut out: Vec<[f64; 3]> = points.iter().copied().filter(|q| ahead(q) >= 0.0).collect();
    for (at, a) in points.iter().enumerate() {
        for bit in [1, 2, 4] {
            if at & bit != 0 {
                continue;
            }
            let b = &points[at | bit];
            let (da, db) = (ahead(a), ahead(b));
            if (da >= 0.0) != (db >= 0.0) {
                let share = da / (da - db);
                out.push([0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * share));
            }
        }
    }
    out
}

/// The quad `points` (in the camera's frame) with what lies behind the
/// near cut taken off.
fn cut(points: &[[f64; 3]; 4]) -> Vec<[f64; 3]> {
    let ahead = |q: &[f64; 3]| -q[2] - NEAR;
    let mut out = Vec::with_capacity(5);
    for (i, a) in points.iter().enumerate() {
        let b = &points[(i + 1) % points.len()];
        let (da, db) = (ahead(a), ahead(b));
        if da >= 0.0 {
            out.push(*a);
        }
        if (da >= 0.0) != (db >= 0.0) {
            let share = da / (da - db);
            out.push([0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * share));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const CANVAS: (f64, f64) = (1920.0, 1080.0);

    /// A box 960 by 540 round the canvas middle, its pivot there.
    fn card(space: &Space, camera: CameraAt) -> Option<Seen> {
        Seen::of(
            [
                (480.0, 270.0),
                (1440.0, 270.0),
                (1440.0, 810.0),
                (480.0, 810.0),
            ],
            (960.0, 540.0),
            (960.0, 540.0),
            space,
            camera,
            CANVAS,
        )
    }

    fn space(z: f64, rotation_x: f64, rotation_y: f64) -> Space {
        Space {
            on: true,
            z,
            rotation_x,
            rotation_y,
            ..Space::default()
        }
    }

    fn near(a: (f64, f64), b: (f64, f64)) -> bool {
        (a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6
    }

    #[test]
    fn a_card_with_its_own_camera_has_the_same_box_wherever_it_sits() {
        let mut turned = space(0.0, 10.0, 40.0);
        turned.own_lens = 20.0;
        let boxed = |x: f64, y: f64| {
            let corners = [
                (-240.0, -90.0),
                (240.0, -90.0),
                (240.0, 90.0),
                (-240.0, 90.0),
            ]
            .map(|(dx, dy)| (x + dx, y + dy));
            let scene = CameraAt {
                x: 0.4,
                pan: 20.0,
                ..CameraAt::DEFAULT
            };
            Seen::of(corners, (x, y), (x, y), &turned, scene, CANVAS).expect("seen")
        };
        let (middle, corner) = (boxed(960.0, 540.0), boxed(1600.0, 200.0));
        assert!(near(middle.middle, (960.0, 540.0)));
        for (a, b) in middle.outline.iter().zip(&corner.outline) {
            assert!(near(*a, (b.0 - 640.0, b.1 + 340.0)), "{a:?} {b:?}");
        }
        // A press reads the point of the card under it.
        let flat = corner
            .flat(corner.corners.expect("ahead")[1])
            .expect("on it");
        assert!(near(flat, (1840.0, 110.0)), "{flat:?}");
    }

    #[test]
    fn a_card_that_hides_its_back_has_no_box_from_behind() {
        let mut away = space(0.0, 0.0, 150.0);
        assert!(card(&away, CameraAt::DEFAULT).is_some());
        away.hide_back = true;
        assert!(card(&away, CameraAt::DEFAULT).is_none());
        let mut facing = space(0.0, 20.0, 30.0);
        facing.hide_back = true;
        assert!(card(&facing, CameraAt::DEFAULT).is_some());
        // A camera that has gone round behind it sees its back.
        let behind = CameraAt {
            z: -2.0 * CAMERA_REACH,
            pan: 180.0,
            ..CameraAt::DEFAULT
        };
        let mut flat = space(0.0, 0.0, 0.0);
        flat.hide_back = true;
        assert!(card(&flat, behind).is_none());
    }

    #[test]
    fn a_card_turned_about_a_point_behind_it_is_seen_where_it_swings() {
        let mut round = space(0.5, 20.0, 60.0);
        round.pivot_z = -0.5;
        let swing = round.swing();
        let seen = card(&round, CameraAt::DEFAULT).unwrap();
        // The same card moved by the swing and turned about its own pivot.
        let (dx, dy) = (swing[0] * 960.0, -swing[1] * 960.0);
        let moved = |(x, y): (f64, f64)| (x + dx, y + dy);
        let placed = Seen::of(
            [
                (480.0, 270.0),
                (1440.0, 270.0),
                (1440.0, 810.0),
                (480.0, 810.0),
            ]
            .map(moved),
            moved((960.0, 540.0)),
            moved((960.0, 540.0)),
            &space(0.5 + swing[2], 20.0, 60.0),
            CameraAt::DEFAULT,
            CANVAS,
        )
        .unwrap();
        assert!(
            near(seen.middle, placed.middle),
            "{:?} {:?}",
            seen.middle,
            placed.middle
        );
        let (a, b) = (seen.corners.unwrap(), placed.corners.unwrap());
        assert!(a.iter().zip(b).all(|(a, b)| near(*a, b)), "{a:?} {b:?}");
    }

    /// Where the card turned by `space` draws flat point `point`: the top
    /// right corner of a card made with that corner there.
    fn drawn(space: &Space, point: (f64, f64)) -> (f64, f64) {
        let (mx, my) = (960.0, 540.0);
        let (dx, dy) = (point.0 - mx, point.1 - my);
        Seen::of(
            [
                (mx - dx, my + dy),
                point,
                (mx + dx, my - dy),
                (mx - dx, my - dy),
            ],
            (mx, my),
            (mx, my),
            space,
            CameraAt::DEFAULT,
            CANVAS,
        )
        .and_then(|seen| seen.corners)
        .expect("ahead")[1]
    }

    #[test]
    fn a_corner_and_the_knob_measure_in_the_cards_own_plane() {
        let turned = space(0.2, 20.0, 60.0);
        let seen = card(&turned, CameraAt::DEFAULT).unwrap();
        let corner = seen.corners.unwrap()[1];
        // The pointer on the drawn corner is the flat corner.
        let flat = seen.flat(corner).unwrap();
        assert!(near(flat, (1440.0, 270.0)), "{flat:?}");
        let stage = crate::StageBox {
            segment_id: "card".into(),
            center_x: 960.0,
            center_y: 540.0,
            width: 960.0,
            height: 540.0,
            turn: 0.0,
            seen: Some(seen),
        };
        // Dragged to where the corner of the card half again as big is
        // drawn: half again, though the screen distance says otherwise.
        let grown = drawn(&turned, (960.0 + 480.0 * 1.5, 540.0 - 270.0 * 1.5));
        let pinch = stage.pinch(corner, grown);
        assert!((pinch - 1.5).abs() < 1e-6, "{pinch}");
        let middle = stage.middle();
        let on_screen = (grown.0 - middle.0).hypot(grown.1 - middle.1)
            / (corner.0 - middle.0).hypot(corner.1 - middle.1);
        assert!((on_screen - 1.5).abs() > 0.01, "{on_screen}");
        // Dragged to where the corner turned 30 degrees clockwise in the
        // card's plane is drawn: 30 degrees.
        let (sin, cos) = 30.0_f64.to_radians().sin_cos();
        let (dx, dy) = (480.0, -270.0);
        let swung = drawn(
            &turned,
            (960.0 + dx * cos - dy * sin, 540.0 + dx * sin + dy * cos),
        );
        let twist = stage.twist(corner, swung);
        assert!((twist - 30.0).abs() < 1e-6, "{twist}");
        // Seen edge on, the screen measures instead.
        let edge = card(&space(0.0, 0.0, 90.0), CameraAt::DEFAULT).unwrap();
        assert_eq!(edge.flat((960.0, 540.0)), None);
    }

    #[test]
    fn the_default_camera_sees_the_canvas_plane_as_it_is() {
        let seen = card(&space(0.0, 0.0, 0.0), CameraAt::DEFAULT).unwrap();
        let corners = seen.corners.unwrap();
        assert!(near(corners[0], (480.0, 270.0)), "{corners:?}");
        assert!(near(corners[2], (1440.0, 810.0)), "{corners:?}");
        assert!(near(seen.middle, (960.0, 540.0)));
        assert!(seen.contains(500.0, 300.0) && !seen.contains(470.0, 300.0));
    }

    #[test]
    fn a_card_pushed_back_shrinks_toward_the_middle() {
        // Back as far again as the camera stands: half the size.
        let seen = card(&space(-CAMERA_REACH, 0.0, 0.0), CameraAt::DEFAULT).unwrap();
        let corners = seen.corners.unwrap();
        assert!(near(corners[0], (720.0, 405.0)), "{corners:?}");
        assert!(near(corners[2], (1200.0, 675.0)), "{corners:?}");
    }

    #[test]
    fn a_turned_card_draws_its_far_edge_shorter() {
        // A positive turn takes the right edge away.
        let seen = card(&space(0.0, 0.0, 40.0), CameraAt::DEFAULT).unwrap();
        let [tl, tr, br, bl] = seen.corners.unwrap();
        let left = bl.1 - tl.1;
        let right = br.1 - tr.1;
        assert!(right < left, "{left} {right}");
        // The middle stays put: it is the pivot.
        assert!(near(seen.middle, (960.0, 540.0)));
    }

    #[test]
    fn a_card_reaching_past_the_camera_is_cut_there() {
        // Laid flat and pulled toward the viewer, its near edge passes the
        // camera.
        let seen = card(&space(CAMERA_REACH - 0.2, 90.0, 0.0), CameraAt::DEFAULT).unwrap();
        assert!(seen.corners.is_none());
        assert!(seen.outline.len() >= 3);
        // All of it behind: nothing.
        assert!(card(&space(CAMERA_REACH + 1.0, 0.0, 0.0), CameraAt::DEFAULT).is_none());
    }

    #[test]
    fn a_drag_keeps_the_card_under_the_pointer() {
        let pushed = space(-CAMERA_REACH, 0.0, 0.0);
        let seen = card(&pushed, CameraAt::DEFAULT).unwrap();
        // Twice as far, so a pointer's pixel is two of the card's.
        let shift = seen.shift((960.0, 540.0), (1060.0, 490.0)).unwrap();
        assert!(near(shift, (200.0, -100.0)), "{shift:?}");
        // Moved that far flat, the card's middle is drawn at the pointer.
        let moved = Seen::of(
            [
                (680.0, 170.0),
                (1640.0, 170.0),
                (1640.0, 710.0),
                (680.0, 710.0),
            ],
            (1160.0, 440.0),
            (1160.0, 440.0),
            &pushed,
            CameraAt::DEFAULT,
            CANVAS,
        )
        .unwrap();
        assert!(near(moved.middle, (1060.0, 490.0)), "{:?}", moved.middle);
    }

    #[test]
    fn a_turned_camera_sees_the_card_off_to_one_side() {
        let camera = CameraAt {
            pan: 20.0,
            ..CameraAt::DEFAULT
        };
        let seen = card(&space(0.0, 0.0, 0.0), camera).unwrap();
        // Looking right, the card in front drifts left.
        assert!(seen.middle.0 < 960.0, "{:?}", seen.middle);
        // Seen edge on the plane has no drag.
        let side = CameraAt {
            pan: 90.0,
            ..CameraAt::DEFAULT
        };
        let lens = Lens::of(side, CANVAS);
        assert!(lens.ray((960.0, 540.0))[2].abs() < 1e-9);
    }
}
