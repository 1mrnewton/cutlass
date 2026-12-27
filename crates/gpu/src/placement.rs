//! Where a source lands on the canvas, as maps a GPU or CPU pass can apply.
//!
//! A canvas pixel center goes through three maps. Each result is floored to
//! a whole pixel and moved to that pixel's center before the next: canvas to
//! the placed picture, picture to the oriented source (a crop), and oriented
//! source to the stored picture (a quarter turn). A point outside the
//! picture or the oriented source is transparent.
//!
//! The first map is [`Projective`], so a flat picture can be seen at an
//! angle: tilted away, its far edge drawn smaller than its near one. A
//! picture laid flat on the canvas uses the affine case of it.

/// `(x, y)` to `(a*x + b*y + c, d*x + e*y + f)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine(pub [f64; 6]);

impl Affine {
    pub const IDENTITY: Self = Self([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);

    #[must_use]
    pub fn apply(self, x: f64, y: f64) -> (f64, f64) {
        let [a, b, c, d, e, f] = self.0;
        (a * x + b * y + c, d * x + e * y + f)
    }
}

/// `(x, y)` to `((a*x + b*y + c) / w, (d*x + e*y + f) / w)` with
/// `w = g*x + h*y + i`: the map from the canvas to a flat picture seen
/// through a camera.
///
/// A point where `w` is zero or less is on or behind the camera's plane and
/// has no picture point; it is drawn clear.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Projective(pub [f64; 9]);

impl Projective {
    pub const IDENTITY: Self = Self([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);

    /// The picture point for canvas point `(x, y)`, or nothing behind the
    /// camera.
    #[must_use]
    pub fn apply(self, x: f64, y: f64) -> Option<(f64, f64)> {
        let [a, b, c, d, e, f, g, h, i] = self.0;
        let w = g * x + h * y + i;
        if !(w.is_finite() && w > 0.0) {
            return None;
        }
        Some(((a * x + b * y + c) / w, (d * x + e * y + f) / w))
    }

    /// The same map read from a canvas `scale` times the size each way: a
    /// point `p` there is the point `p / scale` here.
    #[must_use]
    pub fn for_canvas_scale(self, scale: (f64, f64)) -> Self {
        let (sx, sy) = scale;
        let [a, b, c, d, e, f, g, h, i] = self.0;
        Self([a / sx, b / sy, c, d / sx, e / sy, f, g / sx, h / sy, i])
    }

    /// Picture pixels to one canvas pixel at canvas point `(x, y)`, along
    /// the picture axis that changes faster: more than 1 where the picture
    /// is drawn smaller, less where it is drawn larger. Under an angle it
    /// differs from point to point. Nothing behind the camera.
    #[must_use]
    pub fn step(self, x: f64, y: f64) -> Option<f64> {
        let ((ux, vx), (uy, vy)) = self.slopes(x, y)?;
        Some(ux.hypot(uy).max(vx.hypot(vy)))
    }

    /// How far the picture point moves at canvas point `(x, y)` for one
    /// canvas pixel right, then for one down. Nothing behind the camera.
    #[must_use]
    pub fn slopes(self, x: f64, y: f64) -> Option<((f64, f64), (f64, f64))> {
        let [a, b, c, d, e, f, g, h, i] = self.0;
        let w = g * x + h * y + i;
        if !(w.is_finite() && w > 0.0) {
            return None;
        }
        let u = (a * x + b * y + c) / w;
        let v = (d * x + e * y + f) / w;
        // d(u)/d(x) = (a - u g) / w, and so on.
        Some((
            ((a - u * g) / w, (d - v * g) / w),
            ((b - u * h) / w, (e - v * h) / w),
        ))
    }

    /// The map back, from where this one lands to where it starts, or
    /// nothing when it folds the plane onto a line. Where this map's
    /// divisor is positive the inverse's is too: a point in front of the
    /// camera maps back to one in front.
    #[must_use]
    pub fn inverse(self) -> Option<Self> {
        let [a, b, c, d, e, f, g, h, i] = self.0;
        let (ca, cb, cc) = (e * i - f * h, f * g - d * i, d * h - e * g);
        let det = a * ca + b * cb + c * cc;
        if !(det.is_finite() && det.abs() > f64::MIN_POSITIVE) {
            return None;
        }
        let inverse = Self([
            ca / det,
            (c * h - b * i) / det,
            (b * f - c * e) / det,
            cb / det,
            (a * i - c * g) / det,
            (c * d - a * f) / det,
            cc / det,
            (b * g - a * h) / det,
            (a * e - b * d) / det,
        ]);
        inverse
            .0
            .iter()
            .all(|value| value.is_finite())
            .then_some(inverse)
    }

    /// The affine map this is, when it does not divide.
    #[must_use]
    pub fn affine(self) -> Option<Affine> {
        let [a, b, c, d, e, f, g, h, i] = self.0;
        (g == 0.0 && h == 0.0 && i == 1.0).then_some(Affine([a, b, c, d, e, f]))
    }
}

impl From<Affine> for Projective {
    fn from(affine: Affine) -> Self {
        let [a, b, c, d, e, f] = affine.0;
        Self([a, b, c, d, e, f, 0.0, 0.0, 1.0])
    }
}

/// Where one source lands on the canvas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    /// Canvas pixel center to placed-picture pixels.
    pub to_picture: Projective,
    pub picture: (u32, u32),
    /// Placed-picture pixel center to oriented-source pixels.
    pub to_oriented: Affine,
    pub oriented: (u32, u32),
    /// Oriented-source pixel center to texture pixels.
    pub to_texture: Affine,
    /// Multiplies the premultiplied color, 0 to 1.
    pub opacity: f64,
}

impl Placement {
    /// A source the size of the canvas, pixel for pixel.
    #[must_use]
    pub const fn canvas(width: u32, height: u32) -> Self {
        Self {
            to_picture: Projective::IDENTITY,
            picture: (width, height),
            to_oriented: Affine::IDENTITY,
            oriented: (width, height),
            to_texture: Affine::IDENTITY,
            opacity: 1.0,
        }
    }

    /// The same place on the canvas for the same picture held in a texture
    /// `times` as many pixels each way.
    #[must_use]
    pub fn denser(self, times: (f64, f64)) -> Self {
        if times == (1.0, 1.0) {
            return self;
        }
        let (kx, ky) = times;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let edge = |edge: u32, k: f64| (f64::from(edge) * k).round().max(1.0) as u32;
        let size = |(width, height)| (edge(width, kx), edge(height, ky));
        // From denser pixels to denser pixels.
        let map = |Affine([a, b, c, d, e, f]): Affine| {
            Affine([a, b * kx / ky, c * kx, d * ky / kx, e, f * ky])
        };
        let [a, b, c, d, e, f, g, h, i] = self.to_picture.0;
        Self {
            to_picture: Projective([a * kx, b * kx, c * kx, d * ky, e * ky, f * ky, g, h, i]),
            picture: size(self.picture),
            to_oriented: map(self.to_oriented),
            oriented: size(self.oriented),
            to_texture: map(self.to_texture),
            opacity: self.opacity,
        }
    }
}

/// How many times its size each way a canvas `inner`, laid on one that is
/// itself drawn `scale` times its size, `shown` pixels wide and tall, is
/// worth drawing at: `scale`, short of more pixels than the whole picture
/// has, and never less than its own.
#[must_use]
pub fn grown_by(scale: f64, shown: (f64, f64), inner: (u32, u32)) -> f64 {
    let room = (shown.0 / f64::from(inner.0.max(1))).max(shown.1 / f64::from(inner.1.max(1)));
    scale.min(room).max(1.0)
}

#[cfg(test)]
mod tests {
    use super::{Affine, Placement, Projective, grown_by};

    /// A card turned 60 degrees about its vertical middle line, away from a
    /// camera 400 pixels in front of the canvas: canvas to picture.
    fn tilted() -> Projective {
        // Picture point (u, v) sits at x = cx + (u - cx) cos t, depth
        // z = (u - cx) sin t, and is seen at X = cx + f (x - cx) / (f + z),
        // Y = f v / (f + z). Inverted, with w = f cos - (X - cx) sin:
        // u = cx + f (X - cx) / w and v = f cos Y / w. Here cx = 50 and
        // f = 400.
        let (cos, sin, f, cx) = (0.5_f64, 3.0_f64.sqrt() / 2.0, 400.0, 50.0);
        Projective([
            f - cx * sin,
            0.0,
            cx * f * cos + cx * cx * sin - cx * f,
            0.0,
            f * cos,
            0.0,
            -sin,
            0.0,
            f * cos + cx * sin,
        ])
    }

    #[test]
    fn an_affine_map_reads_the_same_as_projective() {
        let affine = Affine([0.8, -0.3, 12.0, 0.25, 1.1, -4.0]);
        let projective = Projective::from(affine);
        for (x, y) in [(0.5, 0.5), (17.5, 3.5), (-40.0, 900.25)] {
            let (u, v) = affine.apply(x, y);
            assert_eq!(projective.apply(x, y), Some((u, v)));
        }
        assert_eq!(projective.affine(), Some(affine));
        assert_eq!(tilted().affine(), None);
    }

    #[test]
    fn the_step_of_an_affine_map_is_its_longer_row() {
        let projective = Projective::from(Affine([0.5, 0.0, 3.0, 0.0, 2.0, 1.0]));
        assert_eq!(projective.step(10.0, 20.0), Some(2.0));
        assert_eq!(projective.step(-300.0, 7.0), Some(2.0));
    }

    #[test]
    fn a_tilted_card_is_read_coarser_toward_its_far_edge() {
        let map = tilted();
        // The pivot line stays where it is.
        let (u, _) = map.apply(50.0, 10.0).expect("in front");
        assert!((u - 50.0).abs() < 1e-9, "{u}");
        // The near (left) half is drawn larger than the far (right) half.
        let near = map.step(20.0, 10.0).expect("near");
        let far = map.step(80.0, 10.0).expect("far");
        assert!(far > near, "{near} {far}");
        // The step is the picture's rate of change: a finite difference.
        let k = 1e-5;
        for (x, y) in [(20.0, 10.0), (80.0, 40.0)] {
            let (u0, v0) = map.apply(x, y).expect("in front");
            let (ux, vx) = map.apply(x + k, y).expect("in front");
            let (uy, vy) = map.apply(x, y + k).expect("in front");
            let du = ((ux - u0) / k).hypot((uy - u0) / k);
            let dv = ((vx - v0) / k).hypot((vy - v0) / k);
            let step = map.step(x, y).expect("step");
            assert!((du.max(dv) - step).abs() < 1e-3, "{du} {dv} {step}");
        }
    }

    #[test]
    fn a_point_behind_the_camera_has_no_picture_point() {
        let map = tilted();
        // w = (f cos + cx sin) - sin X: zero where the turned card's far
        // side reaches the camera's plane, and less past it.
        let [.., g, _, i] = map.0;
        let edge = -i / g;
        assert_eq!(map.apply(edge, 0.0), None);
        assert_eq!(map.apply(edge + 1.0, 0.0), None);
        assert_eq!(map.step(edge + 1.0, 0.0), None);
        assert!(map.apply(edge - 1.0, 0.0).is_some());
        let broken = Projective([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, f64::NAN]);
        assert_eq!(broken.apply(1.0, 1.0), None);
    }

    #[test]
    fn the_inverse_maps_back_and_keeps_front_and_behind() {
        let map = tilted();
        let back = map.inverse().expect("inverse");
        for (x, y) in [(20.0, 10.0), (80.0, -40.0), (50.0, 0.0)] {
            let (u, v) = map.apply(x, y).expect("in front");
            let (bx, by) = back.apply(u, v).expect("in front, back");
            assert!((bx - x).abs() < 1e-9 && (by - y).abs() < 1e-9, "{bx} {by}");
        }
        // Twice is the map again.
        let again = back.inverse().expect("again");
        for (got, want) in again.0.iter().zip(map.0) {
            assert!(
                (got - want).abs() < 1e-9 * want.abs().max(1.0),
                "{got} {want}"
            );
        }
        // A map that folds the plane has none.
        assert_eq!(
            Projective([1.0, 2.0, 0.0, 2.0, 4.0, 0.0, 0.0, 0.0, 1.0]).inverse(),
            None
        );
        assert_eq!(Projective([f64::NAN; 9]).inverse(), None);
    }

    #[test]
    fn the_slopes_are_how_the_picture_point_moves() {
        let map = tilted();
        let k = 1e-6;
        let (x, y) = (70.0, 25.0);
        let (u0, v0) = map.apply(x, y).expect("here");
        let (ux, vx) = map.apply(x + k, y).expect("right");
        let (uy, vy) = map.apply(x, y + k).expect("down");
        let ((au, av), (du, dv)) = map.slopes(x, y).expect("slopes");
        for (got, want) in [(au, ux - u0), (av, vx - v0), (du, uy - u0), (dv, vy - v0)] {
            assert!((got - want / k).abs() < 1e-3, "{got} {}", want / k);
        }
    }

    #[test]
    fn a_denser_picture_sits_where_it_did() {
        let placement = Placement {
            to_picture: tilted(),
            picture: (100, 60),
            // A quarter turn and a crop.
            to_oriented: Affine([0.0, 1.0, 5.0, -1.0, 0.0, 90.0]),
            oriented: (70, 110),
            to_texture: Affine([1.0, 0.0, 2.0, 0.0, 1.0, 3.0]),
            opacity: 0.5,
        };
        let (kx, ky) = (3.0, 2.0);
        let dense = placement.denser((kx, ky));
        assert_eq!((dense.picture, dense.oriented), ((300, 120), (210, 220)));
        assert_eq!(dense.opacity, 0.5);
        let at = |placement: Placement, x: f64, y: f64| {
            let (u, v) = placement.to_picture.apply(x, y).expect("in front");
            let (u, v) = placement.to_oriented.apply(u, v);
            placement.to_texture.apply(u, v)
        };
        for (x, y) in [(10.0, 4.0), (60.0, 31.5)] {
            let ((u, v), (du, dv)) = (at(placement, x, y), at(dense, x, y));
            assert!((du - u * kx).abs() < 1e-9 && (dv - v * ky).abs() < 1e-9);
        }
        assert_eq!(placement.denser((1.0, 1.0)), placement);
    }

    #[test]
    fn a_canvas_inside_grows_as_far_as_the_whole_picture_has_pixels() {
        let shown = (3840.0, 2160.0);
        assert_eq!(grown_by(2.0, shown, (1920, 1080)), 2.0);
        assert_eq!(grown_by(2.0, shown, (1280, 720)), 2.0);
        assert_eq!(grown_by(2.0, shown, (2560, 1440)), 1.5);
        assert_eq!(grown_by(2.0, shown, (7680, 4320)), 1.0);
        assert_eq!(grown_by(1.0, (1920.0, 1080.0), (640, 360)), 1.0);
        assert_eq!(grown_by(0.5, (960.0, 540.0), (640, 360)), 1.0);
    }

    #[test]
    fn a_smaller_canvas_reads_the_same_picture_points() {
        let map = tilted();
        let half = map.for_canvas_scale((0.5, 0.25));
        for (x, y) in [(10.0, 4.0), (30.0, 9.5)] {
            let (u, v) = half.apply(x, y).expect("half");
            let (eu, ev) = map.apply(x / 0.5, y / 0.25).expect("full");
            assert!((u - eu).abs() < 1e-9 && (v - ev).abs() < 1e-9);
        }
    }
}
