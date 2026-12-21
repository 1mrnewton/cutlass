//! Small vectors and the shader's built-in functions, written to behave as
//! the shading language defines them (`fract` from `floor`, `sign` of zero
//! is zero, `round` to even, `clamp` that turns NaN into its low end).

use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

// The shader writes 3.14159265 and 6.2831853, the same f32 numbers.
pub(crate) const PI: f32 = std::f32::consts::PI;
pub(crate) const TAU: f32 = std::f32::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Vec2 {
    pub x: f32,
    pub y: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

pub(crate) const fn v2(x: f32, y: f32) -> Vec2 {
    Vec2 { x, y }
}

pub(crate) const fn v3(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3 { x, y, z }
}

pub(crate) const fn splat3(v: f32) -> Vec3 {
    Vec3 { x: v, y: v, z: v }
}

impl Vec2 {
    pub(crate) fn map(self, f: impl Fn(f32) -> f32) -> Self {
        v2(f(self.x), f(self.y))
    }
    pub(crate) fn floor(self) -> Self {
        self.map(f32::floor)
    }
    pub(crate) fn fract(self) -> Self {
        self.map(fract)
    }
    pub(crate) fn abs(self) -> Self {
        self.map(f32::abs)
    }
    pub(crate) fn max(self, v: f32) -> Self {
        self.map(|x| max(x, v))
    }
    pub(crate) fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y
    }
    pub(crate) fn length(self) -> f32 {
        self.dot(self).sqrt()
    }
}

impl Vec3 {
    pub(crate) fn map(self, f: impl Fn(f32) -> f32) -> Self {
        v3(f(self.x), f(self.y), f(self.z))
    }
}

macro_rules! ops {
    ($t:ident { $($f:ident),+ }) => {
        impl Add for $t {
            type Output = $t;
            fn add(self, o: $t) -> $t { $t { $($f: self.$f + o.$f),+ } }
        }
        impl Add<f32> for $t {
            type Output = $t;
            fn add(self, o: f32) -> $t { $t { $($f: self.$f + o),+ } }
        }
        impl Sub for $t {
            type Output = $t;
            fn sub(self, o: $t) -> $t { $t { $($f: self.$f - o.$f),+ } }
        }
        impl Sub<f32> for $t {
            type Output = $t;
            fn sub(self, o: f32) -> $t { $t { $($f: self.$f - o),+ } }
        }
        impl Mul for $t {
            type Output = $t;
            fn mul(self, o: $t) -> $t { $t { $($f: self.$f * o.$f),+ } }
        }
        impl Mul<f32> for $t {
            type Output = $t;
            fn mul(self, o: f32) -> $t { $t { $($f: self.$f * o),+ } }
        }
        impl Mul<$t> for f32 {
            type Output = $t;
            fn mul(self, o: $t) -> $t { $t { $($f: self * o.$f),+ } }
        }
        impl Sub<$t> for f32 {
            type Output = $t;
            fn sub(self, o: $t) -> $t { $t { $($f: self - o.$f),+ } }
        }
        impl Div for $t {
            type Output = $t;
            fn div(self, o: $t) -> $t { $t { $($f: self.$f / o.$f),+ } }
        }
        impl Div<f32> for $t {
            type Output = $t;
            fn div(self, o: f32) -> $t { $t { $($f: self.$f / o),+ } }
        }
        impl Neg for $t {
            type Output = $t;
            fn neg(self) -> $t { $t { $($f: -self.$f),+ } }
        }
        impl AddAssign for $t {
            fn add_assign(&mut self, o: $t) { *self = *self + o; }
        }
        impl SubAssign for $t {
            fn sub_assign(&mut self, o: $t) { *self = *self - o; }
        }
        impl MulAssign<f32> for $t {
            fn mul_assign(&mut self, o: f32) { *self = *self * o; }
        }
    };
}

ops!(Vec2 { x, y });
ops!(Vec3 { x, y, z });

/// `x - floor(x)`, so negative numbers wrap into 0..1 as on the GPU.
pub(crate) fn fract(x: f32) -> f32 {
    x - x.floor()
}

/// The larger of two; a NaN gives the other, as the GPU's `max` does.
pub(crate) fn max(a: f32, b: f32) -> f32 {
    a.max(b)
}

pub(crate) fn min(a: f32, b: f32) -> f32 {
    a.min(b)
}

pub(crate) fn clamp(x: f32, lo: f32, hi: f32) -> f32 {
    x.max(lo).min(hi)
}

pub(crate) fn mix(a: f32, b: f32, t: f32) -> f32 {
    a * (1.0 - t) + b * t
}

pub(crate) fn mix3(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    a * (1.0 - t) + b * t
}

pub(crate) fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(crate) fn step(edge: f32, x: f32) -> f32 {
    if edge <= x { 1.0 } else { 0.0 }
}

/// -1, 0 or 1; zero stays zero.
pub(crate) fn sign(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

pub(crate) fn dot2(v: Vec2) -> f32 {
    v.dot(v)
}

pub(crate) fn rot(p: Vec2, deg: f32) -> Vec2 {
    let a = deg.to_radians();
    let c = a.cos();
    let s = a.sin();
    v2(c * p.x - s * p.y, s * p.x + c * p.y)
}

/// `((i % n) + n) % n`, with the shading language's rule that a remainder
/// by zero is zero, so no input can panic.
pub(crate) fn wrap(i: i32, n: i32) -> i32 {
    let r = i.checked_rem(n).unwrap_or(0);
    r.wrapping_add(n).checked_rem(n).unwrap_or(0)
}

/// A float to a whole number, rounding toward zero and saturating, as the
/// GPU's `i32()` does.
pub(crate) fn int(x: f32) -> i32 {
    x as i32
}

pub(crate) fn hash21(p: Vec2) -> f32 {
    let q = (p * v2(123.34, 456.21)).fract();
    // The GPU fuses the dot product's last multiply and add; one bit decides
    // the hash, so this rounds the same way.
    let d = q.y.mul_add(q.y + 45.32, q.x * (q.x + 45.32));
    fract((q.x + d) * (q.y + d))
}
