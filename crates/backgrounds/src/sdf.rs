//! Signed distances to shapes: negative inside, positive outside.

#![allow(clippy::excessive_precision, clippy::unreadable_literal)]

use crate::math::{PI, TAU, Vec2, clamp, dot2, fract, max, min, mix, sign, v2};

pub(crate) fn sd_box(p: Vec2, b: Vec2) -> f32 {
    let d = p.abs() - b;
    d.max(0.0).length() + min(max(d.x, d.y), 0.0)
}

pub(crate) fn sd_tri(p0: Vec2, r: f32) -> f32 {
    let k = 3.0_f32.sqrt();
    let mut p = p0;
    p.x = p.x.abs() - r;
    p.y += r / k;
    if p.x + k * p.y > 0.0 {
        p = v2(p.x - k * p.y, -k * p.x - p.y) / 2.0;
    }
    p.x -= clamp(p.x, -2.0 * r, 0.0);
    -p.length() * sign(p.y)
}

pub(crate) fn sd_segment(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(pa.dot(ba) / ba.dot(ba), 0.0, 1.0);
    (pa - ba * h).length()
}

pub(crate) fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    mix(b, a, h) - k * h * (1.0 - h)
}

/// The point folded into one of `n` equal slices round the middle.
pub(crate) fn polar(p: Vec2, n: f32) -> Vec2 {
    let sector = TAU / n;
    let a = p.y.atan2(p.x);
    let a2 = (fract(a / sector + 0.5) - 0.5) * sector;
    p.length() * v2(a2.cos(), a2.sin())
}

pub(crate) fn sd_hex(p0: Vec2, r: f32) -> f32 {
    let (kx, ky, kz) = (-0.866025404_f32, 0.5_f32, 0.577350269_f32);
    let kxy = v2(kx, ky);
    let mut q = p0.abs();
    q -= 2.0 * min(kxy.dot(q), 0.0) * kxy;
    q -= v2(clamp(q.x, -kz * r, kz * r), r);
    q.length() * sign(q.y)
}

pub(crate) fn sd_star5(p0: Vec2, r: f32, rf: f32) -> f32 {
    let k1 = v2(0.809016994375, -0.587785252292);
    let k2 = v2(-k1.x, k1.y);
    let mut p = p0;
    p.x = p.x.abs();
    p -= 2.0 * max(k1.dot(p), 0.0) * k1;
    p -= 2.0 * max(k2.dot(p), 0.0) * k2;
    p.x = p.x.abs();
    p.y -= r;
    let ba = rf * v2(-k1.y, k1.x) - v2(0.0, 1.0);
    let h = clamp(p.dot(ba) / ba.dot(ba), 0.0, r);
    (p - ba * h).length() * sign(p.y * ba.x - p.x * ba.y)
}

/// A star of `n` points; `m` from 2 (thin points) to `n` (a polygon).
pub(crate) fn sd_star(p0: Vec2, r: f32, n: f32, m: f32) -> f32 {
    let an = PI / n;
    let en = PI / m;
    let acs = v2(an.cos(), an.sin());
    let ecs = v2(en.cos(), en.sin());
    let a = p0.x.atan2(p0.y);
    let bn = a - 2.0 * an * (a / (2.0 * an)).floor() - an;
    let mut p = p0.length() * v2(bn.cos(), bn.sin().abs());
    p -= r * acs;
    p += ecs * clamp(-p.dot(ecs), 0.0, r * acs.y / ecs.y);
    p.length() * sign(p.x)
}

pub(crate) fn sd_heart(p0: Vec2) -> f32 {
    let p = v2(p0.x.abs(), p0.y);
    if p.y + p.x > 1.0 {
        return dot2(p - v2(0.25, 0.75)).sqrt() - 2.0_f32.sqrt() / 4.0;
    }
    min(dot2(p - v2(0.0, 1.0)), dot2(p - 0.5 * max(p.x + p.y, 0.0))).sqrt() * sign(p.x - p.y)
}

pub(crate) fn sd_vesica(p0: Vec2, r: f32, d: f32) -> f32 {
    let p = p0.abs();
    let b = (r * r - d * d).sqrt();
    if (p.y - b) * d > p.x * b {
        return (p - v2(0.0, b)).length();
    }
    (p - v2(-d, 0.0)).length() - r
}
