//! The plainer patterns: gradients, pools, stripes, weaves, rays, scales,
//! dots, paper, shapes, foil, blocks, halftone, sky and grid paper.

use crate::color::from_oklab;
use crate::color::oklab;
use crate::ctx::{Ctx, band, mixo, screen};
use crate::math::{
    PI, TAU, Vec2, Vec3, clamp, fract, hash21, int, max, min, mix, mix3, rot, smoothstep, splat3,
    step, v2, v3, wrap,
};
use crate::sdf::{sd_box, sd_segment, sd_tri};

// MARK: 0 Gradient
// a.x angle, a.y 0 linear 1 radial 2 sweep, a.zw middle; b.x wobble.
pub(crate) fn gradient(u: &Ctx, p: Vec2) -> Vec3 {
    let q = p + (v2(u.fbm(p * 2.5 + 3.0), u.fbm(p * 2.5 + 11.0)) - 0.5) * u.b[0];
    let mode = int(u.a[1]);
    let middle = v2(u.a[2], u.a[3]);
    let t = if mode == 0 {
        let a = u.a[0].to_radians();
        let d = v2(a.cos(), a.sin());
        let e = 0.5 * (d.x.abs() * u.aspect() + d.y.abs());
        q.dot(d) / (2.0 * e) + 0.5
    } else if mode == 1 {
        (q - middle).length() / (0.5 * v2(u.aspect(), 1.0).length())
    } else {
        let s = q - middle;
        let t = fract(s.y.atan2(s.x) / TAU + u.a[0] / 360.0);
        1.0 - (t * 2.0 - 1.0).abs()
    };
    u.ramp(t)
}

// MARK: 1 Mesh
// Soft pools of colour around points the seed scatters. a.x pool size,
// a.y how much the first colour fills between them; b.x wobble.
pub(crate) fn mesh(u: &Ctx, p: Vec2) -> Vec3 {
    let w = v2(u.fbm(p * 1.6 + 2.0), u.fbm(p * 1.6 + v2(5.2, 1.3))) - 0.5;
    let q = p + w * u.b[0];
    let mut acc = oklab(u.col(0)) * u.a[1];
    let mut total = u.a[1];
    for i in 1..u.count() {
        let c = (mesh_point(u, i as f32) - 0.5) * v2(u.aspect(), 1.0) * 1.05;
        let d = (q - c).length();
        let k = (-d * d / (2.0 * u.a[0] * u.a[0])).exp();
        acc += oklab(u.col(i)) * k;
        total += k;
    }
    from_oklab(acc / total)
}

/// `hash22(vec2(i * 3.1, 1.7))`, rounded in the GPU's order (its compiler
/// fuses the multiplies and adds `1.7 + 5.7` ahead of time).
fn mesh_point(u: &Ctx, i: f32) -> Vec2 {
    let o = u.off();
    let h = hash21(v2(i.mul_add(3.1, o.x), 1.7 + o.y));
    let x = h.mul_add(17.0, i.mul_add(3.1, 3.1 + o.x));
    v2(h, hash21(v2(x, 7.4 + o.y)))
}

// MARK: 2 Stripes
// a.x angle, a.y width, a.z softness, a.w wave height; b.x waves across.
pub(crate) fn stripes(u: &Ctx, p: Vec2) -> Vec3 {
    let a = u.a[0].to_radians();
    let d = v2(a.cos(), a.sin());
    let side = v2(-d.y, d.x);
    let s = p.dot(d) + u.a[3] * (p.dot(side) * u.b[0] * TAU + u.seed).sin();
    let x = s / u.a[1];
    let i = int(x.floor());
    let n = u.count();
    let soft = max(u.a[2], u.px() * 1.2 / u.a[1]);
    let t = smoothstep(1.0 - soft, 1.0, fract(x));
    mixo(u.col(wrap(i, n)), u.col(wrap(i.wrapping_add(1), n)), t)
}

// MARK: 3 Gingham and plaid
// a.x repeat, a.y 0 gingham 1 plaid, a.z threads per repeat.
fn sett(u: &Ctx, x: f32, w: f32) -> Vec3 {
    let mut c = u.col(0);
    c = mix3(c, u.col(1), band(x, 0.05, 0.40, w));
    c = mix3(c, u.col(2), band(x, 0.20, 0.25, w));
    c = mix3(c, u.col(3), band(x, 0.62, 0.645, w));
    c = mix3(c, u.col(2), band(x, 0.80, 0.815, w));
    c
}

pub(crate) fn plaid(u: &Ctx, p: Vec2) -> Vec3 {
    let q = p / u.a[0];
    let w = u.px() / u.a[0];
    let weave = 0.5 + 0.5 * ((q.x + q.y) * u.a[2] * TAU).sin();
    if u.a[1] < 0.5 {
        let bx = band(fract(q.x), 0.25, 0.75, w);
        let by = band(fract(q.y), 0.25, 0.75, w);
        let mut c = mix3(u.col(0), u.col(1), clamp(bx + by, 0.0, 1.0));
        c = mix3(c, u.col(2), bx * by);
        return c * (0.97 + 0.03 * weave);
    }
    let h = sett(u, fract(q.y), w);
    let v = sett(u, fract(q.x), w);
    let even = mixo(h, v, 0.5);
    mix3(even, mix3(h, v, weave), 0.35)
}

// MARK: 4 Argyle
// a.x diamond width, a.y how much taller, a.z line width.
pub(crate) fn argyle(u: &Ctx, p: Vec2) -> Vec3 {
    let mut q = p / u.a[0];
    q.y /= u.a[1];
    let r = rot(q, 45.0) * std::f32::consts::SQRT_2;
    let cell = r.floor();
    let f = r.fract();
    let w = u.px() / u.a[0] * std::f32::consts::SQRT_2;
    let edge = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
    let odd = wrap(int(cell.x + cell.y), 2);
    let other = 1 - odd;
    let mut c = mix3(
        u.col(other),
        u.col(odd),
        smoothstep(0.0, w, edge) * 0.5 + 0.5,
    );
    let dash_a = step(0.5, fract(r.y * 3.0 + 0.25));
    let dash_b = step(0.5, fract(r.x * 3.0 + 0.25));
    let la = 1.0 - smoothstep(u.a[2], u.a[2] + w, (f.x - 0.5).abs());
    let lb = 1.0 - smoothstep(u.a[2], u.a[2] + w, (f.y - 0.5).abs());
    c = mix3(c, u.col(2), max(la * dash_a, lb * dash_b));
    c
}

// MARK: 5 Rays
// a.x rays, a.y turn, a.z glow size, a.w edge shade; b.xy middle.
pub(crate) fn rays(u: &Ctx, p: Vec2) -> Vec3 {
    let q = p - v2(u.b[0], u.b[1]);
    let r = q.length();
    let s = (q.y.atan2(q.x) / TAU + u.a[1] / 360.0) * u.a[0];
    let w = u.px() / max(r, 0.0001) * u.a[0] / TAU;
    let v = smoothstep(-w * PI, w * PI, (PI * s).sin());
    let mut c = mixo(u.col(1), u.col(0), v);
    let g = (-r * r / (2.0 * u.a[2] * u.a[2])).exp();
    c = mixo(c, u.col(2), g);
    c * (1.0 - u.a[3] * smoothstep(0.25, 1.0, r))
}

// MARK: 6 Wave scales
// a.x scale width, a.y rings, a.z line width.
pub(crate) fn scales(u: &Ctx, p: Vec2) -> Vec3 {
    let q = p / u.a[0];
    let jq = int((q.y / 0.25).floor());
    let mut best = 0.0;
    // The lowest row is in front, so the first circle found from below wins.
    for j in jq.saturating_sub(2)..=jq.saturating_add(3) {
        let odd = wrap(j, 2) as f32;
        let cy = j as f32 * 0.25;
        let cx = (q.x - 0.5 * odd).round_ties_even() + 0.5 * odd;
        let d = (q - v2(cx, cy)).length();
        if d < 0.5 {
            best = d;
            break;
        }
    }
    let ring = best / 0.5 * u.a[1];
    let f = fract(ring);
    let w = u.px() / u.a[0] / 0.5 * u.a[1];
    let line = 1.0 - smoothstep(u.a[2], u.a[2] + w, min(f, 1.0 - f));
    let fill = if wrap(int(ring.floor()), 2) == 1 {
        u.col(2)
    } else {
        u.col(0)
    };
    mix3(fill, u.col(1), line)
}

// MARK: 7 Dots
// a.y 0 polka 1 confetti 2 bokeh 3 night sky; a.x size, a.z amount.
fn polka(u: &Ctx, p: Vec2) -> Vec3 {
    let q = p / u.a[0];
    let g1 = q.fract() - 0.5;
    let g2 = (q + 0.5).fract() - 0.5;
    let d = (min(g1.length(), g2.length()) - u.a[2]) * u.a[0];
    mix3(u.col(0), u.col(1), u.cover(d))
}

fn confetti(u: &Ctx, p: Vec2) -> Vec3 {
    let mut c = u.col(0);
    let n = u.count();
    for layer in 0..3 {
        let lf = layer as f32;
        let sc = u.a[0] * (1.0 + lf * 0.37);
        let q = p / sc + v2(lf * 7.1, lf * 3.3);
        let cell = q.floor();
        for y in -1..=1 {
            for x in -1..=1 {
                let id = cell + v2(x as f32, y as f32) + lf * 31.0;
                if u.hk(id, 1.7) > u.a[2] {
                    continue;
                }
                let h = u.hash22(id);
                let centre = id - lf * 31.0 + 0.5 + (h - 0.5) * 0.6;
                let l = rot(q - centre, u.hk(id, 3.3) * 360.0);
                let size = mix(0.07, 0.16, u.hk(id, 5.9));
                let kind = int(u.hk(id, 8.1) * 3.0);
                let mut d = l.length() - size;
                if kind == 1 {
                    d = sd_segment(l, v2(-size * 1.4, 0.0), v2(size * 1.4, 0.0)) - size * 0.38;
                } else if kind == 2 {
                    d = sd_tri(l, size * 1.1);
                }
                let k = 1 + int(u.hk(id, 6.7) * (n - 1) as f32);
                c = mix3(c, u.col(k), u.cover(d * sc));
            }
        }
    }
    c
}

fn bokeh(u: &Ctx, p: Vec2) -> Vec3 {
    let t = u.fbm(p * 1.2 + 4.0);
    let mut c = mixo(u.col(0), u.col(1), smoothstep(0.25, 0.85, t + p.y * 0.4));
    let n = u.count();
    for layer in 0..4 {
        let lf = layer as f32;
        let sc = u.a[0] * (1.7 - lf * 0.32);
        let blur = 0.35 - lf * 0.08;
        let q = p / sc + v2(lf * 5.3, lf * 2.9);
        let cell = q.floor();
        for y in -1..=1 {
            for x in -1..=1 {
                let id = cell + v2(x as f32, y as f32);
                let key = id + lf * 47.0;
                if u.hk(key, 1.3) > u.a[2] {
                    continue;
                }
                let centre = id + 0.5 + (u.hash22(key) - 0.5) * 0.8;
                let radius = mix(0.18, 0.5, u.hk(key, 2.7));
                let d = (q - centre).length() / radius;
                let disc = 1.0 - smoothstep(1.0 - blur, 1.0, d);
                let rim = smoothstep(0.7, 0.96, d) * disc * 0.35;
                let alpha = (disc * 0.42 + rim) * mix(0.45, 1.0, u.hk(key, 4.1));
                let k = 2 + int(u.hk(key, 6.1) * (n - 2).max(1) as f32);
                c = screen(c, u.col(k) * alpha);
            }
        }
    }
    c
}

fn night(u: &Ctx, p: Vec2) -> Vec3 {
    let mut c = mixo(u.col(1), u.col(0), smoothstep(-0.6, 0.6, p.y));
    let neb = u.fbm(p * 2.2 + v2(u.fbm(p * 1.3), 0.0) * 1.5);
    c = screen(c, u.col(1) * smoothstep(0.45, 0.85, neb) * 0.5);
    // Many small stars, a few bright.
    let s = u.a[0];
    let q = p / s;
    let cell = q.floor();
    let centre = cell + 0.5 + (u.hash22(cell) - 0.5) * 0.7;
    let b = u.hk(cell, 1.9).powf(7.0);
    let d = (q - centre).length() * s;
    let star = (1.0 - smoothstep(0.0, u.px() * (0.8 + 2.2 * b), d)) * (0.25 + b);
    c = screen(c, u.col(2) * star);
    // Sparkles: a cross of light with a soft glow.
    let s2 = u.a[2];
    let q2 = p / s2;
    let cell2 = q2.floor();
    if u.hk(cell2, 7.7) < 0.35 {
        let centre2 = cell2 + 0.5 + (u.hash22k(cell2, 3.1) - 0.5) * 0.5;
        let l = (q2 - centre2) * s2;
        let size = s2 * mix(0.12, 0.3, u.hk(cell2, 5.5));
        let w = u.px() * 0.9;
        let cross = (-l.x.abs() / w).exp() * (-l.y.abs() / size * 3.0).exp()
            + (-l.y.abs() / w).exp() * (-l.x.abs() / size * 3.0).exp();
        let glow = (-l.length() / size * 6.0).exp();
        c = screen(c, u.col(3) * clamp(cross + glow * 0.6, 0.0, 1.0));
    }
    c
}

pub(crate) fn dots(u: &Ctx, p: Vec2) -> Vec3 {
    match int(u.a[1]) {
        0 => polka(u, p),
        1 => confetti(u, p),
        2 => bokeh(u, p),
        _ => night(u, p),
    }
}

// MARK: 8 Paper
// a.x mottle, a.y flecks, a.z edge shade.
pub(crate) fn paper(u: &Ctx, p: Vec2) -> Vec3 {
    let mut c = u.col(0);
    let m = u.fbm(p * 4.0) - 0.5;
    let m2 = u.fbm(p * 19.0 + 3.0) - 0.5;
    c *= 1.0 + m * u.a[0] + m2 * u.a[0] * 0.5;
    let fib = u.noise(rot(p, 28.0) * v2(30.0, 90.0))
        + u.noise(rot(p, -50.0) * v2(30.0, 90.0) + 7.0)
        - 1.0;
    c *= 1.0 + fib * u.a[0] * 0.12;
    let fl = u.hseed((p * 260.0).floor() + 0.5);
    if fl > 1.0 - u.a[1] {
        c = mix3(c, u.col(1), 0.45);
    }
    let r = (p * v2(1.0 / u.aspect(), 1.0)).length() * 1.25;
    mix3(c, u.col(1), u.a[2] * smoothstep(0.35, 0.9, r))
}

// MARK: 9 Shapes
// a.x cell, a.y how many cells stay empty, a.z stroke.
pub(crate) fn shapes(u: &Ctx, p: Vec2) -> Vec3 {
    let mut c = u.col(0);
    let n = u.count();
    let s = u.a[0];
    let q = p / s;
    let cell = q.floor();
    for y in -1..=1 {
        for x in -1..=1 {
            let id = cell + v2(x as f32, y as f32);
            if u.hkc(id, 1.3, 0.7) < u.a[1] {
                continue;
            }
            let centre = id + 0.5 + (u.hash22(id) - 0.5) * 0.4;
            let l = rot(q - centre, u.hkc(id, 2.9, 1.1) * 360.0);
            let kind = int(u.hkc(id, 4.3, 2.2) * 6.0);
            let size = 0.2 + 0.1 * u.hk(id, 5.1);
            let t = u.a[2];
            let d = match kind {
                0 => (l.length() - size).abs() - t,
                1 => l.length() - size * 0.55,
                2 => sd_tri(l, size).abs() - t,
                3 => {
                    // A squiggle: a stroke along a sine.
                    let len = size * 1.5;
                    let amp = size * 0.32;
                    let k = PI * 3.0 / len;
                    let wave = amp * (l.x * k).sin();
                    let slope = amp * k * (l.x * k).cos();
                    let d = (l.y - wave).abs() / (1.0 + slope * slope).sqrt() - t;
                    max(d, l.x.abs() - len)
                }
                4 => min(sd_box(l, v2(size, t * 1.3)), sd_box(l, v2(t * 1.3, size))),
                _ => max(l.length() - size * 0.8, -l.y),
            };
            let k = 1 + int(u.hk(id, 6.7) * (n - 1) as f32);
            c = mix3(c, u.col(k), u.cover(d * s));
        }
    }
    c
}

// MARK: 10 Foil
// a.x swirl size, a.y swirl strength, a.z pastel, a.w darkness.
pub(crate) fn foil(u: &Ctx, p: Vec2) -> Vec3 {
    let w = v2(u.fbm(p * 2.0), u.fbm(p * 2.0 + 4.0));
    let t = u.fbm(p * u.a[0] + w * 2.0) * u.a[1] + p.dot(v2(0.6, 0.4)) * 0.8;
    let phase = v3(0.0, 0.25, 0.5);
    let mut c = splat3(0.62) + splat3(0.38) * (TAU * (splat3(t) + phase)).map(f32::cos);
    c = mix3(c, splat3(1.0), u.a[2]);
    // A broad soft sheen across the foil, not a sharp streak.
    let sheen = max(0.0, ((p.x * 0.8 + p.y) * 2.5 + u.fbm(p * 1.5) * 2.0).sin()).powf(4.0);
    c = c + sheen * 0.12;
    mix3(c, c * u.col(0), u.a[3])
}

// MARK: 11 Blocks
// a.x blocks down the short side, a.y 0 random colours 1 in turn.
pub(crate) fn blocks(u: &Ctx, p: Vec2) -> Vec3 {
    let q = p * u.a[0] + 0.5 * u.a[0];
    let id = q.floor();
    let n = u.count();
    let mut k = int(u.hseed(id) * n as f32);
    if u.a[1] > 0.5 {
        k = wrap(int(id.x + id.y * 2.0), n);
    }
    let m = u.fbm(p * 6.0) - 0.5;
    u.col(k) * (1.0 + m * 0.06)
}

// MARK: 12 Halftone
// a.x cell, a.y smallest dot, a.z angle the dots grow along.
pub(crate) fn halftone(u: &Ctx, p: Vec2) -> Vec3 {
    let s = u.a[0];
    let q = rot(p, 45.0) / s;
    let middle = rot((q.floor() + 0.5) * s, -45.0);
    let a = u.a[2].to_radians();
    let d = v2(a.cos(), a.sin());
    let e = 0.5 * (d.x.abs() * u.aspect() + d.y.abs());
    let t = clamp(middle.dot(d) / (2.0 * e) + 0.5, 0.0, 1.0);
    let r = mix(u.a[1], 0.62, t * t);
    let dist = ((q.fract() - 0.5).length() - r) * s;
    mix3(u.col(0), u.col(1), u.cover(dist))
}

// MARK: 14 Sky
// colours: top, bottom, lit cloud, shaded cloud.
// a.x cloud size, a.y how cloudy (lower is more), a.z clouds kept low.
pub(crate) fn sky(u: &Ctx, p: Vec2) -> Vec3 {
    let c = mixo(u.col(1), u.col(0), smoothstep(-0.5, 0.5, p.y));
    let q = p * v2(1.0, 2.0) * u.a[0];
    let w = u.fbm(q * 0.7 + 3.0);
    let n = u.fbm(q + w * 1.6);
    let lower = u.fbm(q + w * 1.6 + v2(0.0, -0.09));
    let mut cl = smoothstep(u.a[1], u.a[1] + 0.12, n);
    cl *= 1.0 - u.a[2] * smoothstep(-0.1, 0.45, p.y);
    let lit = clamp((n - lower) * 9.0 + 0.5, 0.0, 1.0);
    let cloud = mixo(u.col(3), u.col(2), lit);
    mixo(c, cloud, cl * 0.95)
}

// MARK: 15 Grid paper
// a.x square, a.y squares between heavy lines.
pub(crate) fn grid(u: &Ctx, p: Vec2) -> Vec3 {
    let mut c = u.col(0) * (1.0 + (u.fbm(p * 5.0) - 0.5) * 0.04);
    let s = u.a[0];
    let g = ((p / s + 0.5).fract() - 0.5).abs() * s;
    let minor = u.cover(min(g.x, g.y) - u.px() * 0.6);
    let big = s * u.a[1];
    let gb = ((p / big + 0.5).fract() - 0.5).abs() * big;
    let major = u.cover(min(gb.x, gb.y) - u.px() * 1.1);
    c = mix3(c, u.col(1), minor);
    mix3(c, u.col(2), major)
}
