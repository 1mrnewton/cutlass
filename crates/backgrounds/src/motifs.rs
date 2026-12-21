//! MARK: 13 Motifs
//! Shapes and small drawings set out by a layout. Every size here is in the
//! shorter side's units, so `cover` gives smooth edges.
//! a.x cell, a.y layout (0 scatter, 1 frame, 2 corners, 3 bands, 4 grid,
//! 5 peek), a.z stroke (of a cell), a.w how full; b.x set, b.y style
//! (0 flat, 1 sticker).

use crate::ctx::Ctx;
use crate::math::{Vec2, Vec3, int, max, min, mix3, rot, smoothstep, splat3, v2, v3, wrap};
use crate::sdf::{
    polar, sd_box, sd_heart, sd_hex, sd_segment, sd_star, sd_star5, sd_tri, sd_vesica, smin,
};

/// A drawing so far: its colour, how much of the pixel it covers and its
/// outline's distance.
#[derive(Clone, Copy)]
struct M {
    col: Vec3,
    a: f32,
    d: f32,
}

const WHITE: Vec3 = v3(0.98, 0.97, 0.95);
const COCOA: Vec3 = v3(0.23, 0.14, 0.08);
const BLUSH: Vec3 = v3(1.0, 0.55, 0.62);

fn base(u: &Ctx, c: Vec3, d: f32) -> M {
    M {
        col: c,
        a: u.cover(d),
        d,
    }
}

fn over(u: &Ctx, m: M, c: Vec3, d: f32) -> M {
    M {
        col: mix3(m.col, c, u.cover(d)),
        a: m.a,
        d: m.d,
    }
}

/// Two shiny eyes and pink cheeks, `q` from the middle of the face.
fn face(u: &Ctx, m0: M, q: Vec2, z: f32, tint: Vec3) -> M {
    let mut m = m0;
    let x = v2(q.x.abs(), q.y);
    m = over(
        u,
        m,
        mix3(tint, BLUSH, 0.6),
        ((x - v2(z * 0.31, -z * 0.09)) * v2(1.0, 1.5)).length() - z * 0.08,
    );
    m = over(
        u,
        m,
        COCOA,
        ((x - v2(z * 0.17, z * 0.02)) * v2(1.0, 0.85)).length() - z * 0.062,
    );
    let side = if q.x > 0.0 { 1.0 } else { -1.0 };
    m = over(
        u,
        m,
        WHITE,
        (q - v2(side * z * 0.17 + z * 0.022, z * 0.05)).length() - z * 0.022,
    );
    m
}

/// A small "w" mouth centred on `q`.
fn mouth(u: &Ctx, m: M, q: Vec2, z: f32) -> M {
    let x = v2(q.x.abs(), q.y) - v2(z * 0.045, z * 0.02);
    over(
        u,
        m,
        COCOA,
        max((x.length() - z * 0.045).abs() - z * 0.013, x.y),
    )
}

/// One motif at `l`, `z` its size and `t` a stroke.
#[allow(clippy::too_many_lines)]
fn motif(u: &Ctx, kind: i32, l: Vec2, z: f32, tint: Vec3, t: f32) -> M {
    match kind {
        // Hexagon outline
        0 => base(u, tint, sd_hex(l, z * 0.75).abs() - t),
        // Star
        1 => base(u, tint, sd_star5(l, z * 0.9, 0.45)),
        // Four-point sparkle
        2 => base(u, tint, sd_star(l, z * 0.95, 4.0, 2.9)),
        // Zigzag
        3 => {
            let len = z * 1.1;
            let amp = z * 0.22;
            let per = z * 0.5;
            let y = amp * ((crate::math::fract(l.x / per) - 0.5).abs() * 4.0 - 1.0);
            let slope = amp * 4.0 / per;
            let d = max(
                (l.y - y).abs() / (1.0 + slope * slope).sqrt() - t,
                l.x.abs() - len,
            );
            base(u, tint, d)
        }
        // A ring of dots
        4 => {
            let q = polar(l, 8.0);
            base(u, tint, (q - v2(z * 0.75, 0.0)).length() - z * 0.13)
        }
        // Blob
        5 => {
            let a = l.y.atan2(l.x);
            let r = z * 0.72 * (1.0 + 0.16 * (3.0 * a + 1.3).sin() + 0.08 * (5.0 * a).sin());
            base(u, tint, (l.length() - r) * 0.8)
        }
        // Daisy: white petals round a coloured middle
        6 => {
            let q = polar(l, 9.0);
            let petal = (((q - v2(z * 0.58, 0.0)) * v2(1.0, 2.6)).length() - z * 0.42) / 1.8;
            let middle = l.length() - z * 0.26;
            let mut m = base(u, WHITE, min(petal, middle));
            m = over(u, m, tint, middle);
            m = over(
                u,
                m,
                tint * 0.78,
                (l - v2(z * 0.06, -z * 0.07)).length() - z * 0.14,
            );
            m
        }
        // Leaf with a vein and a stem
        7 => {
            let leaf = sd_vesica(l, z * 0.9, z * 0.56);
            let stem = sd_segment(l, v2(0.0, -z * 0.62), v2(z * 0.06, -z * 0.95)) - t * 0.5;
            let mut m = base(u, tint, min(leaf, stem));
            m = over(
                u,
                m,
                tint * 0.72,
                max(l.x.abs() - t * 0.35, l.y.abs() - z * 0.6),
            );
            m
        }
        // Drop
        8 => {
            let d = smin(
                (l + v2(0.0, z * 0.2)).length() - z * 0.5,
                sd_tri(l - v2(0.0, z * 0.32), z * 0.42),
                z * 0.15,
            );
            let mut m = base(u, tint, d);
            m = over(
                u,
                m,
                mix3(tint, WHITE, 0.55),
                (l - v2(-z * 0.18, -z * 0.08)).length() - z * 0.1,
            );
            m
        }
        // Cloud
        9 => {
            let mut d = (l - v2(-z * 0.42, -z * 0.05)).length() - z * 0.32;
            d = smin(
                d,
                (l - v2(z * 0.02, z * 0.14)).length() - z * 0.44,
                z * 0.08,
            );
            d = smin(
                d,
                (l - v2(z * 0.48, -z * 0.04)).length() - z * 0.3,
                z * 0.08,
            );
            d = smin(
                d,
                sd_box(l - v2(0.0, -z * 0.16), v2(z * 0.6, z * 0.16)) - z * 0.04,
                z * 0.08,
            );
            let mut m = base(u, tint, d);
            m = over(u, m, tint * 0.9, max(d + z * 0.06, -(l.y + z * 0.12)));
            m
        }
        // Crescent moon
        10 => {
            let d = max(
                l.length() - z * 0.68,
                -((l - v2(z * 0.32, z * 0.22)).length() - z * 0.6),
            );
            base(u, tint, d)
        }
        // Snowflake
        11 => {
            let q0 = polar(l, 6.0);
            let q = v2(q0.x, q0.y.abs());
            let mut d = sd_segment(q, v2(0.0, 0.0), v2(z * 0.85, 0.0));
            d = min(d, sd_segment(q, v2(z * 0.45, 0.0), v2(z * 0.68, z * 0.2)));
            d = min(d, sd_segment(q, v2(z * 0.2, 0.0), v2(z * 0.34, z * 0.12)));
            base(u, tint, d - t)
        }
        // Candy cane: white with stripes
        12 => {
            let r = z * 0.25;
            let c = v2(z * 0.25, z * 0.45);
            let stick = sd_segment(l, v2(0.0, -z * 0.85), v2(0.0, z * 0.45));
            let q = l - c;
            let mut hook = (q.length() - r).abs();
            if q.y < 0.0 {
                hook = min((q - v2(-r, 0.0)).length(), (q - v2(r, 0.0)).length());
            }
            let mut m = base(u, WHITE, min(stick, hook) - z * 0.11);
            let per = z * 0.24;
            let sv = crate::math::fract((l.x + l.y) / per);
            m = over(u, m, tint, ((sv - 0.5).abs() - 0.24) * per);
            m
        }
        // Gingerbread person with icing, eyes, a smile and buttons
        13 => {
            let x = v2(l.x.abs(), l.y);
            let head = (l - v2(0.0, z * 0.55)).length() - z * 0.27;
            let body = sd_box(l, v2(z * 0.18, z * 0.28)) - z * 0.1;
            let arms = sd_segment(x, v2(0.0, z * 0.16), v2(z * 0.55, z * 0.04)) - z * 0.11;
            let legs = sd_segment(x, v2(z * 0.1, -z * 0.2), v2(z * 0.3, -z * 0.78)) - z * 0.12;
            let d = smin(
                smin(head, body, z * 0.08),
                smin(arms, legs, z * 0.06),
                z * 0.08,
            );
            let mut m = base(u, tint, d);
            m = over(u, m, WHITE, (d + z * 0.06).abs() - z * 0.016);
            m = over(
                u,
                m,
                COCOA,
                v2(x.x - z * 0.09, l.y - z * 0.6).length() - z * 0.04,
            );
            let mouth = l - v2(0.0, z * 0.56);
            m = over(
                u,
                m,
                COCOA,
                max(
                    (mouth.length() - z * 0.13).abs() - z * 0.016,
                    mouth.y + z * 0.06,
                ),
            );
            let button = min(
                (l - v2(0.0, z * 0.08)).length(),
                (l - v2(0.0, -z * 0.12)).length(),
            ) - z * 0.05;
            m = over(u, m, v3(0.92, 0.27, 0.33), button);
            m
        }
        // Bunny
        15 => {
            let x = v2(l.x.abs(), l.y);
            let head = ((l - v2(0.0, -z * 0.18)) * v2(1.0, 1.08)).length() - z * 0.5;
            let ear = sd_segment(x, v2(z * 0.17, z * 0.15), v2(z * 0.27, z * 0.78)) - z * 0.13;
            let mut m = base(u, tint, smin(head, ear, z * 0.06));
            m = over(
                u,
                m,
                mix3(tint, BLUSH, 0.55),
                sd_segment(x, v2(z * 0.19, z * 0.32), v2(z * 0.26, z * 0.72)) - z * 0.055,
            );
            m = face(u, m, l - v2(0.0, -z * 0.18), z, tint);
            mouth(u, m, l - v2(0.0, -z * 0.3), z)
        }
        // Bear
        16 => {
            let c = l - v2(0.0, -z * 0.08);
            let x = v2(c.x.abs(), c.y);
            let head = (c * v2(1.0, 1.06)).length() - z * 0.55;
            let ear = (x - v2(z * 0.4, z * 0.4)).length() - z * 0.19;
            let mut m = base(u, tint, smin(head, ear, z * 0.04));
            m = over(
                u,
                m,
                tint * 0.8,
                (x - v2(z * 0.4, z * 0.4)).length() - z * 0.1,
            );
            m = over(
                u,
                m,
                mix3(tint, WHITE, 0.55),
                ((c - v2(0.0, -z * 0.2)) * v2(1.0, 1.25)).length() - z * 0.18,
            );
            m = face(u, m, c + v2(0.0, -z * 0.04), z, tint);
            m = over(
                u,
                m,
                COCOA,
                ((c - v2(0.0, -z * 0.13)) * v2(1.0, 1.4)).length() - z * 0.055,
            );
            mouth(u, m, c - v2(0.0, -z * 0.2), z)
        }
        // Cat
        17 => {
            let c = l - v2(0.0, -z * 0.12);
            let x = v2(c.x.abs(), c.y);
            let head = (c * v2(0.92, 1.05)).length() - z * 0.55;
            let ear = sd_tri(rot(x - v2(z * 0.36, z * 0.42), 18.0), z * 0.2) - z * 0.03;
            let mut m = base(u, tint, smin(head, ear, z * 0.05));
            m = over(
                u,
                m,
                mix3(tint, BLUSH, 0.55),
                sd_tri(rot(x - v2(z * 0.36, z * 0.4), 18.0), z * 0.1),
            );
            for i in -1..=1 {
                let f = i as f32;
                let stripe =
                    sd_segment(c, v2(f * z * 0.1, z * 0.4), v2(f * z * 0.08, z * 0.27)) - z * 0.03;
                m = over(u, m, tint * 0.78, max(stripe, head));
            }
            m = face(u, m, c, z, tint);
            m = over(
                u,
                m,
                BLUSH * 0.9,
                sd_tri(v2(c.x, -(c.y + z * 0.1)), z * 0.045),
            );
            mouth(u, m, c - v2(0.0, -z * 0.15), z)
        }
        // Chick
        18 => {
            let c = l - v2(0.0, -z * 0.12);
            let x = v2(c.x.abs(), c.y);
            let wing = ((x - v2(z * 0.52, -z * 0.12)) * v2(1.0, 1.4)).length() - z * 0.15;
            let tuft = min(
                (c - v2(z * 0.02, z * 0.62)).length() - z * 0.09,
                (c - v2(-z * 0.12, z * 0.57)).length() - z * 0.07,
            );
            let mut d = smin(c.length() - z * 0.56, tuft, z * 0.05);
            d = smin(d, wing, z * 0.04);
            let mut m = base(u, tint, d);
            m = over(
                u,
                m,
                tint * 0.88,
                max(wing + z * 0.02, -(c.length() - z * 0.48)),
            );
            m = face(u, m, c, z, tint);
            let b = c - v2(0.0, -z * 0.12);
            m = over(
                u,
                m,
                v3(1.0, 0.58, 0.2),
                (b.x.abs() + b.y.abs() * 1.5 - z * 0.09) * 0.7,
            );
            m
        }
        // Heart with a shine
        _ => {
            let s = z * 1.5;
            let mut m = base(u, tint, sd_heart(l / s + v2(0.0, 0.5)) * s);
            m = over(
                u,
                m,
                mix3(tint, WHITE, 0.6),
                (l - v2(-z * 0.3, z * 0.22)).length() - z * 0.07,
            );
            m
        }
    }
}

/// Which motifs a set draws, by a random number.
fn pick(group: i32, r: f32) -> i32 {
    let four = |list: [i32; 4]| list[usize::try_from(int(r * 4.0).clamp(0, 3)).unwrap_or(0)];
    match group {
        0 => int(r * 6.0).min(5),
        1 => {
            if r > 0.72 {
                7
            } else {
                6
            }
        }
        2 => four([13, 12, 11, 1]),
        3 => four([14, 14, 2, 1]),
        4 => four([9, 10, 1, 2]),
        _ => 15 + int(r * 4.0).min(3),
    }
}

/// The big character of the peek layout: its size, kept narrower than a
/// tall frame, and where it sits, peeking up from the bottom edge.
fn hero_z(u: &Ctx) -> f32 {
    0.42 * min(1.0, u.aspect() * 1.25)
}

fn hero_at(u: &Ctx) -> Vec2 {
    v2(0.0, -0.5 + hero_z(u) * 0.45)
}

/// How likely a cell is filled at a point, for each layout.
fn layout_weight(u: &Ctx, at: Vec2) -> f32 {
    let n = at / v2(0.5 * u.aspect(), 0.5);
    match int(u.a[1]) {
        1 => smoothstep(0.42, 0.62, max(n.x.abs(), n.y.abs())),
        2 => {
            let c = min((n - v2(-1.0, 1.0)).length(), (n - v2(1.0, -1.0)).length());
            1.0 - smoothstep(0.6, 1.15, c)
        }
        3 => smoothstep(0.35, 0.55, n.y.abs()),
        5 => smoothstep(hero_z(u), hero_z(u) * 1.35, (at - hero_at(u)).length()),
        _ => 1.0,
    }
}

/// Draws one motif onto `c`, as a sticker when asked.
fn stamp(u: &Ctx, c0: Vec3, kind: i32, at: Vec2, turn: f32, z: f32, tint: Vec3) -> Vec3 {
    let mut c = c0;
    let sticker = u.b[1] > 0.5;
    let t = u.a[2] * u.a[0];
    let m = motif(u, kind, rot(at, -turn), z, tint, t);
    if sticker {
        // Line shapes get only the shadow, so the gaps between their lines stay open.
        let thin = kind == 0 || kind == 3 || kind == 4 || kind == 11;
        let e = z * if thin { 0.0 } else { 0.12 };
        let shadow = motif(
            u,
            kind,
            rot(at - v2(z * 0.04, -z * 0.07), -turn),
            z,
            tint,
            t,
        );
        let sa = (1.0 - smoothstep(-e, e * 2.5, shadow.d - e)) * 0.22;
        c = mix3(c, splat3(0.0), sa);
        c = mix3(c, WHITE, u.cover(m.d - e));
    }
    mix3(c, m.col, m.a)
}

pub(crate) fn motifs(u: &Ctx, p: Vec2) -> Vec3 {
    let mut c = u.col(0);
    let n = u.count();
    let s = u.a[0];
    let group = int(u.b[0]);
    let place = int(u.a[1]);
    let grid = place == 4;
    let peek = place == 5;
    // Shapes are free to turn; drawings only lean a little.
    let spin = if group == 0 { 180.0 } else { 25.0 };
    let q = p / s;
    let row = q.y.floor();
    let shift = if grid {
        0.5 * wrap(int(row), 2) as f32
    } else {
        0.0
    };
    let cell = (q - v2(shift, 0.0)).floor();
    for y in -1..=1 {
        for x in -1..=1 {
            let step = v2(x as f32, y as f32);
            let mut id = cell + step;
            let mut off = 0.0;
            if grid {
                off = 0.5 * wrap(int(id.y), 2) as f32;
                id = (q - v2(off, 0.0)).floor() + step;
                off = 0.5 * wrap(int(id.y), 2) as f32;
            }
            let mut centre = id + 0.5 + v2(off, 0.0);
            if !grid {
                centre += (u.hash22(id) - 0.5) * 0.3;
            }
            if u.hkc(id, 1.3, 0.7) > u.a[3] * layout_weight(u, centre * s) {
                continue;
            }
            let r = u.hkc(id, 4.3, 2.2);
            let mut kind = pick(group, r);
            // Around a big character, only small stars and sparkles.
            if peek {
                kind = if r > 0.5 { 2 } else { 1 };
            }
            let turn = if grid {
                0.0
            } else {
                (u.hkc(id, 2.9, 1.1) - 0.5) * 2.0 * spin
            };
            let mut z = s * crate::math::mix(0.3, 0.4, u.hk(id, 5.1));
            if peek {
                z *= 0.6;
            }
            let mut slot = 1 + int(u.hk(id, 6.7) * (n - 1) as f32);
            if group == 1 {
                slot = if kind == 7 {
                    2 + wrap(int(u.hk(id, 7.9) * 2.0), (n - 2).max(1))
                } else {
                    1
                };
            } else if group == 2 || group == 4 {
                slot = 1 + wrap(int(r * 4.0).min(3), n - 1);
            } else if group == 5 && !peek {
                slot = 1 + wrap(kind - 15, n - 1);
            }
            c = stamp(u, c, kind, p - centre * s, turn, z, u.col(slot));
        }
    }
    if peek {
        let kind = 15 + int(u.hseed(v2(1.7, 2.3)) * 4.0).min(3);
        c = stamp(
            u,
            c,
            kind,
            p - hero_at(u),
            0.0,
            hero_z(u),
            u.col(1 + wrap(kind - 15, n - 1)),
        );
    }
    c
}
