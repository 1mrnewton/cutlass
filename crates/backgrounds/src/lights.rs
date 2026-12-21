//! MARK: 16 String lights
//! colours: top, bottom, wire, then bulbs in turn.
//! a.x strands, a.y sag, a.z bulbs a strand, a.w 1 for small fairy lights;
//! b.x space between strands.

use crate::ctx::{Ctx, mixo, screen};
use crate::math::{Vec2, Vec3, clamp, int, mix, mix3, rot, smoothstep, splat3, v2, wrap};
use crate::sdf::sd_box;

/// More strands than this are not drawn, so a wild number cannot stall a
/// frame; every preset has a handful.
const MOST_STRANDS: i32 = 64;

pub(crate) fn lights(u: &Ctx, p: Vec2) -> Vec3 {
    let mut c = mixo(u.col(1), u.col(0), smoothstep(-0.5, 0.5, p.y));
    let span = 0.5 * u.aspect() + 0.03;
    let fairy = u.a[3] > 0.5;
    let bulbs = (u.count() - 3).max(1);
    for k in 0..int(u.a[0]).min(MOST_STRANDS) {
        let kf = k as f32;
        let y0 = 0.49 - kf * u.b[0];
        let sag = u.a[1] * (1.0 + 0.25 * wrap(k, 3) as f32);
        let lean = 0.06 * (u.hseed(v2(kf, 9.0)) - 0.5);
        let xn = p.x / span;
        let y = y0 + lean * xn - sag * (1.0 - xn * xn);
        let slope = lean / span + sag * 2.0 * xn / span;
        let wire =
            (p.y - y).abs() / (1.0 + slope * slope).sqrt() - u.px() * if fairy { 0.7 } else { 1.1 };
        c = mix3(c, u.col(2), u.cover(wire));
        let nb = u.a[2];
        let gap = 2.0 * span / nb;
        let i0 = ((p.x + span) / gap).floor();
        for j in -2..=2 {
            let i = i0 + j as f32;
            if i < 0.0 || i >= nb {
                continue;
            }
            let bx = -span + (i + 0.5 + 0.25 * wrap(k, 2) as f32) * gap;
            let bn = bx / span;
            let by = y0 + lean * bn - sag * (1.0 - bn * bn);
            let bc = u.col(3 + wrap(int(i).wrapping_add(k), bulbs));
            let flicker = mix(0.6, 1.0, u.hseed(v2(i, kf + 3.0)));
            if fairy {
                let d = (p - v2(bx, by)).length();
                c = screen(c, bc * (-d / (gap * 0.45)).exp() * 0.55 * flicker);
                c = mix3(c, mix3(bc, splat3(1.0), 0.6), u.cover(d - gap * 0.08));
                continue;
            }
            let wslope = lean / span + sag * 2.0 * bn / span;
            let tilt = wslope.atan().to_degrees() + (u.hseed(v2(i, kf)) - 0.5) * 36.0;
            let hang = rot(v2(0.0, -gap * 0.27), tilt);
            let middle = v2(bx, by) + hang;
            c = screen(
                c,
                bc * (-(p - middle).length() / (gap * 0.42)).exp() * 0.6 * flicker,
            );
            let lq = rot(p - v2(bx, by), -tilt);
            let socket =
                sd_box(lq - v2(0.0, -gap * 0.07), v2(gap * 0.055, gap * 0.065)) - gap * 0.012;
            c = mix3(c, u.col(2) * 1.4 + 0.04, u.cover(socket));
            let bq = lq - v2(0.0, -gap * 0.27);
            let bulb = ((bq * v2(1.0 / 0.72, 1.0)).length() - gap * 0.15) * 0.72;
            let inner = 1.0 - clamp(bq.length() / (gap * 0.15), 0.0, 1.0);
            c = mix3(
                c,
                mix3(bc, splat3(1.0), 0.15 + 0.45 * inner * flicker),
                u.cover(bulb),
            );
            let shine = (bq - v2(-gap * 0.04, gap * 0.04)).length() - gap * 0.025;
            c = mix3(c, splat3(1.0), u.cover(shine) * 0.7);
        }
    }
    c
}
