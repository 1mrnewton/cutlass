//! One recipe made ready to draw: its numbers as `f32`, its colours as
//! sRGB 0..1, and the helpers every pattern shares (colours, randomness,
//! noise, smooth edges).

use cutlass_model::CanvasPattern;

use crate::color::{from_oklab, oklab};
use crate::math::{Vec2, Vec3, clamp, hash21, int, mix, smoothstep, splat3, v2, v3};

/// At most this many colours are read, as the shader holds six.
const COLORS: usize = 6;

pub(crate) struct Ctx {
    pub kind: u32,
    pub seed: f32,
    pub width: f32,
    pub height: f32,
    pub a: [f32; 4],
    /// b.x, b.y, then how many colours and the film grain.
    pub b: [f32; 4],
    cols: [Vec3; COLORS],
}

/// `#RRGGBB` as sRGB 0..1; anything else is black.
fn parse_hex(s: &str) -> Vec3 {
    let hex = s.trim().trim_start_matches('#');
    if hex.len() != 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return splat3(0.0);
    }
    let Ok(n) = u32::from_str_radix(hex, 16) else {
        return splat3(0.0);
    };
    let ch = |shift: u32| f32::from(((n >> shift) & 0xff) as u8) / 255.0;
    v3(ch(16), ch(8), ch(0))
}

impl Ctx {
    pub(crate) fn new(pattern: &CanvasPattern, width: u32, height: u32) -> Self {
        let mut cols = [splat3(0.0); COLORS];
        for (slot, hex) in cols.iter_mut().zip(&pattern.colors) {
            *slot = parse_hex(hex);
        }
        let f = |x: f64| x as f32;
        Ctx {
            kind: pattern.kind,
            seed: f(pattern.seed),
            width: width as f32,
            height: height as f32,
            a: pattern.a.map(f),
            b: [
                f(pattern.b[0]),
                f(pattern.b[1]),
                pattern.colors.len() as f32,
                f(pattern.grain),
            ],
            cols,
        }
    }

    /// Colour `i`, held to the six there are; a missing one is black.
    pub(crate) fn col(&self, i: i32) -> Vec3 {
        let at = usize::try_from(i.clamp(0, COLORS as i32 - 1)).unwrap_or(0);
        self.cols.get(at).copied().unwrap_or(splat3(0.0))
    }

    pub(crate) fn count(&self) -> i32 {
        int(self.b[2]).max(1)
    }

    /// One pixel, in the shorter side's units.
    pub(crate) fn px(&self) -> f32 {
        1.0 / self.height
    }

    pub(crate) fn aspect(&self) -> f32 {
        self.width / self.height
    }

    /// What the seed adds to every point before it is hashed.
    pub(crate) fn off(&self) -> Vec2 {
        v2(self.seed * 13.7, self.seed * 7.3)
    }

    pub(crate) fn hseed(&self, p: Vec2) -> f32 {
        hash21(p + self.off())
    }

    /// `hseed(p * k)`. The GPU folds the seed into one fused multiply-add,
    /// and the hash is sensitive to the last bit, so this does the same.
    pub(crate) fn hk(&self, p: Vec2, k: f32) -> f32 {
        let o = self.off();
        hash21(v2(p.x.mul_add(k, o.x), p.y.mul_add(k, o.y)))
    }

    /// `hseed(p * k + c)`, the constant joined to the seed first, as on the GPU.
    pub(crate) fn hkc(&self, p: Vec2, k: f32, c: f32) -> f32 {
        let o = self.off();
        hash21(v2(p.x.mul_add(k, c + o.x), p.y.mul_add(k, c + o.y)))
    }

    /// Two random numbers for `p`: `hseed(p)`, then `hseed` of `p` moved by
    /// the first, in the GPU's order of rounding.
    pub(crate) fn hash22(&self, p: Vec2) -> Vec2 {
        let o = self.off();
        let h = hash21(p + o);
        v2(
            h,
            hash21(v2(h.mul_add(17.0, p.x + (3.1 + o.x)), p.y + (5.7 + o.y))),
        )
    }

    /// `hash22` of a point scaled by `k`: `hash22(p * k)`.
    pub(crate) fn hash22k(&self, p: Vec2, k: f32) -> Vec2 {
        let o = self.off();
        let h = hash21(v2(p.x.mul_add(k, o.x), p.y.mul_add(k, o.y)));
        v2(
            h,
            hash21(v2(
                h.mul_add(17.0, p.x.mul_add(k, 3.1 + o.x)),
                p.y.mul_add(k, 5.7 + o.y),
            )),
        )
    }

    pub(crate) fn noise(&self, p: Vec2) -> f32 {
        let i = p.floor();
        let f = p.fract();
        let w = f * f * (3.0 - 2.0 * f);
        let a = self.hseed(i);
        let b = self.hseed(i + v2(1.0, 0.0));
        let c = self.hseed(i + v2(0.0, 1.0));
        let d = self.hseed(i + v2(1.0, 1.0));
        mix(mix(a, b, w.x), mix(c, d, w.x), w.y)
    }

    pub(crate) fn fbm(&self, p: Vec2) -> f32 {
        let mut v = 0.0;
        let mut a = 0.5;
        let mut q = p;
        for _ in 0..5 {
            v += a * self.noise(q);
            q = q * 2.03 + v2(1.7, 9.2);
            a *= 0.5;
        }
        v
    }

    /// The colours in order, t from 0 to 1.
    pub(crate) fn ramp(&self, t: f32) -> Vec3 {
        let n = self.count();
        if n < 2 {
            return self.col(0);
        }
        let x = clamp(t, 0.0, 1.0) * (n - 1) as f32;
        let i = int(x.floor()).min(n - 2);
        mixo(self.col(i), self.col(i + 1), x - i as f32)
    }

    /// How much of a pixel a shape covers, from its signed distance in pixels.
    pub(crate) fn cover(&self, d: f32) -> f32 {
        1.0 - smoothstep(-0.7, 0.7, d / self.px())
    }
}

/// Mixed in Oklab, so a blend from blue to yellow does not pass through grey.
pub(crate) fn mixo(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    let (a, b) = (oklab(a), oklab(b));
    let t = clamp(t, 0.0, 1.0);
    from_oklab(a * (1.0 - t) + b * t)
}

pub(crate) fn band(x: f32, a: f32, b: f32, w: f32) -> f32 {
    smoothstep(a - w, a + w, x) - smoothstep(b - w, b + w, x)
}

pub(crate) fn screen(a: Vec3, b: Vec3) -> Vec3 {
    1.0 - (1.0 - a) * (1.0 - b)
}
