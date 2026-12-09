//! Inter prediction for the encoder: the merge list (clauses 8.5.3.2.2
//! to 8.5.3.2.5) and AMVP predictors (clause 8.5.3.2.6, 8.5.3.2.7)
//! without temporal candidates, motion compensation through the
//! decoder's interpolation, and the motion search.

use std::sync::Arc;

use super::dist::{self, Block};
use super::pic::{Maps, Motion, Planes};
use crate::mc::{self, Plane, Scratch};

/// A reference picture: its final samples and its order count.
#[derive(Clone)]
pub struct RefPic {
    pub planes: Arc<Planes>,
    pub poc: i32,
}

/// Scale a vector by the ratio of two order count distances (equations
/// 8-182 to 8-186).
fn scale(mv: [i16; 2], td: i32, tb: i32) -> [i16; 2] {
    let td = td.clamp(-128, 127);
    let tb = tb.clamp(-128, 127);
    if td == 0 {
        return mv;
    }
    let tx = (16384 + (td.abs() >> 1)) / td;
    let factor = ((tb * tx + 32) >> 6).clamp(-4096, 4095);
    let one = |v: i16| -> i16 {
        let product = factor * i32::from(v);
        let magnitude = (product.abs() + 127) >> 8;
        (product.signum() * magnitude).clamp(-32768, 32767) as i16
    };
    [one(mv[0]), one(mv[1])]
}

/// The prediction block of a 2N×2N coding unit and what the derivations
/// read around it.
pub struct Neighbours<'a> {
    pub maps: &'a Maps,
    pub refs: &'a [Vec<RefPic>; 2],
    pub poc: i32,
    pub b: bool,
    pub max_merge: usize,
    pub x: usize,
    pub y: usize,
    pub n: usize,
}

impl Neighbours<'_> {
    /// Clause 6.4.2: available and inter.
    fn get(&self, nx: isize, ny: isize) -> Option<Motion> {
        if !self.maps.available((self.x, self.y), nx, ny) {
            return None;
        }
        let info = self.maps.at(nx as usize, ny as usize);
        if info.intra {
            return None;
        }
        Some(info.motion)
    }

    fn ref_poc(&self, list: usize, idx: i8) -> Option<i32> {
        self.refs[list].get(idx as usize).map(|r| r.poc)
    }

    /// The merge candidate list, `max_merge` long.
    pub fn merge_list(&self) -> Vec<Motion> {
        let (x, y, n) = (self.x as isize, self.y as isize, self.n as isize);
        let mut list: Vec<Motion> = Vec::with_capacity(5);
        let a1 = self.get(x - 1, y + n - 1);
        if let Some(a) = a1 {
            list.push(a);
        }
        let b1 = self.get(x + n - 1, y - 1);
        if let Some(b) = b1
            && a1 != Some(b)
        {
            list.push(b);
        }
        if let Some(b) = self.get(x + n, y - 1)
            && b1 != Some(b)
        {
            list.push(b);
        }
        if let Some(a) = self.get(x - 1, y + n)
            && a1 != Some(a)
        {
            list.push(a);
        }
        if list.len() != 4
            && let Some(b) = self.get(x - 1, y - 1)
            && a1 != Some(b)
            && b1 != Some(b)
        {
            list.push(b);
        }
        list.truncate(self.max_merge);
        let max = self.max_merge;
        if self.b && list.len() > 1 && list.len() < max {
            const ORDER: [(usize, usize); 12] = [
                (0, 1),
                (1, 0),
                (0, 2),
                (2, 0),
                (1, 2),
                (2, 1),
                (0, 3),
                (3, 0),
                (1, 3),
                (3, 1),
                (2, 3),
                (3, 2),
            ];
            let orig = list.len();
            for &(i0, i1) in ORDER.iter().take(orig * (orig - 1)) {
                if list.len() >= max {
                    break;
                }
                let (c0, c1) = (list[i0], list[i1]);
                if c0.uses(0) && c1.uses(1) {
                    let p0 = self.ref_poc(0, c0.ref_idx[0]);
                    let p1 = self.ref_poc(1, c1.ref_idx[1]);
                    if p0 != p1 || c0.mv[0] != c1.mv[1] {
                        list.push(Motion {
                            mv: [c0.mv[0], c1.mv[1]],
                            ref_idx: [c0.ref_idx[0], c1.ref_idx[1]],
                        });
                    }
                }
            }
        }
        let num_ref = if self.b {
            self.refs[0].len().min(self.refs[1].len())
        } else {
            self.refs[0].len()
        };
        let mut zero = 0usize;
        while list.len() < max {
            let idx = if zero < num_ref { zero as i8 } else { 0 };
            list.push(Motion {
                mv: [[0; 2]; 2],
                ref_idx: [idx, if self.b { idx } else { -1 }],
            });
            zero += 1;
        }
        list
    }

    /// The two AMVP predictors of list `list`, reference `ref_idx`.
    pub fn amvp(&self, list: usize, ref_idx: usize) -> [[i16; 2]; 2] {
        let other = 1 - list;
        let Some(target) = self.refs[list].get(ref_idx).map(|r| r.poc) else {
            return [[0; 2]; 2];
        };
        let (x, y, n) = (self.x as isize, self.y as isize, self.n as isize);
        let same = |m: &Motion| -> Option<[i16; 2]> {
            for l in [list, other] {
                if m.uses(l) && self.ref_poc(l, m.ref_idx[l]) == Some(target) {
                    return Some(m.mv[l]);
                }
            }
            None
        };
        let scaled = |m: &Motion| -> Option<[i16; 2]> {
            for l in [list, other] {
                if !m.uses(l) {
                    continue;
                }
                let Some(r) = self.ref_poc(l, m.ref_idx[l]) else {
                    continue;
                };
                return Some(scale(m.mv[l], self.poc - r, self.poc - target));
            }
            None
        };
        let a = [self.get(x - 1, y + n), self.get(x - 1, y + n - 1)];
        let is_scaled = a[0].is_some() || a[1].is_some();
        let mut mv_a = a.iter().flatten().find_map(same);
        if mv_a.is_none() {
            mv_a = a.iter().flatten().find_map(scaled);
        }
        let b = [
            self.get(x + n, y - 1),
            self.get(x + n - 1, y - 1),
            self.get(x - 1, y - 1),
        ];
        let mut mv_b = b.iter().flatten().find_map(same);
        if !is_scaled && mv_b.is_some() && mv_a.is_none() {
            mv_a = mv_b;
        }
        if !is_scaled {
            mv_b = b.iter().flatten().find_map(scaled);
        }
        let mut out = [[0i16; 2]; 2];
        let mut count = 0;
        if let Some(a) = mv_a {
            out[count] = a;
            count += 1;
        }
        if let Some(b) = mv_b
            && mv_a != Some(b)
        {
            out[count] = b;
        }
        out
    }
}

/// Motion compensation of one picture area into 8-bit samples.
pub struct Mc {
    scratch: Scratch<u8>,
    tmp: [Vec<i16>; 2],
}

impl Default for Mc {
    fn default() -> Self {
        Self {
            scratch: Scratch::default(),
            tmp: [vec![0; 64 * 64], vec![0; 64 * 64]],
        }
    }
}

impl Mc {
    /// Predict the `w`×`h` block of plane `c` at plane position (`px`,
    /// `py`) with `motion` into `dst` (rows `w` apart).
    pub fn predict(
        &mut self,
        refs: &[Vec<RefPic>; 2],
        motion: &Motion,
        c: usize,
        (px, py): (usize, usize),
        (w, h): (usize, usize),
        dst: &mut [u8],
    ) {
        let mut used = [false; 2];
        for list in 0..2 {
            if !motion.uses(list) {
                continue;
            }
            let Some(r) = refs[list].get(motion.ref_idx[list] as usize) else {
                continue;
            };
            let planes = &r.planes;
            let plane = Plane {
                samples: planes.plane(c),
                width: planes.stride(c),
                height: planes.height(c),
                rows: planes.height(c),
            };
            let mv = motion.mv[list];
            let (shift, mask) = if c == 0 { (2, 3) } else { (3, 7) };
            let block = mc::Block {
                x: px as isize + (isize::from(mv[0]) >> shift),
                y: py as isize + (isize::from(mv[1]) >> shift),
                fx: (mv[0] as usize) & mask,
                fy: (mv[1] as usize) & mask,
                w,
                h,
                luma: c == 0,
            };
            mc::interpolate(&plane, block, 8, &mut self.tmp[list], &mut self.scratch);
            used[list] = true;
        }
        let pred = match used {
            [true, true] => [Some(&self.tmp[0][..w * h]), Some(&self.tmp[1][..w * h])],
            [true, false] => [Some(&self.tmp[0][..w * h]), None],
            [false, true] => [None, Some(&self.tmp[1][..w * h])],
            [false, false] => {
                dst[..w * h].fill(128);
                return;
            }
        };
        mc::store(dst, w, w, h, 8, pred, None);
    }
}

/// Bits of one `mvd_coding` component, roughly.
pub fn mvd_bits(d: i32) -> u32 {
    let a = d.unsigned_abs();
    match a {
        0 => 1,
        1 => 3,
        _ => {
            // abs_mvd_minus2 in first-order Exp-Golomb, plus the two flags
            // and the sign.
            let v = a - 2;
            let groups = 32 - ((v >> 1) + 1).leading_zeros();
            3 + 2 * groups
        }
    }
}

/// The motion search of one list for one block of luma.
pub struct Search<'a> {
    pub src: &'a [u8],
    pub src_stride: usize,
    pub x: usize,
    pub y: usize,
    pub n: usize,
    pub reference: &'a Planes,
    /// Cost of a bit, in SAD units.
    pub lambda: f64,
    pub range: i32,
}

impl Search<'_> {
    fn mv_cost(&self, mv: [i32; 2], pred: [i16; 2]) -> f64 {
        let bits = mvd_bits(mv[0] - i32::from(pred[0])) + mvd_bits(mv[1] - i32::from(pred[1]));
        self.lambda * f64::from(bits)
    }

    /// SAD at integer offset (`dx`, `dy`); edges repeat.
    fn sad_at(&self, dx: i32, dy: i32, tmp: &mut [u8]) -> u32 {
        let r = self.reference;
        let n = self.n;
        let (x0, y0) = (self.x as i32 + dx, self.y as i32 + dy);
        let src = Block::new(
            &self.src[self.y * self.src_stride + self.x..],
            self.src_stride,
        );
        if x0 >= 0 && y0 >= 0 && x0 as usize + n <= r.w && y0 as usize + n <= r.h {
            let at = y0 as usize * r.w + x0 as usize;
            return dist::sad(src, Block::new(&r.y[at..], r.w), n, n);
        }
        for row in 0..n {
            let sy = (y0 + row as i32).clamp(0, r.h as i32 - 1) as usize;
            for col in 0..n {
                let sx = (x0 + col as i32).clamp(0, r.w as i32 - 1) as usize;
                tmp[row * n + col] = r.y[sy * r.w + sx];
            }
        }
        dist::sad(src, Block::new(tmp, n), n, n)
    }

    /// The best whole-sample vector (in quarter samples) from `starts`,
    /// refined by a diamond search, and its cost.
    pub fn integer(&self, starts: &[[i16; 2]], pred: [i16; 2]) -> ([i32; 2], f64) {
        let mut tmp = vec![0u8; self.n * self.n];
        let limit = |v: i32| v.clamp(-self.range, self.range);
        let mut best = [0i32; 2];
        let mut best_cost = f64::MAX;
        let mut try_at = |dx: i32, dy: i32, best: &mut [i32; 2], best_cost: &mut f64| {
            let cost =
                f64::from(self.sad_at(dx, dy, &mut tmp)) + self.mv_cost([dx * 4, dy * 4], pred);
            if cost < *best_cost {
                *best_cost = cost;
                *best = [dx, dy];
            }
        };
        try_at(0, 0, &mut best, &mut best_cost);
        for s in starts {
            let (dx, dy) = (
                limit((i32::from(s[0]) + 2) >> 2),
                limit((i32::from(s[1]) + 2) >> 2),
            );
            if [dx, dy] != best {
                try_at(dx, dy, &mut best, &mut best_cost);
            }
        }
        // Small diamond until the centre stays best, then one square.
        for _ in 0..24 {
            let centre = best;
            for (ox, oy) in [(0, -1), (-1, 0), (1, 0), (0, 1)] {
                let (dx, dy) = (limit(centre[0] + ox), limit(centre[1] + oy));
                try_at(dx, dy, &mut best, &mut best_cost);
            }
            if best == centre {
                break;
            }
        }
        let centre = best;
        for (ox, oy) in [(-1, -1), (1, -1), (-1, 1), (1, 1)] {
            let (dx, dy) = (limit(centre[0] + ox), limit(centre[1] + oy));
            try_at(dx, dy, &mut best, &mut best_cost);
        }
        ([best[0] * 4, best[1] * 4], best_cost)
    }
}

#[cfg(test)]
mod tests {
    use super::{Mc, RefPic, Search, mvd_bits, scale};
    use crate::enc::pic::{Motion, Planes};
    use std::sync::Arc;

    #[test]
    fn equal_distances_keep_the_vector() {
        assert_eq!(scale([13, -7], 2, 2), [13, -7]);
        assert_eq!(scale([8, -8], 1, 2), [16, -16]);
    }

    #[test]
    fn mvd_bits_grow_with_the_distance() {
        assert!(mvd_bits(0) < mvd_bits(1));
        assert!(mvd_bits(1) < mvd_bits(40));
        assert!(mvd_bits(40) < mvd_bits(4000));
    }

    fn textured(w: usize, h: usize, shift: (usize, usize)) -> Planes {
        let mut p = Planes::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let (sx, sy) = (x + shift.0, y + shift.1);
                let (fx, fy) = (sx as f64, sy as f64);
                p.y[y * w + x] = (128.0 + 60.0 * (fx / 9.0).sin() * (fy / 7.0).cos()) as u8;
            }
        }
        p
    }

    #[test]
    fn the_search_finds_a_shift() {
        let reference = textured(128, 128, (0, 0));
        let src = textured(128, 128, (3, 2));
        let search = Search {
            src: &src.y,
            src_stride: 128,
            x: 48,
            y: 48,
            n: 16,
            reference: &reference,
            lambda: 1.0,
            range: 32,
        };
        let (mv, cost) = search.integer(&[], [0, 0]);
        assert_eq!(mv, [12, 8]);
        assert!(cost < 20.0);
    }

    #[test]
    fn whole_sample_motion_copies() {
        let reference = Arc::new(textured(64, 64, (0, 0)));
        let refs = [
            vec![RefPic {
                planes: reference.clone(),
                poc: 0,
            }],
            Vec::new(),
        ];
        let motion = Motion {
            mv: [[8, -4], [0, 0]],
            ref_idx: [0, -1],
        };
        let mut mc = Mc::default();
        let mut out = vec![0u8; 64];
        mc.predict(&refs, &motion, 0, (16, 16), (8, 8), &mut out);
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(out[y * 8 + x], reference.y[(15 + y) * 64 + 18 + x]);
            }
        }
    }
}
