//! Sample adaptive offset (clause 8.7.3): the choice for each CTB and its
//! syntax (clause 7.3.8.3).
//!
//! The choice is made on the reconstruction before deblocking, which the
//! encoder has when it writes the slice; the decoder applies the offsets
//! to the deblocked picture. Each component tries the four edge classes
//! and the best four bands, each offset sized by rate and distortion,
//! and the CTB may take its left or upper neighbour's parameters instead.

use super::cabac::Bins;
use super::pic::Planes;
use crate::cabac as ctx;

/// The largest `sao_offset_abs` at 8 bits.
const MAX_OFFSET: i32 = 7;

/// Neighbour offsets of the edge classes: horizontal, vertical, 135° and
/// 45°.
const CLASSES: [[(isize, isize); 2]; 4] = [
    [(-1, 0), (1, 0)],
    [(0, -1), (0, 1)],
    [(-1, -1), (1, 1)],
    [(1, -1), (-1, 1)],
];

/// The SAO parameters of one CTB.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sao {
    pub merge_left: bool,
    pub merge_up: bool,
    /// `SaoTypeIdx` of luma and of both chroma components: 0 off, 1 band,
    /// 2 edge.
    pub kind: [u8; 2],
    /// Edge class of luma and of chroma.
    pub class: [u8; 2],
    pub band: [u8; 3],
    pub offsets: [[i8; 4]; 3],
}

impl Sao {
    fn group(c: usize) -> usize {
        usize::from(c > 0)
    }

    /// Whether any component of this CTB has an offset.
    pub fn uses(&self, luma: bool) -> bool {
        if luma {
            self.kind[0] != 0
        } else {
            self.kind[1] != 0
        }
    }
}

/// Sums of source minus reconstruction, and counts, by class and
/// category, and by band.
#[derive(Clone, Copy)]
struct Stats {
    edge: [[(i64, i64); 4]; 4],
    band: [(i64, i64); 32],
}

fn sign(v: i32) -> i32 {
    v.signum()
}

/// The statistics of the `w`×`h` block at (`x0`, `y0`) of plane `c`.
fn stats(
    src: &Planes,
    rec: &Planes,
    c: usize,
    (x0, y0): (usize, usize),
    (w, h): (usize, usize),
) -> Stats {
    let stride = rec.stride(c);
    let height = rec.height(c);
    let (s, r) = (src.plane(c), rec.plane(c));
    let mut out = Stats {
        edge: [[(0, 0); 4]; 4],
        band: [(0, 0); 32],
    };
    for y in y0..y0 + h {
        for x in x0..x0 + w {
            let at = y * stride + x;
            let v = i32::from(r[at]);
            let diff = i64::from(s[at]) - i64::from(r[at]);
            let band = &mut out.band[(v >> 3) as usize];
            band.0 += diff;
            band.1 += 1;
            for (k, pair) in CLASSES.iter().enumerate() {
                let mut sum = 0;
                let mut inside = true;
                for &(dx, dy) in pair {
                    let (nx, ny) = (x as isize + dx, y as isize + dy);
                    if nx < 0 || ny < 0 || nx as usize >= stride || ny as usize >= height {
                        inside = false;
                        break;
                    }
                    sum += sign(v - i32::from(r[ny as usize * stride + nx as usize]));
                }
                if !inside {
                    continue;
                }
                let cat = match sum {
                    -2 => 0,
                    -1 => 1,
                    1 => 2,
                    2 => 3,
                    _ => continue,
                };
                let e = &mut out.edge[k][cat];
                e.0 += diff;
                e.1 += 1;
            }
        }
    }
    out
}

/// The change in squared error from adding `offset` to `count` samples
/// whose errors sum to `sum`.
fn delta(offset: i32, (sum, count): (i64, i64)) -> f64 {
    let o = i64::from(offset);
    (count * o * o - 2 * o * sum) as f64
}

/// Bits of an `sao_offset_abs` (truncated unary).
fn offset_bits(offset: i32) -> f64 {
    let a = offset.abs();
    f64::from(if a == MAX_OFFSET { a } else { a + 1 })
}

/// The best offset for a group within `lo..=hi` and its cost.
fn best_offset(stat: (i64, i64), lo: i32, hi: i32, lambda: f64) -> (i32, f64) {
    if stat.1 == 0 {
        return (0, lambda * offset_bits(0));
    }
    let mean = (stat.0 as f64 / stat.1 as f64).round() as i32;
    let start = mean.clamp(lo, hi);
    let mut best = (0, lambda * offset_bits(0));
    let step = if start > 0 { -1 } else { 1 };
    let mut o = start;
    while o != 0 {
        let cost = delta(o, stat) + lambda * offset_bits(o);
        if cost < best.1 {
            best = (o, cost);
        }
        o += step;
    }
    best
}

/// One component's choice: (kind, class, band, offsets, cost without the
/// kind bits).
type Choice = (u8, u8, u8, [i8; 4], f64);

fn edge_choice(s: &Stats, class: usize, lambda: f64) -> Choice {
    let mut offsets = [0i8; 4];
    let mut cost = 0.0;
    for cat in 0..4 {
        let (lo, hi) = if cat < 2 {
            (0, MAX_OFFSET)
        } else {
            (-MAX_OFFSET, 0)
        };
        let (o, c) = best_offset(s.edge[class][cat], lo, hi, lambda);
        offsets[cat] = o as i8;
        cost += c;
    }
    (2, class as u8, 0, offsets, cost + lambda * 2.0)
}

fn band_choice(s: &Stats, lambda: f64) -> Choice {
    let mut each = [(0i32, 0f64); 32];
    for (b, e) in each.iter_mut().enumerate() {
        let (o, c) = best_offset(s.band[b], -MAX_OFFSET, MAX_OFFSET, lambda);
        *e = (o, c + if o != 0 { lambda } else { 0.0 });
    }
    let mut best = (0usize, f64::MAX);
    for start in 0..32 {
        let cost: f64 = (0..4).map(|k| each[(start + k) & 31].1).sum();
        if cost < best.1 {
            best = (start, cost);
        }
    }
    let mut offsets = [0i8; 4];
    for (k, o) in offsets.iter_mut().enumerate() {
        *o = each[(best.0 + k) & 31].0 as i8;
    }
    (1, 0, best.0 as u8, offsets, best.1 + lambda * 5.0)
}

/// The distortion change of applying `p` to component `c` with stats `s`.
fn applied(p: &Sao, c: usize, s: &Stats) -> f64 {
    let g = Sao::group(c);
    let offsets = p.offsets[c];
    match p.kind[g] {
        1 => (0..4)
            .map(|k| {
                delta(
                    i32::from(offsets[k]),
                    s.band[(usize::from(p.band[c]) + k) & 31],
                )
            })
            .sum(),
        2 => (0..4)
            .map(|k| delta(i32::from(offsets[k]), s.edge[usize::from(p.class[g])][k]))
            .sum(),
        _ => 0.0,
    }
}

/// Decide the parameters of every CTB of a picture of `log2_ctb` CTBs,
/// with `lambda` for luma and `chroma_lambda` for chroma.
pub fn decide(
    src: &Planes,
    rec: &Planes,
    log2_ctb: u32,
    (lambda, chroma_lambda): (f64, f64),
    threads: usize,
) -> Vec<Sao> {
    let size = 1usize << log2_ctb;
    let cols = src.w.div_ceil(size);
    let rows = src.h.div_ceil(size);
    // The statistics of each CTB, rows shared out among the threads.
    let ctb = |index: usize| -> [Stats; 3] {
        let (row, col) = (index / cols, index % cols);
        std::array::from_fn(|c| {
            let sub = usize::from(c > 0);
            let (x0, y0) = ((col * size) >> sub, (row * size) >> sub);
            let w = (size >> sub).min(rec.stride(c) - x0);
            let h = (size >> sub).min(rec.height(c) - y0);
            stats(src, rec, c, (x0, y0), (w, h))
        })
    };
    let threads = threads.clamp(1, rows);
    let mut all: Vec<Option<[Stats; 3]>> = vec![None; cols * rows];
    if threads == 1 {
        for (i, slot) in all.iter_mut().enumerate() {
            *slot = Some(ctb(i));
        }
    } else {
        let chunk = cols * rows.div_ceil(threads);
        std::thread::scope(|scope| {
            for (k, part) in all.chunks_mut(chunk).enumerate() {
                let ctb = &ctb;
                scope.spawn(move || {
                    for (i, slot) in part.iter_mut().enumerate() {
                        *slot = Some(ctb(k * chunk + i));
                    }
                });
            }
        });
    }
    let mut out: Vec<Sao> = Vec::with_capacity(cols * rows);
    for row in 0..rows {
        for col in 0..cols {
            let Some(st) = all[row * cols + col] else {
                continue;
            };
            let mut p = Sao::default();
            // Luma: off, four edge classes, or bands; one bin says off.
            let mut best: Choice = (0, 0, 0, [0; 4], lambda);
            let candidates = (0..4)
                .map(|class| edge_choice(&st[0], class, lambda))
                .chain(std::iter::once(band_choice(&st[0], lambda)));
            for e in candidates {
                let total = e.4 + lambda * 2.0;
                if total < best.4 {
                    best = (e.0, e.1, e.2, e.3, total);
                }
            }
            p.kind[0] = best.0;
            p.class[0] = best.1;
            p.band[0] = best.2;
            p.offsets[0] = best.3;
            let luma_cost = best.4;
            // Chroma: one kind and class for both components.
            let mut chroma: (u8, u8, [u8; 2], [[i8; 4]; 2], f64) =
                (0, 0, [0; 2], [[0; 4]; 2], chroma_lambda);
            for class in 0..4 {
                let u = edge_choice(&st[1], class, chroma_lambda);
                let v = edge_choice(&st[2], class, chroma_lambda);
                let total = u.4 + v.4;
                if total < chroma.4 {
                    chroma = (2, class as u8, [0; 2], [u.3, v.3], total);
                }
            }
            let u = band_choice(&st[1], chroma_lambda);
            let v = band_choice(&st[2], chroma_lambda);
            if u.4 + v.4 < chroma.4 {
                chroma = (1, 0, [u.2, v.2], [u.3, v.3], u.4 + v.4);
            }
            p.kind[1] = chroma.0;
            p.class[1] = chroma.1;
            p.band[1] = chroma.2[0];
            p.band[2] = chroma.2[1];
            p.offsets[1] = chroma.3[0];
            p.offsets[2] = chroma.3[1];
            // A neighbour's parameters instead, for a bin or two.
            let index = row * cols + col;
            let flags = f64::from(u8::from(col > 0) + u8::from(row > 0));
            let mut chosen = p;
            let mut chosen_cost = luma_cost + chroma.4 + lambda * flags;
            let merged = |q: &Sao| -> f64 { (0..3).map(|c| applied(q, c, &st[c])).sum() };
            if col > 0 {
                let q = Sao {
                    merge_left: true,
                    merge_up: false,
                    ..out[index - 1]
                };
                let cost = merged(&q) + lambda;
                if cost < chosen_cost {
                    chosen = q;
                    chosen_cost = cost;
                }
            }
            if row > 0 {
                let q = Sao {
                    merge_left: false,
                    merge_up: true,
                    ..out[index - cols]
                };
                let cost = merged(&q) + lambda * flags;
                if cost < chosen_cost {
                    chosen = q;
                }
            }
            out.push(chosen);
        }
    }
    out
}

/// `sao( rx, ry )` of a CTB with `left` and `up` neighbours in the slice,
/// for the components `on` (luma, chroma).
pub fn write<B: Bins>(b: &mut B, p: &Sao, left: bool, up: bool, on: (bool, bool)) {
    if left {
        b.bin(ctx::SAO_MERGE, p.merge_left);
        if p.merge_left {
            return;
        }
    }
    if up {
        b.bin(ctx::SAO_MERGE, p.merge_up);
        if p.merge_up {
            return;
        }
    }
    for c in 0..3 {
        if (c == 0 && !on.0) || (c > 0 && !on.1) {
            continue;
        }
        let g = Sao::group(c);
        let kind = p.kind[g];
        if c < 2 {
            b.bin(ctx::SAO_TYPE, kind != 0);
            if kind != 0 {
                b.bypass(kind == 2);
            }
        }
        if kind == 0 {
            continue;
        }
        for &o in &p.offsets[c] {
            let a = i32::from(o).unsigned_abs();
            for i in 0..MAX_OFFSET as u32 {
                b.bypass(a > i);
                if a == i {
                    break;
                }
            }
        }
        if kind == 1 {
            for &o in &p.offsets[c] {
                if o != 0 {
                    b.bypass(o < 0);
                }
            }
            b.bypass_bits(u32::from(p.band[c]), 5);
        } else if c < 2 {
            b.bypass_bits(u32::from(p.class[g]), 2);
        }
    }
}
