//! Coding unit syntax (clauses 7.3.8.4 to 7.3.8.12) written as bins.
//!
//! The same functions price a candidate on an [`super::cabac::Estimator`]
//! and write the chosen one on the [`super::cabac::Writer`].

use super::cabac::Bins;
use super::pic::{Maps, Motion};
use super::tables::{GROUP_IDX, MIN_IN_GROUP, SCAN4, SIG_PATTERN, SIG4, SUB_SCANS};
use crate::cabac as ctx;

/// What the slice says that the syntax of a coding unit depends on.
#[derive(Clone, Copy, Debug)]
pub struct SliceInfo {
    pub intra_only: bool,
    pub b: bool,
    pub max_merge: u32,
    pub refs: [u32; 2],
    pub log2_min_cb: u32,
    pub sign_hiding: bool,
}

/// How a coding unit is predicted, as its syntax says it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pred {
    /// Luma mode, `intra_chroma_pred_mode` (4: the luma mode) and the
    /// chroma mode it gives.
    Intra {
        luma: u8,
        chroma_code: u8,
        chroma: u8,
    },
    Skip {
        merge: u8,
    },
    /// Merged motion with a residual.
    Merge {
        merge: u8,
    },
    Amvp {
        mvd: [[i32; 2]; 2],
        mvp: [u8; 2],
    },
}

/// One transform unit: coded block flags and levels by component (raster
/// order, empty when not coded).
#[derive(Clone, Debug, Default)]
pub struct Tu {
    pub cbf: [bool; 3],
    pub levels: [Vec<i32>; 3],
}

/// A coding unit as decided.
#[derive(Clone, Debug)]
pub struct Cu {
    pub x: usize,
    pub y: usize,
    pub log2: u32,
    pub pred: Pred,
    pub motion: Motion,
    /// One unit, or four 32×32 units for a 64×64 coding unit.
    pub tus: Vec<Tu>,
}

impl Cu {
    pub fn intra(&self) -> bool {
        matches!(self.pred, Pred::Intra { .. })
    }

    pub fn has_residual(&self) -> bool {
        self.tus.iter().any(|t| t.cbf.iter().any(|&c| c))
    }
}

/// `split_cu_flag`.
pub fn split_flag<B: Bins>(
    b: &mut B,
    maps: &Maps,
    (x, y): (usize, usize),
    depth: u32,
    split: bool,
) {
    let mut inc = 0;
    if maps.available((x, y), x as isize - 1, y as isize)
        && u32::from(maps.at(x - 1, y).depth) > depth
    {
        inc += 1;
    }
    if maps.available((x, y), x as isize, y as isize - 1)
        && u32::from(maps.at(x, y - 1).depth) > depth
    {
        inc += 1;
    }
    b.bin(ctx::SPLIT_CU + inc, split);
}

/// The three most probable luma modes of a block at (`x`, `y`) (clause
/// 8.4.2).
pub fn mpm(maps: &Maps, (x, y): (usize, usize), log2_ctb: u32) -> [u8; 3] {
    let cand = |nx: isize, ny: isize, above: bool| -> u8 {
        if !maps.available((x, y), nx, ny) {
            return 1;
        }
        // Above the CTB row is not used.
        if above && (ny as usize) < ((y >> log2_ctb) << log2_ctb) {
            return 1;
        }
        let info = maps.at(nx as usize, ny as usize);
        if !info.intra { 1 } else { info.mode }
    };
    let a = cand(x as isize - 1, y as isize, false);
    let b = cand(x as isize, y as isize - 1, true);
    if a == b {
        if a < 2 {
            [0, 1, 26]
        } else {
            [a, 2 + ((a + 29) % 32), 2 + ((a - 2 + 1) % 32)]
        }
    } else {
        let c = if a != 0 && b != 0 {
            0
        } else if a != 1 && b != 1 {
            1
        } else {
            26
        };
        [a, b, c]
    }
}

/// The bins of `intra_chroma_pred_mode` 4 select the luma mode; 0 to 3
/// select planar, vertical, horizontal and DC, or mode 34 in place of
/// the one equal to the luma mode.
pub fn chroma_mode(code: u8, luma: u8) -> u8 {
    if code == 4 {
        return luma;
    }
    let mode = [0u8, 26, 10, 1][usize::from(code)];
    if mode == luma { 34 } else { mode }
}

/// One coding unit (its `split_cu_flag` written by the caller).
pub fn coding_unit<B: Bins>(b: &mut B, s: &SliceInfo, maps: &Maps, cu: &Cu, log2_ctb: u32) {
    let (x, y) = (cu.x, cu.y);
    if !s.intra_only {
        let mut inc = 0;
        if maps.available((x, y), x as isize - 1, y as isize) && maps.at(x - 1, y).skip {
            inc += 1;
        }
        if maps.available((x, y), x as isize, y as isize - 1) && maps.at(x, y - 1).skip {
            inc += 1;
        }
        b.bin(ctx::SKIP + inc, matches!(cu.pred, Pred::Skip { .. }));
    }
    if let Pred::Skip { merge } = cu.pred {
        merge_idx(b, s, merge);
        return;
    }
    let intra = cu.intra();
    if !s.intra_only {
        b.bin(ctx::PRED_MODE, intra);
    }
    if !intra || cu.log2 == s.log2_min_cb {
        // part_mode: 2N×2N.
        b.bin(ctx::PART_MODE, true);
    }
    match cu.pred {
        Pred::Intra {
            luma, chroma_code, ..
        } => {
            let list = mpm(maps, (x, y), log2_ctb);
            let found = list.iter().position(|&m| m == luma);
            b.bin(ctx::PREV_INTRA, found.is_some());
            if let Some(idx) = found {
                b.bypass(idx > 0);
                if idx > 0 {
                    b.bypass(idx > 1);
                }
            } else {
                let mut sorted = list;
                sorted.sort_unstable();
                let mut rem = luma;
                for &m in &sorted {
                    if luma > m {
                        rem -= 1;
                    }
                }
                b.bypass_bits(u32::from(rem), 5);
            }
            if chroma_code == 4 {
                b.bin(ctx::CHROMA_PRED, false);
            } else {
                b.bin(ctx::CHROMA_PRED, true);
                b.bypass_bits(u32::from(chroma_code), 2);
            }
        }
        Pred::Merge { merge } => {
            b.bin(ctx::MERGE_FLAG, true);
            merge_idx(b, s, merge);
        }
        Pred::Amvp { mvd, mvp } => {
            b.bin(ctx::MERGE_FLAG, false);
            let dir = cu.motion.dir();
            if s.b {
                let depth = (log2_ctb - cu.log2) as usize;
                b.bin(ctx::INTER_PRED + depth, dir == 3);
                if dir != 3 {
                    b.bin(ctx::INTER_PRED + 4, dir == 2);
                }
            }
            for list in 0..2 {
                if dir & (1 << list) == 0 {
                    continue;
                }
                ref_idx(b, s.refs[list], cu.motion.ref_idx[list] as u32);
                mvd_coding(b, mvd[list]);
                b.bin(ctx::MVP_FLAG, mvp[list] != 0);
            }
        }
        Pred::Skip { .. } => {}
    }
    let has = cu.has_residual();
    if !intra && !matches!(cu.pred, Pred::Merge { .. }) {
        b.bin(ctx::RQT_ROOT_CBF, has);
        if !has {
            return;
        }
    }
    transform_tree(b, s, cu);
}

fn merge_idx<B: Bins>(b: &mut B, s: &SliceInfo, merge: u8) {
    if s.max_merge <= 1 {
        return;
    }
    let merge = u32::from(merge);
    b.bin(ctx::MERGE_IDX, merge > 0);
    if merge > 0 {
        let max = s.max_merge - 1;
        for i in 1..max {
            b.bypass(merge > i);
            if merge == i {
                break;
            }
        }
    }
}

fn ref_idx<B: Bins>(b: &mut B, count: u32, idx: u32) {
    if count <= 1 {
        return;
    }
    let max = count - 1;
    for i in 0..max {
        let one = idx > i;
        if i < 2 {
            b.bin(ctx::REF_IDX + i as usize, one);
        } else {
            b.bypass(one);
        }
        if !one {
            break;
        }
    }
}

fn mvd_coding<B: Bins>(b: &mut B, mvd: [i32; 2]) {
    let abs = [mvd[0].unsigned_abs(), mvd[1].unsigned_abs()];
    b.bin(ctx::MVD_G0, abs[0] > 0);
    b.bin(ctx::MVD_G0, abs[1] > 0);
    for &a in &abs {
        if a > 0 {
            b.bin(ctx::MVD_G1, a > 1);
        }
    }
    for c in 0..2 {
        if abs[c] == 0 {
            continue;
        }
        if abs[c] > 1 {
            exp_golomb(b, abs[c] - 2, 1);
        }
        b.bypass(mvd[c] < 0);
    }
}

/// `k`-th order Exp-Golomb as bypass bins (clause 9.3.3.5).
fn exp_golomb<B: Bins>(b: &mut B, mut value: u32, mut k: u32) {
    while value >= (1 << k) {
        b.bypass(true);
        value -= 1 << k;
        k += 1;
    }
    b.bypass(false);
    if k > 0 {
        b.bypass_bits(value, k);
    }
}

fn transform_tree<B: Bins>(b: &mut B, s: &SliceInfo, cu: &Cu) {
    let intra = cu.intra();
    if cu.log2 == 6 {
        // Split without a flag: 64 is above the largest transform.
        let cb = cu.tus.iter().any(|t| t.cbf[1]);
        let cr = cu.tus.iter().any(|t| t.cbf[2]);
        b.bin(ctx::CBF_CHROMA, cb);
        b.bin(ctx::CBF_CHROMA, cr);
        for tu in &cu.tus {
            if cb {
                b.bin(ctx::CBF_CHROMA + 1, tu.cbf[1]);
            }
            if cr {
                b.bin(ctx::CBF_CHROMA + 1, tu.cbf[2]);
            }
            b.bin(ctx::CBF_LUMA, tu.cbf[0]);
            transform_unit(b, s, cu, tu, 5);
        }
        return;
    }
    let tu = &cu.tus[0];
    b.bin(ctx::CBF_CHROMA, tu.cbf[1]);
    b.bin(ctx::CBF_CHROMA, tu.cbf[2]);
    if intra || tu.cbf[1] || tu.cbf[2] {
        b.bin(ctx::CBF_LUMA + 1, tu.cbf[0]);
    }
    transform_unit(b, s, cu, tu, cu.log2);
}

/// `scanIdx` (clause 7.4.9.11) of a block of `log2` with intra mode `mode`.
pub fn scan_idx(intra: bool, log2: u32, chroma: bool, mode: u8) -> usize {
    if intra && (log2 == 2 || (log2 == 3 && !chroma)) {
        if (6..=14).contains(&mode) {
            return 2;
        }
        if (22..=30).contains(&mode) {
            return 1;
        }
    }
    0
}

fn transform_unit<B: Bins>(b: &mut B, s: &SliceInfo, cu: &Cu, tu: &Tu, log2: u32) {
    let (luma, chroma) = match cu.pred {
        Pred::Intra { luma, chroma, .. } => (luma, chroma),
        _ => (0, 0),
    };
    let intra = cu.intra();
    if tu.cbf[0] {
        let scan = scan_idx(intra, log2, false, luma);
        residual(b, &tu.levels[0], log2, false, scan, s.sign_hiding);
    }
    for c in 1..3 {
        if tu.cbf[c] {
            let scan = scan_idx(intra, log2 - 1, true, chroma);
            residual(b, &tu.levels[c], log2 - 1, true, scan, s.sign_hiding);
        }
    }
}

/// `coeff_abs_level_remaining` (clause 9.3.3.11).
pub fn level_remaining<B: Bins>(b: &mut B, value: u32, rice: u32) {
    if value < (4 << rice) {
        let prefix = value >> rice;
        for _ in 0..prefix {
            b.bypass(true);
        }
        b.bypass(false);
        if rice > 0 {
            b.bypass_bits(value & ((1 << rice) - 1), rice);
        }
    } else {
        let u = value - (2 << rice);
        let m = 31 - (u >> rice).leading_zeros();
        for _ in 0..m + 3 {
            b.bypass(true);
        }
        b.bypass(false);
        b.bypass_bits(u - ((1 << m) << rice), m + rice);
    }
}

/// The scan position (sub-block, position in it) of the last coded level.
pub fn last_position(levels: &[i32], log2: u32, scan: usize) -> Option<(usize, usize)> {
    let n = 1usize << log2;
    let log2s = log2 as usize - 2;
    let subs = &SUB_SCANS[log2s][scan];
    let scan4 = &SCAN4[scan];
    for i in (0..1usize << (2 * log2s)).rev() {
        let (xs, ys) = (usize::from(subs[i].0), usize::from(subs[i].1));
        for p in (0..16).rev() {
            let (xp, yp) = scan4[p];
            let (x, y) = (xs * 4 + usize::from(xp), ys * 4 + usize::from(yp));
            if levels[y * n + x] != 0 {
                return Some((i, p));
            }
        }
    }
    None
}

/// `residual_coding()` of a block with at least one level (clause
/// 7.3.8.11). With sign hiding, the caller has made the parity of each
/// sub-block whose sign is hidden say that sign.
pub fn residual<B: Bins>(
    b: &mut B,
    levels: &[i32],
    log2: u32,
    chroma: bool,
    scan: usize,
    sign_hiding: bool,
) {
    let n = 1usize << log2;
    let log2s = log2 as usize - 2;
    let sub = 1usize << log2s;
    let subs = &SUB_SCANS[log2s][scan];
    let scan4 = &SCAN4[scan];
    let Some((last_sub, last_pos)) = last_position(levels, log2, scan) else {
        return;
    };
    let (xs, ys) = (usize::from(subs[last_sub].0), usize::from(subs[last_sub].1));
    let (xp, yp) = scan4[last_pos];
    let mut last = (xs * 4 + usize::from(xp), ys * 4 + usize::from(yp));
    if scan == 2 {
        last = (last.1, last.0);
    }
    let (offset, shift) = if chroma {
        (15, log2 as usize - 2)
    } else {
        (
            3 * (log2 as usize - 2) + ((log2 as usize - 1) >> 2),
            (log2 as usize + 1) >> 2,
        )
    };
    let max = (log2 as usize) * 2 - 1;
    let px = usize::from(GROUP_IDX[last.0]);
    let py = usize::from(GROUP_IDX[last.1]);
    for (prefix, base) in [(px, ctx::LAST_X), (py, ctx::LAST_Y)] {
        for i in 0..prefix {
            b.bin(base + offset + (i >> shift), true);
        }
        if prefix < max {
            b.bin(base + offset + (prefix >> shift), false);
        }
    }
    for (prefix, value) in [(px, last.0), (py, last.1)] {
        if prefix > 3 {
            let bits = (prefix >> 1) - 1;
            let suffix = value - usize::from(MIN_IN_GROUP[prefix]);
            b.bypass_bits(suffix as u32, bits as u32);
        }
    }
    let mut csbf = 0u64;
    let mut greater1_state = 1u32;
    for i in (0..=last_sub).rev() {
        let (xs, ys) = (usize::from(subs[i].0), usize::from(subs[i].1));
        let mut lv = [0i32; 16];
        for (p, l) in lv.iter_mut().enumerate() {
            let (xp, yp) = scan4[p];
            *l = levels[(ys * 4 + usize::from(yp)) * n + xs * 4 + usize::from(xp)];
        }
        let right = xs + 1 < sub && csbf >> (ys * 8 + xs + 1) & 1 != 0;
        let below = ys + 1 < sub && csbf >> ((ys + 1) * 8 + xs) & 1 != 0;
        let any = lv.iter().any(|&l| l != 0);
        let mut infer_dc = false;
        if i < last_sub && i > 0 {
            let inc = usize::from(right || below) + if chroma { 2 } else { 0 };
            b.bin(ctx::CODED_SUB_BLOCK + inc, any);
            if !any {
                continue;
            }
            infer_dc = true;
        }
        csbf |= 1 << (ys * 8 + xs);
        let prev = usize::from(right) | (usize::from(below) << 1);
        let (table, base): (&[u8; 16], usize) = if log2 == 2 {
            (&SIG4[scan], ctx::SIG_COEFF + if chroma { 27 } else { 0 })
        } else {
            let base = if chroma {
                27 + if log2 == 3 { 9 } else { 12 }
            } else {
                (if xs + ys > 0 { 3 } else { 0 })
                    + if log2 == 3 {
                        if scan == 0 { 9 } else { 15 }
                    } else {
                        21
                    }
            };
            (&SIG_PATTERN[scan][prev], ctx::SIG_COEFF + base)
        };
        let dc_ctx = ctx::SIG_COEFF + if chroma { 27 } else { 0 };
        // Scan positions holding a level, highest first.
        let mut sig = [0u8; 16];
        let mut count = 0usize;
        let start = if i == last_sub {
            sig[0] = last_pos as u8;
            count = 1;
            last_pos as isize - 1
        } else {
            15
        };
        let mut p = start;
        while p >= 0 {
            let pu = p as usize;
            let on = lv[pu] != 0;
            if pu == 0 && infer_dc {
                // Inferred: the sub-block has a level and none before.
            } else {
                let c = if pu == 0 && log2 > 2 && i == 0 {
                    dc_ctx
                } else {
                    base + usize::from(table[pu])
                };
                b.bin(c, on);
                infer_dc &= !on;
            }
            if on {
                sig[count] = pu as u8;
                count += 1;
            }
            p -= 1;
        }
        let mut ctx_set = if i == 0 || chroma { 0 } else { 2 };
        if greater1_state == 0 {
            ctx_set += 1;
        }
        greater1_state = 1;
        const G1_NEXT: [u32; 8] = [0, 0, 2, 0, 3, 0, 3, 0];
        let g1_base = ctx::GREATER1 + ctx_set * 4 + if chroma { 16 } else { 0 };
        let mut first_g1 = None;
        let mut greater1 = [false; 16];
        for k in 0..count.min(8) {
            let f = lv[usize::from(sig[k])].unsigned_abs() > 1;
            greater1[k] = f;
            b.bin(g1_base + greater1_state as usize, f);
            greater1_state = G1_NEXT[(greater1_state as usize & 3) * 2 + usize::from(f)];
            if f && first_g1.is_none() {
                first_g1 = Some(k);
            }
        }
        let mut greater2 = false;
        if let Some(k) = first_g1 {
            greater2 = lv[usize::from(sig[k])].unsigned_abs() > 2;
            b.bin(
                ctx::GREATER2 + ctx_set + if chroma { 4 } else { 0 },
                greater2,
            );
        }
        let hidden = sign_hiding && usize::from(sig[0]) - usize::from(sig[count - 1]) > 3;
        let coded_signs = if hidden { count - 1 } else { count };
        let mut signs = 0u32;
        for &pos in &sig[..coded_signs] {
            signs = signs << 1 | u32::from(lv[usize::from(pos)] < 0);
        }
        b.bypass_bits(signs, coded_signs as u32);
        let mut rice = 0u32;
        for k in 0..count {
            let mut base = 1 + u32::from(greater1[k]);
            if Some(k) == first_g1 {
                base += u32::from(greater2);
            }
            let needs = if k < 8 {
                if Some(k) == first_g1 { 3 } else { 2 }
            } else {
                1
            };
            if base == needs {
                let level = lv[usize::from(sig[k])].unsigned_abs();
                let rem = level - base;
                level_remaining(b, rem, rice);
                if level > 3 * (1 << rice) {
                    rice = (rice + 1).min(4);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{level_remaining, residual};
    use crate::cabac::{Cabac, init_contexts};
    use crate::enc::cabac::{Bins, Writer};

    #[test]
    fn level_remaining_matches_the_decoder() {
        let ctx = init_contexts(0, 30);
        let mut w = Writer::new(ctx);
        let cases: Vec<(u32, u32)> = (0..5)
            .flat_map(|rice| {
                [0u32, 1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 63, 100, 1000, 32_000]
                    .into_iter()
                    .map(move |v| (v, rice))
            })
            .collect();
        for &(v, rice) in &cases {
            level_remaining(&mut w, v, rice);
        }
        w.terminate(true);
        let data = w.finish();
        let mut r = Cabac::new(&data, ctx);
        for &(v, rice) in &cases {
            let mut prefix = 0;
            while r.bypass() {
                prefix += 1;
            }
            let got = if prefix <= 3 {
                (prefix << rice) + r.bypass_bits(rice)
            } else {
                let extra = prefix - 3 + rice;
                (((1u32 << (prefix - 3)) + 2) << rice) + r.bypass_bits(extra)
            };
            assert_eq!(got, v, "rice {rice}");
        }
    }

    #[test]
    fn residual_of_every_scan_writes_bins() {
        let ctx = init_contexts(0, 30);
        for log2 in 2..=5u32 {
            let n = 1usize << log2;
            for scan in 0..3 {
                if log2 > 3 && scan > 0 {
                    continue;
                }
                let mut levels = vec![0i32; n * n];
                levels[0] = 5;
                levels[n + 1] = -2;
                levels[n * n - 1] = 1;
                let mut w = Writer::new(ctx);
                residual(&mut w, &levels, log2, false, scan, true);
                w.terminate(true);
                assert!(!w.finish().is_empty());
            }
        }
    }
}
