//! Intra reference samples from the reconstruction (clause 8.4.4.2.2),
//! and the prediction of a block with the decoder's own prediction code.

use super::pic::{Maps, Planes};
use crate::intra::{self, Refs};

/// The unfiltered reference samples of the `n`×`n` block of plane `c` at
/// plane position (`px`, `py`), as a decoder sees them: samples of blocks
/// not yet coded, or outside the picture, substituted.
pub fn refs(recon: &Planes, maps: &Maps, c: usize, (px, py): (usize, usize), n: usize) -> Refs {
    let sub = usize::from(c > 0);
    let plane = recon.plane(c);
    let stride = recon.stride(c);
    let here = (px << sub, py << sub);
    let unit = 4 >> sub;
    let mut refs = Refs::new(n);
    let mut all = true;
    let avail = |x: isize, y: isize| -> bool { maps.available(here, x << sub, y << sub) };
    for k in 0..2 * n / unit {
        let y = py + k * unit;
        if px > 0 && avail(px as isize - 1, y as isize) {
            for j in 0..unit {
                let idx = refs.left((k * unit + j) as i32);
                refs.samples[idx] = i32::from(plane[(y + j) * stride + px - 1]);
                refs.available[idx] = true;
            }
        } else {
            all = false;
        }
    }
    if px > 0 && py > 0 && avail(px as isize - 1, py as isize - 1) {
        let idx = refs.left(-1);
        refs.samples[idx] = i32::from(plane[(py - 1) * stride + px - 1]);
        refs.available[idx] = true;
    } else {
        all = false;
    }
    for k in 0..2 * n / unit {
        let x = px + k * unit;
        if py > 0 && avail(x as isize, py as isize - 1) {
            let row = &plane[(py - 1) * stride + x..][..unit];
            for (j, &s) in row.iter().enumerate() {
                let idx = refs.top((k * unit + j) as i32);
                refs.samples[idx] = i32::from(s);
                refs.available[idx] = true;
            }
        } else {
            all = false;
        }
    }
    if !all {
        refs.substitute(8);
    }
    refs
}

/// Predict an `n`×`n` block of plane `c` in `mode` from unfiltered
/// `refs` into `dst` (rows `n` apart).
pub fn predict(refs: &Refs, c: usize, mode: u8, dst: &mut [u8]) {
    let mut r = Refs::new(refs.n);
    let len = 4 * refs.n + 1;
    r.samples[..len].copy_from_slice(&refs.samples[..len]);
    if c == 0 {
        intra::filter(&mut r, mode, true, 8);
    }
    intra::predict(&r, mode, c == 0, 8, dst, refs.n);
}

#[cfg(test)]
mod tests {
    use super::{predict, refs};
    use crate::enc::pic::{Maps, Planes};

    #[test]
    fn the_first_block_predicts_mid_grey() {
        let recon = Planes::new(64, 64);
        let maps = Maps::new(64, 64, 6);
        let r = refs(&recon, &maps, 0, (0, 0), 8);
        let mut out = [0u8; 64];
        for mode in 0..35 {
            predict(&r, 0, mode, &mut out);
            assert!(out.iter().all(|&s| s == 128), "mode {mode}");
        }
    }

    #[test]
    fn a_left_neighbour_feeds_horizontal_prediction() {
        let mut recon = Planes::new(64, 64);
        for y in 0..64 {
            for x in 0..64 {
                recon.y[y * 64 + x] = (y * 3) as u8;
            }
        }
        let mut maps = Maps::new(64, 64, 6);
        maps.clear();
        let r = refs(&recon, &maps, 0, (8, 0), 8);
        let mut out = [0u8; 64];
        predict(&r, 0, 10, &mut out);
        for y in 0..8 {
            assert_eq!(out[y * 8 + 7], (y * 3) as u8);
        }
    }
}
