//! Block distortion: sum of absolute differences, of squared differences,
//! and of Hadamard-transformed differences (SATD).

/// A `w`×`h` block of samples, rows `stride` apart.
#[derive(Clone, Copy)]
pub struct Block<'a> {
    pub data: &'a [u8],
    pub stride: usize,
}

impl<'a> Block<'a> {
    pub fn new(data: &'a [u8], stride: usize) -> Self {
        Self { data, stride }
    }

    #[inline(always)]
    fn row(&self, y: usize, w: usize) -> &'a [u8] {
        &self.data[y * self.stride..y * self.stride + w]
    }
}

pub fn sad(a: Block<'_>, b: Block<'_>, w: usize, h: usize) -> u32 {
    let mut sum = 0u32;
    for y in 0..h {
        sum += a
            .row(y, w)
            .iter()
            .zip(b.row(y, w))
            .map(|(&p, &q)| u32::from(p.abs_diff(q)))
            .sum::<u32>();
    }
    sum
}

pub fn ssd(a: Block<'_>, b: Block<'_>, w: usize, h: usize) -> u64 {
    let mut sum = 0u64;
    for y in 0..h {
        sum += u64::from(
            a.row(y, w)
                .iter()
                .zip(b.row(y, w))
                .map(|(&p, &q)| {
                    let d = u32::from(p.abs_diff(q));
                    d * d
                })
                .sum::<u32>(),
        );
    }
    sum
}

/// SATD of one 8×8 difference block, halved as x264 and HM scale it.
fn hadamard8(d: &mut [i32; 64]) -> u32 {
    for row in d.as_chunks_mut::<8>().0 {
        let mut t = [0i32; 8];
        for i in 0..4 {
            t[i] = row[i] + row[i + 4];
            t[i + 4] = row[i] - row[i + 4];
        }
        let mut u = [0i32; 8];
        for i in [0, 1, 4, 5] {
            u[i] = t[i] + t[i + 2];
            u[i + 2] = t[i] - t[i + 2];
        }
        for i in (0..8).step_by(2) {
            row[i] = u[i] + u[i + 1];
            row[i + 1] = u[i] - u[i + 1];
        }
    }
    let mut sum = 0u32;
    for x in 0..8 {
        let col = |r: usize| d[r * 8 + x];
        let mut t = [0i32; 8];
        for i in 0..4 {
            t[i] = col(i) + col(i + 4);
            t[i + 4] = col(i) - col(i + 4);
        }
        let mut u = [0i32; 8];
        for i in [0, 1, 4, 5] {
            u[i] = t[i] + t[i + 2];
            u[i + 2] = t[i] - t[i + 2];
        }
        for i in (0..8).step_by(2) {
            sum += (u[i] + u[i + 1]).unsigned_abs() + (u[i] - u[i + 1]).unsigned_abs();
        }
    }
    (sum + 2) >> 2
}

fn hadamard4(d: &mut [i32; 16]) -> u32 {
    for row in d.as_chunks_mut::<4>().0 {
        let (a, b) = (row[0] + row[2], row[0] - row[2]);
        let (c, e) = (row[1] + row[3], row[1] - row[3]);
        row[0] = a + c;
        row[1] = a - c;
        row[2] = b + e;
        row[3] = b - e;
    }
    let mut sum = 0u32;
    for x in 0..4 {
        let (a, b) = (d[x] + d[8 + x], d[x] - d[8 + x]);
        let (c, e) = (d[4 + x] + d[12 + x], d[4 + x] - d[12 + x]);
        sum += (a + c).unsigned_abs()
            + (a - c).unsigned_abs()
            + (b + e).unsigned_abs()
            + (b - e).unsigned_abs();
    }
    (sum + 1) >> 1
}

/// SATD over 8×8 tiles, or 4×4 tiles when an edge is 4.
pub fn satd(a: Block<'_>, b: Block<'_>, w: usize, h: usize) -> u32 {
    let mut sum = 0;
    if w.is_multiple_of(8) && h.is_multiple_of(8) {
        for by in (0..h).step_by(8) {
            for bx in (0..w).step_by(8) {
                let mut d = [0i32; 64];
                for y in 0..8 {
                    let ra = &a.data[(by + y) * a.stride + bx..][..8];
                    let rb = &b.data[(by + y) * b.stride + bx..][..8];
                    for x in 0..8 {
                        d[y * 8 + x] = i32::from(ra[x]) - i32::from(rb[x]);
                    }
                }
                sum += hadamard8(&mut d);
            }
        }
    } else {
        for by in (0..h).step_by(4) {
            for bx in (0..w).step_by(4) {
                let mut d = [0i32; 16];
                for y in 0..4 {
                    let ra = &a.data[(by + y) * a.stride + bx..][..4];
                    let rb = &b.data[(by + y) * b.stride + bx..][..4];
                    for x in 0..4 {
                        d[y * 4 + x] = i32::from(ra[x]) - i32::from(rb[x]);
                    }
                }
                sum += hadamard4(&mut d);
            }
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::{Block, sad, satd, ssd};

    #[test]
    fn equal_blocks_cost_nothing() {
        let a = [7u8; 256];
        let b = Block::new(&a, 16);
        assert_eq!(sad(b, b, 16, 16), 0);
        assert_eq!(ssd(b, b, 16, 16), 0);
        assert_eq!(satd(b, b, 16, 16), 0);
    }

    #[test]
    fn a_dc_offset_costs_its_area() {
        let a = [10u8; 64];
        let c = [12u8; 64];
        let (a, c) = (Block::new(&a, 8), Block::new(&c, 8));
        assert_eq!(sad(a, c, 8, 8), 128);
        assert_eq!(ssd(a, c, 8, 8), 256);
        // A flat difference of 2 is one Hadamard coefficient of 128, halved
        // and halved again.
        assert_eq!(satd(a, c, 8, 8), 32);
        assert_eq!(satd(a, c, 4, 4), 16);
    }
}
