//! A picture under way: its planes, and what each 4×4 luma block of it
//! holds for the decisions and syntax of the blocks after it.

/// Three 8-bit 4:2:0 planes of the coded size, rows a plane's width apart.
#[derive(Clone)]
pub struct Planes {
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub w: usize,
    pub h: usize,
}

impl Planes {
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            y: vec![0; w * h],
            u: vec![128; w * h / 4],
            v: vec![128; w * h / 4],
            w,
            h,
        }
    }

    pub fn plane(&self, c: usize) -> &[u8] {
        match c {
            0 => &self.y,
            1 => &self.u,
            _ => &self.v,
        }
    }

    pub fn plane_mut(&mut self, c: usize) -> &mut [u8] {
        match c {
            0 => &mut self.y,
            1 => &mut self.u,
            _ => &mut self.v,
        }
    }

    pub fn stride(&self, c: usize) -> usize {
        if c == 0 { self.w } else { self.w / 2 }
    }

    pub fn height(&self, c: usize) -> usize {
        if c == 0 { self.h } else { self.h / 2 }
    }

    /// Copy the luma area at (`x`, `y`) of `w`×`h` from `from`, chroma
    /// with it.
    pub fn copy_area(&mut self, from: &Planes, (x, y): (usize, usize), (w, h): (usize, usize)) {
        for c in 0..3 {
            let sub = usize::from(c > 0);
            let stride = self.stride(c);
            let (cx, cy) = (x >> sub, y >> sub);
            let cw = (w >> sub).min(stride.saturating_sub(cx));
            let ch = (h >> sub).min(self.height(c).saturating_sub(cy));
            let src = from.plane(c);
            let dst = self.plane_mut(c);
            for row in cy..cy + ch {
                let at = row * stride + cx;
                dst[at..at + cw].copy_from_slice(&src[at..at + cw]);
            }
        }
    }

    /// Write a `w`×`h` block from `src` (rows `w` apart) at (`x`, `y`).
    pub fn write(&mut self, c: usize, (x, y): (usize, usize), (w, h): (usize, usize), src: &[u8]) {
        let stride = self.stride(c);
        let plane = self.plane_mut(c);
        for row in 0..h {
            plane[(y + row) * stride + x..][..w].copy_from_slice(&src[row * w..row * w + w]);
        }
    }
}

/// Motion of one prediction block: a vector and reference index per list,
/// index -1 for a list not used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Motion {
    pub mv: [[i16; 2]; 2],
    pub ref_idx: [i8; 2],
}

impl Default for Motion {
    fn default() -> Self {
        Self {
            mv: [[0; 2]; 2],
            ref_idx: [-1, -1],
        }
    }
}

impl Motion {
    pub fn uses(&self, list: usize) -> bool {
        self.ref_idx[list] >= 0
    }

    /// 1 for list 0 only, 2 for list 1 only, 3 for both.
    pub fn dir(&self) -> u8 {
        u8::from(self.uses(0)) | u8::from(self.uses(1)) << 1
    }
}

/// What a 4×4 luma block holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Info {
    pub depth: u8,
    pub skip: bool,
    pub intra: bool,
    /// Luma intra mode, for the most probable modes of later blocks.
    pub mode: u8,
    /// The luma transform block has a coded coefficient.
    pub cbf: bool,
    pub motion: Motion,
    /// The transform block and the prediction block it lies in, for the
    /// deblocking edges.
    pub tu: u32,
    pub pu: u32,
    pub qp: i8,
}

/// The block map and the z-scan order that says which blocks come first.
pub struct Maps {
    pub w4: usize,
    pub h4: usize,
    pub log2_ctb: u32,
    pub ctb_cols: usize,
    pub info: Vec<Info>,
    /// Z-scan index of each 4×4 block inside its CTB.
    zorder: Vec<u16>,
}

impl Maps {
    pub fn new(w: usize, h: usize, log2_ctb: u32) -> Self {
        let (w4, h4) = (w / 4, h / 4);
        let side = 1usize << (log2_ctb - 2);
        let mut zorder = vec![0u16; side * side];
        for y in 0..side {
            for x in 0..side {
                let mut z = 0u16;
                for bit in 0..8 {
                    z |= (((x >> bit) & 1) as u16) << (2 * bit);
                    z |= (((y >> bit) & 1) as u16) << (2 * bit + 1);
                }
                zorder[y * side + x] = z;
            }
        }
        Self {
            w4,
            h4,
            log2_ctb,
            ctb_cols: w.div_ceil(1 << log2_ctb),
            info: vec![Info::default(); w4 * h4],
            zorder,
        }
    }

    #[inline]
    pub fn at(&self, x: usize, y: usize) -> &Info {
        &self.info[(y >> 2) * self.w4 + (x >> 2)]
    }

    /// Set every 4×4 block of the luma area to `info`.
    pub fn fill(&mut self, (x, y): (usize, usize), (w, h): (usize, usize), info: Info) {
        let (x4, y4) = (x >> 2, y >> 2);
        let w4 = (w >> 2).min(self.w4 - x4);
        let h4 = (h >> 2).min(self.h4.saturating_sub(y4));
        for row in y4..y4 + h4 {
            self.info[row * self.w4 + x4..][..w4].fill(info);
        }
    }

    /// Copy the blocks of a luma area from `from`.
    pub fn copy_area(&mut self, from: &Maps, (x, y): (usize, usize), (w, h): (usize, usize)) {
        let (x4, y4) = (x >> 2, y >> 2);
        let w4 = (w >> 2).min(self.w4.saturating_sub(x4));
        let h4 = (h >> 2).min(self.h4.saturating_sub(y4));
        for row in y4..y4 + h4 {
            let at = row * self.w4 + x4;
            self.info[at..at + w4].copy_from_slice(&from.info[at..at + w4]);
        }
    }

    fn ctb_addr(&self, x: usize, y: usize) -> usize {
        (y >> self.log2_ctb) * self.ctb_cols + (x >> self.log2_ctb)
    }

    fn z(&self, x: usize, y: usize) -> u16 {
        let mask = (1usize << self.log2_ctb) - 1;
        let side = 1usize << (self.log2_ctb - 2);
        self.zorder[((y & mask) >> 2) * side + ((x & mask) >> 2)]
    }

    /// Clause 6.4.1 for one slice and no tiles: the luma sample (`nx`,
    /// `ny`) is inside the picture and coded before the block at (`x`, `y`).
    pub fn available(&self, (x, y): (usize, usize), nx: isize, ny: isize) -> bool {
        if nx < 0 || ny < 0 {
            return false;
        }
        let (nx, ny) = (nx as usize, ny as usize);
        if nx >= self.w4 * 4 || ny >= self.h4 * 4 {
            return false;
        }
        let (a, b) = (self.ctb_addr(nx, ny), self.ctb_addr(x, y));
        a < b || (a == b && self.z(nx, ny) < self.z(x, y))
    }
}

#[cfg(test)]
mod tests {
    use super::Maps;

    #[test]
    fn z_scan_orders_the_quadrants() {
        let maps = Maps::new(128, 128, 6);
        // Left and above come first; right of the block in the same CTB
        // row and below do not.
        assert!(maps.available((32, 32), 31, 32));
        assert!(maps.available((32, 32), 32, 31));
        assert!(maps.available((32, 32), 63, 31));
        assert!(!maps.available((32, 32), 64, 31));
        assert!(!maps.available((32, 32), 31, 64));
        // The above-right quadrant precedes the bottom-left one.
        assert!(maps.available((0, 32), 32, 31));
        // A later CTB is not available; the CTB above-right is.
        assert!(!maps.available((0, 0), 64, 0));
        assert!(maps.available((0, 64), 64, 63));
        assert!(!maps.available((0, 0), -1, 0));
        assert!(!maps.available((0, 0), 0, 128));
    }
}
