//! Scans and context maps of residual coding (clauses 6.5.3 to 6.5.5 and
//! 9.3.4.2.5), written out for the encoder.

/// The scans of clause 6.5.3 to 6.5.5 as (x, y): up-right diagonal,
/// horizontal, vertical, for an edge of `size` (at most 8).
const fn scan(size: usize, kind: usize) -> [(u8, u8); 64] {
    let mut out = [(0u8, 0u8); 64];
    let mut i = 0;
    if kind == 0 {
        let (mut x, mut y) = (0i32, 0i32);
        while i < size * size {
            while y >= 0 {
                if (x as usize) < size && (y as usize) < size {
                    out[i] = (x as u8, y as u8);
                    i += 1;
                }
                y -= 1;
                x += 1;
            }
            y = x;
            x = 0;
        }
    } else {
        while i < size * size {
            let (a, b) = ((i % size) as u8, (i / size) as u8);
            out[i] = if kind == 1 { (a, b) } else { (b, a) };
            i += 1;
        }
    }
    out
}

/// Positions in a 4×4 sub-block by scan kind.
pub const SCAN4: [[(u8, u8); 16]; 3] = {
    let mut out = [[(0u8, 0u8); 16]; 3];
    let mut k = 0;
    while k < 3 {
        let s = scan(4, k);
        let mut i = 0;
        while i < 16 {
            out[k][i] = s[i];
            i += 1;
        }
        k += 1;
    }
    out
};

/// Sub-block scans of blocks with 1, 2, 4 and 8 sub-blocks per edge by
/// scan kind; blocks of 16 and 32 use the diagonal only.
pub const SUB_SCANS: [[[(u8, u8); 64]; 3]; 4] = {
    let mut out = [[[(0u8, 0u8); 64]; 3]; 4];
    let mut l = 0;
    while l < 4 {
        let mut k = 0;
        while k < 3 {
            out[l][k] = scan(1 << l, if l > 1 { 0 } else { k });
            k += 1;
        }
        l += 1;
    }
    out
};

/// `ctxIdxMap` of equation 9-50.
const CTX_IDX_MAP: [u8; 16] = [0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8];

/// `sigCtx` of a 4×4 block by scan position.
pub const SIG4: [[u8; 16]; 3] = {
    let mut out = [[0u8; 16]; 3];
    let mut k = 0;
    while k < 3 {
        let mut p = 0;
        while p < 16 {
            let (x, y) = SCAN4[k][p];
            out[k][p] = CTX_IDX_MAP[(y as usize) * 4 + x as usize];
            p += 1;
        }
        k += 1;
    }
    out
};

/// The part of `sigCtx` of larger blocks set by the coded flags of the
/// sub-blocks right (bit 0) and below (bit 1), by scan position.
pub const SIG_PATTERN: [[[u8; 16]; 4]; 3] = {
    let mut out = [[[0u8; 16]; 4]; 3];
    let mut k = 0;
    while k < 3 {
        let mut prev = 0;
        while prev < 4 {
            let mut p = 0;
            while p < 16 {
                let (xp, yp) = SCAN4[k][p];
                let (xp, yp) = (xp as usize, yp as usize);
                out[k][prev][p] = match prev {
                    0 => {
                        if xp + yp == 0 {
                            2
                        } else if xp + yp < 3 {
                            1
                        } else {
                            0
                        }
                    }
                    1 => {
                        if yp == 0 {
                            2
                        } else if yp == 1 {
                            1
                        } else {
                            0
                        }
                    }
                    2 => {
                        if xp == 0 {
                            2
                        } else if xp == 1 {
                            1
                        } else {
                            0
                        }
                    }
                    _ => 2,
                };
                p += 1;
            }
            prev += 1;
        }
        k += 1;
    }
    out
};

/// The prefix group of a last significant coordinate, and the first
/// coordinate of each group (Table 9-43 binarization).
pub const GROUP_IDX: [u8; 32] = [
    0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
];
pub const MIN_IN_GROUP: [u8; 10] = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24];

#[cfg(test)]
mod tests {
    use super::{GROUP_IDX, MIN_IN_GROUP, SCAN4, SUB_SCANS};

    #[test]
    fn the_diagonal_scan_starts_down_the_first_column() {
        assert_eq!(&SCAN4[0][..4], &[(0, 0), (0, 1), (1, 0), (0, 2)]);
        assert_eq!(SCAN4[0][15], (3, 3));
        assert_eq!(&SUB_SCANS[1][0][..4], &[(0, 0), (0, 1), (1, 0), (1, 1)]);
    }

    #[test]
    fn groups_cover_their_coordinates() {
        for (pos, &g) in GROUP_IDX.iter().enumerate() {
            let g = usize::from(g);
            assert!(usize::from(MIN_IN_GROUP[g]) <= pos);
            if g + 1 < MIN_IN_GROUP.len() {
                assert!(pos < usize::from(MIN_IN_GROUP[g + 1]));
            }
        }
    }
}
