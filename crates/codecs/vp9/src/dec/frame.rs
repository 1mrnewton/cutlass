//! Decoded pictures: three planes padded to whole superblocks, shared
//! between the thread that reconstructs them and the frames that predict
//! from their finished rows, and the motion of every 8×8 block for the
//! next frame's vector prediction.

use std::sync::Arc;

use cutlass_simd::vp9::frame::{FrameWriter, SharedFrame};

/// A motion vector in eighths of a luma sample.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Mv {
    pub row: i16,
    pub col: i16,
}

impl Mv {
    pub const ZERO: Mv = Mv { row: 0, col: 0 };
}

/// The vectors and references of one 8×8 block. `refs[k]` is 0 when the
/// block has no `k`-th reference (and `refs[0]` is 0 for intra blocks).
#[derive(Clone, Copy, Default, Debug)]
pub struct MvRef {
    pub mv: [Mv; 2],
    pub refs: [u8; 2],
}

/// The shape of a picture's planes: visible size `w`×`h`, the size
/// aligned to 8 luma samples that intra edges use (`aw`×`ah`), and the
/// buffers' stride and rows (whole superblocks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    pub width: usize,
    pub height: usize,
    pub ss_x: usize,
    pub ss_y: usize,
    pub bit_depth: u8,
    pub w: [usize; 3],
    pub h: [usize; 3],
    pub aw: [usize; 3],
    pub ah: [usize; 3],
    pub stride: [usize; 3],
    pub rows: [usize; 3],
}

impl Dims {
    pub fn new(width: usize, height: usize, ss_x: usize, ss_y: usize, bit_depth: u8) -> Self {
        let w64 = width.div_ceil(64) * 64;
        let h64 = height.div_ceil(64) * 64;
        let aw = width.div_ceil(8) * 8;
        let ah = height.div_ceil(8) * 8;
        let cw = (width + ss_x) >> ss_x;
        let ch = (height + ss_y) >> ss_y;
        Self {
            width,
            height,
            ss_x,
            ss_y,
            bit_depth,
            w: [width, cw, cw],
            h: [height, ch, ch],
            aw: [aw, aw >> ss_x, aw >> ss_x],
            ah: [ah, ah >> ss_y, ah >> ss_y],
            stride: [w64, w64 >> ss_x, w64 >> ss_x],
            rows: [h64, h64 >> ss_y, h64 >> ss_y],
        }
    }

    /// The bytes of the buffers a picture of `P` samples takes.
    pub fn bytes<P>(&self) -> usize {
        (0..3)
            .map(|p| self.stride[p] * (self.rows[p] + EDGE_ROWS))
            .sum::<usize>()
            * size_of::<P>()
    }

    pub fn shifts(&self) -> [u32; 3] {
        [0, self.ss_y as u32, self.ss_y as u32]
    }
}

/// A picture: its samples, published row by row as they become final.
pub struct Pic<P> {
    pub buf: Arc<SharedFrame<P>>,
    pub dims: Dims,
    pub color_space: u8,
    pub color_range: u8,
    pub render_width: u32,
    pub render_height: u32,
    /// The picture as the caller gets it, made by the worker that
    /// finished a shown frame.
    pub out:
        std::sync::Mutex<Option<Result<cutlass_decode::VideoFrame, cutlass_decode::CodecError>>>,
    /// Signalled when a worker has filled `out`.
    pub made_cv: std::sync::Condvar,
    /// Whether a worker is still to fill `out`.
    pub made: std::sync::atomic::AtomicBool,
}

/// What makes the caller's picture of a finished frame.
pub type Present<P> = fn(&Pic<P>) -> Result<cutlass_decode::VideoFrame, cutlass_decode::CodecError>;

/// Rows each plane's buffer has below its whole superblocks. A finished
/// picture repeats its last row into them and the ones above
/// ([`FrameWriter::hold_edge`]), so that motion compensation of the
/// bottom superblock row reads the buffer instead of a copy of its
/// window with the edge repeated.
pub const EDGE_ROWS: usize = 16;

/// The most buffers [`writer`] keeps for later pictures.
pub const SPARE: usize = 16;

/// The most bytes of pictures in the making, of pictures waiting to go
/// out, and of spare buffers, each: past it fewer are held, down to one
/// (the eight reference slots are the stream's own to fill). It is above
/// what 16 threads take at 4096x2304 in 10-bit 4:2:0 (17 pictures of 28.5 MB,
/// 485 MB), so that only larger pictures get fewer threads than there are;
/// the largest, 16-bit 4:4:4 at the size cap, take 214 MB each.
pub const HELD_BYTES: usize = 512 << 20;

/// Whether a spare list has room for a buffer of `dims` too.
pub fn spare_room<P>(spare: &[(Dims, Arc<SharedFrame<P>>)], dims: &Dims, budget: usize) -> bool {
    let held: usize = spare.iter().map(|(d, _)| d.bytes::<P>()).sum();
    spare.len() < SPARE && held.saturating_add(dims.bytes::<P>()) <= budget
}

/// A buffer for a new picture: one of `spare` that fits and whose readers
/// are gone, else a new one. Buffers still read stay in `spare` until
/// they are free; ones of another size go when the list has no room for
/// this one.
pub fn writer<P: Copy + Default>(
    dims: &Dims,
    spare: &mut Vec<(Dims, Arc<SharedFrame<P>>)>,
) -> FrameWriter<P> {
    let fits = |d: &Dims| d.stride == dims.stride && d.rows == dims.rows;
    if let Some(i) = spare
        .iter()
        .position(|(d, b)| fits(d) && Arc::strong_count(b) == 1 && Arc::weak_count(b) == 0)
    {
        let (_, buf) = spare.swap_remove(i);
        if let Ok(w) = FrameWriter::restart(buf) {
            return w;
        }
    }
    while !spare_room(spare, dims, HELD_BYTES)
        && let Some(i) = spare.iter().position(|(d, _)| !fits(d))
    {
        spare.swap_remove(i);
    }
    FrameWriter::new(dims.stride, dims.rows.map(|r| r + EDGE_ROWS), dims.shifts())
}

#[cfg(test)]
mod tests {
    use super::{Dims, SPARE, spare_room, writer};
    use std::sync::Arc;

    #[test]
    fn the_spare_list_is_bounded_in_bytes_and_in_count() {
        let dims = Dims::new(100, 60, 1, 1, 10);
        let bytes = dims.bytes::<u16>();
        assert_eq!(bytes, 128 * 80 * 2 + 2 * (64 * 48 * 2));
        let mut spare = Vec::new();
        while spare_room(&spare, &dims, 3 * bytes) {
            spare.push((
                dims,
                Arc::clone(writer::<u16>(&dims, &mut Vec::new()).shared()),
            ));
        }
        assert_eq!(spare.len(), 3);
        while spare_room(&spare, &dims, usize::MAX) {
            spare.push((
                dims,
                Arc::clone(writer::<u16>(&dims, &mut Vec::new()).shared()),
            ));
        }
        assert_eq!(spare.len(), SPARE);
    }
}
