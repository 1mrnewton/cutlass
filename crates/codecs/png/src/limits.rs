//! Bounds for one PNG datastream.
//!
//! The inflated image has a size implied by the header. Anything larger is
//! rejected before it is stored. These caps are below the format maximum so
//! a hostile header cannot allocate an unbounded picture.

/// Longest edge this codec will decode or encode.
pub(crate) const MAX_EDGE: u32 = 16_384;

/// Most pixels in one still: 8192 by 8192, 64 megapixels, as the JPEG and
/// WebP decoders allow.
pub(crate) const MAX_PIXELS: u64 = 67_108_864;

/// Largest single chunk, including an embedded profile.
pub(crate) const MAX_CHUNK: usize = 16 * 1024 * 1024;

/// Largest concatenated IDAT payload.
pub(crate) const MAX_IDAT: usize = 128 * 1024 * 1024;

/// Largest inflated text or profile.
pub(crate) const MAX_INFLATED_META: usize = 1024 * 1024;

/// Largest sum of every inflated text and profile in one datastream. A
/// kilobyte of deflate can inflate to a megabyte, so without this bound
/// many small compressed chunks would hold far more than the file.
pub(crate) const MAX_INFLATED_META_TOTAL: usize = 8 * 1024 * 1024;

/// Most text chunks in one datastream. A text costs its record and a few small
/// allocations however short it is, about ten times its bytes in the file.
pub(crate) const MAX_TEXTS: usize = 65_536;

pub(crate) fn edge_ok(width: u32, height: u32) -> bool {
    width > 0
        && height > 0
        && width <= MAX_EDGE
        && height <= MAX_EDGE
        && width <= 0x7fff_ffff
        && height <= 0x7fff_ffff
        && u64::from(width) * u64::from(height) <= MAX_PIXELS
}
