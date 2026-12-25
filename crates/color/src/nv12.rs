//! NV12 in and out of the pictures this workspace passes around.
//!
//! Media Foundation and MediaCodec take and give NV12: a full-size Y plane,
//! then one plane of interleaved U and V at half size, each row padded to a
//! stride. The caller has tightly packed RGBA or planar 4:2:0. The colour
//! math is BT.709 limited range, rounded to the nearest code, the same as
//! `cutlass-encode` uses for its Rust path.
//!
//! RGBA to NV12 is the one conversion every exported picture goes through
//! on its way to a platform encoder, so its loops are run compiled for the
//! CPU's wider vectors where it has them ([`cutlass_simd::wide`]), and
//! [`write_rgba_on`] splits a picture's rows over a few threads. Both give
//! the bytes the plain loop gives: the math is whole numbers.

use std::sync::{Mutex, PoisonError};

use cutlass_codec::access::CodecError;

/// Where one NV12 picture sits inside a transform's buffer.
///
/// `stride` is the byte step between rows of both planes. `rows` is the
/// height of the Y plane in the buffer, which a decoder pads to 16. The
/// picture is the top-left `width` by `height`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub width: u32,
    pub height: u32,
    pub stride: usize,
    pub rows: usize,
}

impl Layout {
    /// A tightly packed picture.
    pub fn packed(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            stride: width as usize,
            rows: height as usize,
        }
    }

    /// Bytes the buffer must hold for this layout.
    pub fn byte_len(&self) -> Result<usize, CodecError> {
        self.check()?;
        let luma = self.stride.checked_mul(self.rows).ok_or(LIMIT)?;
        let chroma = self
            .stride
            .checked_mul(self.rows.div_ceil(2))
            .ok_or(LIMIT)?;
        luma.checked_add(chroma).ok_or(LIMIT)
    }

    fn check(&self) -> Result<(), CodecError> {
        if self.width == 0
            || self.height == 0
            || !self.width.is_multiple_of(2)
            || !self.height.is_multiple_of(2)
        {
            return Err(CodecError::InvalidApi { what: "nv12 size" });
        }
        if self.stride < self.width as usize || self.rows < self.height as usize {
            return Err(CodecError::InvalidApi {
                what: "nv12 stride",
            });
        }
        Ok(())
    }

    fn chroma_at(&self) -> usize {
        self.stride * self.rows
    }
}

const LIMIT: CodecError = CodecError::Limit {
    what: "picture bytes",
};

/// Tightly packed RGBA to packed NV12. The alpha byte is ignored.
pub fn from_rgba(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, CodecError> {
    let layout = Layout::packed(width, height);
    let mut out = vec![0_u8; layout.byte_len()?];
    let (y, uv) = out.split_at_mut(layout.chroma_at());
    write_rgba(width, height, rgba, (y, layout.stride), (uv, layout.stride))?;
    Ok(out)
}

/// Tightly packed RGBA into the Y plane and the interleaved Cb and Cr plane
/// of an NV12 picture, each with the byte step between its rows. The alpha
/// byte is ignored. Bytes past `width` in a row are left as they were.
///
/// Every sample is the BT.709 limited-range value rounded to the nearest
/// code, so white is 235. A chroma sample is the mean of its 2×2 block.
pub fn write_rgba(
    width: u32,
    height: u32,
    rgba: &[u8],
    y: (&mut [u8], usize),
    uv: (&mut [u8], usize),
) -> Result<(), CodecError> {
    write_rgba_on(1, width, height, rgba, y, uv)
}

/// [`write_rgba`] on `threads` threads: the picture's rows are cut into
/// as many bands, one above the other, and each thread converts one. This
/// thread is one of them and the others live for this call only. A thread
/// that does not start leaves its band to the rest, and one thread, or a
/// picture two rows high, starts none.
///
/// The bytes written are the same for any number of threads, as no sample
/// depends on a row of another band.
pub fn write_rgba_on(
    threads: usize,
    width: u32,
    height: u32,
    rgba: &[u8],
    (y, y_stride): (&mut [u8], usize),
    (uv, uv_stride): (&mut [u8], usize),
) -> Result<(), CodecError> {
    Layout::packed(width, height).byte_len()?;
    let (w, h) = (width as usize, height as usize);
    let pixels = w.checked_mul(h).and_then(|area| area.checked_mul(4));
    if pixels != Some(rgba.len()) {
        return Err(CodecError::InvalidApi {
            what: "picture length",
        });
    }
    // The last row need not be padded to the stride.
    let holds = |plane: &[u8], stride: usize, rows: usize| {
        stride >= w
            && stride
                .checked_mul(rows - 1)
                .and_then(|above| above.checked_add(w))
                .is_some_and(|len| plane.len() >= len)
    };
    if !holds(y, y_stride, h) || !holds(uv, uv_stride, h / 2) {
        return Err(CodecError::InvalidApi {
            what: "nv12 stride",
        });
    }
    // A band is a whole number of row pairs, so each is a picture of its
    // own.
    let threads = threads.clamp(1, h / 2);
    let pairs = (h / 2).div_ceil(threads);
    let bands = rgba.chunks(pairs * w * 8).zip(
        y.chunks_mut(pairs * y_stride * 2)
            .zip(uv.chunks_mut(pairs * uv_stride)),
    );
    each(threads, bands, |(rgba, (y, uv))| {
        cutlass_simd::wide::wide(
            #[inline(always)]
            || rows(w, rgba, (y, y_stride), (uv, uv_stride)),
        );
    });
    Ok(())
}

/// Runs `work` on every part, on `threads` threads that each take the
/// next part not yet taken: this thread and `threads - 1` more, which are
/// gone when this returns. A thread that does not start takes none, and
/// the parts are all done by the others.
fn each<T: Send>(threads: usize, parts: impl Iterator<Item = T> + Send, work: impl Fn(T) + Sync) {
    let parts = Mutex::new(parts);
    let next = || parts.lock().unwrap_or_else(PoisonError::into_inner).next();
    let run = || {
        while let Some(part) = next() {
            work(part);
        }
    };
    if threads < 2 {
        return run();
    }
    std::thread::scope(|scope| {
        for _ in 1..threads {
            let thread = std::thread::Builder::new().name("cutlass-nv12".to_owned());
            // Without it the parts are still all taken.
            let _ = thread.spawn_scoped(scope, run);
        }
        run();
    });
}

/// The row pairs of `rgba`, `w` pixels wide, into the rows of `y` and
/// `uv` from their tops. The planes hold `w` bytes in every row written.
#[inline(always)]
fn rows(
    w: usize,
    rgba: &[u8],
    (y, y_stride): (&mut [u8], usize),
    (uv, uv_stride): (&mut [u8], usize),
) {
    for (pair, (y, uv)) in rgba
        .chunks_exact(w * 8)
        .zip(y.chunks_mut(y_stride * 2).zip(uv.chunks_mut(uv_stride)))
    {
        let (above, below) = pair.split_at(w * 4);
        let (first, second) = y.split_at_mut(y_stride);
        luma_row(above, &mut first[..w]);
        luma_row(below, &mut second[..w]);
        let blocks = above
            .as_chunks::<8>()
            .0
            .iter()
            .zip(below.as_chunks::<8>().0);
        for ((a, b), out) in blocks.zip(uv[..w].as_chunks_mut::<2>().0) {
            let sum = |channel: usize| {
                i32::from(a[channel])
                    + i32::from(a[channel + 4])
                    + i32::from(b[channel])
                    + i32::from(b[channel + 4])
            };
            *out = chroma([sum(0), sum(1), sum(2)]);
        }
    }
}

#[inline(always)]
fn luma_row(rgba: &[u8], out: &mut [u8]) {
    for (pixel, y) in rgba.as_chunks::<4>().0.iter().zip(out) {
        *y = luma([
            i32::from(pixel[0]),
            i32::from(pixel[1]),
            i32::from(pixel[2]),
        ]);
    }
}

/// Planar Y, U, V to packed NV12.
pub fn from_planar(width: u32, height: u32, yuv: &[u8]) -> Result<Vec<u8>, CodecError> {
    let layout = Layout::packed(width, height);
    let len = layout.byte_len()?;
    if yuv.len() != len {
        return Err(CodecError::InvalidApi {
            what: "picture length",
        });
    }
    let luma = width as usize * height as usize;
    let quarter = luma / 4;
    let mut out = Vec::with_capacity(len);
    out.extend_from_slice(&yuv[..luma]);
    let (u, v) = yuv[luma..].split_at(quarter);
    for (cb, cr) in u.iter().zip(v) {
        out.push(*cb);
        out.push(*cr);
    }
    Ok(out)
}

/// One NV12 picture in a transform buffer to tightly packed planar 4:2:0.
pub fn to_planar(layout: Layout, buffer: &[u8]) -> Result<Vec<u8>, CodecError> {
    if buffer.len() < layout.byte_len()? {
        return Err(CodecError::Truncated {
            at_bit: (buffer.len() as u64).saturating_mul(8),
            what: "nv12 buffer",
        });
    }
    let (w, h) = (layout.width as usize, layout.height as usize);
    let mut out = Vec::with_capacity(w * h * 3 / 2);
    for row in 0..h {
        let at = row * layout.stride;
        out.extend_from_slice(&buffer[at..at + w]);
    }
    let chroma = layout.chroma_at();
    let mut v = Vec::with_capacity(w * h / 4);
    for row in 0..h / 2 {
        let at = chroma + row * layout.stride;
        for [cb, cr] in buffer[at..at + w].as_chunks::<2>().0 {
            out.push(*cb);
            v.push(*cr);
        }
    }
    out.extend_from_slice(&v);
    Ok(out)
}

/// One NV12 picture in a transform buffer to tightly packed opaque RGBA.
pub fn to_rgba(layout: Layout, buffer: &[u8]) -> Result<Vec<u8>, CodecError> {
    if buffer.len() < layout.byte_len()? {
        return Err(CodecError::Truncated {
            at_bit: (buffer.len() as u64).saturating_mul(8),
            what: "nv12 buffer",
        });
    }
    let (w, h) = (layout.width as usize, layout.height as usize);
    let chroma = layout.chroma_at();
    let mut out = vec![0_u8; w * h * 4];
    for row in 0..h {
        let luma_row = row * layout.stride;
        let chroma_row = chroma + (row / 2) * layout.stride;
        for col in 0..w {
            let pair = chroma_row + (col & !1);
            let rgb = rgb(buffer[luma_row + col], buffer[pair], buffer[pair + 1]);
            let at = (row * w + col) * 4;
            out[at..at + 3].copy_from_slice(&rgb);
            out[at + 3] = 255;
        }
    }
    Ok(out)
}

/// BT.709 luma in 16..=235. The weights are 0.2126, 0.7152 and 0.0722 of
/// 219/255, in 16.16 fixed point; they sum to the white step exactly.
#[inline(always)]
fn luma([r, g, b]: [i32; 3]) -> u8 {
    clamp(16 + ((11_966 * r + 40_254 * g + 4_064 * b + (1 << 15)) >> 16))
}

/// BT.709 Cb and Cr in 16..=240, from the sums of four pixels: 224/255 of
/// (B − Y) / 1.8556 and (R − Y) / 1.5748, in 16.16 fixed point. Each row
/// of weights sums to zero, so a grey is 128.
#[inline(always)]
fn chroma([r, g, b]: [i32; 3]) -> [u8; 2] {
    let cb = 128 + ((-6_596 * r - 22_188 * g + 28_784 * b + (1 << 17)) >> 18);
    let cr = 128 + ((28_784 * r - 26_145 * g - 2_639 * b + (1 << 17)) >> 18);
    [clamp(cb), clamp(cr)]
}

/// Limited-range BT.709 back to full-range RGB, in 8.8 fixed point.
fn rgb(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let y = 298 * (i32::from(y) - 16);
    let cb = i32::from(cb) - 128;
    let cr = i32::from(cr) - 128;
    [
        clamp((y + 459 * cr + 128) >> 8),
        clamp((y - 55 * cb - 136 * cr + 128) >> 8),
        clamp((y + 541 * cb + 128) >> 8),
    ]
}

#[inline(always)]
fn clamp(value: i32) -> u8 {
    u8::try_from(value.clamp(0, 255)).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_and_black_survive_the_round_trip() {
        for value in [0_u8, 255] {
            let rgba = [value, value, value, 255].repeat(4 * 2);
            let nv12 = from_rgba(4, 2, &rgba).unwrap();
            assert_eq!(to_rgba(Layout::packed(4, 2), &nv12).unwrap(), rgba);
        }
    }

    /// The BT.709 limited-range codes of one colour, in floating point.
    fn exact(rgb: [u8; 3]) -> [f64; 3] {
        let [r, g, b] = rgb.map(|value| f64::from(value) / 255.0);
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        [
            16.0 + 219.0 * y,
            128.0 + 224.0 * (b - y) / 1.8556,
            128.0 + 224.0 * (r - y) / 1.5748,
        ]
    }

    #[test]
    fn every_colour_is_the_nearest_code() {
        let steps = || (0..=255_u8).step_by(5);
        for (r, g) in steps().flat_map(|r| steps().map(move |g| (r, g))) {
            for b in steps() {
                let nv12 = from_rgba(2, 2, &[r, g, b, 9].repeat(4)).unwrap();
                let got = [nv12[0], nv12[4], nv12[5]];
                for (got, want) in got.into_iter().zip(exact([r, g, b])) {
                    // Half a code, and the weights' own rounding.
                    assert!(
                        (f64::from(got) - want).abs() < 0.505,
                        "{r} {g} {b}: {got} for {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_named_colours_stay_in_the_nominal_range() {
        let codes = |rgb: [u8; 3]| {
            let nv12 = from_rgba(2, 2, &[rgb[0], rgb[1], rgb[2], 255].repeat(4)).unwrap();
            [nv12[0], nv12[4], nv12[5]]
        };
        assert_eq!(codes([255, 255, 255]), [235, 128, 128]);
        assert_eq!(codes([0, 0, 0]), [16, 128, 128]);
        assert_eq!(codes([128, 128, 128]), [126, 128, 128]);
        assert_eq!(codes([255, 0, 0]), [63, 102, 240]);
        assert_eq!(codes([0, 255, 0]), [173, 42, 26]);
        assert_eq!(codes([0, 0, 255]), [32, 240, 118]);
        assert_eq!(codes([255, 255, 0]), [219, 16, 138]);
        assert_eq!(codes([0, 255, 255]), [188, 154, 16]);
    }

    #[test]
    fn rows_are_written_at_the_stride_and_the_padding_is_left() {
        let rgba: Vec<u8> = (0..4 * 4 * 4).map(|at| (at * 3) as u8).collect();
        let packed = from_rgba(4, 4, &rgba).unwrap();
        // The last row of each plane has no padding.
        let (mut y, mut uv) = (vec![0xEE_u8; 6 * 3 + 4], vec![0xEE_u8; 7 + 4]);
        write_rgba(4, 4, &rgba, (&mut y, 6), (&mut uv, 7)).unwrap();
        for row in 0..4 {
            assert_eq!(y[row * 6..row * 6 + 4], packed[row * 4..row * 4 + 4]);
        }
        for row in 0..2 {
            assert_eq!(uv[row * 7..row * 7 + 4], packed[16 + row * 4..20 + row * 4]);
        }
        assert_eq!((y[4], y[5], uv[4]), (0xEE, 0xEE, 0xEE));
        let mut short = vec![0_u8; 6 * 3 + 3];
        assert!(write_rgba(4, 4, &rgba, (&mut short, 6), (&mut uv, 7)).is_err());
        assert!(write_rgba(4, 4, &rgba, (&mut y, 3), (&mut uv, 7)).is_err());
        assert!(write_rgba(4, 4, &rgba[4..], (&mut y, 6), (&mut uv, 7)).is_err());
    }

    /// A picture of noise, so no loop is right by chance on a flat run.
    fn noise(width: usize, height: usize) -> Vec<u8> {
        (0..(width * height * 4) as u64)
            .map(|at| (at.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8)
            .collect()
    }

    /// The picture one sample at a time: nothing of the row loops.
    fn one_by_one(width: usize, height: usize, rgba: &[u8]) -> Vec<u8> {
        let at = |x: usize, y: usize| {
            let at = (y * width + x) * 4;
            [rgba[at], rgba[at + 1], rgba[at + 2]].map(i32::from)
        };
        let mut out = Vec::new();
        for y in 0..height {
            out.extend((0..width).map(|x| luma(at(x, y))));
        }
        for y in (0..height).step_by(2) {
            for x in (0..width).step_by(2) {
                let block = [at(x, y), at(x + 1, y), at(x, y + 1), at(x + 1, y + 1)];
                let sum = |channel: usize| block.iter().map(|pixel| pixel[channel]).sum();
                out.extend(chroma([sum(0), sum(1), sum(2)]));
            }
        }
        out
    }

    #[test]
    fn a_picture_is_the_same_on_any_number_of_threads() {
        // The last two are wider than one vector of any kind and not a
        // multiple of one, and their 37 and 19 row pairs leave most of the
        // thread counts here a shorter last band.
        for (width, height) in [(2, 2), (4, 2), (6, 10), (130, 74), (258, 38)] {
            let rgba = noise(width, height);
            let want = one_by_one(width, height, &rgba);
            let (w, h) = (width as u32, height as u32);
            assert!(
                from_rgba(w, h, &rgba).unwrap() == want,
                "{width} by {height}"
            );
            for threads in [0, 1, 2, 3, 4, 7, 19, 1000] {
                let mut out = vec![0xEE_u8; want.len()];
                let (y, uv) = out.split_at_mut(width * height);
                write_rgba_on(threads, w, h, &rgba, (y, width), (uv, width)).unwrap();
                assert!(out == want, "{width} by {height} on {threads}");
            }
        }
    }

    #[test]
    fn bands_are_written_at_the_stride_and_the_padding_is_left() {
        let (width, height) = (10, 12);
        let rgba = noise(width, height);
        let packed = one_by_one(width, height, &rgba);
        for threads in [1, 2, 3, 6] {
            // The last row of each plane has no padding.
            let mut y = vec![0xEE_u8; 13 * (height - 1) + width];
            let mut uv = vec![0xEE_u8; 17 * (height / 2 - 1) + width];
            let (w, h) = (width as u32, height as u32);
            write_rgba_on(threads, w, h, &rgba, (&mut y, 13), (&mut uv, 17)).unwrap();
            for row in 0..height {
                let want = &packed[row * width..][..width];
                assert!(y[row * 13..][..width] == *want, "row {row} on {threads}");
            }
            for row in 0..height / 2 {
                let want = &packed[width * height + row * width..][..width];
                assert!(uv[row * 17..][..width] == *want, "row {row} on {threads}");
            }
            let padding = |plane: &[u8], stride: usize| {
                let rows = plane.chunks(stride);
                rows.flat_map(|row| row.iter().skip(width))
                    .all(|byte| *byte == 0xEE)
            };
            assert!(padding(&y, 13) && padding(&uv, 17), "on {threads}");
            // Planes longer than the picture are written no further down.
            let (mut y, mut uv) = (vec![0xEE_u8; 13 * 40], vec![0xEE_u8; 17 * 40]);
            write_rgba_on(threads, w, h, &rgba, (&mut y, 13), (&mut uv, 17)).unwrap();
            assert!(y[13 * height..].iter().all(|byte| *byte == 0xEE));
            assert!(uv[17 * (height / 2)..].iter().all(|byte| *byte == 0xEE));
            assert!(y[13 * (height - 1)..][..width] == packed[(height - 1) * width..][..width]);
        }
    }

    #[test]
    fn the_parts_are_done_at_the_same_time_each_on_a_thread_of_its_own() {
        use std::sync::Condvar;
        use std::time::Duration;
        let threads = 4;
        // Each part waits until all are being done: on one thread the first
        // would wait for parts that have not begun. Once one has waited in
        // vain the rest do not wait.
        let begun = (Mutex::new((0, false)), Condvar::new());
        let seen = Mutex::new(Vec::new());
        each(threads, 0..threads, |part| {
            let mut state = begun.0.lock().unwrap();
            state.0 += 1;
            begun.1.notify_all();
            let waiting = |state: &mut (usize, bool)| state.0 < threads && !state.1;
            let (mut state, waited) = begun
                .1
                .wait_timeout_while(state, Duration::from_secs(20), waiting)
                .unwrap();
            state.1 |= waited.timed_out();
            begun.1.notify_all();
            let thread = std::thread::current();
            let name = thread.name().map(str::to_owned);
            seen.lock()
                .unwrap()
                .push((part, thread.id(), name, state.0, state.1));
        });
        let mut seen = seen.into_inner().unwrap();
        seen.sort_by_key(|(part, ..)| *part);
        assert_eq!(seen.len(), threads);
        let here = std::thread::current().id();
        let mut others = 0;
        for (at, (part, id, name, count, timed_out)) in seen.iter().enumerate() {
            assert_eq!((*part, *count, *timed_out), (at, threads, false));
            assert_eq!(seen.iter().filter(|(_, other, ..)| other == id).count(), 1);
            if *id != here {
                assert_eq!(name.as_deref(), Some("cutlass-nv12"));
                others += 1;
            }
        }
        // This thread is one of them.
        assert_eq!(others, threads - 1);
    }

    #[test]
    fn one_thread_does_every_part_itself_and_in_order() {
        let here = std::thread::current().id();
        for threads in [0, 1] {
            let seen = Mutex::new(Vec::new());
            each(threads, 0..5, |part| {
                seen.lock()
                    .unwrap()
                    .push((part, std::thread::current().id()));
            });
            let want: Vec<_> = (0..5).map(|part| (part, here)).collect();
            assert_eq!(seen.into_inner().unwrap(), want);
        }
    }

    #[test]
    fn every_part_is_done_once_however_many_threads_there_are() {
        for (threads, parts) in [(2, 1), (3, 100), (8, 3), (4, 0)] {
            let done = Mutex::new(Vec::new());
            each(threads, 0..parts, |part| done.lock().unwrap().push(part));
            let mut done = done.into_inner().unwrap();
            done.sort_unstable();
            assert_eq!(done, (0..parts).collect::<Vec<_>>(), "{threads} threads");
        }
    }

    #[test]
    fn primaries_come_back_within_a_few_steps() {
        for colour in [[255_u8, 0, 0], [0, 255, 0], [0, 0, 255], [200, 120, 40]] {
            let rgba = [colour[0], colour[1], colour[2], 255].repeat(4);
            let back = to_rgba(Layout::packed(2, 2), &from_rgba(2, 2, &rgba).unwrap()).unwrap();
            for (got, want) in back.iter().zip(&rgba) {
                assert!(got.abs_diff(*want) <= 3, "{colour:?} came back as {back:?}");
            }
        }
    }

    #[test]
    fn planar_and_nv12_carry_the_same_samples() {
        let planar: Vec<u8> = (0..4 * 2 + 2 + 2).collect();
        let nv12 = from_planar(4, 2, &planar).unwrap();
        assert_eq!(nv12, [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 9, 11]);
        assert_eq!(to_planar(Layout::packed(4, 2), &nv12).unwrap(), planar);
    }

    #[test]
    fn a_padded_buffer_is_cropped_to_the_picture() {
        let layout = Layout {
            width: 2,
            height: 2,
            stride: 4,
            rows: 4,
        };
        let mut buffer = vec![0xEE_u8; layout.byte_len().unwrap()];
        buffer[0..2].copy_from_slice(&[1, 2]);
        buffer[4..6].copy_from_slice(&[3, 4]);
        buffer[16..18].copy_from_slice(&[5, 6]);
        assert_eq!(to_planar(layout, &buffer).unwrap(), [1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn a_short_buffer_or_odd_size_is_refused() {
        assert!(to_planar(Layout::packed(2, 2), &[0; 5]).is_err());
        assert!(from_rgba(3, 2, &[0; 24]).is_err());
        assert!(from_planar(2, 2, &[0; 5]).is_err());
    }
}
