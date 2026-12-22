//! The project canvas and a segment's canvas.
//!
//! `canvas_config.background` is the color under every layer. An absent,
//! empty, or unreadable string leaves the clear frame. A segment canvas is a
//! different object: `canvas_color` fills that segment's letterbox,
//! `canvas_blur` covers the canvas with a blurred copy of the picture, and
//! `canvas_image` covers it with the named still. The fitted picture is then
//! drawn over that backdrop. `canvas_pattern` covers it with a background
//! drawn from its stored recipe, once for each canvas size. A blur of zero is a sharp cover. The radius is
//! `blur` times the short side, clamped to that side.

use cutlass_model::MaterialCanvas;
use cutlass_picture::{CpuBytes, rgba_len};

/// A segment canvas resolved for one canvas size.
#[derive(Clone, Debug)]
pub(crate) enum Backdrop {
    /// No segment canvas. The project color shows through.
    None,
    /// A solid letterbox.
    Color([u8; 4]),
    /// Box radius, in pixels, of a cover-scaled copy.
    Blur(u32),
    /// A still already scaled to cover the canvas.
    Image(CpuBytes),
}

/// RGBA from a canvas color string.
///
/// Six hex digits, with an optional `#`, are opaque RGB. Eight digits are
/// the packed `0xAARRGGBB` form, including a `#` or `0x` prefix.
pub(crate) fn canvas_rgba(text: &str) -> Option<[u8; 4]> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    if let Some(packed) = cutlass_generated::parse_packed(text) {
        return Some(cutlass_generated::rgba_from_packed(packed));
    }
    let hex = text.strip_prefix('#').unwrap_or(text);
    if hex.len() != 6 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    Some([
        u8::from_str_radix(&hex[0..2], 16).ok()?,
        u8::from_str_radix(&hex[2..4], 16).ok()?,
        u8::from_str_radix(&hex[4..6], 16).ok()?,
        255,
    ])
}

/// The project canvas, or nothing when it does not name a color.
pub(crate) fn project_canvas(text: Option<&str>, width: u32, height: u32) -> Option<CpuBytes> {
    let pixel = canvas_rgba(text?)?;
    fill(width, height, pixel)
}

/// The backdrop a segment canvas paints before its picture.
pub(crate) fn segment_backdrop(canvas: &MaterialCanvas, width: u32, height: u32) -> Backdrop {
    match canvas.kind.as_str() {
        "canvas_blur" => {
            blur_backdrop(canvas.blur, width, height).unwrap_or_else(|| color_backdrop(canvas))
        }
        _ => color_backdrop(canvas),
    }
}

/// `canvas_image` once the still has been opened, or `canvas_pattern` once
/// it has been drawn. A missing picture uses the color.
pub(crate) fn image_backdrop(canvas: &MaterialCanvas, image: Option<CpuBytes>) -> Backdrop {
    if canvas.kind != "canvas_image" && canvas.kind != "canvas_pattern" {
        return Backdrop::None;
    }
    match image {
        Some(bytes) => Backdrop::Image(bytes),
        None => color_backdrop(canvas),
    }
}

fn color_backdrop(canvas: &MaterialCanvas) -> Backdrop {
    match canvas_rgba(&canvas.color) {
        Some(pixel) => Backdrop::Color(pixel),
        None => Backdrop::None,
    }
}

fn blur_backdrop(blur: f64, width: u32, height: u32) -> Option<Backdrop> {
    if !blur.is_finite() || blur < 0.0 || width == 0 || height == 0 {
        return None;
    }
    let short = width.min(height);
    let fraction = blur.min(1.0);
    let radius = round_u32(fraction * f64::from(short))?.min(short);
    Some(Backdrop::Blur(radius))
}

/// Draw `top` over the backdrop. `sharp` is the picture before it was fitted.
pub(crate) fn over_backdrop(
    top: CpuBytes,
    sharp: Option<&CpuBytes>,
    backdrop: &Backdrop,
) -> CpuBytes {
    let width = top.width();
    let height = top.height();
    let Some(mut under) = backdrop_pixels(width, height, sharp, backdrop) else {
        return top;
    };
    over_into(&mut under, top.rgba());
    CpuBytes::new(width, height, under).unwrap_or(top)
}

fn backdrop_pixels(
    width: u32,
    height: u32,
    sharp: Option<&CpuBytes>,
    backdrop: &Backdrop,
) -> Option<Vec<u8>> {
    match backdrop {
        Backdrop::None => None,
        Backdrop::Color(pixel) => fill(width, height, *pixel).map(CpuBytes::into_rgba),
        Backdrop::Image(image) if image.width() == width && image.height() == height => {
            Some(image.rgba().to_vec())
        }
        Backdrop::Image(_) => None,
        Backdrop::Blur(radius) => {
            let mut covered = cover(sharp?, width, height)?.into_rgba();
            box_blur(&mut covered, width, height, *radius)?;
            Some(covered)
        }
    }
}

/// Scale `picture` until it covers the canvas, then keep the center.
pub(crate) fn cover(picture: &CpuBytes, canvas_w: u32, canvas_h: u32) -> Option<CpuBytes> {
    let src_w = picture.width();
    let src_h = picture.height();
    if src_w == 0 || src_h == 0 || canvas_w == 0 || canvas_h == 0 {
        return None;
    }
    if src_w == canvas_w && src_h == canvas_h {
        return Some(picture.clone());
    }
    let (draw_w, draw_h) = cover_size(src_w, src_h, canvas_w, canvas_h)?;
    let scaled = crate::sample::scale(src_w, src_h, picture.rgba(), draw_w, draw_h)?;
    let x0 = draw_w.checked_sub(canvas_w)? / 2;
    let y0 = draw_h.checked_sub(canvas_h)? / 2;
    let mut rgba = vec![0_u8; rgba_len(canvas_w, canvas_h)?];
    let src_stride = usize::try_from(draw_w).ok()?.checked_mul(4)?;
    let dst_stride = usize::try_from(canvas_w).ok()?.checked_mul(4)?;
    for row in 0..canvas_h {
        let src_y = usize::try_from(y0.checked_add(row)?).ok()?;
        let src_at = src_y
            .checked_mul(src_stride)?
            .checked_add(usize::try_from(x0).ok()?.checked_mul(4)?)?;
        let dst_at = usize::try_from(row).ok()?.checked_mul(dst_stride)?;
        rgba.get_mut(dst_at..dst_at + dst_stride)?
            .copy_from_slice(scaled.get(src_at..src_at + dst_stride)?);
    }
    CpuBytes::new(canvas_w, canvas_h, rgba).ok()
}

pub(crate) fn cover_size(
    src_w: u32,
    src_h: u32,
    canvas_w: u32,
    canvas_h: u32,
) -> Option<(u32, u32)> {
    let by_width = u64::from(canvas_w).checked_mul(u64::from(src_h))?;
    let by_height = u64::from(canvas_h).checked_mul(u64::from(src_w))?;
    if by_width <= by_height {
        let draw_w = u64::from(src_w)
            .checked_mul(u64::from(canvas_h))?
            .checked_div(u64::from(src_h))?;
        let draw_w = u32::try_from(draw_w).ok()?.max(canvas_w);
        Some((draw_w, canvas_h))
    } else {
        let draw_h = u64::from(src_h)
            .checked_mul(u64::from(canvas_w))?
            .checked_div(u64::from(src_w))?;
        let draw_h = u32::try_from(draw_h).ok()?.max(canvas_h);
        Some((canvas_w, draw_h))
    }
}

/// `picture`, the size of the canvas, softened as a clip off the camera's
/// focus is, as the GPU path draws it: each pixel the even mean of a disc
/// around it as wide as `field` says there, the round opening of a lens.
/// The disc is summed a row at a time, each row's span from that row's
/// running sums; a span's two end pixels weigh the sixteenths of a pixel
/// its half width runs past them, and the sum is divided by the total
/// weight with the remainder dropped. Past an edge the picture is read
/// mirrored, the edge itself not repeated.
pub(crate) fn defocused(picture: CpuBytes, field: crate::gpu::DefocusField) -> CpuBytes {
    let (width, height) = (picture.width(), picture.height());
    let (Ok(w), Ok(h)) = (usize::try_from(width), usize::try_from(height)) else {
        return picture;
    };
    if w == 0 || h == 0 {
        return picture;
    }
    let src = picture.rgba();
    // Each row's running sums: entry i sums the row's first i pixels.
    let stride = w + 1;
    let mut sums = vec![[0_u32; 4]; h * stride];
    for y in 0..h {
        for x in 0..w {
            let pixel = &src[(y * w + x) * 4..(y * w + x) * 4 + 4];
            let mut next = sums[y * stride + x];
            for channel in 0..4 {
                next[channel] += u32::from(pixel[channel]);
            }
            sums[y * stride + x + 1] = next;
        }
    }
    let (wide, high) = (w as i64, h as i64);
    let iris = crate::gpu::Iris::of(field.blades);
    // One output row: each pixel's disc, a row of it at a time.
    let draw_row = |y: usize, out: &mut [u8]| {
        // The spans of the last radius met, top row first, `None` for a
        // row the iris misses; neighbours mostly share one.
        let mut spans: Vec<Option<(u32, u32)>> = Vec::new();
        let mut spans_for = 0_u32;
        for x in 0..w {
            let radius = field.sixteenths(x as u32, y as u32);
            if radius == 0 {
                out[x * 4..x * 4 + 4].copy_from_slice(&src[(y * w + x) * 4..(y * w + x) * 4 + 4]);
                continue;
            }
            if radius != spans_for {
                let rows = (radius / 16) as i32;
                spans.clear();
                // Each pixel gathers its disc, so a bright point spreads
                // into the disc turned over: the iris is read upside down
                // for the point's shape to have its corner at the top.
                spans.extend((-rows..=rows).map(|dy| {
                    match &iris {
                        Some(iris) => iris
                            .span(radius, 16 * dy)
                            .map(|span| (span / 16, span % 16)),
                        None => Some(disc_span(radius, dy.unsigned_abs())),
                    }
                }));
                spans_for = radius;
            }
            let (xi, yi) = (x as i64, y as i64);
            let mut total = [0_u32; 4];
            let mut weight = 0_u32;
            let rows = i64::from(radius / 16);
            for dy in -rows..=rows {
                let Some((whole, part)) = spans[(dy + rows) as usize] else {
                    continue;
                };
                let row = mirrored(yi + dy, high) as usize;
                let running = &sums[row * stride..(row + 1) * stride];
                let reach = i64::from(whole);
                let line = &src[row * w * 4..(row + 1) * w * 4];
                let (first, last) = (xi - reach - 1, xi + reach + 1);
                if first >= 0 && last < wide {
                    // All inside the row: no mirror to read through.
                    let (from, to) = ((first + 1) as usize, last as usize);
                    let (first, last) = (first as usize * 4, last as usize * 4);
                    for channel in 0..4 {
                        let inside = running[to][channel] - running[from][channel];
                        let ends =
                            u32::from(line[first + channel]) + u32::from(line[last + channel]);
                        total[channel] += 16 * inside + part * ends;
                    }
                } else {
                    let to = mirrored_sum(running, xi + reach + 1, wide);
                    let from = mirrored_sum(running, xi - reach, wide);
                    let (first, last) = (
                        mirrored(first, wide) as usize * 4,
                        mirrored(last, wide) as usize * 4,
                    );
                    for channel in 0..4 {
                        let inside = (to[channel] - from[channel]) as u32;
                        let ends =
                            u32::from(line[first + channel]) + u32::from(line[last + channel]);
                        total[channel] += 16 * inside + part * ends;
                    }
                }
                weight += 16 * (2 * whole + 1) + 2 * part;
            }
            for channel in 0..4 {
                out[x * 4 + channel] = (total[channel] / weight) as u8;
            }
        }
    };
    let mut out = vec![0_u8; src.len()];
    // Rows split across the cores, each band its own.
    let bands = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let band = h.div_ceil(bands.max(1)).max(1);
    std::thread::scope(|scope| {
        for (index, chunk) in out.chunks_mut(band * w * 4).enumerate() {
            let draw_row = &draw_row;
            scope.spawn(move || {
                for (offset, row) in chunk.chunks_mut(w * 4).enumerate() {
                    draw_row(index * band + offset, row);
                }
            });
        }
    });
    CpuBytes::new(width, height, out).unwrap_or(picture)
}

/// `picture`, the size of the canvas, smeared by a clip's move blur as
/// the GPU path draws it: each pixel the even mean of the taps along its
/// path through `field`'s steps, each tap read bilinearly between pixel
/// centres in whole byte values, nothing past the canvas's edge, and the
/// mean rounded to the nearest byte, halves up.
pub(crate) fn move_blurred(picture: CpuBytes, field: crate::gpu::MoveBlurField) -> CpuBytes {
    let (width, height) = (picture.width(), picture.height());
    let (Ok(w), Ok(h)) = (usize::try_from(width), usize::try_from(height)) else {
        return picture;
    };
    if w == 0 || h == 0 {
        return picture;
    }
    let src = picture.rgba();
    let texel = |x: i64, y: i64| -> [f32; 4] {
        if x < 0 || y < 0 || x >= w as i64 || y >= h as i64 {
            return [0.0; 4];
        }
        let at = (y as usize * w + x as usize) * 4;
        [
            f32::from(src[at]),
            f32::from(src[at + 1]),
            f32::from(src[at + 2]),
            f32::from(src[at + 3]),
        ]
    };
    // Between the four pixel centres round `(u, v)`.
    let bilinear = |[u, v]: [f32; 2]| -> [f32; 4] {
        let (fx, fy) = (u - 0.5, v - 0.5);
        let (x0, y0) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - x0, fy - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let (a, b) = (texel(x0, y0), texel(x0 + 1, y0));
        let (c, d) = (texel(x0, y0 + 1), texel(x0 + 1, y0 + 1));
        let mut out = [0.0; 4];
        for channel in 0..4 {
            let top = a[channel] + (b[channel] - a[channel]) * tx;
            let bottom = c[channel] + (d[channel] - c[channel]) * tx;
            out[channel] = top + (bottom - top) * ty;
        }
        out
    };
    let draw_row = |y: usize, out: &mut [u8]| {
        for x in 0..w {
            let (points, taps) = field.path(x as f32 + 0.5, y as f32 + 0.5);
            let pixel = &mut out[x * 4..x * 4 + 4];
            if taps == 0 {
                pixel.copy_from_slice(&src[(y * w + x) * 4..(y * w + x) * 4 + 4]);
                continue;
            }
            let mut sum = [0.0_f32; 4];
            for tap in 0..taps {
                let read = bilinear(crate::gpu::MoveBlurField::tap(&points, tap, taps));
                for channel in 0..4 {
                    sum[channel] += read[channel];
                }
            }
            for channel in 0..4 {
                pixel[channel] = (sum[channel] / taps as f32 + 0.5).floor().clamp(0.0, 255.0) as u8;
            }
        }
    };
    let mut out = vec![0_u8; src.len()];
    // Rows split across the cores, each band its own.
    let bands = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let band = h.div_ceil(bands.max(1)).max(1);
    std::thread::scope(|scope| {
        for (index, chunk) in out.chunks_mut(band * w * 4).enumerate() {
            let draw_row = &draw_row;
            scope.spawn(move || {
                for (offset, row) in chunk.chunks_mut(w * 4).enumerate() {
                    draw_row(index * band + offset, row);
                }
            });
        }
    });
    CpuBytes::new(width, height, out).unwrap_or(picture)
}

/// The half width, in whole pixels and sixteenths over, of the row `rows`
/// pixels off the middle of a disc `radius` sixteenths of a pixel each
/// way: the most sixteenths whose square, with the row's own, is within
/// the radius's.
pub(crate) fn disc_span(radius: u32, rows: u32) -> (u32, u32) {
    let off = 16 * rows;
    let span = (radius * radius).saturating_sub(off * off).isqrt();
    (span / 16, span % 16)
}

/// The sum of a row's pixels at indices below `index`, the row read
/// mirrored past either end, from its `running` sums (entry i the sum of
/// the first i pixels); below 0 the pixels from `index` to -1 count
/// against it. One stretch out and back, 2(w - 1) long, repeats.
pub(crate) fn mirrored_sum(running: &[[u32; 4]], index: i64, w: i64) -> [i64; 4] {
    let at = |i: i64| running[i as usize].map(i64::from);
    if w <= 1 {
        return at(1).map(|first| first * index);
    }
    let period = 2 * (w - 1);
    let (turns, rest) = (index.div_euclid(period), index.rem_euclid(period));
    let (all, last, first) = (at(w), at(w - 1), at(1));
    let partial = if rest <= w {
        at(rest)
    } else {
        at(2 * w - 1 - rest)
    };
    let mut sum = [0_i64; 4];
    for channel in 0..4 {
        let round = all[channel] + last[channel] - first[channel];
        let partial = if rest <= w {
            partial[channel]
        } else {
            all[channel] + last[channel] - partial[channel]
        };
        sum[channel] = turns * round + partial;
    }
    sum
}

/// Index `index` of a line `length` long, mirrored past either end without
/// repeating the end itself.
pub(crate) fn mirrored(index: i64, length: i64) -> i64 {
    if length <= 1 {
        return 0;
    }
    let period = 2 * (length - 1);
    let folded = index.rem_euclid(period);
    if folded < length {
        folded
    } else {
        period - folded
    }
}

/// Separable box blur. Samples past an edge repeat that edge.
fn box_blur(pixels: &mut [u8], width: u32, height: u32, radius: u32) -> Option<()> {
    if radius == 0 {
        return Some(());
    }
    let len = rgba_len(width, height)?;
    if pixels.len() != len {
        return None;
    }
    let mut horizontal = vec![0_u8; len];
    let mut prefix = Vec::new();
    blur_horizontal(pixels, &mut horizontal, width, height, radius, &mut prefix)?;
    blur_vertical(&horizontal, pixels, width, height, radius, &mut prefix)
}

fn blur_horizontal(
    src: &[u8],
    dst: &mut [u8],
    width: u32,
    height: u32,
    radius: u32,
    prefix: &mut Vec<[u32; 4]>,
) -> Option<()> {
    let width_us = usize::try_from(width).ok()?;
    let stride = width_us.checked_mul(4)?;
    let radius_us = usize::try_from(radius).ok()?;
    let window = usize::try_from(radius.checked_mul(2)?.checked_add(1)?).ok()?;
    let extended = width_us.checked_add(radius_us)?.checked_add(radius_us)?;
    prefix.clear();
    prefix.try_reserve_exact(extended.checked_add(1)?).ok()?;
    for y in 0..usize::try_from(height).ok()? {
        let row = y.checked_mul(stride)?;
        let samples = src.get(row..row + stride)?;
        fill_prefix(prefix, extended, |index| {
            let sample_x = index
                .saturating_sub(radius_us)
                .min(width_us.saturating_sub(1));
            let pixel = samples.get(sample_x * 4..sample_x * 4 + 4)?;
            Some([pixel[0], pixel[1], pixel[2], pixel[3]])
        })?;
        let out = dst.get_mut(row..row + stride)?;
        for x in 0..width_us {
            let sum = prefix_window(prefix, x, window)?;
            let pixel = out.get_mut(x * 4..x * 4 + 4)?;
            for channel in 0..4 {
                pixel[channel] = average(sum[channel], window)?;
            }
        }
    }
    Some(())
}

fn blur_vertical(
    src: &[u8],
    dst: &mut [u8],
    width: u32,
    height: u32,
    radius: u32,
    prefix: &mut Vec<[u32; 4]>,
) -> Option<()> {
    let width_us = usize::try_from(width).ok()?;
    let height_us = usize::try_from(height).ok()?;
    let stride = width_us.checked_mul(4)?;
    let window = usize::try_from(radius.checked_mul(2)?.checked_add(1)?).ok()?;
    let radius_us = usize::try_from(radius).ok()?;
    let extended = height_us.checked_add(window)?.checked_sub(1)?;
    prefix.clear();
    prefix.try_reserve_exact(extended.checked_add(1)?).ok()?;
    for x in 0..width_us {
        fill_prefix(prefix, extended, |index| {
            let sample_y = index
                .saturating_sub(radius_us)
                .min(height_us.saturating_sub(1));
            let at = sample_y
                .checked_mul(stride)?
                .checked_add(x.checked_mul(4)?)?;
            let pixel = src.get(at..at + 4)?;
            Some([pixel[0], pixel[1], pixel[2], pixel[3]])
        })?;
        for y in 0..height_us {
            let sum = prefix_window(prefix, y, window)?;
            let at = y.checked_mul(stride)?.checked_add(x.checked_mul(4)?)?;
            let pixel = dst.get_mut(at..at + 4)?;
            for channel in 0..4 {
                pixel[channel] = average(sum[channel], window)?;
            }
        }
    }
    Some(())
}

fn fill_prefix(
    prefix: &mut Vec<[u32; 4]>,
    extended: usize,
    mut sample: impl FnMut(usize) -> Option<[u8; 4]>,
) -> Option<()> {
    prefix.clear();
    prefix.push([0_u32; 4]);
    let mut sum = [0_u32; 4];
    for index in 0..extended {
        let pixel = sample(index)?;
        for channel in 0..4 {
            sum[channel] = sum[channel].saturating_add(u32::from(pixel[channel]));
        }
        prefix.push(sum);
    }
    Some(())
}

fn prefix_window(prefix: &[[u32; 4]], index: usize, window: usize) -> Option<[u32; 4]> {
    let end = prefix.get(index.checked_add(window)?)?;
    let start = prefix.get(index)?;
    Some([
        end[0].saturating_sub(start[0]),
        end[1].saturating_sub(start[1]),
        end[2].saturating_sub(start[2]),
        end[3].saturating_sub(start[3]),
    ])
}

fn average(sum: u32, window: usize) -> Option<u8> {
    let window = u32::try_from(window).ok()?;
    if window == 0 {
        return None;
    }
    u8::try_from(sum / window).ok()
}

fn fill(width: u32, height: u32, pixel: [u8; 4]) -> Option<CpuBytes> {
    let len = rgba_len(width, height)?;
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(len).ok()?;
    rgba.resize(len, 0);
    for chunk in rgba.chunks_mut(4) {
        chunk.copy_from_slice(&pixel);
    }
    CpuBytes::new(width, height, rgba).ok()
}

/// `output = source + destination * (1 - source.alpha)`, truncated.
pub(crate) fn over_into(destination: &mut [u8], source: &[u8]) {
    for (dest, src) in destination.chunks_mut(4).zip(source.chunks(4)) {
        let (Some(dest), Some(src)) = (dest.get_mut(..4), src.get(..4)) else {
            continue;
        };
        let inverse = u16::from(255_u8.saturating_sub(src[3]));
        for channel in 0..4 {
            let mixed = u16::from(src[channel]) + u16::from(dest[channel]) * inverse / 255;
            dest[channel] = u8::try_from(mixed.min(255)).unwrap_or(255);
        }
    }
}

fn round_u32(value: f64) -> Option<u32> {
    if !value.is_finite() || value < 0.0 {
        return None;
    }
    let rounded = value.round();
    if rounded > f64::from(u32::MAX) {
        return None;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Some(rounded as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pixel(width: u32, height: u32, rgba: &[u8]) -> CpuBytes {
        CpuBytes::new(width, height, rgba.to_vec()).expect("bytes")
    }

    /// A move blur that slides every point `across` pixels right over
    /// the shutter, evenly, from half that left of where it is.
    fn sliding(across: f32) -> crate::gpu::MoveBlurField {
        let steps = crate::gpu::MOVE_BLUR_STEPS;
        let mut maps = [[0.0; 9]; crate::gpu::MOVE_BLUR_STEPS + 1];
        for (k, map) in maps.iter_mut().enumerate() {
            let shift = across * (k as f32 / steps as f32 - 0.5);
            *map = [1.0, 0.0, shift, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        }
        crate::gpu::MoveBlurField { maps }
    }

    #[test]
    fn a_move_blur_smears_a_point_into_an_even_line_along_its_path() {
        // One white point in a 32 by 5 picture, slid 8 pixels.
        let mut bytes = vec![0_u8; 32 * 5 * 4];
        let at = (2 * 32 + 16) * 4;
        bytes[at..at + 4].copy_from_slice(&[255; 4]);
        let point = pixel(32, 5, &bytes);
        let smeared = move_blurred(point.clone(), sliding(8.0));
        let alpha = |x: usize, y: usize| smeared.rgba()[(y * 32 + x) * 4 + 3];
        // The other rows stay empty; the line runs about 8 pixels across,
        // even along its middle but for the ripple of taps under a pixel
        // apart, and keeps the point's weight.
        for x in 0..32 {
            assert_eq!(alpha(x, 1), 0);
            assert_eq!(alpha(x, 3), 0);
        }
        let lit: Vec<usize> = (0..32).filter(|&x| alpha(x, 2) > 0).collect();
        assert!((8..=10).contains(&lit.len()), "{lit:?}");
        let line: Vec<u8> = (0..32).map(|x| alpha(x, 2)).collect();
        assert!(
            (13..=19).all(|x| alpha(x, 2).abs_diff(alpha(14, 2)) <= 5),
            "{line:?}"
        );
        let total: u32 = (0..32).map(|x| u32::from(alpha(x, 2))).sum();
        assert!(total.abs_diff(255) <= 8, "{total}");
        // No move copies the picture as it is.
        assert_eq!(
            move_blurred(point.clone(), sliding(0.0)).rgba(),
            point.rgba()
        );
        // Past the canvas's edge there is nothing to read: a full row
        // smeared fades only at its ends.
        let row = pixel(32, 1, &[200; 32 * 4]);
        let smeared = move_blurred(row, sliding(8.0));
        assert_eq!(smeared.rgba()[16 * 4 + 3], 200);
        assert!(smeared.rgba()[3] < 160, "{}", smeared.rgba()[3]);
    }

    fn even(half: f32) -> crate::gpu::DefocusField {
        crate::gpu::DefocusField {
            base: half,
            across: 0.0,
            down: 0.0,
            most: 100.0,
            blades: 0,
        }
    }

    #[test]
    fn a_line_mirrors_past_either_end_without_its_end_twice() {
        let at: Vec<i64> = (-3..8).map(|index| mirrored(index, 5)).collect();
        assert_eq!(at, [3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1]);
        assert_eq!(mirrored(-7, 1), 0);
    }

    #[test]
    fn a_row_summed_mirrored_matches_reading_it_pixel_by_pixel() {
        for w in [1_i64, 2, 3, 7] {
            let row: Vec<u8> = (0..w).map(|i| (i * 37 % 251 + 3) as u8).collect();
            let mut running = vec![[0_u32; 4]];
            for &value in &row {
                let last = running[running.len() - 1];
                running.push(last.map(|sum| sum + u32::from(value)));
            }
            let read = |i: i64| i64::from(row[mirrored(i, w) as usize]);
            for index in -30..30 {
                let by_hand: i64 = if index >= 0 {
                    (0..index).map(read).sum()
                } else {
                    -(index..0).map(read).sum::<i64>()
                };
                assert_eq!(mirrored_sum(&running, index, w)[0], by_hand, "{w} {index}");
            }
        }
    }

    #[test]
    fn a_point_off_the_focus_spreads_into_an_even_disc() {
        // One bright pixel in the middle of a dark 31 by 31.
        let mut dark = [0_u8, 0, 0, 255].repeat(31 * 31);
        dark[(15 * 31 + 15) * 4..(15 * 31 + 15) * 4 + 3].copy_from_slice(&[255; 3]);
        let point = CpuBytes::new(31, 31, dark).unwrap();
        let disc = defocused(point, even(6.0));
        let at = |x: i64, y: i64| disc.rgba()[((y * 31 + x) * 4) as usize];
        let lit = at(15, 15);
        assert!(lit > 0);
        for y in 0..31 {
            for x in 0..31 {
                let away = (((x - 15) * (x - 15) + (y - 15) * (y - 15)) as f64).sqrt();
                if away < 5.5 {
                    // Even across the disc, a lens's bokeh, not brighter
                    // in the middle as a Gaussian is.
                    assert_eq!(at(x, y), lit, "{x} {y}");
                } else if away > 6.5 {
                    assert_eq!(at(x, y), 0, "{x} {y}");
                }
            }
        }
        // Opaque stays opaque.
        assert!(disc.rgba().chunks(4).all(|pixel| pixel[3] == 255));
    }

    #[test]
    fn a_bladed_iris_spreads_a_point_into_its_polygon_corner_up() {
        let mut dark = [0_u8, 0, 0, 255].repeat(31 * 31);
        dark[(15 * 31 + 15) * 4..(15 * 31 + 15) * 4 + 3].copy_from_slice(&[255; 3]);
        let point = CpuBytes::new(31, 31, dark).unwrap();
        let through = |blades: u8| {
            let field = crate::gpu::DefocusField {
                blades,
                ..even(8.0)
            };
            let spread = defocused(point.clone(), field);
            move |x: usize, y: usize| spread.rgba()[(y * 31 + x) * 4]
        };
        let round = through(0);
        // Round, 7 px off is inside the radius of 8 every way.
        for (x, y) in [(15, 8), (15, 22), (22, 15), (8, 15)] {
            assert!(round(x, y) > 0, "{x} {y}");
        }
        // Five blades: a corner 8 px up, a flat edge 6.5 px down.
        let five = through(5);
        assert!(five(15, 8) > 0);
        assert_eq!(five(15, 22), 0);
        // Six: corners up and down, flat sides 6.9 px either way (the
        // pixel 7 px out lit only by the sixteenths past 6).
        let six = through(6);
        assert!(six(15, 8) > 0 && six(15, 22) > 0);
        assert_eq!((six(23, 15), six(7, 15)), (0, 0));
        assert!(six(21, 15) > 0 && six(9, 15) > 0);
    }

    #[test]
    fn an_iris_row_is_the_most_sixteenths_inside_every_edge() {
        use crate::gpu::Iris;
        assert_eq!(Iris::of(0), None);
        assert_eq!(Iris::of(2), None);
        assert_eq!(Iris::of(10), None);
        // A square on its corner: |up| + |across| within the radius.
        let four = Iris::of(4).unwrap();
        for up in [-160_i32, -100, -1, 0, 37, 160] {
            let by_hand = 160 - up.unsigned_abs();
            let span = four.span(160, up).unwrap();
            assert!(span.abs_diff(by_hand) <= 1, "{up} {span}");
        }
        assert_eq!(four.span(160, 170), None);
        assert_eq!(four.span(160, -170), None);
        // A hexagon's flat sides are its apothem out.
        let six = Iris::of(6).unwrap();
        assert_eq!(six.span(160, 0), Some(138));
        // A triangle's flat edge is half the radius down: past it, nothing.
        let three = Iris::of(3).unwrap();
        assert!(three.span(160, -80).is_some());
        assert_eq!(three.span(160, -81), None);
        assert_eq!(three.span(160, 160), Some(0));
    }

    #[test]
    fn a_defocus_disc_reads_mirrored_edges_and_weighs_its_part_pixel() {
        // A bright first pixel on a dark row of 20, its five disc rows
        // all mirrored onto that one row, each reading the edge pixel
        // once (not again past the edge, as repeating it would).
        let mut row = vec![0_u8; 20 * 4];
        row[..4].copy_from_slice(&[255, 255, 255, 255]);
        let line = CpuBytes::new(20, 1, row.clone()).unwrap();
        // A radius of 2: rows of half widths 2, 1 and 11/16 twice, and 0
        // twice, weighing 80 + 2·70 + 2·16 in all.
        assert_eq!(disc_span(32, 1), (1, 11));
        let lit = 5 * 16 * 255 / (80 + 2 * 70 + 2 * 16);
        assert_eq!(
            &defocused(line.clone(), even(2.0)).rgba()[..4],
            &[lit as u8; 4]
        );
        // Two and a half: half widths 2 and 8/16, 2 and 4/16 twice, 1 and
        // 8/16 twice, the part pixels past them dark.
        let lit = 5 * 16 * 255 / (96 + 2 * 88 + 2 * 64);
        assert_eq!(defocused(line.clone(), even(2.5)).rgba()[0], lit as u8);
        // A flat picture stays as it is, edges and all.
        let flat = CpuBytes::new(6, 4, [90_u8, 40, 200, 255].repeat(24)).unwrap();
        assert_eq!(defocused(flat.clone(), even(3.3)).rgba(), flat.rgba());
        // Under a sixteenth of a pixel, nothing moves.
        assert_eq!(defocused(line.clone(), even(0.02)).rgba(), line.rgba());
    }

    #[test]
    fn a_canvas_color_is_six_hex_digits_or_a_packed_word() {
        assert_eq!(canvas_rgba("#336699"), Some([0x33, 0x66, 0x99, 255]));
        assert_eq!(canvas_rgba("336699"), Some([0x33, 0x66, 0x99, 255]));
        assert_eq!(canvas_rgba("0x80336699"), Some([0x33, 0x66, 0x99, 0x80]));
        assert_eq!(canvas_rgba("white"), None);
        assert_eq!(canvas_rgba(""), None);
        assert_eq!(canvas_rgba("#12345"), None);
    }

    #[test]
    fn a_cover_keeps_the_center_and_a_blur_of_one_pixel_averages_the_edge() {
        let sharp = pixel(2, 1, &[255, 0, 0, 255, 0, 0, 255, 255]);
        // Scaled to 4x2 between the pixel centers, then the middle two columns.
        let covered = cover(&sharp, 2, 2).expect("cover");
        assert_eq!(
            covered.rgba(),
            &[
                191, 0, 64, 255, 64, 0, 191, 255, 191, 0, 64, 255, 64, 0, 191, 255
            ]
        );
        let placed = pixel(
            2,
            2,
            &[255, 0, 0, 255, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0],
        );
        let blurred = over_backdrop(placed, Some(&sharp), &Backdrop::Blur(1));
        assert_eq!(
            blurred.rgba(),
            &[
                255, 0, 0, 255, 0, 0, 255, 255, 148, 0, 106, 255, 106, 0, 148, 255
            ]
        );
    }

    #[test]
    fn a_color_shows_through_a_transparent_pixel() {
        let top = pixel(1, 1, &[0, 0, 0, 0]);
        let painted = over_backdrop(top, None, &Backdrop::Color([1, 2, 3, 255]));
        assert_eq!(painted.rgba(), &[1, 2, 3, 255]);
    }

    #[test]
    fn a_blur_that_is_not_a_radius_uses_the_color() {
        let mut canvas = MaterialCanvas {
            kind: "canvas_blur".to_owned(),
            blur: f64::NAN,
            color: "#010203".to_owned(),
            ..MaterialCanvas::default()
        };
        assert!(matches!(
            segment_backdrop(&canvas, 2, 2),
            Backdrop::Color([1, 2, 3, 255])
        ));
        canvas.blur = -1.0;
        assert!(matches!(
            segment_backdrop(&canvas, 2, 2),
            Backdrop::Color([1, 2, 3, 255])
        ));
    }
}
