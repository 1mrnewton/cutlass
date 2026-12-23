//! An export's picture at a size other than the one it was drawn at: a
//! smaller file's, or a larger one's when no GPU draws it that large.
//!
//! The rows are worked out side by side, as this ran on the thread that
//! feeds the encoder and took most of an export at another size.

use rayon::prelude::*;

use crate::ExportError;

/// The rows one piece of work holds.
const BAND: usize = 32;

/// `src` drawn at `dst_w` by `dst_h`. A smaller edge averages the source
/// pixels each output pixel covers, so detail does not shimmer; a larger
/// edge repeats each source pixel, so a grown picture stays exactly the
/// preview's. Colour is weighted by alpha, so a transparent pixel's colour
/// does not bleed into its neighbours.
pub(crate) fn scale_rgba(
    src_w: u32,
    src_h: u32,
    src: &[u8],
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>, ExportError> {
    let src_len = rgba_len(src_w, src_h).ok_or(ExportError::Canvas)?;
    if src.len() != src_len {
        return Err(ExportError::Picture("rgba length".to_owned()));
    }
    if src_w == dst_w && src_h == dst_h {
        return Ok(src.to_vec());
    }
    let dst_len = rgba_len(dst_w, dst_h).ok_or(ExportError::Limit)?;
    let columns = Taps::along(src_w, dst_w)?;
    let rows = Taps::along(src_h, dst_h)?;
    let src_row = rgba_len(src_w, 1).ok_or(ExportError::Limit)?;
    let dst_row = rgba_len(dst_w, 1).ok_or(ExportError::Limit)?;
    let grown = dst_w >= src_w && dst_h >= src_h;
    let mut dst = vec![0_u8; dst_len];
    dst.par_chunks_mut(dst_row * BAND)
        .enumerate()
        .try_for_each(|(band, out)| {
            let picture = Picture {
                src,
                src_row,
                columns: &columns,
                rows: &rows,
            };
            if grown {
                picture.repeat(band * BAND, out, dst_row)
            } else {
                picture.average(band * BAND, out, dst_row)
            }
        })
        .ok_or_else(|| ExportError::Picture("row".to_owned()))?;
    Ok(dst)
}

/// A picture and what each output row and column reads of it.
struct Picture<'a> {
    src: &'a [u8],
    src_row: usize,
    columns: &'a Taps,
    rows: &'a Taps,
}

impl Picture<'_> {
    fn row(&self, index: usize) -> Option<&[[u8; 4]]> {
        let from = index.checked_mul(self.src_row)?;
        let row = self.src.get(from..from.checked_add(self.src_row)?)?;
        Some(row.as_chunks::<4>().0)
    }

    /// The output rows from `first` on, each the average of what it covers.
    fn average(&self, first: usize, out: &mut [u8], dst_row: usize) -> Option<()> {
        let mut line = vec![[0.0_f32; 4]; self.src_row / 4];
        for (at, out) in out.chunks_exact_mut(dst_row).enumerate() {
            line.fill([0.0; 4]);
            for tap in self.rows.of(first + at)? {
                for (sum, pixel) in line.iter_mut().zip(self.row(tap.index)?) {
                    let alpha = f32::from(pixel[3]) * tap.weight;
                    sum[0] += f32::from(pixel[0]) * alpha;
                    sum[1] += f32::from(pixel[1]) * alpha;
                    sum[2] += f32::from(pixel[2]) * alpha;
                    sum[3] += alpha;
                }
            }
            for (column, out) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let mut mean = [0.0_f32; 4];
                for tap in self.columns.of(column)? {
                    for (mean, sum) in mean.iter_mut().zip(line.get(tap.index)?) {
                        *mean += sum * tap.weight;
                    }
                }
                let alpha = mean[3];
                *out = if alpha <= 0.0 {
                    [0; 4]
                } else {
                    [
                        byte(mean[0] / alpha),
                        byte(mean[1] / alpha),
                        byte(mean[2] / alpha),
                        byte(alpha),
                    ]
                };
            }
        }
        Some(())
    }

    /// The output rows from `first` on when no edge shrinks: each pixel is
    /// one of the source's, and a row that reads the row the last one read
    /// is that row again. A pixel nothing shows of is clear, as averaging
    /// leaves it.
    fn repeat(&self, first: usize, out: &mut [u8], dst_row: usize) -> Option<()> {
        let mut last = None;
        for at in 0..out.len() / dst_row {
            let index = self.rows.of(first + at)?.first()?.index;
            let start = at * dst_row;
            if last == Some(index) {
                out.copy_within(start - dst_row..start, start);
                continue;
            }
            last = Some(index);
            let row = self.row(index)?;
            let pixels = out.get_mut(start..start + dst_row)?.as_chunks_mut::<4>().0;
            for (tap, out) in self.columns.taps.iter().zip(pixels) {
                let pixel = *row.get(tap.index)?;
                *out = if pixel[3] == 0 { [0; 4] } else { pixel };
            }
        }
        Some(())
    }
}

/// One source pixel's share of an output pixel.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Tap {
    index: usize,
    weight: f32,
}

/// For each output pixel along an edge, the source pixels it reads and
/// their weights, which add up to one, all in one list.
struct Taps {
    taps: Vec<Tap>,
    /// Where each output pixel's taps end; they start where the last ended.
    ends: Vec<usize>,
}

impl Taps {
    /// Shrinking covers the span the output pixel stands for; growing reads
    /// the one source pixel it falls on.
    fn along(src_edge: u32, dst_edge: u32) -> Result<Self, ExportError> {
        if src_edge == 0 || dst_edge == 0 {
            return Err(ExportError::Canvas);
        }
        let src = f64::from(src_edge);
        let ratio = src / f64::from(dst_edge);
        let last = usize::try_from(src_edge - 1).map_err(|_| ExportError::Limit)?;
        let edge = usize::try_from(dst_edge).map_err(|_| ExportError::Limit)?;
        let mut taps = Vec::with_capacity(edge);
        let mut ends = Vec::with_capacity(edge);
        for out in 0..dst_edge {
            let start = f64::from(out) * ratio;
            if ratio > 1.0 {
                let end = (start + ratio).min(src);
                let mut at = start.floor();
                while at < end {
                    let covered = (at + 1.0).min(end) - at.max(start);
                    if covered > 0.0 {
                        taps.push(Tap {
                            index: index_of(at, last),
                            weight: weight_of(covered / ratio),
                        });
                    }
                    at += 1.0;
                }
            } else {
                taps.push(Tap {
                    index: index_of(start.floor(), last),
                    weight: 1.0,
                });
            }
            ends.push(taps.len());
        }
        Ok(Self { taps, ends })
    }

    fn of(&self, out: usize) -> Option<&[Tap]> {
        let start = match out.checked_sub(1) {
            Some(before) => *self.ends.get(before)?,
            None => 0,
        };
        self.taps.get(start..*self.ends.get(out)?)
    }
}

/// A whole, non-negative source position as an index no later than `last`.
fn index_of(position: f64, last: usize) -> usize {
    // `position` is whole and at least zero; a value past `last` is clamped.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let index = position.max(0.0) as usize;
    index.min(last)
}

fn weight_of(share: f64) -> f32 {
    // A share is between zero and one.
    #[allow(clippy::cast_possible_truncation)]
    {
        share as f32
    }
}

fn byte(value: f32) -> u8 {
    // Clamped to the byte range first.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        value.round().clamp(0.0, 255.0) as u8
    }
}

/// The bytes of a `width` by `height` picture.
pub(crate) fn rgba_len(width: u32, height: u32) -> Option<usize> {
    usize::try_from(width)
        .ok()?
        .checked_mul(usize::try_from(height).ok()?)?
        .checked_mul(4)
}

#[cfg(test)]
mod tests;
