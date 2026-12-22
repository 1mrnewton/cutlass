//! Where a picture changes to another shot.
//!
//! Every frame of the range is read once, forward, and kept only as a small
//! luma grid, so a file of any length takes the memory of one picture and
//! a cut is found to the frame. A frame's score is the mean absolute
//! difference of its grid from the frame before, on a 0–100 scale.
//!
//! A cut is a single jump: its score is at least [`SCENE_SCORE`] and stands
//! [`STANDS_OUT`] times over the frames around it. A fast pan, a shake or a
//! strobe changes frame after frame, so none of its frames stands out. A
//! flash jumps and comes back: when the picture from before the jump is
//! seen again within [`FLASH`], there was no cut. A dissolve or a fade has
//! no jump and is not a cut.
//!
//! The luma grid reads the first plane of any planar picture: Y, or G for
//! GBR, at 8, 10 or 12 bits.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::path::Path;

use cutlass_codec::access::PixelFormat;
use cutlass_model::{Micros, TimeRange};

use crate::error::EngineError;
use crate::reader::{DecodedFrame, ReaderFactory};

/// Cells in the luma grid. The edge is 32.
pub const SCENE_CELLS: usize = 32 * 32;

/// The least score, on a 0–100 scale, of the first frame of a new shot.
pub const SCENE_SCORE: f64 = 7.0;

/// How many times over its neighbours a cut's score stands.
const STANDS_OUT: f64 = 2.5;

/// Frames on each side a score is held against.
const AROUND: usize = 5;

/// How soon, in microseconds, a flash is over and its shot back.
const FLASH: i64 = 300_000;

/// How near the picture is to the one before a flash once it is over, as a
/// share of the flash's own score.
const CAME_BACK: f64 = 0.4;

/// The most frames held while a flash may still come back, however many a
/// second the file has.
const MOST_HELD: usize = 96;

/// The most samples a grid cell reads along each side.
const CELL_SAMPLES: u32 = 16;

const EDGE: u32 = 32;

/// Why the picture could not be scored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneError {
    /// The path could not be opened.
    Missing,
    /// The file has no picture this scan can read.
    NoPicture,
    /// The first picture could not be decoded.
    Decode,
    /// The caller asked for the scan to end.
    Stopped,
}

/// Source times inside `range` where another shot starts: the start of its
/// first frame. The start of `range` is not a cut, and an empty list is one
/// shot.
///
/// `going` hears how much of the range is read, 0 to 1, at every frame, and
/// ends the scan with [`SceneError::Stopped`] by answering `false`.
pub fn scene_cuts(
    factory: &ReaderFactory,
    path: &Path,
    range: &TimeRange,
    going: &mut dyn FnMut(f64) -> bool,
) -> Result<Vec<Micros>, SceneError> {
    if range.duration.0 <= 0 || range.start.0 < 0 {
        return Err(SceneError::Decode);
    }
    let mut media = factory.open(path).map_err(scene_error)?;
    let mut finder = CutFinder::default();
    let (mut saw_frame, mut stopped, mut read) = (false, false, false);
    media
        .each_picture(range, &mut |held| {
            saw_frame = true;
            #[allow(clippy::cast_precision_loss)]
            let done = held.start.0.saturating_sub(range.start.0) as f64 / range.duration.0 as f64;
            if !going(done.clamp(0.0, 1.0)) {
                stopped = true;
                return false;
            }
            if let Some(grid) = luma_grid(&held.frame) {
                read = true;
                finder.push(held.start.0, grid);
            }
            true
        })
        .map_err(scene_error)?;
    if stopped {
        return Err(SceneError::Stopped);
    }
    if !read {
        return Err(if saw_frame {
            SceneError::Decode
        } else {
            SceneError::NoPicture
        });
    }
    Ok(finder.finish().into_iter().map(Micros).collect())
}

/// Times in `times` whose grid starts another shot. `times` and `grids` are
/// paired in order, one of each a frame; a short list ends the pair.
#[must_use]
pub fn cut_times(times: &[i64], grids: &[[u8; SCENE_CELLS]]) -> Vec<i64> {
    let mut finder = CutFinder::default();
    for (time, grid) in times.iter().zip(grids) {
        finder.push(*time, *grid);
    }
    finder.finish()
}

/// One frame as the finder holds it.
struct Look {
    time: i64,
    grid: [u8; SCENE_CELLS],
    /// Its difference from the frame before.
    score: f64,
}

/// Finds cuts in frames given one at a time, holding only the few that a
/// verdict needs.
#[derive(Default)]
struct CutFinder {
    held: VecDeque<Look>,
    /// The first held frame with no verdict yet.
    next: usize,
    /// A flash lasts to here, and no frame up to it is a cut.
    flash_to: Option<i64>,
    cuts: Vec<i64>,
}

impl CutFinder {
    fn push(&mut self, time: i64, grid: [u8; SCENE_CELLS]) {
        let score = self
            .held
            .back()
            .map_or(0.0, |before| difference(&before.grid, &grid));
        self.held.push_back(Look { time, grid, score });
        while self.held.get(self.next).is_some_and(|look| {
            (self.held.len() > self.next + AROUND && time.saturating_sub(look.time) >= FLASH)
                || self.held.len() >= MOST_HELD
        }) {
            self.judge();
        }
    }

    fn finish(mut self) -> Vec<i64> {
        while self.next < self.held.len() {
            self.judge();
        }
        self.cuts
    }

    /// Decide the next frame, then let go of what no later one needs.
    fn judge(&mut self) {
        let at = self.next;
        self.next += 1;
        if let Some(time) = self.cut_at(at) {
            self.cuts.push(time);
        }
        while self.next > AROUND + 1 {
            self.held.pop_front();
            self.next -= 1;
        }
    }

    fn cut_at(&mut self, at: usize) -> Option<i64> {
        let look = self.held.get(at)?;
        let before = self.held.get(at.checked_sub(1)?)?;
        if look.score < SCENE_SCORE || self.flash_to.is_some_and(|end| look.time <= end) {
            return None;
        }
        let ahead = self.held.range(at + 1..);
        // The first frame held has no score of its own, so it says nothing.
        let around = second_most(self.held.range(at.saturating_sub(AROUND)..at))
            .max(second_most(ahead.clone().take(AROUND)));
        if look.score < STANDS_OUT * around {
            return None;
        }
        let back = ahead
            .take_while(|later| later.time <= look.time.saturating_add(FLASH))
            .find(|later| difference(&before.grid, &later.grid) <= CAME_BACK * look.score);
        if let Some(back) = back {
            self.flash_to = Some(back.time);
            return None;
        }
        Some(look.time)
    }
}

/// The second highest score of `looks`: one more jump close by, another cut
/// or a flash, does not hide a cut, while movement in frame after frame
/// does.
fn second_most<'a>(looks: impl Iterator<Item = &'a Look>) -> f64 {
    let (mut most, mut second) = (0.0_f64, 0.0_f64);
    for look in looks {
        if look.score > most {
            second = most;
            most = look.score;
        } else {
            second = second.max(look.score);
        }
    }
    second
}

/// The mean absolute difference of two grids, 0 to 100.
#[allow(clippy::cast_precision_loss)]
fn difference(before: &[u8; SCENE_CELLS], after: &[u8; SCENE_CELLS]) -> f64 {
    sad(before, after) as f64 * 100.0 / SCENE_CELLS as f64 / 256.0
}

fn scene_error(error: EngineError) -> SceneError {
    match error {
        EngineError::MissingFile { .. }
        | EngineError::UnknownContainer
        | EngineError::Io { .. }
        | EngineError::Read { .. }
        | EngineError::Truncated { .. }
        | EngineError::Hostile { .. } => SceneError::Missing,
        EngineError::NoDecoder { .. }
        | EngineError::NotMedia
        | EngineError::NotReady
        | EngineError::ColorMiss { .. }
        | EngineError::UnknownCodec { .. } => SceneError::NoPicture,
        _ => SceneError::Decode,
    }
}

fn luma_grid(frame: &DecodedFrame) -> Option<[u8; SCENE_CELLS]> {
    match frame.on_cpu().ok()?.as_ref() {
        DecodedFrame::Coded {
            width,
            height,
            pixel,
            bytes,
            ..
        } => {
            let plane = first_plane(*pixel, *width, *height, bytes)?;
            downsample(&plane, *width, *height)
        }
        DecodedFrame::Still(picture) => {
            let plane = first_plane(
                PixelFormat::Rgba8,
                picture.width(),
                picture.height(),
                picture.rgba(),
            )?;
            downsample(&plane, picture.width(), picture.height())
        }
        DecodedFrame::Platform { .. } | DecodedFrame::Surface { .. } => None,
    }
}

/// The first plane of a coded picture as 8-bit samples: Y, or G for GBR,
/// or the luma of packed RGBA. `None` for a layout this scan does not read.
fn first_plane(pixel: PixelFormat, width: u32, height: u32, bytes: &[u8]) -> Option<Cow<'_, [u8]>> {
    let samples = usize::try_from(width)
        .ok()?
        .checked_mul(usize::try_from(height).ok()?)?;
    let shift = match pixel {
        PixelFormat::Yuv420p
        | PixelFormat::Yuv422p
        | PixelFormat::Yuv440p
        | PixelFormat::Yuv444p
        | PixelFormat::Gbrp
        | PixelFormat::Gray8 => return bytes.get(..samples).map(Cow::Borrowed),
        PixelFormat::Rgba8 => {
            let rgba = bytes.get(..samples.checked_mul(4)?)?;
            return rgba
                .as_chunks::<4>()
                .0
                .iter()
                .map(|pixel| {
                    rec601(
                        u16::from(pixel[0]),
                        u16::from(pixel[1]),
                        u16::from(pixel[2]),
                    )
                })
                .collect::<Option<Vec<u8>>>()
                .map(Cow::Owned);
        }
        PixelFormat::Yuv420p10
        | PixelFormat::Yuv422p10
        | PixelFormat::Yuv440p10
        | PixelFormat::Yuv444p10
        | PixelFormat::Gbrp10
        | PixelFormat::Gray10 => 2,
        PixelFormat::Yuv420p12
        | PixelFormat::Yuv422p12
        | PixelFormat::Yuv440p12
        | PixelFormat::Yuv444p12
        | PixelFormat::Gbrp12 => 4,
        PixelFormat::None => return None,
    };
    let wide = bytes.get(..samples.checked_mul(2)?)?;
    Some(Cow::Owned(
        wide.as_chunks::<2>()
            .0
            .iter()
            .map(|pair| {
                let sample = u16::from_le_bytes(*pair) >> shift;
                u8::try_from(sample).unwrap_or(u8::MAX)
            })
            .collect(),
    ))
}

fn rec601(red: u16, green: u16, blue: u16) -> Option<u8> {
    let red = u32::from(u8::try_from(red).ok()?);
    let green = u32::from(u8::try_from(green).ok()?);
    let blue = u32::from(u8::try_from(blue).ok()?);
    Some(u8::try_from((red * 77 + green * 150 + blue * 29) >> 8).unwrap_or(255))
}

fn downsample(plane: &[u8], width: u32, height: u32) -> Option<[u8; SCENE_CELLS]> {
    if width == 0 || height == 0 {
        return None;
    }
    let stride = usize::try_from(width).ok()?;
    if plane.len() < stride.checked_mul(usize::try_from(height).ok()?)? {
        return None;
    }
    let mut grid = [0_u8; SCENE_CELLS];
    for gy in 0..EDGE {
        for gx in 0..EDGE {
            let x0 = gx * width / EDGE;
            let x1 = ((gx + 1) * width / EDGE).max(x0 + 1).min(width);
            let y0 = gy * height / EDGE;
            let y1 = ((gy + 1) * height / EDGE).max(y0 + 1).min(height);
            let mut sum = 0_u64;
            let mut count = 0_u64;
            // A few samples of a large cell say its mean as well as all do.
            let every = |span: u32| span.div_ceil(CELL_SAMPLES).max(1) as usize;
            for y in (y0..y1).step_by(every(y1 - y0)) {
                let row = usize::try_from(y).ok()?.checked_mul(stride)?;
                for x in (x0..x1).step_by(every(x1 - x0)) {
                    let index = row.checked_add(usize::try_from(x).ok()?)?;
                    sum += u64::from(*plane.get(index)?);
                    count += 1;
                }
            }
            if count == 0 {
                return None;
            }
            let cell = usize::try_from(gy * EDGE + gx).ok()?;
            grid[cell] = u8::try_from(sum / count).unwrap_or(255);
        }
    }
    Some(grid)
}

fn sad(left: &[u8; SCENE_CELLS], right: &[u8; SCENE_CELLS]) -> u64 {
    left.iter()
        .zip(right)
        .map(|(before, after)| u64::from(before.abs_diff(*after)))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(value: u8) -> [u8; SCENE_CELLS] {
        [value; SCENE_CELLS]
    }

    /// Frame times at 30 a second.
    fn times(count: usize) -> Vec<i64> {
        (0..count).map(|n| n as i64 * 1_000_000 / 30).collect()
    }

    /// A textured picture, another for every `shot`, moved `by` cells.
    fn picture(shot: usize, by: usize) -> [u8; SCENE_CELLS] {
        std::array::from_fn(|cell| {
            let (x, y) = (cell % 32 + by, cell / 32);
            let patch = (x / 4 * 7 + y / 4 * 13 + shot * 31) * (shot * 2 + 3);
            u8::try_from(patch * 37 % 200).unwrap() + 20
        })
    }

    fn cuts(grids: &[[u8; SCENE_CELLS]]) -> Vec<usize> {
        let times = times(grids.len());
        cut_times(&times, grids)
            .into_iter()
            .map(|cut| times.iter().position(|time| *time == cut).unwrap())
            .collect()
    }

    #[test]
    fn each_shot_starts_on_its_own_first_frame_and_a_steady_one_has_no_cut() {
        let shots = |lengths: &[usize]| -> Vec<_> {
            lengths
                .iter()
                .enumerate()
                .flat_map(|(shot, length)| vec![picture(shot, 0); *length])
                .collect()
        };
        assert!(cuts(&shots(&[60])).is_empty());
        assert_eq!(cuts(&shots(&[17, 40, 23])), vec![17, 57]);
        // A shot of three frames has both its ends found, and a new shot's
        // only frame at the end of the range is one.
        assert_eq!(cuts(&shots(&[20, 3, 20, 1])), vec![20, 23, 43]);
        assert!(cut_times(&[0], &[fill(255)]).is_empty());
    }

    #[test]
    fn a_fast_pan_is_no_cut_and_a_cut_into_one_is() {
        // Still, then a whip pan of a cell a frame, then still.
        let mut pan: Vec<_> = vec![picture(1, 0); 20];
        pan.extend((1..40).map(|by| picture(1, by)));
        pan.extend(vec![picture(1, 39); 20]);
        assert!(cuts(&pan).is_empty(), "{:?}", cuts(&pan));
        // The same with every picture shown twice, as 30 in a 60 file.
        let twice: Vec<_> = pan.iter().flat_map(|grid| [*grid, *grid]).collect();
        assert!(cuts(&twice).is_empty(), "{:?}", cuts(&twice));
        // A slow pan does not hide a cut to another shot.
        let slow = |shot: usize, from: u8| -> Vec<_> {
            (0..20_u8)
                .map(|n| picture(shot, 0).map(|cell| cell / 2 + from + n))
                .collect()
        };
        let cut = [slow(1, 0), slow(2, 60)].concat();
        assert_eq!(cuts(&cut), vec![20]);
    }

    #[test]
    fn a_flash_that_comes_back_is_no_cut_and_one_into_a_new_shot_is_one() {
        for length in [1, 2, 5] {
            let mut flash = vec![picture(1, 0); 20];
            flash.extend(vec![fill(250); length]);
            flash.extend(vec![picture(1, 0); 20]);
            assert!(cuts(&flash).is_empty(), "{length}: {:?}", cuts(&flash));
        }
        // One that fades back to its shot.
        let mut faded = vec![picture(1, 0); 20];
        faded.extend((0..=6_u16).map(|n| {
            picture(1, 0)
                .map(|cell| u8::try_from((250 * (6 - n) + u16::from(cell) * n) / 6).unwrap())
        }));
        faded.extend(vec![picture(1, 0); 20]);
        assert!(cuts(&faded).is_empty(), "{:?}", cuts(&faded));
        // Another shot shown for longer than a flash is a shot.
        let mut away = vec![picture(1, 0); 20];
        away.extend(vec![picture(2, 0); 15]);
        away.extend(vec![picture(1, 0); 20]);
        assert_eq!(cuts(&away), vec![20, 35]);
    }

    #[test]
    fn a_long_file_is_not_held() {
        let mut finder = CutFinder::default();
        for n in 0..5_000_i64 {
            finder.push(n * 4_000, picture(usize::try_from(n / 900).unwrap(), 0));
            assert!(finder.held.len() <= MOST_HELD + AROUND + 1);
        }
        assert_eq!(
            finder.finish(),
            [900, 1_800, 2_700, 3_600, 4_500].map(|n| n * 4_000)
        );
    }

    #[test]
    fn the_grid_reads_the_first_plane_at_any_depth_and_layout() {
        // 32x32 at a level of 100 (8-bit), as 8-bit 4:2:2, 10-bit 4:2:0,
        // 12-bit 4:4:4, gray, and packed RGBA.
        let (width, height) = (32_u32, 32_u32);
        let samples = (width * height) as usize;
        let mut eight = vec![100_u8; samples];
        eight.extend(vec![128_u8; samples]);
        let wide = |level: u16| -> Vec<u8> {
            let mut bytes = Vec::new();
            for _ in 0..samples * 3 {
                bytes.extend(level.to_le_bytes());
            }
            bytes
        };
        let rgba: Vec<u8> = (0..samples).flat_map(|_| [100, 100, 100, 255]).collect();
        for (pixel, bytes) in [
            (PixelFormat::Yuv422p, eight.clone()),
            (PixelFormat::Gray8, eight.clone()),
            (PixelFormat::Yuv420p10, wide(400)),
            (PixelFormat::Yuv444p12, wide(1_600)),
            (PixelFormat::Gray10, wide(400)),
            (PixelFormat::Rgba8, rgba.clone()),
        ] {
            let frame = DecodedFrame::Coded {
                width,
                height,
                pixel,
                primaries: cutlass_codec::access::ColorPrimaries::Bt709,
                transfer: cutlass_codec::access::Transfer::Bt709,
                matrix: cutlass_codec::access::ColorMatrix::Bt709,
                range: cutlass_codec::access::ColorRange::Limited,
                bytes: std::sync::Arc::new(bytes),
            };
            let grid = luma_grid(&frame).unwrap_or_else(|| panic!("{pixel:?}"));
            assert!(
                grid.iter().all(|cell| (99..=100).contains(cell)),
                "{pixel:?}"
            );
        }
        assert!(first_plane(PixelFormat::Yuv420p10, width, height, &[0; 4]).is_none());
    }

    #[test]
    fn a_missing_file_is_not_a_scene_cut() {
        let error = scene_cuts(
            &ReaderFactory::new(),
            Path::new("no-such-picture"),
            &TimeRange::new(0, 1_000_000),
            &mut |_| true,
        )
        .expect_err("missing");
        assert_eq!(error, SceneError::Missing);
        let error = scene_cuts(
            &ReaderFactory::new(),
            Path::new("no-such-picture"),
            &TimeRange::new(0, 0),
            &mut |_| true,
        )
        .expect_err("range");
        assert_eq!(error, SceneError::Decode);
    }
}
