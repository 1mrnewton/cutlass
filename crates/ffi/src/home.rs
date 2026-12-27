//! What a phone's home screen shows beside its lists: the glow behind the
//! top of the screen, taken from the last project's picture, and how long
//! ago that project was edited.

/// The glow's size. The screen stretches it, so it holds no detail.
const WIDTH: usize = 16;
const HEIGHT: usize = 9;

/// A picture with less light or less color than this gives no glow: a black
/// or gray one would only leave the screen flat.
const LEAST_LIGHT: f32 = 0.03;
const LEAST_COLOR: f32 = 0.06;

/// How bright the glow is on average, and at its brightest. White text reads
/// at better than 6:1 on the brightest.
const LIGHT: f32 = 0.27;
const MOST_LIGHT: f32 = 0.38;

/// How far a dark picture may be raised toward [`LIGHT`].
const MOST_RAISE: f32 = 2.5;

/// How much stronger the glow's color is than the picture's; the blur mixes
/// colors and leaves them grayer.
const COLOR: f32 = 2.0;

/// The soft color behind the top of the home screen: a tiny picture the
/// screen stretches over it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Glow {
    pub width: u32,
    pub height: u32,
    /// Opaque sRGB pixels, `width * height * 4` bytes.
    pub rgba: Vec<u8>,
}

/// The glow of a project whose card picture is `rgba`, `width` by `height`
/// opaque sRGB pixels. A small copy of the picture is enough. `None` when
/// the picture is too dark or too gray to give one, or the bytes do not
/// match its size.
#[must_use]
pub fn project_glow(width: u32, height: u32, rgba: &[u8]) -> Option<Glow> {
    let (width, height) = (usize::try_from(width).ok()?, usize::try_from(height).ok()?);
    if width == 0 || height == 0 || rgba.len() != width.checked_mul(height)?.checked_mul(4)? {
        return None;
    }
    let mut cells = shrink(width, height, rgba);
    let count = cells.len() as f32;
    let light = cells.iter().map(luma).sum::<f32>() / count;
    let color = cells.iter().map(chroma).sum::<f32>() / count;
    if light < LEAST_LIGHT || color < LEAST_COLOR {
        return None;
    }
    for _ in 0..3 {
        cells = blur(&cells);
    }
    let raise = (LIGHT / light).min(MOST_RAISE);
    let rgba = cells
        .iter()
        .flat_map(|cell| {
            let [r, g, b] = lit(cell, raise);
            [byte(r), byte(g), byte(b), 255]
        })
        .collect();
    Some(Glow {
        width: WIDTH as u32,
        height: HEIGHT as u32,
        rgba,
    })
}

/// Average the picture down to the glow's size. A picture smaller than that
/// repeats its pixels.
fn shrink(width: usize, height: usize, rgba: &[u8]) -> Vec<[f32; 3]> {
    let mut cells = Vec::with_capacity(WIDTH * HEIGHT);
    for row in 0..HEIGHT {
        let rows = span(row, HEIGHT, height);
        for column in 0..WIDTH {
            let mut sum = [0.0_f32; 3];
            let mut count = 0.0_f32;
            for y in rows.clone() {
                for x in span(column, WIDTH, width) {
                    let at = (y * width + x) * 4;
                    if let Some(pixel) = rgba.get(at..at + 3) {
                        for (sum, value) in sum.iter_mut().zip(pixel) {
                            *sum += f32::from(*value) / 255.0;
                        }
                        count += 1.0;
                    }
                }
            }
            cells.push(sum.map(|sum| sum / count.max(1.0)));
        }
    }
    cells
}

/// The source pixels cell `index` of `cells` covers, at least one of `size`.
fn span(index: usize, cells: usize, size: usize) -> std::ops::Range<usize> {
    let from = index * size / cells;
    let to = ((index + 1) * size / cells).max(from + 1);
    from..to.min(size)
}

/// Average each cell with those beside it; an edge repeats itself.
fn blur(cells: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let near = |at: usize, size: usize| [at.saturating_sub(1), at, (at + 1).min(size - 1)];
    (0..WIDTH * HEIGHT)
        .map(|index| {
            let mut sum = [0.0_f32; 3];
            for y in near(index / WIDTH, HEIGHT) {
                for x in near(index % WIDTH, WIDTH) {
                    if let Some(cell) = cells.get(y * WIDTH + x) {
                        for (sum, value) in sum.iter_mut().zip(cell) {
                            *sum += value / 9.0;
                        }
                    }
                }
            }
            sum
        })
        .collect()
}

/// A cell with its light and color set for text to sit on.
fn lit(cell: &[f32; 3], raise: f32) -> [f32; 3] {
    let gray = luma(cell);
    let strong = cell.map(|value| (gray + (value - gray) * COLOR).max(0.0) * raise);
    let over = (luma(&strong) / MOST_LIGHT).max(1.0);
    strong.map(|value| value / over)
}

fn luma([r, g, b]: &[f32; 3]) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

fn chroma([r, g, b]: &[f32; 3]) -> f32 {
    r.max(*g).max(*b) - r.min(*g).min(*b)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn byte(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Have model downloads ask the phone how much room it has before they
/// start, where the phone can say.
pub(crate) fn measure_free_room() {
    #[cfg(target_vendor = "apple")]
    cutlass_download::measure_room_with(free_room);
}

#[cfg(all(target_vendor = "apple", not(test)))]
use cutlass_platform_apple::free_room;

/// The folder name under which a test's home is on a phone with 800 MB
/// free.
#[cfg(all(target_vendor = "apple", test))]
pub(crate) const ROOM_800_MB: &str = "phone-with-800-mb-free";

/// The folder name under which a test's home is on a phone with 500 MB
/// free.
#[cfg(all(target_vendor = "apple", test))]
pub(crate) const ROOM_500_MB: &str = "phone-with-500-mb-free";

/// The phone's own answer, but for a home under [`ROOM_800_MB`] or
/// [`ROOM_500_MB`].
#[cfg(all(target_vendor = "apple", test))]
fn free_room(folder: &std::path::Path) -> Option<u64> {
    let under = |name: &str| folder.components().any(|part| part.as_os_str() == name);
    if under(ROOM_800_MB) {
        Some(800_000_000)
    } else if under(ROOM_500_MB) {
        Some(500_000_000)
    } else {
        cutlass_platform_apple::free_room(folder)
    }
}

/// How long ago a project saved at `modified_ms` was edited, as its card
/// says it at `now_ms`, both milliseconds since 1970.
#[must_use]
pub fn edited_label(modified_ms: i64, now_ms: i64) -> String {
    let minutes = now_ms.saturating_sub(modified_ms).max(0) / 60_000;
    let (hours, days) = (minutes / 60, minutes / 1_440);
    if minutes < 1 {
        "Edited just now".to_owned()
    } else if hours < 1 {
        format!("Edited {minutes}m ago")
    } else if days < 1 {
        format!("Edited {hours}h ago")
    } else if days < 7 {
        format!("Edited {days}d ago")
    } else if days < 365 {
        format!("Edited {}w ago", days / 7)
    } else {
        format!("Edited {}y ago", days / 365)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(pixel: [u8; 3]) -> Vec<u8> {
        let [r, g, b] = pixel;
        [r, g, b, 255].repeat(32 * 18)
    }

    fn cells(glow: &Glow) -> Vec<[f32; 3]> {
        glow.rgba
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| [p[0], p[1], p[2]].map(|v| f32::from(v) / 255.0))
            .collect()
    }

    #[test]
    fn a_sunset_glows_warm_and_stays_dark_enough_for_text() {
        let glow = project_glow(32, 18, &flat([250, 170, 80])).unwrap();
        assert_eq!((glow.width, glow.height), (16, 9));
        assert_eq!(glow.rgba.len(), 16 * 9 * 4);
        for cell in cells(&glow) {
            assert!(cell[0] > cell[1] && cell[1] > cell[2], "{cell:?}");
            assert!(luma(&cell) <= MOST_LIGHT + 0.01, "{cell:?}");
        }
    }

    #[test]
    fn one_bright_side_is_held_to_the_most_light() {
        let mut rgba = flat([10, 20, 60]);
        for pixel in rgba.as_chunks_mut::<4>().0.iter_mut().step_by(8) {
            pixel.copy_from_slice(&[255, 255, 120, 255]);
        }
        let glow = project_glow(32, 18, &rgba).unwrap();
        assert!(cells(&glow).iter().all(|c| luma(c) <= MOST_LIGHT + 0.01));
    }

    #[test]
    fn a_dark_picture_with_color_is_raised() {
        let glow = project_glow(32, 18, &flat([60, 10, 50])).unwrap();
        assert!(cells(&glow)[0][0] > 60.0 / 255.0);
    }

    #[test]
    fn a_black_or_gray_picture_gives_none() {
        assert_eq!(project_glow(32, 18, &flat([0, 0, 0])), None);
        assert_eq!(project_glow(32, 18, &flat([128, 128, 130])), None);
    }

    #[test]
    fn bytes_that_do_not_match_the_size_give_none() {
        assert_eq!(project_glow(32, 18, &[1, 2, 3]), None);
        assert_eq!(project_glow(0, 0, &[]), None);
    }

    #[test]
    fn a_picture_smaller_than_the_glow_fills_it() {
        let glow = project_glow(1, 1, &[200, 60, 40, 255]).unwrap();
        assert_eq!(glow.rgba.len(), 16 * 9 * 4);
    }

    #[test]
    fn the_label_counts_up_from_just_now() {
        const MINUTE: i64 = 60_000;
        const DAY: i64 = 1_440 * MINUTE;
        let at = |ago| edited_label(1_000 * DAY - ago, 1_000 * DAY);
        assert_eq!(at(0), "Edited just now");
        assert_eq!(at(-5 * MINUTE), "Edited just now");
        assert_eq!(at(59 * MINUTE), "Edited 59m ago");
        assert_eq!(at(120 * MINUTE), "Edited 2h ago");
        assert_eq!(at(DAY), "Edited 1d ago");
        assert_eq!(at(20 * DAY), "Edited 2w ago");
        assert_eq!(at(800 * DAY), "Edited 2y ago");
    }
}
