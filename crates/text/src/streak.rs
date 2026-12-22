//! A title that flies in on a streak: its picture drawn off to one side,
//! leaning, with the letters nearest its place smeared into a trail toward
//! it. All three shrink together, so at rest the picture is untouched.

use cutlass_picture::{CpuBytes, rgba_len};

/// How far a streaking title leans, as pixels sideways for each pixel up.
const LEAN: f64 = 0.55;
/// The share of the letters the trail swallows when the title is farthest.
const SWALLOWED: f64 = 0.55;
/// How strong the trail is beside solid letters.
const TRAIL: f64 = 0.8;
/// How far past the swallowed letters the trail still shows between the
/// ones left, as a share of the letters' width.
const FADE: f64 = 0.18;
/// How far along the title is when its trail is at full strength.
const SOON: f64 = 0.05;
/// A pixel fainter than this is not one of the letters' own.
const INKED: u8 = 32;

/// How a title streaks at a moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Streak {
    /// How far it still is from rest, from 1 all the way to 0 at rest.
    pub away: f64,
    /// It stands to the left of its place rather than to the right.
    pub from_left: bool,
}

/// `picture`, premultiplied, as it looks on `streak`, `reach` pixels to the
/// side when it is all the way away. The picture grows evenly about its
/// middle to hold the title and its trail, and is given back as it is at
/// rest or when it would grow too large to be one.
#[must_use]
pub fn streaked(picture: CpuBytes, streak: Streak, reach: f64) -> CpuBytes {
    drawn(&picture, streak, reach).unwrap_or(picture)
}

fn drawn(picture: &CpuBytes, streak: Streak, reach: f64) -> Option<CpuBytes> {
    let away = streak.away.clamp(0.0, 1.0);
    if !(away > 0.0 && reach.is_finite() && reach > 0.0) {
        return None;
    }
    let (width, height) = (picture.width(), picture.height());
    let side = |x: usize, width: usize| if streak.from_left { width - 1 - x } else { x };
    let (columns, rows) = (usize::try_from(width).ok()?, usize::try_from(height).ok()?);
    let from = picture.rgba();
    let (ink_left, ink_right) = ink(from, columns, |x| side(x, columns))?;

    let lean = LEAN * away;
    let shift = reach * away;
    let more = (shift + lean * f64::from(height) / 2.0 + 2.0).ceil();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let more = (more <= 16_384.0).then_some(more as u32)?;
    let wide = width.checked_add(more.checked_mul(2)?)?;
    let mut rgba = vec![0_u8; rgba_len(wide, height)?];
    let (across, more) = (usize::try_from(wide).ok()?, usize::try_from(more).ok()?);

    let span = ink_right - ink_left;
    let cut = ink_left + span * SWALLOWED * away;
    let soft = span * 0.15 * away + 1.0;
    let strength = TRAIL * smooth(away / SOON);
    let mut row = vec![[0.0_f64; 4]; across];
    let mut trail = Trail::new(across, shift);
    for y in 0..rows {
        // The row where the leaning title has it, before it is smeared;
        // the letters are always to the right of their place here.
        #[allow(clippy::cast_precision_loss)]
        let moved = shift + lean * (f64::from(height) / 2.0 - (y as f64 + 0.5));
        let line = from.get(y * columns * 4..(y + 1) * columns * 4)?;
        let pixel = |x: i64| -> [f64; 4] {
            let Some(x) = usize::try_from(x).ok().filter(|x| *x < columns) else {
                return [0.0; 4];
            };
            let at = side(x, columns) * 4;
            std::array::from_fn(|channel| f64::from(line[at + channel]))
        };
        let whole = moved.floor();
        let part = moved - whole;
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let offset = whole as i64 + more as i64;
        for (x, out) in row.iter_mut().enumerate() {
            #[allow(clippy::cast_possible_wrap)]
            let x = x as i64 - offset;
            let (here, before) = (pixel(x), pixel(x - 1));
            for channel in 0..4 {
                out[channel] = here[channel] * (1.0 - part) + before[channel] * part;
            }
        }
        trail.take(&row);
        let into = rgba.get_mut(y * across * 4..(y + 1) * across * 4)?;
        for (x, letter) in row.iter().enumerate() {
            // Where this is on the title at rest.
            #[allow(clippy::cast_precision_loss)]
            let at = x as f64 + 0.5 - more as f64 - moved;
            let shown = smooth((at - cut + soft) / soft);
            let smeared = strength * (1.0 - smooth((at - cut) / (span * FADE).max(1.0)));
            let smear = trail.at(x);
            let covered = 1.0 - letter[3] * shown / 255.0;
            let out = side(x, across) * 4;
            for channel in 0..4 {
                let value = letter[channel] * shown + smear[channel] * smeared * covered;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let value = value.round().clamp(0.0, 255.0) as u8;
                into[out + channel] = value;
            }
        }
    }
    CpuBytes::new(wide, height, rgba).ok()
}

/// The first column with a letter in it and the one after the last,
/// counted by `side`; `None` for a clear picture.
fn ink(rgba: &[u8], columns: usize, side: impl Fn(usize) -> usize) -> Option<(f64, f64)> {
    let mut reach: Option<(usize, usize)> = None;
    for line in rgba.chunks_exact(columns.checked_mul(4)?) {
        for (x, pixel) in line.as_chunks::<4>().0.iter().enumerate() {
            if pixel[3] >= INKED {
                let x = side(x);
                reach = Some(reach.map_or((x, x), |(low, high)| (low.min(x), high.max(x))));
            }
        }
    }
    #[allow(clippy::cast_precision_loss)]
    reach.map(|(low, high)| (low as f64, high as f64 + 1.0))
}

fn smooth(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// One row's smear: at each pixel, the pixels up to `length` to its right,
/// each counting for the square of how near it is. Running sums give it
/// for the same work whatever the length.
struct Trail {
    length: usize,
    /// For each channel and pixel, the sums before it of the values, of the
    /// values times their place, and of those times it again.
    sums: Vec<[[f64; 3]; 4]>,
}

impl Trail {
    fn new(across: usize, length: f64) -> Self {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let length = (length.round().max(1.0) as usize).min(across);
        Self {
            length,
            sums: vec![[[0.0; 3]; 4]; across + 1],
        }
    }

    fn take(&mut self, row: &[[f64; 4]]) {
        let mut sum = [[0.0_f64; 3]; 4];
        for (x, pixel) in row.iter().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let place = x as f64;
            for (sum, value) in sum.iter_mut().zip(pixel) {
                sum[0] += value;
                sum[1] += value * place;
                sum[2] += value * place * place;
            }
            if let Some(slot) = self.sums.get_mut(x + 1) {
                *slot = sum;
            }
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn at(&self, x: usize) -> [f64; 4] {
        let last = self.sums.len() - 1;
        let (Some(from), Some(to)) = (
            self.sums.get(x.min(last)),
            self.sums.get((x + self.length).min(last)),
        ) else {
            return [0.0; 4];
        };
        // The weights ((end - place) / length)^2 add up to about a third
        // of the length.
        let length = self.length as f64;
        let end = x as f64 + length;
        let whole = (length + 1.0) * (2.0 * length + 1.0) / (6.0 * length);
        std::array::from_fn(|channel| {
            let (from, to) = (from[channel], to[channel]);
            let sum =
                end * end * (to[0] - from[0]) - 2.0 * end * (to[1] - from[1]) + (to[2] - from[2]);
            (sum / (length * length) / whole).max(0.0)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Streak, Trail, streaked};
    use cutlass_picture::CpuBytes;

    /// Two solid red letters with a gap, in a clear picture 60 by 20.
    fn word() -> CpuBytes {
        let mut rgba = vec![0_u8; 60 * 20 * 4];
        for y in 4..16 {
            for x in (10..28).chain(32..50) {
                let at = (y * 60 + x) * 4;
                rgba[at..at + 4].copy_from_slice(&[255, 0, 0, 255]);
            }
        }
        CpuBytes::new(60, 20, rgba).unwrap()
    }

    fn alpha(picture: &CpuBytes, x: u32, y: u32) -> u8 {
        picture.rgba()[((y * picture.width() + x) * 4 + 3) as usize]
    }

    const RIGHT: Streak = Streak {
        away: 1.0,
        from_left: false,
    };

    #[test]
    fn a_title_at_rest_is_untouched() {
        for streak in [
            Streak { away: 0.0, ..RIGHT },
            Streak {
                away: f64::NAN,
                ..RIGHT
            },
        ] {
            assert_eq!(streaked(word(), streak, 40.0), word());
        }
        assert_eq!(streaked(word(), RIGHT, 0.0), word());
        assert_eq!(streaked(word(), RIGHT, f64::INFINITY), word());
        let clear = CpuBytes::new(8, 8, vec![0; 8 * 8 * 4]).unwrap();
        assert_eq!(streaked(clear.clone(), RIGHT, 40.0), clear);
        // So nearly at rest that nothing should jump.
        let near = streaked(
            word(),
            Streak {
                away: 1e-6,
                ..RIGHT
            },
            40.0,
        );
        let more = (near.width() - 60) / 2;
        for (x, y) in [(20, 10), (40, 10), (30, 10), (5, 10), (55, 5)] {
            let (now, then) = (alpha(&near, x + more, y), alpha(&word(), x, y));
            assert!(now.abs_diff(then) <= 1, "{x} {y}: {now} {then}");
        }
    }

    #[test]
    fn the_trail_reaches_back_to_the_place_and_swallows_the_near_letter() {
        let far = streaked(word(), RIGHT, 40.0);
        assert_eq!((far.width() - 60) % 2, 0);
        let more = (far.width() - 60) / 2;
        // The far letter is solid, 40 pixels from its place.
        assert_eq!(alpha(&far, more + 40 + 44, 10), 255);
        // The near one is a smear, fainter the nearer the title's place.
        let smear: Vec<u8> = [20, 30, 40, 52]
            .iter()
            .map(|x| alpha(&far, more + x, 10))
            .collect();
        assert!(smear.is_sorted() && smear[0] < smear[3], "{smear:?}");
        assert!(smear[3] > 60 && smear[3] < 220, "{smear:?}");
        // Its top leans away: the last solid column is farther right there.
        let last = |y: u32| (0..far.width()).rev().find(|x| alpha(&far, *x, y) > 128);
        assert!(last(5) > last(14));
        // The color is the letters' own, premultiplied.
        assert!(
            far.rgba()
                .as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| pixel[1] == 0 && pixel[2] == 0 && pixel[0] <= pixel[3])
        );
    }

    #[test]
    fn from_the_left_is_the_mirror_of_from_the_right() {
        let left = streaked(
            word(),
            Streak {
                away: 0.4,
                from_left: true,
            },
            40.0,
        );
        let right = streaked(word(), Streak { away: 0.4, ..RIGHT }, 40.0);
        assert_eq!(left.width(), right.width());
        for y in 0..20 {
            for x in 0..left.width() {
                // The word is symmetric about its picture's middle.
                assert_eq!(alpha(&left, x, y), alpha(&right, left.width() - 1 - x, y));
            }
        }
    }

    #[test]
    fn a_smear_is_the_weighted_mean_of_what_lies_to_its_right() {
        let row: Vec<[f64; 4]> = (0..40).map(|x| [f64::from(x * 7 % 13); 4]).collect();
        let mut trail = Trail::new(row.len(), 9.0);
        trail.take(&row);
        for x in 0..30 {
            let weight = |step: usize| ((9.0 - step as f64) / 9.0).powi(2);
            let sum: f64 = (0..9).map(|step| row[x + step][0] * weight(step)).sum();
            let whole: f64 = (0..9).map(weight).sum();
            assert!((trail.at(x)[0] - sum / whole).abs() < 1e-6, "{x}");
        }
        // Even ink smears to itself.
        trail.take(&[[200.0; 4]; 40]);
        assert!((trail.at(5)[3] - 200.0).abs() < 1e-6);
    }
}
