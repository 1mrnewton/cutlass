//! A title's lines bent along an arc.
//!
//! The curve is the degrees of arc the title's width takes on its middle
//! line, so the circle's radius is that width over the angle. Above zero
//! the circle's middle lies below the letters and they arch up; below
//! zero it lies above and they dip. Every line bends about the same
//! middle, so lines stay apart as they were. Each letter keeps its place
//! along its line as a length along its arc, stands on the arc at its
//! baseline, and is turned to follow it.

use crate::mesh::GlyphRecord;

/// How one letter is turned on the arc: the sine and cosine of its turn,
/// clockwise, about the point on its baseline at the middle of its quad,
/// `down` of the way down the quad.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Bend {
    pub(crate) sin: f32,
    pub(crate) cos: f32,
    pub(crate) down: f32,
}

impl Bend {
    /// The point the letter on `record` turns about.
    pub(crate) fn pivot(&self, record: &GlyphRecord) -> (f32, f32) {
        (
            record.x + record.width / 2.0,
            record.y + record.height * self.down,
        )
    }

    /// `(x, y)` turned about `pivot`.
    pub(crate) fn turn(&self, (x, y): (f32, f32), pivot: (f32, f32)) -> (f32, f32) {
        let (dx, dy) = (x - pivot.0, y - pivot.1);
        (
            pivot.0 + dx * self.cos - dy * self.sin,
            pivot.1 + dx * self.sin + dy * self.cos,
        )
    }

    /// `(x, y)` turned back about `pivot`: where on the letter's own quad
    /// a point of the picture falls.
    pub(crate) fn unturn(&self, (x, y): (f32, f32), pivot: (f32, f32)) -> (f32, f32) {
        let (dx, dy) = (x - pivot.0, y - pivot.1);
        (
            pivot.0 + dx * self.cos + dy * self.sin,
            pivot.1 - dx * self.sin + dy * self.cos,
        )
    }

    /// The box around `record`'s quad, grown by `room` each way, once
    /// turned: left, top, right, bottom.
    pub(crate) fn extent(&self, record: &GlyphRecord, room: f32) -> [f32; 4] {
        let pivot = self.pivot(record);
        let (left, top) = (record.x - room, record.y - room);
        let (right, bottom) = (
            record.x + record.width + room,
            record.y + record.height + room,
        );
        let mut extent = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        for corner in [(left, top), (right, top), (left, bottom), (right, bottom)] {
            let (x, y) = self.turn(corner, pivot);
            extent = [
                extent[0].min(x),
                extent[1].min(y),
                extent[2].max(x),
                extent[3].max(y),
            ];
        }
        extent
    }
}

/// Bend `glyphs` along an arc `degrees` wide, moving each and its
/// baseline in `baselines` onto the arc. What each glyph is turned by, in
/// their order; none when there is nothing to bend.
pub(crate) fn bend(glyphs: &mut [GlyphRecord], baselines: &mut [f32], degrees: f64) -> Vec<Bend> {
    let degrees = degrees.clamp(-cutlass_model::MAX_CURVE, cutlass_model::MAX_CURVE);
    #[allow(clippy::cast_possible_truncation)]
    let arc = degrees.to_radians() as f32;
    if !arc.is_finite() || arc.abs() < 1e-4 || glyphs.len() != baselines.len() {
        return Vec::new();
    }
    let drawn = || {
        glyphs
            .iter()
            .zip(baselines.iter())
            .filter(|(glyph, _)| glyph.width > 0.0 && glyph.height > 0.0)
    };
    let (mut left, mut right) = (f32::MAX, f32::MIN);
    let (mut high, mut low) = (f32::MAX, f32::MIN);
    for (glyph, baseline) in drawn() {
        left = left.min(glyph.x);
        right = right.max(glyph.x + glyph.width);
        high = high.min(*baseline);
        low = low.max(*baseline);
    }
    let wide = right - left;
    if !(wide.is_finite() && wide > 0.0 && high.is_finite() && low.is_finite()) {
        return Vec::new();
    }
    let radius = wide / arc;
    let middle = (left + right) / 2.0;
    let centre = (high + low) / 2.0 + radius;
    glyphs
        .iter_mut()
        .zip(baselines.iter_mut())
        .map(|(glyph, baseline)| {
            let down = if glyph.height > 0.0 {
                (*baseline - glyph.y) / glyph.height
            } else {
                1.0
            };
            // The line's own radius: a line nearer the circle's middle
            // than a pixel, or past it, stays straight.
            let own = centre - *baseline;
            if own.abs() < 1.0 || own.signum() != radius.signum() {
                return Bend {
                    sin: 0.0,
                    cos: 1.0,
                    down,
                };
            }
            let along = glyph.x + glyph.width / 2.0;
            let (sin, cos) = ((along - middle) / own).sin_cos();
            let (x, y) = (middle + own * sin, centre - own * cos);
            glyph.x += x - along;
            glyph.y += y - *baseline;
            *baseline = y;
            Bend { sin, cos, down }
        })
        .collect()
}

/// Set each line of `glyphs` round a whole circle. The letters keep the
/// spacing they had, and the room left round the circle is shared out
/// evenly between them, the seam at the bottom taking the same gap as
/// the others take on average. A line's middle stays on top. `outside`
/// stands the letters on the outside of the circle, reading clockwise;
/// else they hang inside it, reading anticlockwise. The first line's
/// baseline lies `radius` pixels from the circle's middle, or, at 0, as
/// far as keeps its letters' own spacing; the other lines keep their
/// distance from it, each round its own circle.
/// The ring's middle comes back with the turns, for the title to be
/// placed by.
pub(crate) fn ring(
    glyphs: &mut [GlyphRecord],
    baselines: &mut [f32],
    outside: bool,
    radius: f32,
) -> (Vec<Bend>, Option<(f32, f32)>) {
    if glyphs.len() != baselines.len() || !radius.is_finite() || radius < 0.0 {
        return (Vec::new(), None);
    }
    let middle_of = |glyph: &GlyphRecord| glyph.x + glyph.width / 2.0;
    // The middles of the letters each line draws, in order, by line.
    let mut lines: Vec<(u32, f32, Vec<f32>)> = Vec::new();
    for (glyph, baseline) in glyphs.iter().zip(baselines.iter()) {
        if !(glyph.width > 0.0 && glyph.height > 0.0) {
            continue;
        }
        let at = middle_of(glyph);
        match lines.iter_mut().find(|line| line.0 == glyph.line) {
            Some(line) => line.2.push(at),
            None => lines.push((glyph.line, *baseline, vec![at])),
        }
    }
    for line in &mut lines {
        line.2.sort_by(f32::total_cmp);
    }
    let Some((_, top, middles)) = lines.first() else {
        return (Vec::new(), None);
    };
    // A line round a circle of its own size: its letters' spread and one
    // more gap, as wide as the others on average.
    let spread = |middles: &[f32]| match (middles.first(), middles.last()) {
        (Some(first), Some(last)) => last - first,
        _ => 0.0,
    };
    let count = |middles: &[f32]| middles.iter().map(|_| 1.0_f32).sum::<f32>();
    let natural = if middles.len() > 1 {
        spread(middles) * count(middles) / (count(middles) - 1.0)
    } else {
        0.0
    };
    let radius = if radius > 0.0 {
        radius
    } else {
        natural / std::f32::consts::TAU
    };
    if !(radius.is_finite() && radius >= 1.0) {
        return (Vec::new(), None);
    }
    let side = if outside { 1.0 } else { -1.0 };
    let centre = top + side * radius;
    let middle = (
        spread(middles) / 2.0 + middles.first().copied().unwrap_or(0.0),
        centre,
    );
    let bends = glyphs
        .iter_mut()
        .zip(baselines.iter_mut())
        .map(|(glyph, baseline)| {
            let down = if glyph.height > 0.0 {
                (*baseline - glyph.y) / glyph.height
            } else {
                1.0
            };
            let own = side * (centre - *baseline);
            let middles = lines
                .iter()
                .find(|line| line.0 == glyph.line)
                .map(|line| line.2.as_slice())
                .filter(|_| own >= 1.0);
            let (Some(middles), Some(first)) = (middles, middles.and_then(|m| m.first())) else {
                return Bend {
                    sin: 0.0,
                    cos: 1.0,
                    down,
                };
            };
            // The room each gap takes beyond the letters' own.
            let round = std::f32::consts::TAU * own;
            let letters = count(middles);
            let extra = if letters > 1.0 {
                round / letters - spread(middles) / (letters - 1.0)
            } else {
                0.0
            };
            let along = middle_of(glyph);
            let rank = middles.partition_point(|middle| *middle < along);
            let before = middles.get(..rank).map_or(0.0, count);
            let place = along - first + before * extra;
            let last = spread(middles) + (letters - 1.0) * extra;
            let angle = side * std::f32::consts::TAU * (place - last / 2.0) / round;
            let (sin, cos) = angle.sin_cos();
            let reach = side * own;
            let (x, y) = (
                first + spread(middles) / 2.0 + reach * sin,
                centre - reach * cos,
            );
            glyph.x += x - along;
            glyph.y += y - *baseline;
            *baseline = y;
            Bend { sin, cos, down }
        })
        .collect();
    (bends, Some(middle))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn glyph(x: f32) -> GlyphRecord {
        GlyphRecord {
            glyph_id: 1,
            missing: false,
            source: 0,
            line: 0,
            face: 0,
            x,
            y: 0.0,
            width: 10.0,
            height: 20.0,
        }
    }

    #[test]
    fn an_arch_lifts_the_middle_and_turns_the_ends_out() {
        let mut glyphs: Vec<GlyphRecord> = (0..5).map(|at| glyph(at as f32 * 10.0)).collect();
        let mut baselines = vec![15.0; 5];
        let bends = bend(&mut glyphs, &mut baselines, 90.0);
        assert_eq!(bends.len(), 5);
        // The middle letter stays; the ends drop and turn away from it.
        assert!((baselines[2] - 15.0).abs() < 1e-3);
        assert!(baselines[0] > 16.0 && (baselines[0] - baselines[4]).abs() < 1e-3);
        assert!(bends[0].sin < 0.0 && bends[4].sin > 0.0);
        assert!((bends[2].sin).abs() < 1e-6);
        // The last letter's middle is 20 of the line's 50 from its middle,
        // so it turns two fifths of the way to the arc's end: 36 degrees.
        let turned = 36.0_f32.to_radians().sin();
        assert!((bends[4].sin - turned).abs() < 1e-4, "{}", bends[4].sin);
        // A point turned and back is where it was.
        let pivot = bends[4].pivot(&glyphs[4]);
        let back = bends[4].unturn(bends[4].turn((3.0, 4.0), pivot), pivot);
        assert!((back.0 - 3.0).abs() < 1e-4 && (back.1 - 4.0).abs() < 1e-4);
    }

    #[test]
    fn a_dip_raises_the_ends_and_none_leaves_the_letters() {
        let mut glyphs: Vec<GlyphRecord> = (0..5).map(|at| glyph(at as f32 * 10.0)).collect();
        let mut baselines = vec![15.0; 5];
        let bends = bend(&mut glyphs, &mut baselines, -90.0);
        assert!(baselines[0] < 14.0);
        assert!(bends[0].sin > 0.0 && bends[4].sin < 0.0);

        let mut straight: Vec<GlyphRecord> = (0..5).map(|at| glyph(at as f32 * 10.0)).collect();
        let before = straight.clone();
        assert!(bend(&mut straight, &mut [15.0; 5], 0.0).is_empty());
        assert_eq!(straight, before);
    }

    /// The angle of the point each letter stands on from the circle's
    /// middle, clockwise from the top, in degrees from 0 to 360.
    fn angles(glyphs: &[GlyphRecord], baselines: &[f32], centre: (f32, f32)) -> Vec<f32> {
        glyphs
            .iter()
            .zip(baselines)
            .map(|(glyph, baseline)| {
                let (x, y) = (glyph.x + glyph.width / 2.0, *baseline);
                (x - centre.0)
                    .atan2(centre.1 - y)
                    .to_degrees()
                    .rem_euclid(360.0)
            })
            .collect()
    }

    #[test]
    fn a_ring_shares_the_room_left_evenly_between_the_letters() {
        // Eight letters of uneven spacing round a circle of radius 100.
        let xs = [0.0, 12.0, 22.0, 35.0, 50.0, 61.0, 70.0, 84.0];
        let mut glyphs: Vec<GlyphRecord> = xs.iter().map(|x| glyph(*x)).collect();
        let mut baselines = vec![15.0; 8];
        let (bends, middle) = ring(&mut glyphs, &mut baselines, true, 100.0);
        assert_eq!(middle, Some((47.0, 115.0)));
        assert_eq!(bends.len(), 8);
        // Every baseline is 100 from the middle, which lies 100 below the
        // line's middle.
        let centre = (47.0, 115.0);
        for (glyph, baseline) in glyphs.iter().zip(&baselines) {
            let pivot = (glyph.x + glyph.width / 2.0, *baseline);
            let reach = ((pivot.0 - centre.0).powi(2) + (pivot.1 - centre.1).powi(2)).sqrt();
            assert!((reach - 100.0).abs() < 1e-2, "{reach}");
        }
        // Each gap is the letters' own and an even share of the rest, and
        // the seam takes the mean gap: 45 degrees.
        let round = std::f32::consts::TAU * 100.0;
        let extra = round / 8.0 - 84.0 / 7.0;
        let seen = angles(&glyphs, &baselines, centre);
        for at in 1..8 {
            let gap = (seen[at] - seen[at - 1]).rem_euclid(360.0);
            let wanted = (xs[at] - xs[at - 1] + extra) / round * 360.0;
            assert!((gap - wanted).abs() < 0.2, "{at}: {seen:?}");
        }
        let seam = (seen[0] - seen[7]).rem_euclid(360.0);
        assert!((seam - 45.0).abs() < 0.2, "{seen:?}");
        // The line's middle is on top, each letter turned to its angle.
        let mean = (seen[3] + seen[4] - 360.0) / 2.0;
        assert!(mean.abs() < 5.0, "{seen:?}");
        assert!(bends[0].sin < 0.0 && bends[7].sin > 0.0);
        let turned = seen[7].to_radians().sin();
        assert!((bends[7].sin - turned).abs() < 1e-3);
    }

    #[test]
    fn a_ring_of_its_own_size_keeps_the_spacing_and_inside_hangs_the_letters() {
        let mut glyphs: Vec<GlyphRecord> = (0..6).map(|at| glyph(at as f32 * 20.0)).collect();
        let mut baselines = vec![15.0; 6];
        let (bends, _) = ring(&mut glyphs, &mut baselines, true, 0.0);
        assert_eq!(bends.len(), 6);
        // Six letters 20 apart make a ring 120 round.
        let radius = 120.0 / std::f32::consts::TAU;
        let centre = (55.0, 15.0 + radius);
        let seen = angles(&glyphs, &baselines, centre);
        assert!((seen[3] - 30.0).abs() < 0.5, "{seen:?}");
        // Inside: the circle's middle is above, the line hangs at the
        // bottom, and the right-hand letters climb.
        let mut inside: Vec<GlyphRecord> = (0..6).map(|at| glyph(at as f32 * 20.0)).collect();
        let mut low = vec![15.0; 6];
        let (bends, middle) = ring(&mut inside, &mut low, false, 50.0);
        assert_eq!(middle, Some((55.0, -35.0)));
        assert!(low[0] < 15.0 && low[5] < 15.0);
        assert!(bends[5].sin < 0.0 && bends[0].sin > 0.0);
        // Nothing drawn, or a radius that does not read, leaves them.
        let mut blank = vec![GlyphRecord {
            width: 0.0,
            ..glyph(0.0)
        }];
        assert!(ring(&mut blank, &mut [15.0], true, 10.0).0.is_empty());
        let mut one = vec![glyph(0.0)];
        assert!(ring(&mut one, &mut [15.0], true, f32::NAN).0.is_empty());
    }
}
