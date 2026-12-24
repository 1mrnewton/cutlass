//! A clip's colour work as GPU passes: the numbers each pass reads and the
//! WGSL that runs it.
//!
//! The passes come in [`Colour::apply`]'s order: the chroma key, the look's
//! grade, the clip's grade, the adjust sliders, then the LUT. Each pass
//! reads premultiplied RGBA and writes it again, rounded to bytes as the
//! CPU rounds between its steps. The arithmetic follows [`Chroma::apply`],
//! [`Grade::apply`], [`adjust_rgba`] and [`ClipLut::apply`] line for line,
//! so the two change together; `cutlass-render`'s tests hold each pass to
//! the CPU result.
//!
//! Every pass shares one uniform block, [`ColourPass::uniform`]: four whole
//! numbers the renderer fills (the target's width and height, the grain
//! seed and a blur radius), then [`COLOUR_VALUES`] vectors whose meaning
//! the stage names, the eight HSL colours, and the four curve tables.
//!
//! [`Chroma::apply`]: crate::Chroma::apply
//! [`adjust_rgba`]: crate::adjust_rgba
//! [`ClipLut::apply`]: crate::ClipLut::apply

use crate::adjust::{Adjust, AdjustKey};
use crate::chroma::Chroma;
use crate::grade::{Colour, Grade, curve_table, straight};
use crate::lut::Lut;

/// Vectors of stage values in the uniform block.
pub const COLOUR_VALUES: usize = 8;

/// Steps a curve table has.
const CURVE_STEPS: usize = 256;

/// Bytes in the uniform block: four whole numbers, the stage values, the
/// HSL colours and the curve tables, sixteen bytes a vector.
pub const COLOUR_UNIFORM_BYTES: usize = (1 + COLOUR_VALUES + 8 + CURVE_STEPS) * 16;

/// What one colour pass does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColourStage {
    Chroma,
    Grade,
    Adjust,
    Lut,
}

/// One pass of a clip's colour work.
#[derive(Clone, Debug, PartialEq)]
pub struct ColourPass<'a> {
    pub stage: ColourStage,
    /// The stage's values; see each stage's WGSL for what they hold.
    pub values: [[f32; 4]; COLOUR_VALUES],
    /// A grade's hue, saturation and lightness for each HSL colour.
    pub hsl: [[f32; 4]; 8],
    /// A grade's curves, one column a curve: all four, red, green, blue.
    pub curves: Option<Box<[[f32; 4]; CURVE_STEPS]>>,
    /// The table a LUT pass reads.
    pub lut: Option<&'a Lut>,
}

impl<'a> ColourPass<'a> {
    fn new(stage: ColourStage) -> Self {
        Self {
            stage,
            values: [[0.0; 4]; COLOUR_VALUES],
            hsl: [[0.0; 4]; 8],
            curves: None,
            lut: None,
        }
    }

    /// The uniform block as little-endian bytes, with `frame` (width,
    /// height, seed, radius) first.
    #[must_use]
    pub fn uniform(&self, frame: [u32; 4]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(COLOUR_UNIFORM_BYTES);
        for value in frame {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let curves = self.curves.as_deref();
        let vectors = self
            .values
            .iter()
            .chain(&self.hsl)
            .chain(curves.into_iter().flatten());
        for value in vectors.flatten() {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.resize(COLOUR_UNIFORM_BYTES, 0);
        bytes
    }

    /// An adjust pass whose sliders look at neighbours: clarity or
    /// sharpen. It runs in several steps on unrounded colour.
    #[must_use]
    pub fn reads_neighbours(&self) -> bool {
        self.stage == ColourStage::Adjust && (self.values[3][1] != 0.0 || self.values[3][2] != 0.0)
    }

    /// Clarity, for an adjust pass.
    #[must_use]
    pub fn clarity(&self) -> f32 {
        self.values[3][1]
    }

    /// Sharpen, for an adjust pass.
    #[must_use]
    pub fn sharpen(&self) -> f32 {
        self.values[3][2]
    }

    /// Whether the pass looks a set number of pixels around each one, so
    /// that the same picture with more pixels comes out another way:
    /// sharpen's radius is one pixel, and a grain is one pixel. Clarity's
    /// radius is a share of the picture and the vignette is too.
    #[must_use]
    pub fn works_in_pixels(&self) -> bool {
        self.stage == ColourStage::Adjust && (self.sharpen() != 0.0 || self.values[4][0] != 0.0)
    }
}

impl Colour {
    /// The passes that run this colour work, in order. Work that leaves the
    /// picture as it is has no pass.
    #[must_use]
    pub fn passes(&self) -> Vec<ColourPass<'_>> {
        let mut passes = Vec::new();
        if let Some(chroma) = self.chroma.filter(|chroma| chroma.strength > 0.0) {
            passes.push(chroma_pass(&chroma));
        }
        for grade in [&self.look, &self.grade] {
            if !grade.is_identity() {
                passes.push(grade_pass(grade));
            }
        }
        if !self.adjust.is_identity() {
            passes.push(adjust_pass(&self.adjust));
        }
        if let Some(lut) = &self.lut {
            let strength = lut.strength.clamp(0.0, 1.0);
            if strength > 0.0 {
                let mut pass = ColourPass::new(ColourStage::Lut);
                #[allow(clippy::cast_precision_loss)]
                let size = lut.lut.size() as f32;
                let protect = if lut.protect_skin { 1.0 } else { 0.0 };
                pass.values[0] = [strength, size, protect, 0.0];
                pass.lut = Some(&lut.lut);
                passes.push(pass);
            }
        }
        passes
    }
}

fn chroma_pass(chroma: &Chroma) -> ColourPass<'static> {
    let mut pass = ColourPass::new(ColourStage::Chroma);
    let [r, g, b] = chroma.color;
    pass.values[0] = [r, g, b, chroma.strength];
    let reach = 0.05 + chroma.strength.clamp(0.0, 1.0) * 0.6;
    let key_luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    pass.values[1] = [chroma.shadow, reach, chroma.soft(), key_luma];
    pass.values[2] = [chroma.choke(), 0.0, 0.0, 0.0];
    pass
}

fn grade_pass(grade: &Grade) -> ColourPass<'static> {
    let mut pass = ColourPass::new(ColourStage::Grade);
    let mut on = [0.0; 4];
    let mut curves = Box::new([[0.0; 4]; CURVE_STEPS]);
    for (column, points) in grade.curves.iter().enumerate() {
        if straight(points) {
            continue;
        }
        on[column] = 1.0;
        for (step, value) in curve_table(points).into_iter().enumerate() {
            curves[step][column] = value;
        }
    }
    pass.values[0] = on;
    for (slot, wheel) in pass.values[1..4].iter_mut().zip(grade.wheels) {
        let [r, g, b] = wheel.offset();
        *slot = [r, g, b, 0.0];
    }
    let hsl_on = grade.hsl.iter().flatten().any(|value| *value != 0.0);
    pass.values[4] = [if hsl_on { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0];
    for (slot, [h, s, l]) in pass.hsl.iter_mut().zip(grade.hsl) {
        *slot = [h, s, l, 0.0];
    }
    pass.curves = Some(curves);
    pass
}

fn adjust_pass(adjust: &Adjust) -> ColourPass<'static> {
    let mut pass = ColourPass::new(ColourStage::Adjust);
    let get = |key| adjust.get(key);
    let exposure = get(AdjustKey::Exposure);
    let gain = if exposure == 0.0 {
        1.0
    } else {
        (exposure * 2.0).exp2()
    };
    pass.values[0] = [
        gain,
        get(AdjustKey::Temperature) * 0.2,
        get(AdjustKey::Tint) * 0.2,
        get(AdjustKey::Brightness) * 0.25,
    ];
    pass.values[1] = [
        1.0 + get(AdjustKey::Contrast),
        get(AdjustKey::Highlights),
        get(AdjustKey::Shadows),
        get(AdjustKey::Whites),
    ];
    pass.values[2] = [
        get(AdjustKey::Blacks),
        get(AdjustKey::Brilliance),
        1.0 + get(AdjustKey::Saturation),
        get(AdjustKey::Hue) * std::f32::consts::PI,
    ];
    pass.values[3] = [
        get(AdjustKey::Fade),
        get(AdjustKey::Clarity),
        get(AdjustKey::Sharpen),
        get(AdjustKey::Vignette),
    ];
    pass.values[4] = [get(AdjustKey::Grain), 0.0, 0.0, 0.0];
    pass
}

/// The box blur radius clarity uses on a `width` by `height` picture.
#[must_use]
pub fn clarity_radius(width: u32, height: u32) -> u32 {
    (width.min(height) / 100).max(2)
}

/// The colour passes' shared WGSL: the uniform block as `colour_params`
/// and one function a stage. A stage function takes the premultiplied
/// pixel; `adjust_finish` also takes the pixel's position. The renderer
/// binds `colour_params` and the LUT texture and writes the entry points.
pub const COLOUR_WGSL: &str = include_str!("../shaders/colour.wgsl");

#[cfg(test)]
mod tests {
    use super::{COLOUR_UNIFORM_BYTES, ColourStage, clarity_radius};
    use crate::adjust::AdjustKey;
    use crate::chroma::Chroma;
    use crate::grade::{Colour, Grade, WheelSetting};
    use crate::lut::{ClipLut, Lut};

    #[test]
    fn colour_that_does_nothing_has_no_pass() {
        let mut colour = Colour::default();
        assert!(colour.passes().is_empty());
        colour.chroma = Some(Chroma {
            color: [0.0, 1.0, 0.0],
            strength: 0.0,
            shadow: 0.5,
            feather: 0.0,
            clean_up: 0.0,
        });
        colour.lut = Some(ClipLut {
            name: "none".into(),
            lut: Lut::identity(5),
            strength: 0.0,
            protect_skin: false,
        });
        assert!(colour.passes().is_empty());
    }

    #[test]
    fn passes_run_in_the_cpu_order() {
        let mut colour = Colour {
            chroma: Some(Chroma {
                color: [0.0, 1.0, 0.0],
                strength: 0.4,
                shadow: 0.0,
                feather: 0.0,
                clean_up: 0.0,
            }),
            lut: Some(ClipLut {
                name: "id".into(),
                lut: Lut::identity(5),
                strength: 0.5,
                protect_skin: false,
            }),
            ..Colour::default()
        };
        colour.look.hsl[2] = [0.5, 0.0, 0.0];
        colour.grade.wheels[0] = WheelSetting {
            x: 0.2,
            y: 0.0,
            luma: 0.0,
        };
        colour.adjust.set(AdjustKey::Exposure, 0.5);
        let stages: Vec<ColourStage> = colour.passes().iter().map(|pass| pass.stage).collect();
        assert_eq!(
            stages,
            [
                ColourStage::Chroma,
                ColourStage::Grade,
                ColourStage::Grade,
                ColourStage::Adjust,
                ColourStage::Lut,
            ]
        );
        let passes = colour.passes();
        assert_eq!(passes[4].values[0], [0.5, 5.0, 0.0, 0.0]);
        assert!(passes[4].lut.is_some());
        // Exposure 0.5 doubles the light.
        assert!((passes[3].values[0][0] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn a_grade_carries_only_its_bent_curves() {
        let mut grade = Grade::default();
        grade.curves[2] = vec![(0.0, 0.2), (1.0, 0.8)];
        let colour = Colour {
            grade,
            ..Colour::default()
        };
        let passes = colour.passes();
        let curves = passes[0].curves.as_ref().expect("curves");
        assert_eq!(passes[0].values[0], [0.0, 0.0, 1.0, 0.0]);
        assert!((curves[0][2] - 0.2).abs() < 1e-6);
        assert!((curves[255][2] - 0.8).abs() < 1e-6);
        assert_eq!(curves[128][0], 0.0);
    }

    #[test]
    fn the_uniform_is_one_size_for_every_pass() {
        let mut colour = Colour::default();
        colour.adjust.set(AdjustKey::Clarity, 0.3);
        colour.grade.curves[0] = vec![(0.0, 0.1), (1.0, 1.0)];
        for pass in colour.passes() {
            let bytes = pass.uniform([8, 4, 7, 2]);
            assert_eq!(bytes.len(), COLOUR_UNIFORM_BYTES);
            assert_eq!(bytes[..4], 8u32.to_le_bytes());
            assert_eq!(bytes[8..12], 7u32.to_le_bytes());
        }
        let passes = colour.passes();
        assert!(passes[1].reads_neighbours());
        assert!(!passes[0].reads_neighbours());
    }

    #[test]
    fn clarity_reaches_a_hundredth_of_the_short_side_and_at_least_two() {
        assert_eq!(clarity_radius(3840, 2160), 21);
        assert_eq!(clarity_radius(64, 4000), 2);
        assert_eq!(clarity_radius(1, 1), 2);
    }
}
