//! A text's style settings that key on their own: its size, spacing, wrap
//! width, outline, background, shadow and curve, the shadow's opacity among them. Each is one number on the text
//! material, keyed on the segment under a Cutlass name.

use crate::keyframe::{KeyframeGraph, sample};
use crate::materials::MAX_GLOW_RANGE;
use crate::materials::{
    BloomParams, MAX_CURVE, MAX_SLANT, MaterialEffect, MaterialText, Materials, segment_bloom,
};
use crate::segment::Segment;
use crate::time::Micros;

/// The largest text size, in canvas pixels: a word that fills a large
/// canvas. A line is drawn into one picture at most 8,192 pixels across,
/// so a long line this size is not drawn.
pub const MAX_TEXT_SIZE: f64 = 2_048.0;

/// The key names, in [`TextStyleKey::ALL`] order.
pub static TEXT_STYLE_KEYS: [&str; 17] = [
    "KFTypeTextSize",
    "KFTypeTextLetterSpacing",
    "KFTypeTextLineSpacing",
    "KFTypeTextLineWidth",
    "KFTypeTextStrokeWidth",
    "KFTypeTextBackgroundAlpha",
    "KFTypeTextBackgroundRound",
    "KFTypeTextShadowDistance",
    "KFTypeTextShadowAngle",
    "KFTypeTextShadowBlur",
    "KFTypeTextShadowAlpha",
    "KFTypeTextBackgroundWidth",
    "KFTypeTextBackgroundHeight",
    "KFTypeTextBackgroundOffsetX",
    "KFTypeTextBackgroundOffsetY",
    "KFTypeTextCurve",
    "KFTypeTextSlant",
];

/// A title's glow strength, from 0 to 1. A Cutlass name.
pub static GLOW_STRENGTH_KEYS: [&str; 1] = ["KFTypeTextGlowStrength"];
/// How far a title's glow reaches, from 0 to 1. A Cutlass name.
pub static GLOW_RANGE_KEYS: [&str; 1] = ["KFTypeTextGlowRange"];

/// The glow `segment` points at, with its strength and range as keyed at
/// timeline `time`, each held to what it takes; `None` with no glow.
#[must_use]
pub fn glow_at(
    materials: &Materials,
    segment: &Segment,
    graphs: &[KeyframeGraph],
    time: Micros,
) -> Option<BloomParams> {
    let mut glow = segment_bloom(materials, segment).and_then(MaterialEffect::bloom)?;
    let offset = time.0.saturating_sub(segment.target.start.0);
    let keyed = |names: &[&str], most: f64| match sample(
        &segment.common_keyframes,
        graphs,
        names,
        offset,
    ) {
        Some(Some(value)) if value.is_finite() => Some(value.clamp(0.0, most)),
        _ => None,
    };
    if let Some(strength) = keyed(&GLOW_STRENGTH_KEYS, 1.0) {
        glow.strength = strength;
    }
    if let Some(range) = keyed(&GLOW_RANGE_KEYS, MAX_GLOW_RANGE) {
        glow.range = range;
    }
    Some(glow)
}

/// Whether `segment` keys its glow.
#[must_use]
pub fn glow_keyed(segment: &Segment) -> bool {
    crate::keyframe::has_keys(segment, &GLOW_STRENGTH_KEYS)
        || crate::keyframe::has_keys(segment, &GLOW_RANGE_KEYS)
}

/// One keyed text style setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextStyleKey {
    /// The size in pixels.
    Size,
    /// Extra space between letters, as a share of the size.
    LetterSpacing,
    /// Extra space between lines, as a share of the size.
    LineSpacing,
    /// The wrap width in pixels.
    LineWidth,
    /// The outline's width in ems.
    StrokeWidth,
    /// The background box's opacity.
    BackgroundAlpha,
    /// How round the background box's corners are.
    BackgroundRound,
    /// The shadow's distance in hundredths of an em.
    ShadowDistance,
    /// The shadow's angle in degrees.
    ShadowAngle,
    /// The shadow's blur.
    ShadowBlur,
    /// The shadow's opacity.
    ShadowAlpha,
    /// The room the background leaves each side of the letters, in ems.
    BackgroundWidth,
    /// The room the background leaves above and below the letters, in ems.
    BackgroundHeight,
    /// How far right the background sits from the letters, in ems.
    BackgroundOffsetX,
    /// How far up the background sits from the letters, in ems.
    BackgroundOffsetY,
    /// How far the lines bend, in degrees of arc.
    Curve,
    /// How far the letters lean, in degrees right of upright.
    Slant,
}

impl TextStyleKey {
    /// Every setting.
    pub const ALL: [Self; 17] = [
        Self::Size,
        Self::LetterSpacing,
        Self::LineSpacing,
        Self::LineWidth,
        Self::StrokeWidth,
        Self::BackgroundAlpha,
        Self::BackgroundRound,
        Self::ShadowDistance,
        Self::ShadowAngle,
        Self::ShadowBlur,
        Self::ShadowAlpha,
        Self::BackgroundWidth,
        Self::BackgroundHeight,
        Self::BackgroundOffsetX,
        Self::BackgroundOffsetY,
        Self::Curve,
        Self::Slant,
    ];

    fn index(self) -> usize {
        Self::ALL
            .iter()
            .position(|key| *key == self)
            .unwrap_or_default()
    }

    /// The one key name the setting is stored under.
    #[must_use]
    pub fn names(self) -> &'static [&'static str] {
        std::slice::from_ref(&TEXT_STYLE_KEYS[self.index()])
    }

    /// The setting a key name stores, when it is one.
    #[must_use]
    pub fn of(property: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|key| key.names()[0] == property)
    }

    /// Whether `value` is one the setting's edit takes.
    #[must_use]
    pub fn takes(self, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        match self {
            Self::Size => value > 0.0 && value <= MAX_TEXT_SIZE,
            Self::LetterSpacing => (-1.0..=4.0).contains(&value),
            Self::LineSpacing => value > -1.0 && value <= 4.0,
            Self::LineWidth => (0.0..=8_192.0).contains(&value),
            Self::StrokeWidth => (0.0..=0.25).contains(&value),
            Self::BackgroundAlpha
            | Self::BackgroundRound
            | Self::ShadowBlur
            | Self::ShadowAlpha
            | Self::BackgroundWidth
            | Self::BackgroundHeight => (0.0..=1.0).contains(&value),
            Self::BackgroundOffsetX | Self::BackgroundOffsetY => (-1.0..=1.0).contains(&value),
            Self::Curve => (-MAX_CURVE..=MAX_CURVE).contains(&value),
            Self::Slant => (-MAX_SLANT..=MAX_SLANT).contains(&value),
            Self::ShadowDistance => (0.0..=100.0).contains(&value),
            Self::ShadowAngle => true,
        }
    }

    /// What [`Self::takes`] takes, in words, with the unit.
    #[must_use]
    pub fn range(self) -> &'static str {
        match self {
            Self::Size => "above 0, up to 2048 (pixels)",
            Self::LetterSpacing => {
                "-1 to 4 (a share of the text size added before each letter but a line's first: 0.1 is a tenth of the size)"
            }
            Self::LineSpacing => "above -1, up to 4 (a share of the text size)",
            Self::LineWidth => "0 to 8192 (pixels)",
            Self::StrokeWidth => "0 to 0.25 (ems)",
            Self::BackgroundAlpha
            | Self::BackgroundRound
            | Self::ShadowBlur
            | Self::ShadowAlpha
            | Self::BackgroundWidth
            | Self::BackgroundHeight => "0 to 1",
            Self::BackgroundOffsetX | Self::BackgroundOffsetY => "-1 to 1 (ems)",
            Self::Curve => "-360 to 360 (degrees of arc)",
            Self::Slant => "-45 to 45 (degrees right of upright)",
            Self::ShadowDistance => "0 to 100",
            Self::ShadowAngle => "any finite number (degrees)",
        }
    }

    /// The setting's value on `text`.
    #[must_use]
    pub fn get(self, text: &MaterialText) -> f64 {
        match self {
            Self::Size => text.font_size,
            Self::LetterSpacing => text.letter_spacing,
            Self::LineSpacing => text.line_spacing,
            Self::LineWidth => text.line_max_width,
            Self::StrokeWidth => text.border_width,
            Self::BackgroundAlpha => text.background_alpha,
            Self::BackgroundRound => text.background_round_radius,
            Self::ShadowDistance => text.shadow_distance,
            Self::ShadowAngle => text.shadow_angle,
            Self::ShadowBlur => text.shadow_smoothing,
            Self::ShadowAlpha => text.shadow_alpha,
            Self::BackgroundWidth => text.background_width,
            Self::BackgroundHeight => text.background_height,
            Self::BackgroundOffsetX => text.background_offset_x,
            Self::BackgroundOffsetY => text.background_offset_y,
            Self::Curve => text.curve,
            Self::Slant => text.slant,
        }
    }

    /// Set the setting on `text` to `value`. A value the edit would refuse
    /// is held to the nearest one it takes.
    pub fn set(self, text: &mut MaterialText, value: f64) {
        let value = match self {
            Self::Size => value.clamp(1.0, MAX_TEXT_SIZE),
            Self::LetterSpacing => value.clamp(-1.0, 4.0),
            Self::LineSpacing => value.clamp(-0.99, 4.0),
            Self::LineWidth => value.clamp(0.0, 8_192.0),
            Self::StrokeWidth => value.clamp(0.0, 0.25),
            Self::BackgroundAlpha
            | Self::BackgroundRound
            | Self::ShadowBlur
            | Self::ShadowAlpha
            | Self::BackgroundWidth
            | Self::BackgroundHeight => value.clamp(0.0, 1.0),
            Self::BackgroundOffsetX | Self::BackgroundOffsetY => value.clamp(-1.0, 1.0),
            Self::Curve => value.clamp(-MAX_CURVE, MAX_CURVE),
            Self::Slant => value.clamp(-MAX_SLANT, MAX_SLANT),
            Self::ShadowDistance => value.clamp(0.0, 100.0),
            Self::ShadowAngle => value,
        };
        let field = match self {
            Self::Size => &mut text.font_size,
            Self::LetterSpacing => &mut text.letter_spacing,
            Self::LineSpacing => &mut text.line_spacing,
            Self::LineWidth => &mut text.line_max_width,
            Self::StrokeWidth => &mut text.border_width,
            Self::BackgroundAlpha => &mut text.background_alpha,
            Self::BackgroundRound => &mut text.background_round_radius,
            Self::ShadowDistance => &mut text.shadow_distance,
            Self::ShadowAngle => &mut text.shadow_angle,
            Self::ShadowBlur => &mut text.shadow_smoothing,
            Self::ShadowAlpha => &mut text.shadow_alpha,
            Self::BackgroundWidth => &mut text.background_width,
            Self::BackgroundHeight => &mut text.background_height,
            Self::BackgroundOffsetX => &mut text.background_offset_x,
            Self::BackgroundOffsetY => &mut text.background_offset_y,
            Self::Curve => &mut text.curve,
            Self::Slant => &mut text.slant,
        };
        *field = value;
    }
}

/// `text` with each style setting `segment` keys set as keyed at timeline
/// `time`; `None` when it keys none, so the stored text can be drawn and
/// kept as it is.
#[must_use]
pub fn text_style_at(
    text: &MaterialText,
    segment: &Segment,
    graphs: &[KeyframeGraph],
    time: Micros,
) -> Option<MaterialText> {
    if !segment
        .common_keyframes
        .iter()
        .any(|group| TEXT_STYLE_KEYS.contains(&group.property_type.as_str()))
    {
        return None;
    }
    let offset = time.0.saturating_sub(segment.target.start.0);
    let mut keyed = text.clone();
    for key in TextStyleKey::ALL {
        if let Some(Some(value)) = sample(&segment.common_keyframes, graphs, key.names(), offset) {
            key.set(&mut keyed, value);
        }
    }
    Some(keyed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keyframe::{is_keyable, put_key};
    use crate::time::TimeRange;

    /// `range` as [`TextStyleKey::range`] or [`crate::ShapeStyleKey::range`]
    /// words it, checked against `takes`: "lo to hi" takes both ends and
    /// nothing past them, "above lo, up to hi" takes hi but not lo, and
    /// "any finite number" takes large values either way.
    fn says_what_it_takes(range: &str, takes: impl Fn(f64) -> bool) {
        let number =
            |text: &str| -> f64 { text.trim().parse().unwrap_or_else(|_| panic!("{range}")) };
        let past = |value: f64| value.abs().max(1.0) * 1e-6;
        let words = range.split(" (").next().unwrap();
        if words.starts_with("any finite number") {
            assert!(takes(-1e6) && takes(1e6) && !takes(f64::NAN), "{range}");
        } else if let Some(rest) = words.strip_prefix("above ") {
            let (low, high) = rest.split_once(", up to ").unwrap();
            let (low, high) = (number(low), number(high));
            assert!(!takes(low) && takes(low + past(low)), "{range}");
            assert!(takes(high) && !takes(high + past(high)), "{range}");
        } else {
            let (low, high) = words.split_once(" to ").unwrap();
            let (low, high) = (number(low), number(high));
            assert!(takes(low) && !takes(low - past(low)), "{range}");
            assert!(takes(high) && !takes(high + past(high)), "{range}");
        }
    }

    #[test]
    fn each_setting_says_the_range_it_takes() {
        for key in TextStyleKey::ALL {
            says_what_it_takes(key.range(), |value| key.takes(value));
        }
        // Letter spacing is a share of the size: 40 would be forty sizes.
        assert!(!TextStyleKey::LetterSpacing.takes(40.0));
        assert!(TextStyleKey::LetterSpacing.range().starts_with("-1 to 4 "));
    }

    #[test]
    fn a_keyed_style_moves_along_the_clip_and_leaves_the_rest() {
        let text = MaterialText {
            font_size: 40.0,
            shadow_angle: -45.0,
            ..MaterialText::default()
        };
        let mut segment = Segment::new("s", "t", TimeRange::new(1_000, 2_000));
        assert_eq!(text_style_at(&text, &segment, &[], Micros(1_000)), None);
        let size = TextStyleKey::Size.names()[0];
        put_key(&mut segment, size, Micros(0), 20.0);
        put_key(&mut segment, size, Micros(2_000), 60.0);
        let keyed = text_style_at(&text, &segment, &[], Micros(2_000)).unwrap();
        assert_eq!(keyed.font_size, 40.0);
        assert_eq!(keyed.shadow_angle, -45.0);
        let start = text_style_at(&text, &segment, &[], Micros(1_000)).unwrap();
        assert_eq!(start.font_size, 20.0);
        // A key the edit would refuse is held to its range.
        put_key(
            &mut segment,
            TextStyleKey::ShadowBlur.names()[0],
            Micros(0),
            3.0,
        );
        let held = text_style_at(&text, &segment, &[], Micros(1_000)).unwrap();
        assert_eq!(held.shadow_smoothing, 1.0);
    }

    #[test]
    fn a_keyed_glow_moves_its_strength_and_leaves_its_range() {
        let mut materials = Materials::default();
        let bloom = BloomParams {
            color: "#ffffff".to_owned(),
            strength: 0.5,
            range: 0.3,
            ..BloomParams::default()
        };
        materials.effects.push(MaterialEffect::glow("g", &bloom));
        let mut segment = Segment::new("s", "t", TimeRange::new(1_000, 2_000));
        assert_eq!(glow_at(&materials, &segment, &[], Micros(1_000)), None);
        segment.extra_material_refs.push("g".into());
        assert_eq!(
            glow_at(&materials, &segment, &[], Micros(1_000)),
            Some(bloom.clone())
        );
        assert!(!glow_keyed(&segment));
        put_key(&mut segment, GLOW_STRENGTH_KEYS[0], Micros(0), 0.0);
        put_key(&mut segment, GLOW_STRENGTH_KEYS[0], Micros(2_000), 2.0);
        assert!(glow_keyed(&segment));
        let keyed = glow_at(&materials, &segment, &[], Micros(1_500)).unwrap();
        assert!((keyed.strength - 0.5).abs() < 1e-9);
        assert_eq!(keyed.range, 0.3);
        let end = glow_at(&materials, &segment, &[], Micros(3_000)).unwrap();
        assert_eq!(end.strength, 1.0);
        assert!(is_keyable(GLOW_STRENGTH_KEYS[0]) && is_keyable(GLOW_RANGE_KEYS[0]));
    }

    #[test]
    fn every_setting_has_its_own_name_range_and_field() {
        for key in TextStyleKey::ALL {
            let name = key.names()[0];
            assert_eq!(TextStyleKey::of(name), Some(key));
            assert!(is_keyable(name), "{name}");
            assert!(!key.takes(f64::NAN), "{name}");
            let mut text = MaterialText::default();
            let value = if key == TextStyleKey::Size {
                30.0
            } else {
                0.125
            };
            assert!(key.takes(value), "{name}");
            key.set(&mut text, value);
            assert_eq!(key.get(&text), value, "{name}");
            for other in TextStyleKey::ALL.into_iter().filter(|other| *other != key) {
                assert_eq!(
                    other.get(&text),
                    other.get(&MaterialText::default()),
                    "{name}"
                );
            }
        }
        assert!(!TextStyleKey::Size.takes(0.0));
        assert!(TextStyleKey::Size.takes(2_000.0));
        assert!(!TextStyleKey::Size.takes(MAX_TEXT_SIZE + 1.0));
        assert!(!TextStyleKey::LineSpacing.takes(-1.0));
        assert!(TextStyleKey::ShadowAngle.takes(720.0));
        assert_eq!(TextStyleKey::of("KFTypeTextColorR"), None);
    }
}
