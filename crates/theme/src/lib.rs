//! The app's colors, in one place.
//!
//! The desktop, the iPhone app and the Android app all read these values, so
//! a color changed here changes everywhere. No app keeps a copy of its own.
//!
//! Two of them carry the look: [`BUTTON`] fills the button a screen is for,
//! and [`ACCENT`] marks what is picked, on, or being moved. They stay apart
//! so either can change alone.
#![forbid(unsafe_code)]

/// A solid color.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Color {
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

impl Color {
    /// From `0xRRGGBB`.
    pub const fn hex(value: u32) -> Self {
        let [_, r, g, b] = value.to_be_bytes();
        Self { r, g, b }
    }

    /// As `0xRRGGBB`.
    pub const fn to_hex(self) -> u32 {
        u32::from_be_bytes([0, self.r, self.g, self.b])
    }
}

/// The main button of a screen: Export, Save, Next.
pub const BUTTON: Color = Color::hex(0xff_ff_ff);
/// That button under the pointer.
pub const BUTTON_HOVER: Color = Color::hex(0xdc_dc_dc);
/// Words and icons on that button.
pub const BUTTON_INK: Color = Color::hex(0x12_12_12);

/// What is picked or on: ticks, sliders, switches, the chosen tab, guides.
pub const ACCENT: Color = Color::hex(0xe4_ff_57);
/// The accent under the pointer.
pub const ACCENT_HOVER: Color = Color::hex(0xee_ff_8f);
/// Words and icons on the accent.
pub const ACCENT_INK: Color = Color::hex(0x12_12_12);

/// The panels.
pub const PANEL: Color = Color::hex(0x1c_1c_1c);
/// The project bar and the dialog body.
pub const BAR: Color = Color::hex(0x26_26_26);
/// The main lane, and a project card's picture before it is drawn.
pub const LANE: Color = Color::hex(0x24_24_24);

/// Primary, secondary and tertiary text.
pub const TEXT: Color = Color::hex(0xf3_f3_f3);
pub const MUTED: Color = Color::hex(0xa3_a3_a3);
pub const FAINT: Color = Color::hex(0x73_73_73);

#[cfg(test)]
mod tests {
    use super::*;

    /// How bright a color looks, 0 to 1, as WCAG 2 measures it.
    fn luminance(color: Color) -> f64 {
        let channel = |value: u8| {
            let value = f64::from(value) / 255.0;
            if value <= 0.04045 {
                value / 12.92
            } else {
                ((value + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * channel(color.r) + 0.7152 * channel(color.g) + 0.0722 * channel(color.b)
    }

    fn contrast(a: Color, b: Color) -> f64 {
        let (a, b) = (luminance(a), luminance(b));
        (a.max(b) + 0.05) / (a.min(b) + 0.05)
    }

    #[test]
    fn a_color_reads_back_as_written() {
        let color = Color::hex(0x12_34_56);
        assert_eq!((color.r, color.g, color.b), (0x12, 0x34, 0x56));
        assert_eq!(color.to_hex(), 0x12_34_56);
    }

    /// The WCAG bar for text is 4.5: whoever changes a color hears about it
    /// here when words stop being readable.
    #[test]
    fn words_stay_readable_on_every_fill() {
        for (name, ink, fill) in [
            ("button", BUTTON_INK, BUTTON),
            ("button, pointed at", BUTTON_INK, BUTTON_HOVER),
            ("accent", ACCENT_INK, ACCENT),
            ("accent, pointed at", ACCENT_INK, ACCENT_HOVER),
            ("accent words on a panel", ACCENT, PANEL),
            ("accent words on the bar", ACCENT, BAR),
            ("text", TEXT, PANEL),
            ("muted text", MUTED, PANEL),
        ] {
            let found = contrast(ink, fill);
            assert!(found >= 4.5, "{name}: {found:.1}");
        }
    }
}
