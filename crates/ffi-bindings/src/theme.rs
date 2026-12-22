//! The app's colors for the phones, from the crate the desktop reads too.

use cutlass_theme as theme;

/// The shared colors, each as `0xRRGGBB`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Record)]
pub struct ThemeColors {
    /// The button a screen is for, and ink over it.
    pub button: u32,
    pub button_ink: u32,
    /// What is picked or on, and ink over it.
    pub accent: u32,
    pub accent_ink: u32,
    pub panel: u32,
    pub bar: u32,
    pub lane: u32,
    pub text: u32,
    pub muted: u32,
    pub faint: u32,
}

/// The colors every screen draws with.
#[uniffi::export]
pub fn theme_colors() -> ThemeColors {
    ThemeColors {
        button: theme::BUTTON.to_hex(),
        button_ink: theme::BUTTON_INK.to_hex(),
        accent: theme::ACCENT.to_hex(),
        accent_ink: theme::ACCENT_INK.to_hex(),
        panel: theme::PANEL.to_hex(),
        bar: theme::BAR.to_hex(),
        lane: theme::LANE.to_hex(),
        text: theme::TEXT.to_hex(),
        muted: theme::MUTED.to_hex(),
        faint: theme::FAINT.to_hex(),
    }
}
