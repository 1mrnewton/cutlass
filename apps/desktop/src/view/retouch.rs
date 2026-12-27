//! A video or photo clip's Retouch page: face and body touch-ups, laid out as the
//! reference lays them out.
//!
//! The Skin sliders edit the clip: each stores its strength at once, and
//! the first one set finds the clip's faces as a job, whose progress shows
//! here; the skin inside them is touched up once it lands. Plump and the
//! rest of the page need a face's whole shape, which Cutlass does not find
//! yet: they are dimmed and marked "Later". The chips switch what is
//! shown, so the whole page can be seen.

use egui::{Color32, RichText, Sense, Stroke, Ui, Vec2};

use cutlass_effects::{Skin, SkinKey};
use cutlass_eval::FacesFound;
use cutlass_i18n::t;

use crate::shell::{KeyedSetting, Shell, face_model_question};
use crate::{tokens, ui};

use super::audio::{later_section, name_tile};
use super::inspector::{
    InspectorState, ROW_GAP, VALUE_WIDTH, body, check_box, later, none_tile, note, row_label,
    section, send, setting_row, slider, value_box,
};

/// What the page touches up.
fn parts() -> [&'static str; 5] {
    [
        t!("retouch-face"),
        t!("retouch-body"),
        t!("retouch-hair"),
        t!("retouch-face-presets"),
        t!("retouch-body-presets"),
    ]
}

/// Skin, in the page's order: each a slider that edits the clip, or
/// `None` for Plump, which waits.
const SKIN: [Option<SkinKey>; 9] = [
    Some(SkinKey::Clear),
    Some(SkinKey::Smooth),
    Some(SkinKey::Whiten),
    Some(SkinKey::Blemishes),
    Some(SkinKey::Dewrinkle),
    Some(SkinKey::Even),
    None,
    Some(SkinKey::SmileLines),
    Some(SkinKey::DarkCircles),
];

/// Face shape, and whether the slider starts in the middle.
fn face_rows() -> [(&'static str, bool); 12] {
    [
        (t!("retouch-small-face"), false),
        (t!("retouch-face-slim"), true),
        (t!("retouch-width"), true),
        (t!("retouch-jaw"), false),
        (t!("retouch-cheekbones"), false),
        (t!("retouch-shorten"), false),
        (t!("retouch-v-shape"), false),
        (t!("retouch-chin"), true),
        (t!("retouch-lower"), true),
        (t!("retouch-middle"), true),
        (t!("retouch-upper"), true),
        (t!("retouch-hairline"), true),
    ]
}

fn features() -> [&'static str; 4] {
    [
        t!("retouch-eyes"),
        t!("retouch-nose"),
        t!("retouch-mouth"),
        t!("retouch-eyebrow"),
    ]
}

/// The sliders of feature `feature` of [`features`], and whether each
/// starts in the middle.
fn feature_rows(feature: usize) -> Vec<(&'static str, bool)> {
    match feature {
        0 => vec![
            (t!("retouch-size"), false),
            (t!("retouch-bright-eye"), false),
            (t!("retouch-distance"), true),
            (t!("retouch-inner"), false),
            (t!("retouch-position"), true),
            (t!("retouch-slant"), true),
        ],
        1 => vec![
            (t!("retouch-size"), false),
            (t!("retouch-width"), true),
            (t!("retouch-bridge"), true),
            (t!("retouch-tip"), true),
            (t!("retouch-lift"), true),
        ],
        2 => vec![
            (t!("retouch-size"), true),
            (t!("retouch-width"), true),
            (t!("retouch-smile"), false),
            (t!("retouch-lips"), true),
        ],
        _ => vec![
            (t!("retouch-thickness"), true),
            (t!("retouch-position"), true),
            (t!("retouch-tilt"), true),
            (t!("retouch-distance"), true),
        ],
    }
}

fn makeup() -> [&'static str; 11] {
    [
        t!("retouch-looks"),
        t!("retouch-eyelashes"),
        t!("retouch-eye-shadow"),
        t!("retouch-eyeliner"),
        t!("retouch-eyebrow"),
        t!("retouch-lipstick"),
        t!("retouch-blush"),
        t!("retouch-contour"),
        t!("retouch-highlights"),
        t!("retouch-eye-color"),
        t!("retouch-freckles"),
    ]
}

/// Whole looks, by our own names.
fn looks() -> [&'static str; 14] {
    [
        t!("retouch-look-natural"),
        t!("retouch-look-sun-kissed"),
        t!("retouch-look-soft-pink"),
        t!("retouch-look-clean"),
        t!("retouch-look-fresh"),
        t!("retouch-look-rosy"),
        t!("retouch-look-bold-lip"),
        t!("retouch-look-dewy"),
        t!("retouch-look-warm-glow"),
        t!("retouch-look-cool-tone"),
        t!("retouch-look-smoky"),
        t!("retouch-look-bright-eyes"),
        t!("retouch-look-classic"),
        t!("retouch-look-freckled"),
    ]
}

fn manual() -> [&'static str; 3] {
    [
        t!("retouch-face"),
        t!("retouch-smooth-skin"),
        t!("retouch-freckle-acne"),
    ]
}

/// Skin tones, light to deep.
const TONES: [Color32; 9] = [
    Color32::from_rgb(0xb8, 0x9a, 0x8e),
    Color32::from_rgb(0xb5, 0xa0, 0x88),
    Color32::from_rgb(0xa5, 0x7b, 0x55),
    Color32::from_rgb(0x8a, 0x5e, 0x3c),
    Color32::from_rgb(0x83, 0x5c, 0x45),
    Color32::from_rgb(0x7d, 0x58, 0x46),
    Color32::from_rgb(0x74, 0x4a, 0x32),
    Color32::from_rgb(0x7a, 0x55, 0x42),
    Color32::from_rgb(0x55, 0x40, 0x36),
];

/// Body shape, and whether the slider starts in the middle.
fn body_rows() -> [(&'static str, bool); 8] {
    [
        (t!("retouch-body-slim"), false),
        (t!("retouch-long-legs"), false),
        (t!("retouch-small-waist"), false),
        (t!("retouch-shoulders"), true),
        (t!("retouch-small-head"), false),
        (t!("retouch-chest"), true),
        (t!("retouch-hips"), true),
        (t!("retouch-swan-neck"), false),
    ]
}

fn hair_colors() -> [&'static str; 10] {
    [
        t!("retouch-hair-black"),
        t!("retouch-hair-brown"),
        t!("retouch-hair-chestnut"),
        t!("retouch-hair-auburn"),
        t!("retouch-hair-blonde"),
        t!("retouch-hair-ash"),
        t!("retouch-hair-silver"),
        t!("retouch-hair-rose"),
        t!("retouch-hair-blue"),
        t!("retouch-hair-green"),
    ]
}

pub(super) fn retouch_page(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    ui.add_space(8.0);
    let part = chips(ui, state, "retouch-part", &parts(), true);
    ui.add_space(ROW_GAP);
    match part {
        0 => face(shell, ui, state),
        1 => {
            later_section(
                ui,
                state,
                "retouch-body",
                t!("retouch-body"),
                Some(t!("retouch-body-note")),
                Some(&mut |ui: &mut Ui| sliders(ui, &body_rows())),
            );
        }
        2 => {
            later_section(
                ui,
                state,
                "retouch-hair",
                t!("retouch-hair-color"),
                Some(t!("retouch-hair-note")),
                Some(&mut |ui: &mut Ui| tiles(ui, &hair_colors())),
            );
        }
        _ => {
            later_section(
                ui,
                state,
                "retouch-presets",
                if part == 3 {
                    t!("retouch-face-presets")
                } else {
                    t!("retouch-body-presets")
                },
                Some(t!("retouch-presets-note")),
                None,
            );
        }
    }
    ui.add_space(8.0);
    ui.horizontal(|ui| {
        ui.add_enabled(
            false,
            ui::Button::new(t!("inspector-save-preset")).text_size(12.0),
        )
        .on_disabled_hover_text(later());
    });
}

fn face(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    ui.add_enabled_ui(false, |ui| {
        ui.horizontal(|ui| {
            row_label(ui, t!("retouch-faces"));
            ui.add(ui::Button::new(t!("retouch-single")).text_size(12.0));
        });
    })
    .response
    .on_disabled_hover_text(later());
    ui.add_space(ROW_GAP);
    later_section(
        ui,
        state,
        "retouch-auto",
        t!("retouch-auto"),
        Some(t!("retouch-auto-note")),
        None,
    );
    skin(shell, ui, state);
    later_section(
        ui,
        state,
        "retouch-face",
        t!("retouch-face"),
        None,
        Some(&mut |ui: &mut Ui| sliders(ui, &face_rows())),
    );
    let feature = state.chips.get("retouch-feature").copied().unwrap_or(0);
    later_section(
        ui,
        state,
        "retouch-features",
        t!("retouch-features"),
        None,
        Some(&mut |ui: &mut Ui| {
            chip_row(ui, &features(), feature);
            sliders(ui, &feature_rows(feature));
        }),
    );
    let makeup = state.chips.get("retouch-makeup").copied().unwrap_or(0);
    later_section(
        ui,
        state,
        "retouch-makeup",
        t!("retouch-makeup"),
        None,
        Some(&mut |ui: &mut Ui| {
            chip_row(ui, &self::makeup(), makeup);
            tiles(ui, &looks());
        }),
    );
    let brush = state.chips.get("retouch-manual").copied().unwrap_or(0);
    later_section(
        ui,
        state,
        "retouch-manual",
        t!("retouch-manual"),
        Some(t!("retouch-manual-note")),
        Some(&mut |ui: &mut Ui| {
            chip_row(ui, &manual(), brush);
            ui.horizontal(|ui| {
                row_label(ui, t!("retouch-brush"));
                ui.add(ui::Button::icon("draw").min_size(Vec2::splat(24.0)));
            });
            ui.add_space(ROW_GAP);
            dim_slider(ui, t!("retouch-size"), false);
            dim_slider(ui, t!("inspector-intensity"), false);
            ui.horizontal(|ui| {
                row_label(ui, t!("retouch-protect-face"));
                check_box(ui, false, t!("retouch-protect-face"));
            });
        }),
    );
}

/// The Skin section: a slider for each touch-up that edits the clip, Plump
/// dimmed, then the skin tones, which wait too.
fn skin(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let header = section(ui, state, "retouch-skin", t!("retouch-skin"), None, false);
    if !header.open {
        return;
    }
    let Some(worn) = shell.skin() else {
        return;
    };
    let finding = shell.retouch_progress();
    let downloading = shell.face_model_progress();
    body(ui, |ui| {
        if let Some(done) = downloading {
            note(
                ui,
                &t!("retouch-detector-downloading", percent = percent_done(done)),
            );
        } else if let Some(question) = face_model_question() {
            note(ui, &question);
            ui.horizontal(|ui| {
                row_label(ui, "");
                let free = shell.job().is_none();
                if ui
                    .add_enabled(free, ui::Button::new(t!("common-download")).text_size(12.0))
                    .on_disabled_hover_text(t!("retouch-wait"))
                    .clicked()
                {
                    send(shell, Shell::download_face_model);
                }
            });
            ui.add_space(ROW_GAP);
        }
        if let Some(done) = finding {
            note(ui, &t!("retouch-finding", percent = percent_done(done)));
        }
        // A clip with no face anywhere has nothing for the sliders to
        // touch up: say so, and dim them.
        let faceless = finding.is_none() && shell.faces_found() == Some(FacesFound::NoFace);
        if faceless {
            note(ui, t!("retouch-no-face"));
        }
        ui.add_enabled_ui(!faceless, |ui| skin_sliders(shell, ui, state, &worn));
        ui.add_enabled_ui(false, |ui| {
            ui.label(
                RichText::new(t!("retouch-skin-tone"))
                    .size(12.0)
                    .color(tokens::MUTED),
            );
            ui.add_space(4.0);
            skin_tones(ui);
        })
        .response
        .on_disabled_hover_text(later());
    });
}

/// How far a job is, `done` from 0 to 1, as a whole number of percent.
fn percent_done(done: f32) -> i64 {
    (f64::from(done) * 100.0).round() as i64
}

/// The eight sliders that edit the clip, and Plump, which waits.
fn skin_sliders(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState, worn: &Skin) {
    {
        for entry in SKIN {
            let Some(key) = entry else {
                // Plump shades a cheek's or lip's volume, which needs the
                // face's surface, not five points.
                ui.add_enabled_ui(false, |ui| dim_slider(ui, t!("retouch-plump"), false))
                    .response
                    .on_disabled_hover_text(t!("retouch-plump-later"));
                continue;
            };
            let stored = f64::from(worn.get(key));
            let changed = setting_row(shell, ui, KeyedSetting::Skin(key), true, |ui| {
                slider(
                    ui,
                    state,
                    key.kind(),
                    key.label(),
                    (stored * 100.0).round(),
                    0.0..=100.0,
                    |v| format!("{v:.0}"),
                )
            });
            if let Some(value) = changed {
                send(shell, move |shell| shell.set_skin(key, value / 100.0));
            }
        }
    }
}

/// A row of chips that can be picked; the pick is kept under `key`. With
/// `live` the chips are on even while the rest is Later.
fn chips(
    ui: &mut Ui,
    state: &mut InspectorState,
    key: &'static str,
    labels: &[&str],
    live: bool,
) -> usize {
    let current = state.chips.get(key).copied().unwrap_or(0);
    let mut picked = current;
    ui.add_enabled_ui(live, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::splat(6.0);
            for (index, label) in labels.iter().enumerate() {
                if ui
                    .add(ui::Choice::new(
                        index == current,
                        RichText::new(*label).size(12.0),
                    ))
                    .clicked()
                {
                    picked = index;
                }
            }
        });
    });
    state.chips.insert(key, picked);
    picked
}

/// The chips inside a Later section: drawn as they will be, the first on.
fn chip_row(ui: &mut Ui, labels: &[&str], current: usize) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::splat(6.0);
        for (index, label) in labels.iter().enumerate() {
            ui.add(ui::Choice::new(
                index == current,
                RichText::new(*label).size(12.0),
            ));
        }
    });
    ui.add_space(ROW_GAP);
}

fn sliders(ui: &mut Ui, rows: &[(&str, bool)]) {
    for (name, centered) in rows {
        dim_slider(ui, name, *centered);
    }
}

/// A slider at zero: at the left end, or in the middle for a value that
/// goes both ways.
fn dim_slider(ui: &mut Ui, label: &str, centered: bool) {
    ui.horizontal(|ui| {
        row_label(ui, label);
        let track = (ui.available_width() - VALUE_WIDTH - 8.0).max(40.0);
        let mut value = 0.0;
        let range = if centered { -50.0..=50.0 } else { 0.0..=100.0 };
        ui.add(ui::Slider::new(&mut value, range).name(label).width(track));
        value_box(ui, "0");
    });
    ui.add_space(ROW_GAP);
}

/// None, then a tile for each name.
fn tiles(ui: &mut Ui, names: &[&str]) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::splat(8.0);
        none_tile(ui, true);
        for name in names {
            name_tile(ui, name, false);
        }
    });
    ui.add_space(ROW_GAP);
}

/// No tone, then a swatch for each.
fn skin_tones(ui: &mut Ui) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::splat(8.0);
        let size = Vec2::splat(26.0);
        let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
        let stroke = Stroke::new(1.5, tokens::MUTED);
        let radius = rect.width() / 2.0 - 1.0;
        ui.painter().circle_stroke(rect.center(), radius, stroke);
        let reach = Vec2::splat(radius * std::f32::consts::FRAC_1_SQRT_2);
        ui.painter()
            .line_segment([rect.center() - reach, rect.center() + reach], stroke);
        for tone in TONES {
            let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
            ui.painter()
                .circle_filled(rect.center(), rect.width() / 2.0, tone.gamma_multiply(0.6));
        }
    });
    ui.add_space(ROW_GAP);
}
