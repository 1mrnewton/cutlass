//! A shape's inspector, laid out as the reference lays it out: Vector
//! image, Animation and Tracking.
//!
//! Vector image is the clip's Transform with the shape's own size first,
//! then Fill, Stroke, Corner radius, Shadow, Soft edge, Frost and Glass,
//! each switched on or off by its box. Each number row keys on its own; Tracking is the item's own, in
//! `follow.rs`.

use cutlass_i18n::t;
use cutlass_model::{
    GradientStop, MAX_GRADIENT_STOPS, MaterialShape, SHAPE_FILL, SHAPE_SHADOW, SHAPE_STROKE_WIDTH,
    ShapeGlass, ShapeGradient, ShapeKind, ShapeStyleKey as Key, StrokeCap, StrokeJoin,
};
use egui::{ComboBox, Ui};

use crate::shell::{Inspection, KeyedSetting, Shell};
use crate::ui;

use super::inspector::{
    InspectorState, Motions, ROW_GAP, Turn, animation_tab, body, color_row, opacity_slider,
    pair_row, placement, row_label, section, send, setting_row, slider, switch_row,
};

/// The stroke's looks, in the order `border_line_style` numbers them.
fn stroke_styles() -> [&'static str; 3] {
    [
        t!("shape-stroke-solid"),
        t!("shape-stroke-dashed"),
        t!("shape-stroke-dotted"),
    ]
}

/// Sections that start open, as in the reference.
const SECTIONS: [&str; 5] = [
    "shape-fill",
    "shape-stroke",
    "shape-corners",
    "shape-shadow",
    "shape-soft",
];

/// How much a shape frosts when Frost is switched on.
const FROST_START: f64 = 1.0;
/// How far a glow spreads when Glow is switched on, in canvas pixels.
const GLOW_START: f64 = 40.0;
/// How soft an edge is when Soft edge is switched on, in canvas pixels.
const SOFT_START: f64 = 40.0;

pub(super) fn shape_panel(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
) {
    match state.tab {
        1 => {
            animation_tab(shell, ui, state, true, Motions::Sticker);
            return;
        }
        2 => {
            super::follow::follow_tab(shell, ui, state);
            return;
        }
        _ => {}
    }
    let Some(shape) = shell.shape() else {
        return;
    };
    for key in SECTIONS {
        // i18n: not shown: a key of the set of open sections.
        if state.open.insert(format!("{key} seen")) {
            state.open.insert(key.to_owned());
        }
    }
    placement(
        shell,
        ui,
        state,
        inspection,
        t!("inspector-transform"),
        Some(Turn::Rotate),
        true,
    );
    body(ui, |ui| opacity_slider(shell, ui, state, inspection));
    let kind = shape.shape_kind();
    // A line, an arrow or an open pen path has no inside to fill.
    let line = shape.is_open();
    if !line {
        fill(shell, ui, state, &shape);
    }
    stroke(shell, ui, state, &shape, line);
    trim(shell, ui, state, &shape);
    // A circle's sides are already curves, and a line has no corners.
    if !line && kind != Some(ShapeKind::Circle) {
        corners(shell, ui, state, &shape);
    }
    shadow(shell, ui, state, &shape);
    outer_glow(shell, ui, state, &shape);
    soft_edge(shell, ui, state, &shape);
    // A line has no inside to frost.
    if !line {
        frost(shell, ui, state, &shape);
        glass(shell, ui, state, &shape);
    }
    super::track_matte::track_matte(shell, ui, state);
}

/// How much the shape blurs what is behind it, as frosted glass does.
fn frost(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState, shape: &MaterialShape) {
    let amount = shape.frost;
    let on = amount > 0.0;
    let header = section(
        ui,
        state,
        "shape-frost",
        t!("shape-frost"),
        Some((on, true)),
        true,
    );
    if header.toggled {
        let frost = if on { 0.0 } else { FROST_START };
        send(shell, |shell| shell.set_shape_frost(frost));
    }
    if header.reset && on {
        send(shell, |shell| shell.set_shape_frost(FROST_START));
    }
    if !header.open {
        return;
    }
    body(ui, |ui| {
        ui.add_enabled_ui(on, |ui| {
            let changed = setting_row(
                shell,
                ui,
                KeyedSetting::ShapeStyle(Key::Frost),
                true,
                |ui| {
                    slider(
                        ui,
                        state,
                        "shape-frost-blur",
                        t!("shape-frost-blur"),
                        (amount * 100.0).round(),
                        1.0..=cutlass_model::MAX_SHAPE_FROST * 100.0,
                        |v| format!("{v:.0}%"),
                    )
                },
            );
            if let Some(value) = changed {
                send(shell, |shell| shell.set_shape_frost(value / 100.0));
            }
        });
    });
}

/// The shape as a pane of curved glass: what is behind it bends through
/// its rounded edge and a light catches the rim.
fn glass(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState, shape: &MaterialShape) {
    let stored = shape.glass.clone();
    let on = stored.is_some();
    let header = section(
        ui,
        state,
        "shape-glass",
        t!("shape-glass"),
        Some((on, true)),
        true,
    );
    if header.toggled {
        send(shell, Shell::toggle_shape_glass);
    }
    if header.reset && on {
        send(shell, |shell| shell.set_shape_glass(&ShapeGlass::default()));
    }
    if !header.open {
        return;
    }
    let glass = stored.unwrap_or_default();
    body(ui, |ui| {
        ui.add_enabled_ui(on, |ui| {
            let mut changed = None;
            if let Some(value) = percent(
                ui,
                state,
                "shape-glass-edge",
                t!("shape-glass-edge"),
                glass.edge,
            ) {
                // An edge of 0 has no curve to bend through.
                changed = Some(ShapeGlass {
                    edge: value.max(0.01),
                    ..glass.clone()
                });
            }
            if let Some(value) = percent(
                ui,
                state,
                "shape-glass-bend",
                t!("shape-glass-bend"),
                glass.bend,
            ) {
                changed = Some(ShapeGlass {
                    bend: value,
                    ..glass.clone()
                });
            }
            if let Some(value) = percent(
                ui,
                state,
                "shape-glass-shine",
                t!("shape-glass-shine"),
                glass.shine,
            ) {
                changed = Some(ShapeGlass {
                    shine: value,
                    ..glass.clone()
                });
            }
            if let Some(value) = percent(
                ui,
                state,
                "shape-glass-split",
                t!("shape-glass-split"),
                glass.split,
            ) {
                changed = Some(ShapeGlass {
                    split: value,
                    ..glass.clone()
                });
            }
            let light = slider(
                ui,
                state,
                "shape-glass-light",
                t!("shape-glass-light"),
                glass.light.round(),
                0.0..=359.0,
                |v| format!("{v:.0}°"),
            );
            if let Some(value) = light {
                changed = Some(ShapeGlass {
                    light: value,
                    ..glass.clone()
                });
            }
            if let Some(mut next) = changed {
                // All three at 0 would take the glass off; the switch does that.
                if next.bend == 0.0 && next.shine == 0.0 && next.split == 0.0 {
                    next.shine = 0.01;
                }
                send(shell, |shell| shell.set_shape_glass(&next));
            }
        });
        ui.add_space(ROW_GAP);
    });
}

/// The part of the stroke that is drawn. Each end keys on its own, so a
/// keyed End draws the line on.
fn trim(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState, shape: &MaterialShape) {
    let header = section(ui, state, "shape-trim", t!("shape-trim"), None, true);
    if header.reset {
        send(shell, |shell| shell.set_shape_trim(0.0, 1.0, 0.0));
    }
    if !header.open {
        return;
    }
    let stored = shape.stroke_trim();
    let (start, end, offset) = (stored.start, stored.end, stored.offset);
    body(ui, |ui| {
        // There is nothing to trim without a stroke.
        ui.add_enabled_ui(shape.border_width > 0.0, |ui| {
            let changed = setting_row(
                shell,
                ui,
                KeyedSetting::ShapeStyle(Key::TrimStart),
                true,
                |ui| percent(ui, state, "shape-trim-start", t!("shape-trim-start"), start),
            );
            if let Some(value) = changed {
                send(shell, |shell| shell.set_shape_trim(value, end, offset));
            }
            let changed = setting_row(
                shell,
                ui,
                KeyedSetting::ShapeStyle(Key::TrimEnd),
                true,
                |ui| percent(ui, state, "shape-trim-end", t!("shape-trim-end"), end),
            );
            if let Some(value) = changed {
                send(shell, |shell| shell.set_shape_trim(start, value, offset));
            }
            let changed = setting_row(
                shell,
                ui,
                KeyedSetting::ShapeStyle(Key::TrimOffset),
                true,
                |ui| {
                    slider(
                        ui,
                        state,
                        "shape-trim-offset",
                        t!("shape-trim-offset"),
                        (offset * 100.0).round(),
                        -100.0..=100.0,
                        |v| format!("{v:.0}%"),
                    )
                },
            );
            if let Some(value) = changed {
                send(shell, |shell| {
                    shell.set_shape_trim(start, end, value / 100.0)
                });
            }
        });
    });
}

/// A soft light round the outside of the shape, which stays sharp.
fn outer_glow(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState, shape: &MaterialShape) {
    let glow = shape.glow.clone();
    let on = glow.is_some();
    let header = section(
        ui,
        state,
        "shape-glow",
        t!("shape-glow"),
        Some((on, true)),
        true,
    );
    if header.toggled || (header.reset && on) {
        let (radius, opacity) = if on && header.toggled {
            (0.0, 0.0)
        } else {
            (GLOW_START, 1.0)
        };
        send(shell, |shell| shell.set_shape_glow("", radius, opacity));
    }
    if !header.open {
        return;
    }
    let glow = glow.unwrap_or_default();
    let (color, radius, opacity) = (glow.color.clone(), glow.radius, glow.opacity);
    body(ui, |ui| {
        ui.add_enabled_ui(on, |ui| {
            if let Some(picked) =
                color_row(ui, state, "shape-glow-color", t!("inspector-color"), &color)
            {
                send(shell, |shell| {
                    shell.set_shape_glow(&picked, radius, opacity)
                });
            }
            let changed = slider(
                ui,
                state,
                "shape-glow-radius",
                t!("shape-glow-size"),
                radius.round(),
                1.0..=cutlass_model::MAX_SHAPE_SOFTNESS,
                |v| format!("{v:.0}"),
            );
            if let Some(value) = changed {
                send(shell, |shell| shell.set_shape_glow(&color, value, opacity));
            }
            if let Some(value) = percent(
                ui,
                state,
                "shape-glow-opacity",
                t!("inspector-opacity"),
                opacity,
            ) {
                // 0 would take the glow off; the switch does that.
                let value = value.max(0.01);
                send(shell, |shell| shell.set_shape_glow(&color, radius, value));
            }
        });
        ui.add_space(ROW_GAP);
    });
}

/// How far the edge fades out: a soft circle is a glow.
fn soft_edge(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState, shape: &MaterialShape) {
    let softness = shape.softness;
    let on = softness > 0.0;
    let header = section(
        ui,
        state,
        "shape-soft",
        t!("shape-soft-edge"),
        Some((on, true)),
        true,
    );
    if header.toggled {
        let softness = if on { 0.0 } else { SOFT_START };
        send(shell, |shell| shell.set_shape_softness(softness));
    }
    if header.reset && on {
        send(shell, |shell| shell.set_shape_softness(SOFT_START));
    }
    if !header.open {
        return;
    }
    body(ui, |ui| {
        ui.add_enabled_ui(on, |ui| {
            let changed = slider(
                ui,
                state,
                "shape-softness",
                t!("shape-softness"),
                softness.round(),
                1.0..=cutlass_model::MAX_SHAPE_SOFTNESS,
                |v| format!("{v:.0}"),
            );
            if let Some(value) = changed {
                send(shell, |shell| shell.set_shape_softness(value));
            }
        });
        ui.add_space(ROW_GAP);
    });
}

/// The shape's width and height in canvas pixels; a line has a length.
pub(super) fn size_row(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    shape: &MaterialShape,
) {
    let (width, height) = shape.size();
    let line = shape.is_straight();
    let (new_w, new_h) = setting_row(shell, ui, KeyedSetting::ShapeStyle(Key::Size), true, |ui| {
        if line {
            pair_row(
                ui,
                state,
                t!("shape-size"),
                (t!("shape-width-letter"), width.round()),
                ("", f64::NAN),
            )
        } else {
            pair_row(
                ui,
                state,
                t!("shape-size"),
                (t!("shape-width-letter"), width.round()),
                (t!("shape-height-letter"), height.round()),
            )
        }
    });
    if new_w.is_some() || new_h.is_some() {
        let width = new_w.unwrap_or(width).max(1.0);
        let height = new_h.unwrap_or(height).max(1.0);
        send(shell, |shell| shell.set_shape_size(width, height));
    }
}

fn fill(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState, shape: &MaterialShape) {
    let on = !shape.color.is_empty();
    let header = section(
        ui,
        state,
        "shape-fill",
        t!("shape-fill"),
        Some((on, true)),
        true,
    );
    if header.toggled {
        send(shell, Shell::toggle_shape_fill);
    }
    if header.reset {
        send(shell, |shell| shell.set_shape_fill(SHAPE_FILL, 1.0));
    }
    if !header.open {
        return;
    }
    let opacity = shape.global_alpha;
    body(ui, |ui| {
        ui.add_enabled_ui(on, |ui| {
            let shown = if on { &shape.color } else { SHAPE_FILL };
            if let Some(color) =
                color_row(ui, state, "shape-fill-color", t!("inspector-color"), shown)
            {
                send(shell, |shell| shell.set_shape_fill(&color, opacity));
            }
            let changed = setting_row(
                shell,
                ui,
                KeyedSetting::ShapeStyle(Key::FillOpacity),
                true,
                |ui| {
                    percent(
                        ui,
                        state,
                        "shape-fill-opacity",
                        t!("inspector-opacity"),
                        opacity,
                    )
                },
            );
            if let Some(value) = changed {
                let color = shape.color.clone();
                send(shell, |shell| shell.set_shape_fill(&color, value));
            }
            gradient(shell, ui, state, shape);
        });
    });
}

/// The fill's kinds, in the order the Type list shows them.
fn fill_kinds() -> [&'static str; 3] {
    [
        t!("shape-fill-solid"),
        t!("shape-fill-linear"),
        t!("shape-fill-radial"),
    ]
}

/// The Type list, and for a gradient its end colour and, run in a line,
/// its angle.
fn gradient(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState, shape: &MaterialShape) {
    let kept = shape.fill_gradient.clone();
    let current = match &kept {
        None => 0,
        Some(gradient) if gradient.radial => 2,
        Some(_) => 1,
    };
    let mut picked = current;
    let kinds = fill_kinds();
    ui.horizontal(|ui| {
        row_label(ui, t!("shape-fill-type"));
        ComboBox::from_id_salt("shape-fill-kind")
            .width(ui.available_width())
            .selected_text(kinds[current])
            .show_ui(ui, |ui| {
                for (index, name) in kinds.iter().enumerate() {
                    ui.selectable_value(&mut picked, index, *name);
                }
            })
            .response
            .widget_info(|| {
                egui::WidgetInfo::labeled(egui::Role::ComboBox, true, t!("shape-fill-type-name"))
            });
    });
    ui.add_space(ROW_GAP);
    if picked != current {
        let gradient = (picked > 0).then(|| {
            // A new gradient runs top to bottom into white, or into black
            // from a white fill, so it shows at once.
            let start = kept.clone().unwrap_or_else(|| ShapeGradient {
                radial: false,
                end: if shape.color.eq_ignore_ascii_case("#FFFFFF") {
                    "#000000".to_owned()
                } else {
                    "#FFFFFF".to_owned()
                },
                angle: 90.0,
                ..ShapeGradient::default()
            });
            ShapeGradient {
                radial: picked == 2,
                ..start
            }
        });
        send(shell, |shell| shell.set_shape_gradient(gradient));
        return;
    }
    let Some(gradient) = kept else {
        return;
    };
    if gradient.stops.is_empty() {
        if let Some(end) = color_row(
            ui,
            state,
            "shape-fill-end",
            t!("shape-fill-end-color"),
            &gradient.end,
        ) {
            let changed = ShapeGradient {
                end,
                ..gradient.clone()
            };
            send(shell, |shell| shell.set_shape_gradient(Some(changed)));
        }
    } else {
        gradient_stops(shell, ui, state, &gradient);
    }
    let full = gradient.stops.len() >= MAX_GRADIENT_STOPS;
    if ui
        .add_enabled(
            !full,
            ui::Button::new(t!("shape-color-add")).text_size(12.0),
        )
        .on_hover_text(t!("shape-color-add-tip"))
        .clicked()
    {
        let changed = with_stop_added(&gradient, &shape.color);
        send(shell, |shell| shell.set_shape_gradient(Some(changed)));
    }
    ui.add_space(ROW_GAP);
    if !gradient.radial {
        let moved = slider(
            ui,
            state,
            "shape-fill-angle",
            t!("inspector-angle"),
            gradient.angle.round(),
            0.0..=359.0,
            |v| format!("{v:.0}°"),
        );
        if let Some(angle) = moved {
            let changed = ShapeGradient { angle, ..gradient };
            send(shell, |shell| shell.set_shape_gradient(Some(changed)));
        }
    }
}

/// Each colour of a gradient with stops: its colour, opacity and place,
/// and a button to take it out while more than two are left.
fn gradient_stops(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    gradient: &ShapeGradient,
) {
    let removable = gradient.stops.len() > 2;
    for (index, stop) in gradient.stops.iter().enumerate() {
        let (rgb, alpha) = split_alpha(&stop.color);
        let changed = |stop: GradientStop| {
            let mut changed = gradient.clone();
            changed.stops[index] = stop;
            changed
        };
        let name = t!("shape-stop-color", number = index + 1);
        if let Some(picked) = color_row(ui, state, &format!("shape-stop-{index}"), &name, &rgb) {
            let changed = changed(GradientStop {
                color: with_alpha(&picked, alpha),
                ..stop.clone()
            });
            send(shell, |shell| shell.set_shape_gradient(Some(changed)));
        }
        let key = format!("shape-stop-{index}-alpha");
        if let Some(value) = percent(ui, state, &key, t!("inspector-opacity"), alpha) {
            let changed = changed(GradientStop {
                color: with_alpha(&rgb, value),
                ..stop.clone()
            });
            send(shell, |shell| shell.set_shape_gradient(Some(changed)));
        }
        let key = format!("shape-stop-{index}-at");
        if let Some(at) = percent(ui, state, &key, t!("shape-stop-position"), stop.at) {
            let changed = changed(GradientStop { at, ..stop.clone() });
            send(shell, |shell| shell.set_shape_gradient(Some(changed)));
        }
        if removable
            && ui
                .add(ui::Button::new(t!("shape-color-remove")).text_size(12.0))
                .on_hover_text(t!("shape-color-remove-tip"))
                .clicked()
        {
            let mut changed = gradient.clone();
            changed.stops.remove(index);
            send(shell, |shell| shell.set_shape_gradient(Some(changed)));
        }
        ui.add_space(ROW_GAP);
    }
}

/// `gradient` with one more colour: a two-colour one becomes stops, its
/// fill colour first and its end last, with the end colour in the middle;
/// one with stops gains a copy of its last colour halfway along the
/// widest gap.
fn with_stop_added(gradient: &ShapeGradient, fill: &str) -> ShapeGradient {
    let stop = |at: f64, color: &str| GradientStop {
        at,
        color: color.to_owned(),
        ..GradientStop::default()
    };
    let mut stops = gradient.stops.clone();
    if stops.is_empty() {
        stops = vec![
            stop(0.0, fill),
            stop(0.5, &gradient.end),
            stop(1.0, &gradient.end),
        ];
    } else {
        // The first of the widest gaps.
        let mut gap: Option<(usize, f64, f64, String)> = None;
        for (index, pair) in stops.windows(2).enumerate() {
            let width = pair[1].at - pair[0].at;
            if gap.as_ref().is_none_or(|(_, widest, _, _)| width > *widest) {
                let middle = (pair[0].at + pair[1].at) / 2.0;
                gap = Some((index + 1, width, middle, pair[0].color.clone()));
            }
        }
        let gap = gap.map(|(index, _, at, color)| (index, at, color));
        if let Some((index, at, color)) = gap {
            stops.insert(index, stop(at, &color));
        }
    }
    ShapeGradient {
        stops,
        ..gradient.clone()
    }
}

/// `#rrggbb` and the opacity a `#rrggbbaa` colour carries, 1 for none.
fn split_alpha(color: &str) -> (String, f64) {
    let body = color.trim().trim_start_matches('#');
    match body.get(6..8).map(|alpha| u8::from_str_radix(alpha, 16)) {
        Some(Ok(alpha)) if body.len() == 8 => {
            (format!("#{}", &body[..6]), f64::from(alpha) / 255.0)
        }
        _ => (color.trim().to_owned(), 1.0),
    }
}

/// `#rrggbb` with `alpha`, written `#rrggbbaa` unless it is opaque.
fn with_alpha(rgb: &str, alpha: f64) -> String {
    if alpha >= 1.0 {
        return rgb.to_owned();
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let byte = (alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
    format!("{rgb}{byte:02X}")
}

fn stroke(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    shape: &MaterialShape,
    line: bool,
) {
    let on = shape.border_width > 0.0;
    // A line is its stroke, so it cannot be switched off.
    let check = if line { None } else { Some((on, true)) };
    let header = section(ui, state, "shape-stroke", t!("shape-stroke"), check, true);
    if header.toggled {
        send(shell, Shell::toggle_shape_stroke);
    }
    if header.reset {
        let width = if line || on { SHAPE_STROKE_WIDTH } else { 0.0 };
        send(shell, |shell| {
            shell.set_shape_stroke(SHAPE_FILL, width, 1.0, 0)
        });
    }
    if !header.open {
        return;
    }
    let (color, width, opacity, style) = (
        shape.border_color.clone(),
        shape.border_width,
        shape.border_alpha,
        shape.border_line_style,
    );
    body(ui, |ui| {
        ui.add_enabled_ui(on, |ui| {
            ui.horizontal(|ui| {
                row_label(ui, t!("shape-stroke-style"));
                let styles = stroke_styles();
                let current = usize::try_from(style).unwrap_or(0).min(styles.len() - 1);
                let mut picked = current;
                ComboBox::from_id_salt("shape-stroke-style")
                    .width(ui.available_width())
                    .selected_text(styles[current])
                    .show_ui(ui, |ui| {
                        for (index, name) in styles.iter().enumerate() {
                            ui.selectable_value(&mut picked, index, *name);
                        }
                    })
                    .response
                    .widget_info(|| {
                        egui::WidgetInfo::labeled(
                            egui::Role::ComboBox,
                            true,
                            t!("shape-stroke-style-name"),
                        )
                    });
                if picked != current {
                    let style = i32::try_from(picked).unwrap_or(0);
                    let color = color.clone();
                    send(shell, |shell| {
                        shell.set_shape_stroke(&color, width, opacity, style)
                    });
                }
            });
            ui.add_space(ROW_GAP);
            if let Some(picked) = color_row(
                ui,
                state,
                "shape-stroke-color",
                t!("inspector-color"),
                &color,
            ) {
                send(shell, |shell| {
                    shell.set_shape_stroke(&picked, width, opacity, style)
                });
            }
            let shown = if on { width } else { SHAPE_STROKE_WIDTH };
            let changed = setting_row(
                shell,
                ui,
                KeyedSetting::ShapeStyle(Key::StrokeWidth),
                true,
                |ui| {
                    slider(
                        ui,
                        state,
                        "shape-stroke-width",
                        t!("shape-stroke-weight"),
                        shown.round(),
                        1.0..=50.0,
                        |v| format!("{v:.0}"),
                    )
                },
            );
            if let Some(value) = changed {
                let color = color.clone();
                send(shell, |shell| {
                    shell.set_shape_stroke(&color, value, opacity, style)
                });
            }
            let changed = setting_row(
                shell,
                ui,
                KeyedSetting::ShapeStyle(Key::StrokeOpacity),
                true,
                |ui| {
                    percent(
                        ui,
                        state,
                        "shape-stroke-opacity",
                        t!("inspector-opacity"),
                        opacity,
                    )
                },
            );
            if let Some(value) = changed {
                let color = color.clone();
                send(shell, |shell| {
                    shell.set_shape_stroke(&color, width, value, style)
                });
            }
            stroke_ends(shell, ui, shape);
        });
    });
}

/// The stroke's ends and corners, each picked from a list.
fn stroke_ends(shell: &mut Shell, ui: &mut Ui, shape: &MaterialShape) {
    let (cap, join) = (
        shape.stroke_cap.unwrap_or_default(),
        shape.stroke_join.unwrap_or_default(),
    );
    let picked_cap = pick_row(
        ui,
        "shape-stroke-cap",
        t!("shape-stroke-ends"),
        cap,
        &StrokeCap::ALL,
        |cap| match cap {
            StrokeCap::Butt => t!("shape-end-flat"),
            StrokeCap::Round => t!("shape-end-round"),
            StrokeCap::Square => t!("shape-end-square"),
        },
    );
    let picked_join = pick_row(
        ui,
        "shape-stroke-join",
        t!("shape-stroke-corners"),
        join,
        &StrokeJoin::ALL,
        |join| match join {
            StrokeJoin::Miter => t!("shape-join-pointed"),
            StrokeJoin::Round => t!("shape-join-round"),
            StrokeJoin::Bevel => t!("shape-join-cut"),
        },
    );
    if (picked_cap, picked_join) != (cap, join) {
        send(shell, |shell| {
            shell.set_shape_stroke_ends(picked_cap, picked_join)
        });
    }
}

/// A row with a list to pick one of `all` from, named by `name`; the one
/// picked, or `current` when none is.
fn pick_row<T: Copy + PartialEq>(
    ui: &mut Ui,
    id: &str,
    label: &str,
    current: T,
    all: &[T],
    name: impl Fn(T) -> &'static str,
) -> T {
    let mut picked = current;
    ui.horizontal(|ui| {
        row_label(ui, label);
        ComboBox::from_id_salt(id)
            .width(ui.available_width())
            .selected_text(name(current))
            .show_ui(ui, |ui| {
                for &each in all {
                    ui.selectable_value(&mut picked, each, name(each));
                }
            })
            .response
            .widget_info(|| egui::WidgetInfo::labeled(egui::Role::ComboBox, true, label));
    });
    ui.add_space(ROW_GAP);
    picked
}

fn corners(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState, shape: &MaterialShape) {
    let radius = shape.roundness.iter().copied().fold(0.0_f64, f64::max);
    let on = radius > 0.0;
    let header = section(
        ui,
        state,
        "shape-corners",
        t!("shape-corner-radius"),
        Some((on, true)),
        true,
    );
    let (width, height) = shape.size();
    let most = (width.min(height) / 2.0).floor().max(1.0);
    if header.toggled {
        // On, the corners take a fifth of the most they can.
        let radius = if on {
            0.0
        } else {
            (most / 5.0).round().max(1.0)
        };
        send(shell, |shell| shell.set_shape_corners(vec![radius]));
    }
    if header.reset {
        send(shell, |shell| shell.set_shape_corners(vec![0.0]));
    }
    if !header.open {
        return;
    }
    body(ui, |ui| {
        ui.add_enabled_ui(on, |ui| {
            let changed = setting_row(
                shell,
                ui,
                KeyedSetting::ShapeStyle(Key::Corners),
                true,
                |ui| {
                    slider(
                        ui,
                        state,
                        "shape-corner-radius",
                        t!("shape-corner-radius"),
                        radius.round(),
                        0.0..=most,
                        |v| format!("{v:.0}"),
                    )
                },
            );
            if let Some(value) = changed {
                send(shell, |shell| shell.set_shape_corners(vec![value]));
            }
        });
        each_corner(shell, ui, state, shape, on, most);
    });
}

/// The state key that keeps Each corner open while the corners match.
const EACH_CORNER: &str = "shape-each-corner";

/// The Each corner switch, and when on a slider for every corner. It is on
/// by itself while the corners differ; off, they all take the largest.
fn each_corner(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    shape: &MaterialShape,
    on: bool,
    most: f64,
) {
    let radius = &shape.roundness;
    let differ = radius.windows(2).any(|pair| pair[0] != pair[1]);
    let each = differ || state.open.contains(EACH_CORNER);
    if switch_row(ui, t!("shape-each-corner"), each, on && radius.len() > 1).clicked() {
        if each {
            state.open.remove(EACH_CORNER);
            if differ {
                let largest = radius.iter().copied().fold(0.0_f64, f64::max);
                send(shell, |shell| shell.set_shape_corners(vec![largest]));
            }
        } else {
            state.open.insert(EACH_CORNER.to_owned());
        }
    }
    if !each || !on {
        return;
    }
    let names = corner_names(shape.shape_kind(), radius.len());
    for (index, name) in names.iter().enumerate() {
        let stored = radius.get(index).copied().unwrap_or(0.0);
        let key = format!("shape-corner-{index}");
        let moved = slider(ui, state, &key, name, stored.round(), 0.0..=most, |v| {
            format!("{v:.0}")
        });
        if let Some(value) = moved {
            let mut all = radius.clone();
            if let Some(slot) = all.get_mut(index) {
                *slot = value;
            }
            send(shell, |shell| shell.set_shape_corners(all));
        }
    }
}

/// What each corner slider is called, in the outline's point order:
/// clockwise from the top left.
fn corner_names(kind: Option<ShapeKind>, count: usize) -> Vec<String> {
    let named: Vec<&'static str> = match kind {
        Some(ShapeKind::Rectangle | ShapeKind::Parallelogram | ShapeKind::Trapezoid) => vec![
            t!("shape-corner-top-left"),
            t!("shape-corner-top-right"),
            t!("shape-corner-bottom-right"),
            t!("shape-corner-bottom-left"),
        ],
        Some(ShapeKind::Triangle) => vec![
            t!("shape-corner-top"),
            t!("shape-corner-bottom-right"),
            t!("shape-corner-bottom-left"),
        ],
        _ => Vec::new(),
    };
    if named.len() == count {
        return named.iter().map(|name| (*name).to_owned()).collect();
    }
    (1..=count)
        .map(|n| t!("shape-corner-number", number = n))
        .collect()
}

fn shadow(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState, shape: &MaterialShape) {
    let on = shape.shadow_alpha > 0.0;
    let header = section(
        ui,
        state,
        "shape-shadow",
        t!("shape-shadow"),
        Some((on, true)),
        true,
    );
    if header.toggled {
        send(shell, Shell::toggle_shape_shadow);
    }
    let (start_distance, start_angle, start_opacity) = SHAPE_SHADOW;
    if header.reset && on {
        send(shell, |shell| {
            shell.set_shape_shadow("#000000", start_distance, start_angle, start_opacity)
        });
    }
    if !header.open {
        return;
    }
    // Off, the controls show where the switch starts them.
    let (color, distance, angle, opacity) = if on {
        (
            shape.shadow_color.clone(),
            shape.shadow_distance,
            shape.shadow_angle,
            shape.shadow_alpha,
        )
    } else {
        (
            "#000000".to_owned(),
            start_distance,
            start_angle,
            start_opacity,
        )
    };
    body(ui, |ui| {
        ui.add_enabled_ui(on, |ui| {
            if let Some(picked) = color_row(
                ui,
                state,
                "shape-shadow-color",
                t!("inspector-color"),
                &color,
            ) {
                send(shell, |shell| {
                    shell.set_shape_shadow(&picked, distance, angle, opacity)
                });
            }
            let changed = setting_row(
                shell,
                ui,
                KeyedSetting::ShapeStyle(Key::ShadowDistance),
                true,
                |ui| {
                    slider(
                        ui,
                        state,
                        "shape-shadow-distance",
                        t!("shape-shadow-distance"),
                        distance.round(),
                        0.0..=100.0,
                        |v| format!("{v:.0}"),
                    )
                },
            );
            if let Some(value) = changed {
                let color = color.clone();
                send(shell, |shell| {
                    shell.set_shape_shadow(&color, value, angle, opacity)
                });
            }
            let changed = setting_row(
                shell,
                ui,
                KeyedSetting::ShapeStyle(Key::ShadowAngle),
                true,
                |ui| {
                    slider(
                        ui,
                        state,
                        "shape-shadow-angle",
                        t!("inspector-angle"),
                        angle.round(),
                        -180.0..=180.0,
                        |v| format!("{v:.0}°"),
                    )
                },
            );
            if let Some(value) = changed {
                let color = color.clone();
                send(shell, |shell| {
                    shell.set_shape_shadow(&color, distance, value, opacity)
                });
            }
            let changed = setting_row(
                shell,
                ui,
                KeyedSetting::ShapeStyle(Key::ShadowOpacity),
                true,
                |ui| {
                    percent(
                        ui,
                        state,
                        "shape-shadow-opacity",
                        t!("inspector-opacity"),
                        opacity,
                    )
                },
            );
            if let Some(value) = changed {
                let color = color.clone();
                send(shell, |shell| {
                    shell.set_shape_shadow(&color, distance, angle, value.max(0.01))
                });
            }
        });
    });
}

/// A 0 to 1 amount as a percent slider; the new amount, 0 to 1.
fn percent(
    ui: &mut Ui,
    state: &mut InspectorState,
    key: &str,
    label: &str,
    stored: f64,
) -> Option<f64> {
    slider(
        ui,
        state,
        key,
        label,
        (stored * 100.0).round(),
        0.0..=100.0,
        |v| format!("{v:.0}%"),
    )
    .map(|value| value / 100.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stop_colour_splits_into_its_colour_and_opacity_and_back() {
        assert_eq!(
            split_alpha("#ff000080"),
            ("#ff0000".to_owned(), 128.0 / 255.0)
        );
        assert_eq!(split_alpha("#00ff00"), ("#00ff00".to_owned(), 1.0));
        assert_eq!(with_alpha("#ff0000", 128.0 / 255.0), "#ff000080");
        assert_eq!(with_alpha("#ff0000", 1.0), "#ff0000");
        assert_eq!(with_alpha("#ff0000", 0.0), "#ff000000");
    }

    #[test]
    fn adding_a_colour_turns_two_colours_into_stops_then_splits_the_widest_gap() {
        let two = ShapeGradient {
            end: "#0000FF".to_owned(),
            ..ShapeGradient::default()
        };
        let three = with_stop_added(&two, "#FF0000");
        let at = |gradient: &ShapeGradient| -> Vec<(f64, String)> {
            gradient
                .stops
                .iter()
                .map(|stop| (stop.at, stop.color.clone()))
                .collect()
        };
        assert_eq!(
            at(&three),
            vec![
                (0.0, "#FF0000".to_owned()),
                (0.5, "#0000FF".to_owned()),
                (1.0, "#0000FF".to_owned()),
            ]
        );
        let four = with_stop_added(&three, "#FF0000");
        assert_eq!(at(&four)[1], (0.25, "#FF0000".to_owned()));
        assert_eq!(four.stops.len(), 4);
    }
}
