//! The drawn backgrounds in the inspector's Canvas section: a switch between
//! a color and the designs, then the designs a section at a time.

use cutlass_i18n::t;
use egui::{Color32, Rect, Sense, Ui, Vec2};

use crate::shell::Shell;
use crate::ui;

use super::inspector::{CATALOG_GAP, CATALOG_TILE, InspectorState, none_tile, send, tile_frame};

/// Which side of the switch is shown, among the state's chips.
const SIDE: &str = "canvas-side";
/// Which section of designs is shown, among the state's chips.
const GROUP: &str = "canvas-group";
/// A tile's picture, in pixels a side: two for each point.
const TILE_PIXELS: u32 = (CATALOG_TILE * 2.0) as u32;

/// The Color and Designs switch, and whether Designs is picked. It opens on
/// the one the clip has.
pub(super) fn designs_shown(ui: &mut Ui, state: &mut InspectorState, drawn: bool) -> bool {
    let side = state.chips.entry(SIDE).or_insert(usize::from(drawn));
    ui::Segmented::show(ui, |ui| {
        let sides = [
            t!("inspector-backdrop-color"),
            t!("inspector-backdrop-designs"),
        ];
        for (index, name) in sides.into_iter().enumerate() {
            if ui.add(ui::Choice::new(*side == index, name)).clicked() {
                *side = index;
            }
        }
    });
    let designs = *side == 1;
    ui.add_space(8.0);
    designs
}

/// The sections as chips, then the picked section's designs, `worn`
/// outlined. A click puts a design behind the clip, and None takes it off.
pub(super) fn designs(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    worn: Option<&str>,
) {
    let presets = cutlass_backgrounds::presets();
    let groups = groups();
    let start = presets
        .iter()
        .find(|preset| Some(preset.name.as_str()) == worn)
        .and_then(|preset| groups.iter().position(|group| *group == preset.group))
        .unwrap_or(0);
    let shown = state.chips.entry(GROUP).or_insert(start);
    // i18n: not shown: the scroll area's own id.
    ui::Scroll::horizontal("canvas designs")
        .without_bar()
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                for (index, group) in groups.iter().enumerate() {
                    let chip = ui::Button::new(*group)
                        .on(*shown == index)
                        .text_size(12.0)
                        .radius(12);
                    if ui.add(chip).clicked() {
                        *shown = index;
                    }
                }
            });
        });
    let group = groups.get(*shown).copied().unwrap_or_default();
    ui.add_space(8.0);
    let mut picked = None;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::splat(CATALOG_GAP);
        if none_tile(ui, worn.is_none()).clicked() && worn.is_some() {
            picked = Some(None);
        }
        for preset in presets.iter().filter(|preset| preset.group == group) {
            let on = worn == Some(preset.name.as_str());
            if design_tile(ui, state, preset, on).clicked() && !on {
                picked = Some(Some(preset.name.as_str()));
            }
        }
    });
    match picked {
        Some(Some(name)) => send(shell, |shell| shell.set_letterbox_design(name)),
        Some(None) => send(shell, |shell| shell.set_letterbox("")),
        None => {}
    }
}

/// The designs' sections, in the order the list has them.
fn groups() -> Vec<&'static str> {
    let mut groups: Vec<&str> = Vec::new();
    for preset in cutlass_backgrounds::presets() {
        if !groups.contains(&preset.group.as_str()) {
            groups.push(&preset.group);
        }
    }
    groups
}

/// A design's tile, drawn the first time it is seen and kept.
fn design_tile(
    ui: &mut Ui,
    state: &mut InspectorState,
    preset: &cutlass_backgrounds::Preset,
    on: bool,
) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(CATALOG_TILE), Sense::click());
    let response = response.on_hover_text(&preset.name);
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, &preset.name));
    // i18n: not shown: what the tile's picture is kept under.
    let key = format!("background {}", preset.name);
    if !state.tiles.contains_key(&key) && ui.is_rect_visible(rect) {
        let rgba = cutlass_backgrounds::draw(&preset.pattern, TILE_PIXELS, TILE_PIXELS);
        let side = TILE_PIXELS as usize;
        let image = egui::ColorImage::from_rgba_unmultiplied([side, side], &rgba);
        let texture = ui
            .ctx()
            .load_texture(key.clone(), image, egui::TextureOptions::LINEAR);
        state.tiles.insert(key.clone(), texture);
    }
    tile_frame(ui, rect, &response, on);
    if let Some(texture) = state.tiles.get(&key) {
        // Inside the ring a worn tile has.
        let inner = rect.shrink(if on { 4.0 } else { 0.0 });
        egui::Image::new((texture.id(), inner.size()))
            .corner_radius(if on { 3 } else { 6 })
            .tint(Color32::WHITE)
            .uv(Rect::from_min_max(
                egui::pos2(0.0, 0.0),
                egui::pos2(1.0, 1.0),
            ))
            .paint_at(ui, inner);
    }
    response
}
