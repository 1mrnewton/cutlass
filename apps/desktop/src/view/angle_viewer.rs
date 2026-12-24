//! The angle viewer beside the program picture: one cell a camera, with its
//! number and name, a border on the one the program shows and a mark on the
//! one it sounds like. A press on a cell switches to it.

use cutlass_i18n::t;
use egui::{
    Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, Vec2,
};

use crate::shell::Shell;
use crate::shell::angle_viewer::{AngleCell, AngleWallView};
use crate::{icons, tokens};

/// Between the viewer and the program picture.
const BESIDE: f32 = 12.0;
/// Between two cells.
const BETWEEN: f32 = 4.0;
/// The line under the cells that turns the pages.
const PAGES: f32 = 32.0;
const LABEL: f32 = 20.0;
const CORNER: CornerRadius = CornerRadius::same(4);
/// A cell narrower than this has its number alone, and its name in the hint.
const NAMED: f32 = 64.0;

/// Where the name of the cell `rect` starts.
fn label_top(rect: Rect) -> f32 {
    rect.bottom()
        - LABEL
        - if rect.height() < 2.0 * LABEL {
            1.0
        } else {
            4.0
        }
}

/// `frame` as the viewer's half and the program picture's.
pub(super) fn split(frame: Rect) -> (Rect, Rect) {
    let middle = frame.center().x;
    let left = Rect::from_min_max(
        frame.min,
        Pos2::new((middle - BESIDE / 2.0).max(frame.min.x), frame.max.y),
    );
    let right = Rect::from_min_max(
        Pos2::new((middle + BESIDE / 2.0).min(frame.max.x), frame.min.y),
        frame.max,
    );
    (left, right)
}

/// The viewer in `area`.
pub(super) fn show(shell: &mut Shell, ui: &mut Ui, area: Rect) {
    if area.width() < 1.0 || area.height() < 1.0 {
        return;
    }
    let Some(wall) = shell.angle_wall() else {
        line(ui, area, t!("multicam-viewer-empty"));
        return;
    };
    let room = if wall.pages > 1 {
        let line = Rect::from_min_max(Pos2::new(area.min.x, area.max.y - PAGES), area.max);
        pages(shell, ui, &wall, line);
        Rect::from_min_max(
            area.min,
            Pos2::new(area.max.x, (area.max.y - PAGES).max(area.min.y)),
        )
    } else {
        area
    };
    let places = places(&wall, room);
    for (place, (cell, rect)) in wall.cells.iter().zip(&places).enumerate() {
        picture(ui, &wall, place, cell, *rect);
    }
    let mut switch = None;
    let mut hear = None;
    for (cell, rect) in wall.cells.iter().zip(&places) {
        let response = ui.interact(
            *rect,
            ui.scope_id().with(("angle-cell", cell.id.as_str())),
            Sense::click(),
        );
        response.widget_info(|| {
            egui::WidgetInfo::selected(egui::Role::Button, true, cell.live, said(cell))
        });
        mark(ui, cell, *rect, wall.playing, response.hovered());
        // A cut lands on the moment of the press, not of letting go. A
        // screen reader's click has no press of its own.
        let (pressed, released, alt) = ui.input(|input| {
            (
                input.pointer.primary_pressed(),
                input.pointer.primary_released(),
                input.modifiers.alt,
            )
        });
        if (pressed && response.is_pointer_button_down_on()) || (response.clicked() && !released) {
            if alt {
                hear = Some(cell.id.clone());
            } else {
                switch = Some(cell.id.clone());
            }
        }
        response
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .on_hover_text(tip(shell, cell));
    }
    if let Some(angle) = hear {
        super::inspector::send(shell, |shell| shell.hear_angle(&angle));
    }
    if let Some(angle) = switch {
        super::inspector::send(shell, |shell| shell.show_angle(&angle));
    }
}

/// Where each cell goes: the wall as large as `room` lets it be, in the
/// middle.
fn places(wall: &AngleWallView, room: Rect) -> Vec<Rect> {
    let size = Vec2::new(wall.size[0].max(1.0), wall.size[1].max(1.0));
    let scale = (room.width() / size.x).min(room.height() / size.y);
    let whole = Rect::from_center_size(room.center(), size * scale);
    #[allow(clippy::cast_precision_loss)]
    let grid = Vec2::new(wall.columns.max(1) as f32, wall.rows.max(1) as f32);
    let cell = whole.size() / grid;
    (0..wall.cells.len())
        .map(|place| {
            #[allow(clippy::cast_precision_loss)]
            let at = Vec2::new(
                (place % wall.columns.max(1)) as f32,
                (place / wall.columns.max(1)) as f32,
            );
            Rect::from_min_size(whole.min + at * cell, cell).shrink(BETWEEN / 2.0)
        })
        .collect()
}

/// The picture of one cell, or why it has none.
fn picture(ui: &Ui, wall: &AngleWallView, place: usize, cell: &AngleCell, rect: Rect) {
    let painter = ui.painter().with_clip_rect(rect.intersect(ui.clip_rect()));
    painter.rect_filled(rect, CORNER, Color32::BLACK);
    let words = if let Some(trouble) = cell.trouble {
        Some(trouble.short())
    } else if cell.key.is_none() {
        Some(t!("multicam-cell-sound-only"))
    } else if !cell.running {
        Some(t!("multicam-cell-no-picture"))
    } else {
        None
    };
    if let Some(words) = words {
        // Above the name. A cell too small for both has only the name.
        let room = Rect::from_min_max(rect.min, Pos2::new(rect.max.x, label_top(rect)));
        let ink = if cell.trouble.is_some() {
            tokens::METER_LOUD
        } else {
            tokens::MUTED
        };
        let words = painter.layout_no_wrap(words.to_owned(), FontId::proportional(12.0), ink);
        if words.size().x <= room.width() && words.size().y <= room.height() {
            painter.galley(room.center() - words.size() / 2.0, words, ink);
        }
        return;
    }
    let Some(texture) = wall.texture else {
        return;
    };
    #[allow(clippy::cast_precision_loss)]
    let (step, at) = (
        Vec2::new(
            1.0 / wall.columns.max(1) as f32,
            1.0 / wall.rows.max(1) as f32,
        ),
        Vec2::new(
            (place % wall.columns.max(1)) as f32,
            (place / wall.columns.max(1)) as f32,
        ),
    );
    let part = Rect::from_min_size(Pos2::ZERO + at * step, step);
    painter.add(
        egui::epaint::RectShape::filled(rect, CORNER, Color32::WHITE).with_texture(texture, part),
    );
}

/// The cell's number and name, the sound mark and the border.
fn mark(ui: &Ui, cell: &AngleCell, rect: Rect, playing: bool, hovered: bool) {
    let painter = ui.painter().with_clip_rect(rect.intersect(ui.clip_rect()));
    let named = match cell.key {
        Some(key) if rect.width() < NAMED => key.to_string(),
        Some(key) => format!("{key}  {}", cell.name),
        None => cell.name.clone(),
    };
    let sound = if cell.heard { LABEL } else { 0.0 };
    let mut words =
        egui::text::LayoutJob::simple_singleline(named, FontId::proportional(11.5), Color32::WHITE);
    words.wrap =
        egui::text::TextWrapping::truncate_at_width((rect.width() - 20.0 - sound).max(0.0));
    let words = painter.layout_job(words);
    let label = Rect::from_min_size(
        Pos2::new(rect.left() + 4.0, label_top(rect)),
        Vec2::new(words.size().x + 12.0 + sound, LABEL),
    );
    painter.rect_filled(label, CORNER, Color32::from_black_alpha(170));
    painter.galley(
        Pos2::new(label.left() + 6.0, label.center().y - words.size().y / 2.0),
        words,
        Color32::WHITE,
    );
    if cell.heard {
        let icon = Rect::from_center_size(
            Pos2::new(label.right() - LABEL / 2.0, label.center().y),
            Vec2::splat(13.0),
        );
        let _ = icons::paint(&painter, icon, "volume", tokens::ACCENT);
    }
    let border = if cell.live {
        // Not under the playhead, it is only what the clip shows nearest.
        let color = if playing {
            tokens::ACCENT
        } else {
            tokens::MUTED
        };
        Stroke::new(3.0, color)
    } else if hovered {
        Stroke::new(1.0, tokens::TEXT)
    } else {
        return;
    };
    painter.rect_stroke(rect, CORNER, border, StrokeKind::Inside);
}

/// What a screen reader says of the cell.
fn said(cell: &AngleCell) -> String {
    let name = cell.name.as_str();
    let trouble = cell.trouble.map(|trouble| trouble.short().to_lowercase());
    match (cell.key, cell.heard, trouble) {
        (Some(key), false, None) => t!("multicam-cell", number = key, name = name),
        (Some(key), true, None) => t!("multicam-cell-heard", number = key, name = name),
        (Some(key), false, Some(trouble)) => t!(
            "multicam-cell-trouble",
            number = key,
            name = name,
            trouble = trouble
        ),
        (Some(key), true, Some(trouble)) => t!(
            "multicam-cell-heard-trouble",
            number = key,
            name = name,
            trouble = trouble
        ),
        (None, false, None) => t!("multicam-recorder", name = name),
        (None, true, None) => t!("multicam-recorder-heard", name = name),
        (None, false, Some(trouble)) => {
            t!("multicam-recorder-trouble", name = name, trouble = trouble)
        }
        (None, true, Some(trouble)) => t!(
            "multicam-recorder-heard-trouble",
            name = name,
            trouble = trouble
        ),
    }
}

fn tip(shell: &Shell, cell: &AngleCell) -> String {
    if let Some(trouble) = cell.trouble {
        return trouble.help(&cell.name);
    }
    let hold = if cfg!(target_os = "macos") {
        // i18n: not shown: a key's name, the same in every language.
        "Option"
    } else {
        // i18n: not shown: a key's name, the same in every language.
        "Alt"
    };
    let name = cell.name.as_str();
    let Some(key) = cell.key else {
        return t!("multicam-recorder-tip", hold = hold, name = name);
    };
    let keys = cutlass_settings::keys_words(
        shell.settings().keys_for(&format!("angle_{key}")),
        cfg!(target_os = "macos"),
    );
    if keys.is_empty() {
        t!("multicam-cell-tip", name = name, hold = hold)
    } else {
        t!(
            "multicam-cell-tip-keys",
            keys = keys,
            name = name,
            hold = hold
        )
    }
}

/// The page on show and the way to the others.
fn pages(shell: &mut Shell, ui: &mut Ui, wall: &AngleWallView, rect: Rect) {
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        t!("multicam-pages", page = wall.page + 1, pages = wall.pages),
        FontId::proportional(12.0),
        tokens::MUTED,
    );
    for (step, turn, name) in [
        (-1.0, "<", t!("multicam-pages-previous")),
        (1.0, ">", t!("multicam-pages-more")),
    ] {
        let next = if step < 0.0 {
            wall.page.checked_sub(1)
        } else {
            Some(wall.page + 1).filter(|page| *page < wall.pages)
        };
        let button = Rect::from_center_size(
            Pos2::new(rect.center().x + step * 64.0, rect.center().y),
            Vec2::splat(24.0),
        );
        let response = ui.interact(button, ui.scope_id().with(name), Sense::click());
        response
            .widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, next.is_some(), name));
        let ink = if next.is_some() {
            tokens::TEXT
        } else {
            tokens::MUTED.gamma_multiply(0.4)
        };
        ui.painter().text(
            button.center(),
            Align2::CENTER_CENTER,
            turn,
            FontId::proportional(14.0),
            ink,
        );
        if response.clicked()
            && let Some(page) = next
        {
            shell.set_angle_page(page);
        }
        response.on_hover_text(name);
    }
}

fn line(ui: &Ui, area: Rect, words: &str) {
    let painter = ui.painter();
    let galley = painter.layout(
        words.to_owned(),
        FontId::proportional(12.0),
        tokens::MUTED,
        (area.width() - 16.0).max(0.0),
    );
    painter.galley(area.center() - galley.size() / 2.0, galley, tokens::MUTED);
}

/// The transport's button for the viewer.
pub(super) fn button(shell: &mut Shell, ui: &Ui, rect: Rect) {
    let on = shell.angle_viewer_showing();
    let tip = if on {
        t!("multicam-round-close")
    } else {
        t!("multicam-round-open")
    };
    let response = super::round_button(ui, rect, "angle-viewer", tip, on);
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tip));
    if response.clicked() {
        super::inspector::send(shell, Shell::toggle_angle_viewer);
    }
    for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let cell = Rect::from_center_size(
            rect.center() + Vec2::new(x * 4.0, y * 3.25),
            Vec2::new(6.0, 4.5),
        );
        ui.painter()
            .rect_filled(cell, CornerRadius::same(1), tokens::MUTED);
    }
}

#[cfg(test)]
mod tests;
