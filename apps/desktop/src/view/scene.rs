//! The scene map: a small top view in the preview's corner while the
//! playhead is on clips in 3D or a camera. Each clip in 3D is a line at its
//! depth and turn, the canvas plane a faint line, and the camera a dot with
//! what it sees. A press picks a clip or the camera; a drag moves it across
//! and in depth, one undo step. A click on the title folds the map away.
//! It hides while playing.

use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, Ui, Vec2};

use crate::shell::Shell;
use crate::tokens;

/// The map's size and its gap from the preview frame's corner.
const MAP_SIZE: Vec2 = Vec2::new(220.0, 160.0);
const MAP_GAP: f32 = 12.0;
/// The room left round the scene inside the map, and above it for the
/// title.
const MAP_MARGIN: f32 = 14.0;
const MAP_TITLE: f32 = 18.0;
/// How near, in screen points, a press has to land to pick.
const PICK_REACH: f32 = 8.0;

/// How the map is laid over the scene: the scene point at the middle and
/// screen points per half canvas width. Held still while a drag goes on, so
/// the scene does not slide under the pointer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct MapFit {
    middle: [f64; 2],
    scale: f32,
}

impl MapFit {
    pub(super) fn of(bounds: [[f64; 2]; 2], room: Rect) -> Self {
        let [low, high] = bounds;
        let span = [(high[0] - low[0]).max(0.5), (high[1] - low[1]).max(0.5)];
        let scale = (f64::from(room.width()) / span[0]).min(f64::from(room.height()) / span[1]);
        Self {
            middle: [(low[0] + high[0]) / 2.0, (low[1] + high[1]) / 2.0],
            scale: scale as f32,
        }
    }

    /// Toward the viewer is down the map.
    pub(super) fn screen(self, room: Rect, point: [f64; 2]) -> Pos2 {
        room.center()
            + Vec2::new(
                (point[0] - self.middle[0]) as f32,
                (point[1] - self.middle[1]) as f32,
            ) * self.scale
    }

    fn scene(self, room: Rect, pos: Pos2) -> [f64; 2] {
        let offset = (pos - room.center()) / self.scale.max(1e-6);
        [
            self.middle[0] + f64::from(offset.x),
            self.middle[1] + f64::from(offset.y),
        ]
    }
}

/// A drag on the map: what moves, where it stood, where the press was,
/// and the fit it began with.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct SceneDrag {
    segment_id: cutlass_model::SegmentId,
    start: [f64; 2],
    press: Pos2,
    fit: MapFit,
}

/// The map's state between frames.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct SceneMapState {
    /// Folded to its title.
    pub(super) shut: bool,
    pub(super) drag: Option<SceneDrag>,
}

/// Draw the map in `frame`'s bottom left corner and take its presses.
pub(super) fn scene_layer(shell: &mut Shell, ui: &mut Ui, state: &mut SceneMapState, frame: Rect) {
    let map = match shell.scene_map() {
        Some(map) if !shell.playing() => map,
        _ => {
            state.drag = None;
            return;
        }
    };
    let size = if state.shut {
        Vec2::new(96.0, MAP_TITLE + 8.0)
    } else {
        MAP_SIZE
    };
    let rect = Rect::from_min_size(
        Pos2::new(frame.left() + MAP_GAP, frame.bottom() - MAP_GAP - size.y),
        size,
    );
    if rect.width() > frame.width() || rect.height() > frame.height() {
        return;
    }
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, CornerRadius::same(8), Color32::from_black_alpha(190));
    let title = Rect::from_min_size(rect.min, Vec2::new(rect.width(), MAP_TITLE + 6.0));
    let fold = ui.interact(title, ui.scope_id().with("scene-map-title"), Sense::click());
    fold.widget_info(|| {
        egui::WidgetInfo::selected(egui::Role::Button, true, !state.shut, "Top view")
    });
    painter.text(
        rect.min + Vec2::new(10.0, 6.0),
        Align2::LEFT_TOP,
        if state.shut {
            "Top view ▸"
        } else {
            "Top view"
        },
        FontId::proportional(11.0),
        tokens::MUTED,
    );
    if fold.clicked() {
        state.shut = !state.shut;
        state.drag = None;
    }
    if state.shut {
        return;
    }
    let room = open_room(frame);
    let fit = state
        .drag
        .as_ref()
        .map_or_else(|| MapFit::of(map.bounds(), room), |drag| drag.fit);
    let response = ui.interact(
        room.expand(MAP_MARGIN * 0.5),
        ui.scope_id().with("scene-map"),
        Sense::click_and_drag(),
    );
    let reach = f64::from(PICK_REACH / fit.scale.max(1e-6));
    let picked = |pos: Pos2| map.pick(fit.scene(room, pos), reach);
    let id_of = |item: cutlass_editor::MapItem| match item {
        cutlass_editor::MapItem::Card(id) | cutlass_editor::MapItem::Camera(id) => id,
    };
    if response.drag_started() {
        let press = ui
            .input(|input| input.pointer.press_origin())
            .or(response.interact_pointer_pos());
        state.drag = press.and_then(|press| {
            let segment_id = id_of(picked(press)?);
            let start = shell.space_place(&segment_id)?;
            Some(SceneDrag {
                segment_id,
                start,
                press,
                fit,
            })
        });
    }
    if let (Some(drag), Some(pos)) = (&state.drag, response.interact_pointer_pos())
        && response.dragged()
    {
        let moved = (pos - drag.press) / drag.fit.scale.max(1e-6);
        let x = drag.start[0] + f64::from(moved.x);
        let z = drag.start[1] + f64::from(moved.y);
        let segment_id = drag.segment_id.clone();
        super::inspector::send(shell, |shell| shell.place_in_space(&segment_id, x, z));
    }
    if response.drag_stopped() {
        state.drag = None;
    }
    if response.clicked()
        && let Some(item) = response.interact_pointer_pos().and_then(picked)
    {
        shell.select(Some(id_of(item)));
    }
    if let Some(pos) = response.hover_pos()
        && picked(pos).is_some()
    {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
    }
    paint_map(shell, &painter, &map, fit, room);
}

/// Where the open map in `frame` draws the scene.
pub(super) fn open_room(frame: Rect) -> Rect {
    map_room(Rect::from_min_size(
        Pos2::new(
            frame.left() + MAP_GAP,
            frame.bottom() - MAP_GAP - MAP_SIZE.y,
        ),
        MAP_SIZE,
    ))
}

/// The part of the map `rect` the scene is drawn in.
fn map_room(rect: Rect) -> Rect {
    Rect::from_min_max(
        rect.min + Vec2::new(MAP_MARGIN, MAP_TITLE + MAP_MARGIN),
        rect.max - Vec2::splat(MAP_MARGIN),
    )
}

fn paint_map(
    shell: &Shell,
    painter: &egui::Painter,
    map: &cutlass_editor::SceneMap,
    fit: MapFit,
    room: Rect,
) {
    let at = |point: [f64; 2]| fit.screen(room, point);
    // The canvas plane, where the default camera sees the picture 1:1.
    painter.line_segment(
        [at([-1.0, 0.0]), at([1.0, 0.0])],
        Stroke::new(1.0, tokens::FAINT),
    );
    // What the camera sees: a wedge out past the farthest card.
    let camera = &map.camera;
    let reach = map
        .cards
        .iter()
        .flat_map(|card| card.ends)
        .chain([[-1.0, 0.0], [1.0, 0.0]])
        .map(|point| (point[0] - camera.at[0]).hypot(point[1] - camera.at[1]))
        .fold(0.0_f64, f64::max)
        * 1.2;
    let edge = |sign: f64| {
        let (sin, cos) = (sign * camera.half_view).to_radians().sin_cos();
        let [lx, lz] = camera.look;
        // The look turned by the half view, either way.
        let ray = [lx * cos - lz * sin, lx * sin + lz * cos];
        at([camera.at[0] + ray[0] * reach, camera.at[1] + ray[1] * reach])
    };
    let eye = at(camera.at);
    painter.add(egui::Shape::convex_polygon(
        vec![eye, edge(-1.0), edge(1.0)],
        Color32::from_white_alpha(14),
        Stroke::NONE,
    ));
    for sign in [-1.0, 1.0] {
        painter.line_segment([eye, edge(sign)], Stroke::new(1.0, tokens::MUTED));
    }
    let selected = shell.selected();
    for card in &map.cards {
        let color = if selected == Some(&card.segment_id) {
            tokens::EXPORT
        } else {
            tokens::TEXT
        };
        painter.line_segment(
            [at(card.ends[0]), at(card.ends[1])],
            Stroke::new(3.0, color),
        );
    }
    let lit = camera.segment_id.is_some() && camera.segment_id.as_ref() == selected;
    let color = if lit { tokens::EXPORT } else { tokens::TEXT };
    if camera.segment_id.is_some() {
        painter.circle_filled(eye, 5.0, color);
    } else {
        // The default camera: where the picture is seen from, not a clip.
        painter.circle_stroke(eye, 4.0, Stroke::new(1.5, tokens::MUTED));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fit_holds_the_scene_and_turns_back() {
        let room = Rect::from_min_size(Pos2::new(10.0, 20.0), Vec2::new(200.0, 100.0));
        let fit = MapFit::of([[-1.0, -0.5], [1.0, 2.5]], room);
        // Three half widths deep fit the 100 points high.
        assert!((fit.scale - 100.0 / 3.0).abs() < 1e-4);
        for point in [[-1.0, -0.5], [1.0, 2.5], [0.25, 1.0]] {
            let pos = fit.screen(room, point);
            assert!(room.expand(0.01).contains(pos), "{pos:?}");
            let back = fit.scene(room, pos);
            assert!((back[0] - point[0]).abs() < 1e-4 && (back[1] - point[1]).abs() < 1e-4);
        }
        // Nearer the viewer is lower on the map.
        assert!(fit.screen(room, [0.0, 2.0]).y > fit.screen(room, [0.0, 0.0]).y);
    }
}
