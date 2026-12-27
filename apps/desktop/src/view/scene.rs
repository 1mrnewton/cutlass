//! The scene map: a small view of the scene in the preview's corner while
//! the playhead is on clips in 3D or a camera, from above (Top) or from the
//! side (Side). Each clip in 3D is a line at its depth and turn (from the
//! side, its height and tilt), the canvas plane a faint line, and the camera
//! a dot with what it sees, a dashed line across it at the depth it keeps
//! sharp when it has a blur. A press picks a clip or the camera; a drag moves
//! it across (from the side, up) and in depth, one undo step. A pinch, or
//! the wheel with Cmd (Ctrl off a Mac), zooms the map about the pointer, so
//! a crowded scene can be read and dragged finely; a plain scroll pans it
//! and a double-click fits it to the scene again. The tabs switch the view;
//! the arrow folds the map away. It hides while playing.

use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, Ui, Vec2};

use cutlass_editor::MapView;
use cutlass_i18n::t;

use crate::shell::Shell;
use crate::tokens;

/// The map's size on a preview this wide or wider, and its gap from the
/// preview frame's corner. On a narrower preview it shrinks with it, to
/// no less than [`MAP_LEAST`] of that.
const MAP_SIZE: Vec2 = Vec2::new(220.0, 160.0);
const MAP_FULL_AT: f32 = 1_000.0;
const MAP_LEAST: f32 = 0.6;
/// Below this preview width the map starts folded, until it is opened or
/// folded by hand.
const MAP_FOLD_BELOW: f32 = 400.0;

/// The open map's size on a preview frame this wide: a share of it, so a
/// small preview keeps most of its picture.
fn map_size(frame: Rect) -> Vec2 {
    MAP_SIZE * (frame.width() / MAP_FULL_AT).clamp(MAP_LEAST, 1.0)
}
const MAP_GAP: f32 = 12.0;
/// The room left round the scene inside the map, and above it for the
/// title.
const MAP_MARGIN: f32 = 14.0;
const MAP_TITLE: f32 = 18.0;
/// How near, in screen points, a press has to land to pick.
const PICK_REACH: f32 = 8.0;
/// How much larger the scene may come to be drawn before the map refits
/// to it. Below that the map keeps its scale, so scrubbing a camera move
/// does not zoom it in and out.
const REFIT: f32 = 1.6;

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

    /// This fit `factor` times larger about screen point `pos`, the scene
    /// point there kept under it, its scale held between `least` and
    /// `most`.
    pub(super) fn zoomed(self, room: Rect, pos: Pos2, factor: f32, least: f32, most: f32) -> Self {
        let under = self.scene(room, pos);
        let scale = (self.scale * factor).clamp(least, most.max(least));
        let offset = (pos - room.center()) / scale.max(1e-6);
        Self {
            middle: [
                under[0] - f64::from(offset.x),
                under[1] - f64::from(offset.y),
            ],
            scale,
        }
    }

    /// This fit with the scene moved `by` screen points.
    pub(super) fn panned(self, by: Vec2) -> Self {
        let by = by / self.scale.max(1e-6);
        Self {
            middle: [
                self.middle[0] - f64::from(by.x),
                self.middle[1] - f64::from(by.y),
            ],
            scale: self.scale,
        }
    }

    pub(super) fn scene(self, room: Rect, pos: Pos2) -> [f64; 2] {
        let offset = (pos - room.center()) / self.scale.max(1e-6);
        [
            self.middle[0] + f64::from(offset.x),
            self.middle[1] + f64::from(offset.y),
        ]
    }
}

/// A drag on the map: what moves, where it has been taken so far, where
/// the pointer was last, and the fit it began with.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct SceneDrag {
    segment_id: cutlass_model::SegmentId,
    point: [f64; 2],
    last: Pos2,
    fit: MapFit,
}

/// How much of the pointer's travel a drag with Shift held moves things.
const FINE: f64 = 0.2;

impl SceneDrag {
    /// Follow the pointer to `pos`: what it moved since last, over the
    /// fit's scale, and a fifth of that with `fine` (Shift held). Each step
    /// adds to the last, so Shift can be pressed or let go mid-drag without
    /// a jump. Where the item is taken now.
    fn follow(&mut self, pos: Pos2, fine: bool) -> [f64; 2] {
        let moved = (pos - self.last) / self.fit.scale.max(1e-6);
        let share = if fine { FINE } else { 1.0 };
        self.point[0] += f64::from(moved.x) * share;
        self.point[1] += f64::from(moved.y) * share;
        self.last = pos;
        self.point
    }
}

/// The fit the map drew with last: for which view and room.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ShownFit {
    view: MapView,
    room: Rect,
    pub(super) fit: MapFit,
}

/// The map's state between frames.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct SceneMapState {
    /// Folded to its tabs.
    pub(super) shut: bool,
    /// Folded or opened by hand; until then a small preview folds it.
    pub(super) chosen: bool,
    /// From above or from the side.
    pub(super) view: MapView,
    pub(super) drag: Option<SceneDrag>,
    /// The fit drawn with last, kept while the scene still fits it well.
    pub(super) shown: Option<ShownFit>,
    /// The fit a pinch, Cmd wheel or scroll set, for its view and room,
    /// until a double-click fits the scene again.
    pub(super) zoom: Option<ShownFit>,
    /// Where the open map was drawn last, so the preview leaves the wheel
    /// over it to the map.
    pub(super) drawn: Option<Rect>,
}

impl SceneMapState {
    /// Whether `pos` is over the open map as it was drawn last.
    pub(super) fn covers(&self, pos: Pos2) -> bool {
        self.drawn.is_some_and(|rect| rect.contains(pos))
    }
}

/// How far a zoom may take the map from the fit of the whole scene: half
/// as large, or sixteen times larger.
const ZOOM_OUT: f32 = 0.5;
const ZOOM_IN: f32 = 16.0;

/// The fit for `bounds` in `room`: the one drawn with last, `shown`, while
/// it is for the same view and room, holds all of `bounds`, and draws them
/// no smaller than [`REFIT`] times less than a fresh fit would; else a
/// fresh one.
pub(super) fn steady_fit(
    shown: Option<ShownFit>,
    view: MapView,
    room: Rect,
    bounds: [[f64; 2]; 2],
) -> MapFit {
    let fresh = MapFit::of(bounds, room);
    let Some(shown) = shown.filter(|shown| shown.view == view && shown.room == room) else {
        return fresh;
    };
    let [low, high] = bounds;
    let edge = room.expand(0.5);
    let holds = [low, high, [low[0], high[1]], [high[0], low[1]]]
        .into_iter()
        .all(|corner| edge.contains(shown.fit.screen(room, corner)));
    if holds && fresh.scale <= shown.fit.scale * REFIT {
        shown.fit
    } else {
        fresh
    }
}

/// The tabs' names, what a screen reader calls them, and the views they
/// show.
fn tabs() -> [(&'static str, &'static str, MapView); 2] {
    [
        (
            t!("viewer-scene-top"),
            t!("viewer-scene-top-view"),
            MapView::Top,
        ),
        (
            t!("viewer-scene-side"),
            t!("viewer-scene-side-view"),
            MapView::Side,
        ),
    ]
}

/// Draw the map in `frame`'s bottom left corner and take its presses.
pub(super) fn scene_layer(shell: &mut Shell, ui: &mut Ui, state: &mut SceneMapState, frame: Rect) {
    state.drawn = None;
    let map = match shell.scene_map(state.view) {
        Some(map) if !shell.playing() => map,
        _ => {
            state.drag = None;
            return;
        }
    };
    if !state.chosen {
        state.shut = frame.width() < MAP_FOLD_BELOW;
    }
    let size = if state.shut {
        Vec2::new(112.0, MAP_TITLE + 8.0)
    } else {
        map_size(frame)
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
    if title_row(ui, &painter, state, rect) {
        state.drag = None;
    }
    if state.shut {
        return;
    }
    state.drawn = Some(rect);
    let view = state.view;
    let room = open_room(frame);
    let whole = steady_fit(state.shown, view, room, map.framed());
    let zoom = state
        .zoom
        .filter(|zoom| zoom.view == view && zoom.room == room)
        .map(|zoom| zoom.fit);
    let mut fit = state
        .drag
        .as_ref()
        .map_or_else(|| zoom.unwrap_or(whole), |drag| drag.fit);
    // A pinch or Cmd wheel zooms about the pointer, a scroll pans; not
    // while a drag holds the fit still.
    if state.drag.is_none()
        && let Some(pos) = ui
            .input(|input| input.pointer.hover_pos())
            .filter(|pos| rect.contains(*pos))
        && let Some(moved) = wheel_fit(ui, fit, room, pos, whole.scale)
    {
        fit = moved;
        state.zoom = Some(ShownFit { view, room, fit });
    }
    // The fit of the whole scene, kept steady, is what is left behind.
    state.shown = Some(ShownFit {
        view,
        room,
        fit: if state.zoom.is_some() { whole } else { fit },
    });
    let eye = Eye::of(&map, fit, room);
    let response = ui.interact(
        room.expand(MAP_MARGIN * 0.5),
        ui.scope_id().with("scene-map"),
        Sense::CLICK | Sense::DRAG,
    );
    let reach = f64::from(PICK_REACH / fit.scale.max(1e-6));
    // A camera pinned at the edge is picked where it is drawn.
    let picked = |pos: Pos2| match (&map.camera.segment_id, eye.pinned) {
        (Some(id), true) if pos.distance(eye.drawn) <= PICK_REACH => {
            Some(cutlass_editor::MapItem::Camera(id.clone()))
        }
        _ => map.pick(fit.scene(room, pos), reach),
    };
    let id_of = |item: cutlass_editor::MapItem| match item {
        cutlass_editor::MapItem::Card(id) | cutlass_editor::MapItem::Camera(id) => id,
    };
    if response.drag_started() {
        let press = ui
            .input(|input| input.pointer.press_origin())
            .or(response.interact_pointer_pos());
        state.drag = press.and_then(|press| {
            let segment_id = id_of(picked(press)?);
            let point = shell.scene_place(&segment_id, view)?;
            Some(SceneDrag {
                segment_id,
                point,
                last: press,
                fit,
            })
        });
    }
    if let (Some(drag), Some(pos)) = (&mut state.drag, response.interact_pointer_pos())
        && response.dragged()
    {
        let fine = ui.input(|input| input.modifiers.shift);
        let point = drag.follow(pos, fine);
        let segment_id = drag.segment_id.clone();
        super::inspector::send(shell, |shell| {
            shell.place_in_scene(&segment_id, view, point)
        });
    }
    if response.drag_stopped() {
        state.drag = None;
    }
    if response.clicked()
        && let Some(item) = response.interact_pointer_pos().and_then(picked)
    {
        shell.select(Some(id_of(item)));
    }
    if response.double_clicked() && response.interact_pointer_pos().and_then(picked).is_none() {
        state.zoom = None;
    }
    if let Some(pos) = response.hover_pos()
        && picked(pos).is_some()
    {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
        response.on_hover_text(t!("viewer-scene-move-tip"));
    } else if response.hovered() {
        response.on_hover_text(t!("viewer-scene-zoom-tip"));
    }
    paint_map(shell, &painter, &map, fit, room, eye);
}

/// `fit` moved by this frame's wheel over the map at `pos`: a pinch, or the
/// wheel with Cmd (Ctrl off a Mac, or on one, where it is still a scroll),
/// zooms about `pos`, between [`ZOOM_OUT`] and [`ZOOM_IN`] times `whole`'s
/// scale; a plain scroll pans. `None` when the wheel did not move.
fn wheel_fit(ui: &Ui, fit: MapFit, room: Rect, pos: Pos2, whole: f32) -> Option<MapFit> {
    let (pinch, scroll, modifier) = ui.input(|input| {
        (
            input.zoom_delta(),
            input.smooth_scroll_delta,
            input.modifiers.command || input.modifiers.ctrl,
        )
    });
    let speed = ui
        .ctx()
        .options(|options| options.input_options.scroll_zoom_speed);
    let mut factor = pinch;
    let mut pan = Vec2::ZERO;
    if modifier {
        factor *= (speed * (scroll.x + scroll.y)).exp();
    } else {
        pan = scroll;
    }
    if (factor - 1.0).abs() < f32::EPSILON && pan == Vec2::ZERO {
        return None;
    }
    let zoomed = fit.zoomed(room, pos, factor, whole * ZOOM_OUT, whole * ZOOM_IN);
    Some(zoomed.panned(pan))
}

/// Where the camera is drawn: where it stands, or pinned at the room's
/// edge when it stands off the map.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Eye {
    /// Where it stands, maybe off the map.
    pub(super) at: Pos2,
    pub(super) drawn: Pos2,
    pub(super) pinned: bool,
}

impl Eye {
    pub(super) fn of(map: &cutlass_editor::SceneMap, fit: MapFit, room: Rect) -> Self {
        let at = fit.screen(room, map.camera.at);
        let drawn = room.clamp(at);
        Self {
            at,
            drawn,
            pinned: drawn.distance(at) > 1.0,
        }
    }
}

/// The tabs along the map's top and the arrow that folds it; a click on a
/// tab shows its view (opening a folded map), on the arrow folds or opens
/// it. Whether anything changed.
fn title_row(ui: &mut Ui, painter: &egui::Painter, state: &mut SceneMapState, rect: Rect) -> bool {
    let font = FontId::proportional(11.0);
    let mut left = rect.left() + 10.0;
    let top = rect.top() + 6.0;
    let mut changed = false;
    for (index, (name, spoken, view)) in tabs().into_iter().enumerate() {
        let on = state.view == view;
        let width = painter
            .layout_no_wrap(name.to_owned(), font.clone(), tokens::TEXT)
            .size()
            .x;
        let hit = Rect::from_min_size(
            Pos2::new(left - 4.0, rect.top()),
            Vec2::new(width + 8.0, MAP_TITLE + 6.0),
        );
        let tab = ui.interact(
            hit,
            ui.scope_id().with(("scene-map-tab", index)),
            Sense::click(),
        );
        tab.widget_info(|| egui::WidgetInfo::selected(egui::Role::Tab, true, on, spoken));
        let color = if on && !state.shut {
            tokens::TEXT
        } else {
            tokens::MUTED
        };
        painter.text(
            Pos2::new(left, top),
            Align2::LEFT_TOP,
            name,
            font.clone(),
            color,
        );
        if on && !state.shut {
            painter.line_segment(
                [
                    Pos2::new(left, top + 14.0),
                    Pos2::new(left + width, top + 14.0),
                ],
                Stroke::new(1.0, tokens::ACCENT),
            );
        }
        if tab.clicked() && (!on || state.shut) {
            state.view = view;
            state.shut = false;
            state.chosen = true;
            changed = true;
        }
        left += width + 12.0;
    }
    let arrow = Rect::from_min_size(
        Pos2::new(rect.right() - MAP_TITLE - 6.0, rect.top()),
        Vec2::splat(MAP_TITLE + 6.0),
    );
    let fold = ui.interact(arrow, ui.scope_id().with("scene-map-fold"), Sense::click());
    fold.widget_info(|| {
        egui::WidgetInfo::selected(
            egui::Role::Button,
            true,
            !state.shut,
            t!("viewer-scene-fold"),
        )
    });
    // Down when open, right when folded.
    let c = arrow.center();
    let points = if state.shut {
        vec![
            c + Vec2::new(-2.0, -4.0),
            c + Vec2::new(3.0, 0.0),
            c + Vec2::new(-2.0, 4.0),
        ]
    } else {
        vec![
            c + Vec2::new(-4.0, -2.0),
            c + Vec2::new(4.0, -2.0),
            c + Vec2::new(0.0, 3.0),
        ]
    };
    painter.add(egui::Shape::convex_polygon(
        points,
        tokens::MUTED,
        Stroke::NONE,
    ));
    if fold.clicked() {
        state.shut = !state.shut;
        state.chosen = true;
        changed = true;
    }
    changed
}

/// Where the open map in `frame` draws the scene.
pub(super) fn open_room(frame: Rect) -> Rect {
    let size = map_size(frame);
    map_room(Rect::from_min_size(
        Pos2::new(frame.left() + MAP_GAP, frame.bottom() - MAP_GAP - size.y),
        size,
    ))
}

/// The part of the map `rect` the scene is drawn in.
fn map_room(rect: Rect) -> Rect {
    Rect::from_min_max(
        rect.min + Vec2::new(MAP_MARGIN, MAP_TITLE + MAP_MARGIN),
        rect.max - Vec2::splat(MAP_MARGIN),
    )
}

/// How far past a 3D model's front its arrow reaches, in points.
const FRONT_ARROW: f32 = 9.0;

fn paint_map(
    shell: &Shell,
    painter: &egui::Painter,
    map: &cutlass_editor::SceneMap,
    fit: MapFit,
    room: Rect,
    eye_at: Eye,
) {
    let at = |point: [f64; 2]| fit.screen(room, point);
    // The canvas plane, where the default camera sees the picture 1:1.
    painter.line_segment(
        [at(map.plane[0]), at(map.plane[1])],
        Stroke::new(1.0, tokens::FAINT),
    );
    // What the camera sees: a wedge out past the farthest card.
    let camera = &map.camera;
    let reach = map
        .cards
        .iter()
        .flat_map(|card| {
            let body = card.body.iter().flat_map(|body| body.outline.iter());
            card.ends.into_iter().chain(body.copied())
        })
        .chain(map.plane)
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
    // The wedge comes from where the camera stands, even off the map.
    let eye = eye_at.at;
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
            tokens::ACCENT
        } else {
            tokens::TEXT
        };
        let Some(body) = &card.body else {
            painter.line_segment(
                [at(card.ends[0]), at(card.ends[1])],
                Stroke::new(3.0, color),
            );
            continue;
        };
        // A 3D model stands on the map as its outline, with an arrow out of
        // its front so its turn can be read.
        painter.add(egui::Shape::convex_polygon(
            body.outline.iter().map(|point| at(*point)).collect(),
            color.gamma_multiply(0.25),
            Stroke::new(1.5, color),
        ));
        let [middle, front] = body.front.map(at);
        let way = (front - middle).normalized();
        if way.is_finite() && way != Vec2::ZERO {
            let tip = front + way * FRONT_ARROW;
            let side = way.rot90() * 3.5;
            painter.line_segment([middle, tip - way * 5.0], Stroke::new(1.5, color));
            painter.add(egui::Shape::convex_polygon(
                vec![tip, tip - way * 6.0 + side, tip - way * 6.0 - side],
                color,
                Stroke::NONE,
            ));
        }
    }
    // The depth the camera keeps sharp, across what it sees, over the cards
    // so one at that depth does not hide it.
    if let Some([from, to]) = map.focus {
        let (from, to) = (at(from), at(to));
        painter.add(egui::Shape::dashed_line(
            &[from, to],
            Stroke::new(1.5, tokens::ACCENT),
            4.0,
            3.0,
        ));
    }
    let lit = camera.segment_id.is_some() && camera.segment_id.as_ref() == selected;
    let color = if lit { tokens::ACCENT } else { tokens::TEXT };
    let eye = eye_at.drawn;
    if eye_at.pinned {
        // Off the map: a tick out toward where it stands.
        let out = (eye_at.at - eye).normalized() * 9.0;
        painter.line_segment([eye, eye + out], Stroke::new(1.5, color));
    }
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
    fn shift_moves_a_fifth_as_far_and_can_change_mid_drag() {
        let fit = MapFit {
            middle: [0.0, 0.0],
            scale: 10.0,
        };
        let mut drag = SceneDrag {
            segment_id: cutlass_model::SegmentId::new("card"),
            point: [1.0, 2.0],
            last: Pos2::new(50.0, 50.0),
            fit,
        };
        // Ten points is one half width.
        assert_eq!(drag.follow(Pos2::new(60.0, 50.0), false), [2.0, 2.0]);
        // With Shift, ten more points is a fifth of that.
        let fine = drag.follow(Pos2::new(70.0, 40.0), true);
        assert!(
            (fine[0] - 2.2).abs() < 1e-9 && (fine[1] - 1.8).abs() < 1e-9,
            "{fine:?}"
        );
        // Let go of Shift: no jump, just the next step at full speed.
        assert_eq!(drag.follow(Pos2::new(70.0, 40.0), false), fine);
        let after = drag.follow(Pos2::new(80.0, 40.0), false);
        assert!((after[0] - 3.2).abs() < 1e-9);
    }

    #[test]
    fn the_fit_stays_put_until_the_scene_leaves_it_or_shrinks_far() {
        let room = Rect::from_min_size(Pos2::new(10.0, 20.0), Vec2::new(200.0, 100.0));
        let wide = [[-1.0, -0.5], [1.0, 2.5]];
        let first = steady_fit(None, MapView::Top, room, wide);
        let shown = Some(ShownFit {
            view: MapView::Top,
            room,
            fit: first,
        });
        // A little smaller, as a camera move goes on: the same fit.
        let less = [[-1.0, -0.4], [1.0, 2.2]];
        assert_eq!(steady_fit(shown, MapView::Top, room, less), first);
        // Out past it: a new fit that holds it.
        let more = [[-1.0, -0.5], [1.0, 4.0]];
        let grown = steady_fit(shown, MapView::Top, room, more);
        assert!(grown.scale < first.scale);
        // Much smaller: a new fit, drawn larger.
        let small = [[-0.3, -0.2], [0.3, 0.5]];
        assert!(steady_fit(shown, MapView::Top, room, small).scale > first.scale * REFIT);
        // Another view or room starts afresh.
        assert_eq!(
            steady_fit(shown, MapView::Side, room, less),
            MapFit::of(less, room)
        );
    }

    #[test]
    fn a_camera_off_the_map_is_pinned_at_its_edge_and_picked_there() {
        let room = Rect::from_min_size(Pos2::new(0.0, 0.0), Vec2::new(200.0, 100.0));
        let mut map = cutlass_editor::SceneMap {
            view: MapView::Top,
            cards: Vec::new(),
            camera: cutlass_editor::MapCamera {
                segment_id: Some(cutlass_model::SegmentId::new("cam")),
                at: [0.0, 9.0],
                look: [0.0, -1.0],
                half_view: 20.0,
            },
            plane: [[-1.0, 0.0], [1.0, 0.0]],
            focus: None,
        };
        let fit = MapFit::of(map.framed(), room);
        let eye = Eye::of(&map, fit, room);
        assert!(eye.pinned);
        // Straight below the middle, on the bottom edge.
        assert!((eye.drawn.x - 100.0).abs() < 1e-3 && (eye.drawn.y - 100.0).abs() < 1e-3);
        assert!(eye.at.y > 100.0);
        map.camera.at = [0.0, 0.2];
        let near = Eye::of(&map, fit, room);
        assert!(!near.pinned && near.drawn == near.at);
    }

    #[test]
    fn a_zoom_keeps_the_point_under_the_pointer_and_a_pan_moves_the_scene() {
        let room = Rect::from_min_size(Pos2::new(10.0, 20.0), Vec2::new(200.0, 100.0));
        let fit = MapFit::of([[-1.0, -0.5], [1.0, 2.5]], room);
        let pos = Pos2::new(40.0, 90.0);
        let under = fit.scene(room, pos);
        let zoomed = fit.zoomed(room, pos, 3.0, 1.0, 1_000.0);
        assert!((zoomed.scale - fit.scale * 3.0).abs() < 1e-3);
        let still = zoomed.scene(room, pos);
        assert!((still[0] - under[0]).abs() < 1e-6 && (still[1] - under[1]).abs() < 1e-6);
        // Held between its least and most.
        assert_eq!(fit.zoomed(room, pos, 100.0, 1.0, 50.0).scale, 50.0);
        assert_eq!(fit.zoomed(room, pos, 0.001, 20.0, 50.0).scale, 20.0);
        // A pan carries the scene with it.
        let panned = fit.panned(Vec2::new(12.0, -6.0));
        let moved = panned.screen(room, under);
        assert!(moved.distance(pos + Vec2::new(12.0, -6.0)) < 1e-3);
    }

    #[test]
    fn the_map_shrinks_with_a_small_preview() {
        let wide = Rect::from_min_size(Pos2::ZERO, Vec2::new(1_400.0, 800.0));
        assert_eq!(map_size(wide), MAP_SIZE);
        let half = Rect::from_min_size(Pos2::ZERO, Vec2::new(700.0, 400.0));
        assert!((map_size(half).x - MAP_SIZE.x * 0.7).abs() < 1e-3);
        let tiny = Rect::from_min_size(Pos2::ZERO, Vec2::new(300.0, 200.0));
        assert!((map_size(tiny).x - MAP_SIZE.x * MAP_LEAST).abs() < 1e-3);
        // The room it draws in sits inside it, in the frame's corner.
        let room = open_room(half);
        assert!(half.contains_rect(room));
        assert!(room.width() < map_size(half).x);
    }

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
