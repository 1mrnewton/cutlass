//! Graphs share the inspector's controls and the player's sampling path.
//! A drag keeps its original property, interval and revision until release.

use cutlass_editor::curve::{self, Span};
use cutlass_i18n::t;
use cutlass_model::{GraphPoint, Micros, SegmentId};
use cutlass_session::Request;
use egui::{CornerRadius, Pos2, Rect, Sense, Stroke, Ui, Vec2, pos2};

use super::inspector::{InspectorState, KeyStep, ROW_GAP, graph_row, key_button, note, send};
use crate::shell::{Inspection, Panel, Shell};
use crate::{tokens, ui};

#[derive(Default)]
pub(super) struct Editor {
    property: Option<String>,
    speed: Option<bool>,
    linked: Vec<String>,
    library: Option<Library>,
    active: usize,
    menu: Option<(Pos2, f64)>,
    drag: Option<Drag>,
    replay_until: Option<Micros>,
    coordinates: [String; 2],
    cached: Option<(SegmentId, Option<u64>, std::sync::Arc<[Span]>)>,
}

struct Drag {
    revision: Option<u64>,
    clip: SegmentId,
    end: Micros,
    property: String,
    points: Vec<GraphPoint>,
    bounds: Rect,
}

impl Editor {
    pub(super) fn pick(&mut self, property: Option<&str>) {
        self.property = property.map(str::to_owned);
        self.speed = Some(false);
    }

    pub(super) fn cancel(&mut self, shell: &mut Shell) {
        self.menu = None;
        self.drag = None;
        self.replay_until = None;
        shell.cancel_curve_preview();
    }
}

fn property_label(name: &str) -> String {
    match name {
        "KFTypePositionX" => format!("{} X", t!("inspector-position")),
        "KFTypePositionY" => format!("{} Y", t!("inspector-position")),
        "KFTypeScale" => t!("inspector-scale").into(),
        "KFTypeScaleX" => t!("inspector-scale-x").into(),
        "KFTypeScaleY" => t!("inspector-scale-y").into(),
        "KFTypeAlpha" | "alpha" => t!("inspector-opacity").into(),
        "KFTypeRotation" | "rotation" => t!("inspector-rotate").into(),
        _ => name
            .strip_prefix("KFType")
            .unwrap_or(name)
            .replace('_', " "),
    }
}

/// Keep the mode and exit controls in the fixed inspector header.
pub(super) fn header(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
    kind: Panel,
) {
    let speed = matches!(
        kind,
        Panel::Main { still: false } | Panel::Overlay { still: false }
    );
    let show_speed = speed
        && *state.curves.speed.get_or_insert_with(|| {
            shell
                .draft()
                .is_some_and(|d| curve::spans(d, &inspection.segment_id).is_empty())
        });
    ui.add_space(ROW_GAP);
    ui.horizontal(|ui| {
        if speed {
            for (label, on) in [
                (t!("inspector-curve-keys"), false),
                (t!("inspector-tab-speed"), true),
            ] {
                if ui.add(ui::Choice::new(show_speed == on, label)).clicked() {
                    state.cancel_curves(shell);
                    state.curves.speed = Some(on);
                }
            }
        } else {
            ui.label(
                egui::RichText::new(t!("inspector-graphs"))
                    .size(13.0)
                    .color(tokens::ACCENT),
            );
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .add(ui::Button::new(t!("inspector-curve-done")))
                .clicked()
            {
                state.cancel_curves(shell);
                state.curves.library = None;
                send(shell, Shell::toggle_curve_editor);
            }
            if !show_speed
                && shell.curve_file.is_some()
                && ui
                    .add(
                        ui::Button::new(t!("inspector-my-curves"))
                            .on(state.curves.library.is_some()),
                    )
                    .clicked()
            {
                state.cancel_curves(shell);
                if state.curves.library.take().is_none()
                    && let Some(path) = &shell.curve_file
                {
                    match Library::open(path) {
                        Ok(library) => state.curves.library = Some(library),
                        Err(error) => {
                            shell.notice_error(&t!("refusal-curve-file", error = error.to_string()))
                        }
                    }
                }
            }
        });
    });
    ui.add_space(6.0);
}

pub(super) fn panel(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
) {
    let Some(draft) = shell.draft() else { return };
    // The temporary preview keeps the project revision unchanged.
    // Reuse its original intervals throughout the gesture and playback.
    let revision = shell.revision();
    let spans = match &state.curves.cached {
        Some((id, rev, spans)) if id == &inspection.segment_id && *rev == revision => {
            std::sync::Arc::clone(spans)
        }
        _ => {
            let spans: std::sync::Arc<[Span]> = curve::spans(draft, &inspection.segment_id).into();
            state.curves.cached = Some((inspection.segment_id.clone(), revision, spans.clone()));
            spans
        }
    };
    let show_speed = state.curves.speed.unwrap_or(false);
    ui.add_space(ROW_GAP);
    if show_speed {
        super::speed::curve_page(shell, ui, state, inspection);
    } else if spans.is_empty() {
        note(ui, t!("inspector-curve-empty"));
    } else {
        keys(shell, ui, &mut state.curves, inspection, &spans);
    }
}

fn keys(shell: &mut Shell, ui: &mut Ui, state: &mut Editor, clip: &Inspection, spans: &[Span]) {
    if let Some(end) = state.replay_until {
        if !shell.playing() {
            state.replay_until = None;
        } else if shell.playhead().0 >= end.0 {
            shell.pause();
            shell.seek(end);
            state.replay_until = None;
        }
    }
    let now = shell.playhead().0.saturating_sub(clip.start.0);
    let mut names = Vec::new();
    for span in spans {
        if !names.contains(&span.property.as_str()) {
            names.push(span.property.as_str());
        }
    }
    let Some(first) = spans
        .iter()
        .find(|s| s.start.0 <= now && now < s.end.0)
        .or_else(|| spans.first())
    else {
        return;
    };
    if !state
        .property
        .as_ref()
        .is_some_and(|p| names.contains(&p.as_str()))
    {
        state.property = Some(first.property.clone());
    }
    let intervals: Vec<_> = spans
        .iter()
        .filter(|s| Some(&s.property) == state.property.as_ref())
        .collect();
    let Some((index, span)) = intervals
        .iter()
        .copied()
        .enumerate()
        .min_by_key(|(_, span)| {
            if now >= span.start.0 && now < span.end.0 {
                0
            } else {
                now.abs_diff(span.start.0)
                    .min(now.abs_diff(span.end.0))
                    .saturating_add(1)
            }
        })
    else {
        return;
    };
    let at = |offset: Micros| Micros(clip.start.0.saturating_add(offset.0));
    let middle = |s: &Span| at(Micros(s.start.0 + (s.end.0 - s.start.0) / 2));
    let mut properties = vec![span.property.clone()];
    // Never couple keys that share an end but start at different times.
    let compatible = |name: &str| {
        spans
            .iter()
            .any(|s| s.property == name && s.start == span.start && s.end == span.end)
    };
    state
        .linked
        .retain(|name| compatible(name) && *name != span.property);
    let others: Vec<_> = names
        .iter()
        .copied()
        .filter(|name| *name != span.property && compatible(name))
        .collect();
    ui.horizontal_wrapped(|ui| {
        for name in names {
            let primary = name == span.property;
            let linked = state.linked.iter().position(|p| p == name);
            let choice = ui::Choice::new(primary || linked.is_some(), property_label(name))
                .tip(t!("inspector-curve-link-tip"));
            if ui.add(choice).clicked() {
                state.cancel(shell);
                if ui.input(|i| i.modifiers.command || i.modifiers.shift) {
                    if let Some(i) = linked {
                        state.linked.remove(i);
                    } else if !primary && compatible(name) {
                        state.linked.push(name.to_owned());
                    } else if !primary {
                        shell.set_notice(t!("inspector-curve-mismatch").to_owned());
                    }
                } else {
                    state.property = Some(name.to_owned());
                    state.active = 1;
                    state.linked.clear();
                }
                ui.ctx().request_repaint();
            }
        }
        if !others.is_empty() {
            let mut all = state.linked.len() == others.len();
            let was = all;
            let check = ui::Check::new(&mut all, t!("inspector-curve-both"));
            if ui.available_width() > 90.0 {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add(check)
                });
            } else {
                ui.add(check);
            }
            if all != was {
                state.linked.clear();
                if all {
                    state.linked.extend(others.into_iter().map(str::to_owned));
                }
            }
        }
    });
    if state.property.as_ref() != Some(&span.property) {
        return;
    }
    properties.extend(state.linked.iter().cloned());
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if key_button(
            ui,
            KeyStep::Back,
            false,
            index > 0,
            t!("inspector-key-previous"),
        ) && let Some(prev) = intervals.get(index.saturating_sub(1))
        {
            shell.seek(middle(prev));
        }
        let label = format!(
            "{} – {}",
            shell.timecode_at(at(span.start)),
            shell.timecode_at(at(span.end))
        );
        if ui
            .add(
                ui::Button::ghost(label)
                    .text_size(tokens::TYPE_SIZE)
                    .tip(t!("inspector-curve-middle")),
            )
            .clicked()
        {
            shell.seek(middle(span));
        }
        if key_button(
            ui,
            KeyStep::Forward,
            false,
            index + 1 < intervals.len(),
            t!("inspector-key-next"),
        ) && let Some(next) = intervals.get(index + 1)
        {
            shell.seek(middle(next));
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .add(ui::Button::new(t!("inspector-curve-replay")).with_icon("play"))
                .clicked()
            {
                shell.pause();
                shell.seek(at(span.start));
                shell.play();
                state.replay_until = Some(at(span.end));
            }
        });
    });
    let preset = |graph| Request::SetKeyframeGraph {
        segment_id: clip.segment_id.clone(),
        offset: span.end,
        graph,
        properties: properties.clone(),
    };
    let custom = |points| Request::SetCustomKeyframeGraph {
        segment_id: clip.segment_id.clone(),
        offset: span.end,
        points,
        properties: properties.clone(),
    };
    let base = span
        .graph
        .as_ref()
        .map_or_else(curve::straight, |g| g.graph_points.clone());
    if state.drag.as_ref().is_some_and(|d| {
        d.clip != clip.segment_id
            || d.end != span.end
            || d.property != span.property
            || d.revision != shell.revision()
    }) {
        state.cancel(shell);
    }
    let editable = !span.missing && cutlass_model::editable_graph(&base);
    if let Some(library) = &mut state.library {
        ui.add_space(ROW_GAP);
        match library.show(ui, editable.then_some(base.as_slice())) {
            Ok(Some(points)) => {
                state.library = None;
                state.cancel(shell);
                send(shell, |s| s.apply(custom(points)));
            }
            Err(error) => shell.notice_error(&t!("refusal-curve-file", error = error.to_string())),
            Ok(None) => {}
        }
        return;
    }
    let progress = (now - span.start.0) as f64 / (span.end.0 - span.start.0) as f64;
    if editable {
        let result = crate::direction::island_here(ui, |ui| {
            graph(ui, state, &base, progress, span, clip, shell.revision())
        });
        match result {
            Change::Drag(points) => {
                if shell.playing() {
                    shell.pause();
                }
                send(shell, |s| s.preview_curve(&custom(points)));
                ui.ctx().request_repaint();
            }
            Change::Save(points) => {
                state.cancel(shell);
                if points != base {
                    send(shell, |s| s.apply(custom(points)));
                }
                ui.ctx().request_repaint();
            }
            Change::Reset => {
                state.cancel(shell);
                send(shell, |s| s.apply(preset(None)));
            }
            Change::None => {}
        }
        note(ui, t!("inspector-curve-help"));
    } else {
        note(ui, t!("inspector-curve-preserve"));
        if ui
            .add(ui::Button::new(t!("inspector-speed-reset")).with_icon("reset"))
            .clicked()
        {
            send(shell, |s| s.apply(preset(None)));
        }
    }
    if let Some(draft) = shell.draft()
        && let Some(mut keys) = cutlass_editor::value_keys(
            draft,
            &clip.segment_id,
            middle(span),
            &[span.property.as_str()],
        )
    {
        keys.graph = span.graph.as_ref().map(|g| g.resource_name.clone());
        if let Some(graph) = graph_row(ui, &keys, true) {
            state.cancel(shell);
            send(shell, |s| s.apply(preset(graph)));
        }
    }
}

enum Change {
    Reset,
    None,
    Drag(Vec<GraphPoint>),
    Save(Vec<GraphPoint>),
}

fn graph(
    ui: &mut Ui,
    state: &mut Editor,
    base: &[GraphPoint],
    progress: f64,
    span: &Span,
    clip: &Inspection,
    revision: Option<u64>,
) -> Change {
    let width = ui.available_width();
    // Size from the whole scroll viewport, independent of scroll offset.
    let used = ui.cursor().top() - ui.min_rect().top();
    let room = (ui.clip_rect().height() - used - 41.0).max(104.0);
    let height = (width * 0.66).clamp(110.0, 250.0).min(room);
    let (rect, response) =
        ui.allocate_exact_size(Vec2::new(width, height), Sense::CLICK | Sense::DRAG);
    let plot = rect.shrink(14.0);
    let mut points = state
        .drag
        .as_ref()
        .map_or_else(|| base.to_vec(), |d| d.points.clone());
    let bounds = state.drag.as_ref().map_or_else(
        || {
            let min = points.iter().map(|p| p.point.y).fold(-0.3_f64, f64::min);
            let max = points.iter().map(|p| p.point.y).fold(1.3_f64, f64::max);
            Rect::from_min_max(pos2(0.0, min as f32), pos2(1.0, max as f32))
        },
        |d| d.bounds,
    );
    let screen = |x: f64, y: f64| {
        pos2(
            plot.left() + plot.width() * x as f32,
            plot.bottom() - plot.height() * (y as f32 - bounds.top()) / bounds.height(),
        )
    };
    let local = |pos: Pos2| {
        (
            f64::from((pos.x - plot.left()) / plot.width()).clamp(0.0, 1.0),
            f64::from(
                bounds.top()
                    + bounds.height() * ((plot.bottom() - pos.y) / plot.height()).clamp(0.0, 1.0),
            ),
        )
    };
    let at = |p: &GraphPoint| screen(p.point.x, p.point.y);
    // A preset may put a handle exactly on the diamond. Give it a
    // separate hit target without changing the authored curve.
    let grip = |points: &[GraphPoint], i: usize| {
        let pos = at(&points[i]);
        if points[i].kind == 0 {
            return pos;
        }
        let anchor = (i + 1) / 3 * 3;
        let origin = at(&points[anchor]);
        if origin.distance(pos) < 12.0 {
            let side = if i > anchor { 1.0 } else { -1.0 };
            origin + Vec2::new(19.0 * side, 0.0)
        } else {
            pos
        }
    };
    let nearest = |pos: Pos2| {
        points
            .iter()
            .enumerate()
            .skip(1)
            .take(points.len().saturating_sub(2))
            .map(|(i, _)| (i, grip(&points, i).distance(pos)))
            .filter(|(_, distance)| *distance < 12.0)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    };
    let hot = response.hover_pos().and_then(nearest);
    let mut change = Change::None;
    if response.secondary_clicked()
        && let Some(pos) = response.interact_pointer_pos()
    {
        if let Some(index) = nearest(pos) {
            state.active = index;
        }
        state.menu = Some((pos, local(pos).0));
    }
    if response.drag_started()
        && let Some(pos) = ui.input(|i| i.pointer.press_origin())
        && let Some(i) = nearest(pos)
    {
        state.active = i;
        state.drag = Some(Drag {
            revision,
            clip: clip.segment_id.clone(),
            end: span.end,
            property: span.property.clone(),
            points: points.clone(),
            bounds,
        });
        response.request_focus();
    }
    if response.clicked()
        && let Some(pos) = response.interact_pointer_pos()
    {
        response.request_focus();
        if let Some(index) = nearest(pos) {
            state.active = index;
            if response.double_clicked() && curve::remove(&mut points, index) {
                state.active = 1;
                change = Change::Save(points.clone());
            }
        } else {
            let (x, _) = local(pos);
            if let Some(y) = cutlass_model::graph_ease(&points, x)
                && (screen(x, y).y - pos.y).abs() <= 10.0
                && let Some(index) = curve::split(&mut points, x)
            {
                state.active = index;
                change = Change::Save(points.clone());
            }
        }
    }
    if let Some(drag) = &mut state.drag {
        if let Some(pos) = response.interact_pointer_pos() {
            let (x, y) = local(pos);
            if curve::move_point(&mut points, state.active, x, y) && points != drag.points {
                drag.points.clone_from(&points);
                change = Change::Drag(points.clone());
            }
        }
        if response.drag_stopped() {
            state.drag = None;
            change = Change::Save(points.clone());
        }
    }
    if state.active == 0 || state.active >= points.len() - 1 {
        state.active = 1;
    }
    let active = state.active;
    if let Some((pos, time)) = state.menu {
        let items = [
            crate::menu::named("add", t!("inspector-curve-add")),
            crate::menu::named("smooth", t!("inspector-curve-smooth")),
            crate::menu::named("remove", t!("inspector-curve-remove")),
        ];
        let anchor = (active + 1) / 3 * 3;
        let shown = crate::menu::show(
            ui.ctx(),
            response.id.with("point-menu"),
            pos,
            &items,
            &|id| id != "remove" || (anchor > 0 && anchor + 1 < points.len()),
        );
        if shown.dismissed || shown.picked.is_some() {
            state.menu = None;
        }
        if let Some(item) = shown.picked {
            match item.id {
                "add" => {
                    if let Some(index) = curve::add(&mut points, time) {
                        state.active = index;
                        return Change::Save(points);
                    }
                }
                "smooth" if curve::smooth(&mut points, active) => return Change::Save(points),
                "remove" if curve::remove(&mut points, anchor) => {
                    state.active = 1;
                    return Change::Save(points);
                }
                _ => {}
            }
        }
    }
    if response.has_focus() && state.drag.is_none() {
        let delta = ui.input_mut(|input| {
            let mut delta = Vec2::ZERO;
            for (key, step) in [
                (egui::Key::ArrowLeft, -Vec2::X),
                (egui::Key::ArrowRight, Vec2::X),
                (egui::Key::ArrowUp, Vec2::Y),
                (egui::Key::ArrowDown, -Vec2::Y),
            ] {
                if input.consume_key(egui::Modifiers::NONE, key) {
                    delta += step;
                }
            }
            delta
        });
        if delta != Vec2::ZERO {
            let p = &points[active].point;
            let (x, y) = (
                p.x + f64::from(delta.x) * 0.01,
                p.y + f64::from(delta.y) * 0.01,
            );
            if curve::move_point(&mut points, active, x, y) {
                change = Change::Save(points.clone());
            }
        }
    }
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, CornerRadius::same(6), tokens::FIELD);
    for i in 0..=4 {
        let t = f64::from(i) / 4.0;
        let stroke = Stroke::new(1.0, tokens::LANE_LINE);
        painter.line_segment([screen(t, 0.0), screen(t, 1.0)], stroke);
        painter.line_segment([screen(0.0, t), screen(1.0, t)], stroke);
    }
    for i in 0..20 {
        let a = f64::from(i) / 20.0;
        painter.line_segment(
            [screen(a, a), screen(a + 0.025, a + 0.025)],
            Stroke::new(1.0, tokens::FAINT),
        );
    }
    // Draw the exact cubic, including very steep tangents. Only the
    // playhead and hover indicator need a time-to-value solve.
    for piece in points.windows(4).step_by(3) {
        let controls = [0, 1, 2, 3].map(|i| at(&piece[i]));
        painter.add(egui::epaint::CubicBezierShape::from_points_stroke(
            controls,
            false,
            egui::Color32::TRANSPARENT,
            Stroke::new(2.0, tokens::ACCENT),
        ));
    }
    for (i, p) in points.iter().enumerate() {
        if p.kind == 1 {
            let anchor = if i % 3 == 1 { i - 1 } else { i + 1 };
            painter.line_segment(
                [grip(&points, i), at(&points[anchor])],
                Stroke::new(
                    1.25,
                    if active == i || hot == Some(i) {
                        tokens::TEXT
                    } else {
                        tokens::MUTED
                    },
                ),
            );
        }
    }
    for (i, p) in points.iter().enumerate() {
        let pos = grip(&points, i);
        if i == active || hot == Some(i) {
            painter.circle_stroke(pos, 8.0, Stroke::new(1.0, tokens::ACCENT));
        }
        if p.kind == 0 {
            let x = Vec2::X * 5.0;
            let y = Vec2::Y * 5.0;
            painter.add(egui::Shape::convex_polygon(
                vec![pos - y, pos + x, pos + y, pos - x],
                tokens::TEXT,
                Stroke::NONE,
            ));
        } else {
            painter.circle_filled(pos, 6.0, tokens::FIELD);
            painter.circle_filled(pos, 4.5, tokens::ACCENT);
        }
    }
    if (0.0..=1.0).contains(&progress)
        && let Some(y) = cutlass_model::graph_ease(&points, progress)
    {
        painter.line_segment(
            [screen(progress, 0.0), screen(progress, 1.0)],
            Stroke::new(1.0, tokens::PLAYHEAD),
        );
        painter.circle_filled(screen(progress, y), 4.0, tokens::PLAYHEAD);
    }
    ui.add_space(5.0);
    ui.horizontal_wrapped(|ui| {
        let anchor = (active + 1) / 3 * 3;
        if ui
            .add(
                ui::Button::new(t!("inspector-curve-add"))
                    .with_icon("plus")
                    .tip(t!("inspector-curve-add-tip")),
            )
            .clicked()
            && let Some(index) = curve::add(&mut points, progress)
        {
            state.active = index;
            change = Change::Save(points.clone());
        }
        if ui
            .add(
                ui::Button::new(t!("inspector-curve-smooth")).tip(t!("inspector-curve-smooth-tip")),
            )
            .clicked()
            && curve::smooth(&mut points, active)
        {
            change = Change::Save(points.clone());
        }
        if ui
            .add_enabled(
                anchor > 0 && anchor + 1 < points.len(),
                ui::Button::icon("delete").tip(t!("inspector-curve-remove")),
            )
            .clicked()
            && curve::remove(&mut points, anchor)
        {
            state.active = 1;
            change = Change::Save(points.clone());
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .add(ui::Button::icon("reset").tip(t!("inspector-speed-reset")))
                .clicked()
            {
                change = Change::Reset;
            }
        });
    });
    // The toolbar can add or remove the selected anchor this frame.
    let active = state.active;
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        let field_width = (ui.available_width() - ui.spacing().item_spacing.x) * 0.5;
        let x = coordinate(
            ui,
            field_width,
            &mut state.coordinates[0],
            "X",
            points[active].point.x,
        );
        let y = coordinate(
            ui,
            field_width,
            &mut state.coordinates[1],
            "Y",
            points[active].point.y,
        );
        let px = x.unwrap_or(points[active].point.x);
        let py = y.unwrap_or(points[active].point.y);
        if (x.is_some() || y.is_some()) && curve::move_point(&mut points, active, px, py) {
            change = Change::Save(points.clone());
        }
    });
    if response.hovered() {
        ui.ctx().set_cursor_icon(if hot.is_some() {
            egui::CursorIcon::Grab
        } else {
            egui::CursorIcon::Crosshair
        });
        if state.drag.is_none()
            && let Some(pos) = response.hover_pos()
            && plot.contains(pos)
        {
            let (x, _) = local(pos);
            if hot.is_none()
                && let Some(y) = cutlass_model::graph_ease(&points, x)
            {
                painter.circle_stroke(screen(x, y), 5.0, Stroke::new(1.5, tokens::TEXT));
                response.on_hover_text_at_pointer(format!("X  {x:.3}    Y  {y:.3}"));
            }
        }
    }
    change
}

fn coordinate(ui: &mut Ui, width: f32, text: &mut String, axis: &str, value: f64) -> Option<f64> {
    let shown = ui::Field::new(text)
        .id_salt(axis)
        .name(axis)
        .unit(axis)
        .width(width)
        .height(24.0)
        .show(ui);
    if shown.committed
        && !shown.cancelled
        && let Ok(v) = text.trim().replace(',', ".").parse::<f64>()
        && v.is_finite()
    {
        return Some(v);
    }
    if !shown.response.has_focus() || shown.cancelled {
        *text = format!("{value:.3}");
    }
    None
}

type Shapes = std::collections::BTreeMap<String, Vec<GraphPoint>>;

pub(crate) struct Library {
    path: std::path::PathBuf,
    pub(crate) shapes: Shapes,
    name: String,
    deleting: Option<String>,
}

impl Library {
    pub(crate) fn open(path: &std::path::Path) -> std::io::Result<Self> {
        let shapes: Shapes = match cutlass_editor::read_preset_file(path)? {
            Some(bytes) => serde_json::from_slice(&bytes)?,
            None => Shapes::new(),
        };
        if shapes
            .values()
            .any(|points| !cutlass_model::editable_graph(points))
        {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        Ok(Self {
            path: path.to_owned(),
            shapes,
            name: String::new(),
            deleting: None,
        })
    }

    pub(crate) fn store(&mut self, shapes: Shapes) -> std::io::Result<()> {
        if Self::open(&self.path)?.shapes != self.shapes {
            return Err(std::io::ErrorKind::AlreadyExists.into());
        }
        cutlass_editor::write_preset_file(&self.path, &serde_json::to_vec(&shapes)?)?;
        self.shapes = shapes;
        self.deleting = None;
        Ok(())
    }

    fn show(
        &mut self,
        ui: &mut Ui,
        current: Option<&[GraphPoint]>,
    ) -> std::io::Result<Option<Vec<GraphPoint>>> {
        ui.horizontal(|ui| {
            ui::Field::new(&mut self.name)
                .width((ui.available_width() - 108.0).max(80.0))
                .hint(t!("inspector-name"))
                .name(t!("inspector-name"))
                .char_limit(60)
                .show(ui);
            let name = self.name.trim();
            if ui
                .add_enabled(
                    current.is_some() && !name.is_empty() && !self.shapes.contains_key(name),
                    ui::Button::primary(t!("inspector-save-curve")),
                )
                .clicked()
                && let Some(points) = current
            {
                let mut next = self.shapes.clone();
                next.insert(name.to_owned(), points.to_vec());
                self.store(next)?;
                self.name.clear();
            }
            Ok::<(), std::io::Error>(())
        })
        .inner?;
        note(ui, t!("inspector-curve-reuse"));
        let mut remove = None;
        let mut apply = None;
        for (name, points) in &self.shapes {
            ui.horizontal(|ui| {
                let (rect, hit) = ui.allocate_exact_size(Vec2::new(48.0, 36.0), Sense::click());
                let painter = ui.painter_at(rect);
                painter.rect_filled(rect, CornerRadius::same(6), tokens::FIELD);
                let area = rect.shrink(6.0);
                for piece in points.windows(4).step_by(3) {
                    let controls = [0, 1, 2, 3].map(|i| {
                        pos2(
                            area.left() + area.width() * piece[i].point.x as f32,
                            area.bottom() - area.height() * piece[i].point.y as f32,
                        )
                    });
                    painter.add(egui::epaint::CubicBezierShape::from_points_stroke(
                        controls,
                        false,
                        egui::Color32::TRANSPARENT,
                        Stroke::new(1.5, tokens::ACCENT),
                    ));
                }
                let label = super::middle_ellipsis(
                    ui.ctx(),
                    name,
                    &egui::FontId::proportional(tokens::TYPE_SIZE),
                    ui.available_width() - 128.0,
                );
                if ui
                    .add(ui::Choice::new(current == Some(points), label).tip(name))
                    .clicked()
                    || hit.clicked()
                {
                    apply = Some(points.clone());
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if self.deleting.as_ref() == Some(name) {
                        if ui.add(ui::Button::new(t!("action-delete"))).clicked() {
                            remove = Some(name.clone());
                        }
                        if ui.add(ui::Button::ghost(t!("common-cancel"))).clicked() {
                            self.deleting = None;
                        }
                    } else if ui
                        .add(ui::Button::icon("delete").tip(t!("action-delete")))
                        .clicked()
                    {
                        self.deleting = Some(name.clone());
                    }
                });
            });
        }
        if let Some(name) = remove {
            let mut next = self.shapes.clone();
            next.remove(&name);
            self.store(next)?;
        }
        Ok(apply)
    }
}
