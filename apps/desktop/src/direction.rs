//! Text that runs right to left, in the window's own words.
//!
//! egui shapes Arabic and Hebrew letters well but sets the words of a row
//! down from left to right, as they are typed. A clip, a file or a project
//! can have an Arabic name in an English window, so this is always on: as a
//! frame is handed over, each text with such a letter is changed for a copy
//! whose words stand in the order they are read. Any other text is let
//! through untouched, and egui's own galleys, which it shares, are never
//! changed.
//!
//! A text being typed needs more, for egui puts the caret where the letters
//! stood before. [`edit`] shows a text field with the caret, the selection
//! and clicks at the letter seen. The caret still steps in the order typed.
//!
//! In a language that runs right to left the whole window is turned over
//! too. Nothing that draws has to know: it lays out from left to right, the
//! finished shapes are moved to the other side, and the pointer is turned
//! back before egui sees it. What must keep its way says so: [`island`] for
//! a part such as the timeline, [`upright`] for a drawing such as a tick.

use std::collections::HashMap;
use std::sync::Arc;

use egui::epaint::ClippedShape;
use egui::layers::ShapeIdx;
use egui::text::{CCursor, CCursorRange, CharIndex, Galley, LayoutJob};
use egui::{
    Align, Align2, Color32, Context, FontId, FullOutput, LayerId, PaintCallback, Painter, Pos2,
    RawInput, Rect, Response, Shape, Stroke, TextBuffer, TextEdit, Ui, Vec2, ViewportCommand,
    ViewportId, accesskit, pos2, vec2,
};

use cutlass_text::has_right_to_left;

mod mirror;
mod order;
mod places;

use mirror::Map;
use order::Use;
use places::{Kind, Maps, Pass, Window};

/// How many frames of its own window an ordered text is kept after the last
/// that drew it. A letter typed or streamed makes a new one, as large as the
/// text is long, so the ones before it may not add up.
const KEPT: u64 = 1;

/// An ordered text: the job it came from, which a galley and its copies
/// share, the way it runs, what it is for and the pixels it is laid out for.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    job: usize,
    base: Option<u8>,
    purpose: Use,
    pixels: u32,
}

struct Entry {
    /// Held, so that nothing else can come to have the job's address.
    _job: Arc<LayoutJob>,
    /// The text as egui laid it out, in the colors it was written in. What is
    /// drawn is a copy when its widget is disabled or faded, or has a
    /// selection.
    source: Arc<Galley>,
    ordered: Arc<Galley>,
    /// The window it was laid out for, and the frame of it that drew it last.
    viewport: ViewportId,
    used: u64,
}

/// The way every paragraph with such a letter runs: right to left (1) in a
/// part that is turned over, else as its own first letter says.
type Base = Option<u8>;

/// Orders each frame's text and turns over a window that runs right to left.
/// Its state is what it ordered lately, and where things were drawn.
#[derive(Default)]
pub struct Direction {
    kept: HashMap<Key, Entry>,
    /// The jobs of the ordered texts, not to be ordered again.
    done: HashMap<usize, Key>,
    /// How many frames each window has handed over.
    frames: HashMap<ViewportId, u64>,
    /// Texts met too late to be laid out, with the next pass to do it.
    late: Vec<(Arc<Galley>, Base)>,
    /// The shapes looked through while the pass was on, and whether any was
    /// a text to order.
    seen: (usize, bool),
    /// The windows whose passes are on: a menu's is drawn during the one it
    /// was opened from.
    drawing: Vec<ViewportId>,
    passes: Vec<Pass>,
    windows: HashMap<ViewportId, Window>,
    /// The windows turned over whose shapes are about to be handed over.
    turned: HashMap<ViewportId, Turned>,
}

/// What of a pass that was turned over is still to be told outside.
struct Turned {
    window: Map,
    pointer: Map,
    focus: Map,
    /// How the widgets a screen reader is told of are drawn.
    nodes: HashMap<accesskit::NodeId, Map>,
}

/// Put before the first shape of a layer: how many of the shapes from it on
/// are where they are to be drawn.
struct Placed(usize);

/// Have `ctx` order its text from here on. Asking again does nothing.
pub fn install(ctx: &Context) {
    if ctx.plugin_opt::<Direction>().is_none() {
        ctx.add_plugin(Direction::default());
        // The pass this is asked in, if it is in one, has begun already.
        let viewport = ctx.viewport_id();
        ctx.with_plugin(|direction: &mut Direction| {
            direction.drawing.push(viewport);
            direction.passes.push(Pass::new(viewport));
        });
    }
}

fn right_to_left() -> bool {
    cutlass_i18n::current().rtl()
}

/// The pass being drawn, in a window that is turned over.
fn pass<R>(ctx: &Context, with: impl FnOnce(&mut Pass, &Window) -> R) -> Option<R> {
    if !right_to_left() {
        return None;
    }
    ctx.with_plugin(|direction: &mut Direction| {
        let pass = direction.passes.last_mut()?;
        let window = direction.windows.entry(pass.viewport).or_default();
        Some(with(pass, window))
    })?
}

/// Whether what is now drawn in `ui` will be turned over.
fn turns(ui: &Ui) -> bool {
    pass(ui.ctx(), |pass, _| pass.turns(ui.layer_id())).unwrap_or(false)
}

/// Draw a part that runs left to right in every language, such as the
/// timeline: in a window that is turned over it moves to the other side of
/// what it is in, and all in it stays as it was laid out, for the pointer
/// too. What opens from it, such as a menu or a tip, is turned over beside
/// it.
pub fn island<R>(ui: &mut Ui, rect: Rect, add: impl FnOnce(&mut Ui) -> R) -> R {
    let opened = open(ui, rect, Kind::Island);
    let shown = add(ui);
    close(ui, opened, None);
    shown
}

/// An [`island`] just large enough for the widgets `add` draws: a graph, or
/// buttons that go back and on in time.
pub fn island_here<R>(ui: &mut Ui, add: impl FnOnce(&mut Ui) -> R) -> R {
    let opened = open(ui, Rect::NOTHING, Kind::Island);
    let shown = add(ui);
    close(ui, opened, opened.and_then(|opened| filled(ui, opened)));
    shown
}

/// An [`island`] as wide as the room there is: code, which begins at the left
/// in every language.
pub fn island_row<R>(ui: &mut Ui, add: impl FnOnce(&mut Ui) -> R) -> R {
    let room = ui.available_rect_before_wrap();
    let opened = open(ui, Rect::NOTHING, Kind::Island);
    let shown = add(ui);
    let rect = opened
        .and_then(|opened| filled(ui, opened))
        .map(|rect| Rect::from_x_y_ranges(room.x_range(), rect.y_range()));
    close(ui, opened, rect);
    shown
}

fn filled(ui: &Ui, opened: usize) -> Option<Rect> {
    pass(ui.ctx(), |pass, _| pass.filled(ui.ctx(), opened)).flatten()
}

fn open(ui: &Ui, rect: Rect, kind: Kind) -> Option<usize> {
    let ctx = ui.ctx();
    pass(ctx, |pass, window| {
        let opened = pass.open(ctx, ui.layer_id(), ui.clip_rect(), rect, kind);
        if opened.is_some() {
            window.enter_island(ctx);
        }
        opened
    })?
}

fn close(ui: &Ui, opened: Option<usize>, rect: Option<Rect>) {
    if let Some(opened) = opened {
        let ctx = ui.ctx();
        pass(ctx, |pass, window| {
            window.leave_island(ctx);
            pass.close(ctx, opened, rect);
        });
    }
}

/// Draw something in `rect` that must not be flipped where the window is
/// turned over, such as a tick, a logo or a key's letters: it is only moved.
pub fn upright<R>(painter: &Painter, rect: Rect, draw: impl FnOnce(&Painter) -> R) -> R {
    let ctx = painter.ctx();
    let (layer, outer) = (painter.layer_id(), painter.clip_rect());
    let opened = pass(ctx, |pass, _| {
        pass.open(ctx, layer, outer, rect, Kind::Upright)
    });
    let drawn = draw(painter);
    if let Some(opened) = opened.flatten() {
        pass(ctx, |pass, _| pass.close(ctx, opened, None));
    }
    drawn
}

/// What was drawn in `rect` so far is covered, by the dim behind a dialog:
/// the pointer is no longer on an island there.
pub fn cover(ui: &Ui, rect: Rect) {
    let ctx = ui.ctx();
    pass(ctx, |pass, _| {
        pass.cover(ctx, ui.layer_id(), ui.clip_rect(), rect);
    });
}

/// A painter for `layer`, which lies over the island being drawn as a part
/// of it: a clip held above the lanes.
pub fn painter_over(ctx: &Context, layer: LayerId) -> Painter {
    pass(ctx, |pass, _| pass.over(layer));
    ctx.layer_painter(layer)
}

/// A painter for `layer`, which holds what the pointer carries.
pub fn painter_at_pointer(ctx: &Context, layer: LayerId) -> Painter {
    pass(ctx, |pass, window| {
        let carried = egui::DragAndDrop::has_any_payload(ctx);
        pass.place(layer, window.pointer(carried));
    });
    ctx.layer_painter(layer)
}

/// Where a menu asked for at some place opens, in a window that is turned
/// over: to the left of that place, as its own mirror image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opens(Map);

impl Opens {
    /// The menu's `bounds` as it is laid out for them to be drawn there, and
    /// the other way round.
    #[must_use]
    pub fn turn(self, bounds: Rect) -> Rect {
        self.0.rect(bounds)
    }

    /// The same in a window that starts at `origin`, on the monitor.
    #[must_use]
    pub fn on_monitor(self, origin: Pos2) -> Self {
        match self.0 {
            Map::Flip(sum) => Self(Map::Flip(sum + 2.0 * origin.x)),
            Map::Shift(_) => self,
        }
    }
}

/// How a menu asked for at `at`, by the part being drawn, opens; `None`
/// where nothing is turned over.
pub fn opens(ctx: &Context, at: Pos2) -> Option<Opens> {
    pass(ctx, |pass, _| {
        Opens(Map::Flip(pass.drawn_x(ctx, at.x) + at.x))
    })
}

/// The menu in `layer` is drawn as `opens` says.
pub fn place(ctx: &Context, layer: LayerId, opens: Opens) {
    pass(ctx, |pass, _| pass.place(layer, opens.0));
}

/// Where the pointer is for what is drawn in `layer`. It is not where egui
/// has it when it is over another layer that is turned some other way.
pub fn pointer(ctx: &Context, layer: LayerId) -> Option<Pos2> {
    pass(ctx, |pass, window| {
        let map = pass.layer_map(ctx, layer, 0);
        window.drawn().map(|at| map.back(at))
    })
    .flatten()
    .or_else(|| ctx.input(|input| input.pointer.interact_pos()))
}

fn job(galley: &Galley) -> usize {
    Arc::as_ptr(&galley.job) as usize
}

impl Direction {
    fn wants(&self, galley: &Galley) -> bool {
        has_right_to_left(&galley.job.text) && !self.done.contains_key(&job(galley))
    }

    fn key(galley: &Galley, purpose: Use, base: Base) -> Key {
        Key {
            job: job(galley),
            base,
            purpose,
            pixels: galley.pixels_per_point.to_bits(),
        }
    }

    /// The ordered copy of `source`, laid out now if there is none. This is
    /// for while a pass is on: letters new to it are then drawn with it.
    fn order(
        &mut self,
        ctx: &Context,
        source: &Arc<Galley>,
        purpose: Use,
        base: Base,
    ) -> Arc<Galley> {
        let key = Self::key(source, purpose, base);
        let viewport = ctx.viewport_id();
        let frame = *self.frames.entry(viewport).or_default();
        if let Some(entry) = self.kept.get_mut(&key) {
            (entry.viewport, entry.used) = (viewport, frame);
            return entry.ordered.clone();
        }
        let (plain, ordered) = ctx.fonts_mut(|fonts| {
            // egui dims a text by its letters, so its colors are not those of
            // its job then.
            let plain = if purpose == Use::Edited || in_its_colors(source) {
                source.clone()
            } else {
                fonts.layout_job(LayoutJob::clone(&source.job))
            };
            let ordered =
                order::ordered(source, key.base, purpose, &mut |job| fonts.layout_job(job))
                    .map_or_else(|| source.clone(), Arc::new);
            (plain, ordered)
        });
        self.done.insert(job(&ordered), key);
        self.kept.insert(
            key,
            Entry {
                _job: source.job.clone(),
                source: plain,
                ordered: ordered.clone(),
                viewport,
                used: frame,
            },
        );
        ordered
    }

    /// Order a shape's text, if it was laid out in time.
    fn swap(&mut self, shape: &mut Shape, base: Base) {
        match shape {
            Shape::Text(text) if self.wants(&text.galley) => {
                let key = Self::key(&text.galley, Use::Shown, base);
                let Some(entry) = self.kept.get_mut(&key) else {
                    self.late.push((text.galley.clone(), base));
                    return;
                };
                if let Some(frame) = self.frames.get(&entry.viewport) {
                    entry.used = *frame;
                }
                text.galley = if Arc::ptr_eq(&entry.source, &text.galley) {
                    entry.ordered.clone()
                } else {
                    as_drawn(&entry.source, &entry.ordered, &text.galley)
                };
            }
            Shape::Vec(shapes) => shapes.iter_mut().for_each(|shape| self.swap(shape, base)),
            _ => {}
        }
    }

    /// Order a shape's text and move the shape by `map`.
    fn turn(
        &mut self,
        clipped: &mut ClippedShape,
        map: Map,
        base: Base,
        outer: Option<(Rect, Map)>,
    ) {
        self.swap(&mut clipped.shape, base);
        if map.flips() {
            self.turn_rows(&mut clipped.shape);
        }
        map.clipped(clipped, outer);
    }

    /// Set the rows of a text that was not ordered to its other side; in an
    /// ordered one they are there.
    fn turn_rows(&self, shape: &mut Shape) {
        match shape {
            Shape::Text(text) if !self.done.contains_key(&job(&text.galley)) => {
                if let Some(turned) = mirror::rows(&text.galley) {
                    text.galley = Arc::new(turned);
                }
            }
            Shape::Vec(shapes) => shapes.iter_mut().for_each(|shape| self.turn_rows(shape)),
            _ => {}
        }
    }

    fn collect(&self, shape: &Shape, base: Base, found: &mut Vec<(Arc<Galley>, Base)>) {
        match shape {
            Shape::Text(text) if self.wants(&text.galley) => {
                found.push((text.galley.clone(), base));
            }
            Shape::Vec(shapes) => {
                (shapes.iter()).for_each(|shape| self.collect(shape, base, found));
            }
            _ => {}
        }
    }

    /// Lay out what a pass that is not turned over drew.
    fn keep_way(&mut self, ctx: &Context) {
        let mut layers: Vec<LayerId> = ctx.memory(|memory| memory.layer_ids().collect());
        if !layers.contains(&LayerId::background()) {
            layers.push(LayerId::background());
        }
        let mut found = std::mem::take(&mut self.late);
        let shapes = ctx.graphics(|graphics| {
            let lists = layers.iter().filter_map(|layer| graphics.get(*layer));
            lists
                .map(|list| {
                    let entries = list.all_entries();
                    let count = entries.len();
                    entries.for_each(|entry| self.collect(&entry.shape, None, &mut found));
                    count
                })
                .sum()
        });
        self.seen = (shapes, !found.is_empty());
        for (galley, base) in found {
            let _ = self.order(ctx, &galley, Use::Shown, base);
        }
    }

    /// Move everything a pass drew to where a window that runs right to left
    /// has it.
    fn turn_over(&mut self, ctx: &Context, pass: &Pass, maps: &Maps) {
        // For each shape of a layer, the innermost region it is in.
        let inside: Vec<Vec<Option<usize>>> = ctx.graphics(|graphics| {
            let count = |layer| {
                graphics
                    .get(layer)
                    .map_or(0, |list| list.all_entries().len())
            };
            (maps.layers.iter())
                .map(|(layer, _)| vec![None; count(*layer)])
                .collect()
        });
        let mut layers: Vec<(LayerId, Map, Vec<Option<usize>>)> = (maps.layers.iter())
            .zip(inside)
            .map(|((layer, map), inside)| (*layer, *map, inside))
            .collect();
        for (index, region) in pass.regions.iter().enumerate() {
            if let Some((.., inside)) = layers.iter_mut().find(|(id, ..)| *id == region.layer) {
                let end = region.shapes.end.min(inside.len());
                if let Some(within) = inside.get_mut(region.shapes.start..end) {
                    within.fill(Some(index));
                }
            }
        }
        let base = |map: Map, inside: Option<usize>| {
            let kind = inside.and_then(|index| Some(pass.regions.get(index)?.kind));
            match kind {
                Some(Kind::Island) => None,
                Some(_) => Some(1),
                None => map.flips().then_some(1),
            }
        };
        let mut found = std::mem::take(&mut self.late);
        ctx.graphics(|graphics| {
            for (layer, map, inside) in &layers {
                let entries = graphics.get(*layer).map(|list| list.all_entries());
                for (entry, inside) in entries.into_iter().flatten().zip(inside) {
                    self.collect(&entry.shape, base(*map, *inside), &mut found);
                }
            }
        });
        for (galley, base) in found {
            let _ = self.order(ctx, &galley, Use::Shown, base);
        }
        ctx.graphics_mut(|graphics| {
            for (layer, map, inside) in &layers {
                let Some(list) = graphics.get_mut(*layer).filter(|_| !inside.is_empty()) else {
                    continue;
                };
                for (index, region) in inside.iter().enumerate() {
                    let base = base(*map, *region);
                    let place = region.map_or(*map, |region| maps.region(region));
                    // Only a part that goes another way than what is around
                    // it is cut on another side.
                    let outer = region
                        .and_then(|region| pass.regions.get(region))
                        .filter(|_| place != *map)
                        .map(|region| (region.outer, *map));
                    list.mutate_shape(ShapeIdx(index), |clipped| {
                        self.turn(clipped, place, base, outer);
                    });
                }
                list.mutate_shape(ShapeIdx(0), |clipped| {
                    let first = std::mem::replace(&mut clipped.shape, Shape::Noop);
                    let placed = Shape::Callback(PaintCallback {
                        rect: Rect::NOTHING,
                        callback: Arc::new(Placed(inside.len())),
                    });
                    clipped.shape = Shape::Vec(vec![placed, first]);
                });
            }
        });
    }

    /// Hand over the shapes of a pass that was turned over, less the marks
    /// [`Self::turn_over`] left. What has none was painted where nobody could
    /// list it.
    fn hand_over(&mut self, shapes: &mut [ClippedShape], window: Map) {
        let mut placed = 0_usize;
        for clipped in shapes {
            if let Some(count) = take_mark(&mut clipped.shape) {
                placed = count;
            }
            if placed == 0 {
                self.turn(clipped, window, Some(1), None);
            }
            placed = placed.saturating_sub(1);
        }
    }

    /// Let go of what has not been drawn for a while, and of what a window
    /// that is closed drew.
    fn drop_unused(&mut self) {
        let before = self.kept.len();
        self.kept.retain(|_, entry| {
            let frame = self.frames.get(&entry.viewport);
            frame.is_some_and(|frame| frame - entry.used <= KEPT)
        });
        if self.kept.len() != before {
            let kept = &self.kept;
            self.done.retain(|_, key| kept.contains_key(key));
        }
    }
}

impl egui::Plugin for Direction {
    fn debug_name(&self) -> &'static str {
        "direction"
    }

    /// Turn the pointer to where what is under it was laid out.
    fn input_hook(&mut self, ctx: &Context, input: &mut RawInput) {
        let viewport = input.viewport_id;
        if let Some(again) = self.drawing.iter().position(|id| *id == viewport) {
            self.drawing.truncate(again);
        }
        self.drawing.push(viewport);
        let window = self.windows.entry(viewport).or_default();
        window.input(ctx, input);
    }

    fn on_begin_pass(&mut self, ui: &mut Ui) {
        let viewport = ui.ctx().viewport_id();
        if let Some(again) = self
            .passes
            .iter()
            .position(|pass| pass.viewport == viewport)
        {
            self.passes.truncate(again);
        }
        self.passes.push(Pass::new(viewport));
        if let Some(window) = self.windows.get(&viewport) {
            window.begun(ui.ctx());
        }
    }

    /// Lay out what the pass drew, while its fonts can still be added to.
    fn on_end_pass(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let viewport = ctx.viewport_id();
        let pass = self.passes.pop();
        let pass = pass
            .filter(|pass| pass.viewport == viewport)
            .unwrap_or_else(|| Pass::new(viewport));
        if right_to_left() {
            let maps = pass.maps(&ctx);
            self.turn_over(&ctx, &pass, &maps);
            let window = self.windows.entry(viewport).or_default();
            window.over(&ctx, &pass, &maps);
            let turned = Turned::new(&ctx, &pass, &maps, window);
            self.turned.insert(viewport, turned);
        } else {
            self.keep_way(&ctx);
            self.windows.entry(viewport).or_default().plain(&ctx);
        }
        let carried = egui::DragAndDrop::has_any_payload(&ctx);
        if self
            .windows
            .get(&viewport)
            .is_some_and(|window| window.stale(carried))
        {
            ctx.request_repaint();
        }
    }

    fn output_hook(&mut self, ctx: &Context, output: &mut FullOutput) {
        let viewport = self.drawing.pop();
        if let Some(viewport) = viewport {
            *self.frames.entry(viewport).or_default() += 1;
        }
        self.windows.retain(|id, _| {
            Some(*id) == viewport
                || self.drawing.contains(id)
                || output.viewport_output.contains_key(id)
        });
        let windows = &self.windows;
        self.frames.retain(|id, _| windows.contains_key(id));
        self.drop_unused();
        let turned = viewport.and_then(|viewport| self.turned.remove(&viewport));
        let (shapes, found) = std::mem::take(&mut self.seen);
        if let Some(turned) = turned {
            self.hand_over(&mut output.shapes, turned.window);
            turned.tell(viewport, output);
        } else if !found && shapes == output.shapes.len() {
            return;
        } else {
            for ClippedShape { shape, .. } in &mut output.shapes {
                self.swap(shape, None);
            }
        }
        if !self.late.is_empty() {
            // Drawn by the pass that follows, before anyone sees this one, or
            // by the next frame when this one has no pass left.
            ctx.request_repaint();
            let reasons = &mut output.platform_output.request_discard_reasons;
            // i18n: not shown: why egui does the frame again, for its debug view.
            reasons.push(egui::RepaintCause::new_reason("text to put in order"));
        }
    }
}

/// The count [`Direction::turn_over`] left before a layer's first shape, if
/// this is one. The shape is then as it was.
fn take_mark(shape: &mut Shape) -> Option<usize> {
    let Shape::Vec(shapes) = shape else {
        return None;
    };
    let [Shape::Callback(mark), _] = shapes.as_slice() else {
        return None;
    };
    let Placed(count) = mark.callback.downcast_ref()?;
    let count = *count;
    *shape = shapes.pop().unwrap_or(Shape::Noop);
    Some(count)
}

impl Turned {
    fn new(ctx: &Context, pass: &Pass, maps: &Maps, window: &Window) -> Self {
        let focused = ctx.memory(|memory| memory.focused());
        let (focus, nodes) = ctx.viewport(|viewport| {
            let widgets = &viewport.this_pass.widgets;
            let focus = focused
                .and_then(|id| widgets.order(id))
                .map(|(layer, order)| maps.widget(pass, layer, order));
            let mut nodes = HashMap::new();
            if viewport.this_pass.accesskit_state.is_some() {
                let held = widgets.layers();
                let held = held.map(|(layer, widgets)| (*layer, widgets.len()));
                let drawn = maps.widgets(pass, held);
                for (layer, widgets) in widgets.layers() {
                    let maps = drawn.get(layer).into_iter().flatten();
                    nodes.extend(
                        (widgets.iter().zip(maps))
                            .map(|(widget, map)| (widget.id.accesskit_id(), *map)),
                    );
                }
            }
            (focus, nodes)
        });
        let all = places::window(ctx);
        Self {
            window: all,
            pointer: window.pointer(egui::DragAndDrop::has_any_payload(ctx)),
            focus: focus.unwrap_or(all),
            nodes,
        }
    }

    /// Say where things are drawn to those who look at them from outside:
    /// the system's input method, a screen reader and the window's frame.
    fn tell(&self, viewport: Option<ViewportId>, output: &mut FullOutput) {
        let said = &mut output.platform_output;
        if let Some(ime) = &mut said.ime {
            ime.rect = self.focus.rect(ime.rect);
            ime.cursor_rect = self.focus.rect(ime.cursor_rect);
        }
        if let Some(update) = &mut said.accesskit_update {
            self.place_nodes(update);
        }
        if !self.pointer.flips() {
            return;
        }
        said.cursor_icon = mirror::cursor(said.cursor_icon);
        let window = viewport.and_then(|viewport| output.viewport_output.get_mut(&viewport));
        for command in window.into_iter().flat_map(|window| &mut window.commands) {
            if let ViewportCommand::BeginResize(edge) = command {
                *edge = mirror::edge(*edge);
            }
        }
    }

    /// A node that is no widget is drawn as the one it belongs to.
    fn place_nodes(&self, update: &mut accesskit::TreeUpdate) {
        let mut maps: HashMap<accesskit::NodeId, Map> = HashMap::new();
        let children: HashMap<accesskit::NodeId, Vec<accesskit::NodeId>> = (update.nodes.iter())
            .map(|(id, node)| (*id, node.children().to_vec()))
            .collect();
        let root = update.tree.as_ref().map(|tree| tree.root);
        let mut next: Vec<(accesskit::NodeId, Map)> =
            root.into_iter().map(|root| (root, self.window)).collect();
        while let Some((id, around)) = next.pop() {
            let map = self.nodes.get(&id).copied().unwrap_or(around);
            if maps.insert(id, map).is_none() {
                let children = children.get(&id).into_iter().flatten();
                next.extend(children.map(|child| (*child, map)));
            }
        }
        for (id, node) in &mut update.nodes {
            let Some(bounds) = node.bounds() else {
                continue;
            };
            let map = maps.get(id).copied().unwrap_or(self.window);
            #[allow(clippy::cast_possible_truncation)]
            let drawn = map.rect(Rect::from_x_y_ranges(
                bounds.x0 as f32..=bounds.x1 as f32,
                bounds.y0 as f32..=bounds.y1 as f32,
            ));
            node.set_bounds(accesskit::Rect {
                x0: drawn.left().into(),
                x1: drawn.right().into(),
                ..bounds
            });
        }
    }
}

/// Whether a text has no other colors than its job says.
fn in_its_colors(galley: &Galley) -> bool {
    let mut known = vec![Color32::TRANSPARENT];
    for section in &galley.job.sections {
        let format = &section.format;
        for color in [
            format.color,
            format.background,
            format.underline.color,
            format.strikethrough.color,
        ] {
            if !known.contains(&color) {
                known.push(color);
            }
        }
    }
    let mut rows = galley.rows.iter();
    rows.all(|row| {
        let mut vertices = row.visuals.mesh.vertices.iter();
        vertices.all(|vertex| known.contains(&vertex.color))
    })
}

/// The colors that `drawn`, a copy of `source`, was given for others: dimmed
/// ones. One that became several, as where a part is selected, is left out.
fn new_colors(source: &Galley, drawn: &Galley) -> Vec<(Color32, Color32)> {
    let mut found: Vec<(Color32, Option<Color32>)> = Vec::new();
    for (source, drawn) in source.rows.iter().zip(&drawn.rows) {
        let had = &source.visuals.mesh.vertices;
        for (had, has) in had.iter().zip(&drawn.visuals.mesh.vertices) {
            match found.iter_mut().find(|(color, _)| *color == had.color) {
                Some((_, new)) if *new != Some(has.color) => *new = None,
                Some(_) => {}
                None => found.push((had.color, Some(has.color))),
            }
        }
    }
    let changed = found
        .into_iter()
        .filter_map(|(had, has)| Some((had, has.filter(|has| *has != had)?)));
    changed.collect()
}

/// `ordered` as `drawn`, a copy of `source`, was changed to look: in the
/// colors of a widget that is disabled or faded, and with its selection.
fn as_drawn(source: &Galley, ordered: &Arc<Galley>, drawn: &Galley) -> Arc<Galley> {
    let colors = new_colors(source, drawn);
    let marked = source.rows.iter().zip(&drawn.rows).any(|(source, drawn)| {
        drawn.visuals.mesh.vertices.len() > source.visuals.mesh.vertices.len()
    });
    if colors.is_empty() && !marked {
        return ordered.clone();
    }
    let mut with = Galley::clone(ordered);
    if !colors.is_empty() {
        for row in &mut with.rows {
            for vertex in &mut Arc::make_mut(&mut row.row).visuals.mesh.vertices {
                if let Some((_, new)) = colors.iter().find(|(had, _)| *had == vertex.color) {
                    vertex.color = *new;
                }
            }
        }
    }
    if marked {
        select(source, &mut with, drawn);
    }
    Arc::new(with)
}

/// Give `with` the selection that `drawn`, a copy of `source`, was given:
/// egui adds it to the mesh of each row, behind the letters. It stands where
/// egui has it, in the order typed.
fn select(source: &Galley, with: &mut Galley, drawn: &Galley) {
    for ((row, source), drawn) in with.rows.iter_mut().zip(&source.rows).zip(&drawn.rows) {
        let had = source.row.visuals.mesh.vertices.len();
        let Some(added) = drawn.row.visuals.mesh.vertices.get(had..) else {
            continue;
        };
        let [first, _, _, last] = added else { continue };
        let moved = source.pos.x - row.pos.x;
        let behind = Rect::from_two_pos(first.pos, last.pos).translate(vec2(moved, 0.0));
        let color = first.color;
        let visuals = &mut Arc::make_mut(&mut row.row).visuals;
        let indices = visuals.mesh.indices.len();
        visuals.mesh.add_colored_rect(behind, color);
        if let Some(letters) = visuals.mesh.indices.get_mut(visuals.glyph_index_start..) {
            letters.rotate_right(letters.len().min(6));
        }
        debug_assert_eq!(visuals.mesh.indices.len(), indices + 6);
        visuals.mesh_bounds |= behind;
    }
    order::measure(with);
}

/// How a text field's letters are drawn.
#[derive(Clone, Debug)]
pub struct Letters {
    pub font: FontId,
    pub ink: Color32,
    /// Whether the field takes several lines.
    pub lines: bool,
    /// Whether dots stand for them.
    pub hidden: bool,
}

impl Letters {
    /// One line of a field that is given no font.
    #[must_use]
    pub fn body(ui: &Ui, ink: Color32) -> Self {
        Self {
            font: egui::TextStyle::Body.resolve(ui.style()),
            ink,
            lines: false,
            hidden: false,
        }
    }
}

/// What a field showed last, so the caret stays lit while it moves.
#[derive(Clone, Copy)]
struct Caret {
    range: CCursorRange,
    since: f64,
}

/// Show the text field that `field` builds for `text`, with the caret and
/// clicks at the letters as they are seen when the text has a letter that
/// runs right to left. `letters` are what the field is built with.
pub fn edit(
    ui: &mut Ui,
    text: &mut String,
    letters: &Letters,
    field: impl for<'t> FnOnce(&'t mut String) -> TextEdit<'t>,
) -> Response {
    install(ui.ctx());
    let turned = turns(ui);
    let opened = open(ui, Rect::NOTHING, Kind::Field);
    let response = if letters.hidden || !has_right_to_left(text) {
        if turned {
            // A line that is longer than its field has to start at 0 for egui
            // to keep the caret in sight.
            let side = if letters.lines {
                Align::RIGHT
            } else {
                Align::LEFT
            };
            let mut layouter = |ui: &Ui, text: &dyn TextBuffer, width: f32| {
                lay_out(ui, letters, text, width, side)
            };
            ui.add(to_its_side(field(text)).layouter(&mut layouter))
        } else {
            ui.add(field(text))
        }
    } else {
        edit_as_seen(ui, text, letters, turned, field)
    };
    close(ui, opened, Some(response.rect));
    response
}

/// `field` with its text at the side of a window that is turned over where
/// it would begin: the field itself is not.
fn to_its_side(field: TextEdit<'_>) -> TextEdit<'_> {
    field.align(Align2::RIGHT_TOP)
}

/// A field's text, laid out as egui does it, with its rows at `side`.
fn lay_out(
    ui: &Ui,
    letters: &Letters,
    text: &dyn TextBuffer,
    width: f32,
    side: Align,
) -> Arc<Galley> {
    let (font, mut text) = (letters.font.clone(), text.as_str().to_owned());
    if letters.hidden {
        let dot = egui::epaint::text::PASSWORD_REPLACEMENT_CHAR;
        text = std::iter::repeat_n(dot, text.chars().count()).collect();
    }
    let mut job = if letters.lines {
        LayoutJob::simple(text, font, letters.ink, width)
    } else {
        LayoutJob::simple_singleline(text, font, letters.ink)
    };
    job.halign = side;
    job.keep_trailing_whitespace = true;
    let line = ui.fonts_mut(|fonts| fonts.row_height(&letters.font));
    for section in &mut job.sections {
        section.format.line_height = Some(line + ui.spacing().extra_text_line_spacing);
    }
    ui.fonts_mut(|fonts| fonts.layout_job(job))
}

fn edit_as_seen(
    ui: &mut Ui,
    text: &mut String,
    letters: &Letters,
    turned: bool,
    field: impl for<'t> FnOnce(&'t mut String) -> TextEdit<'t>,
) -> Response {
    let line = ui.fonts_mut(|fonts| fonts.row_height(&letters.font));
    let base = turned.then_some(1);
    let mut layouter = |ui: &Ui, text: &dyn TextBuffer, width: f32| {
        let galley = lay_out(ui, letters, text, width, Align::LEFT);
        if !has_right_to_left(galley.text()) {
            return galley;
        }
        let ctx = ui.ctx();
        ctx.with_plugin(|direction: &mut Direction| {
            direction.order(ctx, &galley, Use::Edited, base)
        })
        .unwrap_or(galley)
    };
    // egui's own caret and selection are left out, and drawn below.
    let behind = ui.painter().add(Shape::Noop);
    let shown = ui.visuals().clone();
    let hidden = ui.visuals_mut();
    hidden.selection.bg_fill = Color32::TRANSPARENT;
    hidden.selection.stroke.color = letters.ink;
    hidden.text_cursor.stroke = Stroke::NONE;
    let field = field(text).layouter(&mut layouter);
    let field = if turned { to_its_side(field) } else { field };
    let mut output = field.show(ui);
    *ui.visuals_mut() = shown;

    let response = output.response.response.clone();
    let galley = output.galley.clone();
    let kept = response.id.with("right to left caret");
    let had: Option<Caret> = ui.data(|data| data.get_temp(kept));
    let mut moved = false;
    if let Some(pointer) = response.interact_pointer_pos() {
        let at = cursor_at(&galley, pointer - output.galley_pos);
        let dragged = ui.is_being_dragged(response.id);
        moved = output
            .state
            .cursor
            .pointer_interaction(ui, &response, at, &galley, dragged);
    } else if letters.lines
        && response.has_focus()
        && let Some(range) = had.and_then(|had| stepped(ui, &galley, had.range))
    {
        output.state.cursor.set_char_range(Some(range));
        moved = true;
    }
    if moved {
        output.state.clone().store(ui.ctx(), response.id);
    }

    let range = output.state.cursor.range(&galley);
    let Some(range) = range.filter(|_| response.has_focus()) else {
        ui.data_mut(|data| data.remove::<Caret>(kept));
        return response;
    };
    let now = ui.input(|input| input.time);
    let since = match had {
        Some(had) if had.range == range && !response.changed() && !moved => had.since,
        _ => now,
    };
    ui.data_mut(|data| data.insert_temp(kept, Caret { range, since }));
    let painter = ui.painter_at(output.text_clip_rect.expand(1.0));
    let offset = output.galley_pos.to_vec2();
    let marked = selection(&galley, &range)
        .into_iter()
        .map(|rect| Shape::rect_filled(rect.translate(offset), 0.0, ui.visuals().selection.bg_fill))
        .collect();
    painter.set(behind, Shape::Vec(marked));
    if ui.input(|input| input.focused) {
        let mut caret = galley.pos_from_cursor(range.primary).translate(offset);
        caret.max.y = caret.max.y.max(caret.min.y + line);
        let lit = now - since;
        egui::text_selection::visuals::paint_text_cursor(ui, &painter, caret.expand(1.5), lit);
    }
    response
}

/// The caret after an arrow up or down pressed this frame, from where it was
/// seen before; `None` for any other key, and off the first and last row,
/// where egui has its own way.
fn stepped(ui: &Ui, galley: &Galley, from: CCursorRange) -> Option<CCursorRange> {
    let (up, modifiers) = ui.input(|input| {
        input.events.iter().rev().find_map(|event| match event {
            egui::Event::Key {
                key: key @ (egui::Key::ArrowUp | egui::Key::ArrowDown),
                pressed: true,
                modifiers,
                ..
            } => Some((*key == egui::Key::ArrowUp, *modifiers)),
            _ => None,
        })
    })?;
    if modifiers.command || modifiers.alt || modifiers.ctrl {
        return None;
    }
    let row = galley.layout_from_cursor(from.primary).row;
    let row = if up { row.checked_sub(1)? } else { row + 1 };
    let to = galley.rows.get(row)?;
    let x = galley.pos_from_cursor(from.primary).center().x;
    let y = to.rect_without_leading_space().center().y;
    let primary = cursor_at(galley, vec2(x, y));
    Some(CCursorRange {
        primary,
        secondary: if modifiers.shift {
            from.secondary
        } else {
            primary
        },
        h_pos: None,
    })
}

/// The place in the text nearest to `at` in an ordered text's galley: on
/// the side of a letter that was pointed to, whichever way it runs.
fn cursor_at(galley: &Galley, at: Vec2) -> CCursor {
    let mut start = 0;
    let mut nearest = (f32::INFINITY, CCursor::default());
    for row in &galley.rows {
        let (top, bottom) = (row.min_y(), row.max_y());
        let off = (top - at.y).max(at.y - bottom).max(0.0);
        if off < nearest.0 {
            let column = column_at(row, at.x - row.pos.x);
            nearest = (
                off,
                CCursor {
                    index: CharIndex(start + column),
                    // The end of one row is the start of the next.
                    prefer_next_row: column == 0,
                },
            );
        }
        start += row.char_count_including_newline().0;
    }
    nearest.1
}

fn column_at(row: &egui::epaint::text::Row, x: f32) -> usize {
    let mut nearest = (f32::INFINITY, 0);
    for (index, glyph) in row.glyphs.iter().enumerate() {
        let (start, end) = (glyph.pos.x, glyph.pos.x + glyph.advance_width);
        if start == end {
            continue;
        }
        let off = (start.min(end) - x).max(x - start.max(end)).max(0.0);
        if off < nearest.0 {
            let before = (x - start).abs() <= (x - end).abs();
            // Past a letter's marks, which have no width of their own.
            let marks = row.glyphs[index + 1..]
                .iter()
                .take_while(|glyph| glyph.advance_width == 0.0);
            let after = index + 1 + marks.count();
            nearest = (off, if before { index } else { after });
        }
    }
    nearest.1
}

/// What of an ordered text's galley is selected: a box for each stretch of
/// letters that stand together.
fn selection(galley: &Galley, range: &CCursorRange) -> Vec<Rect> {
    let chosen = range.as_sorted_char_range();
    let mut boxes: Vec<Rect> = Vec::new();
    let mut start = 0;
    for row in &galley.rows {
        let place = |x: f32| x + row.pos.x;
        let first = boxes.len();
        let end = start + row.glyphs.len();
        let mut add = |from: f32, to: f32| {
            let (left, right) = (place(from.min(to)), place(from.max(to)));
            let letter = Rect::from_min_max(pos2(left, row.min_y()), pos2(right, row.max_y()));
            match boxes[first..].last_mut() {
                Some(last) if touches(last, &letter) => *last |= letter,
                _ => boxes.push(letter),
            }
        };
        for (index, glyph) in row.glyphs.iter().enumerate() {
            if chosen.contains(&CharIndex(start + index)) && glyph.advance_width != 0.0 {
                add(glyph.pos.x, glyph.pos.x + glyph.advance_width);
            }
        }
        if row.ends_with_newline && chosen.contains(&CharIndex(end)) {
            // The new line, after the last letter.
            let back = row
                .glyphs
                .last()
                .is_some_and(|last| last.advance_width < 0.0);
            let width = row.size.y * if back { -0.5 } else { 0.5 };
            add(row.size.x, row.size.x + width);
        }
        start += row.char_count_including_newline().0;
    }
    boxes
}

fn touches(one: &Rect, other: &Rect) -> bool {
    one.left() <= other.right() + 0.1 && other.left() <= one.right() + 0.1
}

#[cfg(test)]
mod tests;
