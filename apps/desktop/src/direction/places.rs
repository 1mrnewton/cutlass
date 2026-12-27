//! Which parts of a window keep their way when it is turned over, and which
//! of them the pointer is on.
//!
//! egui knows one place for the pointer. A window that is turned over has
//! several: the timeline keeps its way, the panels beside it are flipped, and
//! a menu may lie over both. So each pass is remembered as it was drawn, and
//! where the pointer is follows from what is drawn there.

use std::collections::HashMap;
use std::ops::Range;

use egui::emath::TSTransform;
use egui::{Context, Event, LayerId, Order, PointerButton, Pos2, RawInput, Rect, TouchPhase};

use super::mirror::Map;

/// A part of a window with a way of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// Runs left to right, with all that is in it.
    Island,
    /// A field's text: it is typed in as it lies, and set to its right side.
    Field,
    /// A drawing that is moved and not flipped. The pointer knows nothing of
    /// it.
    Upright,
    /// What lies over an island and runs as the window does.
    Cover,
}

#[derive(Debug)]
pub(super) struct Region {
    pub layer: LayerId,
    pub kind: Kind,
    /// Where it was laid out.
    pub rect: Rect,
    /// What the part around it is cut to.
    pub outer: Rect,
    /// Its shapes, and its widgets, by their place in the layer.
    pub shapes: Range<usize>,
    pub widgets: Range<usize>,
}

/// Why a layer does not run as the window does.
#[derive(Clone, Copy, Debug)]
enum Float {
    /// It was opened from a part that keeps its way.
    From(usize),
    /// It is drawn over such a part, and is as much a part of it.
    With(usize),
    /// Its place was worked out by who drew it.
    Placed(Map),
}

/// What is known of a pass while it is on.
pub(super) struct Pass {
    pub viewport: egui::ViewportId,
    pub regions: Vec<Region>,
    /// The regions being drawn, each with how much every layer held before.
    open: Vec<(usize, Vec<(LayerId, usize)>)>,
    floats: HashMap<LayerId, Float>,
}

/// A layer of the last pass: where it was laid out, and how it was drawn.
struct Layer {
    id: LayerId,
    map: Map,
    /// What the pointer can be on. The background is everywhere.
    rects: Vec<Rect>,
    /// Its regions as they are drawn, each over those before.
    regions: Vec<(Rect, Map)>,
}

impl Layer {
    fn map_at(&self, at: Pos2) -> Map {
        let over = self.regions.iter().rfind(|(rect, _)| rect.contains(at));
        over.map_or(self.map, |(_, map)| *map)
    }

    fn holds(&self, at: Pos2) -> bool {
        let laid = self.map_at(at).back(at);
        self.id.order == Order::Background || self.rects.iter().any(|rect| rect.contains(laid))
    }
}

/// A window between its passes.
#[derive(Default)]
pub(super) struct Window {
    /// The last pass, from the back to the front; none in a window that is
    /// not turned over.
    layers: Vec<Layer>,
    /// Where the pointer is on the glass, and where egui was told it is.
    drawn: Option<Pos2>,
    told: Option<Pos2>,
    down: Vec<PointerButton>,
    /// The map a press began with, which it keeps until it is let go.
    held: Option<Map>,
    touches: HashMap<u64, Map>,
    /// Where layers were moved to for egui to find what the pointer is on.
    moved: Vec<(LayerId, TSTransform)>,
    /// Whether they stay moved for the whole pass.
    stay: bool,
}

impl Window {
    fn under(&self, at: Pos2) -> Map {
        let top = self.layers.iter().rfind(|layer| layer.holds(at));
        top.map_or(Map::NONE, |layer| layer.map_at(at))
    }

    /// The map for a pointer at `at`. Something that is `carried` goes by
    /// what it is over, for that is where it will land.
    fn map_at(&self, at: Pos2, carried: bool) -> Map {
        match self.held {
            Some(held) if !carried => held,
            _ => self.under(at),
        }
    }

    /// How what is under the pointer is drawn.
    pub fn pointer(&self, carried: bool) -> Map {
        self.drawn.map_or(Map::NONE, |at| self.map_at(at, carried))
    }

    fn turned(&self) -> bool {
        !self.layers.is_empty()
    }

    fn tell(&mut self, at: Pos2, map: Map) -> Pos2 {
        let laid = map.back(at);
        self.drawn = Some(at);
        self.told = Some(laid);
        laid
    }

    /// Whether egui has to be told anew where the pointer is: what lies
    /// under it changed though it did not move.
    pub fn stale(&self, carried: bool) -> bool {
        let laid = self.drawn.map(|at| self.map_at(at, carried).back(at));
        laid != self.told
    }

    /// Turn what came in to where it was laid out.
    pub fn input(&mut self, ctx: &Context, input: &mut RawInput) {
        let carried = self.turned() && egui::DragAndDrop::has_any_payload(ctx);
        if self.stale(carried)
            && let Some(at) = self.drawn
        {
            let at = self.tell(at, self.map_at(at, carried));
            input.events.insert(0, Event::PointerMoved(at));
            // Told already, so the loop leaves it alone.
            for event in input.events.iter_mut().skip(1) {
                self.event(event, carried);
            }
        } else {
            for event in &mut input.events {
                self.event(event, carried);
            }
        }
        self.stay = input
            .events
            .iter()
            .any(|event| matches!(event, Event::PointerButton { pressed: false, .. }));
        self.moved.clear();
        if self.turned()
            && let (Some(at), Some(told)) = (self.drawn, self.told)
        {
            for layer in &self.layers {
                let by = told - layer.map_at(at).back(at);
                if layer.id.order != Order::Background && by != egui::Vec2::ZERO {
                    let by = TSTransform::from_translation(by);
                    self.moved.push((layer.id, by));
                }
            }
        }
        self.move_layers(ctx);
    }

    fn event(&mut self, event: &mut Event, carried: bool) {
        match event {
            Event::PointerMoved(pos) => {
                *pos = self.tell(*pos, self.map_at(*pos, carried));
            }
            Event::PointerButton {
                pos,
                button,
                pressed,
                ..
            } => {
                let map = self.map_at(*pos, carried);
                *pos = self.tell(*pos, map);
                self.down.retain(|down| down != button);
                if *pressed {
                    self.down.push(*button);
                    self.held.get_or_insert(map);
                } else if self.down.is_empty() {
                    self.held = None;
                }
            }
            Event::PointerGone => {
                self.drawn = None;
                self.told = None;
            }
            Event::MiddleClickPaste { pos, .. } => *pos = self.map_at(*pos, carried).back(*pos),
            Event::Touch { id, phase, pos, .. } => {
                let map = match phase {
                    TouchPhase::Start => self.under(*pos),
                    _ => (self.touches.get(&id.0).copied()).unwrap_or_else(|| self.under(*pos)),
                };
                match phase {
                    TouchPhase::End | TouchPhase::Cancel => self.touches.remove(&id.0),
                    _ => self.touches.insert(id.0, map),
                };
                *pos = map.back(*pos);
            }
            Event::MouseMoved(delta) | Event::MouseWheel { delta, .. } => {
                *delta = self.pointer(carried).delta(*delta);
            }
            _ => {}
        }
    }

    /// Let egui find each layer where it is drawn: with the pointer where the
    /// part under it was laid out, another layer can seem to lie there too.
    fn move_layers(&self, ctx: &Context) {
        for (layer, by) in &self.moved {
            ctx.set_transform_layer(*layer, *by);
        }
    }

    fn put_back(&self, ctx: &Context) {
        for (layer, _) in &self.moved {
            ctx.set_transform_layer(*layer, TSTransform::IDENTITY);
        }
    }

    /// The pass begins. What is laid out from here on is not to be moved,
    /// save after a click, for a menu to see that it was elsewhere.
    pub fn begun(&self, ctx: &Context) {
        if !self.stay {
            self.put_back(ctx);
        }
    }

    pub fn enter_island(&self, ctx: &Context) {
        self.move_layers(ctx);
    }

    pub fn leave_island(&self, ctx: &Context) {
        self.begun(ctx);
    }

    /// The pass is over: keep where everything was, for what comes in next.
    pub fn over(&mut self, ctx: &Context, pass: &Pass, maps: &Maps) {
        self.put_back(ctx);
        self.moved.clear();
        self.layers = maps
            .layers
            .iter()
            .filter_map(|(id, map)| {
                let rects = if id.order == Order::Background {
                    Vec::new()
                } else {
                    on(ctx, *id)?
                };
                let regions = pass
                    .regions
                    .iter()
                    .enumerate()
                    .filter(|(_, region)| region.layer == *id && region.kind != Kind::Upright)
                    .map(|(index, region)| {
                        let map = maps.region(index);
                        let shown = map.rect(region.rect);
                        // Cut by what is around it, as it is drawn.
                        (shown.intersect(maps.around(region)), map)
                    })
                    .collect();
                Some(Layer {
                    id: *id,
                    map: *map,
                    rects,
                    regions,
                })
            })
            .collect();
        self.layers.sort_by_key(|layer| layer.id.order);
    }

    /// The window is not turned over.
    pub fn plain(&mut self, ctx: &Context) {
        if self.turned() {
            self.put_back(ctx);
            self.moved.clear();
            self.layers.clear();
            self.held = None;
            self.touches.clear();
        }
    }

    /// Where the pointer is on the glass.
    pub fn drawn(&self) -> Option<Pos2> {
        self.drawn
    }
}

/// Where in a layer over the background the pointer can be on something, or
/// `None` when it never is.
fn on(ctx: &Context, layer: LayerId) -> Option<Vec<Rect>> {
    let area = egui::AreaState::load(ctx, layer.id);
    if layer.order == Order::Debug || area.is_some_and(|area| !area.interactable) {
        return None;
    }
    let widgets: Vec<Rect> = ctx.viewport(|viewport| {
        let widgets = viewport.this_pass.widgets.get_layer(layer);
        widgets
            .filter(|widget| widget.visible)
            .map(|widget| widget.interact_rect)
            .collect()
    });
    match area {
        _ if widgets.is_empty() => None,
        Some(area) => Some(vec![area.rect()]),
        None => Some(widgets),
    }
}

/// How every layer and region of a pass is drawn.
pub(super) struct Maps {
    pub layers: Vec<(LayerId, Map)>,
    regions: Vec<Map>,
    window: Map,
}

impl Maps {
    pub fn layer(&self, id: LayerId) -> Map {
        let known = self.layers.iter().find(|(layer, _)| *layer == id);
        known.map_or(self.window, |(_, map)| *map)
    }

    pub fn region(&self, index: usize) -> Map {
        self.regions.get(index).copied().unwrap_or(self.window)
    }

    /// Where what cuts a region is drawn.
    pub fn around(&self, region: &Region) -> Rect {
        self.layer(region.layer).rect(region.outer)
    }

    /// How the widget at `order` in its layer is drawn.
    pub fn widget(&self, pass: &Pass, layer: LayerId, order: usize) -> Map {
        let inside = pass.regions.iter().rposition(|region| {
            region.layer == layer && region.kind != Kind::Upright && region.widgets.contains(&order)
        });
        inside.map_or_else(|| self.layer(layer), |index| self.region(index))
    }

    /// How each widget of a pass is drawn, as [`Self::widget`] says of one,
    /// for layers that hold so many. A long chat has a region for each run of
    /// words, so they are gone through once and not for every widget.
    pub fn widgets(
        &self,
        pass: &Pass,
        layers: impl Iterator<Item = (LayerId, usize)>,
    ) -> HashMap<LayerId, Vec<Map>> {
        let mut widgets: HashMap<LayerId, Vec<Map>> = layers
            .map(|(layer, count)| (layer, vec![self.layer(layer); count]))
            .collect();
        for (index, region) in pass.regions.iter().enumerate() {
            if region.kind == Kind::Upright {
                continue;
            }
            // One begun later lies in or after those before it.
            if let Some(maps) = widgets.get_mut(&region.layer) {
                let end = region.widgets.end.min(maps.len());
                if let Some(within) = maps.get_mut(region.widgets.start..end) {
                    within.fill(self.region(index));
                }
            }
        }
        widgets
    }
}

pub(super) fn window(ctx: &Context) -> Map {
    let window = ctx.viewport_rect();
    Map::Flip(window.left() + window.right())
}

fn shapes_in(ctx: &Context, layer: LayerId) -> usize {
    ctx.graphics(|graphics| graphics.get(layer).map_or(0, |list| list.next_idx().0))
}

fn widgets_in(ctx: &Context, layer: LayerId) -> usize {
    ctx.viewport(|viewport| viewport.this_pass.widgets.get_layer(layer).count())
}

/// How much each layer over the background holds.
fn held(ctx: &Context) -> Vec<(LayerId, usize)> {
    let layers: Vec<LayerId> = ctx.memory(|memory| memory.layer_ids().collect());
    layers
        .into_iter()
        .filter(|layer| layer.order != Order::Background)
        .map(|layer| (layer, shapes_in(ctx, layer)))
        .collect()
}

impl Pass {
    pub fn new(viewport: egui::ViewportId) -> Self {
        Self {
            viewport,
            regions: Vec::new(),
            open: Vec::new(),
            floats: HashMap::new(),
        }
    }

    /// The part being drawn in `layer` that keeps its way, if one is.
    fn keeping(&self, layer: LayerId) -> Option<&Region> {
        self.open
            .iter()
            .filter_map(|(index, _)| self.regions.get(*index))
            .rfind(|region| region.layer == layer && region.kind != Kind::Cover)
    }

    /// Whether what is now drawn in `layer` will be turned over.
    pub fn turns(&self, layer: LayerId) -> bool {
        self.keeping(layer).is_none()
            && !matches!(
                self.floats.get(&layer),
                Some(Float::With(_) | Float::Placed(Map::Shift(_)))
            )
    }

    /// Begin a region. In one that keeps its way already there is nothing to
    /// begin.
    pub fn open(
        &mut self,
        ctx: &Context,
        layer: LayerId,
        outer: Rect,
        rect: Rect,
        kind: Kind,
    ) -> Option<usize> {
        if !self.turns(layer) {
            return None;
        }
        let index = self.regions.len();
        let shapes = shapes_in(ctx, layer);
        let widgets = match kind {
            // It has none, and there are many of its kind.
            Kind::Upright => 0,
            _ => widgets_in(ctx, layer),
        };
        self.regions.push(Region {
            layer,
            kind,
            rect,
            outer,
            shapes: shapes..usize::MAX,
            widgets: widgets..usize::MAX,
        });
        let before = match kind {
            Kind::Island | Kind::Field => held(ctx),
            Kind::Upright | Kind::Cover => Vec::new(),
        };
        self.open.push((index, before));
        Some(index)
    }

    /// End the region `index`, which turned out to be at `rect` if that was
    /// not known before.
    pub fn close(&mut self, ctx: &Context, index: usize, rect: Option<Rect>) {
        let Some(region) = self.regions.get_mut(index) else {
            return;
        };
        region.shapes.end = shapes_in(ctx, region.layer);
        if region.kind != Kind::Upright {
            region.widgets.end = widgets_in(ctx, region.layer);
        }
        region.rect = rect.unwrap_or(region.rect);
        let own = region.layer;
        let keeps = matches!(region.kind, Kind::Island | Kind::Field);
        let Some(at) = self.open.iter().rposition(|(open, _)| *open == index) else {
            return;
        };
        let (_, before) = self.open.remove(at);
        if !keeps {
            return;
        }
        for (layer, now) in held(ctx) {
            let had = before.iter().find(|(known, _)| *known == layer);
            if layer != own && now > had.map_or(0, |(_, had)| *had) {
                self.floats.entry(layer).or_insert(Float::From(index));
            }
        }
    }

    /// Where the widgets of the region `index`, still being drawn, are.
    pub fn filled(&self, ctx: &Context, index: usize) -> Option<Rect> {
        let region = self.regions.get(index)?;
        let filled = ctx.viewport(|viewport| {
            let widgets = viewport.this_pass.widgets.get_layer(region.layer);
            widgets
                .skip(region.widgets.start)
                .map(|widget| widget.rect)
                .reduce(|all, rect| all | rect)
        });
        filled.filter(|filled| filled.is_finite())
    }

    /// From here on nothing in `layer`'s regions counts but what comes after:
    /// it was all covered.
    pub fn cover(&mut self, ctx: &Context, layer: LayerId, outer: Rect, rect: Rect) {
        if let Some(index) = self.open(ctx, layer, outer, rect, Kind::Cover) {
            self.close(ctx, index, None);
        }
    }

    /// `layer` is painted over the part now being drawn, as part of it.
    pub fn over(&mut self, layer: LayerId) {
        let keeps = self
            .open
            .iter()
            .rfind(|(index, _)| {
                (self.regions.get(*index)).is_some_and(|region| region.kind == Kind::Island)
            })
            .map(|(index, _)| *index);
        if let Some(index) = keeps {
            self.floats.insert(layer, Float::With(index));
        }
    }

    pub fn place(&mut self, layer: LayerId, map: Map) {
        self.floats.insert(layer, Float::Placed(map));
    }

    /// Where the part now being drawn has `x`.
    pub fn drawn_x(&self, ctx: &Context, x: f32) -> f32 {
        let at = Pos2::new(x, 0.0);
        let inner = self.open.iter().rev().find_map(|(index, _)| {
            let region = self.regions.get(*index)?;
            (region.kind == Kind::Island).then_some(*index)
        });
        let map = match inner {
            Some(index) => self.region_map(ctx, index, 0),
            None => window(ctx),
        };
        map.pos(at).x
    }

    fn region_map(&self, ctx: &Context, index: usize, depth: usize) -> Map {
        let Some(region) = self.regions.get(index) else {
            return window(ctx);
        };
        let layer = self.layer_map(ctx, region.layer, depth + 1);
        match region.kind {
            Kind::Cover => layer,
            Kind::Island | Kind::Field | Kind::Upright => layer.keeping(region.rect),
        }
    }

    pub fn layer_map(&self, ctx: &Context, layer: LayerId, depth: usize) -> Map {
        let window = window(ctx);
        // A menu opened from a menu opened from a part, and so on.
        if depth > 16 {
            return window;
        }
        match self.floats.get(&layer) {
            None => window,
            Some(Float::Placed(map)) => *map,
            Some(Float::With(index)) => self.region_map(ctx, *index, depth),
            Some(Float::From(index)) => {
                let from = self.region_map(ctx, *index, depth);
                let Some(place) = ctx.memory(|memory| memory.area_rect(layer.id)) else {
                    return from;
                };
                // It opens where it would beside that part, and is turned
                // over in its own place there.
                let screen = ctx.viewport_rect();
                let drawn = from.rect(place);
                let by = (screen.right() - drawn.right()).min(0.0);
                let by = by.max(screen.left() - drawn.left());
                Map::Flip(drawn.left() + by + place.right())
            }
        }
    }

    pub fn maps(&self, ctx: &Context) -> Maps {
        let mut layers: Vec<LayerId> = ctx.memory(|memory| memory.layer_ids().collect());
        let drawn_on: Vec<LayerId> =
            ctx.viewport(|viewport| viewport.this_pass.widgets.layer_ids().collect());
        let more = [LayerId::background()].into_iter().chain(drawn_on);
        for layer in more.chain(self.floats.keys().copied()) {
            if !layers.contains(&layer) {
                layers.push(layer);
            }
        }
        Maps {
            layers: layers
                .into_iter()
                .map(|layer| (layer, self.layer_map(ctx, layer, 0)))
                .collect(),
            regions: (0..self.regions.len())
                .map(|index| self.region_map(ctx, index, 0))
                .collect(),
            window: window(ctx),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn region(layer: LayerId, kind: Kind, widgets: Range<usize>) -> Region {
        Region {
            layer,
            kind,
            rect: Rect::ZERO,
            outer: Rect::ZERO,
            shapes: 0..0,
            widgets,
        }
    }

    /// `regions`, each with a map of its own.
    fn drawn(regions: Vec<Region>) -> (Pass, Maps) {
        #[allow(clippy::cast_precision_loss)]
        let maps = Maps {
            layers: vec![(LayerId::background(), Map::Flip(-1.0))],
            regions: (0..regions.len())
                .map(|index| Map::Shift(index as f32))
                .collect(),
            window: Map::Flip(-2.0),
        };
        let mut pass = Pass::new(egui::ViewportId::ROOT);
        pass.regions = regions;
        (pass, maps)
    }

    #[test]
    fn all_widgets_at_once_are_drawn_as_each_of_them_is() {
        let (back, menu) = (LayerId::background(), LayerId::debug());
        let (pass, maps) = drawn(vec![
            region(back, Kind::Island, 1..6),
            // In the first, then over nothing, then not one of the widgets'.
            region(back, Kind::Cover, 2..4),
            region(menu, Kind::Field, 0..1),
            region(back, Kind::Upright, 0..usize::MAX),
            region(back, Kind::Field, 7..7),
            // Never ended, and begun past the last widget.
            region(back, Kind::Island, 8..usize::MAX),
            region(back, Kind::Island, 40..usize::MAX),
        ]);
        let all = maps.widgets(&pass, [(back, 10), (menu, 3)].into_iter());
        for (layer, count) in [(back, 10), (menu, 3)] {
            let each: Vec<Map> = (0..count)
                .map(|order| maps.widget(&pass, layer, order))
                .collect();
            assert_eq!(all[&layer], each);
        }
        let own = [-1.0, 0.0, 1.0, 1.0, 0.0, 0.0, -1.0, -1.0, 5.0, 5.0];
        let shown = own.map(|at| {
            if at < 0.0 {
                Map::Flip(at)
            } else {
                Map::Shift(at)
            }
        });
        assert_eq!(all[&back], shown);
    }

    /// Each widget looking through all regions is five thousand million
    /// steps here, which takes minutes; going through them once takes none.
    #[test]
    fn a_chat_of_very_many_parts_is_gone_through_once() {
        const MANY: usize = 100_000;
        let back = LayerId::background();
        let regions = (0..MANY).map(|at| region(back, Kind::Island, at..at + 1));
        let (pass, maps) = drawn(regions.collect());
        let from = std::time::Instant::now();
        let all = maps.widgets(&pass, [(back, MANY)].into_iter());
        assert!(from.elapsed().as_secs() < 5, "{:?}", from.elapsed());
        assert_eq!(all[&back].last(), Some(&maps.region(MANY - 1)));
    }
}
