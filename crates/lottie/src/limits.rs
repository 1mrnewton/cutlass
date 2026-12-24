//! Resource limits for untrusted animation files.
//!
//! A file past a limit is refused with [`LottieError::Limit`]; a frame past
//! the geometry limits is refused with the same error. Nothing is cut short
//! quietly.

use crate::LottieError;

/// The largest file read, in bytes.
pub const MAX_BYTES: usize = 16 * 1024 * 1024;
/// JSON objects in the file. A key is one and its two handles are two
/// more, in 100 bytes or so, and a file of nothing else at the byte limit
/// has about this many.
pub const MAX_OBJECTS: usize = 500_000;
/// Layers in the file, every precomposition counted.
pub const MAX_LAYERS: usize = 4_096;
/// Shape items in the file.
pub const MAX_SHAPES: usize = 100_000;
/// Vertices in one path.
pub const MAX_PATH_POINTS: usize = 20_000;
/// Numbers in the file's values, every key counted.
pub const MAX_NUMBERS: usize = 4_000_000;
/// Keys in one property.
pub const MAX_KEYS: usize = 10_000;
/// Groups inside groups, and precompositions inside precompositions.
pub const MAX_DEPTH: usize = 32;
/// Copies one repeater makes.
pub const MAX_COPIES: usize = 1_000;
/// The width and height of the animation.
pub const MAX_EDGE: f64 = 16_384.0;
/// Layers drawn in one frame, every precomposition instance counted.
pub const MAX_FRAME_LAYERS: usize = 20_000;
/// Layers looked through in one frame, drawn or not, every
/// precomposition instance counted.
pub const MAX_FRAME_LISTED: usize = 1 << 20;
/// Fills and strokes drawn in one frame.
pub const MAX_FRAME_DRAWS: usize = 50_000;
/// Pixels the groups of one frame are drawn on. A group's canvas is as
/// large as what is in it, and each of its masks and its matte is as much
/// again. This is 256 of them over all of a 2,048 square.
pub const MAX_FRAME_CANVAS_PIXELS: u64 = 1 << 30;
/// Pixels in the boxes of one frame's fills and strokes.
pub const MAX_FRAME_FILL_PIXELS: u64 = 1 << 31;
/// Line edges in one frame.
pub const MAX_FRAME_EDGES: usize = 1 << 20;
/// Pixel rows the edges of one frame reach, each edge's counted. A row is
/// drawn from every edge across it, so a million edges as tall as a 1080
/// high frame took most of a minute; this many rows take under a second.
/// It is over three thousand shapes as tall as a 4K frame.
pub const MAX_FRAME_EDGE_ROWS: u64 = 1 << 24;
/// Shape items walked in one frame, every copy a repeater makes counted
/// with the items it walks. Repeaters inside repeaters multiply, and a
/// copy of nothing draws nothing, so the draw and edge limits alone never
/// end such a walk.
pub const MAX_FRAME_ITEMS: usize = 250_000;
/// Curve segments in one frame: those of every path a shape item makes,
/// of every path a trim measures and of every path a paint draws, and one
/// for each path a paint lists. A path no paint draws reaches neither the
/// draw nor the edge limit, and a star of a thousand points is one item.
pub const MAX_FRAME_SEGMENTS: usize = 1 << 20;
/// Steps of geometry worked out in one frame: every line point a curve is
/// cut into, every cut a dash pattern makes, every point of the pieces a
/// stroke is built from, every stop of a gradient, and every parent a
/// layer that shows follows. They are counted as they are made, drawn or not: a
/// level edge is left out of the picture and of the edge limit, and a
/// mask, a dash or a pen over nothing seen costs as much as one that
/// shows.
pub const MAX_FRAME_WORK: usize = 1 << 22;

/// What a file has used so far.
#[derive(Debug, Default)]
pub(crate) struct Limits {
    layers: usize,
    shapes: usize,
    numbers: usize,
}

impl Limits {
    pub(crate) fn layers(&mut self, count: usize) -> Result<(), LottieError> {
        self.layers = self.layers.saturating_add(count);
        check(self.layers <= MAX_LAYERS, "layers")
    }

    pub(crate) fn shapes(&mut self, count: usize) -> Result<(), LottieError> {
        self.shapes = self.shapes.saturating_add(count);
        check(self.shapes <= MAX_SHAPES, "shape items")
    }

    pub(crate) fn numbers(&mut self, count: usize) -> Result<(), LottieError> {
        self.numbers = self.numbers.saturating_add(count);
        check(self.numbers <= MAX_NUMBERS, "numbers")
    }

    pub(crate) fn keys(&mut self, count: usize) -> Result<(), LottieError> {
        check(count <= MAX_KEYS, "keys in a property")
    }

    pub(crate) fn path_points(&mut self, count: usize) -> Result<(), LottieError> {
        self.numbers(count.saturating_mul(6))?;
        check(count <= MAX_PATH_POINTS, "points in a path")
    }

    pub(crate) fn depth(depth: usize) -> Result<(), LottieError> {
        check(depth <= MAX_DEPTH, "nesting depth")
    }
}

/// What one frame has drawn so far.
#[derive(Debug, Default)]
pub(crate) struct Budget {
    layers: usize,
    listed: usize,
    draws: usize,
    edges: usize,
    edge_rows: u64,
    canvas_pixels: u64,
    fill_pixels: u64,
    items: usize,
    segments: usize,
    work: usize,
    /// Nothing is counted: the caller is the app's own drawing, not a file.
    unmetered: bool,
}

impl Budget {
    pub(crate) fn layer(&mut self) -> Result<(), LottieError> {
        self.layers += 1;
        check(self.layers <= MAX_FRAME_LAYERS, "layers in a frame")
    }

    /// A list of `count` layers, whether or not any shows.
    pub(crate) fn listed(&mut self, count: usize) -> Result<(), LottieError> {
        self.listed = self.listed.saturating_add(count);
        check(self.listed <= MAX_FRAME_LISTED, "layers listed in a frame")
    }

    pub(crate) fn draw(&mut self) -> Result<(), LottieError> {
        self.draws += 1;
        check(self.draws <= MAX_FRAME_DRAWS, "draws in a frame")
    }

    pub(crate) fn item(&mut self) -> Result<(), LottieError> {
        self.items += 1;
        check(self.items <= MAX_FRAME_ITEMS, "shape items in a frame")
    }

    pub(crate) fn segments(&mut self, count: usize) -> Result<(), LottieError> {
        self.segments = self.segments.saturating_add(count);
        check(
            self.segments <= MAX_FRAME_SEGMENTS,
            "path segments in a frame",
        )
    }

    /// A budget that counts nothing, for outlines the app makes itself.
    pub(crate) fn unmetered() -> Self {
        Self {
            unmetered: true,
            ..Self::default()
        }
    }

    pub(crate) fn work(&mut self, count: usize) -> Result<(), LottieError> {
        if self.unmetered {
            return Ok(());
        }
        self.work = self.work.saturating_add(count);
        check(self.work <= MAX_FRAME_WORK, "geometry in a frame")
    }

    /// A group whose items touch `pixels`, drawn with `covers` masks and
    /// mattes over it.
    pub(crate) fn group(&mut self, pixels: u64, covers: usize) -> Result<(), LottieError> {
        self.canvas_pixels = self
            .canvas_pixels
            .saturating_add(pixels.saturating_mul(1 + covers as u64));
        check(
            self.canvas_pixels <= MAX_FRAME_CANVAS_PIXELS,
            "groups and masks in a frame",
        )
    }

    pub(crate) fn fill(&mut self, pixels: u64) -> Result<(), LottieError> {
        self.fill_pixels = self.fill_pixels.saturating_add(pixels);
        check(
            self.fill_pixels <= MAX_FRAME_FILL_PIXELS,
            "large fills in a frame",
        )
    }

    /// `count` edges that reach `rows` pixel rows between them.
    pub(crate) fn edges(&mut self, count: usize, rows: u64) -> Result<(), LottieError> {
        self.edges = self.edges.saturating_add(count);
        check(self.edges <= MAX_FRAME_EDGES, "edges in a frame")?;
        self.edge_rows = self.edge_rows.saturating_add(rows);
        check(
            self.edge_rows <= MAX_FRAME_EDGE_ROWS,
            "tall edges in a frame",
        )
    }
}

fn check(within: bool, what: &'static str) -> Result<(), LottieError> {
    if within {
        Ok(())
    } else {
        Err(LottieError::Limit(what))
    }
}
