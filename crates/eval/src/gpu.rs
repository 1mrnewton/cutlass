//! A frame as layers a GPU compositor draws, instead of composed pixels.
//!
//! A video clip with no effect is a decoded Y′CbCr picture and the maps that
//! place it, so the GPU converts and places it. Every other layer, and a
//! clip the GPU path does not cover, is premultiplied RGBA from the CPU
//! path. A recipe effect is a layer of its own that the GPU runs over the
//! layers before it, and a clip with a blend mode is drawn alone and then
//! mixed with the layers before it. A clip's colour work, mask and
//! selection run over that clip alone, and a look or an adjustment layer's
//! colour work over the layers before it. A relit clip is drawn upright on
//! a canvas of its own, lit there from its depth, then placed. An effect
//! package's stand-in is a layer over the layers before it, or over its
//! clip alone, and a blend package mixes its faded clip like a blend mode.

use std::sync::Arc;

use cutlass_decode::Surface;
use cutlass_effects::{BlendMode, CanvasMasks, Colour, Lighting, Step, TransitionKind};
use cutlass_gpu::{Affine, Placement, YuvLayout, YuvTone};
use cutlass_picture::CpuBytes;

/// The pixels one layer draws.
#[derive(Clone, Debug, PartialEq)]
pub enum GpuSource {
    /// Y′CbCr in the range and matrix `tone` names, then its
    /// transfer step, as the CPU conversion does.
    Yuv {
        width: u32,
        height: u32,
        /// The decoded picture, shared with the clip's cache.
        samples: YuvSamples,
        tone: YuvTone,
    },
    /// Premultiplied RGBA.
    Rgba(CpuBytes),
    /// A compound clip's child frame, drawn onto its own canvas first.
    Nested(Box<FrameLayers>),
    /// A recipe effect over every layer before it, with its values at this
    /// frame's time, shown only inside its mask when it has one.
    Effect(Vec<Step>, Option<CanvasMasks>),
    /// A body effect over every layer before it, with its values at this
    /// frame's time: its steps read `subject`, a canvas the size of this
    /// one whose alpha is the subject of the clip the effect is bound to.
    BodyEffect {
        steps: Vec<Step>,
        subject: Box<FrameLayers>,
        mask: Option<CanvasMasks>,
    },
    /// Colour work (a chroma key, grades, adjust sliders, a LUT) over every
    /// layer before it, its grain at `seed`, shown only inside its mask
    /// when it has one.
    Colour {
        colour: Box<Colour>,
        seed: u32,
        mask: Option<CanvasMasks>,
    },
    /// A glass shape over every layer before it: those layers, run through
    /// `steps` (its frost) when it has any, bent through the shape's
    /// rounded edge and lit on its rim, inside the shape only.
    Glass {
        steps: Vec<Step>,
        glass: Box<crate::GlassPass>,
    },
    /// Every layer before it, kept as much as a clip's masks keep.
    Cut(CanvasMasks),
    /// Every layer before it, kept only where a clip's selection is.
    Select(SelectionCut),
    /// Every layer before it, cut to a clip's round corners with its
    /// border over it.
    Edge(crate::EdgeField),
    /// Every layer before it, softened as a clip off the camera's focus
    /// is: each pixel the mean of a disc as wide as the field says there.
    Defocus(DefocusField),
    /// Every layer before it, smeared along the path each point of a clip
    /// takes while the shutter is open, as its move blur.
    MoveBlur(Box<MoveBlurField>),
    /// Every layer before it, painted by an effect package's stand-in; for
    /// a blend package, the clip's fade before [`GpuSource::Blend`] mixes.
    Package(cutlass_effects::PackagePass),
    /// Every layer before it, lit again by `lighting` from `depth`, a grey
    /// picture nearer when lighter, stretched to the canvas. Only on a
    /// relit clip's own upright canvas.
    Relight { depth: CpuBytes, lighting: Lighting },
    /// Every layer before it, its faces' skin touched up. Only on a
    /// retouched clip's own upright canvas.
    Retouch(Box<cutlass_effects::Retouch>),
    /// A clip drawn on a canvas of its own, then mixed with every layer
    /// before it by `mode`.
    Blend {
        mode: BlendMode,
        layers: Box<FrameLayers>,
    },
    /// Every layer before it with what these layers cover taken away, as a
    /// clip drawn over a person hides them from a body effect's subject.
    Erase(Box<FrameLayers>),
    /// Every layer before it kept only as much as a track matte, these
    /// layers drawn on a canvas of their own, keeps: by its coverage, or
    /// by its brightness for [`cutlass_model::MatteMode::Luma`];
    /// `invert` keeps the rest instead. No layers keep nothing.
    Matte {
        layers: Box<FrameLayers>,
        mode: cutlass_model::MatteMode,
        invert: bool,
    },
    /// A Lottie frame as geometry, drawn on a canvas of the scene's size
    /// by the renderer's vector pass, then placed like a picture.
    Vector(Arc<cutlass_lottie::Scene>),
    /// A 3D model seen by its clip's camera, drawn by the renderer's mesh
    /// pass over the whole canvas. Only its opacity is read from the
    /// layer's placement. The CPU path draws none.
    Model(Arc<ModelFrame>),
    /// Moment `t` of a built-in transition between two clips, each drawn
    /// on a canvas the size of the frame.
    Transition {
        kind: TransitionKind,
        t: f32,
        outgoing: Box<FrameLayers>,
        incoming: Box<FrameLayers>,
    },
}

/// A 3D model as one frame shows it.
#[derive(Clone)]
pub struct ModelFrame {
    pub model: Arc<cutlass_glb::Model>,
    /// Where its parts stand, from this model.
    pub pose: cutlass_glb::Pose,
    pub view: ModelView,
    pub light: crate::ModelRig,
    /// How high in the model's own space the ground its soft shadow lies on
    /// is; `None` for a model with no shadow.
    pub ground: Option<f64>,
}

impl PartialEq for ModelFrame {
    /// The same model, not one like it: a model never changes once read.
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.model, &other.model)
            && self.view == other.view
            && self.light == other.light
            && self.ground == other.ground
            && self.pose == other.pose
    }
}

impl std::fmt::Debug for ModelFrame {
    /// Names the model by its id: its lists run to millions of numbers.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ModelFrame")
            .field("model", &self.model.id())
            .field("view", &self.view)
            .field("light", &self.light)
            .field("ground", &self.ground)
            .finish_non_exhaustive()
    }
}

/// How a camera sees a model: where the model's points are in the camera's
/// own frame, and the canvas the camera draws them on. Every number is
/// finite.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelView {
    /// Rows that take a point of the model, in the file's units, to the
    /// camera's frame: x right, y up, looking down -z, in canvas pixels.
    pub to_camera: [[f64; 4]; 3],
    /// Rows that turn a direction in the canvas's space, x right, y up and
    /// z toward the viewer, to the camera's frame. The light stands still in
    /// the canvas's space.
    pub turn: [[f64; 3]; 3],
    /// In canvas pixels.
    pub focal: f64,
    /// Where what is straight ahead is drawn, from the canvas middle, right
    /// and up.
    pub shift: [f64; 2],
    pub canvas: (u32, u32),
}

impl ModelView {
    /// `point` of the model in the camera's frame.
    #[must_use]
    pub fn sees(&self, point: [f64; 3]) -> [f64; 3] {
        self.to_camera
            .map(|row| row[0] * point[0] + row[1] * point[1] + row[2] * point[2] + row[3])
    }

    /// Where on the canvas `point` of the model is drawn, in pixels from the
    /// top left. `None` when it is not ahead of the camera.
    #[must_use]
    pub fn project(&self, point: [f64; 3]) -> Option<(f64, f64)> {
        let [x, y, z] = self.sees(point);
        if z.is_nan() || z >= 0.0 {
            return None;
        }
        Some((
            f64::from(self.canvas.0) / 2.0 + self.shift[0] - self.focal * x / z,
            f64::from(self.canvas.1) / 2.0 - self.shift[1] + self.focal * y / z,
        ))
    }
}

/// How wide the disc that softens a clip off the camera's focus is at
/// each canvas pixel: a radius `|base + across x + down y|` in canvas
/// pixels at pixel centre `(x, y)`, no more than `most`. Both drawing
/// paths round it to sixteenths of a pixel the same way and sum the disc
/// a row at a time, each row's two end samples weighted by the part past
/// a whole pixel, past an edge reading the picture mirrored there. With
/// `blades` the disc is the camera's straight-edged [`Iris`] instead, its
/// corners that far out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DefocusField {
    pub base: f32,
    pub across: f32,
    pub down: f32,
    pub most: f32,
    /// The iris's blades: 0 for round, else 3 to 9.
    pub blades: u8,
}

/// One in the fixed point an [`Iris`]'s edges are kept in.
pub const IRIS_ONE: i32 = 1 << 14;

/// A straight-edged iris in whole numbers, so both drawing paths shape it
/// alike: a regular polygon inside the round opening with a corner at the
/// top, each edge the line where `s up + c across` reaches `apothem` times
/// the radius, `(s, c)` its outward normal and `apothem` the share of the
/// radius from the middle to an edge, all in [`IRIS_ONE`]s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Iris {
    pub apothem: i32,
    /// `[s, c]` for each of the first `count` edges.
    pub edges: [[i32; 2]; 9],
    pub count: u8,
}

impl Iris {
    /// An iris of `blades` blades; `None` for a round one (0) or a count
    /// that is not 3 to 9.
    #[must_use]
    pub fn of(blades: u8) -> Option<Self> {
        if !(3..=9).contains(&blades) {
            return None;
        }
        let n = f64::from(blades);
        let fixed = |value: f64| (value * f64::from(IRIS_ONE)).round() as i32;
        let mut edges = [[0; 2]; 9];
        for (k, edge) in edges.iter_mut().take(usize::from(blades)).enumerate() {
            // Between the corner at the top and the next one round.
            let angle = std::f64::consts::FRAC_PI_2
                + std::f64::consts::PI / n
                + k as f64 * std::f64::consts::TAU / n;
            *edge = [fixed(angle.sin()), fixed(angle.cos())];
        }
        Some(Self {
            apothem: fixed((std::f64::consts::PI / n).cos()),
            edges,
            count: blades,
        })
    }

    /// The half width, in sixteenths of a pixel, of the row `up`
    /// sixteenths above the middle of the iris whose corners are `radius`
    /// sixteenths out: the most sixteenths across inside every edge.
    /// `None` when the row misses it. The iris is the same either side.
    #[must_use]
    pub fn span(&self, radius: u32, up: i32) -> Option<u32> {
        let limit = i64::from(self.apothem) * i64::from(radius);
        let mut half: Option<i64> = None;
        for &[s, c] in &self.edges[..usize::from(self.count)] {
            let reach = limit - i64::from(up) * i64::from(s);
            if c > 0 {
                let most = reach.div_euclid(i64::from(c));
                half = Some(half.map_or(most, |half| half.min(most)));
            } else if c == 0 && reach < 0 {
                return None;
            }
        }
        u32::try_from(half?).ok()
    }
}

impl DefocusField {
    /// The disc's radius at canvas point `(x, y)`.
    #[must_use]
    pub fn radius(self, x: f32, y: f32) -> f32 {
        (self.base + self.across * x + self.down * y)
            .abs()
            .min(self.most)
    }

    /// The disc's radius at pixel `(x, y)`'s centre, in sixteenths of a
    /// pixel.
    #[must_use]
    pub fn sixteenths(self, x: u32, y: u32) -> u32 {
        let half = self.radius(x as f32 + 0.5, y as f32 + 0.5);
        // Halves up, as the shader rounds.
        (half * 16.0 + 0.5).floor() as u32
    }

    /// The field for a canvas `scale` times this one's size each way:
    /// each smaller pixel reads the full canvas at its centre over the
    /// scale, and its blur is as much narrower as the canvas is.
    #[must_use]
    pub fn scaled(self, scale: (f64, f64)) -> Self {
        if scale == (1.0, 1.0) {
            return self;
        }
        let narrower = scale.0.min(scale.1);
        Self {
            base: (f64::from(self.base) * narrower) as f32,
            across: (f64::from(self.across) * narrower / scale.0) as f32,
            down: (f64::from(self.down) * narrower / scale.1) as f32,
            most: (f64::from(self.most) * narrower) as f32,
            blades: self.blades,
        }
    }
}

/// How many even steps of time a move blur's shutter is cut into: each
/// pixel's path is straight between them.
pub const MOVE_BLUR_STEPS: usize = 8;

/// The most taps one pixel of a move blur reads.
pub const MOVE_BLUR_TAPS: u32 = 256;

/// A clip's move blur: where each canvas point of the clip, as it is drawn
/// at this frame, is while the shutter is open, which opens half its
/// frames before this one and closes half after. `maps[k]` takes a canvas
/// point to the canvas point that, at this frame, shows what that point
/// shows `k` of [`MOVE_BLUR_STEPS`] steps through the shutter; the middle
/// one leaves it where it is. So a point follows its own path, along a
/// move, round a turn, out from a zoom's middle, and a still part stays
/// sharp. Each pixel is the even mean of taps spaced evenly in time along
/// the straight pieces between its points, a tap reading the clip
/// bilinearly between pixel centres, nothing past the canvas's edge;
/// enough taps that neighbours are under a pixel apart, at most
/// [`MOVE_BLUR_TAPS`]. Both drawing paths work it alike, in `f32`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoveBlurField {
    /// Row-major 3 by 3 maps, canvas pixels to canvas pixels, each with
    /// its last entry 1 where it is positive.
    pub maps: [[f32; 9]; MOVE_BLUR_STEPS + 1],
}

impl MoveBlurField {
    /// Where canvas point `(x, y)` is at step `k`: the point itself for a
    /// step past the last, or one that would put it behind the camera.
    #[must_use]
    pub fn point(&self, k: usize, x: f32, y: f32) -> [f32; 2] {
        let Some(&[a, b, c, d, e, f, g, h, i]) = self.maps.get(k) else {
            return [x, y];
        };
        let w = g * x + h * y + i;
        if !(w.is_finite() && w > 1e-6) {
            return [x, y];
        }
        let (u, v) = ((a * x + b * y + c) / w, (d * x + e * y + f) / w);
        if u.is_finite() && v.is_finite() {
            [u, v]
        } else {
            [x, y]
        }
    }

    /// Pixel centre `(x, y)`'s points at each step and how many taps it
    /// reads along them: 0 when it hardly moves and is drawn as it is,
    /// else enough that taps on the longest step are under a pixel apart.
    #[must_use]
    pub fn path(&self, x: f32, y: f32) -> ([[f32; 2]; MOVE_BLUR_STEPS + 1], u32) {
        let mut points = [[x, y]; MOVE_BLUR_STEPS + 1];
        for (k, point) in points.iter_mut().enumerate() {
            *point = self.point(k, x, y);
        }
        let mut longest = 0.0_f32;
        for pair in points.windows(2) {
            let step = (pair[1][0] - pair[0][0]).hypot(pair[1][1] - pair[0][1]);
            longest = longest.max(step);
        }
        let span = longest * MOVE_BLUR_STEPS as f32;
        if span.is_nan() || span < 1.0 / 64.0 {
            return (points, 0);
        }
        let most = MOVE_BLUR_TAPS as f32;
        let taps = (span.ceil() + 1.0).clamp(2.0, most);
        (points, taps as u32)
    }

    /// Where tap `tap` of `taps` lies on a path through `points`: at the
    /// middle of its share of the shutter's time.
    #[must_use]
    pub fn tap(points: &[[f32; 2]; MOVE_BLUR_STEPS + 1], tap: u32, taps: u32) -> [f32; 2] {
        let steps = MOVE_BLUR_STEPS as f32;
        let along = (tap as f32 + 0.5) / taps.max(1) as f32 * steps;
        let piece = (along.floor() as usize).min(MOVE_BLUR_STEPS - 1);
        let part = along - piece as f32;
        let (from, to) = (points[piece], points[piece + 1]);
        [
            from[0] + (to[0] - from[0]) * part,
            from[1] + (to[1] - from[1]) * part,
        ]
    }

    /// Whether `other` takes every point of a `width` by `height` canvas
    /// along the same path, to well under a pixel: clips that move
    /// together, smeared once as one.
    #[must_use]
    pub fn same_path(&self, other: &Self, width: u32, height: u32) -> bool {
        let (w, h) = (width as f32, height as f32);
        let corners = [[0.0, 0.0], [w, 0.0], [0.0, h], [w, h], [w / 2.0, h / 2.0]];
        (0..=MOVE_BLUR_STEPS).all(|k| {
            corners.iter().all(|&[x, y]| {
                let (a, b) = (self.point(k, x, y), other.point(k, x, y));
                (a[0] - b[0]).hypot(a[1] - b[1]) < 1.0 / 64.0
            })
        })
    }

    /// The field for a canvas `scale` times this one's size each way:
    /// each map read in the smaller canvas's pixels.
    #[must_use]
    pub fn scaled(self, scale: (f64, f64)) -> Self {
        if scale == (1.0, 1.0) {
            return self;
        }
        let side = [scale.0, scale.1, 1.0];
        let mut maps = self.maps;
        for map in &mut maps {
            for (index, entry) in map.iter_mut().enumerate() {
                let (row, column) = (index / 3, index % 3);
                *entry = (f64::from(*entry) * side[row] / side[column]) as f32;
            }
        }
        Self { maps }
    }
}

/// A clip's selection placed on the canvas.
#[derive(Clone, Debug, PartialEq)]
pub struct SelectionCut {
    pub width: u32,
    pub height: u32,
    /// One byte a pixel, nonzero selected, row by row.
    pub alpha: Vec<u8>,
    /// Keep everything but the object.
    pub invert: bool,
    /// A canvas pixel centre to the clip point it shows, -1 to 1 across
    /// the clip with y up, as a [`cutlass_effects::MaskFrame`].
    pub frame: cutlass_effects::MaskFrame,
}

/// Where a Y′CbCr layer's samples are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum YuvSamples {
    /// Packed Y, then U, then V, 8-bit 4:2:0.
    Bytes(Arc<Vec<u8>>),
    /// Packed Y, then U, then V, as `layout` says: another chroma layout,
    /// or wider samples.
    Planar {
        bytes: Arc<Vec<u8>>,
        layout: YuvLayout,
    },
    /// A platform GPU buffer. A renderer that cannot import it draws the
    /// bytes the surface copies out.
    Surface(Surface),
}

/// One layer and where it lands.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuLayer {
    pub source: GpuSource,
    pub placement: Placement,
    /// A blurred copy of the source drawn over the whole canvas first.
    pub backdrop: Option<GpuBackdrop>,
}

/// A segment canvas of kind `canvas_blur`: the source scaled to cover the
/// canvas through `cover`, box-blurred by `radius` pixels, not faded.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuBackdrop {
    pub cover: Placement,
    pub radius: u32,
}

impl GpuLayer {
    /// A CPU picture the size of the canvas.
    pub(crate) fn canvas(picture: CpuBytes) -> Self {
        let placement = Placement::canvas(picture.width(), picture.height());
        Self {
            source: GpuSource::Rgba(picture),
            placement,
            backdrop: None,
        }
    }

    /// A glass shape over everything below it on a `width` by `height`
    /// canvas, frosted by `steps` first.
    pub(crate) fn glass(
        steps: Vec<Step>,
        glass: crate::GlassPass,
        width: u32,
        height: u32,
    ) -> Self {
        Self {
            source: GpuSource::Glass {
                steps,
                glass: Box::new(glass),
            },
            placement: Placement::canvas(width, height),
            backdrop: None,
        }
    }

    /// An effect over everything below it on a `width` by `height` canvas.
    pub(crate) fn effect(
        steps: Vec<Step>,
        mask: Option<CanvasMasks>,
        width: u32,
        height: u32,
    ) -> Self {
        Self {
            source: GpuSource::Effect(steps, mask),
            placement: Placement::canvas(width, height),
            backdrop: None,
        }
    }

    /// A `width` by `height` canvas marked faintly all over as a clip's
    /// frame, under the subject of a clip that fills its canvas, such as
    /// a title or a colour: one pixel stretched over the canvas.
    pub(crate) fn whole_frame(width: u32, height: u32) -> Option<Self> {
        let pixel = CpuBytes::new(1, 1, vec![0, 0, 0, 255]).ok()?;
        let (w, h) = (f64::from(width.max(1)), f64::from(height.max(1)));
        Some(Self {
            source: GpuSource::Rgba(pixel),
            placement: Placement {
                to_oriented: Affine([1.0 / w, 0.0, 0.0, 0.0, 1.0 / h, 0.0]),
                oriented: (1, 1),
                opacity: f64::from(cutlass_effects::SUBJECT_FRAME),
                ..Placement::canvas(width, height)
            },
            backdrop: None,
        })
    }

    /// A body effect over everything below it, reading `subject`, a
    /// canvas of the same size, shown only inside `mask` when it has one.
    pub(crate) fn body(steps: Vec<Step>, mask: Option<CanvasMasks>, subject: FrameLayers) -> Self {
        let placement = Placement::canvas(subject.width, subject.height);
        Self {
            source: GpuSource::BodyEffect {
                steps,
                subject: Box::new(subject),
                mask,
            },
            placement,
            backdrop: None,
        }
    }

    /// Colour work over everything below it on a `width` by `height`
    /// canvas.
    pub(crate) fn colour(
        colour: Colour,
        seed: u32,
        mask: Option<CanvasMasks>,
        width: u32,
        height: u32,
    ) -> Self {
        Self {
            source: GpuSource::Colour {
                colour: Box::new(colour),
                seed,
                mask,
            },
            placement: Placement::canvas(width, height),
            backdrop: None,
        }
    }

    /// An effect package over everything below it on a `width` by
    /// `height` canvas.
    pub(crate) fn package(pass: cutlass_effects::PackagePass, width: u32, height: u32) -> Self {
        Self {
            source: GpuSource::Package(pass),
            placement: Placement::canvas(width, height),
            backdrop: None,
        }
    }

    /// Everything below it, cut by `source` on a `width` by `height`
    /// canvas.
    pub(crate) fn cut(source: GpuSource, width: u32, height: u32) -> Self {
        Self {
            source,
            placement: Placement::canvas(width, height),
            backdrop: None,
        }
    }

    /// This layer as a pass over a clip's subject: a border is not part of
    /// who is in the picture.
    pub(crate) fn unlit(self) -> Self {
        match self.source {
            GpuSource::Edge(edge) => Self {
                source: GpuSource::Edge(edge.unlit()),
                ..self
            },
            _ => self,
        }
    }

    /// This layer as a clip's subject, what a body effect goes round: a 3D
    /// model without the shadow it lays on the ground.
    pub(crate) fn unshadowed(self) -> Self {
        match self.source {
            GpuSource::Model(frame) if frame.ground.is_some() => Self {
                source: GpuSource::Model(Arc::new(ModelFrame {
                    ground: None,
                    ..ModelFrame::clone(&frame)
                })),
                ..self
            },
            _ => self,
        }
    }

    /// Layers drawn on a canvas of their own, then placed over the whole
    /// frame.
    pub(crate) fn nested(child: FrameLayers) -> Self {
        let placement = Placement::canvas(child.width, child.height);
        Self {
            source: GpuSource::Nested(Box::new(child)),
            placement,
            backdrop: None,
        }
    }

    /// `child`, a clip on a canvas of its own, mixed by `mode` with what is
    /// below.
    pub(crate) fn blend(mode: BlendMode, child: FrameLayers) -> Self {
        let placement = Placement::canvas(child.width, child.height);
        Self {
            source: GpuSource::Blend {
                mode,
                layers: Box::new(child),
            },
            placement,
            backdrop: None,
        }
    }

    /// What is below with what `child` covers taken away.
    pub(crate) fn erase(child: FrameLayers) -> Self {
        let placement = Placement::canvas(child.width, child.height);
        Self {
            source: GpuSource::Erase(Box::new(child)),
            placement,
            backdrop: None,
        }
    }

    /// What is below kept as much as the matte `child` keeps.
    pub(crate) fn matte(child: FrameLayers, mode: cutlass_model::MatteMode, invert: bool) -> Self {
        let placement = Placement::canvas(child.width, child.height);
        Self {
            source: GpuSource::Matte {
                layers: Box::new(child),
                mode,
                invert,
            },
            placement,
            backdrop: None,
        }
    }

    /// A transition between two clips, each on a canvas the size of the
    /// frame.
    pub(crate) fn transition(
        kind: TransitionKind,
        t: f32,
        outgoing: FrameLayers,
        incoming: FrameLayers,
    ) -> Self {
        let placement = Placement::canvas(outgoing.width, outgoing.height);
        Self {
            source: GpuSource::Transition {
                kind,
                t,
                outgoing: Box::new(outgoing),
                incoming: Box::new(incoming),
            },
            placement,
            backdrop: None,
        }
    }

    /// One pixel stretched over the whole canvas.
    /// A picture the size of the canvas, pixel for pixel.
    pub(crate) fn canvas_picture(picture: CpuBytes) -> Self {
        let placement = Placement::canvas(picture.width(), picture.height());
        Self {
            source: GpuSource::Rgba(picture),
            placement,
            backdrop: None,
        }
    }

    pub(crate) fn fill(pixel: CpuBytes) -> Self {
        Self {
            source: GpuSource::Rgba(pixel),
            placement: Placement {
                to_picture: Affine([0.0, 0.0, 0.5, 0.0, 0.0, 0.5]).into(),
                ..Placement::canvas(1, 1)
            },
            backdrop: None,
        }
    }
}

/// Every layer of one frame, back to front, over a transparent canvas.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameLayers {
    pub width: u32,
    pub height: u32,
    pub layers: Vec<GpuLayer>,
}

impl FrameLayers {
    /// Whether a layer here, or in a frame inside it, is worked in the
    /// pixels of the picture it is drawn on, so that drawn on a larger
    /// picture than the canvas it would look another way: a grain one pixel
    /// a grain becomes finer, a sharpening one pixel wide becomes weaker.
    /// A renderer asked for a picture larger than the canvas draws such a
    /// frame at the canvas's size and enlarges it, as the preview shows it.
    ///
    /// Layers that are placed, cut, mixed, softened by a stated radius or
    /// coloured a pixel at a time are not: the renderer scales those.
    #[must_use]
    pub fn works_in_pixels(&self) -> bool {
        self.layers
            .iter()
            .any(|layer| layer.source.works_in_pixels())
    }
}

impl GpuSource {
    /// See [`FrameLayers::works_in_pixels`]. Every kind is named, so a new
    /// one has to say which it is.
    fn works_in_pixels(&self) -> bool {
        match self {
            Self::Yuv { .. }
            | Self::Rgba(_)
            | Self::Cut(_)
            | Self::Select(_)
            | Self::Edge(_)
            | Self::Defocus(_)
            | Self::MoveBlur(_)
            | Self::Vector(_) => false,
            // A recipe effect is as its steps are: most are sized in shares
            // of the frame, a few count grains, outlines and scratches in
            // pixels.
            Self::Effect(steps, _) => steps.iter().any(Step::works_in_pixels),
            // The body effects, the glass, the stand-ins, the relighting,
            // the retouching and the 3D models have not been measured at
            // another size.
            Self::BodyEffect { .. }
            | Self::Model(_)
            | Self::Glass { .. }
            | Self::Package(_)
            | Self::Relight { .. }
            | Self::Retouch(_) => true,
            Self::Colour { colour, .. } => colour
                .passes()
                .iter()
                .any(cutlass_effects::ColourPass::works_in_pixels),
            Self::Nested(layers) | Self::Erase(layers) => layers.works_in_pixels(),
            Self::Blend { layers, .. } | Self::Matte { layers, .. } => layers.works_in_pixels(),
            // A recipe transition is as its steps and its swap are at
            // this moment; the built-in ones move, mix and wipe by shares.
            Self::Transition {
                kind,
                t,
                outgoing,
                incoming,
            } => {
                kind.recipe()
                    .is_some_and(|recipe| recipe.at(*t).works_in_pixels())
                    || outgoing.works_in_pixels()
                    || incoming.works_in_pixels()
            }
        }
    }
}
