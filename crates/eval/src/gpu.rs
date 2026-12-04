//! A frame as layers a GPU compositor draws, instead of composed pixels.
//!
//! A video clip with no effect is a decoded 4:2:0 picture and the maps that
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
use cutlass_gpu::{Affine, Placement, YuvTone};
use cutlass_picture::CpuBytes;

/// The pixels one layer draws.
#[derive(Clone, Debug, PartialEq)]
pub enum GpuSource {
    /// 8-bit 4:2:0 in the range and matrix `tone` names, then its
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
    /// Every layer before it, kept as much as a clip's masks keep.
    Cut(CanvasMasks),
    /// Every layer before it, kept only where a clip's selection is.
    Select(SelectionCut),
    /// Every layer before it, softened as a clip off the camera's focus
    /// is: each pixel the mean of a disc as wide as the field says there.
    Defocus(DefocusField),
    /// Every layer before it, painted by an effect package's stand-in; for
    /// a blend package, the clip's fade before [`GpuSource::Blend`] mixes.
    Package(cutlass_effects::PackagePass),
    /// Every layer before it, lit again by `lighting` from `depth`, a grey
    /// picture nearer when lighter, stretched to the canvas. Only on a
    /// relit clip's own upright canvas.
    Relight { depth: CpuBytes, lighting: Lighting },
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
    /// Moment `t` of a built-in transition between two canvas-sized
    /// premultiplied pictures.
    Transition {
        kind: TransitionKind,
        t: f32,
        outgoing: CpuBytes,
        incoming: CpuBytes,
    },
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

/// Where a 4:2:0 layer's samples are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum YuvSamples {
    /// Packed Y, then U, then V.
    Bytes(Arc<Vec<u8>>),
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

    /// A transition between two canvas-sized pictures.
    pub(crate) fn transition(
        kind: TransitionKind,
        t: f32,
        outgoing: CpuBytes,
        incoming: CpuBytes,
    ) -> Self {
        let placement = Placement::canvas(outgoing.width(), outgoing.height());
        Self {
            source: GpuSource::Transition {
                kind,
                t,
                outgoing,
                incoming,
            },
            placement,
            backdrop: None,
        }
    }

    /// One pixel stretched over the whole canvas.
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
