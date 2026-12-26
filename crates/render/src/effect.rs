//! Effect passes: one shader that runs any block of a recipe.
//!
//! An effect layer applies to everything drawn below it. Each step reads
//! the picture so far and writes a new one of the same size; two textures
//! take turns. Colours stay premultiplied between steps; a step that works
//! on colour divides by alpha first and multiplies again after. Light a
//! block adds is never weighed by the picture's coverage: past a clip's
//! edge it is light of its own, which the conversions keep as bright as it
//! is over black and which becomes coverage when it leaves the chain, so a
//! glow bound to a shape or title shows its halo. Sampling is
//! linear and mirrors at the edges, so a shaken or turned frame shows a
//! reflection at its border instead of a hole. A blur runs as two steps,
//! across and then down.
//!
//! The steps run on half floats, so nothing is rounded to bytes between
//! them, and each block works in the values its arithmetic is written for
//! ([`space`]). A blur averages linear light, so a bright edge stays
//! bright; a grade or a colour look was drawn by eye on Rec. 709 encoded
//! values, as the canvas holds them, and is handed those. The picture is
//! converted as a whole, once, wherever the chain moves from one to the
//! other: a run of colour blocks costs no more than before, and none of
//! them pays for the curve on every tap. A chain that starts on encoded
//! values reads the canvas picture itself, and the last draw writes the
//! canvas format itself, encoding light on the way, so a chain of colour
//! blocks draws no more passes than it has blocks. The curve is the Rec. 709 OETF and its inverse, the one the
//! layer shader converts transfers with.
//!
//! A step may keep its result for a later blend to read. Keeping costs no
//! copy: the picture is set aside as it is, in whichever values the chain
//! then holds, and the chain goes on in a new texture. The picture as it
//! entered the effect is always kept, as the canvas bytes it came in.

mod soft;

use crate::body::BODY;
use crate::drawn::{DRAWN, MATTES, NOISE};
use crate::pool::{Bind, TextureKey};
use cutlass_effects::{Block, MAX_SAVED, MAX_VALUES, Step};

use crate::CANVAS_FORMAT;

/// The format the steps draw into: linear light needs more than eight
/// bits, and values past white survive between steps.
pub(crate) const LIGHT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// What a block's arithmetic is written for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Space {
    /// Linear light: blocks that average or add light.
    Light,
    /// Rec. 709 encoded values, as the canvas holds them: blocks whose
    /// numbers were tuned by eye on an encoded picture.
    Display,
}

/// The values `block`'s arithmetic is written for. None for a block that
/// only moves pixels: it runs on whatever the chain holds, so it never
/// costs a conversion.
pub(crate) const fn space(block: Block) -> Option<Space> {
    match block {
        // Averages of light, and light laid over light.
        Block::Blur
        | Block::ZoomBlur
        | Block::MotionBlur
        | Block::Focus
        | Block::Glow
        | Block::Blend
        | Block::SpectralZoom
        | Block::LightPanels
        | Block::StripFocus
        | Block::StreakTear => Some(Space::Light),
        // Pixels moved, not mixed.
        Block::Transform
        | Block::RgbSplit
        | Block::Slices
        | Block::Mirror
        | Block::Pixelate
        | Block::Swirl
        | Block::Ripple
        | Block::Bulge
        | Block::Tile
        | Block::Grid
        | Block::Stretch
        | Block::Blocks
        | Block::Kaleido
        | Block::Fringe
        | Block::BandTear
        | Block::Displace
        | Block::Polar
        | Block::Offset
        | Block::Pattern
        | Block::EchoFrames => None,
        // Colour tuned by eye, and light whose thresholds and strengths
        // were tuned on encoded values.
        Block::Grade
        | Block::Flash
        | Block::Vignette
        | Block::Noise
        | Block::Scanlines
        | Block::Invert
        | Block::LightLeak
        | Block::Hue
        | Block::Posterize
        | Block::Edges
        | Block::GradientMap
        | Block::Spotlight
        | Block::Reveal
        | Block::Dust
        | Block::Halftone
        | Block::Prints
        | Block::Rays
        | Block::Place
        | Block::Leak
        | Block::Burn
        | Block::Bokeh
        | Block::Flare
        | Block::Motes
        | Block::Embers
        | Block::Snow
        | Block::Rain
        | Block::Sparks
        | Block::Emitter
        | Block::FilmGate
        | Block::SubjectDust
        | Block::SubjectTrace
        | Block::SubjectWaves
        | Block::Filament
        | Block::SlantSplit
        | Block::Fog
        | Block::Smoke
        | Block::FilmGrain
        | Block::FilmDamage
        | Block::Grime
        | Block::Flicker
        | Block::Tape
        | Block::Paper
        | Block::Crumple
        | Block::BurnAway
        | Block::SubjectOutline
        | Block::SubjectAura
        | Block::SubjectFlames
        | Block::SubjectSparks
        | Block::SubjectEcho
        | Block::Fractal
        | Block::Dissolve
        | Block::ScanOut
        | Block::Quarters
        | Block::FilmEnd => Some(Space::Display),
    }
}

/// The space each of `steps` runs in: its block's, or for a block that
/// only moves pixels, what the chain holds then. Steps before the first
/// block that cares hold what that block wants, or encoded values, as the
/// canvas does, when none cares.
fn spaces(steps: &[Step]) -> Vec<Space> {
    let mut holding = steps
        .iter()
        .find_map(|step| space(step.block))
        .unwrap_or(Space::Display);
    steps
        .iter()
        .map(|step| {
            if let Some(wanted) = space(step.block) {
                holding = wanted;
            }
            holding
        })
        .collect()
}

/// The passes between the canvas's bytes, encoded values and light: the
/// picture read texel for texel and converted as a whole.
const LIGHT: &str = include_str!("../shaders/effects/light.wgsl");

const CONVERT: &str = include_str!("../shaders/effects/convert.wgsl");

/// The effect shader: its bindings, the helpers its kernels share, each
/// effect's kernel from `shaders/effects/<kind>/`, the entry points and the
/// `kernel` switch, in that order.
const SHADER: &str = concat!(
    "\n",
    include_str!("../shaders/effects/base/bindings.wgsl"),
    "\n",
    include_str!("../shaders/effects/base/helpers.wgsl"),
    "\n",
    include_str!("../shaders/effects/shape/transform.wgsl"),
    "\n",
    include_str!("../shaders/effects/distort/rgb_split.wgsl"),
    "\n",
    include_str!("../shaders/effects/distort/slices.wgsl"),
    "\n",
    include_str!("../shaders/effects/blur/gauss.wgsl"),
    "\n",
    include_str!("../shaders/effects/blur/resize.wgsl"),
    "\n",
    include_str!("../shaders/effects/glow/glow.wgsl"),
    "\n",
    include_str!("../shaders/effects/base/blend.wgsl"),
    "\n",
    include_str!("../shaders/effects/colour/grade.wgsl"),
    "\n",
    include_str!("../shaders/effects/colour/flash.wgsl"),
    "\n",
    include_str!("../shaders/effects/lighting/vignette.wgsl"),
    "\n",
    include_str!("../shaders/effects/texture/noise.wgsl"),
    "\n",
    include_str!("../shaders/effects/texture/scanlines.wgsl"),
    "\n",
    include_str!("../shaders/effects/shape/mirror.wgsl"),
    "\n",
    include_str!("../shaders/effects/distort/pixelate.wgsl"),
    "\n",
    include_str!("../shaders/effects/colour/invert.wgsl"),
    "\n",
    include_str!("../shaders/effects/base/points.wgsl"),
    "\n",
    include_str!("../shaders/effects/blur/zoom_blur.wgsl"),
    "\n",
    include_str!("../shaders/effects/blur/motion_blur.wgsl"),
    "\n",
    include_str!("../shaders/effects/distort/swirl.wgsl"),
    "\n",
    include_str!("../shaders/effects/distort/ripple.wgsl"),
    "\n",
    include_str!("../shaders/effects/distort/bulge.wgsl"),
    "\n",
    include_str!("../shaders/effects/lighting/light_leak.wgsl"),
    "\n",
    include_str!("../shaders/effects/colour/hue.wgsl"),
    "\n",
    include_str!("../shaders/effects/shape/tile.wgsl"),
    "\n",
    include_str!("../shaders/effects/shape/pattern.wgsl"),
    "\n",
    include_str!("../shaders/effects/colour/posterize.wgsl"),
    "\n",
    include_str!("../shaders/effects/texture/edges.wgsl"),
    "\n",
    include_str!("../shaders/effects/colour/gradient_map.wgsl"),
    "\n",
    include_str!("../shaders/effects/shape/grid.wgsl"),
    "\n",
    include_str!("../shaders/effects/lighting/spotlight.wgsl"),
    "\n",
    include_str!("../shaders/effects/shape/reveal.wgsl"),
    "\n",
    include_str!("../shaders/effects/distort/blocks.wgsl"),
    "\n",
    include_str!("../shaders/effects/lighting/rays.wgsl"),
    "\n",
    include_str!("../shaders/effects/blur/focus.wgsl"),
    "\n",
    include_str!("../shaders/effects/blur/disc.wgsl"),
    "\n",
    include_str!("../shaders/effects/shape/place.wgsl"),
    "\n",
    include_str!("../shaders/effects/shape/stretch.wgsl"),
    "\n",
    include_str!("../shaders/effects/texture/dust.wgsl"),
    "\n",
    include_str!("../shaders/effects/shape/kaleido.wgsl"),
    "\n",
    include_str!("../shaders/effects/distort/fringe.wgsl"),
    "\n",
    include_str!("../shaders/effects/texture/halftone.wgsl"),
    "\n",
    include_str!("../shaders/effects/texture/prints.wgsl"),
    "\n",
    include_str!("../shaders/effects/noise/fractal.wgsl"),
    "\n",
    include_str!("../shaders/effects/noise/displace.wgsl"),
    "\n",
    include_str!("../shaders/effects/noise/dissolve.wgsl"),
    "\n",
    include_str!("../shaders/effects/distort/polar.wgsl"),
    "\n",
    include_str!("../shaders/effects/distort/offset.wgsl"),
    "\n",
    include_str!("../shaders/effects/blur/spectral_zoom.wgsl"),
    "\n",
    include_str!("../shaders/effects/blur/strip_focus.wgsl"),
    "\n",
    include_str!("../shaders/effects/lighting/light_panels.wgsl"),
    "\n",
    include_str!("../shaders/effects/shape/quarters.wgsl"),
    "\n",
    include_str!("../shaders/effects/shape/echo_frames.wgsl"),
    "\n",
    include_str!("../shaders/effects/shape/slant_split.wgsl"),
    "\n",
    include_str!("../shaders/effects/noise/drift.wgsl"),
    "\n",
    include_str!("../shaders/effects/noise/filament.wgsl"),
    "\n",
    include_str!("../shaders/effects/base/entry.wgsl"),
    "\n",
    include_str!("../shaders/effects/kernel.wgsl"),
);

/// Bytes in one draw's uniform block.
const PARAMS: u64 = 16 + 4 * MAX_VALUES as u64;

/// A picture one draw of a block reads or writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Picture {
    /// The chain's picture so far. A draw that writes it makes the next
    /// one, which the draws after it read.
    Current,
    /// One of the block's own working pictures, by its index in
    /// [`Plan::work`].
    Work(usize),
    /// A picture the chain kept: 0 the picture as it entered the effect,
    /// then those steps saved, as [`Step::with`] counts them.
    Kept(u8),
}

/// One draw of a block: a full-screen pass of one kernel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Draw {
    /// What the shader runs: a block's code, or one of the kernels past
    /// them.
    pub(crate) kernel: u32,
    /// A small number the kernel reads: a blur's direction, a level.
    pub(crate) arg: u32,
    /// The picture sampled as `source`.
    pub(crate) read: Picture,
    /// The picture sampled as `other`, when the draw reads two.
    pub(crate) other: Option<Picture>,
    /// The picture drawn.
    pub(crate) write: Picture,
    /// The kernel's values, four to each of `a`, `b`, `c`, `d` and `e`.
    pub(crate) values: [f32; MAX_VALUES],
}

/// How a block is drawn: its working pictures and its draws in order.
#[derive(Clone, Debug, PartialEq, Default)]
pub(crate) struct Plan {
    /// Each working picture, as how many times smaller than the picture
    /// it is across and down: a power of two, 1 the picture's own size.
    pub(crate) work: Vec<u32>,
    pub(crate) draws: Vec<Draw>,
}

/// The size of a picture `shrink` times smaller than `size`, rounded up,
/// never nothing.
pub(crate) fn shrunk_size(size: (u32, u32), shrink: u32) -> (u32, u32) {
    let shrink = shrink.max(1);
    (
        size.0.div_ceil(shrink).max(1),
        size.1.div_ceil(shrink).max(1),
    )
}

/// The `arg` a draw of a block that may read a kept picture gets when its
/// step names none.
const NO_PICTURE: u32 = 2;

/// The kernels past the blocks' own codes.
const GAUSS: u32 = 100;
const HALVE: u32 = 101;
const SMOOTH_UP: u32 = 102;
const GLOW_BRIGHT: u32 = 103;
const GLOW_UP: u32 = 104;
const GLOW_ADD: u32 = 105;
const DRIFT_MAP: u32 = 110;
const SUBJECT_SOFT: u32 = 111;
const SUBJECT_MIDDLE: u32 = 112;
const DUST_MAP: u32 = 113;
const BEHIND_SUBJECT: u32 = 114;

/// The short side, in pixels, at which a glow's finest level is the
/// picture's own pixels. Its levels are set by this share of the short
/// side, not by pixels, so a glow is the same share of the picture at
/// every size: a larger picture starts on a smaller copy, and a smaller
/// one folds the levels finer than its pixels into its finest.
const GLOW_FINEST: f32 = 540.0;

/// The fewest texels across a glow level's short side.
const GLOW_SMALLEST: u32 = 2;

/// How strong a glow's added light is at `amount` 1: the bright part's own
/// light, spread, times this.
const GLOW_GAIN: f32 = 0.6;

/// The most times smaller than the picture a working picture is.
pub(crate) const MAX_SHRINK: u32 = 64;

/// The fewest texels of the working picture a blur's sigma spans: below
/// it the picture would be too coarse to hold the blur's shape.
const MIN_SIGMA_TEXELS: f32 = 2.0;

/// How `step` is drawn over a `size` picture.
pub(crate) fn plan(step: &Step, size: (u32, u32)) -> Plan {
    match step.block {
        Block::Blur => {
            let short = size.0.min(size.1) as f32;
            blur_plan(step.values[0] * short)
        }
        Block::Glow => glow_plan(&step.values, size),
        Block::Focus => focus_plan(step, size),
        Block::SpectralZoom => soft::spectral_plan(step, size),
        Block::LightPanels => soft::panels_plan(step, size),
        Block::StripFocus => soft::strips_plan(step, size),
        Block::StreakTear => soft::streaks_plan(step, size),
        Block::SubjectDust => dust_plan(step, size),
        Block::SubjectTrace => placed_subject_plan(step),
        Block::SubjectWaves => soft_subject_plan(step, size),
        Block::Filament => {
            let [progress, reverse, _, thread, _, _, seed, ..] = step.values;
            let gone = if reverse < 0.5 {
                progress
            } else {
                1.0 - progress
            };
            drift_plan(step, size, [3.5, 4.0, 6.0 / thread.max(0.01), gone, seed])
        }
        _ => Plan {
            work: Vec::new(),
            draws: vec![Draw {
                kernel: step.block.code(),
                // A block that may read a picture and names none is told
                // so; one that reads one is told what values it holds
                // when the draw runs.
                arg: if step.block.reads_picture() && step.with.is_none() {
                    NO_PICTURE
                } else {
                    0
                },
                read: Picture::Current,
                other: step.with.map(Picture::Kept),
                write: Picture::Current,
                values: step.values,
            }],
        },
    }
}

/// A draw of `kernel` with `values` set from its first few.
fn kernel(kernel: u32, arg: u32, read: Picture, write: Picture, first: &[f32]) -> Draw {
    let mut values = [0.0; MAX_VALUES];
    values[..first.len()].copy_from_slice(first);
    Draw {
        kernel,
        arg,
        read,
        other: None,
        write,
        values,
    }
}

/// Linear light of a Rec. 709 encoded level, as the shader's `to_light`.
fn to_light(encoded: f32) -> f32 {
    let e = encoded.max(0.0);
    if e < 0.081 {
        e / 4.5
    } else {
        ((e + 0.099) / 1.099).powf(1.0 / 0.45)
    }
}

/// A glow: the light of the picture above a threshold, spread by a stack
/// of ever smaller and softer copies of itself and added back. Each level
/// is half the last; their sum falls off fast near a highlight and lasts
/// far from it, as light scattered in a lens does. The levels reach as far
/// as `radius` of the short side, the last weighed by how far of the way
/// to the next it gets, so the reach grows smoothly with the knob.
///
/// The levels sit at fixed shares of the short side, the finest at a
/// [`GLOW_FINEST`]th of it, so the stack is the same at every size. Where
/// that is finer than a pixel the finest level stands in for the levels
/// it cannot hold, and carries their weight.
fn glow_plan(values: &[f32; MAX_VALUES], size: (u32, u32)) -> Plan {
    let [amount, radius, threshold, knee, red, green, blue, ..] = *values;
    let short = size.0.min(size.1);
    let reach = radius * short as f32;
    if amount <= 0.0 || reach < 0.5 {
        return Plan::default();
    }
    // Shrinks as powers of two: where the finest level would sit, where
    // the picture's finest level does, and where the top level sits.
    let nominal = (short as f32 / GLOW_FINEST).log2();
    let finest = nominal.round().max(0.0);
    let top = nominal + (radius * GLOW_FINEST / 2.0).max(1.0).log2();
    // The most halvings that keep a level GLOW_SMALLEST texels across.
    let room = (short / GLOW_SMALLEST)
        .max(1)
        .ilog2()
        .saturating_sub(finest as u32);
    let halvings = ((top - finest).ceil().max(0.0) as u32).min(room);
    // The finest level carries the levels finer than it, the top one its
    // share of the way to the next.
    let finest_weight = (1.0 + finest - nominal).max(0.5);
    let top_weight = (top - finest - (halvings as f32 - 1.0)).clamp(0.0, 1.0);
    let total = if halvings == 0 {
        1.0
    } else {
        finest_weight + (halvings - 1) as f32 + top_weight
    };
    let finest = 1u32 << finest as u32;
    let level = |index: u32| finest << index;
    let threshold = to_light(threshold);
    let mut work = vec![level(0)];
    let mut draws = vec![kernel(
        GLOW_BRIGHT,
        finest,
        Picture::Current,
        Picture::Work(0),
        &[threshold, knee * threshold],
    )];
    for index in 1..=halvings {
        work.push(level(index));
        draws.push(kernel(
            HALVE,
            0,
            Picture::Work(index as usize - 1),
            Picture::Work(index as usize),
            &[],
        ));
    }
    // Back up: each level's own light and the coarser ones brought up.
    let mut coarser = Picture::Work(halvings as usize);
    for index in (0..halvings).rev() {
        work.push(level(index));
        let sum = Picture::Work(work.len() - 1);
        let own = if index == 0 { finest_weight } else { 1.0 };
        let brought = if index + 1 == halvings {
            top_weight
        } else {
            1.0
        };
        let mut up = kernel(GLOW_UP, 0, coarser, sum, &[own, brought]);
        up.other = Some(Picture::Work(index as usize));
        draws.push(up);
        coarser = sum;
    }
    let mut add = kernel(
        GLOW_ADD,
        0,
        Picture::Current,
        Picture::Current,
        &[amount * GLOW_GAIN / total, red, green, blue],
    );
    add.other = Some(coarser);
    draws.push(add);
    Plan { work, draws }
}

/// A Gaussian blur as wide as a box of `reach` pixels each side: the same
/// spread, `reach / sqrt(3)`, without the box's hard edge. A wide one is
/// drawn on a picture halved until the spread is a few of its texels,
/// then brought back up through a B-spline; the halving and the spline
/// blur too, and the Gaussian drawn is narrowed by what they add, so the
/// spread is the same at every size.
fn blur_plan(reach: f32) -> Plan {
    let sigma = reach / 3f32.sqrt();
    if sigma < 0.2 {
        return Plan::default();
    }
    let mut shrink = 1;
    while shrink < MAX_SHRINK && sigma / (shrink * 2) as f32 >= MIN_SIGMA_TEXELS {
        shrink *= 2;
    }
    if shrink == 1 {
        return Plan {
            work: Vec::new(),
            draws: vec![
                kernel(GAUSS, 0, Picture::Current, Picture::Current, &[sigma]),
                kernel(GAUSS, 1, Picture::Current, Picture::Current, &[sigma]),
            ],
        };
    }
    // In the picture's pixels, the 1 3 3 1 halvings add about shrink² / 4
    // to the variance, the B-spline shrink² / 3.
    let s = shrink as f32;
    let left = (sigma * sigma - s * s * (1.0 / 4.0 + 1.0 / 3.0)).max(0.0);
    let at_level = left.sqrt() / s;
    // Halvings into work 0, 1, ...; the last is at `shrink`, and one more
    // of that size for the Gaussian to go across into.
    let mut work = Vec::new();
    let mut draws = Vec::new();
    let mut level = 1;
    let mut read = Picture::Current;
    while level < shrink {
        level *= 2;
        work.push(level);
        let write = Picture::Work(work.len() - 1);
        draws.push(kernel(HALVE, 0, read, write, &[]));
        read = write;
    }
    work.push(shrink);
    let across = Picture::Work(work.len() - 1);
    draws.push(kernel(GAUSS, 0, read, across, &[at_level]));
    draws.push(kernel(GAUSS, 1, across, read, &[at_level]));
    draws.push(kernel(SMOOTH_UP, 0, read, Picture::Current, &[]));
    Plan { work, draws }
}

/// Times smaller than any picture's side: a working picture this much
/// smaller is one pixel.
const ONE_PIXEL: u32 = 4096;

/// A block that goes by where the subject is: its middle found once, into
/// a picture of one pixel, then the block, which reads it.
fn placed_subject_plan(step: &Step) -> Plan {
    let middle = Picture::Work(0);
    let mut last = kernel(
        step.block.code(),
        0,
        Picture::Current,
        Picture::Current,
        &step.values,
    );
    last.other = Some(middle);
    Plan {
        work: vec![ONE_PIXEL],
        draws: vec![
            kernel(SUBJECT_MIDDLE, 0, Picture::Current, middle, &[]),
            last,
        ],
    }
}

/// The threads' shapes a shorter side in dust.
const DUST_THREADS: f32 = 14.0;

/// The short side, in pixels, of the picture that covers a gone subject,
/// and its blur in those pixels.
const BEHIND_SIDE: u32 = 96;
const BEHIND_SIGMA: f32 = 2.0;

/// A subject carried off as dust: its middle found once, what is round it
/// carried over it small and blurred, and the noises the dust goes by
/// drawn beside that, then the block, which only reads them.
fn dust_plan(step: &Step, size: (u32, u32)) -> Plan {
    let [_, _, angle, _, _, _, seed, ..] = step.values;
    let [middle, behind, across, map] = [0, 1, 2, 3].map(Picture::Work);
    let mut noises = kernel(DUST_MAP, 0, behind, map, &[angle, DUST_THREADS, seed]);
    noises.other = Some(middle);
    let mut last = kernel(
        step.block.code(),
        0,
        Picture::Current,
        Picture::Current,
        &step.values,
    );
    last.other = Some(map);
    let small = shrink_to(size, BEHIND_SIDE);
    Plan {
        work: vec![ONE_PIXEL, small, small, shrink_to(size, DRIFT_SIDE)],
        draws: vec![
            kernel(SUBJECT_MIDDLE, 0, Picture::Current, middle, &[]),
            kernel(BEHIND_SUBJECT, 0, Picture::Current, behind, &[]),
            kernel(GAUSS, 0, behind, across, &[BEHIND_SIGMA]),
            kernel(GAUSS, 1, across, behind, &[BEHIND_SIGMA]),
            noises,
            last,
        ],
    }
}

/// How wide the blur of a subject's edge is, as a share of the short side.
const SOFT_EDGE: f32 = 0.015;

/// A block that reads the subject with a soft edge: the subject drawn as
/// small as the blur can still be held on, blurred, then the block, which
/// reads it once wherever it would have looked round a pixel in rings.
fn soft_subject_plan(step: &Step, size: (u32, u32)) -> Plan {
    let sigma = SOFT_EDGE * size.0.min(size.1) as f32;
    let mut shrink = 1;
    while shrink < MAX_SHRINK && sigma / (shrink * 2) as f32 >= MIN_SIGMA_TEXELS {
        shrink *= 2;
    }
    let sigma = sigma / shrink as f32;
    let (soft, across) = (Picture::Work(0), Picture::Work(1));
    let mut last = kernel(
        step.block.code(),
        0,
        Picture::Current,
        Picture::Current,
        &step.values,
    );
    last.other = Some(soft);
    Plan {
        work: vec![shrink, shrink],
        draws: vec![
            kernel(SUBJECT_SOFT, 0, Picture::Current, soft, &[]),
            kernel(GAUSS, 0, soft, across, &[sigma]),
            kernel(GAUSS, 1, across, soft, &[sigma]),
            last,
        ],
    }
}

/// The short side, in pixels, a drift map is drawn at or just over: its
/// finest shapes are still a few texels across, and a larger picture
/// costs no more noise than this one.
const DRIFT_SIDE: u32 = 540;

/// A block that carries the picture away on noise: the noises drawn once
/// into a smaller picture (`drift`: the shapes a shorter side of its flow,
/// its front and its threads, how far the flow has changed, and the seed),
/// then the block, which only reads them.
fn drift_plan(step: &Step, size: (u32, u32), drift: [f32; 5]) -> Plan {
    let shrink = shrink_to(size, DRIFT_SIDE);
    let map = Picture::Work(0);
    let mut last = kernel(
        step.block.code(),
        0,
        Picture::Current,
        Picture::Current,
        &step.values,
    );
    last.other = Some(map);
    Plan {
        work: vec![shrink],
        draws: vec![kernel(DRIFT_MAP, 0, Picture::Current, map, &drift), last],
    }
}

/// The most times smaller than `size`, a power of two, a picture can be
/// with its short side still `side` pixels or more.
fn shrink_to(size: (u32, u32), side: u32) -> u32 {
    let mut shrink = 1;
    while shrink < MAX_SHRINK && size.0.min(size.1) / (shrink * 2) >= side {
        shrink *= 2;
    }
    shrink
}

/// The widest a focus blur's taps reach on the picture they read, in its
/// texels: 48 taps over a disc this wide sit about a texel and a half
/// apart.
const FOCUS_TEXELS: f32 = 6.0;

/// A focus blur: a spin, or one too narrow to need it, in one draw; a
/// wide one also reads the picture halved until its widest reach is a
/// few texels of it, its `shrink` handed to the draw.
fn focus_plan(step: &Step, size: (u32, u32)) -> Plan {
    let one = Plan {
        work: Vec::new(),
        draws: vec![Draw {
            kernel: step.block.code(),
            arg: 0,
            read: Picture::Current,
            other: None,
            write: Picture::Current,
            values: step.values,
        }],
    };
    let reach = step.values[0] * size.0.min(size.1) as f32;
    if step.values[1].round() >= 2.0 || !reach.is_finite() || reach <= FOCUS_TEXELS {
        return one;
    }
    let mut shrink = 1;
    while shrink < MAX_SHRINK && reach / shrink as f32 > FOCUS_TEXELS {
        shrink *= 2;
    }
    let mut work = Vec::new();
    let mut draws = Vec::new();
    let mut read = Picture::Current;
    let mut level = 1;
    while level < shrink {
        level *= 2;
        work.push(level);
        let write = Picture::Work(work.len() - 1);
        draws.push(kernel(HALVE, 0, read, write, &[]));
        read = write;
    }
    let mut values = step.values;
    values[5] = shrink as f32;
    draws.push(Draw {
        kernel: step.block.code(),
        arg: 0,
        read: Picture::Current,
        other: Some(read),
        write: Picture::Current,
        values,
    });
    Plan { work, draws }
}

pub(crate) struct Effects {
    device: wgpu::Device,
    /// The effect shader, its kernels apart, to build each kernel's own.
    kernels: Kernels,
    /// Each kernel's pipeline for each stage, built on first use: a shader
    /// with every kernel in it took about 5 s a pipeline to build on a
    /// Galaxy Note10+, and one with only the kernel drawn takes about 10 ms.
    built: std::sync::Mutex<std::collections::HashMap<Wanted, Slot>>,
    /// Where a draw that must not wait asks for a pipeline.
    asks: std::sync::Arc<std::sync::OnceLock<std::sync::mpsc::Sender<Wanted>>>,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// A clear picture one pixel wide, bound as the subject when a chain
    /// has none.
    no_subject: wgpu::TextureView,
    /// The whole picture between encoded values and light, into a half
    /// float picture: `into_light` from the canvas or from encoded values,
    /// `into_encoded` from light.
    into_light: wgpu::RenderPipeline,
    into_encoded: wgpu::RenderPipeline,
    /// The result back into the canvas format, from light or as it is.
    out_of_light: wgpu::RenderPipeline,
    out_of_encoded: wgpu::RenderPipeline,
    convert_layout: wgpu::BindGroupLayout,
    pool: std::sync::Arc<crate::pool::Pool>,
}

/// One kernel's pipeline: its code, and the draw it is for.
pub(crate) type Wanted = (u32, Stage);

/// A kernel's pipeline, or the place it goes. One is built with the map
/// unlocked, so only a draw that needs it waits.
type Slot = std::sync::Arc<std::sync::OnceLock<Built>>;

/// What a kernel's slot holds once built.
struct Built {
    /// The kernel's own pipeline, or in its place the one that hands the
    /// picture on as it is, when the driver refused the kernel's shader.
    pipeline: wgpu::RenderPipeline,
    /// Why the driver refused the kernel's shader, when it did.
    refused: Option<String>,
}

/// The code of no kernel, whose shader hands the picture on as it is.
const NO_KERNEL: u32 = u32::MAX;

/// Which draw of a chain a kernel's pipeline is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Stage {
    /// Into a light picture for the next draw.
    Plain,
    /// The chain's last draw, into the canvas format, from encoded values
    /// as they are.
    LastEncoded,
    /// The chain's last draw, into the canvas format, from light.
    LastLight,
    /// A step's last draw, into encoded values from light.
    IntoEncoded,
    /// A step's last draw, into light from encoded values.
    IntoLight,
}

impl Stage {
    #[cfg(test)]
    const ALL: [Self; 5] = [
        Self::Plain,
        Self::LastEncoded,
        Self::LastLight,
        Self::IntoEncoded,
        Self::IntoLight,
    ];

    fn entry(self) -> &'static str {
        match self {
            Self::Plain => "fs",
            Self::LastEncoded => "fs_last_encoded",
            Self::LastLight => "fs_last_light",
            Self::IntoEncoded => "fs_into_encoded",
            Self::IntoLight => "fs_into_light",
        }
    }

    fn format(self) -> wgpu::TextureFormat {
        match self {
            Self::LastEncoded | Self::LastLight => CANVAS_FORMAT,
            Self::Plain | Self::IntoEncoded | Self::IntoLight => LIGHT_FORMAT,
        }
    }
}

/// The opening of the shader's `kernel` function, which switches on the
/// draw's kernel code with one `case N: { return ...; }` line each.
const KERNEL_FN: &str = "fn kernel(uv: vec2<f32>) -> vec4<f32> {";

/// The effect shader with its `kernel` switch taken apart, so a pipeline
/// can be built from a shader whose `kernel` returns one case only.
struct Kernels {
    /// The shader before and after the `kernel` function.
    head: String,
    tail: String,
    /// Each case's code and what it returns.
    cases: std::collections::HashMap<u32, String>,
    /// What a code with no case returns.
    default: String,
    /// The whole shader, for when the switch could not be taken apart.
    whole: String,
}

impl Kernels {
    fn new(whole: String) -> Self {
        // Git on Windows may check the shaders out with its own line ends.
        // The cut then found nothing, and each effect's pipeline compiled
        // the shader of every effect.
        let whole = whole.replace("\r\n", "\n");
        let split = whole.find(KERNEL_FN).and_then(|start| {
            let length = whole[start..].find("\n}\n")? + 3;
            Some((start, start + length))
        });
        let mut cases = std::collections::HashMap::new();
        let mut default = None;
        if let Some((start, end)) = split {
            for line in whole[start..end].lines() {
                let line = line.trim();
                let Some(returned) = line
                    .split_once("{ return ")
                    .and_then(|(_, rest)| rest.strip_suffix("; }"))
                else {
                    continue;
                };
                if line.starts_with("default:") {
                    default = Some(returned.to_owned());
                } else if let Some(code) = line
                    .strip_prefix("case ")
                    .and_then(|rest| rest.split_once("u:"))
                    .and_then(|(code, _)| code.parse::<u32>().ok())
                {
                    cases.insert(code, returned.to_owned());
                }
            }
        }
        match (split, default) {
            (Some((start, end)), Some(default)) if !cases.is_empty() => Self {
                head: whole[..start].to_owned(),
                tail: whole[end..].to_owned(),
                cases,
                default,
                whole,
            },
            _ => Self {
                head: String::new(),
                tail: String::new(),
                cases,
                default: String::new(),
                whole,
            },
        }
    }

    /// The shader whose `kernel` runs `code` only.
    fn source(&self, code: u32) -> String {
        if self.default.is_empty() {
            return self.whole.clone();
        }
        let returned = self.cases.get(&code).unwrap_or(&self.default);
        format!(
            "{}{KERNEL_FN}\n    return {returned};\n}}\n{}",
            self.head, self.tail
        )
    }
}

/// A full-screen pipeline over `layout` drawing `entry` of `module` into
/// `format`.
fn full_screen(
    device: &wgpu::Device,
    label: &'static str,
    module: &wgpu::ShaderModule,
    layout: &wgpu::BindGroupLayout,
    entry: &'static str,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// The bind group layout every effect pipeline draws with.
fn effect_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("cutlass-render effect"),
        entries: &[
            texture_entry(0, true),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(PARAMS),
                },
                count: None,
            },
            texture_entry(3, true),
            texture_entry(4, true),
        ],
    })
}

fn texture_entry(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

impl Effects {
    /// The place of `wanted`'s pipeline, and whether no draw asked before.
    fn slot(&self, wanted: Wanted) -> (Slot, bool) {
        let mut built = match self.built.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let new = !built.contains_key(&wanted);
        (std::sync::Arc::clone(built.entry(wanted).or_default()), new)
    }

    /// `kernel`'s pipeline for `stage`, built now if no draw has used it.
    /// `None` when the draw must not wait for it: it is asked for.
    ///
    /// A kernel whose shader the driver refused gives the pipeline that
    /// hands the picture on as it is. The window draws with it and shows
    /// the clip without the effect. A draw that waits, such as an export's,
    /// is told, and [`crate::Renderer::watched`] makes it an error: a file
    /// written without the effect would look finished and be wrong.
    fn pipeline(&self, kernel: u32, stage: Stage) -> Option<wgpu::RenderPipeline> {
        let wanted = (kernel, stage);
        let (slot, new) = self.slot(wanted);
        let waits = !crate::ahead::must_not_wait();
        let built = match slot.get() {
            Some(built) => built,
            None if waits => slot.get_or_init(|| self.compile(wanted)),
            None => {
                if new {
                    crate::Renderer::ask(&self.asks, wanted);
                }
                crate::ahead::leave_out();
                return None;
            }
        };
        if waits && let Some(reason) = &built.refused {
            crate::ahead::refuse(reason);
        }
        Some(built.pipeline.clone())
    }

    /// Build `wanted`'s pipeline unless it is built, or being built.
    pub(crate) fn build(&self, wanted: Wanted) {
        self.slot(wanted).0.get_or_init(|| self.compile(wanted));
    }

    /// Compile `kernel`'s shader for `stage`. One the driver refuses is
    /// logged and hands the picture on as it is, with why: the error would
    /// otherwise end the program.
    fn compile(&self, (kernel, stage): Wanted) -> Built {
        let started = std::time::Instant::now();
        let internal = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let refused = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("cutlass-render effect"),
                source: wgpu::ShaderSource::Wgsl(self.kernels.source(kernel).into()),
            });
        let pipeline = full_screen(
            &self.device,
            "cutlass-render effect",
            &module,
            &self.layout,
            stage.entry(),
            stage.format(),
        );
        let refused = pollster::block_on(refused.pop());
        let internal = pollster::block_on(internal.pop());
        cutlass_logger::debug!(
            "effect shader {kernel} {stage:?} built in {:?}",
            started.elapsed()
        );
        match refused.or(internal) {
            Some(error) if kernel != NO_KERNEL => {
                cutlass_logger::error!("effect shader {kernel} {stage:?} was refused: {error}");
                Built {
                    pipeline: self.compile((NO_KERNEL, stage)).pipeline,
                    refused: Some(format!("effect shader {kernel} {stage:?}: {error}")),
                }
            }
            _ => Built {
                pipeline,
                refused: None,
            },
        }
    }

    pub(crate) fn new(
        device: &wgpu::Device,
        pool: std::sync::Arc<crate::pool::Pool>,
        asks: std::sync::Arc<std::sync::OnceLock<std::sync::mpsc::Sender<Wanted>>>,
    ) -> Self {
        let kernels = Kernels::new(format!("{LIGHT}{SHADER}{NOISE}{MATTES}{DRAWN}{BODY}"));
        let layout = effect_layout(device);
        let convert = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cutlass-render effect light"),
            source: wgpu::ShaderSource::Wgsl(format!("{LIGHT}{CONVERT}").into()),
        });
        let convert_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cutlass-render effect light"),
            entries: &[texture_entry(0, false)],
        });
        let converting = |label, entry, format| {
            full_screen(device, label, &convert, &convert_layout, entry, format)
        };
        let into_light = converting(
            "cutlass-render effect into light",
            "fs_decode",
            LIGHT_FORMAT,
        );
        let into_encoded = converting(
            "cutlass-render effect into encoded",
            "fs_encode",
            LIGHT_FORMAT,
        );
        let out_of_light = converting(
            "cutlass-render effect out of light",
            "fs_encode_out",
            CANVAS_FORMAT,
        );
        let out_of_encoded = converting(
            "cutlass-render effect copy out",
            "fs_copy_out",
            CANVAS_FORMAT,
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("cutlass-render effect"),
            address_mode_u: wgpu::AddressMode::MirrorRepeat,
            address_mode_v: wgpu::AddressMode::MirrorRepeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..wgpu::SamplerDescriptor::default()
        });
        // A new texture starts clear.
        let no_subject = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("cutlass-render effect no subject"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            device: device.clone(),
            kernels,
            built: std::sync::Mutex::new(std::collections::HashMap::new()),
            asks,
            pool,
            no_subject,
            layout,
            sampler,
            into_light,
            into_encoded,
            out_of_light,
            out_of_encoded,
            convert_layout,
        }
    }

    /// Run `steps` over `input`, a `size` picture in the canvas format.
    /// Returns a new picture in the canvas format holding the result; with
    /// no steps, `input` itself.
    pub(crate) fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::TextureView,
        size: (u32, u32),
        steps: &[Step],
    ) -> wgpu::TextureView {
        self.run_with(device, queue, encoder, input, size, steps, None)
    }

    /// [`Self::run`] with its result drawn into `output`, a `size`
    /// texture of the canvas format that is not `input`, in place of one
    /// of its own. Some steps always draw it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_into(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::TextureView,
        size: (u32, u32),
        steps: &[Step],
        output: &wgpu::TextureView,
    ) {
        if !steps.is_empty() {
            self.run_full(
                device,
                queue,
                encoder,
                input,
                size,
                steps,
                None,
                Some(output),
            );
        }
    }

    /// [`Self::run`] with `subject`, a `size` picture whose alpha is the
    /// subject of the clip the steps are bound to, for the blocks that
    /// read it. With none they leave the picture as it is.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_with(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::TextureView,
        size: (u32, u32),
        steps: &[Step],
        subject: Option<&wgpu::TextureView>,
    ) -> wgpu::TextureView {
        self.run_full(device, queue, encoder, input, size, steps, subject, None)
    }

    /// [`Self::run_with`], its result drawn into `into` when given. When a
    /// step cannot be drawn yet, the picture comes back as it went in: half
    /// of a chain can be anything, a mask or black.
    #[allow(clippy::too_many_arguments)]
    fn run_full(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::TextureView,
        size: (u32, u32),
        steps: &[Step],
        subject: Option<&wgpu::TextureView>,
        into: Option<&wgpu::TextureView>,
    ) -> wgpu::TextureView {
        let before = crate::ahead::left_out();
        let output = self.chain(device, queue, encoder, input, size, steps, subject, into);
        if crate::ahead::left_out() == before {
            return output;
        }
        let Some(into) = into else {
            return input.clone();
        };
        self.convert(device, encoder, &self.out_of_encoded, input, into);
        into.clone()
    }

    /// Every step of [`Self::run_full`], in order.
    #[allow(clippy::too_many_arguments)]
    fn chain(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::TextureView,
        size: (u32, u32),
        steps: &[Step],
        subject: Option<&wgpu::TextureView>,
        into: Option<&wgpu::TextureView>,
    ) -> wgpu::TextureView {
        let subject = subject.unwrap_or(&self.no_subject);
        if steps.is_empty() {
            return input.clone();
        }
        let mut to = self.light(device, size);
        // The pictures kept for a blend, each with the values it holds;
        // the first is the input, as the canvas bytes it is.
        // A joined stack of effects keeps more than one recipe's worth.
        let slots = steps
            .iter()
            .flat_map(|step| [step.save, step.with])
            .flatten()
            .map(usize::from)
            .max()
            .unwrap_or(0)
            .max(MAX_SAVED);
        let mut kept: Vec<Option<(wgpu::TextureView, Space)>> = vec![None; slots + 1];
        kept[0] = Some((input.clone(), Space::Display));
        // The canvas holds encoded values: a first step that wants them
        // reads the input itself, and one that wants light reads it
        // decoded. The input is never drawn over, so it is held.
        let spaces = spaces(steps);
        let mut current = spaces[0];
        let (mut from, mut held) = match current {
            Space::Display => (input.clone(), true),
            Space::Light => {
                let decoded = self.light(device, size);
                self.convert(device, encoder, &self.into_light, input, &decoded);
                (decoded, false)
            }
        };
        let plans: Vec<Plan> = steps.iter().map(|step| plan(step, size)).collect();
        // The last step's last draw writes the result into the canvas
        // format itself, unless it keeps a picture or draws nothing there.
        let folds = steps.last().is_some_and(|step| step.save.is_none())
            && plans
                .last()
                .and_then(|plan| plan.draws.last())
                .is_some_and(|draw| draw.write == Picture::Current);
        let output = into
            .cloned()
            .unwrap_or_else(|| crate::blur::scratch(&self.pool, device, size));
        for (index, (step, plan)) in steps.iter().zip(&plans).enumerate() {
            // Converted here only when the step before could not: it drew
            // nothing, or it kept its picture.
            let wanted = spaces[index];
            if wanted != current {
                let pipeline = match wanted {
                    Space::Light => &self.into_light,
                    Space::Display => &self.into_encoded,
                };
                self.convert(device, encoder, pipeline, &from, &to);
                self.turn(device, size, &mut from, &mut to, &mut held);
                current = wanted;
            }
            let work: Vec<(wgpu::TextureView, (u32, u32))> = plan
                .work
                .iter()
                .map(|shrink| {
                    let shrunk = shrunk_size(size, *shrink);
                    (self.light(device, shrunk), shrunk)
                })
                .collect();
            for (number, draw) in plan.draws.iter().enumerate() {
                let mut draw = *draw;
                let ends = number + 1 == plan.draws.len() && draw.write == Picture::Current;
                let last = folds && ends && index + 1 == steps.len();
                // The step's last draw hands the next step the values it
                // wants, unless the step keeps its picture as it is.
                let next = spaces
                    .get(index + 1)
                    .copied()
                    .filter(|next| ends && *next != current && step.save.is_none());
                let read = match draw.read {
                    Picture::Work(index) => &work[index].0,
                    _ => &from,
                };
                let other = match draw.other {
                    Some(Picture::Work(index)) => &work[index].0,
                    Some(Picture::Kept(slot)) => match kept.get(usize::from(slot)) {
                        Some(Some((view, space))) => {
                            // Tell the kernel when it reads encoded values.
                            draw.arg = u32::from(*space == Space::Display);
                            view
                        }
                        _ => &from,
                    },
                    Some(Picture::Current) => &from,
                    None => read,
                };
                let (target, target_size) = match draw.write {
                    Picture::Work(index) => (&work[index].0, work[index].1),
                    _ if last => (&output, size),
                    _ => (&to, size),
                };
                let stage = match (last, current, next) {
                    (true, Space::Display, _) => Stage::LastEncoded,
                    (true, Space::Light, _) => Stage::LastLight,
                    (false, _, Some(Space::Display)) => Stage::IntoEncoded,
                    (false, _, Some(Space::Light)) => Stage::IntoLight,
                    (false, _, None) => Stage::Plain,
                };
                // A draw that must not wait still asks for the rest.
                if let Some(pipeline) = self.pipeline(draw.kernel, stage) {
                    self.pass(
                        device,
                        queue,
                        encoder,
                        &pipeline,
                        read,
                        other,
                        subject,
                        target,
                        target_size,
                        &draw,
                    );
                }
                if last {
                    return output;
                }
                if draw.write == Picture::Current {
                    self.turn(device, size, &mut from, &mut to, &mut held);
                }
                if let Some(next) = next {
                    current = next;
                }
            }
            if let Some(slot) = step.save.and_then(|slot| kept.get_mut(usize::from(slot))) {
                // Set aside as it is; the chain goes on in a new texture.
                *slot = Some((from.clone(), current));
                held = true;
            }
        }
        let last = match current {
            Space::Light => &self.out_of_light,
            Space::Display => &self.out_of_encoded,
        };
        self.convert(device, encoder, last, &from, &output);
        output
    }

    /// Make what was just drawn into `to` the picture so far, and hand
    /// the old one back to be drawn into next, unless it is kept.
    fn turn(
        &self,
        device: &wgpu::Device,
        size: (u32, u32),
        from: &mut wgpu::TextureView,
        to: &mut wgpu::TextureView,
        held: &mut bool,
    ) {
        std::mem::swap(from, to);
        if *held {
            *to = self.light(device, size);
            *held = false;
        }
    }

    /// A `size` half-float picture the steps take turns drawing into.
    fn light(&self, device: &wgpu::Device, size: (u32, u32)) -> wgpu::TextureView {
        self.pool
            .texture(
                device,
                "cutlass-render effect light",
                TextureKey {
                    size,
                    format: LIGHT_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    samples: 1,
                },
            )
            .1
    }

    /// Draw `input` through `pipeline` into `output`, texel for texel.
    fn convert(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::RenderPipeline,
        input: &wgpu::TextureView,
        output: &wgpu::TextureView,
    ) {
        let group = self.pool.group(
            device,
            "cutlass-render effect light",
            &self.convert_layout,
            &[(0, Bind::View(input))],
        );
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("cutlass-render effect light"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// One draw: `read` and `other` sampled, `to`, a `size` picture,
    /// drawn.
    #[allow(clippy::too_many_arguments)]
    fn pass(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::RenderPipeline,
        read: &wgpu::TextureView,
        other: &wgpu::TextureView,
        subject: &wgpu::TextureView,
        to: &wgpu::TextureView,
        size: (u32, u32),
        draw: &Draw,
    ) {
        let mut bytes = Vec::with_capacity(PARAMS as usize);
        bytes.extend_from_slice(&draw.kernel.to_le_bytes());
        bytes.extend_from_slice(&draw.arg.to_le_bytes());
        for value in [size.0 as f32, size.1 as f32] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in draw.values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let buffer = self.pool.uniform(
            device,
            queue,
            "cutlass-render effect params",
            PARAMS,
            &bytes,
        );
        let group = self.pool.group(
            device,
            "cutlass-render effect",
            &self.layout,
            &[
                (0, Bind::View(read)),
                (1, Bind::Sampler(&self.sampler)),
                (2, Bind::Buffer(&buffer)),
                (3, Bind::View(other)),
                (4, Bind::View(subject)),
            ],
        );
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("cutlass-render effect"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: to,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod look_tests;
#[cfg(test)]
mod noise_tests;
#[cfg(test)]
mod size_tests;
#[cfg(test)]
mod soft_tests;

#[cfg(test)]
mod tests {
    use cutlass_effects::{Block, MAX_VALUES, Step, bundled};
    use cutlass_gpu::Placement;
    use cutlass_model::Micros;

    use crate::{Layer, Renderer, Rgba};

    pub(super) fn renderer() -> Option<Renderer> {
        let renderer = Renderer::for_test().expect("a GPU is required");
        if renderer.is_none() {
            eprintln!("skipped: no GPU");
        }
        renderer
    }

    fn whole_shader() -> String {
        format!(
            "{}{}{}{}{}{}",
            super::LIGHT,
            super::SHADER,
            crate::drawn::NOISE,
            crate::drawn::MATTES,
            crate::drawn::DRAWN,
            crate::body::BODY
        )
    }

    #[test]
    fn a_shader_with_windows_line_ends_is_cut_the_same() {
        let whole = whole_shader().replace("\r\n", "\n");
        let kernels = super::Kernels::new(whole.clone());
        let windows = super::Kernels::new(whole.replace('\n', "\r\n"));
        assert!(!kernels.cases.is_empty());
        assert_eq!(windows.cases, kernels.cases);
        for code in [4, 9_999] {
            assert_eq!(windows.source(code), kernels.source(code));
        }
    }

    /// A kernel the shader compiler refuses: a draw that waits, as an
    /// export's does, is an error and not a picture without the effect,
    /// and the window's draw goes on without the effect and says nothing.
    #[test]
    fn a_refused_shader_is_an_error_to_a_draw_that_waits_and_not_to_the_window() {
        use super::Stage;
        use crate::RenderError;

        const BROKEN: u32 = 77_777;
        let Some(renderer) = renderer() else {
            return;
        };
        let renderer = std::sync::Arc::new(renderer);
        let mut effects = super::Effects::new(
            renderer.device(),
            std::sync::Arc::new(crate::pool::Pool::new()),
            std::sync::Arc::new(std::sync::OnceLock::new()),
        );
        effects
            .kernels
            .cases
            .insert(BROKEN, "this is not a shader".to_owned());
        let draw =
            |kernel, stage| renderer.watched(|| Ok(effects.pipeline(kernel, stage).is_some()));

        // The draw that builds it, and each one after, is refused, by name.
        for _ in 0..2 {
            match draw(BROKEN, Stage::Plain) {
                Err(RenderError::Refused(reason)) => {
                    assert!(reason.contains("effect shader 77777"), "{reason}");
                }
                other => panic!("a draw that waits went on: {other:?}"),
            }
        }
        // A kernel the compiler takes is drawn as before, on the same thread.
        assert!(matches!(draw(super::NO_KERNEL, Stage::Plain), Ok(true)));

        // The window leaves out what is not built, as with any kernel.
        renderer.build_ahead();
        let (drawn, missing) = renderer.draw_now(|| draw(BROKEN, Stage::LastLight));
        assert!(matches!(drawn, Ok(false)) && missing, "{drawn:?} {missing}");
        // Once built, it draws with the stand-in and says nothing.
        effects.build((BROKEN, Stage::LastLight));
        for stage in [Stage::LastLight, Stage::Plain] {
            let (drawn, missing) = renderer.draw_now(|| draw(BROKEN, stage));
            assert!(matches!(drawn, Ok(true)) && !missing, "{drawn:?} {missing}");
        }
        // What the window's thread built is refused to a draw that waits.
        assert!(matches!(
            draw(BROKEN, Stage::LastLight),
            Err(RenderError::Refused(_))
        ));
    }

    #[test]
    fn each_kernel_gets_a_shader_that_runs_its_own_case_only() {
        let kernels = super::Kernels::new(whole_shader());
        assert!(kernels.cases.len() > 60, "{} cases", kernels.cases.len());
        assert_eq!(kernels.default, "fetch(uv)");
        let grade = kernels.source(4);
        assert!(
            grade.contains("fn kernel(uv: vec2<f32>) -> vec4<f32> {\n    return grade(uv);\n}")
        );
        assert!(!grade.contains("switch (fx.code.x)"));
        assert!(kernels.source(9_999).contains("    return fetch(uv);\n}"));
        // Every kernel's shader is still valid WGSL: the cut keeps whole
        // functions.
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        for code in kernels.cases.keys().copied().chain([9_999]) {
            let module = naga::front::wgsl::parse_str(&kernels.source(code));
            let module = module.unwrap_or_else(|error| panic!("kernel {code}: {error}"));
            if let Err(error) = validator.validate(&module) {
                panic!("kernel {code}: {error:?}");
            }
        }
    }

    #[test]
    fn a_shader_whose_switch_cannot_be_read_is_used_whole() {
        let kernels = super::Kernels::new("fn other() {}\n".to_owned());
        assert_eq!(kernels.source(4), "fn other() {}\n");
    }

    /// How long one kernel's five pipelines take to build on this GPU,
    /// against the shader with every kernel. Run by hand on a phone.
    #[test]
    #[ignore = "times shader builds on this GPU"]
    fn effect_pipeline_build_times() {
        let Some(renderer) = renderer() else { return };
        let device = renderer.device();
        let layout = super::effect_layout(device);
        let kernels = super::Kernels::new(whole_shader());
        for (label, source) in [("one", kernels.source(4)), ("all", whole_shader())] {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            for stage in super::Stage::ALL {
                let started = std::time::Instant::now();
                let _ = super::full_screen(
                    device,
                    "time",
                    &module,
                    &layout,
                    stage.entry(),
                    stage.format(),
                );
                eprintln!("{label} {stage:?} {:?}", started.elapsed());
            }
        }
    }

    pub(super) fn step(block: Block, set: &[(usize, f32)]) -> Step {
        let mut values = [0.0; MAX_VALUES];
        for (slot, param) in values.iter_mut().zip(block.params()) {
            *slot = param.default;
        }
        for (index, value) in set {
            values[*index] = *value;
        }
        Step::new(block, values)
    }

    /// Red, green, blue, white, all opaque.
    const ROW: [u8; 16] = [
        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ];

    pub(super) fn draw(
        renderer: &Renderer,
        bytes: &[u8],
        size: (u32, u32),
        steps: &[Step],
    ) -> Vec<u8> {
        let canvas = renderer.canvas(size.0, size.1).expect("canvas");
        let picture = Rgba {
            width: size.0,
            height: size.1,
            bytes,
        };
        renderer
            .draw(
                &canvas,
                &[
                    Layer::Rgba(picture, Placement::canvas(size.0, size.1)),
                    Layer::Effect(steps, None),
                ],
            )
            .expect("draw");
        renderer.read(&canvas).expect("read")
    }

    fn close(got: &[u8], expected: &[u8]) {
        assert_eq!(got.len(), expected.len());
        for (index, (a, b)) in got.iter().zip(expected).enumerate() {
            assert!(a.abs_diff(*b) <= 2, "byte {index}: {got:?} vs {expected:?}");
        }
    }

    #[test]
    fn no_steps_and_resting_steps_leave_the_picture_alone() {
        let Some(renderer) = renderer() else { return };
        close(&draw(&renderer, &ROW, (4, 1), &[]), &ROW);
        let resting = [
            step(Block::Transform, &[]),
            step(Block::RgbSplit, &[]),
            step(Block::Blur, &[]),
            step(Block::Grade, &[]),
            step(Block::Flash, &[]),
            step(Block::Pixelate, &[]),
            step(Block::Invert, &[(0, 0.0)]),
            step(Block::ZoomBlur, &[]),
            step(Block::MotionBlur, &[]),
            step(Block::Swirl, &[]),
            step(Block::Ripple, &[]),
            step(Block::Bulge, &[]),
            step(Block::Glow, &[]),
            step(Block::LightLeak, &[]),
            step(Block::Hue, &[]),
            step(Block::Tile, &[]),
            step(Block::Posterize, &[]),
            step(Block::Edges, &[]),
            step(Block::GradientMap, &[]),
            step(Block::Grid, &[]),
            step(Block::Spotlight, &[]),
            step(Block::Reveal, &[]),
            step(Block::Stretch, &[]),
            step(Block::Dust, &[]),
            step(Block::Kaleido, &[]),
            step(Block::Fringe, &[]),
            step(Block::Halftone, &[]),
            step(Block::Prints, &[]),
            step(Block::Blocks, &[]),
            step(Block::Rays, &[]),
            step(Block::Focus, &[]),
            step(Block::Place, &[]),
            step(Block::Leak, &[]),
            step(Block::Burn, &[]),
            step(Block::Bokeh, &[]),
            step(Block::Flare, &[]),
            step(Block::Motes, &[]),
            step(Block::Embers, &[]),
            step(Block::Snow, &[]),
            step(Block::Rain, &[]),
            step(Block::Sparks, &[]),
            step(Block::Fog, &[]),
            step(Block::Smoke, &[]),
            step(Block::FilmGrain, &[]),
            step(Block::FilmDamage, &[]),
            step(Block::Grime, &[]),
            step(Block::Flicker, &[]),
            step(Block::Tape, &[]),
            step(Block::BandTear, &[]),
            step(Block::Paper, &[]),
            step(Block::Crumple, &[]),
            step(Block::BurnAway, &[]),
            step(Block::SpectralZoom, &[]),
            step(Block::LightPanels, &[]),
            step(Block::StripFocus, &[]),
            step(Block::ScanOut, &[]),
            step(Block::Quarters, &[]),
            step(Block::StreakTear, &[]),
            step(Block::FilmEnd, &[]),
        ];
        close(&draw(&renderer, &ROW, (4, 1), &resting), &ROW);
    }

    /// A flat mid grey picture, opaque.
    pub(super) fn grey(size: (u32, u32)) -> Vec<u8> {
        [128, 128, 128, 255].repeat((size.0 * size.1) as usize)
    }

    pub(super) fn mean(bytes: &[u8]) -> f64 {
        let colour = bytes.chunks(4).flat_map(|pixel| &pixel[..3]);
        colour.map(|byte| f64::from(*byte)).sum::<f64>() / (bytes.len() / 4 * 3) as f64
    }

    /// Blocks that draw light over the picture, each with the values that
    /// turn it on: `amount` first, then a `time` for the ones that move.
    const LIGHTS: &[(Block, &[(usize, f32)])] = &[
        (Block::Leak, &[(0, 1.5), (1, 1.3)]),
        (Block::Burn, &[(0, 1.0), (1, 0.4), (2, 1.3)]),
        (Block::Bokeh, &[(0, 1.0), (1, 1.3)]),
        (Block::Flare, &[(0, 1.0), (1, 0.5), (2, 1.3)]),
        (Block::Motes, &[(0, 2.0), (1, 1.3)]),
        (Block::Embers, &[(0, 2.0), (1, 1.3)]),
        (Block::Snow, &[(0, 1.0), (1, 1.3)]),
        (Block::Rain, &[(0, 2.0), (1, 1.3)]),
        (Block::Sparks, &[(0, 2.0), (1, 0.02)]),
        (Block::Fog, &[(0, 1.0), (1, 1.3)]),
        (Block::Smoke, &[(0, 1.0), (1, 1.3)]),
    ];

    #[test]
    fn drawn_light_only_brightens_and_draws_the_same_each_time() {
        let Some(renderer) = renderer() else { return };
        let size = (64, 36);
        let flat = grey(size);
        for (block, set) in LIGHTS {
            let lit = draw(&renderer, &flat, size, &[step(*block, set)]);
            assert!(
                lit.chunks(4)
                    .all(|pixel| pixel[..3].iter().all(|byte| *byte >= 127) && pixel[3] == 255),
                "{block:?} darkened a pixel"
            );
            assert!(mean(&lit) > 128.2, "{block:?} drew nothing: {}", mean(&lit));
            let again = draw(&renderer, &flat, size, &[step(*block, set)]);
            assert_eq!(lit, again, "{block:?}");
        }
    }

    /// Sparks cool to red by default; turned a third of the way round the
    /// colour wheel they cool to green instead, and their place moves.
    #[test]
    fn sparks_take_a_colour_and_a_place() {
        let Some(renderer) = renderer() else { return };
        let size = (96_u32, 54_u32);
        let black: Vec<u8> = [0, 0, 0, 255].repeat((size.0 * size.1) as usize);
        // Late in the burst, when most have cooled.
        let at = |set: &[(usize, f32)]| draw(&renderer, &black, size, &[step(Block::Sparks, set)]);
        let sums = |out: &[u8]| {
            let mut sum = [0.0_f64; 3];
            for pixel in out.chunks(4) {
                for channel in 0..3 {
                    sum[channel] += f64::from(pixel[channel]);
                }
            }
            sum
        };
        let red = sums(&at(&[(0, 2.0), (1, 0.6)]));
        let green = sums(&at(&[(0, 2.0), (1, 0.6), (12, 120.0)]));
        assert!(red[0] > red[1] * 1.2, "red sparks: {red:?}");
        assert!(green[1] > green[0] * 1.2, "green sparks: {green:?}");
        // Thrown from the left, the right half stays dark.
        let left = at(&[(0, 2.0), (1, 0.3), (3, 0.15), (10, 0.1)]);
        let right_half: f64 = left
            .chunks(4)
            .enumerate()
            .filter(|(index, _)| *index as u32 % size.0 >= size.0 * 3 / 4)
            .map(|(_, pixel)| f64::from(pixel[0]))
            .sum();
        assert!(right_half < 1.0, "{right_half}");
        assert!(mean(&left) > 0.1, "drew nothing");
    }

    /// A 96 by 96 picture, black, with a 16 pixel tile in its middle: red
    /// on its left half, blue on its right.
    fn one_tile() -> Vec<u8> {
        let mut bytes = [0, 0, 0, 255].repeat(96 * 96);
        for y in 40..56 {
            for x in 40..56 {
                let at = (y * 96 + x) * 4;
                let colour = if x < 48 {
                    [255, 0, 0, 255]
                } else {
                    [0, 0, 255, 255]
                };
                bytes[at..at + 4].copy_from_slice(&colour);
            }
        }
        bytes
    }

    fn pixel(bytes: &[u8], width: usize, x: usize, y: usize) -> [u8; 4] {
        let at = (y * width + x) * 4;
        [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]
    }

    #[test]
    fn a_pattern_repeats_one_tile_and_turns_some_by_its_seed() {
        let Some(renderer) = renderer() else { return };
        let size = (96_u32, 96_u32);
        let tile = one_tile();
        // The middle 16 pixels (a sixth of the side) repeated at its size.
        let cell = 16.0 / 96.0;
        let at = |set: &[(usize, f32)]| {
            let mut values = vec![(3, cell)];
            values.extend_from_slice(set);
            draw(&renderer, &tile, size, &[step(Block::Pattern, &values)])
        };
        let plain = at(&[]);
        // Every tile is the middle one: red on the left of each, blue on
        // the right, all over the frame.
        for (x, y) in [(4, 4), (20, 4), (84, 36), (4, 92)] {
            let tile_x = (x + 8) % 16;
            let expected = if tile_x < 8 {
                [255, 0, 0, 255]
            } else {
                [0, 0, 255, 255]
            };
            assert_eq!(pixel(&plain, 96, x, y), expected, "{x} {y}");
        }
        // Slid half a tile, the halves trade places.
        let slid = at(&[(5, 0.5)]);
        assert_eq!(pixel(&slid, 96, 44, 44), [0, 0, 255, 255]);
        // Turned at random: some tiles face another way, the same ones
        // every time, and another seed turns others.
        let red_left = |bytes: &[u8]| {
            (0..6)
                .flat_map(|ty| (0..6).map(move |tx| (tx, ty)))
                .map(|(tx, ty)| pixel(bytes, 96, tx * 16 + 3, ty * 16 + 8) == [255, 0, 0, 255])
                .collect::<Vec<_>>()
        };
        let turned = at(&[(7, 1.0)]);
        assert_eq!(turned, at(&[(7, 1.0)]));
        let faces = red_left(&turned);
        assert!(faces.iter().any(|left| *left), "{faces:?}");
        assert!(faces.iter().any(|left| !*left), "{faces:?}");
        assert_ne!(faces, red_left(&at(&[(7, 1.0), (8, 7.0)])));
        // Each tile is still the whole tile, turned: never a seam of
        // black between tiles.
        assert!(turned.chunks(4).all(|p| p[0] > 200 || p[2] > 200), "a seam");
        // Mixed to nothing, the picture is left as it was.
        assert_eq!(at(&[(0, 0.0)]), tile);
    }

    #[test]
    fn particles_are_thrown_the_same_every_time_in_their_colour() {
        let Some(renderer) = renderer() else { return };
        let size = (96_u32, 64_u32);
        let clear = vec![0_u8; (size.0 * size.1 * 4) as usize];
        let black: Vec<u8> = [0, 0, 0, 255].repeat((size.0 * size.1) as usize);
        let orange = 0xFF_80_00_u32 as f32;
        let thrown = |picture: &[u8], set: &[(usize, f32)]| {
            let mut values = vec![(1, 1.0), (13, 0.02), (14, 1.0), (16, orange), (17, orange)];
            values.extend_from_slice(set);
            draw(&renderer, picture, size, &[step(Block::Emitter, &values)])
        };
        let stream = thrown(&black, &[]);
        assert_eq!(stream, thrown(&black, &[]), "the same seed and time");
        assert_ne!(stream, thrown(&black, &[(2, 9.0)]), "another seed");
        let lit: Vec<[u8; 4]> = stream
            .chunks(4)
            .filter(|p| p[0] > 200)
            .map(|p| [p[0], p[1], p[2], p[3]])
            .collect();
        assert!(lit.len() > 20, "{} lit", lit.len());
        // Orange, not white: from and to are both orange.
        assert!(lit.iter().all(|p| p[1] < 170 && p[2] < 30), "{lit:?}");
        // Over a clear picture, the particles bring their own cover.
        let over_clear = thrown(&clear, &[]);
        assert!(over_clear.chunks(4).any(|p| p[3] > 200));
        assert!(over_clear.chunks(4).filter(|p| p[3] == 0).count() > 1000);
        // When time starts only the first is out, at the point it is
        // thrown from; at no amount none is drawn.
        let start = thrown(&black, &[(1, 0.0)]);
        let lit_at_start: Vec<usize> = start
            .chunks(4)
            .enumerate()
            .filter(|(_, p)| p[0] > 0)
            .map(|(index, _)| index)
            .collect();
        assert!(!lit_at_start.is_empty());
        assert!(lit_at_start.iter().all(|index| {
            let (x, y) = (*index as i32 % 96, *index as i32 / 96);
            (x - 48).abs() <= 3 && (y - 32).abs() <= 3
        }));
        assert_eq!(thrown(&black, &[(0, 0.0)]), black);
        // A burst of particles every second, each living half a second:
        // just after one, they are all near where they were thrown from,
        // and the burst before has died.
        let burst = thrown(
            &black,
            &[(1, 2.05), (6, 1.0), (7, 0.5), (9, 1.0), (12, 0.5)],
        );
        let far = burst.chunks(4).enumerate().filter(|(index, p)| {
            let (x, y) = (*index as i32 % 96, *index as i32 / 96);
            p[0] > 100 && ((x - 48).abs() > 20 || (y - 32).abs() > 20)
        });
        assert_eq!(far.count(), 0);
        assert!(burst.chunks(4).any(|p| p[0] > 100));
        // Living longer than the time between bursts, the one before is
        // still flying, farther out.
        let long = thrown(
            &black,
            &[(1, 2.05), (6, 1.0), (7, 0.5), (9, 1.0), (12, 3.0)],
        );
        let far = long.chunks(4).enumerate().filter(|(index, p)| {
            let (x, y) = (*index as i32 % 96, *index as i32 / 96);
            p[0] > 100 && ((x - 48).abs() > 20 || (y - 32).abs() > 20)
        });
        assert!(far.count() > 0);
    }

    #[test]
    fn particles_can_be_copies_of_the_picture_round_their_point() {
        let Some(renderer) = renderer() else { return };
        let size = (96_u32, 96_u32);
        // A clear picture with a green 8 pixel square in its middle.
        let mut sticker = vec![0_u8; 96 * 96 * 4];
        for y in 44..52 {
            for x in 44..52 {
                let at = (y * 96 + x) * 4;
                sticker[at..at + 4].copy_from_slice(&[0, 255, 0, 255]);
            }
        }
        let copies = |shape: f32| {
            draw(
                &renderer,
                &sticker,
                size,
                &[step(
                    Block::Emitter,
                    &[
                        (1, 1.2),
                        (5, 30.0),
                        (7, 0.6),
                        (9, 1.0),
                        (13, 4.0 / 96.0),
                        (14, 1.0),
                        (15, shape),
                    ],
                )],
            )
        };
        let over = copies(3.0);
        let alone = copies(4.0);
        let green = |bytes: &[u8]| {
            bytes
                .chunks(4)
                .enumerate()
                .filter(|(index, p)| {
                    let (x, y) = (index % 96, index / 96);
                    p[1] > 200 && p[3] > 200 && !(40..56).contains(&x) && !(40..56).contains(&y)
                })
                .count()
        };
        // Green copies fly out past the square, and only green.
        assert!(green(&alone) > 20, "{}", green(&alone));
        assert!(alone.chunks(4).all(|p| p[0] < 30 && p[2] < 30));
        // Laid over the picture they leave the square where it was; alone
        // it is gone but for copies passing.
        assert_eq!(pixel(&over, 96, 47, 47), [0, 255, 0, 255]);
        assert_eq!(green(&over), green(&alone));
    }

    /// Discs that take the scene's light are its colour where it is lit
    /// and nothing over black, where tinted discs light black too.
    #[test]
    fn scene_bokeh_takes_the_light_under_each_disc() {
        let Some(renderer) = renderer() else { return };
        let size = (128_u32, 72_u32);
        let picture: Vec<u8> = (0..size.0 * size.1)
            .flat_map(|at| {
                if at % size.0 < size.0 / 2 {
                    [0, 0, 0, 255]
                } else {
                    [255, 40, 40, 255]
                }
            })
            .collect();
        // Per channel, how much the left quarter and the right half rose.
        let rise = |out: &[u8]| {
            let mut left = [0.0_f64; 3];
            let mut right = [0.0_f64; 3];
            for (at, (pixel, before)) in out.chunks(4).zip(picture.chunks(4)).enumerate() {
                let x = at as u32 % size.0;
                for channel in 0..3 {
                    let up = f64::from(pixel[channel]) - f64::from(before[channel]);
                    if x < size.0 / 4 {
                        left[channel] += up;
                    } else if x >= size.0 / 2 {
                        right[channel] += up;
                    }
                }
            }
            let (quarter, half) = (
                f64::from(size.0 * size.1 / 4),
                f64::from(size.0 * size.1 / 2),
            );
            (left.map(|sum| sum / quarter), right.map(|sum| sum / half))
        };
        let lit = |scene: f32| {
            draw(
                &renderer,
                &picture,
                size,
                &[step(Block::Bokeh, &[(0, 1.0), (1, 1.3), (9, scene)])],
            )
        };
        let (left, _) = rise(&lit(0.0));
        assert!(left[0] > 1.0, "tinted discs light black: {left:?}");
        let (left, right) = rise(&lit(1.0));
        assert!(
            left.iter().all(|up| *up < 0.05),
            "black stays black: {left:?}"
        );
        assert!(right[1] > 0.3, "red discs on red: {right:?}");
        assert!(right[2] < right[1] + 0.05, "{right:?}");
    }

    #[test]
    fn drawn_light_is_as_bright_at_twice_the_size_and_on_a_tall_frame() {
        let Some(renderer) = renderer() else { return };
        for (block, set) in LIGHTS {
            let small = draw(&renderer, &grey((64, 36)), (64, 36), &[step(*block, set)]);
            let large = draw(&renderer, &grey((128, 72)), (128, 72), &[step(*block, set)]);
            let (small, large) = (mean(&small), mean(&large));
            assert!((small - large).abs() < 4.0, "{block:?}: {small} vs {large}");
            let tall = draw(&renderer, &grey((36, 64)), (36, 64), &[step(*block, set)]);
            assert!(
                mean(&tall) > 128.2,
                "{block:?} drew nothing on a tall frame: {}",
                mean(&tall)
            );
        }
    }

    #[test]
    fn film_marks_light_or_shade_the_picture_as_named_and_draw_the_same_each_time() {
        let Some(renderer) = renderer() else { return };
        let size = (480, 270);
        let flat = grey(size);
        let run = |block: Block, set: &[(usize, f32)]| {
            let once = draw(&renderer, &flat, size, &[step(block, set)]);
            let again = draw(&renderer, &flat, size, &[step(block, set)]);
            assert_eq!(once, again, "{block:?}");
            assert!(once.chunks(4).all(|pixel| pixel[3] == 255), "{block:?}");
            once
        };
        // Grain goes both ways and leaves the picture as bright as it was.
        let grain = run(Block::FilmGrain, &[(0, 0.3), (1, 1.3)]);
        assert!(grain.chunks(4).any(|pixel| pixel[0] > 134));
        assert!(grain.chunks(4).any(|pixel| pixel[0] < 122));
        assert!((mean(&grain) - 128.0).abs() < 2.0, "{}", mean(&grain));
        // Bright dirt only lifts, dark dirt and flicker only lower.
        let damage = run(Block::FilmDamage, &[(0, 2.0), (1, 1.3), (3, 2.0)]);
        assert!(damage.chunks(4).all(|pixel| pixel[0] >= 127));
        assert!(damage.chunks(4).any(|pixel| pixel[0] > 180));
        for (block, set) in [
            (Block::Grime, &[(0, 1.0), (1, 1.3)][..]),
            (Block::Flicker, &[(0, 0.5), (1, 1.3), (4, 1.0)][..]),
            (Block::Paper, &[(0, 1.0), (7, 1.0)][..]),
            (Block::Crumple, &[(0, 1.0)][..]),
        ] {
            let shaded = run(block, set);
            assert!(
                shaded
                    .chunks(4)
                    .all(|pixel| pixel[..3].iter().all(|byte| *byte <= 129)),
                "{block:?} lit a pixel"
            );
            assert!(mean(&shaded) < 127.0, "{block:?}: {}", mean(&shaded));
        }
        // Tape shades the picture with its scan lines and lights it with
        // its static.
        let tape = run(Block::Tape, &[(0, 1.0), (1, 1.3), (7, 3.0)]);
        assert!(mean(&tape) < 127.0, "{}", mean(&tape));
        assert!(tape.chunks(4).any(|pixel| pixel[0] > 160));
    }

    #[test]
    fn a_torn_print_keeps_its_middle_and_loses_bites_from_its_edge() {
        let Some(renderer) = renderer() else { return };
        let size = (240, 240);
        let flat = grey(size);
        let print = |torn: f32| {
            let set = [(0, 0.5), (7, 0.05), (12, torn)];
            draw(&renderer, &flat, size, &[step(Block::Place, &set)])
        };
        let (cut, torn) = (print(0.0), print(1.0));
        assert_eq!(torn, print(1.0));
        let alpha = |frame: &[u8], x: usize, y: usize| frame[4 * (y * 240 + x) + 3];
        // The middle is whole either way.
        assert_eq!((alpha(&cut, 120, 120), alpha(&torn, 120, 120)), (255, 255));
        // The cut print's edge is a straight line; the torn one's is not,
        // so along a row just inside the cut edge some of it is gone and
        // along a row just outside some of it is there.
        let covered =
            |frame: &[u8], y: usize| (60..180).filter(|x| alpha(frame, *x, y) > 128).count();
        assert_eq!((covered(&cut, 56), covered(&cut, 52)), (120, 0));
        let (inside, outside) = (covered(&torn, 56), covered(&torn, 52));
        assert!(inside < 120 || outside > 0, "{inside} {outside}");
        assert!(inside + outside > 20, "{inside} {outside}");
    }

    #[test]
    fn the_drawn_reveals_show_nothing_then_part_then_all_of_the_picture() {
        let Some(renderer) = renderer() else { return };
        let size = (96, 64);
        let flat = grey(size);
        for kind in [8.0, 9.0, 10.0] {
            let reveal = |progress: f32| {
                let set = [(0, progress), (1, kind), (4, 3.0)];
                draw(&renderer, &flat, size, &[step(Block::Reveal, &set)])
            };
            assert!(mean(&reveal(0.0)) < 1.0, "kind {kind} starts shown");
            assert_eq!(reveal(1.0), flat, "kind {kind}");
            let half = reveal(0.5);
            assert_eq!(half, reveal(0.5), "kind {kind}");
            assert!(
                mean(&half) > 10.0 && mean(&half) < 118.0,
                "kind {kind} at half: {}",
                mean(&half)
            );
        }
    }

    #[test]
    fn a_burn_chars_then_removes_the_picture_and_leaves_it_clear_or_black() {
        let Some(renderer) = renderer() else { return };
        let size = (96, 64);
        let flat = grey(size);
        let burn = |progress: f32, clear: f32| {
            let set = [(0, progress), (5, clear)];
            draw(&renderer, &flat, size, &[step(Block::BurnAway, &set)])
        };
        let alphas = |frame: &[u8]| frame.chunks(4).map(|pixel| pixel[3]).collect::<Vec<u8>>();
        // All of it is gone at the end: clear, or black.
        assert!(burn(1.0, 1.0).iter().all(|byte| *byte == 0));
        let black = burn(1.0, 0.0);
        assert!(black.chunks(4).all(|pixel| pixel == [0, 0, 0, 255]));
        // Half way, some is gone, some is whole, some is charred darker
        // than the picture and the rim glows redder than it.
        let half = burn(0.5, 1.0);
        assert_eq!(half, burn(0.5, 1.0));
        let alpha = alphas(&half);
        assert!(alpha.contains(&0) && alpha.contains(&255));
        let whole = half.chunks(4).filter(|pixel| pixel[3] == 255);
        assert!(whole.clone().any(|pixel| pixel[..3] == [128, 128, 128]));
        assert!(whole.clone().any(|pixel| pixel[0] < 40 && pixel[2] < 40));
        assert!(whole.clone().any(|pixel| pixel[0] > 200 && pixel[2] < 120));
    }

    #[test]
    fn invert_grade_and_flash_change_colour_as_named() {
        let Some(renderer) = renderer() else { return };
        let inverted = draw(&renderer, &ROW, (4, 1), &[step(Block::Invert, &[])]);
        close(
            &inverted,
            &[
                0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255, 0, 0, 0, 255,
            ],
        );
        let grey = draw(&renderer, &ROW, (4, 1), &[step(Block::Grade, &[(2, 0.0)])]);
        for pixel in grey.chunks(4) {
            assert!(pixel[0].abs_diff(pixel[1]) <= 1 && pixel[1].abs_diff(pixel[2]) <= 1);
        }
        let white = draw(&renderer, &ROW, (4, 1), &[step(Block::Flash, &[(0, 1.0)])]);
        close(&white, &[255; 16]);
    }

    /// Into light and back leaves every byte, at every alpha, where it
    /// was: the half-float picture between keeps all eight bits.
    #[test]
    fn every_byte_comes_back_from_light_as_it_went_in() {
        let Some(renderer) = renderer() else { return };
        let alphas = [255u8, 200, 128, 37, 1, 0];
        let (width, height) = (256u32, alphas.len() as u32);
        let mut scene = Vec::with_capacity((width * height * 4) as usize);
        for alpha in alphas {
            for value in 0..=255u8 {
                // Premultiplied: no channel above its alpha.
                let v = value.min(alpha);
                scene.extend_from_slice(&[v, v / 2, alpha - v / 3 * u8::from(alpha > 0), alpha]);
            }
        }
        // A step that moves nothing, in light; one at rest on encoded
        // values; and a chain that goes from one to the other and back.
        let (moving, grading) = (step(Block::Transform, &[]), step(Block::Grade, &[]));
        for chain in [
            vec![moving],
            vec![grading],
            vec![moving, grading, moving, grading],
        ] {
            let got = draw(&renderer, &scene, (width, height), &chain);
            for (index, (a, b)) in got.iter().zip(&scene).enumerate() {
                assert!(a.abs_diff(*b) <= 1, "{chain:?}, byte {index}: {a} vs {b}");
            }
        }
    }

    /// A blur averages light, not encoded values: black and white mixed
    /// half and half is half the light, which encodes far above half way.
    #[test]
    fn a_blur_averages_light_so_bright_detail_stays_bright() {
        let Some(renderer) = renderer() else { return };
        // Black and white columns, one pixel each.
        let (width, height) = (64u32, 4u32);
        let scene: Vec<u8> = (0..width * height)
            .flat_map(|index| {
                if index % 2 == 0 {
                    [255, 255, 255, 255]
                } else {
                    [0, 0, 0, 255]
                }
            })
            .collect();
        let blur = step(Block::Blur, &[(0, 2.0)]);
        let got = draw(&renderer, &scene, (width, height), &[blur]);
        // About half of white's light, Rec. 709 encoded: 1.099 * 0.5^0.45
        // - 0.099 is 0.705, or 180 of 255; the 17 taps take 8 or 9 white
        // columns, 175 or 185. Averaging the bytes would give near 128.
        let middle = &got[((2 * width + 32) * 4) as usize..][..4];
        for channel in &middle[..3] {
            assert!((172..=188).contains(channel), "{middle:?}");
        }
        assert_eq!(middle[3], 255);
    }

    /// Every draw of every block reads only pictures already drawn, never
    /// the one it draws, and a block's working pictures are all drawn.
    fn check_plan(plan: &super::Plan, what: &str) {
        use super::Picture;
        let mut drawn = vec![false; plan.work.len()];
        for draw in &plan.draws {
            for read in std::iter::once(draw.read).chain(draw.other) {
                if let Picture::Work(index) = read {
                    assert!(
                        drawn[index],
                        "{what}: reads work {index} before it is drawn"
                    );
                }
                assert!(
                    read != draw.write || read == Picture::Current,
                    "{what}: draws the picture it reads"
                );
            }
            if let Picture::Work(index) = draw.write {
                drawn[index] = true;
            }
        }
        assert!(
            drawn.iter().all(|done| *done),
            "{what}: a working picture never drawn"
        );
        for shrink in &plan.work {
            assert!(shrink.is_power_of_two() && *shrink <= 4096, "{what}");
        }
    }

    #[test]
    fn every_block_plan_reads_only_what_it_has_drawn() {
        use cutlass_effects::Block;
        for size in [(1, 1), (64, 4), (1920, 1080), (3840, 2160)] {
            for block in Block::ALL {
                for at in [0.0, 0.5, 1.0] {
                    let mut values = [0.0; MAX_VALUES];
                    for (slot, param) in values.iter_mut().zip(block.params()) {
                        *slot = param.min + (param.max - param.min) * at;
                    }
                    let plan = super::plan(&Step::new(block, values), size);
                    check_plan(&plan, &format!("{block:?} at {at} on {size:?}"));
                }
            }
        }
    }

    /// However wide, a blur is a handful of draws on a few pictures, none
    /// of whose kernels takes more taps as the blur grows.
    #[test]
    fn a_blur_plan_stays_small_however_wide() {
        // Up to the widest blur on an 8K picture: a tenth of its short
        // side, about 430 pixels.
        for reach in [0.0, 1.0, 5.0, 40.0, 200.0, 440.0] {
            let plan = super::blur_plan(reach);
            assert!(plan.draws.len() <= 9, "{reach}: {plan:?}");
            assert!(plan.work.len() <= 7, "{reach}: {plan:?}");
            for draw in &plan.draws {
                if draw.kernel == super::GAUSS {
                    // Sigma in texels of the picture it is drawn on.
                    assert!(draw.values[0] <= 8.0, "{reach}: {plan:?}");
                }
            }
        }
        assert!(super::blur_plan(0.0).draws.is_empty());
    }

    #[test]
    fn a_glow_plan_stays_small_on_every_picture() {
        let widest = Block::Glow.params()[1].max;
        for size in [(1, 1), (64, 64), (1920, 1080), (3840, 2160), (7680, 4320)] {
            for radius in [0.0, 0.01, 0.05, widest] {
                let mut values = [0.0; MAX_VALUES];
                values[..7].copy_from_slice(&[1.0, radius, 0.6, 0.5, 1.0, 1.0, 1.0]);
                let plan = super::glow_plan(&values, size);
                // Bright part, halvings, the way back up, the add.
                assert!(plan.draws.len() <= 14, "{size:?} {radius}: {plan:?}");
                assert!(plan.work.len() <= 13, "{size:?} {radius}: {plan:?}");
                // No level is smaller than two texels across.
                let short = size.0.min(size.1);
                assert!(
                    plan.work
                        .iter()
                        .all(|shrink| short / shrink >= 2 || *shrink == 1),
                    "{size:?} {radius}: {plan:?}"
                );
            }
        }
        let mut off = [0.0; MAX_VALUES];
        off[1] = 0.05;
        assert!(super::glow_plan(&off, (1920, 1080)).draws.is_empty());
    }

    /// The light a strong glow adds to a white square a tenth of the
    /// picture wide, at points a fortieth and a twentieth of the picture
    /// beside it.
    fn glow_beside(renderer: &Renderer, side: u32) -> [f64; 2] {
        let square = side / 10;
        let start = side / 2 - square / 2;
        let inside = |v: u32| v >= start && v < start + square;
        let scene: Vec<u8> = (0..side * side)
            .flat_map(|index| {
                if inside(index % side) && inside(index / side) {
                    [255, 255, 255, 255]
                } else {
                    [0, 0, 0, 255]
                }
            })
            .collect();
        let glow = step(Block::Glow, &[(0, 3.0), (1, 0.2)]);
        let got = draw(renderer, &scene, (side, side), &[glow]);
        let middle = side / 2;
        let edge = start + square;
        [side / 40, side / 20].map(|away| {
            let x = edge + away;
            light(got[((middle * side + x) * 4) as usize])
        })
    }

    #[test]
    fn a_glow_spreads_alike_at_every_size() {
        let Some(renderer) = renderer() else { return };
        // The small picture glows on its own pixels; the large one from a
        // halved copy, as a 4K frame does.
        let small = glow_beside(&renderer, 200);
        let large = glow_beside(&renderer, 1200);
        for (s, l) in small.iter().zip(&large) {
            assert!(*s > 0.01 && *l > 0.01, "{small:?} {large:?}");
            assert!((s / l - 1.0).abs() < 0.25, "{small:?} {large:?}");
        }
        // It falls off away from the light.
        assert!(small[1] < small[0] && large[1] < large[0]);
    }

    #[test]
    fn a_glow_grows_with_brightness_and_holds_back_below_its_threshold() {
        let Some(renderer) = renderer() else { return };
        let size = (32u32, 32u32);
        // The glow beside a patch in the middle, as linear light.
        let beside = |level: u8, threshold: f32| {
            let scene: Vec<u8> = (0..size.0 * size.1)
                .flat_map(|index| {
                    let (x, y) = (index % size.0, index / size.0);
                    let v = if (12..20).contains(&x) && (12..20).contains(&y) {
                        level
                    } else {
                        0
                    };
                    [v, v, v, 255]
                })
                .collect();
            let glow = step(Block::Glow, &[(0, 1.0), (1, 0.2), (2, threshold)]);
            let got = draw(&renderer, &scene, size, &[glow]);
            light(got[((16 * size.0 + 22) * 4) as usize])
        };
        let white = beside(255, 0.6);
        let light_grey = beside(220, 0.6);
        assert!(
            white > light_grey && light_grey > 0.0,
            "{white} {light_grey}"
        );
        // Below the knee nothing glows; a higher threshold glows less.
        assert_eq!(beside(90, 0.6), 0.0);
        assert!(beside(255, 0.9) < white);
    }

    #[test]
    fn light_past_a_clear_edge_shows_as_it_does_over_black() {
        let Some(renderer) = renderer() else { return };
        let size = (32u32, 32u32);
        // A white patch in the middle, on black or on nothing.
        let patch = |around: [u8; 4]| -> Vec<u8> {
            (0..size.0 * size.1)
                .flat_map(|index| {
                    let (x, y) = (index % size.0, index / size.0);
                    if (12..20).contains(&x) && (12..20).contains(&y) {
                        [255, 255, 255, 255]
                    } else {
                        around
                    }
                })
                .collect()
        };
        let glow = step(Block::Glow, &[(0, 3.0), (1, 0.2)]);
        // A colour block after it reads the halo through the change of
        // values, and leaves grey grey.
        let grade = step(Block::Grade, &[(1, 1.0), (2, 1.0)]);
        let at = ((16 * size.0 + 22) * 4) as usize;
        for steps in [vec![glow], vec![glow, grade]] {
            let on_black = draw(&renderer, &patch([0, 0, 0, 255]), size, &steps);
            let on_clear = draw(&renderer, &patch([0, 0, 0, 0]), size, &steps);
            let (black, clear) = (&on_black[at..at + 4], &on_clear[at..at + 4]);
            assert!(black[0] > 10, "{black:?}");
            // Premultiplied, so over black it is the same light.
            close(&clear[..3], &black[..3]);
            assert!(clear[3] >= clear[0] && clear[3] > 0, "{clear:?}");
        }
    }

    #[test]
    fn a_glow_takes_its_tint() {
        let Some(renderer) = renderer() else { return };
        let size = (16u32, 16u32);
        let spot: Vec<u8> = (0..size.0 * size.1)
            .flat_map(|index| {
                let (x, y) = (index % size.0, index / size.0);
                let v = if (6..10).contains(&x) && (6..10).contains(&y) {
                    255
                } else {
                    0
                };
                [v, v, v, 255]
            })
            .collect();
        // A red glow from white light.
        let red = step(
            Block::Glow,
            &[(0, 2.0), (1, 0.3), (4, 1.0), (5, 0.0), (6, 0.0)],
        );
        let got = draw(&renderer, &spot, size, &[red]);
        let beside = ((8 * size.0 + 12) * 4) as usize;
        assert!(got[beside] > 0, "{:?}", &got[beside..beside + 4]);
        assert_eq!(got[beside + 1], 0);
        assert_eq!(got[beside + 2], 0);
    }

    /// The blocks that average light work in light; the ones tuned by eye
    /// on encoded values are handed encoded values.
    #[test]
    fn blurs_work_in_light_and_colour_looks_on_encoded_values() {
        use super::{Space, space};
        for block in [
            Block::Blur,
            Block::ZoomBlur,
            Block::MotionBlur,
            Block::Focus,
            Block::Glow,
            Block::Blend,
        ] {
            assert_eq!(space(block), Some(Space::Light), "{block:?}");
        }
        for block in [
            Block::Grade,
            Block::Hue,
            Block::Posterize,
            Block::GradientMap,
            Block::Rays,
            Block::LightLeak,
        ] {
            assert_eq!(space(block), Some(Space::Display), "{block:?}");
        }
        for block in [
            Block::Transform,
            Block::Swirl,
            Block::Slices,
            Block::RgbSplit,
        ] {
            assert_eq!(space(block), None, "{block:?}");
        }
    }

    #[test]
    fn a_block_that_moves_pixels_runs_on_what_the_chain_holds() {
        use super::Space::{Display, Light};
        let chain = |blocks: &[Block]| {
            let steps: Vec<Step> = blocks.iter().map(|block| step(*block, &[])).collect();
            super::spaces(&steps)
        };
        // A VHS look: moved, then graded, all on encoded values.
        assert_eq!(
            chain(&[Block::Slices, Block::RgbSplit, Block::Grade, Block::Noise]),
            [Display; 4]
        );
        assert_eq!(chain(&[Block::Transform, Block::Blur]), [Light, Light]);
        assert_eq!(
            chain(&[Block::Blur, Block::Swirl, Block::Grade, Block::Mirror]),
            [Light, Light, Display, Display]
        );
        assert_eq!(chain(&[Block::Transform]), [Display]);
    }

    /// Linear light of a Rec. 709 encoded byte.
    fn light(byte: u8) -> f64 {
        let e = f64::from(byte) / 255.0;
        if e < 0.081 {
            e / 4.5
        } else {
            ((e + 0.099) / 1.099).powf(1.0 / 0.45)
        }
    }

    /// The spread of the light in `row` about `middle`, in pixels.
    fn spread(row: &[u8], middle: f64) -> f64 {
        let (mut total, mut moment) = (0.0, 0.0);
        for (x, byte) in row.iter().enumerate() {
            let weight = light(*byte);
            let d = x as f64 + 0.5 - middle;
            total += weight;
            moment += weight * d * d;
        }
        (moment / total).sqrt()
    }

    #[test]
    fn a_blur_spreads_a_line_evenly_with_no_gaps() {
        let Some(renderer) = renderer() else { return };
        // One white column in the middle of 128 black ones.
        let (width, height) = (128u32, 4u32);
        let scene: Vec<u8> = (0..width * height)
            .flat_map(|index| {
                if index % width == 64 {
                    [255, 255, 255, 255]
                } else {
                    [0, 0, 0, 255]
                }
            })
            .collect();
        // A reach of 40 pixels: ten times the 4 pixel short side. Wide
        // enough to be drawn on a picture an eighth of the size.
        let blur = step(Block::Blur, &[(0, 10.0)]);
        let got = draw(&renderer, &scene, (width, height), &[blur]);
        let row: Vec<u8> = got[..(width * 4) as usize]
            .chunks(4)
            .map(|pixel| pixel[0])
            .collect();
        // Every column near the line gets some of it, the same either
        // side, less the further away, with no gap or step.
        for offset in 1..=38 {
            let (left, right) = (row[64 - offset], row[64 + offset]);
            assert!(
                left > 0 && right > 0,
                "a gap {offset} from the line: {row:?}"
            );
            assert!(left.abs_diff(right) <= 2, "lopsided at {offset}: {row:?}");
            assert!(
                right <= row[64 + offset - 1] + 1,
                "a step at {offset}: {row:?}"
            );
        }
        // Spread as a box of 40 each side would: 40 / sqrt(3).
        let got = spread(&row, 64.5);
        assert!((got - 23.1).abs() < 3.0, "spread {got}: {row:?}");
    }

    /// The same blur is the same share of the picture however large the
    /// picture is: drawn whole on a small one, on a smaller copy of a
    /// large one, the spread agrees.
    #[test]
    fn a_blur_spreads_alike_at_every_size() {
        let Some(renderer) = renderer() else { return };
        let mut spreads = Vec::new();
        for side in [64u32, 512] {
            // A white line a 64th of the picture wide, in the middle.
            let line = side / 64;
            let scene: Vec<u8> = (0..side * side)
                .flat_map(|index| {
                    let x = index % side;
                    if x >= side / 2 && x < side / 2 + line {
                        [255, 255, 255, 255]
                    } else {
                        [0, 0, 0, 255]
                    }
                })
                .collect();
            let blur = step(Block::Blur, &[(0, 0.08)]);
            let got = draw(&renderer, &scene, (side, side), &[blur]);
            let middle = ((side / 2) * side * 4) as usize;
            let row: Vec<u8> = got[middle..middle + (side * 4) as usize]
                .chunks(4)
                .map(|pixel| pixel[0])
                .collect();
            let centre = f64::from(side / 2) + f64::from(line) / 2.0;
            spreads.push(spread(&row, centre) / f64::from(side));
        }
        // 0.08 of the side each way as a box: 0.046 of the side.
        for got in &spreads {
            assert!((got - 0.0462).abs() < 0.004, "{spreads:?}");
        }
    }

    #[test]
    fn mirror_copies_the_left_half_onto_the_right() {
        let Some(renderer) = renderer() else { return };
        let mirrored = draw(&renderer, &ROW, (4, 1), &[step(Block::Mirror, &[])]);
        close(
            &mirrored,
            &[
                255, 0, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 255, 0, 0, 255,
            ],
        );
    }

    #[test]
    fn an_effect_changes_only_what_is_below_it() {
        let Some(renderer) = renderer() else { return };
        let canvas = renderer.canvas(4, 1).expect("canvas");
        let blue = [0, 0, 255, 255];
        let mut place = Placement::canvas(1, 1);
        place.to_picture = cutlass_gpu::Affine([1.0, 0.0, -3.0, 0.0, 1.0, 0.0]).into();
        let steps = [step(Block::Invert, &[])];
        renderer
            .draw(
                &canvas,
                &[
                    Layer::Rgba(
                        Rgba {
                            width: 4,
                            height: 1,
                            bytes: &ROW,
                        },
                        Placement::canvas(4, 1),
                    ),
                    Layer::Effect(&steps, None),
                    Layer::Rgba(
                        Rgba {
                            width: 1,
                            height: 1,
                            bytes: &blue,
                        },
                        place,
                    ),
                ],
            )
            .expect("draw");
        let got = renderer.read(&canvas).expect("read");
        close(
            &got[..12],
            &[0, 255, 255, 255, 255, 0, 255, 255, 255, 255, 0, 255],
        );
        close(&got[12..], &blue);
    }

    #[test]
    fn colour_steps_keep_transparent_pixels_transparent() {
        let Some(renderer) = renderer() else { return };
        let clear = [0u8; 16];
        let steps = [
            step(Block::Grade, &[(0, 0.5), (1, 2.0)]),
            step(Block::Invert, &[]),
            step(Block::Noise, &[(0, 1.0), (1, 9.0)]),
            step(Block::Vignette, &[(0, 1.0)]),
        ];
        close(&draw(&renderer, &clear, (4, 1), &steps), &clear);
    }

    fn solid(size: (u32, u32), pixel: [u8; 4]) -> Vec<u8> {
        pixel.repeat((size.0 * size.1) as usize)
    }

    #[test]
    fn hue_posterize_and_tile_change_colour_and_layout_as_named() {
        let Some(renderer) = renderer() else { return };
        // A third of the way round the wheel, red becomes green.
        let red = [255, 0, 0, 255];
        close(
            &draw(&renderer, &red, (1, 1), &[step(Block::Hue, &[(0, 120.0)])]),
            &[0, 255, 0, 255],
        );
        let greys = [100, 100, 100, 255, 200, 200, 200, 255];
        close(
            &draw(
                &renderer,
                &greys,
                (2, 1),
                &[step(Block::Posterize, &[(0, 2.0)])],
            ),
            &[0, 0, 0, 255, 255, 255, 255, 255],
        );
        // Two copies across: red, green, blue, white, twice.
        let wide: Vec<u8> = ROW.chunks(4).flat_map(|pixel| pixel.repeat(2)).collect();
        let tiled = draw(&renderer, &wide, (8, 1), &[step(Block::Tile, &[(0, 2.0)])]);
        close(&tiled, &[ROW, ROW].concat());
    }

    #[test]
    fn moving_blocks_only_move_pixels_so_a_flat_colour_stays_flat() {
        let Some(renderer) = renderer() else { return };
        let size = (16, 12);
        let flat = solid(size, [40, 120, 200, 255]);
        for moved in [
            step(Block::ZoomBlur, &[(0, 0.4)]),
            step(Block::MotionBlur, &[(0, 0.2), (1, 30.0)]),
            step(Block::Swirl, &[(0, 360.0)]),
            step(Block::Ripple, &[(0, 0.05), (3, 2.0)]),
            step(Block::Bulge, &[(0, 0.8)]),
            step(Block::Bulge, &[(0, -0.8)]),
            step(Block::Grid, &[(0, 3.0), (1, 2.0), (2, 1.5)]),
            step(Block::Kaleido, &[(0, 6.0), (1, 30.0)]),
            step(Block::Fringe, &[(0, 0.1)]),
            step(Block::Stretch, &[(0, 1.5), (1, 0.7)]),
            step(Block::BandTear, &[(0, 2.0), (1, 0.5), (2, 1.3), (6, 1.0)]),
        ] {
            close(&draw(&renderer, &flat, size, &[moved]), &flat);
        }
    }

    #[test]
    fn a_motion_blur_smears_along_its_angle_only() {
        let Some(renderer) = renderer() else { return };
        let size = (16u32, 16u32);
        // One white column on black.
        let column: Vec<u8> = (0..size.0 * size.1)
            .flat_map(|index| {
                let v = if index % size.0 == 8 { 255 } else { 0 };
                [v, v, v, 255]
            })
            .collect();
        let across = draw(
            &renderer,
            &column,
            size,
            &[step(Block::MotionBlur, &[(0, 0.2)])],
        );
        assert!(across[4 * 6] > 0, "the light spreads sideways");
        let down = draw(
            &renderer,
            &column,
            size,
            &[step(Block::MotionBlur, &[(0, 0.2), (1, 90.0)])],
        );
        close(&down, &column);
    }

    #[test]
    fn glow_spreads_only_light_above_its_threshold() {
        let Some(renderer) = renderer() else { return };
        let size = (15u32, 15u32);
        // A white patch three pixels square in the middle of black.
        let spot: Vec<u8> = (0..size.0 * size.1)
            .flat_map(|index| {
                let (x, y) = (index % size.0, index / size.0);
                let v = if (6..9).contains(&x) && (6..9).contains(&y) {
                    255
                } else {
                    0
                };
                [v, v, v, 255]
            })
            .collect();
        let glowing = draw(
            &renderer,
            &spot,
            size,
            &[step(Block::Glow, &[(0, 3.0), (1, 0.3)])],
        );
        let beside = 4 * (7 * size.0 + 4) as usize;
        assert!(glowing[beside] > 0, "the light reaches past the patch");
        let dim = solid(size, [80, 80, 80, 255]);
        close(
            &draw(&renderer, &dim, size, &[step(Block::Glow, &[(0, 3.0)])]),
            &dim,
        );
    }

    /// A blend of mode `mode` and `amount` over the kept picture `with`.
    fn blend(mode: f32, amount: f32, with: u8) -> Step {
        let mut blend = step(Block::Blend, &[(0, mode), (1, amount)]);
        blend.with = Some(with);
        blend
    }

    /// `block` with `set`, keeping its result in `slot`.
    fn saving(block: Block, set: &[(usize, f32)], slot: u8) -> Step {
        let mut saving = step(block, set);
        saving.save = Some(slot);
        saving
    }

    /// Black, a mid grey and white, with a dim red, in one row.
    const LEVELS: [u8; 16] = [
        0, 0, 0, 255, 128, 128, 128, 255, 255, 255, 255, 255, 90, 20, 20, 255,
    ];

    #[test]
    fn a_blend_lays_the_original_back_by_its_mode_and_amount() {
        let Some(renderer) = renderer() else { return };
        let size = (4u32, 1u32);
        let invert = step(Block::Invert, &[(0, 1.0)]);
        let inverted = draw(&renderer, &LEVELS, size, &[invert]);
        // At amount 0 the picture so far; mixing all the way, the original.
        for mode in 0..=4 {
            let got = draw(
                &renderer,
                &LEVELS,
                size,
                &[invert, blend(mode as f32, 0.0, 0)],
            );
            close(&got, &inverted);
        }
        close(
            &draw(&renderer, &LEVELS, size, &[invert, blend(4.0, 1.0, 0)]),
            &LEVELS,
        );
        // Each mode in light, against the inverted picture below.
        let by_mode = |mode: f32| draw(&renderer, &LEVELS, size, &[invert, blend(mode, 1.0, 0)]);
        let (added, screened, multiplied, lighter) =
            (by_mode(0.0), by_mode(1.0), by_mode(2.0), by_mode(3.0));
        for channel in (0..16).filter(|index| index % 4 != 3) {
            let (below, laid) = (light(inverted[channel]), light(LEVELS[channel]));
            let near = |got: u8, want: f64, what: &str| {
                let want = want.min(1.0);
                assert!(
                    (light(got) - want).abs() < 0.01 + want * 0.03,
                    "{what} channel {channel}: {} vs {want}",
                    light(got)
                );
            };
            near(added[channel], below + laid, "add");
            near(screened[channel], below + laid * (1.0 - below), "screen");
            near(multiplied[channel], below * laid, "multiply");
            near(lighter[channel], below.max(laid), "lighten");
        }
        // Alpha is the picture so far's.
        assert!(added.chunks(4).all(|pixel| pixel[3] == 255));
    }

    #[test]
    fn a_kept_picture_outlasts_the_steps_after_it_in_either_space() {
        let Some(renderer) = renderer() else { return };
        let size = (16u32, 8u32);
        let scene: Vec<u8> = (0..size.0 * size.1)
            .flat_map(|index| {
                let (x, y) = (index % size.0, index / size.0);
                [(x * 16) as u8, (y * 32) as u8, 200, 255]
            })
            .collect();
        let soft = [(0, 0.2)];
        // Kept in light, by a blur.
        let blurred = draw(&renderer, &scene, size, &[step(Block::Blur, &soft)]);
        let invert = step(Block::Invert, &[(0, 1.0)]);
        let swirl = step(Block::Swirl, &[(0, 2.0)]);
        let kept_light = [
            saving(Block::Blur, &soft, 1),
            invert,
            swirl,
            invert,
            swirl,
            blend(4.0, 1.0, 1),
        ];
        close(&draw(&renderer, &scene, size, &kept_light), &blurred);
        // Kept as encoded values, by an invert, and blended in light.
        let inverted = draw(&renderer, &scene, size, &[invert]);
        let kept_encoded = [
            saving(Block::Invert, &[(0, 1.0)], 2),
            step(Block::Blur, &soft),
            invert,
            blend(4.0, 1.0, 2),
        ];
        close(&draw(&renderer, &scene, size, &kept_encoded), &inverted);
        // Two kept at once, and the original besides.
        let both = [
            saving(Block::Blur, &soft, 1),
            saving(Block::Invert, &[(0, 1.0)], 2),
            swirl,
            blend(4.0, 1.0, 1),
            blend(4.0, 0.0, 2),
        ];
        close(&draw(&renderer, &scene, size, &both), &blurred);
        let back = [
            saving(Block::Invert, &[(0, 1.0)], 1),
            swirl,
            blend(4.0, 1.0, 0),
        ];
        close(&draw(&renderer, &scene, size, &back), &scene);
    }

    #[test]
    fn a_chain_ends_alike_however_its_last_step_ends() {
        let Some(renderer) = renderer() else { return };
        let size = (4u32, 1u32);
        let invert = step(Block::Invert, &[(0, 1.0)]);
        let inverted = draw(&renderer, &LEVELS, size, &[invert]);
        // A last step that keeps its picture, or draws nothing, is still
        // the chain's result.
        let keeping = saving(Block::Invert, &[(0, 1.0)], 1);
        close(&draw(&renderer, &LEVELS, size, &[keeping]), &inverted);
        let unlit = step(Block::Glow, &[(0, 0.0)]);
        close(&draw(&renderer, &LEVELS, size, &[invert, unlit]), &inverted);
        // Ending in light or in encoded values, from either.
        let turn = step(Block::Transform, &[]);
        close(&draw(&renderer, &LEVELS, size, &[invert, turn]), &inverted);
        close(&draw(&renderer, &LEVELS, size, &[turn, invert]), &inverted);
        close(&draw(&renderer, &LEVELS, size, &[turn]), &LEVELS);
    }

    #[test]
    fn a_change_of_space_drawn_in_a_step_matches_one_drawn_alone() {
        let Some(renderer) = renderer() else { return };
        let size = (16u32, 8u32);
        let scene: Vec<u8> = (0..size.0 * size.1)
            .flat_map(|index| {
                let (x, y) = (index % size.0, index / size.0);
                [(x * 16) as u8, (y * 32) as u8, 200, 255]
            })
            .collect();
        let soft = [(0, 0.2)];
        let grade = [(1, 1.3), (2, 0.8)];
        // A step that keeps its picture leaves the change to a pass of
        // its own; one that does not makes it in its last draw.
        for (first, then) in [
            ((Block::Blur, &soft[..]), (Block::Grade, &grade[..])),
            ((Block::Grade, &grade[..]), (Block::Blur, &soft[..])),
        ] {
            let folded = [step(first.0, first.1), step(then.0, then.1)];
            let apart = [saving(first.0, first.1, 1), step(then.0, then.1)];
            close(
                &draw(&renderer, &scene, size, &folded),
                &draw(&renderer, &scene, size, &apart),
            );
        }
    }

    #[test]
    fn a_recipe_screens_a_soft_copy_over_the_sharp_picture() {
        let Some(renderer) = renderer() else { return };
        let recipe = cutlass_effects::Recipe::read(
            br#"{"version":3,"id":"a","name":"A","passes":[
                {"block":"blur","params":{"radius":0.1},"save":"soft"},
                {"block":"blend","params":{"mode":4}},
                {"block":"blend","params":{"mode":1,"amount":0.5},"with":"soft"}]}"#,
        )
        .expect("a version 3 recipe");
        let steps = recipe.steps_at(Micros(0));
        let size = (16u32, 16u32);
        let got = draw(&renderer, &SPOT16, size, &steps);
        // The sharp picture is back, with soft light around the spot.
        let middle = ((8 * size.0 + 8) * 4) as usize;
        assert!(got[middle] >= 250, "{}", got[middle]);
        let beside = ((8 * size.0 + 12) * 4) as usize;
        assert!(got[beside] > 0 && got[beside] < got[middle]);
        assert_eq!(got[3], 255);
    }

    /// A white spot four pixels square in the middle of 16 by 16 black.
    const SPOT16: [u8; 1024] = {
        let mut bytes = [0u8; 1024];
        let mut index = 0;
        while index < 256 {
            let (x, y) = (index % 16, index / 16);
            let lit = x >= 6 && x < 10 && y >= 6 && y < 10;
            let v = if lit { 255 } else { 0 };
            bytes[index * 4] = v;
            bytes[index * 4 + 1] = v;
            bytes[index * 4 + 2] = v;
            bytes[index * 4 + 3] = 255;
            index += 1;
        }
        bytes
    };

    #[test]
    fn a_light_leak_only_brightens_and_edges_alone_leave_flat_colour_black() {
        let Some(renderer) = renderer() else { return };
        let size = (8u32, 8u32);
        let scene: Vec<u8> = (0..size.0 * size.1)
            .flat_map(|index| [(index * 4) as u8, 60, 200, 255])
            .collect();
        let lit = draw(
            &renderer,
            &scene,
            size,
            &[step(Block::LightLeak, &[(0, 1.0)])],
        );
        assert!(
            lit.iter()
                .zip(&scene)
                .all(|(after, before)| u16::from(*after) + 1 >= u16::from(*before))
        );
        assert!(lit.iter().zip(&scene).any(|(after, before)| after > before));
        let flat = solid(size, [40, 120, 200, 255]);
        close(
            &draw(&renderer, &flat, size, &[step(Block::Edges, &[(1, 1.0)])]),
            &solid(size, [0, 0, 0, 255]),
        );
    }

    #[test]
    fn a_gradient_map_colours_by_brightness() {
        let Some(renderer) = renderer() else { return };
        // Black to white is grey by brightness.
        let grey = draw(
            &renderer,
            &[255, 0, 0, 255],
            (1, 1),
            &[step(Block::GradientMap, &[(0, 1.0)])],
        );
        assert!(grey[0].abs_diff(grey[1]) <= 1 && grey[1].abs_diff(grey[2]) <= 1);
        // Heat runs from black to white.
        let ends = [0, 0, 0, 255, 255, 255, 255, 255];
        close(
            &draw(
                &renderer,
                &ends,
                (2, 1),
                &[step(Block::GradientMap, &[(0, 1.0), (1, 1.0)])],
            ),
            &ends,
        );
    }

    #[test]
    fn a_reveal_shows_only_what_it_has_reached_and_a_stretch_can_leave_black() {
        let Some(renderer) = renderer() else { return };
        let white = solid((8, 1), [255, 255, 255, 255]);
        let clear = solid((8, 1), [0; 4]);
        close(
            &draw(
                &renderer,
                &white,
                (8, 1),
                &[step(Block::Reveal, &[(0, 0.0)])],
            ),
            &clear,
        );
        let half = draw(
            &renderer,
            &white,
            (8, 1),
            &[step(Block::Reveal, &[(0, 0.5), (3, 0.0)])],
        );
        close(
            &half,
            &[solid((4, 1), [255; 4]), solid((4, 1), [0; 4])].concat(),
        );
        let narrow = draw(
            &renderer,
            &white,
            (8, 1),
            &[step(Block::Stretch, &[(0, 0.5), (2, 1.0)])],
        );
        close(
            &narrow,
            &[
                solid((2, 1), [0, 0, 0, 255]),
                solid((4, 1), [255; 4]),
                solid((2, 1), [0, 0, 0, 255]),
            ]
            .concat(),
        );
    }

    #[test]
    fn the_new_reveals_open_from_where_they_are_named() {
        let Some(renderer) = renderer() else { return };
        let size = (32u32, 32u32);
        let white = solid(size, [255, 255, 255, 255]);
        let lit = |picture: &[u8], x: u32, y: u32| picture[4 * (y * size.0 + x) as usize] > 128;
        let reveal = |kind: f32, progress: f32| {
            draw(
                &renderer,
                &white,
                size,
                &[step(
                    Block::Reveal,
                    &[(0, progress), (1, kind), (3, 0.0), (4, 4.0)],
                )],
            )
        };
        // Doors open from the middle line out.
        let doors = reveal(3.0, 0.4);
        assert!(lit(&doors, 16, 16) && !lit(&doors, 1, 16));
        // A clock hand sweeps from the top: a quarter shows the top right.
        let clock = reveal(4.0, 0.25);
        assert!(lit(&clock, 24, 8) && !lit(&clock, 8, 24) && !lit(&clock, 8, 8));
        // A diamond opens from the middle; its corners come last.
        let diamond = reveal(5.0, 0.5);
        assert!(lit(&diamond, 16, 16) && !lit(&diamond, 1, 1));
        // Half way, one colour of the checkerboard is in and the other not.
        let checker = reveal(6.0, 0.5);
        assert!(lit(&checker, 4, 4) && !lit(&checker, 12, 4));
        // Half way, a dissolve shows grains all over, about half of them.
        let grains = reveal(7.0, 0.5);
        let shown = (0..size.0 * size.1)
            .filter(|at| grains[4 * *at as usize] > 128)
            .count();
        assert!((300..=724).contains(&shown), "{shown}");
    }

    #[test]
    fn blocks_rays_and_focus_do_as_named() {
        let Some(renderer) = renderer() else { return };
        let size = (64u32, 32u32);
        // Red on the left, blue on the right.
        let halves: Vec<u8> = (0..size.0 * size.1)
            .flat_map(|at| {
                if at % size.0 < size.0 / 2 {
                    [255, 0, 0, 255]
                } else {
                    [0, 0, 255, 255]
                }
            })
            .collect();
        // Every block out of place moves some colour across the line, and
        // swapped ones bring in green.
        let broken = draw(
            &renderer,
            &halves,
            size,
            &[step(
                Block::Blocks,
                &[(0, 1.0), (1, 0.1), (2, 0.3), (4, 1.0)],
            )],
        );
        assert_ne!(broken, halves);
        assert!(broken.chunks(4).any(|pixel| pixel[1] > 200));
        // Rays only add light, and only from what is bright enough.
        let dark = solid(size, [40, 40, 40, 255]);
        let lit = draw(&renderer, &dark, size, &[step(Block::Rays, &[(0, 3.0)])]);
        close(&lit, &dark);
        // A bright middle streaks out over the dark around it.
        let middle: Vec<u8> = (0..size.0 * size.1)
            .flat_map(|at| {
                let (x, y) = (at % size.0, at / size.0);
                if (24..40).contains(&x) && (8..24).contains(&y) {
                    [255, 255, 255, 255]
                } else {
                    [40, 40, 40, 255]
                }
            })
            .collect();
        let shone = draw(
            &renderer,
            &middle,
            size,
            &[step(Block::Rays, &[(0, 2.0), (3, 0.8)])],
        );
        assert!(
            shone
                .iter()
                .zip(&middle)
                .all(|(after, before)| u16::from(*after) + 1 >= u16::from(*before))
        );
        let i = 4 * (16 * size.0 + 12) as usize;
        assert!(shone[i] > 56, "streaked: {}", shone[i]);
        // A tilt-shift keeps its band sharp and blurs the line elsewhere.
        let tilt = draw(
            &renderer,
            &halves,
            size,
            &[step(Block::Focus, &[(0, 0.1), (1, 0.0), (2, 0.2)])],
        );
        let at = |picture: &[u8], x: u32, y: u32| picture[4 * (y * size.0 + x) as usize];
        assert_eq!(at(&tilt, 30, 16), 255, "the band stays sharp");
        assert!(at(&tilt, 30, 1) < 250, "the top is blurred across the line");
        // A spin leaves the middle alone and smears the corners.
        let spun = draw(
            &renderer,
            &halves,
            size,
            &[step(
                Block::Focus,
                &[(0, 0.1), (1, 2.0), (2, 0.1), (4, 60.0)],
            )],
        );
        assert_ne!(spun, halves);
    }

    #[test]
    fn a_wide_focus_blur_fades_a_line_smoothly_instead_of_in_copies() {
        let Some(renderer) = renderer() else { return };
        let size = (160u32, 160u32);
        let line: Vec<u8> = (0..size.0 * size.1)
            .flat_map(|index| {
                let x = index % size.0;
                if (79..81).contains(&x) {
                    [255, 255, 255, 255]
                } else {
                    [0, 0, 0, 255]
                }
            })
            .collect();
        // A tilt-shift with no sharp band, 24 pixels wide each way: the
        // bottom row is blurred all the way.
        let blurred = draw(
            &renderer,
            &line,
            size,
            &[step(Block::Focus, &[(0, 0.15), (1, 0.0), (2, 0.0)])],
        );
        let row = size.1 - 4;
        let at = |x: u32| i32::from(blurred[4 * (row * size.0 + x) as usize]);
        // From the line outward it only grows darker, a pixel or two of
        // rounding aside, and the line's light reaches out its full width.
        for x in 81..110 {
            assert!(
                at(x + 1) <= at(x) + 2,
                "brighter again at {}: {} then {}",
                x + 1,
                at(x),
                at(x + 1)
            );
        }
        assert!(at(96) > 0, "the blur reaches 16 pixels out");
        assert!(at(110) < 8, "and fades out past its width");
        // Where the band's edge eases the blur in, every width it passes
        // through is as smooth: rows from the middle down blur from
        // nothing up to 32 pixels each way.
        let ramp = draw(
            &renderer,
            &line,
            size,
            &[step(Block::Focus, &[(0, 0.2), (1, 0.0), (2, 0.0)])],
        );
        for row in (82..size.1).step_by(2) {
            let at = |x: u32| i32::from(ramp[4 * (row * size.0 + x) as usize]);
            for x in 81..118 {
                assert!(
                    at(x + 1) <= at(x) + 2,
                    "row {row}: brighter again at {}: {} then {}",
                    x + 1,
                    at(x),
                    at(x + 1)
                );
            }
        }
    }

    #[test]
    fn a_spotlight_halftone_and_dust_mark_the_picture_as_named() {
        let Some(renderer) = renderer() else { return };
        let size = (16u32, 16u32);
        let white = solid(size, [255, 255, 255, 255]);
        let lit = draw(
            &renderer,
            &white,
            size,
            &[step(Block::Spotlight, &[(0, 1.0), (3, 0.1), (4, 0.05)])],
        );
        let middle = 4 * (8 * size.0 + 8) as usize;
        assert!(lit[middle] > 240, "the middle stays lit");
        assert!(lit[0] < 15, "the corner goes dark");
        // White prints no dots; black prints mostly ink.
        let printed = draw(
            &renderer,
            &white,
            size,
            &[step(Block::Halftone, &[(0, 0.25)])],
        );
        assert!(printed.chunks(4).all(|pixel| pixel[0] > 230));
        let dark = solid(size, [0, 0, 0, 255]);
        let inked = draw(
            &renderer,
            &dark,
            size,
            &[step(Block::Halftone, &[(0, 0.25)])],
        );
        let mean = inked
            .chunks(4)
            .map(|pixel| u32::from(pixel[0]))
            .sum::<u32>()
            / 256;
        assert!(mean < 128, "{mean}");
        let grey = solid(size, [128, 128, 128, 255]);
        let dusty = draw(
            &renderer,
            &grey,
            size,
            &[step(Block::Dust, &[(0, 1.0), (1, 1.0)])],
        );
        assert_ne!(dusty, grey);
    }

    #[test]
    fn prints_show_the_whole_picture_in_a_white_edged_print_over_a_pale_copy() {
        let Some(renderer) = renderer() else { return };
        let size = (64u32, 48u32);
        // Left half red, right half blue.
        let scene: Vec<u8> = (0..size.0 * size.1)
            .flat_map(|index| {
                if index % size.0 < size.0 / 2 {
                    [255, 0, 0, 255]
                } else {
                    [0, 0, 255, 255]
                }
            })
            .collect();
        // One flat print in the middle, half the frame's size.
        let one = draw(
            &renderer,
            &scene,
            size,
            &[step(
                Block::Prints,
                &[
                    (0, 1.0),
                    (1, 0.5),
                    (2, 0.0),
                    (4, 0.0),
                    (5, 0.06),
                    (6, 0.0),
                    (7, 0.5),
                ],
            )],
        );
        let at = |x: u32, y: u32| {
            let i = 4 * (y * size.0 + x) as usize;
            [one[i], one[i + 1], one[i + 2]]
        };
        // The print holds the whole picture, shrunk: red then blue.
        let red = at(24, 24);
        let blue = at(40, 24);
        assert!(red[0] > 200 && red[2] < 60, "{red:?}");
        assert!(blue[2] > 200 && blue[0] < 60, "{blue:?}");
        // Its white edge, just outside the picture.
        let edge = at(32, 10);
        assert!(edge.iter().all(|c| *c > 220), "{edge:?}");
        // Behind, the copy paled halfway to white.
        let corner = at(1, 1);
        assert!(corner[0] > 200 && corner[1] > 100, "{corner:?}");
        // Before its turn, a print is not there: only the pale copy.
        let early = draw(
            &renderer,
            &scene,
            size,
            &[step(
                Block::Prints,
                &[
                    (0, 1.0),
                    (1, 0.5),
                    (2, 0.0),
                    (4, 0.0),
                    (5, 0.06),
                    (6, 0.0),
                    (7, 0.5),
                    (8, 0.0),
                ],
            )],
        );
        let i = 4 * (24 * size.0 + 24) as usize;
        assert!(
            early[i + 1] > 100,
            "pale, not the print's red: {:?}",
            &early[i..i + 3]
        );
    }

    #[test]
    fn place_can_lay_the_picture_on_a_white_print_with_a_shadow_over_a_dim_copy() {
        let Some(renderer) = renderer() else { return };
        let size = (64u32, 48u32);
        // Left half red, right half blue.
        let scene: Vec<u8> = (0..size.0 * size.1)
            .flat_map(|index| {
                if index % size.0 < size.0 / 2 {
                    [255, 0, 0, 255]
                } else {
                    [0, 0, 255, 255]
                }
            })
            .collect();
        let pixel = |frame: &[u8], x: u32, y: u32| {
            let i = 4 * (y * size.0 + x) as usize;
            [frame[i], frame[i + 1], frame[i + 2], frame[i + 3]]
        };
        // Half size, an edge of 0.05 of 48 at half scale: 1.2 pixels; a
        // foot of 0.2: 4.8 more below.
        let print = |back: f32, shadow: f32| {
            draw(
                &renderer,
                &scene,
                size,
                &[step(
                    Block::Place,
                    &[
                        (0, 0.5),
                        (7, 0.05),
                        (8, 0.2),
                        (9, back),
                        (10, 0.5),
                        (11, shadow),
                    ],
                )],
            )
        };
        let plain = print(0.0, 0.0);
        // The picture, shrunk to the middle: red then blue.
        let red = pixel(&plain, 24, 24);
        let blue = pixel(&plain, 40, 24);
        assert!(red[0] > 200 && red[2] < 60, "{red:?}");
        assert!(blue[2] > 200 && blue[0] < 60, "{blue:?}");
        // White paper all round it, deeper below: the picture spans rows
        // 12 to 36, the paper on to row 41.
        for (x, y) in [(32, 11), (15, 24), (48, 24), (32, 38), (32, 40)] {
            let paper = pixel(&plain, x, y);
            assert!(paper.iter().all(|c| *c > 230), "({x}, {y}) {paper:?}");
        }
        // Past the paper, clear.
        assert_eq!(pixel(&plain, 32, 44), [0; 4]);
        assert_eq!(pixel(&plain, 2, 2), [0; 4]);
        // A shadow falls below and to the right of the print, not above.
        let shaded = print(0.0, 0.1);
        let below = pixel(&shaded, 50, 43);
        assert!(below[3] > 20 && below[0] < 5, "{below:?}");
        assert!(pixel(&shaded, 10, 3)[3] < below[3]);
        // `back` fills the rest with the picture, soft and dimmed by half.
        let backed = print(0.02, 0.0);
        let corner = pixel(&backed, 1, 24);
        assert_eq!(corner[3], 255, "{corner:?}");
        assert!(
            (100..160).contains(&corner[0]) && corner[2] < 30,
            "{corner:?}"
        );
        let far = pixel(&backed, 62, 24);
        assert!((100..160).contains(&far[2]) && far[0] < 30, "{far:?}");
        // The print over it is unchanged.
        assert_eq!(pixel(&backed, 24, 24), pixel(&plain, 24, 24));
    }

    #[test]
    fn every_bundled_recipe_runs_and_moves_the_picture() {
        let Some(renderer) = renderer() else { return };
        // Large enough that a gentle blur or a fine halftone still reaches
        // a whole pixel.
        let (width, height) = (160u32, 120u32);
        let scene: Vec<u8> = (0..width * height)
            .flat_map(|index| {
                let (x, y) = (index % width, index / width);
                [
                    (x * 255 / width) as u8,
                    (y * 255 / height) as u8,
                    ((x + y) * 255 / (width + height)) as u8,
                    255,
                ]
            })
            .collect();
        for recipe in bundled() {
            let mut changed = false;
            for tenth in 0..20 {
                let steps = recipe.steps_at(Micros(tenth * 100_000));
                let got = draw(&renderer, &scene, (width, height), &steps);
                assert_eq!(got.len(), scene.len(), "{}", recipe.id);
                changed |= got != scene;
            }
            // With no subject, a body effect leaves the picture as it is.
            if recipe.reads_subject() {
                assert!(!changed, "{} changed a picture with no subject", recipe.id);
            } else {
                assert!(changed, "{} never changed the picture", recipe.id);
            }
        }
    }
}
