//! Blocks that draw: light, weather, film dirt and paper made from
//! arithmetic on a pixel's place, a time and a seed, with no picture
//! file behind them.
//!
//! Each reads the picture so far and lays what it draws over it: light
//! is screened on, so black changes nothing; dirt and paper are
//! multiplied on, so white changes nothing; grain is overlaid, so mid
//! grey changes nothing. Places and sizes are in shorter sides of the
//! frame, so a block looks the same on a wide frame, a tall one and a
//! square one, and the same at any size in pixels.
//!
//! Nothing here keeps anything between frames. A speck's place comes from
//! the time and the seed, so any frame can be drawn alone and the same
//! draft and time always give the same picture.

/// Random numbers and cloud patterns, shared by the effect shader and the
/// cross shader. Floats in, floats out: the same point always gives the
/// same number.
pub(crate) const NOISE: &str = include_str!("../shaders/effects/noise.wgsl");

/// Mattes that grow with a `progress` of 0 to 1: 0 where nothing has been
/// reached yet, 1 where it has. A transition swaps its two pictures by
/// one, and the reveal block shows its picture through one. They need
/// [`NOISE`] and nothing else, so each shader passes in the frame's shape.
pub(crate) const MATTES: &str = include_str!("../shaders/effects/mattes.wgsl");

/// The drawn kernels, one file each under `shaders/effects/drawn/`. They
/// read `fx`, `fetch`, `straight` and `premultiplied` from the effect
/// shader, and [`NOISE`].
pub(crate) const DRAWN: &str = concat!(
    "\n",
    include_str!("../shaders/effects/drawn/common.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/lighting/leak.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/lighting/burn.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/lighting/film_end.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/lighting/bokeh.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/lighting/flare.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/particles/specks.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/particles/motes.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/particles/embers.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/particles/snow.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/particles/rain.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/particles/sparks.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/particles/emitter.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/air/fog.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/air/smoke.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/film/grain.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/film/damage.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/film/grime.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/film/flicker.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/film/film_gate.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/tape/tape.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/tape/band_tear.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/tape/streak_tear.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/tape/scan_out.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/paper/paper.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/paper/crumple.wgsl"),
    "\n",
    include_str!("../shaders/effects/drawn/paper/burn_away.wgsl"),
);
