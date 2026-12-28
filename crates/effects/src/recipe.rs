//! Effect recipes: an effect as data, built from blocks the app ships.
//!
//! A recipe is JSON. It names up to [`MAX_PASSES`] passes; each pass is one
//! [`Block`] and values for that block's parameters. A value is a number or
//! a curve over the effect's own time: keyframes, a wave, a held random
//! step, or a clock that counts the seconds. The GPU runs the blocks; a recipe never carries shader code, so a
//! recipe from anywhere can only ask for what the blocks already do.
//!
//! A pass may keep its result under a name (`"save"`), and a [`Block::Blend`]
//! pass lays a kept picture back over the picture so far (`"with"`). The
//! picture as it entered the effect is always kept as [`ORIGINAL`]. Names
//! are checked when the recipe is read: one read before it is saved, or
//! more than [`MAX_SAVED`] of them, is refused.
//!
//! Every value a curve can reach is checked against the parameter's range
//! when the recipe is read, so [`Recipe::steps_at`] has nothing to refuse.
//! Positions and sizes are fractions of the frame, so an effect looks the
//! same on a phone preview and in a 4K export.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::OnceLock;

use cutlass_model::Micros;
use serde::{Deserialize, Serialize};

/// The recipe format this app reads. A recipe with a higher version needs
/// blocks or fields this app does not have. Version 2 added eased keys,
/// version 3 kept pictures and [`Block::Blend`], version 4 the clock curve,
/// version 5 the noise blocks ([`Block::Fractal`] and those that read a
/// map), version 6 the blocks that lay copies ([`Block::Pattern`] and
/// [`Block::Emitter`]) and colour controls, version 7 switches, controls
/// that play a recipe backwards, colours that set separate channels, and
/// the blocks from [`Block::SpectralZoom`] on.
pub const RECIPE_VERSION: u32 = 7;
/// The first version whose keys may name an [`Ease`].
pub const EASE_VERSION: u32 = 2;
/// The first version whose passes may save and blend pictures.
pub const PICTURE_VERSION: u32 = 3;
/// The first version whose values may be a clock.
pub const CLOCK_VERSION: u32 = 4;
/// The first version whose passes may run the noise blocks.
pub const NOISE_VERSION: u32 = 5;
/// The first version whose passes may run the blocks that lay copies,
/// and whose controls may be colours.
pub const COPIES_VERSION: u32 = 6;
/// The first version whose controls may be switches or play the recipe
/// backwards, whose colour controls may set `red`, `green` and `blue`
/// apart, and that has the parameters [`param_since`] names.
pub const SWITCH_VERSION: u32 = 7;
/// The first version whose passes may run the blocks from
/// [`Block::SpectralZoom`] on.
pub const LOOKS_VERSION: u32 = 7;
/// The most names one list of passes may save pictures under.
pub const MAX_SAVED: usize = 3;
/// The picture as it entered the effect, which a blend may always read.
pub const ORIGINAL: &str = "original";
/// The map the effect before this one on the same clip left
/// ([`Recipe::leaves`]). A pass that reads it where none was left reads as
/// if it named none: a blend the picture as it entered the effect, a
/// displace its own noise, a dissolve nothing.
pub const LEFT: &str = "left";
/// The most passes one recipe may run.
pub const MAX_PASSES: usize = 8;
/// The most keyframes one curve may hold.
pub const MAX_KEYS: usize = 64;
/// The largest recipe file read.
pub const MAX_RECIPE_BYTES: usize = 64 * 1024;
/// The most values one block takes.
pub const MAX_VALUES: usize = 20;
/// The fastest a held random value may change, in steps per second.
pub const MAX_JITTER_RATE: f32 = 120.0;
/// The effect id a recipe is stored under on a draft's effect material.
pub const RECIPE_PREFIX: &str = "recipe/";
/// The most controls one recipe may show.
pub const MAX_CONTROLS: usize = 16;

/// One building block the GPU runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Block {
    /// Scale, move and turn the frame about its centre.
    Transform,
    /// Pull red one way and blue the other.
    RgbSplit,
    /// Shift horizontal bands sideways by a random amount each.
    Slices,
    /// A box blur, as wide as a fraction of the shorter side.
    Blur,
    /// Brightness, contrast and saturation.
    Grade,
    /// Mix toward a solid colour.
    Flash,
    /// Darken toward the corners.
    Vignette,
    /// Add grain.
    Noise,
    /// Darken every other line.
    Scanlines,
    /// Reflect one half onto the other.
    Mirror,
    /// Square blocks of one colour.
    Pixelate,
    /// Turn the colours inside out.
    Invert,
    /// Smear toward a point, as if zooming during the exposure.
    ZoomBlur,
    /// Smear along one direction, as if the camera moved.
    MotionBlur,
    /// Twist the picture around a point, most at the middle.
    Swirl,
    /// Waves running across, down or out from the middle.
    Ripple,
    /// Swell the picture out from a point, or pinch it in.
    Bulge,
    /// Let the bright parts bleed light around them.
    Glow,
    /// A soft patch of coloured light laid over the picture.
    LightLeak,
    /// Turn every colour around the colour wheel.
    Hue,
    /// Repeat the whole picture in a grid.
    Tile,
    /// Fewer shades of each colour, in flat bands.
    Posterize,
    /// Draw the outlines: darken them, or show them alone.
    Edges,
    /// Colour each pixel by its brightness from a palette: two colours of
    /// its own, heat, or a rainbow.
    GradientMap,
    /// Repeat the picture in a grid, each copy cropped to fill its cell.
    Grid,
    /// Darken all but a soft circle of light.
    Spotlight,
    /// Show the picture only on one side of a moving edge: a wipe, an iris
    /// or blinds. The rest is clear.
    Reveal,
    /// Scale across and down apart, optionally black past the picture.
    Stretch,
    /// Specks of dust and scratches, as on old film.
    Dust,
    /// Repeat one wedge around a point, as a kaleidoscope does.
    Kaleido,
    /// Pull red out and blue in from a point, as a cheap lens does.
    Fringe,
    /// Print the picture as dots, big where it is dark.
    Halftone,
    /// Lay the picture out as a stack of tilted photo prints with white
    /// borders and soft shadows, over a soft, pale copy of itself.
    Prints,
    /// Knock random blocks of the frame out of place, some with their
    /// colours swapped, as a broken video stream does.
    Blocks,
    /// Streaks of light from the bright parts out from a point.
    Rays,
    /// Blur by place: all but a sharp band, all but a sharp middle, or
    /// spun around the middle.
    Focus,
    /// Scale, move, stretch, turn and fade the picture as a card: clear
    /// where it no longer reaches, so what is behind it shows. A
    /// transition slides or flips one picture off the other with it. The
    /// card can be a white-edged photo print with a shadow, over a soft,
    /// dim copy of the picture.
    Place,
    /// Lay a kept picture over the picture so far: added, screened,
    /// multiplied, the lighter of the two, or mixed in.
    Blend,
    /// Light spilling in from one edge of the frame, drifting and breathing:
    /// deep red where it is faint, through orange and yellow to white where
    /// it is strong, with a second, pinker light beside it.
    Leak,
    /// A film burn: a ragged wall of light crosses the frame, the whole
    /// picture goes white in the middle, then the light leaves by the far
    /// side, flickering and slipping from frame to frame.
    Burn,
    /// The soft discs far lights turn into when they are out of focus:
    /// three depths of them, drifting and breathing.
    Bokeh,
    /// A lens flare: a bright light with its glow, a long streak, rays, a
    /// faint ring, and coloured ghosts on the line from the light through
    /// the middle of the frame.
    Flare,
    /// Dust in the air: slow motes drifting at four depths, the near ones
    /// big and out of focus, optionally lit only inside a slanting shaft of
    /// light.
    Motes,
    /// Glowing bits rising from below, swaying and flickering in hot air,
    /// thicker near the bottom of the frame.
    Embers,
    /// Snow falling at four depths, swaying as it falls, the near flakes big
    /// and soft.
    Snow,
    /// Rain: thin slanting streaks at three depths, the near ones longer,
    /// faster and fainter.
    Rain,
    /// A burst of sparks thrown from one point: each a short streak that
    /// flies out, is pulled down, cools from white to red and dies.
    Sparks,
    /// Slow banks of mist that drift with the wind and fold into each
    /// other, everywhere or lying along the bottom of the frame.
    Fog,
    /// A plume of smoke rising from one point, swaying, curling and
    /// thinning out as it climbs.
    Smoke,
    /// Film grain: specks of two sizes, new on every frame, that lift and
    /// lower the picture and fade out by themselves in pure black and white.
    FilmGrain,
    /// The bright dirt on an old print: dust and lint, curled hairs, short
    /// nicks, and long scratches running down the reel. A mark is on one
    /// frame and gone on the next; only the long scratches stay a while.
    FilmDamage,
    /// The dark dirt on an old print: water stains with a darker rim and
    /// grime along the frame's edges, which stay put, and dark dust and the
    /// odd big blotch, which come and go.
    Grime,
    /// Projector flicker: the picture dips a little on some frames, with a
    /// soft band of shade rolling up it. It only ever darkens.
    Flicker,
    /// The faults of an old video tape: lines that jitter sideways, a band
    /// that rolls up the frame tearing and snowing as it goes, a torn strip
    /// along the bottom where the heads switch, scan lines and dropouts.
    Tape,
    /// A burst of digital tearing: the frame is cut into bands that jump
    /// every couple of frames, a few of them shoved sideways, with the
    /// colours pulled apart. It swells and dies as `progress` goes 0 to 1.
    BandTear,
    /// The picture printed on a sheet of paper: fine tooth, long fibres,
    /// small dark specks, soft clouds and fold lines. It does not move.
    Paper,
    /// Paper that was crumpled into a ball and flattened out again: flat
    /// facets that each catch the light differently, with sharp creases
    /// between them.
    Crumple,
    /// The picture burnt away: fire spreads out from a point with a ragged
    /// front and holes opening ahead of it. The picture chars brown then
    /// black, a glowing rim eats it, and what is burnt is gone.
    BurnAway,
    /// A line of light around the subject (the person or thing a bound
    /// clip's matte keeps), with a soft glow off it. It can pulse and
    /// crackle like electricity. Without a subject it draws nothing.
    SubjectOutline,
    /// A wide soft light behind the subject, breathing in and out, in one
    /// colour or the rainbow round it.
    SubjectAura,
    /// Flames licking up off the subject's top edges.
    SubjectFlames,
    /// Sparks thrown off the subject's edge, rising and fading.
    SubjectSparks,
    /// Two coloured copies of the subject's shape behind it, swaying
    /// apart and back.
    SubjectEcho,
    /// Fractal noise: soft clouds, turbulent creases, thin ridges or clouds
    /// pushed through themselves, drawn from arithmetic alone and laid
    /// on the picture, or used as its alpha.
    Fractal,
    /// Move each pixel by a map: the block's own fractal noise, which
    /// gives turbulent displacement and heat haze, or a picture kept
    /// earlier (`with`), whose red and green push across and down, or
    /// whose brightness pushes one way.
    Displace,
    /// The picture eaten away along a noise front as `progress` goes 0 to
    /// 1, with a glowing rim on the front, showing a kept picture behind
    /// it (`with`) or nothing.
    Dissolve,
    /// The picture wrapped round a point, its bottom edge in the middle,
    /// as a tunnel or a little planet; or a round picture unrolled flat.
    Polar,
    /// The picture slid across and down, what leaves one side coming back
    /// on the other.
    Offset,
    /// One square of the picture repeated over the whole frame in a grid,
    /// each copy optionally turned a random quarter: a pattern or a
    /// Truchet tiling from one tile.
    Pattern,
    /// Particles thrown from one point, in a steady stream or in bursts:
    /// dots, streaks, tumbling confetti or copies of the picture round the
    /// point, each with its own random direction, speed and life, pulled
    /// by gravity and slowed by the air, changing size and colour as it
    /// ages. The same seed and time always draw the same particles.
    Emitter,
    /// A zoom blur whose light spreads into rainbow bands along the way,
    /// the bright parts reaching furthest.
    SpectralZoom,
    /// Pale or blurred panes that flick on over the picture, each with a
    /// thin shadow right and below that stays a while after it.
    LightPanels,
    /// Strips of the picture that blur and brighten one after another as
    /// `progress` goes 0 to 1.
    StripFocus,
    /// An old screen switched off as `progress` goes 0 to 1: jumping scan
    /// lines, the picture bending and going dark, and a ring of light that
    /// closes to nothing.
    ScanOut,
    /// The picture switched on cell by cell, in black and white at first,
    /// then all in colour. What is not on yet is clear.
    Quarters,
    /// A tear: the picture smears sideways, turns white, then breaks into
    /// black and white streaks as `progress` goes 0 to 1.
    StreakTear,
    /// The end of a film roll washing over the picture as `progress` goes
    /// 0 to 1: uneven upright bands of red, orange, yellow and white.
    FilmEnd,
    /// The picture again inside itself, each copy smaller than the last
    /// and all of them growing, until the first has become the whole
    /// frame and it starts over without a seam.
    EchoFrames,
    /// A clear band of the picture between two slanting lines; outside it
    /// the picture is coloured dots of light on black, its colours pulled
    /// a little apart.
    SlantSplit,
    /// The picture gone in threads: a ragged front crosses it, the bright
    /// parts holding on longest, and behind the front only fine glowing
    /// threads in the picture's own colours are left, drifting apart until
    /// they go out too.
    Filament,
    /// Thin strands of light curling up off the subject, each a closed
    /// line round its softened edge that rising noise bends.
    SubjectWaves,
    /// A light that runs round the subject's edge with a fading tail
    /// behind it, round and round or a number of laps.
    SubjectTrace,
    /// The subject carried off as dust: a ragged front crosses it, and what
    /// it passes blows away in grains and fine threads until none is left.
    SubjectDust,
    /// The picture in a rough black film gate that opens, a sprocket
    /// hole's outline and light leaking in at its side, and burnt patches
    /// that jump to a new place a dozen times a second.
    FilmGate,
}

/// One parameter of a block: its name, its value when a recipe leaves it
/// out, and the range a value must stay in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Param {
    pub name: &'static str,
    pub default: f32,
    pub min: f32,
    pub max: f32,
}

const fn param(name: &'static str, default: f32, min: f32, max: f32) -> Param {
    Param {
        name,
        default,
        min,
        max,
    }
}

const TRANSFORM: &[Param] = &[
    param("scale", 1.0, 0.1, 4.0),
    param("x", 0.0, -1.0, 1.0),
    param("y", 0.0, -1.0, 1.0),
    param("rotate", 0.0, -180.0, 180.0),
];
const RGB_SPLIT: &[Param] = &[param("x", 0.0, -0.2, 0.2), param("y", 0.0, -0.2, 0.2)];
const SLICES: &[Param] = &[
    param("count", 8.0, 1.0, 64.0),
    param("amount", 0.0, 0.0, 0.5),
    param("seed", 0.0, 0.0, 1000.0),
];
const BLUR: &[Param] = &[param("radius", 0.0, 0.0, 0.1)];
const GRADE: &[Param] = &[
    param("brightness", 0.0, -1.0, 1.0),
    param("contrast", 1.0, 0.0, 3.0),
    param("saturation", 1.0, 0.0, 3.0),
];
/// `cover` 1 mixes see-through parts toward the colour too, so a flash
/// over an empty canvas still shows; 0 colours only what is drawn and
/// keeps its alpha, as an effect bound to one clip does.
const FLASH: &[Param] = &[
    param("amount", 0.0, 0.0, 1.0),
    param("red", 1.0, 0.0, 1.0),
    param("green", 1.0, 0.0, 1.0),
    param("blue", 1.0, 0.0, 1.0),
    param("cover", 1.0, 0.0, 1.0),
];
/// `round` 0 darkens in the frame's own shape, 1 in a true circle.
const VIGNETTE: &[Param] = &[
    param("amount", 0.0, 0.0, 1.0),
    param("size", 0.6, 0.0, 1.5),
    param("round", 0.0, 0.0, 1.0),
];
const NOISE: &[Param] = &[
    param("amount", 0.0, 0.0, 1.0),
    param("seed", 0.0, 0.0, 1000.0),
];
const SCANLINES: &[Param] = &[
    param("amount", 0.0, 0.0, 1.0),
    param("count", 120.0, 2.0, 1000.0),
];
/// Side 0 keeps the left half, 1 the right, 2 the top, 3 the bottom.
const MIRROR: &[Param] = &[param("side", 0.0, 0.0, 3.0)];
const PIXELATE: &[Param] = &[param("size", 0.0, 0.0, 0.25)];
const INVERT: &[Param] = &[param("amount", 1.0, 0.0, 1.0)];
/// `amount` is how far toward the point a pixel is smeared; `x` and `y`
/// move the point from the middle. `clear` keeps a circle round the point
/// sharp: its radius in shorter sides, the smear full at four times that.
/// `fringe` pulls red and blue apart along the smear.
const ZOOM_BLUR: &[Param] = &[
    param("amount", 0.0, 0.0, 0.5),
    param("x", 0.0, -0.5, 0.5),
    param("y", 0.0, -0.5, 0.5),
    param("clear", 0.0, 0.0, 0.5),
    param("fringe", 0.0, 0.0, 0.1),
];
/// `length` is a fraction of the shorter side; `angle` 0 is across.
const MOTION_BLUR: &[Param] = &[
    param("length", 0.0, 0.0, 0.2),
    param("angle", 0.0, -180.0, 180.0),
];
/// `radius` is a fraction of the shorter side.
const SWIRL: &[Param] = &[
    param("angle", 0.0, -720.0, 720.0),
    param("radius", 0.5, 0.0, 1.5),
    param("x", 0.0, -0.5, 0.5),
    param("y", 0.0, -0.5, 0.5),
];
/// `amount` and `length` are fractions of the shorter side. A `phase`
/// going 0 to 1 moves the waves on by one wave. `kind` 0 shifts sideways
/// in bands down the frame, 1 shifts up and down in bands across it, 2
/// runs rings out from the middle.
const RIPPLE: &[Param] = &[
    param("amount", 0.0, 0.0, 0.1),
    param("length", 0.1, 0.01, 1.0),
    param("phase", 0.0, -100.0, 100.0),
    param("kind", 0.0, 0.0, 2.0),
];
/// A positive `amount` swells, a negative one pinches; `radius` is a
/// fraction of the shorter side.
const BULGE: &[Param] = &[
    param("amount", 0.0, -1.0, 0.9),
    param("radius", 0.5, 0.01, 1.5),
    param("x", 0.0, -0.5, 0.5),
    param("y", 0.0, -0.5, 0.5),
];
/// Light above `threshold`, a level of the picture as it is shown, spreads
/// as far as `radius`, a fraction of the shorter side. `knee` softens the
/// threshold, from a hard edge at 0 to a ramp as wide as the threshold at
/// 1; `red`, `green` and `blue` tint the light that spreads.
const GLOW: &[Param] = &[
    param("amount", 0.0, 0.0, 3.0),
    param("radius", 0.03, 0.0, 0.2),
    param("threshold", 0.6, 0.0, 1.0),
    param("knee", 0.5, 0.0, 1.0),
    param("red", 1.0, 0.0, 1.0),
    param("green", 1.0, 0.0, 1.0),
    param("blue", 1.0, 0.0, 1.0),
];
/// `x` and `y` place the light from the middle, in frames; `size` is a
/// fraction of the shorter side. `spare` holds the light back where the
/// picture is bright already.
const LIGHT_LEAK: &[Param] = &[
    param("amount", 0.0, 0.0, 1.0),
    param("x", 0.0, -1.5, 1.5),
    param("y", 0.0, -1.5, 1.5),
    param("size", 0.5, 0.01, 3.0),
    param("red", 1.0, 0.0, 1.0),
    param("green", 0.5, 0.0, 1.0),
    param("blue", 0.2, 0.0, 1.0),
    param("spare", 0.0, 0.0, 1.0),
];
const HUE: &[Param] = &[param("degrees", 0.0, -180.0, 180.0)];
/// Whole copies across and down.
const TILE: &[Param] = &[param("x", 1.0, 1.0, 8.0), param("y", 1.0, 1.0, 8.0)];
const POSTERIZE: &[Param] = &[param("levels", 256.0, 2.0, 256.0)];
/// `amount` darkens the outlines over the picture; `only` fades the
/// picture away to leave light outlines on black.
const EDGES: &[Param] = &[param("amount", 0.0, 0.0, 1.0), param("only", 0.0, 0.0, 1.0)];
/// `palette` 0 runs from the low colour to the high one, 1 is heat from
/// black through blue, magenta and orange to white, 2 is a rainbow.
const GRADIENT_MAP: &[Param] = &[
    param("amount", 0.0, 0.0, 1.0),
    param("palette", 0.0, 0.0, 2.0),
    param("low_red", 0.0, 0.0, 1.0),
    param("low_green", 0.0, 0.0, 1.0),
    param("low_blue", 0.0, 0.0, 1.0),
    param("high_red", 1.0, 0.0, 1.0),
    param("high_green", 1.0, 0.0, 1.0),
    param("high_blue", 1.0, 0.0, 1.0),
];
/// Whole cells across and down; `zoom` above 1 crops each copy closer.
const GRID: &[Param] = &[
    param("x", 1.0, 1.0, 8.0),
    param("y", 1.0, 1.0, 8.0),
    param("zoom", 1.0, 1.0, 4.0),
];
/// `x` and `y` move the light from the middle, in frames; `size` and
/// `soft` are fractions of the shorter side.
const SPOTLIGHT: &[Param] = &[
    param("amount", 0.0, 0.0, 1.0),
    param("x", 0.0, -1.0, 1.0),
    param("y", 0.0, -1.0, 1.0),
    param("size", 0.3, 0.0, 2.0),
    param("soft", 0.15, 0.0, 1.0),
];
/// `progress` 0 shows nothing and 1 all of it. `kind` 0 wipes from one
/// side, 1 opens a circle from the middle, 2 opens `count` blinds, 3 opens
/// two doors from the middle line, 4 sweeps round like a clock hand from
/// `angle`, 5 opens a diamond, 6 fills a checkerboard of `count` squares
/// across, one colour then the other, and 7 dissolves in fine grains.
/// `angle` 0 runs left to right; `soft` is the edge, as a fraction of the
/// run.
///
/// Three kinds are drawn: 8 is an ink blot that splashes in the middle and
/// creeps out, 9 is `count` brush strokes tilted by `angle`, and 10 is a
/// paper tear travelling along `angle`. `seed` picks the shape and `rough`
/// is how far its edge wanders, or how dry the brush is.
/// The kind of [`Block::Reveal`] that shows the picture grain by grain,
/// each three pixels of the picture wide.
const REVEAL_GRAINS: u32 = 7;

const REVEAL: &[Param] = &[
    param("progress", 1.0, 0.0, 1.0),
    param("kind", 0.0, 0.0, 10.0),
    param("angle", 0.0, -180.0, 180.0),
    param("soft", 0.02, 0.0, 0.5),
    param("count", 8.0, 1.0, 64.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("rough", 1.0, 0.0, 3.0),
];
/// `black` 1 leaves black where the shrunk picture no longer reaches;
/// 0 reflects it, as the other moving blocks do.
const STRETCH: &[Param] = &[
    param("x", 1.0, 0.0, 4.0),
    param("y", 1.0, 0.0, 4.0),
    param("black", 0.0, 0.0, 1.0),
];
/// `amount` is how much of the frame is specked, `scratches` how likely
/// each of three scratches is, `size` a speck's room as a fraction of the
/// shorter side.
const DUST: &[Param] = &[
    param("amount", 0.0, 0.0, 1.0),
    param("scratches", 0.0, 0.0, 1.0),
    param("seed", 0.0, 0.0, 1000.0),
    param("size", 0.03, 0.005, 0.2),
];
/// `segments` below 2 leaves the picture as it is.
const KALEIDO: &[Param] = &[
    param("segments", 1.0, 1.0, 32.0),
    param("angle", 0.0, -360.0, 360.0),
    param("x", 0.0, -0.5, 0.5),
    param("y", 0.0, -0.5, 0.5),
];
const FRINGE: &[Param] = &[
    param("amount", 0.0, 0.0, 0.2),
    param("x", 0.0, -0.5, 0.5),
    param("y", 0.0, -0.5, 0.5),
];
/// `size` is a dot's cell, as a fraction of the shorter side; `color` 0
/// prints black dots and 1 dots of the picture's own colour, on white.
/// `count` prints from 0 (none) to 4, the back one the largest. `scale`
/// is the back print's size against the frame, `spread` how far the prints
/// sit from the middle, `turn` turns the whole stack and `tilt` turns each
/// print its own way, in degrees. `border`, the white edge, and `blur`, the
/// copy behind, are fractions of the shorter side; `wash` pales that copy.
/// `arrive` is the clock the prints fly in by, the back one first: each
/// takes one unit to land and the next sets off 0.6 after it, so a print
/// is still settling when the next comes. At 8 every print has landed.
const PRINTS: &[Param] = &[
    param("count", 0.0, 0.0, 4.0),
    param("scale", 0.7, 0.1, 1.5),
    param("spread", 0.5, 0.0, 1.0),
    param("turn", 0.0, -180.0, 180.0),
    param("tilt", 8.0, 0.0, 45.0),
    param("border", 0.025, 0.0, 0.1),
    param("blur", 0.03, 0.0, 0.1),
    param("wash", 0.5, 0.0, 1.0),
    param("arrive", 8.0, 0.0, 8.0),
];
/// `amount` is the share of blocks knocked out, `size` a block's height as
/// a fraction of the shorter side (blocks are wider than tall), `shift`
/// how far one moves, in frames, and `color` the share of those whose
/// colours swap.
const BLOCKS: &[Param] = &[
    param("amount", 0.0, 0.0, 1.0),
    param("size", 0.06, 0.01, 0.5),
    param("shift", 0.05, 0.0, 0.3),
    param("seed", 0.0, 0.0, 1000.0),
    param("color", 0.3, 0.0, 1.0),
];
/// `x` and `y` move the point from the middle, in frames; `length` is how
/// far toward it a streak reaches, `threshold` the brightness that shines.
const RAYS: &[Param] = &[
    param("amount", 0.0, 0.0, 3.0),
    param("x", 0.0, -1.0, 1.0),
    param("y", 0.0, -1.0, 1.0),
    param("length", 0.4, 0.0, 1.0),
    param("threshold", 0.6, 0.0, 1.0),
];
/// `amount` is the blur at its widest, a fraction of the shorter side.
/// `kind` 0 keeps a band across sharp, as a tilt-shift lens does, 1 keeps
/// the middle sharp, 2 spins the picture around the middle by up to
/// `angle` degrees. `size` is the sharp part, `y` moves the band.
const FOCUS: &[Param] = &[
    param("amount", 0.0, 0.0, 0.1),
    param("kind", 0.0, 0.0, 2.0),
    param("size", 0.3, 0.0, 1.0),
    param("y", 0.0, -0.5, 0.5),
    param("angle", 10.0, 0.0, 90.0),
];
/// `x` and `y` move the picture right and down, in frames; `stretch_x`
/// and `stretch_y` scale it across and down on top of `scale`.
///
/// `border` puts the picture on a white photo print, its edge that wide,
/// and `foot` makes the print's bottom edge that much deeper; both are
/// fractions of the shorter side and shrink with `scale`. `shadow` is how
/// soft the print's shadow is, none at 0. `back` fills the rest of the
/// frame with a copy of the picture blurred that far, as a fraction of the
/// shorter side, and darkened by `dim`; at 0 the rest is clear. `torn`
/// tears the print's edge instead of cutting it, wandering that far, and
/// `seed` picks the tear.
const PLACE: &[Param] = &[
    param("scale", 1.0, 0.0, 4.0),
    param("x", 0.0, -2.0, 2.0),
    param("y", 0.0, -2.0, 2.0),
    param("rotate", 0.0, -360.0, 360.0),
    param("stretch_x", 1.0, 0.0, 4.0),
    param("stretch_y", 1.0, 0.0, 4.0),
    param("opacity", 1.0, 0.0, 1.0),
    param("border", 0.0, 0.0, 0.2),
    param("foot", 0.0, 0.0, 0.3),
    param("back", 0.0, 0.0, 0.1),
    param("dim", 0.0, 0.0, 1.0),
    param("shadow", 0.0, 0.0, 0.1),
    param("torn", 0.0, 0.0, 2.0),
    param("seed", 1.0, 0.0, 1000.0),
];
/// `angle` is the slant of the rows of dots, in degrees. `contrast` and
/// `lift` change the picture before it is printed, `lift` making the whole
/// print lighter. `rough` inks the dots unevenly, so they are not perfect
/// circles.
const HALFTONE: &[Param] = &[
    param("size", 0.0, 0.0, 0.1),
    param("amount", 1.0, 0.0, 1.0),
    param("color", 0.0, 0.0, 1.0),
    param("angle", 45.0, 0.0, 90.0),
    param("contrast", 1.0, 0.0, 3.0),
    param("lift", 0.0, -0.5, 0.5),
    param("rough", 0.0, 0.0, 2.0),
];
/// `mode` 0 adds the kept picture's light, 1 screens it, 2 multiplies by
/// it, 3 keeps the lighter of the two and 4 mixes toward it. 5 and 6 read
/// the subject of the clip the effect is bound to: 5 mixes toward the kept
/// picture only where the subject is, 6 only where it is not. `amount` 0
/// leaves the picture so far and 1 is the mode's whole result.
const BLEND: &[Param] = &[param("mode", 0.0, 0.0, 6.0), param("amount", 1.0, 0.0, 1.0)];

/// The highest [`Block::Blend`] mode that reads no subject.
pub const BLEND_PLAIN_MODES: f32 = 4.0;

/// `time` moves the light; `side` is the edge it comes from, in turns (0
/// right, 0.25 bottom, 0.5 left, 0.75 top), or under 0 to let the seed
/// pick. `second` is how much of the second light shows, in its own
/// colour (`red2`, `green2`, `blue2`). `spare` holds the light back where
/// the picture is bright already.
const LEAK: &[Param] = &[
    param("amount", 0.0, 0.0, 2.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("side", -1.0, -1.0, 1.0),
    param("second", 0.6, 0.0, 1.0),
    param("red", 1.0, 0.0, 1.0),
    param("green", 0.4, 0.0, 1.0),
    param("blue", 0.11, 0.0, 1.0),
    param("red2", 1.0, 0.0, 1.0),
    param("green2", 0.16, 0.0, 1.0),
    param("blue2", 0.42, 0.0, 1.0),
    param("spare", 0.0, 0.0, 1.0),
];

/// `progress` 0 to 1 carries the light across: white at 0.5, gone at
/// both ends. `side` is as for the leak. `rough` is how ragged the wall
/// is, `flicker` how much it jumps from frame to frame.
const BURN: &[Param] = &[
    param("amount", 0.0, 0.0, 2.0),
    param("progress", 0.0, 0.0, 1.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("side", -1.0, -1.0, 1.0),
    param("rough", 1.0, 0.0, 2.0),
    param("flicker", 0.35, 0.0, 1.0),
    param("red", 1.0, 0.0, 1.0),
    param("green", 0.36, 0.0, 1.0),
    param("blue", 0.09, 0.0, 1.0),
];

/// `fill` is how many cells hold a disc, `size` how big the discs are,
/// `colours` how far each strays from the tint to a colour of its own, and
/// `scene` how far each takes the colour and brightness of the picture
/// under it instead, as a lens blurs a scene's own lights.
const BOKEH: &[Param] = &[
    param("amount", 0.0, 0.0, 2.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("fill", 1.0, 0.0, 2.0),
    param("size", 1.0, 0.2, 3.0),
    param("colours", 0.35, 0.0, 1.0),
    param("red", 1.0, 0.0, 1.0),
    param("green", 0.8, 0.0, 1.0),
    param("blue", 0.52, 0.0, 1.0),
    param("scene", 0.0, 0.0, 1.0),
];

/// The light travels from (`from_x`, `from_y`) to (`to_x`, `to_y`), as
/// shares of the frame from its top left, as `progress` goes 0 to 1, so
/// the ghosts slide the other way.
const FLARE: &[Param] = &[
    param("amount", 0.0, 0.0, 2.0),
    param("progress", 0.0, 0.0, 1.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("from_x", 0.12, -0.5, 1.5),
    param("from_y", 0.2, -0.5, 1.5),
    param("to_x", 0.42, -0.5, 1.5),
    param("to_y", 0.14, -0.5, 1.5),
    param("streak", 1.0, 0.0, 2.0),
    param("rays", 1.0, 0.0, 2.0),
    param("ghosts", 1.0, 0.0, 2.0),
    param("red", 1.0, 0.0, 1.0),
    param("green", 0.86, 0.0, 1.0),
    param("blue", 0.62, 0.0, 1.0),
];

/// `count` is how many motes there are; `drift_x` and `drift_y` are the
/// way the air moves, in shorter sides a second. `beam` 1 lights the
/// dust only in a shaft `beam_width` wide at `beam_angle` radians.
const MOTES: &[Param] = &[
    param("amount", 0.0, 0.0, 2.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("count", 1.0, 0.0, 2.0),
    param("drift_x", 0.012, -0.5, 0.5),
    param("drift_y", -0.006, -0.5, 0.5),
    param("beam", 0.0, 0.0, 1.0),
    param("beam_angle", 0.55, -3.2, 3.2),
    param("beam_width", 0.35, 0.02, 2.0),
    param("red", 1.0, 0.0, 1.0),
    param("green", 0.93, 0.0, 1.0),
    param("blue", 0.8, 0.0, 1.0),
];

/// `rise` is how fast they climb, in shorter sides a second; `sway` how
/// much the air pushes them about; `height` how far up the frame they
/// reach before thinning out.
const EMBERS: &[Param] = &[
    param("amount", 0.0, 0.0, 2.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("count", 1.0, 0.0, 2.0),
    param("rise", 0.16, 0.0, 1.0),
    param("sway", 1.0, 0.0, 3.0),
    param("height", 1.0, 0.0, 1.5),
    param("red", 1.0, 0.0, 1.0),
    param("green", 0.36, 0.0, 1.0),
    param("blue", 0.07, 0.0, 1.0),
];

/// `fall` and `wind` are in shorter sides a second; a negative `wind`
/// blows left.
const SNOW: &[Param] = &[
    param("amount", 0.0, 0.0, 2.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("count", 1.0, 0.0, 2.0),
    param("fall", 0.22, 0.0, 2.0),
    param("wind", 0.06, -1.0, 1.0),
    param("red", 0.93, 0.0, 1.0),
    param("green", 0.96, 0.0, 1.0),
    param("blue", 1.0, 0.0, 1.0),
];

/// `fall` is in shorter sides a second; `slant` leans the rain, 0
/// straight down.
const RAIN: &[Param] = &[
    param("amount", 0.0, 0.0, 2.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("count", 1.0, 0.0, 2.0),
    param("fall", 2.2, 0.0, 6.0),
    param("slant", 0.18, -1.0, 1.0),
    param("red", 0.78, 0.0, 1.0),
    param("green", 0.84, 0.0, 1.0),
    param("blue", 0.92, 0.0, 1.0),
];

/// `x` and `y` are where they fly from, as shares of the frame from its
/// top left. `aim` is the middle of the throw and `fan` its width, in
/// turns (aim 0 right, -0.25 up). `every` above 0 throws a new burst
/// that many seconds apart. `hue` turns their colours round the colour
/// wheel, in degrees: 0 cools from white to red, 120 to green, -120 to
/// blue.
const SPARKS: &[Param] = &[
    param("amount", 0.0, 0.0, 2.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("x", 0.5, -0.5, 1.5),
    param("y", 0.6, -0.5, 1.5),
    param("count", 70.0, 1.0, 120.0),
    param("speed", 1.0, 0.0, 3.0),
    param("gravity", 1.0, -2.0, 3.0),
    param("life", 1.1, 0.1, 5.0),
    param("aim", -0.25, -1.0, 1.0),
    param("fan", 0.5, 0.0, 1.0),
    param("every", 0.0, 0.0, 10.0),
    param("hue", 0.0, -180.0, 180.0),
];

/// `fill` is how much of the frame the fog covers, `scale` the size of
/// its banks, `ground` 1 lays it along the bottom.
const FOG: &[Param] = &[
    param("amount", 0.0, 0.0, 2.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("fill", 1.0, 0.0, 2.0),
    param("scale", 1.0, 0.25, 4.0),
    param("wind_x", 1.0, -3.0, 3.0),
    param("wind_y", 0.0, -3.0, 3.0),
    param("ground", 0.0, 0.0, 1.0),
    param("red", 0.86, 0.0, 1.0),
    param("green", 0.89, 0.0, 1.0),
    param("blue", 0.93, 0.0, 1.0),
];

/// `x` and `y` are where it starts, as shares of the frame from its top
/// left. `width` is the plume's width there and `spread` how fast it
/// widens, `height` how far up it reaches, all in shorter sides.
const SMOKE: &[Param] = &[
    param("amount", 0.0, 0.0, 2.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("x", 0.5, -0.5, 1.5),
    param("y", 1.0, -0.5, 1.5),
    param("width", 0.05, 0.005, 0.5),
    param("spread", 0.3, 0.0, 2.0),
    param("height", 1.0, 0.1, 3.0),
    param("rise", 1.0, 0.0, 4.0),
    param("curl", 1.0, 0.0, 3.0),
    param("red", 0.82, 0.0, 1.0),
    param("green", 0.82, 0.0, 1.0),
    param("blue", 0.84, 0.0, 1.0),
];

/// `amount` is how far the specks push the picture (0.13 is ordinary
/// film); `size` is a speck's size in the pixels of a 1080 frame;
/// `clump` mixes in bigger, softer clumps; `colour` 1 gives each colour
/// layer its own grain.
const FILM_GRAIN: &[Param] = &[
    param("amount", 0.0, 0.0, 1.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("size", 1.5, 0.5, 8.0),
    param("clump", 0.6, 0.0, 1.0),
    param("colour", 0.3, 0.0, 1.0),
];

/// `amount` is how bright the marks are and `count` how many there are;
/// `hold` is how many frames a pattern lasts (1 a projector, 4 or 5
/// stop-motion grit). `specks`, `hairs`, `scratches` and `lines` set
/// each kind; `clumps` gathers the dust in patches; `size` 2 doubles
/// every mark.
const FILM_DAMAGE: &[Param] = &[
    param("amount", 0.0, 0.0, 2.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("count", 1.0, 0.0, 2.0),
    param("hold", 1.0, 1.0, 12.0),
    param("specks", 1.0, 0.0, 2.0),
    param("hairs", 1.0, 0.0, 2.0),
    param("scratches", 1.0, 0.0, 2.0),
    param("lines", 1.0, 0.0, 2.0),
    param("clumps", 0.6, 0.0, 1.0),
    param("size", 1.0, 0.5, 4.0),
];

/// `amount` is how dark the dirt is and `count` how much dust and
/// blotching there is; `hold` is how many frames the dust lasts.
/// `stains`, `edges`, `specks` and `blotches` set each kind; the
/// colour is the dirt's.
const GRIME: &[Param] = &[
    param("amount", 0.0, 0.0, 1.4),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("count", 1.0, 0.0, 2.0),
    param("hold", 2.0, 1.0, 12.0),
    param("stains", 1.0, 0.0, 2.0),
    param("edges", 1.0, 0.0, 2.0),
    param("specks", 1.0, 0.0, 2.0),
    param("blotches", 1.0, 0.0, 2.0),
    param("red", 0.42, 0.0, 1.0),
    param("green", 0.33, 0.0, 1.0),
    param("blue", 0.22, 0.0, 1.0),
];

/// `amount` is the deepest dip, as a share of the brightness; `hold` is
/// how many frames each brightness lasts; `band` is the rolling shade
/// and `pulse` a slow swell under the quick flicker.
const FLICKER: &[Param] = &[
    param("amount", 0.0, 0.0, 1.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("hold", 1.0, 1.0, 12.0),
    param("band", 0.5, 0.0, 1.0),
    param("pulse", 0.3, 0.0, 1.0),
];

/// `wobble` is the line jitter and slow bend, `tracking` the rolling
/// band, `switching` the bottom strip, `scan` the scan lines and `snow`
/// the dropouts and static.
const TAPE: &[Param] = &[
    param("amount", 0.0, 0.0, 2.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("wobble", 1.0, 0.0, 3.0),
    param("tracking", 1.0, 0.0, 2.0),
    param("switching", 1.0, 0.0, 2.0),
    param("scan", 1.0, 0.0, 2.0),
    param("snow", 1.0, 0.0, 3.0),
];

/// `push` is the furthest a band is shoved and `split` how far red and
/// blue come apart, in the pixels of a 1080 frame; `torn` is the share
/// of bands that tear; `hold` the frames a pattern lasts; `blocks`
/// adds small squares that jump.
const BAND_TEAR: &[Param] = &[
    param("amount", 0.0, 0.0, 2.0),
    param("progress", 0.0, 0.0, 1.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("push", 90.0, 0.0, 300.0),
    param("split", 14.0, 0.0, 60.0),
    param("torn", 0.35, 0.0, 1.0),
    param("hold", 2.0, 1.0, 12.0),
    param("blocks", 0.5, 0.0, 2.0),
];

/// `scale` 2 makes every fibre and speck twice as big; `tooth`,
/// `fibres`, `mottle`, `specks` and `creases` set each part; the colour
/// is the sheet's.
const PAPER: &[Param] = &[
    param("amount", 0.0, 0.0, 1.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("scale", 1.0, 0.25, 4.0),
    param("tooth", 1.0, 0.0, 3.0),
    param("fibres", 1.0, 0.0, 3.0),
    param("mottle", 0.15, 0.0, 2.0),
    param("specks", 1.0, 0.0, 3.0),
    param("creases", 0.0, 0.0, 3.0),
    param("red", 0.955, 0.0, 1.0),
    param("green", 0.94, 0.0, 1.0),
    param("blue", 0.905, 0.0, 1.0),
];

/// `amount` is how strong the light and shade are; `facets` 2 gives
/// twice as many at half the size; `base` is the grey of flat paper (1
/// white); `light` is where the light comes from, in radians.
const CRUMPLE: &[Param] = &[
    param("amount", 0.0, 0.0, 3.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("facets", 1.0, 0.25, 4.0),
    param("base", 0.86, 0.0, 1.0),
    param("light", 2.2, -3.2, 3.2),
];

/// `progress` 0 is the whole picture and 1 none of it. `x` and `y` are
/// where the fire starts, from the middle, in frames. `seed` picks the
/// fire and `rough` is how ragged its front is. `clear` 1 leaves the
/// burnt part see-through, 0 leaves it black.
const BURN_AWAY: &[Param] = &[
    param("progress", 0.0, 0.0, 1.0),
    param("x", 0.0, -1.0, 1.0),
    param("y", 0.0, -1.0, 1.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("rough", 1.0, 0.0, 3.0),
    param("clear", 1.0, 0.0, 1.0),
];

/// `width` is the line's, in shorter sides, and `gap` how far out from
/// the edge it sits. `glow` is the soft light around it, `pulse` how much
/// it breathes, and `crackle` how much it jumps about like electricity.
const SUBJECT_OUTLINE: &[Param] = &[
    param("amount", 1.0, 0.0, 2.0),
    param("width", 0.008, 0.0, 0.05),
    param("glow", 0.6, 0.0, 2.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("pulse", 0.0, 0.0, 1.0),
    param("crackle", 0.0, 0.0, 1.0),
    param("red", 0.3, 0.0, 1.0),
    param("green", 0.95, 0.0, 1.0),
    param("blue", 1.0, 0.0, 1.0),
    param("gap", 0.0, 0.0, 0.05),
];

/// `size` is how far the light reaches, in shorter sides. `rainbow` 1
/// colours it round the subject instead of `red`, `green`, `blue`.
const SUBJECT_AURA: &[Param] = &[
    param("amount", 1.0, 0.0, 2.0),
    param("size", 0.12, 0.0, 0.4),
    param("time", 0.0, 0.0, 86_400.0),
    param("breathe", 0.3, 0.0, 1.0),
    param("red", 1.0, 0.0, 1.0),
    param("green", 0.8, 0.0, 1.0),
    param("blue", 0.35, 0.0, 1.0),
    param("rainbow", 0.0, 0.0, 1.0),
];

/// `height` is how tall the flames grow, in shorter sides. `cool` 1 burns
/// blue instead of orange. `red`, `green` and `blue`, once none is below 0,
/// burn that colour instead of either.
const SUBJECT_FLAMES: &[Param] = &[
    param("amount", 1.0, 0.0, 2.0),
    param("height", 0.12, 0.0, 0.4),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("wild", 1.0, 0.0, 2.0),
    param("cool", 0.0, 0.0, 1.0),
    param("red", -1.0, -1.0, 1.0),
    param("green", -1.0, -1.0, 1.0),
    param("blue", -1.0, -1.0, 1.0),
];

/// `spread` is how far from the edge sparks are born, in shorter sides.
const SUBJECT_SPARKS: &[Param] = &[
    param("amount", 1.0, 0.0, 2.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("count", 1.0, 0.0, 2.0),
    param("rise", 0.2, 0.0, 1.0),
    param("spread", 0.06, 0.0, 0.3),
    param("red", 1.0, 0.0, 1.0),
    param("green", 0.62, 0.0, 1.0),
    param("blue", 0.2, 0.0, 1.0),
];

/// `kind` 0 is soft clouds, 1 turbulent creases, 2 thin bright ridges and
/// 3 clouds pushed through themselves. `size` is the size of the biggest
/// shapes and `x` and `y` slide them, in shorter sides; `detail` is how
/// many layers of finer shapes lie on them. `time` makes them boil where
/// they are: feed it a clock. `stretch` widens them along `angle`.
/// `contrast`, `brightness` and `invert` shape the grey. `mode` lays it
/// on: 0 the noise itself, 1 screened, 2 multiplied, 3 overlaid, 4 added,
/// 5 as the picture's alpha, so the picture shows where the noise is
/// bright. `amount` 0 leaves the picture.
const FRACTAL: &[Param] = &[
    param("amount", 0.0, 0.0, 1.0),
    param("kind", 0.0, 0.0, 3.0),
    param("size", 0.5, 0.01, 4.0),
    param("detail", 5.0, 1.0, 8.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("x", 0.0, -1000.0, 1000.0),
    param("y", 0.0, -1000.0, 1000.0),
    param("stretch", 1.0, 0.1, 10.0),
    param("angle", 0.0, -180.0, 180.0),
    param("contrast", 1.0, 0.0, 4.0),
    param("brightness", 0.0, -1.0, 1.0),
    param("invert", 0.0, 0.0, 1.0),
    param("mode", 0.0, 0.0, 5.0),
];

/// `amount` is the furthest a pixel moves, in shorter sides. `along` 0
/// pushes each pixel its own way, by two noises (or a map's red and
/// green), 1 pushes them all along `direction` (degrees), by one noise
/// (or a map's brightness); mid grey moves nothing either way. The noise
/// is the fractal block's: `kind`, `size`, `detail`, `time`, `seed`, `x`,
/// `y`, `stretch` and `angle`, unused when the pass reads a map. `edge`
/// is what shows past the frame: 0 a reflection, 1 the far side, 2
/// nothing.
const DISPLACE: &[Param] = &[
    param("amount", 0.0, 0.0, 0.5),
    param("along", 0.0, 0.0, 1.0),
    param("direction", 0.0, -180.0, 180.0),
    param("kind", 0.0, 0.0, 3.0),
    param("size", 0.5, 0.01, 4.0),
    param("detail", 4.0, 1.0, 8.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("x", 0.0, -1000.0, 1000.0),
    param("y", 0.0, -1000.0, 1000.0),
    param("stretch", 1.0, 0.1, 10.0),
    param("angle", 0.0, -180.0, 180.0),
    param("edge", 0.0, 0.0, 2.0),
];

/// `progress` 0 shows the whole picture and 1 none of it; `soft` is how
/// far the front fades, in the noise's own 0 to 1. The front follows the
/// fractal block's noise: `kind`, `size`, `detail`, `time`, `seed`, `x`,
/// `y`, `stretch` and `angle`. `edge` is the width of the rim of light
/// ahead of the front, in the noise's 0 to 1, in `red`, `green`, `blue`.
const DISSOLVE: &[Param] = &[
    param("progress", 0.0, 0.0, 1.0),
    param("soft", 0.03, 0.0, 0.5),
    param("kind", 0.0, 0.0, 3.0),
    param("size", 0.3, 0.01, 4.0),
    param("detail", 5.0, 1.0, 8.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("x", 0.0, -1000.0, 1000.0),
    param("y", 0.0, -1000.0, 1000.0),
    param("stretch", 1.0, 0.1, 10.0),
    param("angle", 0.0, -180.0, 180.0),
    param("edge", 0.0, 0.0, 0.3),
    param("red", 1.0, 0.0, 1.0),
    param("green", 0.55, 0.0, 1.0),
    param("blue", 0.15, 0.0, 1.0),
];

/// `mode` 0 wraps the picture round the point (`x`, `y`, shares of the
/// frame from its middle), its bottom edge at the point and its top at
/// the corners; 1 unrolls a round picture about the point flat. `amount`
/// 0 leaves the picture and 1 is the whole change. `turn` turns it
/// (degrees) and `repeat` goes round that many times. `mirror` 1 goes
/// across the picture and back each time round, so where its two sides
/// meet shows no seam.
const POLAR: &[Param] = &[
    param("amount", 0.0, 0.0, 1.0),
    param("mode", 0.0, 0.0, 1.0),
    param("x", 0.0, -0.5, 0.5),
    param("y", 0.0, -0.5, 0.5),
    param("turn", 0.0, -86_400.0, 86_400.0),
    param("repeat", 1.0, 1.0, 8.0),
    param("mirror", 0.0, 0.0, 1.0),
];

/// `x` and `y` slide the picture by shares of the frame's width and
/// height; a whole share brings it back to where it was.
const OFFSET: &[Param] = &[
    param("x", 0.0, -1000.0, 1000.0),
    param("y", 0.0, -1000.0, 1000.0),
];

/// `x` and `y` are the middle of the square repeated, as shares of the
/// frame from its top left, and `cell` its side in shorter sides. Each
/// copy is `scale` times that size, the grid slid by `offset_x` and
/// `offset_y` tiles and turned `angle` degrees about the frame's middle.
/// `turn` 1 turns each tile a random quarter, picked by `seed`. `amount`
/// mixes from the picture (0) to the pattern (1).
const PATTERN: &[Param] = &[
    param("amount", 1.0, 0.0, 1.0),
    param("x", 0.5, -0.5, 1.5),
    param("y", 0.5, -0.5, 1.5),
    param("cell", 0.2, 0.005, 1.0),
    param("scale", 1.0, 0.05, 8.0),
    param("offset_x", 0.0, -1000.0, 1000.0),
    param("offset_y", 0.0, -1000.0, 1000.0),
    param("turn", 0.0, 0.0, 1.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("angle", 0.0, -180.0, 180.0),
];

/// The largest colour a colour value packs, `0xRRGGBB` as a whole number.
pub const PACKED_WHITE: f32 = 16_777_215.0;

/// `x` and `y` are where particles are thrown from, as shares of the
/// frame from its top left. `every` 0 throws a steady stream with about
/// `count` alive at once; above 0, a burst of `count` that many seconds
/// apart. `aim` is the middle of the throw and `fan` its width, in turns
/// (aim 0 right, -0.25 up); `speed` in shorter sides a second, `gravity`
/// pulls down in shorter sides a second squared, and `drag` slows them.
/// Each lives up to `life` seconds, `size` (shorter sides) at birth
/// growing to `grow` times that, `from` colour to `to` (each `0xRRGGBB` as
/// a whole number), the last `fade` of its life fading out. `shape` 0 is a
/// dot, 1 a streak, 2 tumbling confetti, 3 a copy of the picture's square
/// round the point `size` out each way laid over the picture, 4 the same
/// copies alone; `spin` turns confetti and copies, in turns a second.
const EMITTER: &[Param] = &[
    param("amount", 1.0, 0.0, 1.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("x", 0.5, -0.5, 1.5),
    param("y", 0.5, -0.5, 1.5),
    param("count", 60.0, 1.0, 300.0),
    param("every", 0.0, 0.0, 10.0),
    param("speed", 0.5, 0.0, 4.0),
    param("aim", -0.25, -1.0, 1.0),
    param("fan", 0.25, 0.0, 1.0),
    param("gravity", 0.5, -3.0, 3.0),
    param("drag", 0.5, 0.0, 5.0),
    param("life", 1.5, 0.05, 10.0),
    param("size", 0.01, 0.001, 0.5),
    param("grow", 0.5, 0.0, 4.0),
    param("shape", 0.0, 0.0, 4.0),
    param("from", PACKED_WHITE, 0.0, PACKED_WHITE),
    param("to", PACKED_WHITE, 0.0, PACKED_WHITE),
    param("spin", 0.0, -4.0, 4.0),
    param("fade", 0.3, 0.0, 1.0),
];

/// `distance` is how far the copies sway apart, in shorter sides, and
/// `speed` how many times a second they sway.
const SUBJECT_ECHO: &[Param] = &[
    param("amount", 0.8, 0.0, 2.0),
    param("distance", 0.04, 0.0, 0.2),
    param("time", 0.0, 0.0, 86_400.0),
    param("speed", 0.5, 0.0, 4.0),
    param("red", 0.1, 0.0, 1.0),
    param("green", 0.9, 0.0, 1.0),
    param("blue", 1.0, 0.0, 1.0),
    param("red2", 1.0, 0.0, 1.0),
    param("green2", 0.15, 0.0, 1.0),
    param("blue2", 0.75, 0.0, 1.0),
];

/// `amount` is how far toward the point (`x`, `y`, from the middle, in
/// frames) light spreads, `rainbow` how far it parts into colours, and
/// `highlights` how much more a bright part counts than a dark one.
const SPECTRAL_ZOOM: &[Param] = &[
    param("amount", 0.0, 0.0, 0.8),
    param("rainbow", 1.0, 0.0, 1.0),
    param("highlights", 4.0, 0.0, 12.0),
    param("x", 0.0, -0.5, 0.5),
    param("y", 0.0, -0.5, 0.5),
];
/// `count` panes at most show at once, `size` times their usual size.
/// `edge` is how far a pane's shadow falls and `blur` how soft the picture
/// in a blurred pane is, both in shorter sides.
const LIGHT_PANELS: &[Param] = &[
    param("amount", 0.0, 0.0, 1.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("count", 3.0, 0.0, 6.0),
    param("size", 1.0, 0.3, 2.0),
    param("bright", 1.0, 0.0, 2.0),
    param("edge", 0.012, 0.0, 0.05),
    param("blur", 0.04, 0.0, 0.2),
];
/// `count` strips across `angle` (0 runs left to right, -90 down), each
/// blurred by up to `blur` of the shorter side and `bright` times brighter
/// again, with a dark `line` at its end.
const STRIP_FOCUS: &[Param] = &[
    param("progress", 0.0, 0.0, 1.0),
    param("count", 5.0, 1.0, 24.0),
    param("blur", 0.05, 0.0, 0.2),
    param("bright", 0.8, 0.0, 3.0),
    param("angle", -90.0, -180.0, 180.0),
    param("line", 0.8, 0.0, 1.0),
];
/// `bend` is how far the picture bulges as it goes, `line` how thick the
/// scan lines are and `ring` how wide the ring opens, in shorter sides.
/// `black` 1 leaves black behind it, 0 leaves it clear. `colour` is the
/// light's, `0xRRGGBB` as a whole number.
const SCAN_OUT: &[Param] = &[
    param("progress", 0.0, 0.0, 1.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("bend", 1.0, 0.0, 2.0),
    param("line", 1.0, 0.0, 3.0),
    param("ring", 0.6, 0.0, 1.5),
    param("black", 0.0, 0.0, 1.0),
    param("colour", 16_381_938.0, 0.0, PACKED_WHITE),
];
/// Whole cells across and down. `order` 0 goes clockwise from the top
/// right, 1 row by row, 2 column by column and 3 at random by `seed`.
/// `grey` is how grey the picture is until every cell is on.
const QUARTERS: &[Param] = &[
    param("progress", 1.0, 0.0, 1.0),
    param("columns", 2.0, 1.0, 6.0),
    param("rows", 2.0, 1.0, 6.0),
    param("order", 0.0, 0.0, 3.0),
    param("grey", 1.0, 0.0, 1.0),
    param("seed", 1.0, 0.0, 1000.0),
];
/// `length` is how far the smear and the streaks run, `density` how much
/// of the tear is black, and `column` how dark its one tall column is.
const STREAK_TEAR: &[Param] = &[
    param("amount", 0.0, 0.0, 1.0),
    param("progress", 0.0, 0.0, 1.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("length", 1.0, 0.2, 3.0),
    param("density", 1.0, 0.0, 2.0),
    param("column", 1.0, 0.0, 1.0),
];
/// `bands` 2 makes the bands half as wide. `warmth` 0 is white light, 1
/// film's red and orange, 2 deep red. `dark` dims the picture under the
/// light and the frame's sides.
const FILM_END: &[Param] = &[
    param("amount", 0.0, 0.0, 2.0),
    param("progress", 0.0, 0.0, 1.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("bands", 1.0, 0.25, 4.0),
    param("warmth", 1.0, 0.0, 2.0),
    param("dark", 1.0, 0.0, 1.0),
];

/// `time` is how many copies have grown to fill the frame, so a clock
/// loops it. Each copy is `step` the size of the one it sits in, `copies`
/// deep, round `x` and `y`, shares of the frame from its top left.
const ECHO_FRAMES: &[Param] = &[
    param("amount", 0.0, 0.0, 1.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("copies", 4.0, 1.0, 8.0),
    param("step", 0.55, 0.2, 0.9),
    param("x", 0.5, 0.0, 1.0),
    param("y", 0.5, 0.0, 1.0),
];

/// `angle` is the band's slant in degrees, 0 upright, and `turn` is added
/// to it, so a wave can swing the band about the angle set. `width` is the
/// band's, `dots` the size of a dot's cell and `line` the lines', all in
/// shorter sides. `split` pulls the outside's colours apart, and `dark`
/// 1 leaves only its brightest parts. `colour` is the lines', `0xRRGGBB`.
const SLANT_SPLIT: &[Param] = &[
    param("amount", 0.0, 0.0, 1.0),
    param("angle", 0.0, -180.0, 180.0),
    param("turn", 0.0, -180.0, 180.0),
    param("width", 0.48, 0.0, 2.0),
    param("dots", 0.0105, 0.003, 0.1),
    param("line", 0.013, 0.0, 0.1),
    param("dark", 0.3, 0.0, 1.0),
    param("split", 0.012, 0.0, 0.1),
    param("colour", 16_446_950.0, 0.0, PACKED_WHITE),
];

/// `progress` 0 is the whole picture and 1 none of it; `reverse` 1 turns
/// that round, so the picture comes in out of its threads. The front runs
/// along `angle` (degrees, 0 to the right, 90 down). `size` is how big
/// the threads' curls are, `glow` how strong their light is, `hold` how
/// much longer bright parts stay, and `colour` (`0xRRGGBB`) tints the
/// threads, white leaving them the picture's colours.
const FILAMENT: &[Param] = &[
    param("progress", 0.0, 0.0, 1.0),
    param("reverse", 0.0, 0.0, 1.0),
    param("angle", 0.0, -180.0, 180.0),
    param("size", 1.0, 0.25, 4.0),
    param("glow", 1.0, 0.0, 3.0),
    param("hold", 1.0, 0.0, 2.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("colour", PACKED_WHITE, 0.0, PACKED_WHITE),
];

/// `height` is how far the strands curl from the edge, in shorter sides,
/// and `strands` how many there are. `colour` is `0xRRGGBB`; the strands
/// run white hot where they cross.
const SUBJECT_WAVES: &[Param] = &[
    param("amount", 1.0, 0.0, 2.0),
    param("height", 0.1, 0.0, 0.3),
    param("strands", 3.0, 1.0, 5.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("colour", 5_909_759.0, 0.0, PACKED_WHITE),
];

/// `time` is how many times the light has gone round, clockwise from the
/// bottom, so a clock runs it. `tail` is how much of the way round its
/// tail is, `laps` how many times it goes before it goes out, 0 for
/// always. `width` is the line's, in shorter sides, `glow` the soft light
/// off it and `colour` is `0xRRGGBB`.
const SUBJECT_TRACE: &[Param] = &[
    param("amount", 1.0, 0.0, 2.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("tail", 0.4, 0.02, 1.0),
    param("laps", 0.0, 0.0, 20.0),
    param("width", 0.007, 0.0, 0.03),
    param("glow", 1.0, 0.0, 2.0),
    param("colour", 5105151.0, 0.0, PACKED_WHITE),
];

/// `progress` 0 is the whole subject and 1 none of it, its dust gone too;
/// `reverse` 1 turns that round, so it gathers out of dust. The dust
/// blows along `angle` (degrees, 0 to the right, 90 down) and `drift` is
/// how far, in shorter sides; the side it blows to goes first. `grain` is
/// how big a grain is, `colour` (`0xRRGGBB`) the light on the dust, and
/// `fill` how much of the hole is covered by the picture round it; where
/// that is clear, as round a cut out subject, the hole is too.
const SUBJECT_DUST: &[Param] = &[
    param("progress", 0.0, 0.0, 1.0),
    param("reverse", 0.0, 0.0, 1.0),
    param("angle", -70.0, -180.0, 180.0),
    param("drift", 0.25, 0.0, 1.0),
    param("grain", 1.0, 0.5, 4.0),
    param("fill", 1.0, 0.0, 1.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("colour", 12_573_142.0, 0.0, PACKED_WHITE),
];

/// `open` 0 is the gate at its smallest and 1 as wide as it goes, a thin
/// black edge left round the picture. `burns` is how much of the frame is
/// burnt, `light` how strong the leak at the left is, `sprocket` how
/// strong the hole's outline, and `colour` (`0xRRGGBB`) the colour of the
/// leak and of a burn's rim; a red burn runs to yellow at its heart.
const FILM_GATE: &[Param] = &[
    param("open", 1.0, 0.0, 1.0),
    param("burns", 0.36, 0.0, 1.0),
    param("light", 1.0, 0.0, 2.0),
    param("sprocket", 1.0, 0.0, 1.0),
    param("time", 0.0, 0.0, 86_400.0),
    param("seed", 1.0, 0.0, 1000.0),
    param("colour", 16_717_576.0, 0.0, PACKED_WHITE),
];

impl Block {
    /// Every block, in the order of their codes.
    pub const ALL: [Self; 84] = [
        Self::Transform,
        Self::RgbSplit,
        Self::Slices,
        Self::Blur,
        Self::Grade,
        Self::Flash,
        Self::Vignette,
        Self::Noise,
        Self::Scanlines,
        Self::Mirror,
        Self::Pixelate,
        Self::Invert,
        Self::ZoomBlur,
        Self::MotionBlur,
        Self::Swirl,
        Self::Ripple,
        Self::Bulge,
        Self::Glow,
        Self::LightLeak,
        Self::Hue,
        Self::Tile,
        Self::Posterize,
        Self::Edges,
        Self::GradientMap,
        Self::Grid,
        Self::Spotlight,
        Self::Reveal,
        Self::Stretch,
        Self::Dust,
        Self::Kaleido,
        Self::Fringe,
        Self::Halftone,
        Self::Prints,
        Self::Blocks,
        Self::Rays,
        Self::Focus,
        Self::Place,
        Self::Blend,
        Self::Leak,
        Self::Burn,
        Self::Bokeh,
        Self::Flare,
        Self::Motes,
        Self::Embers,
        Self::Snow,
        Self::Rain,
        Self::Sparks,
        Self::Fog,
        Self::Smoke,
        Self::FilmGrain,
        Self::FilmDamage,
        Self::Grime,
        Self::Flicker,
        Self::Tape,
        Self::BandTear,
        Self::Paper,
        Self::Crumple,
        Self::BurnAway,
        Self::SubjectOutline,
        Self::SubjectAura,
        Self::SubjectFlames,
        Self::SubjectSparks,
        Self::SubjectEcho,
        Self::Fractal,
        Self::Displace,
        Self::Dissolve,
        Self::Polar,
        Self::Offset,
        Self::Pattern,
        Self::Emitter,
        Self::SpectralZoom,
        Self::LightPanels,
        Self::StripFocus,
        Self::ScanOut,
        Self::Quarters,
        Self::StreakTear,
        Self::FilmEnd,
        Self::EchoFrames,
        Self::SlantSplit,
        Self::Filament,
        Self::SubjectWaves,
        Self::SubjectTrace,
        Self::SubjectDust,
        Self::FilmGate,
    ];

    /// The parameters in the order the shader reads them.
    #[must_use]
    pub const fn params(self) -> &'static [Param] {
        match self {
            Self::Transform => TRANSFORM,
            Self::RgbSplit => RGB_SPLIT,
            Self::Slices => SLICES,
            Self::Blur => BLUR,
            Self::Grade => GRADE,
            Self::Flash => FLASH,
            Self::Vignette => VIGNETTE,
            Self::Noise => NOISE,
            Self::Scanlines => SCANLINES,
            Self::Mirror => MIRROR,
            Self::Pixelate => PIXELATE,
            Self::Invert => INVERT,
            Self::ZoomBlur => ZOOM_BLUR,
            Self::MotionBlur => MOTION_BLUR,
            Self::Swirl => SWIRL,
            Self::Ripple => RIPPLE,
            Self::Bulge => BULGE,
            Self::Glow => GLOW,
            Self::LightLeak => LIGHT_LEAK,
            Self::Hue => HUE,
            Self::Tile => TILE,
            Self::Posterize => POSTERIZE,
            Self::Edges => EDGES,
            Self::GradientMap => GRADIENT_MAP,
            Self::Grid => GRID,
            Self::Spotlight => SPOTLIGHT,
            Self::Reveal => REVEAL,
            Self::Stretch => STRETCH,
            Self::Dust => DUST,
            Self::Kaleido => KALEIDO,
            Self::Fringe => FRINGE,
            Self::Halftone => HALFTONE,
            Self::Prints => PRINTS,
            Self::Blocks => BLOCKS,
            Self::Rays => RAYS,
            Self::Focus => FOCUS,
            Self::Place => PLACE,
            Self::Blend => BLEND,
            Self::Leak => LEAK,
            Self::Burn => BURN,
            Self::Bokeh => BOKEH,
            Self::Flare => FLARE,
            Self::Motes => MOTES,
            Self::Embers => EMBERS,
            Self::Snow => SNOW,
            Self::Rain => RAIN,
            Self::Sparks => SPARKS,
            Self::Fog => FOG,
            Self::Smoke => SMOKE,
            Self::FilmGrain => FILM_GRAIN,
            Self::FilmDamage => FILM_DAMAGE,
            Self::Grime => GRIME,
            Self::Flicker => FLICKER,
            Self::Tape => TAPE,
            Self::BandTear => BAND_TEAR,
            Self::Paper => PAPER,
            Self::Crumple => CRUMPLE,
            Self::BurnAway => BURN_AWAY,
            Self::SubjectOutline => SUBJECT_OUTLINE,
            Self::SubjectAura => SUBJECT_AURA,
            Self::SubjectFlames => SUBJECT_FLAMES,
            Self::SubjectSparks => SUBJECT_SPARKS,
            Self::SubjectEcho => SUBJECT_ECHO,
            Self::Fractal => FRACTAL,
            Self::Displace => DISPLACE,
            Self::Dissolve => DISSOLVE,
            Self::Polar => POLAR,
            Self::Offset => OFFSET,
            Self::Pattern => PATTERN,
            Self::Emitter => EMITTER,
            Self::SpectralZoom => SPECTRAL_ZOOM,
            Self::LightPanels => LIGHT_PANELS,
            Self::StripFocus => STRIP_FOCUS,
            Self::ScanOut => SCAN_OUT,
            Self::Quarters => QUARTERS,
            Self::StreakTear => STREAK_TEAR,
            Self::FilmEnd => FILM_END,
            Self::EchoFrames => ECHO_FRAMES,
            Self::SlantSplit => SLANT_SPLIT,
            Self::Filament => FILAMENT,
            Self::SubjectWaves => SUBJECT_WAVES,
            Self::SubjectTrace => SUBJECT_TRACE,
            Self::SubjectDust => SUBJECT_DUST,
            Self::FilmGate => FILM_GATE,
        }
    }

    /// Whether this block reads the subject of the clip its effect is
    /// bound to. Without one it leaves the picture as it is.
    #[must_use]
    pub const fn reads_subject(self) -> bool {
        matches!(
            self,
            Self::SubjectOutline
                | Self::SubjectAura
                | Self::SubjectFlames
                | Self::SubjectSparks
                | Self::SubjectEcho
                | Self::SubjectDust
                | Self::SubjectTrace
                | Self::SubjectWaves
        )
    }

    /// Whether a pass of this block may read a kept picture (`with`). A
    /// blend always reads one, [`ORIGINAL`] when it names none; the
    /// others read one only when they name it.
    #[must_use]
    pub const fn reads_picture(self) -> bool {
        matches!(self, Self::Blend | Self::Displace | Self::Dissolve)
    }

    /// The first recipe format that may name this block. An older app
    /// reads a recipe that names it as one for a newer app.
    #[must_use]
    pub const fn since(self) -> u32 {
        match self {
            Self::Fractal | Self::Displace | Self::Dissolve | Self::Polar | Self::Offset => {
                NOISE_VERSION
            }
            Self::Pattern | Self::Emitter => COPIES_VERSION,
            Self::SpectralZoom
            | Self::LightPanels
            | Self::StripFocus
            | Self::ScanOut
            | Self::Quarters
            | Self::StreakTear
            | Self::FilmEnd
            | Self::EchoFrames
            | Self::SlantSplit
            | Self::Filament
            | Self::SubjectWaves
            | Self::SubjectTrace
            | Self::SubjectDust
            | Self::FilmGate => LOOKS_VERSION,
            _ => 1,
        }
    }

    /// The number the shader switches on.
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Transform => 0,
            Self::RgbSplit => 1,
            Self::Slices => 2,
            Self::Blur => 3,
            Self::Grade => 4,
            Self::Flash => 5,
            Self::Vignette => 6,
            Self::Noise => 7,
            Self::Scanlines => 8,
            Self::Mirror => 9,
            Self::Pixelate => 10,
            Self::Invert => 11,
            Self::ZoomBlur => 12,
            Self::MotionBlur => 13,
            Self::Swirl => 14,
            Self::Ripple => 15,
            Self::Bulge => 16,
            Self::Glow => 17,
            Self::LightLeak => 18,
            Self::Hue => 19,
            Self::Tile => 20,
            Self::Posterize => 21,
            Self::Edges => 22,
            Self::GradientMap => 23,
            Self::Grid => 24,
            Self::Spotlight => 25,
            Self::Reveal => 26,
            Self::Stretch => 27,
            Self::Dust => 28,
            Self::Kaleido => 29,
            Self::Fringe => 30,
            Self::Halftone => 31,
            Self::Prints => 32,
            Self::Blocks => 33,
            Self::Rays => 34,
            Self::Focus => 35,
            Self::Place => 36,
            Self::Blend => 37,
            Self::Leak => 38,
            Self::Burn => 39,
            Self::Bokeh => 40,
            Self::Flare => 41,
            Self::Motes => 42,
            Self::Embers => 43,
            Self::Snow => 44,
            Self::Rain => 45,
            Self::Sparks => 46,
            Self::Fog => 47,
            Self::Smoke => 48,
            Self::FilmGrain => 49,
            Self::FilmDamage => 50,
            Self::Grime => 51,
            Self::Flicker => 52,
            Self::Tape => 53,
            Self::BandTear => 54,
            Self::Paper => 55,
            Self::Crumple => 56,
            Self::BurnAway => 57,
            Self::SubjectOutline => 58,
            Self::SubjectAura => 59,
            Self::SubjectFlames => 60,
            Self::SubjectSparks => 61,
            Self::SubjectEcho => 62,
            Self::Fractal => 63,
            Self::Displace => 64,
            Self::Dissolve => 65,
            Self::Polar => 66,
            Self::Offset => 67,
            Self::Pattern => 68,
            Self::Emitter => 69,
            Self::SpectralZoom => 70,
            Self::LightPanels => 71,
            Self::StripFocus => 72,
            Self::ScanOut => 73,
            Self::Quarters => 74,
            Self::StreakTear => 75,
            Self::FilmEnd => 76,
            Self::EchoFrames => 77,
            Self::SlantSplit => 78,
            Self::Filament => 79,
            Self::SubjectWaves => 80,
            Self::SubjectTrace => 81,
            Self::SubjectDust => 82,
            Self::FilmGate => 83,
        }
    }
}

/// A value over the effect's time, in seconds from the effect's start.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum Curve {
    Constant(f32),
    /// `[seconds, value]` keys, held before the first and after the last.
    /// With `repeat`, time wraps every that many seconds. `ease` names how
    /// the value moves across each gap between two keys, the first gap
    /// first; a gap past the end of the list moves as the last one named,
    /// and with none named every gap is a straight line.
    Keys {
        keys: Vec<[f32; 2]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        repeat: Option<f32>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        ease: Vec<Ease>,
    },
    /// A sine from `from` to `to` and back every `period` seconds.
    Wave {
        wave: Wave,
    },
    /// A random value between `from` and `to`, held for `1 / rate` seconds.
    Jitter {
        jitter: Jitter,
    },
    /// The effect's own seconds, counted on from `from` at `rate` a
    /// second: what a block that drifts or falls without end moves by. It
    /// stops at the end of its parameter's range.
    Clock {
        clock: Clock,
    },
}

/// How a value moves from one key to the next.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Ease {
    /// A straight line.
    #[default]
    Linear,
    /// Slow at the start.
    In,
    /// Slow at the end.
    Out,
    /// Slow at both ends.
    InOut,
    /// The first key's value until the second key.
    Hold,
    /// Past the second key's value, then back to it.
    Overshoot,
    /// To the second key's value, then three smaller bounces off it.
    Bounce,
    /// Swings past the second key's value both ways and settles on it.
    Spring,
}

impl Ease {
    /// Every ease, in the order a picker lists them.
    pub const ALL: [Self; 8] = [
        Self::Linear,
        Self::In,
        Self::Out,
        Self::InOut,
        Self::Hold,
        Self::Overshoot,
        Self::Bounce,
        Self::Spring,
    ];

    /// The name a recipe writes.
    #[must_use]
    pub fn key(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::In => "in",
            Self::Out => "out",
            Self::InOut => "in_out",
            Self::Hold => "hold",
            Self::Overshoot => "overshoot",
            Self::Bounce => "bounce",
            Self::Spring => "spring",
        }
    }

    /// How far along the value is, 0 at the first key and 1 at the second,
    /// when the time is `t` of the way across the gap. An overshoot or a
    /// spring passes 1 on the way, and a spring dips under it again.
    #[must_use]
    pub fn at(self, t: f32) -> f32 {
        let t = if t.is_finite() {
            t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        match self {
            Self::Linear => t,
            Self::In => t * t * t,
            Self::Out => 1.0 - (1.0 - t).powi(3),
            Self::InOut => {
                if t < 0.5 {
                    4.0 * t * t * t
                } else {
                    1.0 - (2.0 - 2.0 * t).powi(3) / 2.0
                }
            }
            Self::Hold => {
                if t < 1.0 {
                    0.0
                } else {
                    1.0
                }
            }
            Self::Overshoot => {
                const BACK: f32 = 1.701_58;
                let back = t - 1.0;
                1.0 + (BACK + 1.0) * back.powi(3) + BACK * back.powi(2)
            }
            Self::Bounce => bounce(t),
            Self::Spring => {
                if t <= 0.0 {
                    0.0
                } else if t >= 1.0 {
                    1.0
                } else {
                    let swing = (t * 10.0 - 0.75) * (std::f32::consts::TAU / 3.0);
                    2.0_f32.powf(-10.0 * t) * swing.sin() + 1.0
                }
            }
        }
    }

    /// The least and the most [`Self::at`] reaches. A value between two
    /// keys can leave the span between them by this much.
    #[must_use]
    pub fn reach(self) -> (f32, f32) {
        match self {
            Self::Overshoot | Self::Spring => {
                let mut reach = (0.0_f32, 1.0_f32);
                for step in 0..=REACH_STEPS {
                    #[allow(clippy::cast_precision_loss)]
                    let at = self.at(step as f32 / REACH_STEPS as f32);
                    reach = (reach.0.min(at), reach.1.max(at));
                }
                // Between two samples the curve can pass a little further.
                (reach.0 - REACH_SLACK, reach.1 + REACH_SLACK)
            }
            _ => (0.0, 1.0),
        }
    }
}

/// How finely [`Ease::reach`] samples an ease that leaves 0 to 1.
const REACH_STEPS: u32 = 512;
/// What [`Ease::reach`] adds for the part of a peak between two samples.
const REACH_SLACK: f32 = 0.001;

/// A ball dropped onto the second key's value: there at 4/11 of the way,
/// then three bounces, each a quarter as high as the one before.
fn bounce(t: f32) -> f32 {
    const RATE: f32 = 7.5625;
    const SPAN: f32 = 2.75;
    if t < 1.0 / SPAN {
        RATE * t * t
    } else if t < 2.0 / SPAN {
        let t = t - 1.5 / SPAN;
        RATE * t * t + 0.75
    } else if t < 2.5 / SPAN {
        let t = t - 2.25 / SPAN;
        RATE * t * t + 0.9375
    } else {
        let t = t - 2.625 / SPAN;
        RATE * t * t + 0.984_375
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Wave {
    pub period: f32,
    pub from: f32,
    pub to: f32,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Jitter {
    pub rate: f32,
    pub from: f32,
    pub to: f32,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub seed: u32,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Clock {
    pub rate: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub from: f32,
}

fn is_zero_f32(value: &f32) -> bool {
    *value == 0.0
}

/// How a control's value reads in the inspector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlUnit {
    /// A plain number.
    #[default]
    Plain,
    /// A rate, such as 1.5x.
    Times,
    /// A part from 0 to 1 shown as a percent.
    Percent,
    /// An angle in degrees.
    Degrees,
    /// A colour, `0xRRGGBB` as a whole number.
    Colour,
    /// Off at 0 and on at 1, nothing between.
    Switch,
}

/// A pass's parameter a control acts on: the pass's place in the recipe
/// and the parameter's name.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct Target(pub usize, pub String);

/// One setting a recipe shows in the inspector, such as Speed or
/// Intensity. Its value plays the effect faster (`speed`), multiplies
/// parameters as the recipe writes them (`scale`), or replaces them
/// (`set`). A value is kept to the parameter's range.
///
/// A colour control that sets a pass's `red`, `green` or `blue` (or the
/// second of them, `red2` and so on) gives each its own part of the colour,
/// so one control paints several passes. At its default every pass keeps
/// the colour the recipe writes for it.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Control {
    /// Lowercase letters, digits and underscores; the name it is stored by.
    pub id: String,
    /// What the inspector calls it.
    pub name: String,
    pub default: f32,
    pub min: f32,
    pub max: f32,
    #[serde(default, skip_serializing_if = "is_plain")]
    pub unit: ControlUnit,
    /// The value multiplies the effect's own time.
    #[serde(default, skip_serializing_if = "is_false")]
    pub speed: bool,
    /// On, the recipe's keyed values run backwards, from where its run ends
    /// to where it starts, so what a reveal shows it takes away. Clocks,
    /// waves and jitters still run forwards.
    #[serde(default, skip_serializing_if = "is_false")]
    pub reverse: bool,
    /// What an effect placed before it had this control plays, when that is
    /// not the default: an old project keeps the look it was made with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unset: Option<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scale: Vec<Target>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub set: Vec<Target>,
    /// The keyframe property it keys under, named when the recipe is read.
    #[serde(skip)]
    pub keyframe: String,
}

impl Control {
    /// Whether the control can be keyed. A speed control cannot: it
    /// multiplies the effect's own time, so a key on it would jump the
    /// effect back and forth rather than speed it up. Nor can a colour:
    /// between two colours packed as whole numbers a key would pass
    /// through unrelated ones. Nor a switch: it has nothing between.
    #[must_use]
    pub fn keyable(&self) -> bool {
        !self.speed && !matches!(self.unit, ControlUnit::Colour | ControlUnit::Switch)
    }

    /// `value` kept inside this control's range; the default when it is
    /// not a number.
    #[must_use]
    pub fn clamp(&self, value: f32) -> f32 {
        if !value.is_finite() {
            return self.default;
        }
        let value = value.clamp(self.min, self.max);
        // A colour is a whole number; one between is no colour. A switch is
        // off or on.
        if matches!(self.unit, ControlUnit::Colour | ControlUnit::Switch) {
            value.round()
        } else {
            value
        }
    }

    /// What `value` of this control sets the parameter `name` to: the value
    /// itself, or a colour's own channel. `None` leaves what the recipe
    /// writes: a colour at its default, where each pass has its own shade.
    pub(crate) fn sets(&self, name: &str, value: f32) -> Option<f32> {
        if self.unit != ControlUnit::Colour {
            return Some(value);
        }
        let Some(shift) = channel_shift(name) else {
            return Some(value);
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let packed = value as u32;
        #[allow(clippy::cast_precision_loss)]
        let channel = ((packed >> shift) & 0xff) as f32 / 255.0;
        (value != self.default).then_some(channel)
    }

    /// The first recipe format that may hold this control.
    fn since(&self, passes: &[Pass]) -> u32 {
        let targets = || self.scale.iter().chain(&self.set);
        let colour = self.unit == ControlUnit::Colour;
        let channels = colour && targets().any(|Target(_, name)| channel_shift(name).is_some());
        let named = targets()
            .filter_map(|Target(pass, name)| Some(param_since(passes.get(*pass)?.block, name)))
            .max()
            .unwrap_or(1);
        if channels || self.reverse || self.unset.is_some() || self.unit == ControlUnit::Switch {
            SWITCH_VERSION
        } else if colour {
            COPIES_VERSION.max(named)
        } else {
            named
        }
    }
}

/// How far down a packed colour the channel a parameter names sits; `None`
/// for one that is no channel, or that takes the whole colour.
fn channel_shift(name: &str) -> Option<u32> {
    match name {
        "red" | "red2" => Some(16),
        "green" | "green2" => Some(8),
        "blue" | "blue2" => Some(0),
        _ => None,
    }
}

/// The first recipe format that may name `block`'s parameter `name`, when
/// it came after the block did.
fn param_since(block: Block, name: &str) -> u32 {
    match (block, name) {
        (Block::ZoomBlur, "clear" | "fringe")
        | (Block::LightLeak | Block::Leak, "spare")
        | (Block::SubjectFlames, "red" | "green" | "blue") => SWITCH_VERSION,
        _ => 1,
    }
}

/// One pass of a recipe as written.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Pass {
    pub block: Block,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, Curve>,
    /// The name this pass's result is kept under, for a later blend.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub save: Option<String>,
    /// The kept picture a [`Block::Blend`] pass lays over (none is
    /// [`ORIGINAL`]), the map a [`Block::Displace`] pass moves the
    /// picture by (none is its own noise), or the picture a
    /// [`Block::Dissolve`] uncovers (none is nothing).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub with: Option<String>,
}

impl Pass {
    /// A pass of `block` with every value at its default, keeping nothing.
    #[must_use]
    pub fn new(block: Block) -> Self {
        Self {
            block,
            params: BTreeMap::new(),
            save: None,
            with: None,
        }
    }
}

// What a written recipe leaves out: a field at the value a reader gives it.
fn is_zero(value: &u32) -> bool {
    *value == 0
}

fn is_false(value: &bool) -> bool {
    !*value
}

fn is_plain(unit: &ControlUnit) -> bool {
    *unit == ControlUnit::Plain
}

/// An effect as data.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    /// The format version, at most [`RECIPE_VERSION`].
    pub version: u32,
    /// Lowercase letters, digits and dashes.
    pub id: String,
    /// What the picker shows.
    pub name: String,
    /// The shelf category it is listed under, one of
    /// [`EFFECT_CATEGORIES`]; a recipe without one is listed under All only.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub category: String,
    /// The scene its card shows it over, one of
    /// [`crate::preview_scenes`]; empty is [`crate::DEFAULT_PREVIEW_SCENE`].
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub preview: String,
    /// The second of the effect its card's still is taken from; none is
    /// [`crate::DEFAULT_POSTER`]. A flash names the moment it is brightest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub poster: Option<f32>,
    /// The settings the inspector shows for it, at most [`MAX_CONTROLS`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub controls: Vec<Control>,
    pub passes: Vec<Pass>,
    /// A picture one of its passes saves, left for the effect after it on
    /// the same clip to read as [`LEFT`]: noise left by one effect can
    /// push or eat the picture in the next.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaves: Option<String>,
}

/// The category of the effects that follow a body: they read the subject
/// of the clip they are bound to, so the shelf lists them on their own.
pub const BODY_CATEGORY: &str = "Body";

/// The alpha a body effect's subject marks its clip's frame with where the
/// subject itself is not, so the effect lights nothing outside the frame.
/// The subject's own alpha runs from here to 1.
pub const SUBJECT_FRAME: f32 = 2.0 / 255.0;

/// The effects shelf's categories, in the order the shelf lists them.
pub const EFFECT_CATEGORIES: &[&str] = &[
    crate::merge::MINE_CATEGORY,
    "Basic",
    BODY_CATEGORY,
    "Motion",
    "Reveal",
    "Blur",
    "Glitch",
    "Retro",
    "Light",
    "Atmosphere",
    "Distort",
    "Noise",
];

/// Whether `steps` read the subject of the clip they are bound to: a
/// subject block, or a blend that lays its picture by the subject.
#[must_use]
pub fn steps_read_subject(steps: &[Step]) -> bool {
    steps.iter().any(Step::reads_subject)
}

/// One block with every value worked out for one moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step {
    pub block: Block,
    /// In the order of [`Block::params`]; the rest are zero.
    pub values: [f32; MAX_VALUES],
    /// Where this step's result is kept: 1 to [`MAX_SAVED`].
    pub save: Option<u8>,
    /// The kept picture a blend or a displace reads: 0 is the picture as
    /// it entered the effect, 1 to [`MAX_SAVED`] one a step saved. `None`
    /// for a block that reads none, or a displace that moves by its own
    /// noise.
    pub with: Option<u8>,
}

impl Step {
    /// Whether this step reads the subject of the clip it is bound to.
    #[must_use]
    pub fn reads_subject(&self) -> bool {
        match self.block {
            Block::Blend => self.values[0] > BLEND_PLAIN_MODES + 0.5,
            block => block.reads_subject(),
        }
    }

    /// Whether the step is worked in the pixels of the picture it is drawn
    /// on, so that on a picture with more pixels it looks another way: a
    /// grain one pixel a grain is finer and fainter, an outline found one
    /// pixel around is thinner and weaker. Every other block is sized in
    /// shares of the frame, or works one pixel at a time, and looks the
    /// same at any size but for edges a pixel soft, and for lines, dots
    /// and scratches drawn a pixel wide where they would be thinner. A
    /// step that leaves the picture as it is counts nothing. Every block
    /// is named, so a new one has to say which it is.
    #[must_use]
    pub fn works_in_pixels(&self) -> bool {
        match self.block {
            // A grain a pixel.
            Block::Noise => self.values[0] != 0.0,
            // Outlines found a pixel around.
            Block::Edges => self.values[0] != 0.0 || self.values[1] != 0.0,
            // Its seventh kind shows the picture by grains three pixels
            // wide, until all of it shows.
            Block::Reveal => {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let kind = (self.values[1] + 0.5).max(0.0) as u32;
                kind == REVEAL_GRAINS && self.values[0] < 1.0
            }
            // Drawn round a subject by steps a pixel long, and not measured
            // at another size.
            Block::SubjectOutline
            | Block::SubjectAura
            | Block::SubjectFlames
            | Block::SubjectSparks
            | Block::SubjectEcho
            | Block::SubjectWaves
            | Block::SubjectTrace
            | Block::SubjectDust => true,
            Block::Dust
            | Block::Transform
            | Block::RgbSplit
            | Block::Slices
            | Block::Blur
            | Block::Grade
            | Block::Flash
            | Block::Vignette
            | Block::Scanlines
            | Block::Mirror
            | Block::Pixelate
            | Block::Invert
            | Block::ZoomBlur
            | Block::MotionBlur
            | Block::Swirl
            | Block::Ripple
            | Block::Bulge
            | Block::Glow
            | Block::LightLeak
            | Block::Hue
            | Block::Tile
            | Block::Posterize
            | Block::GradientMap
            | Block::Grid
            | Block::Spotlight
            | Block::Stretch
            | Block::Kaleido
            | Block::Fringe
            | Block::Halftone
            | Block::Prints
            | Block::Blocks
            | Block::Rays
            | Block::Focus
            | Block::Place
            | Block::Blend
            | Block::Leak
            | Block::Burn
            | Block::Bokeh
            | Block::Flare
            | Block::Motes
            | Block::Embers
            | Block::Snow
            | Block::Rain
            | Block::Sparks
            | Block::Fog
            | Block::Smoke
            | Block::FilmGrain
            | Block::FilmDamage
            | Block::Grime
            | Block::Flicker
            | Block::Tape
            | Block::BandTear
            | Block::Paper
            | Block::Crumple
            | Block::BurnAway
            | Block::Fractal
            | Block::Displace
            | Block::Dissolve
            | Block::Polar
            | Block::Offset
            | Block::Pattern
            | Block::Emitter
            | Block::SpectralZoom
            | Block::LightPanels
            | Block::StripFocus
            | Block::ScanOut
            | Block::Quarters
            | Block::StreakTear
            | Block::FilmEnd
            | Block::EchoFrames
            | Block::SlantSplit
            | Block::Filament
            | Block::FilmGate => false,
        }
    }

    /// A step of `block` with `values` that keeps and reads nothing.
    #[must_use]
    pub const fn new(block: Block, values: [f32; MAX_VALUES]) -> Self {
        Self {
            block,
            values,
            save: None,
            with: None,
        }
    }
}

/// Why a recipe was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecipeError {
    /// Larger than [`MAX_RECIPE_BYTES`].
    TooLarge,
    /// Written for a newer app: update to use it.
    Newer(u32),
    /// Not JSON, or not a recipe's shape.
    Shape(String),
    /// The id or name is empty, too long, or has other characters.
    Name,
    /// No passes, or more than [`MAX_PASSES`].
    Passes,
    /// A pass names a parameter its block does not have.
    UnknownParam { block: Block, name: String },
    /// A value, or a value a curve reaches, is outside the parameter's range.
    Range { block: Block, name: String },
    /// A curve's own numbers are unusable: no keys, too many, keys out of
    /// order, or a period or rate that is not positive.
    Curve { block: Block, name: String },
    /// A control is unusable: a bad or repeated id, a range that does not
    /// hold its default, a speed that can reach zero, a target that names
    /// no pass or parameter, or more than [`MAX_CONTROLS`] of them.
    Control(String),
    /// A kept picture is misused: a name read before it is saved, a name
    /// that is not a name, more than [`MAX_SAVED`] of them, or a picture
    /// read by a block that reads none. Says which.
    Picture(String),
}

impl fmt::Display for RecipeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge => write!(
                formatter,
                "the recipe is larger than {MAX_RECIPE_BYTES} bytes"
            ),
            Self::Newer(version) => {
                write!(
                    formatter,
                    "the recipe needs format {version}; update the app"
                )
            }
            Self::Shape(reason) => write!(formatter, "not a recipe: {reason}"),
            Self::Name => write!(formatter, "the recipe's id or name is not usable"),
            Self::Passes => write!(formatter, "a recipe has 1 to {MAX_PASSES} passes"),
            Self::UnknownParam { block, name } => {
                write!(formatter, "{block:?} has no parameter {name}")
            }
            Self::Range { block, name } => {
                write!(formatter, "{block:?} {name} goes outside its range")
            }
            Self::Curve { block, name } => write!(formatter, "{block:?} {name} has a broken curve"),
            Self::Control(id) => write!(formatter, "the control {id} is not usable"),
            Self::Picture(reason) => write!(formatter, "a kept picture is misused: {reason}"),
        }
    }
}

impl std::error::Error for RecipeError {}

impl Recipe {
    /// Read and check a recipe.
    pub fn read(bytes: &[u8]) -> Result<Self, RecipeError> {
        if bytes.len() > MAX_RECIPE_BYTES {
            return Err(RecipeError::TooLarge);
        }
        // The version first: a newer recipe may use blocks this app cannot
        // name, and that should read as "update", not as a broken file.
        #[derive(Deserialize)]
        struct Version {
            version: u32,
        }
        let Version { version } =
            serde_json::from_slice(bytes).map_err(|error| RecipeError::Shape(error.to_string()))?;
        if version > RECIPE_VERSION {
            return Err(RecipeError::Newer(version));
        }
        let recipe: Self =
            serde_json::from_slice(bytes).map_err(|error| RecipeError::Shape(error.to_string()))?;
        recipe.checked()
    }

    /// A recipe built in memory, checked as [`Self::read`] checks a file,
    /// with each control's keyframe property named.
    pub fn checked(mut self) -> Result<Self, RecipeError> {
        self.check()?;
        for control in &mut self.controls {
            control.keyframe = cutlass_model::effect_control_key(&control.id);
        }
        Ok(self)
    }

    /// The recipe as the JSON [`Self::read`] reads back to the same recipe.
    /// It names the lowest version that can hold it, and leaves out every
    /// field at the value a reader gives it. A recipe that would not read
    /// back is refused and nothing is written.
    pub fn to_json(&self) -> Result<String, RecipeError> {
        let mut written = self.clone();
        written.version = self.least_version();
        written.check()?;
        to_json(&written)
    }

    fn check(&self) -> Result<(), RecipeError> {
        let id_ok = !self.id.is_empty()
            && self.id.len() <= 64
            && self
                .id
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-');
        let name_ok = !self.name.trim().is_empty() && self.name.chars().count() <= 64;
        if self.version == 0 {
            return Err(RecipeError::Shape("version 0".to_owned()));
        }
        if !id_ok || !name_ok {
            return Err(RecipeError::Name);
        }
        if !self.preview.is_empty() && crate::preview_scene(&self.preview).is_none() {
            return Err(RecipeError::Shape(format!(
                "no preview scene {}",
                self.preview
            )));
        }
        if self
            .poster
            .is_some_and(|poster| !poster.is_finite() || !(0.0..=60.0).contains(&poster))
        {
            return Err(RecipeError::Shape(
                "a poster time from 0 to 60 s".to_owned(),
            ));
        }
        if self.passes.is_empty() || self.passes.len() > MAX_PASSES {
            return Err(RecipeError::Passes);
        }
        self.check_controls()?;
        check_passes(&self.passes)?;
        if let Some(name) = self.leaves.as_deref()
            && !self
                .passes
                .iter()
                .any(|pass| pass.save.as_deref() == Some(name))
        {
            return Err(RecipeError::Picture(format!(
                "it leaves {name}, which no pass saves"
            )));
        }
        check_version(self.version, self.least_version())
    }

    /// Whether this recipe reads the subject of the clip it is bound to,
    /// as a body effect does: a subject block, or a blend laid on or off
    /// the subject.
    #[must_use]
    pub fn reads_subject(&self) -> bool {
        self.passes.iter().any(|pass| {
            pass.block.reads_subject()
                || (pass.block == Block::Blend
                    && pass
                        .params
                        .get("mode")
                        .is_some_and(|mode| mode.at(0.0) > BLEND_PLAIN_MODES + 0.5))
        })
    }

    /// The lowest format version that can hold this recipe: what a file of
    /// it names, so an app from before a field reads "update" and not a
    /// broken file.
    #[must_use]
    pub fn least_version(&self) -> u32 {
        let leaves = if self.leaves.is_some() {
            NOISE_VERSION
        } else {
            1
        };
        let controls = self
            .controls
            .iter()
            .map(|control| control.since(&self.passes))
            .max()
            .unwrap_or(1);
        least_version(self.passes.iter().flat_map(|pass| pass.params.values()))
            .max(passes_version(&self.passes))
            .max(leaves)
            .max(controls)
    }

    /// The slot the picture it leaves is kept in, as [`Step::save`] counts
    /// them, when it leaves one.
    #[must_use]
    pub fn leaves_slot(&self) -> Option<u8> {
        let name = self.leaves.as_deref()?;
        let mut kept = Kept::default();
        for pass in &self.passes {
            kept.pass(pass);
        }
        kept.slot(name)
    }

    /// The places of the passes that read [`LEFT`].
    #[must_use]
    pub fn reads_left(&self) -> Vec<usize> {
        self.passes
            .iter()
            .enumerate()
            .filter(|(_, pass)| pass.with.as_deref() == Some(LEFT))
            .map(|(index, _)| index)
            .collect()
    }

    fn check_controls(&self) -> Result<(), RecipeError> {
        if self.controls.len() > MAX_CONTROLS {
            return Err(RecipeError::Control(String::new()));
        }
        for (index, control) in self.controls.iter().enumerate() {
            let refuse = || Err(RecipeError::Control(control.id.clone()));
            let id_ok = !control.id.is_empty()
                && control.id.len() <= 32
                && control
                    .id
                    .bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_');
            let repeated = self.controls[..index]
                .iter()
                .any(|other| other.id == control.id);
            let numbers = [control.default, control.min, control.max];
            let range_ok = numbers.iter().all(|value| value.is_finite())
                && control.min <= control.default
                && control.default <= control.max;
            // Before anything is held inside the range: that needs one.
            if !range_ok {
                return refuse();
            }
            let name_ok = !control.name.trim().is_empty() && control.name.chars().count() <= 32;
            // A colour is a whole number from black to white, and only
            // ever set: scaled, it would be another colour.
            let colour_ok = control.unit != ControlUnit::Colour
                || (control.min >= 0.0
                    && control.max <= PACKED_WHITE
                    && control.default.fract() == 0.0
                    && control.scale.is_empty()
                    && !control.speed);
            // A switch is 0 or 1. One that plays the recipe backwards does
            // only that, and needs keys that read the same from the end.
            let switch_ok = control.unit != ControlUnit::Switch
                || (control.min == 0.0 && control.max == 1.0 && control.default.fract() == 0.0);
            let reverse_ok = !control.reverse
                || (control.unit == ControlUnit::Switch
                    && !control.speed
                    && control.scale.is_empty()
                    && control.set.is_empty()
                    && reversible(&self.passes));
            let unset_ok = control
                .unset
                .is_none_or(|value| value.is_finite() && control.clamp(value) == value);
            if !id_ok
                || !switch_ok
                || !reverse_ok
                || !unset_ok
                || repeated
                || !name_ok
                || !colour_ok
                || (control.speed && control.min <= 0.0)
            {
                return refuse();
            }
            for Target(pass, name) in control.scale.iter().chain(&control.set) {
                let known = self
                    .passes
                    .get(*pass)
                    .is_some_and(|pass| pass.block.params().iter().any(|param| param.name == name));
                if !known {
                    return refuse();
                }
            }
        }
        Ok(())
    }

    /// Every control at its default.
    #[must_use]
    pub fn default_controls(&self) -> BTreeMap<String, f32> {
        self.controls
            .iter()
            .map(|control| (control.id.clone(), control.default))
            .collect()
    }

    /// The id stored on a draft's effect material.
    #[must_use]
    pub fn effect_id(&self) -> String {
        format!("{RECIPE_PREFIX}{}", self.id)
    }

    /// The scene its card shows it over.
    #[must_use]
    pub fn preview_scene(&self) -> &str {
        if self.preview.is_empty() {
            crate::DEFAULT_PREVIEW_SCENE
        } else {
            &self.preview
        }
    }

    /// The moment of the effect its card's still shows.
    #[must_use]
    pub fn poster_time(&self) -> Micros {
        let seconds = self.poster.unwrap_or(crate::DEFAULT_POSTER);
        Micros((f64::from(seconds) * 1_000_000.0).round() as i64)
    }

    /// Every pass with its values at `time` from the effect's start. A time
    /// before the start is the start.
    #[must_use]
    pub fn steps_at(&self, time: Micros) -> Vec<Step> {
        self.steps_with(time, &BTreeMap::new())
    }

    /// Every pass at `time` with the controls set to `controls`, by id. A
    /// control left out is at its default, and a value past its range is
    /// kept to it; each parameter stays in its own range.
    #[must_use]
    pub fn steps_with(&self, time: Micros, controls: &BTreeMap<String, f32>) -> Vec<Step> {
        let speed: f64 = self
            .controls
            .iter()
            .filter(|control| control.speed)
            .map(|control| f64::from(control_value(control, controls)))
            .product();
        // Seconds as f64 first: a long timeline keeps its fraction.
        let seconds = (time.0.max(0) as f64 / 1_000_000.0 * speed) as f32;
        self.steps_in(seconds, controls)
    }

    /// How long the recipe's keyed animation runs on its own clock, in
    /// seconds at speed 1: until the last key at which any keyed value
    /// still changes, and no further than a repeating curve's period.
    /// With nothing keyed, one swell of its longest wave: a pulse fitted to
    /// its clip rises and falls once over it, so a short clip plays the
    /// whole hit. `None` when nothing is keyed or waves: an effect that
    /// holds, jitters or drifts without end has no run to fit.
    #[must_use]
    pub fn run(&self) -> Option<f32> {
        self.keyed_run().or_else(|| self.wave_run())
    }

    /// The longest wave's period, for [`Self::run`].
    fn wave_run(&self) -> Option<f32> {
        self.passes
            .iter()
            .flat_map(|pass| pass.params.values())
            .filter_map(|curve| match curve {
                Curve::Wave { wave } if wave.period > 0.0 && wave.from != wave.to => {
                    Some(wave.period)
                }
                _ => None,
            })
            .reduce(f32::max)
    }

    /// The keyed part of [`Self::run`].
    fn keyed_run(&self) -> Option<f32> {
        keyed_run(&self.passes)
    }

    /// The moment the keyed values are read at when the recipe's own clock
    /// is at `seconds`: counted back from the end of the run while a
    /// control plays it backwards.
    fn keyed_seconds(&self, seconds: f32, controls: &BTreeMap<String, f32>) -> f32 {
        let backwards = self
            .controls
            .iter()
            .any(|control| control.reverse && control_value(control, controls) > 0.5);
        match self.keyed_run() {
            Some(run) if backwards => (run - seconds).max(0.0),
            _ => seconds,
        }
    }

    /// Every pass at `time` from the start of an effect clip `length`
    /// long, with the recipe's keyed [`Self::run`] stretched or squeezed
    /// to the clip's length: it starts at the clip's start and ends at its
    /// end whatever the clip's length, and the speed controls are set
    /// aside. A recipe with no run, or a clip with no length, plays on its
    /// own clock as [`Self::steps_with`] plays it.
    #[must_use]
    pub fn steps_fitted(
        &self,
        time: Micros,
        length: Micros,
        controls: &BTreeMap<String, f32>,
    ) -> Vec<Step> {
        let Some(run) = self.run().filter(|_| length.0 > 0) else {
            return self.steps_with(time, controls);
        };
        let share = time.0.clamp(0, length.0) as f64 / length.0 as f64;
        self.steps_in((share * f64::from(run)) as f32, controls)
    }

    /// Every pass at `seconds` on the recipe's own clock, the speed
    /// already counted, with the controls set to `controls`.
    fn steps_in(&self, seconds: f32, controls: &BTreeMap<String, f32>) -> Vec<Step> {
        let value_of = |control: &Control| control_value(control, controls);
        let keyed = self.keyed_seconds(seconds, controls);
        let mut kept = Kept::default();
        self.passes
            .iter()
            .enumerate()
            .map(|(index, pass)| {
                let mut values = [0.0; MAX_VALUES];
                for (slot, param) in values.iter_mut().zip(pass.block.params()) {
                    let mut value =
                        pass.params
                            .get(param.name)
                            .map_or(param.default, |curve| match curve {
                                Curve::Keys { .. } => curve.at(keyed),
                                curve => curve.at(seconds),
                            });
                    let aims = |targets: &[Target]| {
                        targets
                            .iter()
                            .any(|Target(pass, name)| *pass == index && name == param.name)
                    };
                    for control in &self.controls {
                        if aims(&control.scale) {
                            value *= value_of(control);
                        }
                        if aims(&control.set)
                            && let Some(set) = control.sets(param.name, value_of(control))
                        {
                            value = set;
                        }
                    }
                    *slot = value.clamp(param.min, param.max);
                }
                let (save, with) = kept.pass(pass);
                Step {
                    block: pass.block,
                    values,
                    save,
                    with,
                }
            })
            .collect()
    }
}

/// How long the keyed values of `passes` change for, in seconds, as
/// [`Recipe::run`] counts it.
pub(crate) fn keyed_run(passes: &[Pass]) -> Option<f32> {
    let mut run: Option<f32> = None;
    for curve in passes.iter().flat_map(|pass| pass.params.values()) {
        let Curve::Keys { keys, repeat, .. } = curve else {
            continue;
        };
        let changes = keys
            .windows(2)
            .filter(|pair| pair[0][1] != pair[1][1])
            .map(|pair| pair[1][0])
            .fold(0.0_f32, f32::max);
        let ends = repeat.map_or(changes, |period| changes.min(period));
        if ends > 0.0 {
            run = Some(run.map_or(ends, |run| run.max(ends)));
        }
    }
    run
}

/// Whether `passes` have a run, and one that [`backwards`] can write out:
/// no loop, and no ease that has no mirror image.
fn reversible(passes: &[Pass]) -> bool {
    let plain = passes
        .iter()
        .flat_map(|pass| pass.params.values())
        .all(|curve| match curve {
            Curve::Keys { repeat, ease, .. } => {
                repeat.is_none() && ease.iter().all(|ease| mirrored(*ease).is_some())
            }
            _ => true,
        });
    plain && keyed_run(passes).is_some()
}

/// The ease that crosses a gap as `ease` does when it is run backwards.
fn mirrored(ease: Ease) -> Option<Ease> {
    match ease {
        Ease::Linear | Ease::InOut => Some(ease),
        Ease::In => Some(Ease::Out),
        Ease::Out => Some(Ease::In),
        Ease::Hold | Ease::Overshoot | Ease::Bounce | Ease::Spring => None,
    }
}

/// `curve` as it runs when a `run` seconds long recipe plays backwards;
/// only its keys turn round.
pub(crate) fn backwards(curve: &Curve, run: f32) -> Curve {
    let Curve::Keys { keys, repeat, ease } = curve else {
        return curve.clone();
    };
    let gaps = keys.len().saturating_sub(1);
    let ease: Vec<Ease> = if ease.is_empty() {
        Vec::new()
    } else {
        (0..gaps)
            .rev()
            .map(|gap| mirrored(gap_ease(ease, gap)).unwrap_or_default())
            .collect()
    };
    Curve::Keys {
        keys: keys
            .iter()
            .rev()
            .map(|[time, value]| [(run - time).max(0.0), *value])
            .collect(),
        repeat: *repeat,
        ease,
    }
}

/// `control`'s value in `controls`, kept to its range; its default when
/// it is left out.
fn control_value(control: &Control, controls: &BTreeMap<String, f32>) -> f32 {
    control.clamp(
        controls
            .get(&control.id)
            .copied()
            .unwrap_or(control.default),
    )
}

pub(crate) fn check_curve(block: Block, param: &Param, curve: &Curve) -> Result<(), RecipeError> {
    let range = |value: f32| {
        if value.is_finite() && value >= param.min && value <= param.max {
            Ok(())
        } else {
            Err(RecipeError::Range {
                block,
                name: param.name.to_owned(),
            })
        }
    };
    let broken = || RecipeError::Curve {
        block,
        name: param.name.to_owned(),
    };
    let positive = |value: f32| value.is_finite() && value > 0.0;
    match curve {
        Curve::Constant(value) => range(*value),
        Curve::Keys { keys, repeat, ease } => {
            if keys.is_empty() || keys.len() > MAX_KEYS {
                return Err(broken());
            }
            if repeat.is_some_and(|repeat| !positive(repeat)) {
                return Err(broken());
            }
            // One ease for each gap at most; a longer list names an ease
            // for a gap that is not there.
            if ease.len() > keys.len().saturating_sub(1) {
                return Err(broken());
            }
            let mut last = 0.0;
            for [time, value] in keys {
                if !time.is_finite() || *time < last {
                    return Err(broken());
                }
                last = *time;
                range(*value)?;
            }
            // An overshoot or a spring leaves the span between its two
            // keys, so the furthest it goes is checked as well.
            for (gap, pair) in keys.windows(2).enumerate() {
                let (from, to) = (pair[0][1], pair[1][1]);
                let (least, most) = gap_ease(ease, gap).reach();
                range(from + (to - from) * least)?;
                range(from + (to - from) * most)?;
            }
            Ok(())
        }
        Curve::Wave { wave } => {
            if !positive(wave.period) {
                return Err(broken());
            }
            range(wave.from)?;
            range(wave.to)
        }
        Curve::Jitter { jitter } => {
            if !positive(jitter.rate) || jitter.rate > MAX_JITTER_RATE {
                return Err(broken());
            }
            range(jitter.from)?;
            range(jitter.to)
        }
        // Where it starts is checked; where it goes is held to the range
        // when the value is worked out, since a clock has no end.
        Curve::Clock { clock } => {
            if !clock.rate.is_finite() || clock.rate == 0.0 {
                return Err(broken());
            }
            range(clock.from)
        }
    }
}

/// `recipe` as indented JSON with a newline at the end, no larger than a
/// reader takes.
pub(crate) fn to_json<T: Serialize>(recipe: &T) -> Result<String, RecipeError> {
    let mut json = serde_json::to_string_pretty(recipe)
        .map_err(|error| RecipeError::Shape(error.to_string()))?;
    json.push('\n');
    if json.len() > MAX_RECIPE_BYTES {
        return Err(RecipeError::TooLarge);
    }
    Ok(json)
}

/// The lowest format version that can hold `curves`.
pub(crate) fn least_version<'a>(curves: impl IntoIterator<Item = &'a Curve>) -> u32 {
    curves
        .into_iter()
        .map(|curve| match curve {
            Curve::Clock { .. } => CLOCK_VERSION,
            Curve::Keys { ease, .. } if !ease.is_empty() => EASE_VERSION,
            _ => 1,
        })
        .max()
        .unwrap_or(1)
}

/// The lowest format version that can hold `passes`: their blocks and
/// their kept pictures.
pub(crate) fn passes_version<'a>(passes: impl IntoIterator<Item = &'a Pass>) -> u32 {
    passes
        .into_iter()
        .map(|pass| {
            let kept = pass.block == Block::Blend || pass.save.is_some() || pass.with.is_some();
            let left = if pass.with.as_deref() == Some(LEFT) {
                NOISE_VERSION
            } else {
                1
            };
            let named = pass
                .params
                .keys()
                .map(|name| param_since(pass.block, name))
                .max()
                .unwrap_or(1);
            pass.block
                .since()
                .max(named)
                .max(if kept { PICTURE_VERSION } else { 1 })
                .max(left)
        })
        .max()
        .unwrap_or(1)
}

/// The names a list of passes has saved, in the order first saved: the
/// slot a name is kept in is its place here, plus one.
#[derive(Default)]
struct Kept<'a> {
    names: Vec<&'a str>,
}

impl<'a> Kept<'a> {
    /// `pass`'s slots, the one it saves to and the one it reads, as
    /// [`Step::save`] and [`Step::with`], once its names are checked by
    /// [`Self::check`].
    fn pass(&mut self, pass: &'a Pass) -> (Option<u8>, Option<u8>) {
        // The map left by the effect before is joined in by
        // [`crate::join_effects`]; alone, a pass reads as if it named none.
        let named = pass
            .with
            .as_deref()
            .filter(|name| *name != LEFT)
            .and_then(|name| self.slot(name));
        let with = match pass.block {
            Block::Blend => Some(named.unwrap_or(0)),
            block if block.reads_picture() => named,
            _ => None,
        };
        let save = pass.save.as_deref().map(|name| {
            if !self.names.contains(&name) {
                self.names.push(name);
            }
            self.slot(name).unwrap_or(0)
        });
        (save, with)
    }

    /// The slot `name` is kept in: 0 for [`ORIGINAL`].
    fn slot(&self, name: &str) -> Option<u8> {
        if name == ORIGINAL {
            return Some(0);
        }
        let index = self.names.iter().position(|kept| *kept == name)?;
        u8::try_from(index + 1).ok()
    }

    /// Refuse `pass` if it reads a picture not yet kept, reads one without
    /// being a blend, or saves under a bad or a fourth name.
    fn check(&mut self, pass: &'a Pass) -> Result<(), RecipeError> {
        let refuse = |reason: String| Err(RecipeError::Picture(reason));
        if let Some(with) = pass.with.as_deref() {
            if !pass.block.reads_picture() {
                return refuse(format!("{:?} does not read a picture", pass.block));
            }
            if with != LEFT && self.slot(with).is_none() {
                return refuse(format!("{with} is read before it is saved"));
            }
        }
        if let Some(name) = pass.save.as_deref() {
            if !picture_name_ok(name) {
                return refuse(format!("{name:?} is not a picture name"));
            }
            if !self.names.contains(&name) {
                if self.names.len() == MAX_SAVED {
                    return refuse(format!("more than {MAX_SAVED} names"));
                }
                self.names.push(name);
            }
        }
        Ok(())
    }
}

/// A name a picture is saved under: a lowercase letter, then up to 15
/// more of lowercase letters, digits and underscores, and not
/// [`ORIGINAL`], which is always kept.
fn picture_name_ok(name: &str) -> bool {
    name.len() <= 16
        && name != ORIGINAL
        && name != LEFT
        && name
            .bytes()
            .next()
            .is_some_and(|byte| byte.is_ascii_lowercase())
        && name
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
}

/// A recipe that names `version` may use what `least` first had.
pub(crate) fn check_version(version: u32, least: u32) -> Result<(), RecipeError> {
    if version < least {
        return Err(RecipeError::Shape(format!(
            "version {version} names what version {least} added"
        )));
    }
    Ok(())
}

/// Every parameter of `passes` is one its block has, inside its range.
pub(crate) fn check_passes(passes: &[Pass]) -> Result<(), RecipeError> {
    let mut kept = Kept::default();
    for pass in passes {
        kept.check(pass)?;
        for (name, curve) in &pass.params {
            let Some(param) = pass.block.params().iter().find(|p| p.name == name) else {
                return Err(RecipeError::UnknownParam {
                    block: pass.block,
                    name: name.clone(),
                });
            };
            check_curve(pass.block, param, curve)?;
        }
    }
    Ok(())
}

impl Curve {
    /// The value at `seconds` from the effect's start. A transition's
    /// curve takes its progress, 0 to 1, in place of seconds.
    #[must_use]
    pub fn at(&self, seconds: f32) -> f32 {
        match self {
            Self::Constant(value) => *value,
            Self::Keys { keys, repeat, ease } => {
                let time = repeat.map_or(seconds, |repeat| seconds.rem_euclid(repeat));
                along(keys, ease, time)
            }
            Self::Wave { wave } => {
                let turn = (seconds / wave.period).fract();
                let rise = 0.5 - 0.5 * (turn * std::f32::consts::TAU).cos();
                wave.from + (wave.to - wave.from) * rise
            }
            Self::Jitter { jitter } => {
                let step = (seconds * jitter.rate).floor() as u64;
                let unit = unit_hash(u64::from(jitter.seed), step);
                jitter.from + (jitter.to - jitter.from) * unit
            }
            Self::Clock { clock } => clock.from + seconds * clock.rate,
        }
    }
}

/// The ease of the gap after key `gap`: the one named for it, or the last
/// one named, or a straight line when none is.
#[must_use]
pub fn gap_ease(ease: &[Ease], gap: usize) -> Ease {
    ease.get(gap)
        .or_else(|| ease.last())
        .copied()
        .unwrap_or_default()
}

fn along(keys: &[[f32; 2]], ease: &[Ease], time: f32) -> f32 {
    let Some(first) = keys.first() else {
        return 0.0;
    };
    if time <= first[0] {
        return first[1];
    }
    for (gap, pair) in keys.windows(2).enumerate() {
        let ([t0, v0], [t1, v1]) = (pair[0], pair[1]);
        if time <= t1 {
            if t1 <= t0 {
                return v1;
            }
            let across = gap_ease(ease, gap).at((time - t0) / (t1 - t0));
            return v0 + (v1 - v0) * across;
        }
    }
    keys.last().map_or(0.0, |last| last[1])
}

/// A number in `[0, 1)` from a seed and a step, the same on every machine.
fn unit_hash(seed: u64, step: u64) -> f32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(step);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    // The top 24 bits fit an f32 exactly.
    (x >> 40) as f32 / (1u64 << 24) as f32
}

const BUNDLED_FILES: [&str; 294] = [
    include_str!("../recipes/vignette.json"),
    include_str!("../recipes/black-white.json"),
    include_str!("../recipes/vivid.json"),
    include_str!("../recipes/fade-in.json"),
    include_str!("../recipes/invert.json"),
    include_str!("../recipes/duotone.json"),
    include_str!("../recipes/tint.json"),
    include_str!("../recipes/golden-duotone.json"),
    include_str!("../recipes/ocean-duotone.json"),
    include_str!("../recipes/warm.json"),
    include_str!("../recipes/cool.json"),
    include_str!("../recipes/noir.json"),
    include_str!("../recipes/matte.json"),
    include_str!("../recipes/teal-orange.json"),
    include_str!("../recipes/pastel.json"),
    include_str!("../recipes/cinematic.json"),
    include_str!("../recipes/bright.json"),
    include_str!("../recipes/moody.json"),
    include_str!("../recipes/white-in.json"),
    include_str!("../recipes/pink-duotone.json"),
    include_str!("../recipes/lime-duotone.json"),
    include_str!("../recipes/muted.json"),
    include_str!("../recipes/punchy.json"),
    include_str!("../recipes/shake.json"),
    include_str!("../recipes/zoom-pulse.json"),
    include_str!("../recipes/earthquake.json"),
    include_str!("../recipes/heartbeat.json"),
    include_str!("../recipes/slow-zoom.json"),
    include_str!("../recipes/sway.json"),
    include_str!("../recipes/float.json"),
    include_str!("../recipes/spin-in.json"),
    include_str!("../recipes/bounce.json"),
    include_str!("../recipes/whip-in.json"),
    include_str!("../recipes/whip-pan.json"),
    include_str!("../recipes/impact.json"),
    include_str!("../recipes/shockwave.json"),
    include_str!("../recipes/squeeze.json"),
    include_str!("../recipes/zoom-in.json"),
    include_str!("../recipes/zoom-out.json"),
    include_str!("../recipes/pan-left.json"),
    include_str!("../recipes/pan-right.json"),
    include_str!("../recipes/tilt-up.json"),
    include_str!("../recipes/rock.json"),
    include_str!("../recipes/jello.json"),
    include_str!("../recipes/drop-in.json"),
    include_str!("../recipes/slide-up.json"),
    include_str!("../recipes/pop-in.json"),
    include_str!("../recipes/spin.json"),
    include_str!("../recipes/wobble.json"),
    include_str!("../recipes/handheld.json"),
    include_str!("../recipes/flash-zoom.json"),
    include_str!("../recipes/tumble-in.json"),
    include_str!("../recipes/hit.json"),
    include_str!("../recipes/iris-in.json"),
    include_str!("../recipes/wipe-in.json"),
    include_str!("../recipes/diagonal-wipe.json"),
    include_str!("../recipes/blinds.json"),
    include_str!("../recipes/barn-doors.json"),
    include_str!("../recipes/split-open.json"),
    include_str!("../recipes/clock-wipe.json"),
    include_str!("../recipes/diamond.json"),
    include_str!("../recipes/checkerboard.json"),
    include_str!("../recipes/quarters.json"),
    include_str!("../recipes/dissolve.json"),
    include_str!("../recipes/wipe-down.json"),
    include_str!("../recipes/wipe-left.json"),
    include_str!("../recipes/soft-wipe.json"),
    include_str!("../recipes/shutters.json"),
    include_str!("../recipes/zoom-reveal.json"),
    include_str!("../recipes/spin-reveal.json"),
    include_str!("../recipes/pixel-reveal.json"),
    include_str!("../recipes/glitch-reveal.json"),
    include_str!("../recipes/blur-in.json"),
    include_str!("../recipes/blur.json"),
    include_str!("../recipes/rack-focus.json"),
    include_str!("../recipes/dreamy.json"),
    include_str!("../recipes/zoom-blur.json"),
    include_str!("../recipes/zoom-burst.json"),
    include_str!("../recipes/motion-blur.json"),
    include_str!("../recipes/speed-lines.json"),
    include_str!("../recipes/tilt-shift.json"),
    include_str!("../recipes/lens-blur.json"),
    include_str!("../recipes/spin-blur.json"),
    include_str!("../recipes/spectral-zoom.json"),
    include_str!("../recipes/strip-focus.json"),
    include_str!("../recipes/blur-out.json"),
    include_str!("../recipes/focus-pulse.json"),
    include_str!("../recipes/dream-zoom.json"),
    include_str!("../recipes/shake-blur.json"),
    include_str!("../recipes/spin-out.json"),
    include_str!("../recipes/soft-focus.json"),
    include_str!("../recipes/blur-flash.json"),
    include_str!("../recipes/vertical-blur.json"),
    include_str!("../recipes/frosted.json"),
    include_str!("../recipes/rgb-split.json"),
    include_str!("../recipes/glitch.json"),
    include_str!("../recipes/digital-glitch.json"),
    include_str!("../recipes/signal-loss.json"),
    include_str!("../recipes/rgb-shift.json"),
    include_str!("../recipes/invert-flicker.json"),
    include_str!("../recipes/stutter.json"),
    include_str!("../recipes/neon-edges.json"),
    include_str!("../recipes/color-glitch.json"),
    include_str!("../recipes/data-blocks.json"),
    include_str!("../recipes/datamosh.json"),
    include_str!("../recipes/corrupt.json"),
    include_str!("../recipes/bad-signal.json"),
    include_str!("../recipes/chroma-shake.json"),
    include_str!("../recipes/static.json"),
    include_str!("../recipes/interlace.json"),
    include_str!("../recipes/glitch-flash.json"),
    include_str!("../recipes/hologram.json"),
    include_str!("../recipes/pixel-glitch.json"),
    include_str!("../recipes/scan-glitch.json"),
    include_str!("../recipes/error.json"),
    include_str!("../recipes/retro-glitch.json"),
    include_str!("../recipes/wave-glitch.json"),
    include_str!("../recipes/tear.json"),
    include_str!("../recipes/vhs.json"),
    include_str!("../recipes/film-grain.json"),
    include_str!("../recipes/old-film.json"),
    include_str!("../recipes/sepia.json"),
    include_str!("../recipes/8-bit.json"),
    include_str!("../recipes/crt.json"),
    include_str!("../recipes/pop-art.json"),
    include_str!("../recipes/comic.json"),
    include_str!("../recipes/sketch.json"),
    include_str!("../recipes/tv-off.json"),
    include_str!("../recipes/scan-out.json"),
    include_str!("../recipes/tv-on.json"),
    include_str!("../recipes/thermal.json"),
    include_str!("../recipes/night-vision.json"),
    include_str!("../recipes/halftone.json"),
    include_str!("../recipes/comic-dots.json"),
    include_str!("../recipes/dusty-film.json"),
    include_str!("../recipes/film-scratches.json"),
    include_str!("../recipes/faded-film.json"),
    include_str!("../recipes/super-8.json"),
    include_str!("../recipes/film-gate.json"),
    include_str!("../recipes/newsprint.json"),
    include_str!("../recipes/pocket-game.json"),
    include_str!("../recipes/vhs-rewind.json"),
    include_str!("../recipes/retro-tv.json"),
    include_str!("../recipes/cross-process.json"),
    include_str!("../recipes/silent-film.json"),
    include_str!("../recipes/print-dots.json"),
    include_str!("../recipes/white-flash.json"),
    include_str!("../recipes/black-flash.json"),
    include_str!("../recipes/strobe.json"),
    include_str!("../recipes/flicker.json"),
    include_str!("../recipes/red-pulse.json"),
    include_str!("../recipes/exposure-flash.json"),
    include_str!("../recipes/golden-hour.json"),
    include_str!("../recipes/moonlight.json"),
    include_str!("../recipes/glow.json"),
    include_str!("../recipes/soft-glow.json"),
    include_str!("../recipes/light-leak.json"),
    include_str!("../recipes/rose-leak.json"),
    include_str!("../recipes/sun-flare.json"),
    include_str!("../recipes/color-cycle.json"),
    include_str!("../recipes/spotlight.json"),
    include_str!("../recipes/searchlight.json"),
    include_str!("../recipes/film-burn.json"),
    include_str!("../recipes/rainbow-map.json"),
    include_str!("../recipes/god-rays.json"),
    include_str!("../recipes/light-burst.json"),
    include_str!("../recipes/star-glow.json"),
    include_str!("../recipes/neon-glow.json"),
    include_str!("../recipes/flare-sweep.json"),
    include_str!("../recipes/amber-leak.json"),
    include_str!("../recipes/blue-leak.json"),
    include_str!("../recipes/dual-leak.json"),
    include_str!("../recipes/disco.json"),
    include_str!("../recipes/twinkle.json"),
    include_str!("../recipes/radiance.json"),
    include_str!("../recipes/blink.json"),
    include_str!("../recipes/mirror.json"),
    include_str!("../recipes/mirror-vertical.json"),
    include_str!("../recipes/kaleidoscope.json"),
    include_str!("../recipes/pixelate.json"),
    include_str!("../recipes/depixelate.json"),
    include_str!("../recipes/dutch-angle.json"),
    include_str!("../recipes/swirl.json"),
    include_str!("../recipes/vortex.json"),
    include_str!("../recipes/water-ripple.json"),
    include_str!("../recipes/wavy.json"),
    include_str!("../recipes/heat-haze.json"),
    include_str!("../recipes/fisheye.json"),
    include_str!("../recipes/lens.json"),
    include_str!("../recipes/pinch.json"),
    include_str!("../recipes/bulge-pulse.json"),
    include_str!("../recipes/split-screen.json"),
    include_str!("../recipes/psychedelic.json"),
    include_str!("../recipes/triple-stack.json"),
    include_str!("../recipes/side-by-side.json"),
    include_str!("../recipes/six-grid.json"),
    include_str!("../recipes/nine-grid.json"),
    include_str!("../recipes/pattern.json"),
    include_str!("../recipes/echo-frames.json"),
    include_str!("../recipes/slant-split.json"),
    include_str!("../recipes/prism.json"),
    include_str!("../recipes/mandala.json"),
    include_str!("../recipes/lens-fringe.json"),
    include_str!("../recipes/photo-stack.json"),
    include_str!("../recipes/photo-drop.json"),
    include_str!("../recipes/funhouse.json"),
    include_str!("../recipes/twist.json"),
    include_str!("../recipes/liquid.json"),
    include_str!("../recipes/melt.json"),
    include_str!("../recipes/bubble.json"),
    include_str!("../recipes/daydream.json"),
    include_str!("../recipes/double-exposure.json"),
    include_str!("../recipes/ghost.json"),
    include_str!("../recipes/neon-trace.json"),
    include_str!("../recipes/watercolor.json"),
    include_str!("../recipes/film-leak.json"),
    include_str!("../recipes/leak-wash.json"),
    include_str!("../recipes/film-end.json"),
    include_str!("../recipes/light-panels.json"),
    include_str!("../recipes/burn-through.json"),
    include_str!("../recipes/bokeh-lights.json"),
    include_str!("../recipes/color-bokeh.json"),
    include_str!("../recipes/lens-flare.json"),
    include_str!("../recipes/streak-flare.json"),
    include_str!("../recipes/dust.json"),
    include_str!("../recipes/dust-beam.json"),
    include_str!("../recipes/embers.json"),
    include_str!("../recipes/snowfall.json"),
    include_str!("../recipes/blizzard.json"),
    include_str!("../recipes/rain.json"),
    include_str!("../recipes/downpour.json"),
    include_str!("../recipes/sparks.json"),
    include_str!("../recipes/particles.json"),
    include_str!("../recipes/fireworks.json"),
    include_str!("../recipes/confetti.json"),
    include_str!("../recipes/fog.json"),
    include_str!("../recipes/ground-mist.json"),
    include_str!("../recipes/smoke.json"),
    include_str!("../recipes/real-grain.json"),
    include_str!("../recipes/heavy-grain.json"),
    include_str!("../recipes/scratched-film.json"),
    include_str!("../recipes/stop-motion-grit.json"),
    include_str!("../recipes/stained-print.json"),
    include_str!("../recipes/projector.json"),
    include_str!("../recipes/worn-print.json"),
    include_str!("../recipes/tape-tracking.json"),
    include_str!("../recipes/band-tear.json"),
    include_str!("../recipes/streak-tear.json"),
    include_str!("../recipes/paper-print.json"),
    include_str!("../recipes/old-paper.json"),
    include_str!("../recipes/crumpled-paper.json"),
    include_str!("../recipes/rough-print.json"),
    include_str!("../recipes/torn-photo.json"),
    include_str!("../recipes/ink-reveal.json"),
    include_str!("../recipes/brush-reveal.json"),
    include_str!("../recipes/tear-reveal.json"),
    include_str!("../recipes/burn-out.json"),
    include_str!("../recipes/burn-from-corner.json"),
    include_str!("../recipes/neon-outline.json"),
    include_str!("../recipes/outline-trace.json"),
    include_str!("../recipes/disintegrate.json"),
    include_str!("../recipes/electric-edge.json"),
    include_str!("../recipes/wavy-flame.json"),
    include_str!("../recipes/golden-aura.json"),
    include_str!("../recipes/rainbow-aura.json"),
    include_str!("../recipes/body-fire.json"),
    include_str!("../recipes/blue-flame.json"),
    include_str!("../recipes/color-pop.json"),
    include_str!("../recipes/background-blur.json"),
    include_str!("../recipes/dark-room.json"),
    include_str!("../recipes/color-echo.json"),
    include_str!("../recipes/turbulence.json"),
    include_str!("../recipes/shimmer.json"),
    include_str!("../recipes/underwater.json"),
    include_str!("../recipes/liquid-warp.json"),
    include_str!("../recipes/frosted-glass.json"),
    include_str!("../recipes/flag-wave.json"),
    include_str!("../recipes/dream-warp.json"),
    include_str!("../recipes/tunnel.json"),
    include_str!("../recipes/little-planet.json"),
    include_str!("../recipes/fractal-clouds.json"),
    include_str!("../recipes/electric-veins.json"),
    include_str!("../recipes/caustics.json"),
    include_str!("../recipes/living-texture.json"),
    include_str!("../recipes/noise-dissolve.json"),
    include_str!("../recipes/filament-dissolve.json"),
    include_str!("../recipes/smoke-reveal.json"),
    include_str!("../recipes/burning-edge.json"),
    include_str!("../recipes/endless-scroll.json"),
    include_str!("../recipes/flow-warp.json"),
    include_str!("../recipes/focus-drop.json"),
    include_str!("../recipes/edge-rush.json"),
    include_str!("../recipes/negative-stutter.json"),
    include_str!("../recipes/color-flash.json"),
];

/// The recipes that ship in the app, in picker order.
#[must_use]
pub fn bundled() -> &'static [Recipe] {
    static RECIPES: OnceLock<Vec<Recipe>> = OnceLock::new();
    RECIPES.get_or_init(|| {
        // A test reads every file, so none is dropped here in practice.
        BUNDLED_FILES
            .iter()
            .filter_map(|file| Recipe::read(file.as_bytes()).ok())
            .collect()
    })
}

/// The bundled recipe stored under `effect_id`, such as `recipe/shake`.
#[must_use]
pub fn bundled_recipe(effect_id: &str) -> Option<&'static Recipe> {
    let id = effect_id.strip_prefix(RECIPE_PREFIX)?;
    bundled().iter().find(|recipe| recipe.id == id)
}

#[cfg(test)]
mod tests {
    use super::{
        BUNDLED_FILES, Block, COPIES_VERSION, EFFECT_CATEGORIES, LOOKS_VERSION, MAX_PASSES,
        MAX_RECIPE_BYTES, MAX_VALUES, PACKED_WHITE, RECIPE_VERSION, Recipe, RecipeError, bundled,
        bundled_recipe, unit_hash,
    };
    use cutlass_model::Micros;

    fn read(text: &str) -> Result<Recipe, RecipeError> {
        Recipe::read(text.as_bytes())
    }

    fn at(recipe: &Recipe, seconds: f64) -> Vec<f32> {
        let time = Micros((seconds * 1_000_000.0) as i64);
        recipe.steps_at(time)[0].values.to_vec()
    }

    #[test]
    fn every_bundled_recipe_reads_and_ids_are_unique() {
        assert_eq!(bundled().len(), BUNDLED_FILES.len());
        let mut ids: Vec<&str> = bundled().iter().map(|recipe| recipe.id.as_str()).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), BUNDLED_FILES.len());
        assert_eq!(
            bundled_recipe("recipe/shake").map(|recipe| recipe.name.as_str()),
            Some("Shake")
        );
        assert!(bundled_recipe("shake").is_none());
        assert!(bundled_recipe("recipe/none").is_none());
        // Every bundled effect is filed under a shelf category.
        for recipe in bundled() {
            assert!(
                EFFECT_CATEGORIES.contains(&recipe.category.as_str()),
                "{} has category {:?}",
                recipe.id,
                recipe.category
            );
        }
        // And names the scene its card shows it over.
        for recipe in bundled() {
            assert!(!recipe.preview.is_empty(), "{} names no scene", recipe.id);
        }
        // One from elsewhere may leave it out.
        let plain =
            read(r#"{"version":1,"id":"a","name":"A","passes":[{"block":"grade","params":{}}]}"#);
        assert!(plain.is_ok_and(|recipe| recipe.category.is_empty()));
    }

    #[test]
    fn every_block_fits_the_values_a_step_carries_and_its_code_is_its_place() {
        for (index, block) in Block::ALL.iter().enumerate() {
            assert!(block.params().len() <= MAX_VALUES, "{block:?}");
            assert_eq!(block.code() as usize, index, "{block:?}");
            for param in block.params() {
                assert!(
                    param.min <= param.default && param.default <= param.max,
                    "{block:?} {}",
                    param.name
                );
            }
        }
    }

    /// `colour` through the blocks of `steps` that change the light of the
    /// whole frame at once, as their shaders do; the others leave it.
    fn lit(steps: &[super::Step], mut colour: [f32; 3]) -> [f32; 3] {
        for step in steps {
            let v = step.values;
            let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            colour = match step.block {
                Block::Flash => std::array::from_fn(|i| colour[i] + (v[i + 1] - colour[i]) * v[0]),
                Block::Invert => colour.map(|c| c + (1.0 - 2.0 * c) * v[0]),
                Block::Grade => {
                    let graded = colour.map(|c| (c + v[0] - 0.5) * v[1] + 0.5);
                    graded.map(|c| luma(graded) + (c - luma(graded)) * v[2])
                }
                Block::Hue => {
                    let (sin, cos) = v[0].to_radians().sin_cos();
                    let mean = colour.iter().sum::<f32>() / 3.0;
                    std::array::from_fn(|i| {
                        let across = (colour[(i + 2) % 3] - colour[(i + 1) % 3]) * 0.57735;
                        colour[i] * cos + across * sin + mean * (1.0 - cos)
                    })
                }
                // Every other line, so half of it over the frame.
                Block::Scanlines => colour.map(|c| c * (1.0 - v[0] / 2.0)),
                _ => colour,
            }
            .map(|c| c.clamp(0.0, 1.0));
        }
        colour
    }

    /// The places in `light`, relative luminances, where it has swung by a
    /// tenth or more the other way from its last swing, the darker side
    /// under 0.8: two such swings are one flash, as WCAG 2.3.1 counts them.
    fn swings(light: &[f32]) -> Vec<usize> {
        let mut found = Vec::new();
        let (mut low, mut high) = (light[0], light[0]);
        let mut rising = None;
        for (at, now) in light.iter().copied().enumerate() {
            if rising != Some(true) {
                low = low.min(now);
                if now - low >= 0.1 && low < 0.8 {
                    (rising, high) = (Some(true), now);
                    found.push(at);
                    continue;
                }
            }
            if rising != Some(false) {
                high = high.max(now);
                if high - now >= 0.1 && now < 0.8 {
                    (rising, low) = (Some(false), now);
                    found.push(at);
                }
            }
        }
        found
    }

    /// More than three flashes in a second can trigger seizures. Every
    /// bundled effect stays within that at every speed, whatever its other
    /// controls say and whatever the picture. The effects whose light moves
    /// inside a shader are drawn and counted by the renderer's tests.
    #[test]
    fn no_bundled_effect_flashes_more_than_three_times_a_second() {
        const TICKS: i64 = 240;
        let pictures = [
            [0.0; 3],
            [0.5; 3],
            [0.8; 3],
            [1.0; 3],
            [0.86, 0.12, 0.12],
            [0.16, 0.27, 0.86],
            [0.9, 0.78, 0.16],
        ];
        let mut flashing = Vec::new();
        for recipe in bundled() {
            let speeds = recipe.controls.iter().find(|control| control.speed).map_or(
                vec![("speed", 1.0)],
                |speed| {
                    [speed.min, speed.default, speed.max]
                        .map(|value| (speed.id.as_str(), value))
                        .to_vec()
                },
            );
            // The other controls as they come, then all the way up with the
            // colours black and white in turn.
            let mut full = std::collections::BTreeMap::new();
            for (index, control) in recipe.controls.iter().enumerate() {
                let colour = control.unit == super::ControlUnit::Colour;
                let value = if colour && index % 2 == 0 {
                    control.min
                } else {
                    control.max
                };
                full.insert(control.id.clone(), value);
            }
            for (id, speed) in speeds {
                for mut controls in [std::collections::BTreeMap::new(), full.clone()] {
                    controls.insert(id.to_owned(), speed);
                    let steps: Vec<_> = (0..TICKS * 4)
                        .map(|tick| recipe.steps_with(Micros(tick * 1_000_000 / TICKS), &controls))
                        .collect();
                    for picture in pictures {
                        let light: Vec<f32> = steps
                            .iter()
                            .map(|steps| {
                                let [r, g, b] = lit(steps, picture).map(|c| {
                                    if c <= 0.04045 {
                                        c / 12.92
                                    } else {
                                        ((c + 0.055) / 1.055).powf(2.4)
                                    }
                                });
                                0.2126 * r + 0.7152 * g + 0.0722 * b
                            })
                            .collect();
                        let found = swings(&light);
                        if found.len() > 3 {
                            flashing.push(recipe.id.as_str());
                        }
                        // Any seven swings in a row, three flashes and a
                        // half, span a second, give or take a tick.
                        for run in found.windows(7) {
                            assert!(
                                run[6] - run[0] >= TICKS as usize - 1,
                                "{} at speed {speed} over {picture:?}: {run:?}",
                                recipe.id
                            );
                        }
                    }
                }
            }
        }
        for id in [
            "color-flash",
            "strobe",
            "flicker",
            "glitch-flash",
            "invert-flicker",
            "color-glitch",
            "error",
            "interlace",
            "white-flash",
            "black-flash",
            "blink",
            "negative-stutter",
        ] {
            assert!(flashing.contains(&id), "{id} no longer flashes");
        }
    }

    #[test]
    fn a_left_out_value_is_the_default_and_order_follows_the_block() {
        let recipe =
            read(r#"{"version":1,"id":"a","name":"A","passes":[{"block":"grade","params":{"saturation":0}}]}"#)
                .unwrap();
        assert_eq!(at(&recipe, 0.0)[..4], [0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn keys_interpolate_hold_and_repeat() {
        let recipe = read(
            r#"{"version":1,"id":"a","name":"A","passes":[{"block":"flash","params":{
                "amount":{"keys":[[0.5,0],[1.5,1]],"repeat":2}}}]}"#,
        )
        .unwrap();
        assert_eq!(at(&recipe, 0.0)[0], 0.0);
        assert!((at(&recipe, 1.0)[0] - 0.5).abs() < 1e-5);
        assert_eq!(at(&recipe, 1.9)[0], 1.0);
        assert!((at(&recipe, 3.0)[0] - 0.5).abs() < 1e-5);
        assert_eq!(at(&recipe, -4.0)[0], 0.0);
    }

    #[test]
    fn a_wave_starts_at_from_and_peaks_at_half_its_period() {
        let recipe = read(
            r#"{"version":1,"id":"a","name":"A","passes":[{"block":"transform","params":{
                "scale":{"wave":{"period":1,"from":1,"to":1.5}}}}]}"#,
        )
        .unwrap();
        assert!((at(&recipe, 0.0)[0] - 1.0).abs() < 1e-5);
        assert!((at(&recipe, 0.5)[0] - 1.5).abs() < 1e-5);
        assert!((at(&recipe, 1.0)[0] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn jitter_holds_within_a_step_stays_in_range_and_repeats_exactly() {
        let recipe = read(
            r#"{"version":1,"id":"a","name":"A","passes":[{"block":"transform","params":{
                "x":{"jitter":{"rate":10,"from":-0.1,"to":0.1,"seed":7}}}}]}"#,
        )
        .unwrap();
        assert_eq!(at(&recipe, 0.01)[1], at(&recipe, 0.09)[1]);
        let values: Vec<f32> = (0..200)
            .map(|step| at(&recipe, f64::from(step) * 0.1)[1])
            .collect();
        assert!(values.iter().all(|value| (-0.1..=0.1).contains(value)));
        assert!(values.windows(2).any(|pair| pair[0] != pair[1]));
        assert_eq!(at(&recipe, 3.3), at(&recipe, 3.3));
        assert!((0..10_000).all(|step| (0.0..1.0).contains(&unit_hash(3, step))));
    }

    #[test]
    fn values_outside_a_range_are_refused_even_inside_a_curve() {
        for params in [
            r#"{"scale":9}"#,
            r#"{"scale":{"keys":[[0,1],[1,5]]}}"#,
            r#"{"x":{"wave":{"period":1,"from":0,"to":2}}}"#,
            r#"{"rotate":{"jitter":{"rate":5,"from":-200,"to":0}}}"#,
        ] {
            let text = format!(
                r#"{{"version":1,"id":"a","name":"A","passes":[{{"block":"transform","params":{params}}}]}}"#
            );
            assert!(
                matches!(
                    read(&text),
                    Err(RecipeError::Range {
                        block: Block::Transform,
                        ..
                    })
                ),
                "{params}"
            );
        }
    }

    #[test]
    fn broken_curves_are_refused() {
        for params in [
            r#"{"x":{"keys":[]}}"#,
            r#"{"x":{"keys":[[1,0],[0,0]]}}"#,
            r#"{"x":{"keys":[[0,0]],"repeat":0}}"#,
            r#"{"x":{"wave":{"period":0,"from":0,"to":0}}}"#,
            r#"{"x":{"jitter":{"rate":500,"from":0,"to":0}}}"#,
            r#"{"x":{"jitter":{"rate":-1,"from":0,"to":0}}}"#,
        ] {
            let text = format!(
                r#"{{"version":1,"id":"a","name":"A","passes":[{{"block":"transform","params":{params}}}]}}"#
            );
            assert!(
                matches!(read(&text), Err(RecipeError::Curve { .. })),
                "{params}"
            );
        }
        let many: Vec<String> = (0..65).map(|key| format!("[{key},0]")).collect();
        let text = format!(
            r#"{{"version":1,"id":"a","name":"A","passes":[{{"block":"transform","params":{{"x":{{"keys":[{}]}}}}}}]}}"#,
            many.join(",")
        );
        assert!(matches!(read(&text), Err(RecipeError::Curve { .. })));
    }

    #[test]
    fn unknown_blocks_params_and_fields_are_refused() {
        assert!(matches!(
            read(r#"{"version":1,"id":"a","name":"A","passes":[{"block":"shader"}]}"#),
            Err(RecipeError::Shape(_))
        ));
        assert!(matches!(
            read(
                r#"{"version":1,"id":"a","name":"A","passes":[{"block":"blur","params":{"code":1}}]}"#
            ),
            Err(RecipeError::UnknownParam {
                block: Block::Blur,
                ..
            })
        ));
        assert!(matches!(
            read(r#"{"version":1,"id":"a","name":"A","wgsl":"x","passes":[{"block":"blur"}]}"#),
            Err(RecipeError::Shape(_))
        ));
        assert!(matches!(read("not json"), Err(RecipeError::Shape(_))));
    }

    #[test]
    fn names_pass_counts_and_size_are_checked() {
        assert_eq!(
            read(r#"{"version":1,"id":"A b","name":"A","passes":[{"block":"blur"}]}"#),
            Err(RecipeError::Name)
        );
        assert_eq!(
            read(r#"{"version":1,"id":"a","name":" ","passes":[{"block":"blur"}]}"#),
            Err(RecipeError::Name)
        );
        assert_eq!(
            read(r#"{"version":1,"id":"a","name":"A","passes":[]}"#),
            Err(RecipeError::Passes)
        );
        let passes = [r#"{"block":"blur"}"#; MAX_PASSES + 1].join(",");
        assert_eq!(
            read(&format!(
                r#"{{"version":1,"id":"a","name":"A","passes":[{passes}]}}"#
            )),
            Err(RecipeError::Passes)
        );
        let padded = format!("{}{}", " ".repeat(MAX_RECIPE_BYTES), "{}");
        assert_eq!(read(&padded), Err(RecipeError::TooLarge));
    }

    fn eased(version: u32, keys: &str, ease: &str) -> Result<Recipe, RecipeError> {
        read(&format!(
            r#"{{"version":{version},"id":"a","name":"A","passes":[{{"block":"transform","params":{{"scale":{{"keys":{keys},"ease":{ease}}}}}}}]}}"#
        ))
    }

    fn scale_at(recipe: &Recipe, seconds: f64) -> f32 {
        #[allow(clippy::cast_possible_truncation)]
        let time = Micros((seconds * 1_000_000.0).round() as i64);
        recipe.steps_at(time)[0].values[0]
    }

    #[test]
    fn an_ease_bends_the_gap_it_is_named_for_and_the_gaps_after_it() {
        let plain = eased(1, "[[0,1],[1,2],[2,1]]", "[]").unwrap();
        assert!((scale_at(&plain, 0.25) - 1.25).abs() < 1e-6);
        // Slow at the end: further along than a straight line early on.
        let out = eased(2, "[[0,1],[1,2],[2,1]]", r#"["out"]"#).unwrap();
        assert!(scale_at(&out, 0.25) > 1.5);
        // The second gap has no ease of its own, so it moves as the first.
        assert!(scale_at(&out, 1.25) < 1.5);
        // Each gap takes the ease named for it.
        let mixed = eased(2, "[[0,1],[1,2],[2,1]]", r#"["hold","linear"]"#).unwrap();
        assert!((scale_at(&mixed, 0.99) - 1.0).abs() < 1e-6);
        assert!((scale_at(&mixed, 1.5) - 1.5).abs() < 1e-6);
        // Every ease starts on the first key and ends on the second.
        for ease in super::Ease::ALL {
            assert!(ease.at(0.0).abs() < 1e-6, "{ease:?}");
            assert!((ease.at(1.0) - 1.0).abs() < 1e-6, "{ease:?}");
            assert!((ease.at(f32::NAN)).abs() < 1e-6, "{ease:?}");
            let recipe = eased(2, "[[0,1],[1,1.5]]", &format!(r#"["{}"]"#, ease.key()));
            assert!(recipe.is_ok(), "{ease:?} reads by its key");
        }
    }

    #[test]
    fn an_ease_that_passes_its_key_is_checked_against_the_range() {
        // Scale tops out at 4: a spring to 4 would pass it, so it is refused.
        assert!(matches!(
            eased(2, "[[0,1],[1,4]]", r#"["spring"]"#),
            Err(RecipeError::Range { .. })
        ));
        assert!(matches!(
            eased(2, "[[0,1],[1,4]]", r#"["overshoot"]"#),
            Err(RecipeError::Range { .. })
        ));
        // The same keys in a straight line stay inside it.
        assert!(eased(2, "[[0,1],[1,4]]", r#"["out"]"#).is_ok());
        // With room above the second key, the overshoot is drawn.
        let over = eased(2, "[[0,1],[1,2]]", r#"["overshoot"]"#).unwrap();
        let peak = (0..=100)
            .map(|step| scale_at(&over, f64::from(step) / 100.0))
            .fold(0.0_f32, f32::max);
        assert!(peak > 2.05 && peak < 2.2, "{peak}");
        let (least, most) = super::Ease::Spring.reach();
        assert!(least < 1.0 && most > 1.3, "{least} {most}");
        assert_eq!(super::Ease::Bounce.reach(), (0.0, 1.0));
    }

    #[test]
    fn an_ease_needs_version_two_and_a_gap_to_bend() {
        assert!(matches!(
            eased(1, "[[0,1],[1,2]]", r#"["out"]"#),
            Err(RecipeError::Shape(_))
        ));
        assert_eq!(eased(1, "[[0,1],[1,2]]", "[]").unwrap().least_version(), 1);
        assert_eq!(
            eased(2, "[[0,1],[1,2]]", r#"["out"]"#)
                .unwrap()
                .least_version(),
            2
        );
        // More eases than gaps, or a name the app does not have.
        assert!(matches!(
            eased(2, "[[0,1],[1,2]]", r#"["out","in"]"#),
            Err(RecipeError::Curve { .. })
        ));
        assert!(matches!(
            eased(2, "[[0,1],[1,2]]", r#"["wobble"]"#),
            Err(RecipeError::Shape(_))
        ));
    }

    #[test]
    fn body_recipes_and_only_they_read_the_subject() {
        let body: Vec<&Recipe> = bundled()
            .iter()
            .filter(|recipe| recipe.category == super::BODY_CATEGORY)
            .collect();
        assert!(body.len() >= 10, "{}", body.len());
        for recipe in bundled() {
            assert_eq!(
                recipe.reads_subject(),
                recipe.category == super::BODY_CATEGORY,
                "{}",
                recipe.id
            );
            let steps = recipe.steps_with(Micros(500_000), &std::collections::BTreeMap::new());
            assert_eq!(
                super::steps_read_subject(&steps),
                recipe.reads_subject(),
                "{}",
                recipe.id
            );
        }
    }

    #[test]
    fn every_bundled_recipe_writes_and_reads_back_the_same() {
        for recipe in bundled() {
            let json = recipe.to_json().expect("writes");
            assert!(json.len() <= MAX_RECIPE_BYTES);
            assert_eq!(&read(&json).expect("reads back"), recipe, "{}", recipe.id);
        }
    }

    #[test]
    fn a_written_recipe_names_its_least_version_and_skips_defaults() {
        let plain = read(
            r#"{"version":2,"id":"a","name":"A","passes":[{"block":"blur","params":{"radius":{"jitter":{"rate":4,"from":0,"to":0.05}}}}]}"#,
        )
        .unwrap();
        let json = plain.to_json().unwrap();
        // No ease, so an app from before eases can read it.
        assert!(json.contains("\"version\": 1"), "{json}");
        for absent in ["category", "preview", "poster", "controls", "seed", "ease"] {
            assert!(!json.contains(absent), "{absent} in {json}");
        }
        let eased = eased(2, "[[0,1],[1,2]]", r#"["out"]"#).unwrap();
        let json = eased.to_json().unwrap();
        assert!(json.contains("\"version\": 2"), "{json}");
        assert_eq!(read(&json).unwrap(), eased);
    }

    /// A version 3 recipe with `passes`, a JSON list.
    fn kept(passes: &str) -> Result<Recipe, RecipeError> {
        read(&format!(
            r#"{{"version":3,"id":"a","name":"A","passes":[{passes}]}}"#
        ))
    }

    #[test]
    fn a_pass_keeps_its_picture_by_name_and_a_blend_reads_it_back() {
        let recipe = kept(
            r#"{"block":"blur","save":"soft"},{"block":"edges","save":"lines"},
               {"block":"blend","params":{"mode":1},"with":"soft"},
               {"block":"blend","params":{"mode":2}},
               {"block":"blend","with":"lines","save":"soft"}"#,
        )
        .unwrap();
        let steps = recipe.steps_at(Micros(0));
        let slots: Vec<_> = steps.iter().map(|step| (step.save, step.with)).collect();
        assert_eq!(
            slots,
            [
                (Some(1), None),
                (Some(2), None),
                (None, Some(1)),
                // No `with` reads the picture as it entered the effect.
                (None, Some(0)),
                // Saving a name again keeps it where it was.
                (Some(1), Some(2)),
            ]
        );
        assert_eq!(steps[2].values[..2], [1.0, 1.0]);
        // A recipe that keeps nothing has nothing to say about pictures.
        let plain = read(r#"{"version":1,"id":"a","name":"A","passes":[{"block":"blur"}]}"#)
            .unwrap()
            .steps_at(Micros(0));
        assert_eq!((plain[0].save, plain[0].with), (None, None));
    }

    #[test]
    fn a_kept_picture_misused_is_refused_and_says_why() {
        let refused = |passes: &str, cause: &str| match kept(passes) {
            Err(RecipeError::Picture(reason)) => {
                assert!(reason.contains(cause), "{reason} lacks {cause}");
            }
            other => panic!("{passes}: {other:?}"),
        };
        refused(
            r#"{"block":"blend","with":"soft"},{"block":"blur","save":"soft"}"#,
            "read before it is saved",
        );
        refused(r#"{"block":"blend","with":"nowhere"}"#, "read before");
        refused(
            r#"{"block":"blur","with":"original"}"#,
            "does not read a picture",
        );
        for bad in ["original", "Soft", "1st", "", "a-b", "seventeen_letters"] {
            refused(
                &format!(r#"{{"block":"blur","save":"{bad}"}}"#),
                "not a picture name",
            );
        }
        refused(
            r#"{"block":"blur","save":"a"},{"block":"blur","save":"b"},
               {"block":"blur","save":"c"},{"block":"blur","save":"d"}"#,
            "more than 3",
        );
        // Three names, each saved twice, are three.
        assert!(
            kept(
                r#"{"block":"blur","save":"a"},{"block":"blur","save":"b"},
                   {"block":"blur","save":"c"},{"block":"blur","save":"a"}"#
            )
            .is_ok()
        );
        // A blend's own save comes after it reads.
        refused(r#"{"block":"blend","with":"x","save":"x"}"#, "read before");
        // A field not in the format is refused as a shape.
        assert!(matches!(
            kept(r#"{"block":"blend","keep":"x"}"#),
            Err(RecipeError::Shape(_))
        ));
    }

    #[test]
    fn kept_pictures_need_version_three_and_a_plain_recipe_stays_older() {
        for passes in [
            r#"{"block":"blur","save":"soft"},{"block":"blend","with":"soft"}"#,
            r#"{"block":"blend"}"#,
        ] {
            let at_two = format!(r#"{{"version":2,"id":"a","name":"A","passes":[{passes}]}}"#);
            assert!(
                matches!(read(&at_two), Err(RecipeError::Shape(_))),
                "{passes}"
            );
            let recipe = kept(passes).unwrap();
            let json = recipe.to_json().unwrap();
            assert!(json.contains("\"version\": 3"), "{json}");
            assert_eq!(read(&json).unwrap(), recipe);
        }
        let plain = kept(r#"{"block":"blur"}"#).unwrap().to_json().unwrap();
        assert!(plain.contains("\"version\": 1"), "{plain}");
        assert!(
            !plain.contains("save") && !plain.contains("with"),
            "{plain}"
        );
    }

    fn clocked(version: u32, clock: &str, controls: &str) -> Result<Recipe, RecipeError> {
        read(&format!(
            r#"{{"version":{version},"id":"a","name":"A","controls":[{controls}],
            "passes":[{{"block":"transform","params":{{"rotate":{{"clock":{clock}}}}}}}]}}"#
        ))
    }

    #[test]
    fn a_clock_counts_seconds_and_stops_at_its_range() {
        let recipe = clocked(4, r#"{"rate":10}"#, "").unwrap();
        let rotate = |seconds: f64| recipe.steps_at(Micros((seconds * 1e6) as i64))[0].values[3];
        assert_eq!(rotate(0.0), 0.0);
        assert!((rotate(2.0) - 20.0).abs() < 1e-4);
        assert!((rotate(2.5) - 25.0).abs() < 1e-4);
        // Rotate ends at 180: the clock holds there and never leaves it.
        assert_eq!(rotate(18.0), 180.0);
        assert_eq!(rotate(4000.0), 180.0);
        let back = clocked(4, r#"{"rate":-10,"from":5}"#, "").unwrap();
        let step = back.steps_at(Micros(1_000_000));
        assert!((step[0].values[3] + 5.0).abs() < 1e-4);
    }

    #[test]
    fn a_speed_control_runs_a_clock_faster() {
        let speed = r#"{"id":"speed","name":"Speed","default":1,"min":0.5,"max":3,"speed":true}"#;
        let recipe = clocked(4, r#"{"rate":10}"#, speed).unwrap();
        let twice = std::collections::BTreeMap::from([("speed".to_owned(), 2.0)]);
        let step = recipe.steps_with(Micros(1_000_000), &twice);
        assert!((step[0].values[3] - 20.0).abs() < 1e-4);
    }

    #[test]
    fn a_clock_needs_version_four_and_usable_numbers() {
        assert!(matches!(
            clocked(3, r#"{"rate":10}"#, ""),
            Err(RecipeError::Shape(_))
        ));
        let recipe = clocked(4, r#"{"rate":10}"#, "").unwrap();
        let json = recipe.to_json().unwrap();
        assert!(json.contains("\"version\": 4"), "{json}");
        assert!(!json.contains("from"), "{json}");
        assert_eq!(read(&json).unwrap(), recipe);
        for clock in [r#"{"rate":0}"#, r#"{"rate":1e40}"#] {
            assert!(
                matches!(clocked(4, clock, ""), Err(RecipeError::Curve { .. })),
                "{clock}"
            );
        }
        assert!(matches!(
            clocked(4, r#"{"rate":1,"from":500}"#, ""),
            Err(RecipeError::Range { .. })
        ));
        assert!(matches!(
            clocked(4, r#"{"rate":1,"wrap":2}"#, ""),
            Err(RecipeError::Shape(_))
        ));
    }

    #[test]
    fn a_recipe_that_would_not_read_back_is_not_written() {
        let mut recipe =
            read(r#"{"version":1,"id":"a","name":"A","passes":[{"block":"blur"}]}"#).unwrap();
        recipe.passes.clear();
        assert_eq!(recipe.to_json(), Err(RecipeError::Passes));
        assert_eq!(recipe.clone().checked(), Err(RecipeError::Passes));
        let mut recipe =
            read(r#"{"version":1,"id":"a","name":"A","passes":[{"block":"blur"}]}"#).unwrap();
        recipe.passes[0]
            .params
            .insert("radius".to_owned(), super::Curve::Constant(9.0));
        assert!(matches!(recipe.to_json(), Err(RecipeError::Range { .. })));
        recipe.id = "Not An Id".to_owned();
        assert_eq!(recipe.to_json(), Err(RecipeError::Name));
    }

    #[test]
    fn the_copying_blocks_and_colour_controls_need_version_six() {
        let emitter = |version: u32| {
            read(&format!(
                r#"{{"version":{version},"id":"a","name":"A","passes":[{{"block":"emitter","params":{{"from":16711680}}}},{{"block":"pattern","params":{{"turn":1}}}}]}}"#
            ))
        };
        assert!(matches!(emitter(5), Err(RecipeError::Shape(_))));
        let recipe = emitter(6).unwrap();
        assert_eq!(recipe.least_version(), COPIES_VERSION);
        assert_eq!(Block::Emitter.params().len(), MAX_VALUES);
        assert!(Block::Pattern.params().len() <= MAX_VALUES);
        // A colour control is a whole number from black to white, set and
        // never scaled; it needs version six, as the blocks do.
        let control = |unit: &str, default: &str, max: &str, how: &str| {
            read(&format!(
                r#"{{"version":6,"id":"a","name":"A","controls":[{{"id":"c","name":"C","default":{default},"min":0,"max":{max},"unit":"{unit}","{how}":[[0,"from"]]}}],"passes":[{{"block":"emitter"}}]}}"#
            ))
        };
        let colour = control("colour", "255", "16777215", "set").unwrap();
        assert_eq!(colour.least_version(), COPIES_VERSION);
        assert!(!colour.controls[0].keyable());
        assert_eq!(colour.controls[0].clamp(65_280.4), 65_280.0);
        assert_eq!(colour.controls[0].clamp(f32::NAN), 255.0);
        assert_eq!(colour.controls[0].clamp(2.0e7), PACKED_WHITE);
        for refused in [
            control("colour", "255.5", "16777215", "set"),
            control("colour", "255", "16777216", "set"),
            control("colour", "255", "16777215", "scale"),
        ] {
            assert!(
                matches!(refused, Err(RecipeError::Control(_))),
                "{refused:?}"
            );
        }
        // As a plain number the same control may be scaled and keyed.
        assert!(control("", "255", "16777215", "scale").is_err());
        let plain = read(
            r#"{"version":6,"id":"a","name":"A","controls":[{"id":"c","name":"C","default":2,"min":0,"max":4,"scale":[[0,"grow"]]}],"passes":[{"block":"emitter"}]}"#,
        )
        .unwrap();
        assert!(plain.controls[0].keyable());
        assert_eq!(plain.least_version(), COPIES_VERSION);
    }

    #[test]
    fn the_blocks_from_spectral_zoom_on_need_version_seven() {
        for block in Block::ALL {
            let code = block.code();
            if code < Block::SpectralZoom.code() {
                assert!(block.since() < LOOKS_VERSION, "{block:?}");
                continue;
            }
            assert_eq!(block.since(), LOOKS_VERSION, "{block:?}");
            let name = serde_json::to_string(&block).unwrap();
            let recipe = |version: u32| {
                read(&format!(
                    r#"{{"version":{version},"id":"a","name":"A","passes":[{{"block":{name}}}]}}"#
                ))
            };
            assert!(matches!(recipe(6), Err(RecipeError::Shape(_))), "{name}");
            assert!(recipe(7).is_ok(), "{name}");
        }
    }

    #[test]
    fn a_noise_block_needs_version_five_and_a_newer_one_reads_as_newer() {
        let noise = |version: u32| {
            read(&format!(
                r#"{{"version":{version},"id":"a","name":"A","passes":[{{"block":"fractal","params":{{"amount":1,"kind":3}}}}]}}"#
            ))
        };
        assert!(matches!(noise(4), Err(RecipeError::Shape(_))));
        let recipe = noise(5).unwrap();
        assert_eq!(recipe.least_version(), 5);
        let json = recipe.to_json().unwrap();
        assert!(json.contains("\"version\": 5"), "{json}");
        assert_eq!(read(&json).unwrap(), recipe);
        let newer = RECIPE_VERSION + 1;
        assert_eq!(noise(newer), Err(RecipeError::Newer(newer)));
        // A plain recipe still names the version it always did.
        let plain = read(r#"{"version":1,"id":"a","name":"A","passes":[{"block":"blur"}]}"#);
        assert_eq!(plain.unwrap().least_version(), 1);
        assert!(matches!(
            read(
                r#"{"version":5,"id":"a","name":"A","passes":[{"block":"fractal","params":{"kind":4}}]}"#
            ),
            Err(RecipeError::Range { .. })
        ));
    }

    #[test]
    fn a_displace_reads_a_map_only_when_it_names_one() {
        let recipe = read(
            r#"{"version":5,"id":"a","name":"A","passes":[
                {"block":"displace","params":{"amount":0.1}},
                {"block":"displace","with":"original"},
                {"block":"fractal","params":{"amount":1},"save":"map"},
                {"block":"displace","with":"map"}
            ]}"#,
        )
        .unwrap();
        let withs: Vec<_> = recipe.steps_at(Micros(0)).iter().map(|s| s.with).collect();
        assert_eq!(withs, [None, Some(0), None, Some(1)]);
        assert!(matches!(
            read(
                r#"{"version":5,"id":"a","name":"A","passes":[{"block":"fractal","with":"original"}]}"#
            ),
            Err(RecipeError::Picture(_))
        ));
        assert!(matches!(
            read(r#"{"version":4,"id":"a","name":"A","passes":[{"block":"displace"}]}"#),
            Err(RecipeError::Shape(_))
        ));
    }

    #[test]
    fn a_recipe_leaves_a_map_it_saves_and_reads_the_one_left_before_it() {
        let recipe = read(
            r#"{"version":5,"id":"a","name":"A","leaves":"map","passes":[
                {"block":"blend","with":"left","params":{"mode":4}},
                {"block":"fractal","params":{"amount":1},"save":"map"},
                {"block":"displace","with":"left"},
                {"block":"blend"}
            ]}"#,
        )
        .unwrap();
        assert_eq!(recipe.leaves_slot(), Some(1));
        assert_eq!(recipe.reads_left(), [0, 2]);
        // Alone, a pass that reads the left map reads as if it named none.
        let withs: Vec<_> = recipe.steps_at(Micros(0)).iter().map(|s| s.with).collect();
        assert_eq!(withs, [Some(0), None, None, Some(0)]);
        let json = recipe.to_json().unwrap();
        assert!(json.contains("\"leaves\": \"map\""), "{json}");
        assert_eq!(read(&json).unwrap(), recipe);
        let refused = |text: &str| {
            assert!(
                matches!(
                    read(text),
                    Err(RecipeError::Picture(_) | RecipeError::Shape(_))
                ),
                "{text}"
            );
        };
        // It leaves only a picture it saves; left is not a name to save
        // under; and both need version 5.
        refused(r#"{"version":5,"id":"a","name":"A","leaves":"map","passes":[{"block":"blur"}]}"#);
        refused(r#"{"version":5,"id":"a","name":"A","passes":[{"block":"blur","save":"left"}]}"#);
        refused(
            r#"{"version":4,"id":"a","name":"A","leaves":"map","passes":[{"block":"blur","save":"map"}]}"#,
        );
        refused(r#"{"version":4,"id":"a","name":"A","passes":[{"block":"blend","with":"left"}]}"#);
        refused(r#"{"version":5,"id":"a","name":"A","passes":[{"block":"blur","with":"left"}]}"#);
    }

    #[test]
    fn a_newer_recipe_asks_for_an_update_even_with_blocks_this_app_lacks() {
        let newer = RECIPE_VERSION + 1;
        assert_eq!(
            read(&format!(
                r#"{{"version":{newer},"id":"a","name":"A","passes":[{{"block":"bloom"}}]}}"#
            )),
            Err(RecipeError::Newer(newer))
        );
        assert!(matches!(
            read(r#"{"id":"a","name":"A","passes":[{"block":"blur"}]}"#),
            Err(RecipeError::Shape(_))
        ));
        assert!(matches!(
            read(r#"{"version":0,"id":"a","name":"A","passes":[{"block":"blur"}]}"#),
            Err(RecipeError::Shape(_))
        ));
    }

    #[test]
    fn every_bundled_control_changes_its_effect() {
        let times =
            [0.04, 0.1, 0.2, 0.5, 0.9, 1.4, 2.1].map(|seconds| Micros((seconds * 1e6) as i64));
        for recipe in bundled() {
            for control in &recipe.controls {
                let moved = if control.default < control.max {
                    control.max
                } else {
                    control.min
                };
                let set = [(control.id.clone(), moved)].into_iter().collect();
                let changes = times
                    .iter()
                    .any(|time| recipe.steps_with(*time, &set) != recipe.steps_at(*time));
                assert!(changes, "{} {} does nothing", recipe.id, control.id);
            }
        }
    }

    #[test]
    fn a_control_whose_range_is_backwards_is_refused() {
        let with = |min: f32, max: f32| {
            read(&format!(
                r#"{{"version":7,"id":"a","name":"A","controls":[{{"id":"c","name":"C",
                    "min":{min},"max":{max},"default":0.3,"unset":0.3,"unit":"percent",
                    "scale":[[0,"amount"]]}}],
                    "passes":[{{"block":"flash","params":{{"amount":0.5}}}}]}}"#
            ))
        };
        assert!(with(0.1, 0.3).is_ok());
        assert!(matches!(with(0.3, 0.1), Err(RecipeError::Control(id)) if id == "c"));
    }

    #[test]
    fn controls_speed_scale_and_set_the_steps_within_their_ranges() {
        let recipe = read(
            r#"{"version":1,"id":"a","name":"A","controls":[
                {"id":"speed","name":"Speed","default":1,"min":0.5,"max":3,"unit":"times","speed":true},
                {"id":"strength","name":"Strength","default":1,"min":0,"max":4,"scale":[[0,"amount"]]},
                {"id":"green","name":"Green","default":0.5,"min":0,"max":1,"set":[[0,"green"]]}],
                "passes":[{"block":"flash","params":{"amount":{"keys":[[0,0],[1,0.5]]}}}]}"#,
        )
        .unwrap();
        let at = |seconds: f64, controls: &[(&str, f32)]| {
            let controls = controls
                .iter()
                .map(|(id, value)| ((*id).to_owned(), *value))
                .collect();
            recipe.steps_with(Micros((seconds * 1_000_000.0) as i64), &controls)[0].values
        };
        // Defaults: the curve as written, green at its default.
        assert!((at(0.5, &[])[0] - 0.25).abs() < 1e-5);
        assert!((at(0.5, &[])[2] - 0.5).abs() < 1e-5);
        assert_eq!(
            recipe.steps_at(Micros(500_000)),
            recipe.steps_with(Micros(500_000), &recipe.default_controls())
        );
        // Twice as fast reaches the same value in half the time.
        assert!((at(0.25, &[("speed", 2.0)])[0] - 0.25).abs() < 1e-5);
        // A speed past its range is kept to it.
        assert_eq!(at(0.1, &[("speed", 100.0)]), at(0.1, &[("speed", 3.0)]));
        // Scaled, and kept to the parameter's own range.
        assert!((at(0.5, &[("strength", 2.0)])[0] - 0.5).abs() < 1e-5);
        assert!((at(1.0, &[("strength", 4.0)])[0] - 1.0).abs() < 1e-5);
        assert!((at(0.5, &[("green", 0.1)])[2] - 0.1).abs() < 1e-5);
    }

    #[test]
    fn a_recipe_runs_until_its_last_changing_key_and_a_loop_or_a_hold_has_no_run() {
        let run = |id: &str| bundled_recipe(&format!("recipe/{id}")).and_then(Recipe::run);
        // Blur In keys 0.04 to 0 over 1 s, then holds 0 to 2 s and repeats.
        assert_eq!(run("blur-in"), Some(1.0));
        assert_eq!(run("blur-out"), Some(0.8));
        assert_eq!(run("pixel-reveal"), Some(0.8));
        // Shake only jitters and Golden Hour holds: nothing to fit.
        assert_eq!(run("shake"), None);
        assert_eq!(run("golden-hour"), None);
        // A pulse runs one swell of its wave.
        assert_eq!(run("red-pulse"), Some(1.0));
        assert_eq!(run("amber-leak"), Some(3.0));
    }

    #[test]
    fn a_fitted_pulse_rises_and_falls_once_over_a_short_clip() {
        let recipe = bundled_recipe("recipe/red-pulse").unwrap();
        let amount = |time: i64, controls: &std::collections::BTreeMap<String, f32>| {
            recipe.steps_fitted(Micros(time), Micros(250_000), controls)[0].values[0]
        };
        let none = std::collections::BTreeMap::new();
        // Clear at both ends, at its height in the middle.
        assert!(amount(0, &none).abs() < 1e-5);
        assert!((amount(125_000, &none) - 0.35).abs() < 1e-5);
        assert!(amount(250_000, &none).abs() < 1e-5);
        // Intensity lifts the hit, kept to the flash's own range.
        let strong = std::collections::BTreeMap::from([("intensity".to_owned(), 2.5)]);
        assert!((amount(125_000, &strong) - 0.875).abs() < 1e-5);
    }

    #[test]
    fn a_fitted_recipe_runs_its_keys_over_the_clip_whatever_its_speed() {
        let recipe = bundled_recipe("recipe/blur-in").unwrap();
        let radius = |steps: Vec<super::Step>| steps[0].values[0];
        let none = std::collections::BTreeMap::new();
        let length = Micros(250_000);
        // A quarter-second clip: blurred at its start, sharp at its end,
        // half way between at its middle.
        assert!((radius(recipe.steps_fitted(Micros(0), length, &none)) - 0.04).abs() < 1e-6);
        assert!((radius(recipe.steps_fitted(Micros(125_000), length, &none)) - 0.02).abs() < 1e-6);
        assert!(radius(recipe.steps_fitted(length, length, &none)).abs() < 1e-6);
        // Past the end holds the end; speed is set aside.
        let fast = std::collections::BTreeMap::from([("speed".to_owned(), 3.0)]);
        assert_eq!(
            recipe.steps_fitted(Micros(125_000), length, &fast),
            recipe.steps_fitted(Micros(125_000), length, &none)
        );
        assert!(radius(recipe.steps_fitted(Micros(900_000), length, &none)).abs() < 1e-6);
        // Unfitted, the same clip cuts the run off still blurred.
        assert!(radius(recipe.steps_with(Micros(240_000), &none)) > 0.02);
        // With no run or no length it plays on its own clock.
        let shake = bundled_recipe("recipe/shake").unwrap();
        assert_eq!(
            shake.steps_fitted(Micros(70_000), length, &none),
            shake.steps_with(Micros(70_000), &none)
        );
        assert_eq!(
            recipe.steps_fitted(Micros(70_000), Micros(0), &none),
            recipe.steps_with(Micros(70_000), &none)
        );
    }

    fn with(recipe: &Recipe, set: &[(&str, f32)], seconds: f64) -> Vec<super::Step> {
        let controls = set
            .iter()
            .map(|(id, value)| ((*id).to_owned(), *value))
            .collect();
        recipe.steps_with(Micros((seconds * 1_000_000.0) as i64), &controls)
    }

    #[test]
    fn black_and_white_film_stays_grey_by_default_and_keeps_colour_when_asked() {
        let film = bundled_recipe("recipe/film-grain").unwrap();
        // Pass 0 is the grade; its saturation is value 2.
        assert_eq!(with(film, &[], 0.5)[0].values[2], 0.0);
        assert_eq!(with(film, &[("colour", 1.0)], 0.5)[0].values[2], 1.0);
        // Real Grain keeps colour on its own: it has no grade at all.
        let real = bundled_recipe("recipe/real-grain").unwrap();
        assert!(real.passes.iter().all(|pass| pass.block != Block::Grade));
    }

    #[test]
    fn halftone_prints_grey_by_default_and_in_the_picture_colours_when_asked() {
        let halftone = bundled_recipe("recipe/halftone").unwrap();
        // The halftone block's colour is value 2.
        assert_eq!(with(halftone, &[], 0.0)[0].values[2], 0.0);
        assert_eq!(with(halftone, &[("colour", 1.0)], 0.0)[0].values[2], 1.0);
    }

    #[test]
    fn vhs_shifts_its_bands_a_little_by_default_and_more_with_jitter() {
        let vhs = bundled_recipe("recipe/vhs").unwrap();
        let most = |set: &[(&str, f32)]| {
            (0..200)
                .map(|step| with(vhs, set, f64::from(step) * 0.05)[0].values[1])
                .fold(0.0_f32, f32::max)
        };
        // At most 0.6% of the frame's width: a few pixels, so type reads.
        let gentle = most(&[]);
        assert!(gentle > 0.003 && gentle <= 0.006 + 1e-6, "{gentle}");
        // Jitter 2.5 is the old, heavier tear.
        assert!(most(&[("jitter", 2.5)]) > 0.0135);
    }

    #[test]
    fn a_tint_washes_toward_its_colour_by_its_amount_and_keys_both() {
        let tint = bundled_recipe("recipe/tint").unwrap();
        // amount, palette 0, low black, high the tint colour.
        let plain = &with(tint, &[], 0.0)[0].values;
        assert_eq!(plain[..8], [0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.62, 0.25]);
        let teal = &with(
            tint,
            &[("amount", 1.0), ("red", 0.0), ("green", 0.5), ("blue", 0.5)],
            0.0,
        )[0]
        .values;
        assert_eq!(teal[..8], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5]);
        // Nothing but speed is unkeyable, and the tint has no speed.
        assert!(tint.controls.iter().all(|control| control.keyable()));
    }

    #[test]
    fn broken_controls_are_refused() {
        for control in [
            r#"{"id":"Speed","name":"S","default":1,"min":0.5,"max":2,"speed":true}"#,
            r#"{"id":"s","name":"S","default":3,"min":0.5,"max":2}"#,
            r#"{"id":"s","name":"S","default":1,"min":0,"max":2,"speed":true}"#,
            r#"{"id":"s","name":"S","default":1,"min":0,"max":2,"scale":[[1,"amount"]]}"#,
            r#"{"id":"s","name":"S","default":1,"min":0,"max":2,"set":[[0,"nothing"]]}"#,
            r#"{"id":"s","name":" ","default":1,"min":0,"max":2}"#,
        ] {
            let text = format!(
                r#"{{"version":1,"id":"a","name":"A","controls":[{control}],"passes":[{{"block":"flash"}}]}}"#
            );
            assert!(
                matches!(read(&text), Err(RecipeError::Control(_))),
                "{control}"
            );
        }
        let twice = r#"{"id":"s","name":"S","default":1,"min":0,"max":2}"#;
        let text = format!(
            r#"{{"version":1,"id":"a","name":"A","controls":[{twice},{twice}],"passes":[{{"block":"flash"}}]}}"#
        );
        assert!(matches!(read(&text), Err(RecipeError::Control(_))));
    }

    #[test]
    fn the_effect_id_carries_the_prefix() {
        let recipe =
            read(r#"{"version":1,"id":"zoom-pulse","name":"Zoom","passes":[{"block":"blur"}]}"#)
                .unwrap();
        assert_eq!(recipe.effect_id(), "recipe/zoom-pulse");
    }
}
