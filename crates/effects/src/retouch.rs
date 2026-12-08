//! A video clip's skin touch-ups, from the Retouch page: Clear, Smooth,
//! Whitening, Clear blemishes, Dewrinkle, Even, Smile lines and Dark
//! circles.
//!
//! Each slider is an effect material the clip lists among its extra
//! materials, as the Adjust sliders are: the material's `type` is the
//! slider's Cutlass name (`skin_smooth`, ...) and `value` its strength,
//! 0 to 1. A slider at zero has no material.
//!
//! The touch-ups run only where a face is. The faces come from the clip's
//! own frames (YuNet's boxes and five points, followed through the clip);
//! each is given here in shares of the upright picture. Inside a face the
//! work is kept to skin by a soft mask, the product of:
//!
//! - the face's region: an ellipse about the box, turned with the line
//!   between the eyes, a little above the box's middle (the box stops at
//!   the brows), full inside three quarters of its radius and fading out
//!   to its edge;
//! - how much of the neighbourhood reads as skin: the share of pixels
//!   within the smoothing radius whose blue and red differences fall in
//!   the box skin falls in (the one Protect skin tone uses, Cb 77 to 120
//!   and Cr 137 to 173 of 255, feathered wider here so the mask has no
//!   edge), so hair, brows, eyes, lips past the box and the background
//!   are left;
//! - a floor in light: near black the colour differences are noise.
//!
//! The scales follow the face, so a face far away and one close up are
//! treated alike: the smoothing radius is 3% of the face's width, the
//! blemish radius 1.2% and the wide radius 8%. Two separable box passes
//! give, at each pixel, the means within those radii of the light, its
//! square and the skin weight, and the skin-weighted means of the light
//! and colour within the wide radius (the skin's own tone, unmixed with
//! what is around the face). The last pass works each pixel from those:
//!
//! - **Smooth** is a guided filter's local linear model with the picture
//!   as its own guide: the light is pulled toward its local mean by
//!   `var / (var + eps)`, so texture and blotches smaller than eps flatten
//!   while edges (eyes, mouth, the jaw) stay; 15% of the texture is kept at
//!   full strength so skin does not turn to plastic.
//! - **Clear blemishes** finds small dark spots, where the mean within the
//!   blemish radius is darker than the mean within the smoothing radius,
//!   and heals them: their light rises to the surrounding mean and their
//!   colour turns to the skin's own.
//! - **Dewrinkle** lifts what is darker than its surroundings at the
//!   smoothing scale, lines and creases, held back where the local
//!   contrast is an edge's rather than a line's.
//! - **Even** moves each neighbourhood's light toward the skin's own wide
//!   mean: shine and blotchy shading even out, texture stays.
//! - **Clear** turns the colour of each pixel toward the skin's own wide
//!   mean: redness and blotches of colour even out, light stays.
//! - **Whitening** brightens the middle tones and takes a little colour
//!   out, so the skin reads lighter without turning grey or orange.
//! - **Dark circles** lifts the light under each eye toward the skin's
//!   own and turns its colour toward the skin's, in an ellipse placed by
//!   the eyes.
//! - **Smile lines** lifts what is darker than the skin along a band from
//!   beside the nose to past each mouth corner, placed by the nose and
//!   mouth points.
//!
//! [`Retouch::apply`] is the CPU's; the GPU runs [`RETOUCH_WGSL`]'s
//! same sums in three passes. A clip with no face at a frame, or no
//! slider set, is left as it is and costs nothing.

use cutlass_model::{Draft, KeyframeGraph, MaterialRef, Micros, Segment};

/// The most faces a frame's touch-ups are placed for.
pub const MAX_RETOUCH_FACES: usize = 8;

/// Vectors of four values in the uniform: the sliders, the picture's size
/// and face count, then four for each face.
pub const RETOUCH_VALUES: usize = 3 + 4 * MAX_RETOUCH_FACES;

/// The uniform's size in bytes.
pub const RETOUCH_UNIFORM_BYTES: usize = RETOUCH_VALUES * 16;

/// The GPU's half of the sums: the uniform and every function the passes
/// call. The renderer adds the bindings and entry points.
pub const RETOUCH_WGSL: &str = include_str!("../shaders/retouch.wgsl");

/// One skin slider.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SkinKey {
    Clear,
    Smooth,
    Whiten,
    Blemishes,
    Dewrinkle,
    Even,
    SmileLines,
    DarkCircles,
}

const COUNT: usize = 8;

impl SkinKey {
    /// Every slider, in the order the inspector shows them.
    pub const ALL: [Self; COUNT] = [
        Self::Clear,
        Self::Smooth,
        Self::Whiten,
        Self::Blemishes,
        Self::Dewrinkle,
        Self::Even,
        Self::SmileLines,
        Self::DarkCircles,
    ];

    /// The material `type` the value is stored under.
    #[must_use]
    pub fn kind(self) -> &'static str {
        match self {
            Self::Clear => "skin_clear",
            Self::Smooth => "skin_smooth",
            Self::Whiten => "skin_whiten",
            Self::Blemishes => "skin_blemishes",
            Self::Dewrinkle => "skin_dewrinkle",
            Self::Even => "skin_even",
            Self::SmileLines => "skin_smile_lines",
            Self::DarkCircles => "skin_dark_circles",
        }
    }

    /// The slider's name.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Clear => "Clear",
            Self::Smooth => "Smooth",
            Self::Whiten => "Whitening",
            Self::Blemishes => "Clear blemishes",
            Self::Dewrinkle => "Dewrinkle",
            Self::Even => "Even",
            Self::SmileLines => "Smile lines",
            Self::DarkCircles => "Dark circles",
        }
    }

    /// The slider for a material `type`.
    #[must_use]
    pub fn from_kind(kind: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|key| key.kind() == kind)
    }

    /// The keyframe property the slider keys under.
    #[must_use]
    pub fn keyframe(self) -> &'static str {
        cutlass_model::SKIN_KEYS[self.index()]
    }

    /// [`Self::keyframe`] as the one name of a keyed setting.
    #[must_use]
    pub fn keyframes(self) -> &'static [&'static str] {
        std::slice::from_ref(&cutlass_model::SKIN_KEYS[self.index()])
    }

    fn index(self) -> usize {
        Self::ALL
            .iter()
            .position(|key| *key == self)
            .unwrap_or_default()
    }
}

/// Every skin slider's strength, 0 to 1; zero leaves the face as it is.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Skin {
    values: [f32; COUNT],
}

impl Skin {
    /// The strength of `key`.
    #[must_use]
    pub fn get(&self, key: SkinKey) -> f32 {
        self.values[key.index()]
    }

    /// Set `key`, held to 0 to 1. A value that is not a number is zero.
    pub fn set(&mut self, key: SkinKey, value: f32) {
        let value = if value.is_finite() { value } else { 0.0 };
        self.values[key.index()] = value.clamp(0.0, 1.0);
    }

    /// Every slider is at zero.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.values.iter().all(|value| *value == 0.0)
    }
}

/// The skin sliders `segment` sets through its extra materials.
#[must_use]
pub fn segment_skin(draft: &Draft, segment: &Segment) -> Skin {
    let mut skin = Skin::default();
    for id in &segment.extra_material_refs {
        if let Some(MaterialRef::Effect(effect)) = draft.materials.get(id.as_str())
            && let Some(key) = SkinKey::from_kind(&effect.kind)
        {
            #[allow(clippy::cast_possible_truncation)]
            skin.set(key, effect.value.unwrap_or_default() as f32);
        }
    }
    skin
}

/// `skin` with each slider `segment` keys set as keyed at timeline `time`.
/// A slider with no keys, or keys that do not read, keeps its value.
#[must_use]
pub fn keyed_skin(
    mut skin: Skin,
    segment: &Segment,
    graphs: &[KeyframeGraph],
    time: Micros,
) -> Skin {
    if !segment
        .common_keyframes
        .iter()
        .any(|group| cutlass_model::SKIN_KEYS.contains(&group.property_type.as_str()))
    {
        return skin;
    }
    let offset = time.0.saturating_sub(segment.target.start.0);
    for key in SkinKey::ALL {
        if let Some(Some(value)) =
            cutlass_model::sample(&segment.common_keyframes, graphs, &[key.keyframe()], offset)
        {
            #[allow(clippy::cast_possible_truncation)]
            skin.set(key, value as f32);
        }
    }
    skin
}

/// `segment`'s skin sliders at timeline `time`, keyed ones as keyed.
#[must_use]
pub fn segment_skin_at(draft: &Draft, segment: &Segment, time: Micros) -> Skin {
    keyed_skin(
        segment_skin(draft, segment),
        segment,
        &draft.keyframe_graph_list,
        time,
    )
}

/// A face to touch up, in shares of the upright picture (0 to 1, x right,
/// y down), and how much of it is there (below 1 while it comes or goes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RetouchFace {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    /// The eye on the picture's left, the one on its right, the tip of the
    /// nose, then the mouth corners, left then right.
    pub points: [(f32, f32); 5],
    pub weight: f32,
}

/// The touch-ups over one frame: the sliders and the faces.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Retouch {
    pub skin: Skin,
    pub faces: Vec<RetouchFace>,
}

impl Retouch {
    /// Whether it leaves every picture as it is: no slider set, or no face
    /// there.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.skin.is_identity()
            || !self
                .faces
                .iter()
                .any(|face| face.weight > 0.0 && face.x1 > face.x0 && face.y1 > face.y0)
    }

    /// The uniform the GPU passes read for a `size` picture: the sliders,
    /// the size and face count, then each face's box, eyes, nose and
    /// mouth, and weight, as [`RETOUCH_WGSL`]'s `Retouch` lays them out.
    #[must_use]
    pub fn uniform(&self, size: (u32, u32)) -> Vec<u8> {
        let mut values = [[0.0_f32; 4]; RETOUCH_VALUES];
        let s = &self.skin.values;
        values[0] = [s[0], s[1], s[2], s[3]];
        values[1] = [s[4], s[5], s[6], s[7]];
        let faces = self.used();
        #[allow(clippy::cast_precision_loss)]
        {
            values[2] = [size.0 as f32, size.1 as f32, faces.len() as f32, 0.0];
        }
        for (k, face) in faces.iter().enumerate() {
            let [e0, e1, n, m0, m1] = face.points;
            values[3 + 4 * k] = [face.x0, face.y0, face.x1, face.y1];
            values[4 + 4 * k] = [e0.0, e0.1, e1.0, e1.1];
            values[5 + 4 * k] = [n.0, n.1, m0.0, m0.1];
            values[6 + 4 * k] = [m1.0, m1.1, face.weight.clamp(0.0, 1.0), 0.0];
        }
        values
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect()
    }

    /// The faces drawn: those with room and weight, the first
    /// [`MAX_RETOUCH_FACES`].
    fn used(&self) -> Vec<RetouchFace> {
        self.faces
            .iter()
            .filter(|face| {
                face.weight > 0.0
                    && face.x1 > face.x0
                    && face.y1 > face.y0
                    && [face.x0, face.y0, face.x1, face.y1, face.weight]
                        .iter()
                        .chain(face.points.iter().flat_map(|(x, y)| [x, y]))
                        .all(|v| v.is_finite())
            })
            .take(MAX_RETOUCH_FACES)
            .copied()
            .collect()
    }

    /// Touch up premultiplied RGBA `rgba`, `width` × `height`, on the CPU,
    /// as the GPU passes do.
    pub fn apply(&self, rgba: &mut [u8], width: u32, height: u32) {
        let (w, h) = (width as usize, height as usize);
        if self.is_identity() || w == 0 || h == 0 || rgba.len() != w * h * 4 {
            return;
        }
        #[allow(clippy::cast_precision_loss)]
        let faces: Vec<Placed> = self
            .used()
            .iter()
            .map(|face| Placed::of(face, (width as f32, height as f32)))
            .collect();
        let straight: Vec<[f32; 4]> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| straight([p[0], p[1], p[2], p[3]].map(|v| f32::from(v) / 255.0)))
            .collect();
        let taps: Vec<[f32; 8]> = straight.iter().map(|&c| tap_values(c)).collect();
        let centre = |x: usize, y: usize| {
            #[allow(clippy::cast_precision_loss)]
            (x as f32 + 0.5, y as f32 + 0.5)
        };
        // Across, then down: each a mean of the taps within the owner's
        // radii, past the edge left out.
        let mut across = vec![[0.0_f32; 8]; w * h];
        for y in 0..h {
            for x in 0..w {
                let Some(face) = owner(&faces, centre(x, y), 2.0) else {
                    continue;
                };
                across[y * w + x] = box_mean(face.radii, |d| {
                    let xx = x as i64 + d;
                    (xx >= 0 && (xx as usize) < w).then(|| taps[y * w + xx as usize])
                });
            }
        }
        let mut means = vec![[0.0_f32; 8]; w * h];
        for y in 0..h {
            for x in 0..w {
                let Some(face) = owner(&faces, centre(x, y), 1.0) else {
                    continue;
                };
                means[y * w + x] = box_mean(face.radii, |d| {
                    let yy = y as i64 + d;
                    (yy >= 0 && (yy as usize) < h).then(|| across[yy as usize * w + x])
                });
            }
        }
        for (index, pixel) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let (x, y) = (index % w, index / w);
            let p = centre(x, y);
            let Some(face) = owner(&faces, p, 0.0) else {
                continue;
            };
            let colour = straight[index];
            if colour[3] <= 0.0 {
                continue;
            }
            let rgb = touched(
                &self.skin,
                face,
                p,
                [colour[0], colour[1], colour[2]],
                &means[index],
            );
            for (channel, value) in pixel.iter_mut().zip(rgb) {
                *channel = to_byte(value * colour[3]);
            }
        }
    }
}

/// Half away from zero, as the shader rounds.
fn to_byte(value: f32) -> u8 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let byte = (value * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8;
    byte
}

fn straight(c: [f32; 4]) -> [f32; 4] {
    if c[3] <= 0.0 {
        return [0.0; 4];
    }
    [
        (c[0] / c[3]).min(1.0),
        (c[1] / c[3]).min(1.0),
        (c[2] / c[3]).min(1.0),
        c[3],
    ]
}

fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn smooth01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// How much a straight colour reads as skin, 0 to 1: the Protect skin tone
/// box, feathered over 10 steps, held off near black.
fn skin_of(c: [f32; 3]) -> f32 {
    let [r, g, b] = c;
    let cb = (0.5 - 0.168_736 * r - 0.331_264 * g + 0.5 * b) * 255.0;
    let cr = (0.5 + 0.5 * r - 0.418_688 * g - 0.081_312 * b) * 255.0;
    let inside = |v: f32, low: f32, high: f32| {
        ((v - (low - 10.0)) / 10.0)
            .min(((high + 10.0) - v) / 10.0)
            .clamp(0.0, 1.0)
    };
    inside(cb, 77.0, 120.0) * inside(cr, 137.0, 173.0) * ((luma(c) - 0.04) / 0.06).clamp(0.0, 1.0)
}

/// What the box passes average for one pixel: its light, the light's
/// square, its light again (for the blemish radius), its skin weight
/// (for the smoothing radius), then for the wide radius its skin weight
/// times its light, the skin weight, and the skin weight times its red
/// and blue differences.
fn tap_values(c: [f32; 4]) -> [f32; 8] {
    let rgb = [c[0], c[1], c[2]];
    if c[3] <= 0.0 {
        return [0.0; 8];
    }
    let y = luma(rgb);
    let k = skin_of(rgb);
    [y, y * y, y, k, k * y, k, k * (rgb[0] - y), k * (rgb[2] - y)]
}

/// The mean of `tap(d)` for `d` within each value's radius, a tap that is
/// `None` (past the edge) left out.
fn box_mean(radii: [i32; 3], tap: impl Fn(i64) -> Option<[f32; 8]>) -> [f32; 8] {
    let [smooth, spot, wide] = radii.map(i64::from);
    // Each value's radius: smoothing for the light, its square and the
    // skin weight, the blemish radius for the second light, wide for the
    // rest.
    let reach = [smooth, smooth, spot, smooth, wide, wide, wide, wide];
    let mut sums = [0.0_f32; 8];
    let mut counts = [0.0_f32; 8];
    for d in -wide..=wide {
        let Some(values) = tap(d) else {
            continue;
        };
        for i in 0..8 {
            if d.abs() <= reach[i] {
                sums[i] += values[i];
                counts[i] += 1.0;
            }
        }
    }
    let mut out = [0.0; 8];
    for i in 0..8 {
        out[i] = if counts[i] > 0.0 {
            sums[i] / counts[i]
        } else {
            0.0
        };
    }
    out
}

/// A face in the picture's pixels, with what its passes need.
#[derive(Clone, Copy, Debug)]
struct Placed {
    /// The region's middle and its half widths along and across the eye
    /// line.
    middle: (f32, f32),
    half: (f32, f32),
    /// The eye line's direction and the one down the face.
    along: (f32, f32),
    down: (f32, f32),
    eyes: [(f32, f32); 2],
    nose: (f32, f32),
    mouth: [(f32, f32); 2],
    /// The distance between the eyes.
    eye_gap: f32,
    /// The smoothing, blemish and wide radii in pixels.
    radii: [i32; 3],
    weight: f32,
}

impl Placed {
    fn of(face: &RetouchFace, size: (f32, f32)) -> Self {
        let px = |(x, y): (f32, f32)| (x * size.0, y * size.1);
        let (x0, y0) = px((face.x0, face.y0));
        let (x1, y1) = px((face.x1, face.y1));
        let (bw, bh) = (x1 - x0, y1 - y0);
        let [e0, e1, nose, m0, m1] = face.points.map(px);
        let (dx, dy) = (e1.0 - e0.0, e1.1 - e0.1);
        let gap = dx.hypot(dy);
        let (along, eye_gap) = if gap > 0.15 * bw {
            ((dx / gap, dy / gap), gap)
        } else {
            ((1.0, 0.0), 0.4 * bw)
        };
        let down = (-along.1, along.0);
        let middle = (
            (x0 + x1) / 2.0 - 0.05 * bh * down.0,
            (y0 + y1) / 2.0 - 0.05 * bh * down.1,
        );
        let radius = |share: f32, low: f32, high: f32| {
            #[allow(clippy::cast_possible_truncation)]
            let r = (share * bw + 0.5).floor().clamp(low, high) as i32;
            r
        };
        Self {
            middle,
            half: (0.56 * bw, 0.66 * bh),
            along,
            down,
            eyes: [e0, e1],
            nose,
            mouth: [m0, m1],
            eye_gap,
            radii: [
                radius(0.03, 1.0, 32.0),
                radius(0.012, 1.0, 12.0),
                radius(0.08, 2.0, 64.0),
            ],
            weight: face.weight.clamp(0.0, 1.0),
        }
    }

    /// How far `p` is out along the region's ellipse: 1 on its edge.
    fn reach(&self, p: (f32, f32)) -> f32 {
        let (dx, dy) = (p.0 - self.middle.0, p.1 - self.middle.1);
        let u = (dx * self.along.0 + dy * self.along.1) / self.half.0;
        let v = (dx * self.down.0 + dy * self.down.1) / self.half.1;
        (u * u + v * v).sqrt()
    }

    /// Whether `p` is within the ellipse grown by `grow` wide radii.
    fn near(&self, p: (f32, f32), grow: f32) -> bool {
        #[allow(clippy::cast_precision_loss)]
        let margin = grow * (self.radii[2] as f32 + 1.0);
        let (dx, dy) = (p.0 - self.middle.0, p.1 - self.middle.1);
        let u = (dx * self.along.0 + dy * self.along.1).abs();
        let v = (dx * self.down.0 + dy * self.down.1).abs();
        let (a, b) = (self.half.0 + margin, self.half.1 + margin);
        (u / a).powi(2) + (v / b).powi(2) < 1.0
    }

    /// How much of the face's region `p` is in, with its weight.
    fn region(&self, p: (f32, f32)) -> f32 {
        smooth01((1.0 - self.reach(p)) / 0.25) * self.weight
    }

    /// How much `p` is under one of the eyes, where dark circles are.
    fn under_eyes(&self, p: (f32, f32)) -> f32 {
        let g = self.eye_gap;
        let mut most = 0.0_f32;
        for eye in self.eyes {
            let middle = (
                eye.0 + 0.32 * g * self.down.0,
                eye.1 + 0.32 * g * self.down.1,
            );
            let (dx, dy) = (p.0 - middle.0, p.1 - middle.1);
            let u = (dx * self.along.0 + dy * self.along.1) / (0.36 * g);
            let v = (dx * self.down.0 + dy * self.down.1) / (0.16 * g);
            most = most.max(smooth01((1.0 - (u * u + v * v).sqrt()) / 0.5));
        }
        most
    }

    /// How much `p` is on one of the smile lines: bands from beside the
    /// nose to past each mouth corner.
    fn on_smile_lines(&self, p: (f32, f32)) -> f32 {
        let g = self.eye_gap;
        let mut most = 0.0_f32;
        for (side, mouth) in [(-1.0_f32, self.mouth[0]), (1.0, self.mouth[1])] {
            let a = (
                self.nose.0 + side * 0.33 * g * self.along.0,
                self.nose.1 + side * 0.33 * g * self.along.1,
            );
            let b = (
                mouth.0 + side * 0.12 * g * self.along.0 + 0.06 * g * self.down.0,
                mouth.1 + side * 0.12 * g * self.along.1 + 0.06 * g * self.down.1,
            );
            let (abx, aby) = (b.0 - a.0, b.1 - a.1);
            let length = abx * abx + aby * aby;
            let t = if length > 0.0 {
                (((p.0 - a.0) * abx + (p.1 - a.1) * aby) / length).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let (cx, cy) = (a.0 + abx * t - p.0, a.1 + aby * t - p.1);
            let distance = cx.hypot(cy) / (0.09 * g);
            most = most.max(smooth01((1.0 - distance) / 0.6));
        }
        most
    }
}

/// The face whose work reaches `p`, the nearest when several do: within
/// the ellipse for `grow` 0, or the ellipse grown by that many wide radii
/// for the box passes, which read that far.
fn owner(faces: &[Placed], p: (f32, f32), grow: f32) -> Option<&Placed> {
    let mut best: Option<(&Placed, f32)> = None;
    for face in faces {
        let inside = if grow > 0.0 {
            face.near(p, grow)
        } else {
            face.reach(p) < 1.0
        };
        if !inside {
            continue;
        }
        let reach = face.reach(p);
        if best.is_none_or(|(_, nearest)| reach < nearest) {
            best = Some((face, reach));
        }
    }
    best.map(|(face, _)| face)
}

/// The straight colour `rgb` at `p` touched up by `skin` for `face`, from
/// the box means `m` there.
fn touched(skin: &Skin, face: &Placed, p: (f32, f32), rgb: [f32; 3], m: &[f32; 8]) -> [f32; 3] {
    let [ms, mss, mb, mk, mky, mkw, mkr, mkb] = *m;
    let region = face.region(p);
    let mask = region * smooth01((mk - 0.3) / 0.4) * ((ms - 0.06) / 0.08).clamp(0.0, 1.0);
    if mask <= 0.0 {
        return rgb;
    }
    let mut y = luma(rgb);
    let mut red = rgb[0] - y;
    let mut blue = rgb[2] - y;
    let (wide, wide_red, wide_blue) = if mkw > 0.02 {
        (mky / mkw, mkr / mkw, mkb / mkw)
    } else {
        (ms, red, blue)
    };
    let var = (mss - ms * ms).max(0.0);
    let s = |key: SkinKey| skin.get(key) * mask;
    // Smooth: a guided filter's local linear model.
    let a = var / (var + 0.001_225);
    let q = ms + a * (y - ms);
    y += 0.85 * s(SkinKey::Smooth) * (q - y);
    // Clear blemishes: small dark spots healed to their surroundings.
    let spot = ((ms - mb - 0.01) / 0.03).clamp(0.0, 1.0) * s(SkinKey::Blemishes);
    y += spot * (ms - y).max(0.0);
    red += 0.8 * spot * (wide_red - red);
    blue += 0.8 * spot * (wide_blue - blue);
    // Dewrinkle: dark lines lifted, edges kept.
    let edge = var / (var + 0.0036);
    y += 0.9 * s(SkinKey::Dewrinkle) * (1.0 - edge) * (ms - y).max(0.0);
    // Even: the neighbourhood's light toward the skin's own.
    y += 0.6 * s(SkinKey::Even) * (wide - ms);
    // Dark circles, then smile lines: placed by the points.
    let circles = s(SkinKey::DarkCircles) * face.under_eyes(p);
    y += circles * (wide - y).max(0.0);
    red += 0.6 * circles * (wide_red - red);
    blue += 0.6 * circles * (wide_blue - blue);
    let lines = s(SkinKey::SmileLines) * face.on_smile_lines(p);
    y += 0.85 * lines * (wide - y).max(0.0);
    // Clear: colour toward the skin's own.
    let clear = 0.75 * s(SkinKey::Clear);
    red += clear * (wide_red - red);
    blue += clear * (wide_blue - blue);
    // Whitening: lighter middle tones, a little less colour.
    let whiten = s(SkinKey::Whiten);
    y += 0.6 * whiten * y * (1.0 - y);
    red *= 1.0 - 0.3 * whiten;
    blue *= 1.0 - 0.3 * whiten;
    let r = y + red;
    let b = y + blue;
    let g = (y - 0.2126 * r - 0.0722 * b) / 0.7152;
    [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
}

#[cfg(test)]
mod tests;
