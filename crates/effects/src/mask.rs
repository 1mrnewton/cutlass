//! Masks: a shape that keeps part of a clip and lets the rest show what is
//! below.
//!
//! A clip's mask is a `mask` record in the draft's `common_mask` pool that
//! the clip lists among its extra materials. Its numbers are in the clip's
//! own frame, so the mask moves, turns and scales with the clip: `x` and
//! `y` from -1 to 1 across the clip (y up), `width` and `height` as parts
//! of the clip's size, `rotation` in degrees, `feather` from 0 to 1,
//! `round` (a rectangle's corners) from 0 to 1, and `invert`.
//!
//! The shape itself is worked out on the clip's real shape ([`clip_halves`]), so
//! a mask at 45 degrees leans 45 degrees and a round corner is round on a
//! tall clip as on a square one. Masks made before that was so were worked
//! out as if every clip were square: their records have no `true_shape`,
//! and they keep that arithmetic, so a saved project looks as it did
//! ([`Mask::true_shape`]).
//!
//! A `color_mask` record has the same fields but cuts nothing: it limits
//! where the clip's colour work (adjust, curves, wheels, HSL, LUT) shows,
//! and on an adjustment layer where on the canvas the layer acts.
//!
//! A clip may list several masks of a kind. They join in the order the
//! clip lists them, each by its [`MaskMode`]: what the first keeps starts
//! the picture (or, when the first takes away or meets, all of the clip
//! does), and each one after adds to it, takes from it, or keeps only
//! where both meet. The first mask keys under the plain mask key names;
//! each later one under names marked with its record
//! ([`cutlass_model::mask_key`]).

use cutlass_model::{
    Draft, KeyframeGraph, MASK_KEYS, MASK_PEN_KEY, MaterialId, MaterialRef, Micros, Segment,
    mask_key, sample, sample_nth,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

mod art;
mod aspect;
mod stack;

pub use art::{BrushStroke, MAX_ART_POINTS, MAX_MASK_TEXT, MAX_STROKES, MaskArt, art_fits};

pub use aspect::clip_aspect;
pub use stack::{
    ArtPicture, CanvasMasks, DrawnMask, MAX_STACK, STACK_FLOATS, STACK_WGSL, drawn_coverage,
};

/// The material `type` of a mask.
pub const MASK: &str = "mask";

/// The material `type` of a mask on a clip's colour work.
pub const COLOR_MASK: &str = "color_mask";

/// A mask's shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskShape {
    /// Keeps one side of a line.
    Linear,
    /// Keeps a band between two lines.
    Mirror,
    Circle,
    Rectangle,
    Heart,
    Star,
    /// Letters: the clip shows through the words of its text.
    Text,
    /// Painted strokes.
    Brush,
    /// A drawn outline of curves.
    Pen,
}

impl MaskShape {
    /// The shapes worked out from their numbers alone, in the order the
    /// GPU numbers them.
    pub const ALL: [Self; 6] = [
        Self::Linear,
        Self::Mirror,
        Self::Circle,
        Self::Rectangle,
        Self::Heart,
        Self::Star,
    ];

    /// The shapes drawn from a picture of their own: what the record keeps
    /// as its art (their art).
    pub const DRAWN: [Self; 3] = [Self::Text, Self::Brush, Self::Pen];

    /// Whether the shape is drawn from art rather than its numbers.
    #[must_use]
    pub fn is_drawn(self) -> bool {
        Self::DRAWN.contains(&self)
    }

    #[must_use]
    pub fn key(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Mirror => "mirror",
            Self::Circle => "circle",
            Self::Rectangle => "rectangle",
            Self::Heart => "heart",
            Self::Star => "star",
            Self::Text => "text",
            Self::Brush => "brush",
            Self::Pen => "pen",
        }
    }

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Linear => "Linear",
            Self::Mirror => "Mirror",
            Self::Circle => "Circle",
            Self::Rectangle => "Rectangle",
            Self::Heart => "Heart",
            Self::Star => "Star",
            Self::Text => "Text",
            Self::Brush => "Brush",
            Self::Pen => "Pen",
        }
    }

    #[must_use]
    pub fn from_key(key: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .chain(Self::DRAWN)
            .find(|shape| shape.key() == key)
    }
}

/// How a mask joins the masks listed before it on the same clip.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskMode {
    /// Keeps what it covers as well as what was kept.
    #[default]
    Add,
    /// Takes what it covers away from what was kept.
    Subtract,
    /// Keeps only where it and what was kept meet.
    Intersect,
}

impl MaskMode {
    pub const ALL: [Self; 3] = [Self::Add, Self::Subtract, Self::Intersect];

    #[must_use]
    pub fn key(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Subtract => "subtract",
            Self::Intersect => "intersect",
        }
    }

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Add => "Add",
            Self::Subtract => "Subtract",
            Self::Intersect => "Intersect",
        }
    }

    #[must_use]
    pub fn from_key(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.key() == key)
    }

    /// What is kept once a mask keeping `coverage` joins `kept`.
    #[must_use]
    pub fn combine(self, kept: f32, coverage: f32) -> f32 {
        match self {
            Self::Add => kept + coverage - kept * coverage,
            Self::Subtract => kept * (1.0 - coverage),
            Self::Intersect => kept * coverage,
        }
    }

    /// What is kept before the first mask joins, when it is this mode:
    /// nothing before one that adds, all of the clip before one that takes
    /// away or meets.
    #[must_use]
    pub fn start(self) -> f32 {
        match self {
            Self::Add => 0.0,
            Self::Subtract | Self::Intersect => 1.0,
        }
    }
}

/// One mask, in the clip's own frame.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mask {
    pub shape: MaskShape,
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub rotation: f32,
    pub feather: f32,
    pub round: f32,
    pub invert: bool,
    /// How it joins the masks before it; a clip's only mask keeps what it
    /// covers when it adds, and all but that when it takes away.
    #[serde(default)]
    pub mode: MaskMode,
    /// Whether it is turned, rounded and softened on the clip's real shape.
    /// `false` is a mask made before masks were: it is worked out as if the
    /// clip were square and stretched with it, so a turned one leans past
    /// its angle on a clip that is not. A record that does not say is one
    /// of those; a request that does not is for a new mask.
    #[serde(default = "yes")]
    pub true_shape: bool,
}

const fn yes() -> bool {
    true
}

/// Half a clip's width and height, its shorter half 1, from its `aspect`,
/// width over height: the units a [`Mask::true_shape`] mask is worked out
/// in. An aspect that is not one is a square's.
#[must_use]
pub fn clip_halves(aspect: f32) -> (f32, f32) {
    if aspect.is_finite() && aspect > 0.0 {
        (aspect.max(1.0), aspect.recip().max(1.0))
    } else {
        (1.0, 1.0)
    }
}

impl Mask {
    /// A new mask of `shape`, centred, half the clip's size; a brush or pen
    /// mask's box is the whole clip, so what is drawn lands where it is
    /// drawn.
    #[must_use]
    pub fn new(shape: MaskShape) -> Self {
        let size = if matches!(shape, MaskShape::Brush | MaskShape::Pen) {
            1.0
        } else {
            0.5
        };
        Self {
            shape,
            x: 0.0,
            y: 0.0,
            width: size,
            height: size,
            rotation: 0.0,
            feather: 0.0,
            round: 0.0,
            invert: false,
            mode: MaskMode::Add,
            true_shape: true,
        }
    }

    /// The [`clip_halves`] this mask is worked out in on a clip of `aspect`:
    /// a square's for one made before masks kept their shape.
    #[must_use]
    pub fn halves(&self, aspect: f32) -> (f32, f32) {
        clip_halves(if self.true_shape { aspect } else { 1.0 })
    }

    /// Clip point `(u, v)` in the mask's own turned frame, in
    /// [`clip_halves`],
    /// and half its box there.
    fn own_point(&self, u: f32, v: f32, aspect: f32) -> ([f32; 2], [f32; 2]) {
        let (across, up) = self.halves(aspect);
        let (sin, cos) = self.rotation.to_radians().sin_cos();
        let (du, dv) = ((u - self.x) * across, (v - self.y) * up);
        (
            [cos * du + sin * dv, -sin * du + cos * dv],
            [self.width.max(1e-4) * across, self.height.max(1e-4) * up],
        )
    }

    /// Every number finite and in its range.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        let numbers = [
            self.x,
            self.y,
            self.width,
            self.height,
            self.rotation,
            self.feather,
            self.round,
        ];
        numbers.iter().all(|value| value.is_finite())
            && (-2.0..=2.0).contains(&self.x)
            && (-2.0..=2.0).contains(&self.y)
            && (0.0..=4.0).contains(&self.width)
            && (0.0..=4.0).contains(&self.height)
            && (-360.0..=360.0).contains(&self.rotation)
            && (0.0..=1.0).contains(&self.feather)
            && (0.0..=1.0).contains(&self.round)
    }

    /// How much of the clip the mask keeps at clip point `u`, `v` (-1 to 1
    /// across the clip, y up), from 0 to 1, on a clip `aspect` times as
    /// wide as it is tall.
    #[must_use]
    pub fn coverage(&self, u: f32, v: f32, aspect: f32) -> f32 {
        let ([a, b], [half_w, half_h]) = self.own_point(u, v, aspect);
        let soft = self.feather.max(0.0) * 0.5 + 1e-4;
        let keep = match self.shape {
            MaskShape::Linear => smoothstep(soft, -soft, b),
            MaskShape::Mirror => smoothstep(half_h + soft, half_h - soft, b.abs()),
            MaskShape::Circle => {
                let r = ((a / half_w).powi(2) + (b / half_h).powi(2)).sqrt();
                // Along each spoke the edge is as soft as the feather says in
                // the clip, not as the oval is long.
                let spoke = if self.true_shape {
                    let slope =
                        ((a / half_w.powi(2)).powi(2) + (b / half_h.powi(2)).powi(2)).sqrt();
                    (slope / r.max(1e-6)).max(1.0 / half_w.max(half_h))
                } else {
                    1.0 / half_w.min(half_h)
                };
                edge(r, soft * spoke)
            }
            MaskShape::Rectangle => {
                let corner = self.round.clamp(0.0, 1.0) * half_w.min(half_h);
                let qx = a.abs() - (half_w - corner);
                let qy = b.abs() - (half_h - corner);
                let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
                let distance = outside + qx.max(qy).min(0.0) - corner;
                smoothstep(soft, -soft, distance)
            }
            MaskShape::Heart => {
                let (x, y) = (a / half_w * 1.2, b / half_h * 1.2 + 0.15);
                let value = (x * x + y * y - 1.0).powi(3) - x * x * y * y * y;
                smoothstep(soft * 2.0, -soft * 2.0, value)
            }
            MaskShape::Star => {
                let (x, y) = (a / half_w, b / half_h);
                let radius = (x * x + y * y).sqrt();
                let angle = y.atan2(x) - std::f32::consts::FRAC_PI_2;
                let sector = std::f32::consts::TAU / 5.0;
                let into = (angle.rem_euclid(sector) / sector - 0.5).abs() * 2.0;
                let reach = 0.45 + 0.55 * into;
                edge(radius / reach, soft / half_w.min(half_h))
            }
            // Drawn from their art (see `DrawnMask`); alone they keep
            // nothing.
            MaskShape::Text | MaskShape::Brush | MaskShape::Pen => 0.0,
        };
        if self.invert { 1.0 - keep } else { keep }
    }

    /// This mask as `segment`'s mask keys move it at timeline `time`: each
    /// keyed number takes its key's value there, and the shape and invert
    /// stay. A key that does not read leaves its number as set.
    #[must_use]
    pub fn at(&self, segment: &Segment, graphs: &[KeyframeGraph], time: Micros) -> Self {
        self.keyed(segment, graphs, time, None)
    }

    /// This mask as the keys named for mask record `record` move it, or the
    /// plain mask keys for `None` (a clip's first mask), as [`Mask::at`].
    #[must_use]
    pub fn keyed(
        &self,
        segment: &Segment,
        graphs: &[KeyframeGraph],
        time: Micros,
        record: Option<&str>,
    ) -> Self {
        let groups = &segment.common_keyframes;
        let names = MASK_KEYS.map(|name| mask_key(name, record));
        if !groups
            .iter()
            .any(|group| names.contains(&group.property_type))
        {
            return *self;
        }
        let offset = time.0.saturating_sub(segment.target.start.0);
        let mut mask = *self;
        let fields = [
            &mut mask.x,
            &mut mask.y,
            &mut mask.width,
            &mut mask.height,
            &mut mask.rotation,
            &mut mask.feather,
            &mut mask.round,
        ];
        for (name, field) in names.iter().zip(fields) {
            if let Some(Some(value)) = sample(groups, graphs, &[name.as_str()], offset) {
                #[allow(clippy::cast_possible_truncation)]
                let value = value as f32;
                *field = value;
            }
        }
        mask.feather = mask.feather.clamp(0.0, 1.0);
        mask.round = mask.round.clamp(0.0, 1.0);
        mask.width = mask.width.max(0.0);
        mask.height = mask.height.max(0.0);
        mask
    }

    /// The mask as the record's fields.
    #[must_use]
    pub fn to_fields(&self) -> Map<String, Value> {
        let mut fields = Map::new();
        fields.insert("shape".to_owned(), json!(self.shape.key()));
        for (name, value) in [
            ("x", self.x),
            ("y", self.y),
            ("width", self.width),
            ("height", self.height),
            ("rotation", self.rotation),
            ("feather", self.feather),
            ("round", self.round),
        ] {
            fields.insert(name.to_owned(), json!(value));
        }
        fields.insert("invert".to_owned(), json!(self.invert));
        fields.insert("mode".to_owned(), json!(self.mode.key()));
        if self.true_shape {
            fields.insert("true_shape".to_owned(), json!(true));
        }
        fields
    }

    /// A mask read from a record's fields, when its shape is known and its
    /// numbers are whole.
    #[must_use]
    pub fn from_fields(fields: &Map<String, Value>) -> Option<Self> {
        let shape = MaskShape::from_key(fields.get("shape")?.as_str()?)?;
        let defaults = Self::new(shape);
        #[allow(clippy::cast_possible_truncation)]
        let number = |name: &str, default: f32| {
            fields
                .get(name)
                .and_then(Value::as_f64)
                .map_or(default, |value| value as f32)
        };
        let mask = Self {
            shape,
            x: number("x", defaults.x),
            y: number("y", defaults.y),
            width: number("width", defaults.width),
            height: number("height", defaults.height),
            rotation: number("rotation", defaults.rotation),
            feather: number("feather", defaults.feather),
            round: number("round", defaults.round),
            invert: fields
                .get("invert")
                .and_then(Value::as_bool)
                .unwrap_or_default(),
            mode: match fields.get("mode") {
                None | Some(Value::Null) => MaskMode::Add,
                Some(mode) => MaskMode::from_key(mode.as_str()?)?,
            },
            true_shape: fields
                .get("true_shape")
                .and_then(Value::as_bool)
                .unwrap_or_default(),
        };
        mask.is_valid().then_some(mask)
    }

    /// Multiply premultiplied RGBA by the mask on a clip of `aspect`.
    /// `to_clip` turns a canvas pixel centre into the clip point it shows.
    pub fn apply(
        &self,
        aspect: f32,
        rgba: &mut [u8],
        width: u32,
        to_clip: impl Fn(f32, f32) -> Option<(f32, f32)>,
    ) {
        apply_masks(std::slice::from_ref(self), aspect, rgba, width, to_clip);
    }
}

/// How much of a clip of `aspect` `masks` keep at clip point `u`, `v`,
/// joined in order by their modes; everything when there are none.
#[must_use]
pub fn stack_coverage(masks: &[Mask], u: f32, v: f32, aspect: f32) -> f32 {
    let Some(first) = masks.first() else {
        return 1.0;
    };
    masks
        .iter()
        .fold(first.mode.start(), |kept, mask| {
            mask.mode
                .combine(kept, mask.coverage(u, v, aspect).clamp(0.0, 1.0))
        })
        .clamp(0.0, 1.0)
}

/// Multiply premultiplied RGBA by what `masks` keep, as [`Mask::apply`].
pub fn apply_masks(
    masks: &[Mask],
    aspect: f32,
    rgba: &mut [u8],
    width: u32,
    to_clip: impl Fn(f32, f32) -> Option<(f32, f32)>,
) {
    apply_cover(rgba, width, to_clip, |u, v| {
        stack_coverage(masks, u, v, aspect)
    });
}

/// Multiply premultiplied RGBA by what `masks`, shapes and drawn pictures,
/// keep, as [`apply_masks`].
pub fn apply_drawn(
    masks: &[DrawnMask],
    aspect: f32,
    rgba: &mut [u8],
    width: u32,
    to_clip: impl Fn(f32, f32) -> Option<(f32, f32)>,
) {
    apply_cover(rgba, width, to_clip, |u, v| {
        drawn_coverage(masks, u, v, aspect)
    });
}

fn apply_cover(
    rgba: &mut [u8],
    width: u32,
    to_clip: impl Fn(f32, f32) -> Option<(f32, f32)>,
    cover: impl Fn(f32, f32) -> f32,
) {
    let width = width as usize;
    if width == 0 {
        return;
    }
    for (index, pixel) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        if pixel[3] == 0 {
            continue;
        }
        #[allow(clippy::cast_precision_loss)]
        let (x, y) = ((index % width) as f32 + 0.5, (index / width) as f32 + 0.5);
        let keep = to_clip(x, y).map_or(0.0, |(u, v)| cover(u, v));
        if keep >= 1.0 {
            continue;
        }
        for channel in pixel.iter_mut() {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let value = (f32::from(*channel) * keep.max(0.0)).round() as u8;
            *channel = value;
        }
    }
}

impl Mask {
    /// Keep `after` where the mask keeps, and `before` where it does not,
    /// mixed across the feather. Both are premultiplied RGBA of one size.
    pub fn limit(
        &self,
        aspect: f32,
        before: &[u8],
        after: &mut [u8],
        width: u32,
        to_clip: impl Fn(f32, f32) -> Option<(f32, f32)>,
    ) {
        limit_masks(
            std::slice::from_ref(self),
            aspect,
            before,
            after,
            width,
            to_clip,
        );
    }
}

/// Keep `after` where `masks` keep and `before` where they do not, as
/// [`Mask::limit`].
pub fn limit_masks(
    masks: &[Mask],
    aspect: f32,
    before: &[u8],
    after: &mut [u8],
    width: u32,
    to_clip: impl Fn(f32, f32) -> Option<(f32, f32)>,
) {
    limit_cover(before, after, width, to_clip, |u, v| {
        stack_coverage(masks, u, v, aspect)
    });
}

/// Keep `after` where `masks`, shapes and drawn pictures, keep and
/// `before` where they do not, as [`limit_masks`].
pub fn limit_drawn(
    masks: &[DrawnMask],
    aspect: f32,
    before: &[u8],
    after: &mut [u8],
    width: u32,
    to_clip: impl Fn(f32, f32) -> Option<(f32, f32)>,
) {
    limit_cover(before, after, width, to_clip, |u, v| {
        drawn_coverage(masks, u, v, aspect)
    });
}

fn limit_cover(
    before: &[u8],
    after: &mut [u8],
    width: u32,
    to_clip: impl Fn(f32, f32) -> Option<(f32, f32)>,
    cover: impl Fn(f32, f32) -> f32,
) {
    let width = width as usize;
    if width == 0 || before.len() != after.len() {
        return;
    }
    let pairs = after
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(before.as_chunks::<4>().0);
    for (index, (pixel, old)) in pairs.enumerate() {
        if pixel == old {
            continue;
        }
        #[allow(clippy::cast_precision_loss)]
        let (x, y) = ((index % width) as f32 + 0.5, (index / width) as f32 + 0.5);
        let keep = to_clip(x, y)
            .map_or(0.0, |(u, v)| cover(u, v))
            .clamp(0.0, 1.0);
        if keep >= 1.0 {
            continue;
        }
        for (channel, old) in pixel.iter_mut().zip(old) {
            let mixed = f32::from(*old) + (f32::from(*channel) - f32::from(*old)) * keep;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let value = mixed.round().clamp(0.0, 255.0) as u8;
            *channel = value;
        }
    }
}

/// The mask `segment` lists, when it has one.
#[must_use]
pub fn segment_mask(draft: &Draft, segment: &Segment) -> Option<Mask> {
    listed_mask(draft, segment, MASK)
}

/// The mask on `segment`'s colour work, when it has one.
#[must_use]
pub fn segment_color_mask(draft: &Draft, segment: &Segment) -> Option<Mask> {
    listed_mask(draft, segment, COLOR_MASK)
}

/// The first mask of `kind` that `segment` lists.
#[must_use]
pub fn listed_mask(draft: &Draft, segment: &Segment, kind: &str) -> Option<Mask> {
    listed_masks(draft, segment, kind)
        .into_iter()
        .next()
        .map(|listed| listed.mask)
}

/// A mask a clip lists, with the record it is stored in.
#[derive(Clone, Debug, PartialEq)]
pub struct ListedMask {
    pub id: MaterialId,
    pub mask: Mask,
    /// Whether it is the clip's first clip mask, keyed under the plain
    /// mask key names. A colour mask never is.
    pub first: bool,
    /// What a drawn mask is drawn from, when it has been drawn.
    pub art: Option<MaskArt>,
}

impl ListedMask {
    /// The record its keys are named for, `None` for the first mask.
    #[must_use]
    pub fn key_record(&self) -> Option<&str> {
        (!self.first).then_some(self.id.as_str())
    }

    /// The mask as its keys move it at timeline `time`.
    #[must_use]
    pub fn at(&self, segment: &Segment, graphs: &[KeyframeGraph], time: Micros) -> Mask {
        self.mask.keyed(segment, graphs, time, self.key_record())
    }

    /// Its drawing as its keys move it at timeline `time`: a pen mask
    /// keyed on [`MASK_PEN_KEY`] takes each anchor from the keys, its
    /// handles going with it. A key with too few numbers for the drawing
    /// leaves the points it lacks where they are drawn.
    #[must_use]
    pub fn art_at(
        &self,
        segment: &Segment,
        graphs: &[KeyframeGraph],
        time: Micros,
    ) -> Option<MaskArt> {
        let mut art = self.art.clone()?;
        let MaskArt::Pen { points } = &mut art else {
            return Some(art);
        };
        let name = mask_key(MASK_PEN_KEY, self.key_record());
        let groups = &segment.common_keyframes;
        if !groups.iter().any(|group| group.property_type == name) {
            return Some(art);
        }
        let offset = time.0.saturating_sub(segment.target.start.0);
        for (index, point) in points.iter_mut().enumerate() {
            for (axis, place) in point.at.iter_mut().enumerate() {
                let nth = index.saturating_mul(2).saturating_add(axis);
                if let Some(Some(value)) = sample_nth(groups, graphs, &[name.as_str()], offset, nth)
                {
                    *place = value;
                }
            }
        }
        Some(art)
    }
}

/// The clip masks `segment` lists, in order.
#[must_use]
pub fn segment_masks(draft: &Draft, segment: &Segment) -> Vec<ListedMask> {
    listed_masks(draft, segment, MASK)
}

/// The masks on `segment`'s colour work, in order.
#[must_use]
pub fn segment_color_masks(draft: &Draft, segment: &Segment) -> Vec<ListedMask> {
    listed_masks(draft, segment, COLOR_MASK)
}

/// Every mask of `kind` that `segment` lists, in its order. A record whose
/// fields do not read is left out, and still holds its place for keys.
#[must_use]
pub fn listed_masks(draft: &Draft, segment: &Segment, kind: &str) -> Vec<ListedMask> {
    let mut masks = Vec::new();
    let mut seen = 0_usize;
    for id in &segment.extra_material_refs {
        let Some(MaterialRef::Other(raw)) = draft.materials.get(id.as_str()) else {
            continue;
        };
        if raw.kind != kind {
            continue;
        }
        // The first clip mask keys under the plain names, read or not, as
        // the requests count places. Colour masks always key under their
        // records, so they never take a clip mask's keys.
        let first = seen == 0 && kind == MASK;
        seen += 1;
        if let Some(mask) = Mask::from_fields(&raw.fields) {
            let art = MaskArt::from_fields(&raw.fields).filter(|art| art.shape() == mask.shape);
            masks.push(ListedMask {
                id: id.clone(),
                mask,
                first,
                art,
            });
        }
    }
    masks
}

/// `segment`'s masks of `kind` as their keys move them at timeline `time`.
#[must_use]
pub fn masks_at(draft: &Draft, segment: &Segment, kind: &str, time: Micros) -> Vec<Mask> {
    listed_masks(draft, segment, kind)
        .iter()
        .map(|listed| listed.at(segment, &draft.keyframe_graph_list, time))
        .collect()
}

/// 1 inside a shape whose edge is at `value` 1, soft for `soft` past it.
fn edge(value: f32, soft: f32) -> f32 {
    smoothstep(1.0 + soft, 1.0 - soft, value)
}

fn smoothstep(low: f32, high: f32, value: f32) -> f32 {
    let t = ((value - low) / (high - low)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The map from a canvas pixel to a layer's own frame, where a mask's
/// shape is measured: `((a·x + b·y + c) / w, (d·x + e·y + f) / w)` with
/// `w = g·x + h·y + i`. A flat layer's has `(g, h, i)` = `(0, 0, 1)`; a
/// layer seen at an angle through the camera divides, and has no point of
/// its own where `w` is 0 or less, behind the camera.
pub type MaskFrame = [f32; 9];

/// The frame `(a·x + b·y + c, d·x + e·y + f)` of a flat layer.
#[must_use]
pub const fn flat_frame([a, b, c, d, e, f]: [f32; 6]) -> MaskFrame {
    [a, b, c, d, e, f, 0.0, 0.0, 1.0]
}

/// The layer point at canvas point `(x, y)`: nothing behind the camera.
#[must_use]
pub fn frame_point(frame: MaskFrame, x: f32, y: f32) -> Option<(f32, f32)> {
    let [a, b, c, d, e, f, g, h, i] = frame;
    let w = g * x + h * y + i;
    if !(w.is_finite() && w > 0.0) {
        return None;
    }
    Some(((a * x + b * y + c) / w, (d * x + e * y + f) / w))
}

/// `frame` read from a canvas `sx` and `sy` times the size each way.
#[must_use]
pub fn scaled_frame(frame: MaskFrame, sx: f32, sy: f32) -> MaskFrame {
    let [a, b, c, d, e, f, g, h, i] = frame;
    [a / sx, b / sy, c, d / sx, e / sy, f, g / sx, h / sy, i]
}

/// A mask placed on the canvas: `frame` takes a canvas pixel to the
/// layer's own frame, where the shape is measured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanvasMask {
    pub mask: Mask,
    pub frame: MaskFrame,
    /// The layer's own shape, width over height.
    pub aspect: f32,
}

impl CanvasMask {
    /// How much of the layer's work shows at canvas pixel centre `(x, y)`.
    /// Behind the camera the layer is not drawn, and the mask keeps
    /// nothing.
    #[must_use]
    pub fn coverage_at(&self, x: f32, y: f32) -> f32 {
        frame_point(self.frame, x, y).map_or(0.0, |(u, v)| {
            self.mask.coverage(u, v, self.aspect).clamp(0.0, 1.0)
        })
    }

    /// The [`CANVAS_MASK_FLOATS`] numbers [`MASK_WGSL`]'s `CanvasMask`
    /// holds.
    #[must_use]
    pub fn uniform(&self) -> [f32; CANVAS_MASK_FLOATS] {
        let [a, b, c, d, e, f, g, h, i] = self.frame;
        let shape = MaskShape::ALL
            .iter()
            .position(|shape| *shape == self.mask.shape)
            .unwrap_or_default();
        let m = &self.mask;
        #[allow(clippy::cast_precision_loss)]
        let shape = shape as f32;
        [
            a,
            b,
            c,
            d,
            e,
            f,
            shape,
            if m.invert { 1.0 } else { 0.0 },
            m.x,
            m.y,
            m.width,
            m.height,
            m.rotation,
            m.feather,
            m.round,
            if m.true_shape { self.aspect } else { 0.0 },
            g,
            h,
            i,
            0.0,
        ]
    }
}

/// Floats in [`MASK_WGSL`]'s `CanvasMask`.
pub const CANVAS_MASK_FLOATS: usize = 20;

/// [`Mask::coverage`] for a GPU pass, measured at a canvas pixel through a
/// [`CanvasMask`]. Kept beside the CPU arithmetic so the two change
/// together.
pub const MASK_WGSL: &str = include_str!("../shaders/mask.wgsl");

#[cfg(test)]
mod tests {
    use cutlass_model::{Draft, MaterialId, RawMaterial, Segment, TimeRange};

    use cutlass_model::{CommonKeyframe, CommonKeyframeGroup, MASK_KEYS, Micros, mask_key};
    use serde_json::json;

    use super::{
        COLOR_MASK, MASK, Mask, MaskMode, MaskShape, apply_masks, masks_at, segment_color_mask,
        segment_mask, segment_masks, stack_coverage,
    };

    /// A draft whose clip `s` lists `masks` as records `m0`, `m1`, …
    fn listing(masks: &[Mask]) -> (Draft, Segment) {
        let mut draft = Draft::empty("D");
        let mut segment = Segment::new("s", "x", TimeRange::new(0, 1_000_000));
        for (index, mask) in masks.iter().enumerate() {
            let id = MaterialId::new(format!("m{index}"));
            draft.materials.common_mask.push(RawMaterial {
                id: id.clone(),
                kind: MASK.to_owned(),
                fields: mask.to_fields(),
            });
            segment.extra_material_refs.push(id);
        }
        (draft, segment)
    }

    fn key(name: &str, offset: i64, value: f64) -> CommonKeyframeGroup {
        CommonKeyframeGroup {
            property_type: name.to_owned(),
            keyframe_list: vec![CommonKeyframe {
                id: format!("k-{name}"),
                time_offset: Micros(offset),
                values: vec![value],
                ..CommonKeyframe::default()
            }],
            ..CommonKeyframeGroup::default()
        }
    }

    #[test]
    fn each_shape_keeps_its_middle_and_drops_its_corner() {
        for shape in MaskShape::ALL {
            let mask = Mask::new(shape);
            let middle = if shape == MaskShape::Linear {
                mask.coverage(0.0, -0.5, 1.0)
            } else {
                mask.coverage(0.0, 0.0, 1.0)
            };
            assert!(middle > 0.99, "{shape:?} {middle}");
            assert!(mask.coverage(0.95, 0.95, 1.0) < 0.01, "{shape:?}");
            let inverted = Mask {
                invert: true,
                ..mask
            };
            assert!(inverted.coverage(0.95, 0.95, 1.0) > 0.99, "{shape:?}");
        }
    }

    #[test]
    fn the_mask_moves_turns_and_feathers() {
        let circle = Mask {
            x: 0.5,
            width: 0.2,
            height: 0.2,
            ..Mask::new(MaskShape::Circle)
        };
        assert!(circle.coverage(0.5, 0.0, 1.0) > 0.99);
        assert!(circle.coverage(0.0, 0.0, 1.0) < 0.01);
        let line = Mask {
            rotation: 90.0,
            ..Mask::new(MaskShape::Linear)
        };
        // Turned a quarter, the line keeps the right side.
        assert!(
            line.coverage(0.5, 0.0, 1.0) > 0.99,
            "{}",
            line.coverage(0.5, 0.0, 1.0)
        );
        assert!(line.coverage(-0.5, 0.0, 1.0) < 0.01);
        let soft = Mask {
            feather: 1.0,
            ..Mask::new(MaskShape::Rectangle)
        };
        let half = soft.coverage(0.5, 0.0, 1.0);
        assert!(half > 0.3 && half < 0.7, "{half}");
        let star = Mask::new(MaskShape::Star);
        assert!(star.coverage(0.0, 0.45, 1.0) > 0.99, "a point is kept");
        assert!(
            star.coverage(0.0, -0.45, 1.0) < 0.01,
            "between two points is not"
        );
    }

    #[test]
    fn apply_multiplies_and_the_draft_round_trips() {
        let mask = Mask::new(MaskShape::Rectangle);
        let mut rgba = [200, 100, 50, 255].repeat(4);
        mask.apply(1.0, &mut rgba, 2, |x, _| {
            Some((if x < 1.0 { 0.0 } else { 0.9 }, 0.0))
        });
        assert_eq!(&rgba[..4], &[200, 100, 50, 255]);
        assert_eq!(&rgba[4..8], &[0, 0, 0, 0]);

        let mut draft = Draft::empty("D");
        let stored = Mask {
            feather: 0.3,
            invert: true,
            ..Mask::new(MaskShape::Heart)
        };
        draft.materials.common_mask.push(RawMaterial {
            id: MaterialId::new("m"),
            kind: MASK.to_owned(),
            fields: stored.to_fields(),
        });
        let mut segment = Segment::new("s", "x", TimeRange::new(0, 1));
        segment.extra_material_refs.push(MaterialId::new("m"));
        assert_eq!(segment_mask(&draft, &segment), Some(stored));
        assert!(
            !Mask {
                feather: 3.0,
                ..stored
            }
            .is_valid()
        );
        assert_eq!(segment_color_mask(&draft, &segment), None);
        draft.materials.common_mask[0].kind = COLOR_MASK.to_owned();
        assert_eq!(segment_mask(&draft, &segment), None);
        assert_eq!(segment_color_mask(&draft, &segment), Some(stored));
    }

    #[test]
    fn limit_keeps_the_change_inside_and_the_old_pixel_outside() {
        let mask = Mask::new(MaskShape::Rectangle);
        let before = [100, 100, 100, 255].repeat(2);
        let mut after = [200, 50, 0, 255].repeat(2);
        mask.limit(1.0, &before, &mut after, 2, |x, _| {
            Some((if x < 1.0 { 0.0 } else { 0.9 }, 0.0))
        });
        assert_eq!(&after[..4], &[200, 50, 0, 255]);
        assert_eq!(&after[4..], &[100, 100, 100, 255]);
    }

    #[test]
    fn masks_join_in_order_by_their_modes() {
        // Two circles side by side, half the clip apart.
        let left = Mask {
            x: -0.5,
            width: 0.3,
            height: 0.3,
            ..Mask::new(MaskShape::Circle)
        };
        let right = Mask { x: 0.5, ..left };
        let both = Mask {
            width: 0.9,
            height: 0.3,
            ..Mask::new(MaskShape::Rectangle)
        };
        let at = |masks: &[Mask], u: f32| stack_coverage(masks, u, 0.0, 1.0);
        // None keeps all; one that adds keeps itself.
        assert_eq!(at(&[], 0.9), 1.0);
        assert!(at(&[left], -0.5) > 0.99 && at(&[left], 0.5) < 0.01);
        // Add: both circles.
        let added = [left, right];
        assert!(at(&added, -0.5) > 0.99 && at(&added, 0.5) > 0.99);
        assert!(at(&added, 0.0) < 0.01);
        // Subtract: the wide box less the right circle.
        let taken = [
            both,
            Mask {
                mode: MaskMode::Subtract,
                ..right
            },
        ];
        assert!(at(&taken, -0.5) > 0.99 && at(&taken, 0.0) > 0.99);
        assert!(at(&taken, 0.5) < 0.01);
        // Intersect: only where the box and the left circle meet.
        let met = [
            both,
            Mask {
                mode: MaskMode::Intersect,
                ..left
            },
        ];
        assert!(at(&met, -0.5) > 0.99);
        assert!(at(&met, 0.0) < 0.01 && at(&met, 0.5) < 0.01);
        // Order counts: taking away first, then adding, keeps the circle
        // the subtraction took.
        let reordered = [
            Mask {
                mode: MaskMode::Subtract,
                ..right
            },
            Mask {
                mode: MaskMode::Add,
                ..right
            },
        ];
        assert!(at(&reordered, 0.5) > 0.99);
        // A first mask that takes away keeps all of the clip but itself.
        let alone = [Mask {
            mode: MaskMode::Subtract,
            ..left
        }];
        assert!(at(&alone, -0.5) < 0.01 && at(&alone, 0.5) > 0.99);
        // Through the picture, as one mask did.
        let mut rgba = [200, 100, 50, 255].repeat(3);
        apply_masks(&added, 1.0, &mut rgba, 3, |x, _| {
            Some(([-0.5, 0.0, 0.5][x as usize], 0.0))
        });
        assert_eq!(
            rgba,
            [[200, 100, 50, 255], [0, 0, 0, 0], [200, 100, 50, 255]].concat()
        );
    }

    #[test]
    fn a_clip_lists_its_masks_in_order_and_each_keys_on_its_own() {
        let first = Mask::new(MaskShape::Circle);
        let second = Mask {
            mode: MaskMode::Subtract,
            ..Mask::new(MaskShape::Star)
        };
        let (mut draft, mut segment) = listing(&[first, second]);
        // A record that does not read sits between and is left out.
        draft.materials.common_mask.push(RawMaterial {
            id: MaterialId::new("bad"),
            kind: MASK.to_owned(),
            fields: serde_json::Map::from_iter([("shape".to_owned(), json!("blob"))]),
        });
        segment
            .extra_material_refs
            .insert(1, MaterialId::new("bad"));
        let listed = segment_masks(&draft, &segment);
        assert_eq!(listed.len(), 2);
        assert_eq!((listed[0].mask, listed[0].first), (first, true));
        assert_eq!((listed[1].mask, listed[1].first), (second, false));
        assert_eq!(listed[0].key_record(), None);
        assert_eq!(listed[1].key_record(), Some("m1"));
        assert_eq!(segment_mask(&draft, &segment), Some(first));

        // The plain keys move the first; the marked ones the second.
        let x = MASK_KEYS[0];
        segment.common_keyframes.push(key(x, 0, 0.25));
        segment
            .common_keyframes
            .push(key(&mask_key(x, Some("m1")), 0, -0.75));
        let moved = masks_at(&draft, &segment, MASK, Micros(0));
        assert_eq!(moved.len(), 2);
        assert!((moved[0].x - 0.25).abs() < 1e-6);
        assert!((moved[1].x + 0.75).abs() < 1e-6);
        assert_eq!(moved[1].mode, MaskMode::Subtract);
    }

    #[test]
    fn a_record_without_a_mode_adds_and_a_mode_that_does_not_read_is_refused() {
        let mask = Mask::new(MaskShape::Rectangle);
        let mut fields = mask.to_fields();
        assert_eq!(fields.get("mode"), Some(&json!("add")));
        fields.remove("mode");
        assert_eq!(Mask::from_fields(&fields), Some(mask));
        fields.insert("mode".to_owned(), json!("intersect"));
        assert_eq!(
            Mask::from_fields(&fields).map(|mask| mask.mode),
            Some(MaskMode::Intersect)
        );
        fields.insert("mode".to_owned(), json!("blend"));
        assert_eq!(Mask::from_fields(&fields), None);
        // The request's JSON may leave the mode out.
        let read: Mask = serde_json::from_value(json!({
            "shape": "circle", "x": 0.0, "y": 0.0, "width": 0.5, "height": 0.5,
            "rotation": 0.0, "feather": 0.0, "round": 0.0, "invert": false
        }))
        .unwrap();
        assert_eq!(read.mode, MaskMode::Add);
    }

    /// A mask of `shape` measured the old way: the arithmetic every mask
    /// had before [`Mask::true_shape`], kept here to hold it still.
    fn old_way(m: &Mask, u: f32, v: f32) -> f32 {
        let (sin, cos) = m.rotation.to_radians().sin_cos();
        let (du, dv) = (u - m.x, v - m.y);
        let (a, b) = (cos * du + sin * dv, -sin * du + cos * dv);
        let soft = m.feather * 0.5 + 1e-4;
        match m.shape {
            MaskShape::Linear => super::smoothstep(soft, -soft, b),
            MaskShape::Mirror => super::smoothstep(m.height + soft, m.height - soft, b.abs()),
            MaskShape::Circle => super::edge(
                ((a / m.width).powi(2) + (b / m.height).powi(2)).sqrt(),
                soft / m.width.min(m.height),
            ),
            _ => {
                let corner = m.round * m.width.min(m.height);
                let (qx, qy) = (a.abs() - (m.width - corner), b.abs() - (m.height - corner));
                let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
                super::smoothstep(soft, -soft, outside + qx.max(qy).min(0.0) - corner)
            }
        }
    }

    #[test]
    fn a_mask_made_before_true_shapes_is_worked_out_as_it_was() {
        for shape in [
            MaskShape::Linear,
            MaskShape::Mirror,
            MaskShape::Circle,
            MaskShape::Rectangle,
        ] {
            let mut stored = Mask {
                x: 0.1,
                width: 0.6,
                height: 0.3,
                rotation: 33.0,
                feather: 0.2,
                round: 0.4,
                ..Mask::new(shape)
            }
            .to_fields();
            stored.remove("true_shape");
            let old = Mask::from_fields(&stored).unwrap();
            assert!(!old.true_shape);
            // Read and written back, it does not become a new one.
            assert_eq!(old.to_fields(), stored);
            for step in 0..400_u16 {
                let (u, v) = (
                    f32::from(step % 20) / 10.0 - 0.95,
                    f32::from(step / 20) / 10.0 - 0.95,
                );
                assert_eq!(
                    old.coverage(u, v, 9.0 / 16.0),
                    old_way(&old, u, v),
                    "{shape:?}"
                );
            }
        }
    }

    /// Where on a clip `w` by `h` pixels `mask` keeps pixel `(x, y)` from
    /// its middle, y up.
    fn at_pixel(mask: &Mask, (w, h): (f32, f32), x: f32, y: f32) -> f32 {
        mask.coverage(x / w * 2.0, y / h * 2.0, w / h)
    }

    #[test]
    fn a_turned_mask_leans_its_own_angle_on_a_clip_of_any_shape() {
        for size in [(1080.0, 1920.0), (1920.0, 1080.0), (1000.0, 1000.0)] {
            let line = Mask {
                rotation: 45.0,
                ..Mask::new(MaskShape::Linear)
            };
            // Its edge runs along y = x: either side of it, kept or not.
            for along in [-400.0, -100.0, 0.0, 100.0, 400.0] {
                assert!(at_pixel(&line, size, along + 3.0, along - 3.0) > 0.99);
                assert!(at_pixel(&line, size, along - 3.0, along + 3.0) < 0.01);
            }
            // A quarter turn swaps a rectangle's sides, pixels for pixels.
            let card = Mask {
                width: 0.4,
                height: 0.2,
                ..Mask::new(MaskShape::Rectangle)
            };
            let turned = Mask {
                rotation: 90.0,
                ..card
            };
            let (half_w, half_h) = (0.2 * size.0, 0.1 * size.1);
            assert!(at_pixel(&card, size, half_w - 3.0, 0.0) > 0.99);
            assert!(at_pixel(&turned, size, 0.0, half_w - 3.0) > 0.99);
            assert!(at_pixel(&turned, size, 0.0, half_w + 3.0) < 0.01);
            assert!(at_pixel(&turned, size, half_h + 3.0, 0.0) < 0.01);
        }
    }

    #[test]
    fn a_round_corner_and_a_feather_are_as_wide_as_they_are_high() {
        let size = (1080.0, 1920.0);
        let card = Mask {
            width: 0.8,
            height: 0.8,
            round: 0.4,
            ..Mask::new(MaskShape::Rectangle)
        };
        // The corner's middle is 0.4 of the shorter half side in from both.
        let (half_w, half_h, corner) = (432.0, 768.0, 0.4 * 432.0);
        let (cx, cy) = (half_w - corner, half_h - corner);
        for degrees in [1.0_f32, 20.0, 45.0, 70.0, 89.0] {
            let (sin, cos) = degrees.to_radians().sin_cos();
            let at = |r: f32| at_pixel(&card, size, cx + r * cos, cy + r * sin);
            assert!(at(corner - 2.0) > 0.99, "{degrees}");
            assert!(at(corner + 2.0) < 0.01, "{degrees}");
        }
        // Softened, it fades over as many pixels at its side as at its top.
        let soft = Mask {
            feather: 0.2,
            round: 0.0,
            ..card
        };
        for out in [-50.0, -20.0, 0.0, 20.0, 50.0] {
            let side = at_pixel(&soft, size, half_w + out, 0.0);
            let top = at_pixel(&soft, size, 0.0, half_h + out);
            assert!((side - top).abs() < 1e-3, "{out}: {side} {top}");
            let oval = Mask {
                shape: MaskShape::Circle,
                ..soft
            };
            let side = at_pixel(&oval, size, half_w + out, 0.0);
            let top = at_pixel(&oval, size, 0.0, half_h + out);
            assert!((side - top).abs() < 1e-3, "oval {out}: {side} {top}");
        }
    }

    #[test]
    fn a_request_that_does_not_say_makes_a_true_mask() {
        let mask: Mask = serde_json::from_value(json!({
            "shape": "circle", "x": 0.0, "y": 0.0, "width": 0.5, "height": 0.5,
            "rotation": 0.0, "feather": 0.0, "round": 0.0, "invert": false
        }))
        .unwrap();
        assert!(mask.true_shape);
        assert_eq!(mask.to_fields()["true_shape"], json!(true));
        assert_eq!(Mask::from_fields(&mask.to_fields()), Some(mask));
    }
}
