//! Text segments for one evaluated frame.
//!
//! The font bytes come from [`crate::Fonts`]. This module does not open
//! `font_path`. A missing face, a refused run, a hidden track, or a segment
//! that does not cover the time contributes nothing. The text picture is
//! placed with the segment clip, including its line keyframes.
//!
//! Word columns replace `content`. Those glyphs are the caption sample.
//! The caption's style pages the words and sets each word's color, box,
//! size and lift; rotation is not applied.

use cutlass_captions::{CaptionQuery, KeywordRange, RangeStyles, Rgba, sample_caption};
use cutlass_engine::DisplayQuarter;
use std::collections::HashMap;

use cutlass_gpu::{Affine, Placement, Projective};
use cutlass_model::{
    BloomParams, Clip, Draft, LetterPose, LetterStep, MaterialRef, MaterialText, Micros, Segment,
    SegmentId, TrackAttribute, UniformScale, WordColumns,
};
use cutlass_picture::{CpuBytes, Picture, PictureSource, Sample};
use cutlass_text::{FaceSource, GlyphLook, StyledFace, TextCache, TextSource, text_fill};

use crate::Fonts;
use crate::gpu::{GpuLayer, GpuSource};
use crate::media::solid::Placing;
use crate::media::{PictureTransform, place_with, posed_transform};

pub(crate) struct TextLayer {
    pub(crate) paint_layer: i32,
    pub(crate) track_index: usize,
    pub(crate) segment_index: usize,
    pub(crate) placed: PlacedText,
}

pub(crate) struct PlacedText {
    /// The text drawn tight around its glyphs, before placement.
    raster: CpuBytes,
    /// Which part of the text's picture `raster` is; `None` for all of it.
    part: Option<Part>,
    width: u32,
    height: u32,
    transform: PictureTransform,
}

/// The part of a text's picture that is drawn when the whole is too large.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Part {
    /// Its top left in the whole picture's pixels.
    from: (u32, u32),
    /// The whole picture's size.
    whole: (u32, u32),
    /// How far past a pixel the letters still color it: a pixel nearer
    /// than this to the part's edge may miss some of a shadow or a glow.
    reach: u32,
}

impl Part {
    /// Canvas pixel centre to this part's pixels, for the whole placed by
    /// `transform`.
    fn place(&self, transform: PictureTransform, canvas: (u32, u32)) -> Option<Projective> {
        let map = crate::media::gpu_place(transform.unrounded(self.whole), self.whole, canvas)?;
        let from = (f64::from(self.from.0), f64::from(self.from.1));
        Some(crate::media::counted_from(map, from))
    }

    /// Whether the pixels `needed` of the whole picture are all in this
    /// part, `size` wide and tall.
    fn holds(&self, needed: [u32; 4], size: (u32, u32)) -> bool {
        let [left, top, right, bottom] = needed;
        self.from.0 <= left
            && self.from.1 <= top
            && right <= self.from.0 + size.0
            && bottom <= self.from.1 + size.1
    }
}

impl PictureSource for PlacedText {
    fn sample(&self, _time: Micros) -> Sample {
        if let Some(part) = self.part {
            let canvas = (self.width, self.height);
            let Some(map) = part.place(self.transform, canvas) else {
                return Sample::Miss;
            };
            return crate::media::sample_projective(
                self.width,
                self.height,
                &self.raster,
                map,
                self.transform.opacity(),
            );
        }
        place_with(
            self.width,
            self.height,
            self.raster.clone(),
            self.transform,
            DisplayQuarter::Zero,
        )
    }
}

impl PlacedText {
    /// `raster` placed on a canvas `canvas` wide and tall by `transform`.
    pub(crate) const fn new(
        raster: CpuBytes,
        canvas: (u32, u32),
        transform: PictureTransform,
    ) -> Self {
        Self {
            raster,
            part: None,
            width: canvas.0,
            height: canvas.1,
            transform,
        }
    }

    /// See [`crate::media::depth_row`].
    pub(crate) fn depth_row(&self) -> Option<[f64; 3]> {
        let size = self.part.map_or_else(
            || (self.raster.width(), self.raster.height()),
            |part| part.whole,
        );
        crate::media::depth_row(self.transform, size, (self.width, self.height))
    }

    /// The raster as a GPU layer, placed as [`PictureSource::sample`] places
    /// it, so the canvas-sized picture is never built.
    pub(crate) fn gpu(&self) -> Option<Vec<GpuLayer>> {
        let size = (self.raster.width(), self.raster.height());
        let canvas = (self.width, self.height);
        let placing = match self.part {
            Some(part) => Placing::Plane(part.place(self.transform, canvas)?),
            None => Placing::of(self.transform, size, canvas)?,
        };
        let placement = Placement {
            to_picture: placing.to_picture(),
            picture: size,
            to_oriented: Affine::IDENTITY,
            oriented: size,
            to_texture: Affine::IDENTITY,
            opacity: f64::from(self.transform.opacity()) / 255.0,
        };
        Some(placing.layers(GpuLayer {
            source: GpuSource::Rgba(self.raster.clone()),
            placement,
            backdrop: None,
        }))
    }
}

/// A still title's picture: the density asked for, the density it was
/// drawn at, which is lower when the title is too large to draw at what
/// was asked, and the picture, with which part of the title's it is.
pub(crate) type KeptTitle = (f64, f64, CpuBytes, Option<Part>);

/// Text rasters kept from frame to frame within one revision of a draft.
pub(crate) struct KeptText<'a> {
    /// A still title's picture, by its clip.
    pub(crate) titles: &'a mut HashMap<SegmentId, KeptTitle>,
    /// A caption's last picture, with a key for what went into it and the
    /// density it was drawn at.
    pub(crate) captions: &'a mut HashMap<SegmentId, (u64, f64, CpuBytes)>,
    /// How many times its size the canvas is shown at, 1 or more.
    pub(crate) shown_scale: f64,
}

/// The glyph images and layouts every draft's text shares. They are kept
/// by what they were made from, so nothing here goes stale with an edit.
fn text_cache() -> &'static TextCache {
    static CACHE: std::sync::OnceLock<TextCache> = std::sync::OnceLock::new();
    CACHE.get_or_init(TextCache::new)
}

/// The most picture pixels a title drawn whole has to each pixel it would
/// be shown at unscaled. Past it only the part on the canvas is drawn.
const MAX_DENSITY: f64 = 8.0;
/// The largest face, in pixels, a title is drawn whole with to keep it
/// sharp.
const MAX_FACE_PX: f64 = 1_024.0;
/// The most pixels the part of a title on the canvas is drawn with, when
/// that is more than [`PART_CANVASES`] of the canvas.
const PART_PIXELS: f64 = 8_000_000.0;
/// The canvases of pixels the part may take: a canvas turned by an eighth
/// reaches over a little more than two in the title's own rows.
const PART_CANVASES: f64 = 2.5;
/// The part drawn starts and ends on a multiple of this, so a title that
/// creeps along is not drawn again at every frame.
const PART_STEP: u32 = 64;
/// Pixels drawn past the canvas's edge, which reading between pixels needs.
const PART_MARGIN: f64 = 4.0;

/// Text segments covering `time`, placed. A title is drawn at its scale, so
/// one scaled up keeps sharp edges; its raster is kept in `rasters` for its
/// segment with that density, so a later frame of the same revision and
/// scale does not lay it out and draw it again. A caption changes with
/// time: its picture is kept with a key for what was drawn, and drawn
/// again when a word lights up or the page turns. Glyph images and
/// layouts are kept for every title and caption alike.
pub(crate) fn text_layers(
    draft: &Draft,
    fonts: &dyn Fonts,
    width: u32,
    height: u32,
    time: Micros,
    kept: KeptText<'_>,
) -> Vec<TextLayer> {
    let painted = crate::media::painted(draft, time, (width, height));
    let KeptText {
        titles: rasters,
        captions,
        shown_scale,
    } = kept;
    let mut layers = Vec::new();
    for (track_index, track) in draft.tracks.iter().enumerate() {
        if track.attribute.contains(TrackAttribute::HIDE) {
            continue;
        }
        for (segment_index, segment) in track.segments.iter().enumerate() {
            if !segment.visible {
                continue;
            }
            if !covers(segment.target.start.0, segment.target.duration.0, time.0) {
                continue;
            }
            let Some(MaterialRef::Text(stored)) = draft.materials.get(segment.material_id.as_str())
            else {
                continue;
            };
            // Keyed letters take their color and style at `time`, and are
            // drawn for each frame and not kept.
            let graphs = &draft.keyframe_graph_list;
            let colored =
                cutlass_model::text_color_at(segment, graphs, time).map(|rgb| recolor(stored, rgb));
            let styled = cutlass_model::text_style_at(
                colored.as_ref().unwrap_or(stored),
                segment,
                graphs,
                time,
            );
            let keyed =
                (colored.is_some() || styled.is_some() || cutlass_model::glow_keyed(segment))
                    .then_some(());
            let material = styled.as_ref().or(colored.as_ref()).unwrap_or(stored);
            // Text with no face draws nothing; the log says so once.
            if material.font_path.is_empty() {
                logged::<(), _>("text", segment, Err("it has no font file"));
                continue;
            }
            let Some(face) = fonts.face(&material.font_path) else {
                logged::<(), _>("text", segment, Err("its font file is not here"));
                continue;
            };
            let Some((clip, uniform)) = cutlass_model::animated_at(draft, segment, time) else {
                continue;
            };
            let Some(transform) = posed_transform(draft, time, &clip, &uniform, width, height)
                .map(PictureTransform::native)
            else {
                continue;
            };
            if transform.omitted() {
                continue;
            }
            let (raster, part, transform) = if words_present(material) {
                let mut wanted = density(&clip, &uniform, shown_scale, material.font_size);
                let most = most_density(material.font_size);
                // A caption in 3D is drawn as large as its camera shows
                // it, sized by its last picture, else by a first one.
                let in_3d = transform.depth().is_some();
                let stretched = |wanted: f64, drawn: f64, bytes: &CpuBytes| {
                    let base = |edge: u32| {
                        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                        let edge = (f64::from(edge) / drawn.max(1.0)).round().max(1.0) as u32;
                        edge
                    };
                    let base = (base(bytes.width()), base(bytes.height()));
                    let stretch = crate::media::camera_stretch(transform, base, (width, height))
                        .map(|stretch| stretch * shown_scale);
                    crate::media::stretched_density(wanted, stretch, most)
                };
                if in_3d && let Some((_, drawn, bytes)) = captions.get(&segment.id) {
                    wanted = stretched(wanted, *drawn, bytes);
                }
                let glow = glow(draft, segment, time);
                // A caption whose style is keyed is another picture at
                // every frame, and is not kept.
                let mut draw = |density: f64| {
                    caption_picture(
                        Faces { fonts, face },
                        &Shown {
                            material,
                            glow: glow.as_ref(),
                            segment,
                            time,
                            density,
                            canvas_width: f64::from(width),
                        },
                        keyed.is_none().then_some(&mut *captions),
                    )
                };
                let Some((mut drawn, mut bytes)) = draw(wanted) else {
                    continue;
                };
                if in_3d {
                    let better = stretched(wanted, drawn, &bytes);
                    if better > wanted
                        && let Some(again) = draw(better)
                    {
                        (drawn, bytes) = again;
                    }
                }
                let streak = Streaking::at(draft, segment, &clip, &uniform, time);
                (streak.apply(bytes, drawn), None, transform.dense(drawn))
            } else {
                let mut wanted = shown_density(&clip, &uniform, shown_scale);
                // A title in 3D is drawn as large as its camera shows it.
                if transform.depth().is_some() {
                    let canvas = (width, height);
                    let stretch =
                        title_size(draft, fonts, segment, material, time).and_then(|base| {
                            let most = crate::media::camera_stretch(transform, base, canvas)?
                                * shown_scale;
                            let seen = crate::media::seen_stretch(transform, base, canvas)
                                .map(|seen| seen * shown_scale);
                            // No picture is drawn larger than whole ones are
                            // for what is off the canvas.
                            let whole = most_density(material.font_size);
                            Some(seen.map_or(most, |seen| most.min(seen.max(whole))))
                        });
                    if let Some(stretch) = stretch.filter(|stretch| *stretch > wanted) {
                        wanted = stepped(stretch);
                    }
                }
                let glow = glow(draft, segment, time);
                // Letters on the move are drawn for each frame and not kept.
                let motion = Motion {
                    steps: cutlass_model::letters_at(draft, segment, time),
                    // A title being typed shows more of itself as time goes.
                    typed: cutlass_model::typed_at(
                        material,
                        segment,
                        &draft.keyframe_graph_list,
                        time,
                    ),
                    streak: Streaking::at(draft, segment, &clip, &uniform, time),
                };
                let title = Title {
                    faces: Faces { fonts, face },
                    material,
                    glow: glow.as_ref(),
                    segment,
                    time,
                    motion: &motion,
                };
                let still = motion.steps.is_empty() && keyed.is_none() && motion.typed.is_none();
                let kept = rasters
                    .get(&segment.id)
                    .filter(|(_, _, _, part)| still && !(motion.streak.moving() && part.is_some()));
                let Some((asked, drawn, bytes, part)) =
                    title_picture(&title, wanted, transform, (width, height), kept)
                else {
                    continue;
                };
                if still {
                    let kept = (asked, drawn, bytes.clone(), part);
                    rasters.insert(segment.id.clone(), kept);
                }
                // Its rest is what is kept: a streak is drawn from it.
                let bytes = motion.streak.apply(bytes, drawn);
                (bytes, part, transform.dense(drawn))
            };
            layers.push(TextLayer {
                paint_layer: painted.at(track_index, segment_index),
                track_index,
                segment_index,
                placed: PlacedText {
                    raster,
                    part,
                    width,
                    height,
                    transform,
                },
            });
        }
    }
    layers
}

/// How far across the canvas a streaking title comes from, as a share of
/// its width.
const STREAK_REACH: f64 = 0.42;

/// How a title or caption streaks in or out at a moment.
#[derive(Clone, Copy)]
struct Streaking {
    streak: cutlass_text::Streak,
    /// How far it comes from, in shown pixels at density 1.
    reach: f64,
}

impl Streaking {
    fn at(
        draft: &Draft,
        segment: &Segment,
        clip: &Clip,
        uniform: &UniformScale,
        time: Micros,
    ) -> Self {
        let away = cutlass_model::streak_at(draft, segment, time);
        let scale = if uniform.on {
            uniform.value.abs()
        } else {
            clip.scale.x.abs()
        };
        // It comes as far across the canvas whatever its own scale, short
        // of a scale so small that its picture would be all trail.
        Self {
            streak: cutlass_text::Streak {
                away: away.abs(),
                from_left: away < 0.0,
            },
            reach: STREAK_REACH * f64::from(draft.canvas_config.width) / scale.max(0.25),
        }
    }

    /// Whether the title is off its place.
    fn moving(self) -> bool {
        self.streak.away > 0.0
    }

    /// `picture`, drawn with `density` pixels to each shown pixel, streaked.
    fn apply(self, picture: CpuBytes, density: f64) -> CpuBytes {
        if !self.moving() {
            return picture;
        }
        cutlass_text::streaked(picture, self.streak, self.reach * density)
    }
}

/// `material` with its letters, and every rich range's, in `rgb`.
fn recolor(material: &MaterialText, rgb: [f64; 3]) -> MaterialText {
    let mut text = material.clone();
    let byte = |unit: f64| {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let byte = (unit.clamp(0.0, 1.0) * 255.0).round() as u8;
        byte
    };
    text.text_color = format!(
        "#{:02X}{:02X}{:02X}",
        byte(rgb[0]),
        byte(rgb[1]),
        byte(rgb[2])
    );
    text.paint_rich(rgb);
    text
}

/// A title as one frame shows it.
struct Title<'a> {
    faces: Faces<'a>,
    material: &'a MaterialText,
    glow: Option<&'a BloomParams>,
    segment: &'a Segment,
    time: Micros,
    motion: &'a Motion,
}

impl Title<'_> {
    /// The title laid out with `density` pixels to each shown pixel, its
    /// letters posed by the letter animations at its time, and only its
    /// typed characters showing, with its caret when lit. `zoomed` is for
    /// one that is cut before it is drawn.
    fn source(&self, density: f64, zoomed: bool) -> Option<TextSource> {
        let mut larger = self.material.clone();
        larger.font_size *= density;
        larger.line_max_width *= density;
        let open = if zoomed {
            TextSource::open_zoomed
        } else {
            TextSource::open_cached
        };
        let opened = open(
            self.faces.face,
            None,
            &larger,
            self.glow,
            self.segment,
            &self.faces,
            text_cache(),
        );
        // One too large to draw this densely is drawn another way.
        let mut source = if density > 1.0 {
            opened.ok()?
        } else {
            logged("title", self.segment, opened)?
        };
        let steps = &self.motion.steps;
        if !steps.is_empty() {
            let poses = source
                .letters()
                .iter()
                .map(|letter| {
                    steps
                        .iter()
                        .fold(LetterPose::REST, |pose, step| pose.then(step.pose(*letter)))
                })
                .collect();
            source.set_poses(poses);
        }
        if let Some(typed) = self.motion.typed {
            let caret = typed
                .caret
                .then(|| cutlass_text::text_caret(self.material))
                .flatten();
            source.set_typing(Some(typed.shown), caret);
        }
        Some(source)
    }

    /// All of it, drawn with `density` pixels to each shown pixel.
    fn whole(&self, density: f64) -> Option<CpuBytes> {
        drawn(&self.source(density, false)?, self.time)
    }

    /// The part of it a canvas shows, with `density` pixels to each shown
    /// pixel, or the most past `least` that part can have, and that
    /// density. `None` for a title that has to be drawn whole: a solid
    /// card, one whose glow has rays, one that streaks, and one the canvas
    /// does not show.
    fn part(
        &self,
        density: f64,
        least: f64,
        transform: PictureTransform,
        canvas: (u32, u32),
    ) -> Option<(f64, CpuBytes, Part)> {
        if transform.is_solid() || self.motion.streak.moving() {
            return None;
        }
        let most = PART_PIXELS.max(PART_CANVASES * f64::from(canvas.0) * f64::from(canvas.1));
        let mut density = density;
        for _ in 0..PART_TRIES {
            if density <= least {
                return None;
            }
            let Some(mut source) = self.source(density, true) else {
                density /= 2.0;
                continue;
            };
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let reach = source.soft_reach()?.ceil() as u32;
            let whole = source.size();
            let [left, top, right, bottom] =
                part_needed(transform.dense(density), whole, reach, canvas)?;
            let down = |edge: u32| edge / PART_STEP * PART_STEP;
            let up = |edge: u32, most: u32| edge.next_multiple_of(PART_STEP).min(most);
            let (left, top) = (down(left), down(top));
            let (width, height) = (up(right, whole.0) - left, up(bottom, whole.1) - top);
            let pixels = f64::from(width) * f64::from(height);
            if pixels > most || width.max(height) > cutlass_gpu::MAX_EDGE {
                let edge = f64::from(cutlass_gpu::MAX_EDGE) / f64::from(width.max(height));
                density *= (most / pixels).sqrt().min(edge).min(1.0) * 0.95;
                continue;
            }
            source.cut(left, top, width, height);
            let part = Part {
                from: (left, top),
                whole,
                reach,
            };
            return Some((density, drawn(&source, self.time)?, part));
        }
        None
    }
}

/// How many densities [`Title::part`] tries.
const PART_TRIES: usize = 8;

fn drawn(source: &TextSource, time: Micros) -> Option<CpuBytes> {
    match source.sample(time) {
        Sample::Ready(Picture::Cpu(bytes)) => Some(bytes),
        _ => None,
    }
}

/// The pixels, left, top, right and bottom, of a title's picture `whole`
/// wide and tall that have to be drawn for the canvas to show it right:
/// what it shows, and what a shadow or a glow there reaches out from.
fn part_needed(
    transform: PictureTransform,
    whole: (u32, u32),
    reach: u32,
    canvas: (u32, u32),
) -> Option<[u32; 4]> {
    let map = crate::media::gpu_place(transform.unrounded(whole), whole, canvas)?;
    let [left, top, right, bottom] = crate::media::seen_part(map, whole, canvas)?;
    let more = f64::from(reach) + PART_MARGIN;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let edge = |edge: f64, most: u32| edge.clamp(0.0, f64::from(most)) as u32;
    Some([
        edge((left - more).floor(), whole.0),
        edge((top - more).floor(), whole.1),
        edge((right + more).ceil(), whole.0),
        edge((bottom + more).ceil(), whole.1),
    ])
}

/// A title's picture with `wanted` pixels to each shown pixel, as it is
/// kept. One too large to draw whole like that is drawn where the canvas
/// shows it, and failing that whole with fewer pixels. `kept` is its last
/// picture, given back when it still serves.
fn title_picture(
    title: &Title<'_>,
    wanted: f64,
    transform: PictureTransform,
    canvas: (u32, u32),
    kept: Option<&KeptTitle>,
) -> Option<KeptTitle> {
    let serves = |(asked, drawn, bytes, part): &&KeptTitle| {
        *asked == wanted
            && part.map_or(*drawn == wanted, |part| {
                part_needed(transform.dense(*drawn), part.whole, part.reach, canvas)
                    .is_some_and(|needed| part.holds(needed, (bytes.width(), bytes.height())))
            })
    };
    if let Some(kept) = kept.filter(serves) {
        return Some(kept.clone());
    }
    let most = most_density(title.material.font_size);
    if wanted <= most
        && let Some(bytes) = title.whole(wanted)
    {
        return Some((wanted, wanted, bytes, None));
    }
    let least = if wanted > most { most } else { 1.0 };
    if let Some((drawn, bytes, part)) = title.part(wanted, least, transform, canvas) {
        return Some((wanted, drawn, bytes, Some(part)));
    }
    // What is kept whole is kept for the most a whole one is drawn with:
    // the part on the canvas is looked for again when it moves.
    let asked = wanted.min(most);
    if let Some(kept) = kept.filter(|(have, _, _, part)| *have == asked && part.is_none()) {
        return Some(kept.clone());
    }
    let draw = |density: f64| Some((asked, density, title.whole(density)?, None));
    (asked > 1.0)
        .then(|| draw(asked))
        .flatten()
        .or_else(|| draw(1.0))
}

/// How a title's letters move at a moment: the letter animations' steps,
/// how much of it is typed, and how it streaks as a whole.
struct Motion {
    steps: Vec<LetterStep>,
    streak: Streaking,
    typed: Option<cutlass_model::Typed>,
}

/// Picture pixels per shown pixel for a text drawn whole at this clip
/// scale: [`shown_density`] up to [`MAX_DENSITY`], with the face kept to
/// [`MAX_FACE_PX`].
fn density(clip: &Clip, uniform: &UniformScale, shown_scale: f64, font_size: f64) -> f64 {
    shown_density(clip, uniform, shown_scale).min(most_density(font_size))
}

/// Picture pixels per canvas pixel that leave a text at this clip scale
/// sharp on a canvas shown at `shown_scale` times its size: the larger
/// scale, [`stepped`], and at least 1.
fn shown_density(clip: &Clip, uniform: &UniformScale, shown_scale: f64) -> f64 {
    let scale = if uniform.on {
        uniform.value.abs()
    } else {
        clip.scale.x.abs().max(clip.scale.y.abs())
    } * shown_scale;
    if !scale.is_finite() || scale <= 1.0 {
        return 1.0;
    }
    stepped(scale)
}

/// `scale` up to a quarter step, or past 8 to a step of a thirty-second
/// to a sixteenth of itself, so a pinch does not redraw a title at every move.
fn stepped(scale: f64) -> f64 {
    let mut step = 0.25;
    while step * 32.0 <= scale && step < MAX_STEP {
        step *= 2.0;
    }
    (scale / step).ceil() * step
}

/// The largest step [`stepped`] takes; a text is not drawn that large.
const MAX_STEP: f64 = 65_536.0;

/// The most density a title with this face size is drawn at:
/// [`MAX_DENSITY`], with the face kept to [`MAX_FACE_PX`].
fn most_density(font_size: f64) -> f64 {
    if font_size.is_finite() && font_size > 0.0 {
        MAX_DENSITY.min((MAX_FACE_PX / font_size).max(1.0))
    } else {
        MAX_DENSITY
    }
}

/// The size a title's text picture is drawn at, before placement: tight
/// around its glyphs, as [`text_layers`] draws it. Captions change with time
/// and have none; neither has a clip whose face is missing.
#[must_use]
pub fn text_size(draft: &Draft, fonts: &dyn Fonts, segment: &Segment) -> Option<(u32, u32)> {
    let Some(MaterialRef::Text(material)) = draft.materials.get(segment.material_id.as_str())
    else {
        return None;
    };
    if material.font_path.is_empty() || words_present(material) {
        return None;
    }
    // Untimed, a keyed glow is sized as it starts.
    title_size(draft, fonts, segment, material, segment.target.start)
}

/// The size a title's or caption's text picture is drawn at `time`, before
/// placement, as [`text_layers`] draws it on a canvas of the draft's width.
/// A caption has the size of the page of words showing then, and none
/// between pages; a clip whose face is missing has none.
#[must_use]
pub fn text_size_at(
    draft: &Draft,
    fonts: &dyn Fonts,
    segment: &Segment,
    time: Micros,
) -> Option<(u32, u32)> {
    let Some(MaterialRef::Text(stored)) = draft.materials.get(segment.material_id.as_str()) else {
        return None;
    };
    // A keyed style sizes the letters as they are drawn at `time`.
    let styled = cutlass_model::text_style_at(stored, segment, &draft.keyframe_graph_list, time);
    let material = styled.as_ref().unwrap_or(stored);
    if material.font_path.is_empty() {
        return None;
    }
    if !words_present(material) {
        return title_size(draft, fonts, segment, material, time);
    }
    let face = fonts.face(&material.font_path)?;
    let canvas_width = f64::from(draft.canvas_config.width.max(1));
    let (_, bytes) = caption_picture(
        Faces { fonts, face },
        &Shown {
            material,
            glow: glow(draft, segment, time).as_ref(),
            segment,
            time,
            density: 1.0,
            canvas_width,
        },
        None,
    )?;
    let extent = bytes.extent();
    Some((extent.width, extent.height))
}

fn title_size(
    draft: &Draft,
    fonts: &dyn Fonts,
    segment: &Segment,
    material: &MaterialText,
    time: Micros,
) -> Option<(u32, u32)> {
    let face = fonts.face(&material.font_path)?;
    let glow = glow(draft, segment, time);
    let faces = Faces { fonts, face };
    let source = logged(
        "title",
        segment,
        TextSource::open_cached(
            face,
            None,
            material,
            glow.as_ref(),
            segment,
            &faces,
            text_cache(),
        ),
    )?;
    Some(source.size())
}

/// A title's letters measured as they rest at `time`, from their pixels:
/// bold, slant, curve and outline count, and shadows, glow and boxes do
/// not. `None` for a caption, whose words change as it plays, for a title
/// with no face, and for one with nothing to see.
#[must_use]
pub fn text_ink_at(
    draft: &Draft,
    fonts: &dyn Fonts,
    segment: &Segment,
    time: Micros,
) -> Option<cutlass_model::TextInk> {
    let Some(MaterialRef::Text(stored)) = draft.materials.get(segment.material_id.as_str()) else {
        return None;
    };
    let styled = cutlass_model::text_style_at(stored, segment, &draft.keyframe_graph_list, time);
    let material = styled.as_ref().unwrap_or(stored);
    if words_present(material) {
        return None;
    }
    let (width, height) = title_size(draft, fonts, segment, material, time)?;
    let motion = Motion {
        steps: Vec::new(),
        typed: None,
        streak: Streaking {
            streak: cutlass_text::Streak {
                away: 0.0,
                from_left: false,
            },
            reach: 0.0,
        },
    };
    let title = Title {
        faces: Faces {
            fonts,
            face: fonts.face(&material.font_path)?,
        },
        material,
        glow: None,
        segment,
        time,
        motion: &motion,
    };
    // Small letters are measured from a larger picture, for less than a
    // pixel between where they end and where they are said to.
    let density = (INK_FACE_PX / material.font_size.max(1.0))
        .clamp(1.0, most_density(material.font_size).max(1.0));
    let (density, mut source) = match title.source(density, false) {
        Some(source) => (density, source),
        None => (1.0, title.source(1.0, false)?),
    };
    source.bare();
    let drawn = drawn(&source, segment.target.start)?;
    let across = usize::try_from(drawn.width()).ok()?;
    let solid = drawn.rgba().iter().skip(3).step_by(4).copied().max()?;
    let covered = drawn.rgba().as_chunks::<4>().0;
    let mut edges: Option<[usize; 4]> = None;
    for (at, pixel) in covered.iter().enumerate() {
        // An edge is where a letter covers half a pixel.
        if pixel[3] == 0 || pixel[3] < solid / 2 {
            continue;
        }
        let (x, y) = (at % across, at / across);
        let [left, top, right, bottom] = edges.unwrap_or([x, y, x, y]);
        edges = Some([left.min(x), top.min(y), right.max(x), bottom.max(y)]);
    }
    let [left, top, right, bottom] = edges?;
    let middle = [drawn.width(), drawn.height()].map(|edge| f64::from(edge) / 2.0);
    #[allow(clippy::cast_precision_loss)]
    let from = |edge: usize, middle: f64| (edge as f64 - middle) / density;
    Some(cutlass_model::TextInk {
        size: [f64::from(width), f64::from(height)],
        ink: [
            from(left, middle[0]),
            from(top, middle[1]),
            from(right + 1, middle[0]),
            from(bottom + 1, middle[1]),
        ],
        baselines: source
            .line_baselines()
            .into_iter()
            .map(|baseline| (f64::from(baseline) - middle[1]) / density)
            .collect(),
    })
}

/// How large a face, in pixels, a title's ink is measured at.
const INK_FACE_PX: f64 = 400.0;

/// How many draw failures are logged before the rest are only counted, so
/// a title that fails on every frame does not fill the log.
const LOGGED_FAILURES: usize = 64;

/// `result`'s value, or nothing with the failure logged the first time a
/// clip hits it: a title or caption that cannot draw says why.
fn logged<T, E: std::fmt::Display>(
    what: &str,
    segment: &Segment,
    result: Result<T, E>,
) -> Option<T> {
    use std::sync::Mutex;
    static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    match result {
        Ok(value) => Some(value),
        Err(error) => {
            let line = format!("{what} {} did not draw: {error}", segment.id);
            if let Ok(mut seen) = SEEN.lock()
                && seen.len() < LOGGED_FAILURES
                && !seen.contains(&line)
            {
                cutlass_logger::warn!("{line}");
                seen.push(line);
            }
            None
        }
    }
}

/// A title's own face, and the shell's fonts for its ranges.
#[derive(Clone, Copy)]
struct Faces<'a> {
    fonts: &'a dyn Fonts,
    face: &'a [u8],
}

impl<'a> Faces<'a> {
    /// The face a range's font `path` names: by the whole path, else by its
    /// file name, else the first face of a collection by that name.
    fn named(&self, path: &str) -> Option<&'a [u8]> {
        let file = path.rsplit(['/', '\\']).next().unwrap_or(path);
        self.fonts
            .face(path)
            .or_else(|| self.fonts.face(file))
            .or_else(|| self.fonts.face(&format!("{file}#0")))
    }
}

impl FaceSource for Faces<'_> {
    fn named(&self, path: &str) -> Option<&[u8]> {
        Faces::named(self, path)
    }

    fn fallback(&self, character: char, emoji: bool) -> Option<&[u8]> {
        self.fonts.fallback(character, emoji)
    }

    fn styled(&self, path: &str, bold: bool, italic: bool) -> Option<StyledFace<'_>> {
        // By the whole path, else its file name, else a collection's
        // first face, as a range's face is found.
        let file = path.rsplit(['/', '\\']).next().unwrap_or(path);
        let first = format!("{file}#0");
        [path, file, first.as_str()]
            .into_iter()
            .find_map(|name| self.fonts.styled(name, bold, italic))
            .map(|(bytes, bold, italic)| StyledFace {
                bytes,
                bold,
                italic,
            })
    }
}

/// The glow a title's clip points at, when it reads as one, keyed as it
/// is at `time`.
fn glow(draft: &Draft, segment: &Segment, time: Micros) -> Option<BloomParams> {
    cutlass_model::glow_at(&draft.materials, segment, &draft.keyframe_graph_list, time)
}

fn words_present(material: &MaterialText) -> bool {
    columns_present(&material.current_words) || columns_present(&material.words)
}

fn columns_present(columns: &WordColumns) -> bool {
    !columns.start_time.is_empty() || !columns.end_time.is_empty() || !columns.text.is_empty()
}

/// Word columns replace `content`. The caption's style, when it names one,
/// pages the words and gives the curves; otherwise every word is drawn
/// plain. The page is drawn as a title is, so the material's outline,
/// shadow, glow and box hold for it, at `density` pixels to each shown
/// pixel. An empty style keeps the material color; a sampled color that is
/// not opaque white replaces it. Position is a pixel shift, right and down;
/// scale sizes a word about its middle, and a background is a round box
/// behind the word. Rotation on the style is not applied.
/// A caption as one frame shows it.
#[derive(Clone, Copy)]
struct Shown<'a> {
    material: &'a MaterialText,
    glow: Option<&'a BloomParams>,
    segment: &'a Segment,
    time: Micros,
    /// Picture pixels to each shown pixel.
    density: f64,
    canvas_width: f64,
}

/// The share of the canvas width a caption with no line width wraps at.
const CAPTION_WIDTH: f64 = 0.9;

fn caption_picture(
    faces: Faces<'_>,
    shown: &Shown<'_>,
    kept: Option<&mut HashMap<SegmentId, (u64, f64, CpuBytes)>>,
) -> Option<(f64, CpuBytes)> {
    let Shown {
        material,
        glow,
        segment,
        time,
        density,
        canvas_width,
    } = *shown;
    let style = cutlass_captions::caption_style(&material.caption_style);
    let styles = style.map_or_else(RangeStyles::identity, |style| {
        style.styles_in(material.font_size, material.caption_accent_rgb())
    });
    let limits = cutlass_captions::caption_limits(&material.caption_style);
    let frame = sample_caption(&CaptionQuery {
        material,
        font: faces.face,
        faces: cutlass_captions::Faces {
            source: &faces,
            cache: Some(text_cache()),
        },
        timeline: time,
        placed_at: segment.target.start,
        limits,
        keywords: &caption_keywords(material),
        styles: &styles,
        stagger_shift_ms: material.caption_stagger_ms.max(0),
        hold_gaps: style.is_some_and(|style| style.hold),
    });
    let frame = logged("caption", segment, frame)?;
    let looks = caption_looks(&frame, logged("caption", segment, text_fill(material))?)?;
    // The same page with the same words lit is the same picture.
    let key = caption_key(&frame.letters.text, &looks, glow, density);
    if let Some((_, drawn, bytes)) = kept
        .as_deref()
        .and_then(|kept| kept.get(&segment.id))
        .filter(|(have, _, _)| *have == key)
    {
        return Some((*drawn, bytes.clone()));
    }
    let hidden = GlyphLook {
        pose: LetterPose {
            alpha: 0.0,
            ..LetterPose::REST
        },
        ..GlyphLook::REST
    };
    let draw = |density: f64| {
        let mut page = material.clone();
        page.content.clone_from(&frame.letters.text);
        page.is_rich_text = false;
        // A caption with no line width wraps inside the canvas.
        if page.line_max_width <= 0.0 {
            page.line_max_width = canvas_width * CAPTION_WIDTH;
        }
        page.font_size *= density;
        page.line_max_width *= density;
        let mut source = logged(
            "caption",
            segment,
            TextSource::open_cached(faces.face, None, &page, glow, segment, &faces, text_cache()),
        )?;
        let each: Vec<GlyphLook> = source
            .records()
            .iter()
            .map(|record| looks.get(&record.source).copied().unwrap_or(hidden))
            .collect();
        source.set_looks(&each);
        match source.sample(time) {
            Sample::Ready(Picture::Cpu(bytes)) => Some((density, bytes)),
            _ => None,
        }
    };
    let drawn = if density > 1.0 { draw(density) } else { None }.or_else(|| draw(1.0))?;
    if let Some(kept) = kept {
        kept.insert(segment.id.clone(), (key, drawn.0, drawn.1.clone()));
    }
    Some(drawn)
}

/// A key for a caption's picture: its page of words, how each glyph
/// looks, its glow, and how densely it is drawn.
fn caption_key(
    text: &str,
    looks: &HashMap<usize, GlyphLook>,
    glow: Option<&BloomParams>,
    density: f64,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::hash::DefaultHasher::new();
    text.hash(&mut hasher);
    density.to_bits().hash(&mut hasher);
    let mut sources: Vec<&usize> = looks.keys().collect();
    sources.sort_unstable();
    for source in sources {
        let Some(look) = looks.get(source) else {
            continue;
        };
        source.hash(&mut hasher);
        for value in [
            look.pose.alpha,
            look.pose.dx,
            look.pose.dy,
            look.pose.scale,
            look.pose.turn,
        ] {
            value.to_bits().hash(&mut hasher);
        }
        (look.ink, look.back).hash(&mut hasher);
    }
    // A glow has no hash of its own; its written form stands for it.
    glow.map(|glow| format!("{glow:?}")).hash(&mut hasher);
    hasher.finish()
}

/// The caption's marked words, each whole. A mark past its words is left
/// out.
fn caption_keywords(material: &MaterialText) -> Vec<KeywordRange> {
    let columns = if columns_present(&material.current_words) {
        &material.current_words
    } else {
        &material.words
    };
    material
        .caption_keywords
        .iter()
        .filter_map(|word| {
            let text = columns.text.get(*word)?;
            Some(KeywordRange {
                word: *word,
                char_start: 0,
                char_end: text.chars().count(),
            })
        })
        .collect()
}

/// How each glyph of the caption's page looks, by its place in the page's
/// text. A glyph the style does not draw has none.
fn caption_looks(
    frame: &cutlass_captions::CaptionFrame,
    base: [u8; 4],
) -> Option<HashMap<usize, GlyphLook>> {
    let font_size = frame.letters.layout.font_size;
    if !font_size.is_finite() || font_size <= 0.0 {
        return None;
    }
    // Each word's middle, so a word sized up grows about it.
    let mut spans: HashMap<usize, (f32, f32)> = HashMap::new();
    let mut words: HashMap<usize, usize> = HashMap::new();
    for letter in &frame.letters.letters {
        if let Some(word) = letter.word {
            let span = spans.entry(word).or_insert((f32::MAX, f32::MIN));
            span.0 = span.0.min(letter.glyph.x);
            span.1 = span.1.max(letter.glyph.x);
            words.insert(letter.source, word);
        }
    }
    let mut looks = HashMap::new();
    for sample in frame.batches.iter().flat_map(|batch| &batch.glyphs) {
        let look = (|| {
            let shift_x = shift_px(sample.style.position_x)?;
            let shift_y = shift_px(sample.style.position_y)?;
            // A look's opacity fades the whole letter, its outline and
            // shadow with it, so a hidden word leaves no ghost.
            let opacity = sample.style.color.alpha;
            if !(0.0..=1.0).contains(&opacity) {
                return None;
            }
            let fill = ink_color(
                base,
                Rgba {
                    alpha: 1.0,
                    ..sample.style.color
                },
            )?;
            let back = back_color(sample.style.background)?;
            #[allow(clippy::cast_possible_truncation)]
            let scale = sample.style.scale_x as f32;
            if !scale.is_finite() || scale <= 0.0 {
                return None;
            }
            let middle = words
                .get(&sample.glyph.source)
                .and_then(|word| spans.get(word))
                .map_or(sample.glyph.x, |(left, right)| (left + right) / 2.0);
            // A word sizes and turns about its middle: each letter turns
            // about its own, and is carried round the word's.
            let turn = sample.style.rotation;
            if !turn.is_finite() {
                return None;
            }
            #[allow(clippy::cast_possible_truncation)]
            let (sin, cos) = (turn.to_radians() as f32).sin_cos();
            let along = sample.glyph.x - middle;
            let dx = shift_x + along * (scale * cos - 1.0);
            let dy = shift_y + along * scale * sin;
            Some(GlyphLook {
                pose: LetterPose {
                    alpha: opacity,
                    dx: f64::from(dx / font_size),
                    dy: f64::from(dy / font_size),
                    scale: f64::from(scale),
                    turn,
                    ..LetterPose::REST
                },
                ink: (fill != base).then_some(fill),
                back,
            })
        })();
        if let Some(look) = look {
            looks.insert(sample.glyph.source, look);
        }
    }
    Some(looks)
}

/// A box color from a sampled background: clear when it has no opacity.
fn back_color(color: Rgba) -> Option<[u8; 4]> {
    if color.alpha <= 0.0 {
        return Some([0, 0, 0, 0]);
    }
    Some([
        unit_byte(color.red)?,
        unit_byte(color.green)?,
        unit_byte(color.blue)?,
        unit_byte(color.alpha)?,
    ])
}

fn shift_px(value: f64) -> Option<f32> {
    if !value.is_finite() || value.abs() > 8_192.0 {
        return None;
    }
    #[allow(clippy::cast_possible_truncation)]
    Some(value as f32)
}

fn ink_color(base: [u8; 4], color: Rgba) -> Option<[u8; 4]> {
    // White keeps the caption's own color, at the share of its opacity
    // the look asks for.
    if is_one(color.red) && is_one(color.green) && is_one(color.blue) {
        if is_one(color.alpha) {
            return Some(base);
        }
        let alpha = unit_byte(color.alpha * f64::from(base[3]) / 255.0)?;
        return Some([base[0], base[1], base[2], alpha]);
    }
    Some([
        unit_byte(color.red)?,
        unit_byte(color.green)?,
        unit_byte(color.blue)?,
        unit_byte(color.alpha)?,
    ])
}

fn is_one(value: f64) -> bool {
    value.to_bits() == 1.0_f64.to_bits()
}

fn unit_byte(value: f64) -> Option<u8> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return None;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Some((value * 255.0).round() as u8)
}

fn covers(start: i64, duration: i64, time: i64) -> bool {
    if duration <= 0 {
        return false;
    }
    let Some(end) = start.checked_add(duration) else {
        return false;
    };
    time >= start && time < end
}

#[cfg(test)]
mod tests {
    use cutlass_engine::ReaderFactory;
    use cutlass_model::{
        BloomParams, Clip, CommonKeyframe, CommonKeyframeGroup, Draft, MaterialDraft,
        MaterialEffect, MaterialId, MaterialText, Micros, Segment, TimeRange, TrackAttribute,
        WordColumns,
    };
    use cutlass_renderer_software::SoftwareDevice;

    use super::Fonts;
    use crate::frame::{Snapshot, frame};
    use crate::media::OpenClips;

    const FONT: &[u8] = include_bytes!("../../font/fixtures/sample.ttf");

    struct OneFont;

    impl Fonts for OneFont {
        fn face(&self, path: &str) -> Option<&[u8]> {
            if path == "sample.ttf" {
                Some(FONT)
            } else {
                None
            }
        }
    }

    fn pixels(draft: &Draft, time: i64) -> Vec<u8> {
        let mut device = SoftwareDevice::new();
        let media = ReaderFactory::new();
        let mut clips = OpenClips::new();
        frame(
            &Snapshot::with_fonts(draft, &OneFont),
            Micros(time),
            &mut device,
            &media,
            &mut clips,
            0,
        )
        .expect("frame")
        .rgba
    }

    fn text_segment(content: &str, rich: bool) -> Draft {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 256;
        draft.canvas_config.height = 256;
        let mut text = MaterialText::new("words");
        text.content = content.to_owned();
        text.font_size = 64.0;
        text.font_path = "sample.ttf".to_owned();
        text.text_color = "#FFFFFF".to_owned();
        text.is_rich_text = rich;
        draft.materials.texts.push(text);
        let mut segment = Segment::new("line", "words", TimeRange::new(0, 1_000_000));
        segment.render_index = 1;
        draft.tracks[0].segments.push(segment);
        draft
    }

    fn ink(rgba: &[u8]) -> bool {
        rgba.chunks(4).any(|pixel| pixel == [255, 255, 255, 255])
    }

    /// The columns of a 256 wide frame that hold white ink.
    fn inked_columns(rgba: &[u8]) -> Vec<usize> {
        let mut columns: Vec<usize> = rgba
            .chunks(4)
            .enumerate()
            .filter(|(_, pixel)| pixel[0] > 200 && pixel[3] > 200)
            .map(|(at, _)| at % 256)
            .collect();
        columns.sort_unstable();
        columns.dedup();
        columns
    }

    #[test]
    fn a_title_on_its_own_lane_takes_a_mask_that_moves_with_it() {
        let mut draft = text_segment("AAAA", false);
        let mut lane = cutlass_model::Track::main("titles");
        lane.kind = cutlass_model::TrackType::Text;
        let line = draft.tracks[0].segments.remove(0);
        lane.segments.push(line);
        draft.tracks.insert(0, lane);
        let bare = inked_columns(&pixels(&draft, 0));
        assert!(bare.first().is_some_and(|x| *x < 60), "{bare:?}");
        assert!(bare.last().is_some_and(|x| *x > 196), "{bare:?}");
        let mut session = cutlass_session::Session::open(draft);
        session
            .apply(
                0,
                &[cutlass_session::Request::SetMask {
                    art: None,
                    segment_id: cutlass_model::SegmentId::new("line"),
                    material_id: "round".into(),
                    mask: Some(cutlass_effects::Mask::new(
                        cutlass_effects::MaskShape::Circle,
                    )),
                }],
            )
            .unwrap();
        // A circle a quarter of the canvas across each way from the
        // title's middle keeps the middle letters and cuts the ends.
        let masked = inked_columns(&pixels(session.draft(), 0));
        assert!(!masked.is_empty());
        assert!(masked.iter().all(|x| (64..=192).contains(x)), "{masked:?}");
        assert!(masked.iter().any(|x| (120..=136).contains(x)), "{masked:?}");
        // Moved right, the title takes its mask along.
        let mut moved = session.draft().clone();
        moved.tracks[0].segments[0].clip.transform.x = 0.25;
        let shifted = inked_columns(&pixels(&moved, 0));
        assert!(
            shifted.iter().all(|x| (96..=224).contains(x)),
            "{shifted:?}"
        );
        assert!(
            shifted.iter().any(|x| (152..=168).contains(x)),
            "{shifted:?}"
        );
    }

    #[test]
    fn a_painted_range_draws_in_its_own_color_and_the_rest_in_the_titles() {
        let draft = text_segment("AAAA", false);
        let mut session = cutlass_session::Session::open(draft);
        session
            .apply(
                0,
                &[cutlass_session::Request::SetTextRangeColor {
                    segment_id: cutlass_model::SegmentId::new("line"),
                    start: 0,
                    end: 2,
                    color: "#FF0000".to_owned(),
                    face: String::new(),
                }],
            )
            .unwrap();
        let rgba = pixels(session.draft(), 0);
        let columns = |wanted: [u8; 4]| -> Vec<usize> {
            let mut columns: Vec<usize> = rgba
                .chunks(4)
                .enumerate()
                .filter(|(_, pixel)| *pixel == wanted)
                .map(|(at, _)| at % 256)
                .collect();
            columns.sort_unstable();
            columns.dedup();
            columns
        };
        let (red, white) = (columns([255, 0, 0, 255]), columns([255, 255, 255, 255]));
        assert!(!red.is_empty() && !white.is_empty());
        // The first two letters are red and lie left of the white two.
        assert!(red.iter().max() < white.iter().min(), "{red:?} {white:?}");
    }

    #[test]
    fn a_gradient_title_runs_from_its_first_color_to_its_last() {
        use cutlass_model::GradientStop;
        let draft = text_segment("AAAA", false);
        let mut session = cutlass_session::Session::open(draft);
        session
            .apply(
                0,
                &[cutlass_session::Request::SetTextGradient {
                    segment_id: cutlass_model::SegmentId::new("line"),
                    stops: vec![
                        GradientStop::new("#FF0000", 0.0),
                        GradientStop::new("#0000FF", 1.0),
                    ],
                    angle: 0.0,
                    radial: false,
                }],
            )
            .unwrap();
        let rgba = pixels(session.draft(), 0);
        // The reddest inked pixel lies left of the bluest.
        let inked: Vec<(usize, &[u8])> = rgba
            .chunks(4)
            .enumerate()
            .filter(|(_, pixel)| pixel[3] == 255)
            .map(|(at, pixel)| (at % 256, pixel))
            .collect();
        assert!(!inked.is_empty());
        assert!(
            !inked
                .iter()
                .any(|(_, pixel)| *pixel == [255, 255, 255, 255])
        );
        let reddest = inked.iter().max_by_key(|(_, pixel)| pixel[0]).unwrap();
        let bluest = inked.iter().max_by_key(|(_, pixel)| pixel[2]).unwrap();
        assert!(reddest.1[0] > 200 && bluest.1[2] > 200);
        assert!(reddest.0 + 100 < bluest.0, "{} {}", reddest.0, bluest.0);
    }

    #[test]
    fn a_typed_title_shows_its_characters_evenly_with_its_caret_after() {
        let typed = |caret: bool| {
            let mut session = cutlass_session::Session::open(text_segment("AAAA", false));
            session
                .apply(
                    0,
                    &[cutlass_session::Request::SetTextTyping {
                        segment_id: cutlass_model::SegmentId::new("line"),
                        on: true,
                        rate: 10.0,
                        duration: 0,
                        delay: 0,
                        caret,
                        caret_color: "#FF0000".to_owned(),
                        caret_width: Some(0.1),
                        caret_blink: 0.0,
                    }],
                )
                .unwrap();
            session.draft().clone()
        };
        let red_columns = |rgba: &[u8]| -> Vec<usize> {
            rgba.chunks(4)
                .enumerate()
                .filter(|(_, pixel)| pixel[0] > 200 && pixel[1] < 60 && pixel[3] > 200)
                .map(|(at, _)| at % 256)
                .collect()
        };
        let with_caret = typed(true);
        // Before the first character: only the caret.
        let start = pixels(&with_caret, 0);
        assert!(!ink(&start));
        assert!(!red_columns(&start).is_empty());
        // A tenth of a second each: one, then all four, the caret after
        // the last shown.
        let one = pixels(&with_caret, 150_000);
        let all = pixels(&with_caret, 450_000);
        // White, told from the red caret by its green.
        let white_columns = |rgba: &[u8]| -> Vec<usize> {
            let mut columns: Vec<usize> = rgba
                .chunks(4)
                .enumerate()
                .filter(|(_, pixel)| pixel[1] > 200 && pixel[3] > 200)
                .map(|(at, _)| at % 256)
                .collect();
            columns.sort_unstable();
            columns.dedup();
            columns
        };
        let (one_white, all_white) = (white_columns(&one), white_columns(&all));
        assert!(!one_white.is_empty());
        assert!(
            all_white.len() > one_white.len() * 3,
            "{one_white:?} {all_white:?}"
        );
        for (rgba, white) in [(&one, &one_white), (&all, &all_white)] {
            let red = red_columns(rgba);
            let last = white.iter().max().copied().unwrap_or(0);
            assert!(!red.is_empty() && red.iter().all(|column| *column >= last));
        }
        // Typed out with no caret, the title draws as it does untyped.
        let plain = pixels(&text_segment("AAAA", false), 450_000);
        assert_eq!(pixels(&typed(false), 450_000), plain);
        assert!(!ink(&pixels(&typed(false), 50_000)));
    }

    #[test]
    fn a_ringed_title_stands_round_a_circle_about_its_position() {
        let draft = text_segment("AAAAAAAAAA", false);
        let mut session = cutlass_session::Session::open(draft);
        session
            .apply(
                0,
                &[cutlass_session::Request::SetTextCurveFit {
                    segment_id: cutlass_model::SegmentId::new("line"),
                    fit: true,
                    radius: 1.0,
                }],
            )
            .unwrap();
        let rgba = pixels(session.draft(), 0);
        // A 64 px title 1 em out: its baseline 64 px from the canvas's
        // middle, the letters, 50 px tall, standing outside it.
        let inked: Vec<(f32, f32)> = rgba
            .chunks(4)
            .enumerate()
            .filter(|(_, pixel)| pixel[3] > 200)
            .map(|(at, _)| {
                let (x, y) = (
                    u16::try_from(at % 256).unwrap(),
                    u16::try_from(at / 256).unwrap(),
                );
                (f32::from(x) - 128.0, f32::from(y) - 128.0)
            })
            .collect();
        assert!(!inked.is_empty());
        let reach = |(x, y): &(f32, f32)| (x * x + y * y).sqrt();
        let nearest = inked.iter().map(reach).fold(f32::MAX, f32::min);
        let farthest = inked.iter().map(reach).fold(0.0, f32::max);
        assert!((60.0..66.0).contains(&nearest), "{nearest}");
        assert!(farthest < 120.0, "{farthest}");
        // Ink all the way round: in each quarter of the circle.
        for (sx, sy) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
            assert!(
                inked.iter().any(|(x, y)| x * sx > 30.0 && y * sy > 30.0),
                "{sx} {sy}"
            );
        }
    }

    #[test]
    fn a_feature_turned_off_draws_the_letters_apart() {
        const SHAPING: &[u8] = include_bytes!("../../font/fixtures/shaping.ttf");
        struct Shaping;
        impl Fonts for Shaping {
            fn face(&self, path: &str) -> Option<&[u8]> {
                (path == "sample.ttf").then_some(SHAPING)
            }
        }
        let draw = |features: &str| {
            let mut draft = text_segment("fi", false);
            let mut session = cutlass_session::Session::open(draft.clone());
            session
                .apply(
                    0,
                    &[cutlass_session::Request::SetTextFontFeatures {
                        segment_id: cutlass_model::SegmentId::new("line"),
                        features: features.to_owned(),
                    }],
                )
                .unwrap();
            draft = session.draft().clone();
            let mut device = SoftwareDevice::new();
            let media = ReaderFactory::new();
            let mut clips = OpenClips::new();
            frame(
                &Snapshot::with_fonts(&draft, &Shaping),
                Micros(0),
                &mut device,
                &media,
                &mut clips,
                0,
            )
            .expect("frame")
            .rgba
        };
        let joined = draw("");
        let apart = draw("liga=0");
        assert!(ink(&joined) && ink(&apart));
        assert_ne!(joined, apart, "the ligature and the two letters differ");
        assert_eq!(draw("liga=1"), joined);
    }

    #[test]
    fn a_letter_the_face_lacks_is_drawn_from_a_fallback_face() {
        const OTHER: &[u8] = include_bytes!("../../font/fixtures/shaping.ttf");
        struct WithFallback;
        impl Fonts for WithFallback {
            fn face(&self, path: &str) -> Option<&[u8]> {
                (path == "sample.ttf").then_some(FONT)
            }

            fn fallback(&self, _character: char, _emoji: bool) -> Option<&[u8]> {
                Some(OTHER)
            }
        }
        let draw = |fonts: &dyn Fonts| {
            // x is not in the title's face.
            let draft = text_segment("x", false);
            let mut device = SoftwareDevice::new();
            let media = ReaderFactory::new();
            let mut clips = OpenClips::new();
            frame(
                &Snapshot::with_fonts(&draft, fonts),
                Micros(0),
                &mut device,
                &media,
                &mut clips,
                0,
            )
            .expect("frame")
            .rgba
        };
        assert!(!ink(&draw(&OneFont)), "the missing glyph draws nothing");
        assert!(
            ink(&draw(&WithFallback)),
            "the fallback face draws the letter"
        );
    }

    #[test]
    fn a_caption_key_changes_with_the_page_the_looks_and_the_density() {
        use cutlass_text::GlyphLook;
        let look = |alpha: f64| GlyphLook {
            pose: cutlass_model::LetterPose {
                alpha,
                ..cutlass_model::LetterPose::REST
            },
            ..GlyphLook::REST
        };
        let looks =
            |alpha: f64| std::collections::HashMap::from([(0, look(1.0)), (2, look(alpha))]);
        let key = |text: &str, alpha: f64, density: f64| {
            super::caption_key(text, &looks(alpha), None, density)
        };
        let base = key("A AB", 1.0, 1.0);
        assert_eq!(base, key("A AB", 1.0, 1.0));
        assert_ne!(base, key("A BA", 1.0, 1.0));
        assert_ne!(base, key("A AB", 0.0, 1.0));
        assert_ne!(base, key("A AB", 1.0, 2.0));
        let glow = BloomParams::default();
        assert_ne!(
            base,
            super::caption_key("A AB", &looks(1.0), Some(&glow), 1.0)
        );
    }

    #[test]
    fn a_caption_drawn_again_with_nothing_changed_is_the_picture_kept() {
        let draw = |draft: &Draft, times: &[i64]| {
            let mut titles = std::collections::HashMap::new();
            let mut captions = std::collections::HashMap::new();
            times
                .iter()
                .map(|time| {
                    let layers = super::text_layers(
                        draft,
                        &OneFont,
                        256,
                        256,
                        Micros(*time),
                        super::KeptText {
                            titles: &mut titles,
                            captions: &mut captions,
                            shown_scale: 1.0,
                        },
                    );
                    let key = captions
                        .get(&draft.tracks[0].segments[0].id)
                        .map(|kept| kept.0);
                    (layers[0].placed.raster.clone(), key)
                })
                .collect::<Vec<_>>()
        };
        let mut draft = text_segment("", false);
        draft.materials.texts[0].words = words(&[("A", 0, 400), ("AB", 500, 1_000)]);
        // A plain caption shows all its words throughout: each frame has
        // the key of the first, and its picture.
        let frames = draw(&draft, &[100_000, 120_000, 600_000]);
        assert!(frames[0].1.is_some());
        assert!(frames.iter().all(|frame| frame.1 == frames[0].1));
        assert!(
            frames
                .iter()
                .all(|frame| frame.0.rgba() == frames[0].0.rgba())
        );
        // Other words are another key and another picture.
        draft.materials.texts[0].words = words(&[("B", 0, 400), ("A", 500, 1_000)]);
        let other = draw(&draft, &[100_000]);
        assert_ne!(other[0].1, frames[0].1);
        assert_ne!(other[0].0.rgba(), frames[0].0.rgba());
    }

    #[test]
    fn a_still_title_is_drawn_once_and_its_picture_shared_by_later_frames() {
        let draw = |draft: &Draft, times: &[i64]| {
            let mut titles = std::collections::HashMap::new();
            let mut captions = std::collections::HashMap::new();
            times
                .iter()
                .map(|time| {
                    let layers = super::text_layers(
                        draft,
                        &OneFont,
                        256,
                        256,
                        Micros(*time),
                        super::KeptText {
                            titles: &mut titles,
                            captions: &mut captions,
                            shown_scale: 1.0,
                        },
                    );
                    layers[0].placed.raster.clone()
                })
                .collect::<Vec<_>>()
        };
        // Each later frame has the first frame's bytes, not a copy.
        let draft = text_segment("AB", false);
        let frames = draw(&draft, &[0, 40_000, 80_000, 900_000]);
        assert!(frames.iter().all(|frame| frame.shares(&frames[0])));
        // A title scaled up is drawn at that density, once.
        let mut scaled = text_segment("AB", false);
        scaled.tracks[0].segments[0].uniform_scale.value = 2.0;
        let dense = draw(&scaled, &[0, 40_000]);
        assert!(dense[1].shares(&dense[0]));
        assert_eq!(dense[0].width(), frames[0].width() * 2);
        // A title too wide to draw whole at the density its scale asks for
        // is drawn where the canvas shows it, and that picture is kept too.
        let mut wide = text_segment(&"A".repeat(30), false);
        wide.tracks[0].segments[0].uniform_scale.value = 8.0;
        let shown = draw(&wide, &[0, 40_000, 80_000]);
        assert!(shown[0].width() < 512, "{}", shown[0].width());
        assert!(shown.iter().all(|frame| frame.shares(&shown[0])));
        // Off the canvas, it is drawn whole at 1, once.
        wide.tracks[0].segments[0].clip.transform.y = 40.0;
        let plain = draw(&text_segment(&"A".repeat(30), false), &[0]);
        let shown = draw(&wide, &[0, 40_000, 80_000]);
        assert_eq!(shown[0].width(), plain[0].width());
        assert!(shown.iter().all(|frame| frame.shares(&shown[0])));
    }

    #[test]
    fn a_text_segment_is_drawn_inside_its_span() {
        let draft = text_segment("A", false);
        let before = draft.clone();
        let shown = pixels(&draft, 0);
        assert!(ink(&shown));
        assert!(shown.chunks(4).any(|pixel| pixel == [0, 0, 0, 0]));
        assert!(!ink(&pixels(&draft, 1_000_000)));
        assert_eq!(draft, before);
    }

    /// Rows and columns that hold any drawn pixel.
    fn inked_span(rgba: &[u8], width: usize) -> (usize, usize) {
        let lit: Vec<usize> = rgba
            .chunks(4)
            .enumerate()
            .filter(|(_, pixel)| pixel[3] > 0)
            .map(|(index, _)| index)
            .collect();
        let columns = lit.iter().map(|index| index % width);
        let rows = lit.iter().map(|index| index / width);
        let span = |values: Vec<usize>| {
            values.iter().max().unwrap_or(&0) - values.iter().min().unwrap_or(&0) + 1
        };
        (span(columns.collect()), span(rows.collect()))
    }

    #[test]
    fn a_title_keeps_its_own_size_instead_of_fitting_the_canvas() {
        let small = text_segment("A", false);
        let mut large = small.clone();
        large.canvas_config.width = 512;
        large.canvas_config.height = 512;
        let (width, height) = inked_span(&pixels(&small, 0), 256);
        assert!(width < 128 && height < 128, "{width}x{height}");
        assert_eq!(inked_span(&pixels(&large, 0), 512), (width, height));
    }

    /// The first and last columns that hold any drawn pixel.
    fn inked_ends(rgba: &[u8], width: usize) -> (usize, usize) {
        let columns: Vec<usize> = rgba
            .chunks(4)
            .enumerate()
            .filter(|(_, pixel)| pixel[3] > 0)
            .map(|(index, _)| index % width)
            .collect();
        (
            columns.iter().copied().min().unwrap_or(0),
            columns.iter().copied().max().unwrap_or(0),
        )
    }

    #[test]
    fn a_title_wider_than_the_canvas_keeps_its_size_and_sits_where_it_is_put() {
        // The line drawn on a canvas wide enough to hold it, 64 pixels left
        // of the middle, then on one narrower than the line.
        let mut large = text_segment("AAAAAAAAAA", false);
        large.canvas_config.width = 1024;
        large.tracks[0].segments[0].clip.transform.x = -64.0 / 512.0;
        let shown = pixels(&large, 0);
        let (width, height) = inked_span(&shown, 1024);
        let (_, right) = inked_ends(&shown, 1024);
        assert!(width > 300, "{width}");
        let mut small = text_segment("AAAAAAAAAA", false);
        small.tracks[0].segments[0].clip.transform.x = -64.0 / 128.0;
        let shown = pixels(&small, 0);
        // Cut by the canvas's sides, not shrunk to fit inside them: as
        // tall, and its right end as far from the middle.
        assert_eq!(inked_span(&shown, 256).1, height);
        let (left, small_right) = inked_ends(&shown, 256);
        assert_eq!(left, 0);
        assert_eq!(small_right + 384, right);
    }

    #[test]
    fn a_title_past_512_draws_at_its_size() {
        // Past the old cap of 512, the letter grows with its size.
        let mut half = text_segment("A", false);
        half.canvas_config.width = 2048;
        half.canvas_config.height = 2048;
        half.materials.texts[0].font_size = 400.0;
        let mut whole = half.clone();
        whole.materials.texts[0].font_size = 800.0;
        let (_, small) = inked_span(&pixels(&half, 0), 2048);
        let (_, large) = inked_span(&pixels(&whole, 0), 2048);
        assert!(small > 100, "{small}");
        assert!(large.abs_diff(small * 2) <= 4, "{small} {large}");
    }

    #[test]
    fn a_typewriter_title_shows_its_letters_one_by_one() {
        let mut draft = text_segment("AAAA", false);
        draft
            .materials
            .material_animations
            .push(cutlass_model::MaterialAnimations {
                id: MaterialId::new("moves"),
                kind: "sticker_animation".to_owned(),
                animations: vec![cutlass_model::StickerAnimation {
                    kind: "in".to_owned(),
                    resource_id: "cutlass-anim-in-typewriter".to_owned(),
                    start: Micros(0),
                    duration: Some(Micros(800_000)),
                    ..cutlass_model::StickerAnimation::default()
                }],
                ..cutlass_model::MaterialAnimations::default()
            });
        draft.tracks[0].segments[0]
            .extra_material_refs
            .push(MaterialId::new("moves"));
        assert!(!ink(&pixels(&draft, 0)));
        let (one, _) = inked_span(&pixels(&draft, 250_000), 256);
        let (three, _) = inked_span(&pixels(&draft, 650_000), 256);
        let (all, _) = inked_span(&pixels(&draft, 900_000), 256);
        assert!(one < three && three < all, "{one} {three} {all}");
        // At rest it is the title without an animation.
        let still = text_segment("AAAA", false);
        assert_eq!(pixels(&draft, 900_000), pixels(&still, 900_000));
    }

    #[test]
    fn a_title_streaks_in_from_the_side_and_out_the_other_way() {
        let animated = |kind: cutlass_model::AnimType, id: &str| {
            let mut draft = text_segment("AA", false);
            draft.canvas_config.width = 256;
            draft.materials.texts[0].font_size = 32.0;
            let mut session = cutlass_session::Session::open(draft);
            session
                .apply(
                    0,
                    &[cutlass_session::Request::SetAnimation {
                        segment_id: cutlass_model::SegmentId::new("line"),
                        kind,
                        animation: Some(id.to_owned()),
                        duration: Micros(400_000),
                    }],
                )
                .unwrap();
            session.draft().clone()
        };
        let mut still = text_segment("AA", false);
        still.materials.texts[0].font_size = 32.0;
        let rest = inked_columns(&pixels(&still, 0));
        let enters = animated(cutlass_model::AnimType::In, "cutlass-anim-in-streak-left");
        // Travelling left it stands right of its place, and comes nearer.
        let last = |draft: &Draft, at: i64| *inked_columns(&pixels(draft, at)).last().unwrap();
        let (first, later) = (last(&enters, 0), last(&enters, 200_000));
        assert!(
            first > later && later > rest[rest.len() - 1],
            "{first} {later} {rest:?}"
        );
        // Its trail reaches back to its place.
        let faint = |rgba: &[u8], to: usize| {
            rgba.chunks(4)
                .enumerate()
                .filter(|(at, pixel)| at % 256 < to && pixel[3] > 0 && pixel[3] < 200)
                .count()
        };
        assert!(faint(&pixels(&enters, 0), first - 40) > 100);
        assert_eq!(pixels(&enters, 400_000), pixels(&still, 400_000));
        // An out leaves the way it is named, faster and faster.
        let leaves = animated(
            cutlass_model::AnimType::Out,
            "cutlass-anim-out-streak-right",
        );
        assert_eq!(pixels(&leaves, 600_000), pixels(&still, 600_000));
        let (soon, late) = (last(&leaves, 800_000), last(&leaves, 950_000));
        assert!(
            soon > rest[rest.len() - 1] && late > soon + 20,
            "{soon} {late}"
        );
        // Turned a quarter, it streaks along its own line: down the canvas.
        let mut turned = enters.clone();
        turned.tracks[0].segments[0].clip.rotation = 90.0;
        let columns = inked_columns(&pixels(&turned, 0));
        assert!(columns.iter().all(|x| (90..166).contains(x)), "{columns:?}");
    }

    #[test]
    fn a_written_title_traces_its_letters_then_fills_them() {
        let mut session = cutlass_session::Session::open(text_segment("AA", false));
        session
            .apply(
                0,
                &[cutlass_session::Request::SetAnimation {
                    segment_id: cutlass_model::SegmentId::new("line"),
                    kind: cutlass_model::AnimType::In,
                    animation: Some("cutlass-anim-in-write-on".to_owned()),
                    duration: Micros(800_000),
                }],
            )
            .unwrap();
        let draft = session.draft().clone();
        let inked = |rgba: &[u8]| rgba.chunks(4).filter(|pixel| pixel[3] > 0).count();
        let still = text_segment("AA", false);
        let whole = pixels(&still, 0);
        assert_eq!(inked(&pixels(&draft, 0)), 0);
        // The first letter part traced, the second not begun: a thin line
        // only, the inside of the letters clear.
        let early = pixels(&draft, 200_000);
        assert!(inked(&early) > 0 && inked(&early) < inked(&whole) / 2);
        let (traced, _) = inked_span(&early, 256);
        let (all, _) = inked_span(&whole, 256);
        assert!(traced < all, "{traced} {all}");
        // Further on, more is drawn; at rest it is the title unanimated.
        let later = pixels(&draft, 500_000);
        assert!(inked(&later) > inked(&early));
        assert_eq!(pixels(&draft, 900_000), pixels(&still, 900_000));
    }

    /// Pixels drawn part covered, at the letters' edges.
    fn soft_edge(rgba: &[u8]) -> usize {
        rgba.chunks(4)
            .filter(|pixel| pixel[3] > 0 && pixel[3] < 255)
            .count()
    }

    #[test]
    fn a_title_scaled_up_is_drawn_at_its_shown_size() {
        let small = text_segment("A", false);
        let mut large = small.clone();
        large.tracks[0].segments[0].uniform_scale.value = 2.0;
        let (small_w, small_h) = inked_span(&pixels(&small, 0), 256);
        let (large_w, large_h) = inked_span(&pixels(&large, 0), 256);
        assert!(large_w.abs_diff(small_w * 2) <= 4, "{large_w} {small_w}");
        assert!(large_h.abs_diff(small_h * 2) <= 4, "{large_h} {small_h}");
        // Stretched, the soft edge would widen with the letters, to about
        // four times; drawn large, it only grows with their outline.
        let (before, after) = (soft_edge(&pixels(&small, 0)), soft_edge(&pixels(&large, 0)));
        assert!(after < before * 3, "{before} {after}");
    }

    /// The same picture two ways: a letter of 16 pixels scaled 40 times,
    /// and one of 640, which is drawn whole.
    fn far_and_large(content: &str, change: &dyn Fn(&mut Draft)) -> (Draft, Draft) {
        let draft = |font: f64, scale: f64| {
            let mut draft = text_segment(content, false);
            draft.materials.texts[0].font_size = font;
            draft.tracks[0].segments[0].uniform_scale.value = scale;
            change(&mut draft);
            draft
        };
        (draft(16.0, 40.0), draft(640.0, 1.0))
    }

    /// The pixels whose cover is more than two thirds apart: an edge there
    /// stands that much of a pixel off.
    fn apart(a: &[u8], b: &[u8]) -> usize {
        a.chunks(4)
            .zip(b.chunks(4))
            .filter(|(a, b)| a[3].abs_diff(b[3]) > 170)
            .count()
    }

    #[test]
    fn a_title_scaled_far_up_is_as_sharp_as_a_large_one() {
        let change = |name: &str, draft: &mut Draft| {
            let clip = &mut draft.tracks[0].segments[0].clip;
            match name {
                "turned" => clip.rotation = 30.0,
                "moved" => clip.transform.x = 0.9,
                "faded" => clip.alpha = 0.5,
                _ => {}
            }
        };
        for name in ["plain", "turned", "moved", "faded"] {
            let (far, large) = far_and_large("AB", &|draft| change(name, draft));
            let (far, large) = (pixels(&far, 0), pixels(&large, 0));
            // Stretched from 8 times, the edge is five pixels wide; and a
            // picture placed by whole pixels of 16 stands pixels off.
            let (far_soft, large_soft) = (soft_edge(&far), soft_edge(&large));
            if name != "faded" {
                assert!(large_soft > 50, "{name}: {large_soft}");
                assert!(
                    far_soft <= large_soft * 2,
                    "{name}: {far_soft} {large_soft}"
                );
            }
            let off = apart(&far, &large);
            assert!(off < 10, "{name}: {off}");
        }
    }

    #[test]
    fn a_zoom_into_a_title_moves_its_edges_evenly() {
        // Where the right foot ends from the canvas's middle, in pixels,
        // read between them from the soft edge.
        let foot = |scale: f64| {
            let mut draft = text_segment("A", false);
            draft.canvas_config.width = 1_024;
            draft.canvas_config.height = 1_024;
            draft.materials.texts[0].font_size = 14.0;
            draft.tracks[0].segments[0].uniform_scale.value = scale;
            let rgba = pixels(&draft, 0);
            let right = rgba
                .chunks(1_024 * 4)
                .map(|row| {
                    let last = row.chunks(4).rposition(|pixel| pixel[3] == 255);
                    last.map_or(0.0, |last| {
                        let soft: f64 = row[(last + 1) * 4..]
                            .chunks(4)
                            .map(|pixel| f64::from(pixel[3]) / 255.0)
                            .sum();
                        f64::from(u32::try_from(last).expect("last")) + 1.0 + soft
                    })
                })
                .fold(0.0, f64::max);
            right - 512.0
        };
        let ends: Vec<(f64, f64)> = (0..70)
            .map(|step| 5.0 * 1.03_f64.powi(step))
            .map(|scale| (scale, foot(scale)))
            .collect();
        // Drawn whole its middle is on a whole pixel, and it is placed by
        // its size in whole unscaled pixels; from 8 times on, by neither.
        let zoomed = ends.iter().filter(|(scale, _)| *scale > 8.0);
        let each = zoomed.clone().map(|(scale, at)| at / scale);
        let mean = each.clone().sum::<f64>() / f64::from(u32::try_from(each.count()).expect("n"));
        for (scale, at) in zoomed {
            let off = at - mean * scale;
            assert!(off.abs() < 0.1, "{scale}: {at} is {off} off");
        }
    }

    #[test]
    fn a_title_in_3d_brought_close_to_the_camera_is_drawn_at_its_shown_size() {
        let flat = text_segment("A", false);
        let mut near = flat.clone();
        // Halfway to the default camera, 100/36 half widths off: twice
        // as large.
        let space = &mut near.tracks[0].segments[0].clip.space;
        space.on = true;
        space.z = 50.0 / 36.0;
        let (flat_w, flat_h) = inked_span(&pixels(&flat, 0), 256);
        let (near_w, near_h) = inked_span(&pixels(&near, 0), 256);
        assert!(near_w.abs_diff(flat_w * 2) <= 4, "{near_w} {flat_w}");
        assert!(near_h.abs_diff(flat_h * 2) <= 4, "{near_h} {flat_h}");
        // Drawn large, the soft edge grows only with the outline.
        let (before, after) = (soft_edge(&pixels(&flat, 0)), soft_edge(&pixels(&near, 0)));
        assert!(after < before * 3, "{before} {after}");
    }

    #[test]
    fn a_title_reports_the_size_it_is_drawn_at() {
        let draft = text_segment("A", false);
        let segment = &draft.tracks[0].segments[0];
        let (width, height) = super::text_size(&draft, &OneFont, segment).unwrap();
        // The picture holds the ink, with the glyph cells' margin around it.
        let (inked_w, inked_h) = inked_span(&pixels(&draft, 0), 256);
        assert!(
            (inked_w..inked_w + 32).contains(&(width as usize)),
            "{width} {inked_w}"
        );
        assert!(
            (inked_h..inked_h + 32).contains(&(height as usize)),
            "{height} {inked_h}"
        );
        let mut missing = draft.clone();
        missing.materials.texts[0].font_path = "other.ttf".to_owned();
        assert_eq!(super::text_size(&missing, &OneFont, segment), None);
    }

    struct Sizes<'a>(&'a Draft);

    impl cutlass_editor::TextSizes for Sizes<'_> {
        fn text_size(&self, segment: &Segment, time: Micros) -> Option<(f64, f64)> {
            let (width, height) = super::text_size_at(self.0, &OneFont, segment, time)?;
            Some((f64::from(width), f64::from(height)))
        }
    }

    /// The preview's box for a title wider than the canvas is where this
    /// crate draws it.
    #[test]
    fn the_stage_box_of_a_title_larger_than_the_canvas_is_where_it_is_drawn() {
        let mut draft = text_segment("AAAAAAAAAA", false);
        // Half its size, so both ends show.
        draft.tracks[0].segments[0].uniform_scale.value = 0.5;
        let segment = &draft.tracks[0].segments[0];
        let measured = super::text_ink_at(&draft, &OneFont, segment, Micros(0)).unwrap();
        assert!(measured.size[0] > 300.0, "{measured:?}");
        let stage =
            cutlass_editor::stage_box(&draft, &segment.id, Micros(0), &Sizes(&draft)).unwrap();
        let (left, right) = inked_ends(&pixels(&draft, 0), 256);
        // As far from the box's middle as they were measured, on its scale.
        let grown = stage.width / measured.size[0];
        let (first, last) = (
            stage.center_x + measured.ink[0] * grown,
            stage.center_x + measured.ink[2] * grown,
        );
        assert!(
            (left as f64 - first).abs() <= 1.5 && (right as f64 + 1.0 - last).abs() <= 1.5,
            "drawn {left}..={right}, boxed {first}..{last}"
        );
    }

    #[test]
    fn a_titles_ink_is_told_where_it_is_drawn_and_can_be_fitted_to_a_box() {
        let mut draft = text_segment("AAA", false);
        draft.canvas_config.width = 640;
        draft.canvas_config.height = 360;
        draft.materials.texts[0].has_shadow = true;
        draft.materials.texts[0].slant = 15.0;
        let ink_of = |draft: &Draft| {
            let segment = &draft.tracks[0].segments[0];
            super::text_ink_at(draft, &OneFont, segment, Micros(0)).unwrap()
        };
        // Where the pixels are, from the solid ones of the frame.
        let drawn = |draft: &Draft| {
            let mut edges = [f64::MAX, f64::MAX, 0.0_f64, 0.0_f64];
            for (at, pixel) in pixels(draft, 0).as_chunks::<4>().0.iter().enumerate() {
                if pixel[3] >= 128 && pixel[0] > 128 {
                    let (x, y) = ((at % 640) as f64, (at / 640) as f64);
                    edges = [
                        edges[0].min(x),
                        edges[1].min(y),
                        edges[2].max(x + 1.0),
                        edges[3].max(y + 1.0),
                    ];
                }
            }
            edges
        };
        let near = |a: [f64; 4], b: [f64; 4]| a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 1.0);
        let measured = ink_of(&draft);
        let said =
            cutlass_model::text_box(&draft, &draft.tracks[0].segments[0], Micros(0), &measured)
                .unwrap();
        assert!(
            near(said.ink, drawn(&draft)),
            "{said:?} {:?}",
            drawn(&draft)
        );
        let [_, _, _, foot] = said.ink;
        assert!((said.baselines[0] - foot).abs() <= 1.0, "{said:?}");
        let clip = draft.tracks[0].segments[0].clip.clone();
        let [scale, place] =
            cutlass_model::text_fit(&draft, &clip, &measured, [40.0, 60.0, 500.0, 220.0], true)
                .unwrap();
        let segment = &mut draft.tracks[0].segments[0];
        segment.uniform_scale.on = false;
        (segment.clip.scale.x, segment.clip.scale.y) = (scale[0], scale[1]);
        (segment.clip.transform.x, segment.clip.transform.y) = (place[0], place[1]);
        draft.materials.texts[0].has_shadow = false;
        let shown = drawn(&draft);
        assert!(near(shown, [40.0, 60.0, 540.0, 280.0]), "{shown:?}");
    }

    #[test]
    fn a_rich_range_is_set_in_the_face_its_path_names() {
        struct TwoFonts;
        impl Fonts for TwoFonts {
            fn face(&self, path: &str) -> Option<&[u8]> {
                match path {
                    "sample.ttf" => Some(FONT),
                    "Other.otf" => Some(include_bytes!("../../font/fixtures/sample.otf")),
                    _ => None,
                }
            }
        }
        let content = |path: &str| {
            format!(r#"{{"text":"AB","styles":[{{"range":[1,2],"font":{{"path":"{path}"}}}}]}}"#)
        };
        let own = text_segment(&content("/nowhere/Missing.otf"), true);
        let other = text_segment(&content("/Library/Fonts/Other.otf"), true);
        let segment = &own.tracks[0].segments[0];
        let size = |draft: &Draft| super::text_size(draft, &TwoFonts, segment).unwrap();
        // A face the table lacks keeps the title's; one it has by file name
        // sets the range in it.
        assert_eq!(size(&own), size(&text_segment("AB", false)));
        assert_ne!(size(&other), size(&own));
    }

    #[test]
    fn a_title_glows_with_the_bloom_its_clip_points_at() {
        let plain = text_segment("A", false);
        let mut glowing = plain.clone();
        let bloom = BloomParams {
            color: "#00FF00".to_owned(),
            strength: 1.0,
            range: 0.5,
            ..BloomParams::default()
        };
        glowing
            .materials
            .effects
            .push(MaterialEffect::glow("glow", &bloom));
        glowing.tracks[0].segments[0]
            .extra_material_refs
            .push(MaterialId::new("glow"));
        let green = |rgba: &[u8]| {
            rgba.chunks(4)
                .filter(|pixel| pixel[0] == 0 && pixel[1] > 0 && pixel[2] == 0)
                .count()
        };
        assert_eq!(green(&pixels(&plain, 0)), 0);
        assert!(green(&pixels(&glowing, 0)) > 50);
        let segment = &glowing.tracks[0].segments[0];
        let (plain_w, _) = super::text_size(&plain, &OneFont, segment).unwrap();
        let (glow_w, _) = super::text_size(&glowing, &OneFont, segment).unwrap();
        assert!(glow_w > plain_w, "{plain_w} {glow_w}");
    }

    #[test]
    fn a_keyed_glow_strength_brightens_the_glow_between_its_keys() {
        let mut draft = text_segment("A", false);
        let bloom = BloomParams {
            color: "#00FF00".to_owned(),
            strength: 1.0,
            range: 0.5,
            ..BloomParams::default()
        };
        draft
            .materials
            .effects
            .push(MaterialEffect::glow("glow", &bloom));
        let segment = &mut draft.tracks[0].segments[0];
        segment.extra_material_refs.push(MaterialId::new("glow"));
        let strength = cutlass_model::GLOW_STRENGTH_KEYS[0];
        cutlass_model::put_key(segment, strength, Micros(0), 0.0);
        cutlass_model::put_key(segment, strength, Micros(1_000_000), 1.0);
        let green = |rgba: &[u8]| {
            rgba.chunks(4)
                .filter(|pixel| pixel[0] == 0 && pixel[1] > 0 && pixel[2] == 0)
                .count()
        };
        assert_eq!(green(&pixels(&draft, 0)), 0);
        assert!(green(&pixels(&draft, 900_000)) > 50);
    }

    #[test]
    fn a_missing_font_a_hidden_track_and_unreadable_rich_text_draw_nothing() {
        let mut missing = text_segment("A", false);
        missing.materials.texts[0].font_path = "other.ttf".to_owned();
        assert!(!ink(&pixels(&missing, 0)));

        let mut hidden = text_segment("A", false);
        hidden.tracks[0].attribute = TrackAttribute(TrackAttribute::HIDE);
        assert!(!ink(&pixels(&hidden, 0)));

        let mut invisible = text_segment("A", false);
        invisible.tracks[0].segments[0].visible = false;
        assert!(!ink(&pixels(&invisible, 0)));

        assert!(!ink(&pixels(&text_segment("A", true), 0)));
        assert!(ink(&pixels(
            &text_segment(r#"{"text":"A","styles":[]}"#, true),
            0
        )));
    }

    #[test]
    fn a_text_paints_over_the_rows_below_it_and_under_the_rows_above() {
        let mut draft = text_segment("A", false);
        draft
            .materials
            .material_colors
            .push(cutlass_model::MaterialColorConfig {
                id: "solid".into(),
                is_color_clip: true,
                solid_color: "0xFFFF0000".to_owned(),
                ..cutlass_model::MaterialColorConfig::default()
            });
        let mut row = cutlass_model::Track::main("solid");
        row.segments
            .push(Segment::new("solid", "solid", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(row);
        let shown = pixels(&draft, 0);
        assert!(ink(&shown));
        assert!(shown.chunks(4).any(|pixel| pixel == [255, 0, 0, 255]));

        let row = draft.tracks.pop().expect("the solid row");
        draft.tracks.insert(0, row);
        let covered = pixels(&draft, 0);
        assert!(!ink(&covered));
        assert!(covered.chunks(4).all(|pixel| pixel == [255, 0, 0, 255]));
    }

    #[test]
    fn an_alpha_key_hides_the_text_until_the_line_reaches_it() {
        let mut draft = text_segment("A", false);
        draft.tracks[0].segments[0].common_keyframes = vec![CommonKeyframeGroup {
            property_type: "KFTypeAlpha".to_owned(),
            keyframe_list: vec![
                CommonKeyframe {
                    time_offset: Micros(0),
                    values: vec![0.0],
                    curve_type: "Line".to_owned(),
                    ..CommonKeyframe::default()
                },
                CommonKeyframe {
                    time_offset: Micros(1_000),
                    values: vec![1.0],
                    curve_type: "Line".to_owned(),
                    ..CommonKeyframe::default()
                },
            ],
            ..CommonKeyframeGroup::default()
        }];
        assert!(!ink(&pixels(&draft, 0)));
        assert!(ink(&pixels(&draft, 1_000)));
    }

    #[test]
    fn a_nested_text_segment_uses_the_same_font_bytes() {
        let child = text_segment("A", false);
        let mut parent = Draft::empty("parent");
        parent.canvas_config.width = 256;
        parent.canvas_config.height = 256;
        parent.materials.drafts.push(MaterialDraft {
            id: "nest".into(),
            draft: Some(Box::new(child)),
            ..MaterialDraft::default()
        });
        let mut segment = Segment::new("compound", "nest", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        parent.tracks[0].segments.push(segment);
        assert!(ink(&pixels(&parent, 0)));

        parent.tracks[0].segments[0].clip = Clip {
            alpha: 0.0,
            ..Clip::default()
        };
        assert!(!ink(&pixels(&parent, 0)));
    }

    fn words(rows: &[(&str, i64, i64)]) -> WordColumns {
        let mut columns = WordColumns::default();
        for (text, start, end) in rows {
            columns.text.push((*text).to_owned());
            columns.start_time.push(*start);
            columns.end_time.push(*end);
        }
        columns
    }

    #[test]
    fn word_columns_replace_the_text_content() {
        let mut draft = text_segment("A", false);
        draft.materials.texts[0].words = words(&[("\n", 0, 100)]);
        let before = draft.clone();
        assert!(!ink(&pixels(&draft, 0)));
        assert_eq!(draft, before);
    }

    #[test]
    fn a_caption_reports_the_size_of_the_page_showing_at_a_time() {
        let mut draft = text_segment("", false);
        draft.materials.texts[0].words = words(&[("A", 0, 400), ("AB", 500, 1_000)]);
        let segment = draft.tracks[0].segments[0].clone();
        let at = |time: i64| super::text_size_at(&draft, &OneFont, &segment, Micros(time));
        let (width, height) = at(0).expect("the first page has a size");
        // The box is the picture the preview places: the whole page, with
        // the words still to come drawn clear.
        let drawn = |time: i64| {
            let layers = super::text_layers(
                &draft,
                &OneFont,
                256,
                256,
                Micros(time),
                super::KeptText {
                    titles: &mut std::collections::HashMap::new(),
                    captions: &mut std::collections::HashMap::new(),
                    shown_scale: 1.0,
                },
            );
            let extent = layers[0].placed.raster.extent();
            (extent.width, extent.height)
        };
        assert_eq!((width, height), drawn(0));
        assert_eq!(at(700_000), Some(drawn(700_000)));
        // Past its words a caption shows nothing and has no size.
        assert_eq!(at(1_000_000), None);
        // The timeless size still has none for a caption.
        assert_eq!(super::text_size(&draft, &OneFont, &segment), None);
        // A title measures the same with or without a time.
        let title = text_segment("A", false);
        let line = &title.tracks[0].segments[0];
        assert_eq!(
            super::text_size_at(&title, &OneFont, line, Micros(0)),
            super::text_size(&title, &OneFont, line)
        );
        let mut faceless = draft.clone();
        faceless.materials.texts[0].font_path.clear();
        assert_eq!(
            super::text_size_at(&faceless, &OneFont, &segment, Micros(0)),
            None
        );
    }

    #[test]
    fn a_caption_in_3d_brought_close_to_the_camera_is_drawn_at_its_shown_size() {
        let mut draft = text_segment("", false);
        draft.materials.texts[0].words = words(&[("A", 0, 1_000_000)]);
        let mut captions = std::collections::HashMap::new();
        let drawn = |draft: &Draft, captions: &mut std::collections::HashMap<_, _>| {
            let layers = super::text_layers(
                draft,
                &OneFont,
                256,
                256,
                Micros(0),
                super::KeptText {
                    titles: &mut std::collections::HashMap::new(),
                    captions,
                    shown_scale: 1.0,
                },
            );
            layers[0].placed.raster.width()
        };
        let flat = drawn(&draft, &mut std::collections::HashMap::new());
        // Halfway to the default camera: twice as large, and drawn so on
        // its first frame and from what is kept after.
        let space = &mut draft.tracks[0].segments[0].clip.space;
        space.on = true;
        space.z = 50.0 / 36.0;
        for _ in 0..2 {
            let near = drawn(&draft, &mut captions);
            assert!(near.abs_diff(flat * 2) <= 4, "{near} {flat}");
        }
    }

    #[test]
    fn keyed_letters_change_color_between_their_keys() {
        let mut draft = text_segment("A", false);
        let segment = &mut draft.tracks[0].segments[0];
        for (offset, rgb) in [(0, [1.0, 0.0, 0.0]), (1_000_000, [0.0, 0.0, 1.0])] {
            for (name, value) in cutlass_model::TEXT_COLOR_KEYS.iter().zip(rgb) {
                cutlass_model::put_key(segment, name, Micros(offset), value);
            }
        }
        let has =
            |time: i64, rgba: [u8; 4]| pixels(&draft, time).chunks(4).any(|pixel| pixel == rgba);
        assert!(has(0, [255, 0, 0, 255]));
        assert!(!has(0, [255, 255, 255, 255]));
        assert!(has(500_000, [128, 0, 128, 255]));
        assert!(has(999_999, [0, 0, 255, 255]));
    }

    #[test]
    fn keyed_text_size_grows_the_letters_between_its_keys() {
        let mut draft = text_segment("A", false);
        let stored = draft.materials.texts[0].font_size;
        let segment = &mut draft.tracks[0].segments[0];
        let size = cutlass_model::TextStyleKey::Size.names()[0];
        cutlass_model::put_key(segment, size, Micros(0), stored / 2.0);
        cutlass_model::put_key(segment, size, Micros(1_000_000), stored);
        let lit = |time: i64| {
            pixels(&draft, time)
                .chunks(4)
                .filter(|pixel| pixel[3] > 0)
                .count()
        };
        let (small, middle, large) = (lit(0), lit(500_000), lit(999_999));
        assert!(small < middle && middle < large, "{small} {middle} {large}");
        // The drawn picture follows the key each frame, not a kept one.
        assert_eq!(lit(0), small);
        // The box the stage shows follows the keyed size too.
        let segment = &draft.tracks[0].segments[0];
        let box_at = |time: i64| super::text_size_at(&draft, &OneFont, segment, Micros(time));
        let (small, large) = (box_at(0).unwrap(), box_at(999_999).unwrap());
        assert!(
            small.0 < large.0 && small.1 < large.1,
            "{small:?} {large:?}"
        );
    }

    #[test]
    fn a_caption_word_uses_the_material_color() {
        let mut draft = text_segment("", false);
        draft.materials.texts[0].text_color = "#FF0000".to_owned();
        draft.materials.texts[0].words = words(&[("A", 0, 1_000)]);
        let before = draft.clone();
        let shown = pixels(&draft, 0);
        assert!(shown.chunks(4).any(|pixel| pixel == [255, 0, 0, 255]));
        assert!(
            pixels(&draft, 1_000_000)
                .chunks(4)
                .all(|pixel| pixel == [0, 0, 0, 0])
        );
        assert_eq!(draft, before);
    }

    #[test]
    fn current_words_are_the_caption_that_is_drawn() {
        let mut draft = text_segment("", false);
        draft.materials.texts[0].text_color = "#FF0000".to_owned();
        draft.materials.texts[0].words = words(&[("\n", 0, 100)]);
        draft.materials.texts[0].current_words = words(&[("A", 0, 1_000)]);
        assert!(
            pixels(&draft, 0)
                .chunks(4)
                .any(|pixel| pixel == [255, 0, 0, 255])
        );
    }

    #[test]
    fn a_caption_style_pages_colors_sizes_and_boxes_the_spoken_word() {
        let mut draft = text_segment("", false);
        draft.materials.texts[0].font_size = 32.0;
        // Milliseconds: AB, then BA, then AA, then BB.
        draft.materials.texts[0].words = words(&[
            ("AB", 0, 200),
            ("BA", 200, 400),
            ("AA", 400, 600),
            ("BB", 600, 800),
        ]);
        let plain = pixels(&draft, 100_000);
        let width = 256;
        let wide = |rgba: &[u8]| inked_span(rgba, width).0;
        let yellow = |rgba: &[u8]| {
            rgba.chunks(4)
                .filter(|pixel| {
                    pixel[0] > 200 && pixel[1] > 180 && pixel[2] < 120 && pixel[3] == 255
                })
                .count()
        };
        // One word a page shows the spoken word alone.
        draft.materials.texts[0].caption_style = "one-word".to_owned();
        let one = pixels(&draft, 100_000);
        assert!(
            wide(&one) < wide(&plain) / 2,
            "{} {}",
            wide(&one),
            wide(&plain)
        );
        // Karaoke turns the spoken and read words yellow, the rest stay.
        draft.materials.texts[0].caption_style = "karaoke".to_owned();
        let early = pixels(&draft, 100_000);
        let later = pixels(&draft, 500_000);
        assert!(yellow(&early) > 0 && yellow(&later) > yellow(&early));
        assert!(ink(&early));
        // Highlight puts a yellow box behind the spoken word.
        draft.materials.texts[0].caption_style = "highlight".to_owned();
        let boxed = pixels(&draft, 100_000);
        // A box is one unbroken run of yellow across the word; inked
        // letters alone are broken up by the gaps between their strokes.
        let run = |rgba: &[u8]| {
            rgba.chunks(width * 4)
                .map(|row| {
                    row.chunks(4)
                        .fold((0, 0), |(best, now), pixel| {
                            let on = pixel[0] > 200 && pixel[1] > 180 && pixel[2] < 120;
                            let now = if on && pixel[3] == 255 { now + 1 } else { 0 };
                            (best.max(now), now)
                        })
                        .0
                })
                .max()
                .unwrap_or(0)
        };
        assert!(
            run(&boxed) > run(&early) * 2,
            "{} {}",
            run(&boxed),
            run(&early)
        );
        // Word by word hides the words not yet spoken.
        draft.materials.texts[0].caption_style = "word-by-word".to_owned();
        let first = pixels(&draft, 100_000);
        let all = pixels(&draft, 700_000);
        assert!(wide(&first) < wide(&all));
        // Pop grows the spoken word.
        draft.materials.texts[0].caption_style = "classic".to_owned();
        let classic = pixels(&draft, 100_000);
        draft.materials.texts[0].caption_style = "pop".to_owned();
        let pop = pixels(&draft, 100_000);
        assert_ne!(pop, classic);
        // An unknown style draws the words plain.
        draft.materials.texts[0].caption_style = "loud".to_owned();
        assert_eq!(pixels(&draft, 100_000), plain);
    }

    #[test]
    fn a_turned_caption_word_turns_about_its_middle() {
        use cutlass_captions::{CaptionQuery, Channel, Key, PageLimits, RangeStyles};
        let mut text = MaterialText::new("caption");
        text.font_size = 64.0;
        text.words = words(&[("AAA", 0, 1_000), ("B", 1_000, 2_000)]);
        let mut styles = RangeStyles::identity();
        styles.reading.rotation = Channel {
            keys: vec![Key {
                millis: 0,
                value: 90.0,
            }],
        };
        let frame = cutlass_captions::sample_caption(&CaptionQuery {
            material: &text,
            font: FONT,
            faces: cutlass_captions::Faces::NONE,
            timeline: Micros(500_000),
            placed_at: Micros(0),
            limits: PageLimits {
                words_per_line: 0,
                lines_per_page: 0,
            },
            keywords: &[],
            styles: &styles,
            stagger_shift_ms: 0,
            hold_gaps: false,
        })
        .unwrap();
        let looks = super::caption_looks(&frame, [255, 255, 255, 255]).unwrap();
        let pose = |source: usize| looks[&source].pose;
        // The spoken word's three letters each turn a quarter, and its
        // first and last swing round its middle letter onto one column.
        assert!((0..3).all(|source| pose(source).turn == 90.0));
        assert!(pose(1).dx.abs() < 1e-6 && pose(1).dy.abs() < 1e-6);
        assert!(pose(0).dy < 0.0 && pose(2).dy > 0.0);
        let across = |source: usize| f64::from(frame.letters.letters[source].glyph.x) / 64.0;
        let x = |source: usize| across(source) + pose(source).dx;
        assert!((x(0) - x(1)).abs() < 1e-3 && (x(2) - x(1)).abs() < 1e-3);
        // The word not yet spoken stands upright.
        assert_eq!(pose(4).turn, 0.0);
    }

    #[test]
    fn every_caption_style_draws_its_words_and_settles_once_said() {
        let mut draft = text_segment("", false);
        draft.materials.texts[0].font_size = 32.0;
        draft.materials.texts[0].words = words(&[("AB", 0, 400), ("BA", 400, 800)]);
        draft.materials.texts[0].caption_keywords = vec![1];
        for style in cutlass_captions::CAPTION_STYLES.iter() {
            draft.materials.texts[0].caption_style = style.key.to_owned();
            // Each style draws while a word is said and after.
            for time in [50_000, 300_000, 900_000] {
                let drawn = pixels(&draft, time)
                    .chunks(4)
                    .filter(|pixel| pixel[3] > 40)
                    .count();
                assert!(drawn > 50, "{} at {time}: {drawn}", style.key);
            }
        }
    }

    #[test]
    fn a_hidden_caption_word_leaves_no_outline() {
        let mut draft = text_segment("", false);
        draft.materials.texts[0].font_size = 32.0;
        draft.materials.texts[0].caption_style = "word-by-word".to_owned();
        draft.materials.texts[0].border_color = "#FF0000".to_owned();
        draft.materials.texts[0].border_alpha = 1.0;
        draft.materials.texts[0].border_width = 0.08;
        draft.materials.texts[0].words = words(&[
            ("AB", 0, 200),
            ("BA", 200, 400),
            ("AA", 400, 600),
            ("BB", 600, 800),
        ]);
        let red = |rgba: &[u8]| {
            rgba.chunks(4)
                .filter(|pixel| pixel[0] > 200 && pixel[1] < 60 && pixel[3] > 200)
                .count()
        };
        // One word of four shown: about a quarter of the outline.
        let first = red(&pixels(&draft, 100_000));
        let all = red(&pixels(&draft, 700_000));
        assert!(first > 0 && first * 2 < all, "{first} {all}");
    }

    #[test]
    fn a_dimmed_caption_word_keeps_the_caption_color() {
        let mut draft = text_segment("", false);
        draft.materials.texts[0].font_size = 32.0;
        draft.materials.texts[0].text_color = "#FF0000".to_owned();
        // Neon draws the words not being spoken at seven tenths.
        draft.materials.texts[0].caption_style = "neon".to_owned();
        draft.materials.texts[0].words = words(&[("AB", 0, 200), ("BA", 200, 400)]);
        let rgba = pixels(&draft, 100_000);
        let white = rgba
            .chunks(4)
            .any(|pixel| pixel[0] > 200 && pixel[1] > 200 && pixel[2] > 200);
        assert!(!white, "no word is drawn white");
        let dim_red = rgba
            .chunks(4)
            .any(|pixel| pixel[0] > 100 && pixel[1] < 30 && (150..220).contains(&pixel[3]));
        assert!(dim_red, "the unread word is the caption's red, dimmed");
    }

    #[test]
    fn a_styled_caption_holds_its_spoken_box_through_a_pause() {
        let mut draft = text_segment("", false);
        draft.materials.texts[0].font_size = 32.0;
        draft.materials.texts[0].caption_style = "highlight".to_owned();
        // A pause from 200 to 600 milliseconds between the words.
        draft.materials.texts[0].words = words(&[("AB", 0, 200), ("BA", 600, 800)]);
        let yellow = |rgba: &[u8]| {
            rgba.chunks(4)
                .filter(|pixel| {
                    pixel[0] > 200 && pixel[1] > 180 && pixel[2] < 120 && pixel[3] == 255
                })
                .count()
        };
        let spoken = pixels(&draft, 100_000);
        let paused = pixels(&draft, 400_000);
        assert!(yellow(&spoken) > 0);
        assert_eq!(paused, spoken, "the box stays on the first word");
        // Plain captions keep the old way: nothing is lit in the pause.
        draft.materials.texts[0].caption_style = String::new();
        assert_eq!(yellow(&pixels(&draft, 400_000)), 0);
    }

    #[test]
    fn a_caption_takes_its_material_outline_shadow_and_box_like_a_title() {
        let mut draft = text_segment("", false);
        draft.materials.texts[0].words = words(&[("AB", 0, 500), ("BA", 500, 1_000)]);
        let has = |rgba: &[u8], color: [u8; 4]| rgba.chunks(4).any(|pixel| pixel == color);
        let plain = pixels(&draft, 100_000);
        assert!(ink(&plain));
        assert!(!has(&plain, [255, 0, 0, 255]));
        let text = &mut draft.materials.texts[0];
        text.border_color = "#FF0000".to_owned();
        text.border_alpha = 1.0;
        text.border_width = 0.08;
        let outlined = pixels(&draft, 100_000);
        assert!(has(&outlined, [255, 0, 0, 255]), "a red outline");
        assert!(ink(&outlined), "white letters inside it");
        let text = &mut draft.materials.texts[0];
        text.border_color = String::new();
        text.background_style = 1;
        text.background_color = "#0000FF".to_owned();
        text.background_alpha = 1.0;
        let boxed = pixels(&draft, 100_000);
        assert!(has(&boxed, [0, 0, 255, 255]), "a blue box behind the page");
        let text = &mut draft.materials.texts[0];
        text.background_style = 0;
        text.has_shadow = true;
        text.shadow_color = "#00FF00".to_owned();
        text.shadow_alpha = 1.0;
        text.shadow_distance = 8.0;
        let shaded = pixels(&draft, 100_000);
        assert!(
            shaded
                .chunks(4)
                .any(|pixel| pixel[1] > 100 && pixel[0] < 50 && pixel[3] > 100),
            "a green shadow"
        );
    }

    #[test]
    fn a_keyword_takes_the_spoken_look_and_a_stagger_runs_across_its_letters() {
        let mut draft = text_segment("", false);
        draft.materials.texts[0].font_size = 32.0;
        draft.materials.texts[0].caption_style = "karaoke".to_owned();
        draft.materials.texts[0].words = words(&[("AB", 0, 200), ("BA", 200, 400)]);
        let yellow = |rgba: &[u8]| {
            rgba.chunks(4)
                .filter(|pixel| {
                    pixel[0] > 200 && pixel[1] > 180 && pixel[2] < 120 && pixel[3] == 255
                })
                .count()
        };
        // Before either word is spoken nothing is yellow, unless it is marked.
        let unmarked = pixels(&draft, 0);
        draft.materials.texts[0].caption_keywords = vec![1];
        let marked = pixels(&draft, 0);
        assert!(
            yellow(&marked) > yellow(&unmarked),
            "the keyword is drawn yellow"
        );
        // A mark past the words is left out.
        draft.materials.texts[0].caption_keywords = vec![9];
        assert_eq!(pixels(&draft, 0), unmarked);

        // Pop grows the spoken word; with a stagger its letters grow in turn.
        draft.materials.texts[0].caption_keywords.clear();
        draft.materials.texts[0].caption_style = "pop".to_owned();
        let together = pixels(&draft, 210_000);
        draft.materials.texts[0].caption_stagger_ms = 150;
        let staggered = pixels(&draft, 210_000);
        assert_ne!(together, staggered);
    }

    #[test]
    fn a_caption_accent_is_drawn_in_place_of_the_styles_own_colour() {
        let mut draft = text_segment("", false);
        draft.materials.texts[0].font_size = 32.0;
        draft.materials.texts[0].caption_style = "karaoke".to_owned();
        draft.materials.texts[0].words = words(&[("AB", 0, 200), ("BA", 200, 400)]);
        let count = |rgba: &[u8], test: fn(&[u8]) -> bool| {
            rgba.chunks(4).filter(|pixel| test(pixel)).count()
        };
        let yellow: fn(&[u8]) -> bool =
            |pixel| pixel[0] > 200 && pixel[1] > 180 && pixel[2] < 120 && pixel[3] == 255;
        let green: fn(&[u8]) -> bool =
            |pixel| pixel[0] < 60 && pixel[1] > 200 && pixel[2] < 60 && pixel[3] == 255;

        // While the first word is spoken it is the style's yellow.
        let own = pixels(&draft, 100_000);
        assert!(count(&own, yellow) > 0, "karaoke speaks in yellow");
        assert_eq!(count(&own, green), 0);

        // With an accent it is that colour, and none of the yellow is left.
        draft.materials.texts[0].caption_accent = "#00ff00".to_owned();
        let accented = pixels(&draft, 100_000);
        assert_eq!(count(&accented, green), count(&own, yellow));
        assert_eq!(count(&accented, yellow), 0);

        // An accent that is not a colour leaves the style as it was.
        draft.materials.texts[0].caption_accent = "green".to_owned();
        assert_eq!(pixels(&draft, 100_000), own);

        // A style that marks no word in a colour ignores it.
        draft.materials.texts[0].caption_style = "classic".to_owned();
        let plain = pixels(&draft, 100_000);
        draft.materials.texts[0].caption_accent = "#00ff00".to_owned();
        assert_eq!(pixels(&draft, 100_000), plain);
    }

    #[test]
    fn a_long_plain_caption_shows_the_page_being_spoken_inside_the_canvas() {
        let mut draft = text_segment("", false);
        draft.materials.texts[0].font_size = 24.0;
        // Thirty words, a tenth of a second each, with no style and no line
        // width: Plain.
        let rows: Vec<(String, i64, i64)> = (0..30)
            .map(|index| {
                (
                    match index / 12 {
                        0 => "AB",
                        1 => "BA",
                        _ => "AA",
                    }
                    .to_owned(),
                    index * 30,
                    index * 30 + 30,
                )
            })
            .collect();
        let rows: Vec<(&str, i64, i64)> = rows
            .iter()
            .map(|(text, start, end)| (text.as_str(), *start, *end))
            .collect();
        draft.materials.texts[0].words = words(&rows);
        assert!(draft.materials.texts[0].caption_style.is_empty());
        assert_eq!(draft.materials.texts[0].line_max_width, 0.0);
        let width = 256;
        let first = pixels(&draft, 0);
        let later = pixels(&draft, 700_000);
        assert!(ink(&first) && ink(&later));
        // The page moves on as the words are spoken.
        assert_ne!(first, later);
        // A page is two short lines, not thirty words on one.
        let (wide, tall) = inked_span(&first, width);
        assert!(wide <= width * 9 / 10, "{wide}");
        assert!(tall < 24 * 4, "{tall}");
        // Six words a line are wider than the canvas at a larger size: the
        // line wraps inside it.
        draft.materials.texts[0].font_size = 48.0;
        let big = pixels(&draft, 0);
        let (wide, _) = inked_span(&big, width);
        assert!(ink(&big));
        assert!(wide <= width * 9 / 10 + 2, "{wide}");
        assert_eq!(
            cutlass_captions::caption_limits(""),
            cutlass_captions::PLAIN_LIMITS
        );
        assert_eq!(
            cutlass_captions::caption_limits("one-word"),
            cutlass_captions::caption_style("one-word").unwrap().limits
        );
    }
}
