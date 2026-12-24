use std::fmt;

use cutlass_compositor::{Device, Extent, Frame};
use cutlass_effects::{MissingPackages, PackageStore};
use cutlass_engine::ReaderFactory;
use cutlass_generated::{PictureSource, SolidColor};
use cutlass_model::{Draft, Micros};
use cutlass_picture::{CpuBytes, Picture, Sample};

use crate::canvas::canvas_rgba;
use crate::effect::{
    Done, RecipeMark, StackLayer, clip_package, clip_passes, colour_marks, present, recipe_marks,
};
use crate::gpu::{FrameLayers, GpuLayer};
use crate::lottie::{LottieLayer, PlacedLottie, lottie_layers, shape_layers};
use crate::media::{OpenClips, Placed, video_layers};
use crate::model3d::PlacedModel;
use crate::nest::{NestPass, NestedLayer, NestedPicture, nest_layers};
use crate::sources::{SolidLayer, solid_layers};
use crate::text::{TextLayer, text_layers};
use crate::transition::Side;

/// Font bytes for a text material's `font_path`.
///
/// Evaluation does not open that path. A face this returns `None` for is not drawn.
pub trait Fonts {
    /// The font file named by `path`, or `None` when this table does not have it.
    fn face(&self, path: &str) -> Option<&[u8]>;

    /// A face that draws `character`, for a title whose own face cannot:
    /// with `emoji`, one that draws it in color. `None` when this table
    /// has no such face; the character is then drawn as missing.
    fn fallback(&self, character: char, emoji: bool) -> Option<&[u8]> {
        let _ = (character, emoji);
        None
    }

    /// The face of the family of the face named `path` that is bold,
    /// italic, or both, with which of the two it is. `None` when the
    /// family has no such face; the letters are then thickened or leaned.
    fn styled(&self, path: &str, bold: bool, italic: bool) -> Option<(&[u8], bool, bool)> {
        let _ = (path, bold, italic);
        None
    }
}

/// No font bytes. Text segments are not drawn.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoFonts;

impl Fonts for NoFonts {
    fn face(&self, _path: &str) -> Option<&[u8]> {
        None
    }
}

static NO_FONTS: NoFonts = NoFonts;
static NO_PACKAGES: MissingPackages = MissingPackages;

/// A draft borrowed for evaluation. The draft is not written.
#[derive(Clone, Copy)]
pub struct Snapshot<'a> {
    draft: &'a Draft,
    fonts: &'a dyn Fonts,
    packages: &'a dyn PackageStore,
}

impl<'a> Snapshot<'a> {
    /// No font bytes and no package store. Text and effects are not drawn.
    #[must_use]
    pub fn new(draft: &'a Draft) -> Self {
        Self::prepare(draft, &NO_FONTS, &NO_PACKAGES)
    }

    /// `fonts` is consulted for each text segment. Effects are not drawn.
    #[must_use]
    pub fn with_fonts(draft: &'a Draft, fonts: &'a dyn Fonts) -> Self {
        Self::prepare(draft, fonts, &NO_PACKAGES)
    }

    /// `packages` is consulted for each effect. Text is not drawn.
    #[must_use]
    pub fn with_packages(draft: &'a Draft, packages: &'a dyn PackageStore) -> Self {
        Self::prepare(draft, &NO_FONTS, packages)
    }

    /// `fonts` and `packages` are consulted. The draft is not written.
    #[must_use]
    pub fn with_fonts_and_packages(
        draft: &'a Draft,
        fonts: &'a dyn Fonts,
        packages: &'a dyn PackageStore,
    ) -> Self {
        Self::prepare(draft, fonts, packages)
    }

    fn prepare(draft: &'a Draft, fonts: &'a dyn Fonts, packages: &'a dyn PackageStore) -> Self {
        Self {
            draft,
            fonts,
            packages,
        }
    }

    #[must_use]
    pub fn draft(self) -> &'a Draft {
        self.draft
    }

    pub(crate) fn fonts(self) -> &'a dyn Fonts {
        self.fonts
    }

    pub(crate) fn packages(self) -> &'a dyn PackageStore {
        self.packages
    }
}

/// Why a snapshot did not produce a frame.
#[derive(Debug, PartialEq, Eq)]
pub enum EvalError<E> {
    /// The canvas width or height is not a framebuffer size.
    Canvas,
    /// The compositor or the device refused the frame.
    Compose(cutlass_compositor::ComposeError<E>),
    /// The export clock did not accept the picture.
    Wait,
    /// This clip is a 3D model, which only a GPU draws, and the frame was
    /// asked of the CPU. A film without its subject is no use, so it is
    /// not left out.
    Model(cutlass_model::SegmentId),
}

impl<E: fmt::Display> fmt::Display for EvalError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Canvas => formatter.write_str("the canvas size is not a frame"),
            Self::Compose(error) => write!(formatter, "{error}"),
            Self::Wait => formatter.write_str("export did not accept the frame"),
            Self::Model(clip) => write!(
                formatter,
                "clip {clip} is a 3D model, which only a graphics processor (GPU) can draw"
            ),
        }
    }
}

impl<E: std::error::Error> std::error::Error for EvalError<E> {}

pub(crate) fn canvas_extent(draft: &Draft) -> Option<Extent> {
    let width = u32::try_from(draft.canvas_config.width).ok()?;
    let height = u32::try_from(draft.canvas_config.height).ok()?;
    let extent = Extent { width, height };
    extent.rgba_len()?;
    Some(extent)
}

/// The composited frame at `time`. The snapshot's draft is not changed.
///
/// Solids, text, nested drafts, video, and effect packages share one paint
/// order, [`cutlass_model::PaintLayers`]: by row, the top row on top, then
/// place on the row, with Free layer's own order for its pictures.
/// A video the factory
/// cannot open is skipped. A text segment whose face the snapshot does not
/// supply is skipped. An effect whose package the snapshot does not supply
/// is skipped. A transition package fades the pictures that meet at its cut.
/// A missing package stays a hard cut. The project canvas color is under
/// every layer. An open file
/// in `clips` is seeked when `time` changes.
/// `revision` drops those files when the draft changes.
pub fn frame<D: Device>(
    snapshot: &Snapshot<'_>,
    time: Micros,
    device: &mut D,
    media: &ReaderFactory,
    clips: &mut OpenClips,
    revision: u64,
) -> Result<Frame, EvalError<D::Error>> {
    frame_in(snapshot, time, device, media, clips, revision, None)
}

/// The composited picture. A relative media path is joined to `root`.
pub fn frame_in<D: Device>(
    snapshot: &Snapshot<'_>,
    time: Micros,
    device: &mut D,
    media: &ReaderFactory,
    clips: &mut OpenClips,
    revision: u64,
    root: Option<&std::path::Path>,
) -> Result<Frame, EvalError<D::Error>> {
    clips.set_project(root);
    clips.begin_frame();
    compose(snapshot, time, device, media, clips, revision, &[])
}

/// The frame as GPU layers: the project background, then every layer in
/// order. A clip the GPU path covers is its decoded picture and placement,
/// a solid is one stretched pixel, and the rest are their CPU pictures.
/// Effects, looks, adjustment layers and effect packages are layers of
/// their own over the layers before them, and a clip's own colour work,
/// mask, selection and package run over that clip alone, as [`frame_in`]
/// runs them on the CPU.
pub fn layers_in<D: Device>(
    snapshot: &Snapshot<'_>,
    time: Micros,
    device: &mut D,
    media: &ReaderFactory,
    clips: &mut OpenClips,
    revision: u64,
    root: Option<&std::path::Path>,
) -> Result<FrameLayers, EvalError<D::Error>> {
    clips.set_project(root);
    clips.begin_frame();
    compose_layers(snapshot, time, device, media, clips, revision, &[])
}

/// [`layers_in`] for a draft under `ancestors`, as a compound's child is.
pub(crate) fn compose_layers<D: Device>(
    snapshot: &Snapshot<'_>,
    time: Micros,
    device: &mut D,
    media: &ReaderFactory,
    clips: &mut OpenClips,
    revision: u64,
    ancestors: &[cutlass_model::DraftId],
) -> Result<FrameLayers, EvalError<D::Error>> {
    let store = snapshot.packages();
    with_layers(
        snapshot,
        time,
        device,
        media,
        clips,
        revision,
        ancestors,
        true,
        |draft, _device, extent, layers, sources| {
            let stack = stack_of(draft, time, extent, layers);
            let effects = recipe_marks(draft, time, extent, &stack);
            let colours = colour_marks(draft, store, time, extent, &stack);
            // The effects bound to a clip drawn only as a matte.
            let source_bound = if sources.is_empty() {
                Vec::new()
            } else {
                recipe_marks(draft, time, extent, &stack_of(draft, time, extent, sources))
                    .into_iter()
                    .filter(|mark| mark.bound.is_some())
                    .collect()
            };
            Ok(gpu_layers(
                draft,
                store,
                time,
                extent,
                layers,
                Marks {
                    effects,
                    colours,
                    sources,
                    source_bound: &source_bound,
                },
            ))
        },
    )
}

/// `layers` as GPU layers, with `effects` (recipes) and `colours` (looks,
/// adjustment layers and effect packages) each over the layers before it,
/// and every clip's own colour work, mask, selection, package, bound
/// recipes and track matte over that clip alone.
fn gpu_layers(
    draft: &Draft,
    store: &dyn PackageStore,
    time: Micros,
    extent: Extent,
    layers: &[Ordered<'_>],
    marks: Marks<'_, '_>,
) -> FrameLayers {
    let Marks {
        effects,
        colours,
        sources,
        source_bound,
    } = marks;
    let mut out = Vec::new();
    let (bound, effects): (Vec<RecipeMark>, Vec<RecipeMark>) =
        effects.into_iter().partition(|mark| mark.bound.is_some());
    let effect = |mark: RecipeMark| match mark.glass {
        Some(glass) => GpuLayer::glass(mark.steps, glass, extent.width, extent.height),
        None => GpuLayer::effect(mark.steps, mark.mask, extent.width, extent.height),
    };
    // Each with whether it runs just under its own clip: a shape's frost.
    let mut marks: Vec<((i32, usize, usize), bool, GpuLayer)> = effects
        .into_iter()
        .map(|mark| {
            let (key, under) = (mark.key, mark.under);
            let layer = if cutlass_effects::steps_read_subject(&mark.steps) {
                // Its subjects are filled in as the clips under it are drawn.
                GpuLayer::body(
                    mark.steps,
                    mark.mask,
                    FrameLayers {
                        width: extent.width,
                        height: extent.height,
                        layers: Vec::new(),
                    },
                )
            } else {
                effect(mark)
            };
            (key, under, layer)
        })
        .chain(colours.into_iter().map(|(key, layer)| (key, false, layer)))
        .collect();
    marks.sort_by_key(|(key, _, _)| crate::effect::drawn_at(*key));
    // A body effect on a lane of its own lights the people in the video
    // clips under it: their subjects, gathered as the clips are drawn.
    let free_body = marks
        .iter()
        .any(|(_, _, mark)| matches!(mark.source, crate::gpu::GpuSource::BodyEffect { .. }));
    let mut below: Vec<GpuLayer> = Vec::new();
    // Clips one after another that move together, each with nothing on it
    // but its move blur, drawn on one canvas and smeared once, so where
    // they meet they leave no seam.
    let mut moving: Option<(crate::gpu::MoveBlurField, Vec<GpuLayer>)> = None;
    let mut effects = marks.into_iter().peekable();
    let defocus = crate::media::Defocus::at(draft, time, (extent.width, extent.height));
    if let Some(pixel) = draft
        .canvas_config
        .background
        .as_deref()
        .and_then(canvas_rgba)
        .and_then(|pixel| CpuBytes::new(1, 1, pixel.to_vec()).ok())
    {
        out.push(GpuLayer::fill(pixel));
    }
    for layer in layers {
        let layer_at = crate::effect::drawn_at(layer.key);
        while let Some((_, _, mark)) = effects.next_if(|(key, under, _)| {
            let at = crate::effect::drawn_at(*key);
            at < layer_at || (*under && at == layer_at)
        }) {
            land(&mut out, &mut moving, extent);
            out.push(with_subjects(mark, &below));
        }
        let mut drawn = drawn_layers(layer, time);
        let edge = layer.edge(draft, time, extent);
        let mut own = clip_passes(
            draft,
            time,
            extent,
            layer.key.1,
            layer.key.2,
            layer.done(),
            edge,
        );
        let package = clip_package(draft, store, time, layer.key.1, layer.key.2);
        let package_blend = package.as_ref().and_then(|pass| pass.blend);
        // A blend package's own pass is its fade, left out when it has none.
        if let Some(pass) = package.filter(|pass| {
            pass.blend.is_none()
                || pass
                    .faded
                    .iter()
                    .enumerate()
                    .any(|(alpha, faded)| usize::from(*faded) != alpha)
        }) {
            own.push(GpuLayer::package(pass, extent.width, extent.height));
        }
        let bound_here: Vec<&RecipeMark> = bound
            .iter()
            .filter(|mark| mark.bound == Some((layer.key.1, layer.key.2)))
            .collect();
        // What a body effect bound here reads: a video clip cut down to
        // the matte that finds its subject, or a title, sticker or shape
        // as it is drawn, whose alpha is its own shape; then the clip's own
        // masks and selection, so a cut-down clip's subject is cut too;
        // then the clip's frame, marked faintly, so nothing past its edge
        // is lit.
        let bound_reads = bound_here
            .iter()
            .any(|mark| cutlass_effects::steps_read_subject(&mark.steps));
        let free_reads = free_body && matches!(layer.paint, Paint::Video(_));
        let subject = (bound_reads || free_reads)
            .then(|| match &layer.paint {
                Paint::Video(placed) => placed.subject_gpu(time).zip(placed.frame_gpu(time)),
                // A title or a colour has no frame edge to cut a subject:
                // the whole canvas is its frame.
                _ => GpuLayer::whole_frame(extent.width, extent.height).map(|frame| {
                    let body = drawn.iter().cloned().map(GpuLayer::unshadowed);
                    (body.collect(), vec![frame])
                }),
            })
            .flatten()
            .map(|(mut subject, frame)| {
                subject.extend(own.iter().cloned().map(GpuLayer::unlit));
                // Faint over the subject, the frame leaves the subject's
                // alpha the same once the mark is taken off; the clip's
                // own masks do not cut it.
                subject.extend(frame);
                subject
            });
        let lit_below = (free_reads && subject.is_some()).then(|| {
            GpuLayer::nested(FrameLayers {
                width: extent.width,
                height: extent.height,
                layers: subject.clone().unwrap_or_default(),
            })
        });
        let subject = subject.filter(|_| bound_reads);
        let drawn_from = out.len();
        // The plain effects bound here, bottom first, run as one chain
        // while none has a mask of its own, so a map one leaves reaches
        // the next. A body effect or a masked one runs alone, and the
        // chain starts again after it.
        let mut stack: Vec<cutlass_effects::StackedEffect> = Vec::new();
        let joined = |stack: &mut Vec<cutlass_effects::StackedEffect>| {
            (!stack.is_empty()).then(|| {
                GpuLayer::effect(
                    cutlass_effects::join_effects(std::mem::take(stack)),
                    None,
                    extent.width,
                    extent.height,
                )
            })
        };
        // Noise is laid over the clip's own box, so a reveal on a small
        // title runs as long as it does on a full-frame picture.
        let clip_box = crate::effect::drawn_box(&drawn, extent.width, extent.height);
        for mark in bound_here {
            let steps = crate::effect::over_box(&mark.steps, clip_box, extent.width, extent.height);
            match &subject {
                Some(subject) if cutlass_effects::steps_read_subject(&mark.steps) => {
                    own.extend(joined(&mut stack));
                    own.push(GpuLayer::body(
                        mark.steps.clone(),
                        mark.mask.clone(),
                        FrameLayers {
                            width: extent.width,
                            height: extent.height,
                            layers: subject.clone(),
                        },
                    ));
                }
                // With no subject yet, a body effect's blocks leave the
                // clip as it is.
                _ if mark.mask.is_none() => stack.push(cutlass_effects::StackedEffect {
                    steps,
                    leaves: mark.leaves,
                    reads_left: mark.reads_left.clone(),
                }),
                _ => {
                    own.extend(joined(&mut stack));
                    own.push(GpuLayer::effect(
                        steps,
                        mark.mask.clone(),
                        extent.width,
                        extent.height,
                    ));
                }
            }
        }
        own.extend(joined(&mut stack));
        let segment = draft
            .tracks
            .get(layer.key.1)
            .and_then(|track| track.segments.get(layer.key.2));
        // Moving, the clip and its own work are smeared along the path
        // each point takes; off the camera's focus, softened; both before
        // it lands or mixes.
        let smear = segment.and_then(|segment| {
            crate::media::move_blur_field(draft, segment, time, (extent.width, extent.height))
        });
        let soft = defocus
            .zip(segment)
            .and_then(|(defocus, segment)| defocus.field(draft, segment, time, layer.depth_row()));
        let mode = segment
            .and_then(|segment| cutlass_effects::segment_blend(draft, segment))
            .or(package_blend);
        // A track matte cuts the clip and all its own work, before it
        // lands or mixes. A source not drawn now keeps nothing.
        let matte = cutlass_model::matte_of(draft, layer.key.1, layer.key.2).map(
            |(track, place, matte)| {
                let layers = sources
                    .iter()
                    .find(|source| (source.key.1, source.key.2) == (track, place))
                    .map(|source| {
                        matte_source_layers(
                            draft,
                            store,
                            time,
                            extent,
                            source,
                            source_bound,
                            defocus,
                        )
                    })
                    .unwrap_or_default();
                GpuLayer::matte(
                    FrameLayers {
                        width: extent.width,
                        height: extent.height,
                        layers,
                    },
                    matte.mode,
                    matte.invert,
                )
            },
        );
        let alone =
            !free_body && own.is_empty() && soft.is_none() && mode.is_none() && matte.is_none();
        if let Some(field) = smear.filter(|_| alone && !drawn.is_empty()) {
            match moving.as_mut() {
                Some((held, layers)) if held.same_path(&field, extent.width, extent.height) => {
                    layers.extend(drawn);
                }
                _ => {
                    land(&mut out, &mut moving, extent);
                    moving = Some((field, drawn));
                }
            }
            continue;
        }
        land(&mut out, &mut moving, extent);
        if let Some(smear) = smear {
            own.push(GpuLayer::cut(
                crate::GpuSource::MoveBlur(Box::new(smear)),
                extent.width,
                extent.height,
            ));
        }
        if let Some(soft) = soft {
            own.push(GpuLayer::cut(
                crate::GpuSource::Defocus(soft),
                extent.width,
                extent.height,
            ));
        }
        own.extend(matte);
        if drawn.is_empty() {
            // Nothing of this clip shows at this time.
        } else if let Some(mode) = mode {
            // The clip and its own effects on a canvas of their own, mixed
            // with everything below.
            drawn.extend(own);
            out.push(GpuLayer::blend(
                mode,
                FrameLayers {
                    width: extent.width,
                    height: extent.height,
                    layers: drawn,
                },
            ));
        } else if own.is_empty() {
            out.extend(drawn);
        } else {
            // The clip is drawn on a canvas of its own, its effects run over
            // that canvas only, and the result lands like any other layer.
            drawn.extend(own);
            out.push(GpuLayer::nested(FrameLayers {
                width: extent.width,
                height: extent.height,
                layers: drawn,
            }));
        }
        // A clip drawn over the people below hides them from a free body
        // effect over it all; then its own people join them.
        if free_body && !below.is_empty() && out.len() > drawn_from {
            below.push(GpuLayer::erase(FrameLayers {
                width: extent.width,
                height: extent.height,
                layers: out[drawn_from..].to_vec(),
            }));
        }
        below.extend(lit_below);
    }
    land(&mut out, &mut moving, extent);
    out.extend(effects.map(|(_, _, layer)| with_subjects(layer, &below)));
    FrameLayers {
        width: extent.width,
        height: extent.height,
        layers: out,
    }
}

/// The clips held to be smeared together, on a canvas of their own and
/// smeared once, put in `out`.
fn land(
    out: &mut Vec<GpuLayer>,
    moving: &mut Option<(crate::gpu::MoveBlurField, Vec<GpuLayer>)>,
    extent: Extent,
) {
    if let Some((field, mut layers)) = moving.take() {
        layers.push(GpuLayer::cut(
            crate::GpuSource::MoveBlur(Box::new(field)),
            extent.width,
            extent.height,
        ));
        out.push(GpuLayer::nested(FrameLayers {
            width: extent.width,
            height: extent.height,
            layers,
        }));
    }
}

/// What runs over the frame's layers: `effects` (recipes) and `colours`
/// (looks, adjustment layers and effect packages), each over the layers
/// before it; and the clips drawn only as track mattes this frame, with
/// the effects bound to them.
struct Marks<'s, 'a> {
    effects: Vec<RecipeMark>,
    colours: Vec<((i32, usize, usize), GpuLayer)>,
    sources: &'s [Ordered<'a>],
    source_bound: &'s [RecipeMark],
}

/// What `layer` draws on the GPU: its decoded picture and placement, or
/// its CPU picture when the GPU path does not cover it.
fn drawn_layers(layer: &Ordered<'_>, time: Micros) -> Vec<GpuLayer> {
    let gpu = match &layer.paint {
        Paint::Video(placed) => placed.gpu(time),
        Paint::Solid(solid) => match solid.one_pixel(time) {
            Sample::Ready(Picture::Cpu(pixel)) => Some(vec![GpuLayer::fill(pixel)]),
            Sample::Ready(Picture::Platform(_)) | Sample::Miss => Some(Vec::new()),
        },
        Paint::Nest(nested) => nested.gpu(),
        Paint::Text(text) => text.gpu(),
        Paint::Lottie(lottie) => lottie.gpu(),
        Paint::Model(model) => Some(model.gpu()),
        Paint::Mixed(mixed) => match &mixed.sides {
            Sides::Gpu { outgoing, incoming } => Some(vec![GpuLayer::transition(
                mixed.moment.kind,
                mixed.moment.t(),
                outgoing.clone(),
                incoming.clone(),
            )]),
            Sides::Cpu { .. } => None,
        },
    };
    match gpu {
        Some(gpu) => gpu,
        None => match layer.source().sample(time) {
            Sample::Ready(Picture::Cpu(picture)) => vec![GpuLayer::canvas(picture)],
            Sample::Ready(Picture::Platform(_)) | Sample::Miss => Vec::new(),
        },
    }
}

/// A track matte's source as it is drawn, before it would land: its
/// picture, its colour work, masks, selection and package, the effects
/// bound to it (none reading a subject), its move blur and its defocus. Not its blend
/// mode, and not its own matte, so mattes never chain.
fn matte_source_layers(
    draft: &Draft,
    store: &dyn PackageStore,
    time: Micros,
    extent: Extent,
    layer: &Ordered<'_>,
    bound: &[RecipeMark],
    defocus: Option<crate::media::Defocus>,
) -> Vec<GpuLayer> {
    let mut drawn = drawn_layers(layer, time);
    if drawn.is_empty() {
        return drawn;
    }
    // Noise is laid over the clip's own box, as when it is drawn.
    let clip_box = crate::effect::drawn_box(&drawn, extent.width, extent.height);
    let (track, place) = (layer.key.1, layer.key.2);
    let edge = layer.edge(draft, time, extent);
    drawn.extend(clip_passes(
        draft,
        time,
        extent,
        track,
        place,
        layer.done(),
        edge,
    ));
    if let Some(pass) =
        clip_package(draft, store, time, track, place).filter(|pass| pass.blend.is_none())
    {
        drawn.push(GpuLayer::package(pass, extent.width, extent.height));
    }
    let mut stack: Vec<cutlass_effects::StackedEffect> = Vec::new();
    for mark in bound
        .iter()
        .filter(|mark| mark.bound == Some((track, place)))
    {
        let steps = crate::effect::over_box(&mark.steps, clip_box, extent.width, extent.height);
        if mark.mask.is_none() {
            stack.push(cutlass_effects::StackedEffect {
                steps,
                leaves: mark.leaves,
                reads_left: mark.reads_left.clone(),
            });
            continue;
        }
        if !stack.is_empty() {
            drawn.push(GpuLayer::effect(
                cutlass_effects::join_effects(std::mem::take(&mut stack)),
                None,
                extent.width,
                extent.height,
            ));
        }
        drawn.push(GpuLayer::effect(
            steps,
            mark.mask.clone(),
            extent.width,
            extent.height,
        ));
    }
    if !stack.is_empty() {
        drawn.push(GpuLayer::effect(
            cutlass_effects::join_effects(stack),
            None,
            extent.width,
            extent.height,
        ));
    }
    let segment = segment_at(draft, track, place);
    let smear = segment.and_then(|segment| {
        crate::media::move_blur_field(draft, segment, time, (extent.width, extent.height))
    });
    if let Some(smear) = smear {
        drawn.push(GpuLayer::cut(
            crate::GpuSource::MoveBlur(Box::new(smear)),
            extent.width,
            extent.height,
        ));
    }
    let soft = defocus
        .zip(segment)
        .and_then(|(defocus, segment)| defocus.field(draft, segment, time, layer.depth_row()));
    if let Some(soft) = soft {
        drawn.push(GpuLayer::cut(
            crate::GpuSource::Defocus(soft),
            extent.width,
            extent.height,
        ));
    }
    drawn
}

fn segment_at(draft: &Draft, track: usize, place: usize) -> Option<&cutlass_model::Segment> {
    draft.tracks.get(track)?.segments.get(place)
}

/// A body effect on a lane of its own with `below`, the subjects of the
/// clips drawn under it, as what it reads; with none, a plain effect whose
/// blocks leave the picture as it is. Any other layer as it is.
fn with_subjects(layer: GpuLayer, below: &[GpuLayer]) -> GpuLayer {
    let GpuLayer {
        source:
            crate::gpu::GpuSource::BodyEffect {
                steps,
                subject,
                mask,
            },
        placement,
        backdrop,
    } = layer
    else {
        return layer;
    };
    if below.is_empty() {
        return GpuLayer::effect(steps, mask, subject.width, subject.height);
    }
    GpuLayer {
        source: crate::gpu::GpuSource::BodyEffect {
            steps,
            subject: Box::new(FrameLayers {
                layers: below.to_vec(),
                ..*subject
            }),
            mask,
        },
        placement,
        backdrop,
    }
}

pub(crate) fn compose<D: Device>(
    snapshot: &Snapshot<'_>,
    time: Micros,
    device: &mut D,
    media: &ReaderFactory,
    clips: &mut OpenClips,
    revision: u64,
    ancestors: &[cutlass_model::DraftId],
) -> Result<Frame, EvalError<D::Error>> {
    with_layers(
        snapshot,
        time,
        device,
        media,
        clips,
        revision,
        ancestors,
        false,
        |draft, device, extent, layers, sources| {
            let stack = stack_of(draft, time, extent, layers);
            let sources = stack_of(draft, time, extent, sources);
            present(
                draft,
                snapshot.packages(),
                time,
                device,
                extent,
                &stack,
                &sources,
            )
        },
    )
}

/// Build every layer at `time` in order, then hand them to `finish`.
#[allow(clippy::too_many_arguments)]
fn with_layers<D: Device, T>(
    snapshot: &Snapshot<'_>,
    time: Micros,
    device: &mut D,
    media: &ReaderFactory,
    clips: &mut OpenClips,
    revision: u64,
    ancestors: &[cutlass_model::DraftId],
    gpu: bool,
    finish: impl FnOnce(
        &Draft,
        &mut D,
        Extent,
        &[Ordered<'_>],
        &[Ordered<'_>],
    ) -> Result<T, EvalError<D::Error>>,
) -> Result<T, EvalError<D::Error>> {
    let draft = snapshot.draft();
    let extent = canvas_extent(draft).ok_or(EvalError::Canvas)?;
    clips.prepare(draft, revision);
    if ancestors.is_empty() {
        clips.start_frame();
    }
    clips.next_frame();
    if !gpu && let Some(clip) = crate::model3d::undrawable(draft, time) {
        return Err(EvalError::Model(clip));
    }
    let mut pass = NestPass {
        media,
        width: extent.width,
        height: extent.height,
        time,
        fonts: snapshot.fonts(),
        packages: snapshot.packages(),
        device,
        clips,
        revision,
        ancestors,
        gpu,
    };
    let nests = nest_layers(draft, &mut pass)?;
    let unplaced: Vec<(usize, usize)> = nests
        .iter()
        .filter(|nest| gpu && nest.placed.gpu().is_none())
        .map(|nest| (nest.track_index, nest.segment_index))
        .collect();
    let prepared =
        crate::transition::prepare(draft, snapshot.packages(), pass.time, &unplaced, &mut pass)?;
    // Masks and cut-outs are measured over what shows of a clip, which for
    // a reframed one is its window now.
    let partners: Vec<_> = prepared.cuts().iter().map(|cut| cut.partner()).collect();
    let windows = crate::reframe::windows_at(
        pass.clips,
        draft,
        pass.time,
        &partners,
        (extent.width, extent.height),
    );
    let mut cut = std::mem::take(pass.clips.cut());
    let mut lotties = lottie_layers(draft, extent.width, extent.height, pass.time, pass.clips);
    // Shapes are vector scenes too, drawn and placed the same way.
    lotties.extend(shape_layers(
        draft,
        extent.width,
        extent.height,
        pass.time,
        pass.clips.shapes(),
    ));
    let mut texts = text_layers(
        draft,
        pass.fonts,
        extent.width,
        extent.height,
        pass.time,
        pass.clips.texts(draft, pass.time),
    );
    // Colour clips in 3D are cards, placed as titles are.
    texts.extend(crate::sources::solid_cards(
        draft,
        extent.width,
        extent.height,
        pass.time,
    ));
    let models = if gpu {
        crate::model3d::model_layers(draft, (extent.width, extent.height), time, pass.clips)
    } else {
        Vec::new()
    };
    let partners: Vec<(usize, usize)> = prepared
        .cuts()
        .iter()
        .map(|cut| {
            let (track, segment, _) = cut.partner();
            (track, segment)
        })
        .collect();
    let mut layers = ordered(
        solid_layers(draft, extent.width, extent.height, pass.time, &partners),
        texts,
        video_layers(
            draft,
            pass.media,
            extent.width,
            extent.height,
            pass.time,
            pass.clips,
        ),
        nests,
    );
    // Lottie stickers and shapes join in their place among the other clips.
    add_lotties(&mut layers, lotties);
    add_models(&mut layers, models);
    // From here on the draft is read for what each clip's own work is
    // measured over.
    let draft = cut.of(draft, revision, windows);
    apply_transitions(
        draft,
        snapshot.packages(),
        &mut layers,
        &prepared,
        extent,
        pass.time,
        gpu,
    );
    // A clip some clip names as its track matte is drawn only as that
    // matte, never on its own.
    let consumed = cutlass_model::matte_sources(draft);
    let (layers, sources): (Vec<Ordered<'_>>, Vec<Ordered<'_>>) = if consumed.is_empty() {
        (layers, Vec::new())
    } else {
        layers.into_iter().partition(|layer| {
            segment_at(draft, layer.key.1, layer.key.2)
                .is_none_or(|segment| !consumed.contains(&segment.id))
        })
    };
    let finished = finish(draft, pass.device, extent, &layers, &sources);
    drop((layers, sources));
    *pass.clips.cut() = cut;
    finished
}

fn stack_of<'a>(
    draft: &Draft,
    time: Micros,
    extent: Extent,
    layers: &'a [Ordered<'a>],
) -> Vec<StackLayer<'a>> {
    layers
        .iter()
        .map(|layer| {
            StackLayer::new(layer.key.0, layer.key.1, layer.key.2, layer.source())
                .with_depth(layer.depth_row())
                .done(layer.done())
                .with_edge(layer.edge(draft, time, extent))
        })
        .collect()
}

enum Paint<'a> {
    Solid(SolidColor),
    Text(crate::text::PlacedText),
    Video(Box<Placed<'a>>),
    Lottie(PlacedLottie),
    Nest(NestedPicture),
    Model(PlacedModel),
    Mixed(Mixed),
}

/// A clip in a transition: both sides and the moment, mixed on the GPU when
/// the frame is drawn there and on the CPU when it is composed.
struct Mixed {
    /// The covering clip's [`Ordered::depth_row`], where only its paint knew.
    depth: Option<[f64; 3]>,
    moment: crate::transition::Moment,
    /// What each side had of its clip's own work before the mix.
    done: Done,
    sides: Sides,
}

enum Sides {
    Cpu {
        outgoing: CpuBytes,
        incoming: CpuBytes,
    },
    Gpu {
        outgoing: FrameLayers,
        incoming: FrameLayers,
    },
}

impl PictureSource for Mixed {
    fn sample(&self, _time: Micros) -> Sample {
        let Sides::Cpu { outgoing, incoming } = &self.sides else {
            return Sample::Miss;
        };
        let (width, height) = (outgoing.width(), outgoing.height());
        match self
            .moment
            .mix(outgoing.rgba(), incoming.rgba(), width, height)
        {
            Some(mixed) => Sample::Ready(Picture::Cpu(mixed)),
            None => Sample::Miss,
        }
    }
}

struct Ordered<'a> {
    key: (i32, usize, usize),
    paint: Paint<'a>,
}

impl Ordered<'_> {
    /// What the picture already has of the clip's own work.
    fn done(&self) -> Done {
        match &self.paint {
            Paint::Mixed(mixed) => mixed.done,
            _ => Done::Nothing,
        }
    }

    /// The clip's round corners and border at `time`, for a video, photo
    /// or compound that has some and is not in a transition.
    fn edge(&self, draft: &Draft, time: Micros, extent: Extent) -> Option<crate::EdgeField> {
        let segment = segment_at(draft, self.key.1, self.key.2)?;
        let look = crate::edge::look(draft, segment, time)?;
        let card = match &self.paint {
            Paint::Video(video) => video.card()?,
            Paint::Nest(nested) => nested.card()?,
            Paint::Solid(_)
            | Paint::Text(_)
            | Paint::Lottie(_)
            | Paint::Model(_)
            | Paint::Mixed(_) => return None,
        };
        crate::EdgeField::of(look, card, (extent.width, extent.height))
    }

    /// How the clip's depth runs across the canvas as it is drawn; see
    /// [`crate::media::depth_row`].
    fn depth_row(&self) -> Option<[f64; 3]> {
        match &self.paint {
            Paint::Text(text) => text.depth_row(),
            Paint::Video(video) => video.depth_row(),
            Paint::Lottie(lottie) => lottie.depth_row(),
            Paint::Nest(nested) => nested.depth_row(),
            Paint::Model(model) => Some(model.depth_row()),
            Paint::Mixed(mixed) => mixed.depth,
            Paint::Solid(_) => None,
        }
    }

    fn source(&self) -> &dyn PictureSource {
        match &self.paint {
            Paint::Solid(solid) => solid,
            Paint::Text(text) => text,
            Paint::Video(video) => video.as_ref(),
            Paint::Lottie(lottie) => lottie,
            Paint::Nest(nested) => nested,
            Paint::Model(model) => model,
            Paint::Mixed(mixed) => mixed,
        }
    }
}

fn apply_transitions(
    draft: &Draft,
    store: &dyn PackageStore,
    layers: &mut [Ordered<'_>],
    prepared: &crate::transition::Prepared,
    extent: Extent,
    time: Micros,
    gpu: bool,
) {
    for cut in prepared.cuts() {
        let (cover_track, cover_segment) = cut.cover();
        let Some(index) = layers
            .iter()
            .position(|layer| layer.key.1 == cover_track && layer.key.2 == cover_segment)
        else {
            continue;
        };
        let Some(covering) = prepared
            .side(cover_track, cover_segment)
            .cloned()
            .or_else(|| side_of(&layers[index], time, gpu))
        else {
            continue;
        };
        let (partner_track, partner_segment, partner_time) = cut.partner();
        let Some(partner) = partner_side(
            layers,
            prepared,
            partner_track,
            partner_segment,
            partner_time,
            gpu,
        ) else {
            continue;
        };
        let Some(moment) = crate::transition::moment(store, draft, cut) else {
            continue;
        };
        // Each side is cut by its own masks before the mix, each at its
        // own time, so a masked clip keeps its shape through the
        // transition and its mask does not cut the other side. When
        // either has colour work or a cut-out of its own, each has all
        // its own work by then: run over the mix, the covering clip's
        // look would be painted on the other clip until the cut and the
        // other clip's left out. The same with round corners or a border
        // on either, so no colour work or cut-out runs over a border.
        let covering_edge = layers[index].edge(draft, time, extent);
        let partner_edge = prepared.edge(partner_track, partner_segment);
        let done = if covering_edge.is_some()
            || partner_edge.is_some()
            || crate::effect::has_own_look(draft, cover_track, cover_segment, time)
            || crate::effect::has_own_look(draft, partner_track, partner_segment, partner_time)
        {
            Done::All
        } else {
            Done::Masks
        };
        let covering = own_side(
            draft,
            (cover_track, cover_segment),
            covering,
            time,
            extent,
            (done, covering_edge),
        );
        let partner = own_side(
            draft,
            (partner_track, partner_segment),
            partner,
            partner_time,
            extent,
            (done, partner_edge),
        );
        let (outgoing, incoming) = if cut.covers_outgoing() {
            (covering, partner)
        } else {
            (partner, covering)
        };
        let Some(sides) = sides_of(outgoing, incoming, extent) else {
            continue;
        };
        // A 3D model is as far away as its posed middle, which only its
        // paint knows: without it its focus would jump as the mix starts.
        let depth = match &layers[index].paint {
            Paint::Model(model) => Some(model.depth_row()),
            _ => None,
        };
        layers[index].paint = Paint::Mixed(Mixed {
            depth,
            moment,
            done,
            sides,
        });
    }
}

/// What a drawn clip shows at `time`, as one side of a transition: layers
/// for the GPU, or its picture. `None` when it shows nothing.
fn side_of(layer: &Ordered<'_>, time: Micros, gpu: bool) -> Option<Side> {
    if gpu {
        let drawn = drawn_layers(layer, time);
        return (!drawn.is_empty()).then_some(Side::Gpu(drawn));
    }
    cpu_at(layer.source(), time).map(Side::Cpu)
}

/// `side` with the own work at `time` of the clip at `track` and `place`
/// that is to be `done` before the mix: its masks alone, or all of it with
/// its `edge`.
fn own_side(
    draft: &Draft,
    (track, place): (usize, usize),
    side: Side,
    time: Micros,
    extent: Extent,
    (done, edge): (Done, Option<crate::EdgeField>),
) -> Side {
    let Some(clip) = segment_at(draft, track, place) else {
        return side;
    };
    match side {
        Side::Cpu(picture) if done == Done::All => Side::Cpu(crate::effect::own_worked(
            draft,
            clip,
            picture,
            time,
            Done::Nothing,
            edge.as_ref(),
        )),
        Side::Gpu(mut layers) if done == Done::All => {
            layers.extend(clip_passes(
                draft,
                time,
                extent,
                track,
                place,
                Done::Nothing,
                edge,
            ));
            Side::Gpu(layers)
        }
        Side::Cpu(picture) => Side::Cpu(crate::effect::own_masked(draft, clip, picture, time)),
        Side::Gpu(mut layers) => {
            layers.extend(crate::effect::own_mask_pass(draft, clip, time, extent));
            Side::Gpu(layers)
        }
    }
}

/// Both sides over the whole canvas. `None` when a picture is not the
/// canvas's size, which leaves the hard cut.
fn sides_of(outgoing: Side, incoming: Side, extent: Extent) -> Option<Sides> {
    let canvas = |layers| FrameLayers {
        width: extent.width,
        height: extent.height,
        layers,
    };
    match (outgoing, incoming) {
        (Side::Cpu(outgoing), Side::Cpu(incoming)) => [&outgoing, &incoming]
            .iter()
            .all(|side| (side.width(), side.height()) == (extent.width, extent.height))
            .then_some(Sides::Cpu { outgoing, incoming }),
        (Side::Gpu(outgoing), Side::Gpu(incoming)) => Some(Sides::Gpu {
            outgoing: canvas(outgoing),
            incoming: canvas(incoming),
        }),
        _ => None,
    }
}

fn partner_side(
    layers: &[Ordered<'_>],
    prepared: &crate::transition::Prepared,
    track: usize,
    segment: usize,
    time: Micros,
    gpu: bool,
) -> Option<Side> {
    if let Some(side) = prepared.side(track, segment) {
        return Some(side.clone());
    }
    let layer = layers
        .iter()
        .find(|layer| layer.key.1 == track && layer.key.2 == segment)?;
    match &layer.paint {
        Paint::Solid(_) | Paint::Lottie(_) => side_of(layer, time, gpu),
        Paint::Text(_) | Paint::Video(_) | Paint::Nest(_) | Paint::Model(_) | Paint::Mixed(_) => {
            None
        }
    }
}

fn cpu_at(source: &dyn PictureSource, time: Micros) -> Option<CpuBytes> {
    match source.sample(time) {
        Sample::Ready(Picture::Cpu(bytes)) => Some(bytes),
        Sample::Ready(Picture::Platform(_)) | Sample::Miss => None,
    }
}

fn ordered<'a>(
    solids: Vec<SolidLayer>,
    texts: Vec<TextLayer>,
    videos: Vec<crate::media::VideoLayer<'a>>,
    nests: Vec<NestedLayer>,
) -> Vec<Ordered<'a>> {
    let mut layers = Vec::with_capacity(solids.len() + texts.len() + videos.len() + nests.len());
    for solid in solids {
        layers.push(Ordered {
            key: (solid.paint_layer, solid.track_index, solid.segment_index),
            paint: Paint::Solid(solid.solid),
        });
    }
    for text in texts {
        layers.push(Ordered {
            key: (text.paint_layer, text.track_index, text.segment_index),
            paint: Paint::Text(text.placed),
        });
    }
    for video in videos {
        layers.push(Ordered {
            key: (video.paint_layer, video.track_index, video.segment_index),
            paint: Paint::Video(Box::new(video.placed)),
        });
    }
    for nested in nests {
        layers.push(Ordered {
            key: (nested.paint_layer, nested.track_index, nested.segment_index),
            paint: Paint::Nest(nested.placed),
        });
    }
    layers.sort_by_key(|layer| crate::effect::drawn_at(layer.key));
    layers
}

fn add_lotties(layers: &mut Vec<Ordered<'_>>, lotties: Vec<LottieLayer>) {
    if lotties.is_empty() {
        return;
    }
    for lottie in lotties {
        layers.push(Ordered {
            key: (lottie.paint_layer, lottie.track_index, lottie.segment_index),
            paint: Paint::Lottie(lottie.placed),
        });
    }
    layers.sort_by_key(|layer| crate::effect::drawn_at(layer.key));
}

fn add_models(layers: &mut Vec<Ordered<'_>>, models: Vec<crate::model3d::ModelLayer>) {
    if models.is_empty() {
        return;
    }
    for model in models {
        layers.push(Ordered {
            key: (model.paint_layer, model.track_index, model.segment_index),
            paint: Paint::Model(model.placed),
        });
    }
    layers.sort_by_key(|layer| crate::effect::drawn_at(layer.key));
}

/// Keeps `frame` for export. A late arrival is still the picture.
///
/// This calls the engine export clock. Playback's late drop is a different clock.
pub fn wait_export_frame<E>(
    requested: Micros,
    ready_at: Micros,
    frame: Frame,
) -> Result<Frame, EvalError<E>> {
    let clock = cutlass_engine::MediaClock::new(cutlass_engine::ClockKind::Export);
    let extent = frame.extent;
    let rgba = clock
        .export_rgba(requested, ready_at, extent.width, extent.height, frame.rgba)
        .map_err(|_| EvalError::Wait)?;
    Ok(Frame { extent, rgba })
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::path::{Path, PathBuf};

    use cutlass_codec::CodecId;
    use cutlass_container::{Demux, Input, OpenError, Probe, ProbeResult};
    use cutlass_decode::{CodecError, CodecParams, Decoder};
    use cutlass_engine::{DisplayQuarter, ReaderFactory};
    use cutlass_model::{
        Crop, Draft, MaterialCanvas, MaterialColorConfig, MaterialEffect, MaterialVideo, Micros,
        Segment, TimeRange, TrackAttribute,
    };
    use cutlass_picture::CpuBytes;
    use cutlass_png::PngDecoder;
    use cutlass_renderer_software::SoftwareDevice;
    use cutlass_still::{StillDemux, StillProbe, still_limits};

    use super::*;

    fn media() -> ReaderFactory {
        ReaderFactory::new()
    }

    fn draw(draft: &Draft, time: i64, device: &mut SoftwareDevice) -> Vec<u8> {
        let media = media();
        let mut clips = OpenClips::new();
        frame(
            &Snapshot::new(draft),
            Micros(time),
            device,
            &media,
            &mut clips,
            0,
        )
        .unwrap()
        .rgba
    }

    fn color_clip(color: &str, gradient: bool) -> Draft {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        draft.materials.material_colors.push(MaterialColorConfig {
            id: "color".into(),
            is_color_clip: true,
            is_gradient: gradient,
            solid_color: color.to_owned(),
            ..MaterialColorConfig::default()
        });
        draft.tracks[0].segments.push(Segment::new(
            "segment",
            "color",
            TimeRange::new(0, 1_000_000),
        ));
        draft
    }

    fn pixels(draft: &Draft, time: i64) -> Vec<u8> {
        let mut device = SoftwareDevice::new();
        draw(draft, time, &mut device)
    }

    #[test]
    fn a_colour_clip_fades_by_its_opacity_and_its_alpha_keys() {
        let mut draft = color_clip("0xFFC80000", false);
        draft.tracks[0].segments[0].clip.alpha = 0.5;
        assert_eq!(pixels(&draft, 0), [100, 0, 0, 128].repeat(2));
        // Blend off draws it solid.
        draft.tracks[0].segments[0].blend_off = true;
        assert_eq!(pixels(&draft, 0), [200, 0, 0, 255].repeat(2));
        // Keys from clear to solid over a second.
        let mut keyed = color_clip("0xFFC80000", false);
        keyed.tracks[0].segments[0].common_keyframes = vec![cutlass_model::CommonKeyframeGroup {
            property_type: "KFTypeAlpha".to_owned(),
            keyframe_list: [(0, 0.0), (1_000_000, 1.0)]
                .into_iter()
                .map(|(time, value)| cutlass_model::CommonKeyframe {
                    time_offset: Micros(time),
                    values: vec![value],
                    curve_type: "Line".to_owned(),
                    ..cutlass_model::CommonKeyframe::default()
                })
                .collect(),
            ..cutlass_model::CommonKeyframeGroup::default()
        }];
        assert_eq!(pixels(&keyed, 0), vec![0; 8]);
        assert_eq!(pixels(&keyed, 500_000), [100, 0, 0, 128].repeat(2));
        assert_eq!(pixels(&keyed, 999_999), [200, 0, 0, 255].repeat(2));
    }

    #[test]
    fn the_same_snapshot_at_the_same_microsecond_returns_the_same_pixels() {
        let draft = color_clip("0xFF336699", false);
        let before = draft.clone();
        let mut device = SoftwareDevice::new();
        let media = media();
        let mut clips = OpenClips::new();
        let snapshot = Snapshot::new(&draft);
        let first = frame(&snapshot, Micros(10), &mut device, &media, &mut clips, 0).unwrap();
        let second = frame(&snapshot, Micros(10), &mut device, &media, &mut clips, 0).unwrap();
        assert_eq!(first.rgba, second.rgba);
        assert_eq!(first.rgba, [0x33, 0x66, 0x99, 0xFF].repeat(2));
        assert_eq!(draft, before);
    }

    #[test]
    fn a_time_outside_the_span_a_gradient_and_a_hidden_track_draw_nothing() {
        let draft = color_clip("0xFF336699", false);
        let before = draft.clone();
        assert_eq!(pixels(&draft, 1_000_000), vec![0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(pixels(&draft, -1), vec![0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(draft, before);

        let gradient = color_clip("0xFF336699", true);
        let before_gradient = gradient.clone();
        assert_eq!(pixels(&gradient, 10), vec![0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(gradient, before_gradient);

        let mut hidden = color_clip("0xFF336699", false);
        hidden.tracks[0].attribute = TrackAttribute(TrackAttribute::HIDE);
        let before_hidden = hidden.clone();
        assert_eq!(pixels(&hidden, 10), vec![0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(hidden, before_hidden);

        let mut invisible = color_clip("0xFF336699", false);
        invisible.tracks[0].segments[0].visible = false;
        let before_invisible = invisible.clone();
        assert_eq!(pixels(&invisible, 10), vec![0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(invisible, before_invisible);
    }

    #[test]
    fn a_blended_clip_mixes_with_the_canvas_on_both_paths() {
        let mut draft = color_clip("0xFF000000", false);
        draft.canvas_config.background = Some("#808080".to_owned());
        // Black over grey hides it; screened, black leaves the grey.
        assert_eq!(pixels(&draft, 0), [0, 0, 0, 255].repeat(2));
        let segment = cutlass_model::SegmentId::new("segment");
        let mut session = cutlass_session::Session::open(draft);
        session
            .apply(
                0,
                &[cutlass_session::Request::SetBlend {
                    segment_id: segment,
                    material_id: "mix".into(),
                    mode: "blend-screen".to_owned(),
                }],
            )
            .unwrap();
        let draft = session.draft().clone();
        assert_eq!(pixels(&draft, 0), [128, 128, 128, 255].repeat(2));
        let mut device = SoftwareDevice::new();
        let mut clips = OpenClips::new();
        let Ok(frame) = layers_in(
            &Snapshot::new(&draft),
            Micros(0),
            &mut device,
            &media(),
            &mut clips,
            0,
            None,
        ) else {
            panic!("a blend stays on the GPU path");
        };
        assert!(
            frame.layers.iter().any(|layer| matches!(
                layer.source,
                crate::GpuSource::Blend {
                    mode: cutlass_effects::BlendMode::Screen,
                    ..
                }
            )),
            "{frame:?}"
        );
    }

    #[test]
    fn an_adjusted_clip_runs_its_sliders_over_itself_on_the_gpu_path() {
        let draft = color_clip("0xFF404040", false);
        assert_eq!(pixels(&draft, 0), [64, 64, 64, 255].repeat(2));
        let mut session = cutlass_session::Session::open(draft);
        session
            .apply(
                0,
                &[cutlass_session::Request::SetAdjust {
                    segment_id: cutlass_model::SegmentId::new("segment"),
                    material_id: "bright".into(),
                    key: "exposure".to_owned(),
                    value: 0.5,
                }],
            )
            .unwrap();
        let draft = session.draft().clone();
        assert_eq!(pixels(&draft, 0), [128, 128, 128, 255].repeat(2));
        let mut device = SoftwareDevice::new();
        let mut clips = OpenClips::new();
        let Ok(frame) = layers_in(
            &Snapshot::new(&draft),
            Micros(0),
            &mut device,
            &media(),
            &mut clips,
            0,
            None,
        ) else {
            panic!("colour work stays on the GPU path");
        };
        // The clip on a canvas of its own, its sliders over it alone.
        let [layer] = frame.layers.as_slice() else {
            panic!("one layer: {frame:?}");
        };
        let crate::GpuSource::Nested(child) = &layer.source else {
            panic!("a nested clip: {layer:?}");
        };
        let Some(crate::GpuSource::Colour { colour, .. }) =
            child.layers.last().map(|layer| &layer.source)
        else {
            panic!("colour last: {child:?}");
        };
        assert_eq!(colour.adjust.get(cutlass_effects::AdjustKey::Exposure), 0.5);
    }

    /// The softening field the frame's layers carry, wherever it is.
    fn defocus_in(frame: &FrameLayers) -> Option<crate::gpu::DefocusField> {
        frame.layers.iter().find_map(|layer| match &layer.source {
            crate::GpuSource::Defocus(field) => Some(*field),
            crate::GpuSource::Nested(child) | crate::GpuSource::Blend { layers: child, .. } => {
                defocus_in(child)
            }
            _ => None,
        })
    }

    #[test]
    fn a_shape_tipped_about_its_moved_pivot_is_sharp_along_that_pivot() {
        use cutlass_session::Request;
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 320;
        draft.canvas_config.height = 180;
        let mut session = cutlass_session::Session::open(draft);
        let shape = cutlass_model::SegmentId::new("shape");
        session
            .apply(
                0,
                &[
                    Request::AddShape {
                        track_id: "shapes".into(),
                        segment_id: shape.clone(),
                        material_id: "box".into(),
                        start: Micros(0),
                        duration: Micros(1_000_000),
                        kind: cutlass_model::ShapeKind::Rectangle,
                    },
                    Request::AddCamera {
                        track_id: "cameras".into(),
                        segment_id: "camera".into(),
                        material_id: "lens".into(),
                        start: Micros(0),
                        duration: Micros(1_000_000),
                        lens: cutlass_model::CAMERA_LENS_MM,
                        preset: None,
                    },
                    // A picture of its own size, not the canvas's.
                    Request::SetShapeSize {
                        segment_id: shape.clone(),
                        width: 120.0,
                        height: 60.0,
                    },
                    // Its top edge, which stays put as it tips.
                    Request::SetPivot {
                        segment_id: shape.clone(),
                        x: 0.0,
                        y: 1.0,
                    },
                ],
            )
            .unwrap();
        // Where its top edge is drawn, flat.
        let flat = pixels(session.draft(), 0);
        let top = (0..180)
            .find(|y| (0..320).any(|x| flat[(y * 320 + x) * 4 + 3] > 0))
            .expect("the shape is drawn");
        session
            .apply(
                1,
                &[
                    Request::SetCameraFocus {
                        segment_id: "camera".into(),
                        depth: 0.0,
                        blur: 1.0,
                    },
                    Request::SetSpace {
                        segment_id: shape.clone(),
                        on: true,
                        z: 0.0,
                        rotation_x: 60.0,
                        rotation_y: 0.0,
                    },
                ],
            )
            .unwrap();
        let draft = session.draft();
        let field = defocus_in(&gpu_frame(draft)).expect("softened");
        let sharpest = |field: crate::gpu::DefocusField| {
            (0..180)
                .min_by(|a, b| {
                    let at = |y: usize| field.radius(160.0, y as f32 + 0.5);
                    at(*a).total_cmp(&at(*b))
                })
                .unwrap()
        };
        // Sharp along its top edge, the pivot it tipped about at the
        // focus, as the shape's own size puts it: the edge of its picture,
        // which bleeds a pixel or two past the drawn edge.
        let row = sharpest(field);
        assert!(
            (1..=3).contains(&top.saturating_sub(row)),
            "sharp at {row}, top at {top}"
        );
        // Guessed from the canvas's size, the pivot would be elsewhere.
        let (track, index) = (
            draft
                .tracks
                .iter()
                .position(|t| t.segments.iter().any(|s| s.id == shape))
                .unwrap(),
            0,
        );
        let segment = &draft.tracks[track].segments[index];
        let defocus = crate::media::Defocus::at(draft, Micros(0), (320, 180)).unwrap();
        let guessed = defocus.field(draft, segment, Micros(0), None).unwrap();
        assert!(sharpest(guessed).abs_diff(top) > 20, "the guess would miss");
    }

    /// A mask on a clip in 3D: the editor's handles land on the mask's
    /// drawn edges, and a drag keeps the mask under the finger.
    #[test]
    fn a_mask_on_a_clip_in_3d_is_handled_where_it_is_drawn() {
        use cutlass_editor::{ClipFrame, MaskGesture, MaskHandle};
        use cutlass_session::Request;
        let mut draft = color_clip("0xFFFF0000", false);
        (draft.canvas_config.width, draft.canvas_config.height) = (320, 180);
        let clip = cutlass_model::SegmentId::new("segment");
        let mask = cutlass_effects::Mask {
            x: 0.2,
            y: 0.1,
            width: 0.3,
            height: 0.25,
            rotation: 15.0,
            ..cutlass_effects::Mask::new(cutlass_effects::MaskShape::Rectangle)
        };
        let mut session = cutlass_session::Session::open(draft);
        session
            .apply(
                0,
                &[
                    Request::SetMask {
                        art: None,
                        segment_id: clip.clone(),
                        material_id: "mask".into(),
                        mask: Some(mask),
                    },
                    Request::AddCamera {
                        track_id: "cameras".into(),
                        segment_id: "camera".into(),
                        material_id: "lens".into(),
                        start: Micros(0),
                        duration: Micros(1_000_000),
                        lens: cutlass_model::CAMERA_LENS_MM,
                        preset: None,
                    },
                    Request::SetSpace {
                        segment_id: clip.clone(),
                        on: true,
                        z: -0.3,
                        rotation_x: 40.0,
                        rotation_y: -30.0,
                    },
                ],
            )
            .unwrap();
        let draft = session.draft();
        let segment = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id == clip)
            .unwrap();
        let frame = ClipFrame(
            crate::clip_frame(draft, segment, Micros(0), (320, 180)).expect("seen"),
            cutlass_effects::clip_aspect(draft, segment, Micros(0)),
        );
        // Seen in 3D, not flat.
        assert!(frame.0[6] != 0.0 || frame.0[7] != 0.0, "{:?}", frame.0);
        let handles = cutlass_editor::mask_handles(&mask, &frame).expect("handles");
        let drawn = pixels(draft, 0);
        let alpha = |(x, y): (f64, f64)| drawn[((y as usize) * 320 + x as usize) * 4 + 3];
        let middle = handles.middle;
        for corner in handles.corners {
            let toward = |part: f64| {
                (
                    corner.0 + part * (middle.0 - corner.0),
                    corner.1 + part * (middle.1 - corner.1),
                )
            };
            // Just inside each corner the clip shows; just past it, not.
            assert_eq!(alpha(toward(0.15)), 255, "inside {corner:?}");
            assert_eq!(alpha(toward(-0.15)), 0, "outside {corner:?}");
        }
        assert_eq!(
            cutlass_editor::mask_pick(&mask, &frame, middle.0, middle.1, 8.0),
            Some(MaskHandle::Move)
        );
        // Dragged 25 pixels right and 10 down, its middle follows.
        let drag = MaskGesture::begin(
            draft,
            &clip,
            (0, false),
            frame,
            Micros(0),
            MaskHandle::Move,
            middle,
        )
        .expect("a drag");
        let to = (middle.0 + 25.0, middle.1 + 10.0);
        let moved = drag.step(to.0, to.1);
        let now = cutlass_editor::mask_handles(&moved, &frame).unwrap().middle;
        assert!(
            (now.0 - to.0).abs() < 1e-3 && (now.1 - to.1).abs() < 1e-3,
            "{now:?} {to:?}"
        );
    }

    fn gpu_frame(draft: &Draft) -> FrameLayers {
        let mut device = SoftwareDevice::new();
        let mut clips = OpenClips::new();
        let Ok(frame) = layers_in(
            &Snapshot::new(draft),
            Micros(0),
            &mut device,
            &media(),
            &mut clips,
            0,
            None,
        ) else {
            panic!("the frame stays on the GPU path");
        };
        frame
    }

    #[test]
    fn a_clip_mask_and_selection_cut_the_clip_alone_after_its_colour() {
        let mut draft = color_clip("0xFF404040", false);
        let mask = cutlass_effects::Mask::new(cutlass_effects::MaskShape::Circle);
        let selection =
            cutlass_effects::Selection::from_alpha(2, 1, &[0, 255], Micros(0)).expect("selection");
        let mut add = |id: &str, kind: &str, fields| {
            draft
                .materials
                .common_mask
                .push(cutlass_model::RawMaterial {
                    id: id.into(),
                    kind: kind.to_owned(),
                    fields,
                });
            draft.tracks[0].segments[0]
                .extra_material_refs
                .push(id.into());
        };
        add("cut", cutlass_effects::MASK, mask.to_fields());
        add("object", cutlass_effects::SELECTION, selection.to_fields());
        let frame = gpu_frame(&draft);
        let [layer] = frame.layers.as_slice() else {
            panic!("one layer: {frame:?}");
        };
        let crate::GpuSource::Nested(child) = &layer.source else {
            panic!("a nested clip: {layer:?}");
        };
        let kinds: Vec<&str> = child
            .layers
            .iter()
            .map(|layer| match &layer.source {
                crate::GpuSource::Cut(_) => "cut",
                crate::GpuSource::Select(_) => "select",
                _ => "picture",
            })
            .collect();
        assert_eq!(kinds, ["picture", "cut", "select"]);
        let Some(crate::GpuSource::Select(cut)) = child.layers.last().map(|layer| &layer.source)
        else {
            unreachable!();
        };
        assert_eq!(
            (cut.width, cut.height, cut.alpha.as_slice()),
            (2, 1, &[0, 255][..])
        );
    }

    #[test]
    fn an_adjustment_layer_is_a_colour_layer_over_the_clips_before_it() {
        let draft = color_clip("0xFF404040", false);
        let mut session = cutlass_session::Session::open(draft);
        let layer = cutlass_model::SegmentId::new("layer");
        session
            .apply(
                0,
                &[
                    cutlass_session::Request::AddAdjustment {
                        track_id: "look".into(),
                        segment_id: layer.clone(),
                        material_id: "adj".into(),
                        start: Micros(0),
                        duration: Micros(1_000),
                    },
                    cutlass_session::Request::SetAdjust {
                        segment_id: layer,
                        material_id: "bright".into(),
                        key: "exposure".to_owned(),
                        value: 0.5,
                    },
                ],
            )
            .unwrap();
        let frame = gpu_frame(session.draft());
        let [clip, adjust] = frame.layers.as_slice() else {
            panic!("the clip, then the layer: {frame:?}");
        };
        assert!(matches!(clip.source, crate::GpuSource::Rgba(_)), "{clip:?}");
        assert!(
            matches!(adjust.source, crate::GpuSource::Colour { mask: None, .. }),
            "{adjust:?}"
        );
    }

    #[test]
    fn an_adjustment_layer_runs_over_the_picture_below_it() {
        let draft = color_clip("0xFF404040", false);
        let mut session = cutlass_session::Session::open(draft);
        let layer = cutlass_model::SegmentId::new("layer");
        session
            .apply(
                0,
                &[
                    cutlass_session::Request::AddAdjustment {
                        track_id: "look".into(),
                        segment_id: layer.clone(),
                        material_id: "adj".into(),
                        start: Micros(0),
                        duration: Micros(1_000),
                    },
                    cutlass_session::Request::SetAdjust {
                        segment_id: layer,
                        material_id: "bright".into(),
                        key: "exposure".to_owned(),
                        value: 0.5,
                    },
                ],
            )
            .unwrap();
        let mut draft = session.draft().clone();
        assert_eq!(pixels(&draft, 0), [128, 128, 128, 255].repeat(2));
        let row = draft
            .tracks
            .iter_mut()
            .find(|track| track.id.as_str() == "look")
            .unwrap();
        row.segments[0].visible = false;
        assert_eq!(pixels(&draft, 0), [64, 64, 64, 255].repeat(2));
    }

    #[test]
    fn a_colour_mask_limits_a_clip_and_an_adjustment_layer_to_its_shape() {
        // Turned a quarter, a linear mask keeps the right half.
        let right = cutlass_effects::Mask {
            rotation: 90.0,
            ..cutlass_effects::Mask::new(cutlass_effects::MaskShape::Linear)
        };
        let draft = color_clip("0xFF404040", false);
        let mut session = cutlass_session::Session::open(draft);
        let clip = cutlass_model::SegmentId::new("segment");
        session
            .apply(
                0,
                &[
                    cutlass_session::Request::SetAdjust {
                        segment_id: clip.clone(),
                        material_id: "bright".into(),
                        key: "exposure".to_owned(),
                        value: 0.5,
                    },
                    cutlass_session::Request::SetColorMask {
                        segment_id: clip.clone(),
                        material_id: "where".into(),
                        mask: Some(right),
                    },
                ],
            )
            .unwrap();
        assert_eq!(
            pixels(session.draft(), 0),
            [[64, 64, 64, 255], [128, 128, 128, 255]].concat()
        );
        let layer = cutlass_model::SegmentId::new("layer");
        session
            .apply(
                1,
                &[
                    cutlass_session::Request::SetAdjust {
                        segment_id: clip,
                        material_id: "off".into(),
                        key: "exposure".to_owned(),
                        value: 0.0,
                    },
                    cutlass_session::Request::AddAdjustment {
                        track_id: "look".into(),
                        segment_id: layer.clone(),
                        material_id: "adj".into(),
                        start: Micros(0),
                        duration: Micros(1_000),
                    },
                    cutlass_session::Request::SetAdjust {
                        segment_id: layer.clone(),
                        material_id: "bright2".into(),
                        key: "exposure".to_owned(),
                        value: 0.5,
                    },
                    cutlass_session::Request::SetColorMask {
                        segment_id: layer,
                        material_id: "where2".into(),
                        mask: Some(cutlass_effects::Mask {
                            invert: true,
                            ..right
                        }),
                    },
                ],
            )
            .unwrap();
        assert_eq!(
            pixels(session.draft(), 0),
            [[128, 128, 128, 255], [64, 64, 64, 255]].concat()
        );
    }

    #[test]
    fn a_bundled_filter_runs_its_look_at_its_strength() {
        let draft = color_clip("0xFF404040", false);
        let mut session = cutlass_session::Session::open(draft);
        let clip = cutlass_model::SegmentId::new("bright");
        session
            .apply(
                0,
                &[cutlass_session::Request::AddFilter {
                    track_id: "looks".into(),
                    segment_id: clip.clone(),
                    material_id: "f".into(),
                    start: Micros(0),
                    duration: Micros(1_000),
                    filter_id: "look/bright".to_owned(),
                }],
            )
            .unwrap();
        let full = pixels(session.draft(), 0);
        assert!(full[0] > 64, "{full:?}");
        session
            .apply(
                1,
                &[cutlass_session::Request::SetEffectStrength {
                    segment_id: clip,
                    material_id: "f2".into(),
                    value: 0.0,
                }],
            )
            .unwrap();
        assert_eq!(pixels(session.draft(), 0), [64, 64, 64, 255].repeat(2));
    }

    #[test]
    fn a_graded_clip_runs_its_curve() {
        let draft = color_clip("0xFF404040", false);
        let mut session = cutlass_session::Session::open(draft);
        session
            .apply(
                0,
                &[cutlass_session::Request::SetCurve {
                    segment_id: cutlass_model::SegmentId::new("segment"),
                    material_id: "curve".into(),
                    channel: "rgb".to_owned(),
                    points: vec![[0.0, 1.0], [1.0, 0.0]],
                }],
            )
            .unwrap();
        assert_eq!(pixels(session.draft(), 0), [191, 191, 191, 255].repeat(2));
    }

    #[test]
    fn a_clip_lut_maps_its_colours_at_its_strength() {
        let draft = color_clip("0xFFFF0000", false);
        let mut session = cutlass_session::Session::open(draft);
        let swap = "LUT_3D_SIZE 2\n0 0 0\n0 1 0\n1 0 0\n1 1 0\n0 0 1\n0 1 1\n1 0 1\n1 1 1\n";
        session
            .apply(
                0,
                &[cutlass_session::Request::SetLut {
                    segment_id: cutlass_model::SegmentId::new("segment"),
                    material_id: "lut".into(),
                    name: "Swap".to_owned(),
                    cube: Some(swap.to_owned()),
                    strength: 1.0,
                }],
            )
            .unwrap();
        assert_eq!(pixels(session.draft(), 0), [0, 255, 0, 255].repeat(2));
    }

    #[test]
    fn a_keyed_clip_shows_what_is_below_its_key_colour() {
        let mut draft = color_clip("0xFF00FF00", false);
        draft.canvas_config.background = Some("#808080".to_owned());
        let mut session = cutlass_session::Session::open(draft);
        session
            .apply(
                0,
                &[cutlass_session::Request::SetChroma {
                    segment_id: cutlass_model::SegmentId::new("segment"),
                    material_id: "key".into(),
                    color: "#00ff00".to_owned(),
                    strength: 0.4,
                    shadow: 0.0,
                    feather: 0.0,
                    clean_up: 0.0,
                }],
            )
            .unwrap();
        assert_eq!(pixels(session.draft(), 0), [128, 128, 128, 255].repeat(2));
    }

    #[test]
    fn a_masked_clip_shows_the_canvas_outside_its_mask_and_the_mask_moves_with_it() {
        let mut draft = color_clip("0xFFFF0000", false);
        draft.canvas_config.width = 8;
        draft.canvas_config.height = 8;
        draft.canvas_config.background = Some("#808080".to_owned());
        let mut session = cutlass_session::Session::open(draft);
        session
            .apply(
                0,
                &[cutlass_session::Request::SetMask {
                    art: None,
                    segment_id: cutlass_model::SegmentId::new("segment"),
                    material_id: "mask".into(),
                    mask: Some(cutlass_effects::Mask::new(
                        cutlass_effects::MaskShape::Circle,
                    )),
                }],
            )
            .unwrap();
        let at = |frame: &[u8], x: usize, y: usize| {
            let index = (y * 8 + x) * 4;
            [
                frame[index],
                frame[index + 1],
                frame[index + 2],
                frame[index + 3],
            ]
        };
        let frame = pixels(session.draft(), 0);
        assert_eq!(at(&frame, 4, 4), [255, 0, 0, 255]);
        assert_eq!(at(&frame, 0, 0), [128, 128, 128, 255]);
        assert_eq!(at(&frame, 7, 3), [128, 128, 128, 255]);
        assert_eq!(at(&frame, 6, 4), [128, 128, 128, 255]);

        // Moved a quarter of the canvas right, the circle goes with it.
        let mut moved = session.draft().clone();
        moved.tracks[0].segments[0].clip.transform.x = 0.5;
        let frame = pixels(&moved, 0);
        assert_eq!(at(&frame, 6, 4), [255, 0, 0, 255]);
        assert_eq!(at(&frame, 3, 4), [128, 128, 128, 255]);
    }

    /// Two colour clips that both fill the canvas: blue on the top row,
    /// red under it, each in 3D with the depth given (half canvas widths)
    /// and across at -0.5 (red) and 0.5 (blue), seen by `camera`.
    fn two_in_space(
        blue: Option<f64>,
        red: Option<f64>,
        camera: Option<cutlass_model::CameraAt>,
    ) -> Draft {
        let mut draft = color_clip("0xFFFF0000", false);
        // Room for the clips in 3D, cards the canvas's size, to overlap
        // across its middle.
        draft.canvas_config.width = 40;
        draft.canvas_config.height = 20;
        draft.materials.material_colors.push(MaterialColorConfig {
            id: "blue".into(),
            is_color_clip: true,
            solid_color: "0xFF0000FF".to_owned(),
            ..MaterialColorConfig::default()
        });
        let mut row = cutlass_model::Track::main("top");
        row.kind = cutlass_model::TrackType::Video;
        row.flag = cutlass_model::TrackFlag::SubVideo;
        row.segments
            .push(Segment::new("blue", "blue", TimeRange::new(0, 1_000_000)));
        draft.tracks.insert(0, row);
        for (track, (z, x)) in [(blue, 0.5), (red, -0.5)].into_iter().enumerate() {
            let clip = &mut draft.tracks[track].segments[0].clip;
            clip.transform.x = x;
            if let Some(z) = z {
                clip.space.on = true;
                clip.space.z = z;
            }
        }
        if let Some(at) = camera {
            let mut cameras = cutlass_model::Track::main("camera");
            cameras.kind = cutlass_model::TrackType::Camera;
            let mut held = Segment::new("cam", "cam", TimeRange::new(0, 1_000_000));
            held.clip.space.on = true;
            held.clip.space.rotation_y = at.pan;
            cameras.segments.push(held);
            draft.tracks.insert(0, cameras);
            draft.materials.cameras.push(cutlass_model::MaterialCamera {
                id: "cam".into(),
                ..cutlass_model::MaterialCamera::default()
            });
        }
        draft
    }

    /// Clips in 3D are drawn back to front whatever their rows say; a
    /// flat clip keeps its row's place over or under them; and a card
    /// behind another's plane stays under it wherever the camera looks.
    #[test]
    fn clips_in_space_are_drawn_farthest_first() {
        // A pixel 0.4 half widths right of the middle, inside both cards
        // in every case here.
        let top = |draft: &Draft| {
            let at = (10 * 40 + 28) * 4;
            pixels(draft, 0)[at..at + 4].to_vec()
        };
        let (blue, red) = (vec![0, 0, 255, 255], vec![255, 0, 0, 255]);
        assert_eq!(top(&two_in_space(None, None, None)), blue, "rows decide");
        assert_eq!(
            top(&two_in_space(Some(-0.2), Some(0.0), None)),
            red,
            "blue is farther"
        );
        assert_eq!(
            top(&two_in_space(Some(0.3), Some(0.0), None)),
            blue,
            "blue is nearer"
        );
        // Flat on the top row, blue covers a nearer red.
        assert_eq!(top(&two_in_space(None, Some(0.5), None)), blue);
        // Looking left, the red clip's middle, on the left, is the farther
        // from the camera; but blue is behind red's plane, so where they
        // overlap red is still in front.
        let left = cutlass_model::CameraAt {
            pan: -15.0,
            ..cutlass_model::CameraAt::DEFAULT
        };
        assert_eq!(top(&two_in_space(Some(-0.2), Some(0.0), Some(left))), red);
    }

    /// Turned away, a card that hides its back lets what is behind it show.
    #[test]
    fn a_card_turned_away_that_hides_its_back_is_not_drawn() {
        let top = |draft: &Draft| {
            let at = (10 * 40 + 28) * 4;
            pixels(draft, 0)[at..at + 4].to_vec()
        };
        let mut draft = two_in_space(Some(0.3), Some(0.0), None);
        let blue = &mut draft.tracks[0].segments[0].clip.space;
        blue.rotation_y = 180.0;
        assert_eq!(top(&draft), vec![0, 0, 255, 255], "its back, blue");
        draft.tracks[0].segments[0].clip.space.hide_back = true;
        assert_eq!(top(&draft), vec![255, 0, 0, 255], "hidden, red shows");
    }

    /// A card turned half round a point behind it is drawn behind what
    /// stands at that point, though it started in front.
    #[test]
    fn a_card_swung_round_behind_is_drawn_behind() {
        let top = |draft: &Draft| {
            let at = (10 * 40 + 28) * 4;
            pixels(draft, 0)[at..at + 4].to_vec()
        };
        let mut draft = two_in_space(Some(0.3), Some(0.0), None);
        assert_eq!(top(&draft), vec![0, 0, 255, 255], "blue in front");
        let blue = &mut draft.tracks[0].segments[0].clip.space;
        blue.pivot_z = -0.6;
        blue.rotation_y = 180.0;
        assert_eq!(top(&draft), vec![255, 0, 0, 255], "swung behind red");
    }

    /// A clip in 3D carries its mask with it: tipped and turned, the circle
    /// is where the clip's own frame puts it, an oval leaning with the
    /// card, and the canvas shows outside it. The clip's frame is the one
    /// its picture is drawn through.
    #[test]
    fn a_mask_on_a_clip_in_space_tilts_with_it() {
        let side = 48_usize;
        let circle = cutlass_effects::Mask::new(cutlass_effects::MaskShape::Circle);
        let mut draft = color_clip("0xFFFF0000", false);
        draft.canvas_config.width = side as i32;
        draft.canvas_config.height = side as i32;
        draft.canvas_config.background = Some("#808080".to_owned());
        let mut session = cutlass_session::Session::open(draft);
        session
            .apply(
                0,
                &[cutlass_session::Request::SetMask {
                    art: None,
                    segment_id: cutlass_model::SegmentId::new("segment"),
                    material_id: "mask".into(),
                    mask: Some(circle),
                }],
            )
            .unwrap();
        let mut draft = session.draft().clone();
        let segment = &mut draft.tracks[0].segments[0];
        segment.clip.scale = cutlass_model::Point::new(0.8, 0.8);
        segment.uniform_scale.value = 0.8;
        segment.clip.space.on = true;
        segment.clip.space.rotation_x = 30.0;
        segment.clip.space.rotation_y = 45.0;
        let segment = draft.tracks[0].segments[0].clone();
        let canvas = (side as u32, side as u32);
        let frame_map =
            crate::media::clip_frame(&draft, &segment, Micros(0), canvas).expect("frame");
        let drawn = pixels(&draft, 0);
        let (mut inside, mut outside) = (0, 0);
        for y in 0..side {
            for x in 0..side {
                let at = (y * side + x) * 4;
                let pixel = &drawn[at..at + 4];
                // The circle's own coverage at this pixel's clip point.
                let cover = frame_map
                    .apply(x as f64 + 0.5, y as f64 + 0.5)
                    .map_or(0.0, |(u, v)| circle.coverage(u as f32, v as f32, 1.0));
                if cover > 0.99 {
                    assert_eq!(pixel, [255, 0, 0, 255], "{x} {y} inside");
                    inside += 1;
                } else if cover < 0.01 {
                    assert_eq!(pixel, [128, 128, 128, 255], "{x} {y} outside");
                    outside += 1;
                }
            }
        }
        assert!(inside > 100 && outside > 500, "{inside} {outside}");
        // Flat, the same circle covers other pixels: the tilt moved it.
        let mut flat = draft.clone();
        flat.tracks[0].segments[0].clip.space.on = false;
        assert_ne!(pixels(&flat, 0), drawn);
        // The public frame is the map the mask is drawn through, divisor
        // and all.
        assert_eq!(
            crate::clip_frame(&draft, &segment, Micros(0), canvas),
            Some(frame_map.0)
        );
        assert!(crate::clip_frame(&flat, &flat.tracks[0].segments[0], Micros(0), canvas).is_some());
        let middle = crate::clip_point(&draft, &segment, Micros(0), canvas, 24.0, 24.0);
        assert_eq!(middle, frame_map.apply(24.0, 24.0));
    }

    #[test]
    fn a_keyed_mask_moves_from_key_to_key() {
        let mut draft = color_clip("0xFFFF0000", false);
        draft.canvas_config.width = 8;
        draft.canvas_config.height = 8;
        draft.canvas_config.background = Some("#808080".to_owned());
        let duration = draft.tracks[0].segments[0].target.duration.0;
        let mut session = cutlass_session::Session::open(draft);
        let x = cutlass_model::MASK_KEYS[0];
        let small = cutlass_effects::Mask {
            width: 0.2,
            height: 0.2,
            ..cutlass_effects::Mask::new(cutlass_effects::MaskShape::Rectangle)
        };
        let key = |offset: i64, value: f64| cutlass_session::Request::KeyValues {
            segment_id: cutlass_model::SegmentId::new("segment"),
            offset: cutlass_model::Micros(offset),
            values: vec![(x.to_owned(), value)],
        };
        session
            .apply(
                0,
                &[
                    cutlass_session::Request::SetMask {
                        art: None,
                        segment_id: cutlass_model::SegmentId::new("segment"),
                        material_id: "mask".into(),
                        mask: Some(small),
                    },
                    key(0, -0.5),
                    key(duration, 0.5),
                ],
            )
            .unwrap();
        let red = |frame: &[u8], x: usize| frame[(4 * 8 + x) * 4] == 255;
        // A small square a quarter of the canvas left at the start, in the
        // middle half way, a quarter right at the end.
        let start = pixels(session.draft(), 0);
        assert!(red(&start, 2) && !red(&start, 4) && !red(&start, 6));
        let middle = pixels(session.draft(), duration / 2);
        assert!(!red(&middle, 2) && red(&middle, 4) && !red(&middle, 6));
        let end = pixels(session.draft(), duration - 1);
        assert!(!red(&end, 2) && !red(&end, 4) && red(&end, 6));
    }

    #[test]
    fn a_clips_masks_join_by_their_modes_and_each_moves_by_its_own_keys() {
        use cutlass_effects::{Mask, MaskMode, MaskShape};

        let mut draft = color_clip("0xFFFF0000", false);
        draft.canvas_config.width = 8;
        draft.canvas_config.height = 8;
        draft.canvas_config.background = Some("#808080".to_owned());
        let duration = draft.tracks[0].segments[0].target.duration.0;
        let mut session = cutlass_session::Session::open(draft);
        let clip = cutlass_model::SegmentId::new("segment");
        // The whole middle row kept, less a square on the right, which a
        // second square then moves away from by its own keys.
        let band = Mask {
            width: 0.9,
            height: 0.2,
            ..Mask::new(MaskShape::Rectangle)
        };
        let hole = Mask {
            x: 0.5,
            width: 0.2,
            height: 0.3,
            mode: MaskMode::Subtract,
            ..Mask::new(MaskShape::Rectangle)
        };
        let x = cutlass_model::mask_key(cutlass_model::MASK_KEYS[0], Some("hole"));
        let key = |offset: i64, value: f64| cutlass_session::Request::KeyValues {
            segment_id: clip.clone(),
            offset: cutlass_model::Micros(offset),
            values: vec![(x.clone(), value)],
        };
        session
            .apply(
                0,
                &[
                    cutlass_session::Request::AddMask {
                        art: None,
                        segment_id: clip.clone(),
                        material_id: "band".into(),
                        mask: band,
                        color: false,
                    },
                    cutlass_session::Request::AddMask {
                        art: None,
                        segment_id: clip.clone(),
                        material_id: "hole".into(),
                        mask: hole,
                        color: false,
                    },
                    key(0, 0.5),
                    key(duration, -0.5),
                ],
            )
            .unwrap();
        let red = |frame: &[u8], x: usize, y: usize| frame[(y * 8 + x) * 4 + 1] == 0;
        let start = pixels(session.draft(), 0);
        assert!(red(&start, 1, 4) && red(&start, 3, 4));
        assert!(!red(&start, 6, 4), "the hole takes the right away");
        assert!(!red(&start, 4, 0), "outside the band");
        let end = pixels(session.draft(), duration - 1);
        assert!(red(&end, 6, 4) && !red(&end, 1, 4), "the hole moved left");

        // Meeting instead of taking away keeps only the overlap.
        let revision = session.revision();
        session
            .apply(
                revision,
                &[cutlass_session::Request::EditMask {
                    art: None,
                    segment_id: clip.clone(),
                    index: 1,
                    material_id: "unused".into(),
                    mask: Mask {
                        mode: MaskMode::Intersect,
                        ..hole
                    },
                    color: false,
                }],
            )
            .unwrap();
        let start = pixels(session.draft(), 0);
        assert!(red(&start, 6, 4) && !red(&start, 1, 4) && !red(&start, 3, 4));
    }

    #[test]
    fn a_selected_clip_keeps_the_object_and_shows_the_canvas_around_it() {
        let mut draft = color_clip("0xFFFF0000", false);
        draft.canvas_config.width = 8;
        draft.canvas_config.height = 8;
        draft.canvas_config.background = Some("#808080".to_owned());
        // The object is the left half of an 8 by 8 frame.
        let alpha: Vec<u8> = (0..64).map(|i| if i % 8 < 4 { 255 } else { 0 }).collect();
        let selection =
            cutlass_effects::Selection::from_alpha(8, 8, &alpha, cutlass_model::Micros(0)).unwrap();
        let mut session = cutlass_session::Session::open(draft);
        session
            .apply(
                0,
                &[cutlass_session::Request::SetSelection {
                    segment_id: cutlass_model::SegmentId::new("segment"),
                    material_id: "selection".into(),
                    selection: Some(selection.clone()),
                }],
            )
            .unwrap();
        let at = |frame: &[u8], x: usize, y: usize| {
            let index = (y * 8 + x) * 4;
            [
                frame[index],
                frame[index + 1],
                frame[index + 2],
                frame[index + 3],
            ]
        };
        let frame = pixels(session.draft(), 0);
        for y in 0..8 {
            assert_eq!(at(&frame, 1, y), [255, 0, 0, 255], "row {y}");
            assert_eq!(at(&frame, 6, y), [128, 128, 128, 255], "row {y}");
        }

        // Inverted, the clip keeps everything but the object.
        let mut session = cutlass_session::Session::open(session.draft().clone());
        session
            .apply(
                0,
                &[cutlass_session::Request::SetSelection {
                    segment_id: cutlass_model::SegmentId::new("segment"),
                    material_id: "inverted".into(),
                    selection: Some(cutlass_effects::Selection {
                        invert: true,
                        ..selection
                    }),
                }],
            )
            .unwrap();
        let frame = pixels(session.draft(), 0);
        assert_eq!(at(&frame, 1, 4), [128, 128, 128, 255]);
        assert_eq!(at(&frame, 6, 4), [255, 0, 0, 255]);

        // Taken off, the whole clip shows again.
        session
            .apply(
                session.revision(),
                &[cutlass_session::Request::SetSelection {
                    segment_id: cutlass_model::SegmentId::new("segment"),
                    material_id: "gone".into(),
                    selection: None,
                }],
            )
            .unwrap();
        let frame = pixels(session.draft(), 0);
        assert_eq!(at(&frame, 6, 4), [255, 0, 0, 255]);
        assert_eq!(at(&frame, 1, 4), [255, 0, 0, 255]);
    }

    #[test]
    fn a_compound_clip_draws_what_its_clips_drew_and_ungroups_to_the_same() {
        let mut draft = color_clip("0xFFFF0000", false);
        draft.materials.material_colors.push(MaterialColorConfig {
            id: "green".into(),
            is_color_clip: true,
            solid_color: "0xFF00FF00".to_owned(),
            ..MaterialColorConfig::default()
        });
        draft.materials.material_colors.push(MaterialColorConfig {
            id: "blue".into(),
            is_color_clip: true,
            solid_color: "0xFF0000FF".to_owned(),
            ..MaterialColorConfig::default()
        });
        draft.tracks[0].segments.push(Segment::new(
            "second",
            "green",
            TimeRange::new(1_000_000, 1_000_000),
        ));
        let mut over = cutlass_model::Track::main("over");
        over.flag = cutlass_model::TrackFlag::default();
        let mut blue = Segment::new("over", "blue", TimeRange::new(500_000, 1_000_000));
        blue.clip.alpha = 0.5;
        blue.render_index = 1;
        over.segments.push(blue);
        draft.tracks.push(over);
        let times = [200_000, 700_000, 1_200_000, 1_700_000];
        let before: Vec<Vec<u8>> = times.iter().map(|time| pixels(&draft, *time)).collect();
        let mut session = cutlass_session::Session::open(draft);
        session
            .apply(
                0,
                &[cutlass_session::Request::CreateCompound {
                    segment_ids: vec!["segment".into(), "second".into(), "over".into()],
                    segment_id: "nest".into(),
                    material_id: "inside".into(),
                }],
            )
            .unwrap();
        assert_eq!(session.draft().tracks[0].segments.len(), 1);
        let nested: Vec<Vec<u8>> = times
            .iter()
            .map(|time| pixels(session.draft(), *time))
            .collect();
        assert_eq!(nested, before);
        session
            .apply(
                1,
                &[cutlass_session::Request::Ungroup {
                    segment_id: "nest".into(),
                }],
            )
            .unwrap();
        let back: Vec<Vec<u8>> = times
            .iter()
            .map(|time| pixels(session.draft(), *time))
            .collect();
        assert_eq!(back, before);
    }

    /// A compound clip keeps its place when its inside is emptied, or cut
    /// to end before the clip's cut starts: it draws nothing there, and
    /// the frame is still made.
    #[test]
    fn a_compound_its_inside_does_not_reach_draws_nothing() {
        let mut draft = color_clip("0xFFFF0000", false);
        draft.tracks[0].segments.push(Segment::new(
            "second",
            "color",
            TimeRange::new(1_000_000, 1_000_000),
        ));
        let mut session = cutlass_session::Session::open(draft);
        session
            .apply(
                0,
                &[
                    cutlass_session::Request::CreateCompound {
                        segment_ids: vec!["segment".into(), "second".into()],
                        segment_id: "nest".into(),
                        material_id: "inside".into(),
                    },
                    cutlass_session::Request::Trim {
                        segment_id: "nest".into(),
                        edge: cutlass_session::TrimEdge::Start,
                        time: Micros(1_500_000),
                    },
                ],
            )
            .unwrap();
        let shown = session.draft().tracks[0].segments[0].target.start.0 + 100_000;
        let mut bare = session.draft().clone();
        bare.tracks[0].segments.clear();
        let nothing = pixels(&bare, shown);
        assert_ne!(pixels(session.draft(), shown), nothing);
        let Some(cutlass_model::MaterialRef::Draft(material)) =
            session.draft().materials.get("inside")
        else {
            panic!("no compound material");
        };
        let mut shorter = material.draft.as_deref().unwrap().clone();
        shorter.tracks[0].segments.truncate(1);
        let mut empty = shorter.clone();
        empty.tracks[0].segments.clear();
        for inside in [shorter, empty] {
            session
                .apply(
                    session.revision(),
                    &[cutlass_session::Request::SetInside {
                        material_id: "inside".into(),
                        inside: Box::new(inside),
                    }],
                )
                .unwrap();
            let nest = &session.draft().tracks[0].segments[0];
            assert_eq!(nest.source_range, Some(TimeRange::new(1_500_000, 500_000)));
            assert_eq!(pixels(session.draft(), shown), nothing);
        }
    }

    #[test]
    fn a_freeze_the_session_takes_always_draws_its_frame() {
        let media = stills();
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../engine/fixtures/pattern.png");
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 8;
        draft.canvas_config.height = 8;
        let mut video = MaterialVideo::new("v");
        video.path = path.display().to_string();
        video.duration = Micros(5_000_000);
        draft.materials.videos.push(video);
        let mut clip = Segment::new("a", "v", TimeRange::new(0, 1_000_000));
        clip.source_range = Some(TimeRange::new(1_000_000, 1_000_000));
        draft.tracks[0].segments.push(clip);
        let half = 16_000;
        for reverse in [false, true] {
            draft.tracks[0].segments[0].reverse = reverse;
            for (timestamp, taken) in [
                (1_000_000 - half, true),
                (1_000_000, true),
                (1_500_000, true),
                (2_000_000, true),
                (2_000_000 + half, true),
                (500_000, false),
                (3_000_000, false),
            ] {
                let mut session = cutlass_session::Session::open(draft.clone());
                let freeze = cutlass_model::FreezeInfo {
                    timestamp: Micros(timestamp),
                    ..cutlass_model::FreezeInfo::default()
                };
                let result = session.apply(
                    0,
                    &[cutlass_session::Request::SetFreeze {
                        segment_id: "a".into(),
                        freeze: Some(freeze),
                    }],
                );
                let mut device = SoftwareDevice::new();
                let mut clips = OpenClips::new();
                let snapshot = Snapshot::new(session.draft());
                let time = Micros(500_000);
                let drawn = frame(&snapshot, time, &mut device, &media, &mut clips, 0)
                    .unwrap()
                    .rgba
                    .iter()
                    .any(|byte| *byte != 0);
                assert_eq!(result.is_ok(), taken, "{timestamp} reverse {reverse}");
                // A refused one leaves the clip playing, so it draws too.
                assert!(drawn, "{timestamp} reverse {reverse}");
            }
        }
    }

    #[test]
    fn the_project_canvas_color_is_under_every_layer() {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        draft.canvas_config.background = Some("#336699".to_owned());
        let before = draft.clone();
        assert_eq!(pixels(&draft, 0), [0x33, 0x66, 0x99, 0xFF].repeat(2));
        assert_eq!(pixels(&draft, -1), [0x33, 0x66, 0x99, 0xFF].repeat(2));
        assert_eq!(draft, before);

        draft.materials.effects.push(MaterialEffect {
            id: "fx".into(),
            effect_id: "missing".to_owned(),
            ..MaterialEffect::default()
        });
        let mut effect = Segment::new("fx", "fx", TimeRange::new(0, 1_000));
        effect.render_index = 11_000;
        draft.tracks[0].segments.push(effect);
        assert_eq!(pixels(&draft, 0), [0x33, 0x66, 0x99, 0xFF].repeat(2));

        let mut packed = draft.clone();
        packed.canvas_config.background = Some("0xFF336699".to_owned());
        assert_eq!(pixels(&packed, 0), [0x33, 0x66, 0x99, 0xFF].repeat(2));

        let mut unread = draft.clone();
        unread.canvas_config.background = Some("white".to_owned());
        assert_eq!(pixels(&unread, 0), vec![0, 0, 0, 0, 0, 0, 0, 0]);

        let mut blended = color_clip("0x80640000", false);
        blended.canvas_config.background = Some("#0000C8".to_owned());
        assert_eq!(pixels(&blended, 0), [100, 0, 99, 255].repeat(2));
        assert_eq!(pixels(&blended, 1_000_000), [0, 0, 200, 255].repeat(2));
    }

    #[test]
    fn an_empty_draft_and_a_bad_color_leave_a_clear_frame() {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 1;
        draft.canvas_config.height = 1;
        let before = draft.clone();
        assert_eq!(pixels(&draft, 0), vec![0, 0, 0, 0]);
        assert_eq!(draft, before);

        let named = color_clip("white", false);
        let before_named = named.clone();
        assert_eq!(pixels(&named, 10), vec![0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(named, before_named);

        let mut not_a_clip = color_clip("0xFF336699", false);
        not_a_clip.materials.material_colors[0].is_color_clip = false;
        let before_clip = not_a_clip.clone();
        assert_eq!(pixels(&not_a_clip, 10), vec![0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(not_a_clip, before_clip);
    }

    #[test]
    fn with_free_layer_a_higher_render_index_is_drawn_on_top() {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 1;
        draft.canvas_config.height = 1;
        draft.materials.material_colors.push(MaterialColorConfig {
            id: "blue".into(),
            is_color_clip: true,
            solid_color: "0xFF0000FF".to_owned(),
            ..MaterialColorConfig::default()
        });
        draft.materials.material_colors.push(MaterialColorConfig {
            id: "red".into(),
            is_color_clip: true,
            solid_color: "0xFFFF0000".to_owned(),
            ..MaterialColorConfig::default()
        });
        let mut under = Segment::new("under", "blue", TimeRange::new(0, 1_000));
        under.render_index = 1;
        let mut over = Segment::new("over", "red", TimeRange::new(0, 1_000));
        over.render_index = 2;
        draft.tracks[0].segments.push(over);
        draft.tracks[0].segments.push(under);
        // Off, the row's own order decides: the later clip is on top.
        assert_eq!(pixels(&draft, 0), vec![0, 0, 255, 255]);
        draft.config.free_layer = true;
        let before = draft.clone();
        assert_eq!(pixels(&draft, 0), vec![255, 0, 0, 255]);
        assert_eq!(draft, before);
    }

    /// One pixel: a blue clip on main and a red clip on `over`, a row put
    /// at `over_at` in the track list, both on layer `render_index`.
    fn main_and_overlay(over_at: usize, render_index: i32) -> Draft {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 1;
        draft.canvas_config.height = 1;
        for (id, packed) in [("blue", "0xFF0000FF"), ("red", "0xFFFF0000")] {
            draft.materials.material_colors.push(MaterialColorConfig {
                id: id.into(),
                is_color_clip: true,
                solid_color: packed.to_owned(),
                ..MaterialColorConfig::default()
            });
        }
        let mut main = Segment::new("main", "blue", TimeRange::new(0, 1_000));
        main.render_index = render_index;
        draft.tracks[0].segments.push(main);
        let mut row = cutlass_model::Track::main("over");
        row.flag = cutlass_model::TrackFlag::SubVideo;
        let mut over = Segment::new("over", "red", TimeRange::new(0, 1_000));
        over.render_index = render_index;
        row.segments.push(over);
        draft.tracks.insert(over_at, row);
        draft
    }

    #[test]
    fn the_upper_row_is_drawn_over_the_row_below() {
        const RED: [u8; 4] = [255, 0, 0, 255];
        const BLUE: [u8; 4] = [0, 0, 255, 255];
        // The overlay row above main, as the timeline and an insert put it.
        assert_eq!(pixels(&main_and_overlay(0, 0), 0), RED);
        assert_eq!(pixels(&main_and_overlay(0, 14_000), 0), RED);
        // The same row moved under main is covered by it.
        assert_eq!(pixels(&main_and_overlay(1, 0), 0), BLUE);
        // A higher layer wins whatever its row only with Free layer on.
        let mut draft = main_and_overlay(1, 0);
        draft.tracks[1].segments[0].render_index = 1;
        assert_eq!(pixels(&draft, 0), BLUE);
        draft.config.free_layer = true;
        assert_eq!(pixels(&draft, 0), RED);
    }

    #[test]
    fn a_movie_the_factory_cannot_open_leaves_the_solid() {
        let mut draft = color_clip("0xFF336699", false);
        let mut video = MaterialVideo::new("movie");
        video.path = "/no/such/movie.mp4".to_owned();
        draft.materials.videos.push(video);
        let mut segment = Segment::new("movie", "movie", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        segment.render_index = 5;
        draft.tracks[0].segments.push(segment);
        let before = draft.clone();
        assert_eq!(
            pixels(&draft, 0),
            vec![0x33, 0x66, 0x99, 0xFF, 0x33, 0x66, 0x99, 0xFF]
        );
        assert_eq!(draft, before);
    }

    #[test]
    fn a_negative_canvas_is_refused_and_the_draft_stays() {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = -1;
        let before = draft.clone();
        let mut device = SoftwareDevice::new();
        let media = media();
        let mut clips = OpenClips::new();
        let error = frame(
            &Snapshot::new(&draft),
            Micros(0),
            &mut device,
            &media,
            &mut clips,
            0,
        )
        .unwrap_err();
        assert_eq!(error, EvalError::Canvas);
        assert_eq!(draft, before);
    }

    #[test]
    fn export_keeps_a_frame_that_arrives_after_its_request() {
        use cutlass_compositor::Extent;

        let frame = Frame {
            extent: Extent {
                width: 1,
                height: 1,
            },
            rgba: vec![4, 5, 6, 7],
        };
        let kept = wait_export_frame::<()>(Micros(10), Micros(80), frame).expect("wait");
        assert_eq!(kept.rgba, vec![4, 5, 6, 7]);
        assert_eq!(kept.extent.width, 1);
    }

    fn probe_still(header: &[u8]) -> ProbeResult {
        StillProbe.probe(header)
    }

    fn open_still(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
        let file = File::open(path).map_err(|error| OpenError::Source {
            message: error.to_string(),
        })?;
        let len = file
            .metadata()
            .map_err(|error| OpenError::Source {
                message: error.to_string(),
            })?
            .len();
        Ok(Box::new(StillDemux::open(Input::random(
            file,
            len,
            still_limits(),
        ))?))
    }

    fn open_png(params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
        Ok(Box::new(PngDecoder::open(params)?))
    }

    fn stills() -> ReaderFactory {
        let mut factory = ReaderFactory::new();
        factory.register_container(probe_still, open_still);
        factory.decoders_mut().register(CodecId::Png, open_png);
        factory
    }

    fn left_half() -> Crop {
        Crop {
            upper_left_x: 0.0,
            upper_left_y: 0.0,
            upper_right_x: 0.5,
            upper_right_y: 0.0,
            lower_left_x: 0.0,
            lower_left_y: 1.0,
            lower_right_x: 0.5,
            lower_right_y: 1.0,
        }
    }

    fn still_frame(path: &Path, width: u32, height: u32, crop: Crop, ratio: &str) -> Vec<u8> {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = i32::try_from(width).expect("width");
        draft.canvas_config.height = i32::try_from(height).expect("height");
        let mut video = MaterialVideo::new("still");
        video.path = path.display().to_string();
        video.crop = crop;
        video.crop_ratio = ratio.to_owned();
        draft.materials.videos.push(video);
        let mut segment = Segment::new("still", "still", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(segment);
        let before = draft.clone();
        let mut device = SoftwareDevice::new();
        let media = stills();
        let mut clips = OpenClips::new();
        let rgba = frame(
            &Snapshot::new(&draft),
            Micros(0),
            &mut device,
            &media,
            &mut clips,
            0,
        )
        .expect("frame")
        .rgba;
        assert_eq!(draft, before);
        rgba
    }

    fn columns(rgba: &[u8], width: usize, start: usize, count: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for row in rgba.chunks(width * 4) {
            let from = start * 4;
            let to = (start + count) * 4;
            out.extend_from_slice(&row[from..to]);
        }
        out
    }

    fn oriented(path: &Path) -> (u32, u32) {
        let info = stills().probe(path).expect("probe");
        let width = info.width.expect("width");
        let height = info.height.expect("height");
        match info.display {
            DisplayQuarter::Clockwise90 | DisplayQuarter::Clockwise270 => (height, width),
            DisplayQuarter::Zero | DisplayQuarter::Half => (width, height),
        }
    }

    #[test]
    fn a_still_crop_keeps_the_left_half_and_ignores_the_ratio_label() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../engine/fixtures/pattern.png");
        let (width, height) = oriented(&path);
        assert_eq!((width, height), (16, 16));
        let full = still_frame(&path, width, height, Crop::default(), "free");
        let half = width / 2;
        let left = still_frame(&path, half, height, left_half(), "free");
        let labeled = still_frame(&path, half, height, left_half(), "square");
        assert_eq!(left, labeled);
        assert_eq!(left, columns(&full, width as usize, 0, half as usize));
        assert_ne!(
            columns(&full, width as usize, 0, half as usize),
            columns(&full, width as usize, half as usize, half as usize)
        );
    }

    /// The Fade panel's fade on a main still: nothing of it at its start,
    /// half of it midway through the fade in, all of it once the fade is
    /// over, and nothing again at its end.
    #[test]
    fn a_still_with_a_fade_fades_in_and_out() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../engine/fixtures/pattern.png");
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 16;
        draft.canvas_config.height = 16;
        let mut video = MaterialVideo::new("still");
        video.path = path.display().to_string();
        draft.materials.videos.push(video);
        draft
            .materials
            .audio_fades
            .push(cutlass_model::MaterialAudioFade {
                id: "fade".into(),
                fade_type: 2,
                fade_in_duration: Micros(800_000),
                fade_out_duration: Micros(800_000),
                ..cutlass_model::MaterialAudioFade::default()
            });
        let mut segment = Segment::new("still", "still", TimeRange::new(0, 4_000_000));
        segment.source_range = Some(TimeRange::new(0, 4_000_000));
        segment.extra_material_refs.push("fade".into());
        draft.tracks[0].segments.push(segment);
        let media = stills();
        let at = |time: i64| {
            let mut device = SoftwareDevice::new();
            let mut clips = OpenClips::new();
            frame(
                &Snapshot::new(&draft),
                Micros(time),
                &mut device,
                &media,
                &mut clips,
                0,
            )
            .expect("frame")
            .rgba
        };
        let lit = |rgba: &[u8]| rgba.chunks(4).map(|px| u64::from(px[3])).sum::<u64>();
        let full = at(2_000_000);
        assert_eq!(lit(&full), 255 * 256);
        assert_eq!(lit(&at(0)), 0);
        let half = lit(&at(400_000));
        assert!((120 * 256..=136 * 256).contains(&half), "{half}");
        assert_eq!(at(1_000_000), full);
        assert!(lit(&at(3_999_999)) < 256);
    }

    /// set_fit's fill: a picture cropped to the canvas's shape covers the
    /// canvas at scale 1, where the whole picture fitted inside it leaves
    /// bars. A square pattern on a 1:2 canvas keeps its middle columns.
    #[test]
    fn a_crop_to_the_canvas_shape_covers_the_canvas() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../engine/fixtures/pattern.png");
        assert_eq!(oriented(&path), (16, 16));
        let full = still_frame(&path, 16, 16, Crop::default(), "free");
        assert!(full.chunks(4).all(|pixel| pixel[3] == 255));
        let fitted = still_frame(&path, 8, 16, Crop::default(), "free");
        assert!(fitted.chunks(4).any(|pixel| pixel[3] == 0));
        let fill = Crop::window((8.0, 16.0), (16.0, 16.0), (0.5, 0.5)).expect("window");
        let filled = still_frame(&path, 8, 16, fill, "free");
        assert!(filled.chunks(4).all(|pixel| pixel[3] == 255));
        assert_eq!(filled, columns(&full, 16, 4, 8));
    }

    #[test]
    fn a_missing_still_with_a_crop_stays_clear() {
        let path = Path::new("/no/such/still.png");
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 1;
        draft.canvas_config.height = 1;
        let mut video = MaterialVideo::new("still");
        video.path = path.display().to_string();
        video.crop = left_half();
        draft.materials.videos.push(video);
        let mut segment = Segment::new("still", "still", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(segment);
        let before = draft.clone();
        let mut device = SoftwareDevice::new();
        let media = stills();
        let mut clips = OpenClips::new();
        let rgba = frame(
            &Snapshot::new(&draft),
            Micros(0),
            &mut device,
            &media,
            &mut clips,
            0,
        )
        .expect("frame")
        .rgba;
        assert_eq!(rgba, vec![0, 0, 0, 0]);
        assert_eq!(draft, before);
    }

    #[test]
    fn a_segment_canvas_fills_the_letterbox_around_the_still() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../engine/fixtures/pattern.png");
        let picture = still_frame(&path, 16, 16, Crop::default(), "free");
        let covered = crate::canvas::cover(
            &CpuBytes::new(16, 16, picture.clone()).expect("picture"),
            16,
            18,
        )
        .expect("cover");
        let project = framed(&path, Some("#0000FF"), None);
        assert_eq!(row(&project, 16, 0), [0, 0, 255, 255].repeat(16));
        assert_eq!(row(&project, 16, 17), [0, 0, 255, 255].repeat(16));
        assert_eq!(rows(&project, 16, 1, 16), picture);

        let color = framed(
            &path,
            Some("#0000FF"),
            Some(canvas("canvas_color", "#FF0000", 0.0, "")),
        );
        assert_eq!(row(&color, 16, 0), [255, 0, 0, 255].repeat(16));
        assert_eq!(rows(&color, 16, 1, 16), picture);

        let image = framed(
            &path,
            None,
            Some(canvas(
                "canvas_image",
                "#00FF00",
                0.0,
                path.to_str().expect("path"),
            )),
        );
        assert_eq!(row(&image, 16, 0), row(covered.rgba(), 16, 0));
        assert_eq!(rows(&image, 16, 1, 16), picture);

        let missing = framed(
            &path,
            None,
            Some(canvas(
                "canvas_image",
                "#00FF00",
                0.0,
                "/no/such/canvas.png",
            )),
        );
        assert_eq!(row(&missing, 16, 0), [0, 255, 0, 255].repeat(16));

        // A drawn background: one color through a plain gradient fills it.
        let mut drawn = canvas("canvas_pattern", "#00FF00", 0.0, "");
        drawn.pattern = Some(cutlass_model::CanvasPattern {
            colors: vec!["#123456".to_owned()],
            ..cutlass_model::CanvasPattern::default()
        });
        let pattern = framed(&path, None, Some(drawn.clone()));
        assert_eq!(row(&pattern, 16, 0), [0x12, 0x34, 0x56, 255].repeat(16));
        assert_eq!(rows(&pattern, 16, 1, 16), picture);
        // With no recipe stored, its color shows.
        drawn.pattern = None;
        let bare = framed(&path, None, Some(drawn));
        assert_eq!(row(&bare, 16, 0), [0, 255, 0, 255].repeat(16));

        let blur = framed(&path, None, Some(canvas("canvas_blur", "", 0.0, "")));
        assert_eq!(row(&blur, 16, 0), row(covered.rgba(), 16, 0));
        assert_eq!(rows(&blur, 16, 1, 16), picture);

        // A keyed color fills the letterbox as keyed at the frame's time.
        let [r, g, b] = cutlass_model::CANVAS_COLOR_KEYS;
        let keys = [
            (r, 0, 1.0),
            (r, 1_000_000, 0.0),
            (g, 0, 0.0),
            (b, 0, 0.0),
            (b, 1_000_000, 1.0),
        ];
        let red = Some(canvas("canvas_color", "#00FF00", 0.0, ""));
        let start = framed_at(&path, None, red.clone(), &keys, 0);
        assert_eq!(row(&start, 16, 0), [255, 0, 0, 255].repeat(16));
        let middle = framed_at(&path, None, red, &keys, 500_000);
        assert_eq!(row(&middle, 16, 0), [128, 0, 128, 255].repeat(16));
        assert_eq!(rows(&middle, 16, 1, 16), picture);
    }

    /// The bars after `set_letterbox` on a clip whose color keys a drawn
    /// background hid: the color asked for, or the project's when cleared,
    /// not the keys.
    #[test]
    fn a_letterbox_color_set_over_a_drawn_background_draws_without_its_hidden_keys() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../engine/fixtures/pattern.png");
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 16;
        draft.canvas_config.height = 18;
        draft.canvas_config.background = Some("#102030".to_owned());
        let mut video = MaterialVideo::new("still");
        video.path = path.display().to_string();
        draft.materials.videos.push(video);
        let mut segment = Segment::new("still", "still", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(segment);
        let [r, g, b] = cutlass_model::CANVAS_COLOR_KEYS;
        let letterbox = |color: &str| cutlass_session::Request::SetLetterbox {
            segment_id: "still".into(),
            color: color.to_owned(),
            canvas_id: "bars".into(),
        };
        let key = |offset: i64, rgb: [f64; 3]| cutlass_session::Request::KeyValues {
            segment_id: "still".into(),
            offset: Micros(offset),
            values: [r, g, b]
                .iter()
                .map(|&name| name.to_owned())
                .zip(rgb)
                .collect(),
        };
        let drawn = cutlass_session::Request::SetLetterboxPattern {
            segment_id: "still".into(),
            pattern: Some(cutlass_model::CanvasPattern {
                colors: vec!["#123456".to_owned()],
                ..cutlass_model::CanvasPattern::default()
            }),
            canvas_id: "bars".into(),
        };
        let top = |draft: &Draft, time: i64| {
            let mut device = SoftwareDevice::new();
            let media = stills();
            let mut clips = OpenClips::new();
            let rgba = frame(
                &Snapshot::new(draft),
                Micros(time),
                &mut device,
                &media,
                &mut clips,
                0,
            )
            .expect("frame")
            .rgba;
            row(&rgba, 16, 0).to_vec()
        };
        let project = top(&draft, 500_000);
        assert_eq!(project, [0x10, 0x20, 0x30, 255].repeat(16));

        let mut session = cutlass_session::Session::open(draft);
        session
            .apply(
                0,
                &[
                    letterbox("#FF0000"),
                    key(0, [1.0, 0.0, 0.0]),
                    key(1_000_000, [0.0, 0.0, 1.0]),
                ],
            )
            .expect("keyed");
        assert_eq!(top(session.draft(), 500_000), [128, 0, 128, 255].repeat(16));
        session.apply(1, &[drawn]).expect("drawn");
        let hidden = session.draft().clone();
        assert_eq!(top(&hidden, 500_000), [0x12, 0x34, 0x56, 255].repeat(16));

        session.apply(2, &[letterbox("#00FF00")]).expect("color");
        for time in [0, 500_000, 999_000] {
            assert_eq!(top(session.draft(), time), [0, 255, 0, 255].repeat(16));
        }
        session.undo().expect("undo");
        assert_eq!(session.draft(), &hidden);
        session
            .apply(session.revision(), &[letterbox("")])
            .expect("cleared");
        for time in [0, 500_000, 999_000] {
            assert_eq!(top(session.draft(), time), project);
        }
    }

    #[test]
    fn a_compound_over_an_image_canvas_stays_layers_for_the_gpu() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../engine/fixtures/pattern.png");
        let picture = still_frame(&path, 16, 16, Crop::default(), "free");
        let covered =
            crate::canvas::cover(&CpuBytes::new(16, 16, picture).expect("picture"), 16, 18)
                .expect("cover");
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 16;
        draft.canvas_config.height = 18;
        let mut video = MaterialVideo::new("still");
        video.path = path.display().to_string();
        draft.materials.videos.push(video);
        let mut segment = Segment::new("still", "still", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(segment);
        let mut session = cutlass_session::Session::open(draft);
        session
            .apply(
                0,
                &[cutlass_session::Request::CreateCompound {
                    segment_ids: vec!["still".into()],
                    segment_id: "nest".into(),
                    material_id: "inside".into(),
                }],
            )
            .unwrap();
        let mut draft = session.draft().clone();
        let image = canvas("canvas_image", "#00FF00", 0.0, path.to_str().expect("path"));
        let nest = &mut draft.tracks[0].segments[0];
        assert_eq!(nest.id.as_str(), "nest");
        nest.extra_material_refs.push(image.id.clone());
        draft.materials.canvases.push(image);

        let media = stills();
        let mut device = SoftwareDevice::new();
        let mut clips = OpenClips::new();
        let snapshot = Snapshot::new(&draft);
        let layers = layers_in(
            &snapshot,
            Micros(0),
            &mut device,
            &media,
            &mut clips,
            0,
            None,
        )
        .expect("layers");
        let sources: Vec<&crate::gpu::GpuSource> =
            layers.layers.iter().map(|layer| &layer.source).collect();
        // The image under the compound, then the compound's own layers.
        let at = sources
            .iter()
            .position(|source| matches!(source, crate::gpu::GpuSource::Nested(_)))
            .expect("a compound layer");
        assert!(at > 0);
        let crate::gpu::GpuSource::Rgba(under) = sources[at - 1] else {
            panic!("no image under the compound: {sources:?}");
        };
        assert_eq!(under, &covered);
        // The CPU draws the same image in the letterbox.
        let cpu = frame(&snapshot, Micros(0), &mut device, &media, &mut clips, 0)
            .expect("frame")
            .rgba;
        assert_eq!(row(&cpu, 16, 0), row(covered.rgba(), 16, 0));
    }

    /// A template carries its background picture in its own folder and
    /// names it from there, as it names its videos.
    #[test]
    fn a_background_picture_named_from_the_project_folder_is_drawn() {
        let fixture =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../engine/fixtures/pattern.png");
        let picture = still_frame(&fixture, 16, 16, Crop::default(), "free");
        let covered =
            crate::canvas::cover(&CpuBytes::new(16, 16, picture).expect("picture"), 16, 18)
                .expect("cover");
        let root = std::env::temp_dir().join(format!("cutlass-eval-wall-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let project = root.join("project");
        std::fs::create_dir_all(project.join("Resources")).expect("folder");
        std::fs::copy(&fixture, project.join("Resources/wall.png")).expect("copy");
        std::fs::copy(&fixture, root.join("outside.png")).expect("copy");
        let draw = |image: &str, folder: Option<&Path>| {
            let mut draft = Draft::empty("draft");
            draft.canvas_config.width = 16;
            draft.canvas_config.height = 18;
            let mut video = MaterialVideo::new("still");
            video.path = fixture.display().to_string();
            draft.materials.videos.push(video);
            let mut segment = Segment::new("still", "still", TimeRange::new(0, 1_000_000));
            segment.source_range = Some(TimeRange::new(0, 1_000_000));
            let canvas = canvas("canvas_image", "#00FF00", 0.0, image);
            segment.extra_material_refs.push(canvas.id.clone());
            draft.materials.canvases.push(canvas);
            draft.tracks[0].segments.push(segment);
            let mut device = SoftwareDevice::new();
            let mut clips = OpenClips::new();
            frame_in(
                &Snapshot::new(&draft),
                Micros(0),
                &mut device,
                &stills(),
                &mut clips,
                0,
                folder,
            )
            .expect("frame")
            .rgba
        };
        let wall = row(covered.rgba(), 16, 0).to_vec();
        let color = [0, 255, 0, 255].repeat(16);
        let carried = draw("Resources/wall.png", Some(&project));
        assert_eq!(row(&carried, 16, 0), wall, "the carried picture is drawn");
        // An absolute path is opened as it always was.
        let absolute = project.join("Resources/wall.png");
        let elsewhere = draw(absolute.to_str().expect("path"), Some(&project));
        assert_eq!(row(&elsewhere, 16, 0), wall);
        // A name that leaves the folder, or is not in it, draws the color.
        let outside = draw("../outside.png", Some(&project));
        assert_eq!(row(&outside, 16, 0), color, "a path out of the project");
        let gone = draw("Resources/gone.png", Some(&project));
        assert_eq!(row(&gone, 16, 0), color);
        let _ = std::fs::remove_dir_all(&root);
    }

    fn canvas(kind: &str, color: &str, blur: f64, image: &str) -> MaterialCanvas {
        MaterialCanvas {
            id: "canvas".into(),
            kind: kind.to_owned(),
            color: color.to_owned(),
            blur,
            image: image.to_owned(),
            ..MaterialCanvas::default()
        }
    }

    fn framed(path: &Path, background: Option<&str>, canvas: Option<MaterialCanvas>) -> Vec<u8> {
        framed_at(path, background, canvas, &[], 0)
    }

    /// [`framed`] with `keys` (name, offset, value) on the still's clip,
    /// drawn at `time`.
    fn framed_at(
        path: &Path,
        background: Option<&str>,
        canvas: Option<MaterialCanvas>,
        keys: &[(&str, i64, f64)],
        time: i64,
    ) -> Vec<u8> {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 16;
        draft.canvas_config.height = 18;
        draft.canvas_config.background = background.map(str::to_owned);
        let mut video = MaterialVideo::new("still");
        video.path = path.display().to_string();
        draft.materials.videos.push(video);
        let mut segment = Segment::new("still", "still", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        for (name, offset, value) in keys {
            cutlass_model::put_key(&mut segment, name, Micros(*offset), *value);
        }
        if let Some(canvas) = canvas {
            segment.extra_material_refs.push(canvas.id.clone());
            draft.materials.canvases.push(canvas);
        }
        draft.tracks[0].segments.push(segment);
        let before = draft.clone();
        let mut device = SoftwareDevice::new();
        let media = stills();
        let mut clips = OpenClips::new();
        let rgba = frame(
            &Snapshot::new(&draft),
            Micros(time),
            &mut device,
            &media,
            &mut clips,
            0,
        )
        .expect("frame")
        .rgba;
        assert_eq!(draft, before);
        rgba
    }

    fn row(rgba: &[u8], width: usize, y: usize) -> &[u8] {
        let stride = width * 4;
        &rgba[y * stride..(y + 1) * stride]
    }

    fn rows(rgba: &[u8], width: usize, y: usize, count: usize) -> Vec<u8> {
        let stride = width * 4;
        rgba[y * stride..(y + count) * stride].to_vec()
    }

    #[test]
    fn a_local_still_crops_to_its_left_half() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/04-motion-graphics.png");
        if !path.is_file() {
            eprintln!("skipped: ../local-files is missing");
            return;
        }
        let (width, height) = oriented(&path);
        assert_eq!(width % 2, 0);
        let half = width / 2;
        let full = still_frame(&path, width, height, Crop::default(), "free");
        let left = still_frame(&path, half, height, left_half(), "free");
        assert_eq!(left, columns(&full, width as usize, 0, half as usize));
    }
}

#[cfg(test)]
mod recipe_tests {
    use cutlass_effects::bundled_recipe;
    use cutlass_engine::ReaderFactory;
    use cutlass_model::{
        Draft, MaterialColorConfig, MaterialVideoEffect, Micros, Segment, TimeRange, Track,
        TrackAttribute, TrackType,
    };
    use cutlass_renderer_software::SoftwareDevice;

    use super::{Snapshot, layers_in};
    use crate::gpu::{FrameLayers, GpuSource};
    use crate::media::OpenClips;

    fn colour(draft: &mut Draft, id: &str, render_index: i32, track: usize) {
        draft.materials.material_colors.push(MaterialColorConfig {
            id: id.into(),
            is_color_clip: true,
            solid_color: "0xFFFF0000".to_owned(),
            ..MaterialColorConfig::default()
        });
        let mut segment = Segment::new(id, id, TimeRange::new(0, 2_000_000));
        segment.render_index = render_index;
        draft.tracks[track].segments.push(segment);
    }

    /// A red clip with `effect_id` on an effect row from 0.5 s for 1 s.
    fn with_effect(effect_id: &str) -> Draft {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 4;
        draft.canvas_config.height = 2;
        colour(&mut draft, "below", 0, 0);
        draft.materials.video_effects.push(MaterialVideoEffect {
            id: "fx".into(),
            effect_id: effect_id.to_owned(),
            ..MaterialVideoEffect::default()
        });
        let mut row = Track::main("effects");
        row.kind = TrackType::Effect;
        let mut segment = Segment::new("fx", "fx", TimeRange::new(500_000, 1_000_000));
        segment.render_index = TrackType::Effect.render_floor().unwrap_or(0);
        row.segments.push(segment);
        // A new effect row opens at the top, over what is already there.
        draft.tracks.insert(0, row);
        draft
    }

    fn layers(draft: &Draft, time: i64) -> FrameLayers {
        let mut device = SoftwareDevice::new();
        let media = ReaderFactory::new();
        let mut clips = OpenClips::new();
        layers_in(
            &Snapshot::new(draft),
            Micros(time),
            &mut device,
            &media,
            &mut clips,
            0,
            None,
        )
        .expect("layers")
    }

    fn effects(frame: &FrameLayers) -> Vec<usize> {
        frame
            .layers
            .iter()
            .enumerate()
            .filter(|(_, layer)| matches!(layer.source, GpuSource::Effect(..)))
            .map(|(index, _)| index)
            .collect()
    }

    #[test]
    fn a_recipe_effect_is_a_gpu_layer_over_what_is_below_with_its_own_clock() {
        let draft = with_effect("recipe/white-flash");
        let before = draft.clone();
        let frame = layers(&draft, 600_000);
        assert_eq!(effects(&frame), vec![frame.layers.len() - 1]);
        let Some(GpuSource::Effect(steps, _)) = frame.layers.last().map(|layer| &layer.source)
        else {
            panic!("no effect layer");
        };
        let recipe = bundled_recipe("recipe/white-flash").expect("recipe");
        assert_eq!(steps, &recipe.steps_at(Micros(100_000)));
        assert_eq!(draft, before);
    }

    #[test]
    fn an_effect_runs_with_the_controls_stored_on_its_clip() {
        let mut draft = with_effect("recipe/photo-drop");
        let effect = draft
            .materials
            .video_effects
            .last_mut()
            .expect("the effect");
        cutlass_effects::store_control(effect, "speed", 2.0, 1.0);
        let frame = layers(&draft, 600_000);
        let Some(GpuSource::Effect(steps, _)) = frame.layers.last().map(|layer| &layer.source)
        else {
            panic!("no effect layer");
        };
        let recipe = bundled_recipe("recipe/photo-drop").expect("recipe");
        let fast = [("speed".to_owned(), 2.0)].into_iter().collect();
        assert_eq!(steps, &recipe.steps_with(Micros(100_000), &fast));
        assert_eq!(steps, &recipe.steps_at(Micros(200_000)), "twice as far in");
    }

    #[test]
    fn an_effect_with_a_mask_carries_it_placed_on_the_canvas() {
        let mut draft = with_effect("recipe/vignette");
        let frame = layers(&draft, 600_000);
        let Some(GpuSource::Effect(_, mask)) = frame.layers.last().map(|layer| &layer.source)
        else {
            panic!("no effect layer");
        };
        assert_eq!(*mask, None);
        let shape = cutlass_effects::Mask::new(cutlass_effects::MaskShape::Circle);
        draft
            .materials
            .common_mask
            .push(cutlass_model::RawMaterial {
                id: "fx-mask".into(),
                kind: cutlass_effects::COLOR_MASK.to_owned(),
                fields: shape.to_fields(),
            });
        let row = draft.tracks.first_mut().expect("the effect row");
        row.segments[0].extra_material_refs.push("fx-mask".into());
        let frame = layers(&draft, 600_000);
        let Some(GpuSource::Effect(_, Some(mask))) = frame.layers.last().map(|layer| &layer.source)
        else {
            panic!("no masked effect layer");
        };
        assert_eq!(mask.masks, [cutlass_effects::DrawnMask::shape(shape)]);
        // The canvas is 4 by 2; its middle is the shape's middle, and a
        // corner is outside a circle half the canvas across.
        assert!(mask.coverage_at(2.0, 1.0) > 0.99);
        assert!(mask.coverage_at(0.0, 0.0) < 0.01);
    }

    /// A red backdrop under a 100 by 100 square with `frost`, on a 400 by
    /// 200 canvas.
    fn with_frosted_tile(frost: f64) -> Draft {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 400;
        draft.canvas_config.height = 200;
        colour(&mut draft, "below", 0, 0);
        let mut tile = cutlass_model::MaterialShape::preset(
            "tile-shape".into(),
            cutlass_model::ShapeKind::Rectangle,
            100.0,
            100.0,
        );
        tile.frost = frost;
        draft.materials.shapes.push(tile);
        let mut row = Track::main("tiles");
        row.kind = TrackType::Sticker;
        let mut segment = Segment::new("tile", "tile-shape", TimeRange::new(0, 2_000_000));
        segment.render_index = TrackType::Sticker.render_floor().unwrap_or(0);
        row.segments.push(segment);
        draft.tracks.insert(0, row);
        draft
    }

    #[test]
    fn a_frosted_shape_blurs_what_is_under_it_inside_its_own_outline() {
        let plain = layers(&with_frosted_tile(0.0), 600_000);
        assert!(effects(&plain).is_empty());

        let mut draft = with_frosted_tile(1.0);
        let frame = layers(&draft, 600_000);
        // The blur runs over the backdrop, then the tile is drawn on it.
        assert_eq!(frame.layers.len(), plain.layers.len() + 1);
        assert_eq!(effects(&frame), vec![frame.layers.len() - 2]);
        let frost = |frame: &FrameLayers| {
            let at = effects(frame)[0];
            let GpuSource::Effect(steps, Some(mask)) = &frame.layers[at].source else {
                panic!("no masked effect layer");
            };
            (steps.clone(), mask.clone())
        };
        let (steps, mask) = frost(&frame);
        let recipe = crate::effect::frost_recipe().expect("the frost recipe");
        assert_eq!(steps, recipe.steps_at(Micros(0)));
        // The square is 100 across at the canvas's middle.
        assert!(mask.coverage_at(200.0, 100.0) > 0.99);
        assert!(mask.coverage_at(245.0, 145.0) > 0.99);
        assert!(mask.coverage_at(256.0, 100.0) < 0.01);
        assert!(mask.coverage_at(200.0, 44.0) < 0.01);

        // Moved a quarter of the canvas right and faded to half, the frost
        // goes with it and is half as strong.
        let tile = &mut draft.tracks[0].segments[0];
        tile.clip.transform.x = 0.5;
        tile.clip.alpha = 0.5;
        let (steps, mask) = frost(&layers(&draft, 600_000));
        assert!(mask.coverage_at(300.0, 100.0) > 0.99);
        assert!(mask.coverage_at(200.0, 100.0) < 0.01);
        let half = [("blur".to_owned(), 0.5), ("grain".to_owned(), 0.5)]
            .into_iter()
            .collect();
        assert_eq!(steps, recipe.steps_with(Micros(0), &half));

        // Round corners cut the frost's corners too.
        draft.materials.shapes[0].roundness = vec![40.0; 4];
        let (_, mask) = frost(&layers(&draft, 600_000));
        assert!(mask.coverage_at(300.0, 100.0) > 0.99);
        assert!(mask.coverage_at(346.0, 54.0) < 0.01);

        // A hidden tile frosts nothing.
        draft.tracks[0].segments[0].visible = false;
        assert!(effects(&layers(&draft, 600_000)).is_empty());
    }

    #[test]
    fn a_glass_shape_bends_what_is_under_it_frosted_or_clear() {
        let glass_at = |frame: &FrameLayers| {
            frame
                .layers
                .iter()
                .enumerate()
                .filter_map(|(at, layer)| match &layer.source {
                    GpuSource::Glass { steps, glass } => {
                        Some((at, steps.clone(), (**glass).clone()))
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        let plain = layers(&with_frosted_tile(0.0), 600_000);
        let mut draft = with_frosted_tile(0.0);
        draft.materials.shapes[0].glass = Some(cutlass_model::ShapeGlass::default());
        let frame = layers(&draft, 600_000);
        // Clear glass: no frost steps, and the layer sits just under the
        // tile, which is drawn on it.
        assert_eq!(frame.layers.len(), plain.layers.len() + 1);
        let found = glass_at(&frame);
        assert_eq!(found.len(), 1);
        let (at, steps, glass) = &found[0];
        assert_eq!(*at, frame.layers.len() - 2);
        assert!(steps.is_empty());
        assert_eq!(glass.half, [50.0, 50.0]);
        let (edge, bend, shine, split, light) = cutlass_model::SHAPE_GLASS;
        #[allow(clippy::cast_possible_truncation)]
        let expected = [
            edge as f32,
            bend as f32,
            shine as f32,
            split as f32,
            light as f32,
        ];
        assert_eq!(
            [
                glass.edge,
                glass.bend,
                glass.shine,
                glass.split,
                glass.light
            ],
            expected
        );
        // The frame takes the canvas's middle to the box's middle.
        let middle = cutlass_effects::frame_point(glass.frame, 200.0, 100.0).unwrap();
        assert!(middle.0.abs() < 1e-3 && middle.1.abs() < 1e-3, "{middle:?}");
        assert!(
            effects(&frame).is_empty(),
            "the glass is the only layer under the tile"
        );

        // Frosted glass runs the frost's steps, then bends them; faded to
        // half, it bends half as much.
        draft.materials.shapes[0].frost = 1.0;
        draft.tracks[0].segments[0].clip.alpha = 0.5;
        let found = glass_at(&layers(&draft, 600_000));
        let (_, steps, glass) = &found[0];
        let recipe = crate::effect::frost_recipe().expect("the frost recipe");
        let half = [("blur".to_owned(), 0.5), ("grain".to_owned(), 0.5)]
            .into_iter()
            .collect();
        assert_eq!(*steps, recipe.steps_with(Micros(0), &half));
        assert!((glass.bend - bend as f32 * 0.5).abs() < 1e-6);

        // Glass that bends, shines and splits nothing leaves the frost.
        draft.materials.shapes[0].glass = Some(cutlass_model::ShapeGlass {
            bend: 0.0,
            shine: 0.0,
            split: 0.0,
            ..cutlass_model::ShapeGlass::default()
        });
        let frame = layers(&draft, 600_000);
        assert!(glass_at(&frame).is_empty());
        assert_eq!(effects(&frame).len(), 1);

        // A hidden or fully faded tile has no glass.
        draft.materials.shapes[0].frost = 0.0;
        draft.materials.shapes[0].glass = Some(cutlass_model::ShapeGlass::default());
        draft.tracks[0].segments[0].clip.alpha = 0.0;
        assert!(glass_at(&layers(&draft, 600_000)).is_empty());
        draft.tracks[0].segments[0].clip.alpha = 1.0;
        draft.tracks[0].segments[0].visible = false;
        assert!(glass_at(&layers(&draft, 600_000)).is_empty());
    }

    /// A compound clip is drawn as one picture from its own rows, so a
    /// frosted shape inside it blurs what the compound holds: grouped with
    /// its backdrop it frosts as before, and grouped alone it frosts
    /// nothing of the rows outside, which are drawn under the finished
    /// compound.
    #[test]
    fn a_frosted_shape_in_a_compound_frosts_only_what_the_compound_holds() {
        let group = |ids: &[&str]| {
            let mut session = cutlass_session::Session::open(with_frosted_tile(1.0));
            session
                .apply(
                    0,
                    &[cutlass_session::Request::CreateCompound {
                        segment_ids: ids.iter().map(|id| (*id).into()).collect(),
                        segment_id: "nest".into(),
                        material_id: "inside".into(),
                    }],
                )
                .unwrap();
            layers(session.draft(), 600_000)
        };
        let alone = layers(&with_frosted_tile(1.0), 600_000);
        assert_eq!(all_steps(&alone).len(), 1);

        let both = group(&["below", "tile"]);
        assert!(effects(&both).is_empty(), "no frost over the whole frame");
        assert_eq!(all_steps(&both), all_steps(&alone));

        let tile = group(&["tile"]);
        assert!(
            effects(&tile).is_empty(),
            "the backdrop outside is not frosted"
        );
        let inside: Vec<&FrameLayers> = tile
            .layers
            .iter()
            .filter_map(|layer| match &layer.source {
                GpuSource::Nested(child) => Some(child.as_ref()),
                _ => None,
            })
            .collect();
        assert_eq!(inside.len(), 1);
        assert_eq!(all_steps(inside[0]), all_steps(&alone));
        assert_eq!(
            effects(inside[0]),
            vec![0],
            "the frost is first inside, over nothing the compound holds"
        );
    }

    /// The move blur a frame's layers carry, wherever it is.
    fn smear_in(frame: &FrameLayers) -> Option<crate::gpu::MoveBlurField> {
        frame.layers.iter().find_map(|layer| match &layer.source {
            GpuSource::MoveBlur(field) => Some(**field),
            GpuSource::Nested(child) | GpuSource::Blend { layers: child, .. } => smear_in(child),
            _ => None,
        })
    }

    /// Where canvas point `(x, y)` is at the shutter's opening and closing.
    fn ends(field: &crate::gpu::MoveBlurField, x: f32, y: f32) -> ([f32; 2], [f32; 2]) {
        (
            field.point(0, x, y),
            field.point(crate::gpu::MOVE_BLUR_STEPS, x, y),
        )
    }

    #[test]
    fn a_clips_move_blur_smears_it_along_its_travel_and_only_while_it_moves() {
        // The tile crosses 200 of the canvas's 400 pixels in its first
        // second, then stands still; the draft plays 30 frames a second.
        let mut draft = with_frosted_tile(0.0);
        draft.fps = 30.0;
        let tile = &mut draft.tracks[0].segments[0];
        cutlass_model::put_key(tile, "KFTypePositionX", Micros(0), -0.5);
        cutlass_model::put_key(tile, "KFTypePositionX", Micros(1_000_000), 0.5);
        assert!(smear_in(&layers(&draft, 500_000)).is_none());

        draft.tracks[0].segments[0].move_blur = 1.0;
        let field = smear_in(&layers(&draft, 500_000)).expect("smeared");
        // Over one frame the tile travels 200 / 30 pixels, half before
        // this frame and half after; every point of it alike.
        for (x, y) in [(200.0, 100.0), (10.0, 190.0)] {
            let (open, shut) = ends(&field, x, y);
            assert!(
                ((open[0] - shut[0]) - 200.0 / 30.0).abs() < 0.01,
                "{open:?} {shut:?}"
            );
            assert!((open[1] - shut[1]).abs() < 1e-3);
            let middle = field.point(crate::gpu::MOVE_BLUR_STEPS / 2, x, y);
            assert!((middle[0] - x).abs() < 1e-3 && (middle[1] - y).abs() < 1e-3);
        }
        // Enough taps that they are under a pixel apart.
        let (_, taps) = field.path(200.0, 100.0);
        assert!(taps >= 7, "{taps}");
        // Standing still it is sharp, with no pass run for it.
        assert!(smear_in(&layers(&draft, 1_500_000)).is_none());
        // Nothing of the old line blur is left.
        assert!(bound_effects(&layers(&draft, 500_000)).is_empty());

        // More frames smear farther, and a move up the canvas turns it.
        draft.tracks[0].segments[0].move_blur = 2.0;
        let field = smear_in(&layers(&draft, 500_000)).expect("smeared");
        let (open, shut) = ends(&field, 200.0, 100.0);
        assert!(((open[0] - shut[0]) - 400.0 / 30.0).abs() < 0.01);
        let tile = &mut draft.tracks[0].segments[0];
        cutlass_model::put_key(tile, "KFTypePositionY", Micros(0), -0.5);
        cutlass_model::put_key(tile, "KFTypePositionY", Micros(1_000_000), 0.5);
        let field = smear_in(&layers(&draft, 500_000)).expect("smeared");
        let (open, shut) = ends(&field, 200.0, 100.0);
        // Up the canvas is down its pixel rows.
        assert!(
            ((shut[1] - open[1]) - 200.0 / 30.0).abs() < 0.01,
            "{open:?} {shut:?}"
        );
    }

    #[test]
    fn a_move_blur_follows_a_zoom_and_a_turn_point_by_point() {
        let mut draft = with_frosted_tile(0.0);
        draft.fps = 30.0;
        draft.tracks[0].segments[0].move_blur = 1.0;
        // Zoomed from 1 to 2 over a second: the middle stays sharp and
        // each point smears out from it, as far as it is from the middle.
        let tile = &mut draft.tracks[0].segments[0];
        cutlass_model::put_key(tile, "KFTypeScaleX", Micros(0), 1.0);
        cutlass_model::put_key(tile, "KFTypeScaleX", Micros(1_000_000), 2.0);
        cutlass_model::put_key(tile, "KFTypeScaleY", Micros(0), 1.0);
        cutlass_model::put_key(tile, "KFTypeScaleY", Micros(1_000_000), 2.0);
        let field = smear_in(&layers(&draft, 500_000)).expect("smeared");
        let (_, taps) = field.path(200.0, 100.0);
        assert_eq!(taps, 0, "the middle is sharp");
        let (open, shut) = ends(&field, 260.0, 100.0);
        let (near_open, near_shut) = ends(&field, 230.0, 100.0);
        let far = open[0] - shut[0];
        let near = near_open[0] - near_shut[0];
        assert!(far > 0.5 && (far - 2.0 * near).abs() < 1e-3, "{far} {near}");
        assert!(
            (open[1] - shut[1]).abs() < 1e-3,
            "along the line from the middle"
        );

        // Turned a quarter in a second: each point swings round the middle,
        // and a corner's path is a bend, not a line.
        let mut draft = with_frosted_tile(0.0);
        draft.fps = 30.0;
        draft.tracks[0].segments[0].move_blur = 4.0;
        let tile = &mut draft.tracks[0].segments[0];
        cutlass_model::put_key(tile, "KFTypeRotation", Micros(0), 0.0);
        cutlass_model::put_key(tile, "KFTypeRotation", Micros(1_000_000), 90.0);
        let field = smear_in(&layers(&draft, 500_000)).expect("smeared");
        assert_eq!(field.path(200.0, 100.0).1, 0, "the middle is sharp");
        let (points, _) = field.path(250.0, 100.0);
        for point in points {
            let off = (point[0] - 200.0).hypot(point[1] - 100.0);
            assert!((off - 50.0).abs() < 0.05, "on the circle: {point:?}");
        }
        // Four frames of a quarter turn a second: 12 degrees of arc.
        let (open, shut) = (points[0], points[crate::gpu::MOVE_BLUR_STEPS]);
        let swept =
            (open[1] - 100.0).atan2(open[0] - 200.0) - (shut[1] - 100.0).atan2(shut[0] - 200.0);
        assert!((swept.abs().to_degrees() - 12.0).abs() < 0.05, "{swept}");
    }

    #[test]
    fn a_shapes_keyed_size_is_not_blurred_but_its_move_is() {
        // A tile keyed from 100 to 200 wide where it stands: its outline
        // changes, nothing of it moves, so it stays sharp.
        let mut draft = with_frosted_tile(0.0);
        draft.fps = 30.0;
        draft.tracks[0].segments[0].move_blur = 2.0;
        let tile = &mut draft.tracks[0].segments[0];
        cutlass_model::put_key(tile, "KFTypeShapeWidth", Micros(0), 100.0);
        cutlass_model::put_key(tile, "KFTypeShapeWidth", Micros(1_000_000), 200.0);
        assert!(smear_in(&layers(&draft, 500_000)).is_none());
        // Moved as well, it smears along the move only: every point alike.
        let tile = &mut draft.tracks[0].segments[0];
        cutlass_model::put_key(tile, "KFTypePositionY", Micros(0), -0.5);
        cutlass_model::put_key(tile, "KFTypePositionY", Micros(1_000_000), 0.5);
        let field = smear_in(&layers(&draft, 500_000)).expect("smeared");
        for x in [150.0, 200.0, 250.0] {
            let (open, shut) = ends(&field, x, 100.0);
            assert!((open[0] - shut[0]).abs() < 1e-3);
            assert!(((shut[1] - open[1]) - 2.0 * 100.0 / 30.0).abs() < 0.01);
        }
    }

    #[test]
    fn a_layer_with_a_higher_index_stays_above_the_effect() {
        let mut draft = with_effect("recipe/vignette");
        let top = 0;
        colour(&mut draft, "above", 20_000, top);
        let frame = layers(&draft, 600_000);
        let at = effects(&frame);
        assert_eq!(at.len(), 1);
        assert_eq!(at[0], frame.layers.len() - 2);
    }

    #[test]
    fn a_video_on_a_row_above_the_effect_is_drawn_after_it_untouched() {
        // The effect's layer number is far above a video's; the rows still
        // decide, so the overlay covers what the effect changed.
        let mut draft = with_effect("recipe/vignette");
        draft.tracks.insert(0, Track::main("overlay"));
        colour(&mut draft, "overlay", 0, 0);
        let frame = layers(&draft, 600_000);
        assert_eq!(effects(&frame), vec![frame.layers.len() - 2]);
        // Under the effect's row it is changed with the rest.
        let row = draft.tracks.remove(0);
        draft.tracks.insert(2, row);
        let frame = layers(&draft, 600_000);
        assert_eq!(effects(&frame), vec![frame.layers.len() - 1]);
    }

    #[test]
    fn no_effect_layer_outside_its_span_on_a_hidden_row_or_when_unknown() {
        let draft = with_effect("recipe/vignette");
        assert!(effects(&layers(&draft, 100_000)).is_empty());
        assert!(effects(&layers(&draft, 1_500_000)).is_empty());

        let mut hidden = draft.clone();
        if let Some(row) = hidden.tracks.first_mut() {
            row.attribute = TrackAttribute(TrackAttribute::HIDE);
        }
        assert!(effects(&layers(&hidden, 600_000)).is_empty());

        let mut invisible = draft;
        if let Some(row) = invisible.tracks.first_mut() {
            row.segments[0].visible = false;
        }
        assert!(effects(&layers(&invisible, 600_000)).is_empty());
    }

    /// The steps of every recipe layer in `frame`, nested ones too, in the
    /// order they are drawn.
    fn all_steps(frame: &FrameLayers) -> Vec<Vec<cutlass_effects::Step>> {
        frame
            .layers
            .iter()
            .flat_map(|layer| match &layer.source {
                GpuSource::Effect(steps, _) => vec![steps.clone()],
                GpuSource::Nested(child) => all_steps(child),
                _ => Vec::new(),
            })
            .collect()
    }

    #[test]
    fn a_recipe_bound_to_a_clip_still_runs_after_the_clip_goes_into_a_compound() {
        let mut draft = with_effect("recipe/invert");
        if let Some(effect) = draft.tracks[0].segments.first_mut() {
            effect.bind_to(Some(&"below".into()));
        }
        let times = [600_000, 1_000_000, 1_400_000];
        let before: Vec<_> = times
            .iter()
            .map(|time| all_steps(&layers(&draft, *time)))
            .collect();
        assert!(before.iter().all(|steps| steps.len() == 1));
        let mut session = cutlass_session::Session::open(draft);
        session
            .apply(
                0,
                &[cutlass_session::Request::CreateCompound {
                    segment_ids: vec!["below".into()],
                    segment_id: "nest".into(),
                    material_id: "inside".into(),
                }],
            )
            .unwrap();
        let after: Vec<_> = times
            .iter()
            .map(|time| all_steps(&layers(session.draft(), *time)))
            .collect();
        assert_eq!(after, before);
    }

    #[test]
    fn a_bound_recipe_runs_inside_its_clip_alone() {
        let mut draft = with_effect("recipe/vignette");
        let top = 0;
        colour(&mut draft, "above", 20_000, top);
        if let Some(effect) = draft.tracks[top]
            .segments
            .iter_mut()
            .find(|segment| segment.id.as_str() == "fx")
        {
            effect.bind_to(Some(&"below".into()));
        }
        let frame = layers(&draft, 600_000);
        assert!(effects(&frame).is_empty(), "no effect over the whole frame");
        let nested: Vec<&FrameLayers> = frame
            .layers
            .iter()
            .filter_map(|layer| match &layer.source {
                GpuSource::Nested(child) => Some(child.as_ref()),
                _ => None,
            })
            .collect();
        assert_eq!(nested.len(), 1);
        assert_eq!(effects(nested[0]), vec![nested[0].layers.len() - 1]);
        assert!(nested[0].layers.len() >= 2, "the clip, then its effect");
        assert!(
            !matches!(
                frame.layers.last().map(|layer| &layer.source),
                Some(GpuSource::Nested(_))
            ),
            "the clip above is drawn after, untouched"
        );

        let mut gone = draft.clone();
        gone.tracks[1].segments.clear();
        let frame = layers(&gone, 600_000);
        assert!(effects(&frame).is_empty());
        assert!(
            frame
                .layers
                .iter()
                .all(|layer| !matches!(layer.source, GpuSource::Nested(_)))
        );
    }

    #[test]
    fn a_fitted_effect_runs_its_keys_over_its_own_clip() {
        let mut draft = with_effect("recipe/blur-in");
        // The effect clip is a quarter second long, from 0.5 s.
        draft.tracks[0].segments[0].target.duration = Micros(250_000);
        let radius = |draft: &Draft, time: i64| {
            layers(draft, time)
                .layers
                .iter()
                .find_map(|layer| match &layer.source {
                    GpuSource::Effect(steps, _) => Some(steps[0].values[0]),
                    _ => None,
                })
                .expect("the effect")
        };
        // On its own clock it is still blurred near the clip's end.
        assert!(radius(&draft, 740_000) > 0.02);
        draft.materials.video_effects[0].cutlass_fit = true;
        assert!((radius(&draft, 500_000) - 0.04).abs() < 1e-6);
        assert!((radius(&draft, 625_000) - 0.02).abs() < 1e-6);
        assert!(radius(&draft, 749_999) < 1e-3, "sharp as the clip ends");
    }

    #[test]
    fn a_bound_flash_keeps_its_clips_see_through_parts_and_an_unbound_one_covers() {
        let cover = |steps: &[cutlass_effects::Step]| {
            steps
                .iter()
                .find(|step| step.block == cutlass_effects::Block::Flash)
                .map(|step| step.values[4])
        };
        let unbound = with_effect("recipe/golden-hour");
        let frame = layers(&unbound, 600_000);
        let whole: Vec<_> = frame
            .layers
            .iter()
            .filter_map(|layer| match &layer.source {
                GpuSource::Effect(steps, _) => cover(steps),
                _ => None,
            })
            .collect();
        assert_eq!(whole, vec![1.0], "over the whole frame a flash covers");
        let mut bound = unbound;
        if let Some(effect) = bound.tracks[0]
            .segments
            .iter_mut()
            .find(|segment| segment.id.as_str() == "fx")
        {
            effect.bind_to(Some(&"below".into()));
        }
        let chains = bound_effects(&layers(&bound, 600_000));
        assert_eq!(chains.len(), 1);
        assert_eq!(cover(&chains[0]), Some(0.0), "on one clip it keeps alpha");
    }

    /// `draft` with a second effect clip, `effect_id`, on a new row over
    /// the first, bound like it to the clip `below`.
    fn bind_both(mut draft: Draft, effect_id: &str) -> Draft {
        draft.materials.video_effects.push(MaterialVideoEffect {
            id: "fx2".into(),
            effect_id: effect_id.to_owned(),
            ..MaterialVideoEffect::default()
        });
        let mut row = Track::main("effects2");
        row.kind = TrackType::Effect;
        let mut segment = Segment::new("fx2", "fx2", TimeRange::new(500_000, 1_000_000));
        segment.render_index = TrackType::Effect.render_floor().unwrap_or(0) + 1;
        row.segments.push(segment);
        draft.tracks.insert(0, row);
        for track in &mut draft.tracks {
            for segment in &mut track.segments {
                if ["fx", "fx2"].contains(&segment.id.as_str()) {
                    segment.bind_to(Some(&"below".into()));
                }
            }
        }
        draft
    }

    /// The effect layers drawn inside the one clip that has any.
    fn bound_effects(frame: &FrameLayers) -> Vec<Vec<cutlass_effects::Step>> {
        frame
            .layers
            .iter()
            .filter_map(|layer| match &layer.source {
                GpuSource::Nested(child) => Some(child.layers.iter()),
                _ => None,
            })
            .flatten()
            .filter_map(|layer| match &layer.source {
                GpuSource::Effect(steps, _) => Some(steps.clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn effects_bound_to_one_clip_run_as_one_chain_and_the_upper_reads_the_lower_map() {
        let draft = bind_both(with_effect("recipe/fractal-clouds"), "recipe/flow-warp");
        let chains = bound_effects(&layers(&draft, 600_000));
        assert_eq!(chains.len(), 1, "one chain, not one layer each");
        let steps = &chains[0];
        let clouds = bundled_recipe("recipe/fractal-clouds").expect("recipe");
        let flow = bundled_recipe("recipe/flow-warp").expect("recipe");
        assert_eq!(steps.len(), clouds.passes.len() + flow.passes.len());
        // The clouds' map is kept in slot 1; the warp pushes by it, where
        // alone it would push by its own noise.
        assert_eq!(steps[0].save, Some(1));
        let warp = steps.last().expect("the warp");
        assert_eq!(warp.block, cutlass_effects::Block::Displace);
        assert_eq!(warp.with, Some(1));
        assert_eq!(flow.steps_at(Micros(0))[0].with, None);

        // In the other order nothing below leaves a map: the warp reads
        // its own noise, and the clouds still run on after it.
        let flipped = bind_both(with_effect("recipe/flow-warp"), "recipe/fractal-clouds");
        let chains = bound_effects(&layers(&flipped, 600_000));
        assert_eq!(chains.len(), 1);
        assert_eq!(chains[0][0].with, None);
    }

    #[test]
    fn the_stack_an_effect_runs_in_is_the_effects_bound_to_its_clip_bottom_first() {
        let draft = bind_both(with_effect("recipe/fractal-clouds"), "recipe/flow-warp");
        let ids = |effect: &str| -> Vec<String> {
            crate::effect_stack(&draft, &effect.into(), Micros(600_000))
                .iter()
                .map(|(recipe, _)| recipe.id.clone())
                .collect()
        };
        assert_eq!(ids("fx"), ["fractal-clouds", "flow-warp"]);
        assert_eq!(ids("fx2"), ids("fx"));
        assert!(ids("below").is_empty(), "a picture clip is no effect");
        // Merged, the stack draws what the chain drew.
        let stack = crate::effect_stack(&draft, &"fx".into(), Micros(600_000));
        let merged = cutlass_effects::merge_stack("Both", &stack).expect("merges");
        let chain = &bound_effects(&layers(&draft, 600_000))[0];
        let fx_start = 500_000;
        assert_eq!(
            merged.steps_at(Micros(600_000 - fx_start)).len(),
            chain.len()
        );
    }

    #[test]
    fn a_masked_effect_on_a_clip_runs_alone_and_breaks_the_chain() {
        let mut draft = bind_both(with_effect("recipe/fractal-clouds"), "recipe/flow-warp");
        let shape = cutlass_effects::Mask::new(cutlass_effects::MaskShape::Circle);
        draft
            .materials
            .common_mask
            .push(cutlass_model::RawMaterial {
                id: "fx2-mask".into(),
                kind: cutlass_effects::COLOR_MASK.to_owned(),
                fields: shape.to_fields(),
            });
        draft.tracks[0].segments[0]
            .extra_material_refs
            .push("fx2-mask".into());
        let chains = bound_effects(&layers(&draft, 600_000));
        assert_eq!(chains.len(), 2);
        assert_eq!(chains[1].last().and_then(|step| step.with), None);
    }

    #[test]
    fn a_recipe_bound_to_a_clip_drawn_above_effects_runs_inside_that_clip() {
        // A clip drawn after the effect, here later on its row. Bound to
        // it, the effect still runs in it, and leaves the clips below.
        let mut draft = with_effect("recipe/vignette");
        let top = 0;
        colour(&mut draft, "above", 14_000, top);
        if let Some(effect) = draft.tracks[top]
            .segments
            .iter_mut()
            .find(|segment| segment.id.as_str() == "fx")
        {
            effect.bind_to(Some(&"above".into()));
        }
        let frame = layers(&draft, 600_000);
        assert!(effects(&frame).is_empty(), "no effect over the whole frame");
        let nested: Vec<usize> = frame
            .layers
            .iter()
            .enumerate()
            .filter(|(_, layer)| matches!(layer.source, GpuSource::Nested(_)))
            .map(|(at, _)| at)
            .collect();
        assert_eq!(
            nested,
            vec![frame.layers.len() - 1],
            "only the clip on top carries the effect"
        );
        let Some(GpuSource::Nested(child)) = frame.layers.last().map(|layer| &layer.source) else {
            panic!("the top clip is not drawn with its effect");
        };
        assert_eq!(effects(child), vec![child.layers.len() - 1]);
    }

    #[test]
    fn an_unknown_recipe_is_not_run() {
        let mut device = SoftwareDevice::new();
        let media = ReaderFactory::new();
        let mut clips = OpenClips::new();
        let draft = with_effect("recipe/no-such-effect");
        let layers = layers_in(
            &Snapshot::new(&draft),
            Micros(600_000),
            &mut device,
            &media,
            &mut clips,
            0,
            None,
        )
        .expect("frame");
        assert!(effects(&layers).is_empty());
    }
}

#[cfg(test)]
mod track_matte_tests;
