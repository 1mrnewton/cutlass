//! Effect packages on one evaluated frame.
//!
//! A drawn segment whose extra material names a package is filtered.
//! A distortion or a text animation replaces that segment's picture.
//! A blend uses the picture already composited below as the backdrop
//! and replaces the frame with the blend. That segment is not drawn again.
//!
//! An effect, video-effect, or plugin segment that is not itself drawn
//! filters the picture below it. A blend on that segment is not applied:
//! the segment has no picture of its own, so the picture below stays.
//!
//! A missing package, a package the store cannot read, or a sample that
//! misses leaves the picture unchanged. The draft is not written.
//! [`crate::Snapshot::new`] has no package store, so those frames skip
//! this pass.

use std::collections::HashSet;

use cutlass_compositor::{ComposeError, Device, Extent, Frame, submit};
use cutlass_effects::clip_aspect;
use cutlass_effects::recipe as find_recipe;
use cutlass_effects::{
    ADJUSTMENT, Block, Colour, EffectSource, PackageKind, PackageStore, Step, animation_package_id,
    entry, package_id, plugin_package_id, segment_package_id, video_package_id,
};
use cutlass_model::{
    Draft, DraftId, MaterialRef, Micros, Segment, SegmentId, TimeRange, TrackAttribute,
};
use cutlass_picture::{CpuBytes, Picture, PictureSource, Sample, rgba_len};

use crate::canvas::project_canvas;
use crate::gpu::{GpuLayer, GpuSource, SelectionCut};
use crate::media::{clip_frame, selection_frame};
use crate::{EdgeField, EvalError};

/// Where a layer keyed `(layer, track_index, segment_index)` is drawn, its
/// layer from [`cutlass_model::PaintLayers`]: the order
/// [`cutlass_model::paint_order`] gives, bottom first.
pub(crate) fn drawn_at(key: (i32, usize, usize)) -> cutlass_model::PaintOrder {
    cutlass_model::paint_order(key.0, key.1, key.2)
}

pub(crate) struct StackLayer<'a> {
    pub(crate) paint_layer: i32,
    pub(crate) track_index: usize,
    pub(crate) segment_index: usize,
    source: &'a dyn PictureSource,
    /// How the clip's depth runs across the canvas as drawn, when known.
    depth: Option<[f64; 3]>,
    /// What each side of a transition had before the two were mixed.
    done: Done,
    /// The clip's round corners and border as drawn, when it has some.
    edge: Option<EdgeField>,
}

/// How much of a clip's own work its picture already has. In a transition
/// each side is cut by its own masks before the mix, so the clip's masks
/// are not run over the mix again; and when a side has colour work, a
/// selection, round corners or a border, each side has its colour work
/// and selection by then too, as they are that clip's alone and run under
/// the border.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Done {
    Nothing,
    Masks,
    All,
}

impl<'a> StackLayer<'a> {
    pub(crate) fn new(
        paint_layer: i32,
        track_index: usize,
        segment_index: usize,
        source: &'a dyn PictureSource,
    ) -> Self {
        Self {
            paint_layer,
            track_index,
            segment_index,
            source,
            depth: None,
            done: Done::Nothing,
            edge: None,
        }
    }

    /// With the clip's depth across the canvas as it is drawn.
    pub(crate) fn with_depth(self, depth: Option<[f64; 3]>) -> Self {
        Self { depth, ..self }
    }

    /// With what its picture already has of the clip's own work.
    pub(crate) fn done(self, done: Done) -> Self {
        Self { done, ..self }
    }

    /// With the clip's round corners and border.
    pub(crate) fn with_edge(self, edge: Option<EdgeField>) -> Self {
        Self { edge, ..self }
    }
}

struct Mark<'a> {
    paint_layer: i32,
    track_index: usize,
    segment_index: usize,
    segment: &'a Segment,
    /// An adjustment layer's sliders; otherwise the segment's package runs.
    adjust: Option<Colour>,
}

enum ClipFilter {
    None,
    Blend,
    Unary,
}

enum Slot<'a> {
    Borrowed(&'a dyn PictureSource),
    Owned(CpuBytes),
}

struct Held(CpuBytes);

impl PictureSource for Held {
    fn sample(&self, _time: Micros) -> Sample {
        Sample::Ready(Picture::Cpu(self.0.clone()))
    }
}

/// `stack` composed on the CPU, each clip with its own work, under the
/// effects over it. `sources` are the clips drawn only as track mattes.
pub(crate) fn present<D: Device>(
    draft: &Draft,
    store: &dyn PackageStore,
    time: Micros,
    device: &mut D,
    extent: Extent,
    stack: &[StackLayer<'_>],
    sources: &[StackLayer<'_>],
) -> Result<Frame, EvalError<D::Error>> {
    let marks = global_marks(draft, time, extent, stack);
    let defocus = crate::media::Defocus::at(draft, time, (extent.width, extent.height));
    let filtered = defocus.is_some()
        || stack.iter().any(|layer| {
            segment(draft, layer.track_index, layer.segment_index)
                .is_some_and(|segment| segment.move_blur > 0.0)
        })
        || stack.iter().any(|layer| {
            cutlass_model::matte_of(draft, layer.track_index, layer.segment_index).is_some()
        })
        || stack.iter().any(|layer| {
            !matches!(
                clip_filter(draft, layer.track_index, layer.segment_index),
                ClipFilter::None
            ) || (layer.done != Done::All
                && (clip_adjust(draft, layer.track_index, layer.segment_index, time).is_some()
                    || layer.edge.is_some()
                    || clip_has_selection(draft, layer.track_index, layer.segment_index)))
                || (layer.done == Done::Nothing
                    && !clip_masks(draft, layer.track_index, layer.segment_index).is_empty())
        });
    let canvas = project_canvas(
        draft.canvas_config.background.as_deref(),
        extent.width,
        extent.height,
    );
    if marks.is_empty() && !filtered {
        let held = canvas.map(Held);
        let mut sources: Vec<&dyn PictureSource> = Vec::new();
        if let Some(held) = held.as_ref() {
            sources.push(held);
        }
        sources.extend(stack.iter().map(|layer| layer.source));
        return submit(device, extent, time, &sources).map_err(EvalError::Compose);
    }

    let mut pass = Pass {
        draft,
        store,
        time,
        device,
        extent,
        defocus,
        moving: None,
        sources,
    };
    let mut base = canvas;
    let mut batch = Vec::new();
    let mut visual_at = 0;
    let mut mark_at = 0;
    loop {
        let visual = stack.get(visual_at);
        let mark = marks.get(mark_at);
        let take_visual = match (visual, mark) {
            (None, None) => break,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (Some(layer), Some(mark)) => {
                drawn_at((layer.paint_layer, layer.track_index, layer.segment_index))
                    <= drawn_at((mark.paint_layer, mark.track_index, mark.segment_index))
            }
        };
        if take_visual {
            let Some(layer) = visual else {
                break;
            };
            visual_at += 1;
            push_visual(&mut pass, layer, &mut base, &mut batch)?;
        } else {
            let Some(mark) = mark else {
                break;
            };
            mark_at += 1;
            land(&mut pass, &mut batch);
            let frame = paint(pass.device, pass.extent, pass.time, base.take(), &batch)?;
            batch.clear();
            let bytes = cpu_of(frame, pass.extent)?;
            base = Some(match mark.adjust.as_ref() {
                Some(adjust) => adjusted_in(adjust, bytes, pass.time, pass.draft, mark.segment),
                None => apply_unary(
                    pass.store,
                    pass.draft,
                    mark.segment,
                    bytes,
                    pass.extent,
                    pass.time,
                ),
            });
        }
    }
    land(&mut pass, &mut batch);
    paint(pass.device, pass.extent, pass.time, base, &batch)
}

struct Pass<'a, D: Device> {
    draft: &'a Draft,
    store: &'a dyn PackageStore,
    time: Micros,
    device: &'a mut D,
    extent: Extent,
    defocus: Option<crate::media::Defocus>,
    /// The clips drawn only as track mattes.
    sources: &'a [StackLayer<'a>],
    /// Clips one after another that move together, each with nothing on
    /// it but its move blur: drawn on one canvas and smeared once when the
    /// next thing lands, so where they meet they leave no seam.
    moving: Option<(crate::gpu::MoveBlurField, CpuBytes)>,
}

/// The clips held to be smeared together, smeared and put in `batch`.
fn land<'a, D: Device>(pass: &mut Pass<'_, D>, batch: &mut Vec<Slot<'a>>) {
    if let Some((field, held)) = pass.moving.take() {
        batch.push(Slot::Owned(crate::canvas::move_blurred(held, field)));
    }
}

fn push_visual<'a, D: Device>(
    pass: &mut Pass<'_, D>,
    layer: &StackLayer<'a>,
    base: &mut Option<CpuBytes>,
    batch: &mut Vec<Slot<'a>>,
) -> Result<(), EvalError<D::Error>> {
    let filter = clip_filter(pass.draft, layer.track_index, layer.segment_index);
    let Some(segment) = segment(pass.draft, layer.track_index, layer.segment_index) else {
        land(pass, batch);
        batch.push(Slot::Borrowed(layer.source));
        return Ok(());
    };
    // A track matte cuts the clip and all its own work, before it lands
    // or mixes. A source not drawn now keeps nothing.
    let matte = cutlass_model::matte_of(pass.draft, layer.track_index, layer.segment_index).map(
        |(track, place, matte)| {
            let picture = pass
                .sources
                .iter()
                .find(|source| (source.track_index, source.segment_index) == (track, place))
                .and_then(|source| worked(pass, source, false));
            (picture, matte.mode, matte.invert)
        },
    );
    let matted = |input: CpuBytes| match &matte {
        Some((picture, mode, invert)) => matted(input, picture.as_ref(), *mode, *invert),
        None => input,
    };
    if matches!(filter, ClipFilter::None) && matte.is_none() && plain(pass, layer, segment) {
        let smear = crate::media::move_blur_field(
            pass.draft,
            segment,
            pass.time,
            (pass.extent.width, pass.extent.height),
        );
        let Some(field) = smear else {
            land(pass, batch);
            batch.push(Slot::Borrowed(layer.source));
            return Ok(());
        };
        // Moving with nothing else on it: held with the clips before it
        // when they move together, else held on its own.
        let Some(input) = sample_cpu(layer.source, pass.time) else {
            land(pass, batch);
            return Ok(());
        };
        match pass.moving.as_mut() {
            Some((held, below))
                if held.same_path(&field, pass.extent.width, pass.extent.height) =>
            {
                let mut under = below.rgba().to_vec();
                crate::canvas::over_into(&mut under, input.rgba());
                *below = CpuBytes::new(below.width(), below.height(), under).unwrap_or(input);
            }
            _ => {
                land(pass, batch);
                pass.moving = Some((field, input));
            }
        }
        return Ok(());
    }
    land(pass, batch);
    match filter {
        ClipFilter::None | ClipFilter::Unary => {
            let unary = matches!(filter, ClipFilter::Unary);
            if let Some(input) = worked(pass, layer, unary) {
                batch.push(Slot::Owned(matted(input)));
            }
        }
        ClipFilter::Blend => {
            let frame = paint(pass.device, pass.extent, pass.time, base.take(), batch)?;
            batch.clear();
            let backdrop = cpu_of(frame, pass.extent)?;
            let Some(input) = worked(pass, layer, false).map(matted) else {
                *base = Some(backdrop);
                return Ok(());
            };
            *base = Some(
                match try_blend(
                    pass.store,
                    pass.draft,
                    segment,
                    &input,
                    &backdrop,
                    pass.extent,
                    pass.time,
                ) {
                    Some(blended) => blended,
                    None => {
                        batch.push(Slot::Owned(input));
                        backdrop
                    }
                },
            );
        }
    }
    Ok(())
}

/// Whether `layer` lands as it is sampled: no colour work, mask,
/// selection, edge or defocus of its own left to do.
fn plain<D: Device>(pass: &Pass<'_, D>, layer: &StackLayer<'_>, segment: &Segment) -> bool {
    let (track, place) = (layer.track_index, layer.segment_index);
    (layer.done == Done::All
        || (clip_adjust(pass.draft, track, place, pass.time).is_none()
            && layer.edge.is_none()
            && !cutlass_effects::segment_has_selection(pass.draft, segment)))
        && (layer.done != Done::Nothing || clip_masks(pass.draft, track, place).is_empty())
        && pass
            .defocus
            .and_then(|defocus| defocus.field(pass.draft, segment, pass.time, layer.depth))
            .is_none()
}

/// `layer`'s picture with its own work, before it lands or mixes: its
/// colour work, masks and selection, its distortion package with
/// `unary`, its move blur, then its defocus. Not its blend.
fn worked<D: Device>(pass: &Pass<'_, D>, layer: &StackLayer<'_>, unary: bool) -> Option<CpuBytes> {
    let draft = pass.draft;
    let segment = segment(draft, layer.track_index, layer.segment_index)?;
    let time = pass.time;
    let input = sample_cpu(layer.source, time)?;
    let input = own_worked(draft, segment, input, time, layer.done, layer.edge.as_ref());
    let input = if unary {
        apply_unary(pass.store, draft, segment, input, pass.extent, time)
    } else {
        input
    };
    // Moving, the clip and its own work are smeared along its path; off
    // the camera's focus, softened; both before it lands or mixes.
    let canvas = (pass.extent.width, pass.extent.height);
    let input = match crate::media::move_blur_field(draft, segment, time, canvas) {
        Some(field) => crate::canvas::move_blurred(input, field),
        None => input,
    };
    Some(
        match pass
            .defocus
            .and_then(|defocus| defocus.field(draft, segment, time, layer.depth))
        {
            Some(field) => crate::canvas::defocused(input, field),
            None => input,
        },
    )
}

/// `input`, a canvas-sized premultiplied picture, kept as much as the
/// track matte `matte` keeps, the same size: by its coverage, or its
/// Rec. 709 brightness over the premultiplied colour for luma; `invert`
/// keeps the rest. No matte keeps nothing, or everything inverted. As the
/// GPU's mix pass does, in the same arithmetic.
pub(crate) fn matted(
    input: CpuBytes,
    matte: Option<&CpuBytes>,
    mode: cutlass_model::MatteMode,
    invert: bool,
) -> CpuBytes {
    let (width, height) = (input.width(), input.height());
    let matte = matte.filter(|matte| (matte.width(), matte.height()) == (width, height));
    let mut rgba = input.rgba().to_vec();
    let sources = matte.map(|matte| matte.rgba().as_chunks::<4>().0);
    for (index, pixel) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let keep = match sources.and_then(|sources| sources.get(index)) {
            Some(source) => {
                let [r, g, b, a] = source.map(f32::from);
                match mode {
                    cutlass_model::MatteMode::Alpha => a / 255.0,
                    cutlass_model::MatteMode::Luma => {
                        (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
                    }
                }
            }
            None => 0.0,
        };
        let keep = if invert { 1.0 - keep } else { keep }.clamp(0.0, 1.0);
        for channel in pixel {
            *channel = (f32::from(*channel) * keep).round().clamp(0.0, 255.0) as u8;
        }
    }
    CpuBytes::new(width, height, rgba).unwrap_or(input)
}

fn paint<D: Device>(
    device: &mut D,
    extent: Extent,
    time: Micros,
    base: Option<CpuBytes>,
    batch: &[Slot<'_>],
) -> Result<Frame, EvalError<D::Error>> {
    if batch.is_empty()
        && let Some(bytes) = base
    {
        return Ok(Frame {
            extent,
            rgba: bytes.into_rgba(),
        });
    }
    let base_held = base.map(Held);
    let mut owned = Vec::new();
    for slot in batch {
        if let Slot::Owned(bytes) = slot {
            owned.push(Held(bytes.clone()));
        }
    }
    let mut refs: Vec<&dyn PictureSource> = Vec::new();
    if let Some(held) = base_held.as_ref() {
        refs.push(held);
    }
    let mut owned_at = 0;
    for slot in batch {
        match slot {
            Slot::Borrowed(source) => refs.push(*source),
            Slot::Owned(_) => {
                let Some(held) = owned.get(owned_at) else {
                    return Err(EvalError::Compose(ComposeError::Extent));
                };
                refs.push(held);
                owned_at += 1;
            }
        }
    }
    submit(device, extent, time, &refs).map_err(EvalError::Compose)
}

fn global_marks<'a>(
    draft: &'a Draft,
    time: Micros,
    extent: Extent,
    stack: &[StackLayer<'_>],
) -> Vec<Mark<'a>> {
    let painted = crate::media::painted(draft, time, (extent.width, extent.height));
    let mut marks: Vec<Mark<'a>> = effect_segments(draft, time, stack)
        .filter(|(_, _, _, id)| find_recipe(id).is_none())
        .filter(|(_, _, _, id)| {
            !matches!(entry(id).map(|row| row.kind), Some(PackageKind::Blend(_)))
        })
        .filter_map(|(track_index, segment_index, segment, _)| {
            // A bundled filter is a look: adjust sliders, not a package.
            let adjust = cutlass_effects::segment_look_at(draft, segment, time);
            if adjust.as_ref().is_some_and(Colour::is_identity) {
                return None;
            }
            Some(Mark {
                paint_layer: painted.at(track_index, segment_index),
                track_index,
                segment_index,
                segment,
                adjust,
            })
        })
        .chain(adjustment_layers(draft, time, extent, stack))
        .collect();
    marks.sort_by_key(|mark| drawn_at((mark.paint_layer, mark.track_index, mark.segment_index)));
    marks
}

/// Adjustment layers covering `time` with a slider set, on visible rows.
fn adjustment_layers<'a>(
    draft: &'a Draft,
    time: Micros,
    extent: Extent,
    stack: &[StackLayer<'_>],
) -> impl Iterator<Item = Mark<'a>> {
    let painted = crate::media::painted(draft, time, (extent.width, extent.height));
    let drawn_now: Vec<(usize, usize)> = stack
        .iter()
        .map(|layer| (layer.track_index, layer.segment_index))
        .collect();
    draft
        .tracks
        .iter()
        .enumerate()
        .filter(|(_, track)| !track.attribute.contains(TrackAttribute::HIDE))
        .flat_map(|(track_index, track)| {
            track
                .segments
                .iter()
                .enumerate()
                .map(move |(segment_index, segment)| (track_index, segment_index, segment))
        })
        .filter(move |(track_index, segment_index, segment)| {
            segment.visible
                && !drawn_now.contains(&(*track_index, *segment_index))
                && covers(segment.target.start.0, segment.target.duration.0, time.0)
                && matches!(
                    draft.materials.get(segment.material_id.as_str()),
                    Some(MaterialRef::Effect(effect)) if effect.kind == ADJUSTMENT
                )
        })
        .filter_map(move |(track_index, segment_index, segment)| {
            let adjust = cutlass_effects::segment_colour_at(draft, segment, time);
            (!adjust.is_identity()).then_some(Mark {
                paint_layer: painted.at(track_index, segment_index),
                track_index,
                segment_index,
                segment,
                adjust: Some(adjust),
            })
        })
}

/// The looks, adjustment layers and effect packages covering `time`, as
/// GPU layers over the layers before them, with their place among the
/// layers. A package the store does not have leaves the picture, as on
/// the CPU.
pub(crate) fn colour_marks(
    draft: &Draft,
    store: &dyn PackageStore,
    time: Micros,
    extent: Extent,
    stack: &[StackLayer<'_>],
) -> Vec<((i32, usize, usize), GpuLayer)> {
    global_marks(draft, time, extent, stack)
        .into_iter()
        .filter_map(|mark| {
            let key = (mark.paint_layer, mark.track_index, mark.segment_index);
            let Some(colour) = mark.adjust else {
                let pass = cutlass_effects::segment_pass(store, draft, mark.segment, time)
                    .filter(|pass| pass.blend.is_none())?;
                return Some((key, GpuLayer::package(pass, extent.width, extent.height)));
            };
            let mask = effect_mask(draft, mark.segment, time, extent);
            Some((
                key,
                GpuLayer::colour(colour, grain_seed(time), mask, extent.width, extent.height),
            ))
        })
        .collect()
}

/// A drawn clip's effect package at `time`, run over that clip alone
/// after its colour work, mask and selection, as the CPU runs it: what it
/// paints, or for a blend package its fade and the mode it mixes with.
/// `None` for a clip with no package, a blend mode the app ships, or a
/// package the store does not have.
pub(crate) fn clip_package(
    draft: &Draft,
    store: &dyn PackageStore,
    time: Micros,
    track_index: usize,
    segment_index: usize,
) -> Option<cutlass_effects::PackagePass> {
    let segment = segment(draft, track_index, segment_index)?;
    let blends = match clip_filter(draft, track_index, segment_index) {
        ClipFilter::None => return None,
        ClipFilter::Blend if cutlass_effects::segment_blend(draft, segment).is_some() => {
            return None;
        }
        ClipFilter::Blend => true,
        ClipFilter::Unary => false,
    };
    cutlass_effects::segment_pass(store, draft, segment, time)
        .filter(|pass| pass.blend.is_some() == blends)
}

/// A drawn clip's own colour work, mask and selection at `time` as GPU
/// layers over that clip alone, in the order the CPU runs them: the colour
/// kept to its colour mask, then the mask, then the selection. A cut whose
/// clip has no frame on the canvas is left out, as the CPU leaves it. With
/// an `edge`, that comes after the selection and before the mask. What is
/// already `done`, for a clip in a transition, is left out.
pub(crate) fn clip_passes(
    draft: &Draft,
    time: Micros,
    extent: Extent,
    track_index: usize,
    segment_index: usize,
    done: Done,
    edge: Option<EdgeField>,
) -> Vec<GpuLayer> {
    if done == Done::All {
        return Vec::new();
    }
    let Some(segment) = segment(draft, track_index, segment_index) else {
        return Vec::new();
    };
    let (width, height) = (extent.width, extent.height);
    let mut passes = Vec::new();
    if let Some(colour) = clip_adjust(draft, track_index, segment_index, time) {
        let mask = effect_mask(draft, segment, time, extent);
        passes.push(GpuLayer::colour(
            colour,
            grain_seed(time),
            mask,
            width,
            height,
        ));
    }
    let edge = edge.map(|edge| GpuLayer::cut(GpuSource::Edge(edge), width, height));
    if clip_frame(draft, segment, time, (width, height)).is_none() {
        passes.extend(edge);
        return passes;
    }
    let mut mask = (done == Done::Nothing)
        .then(|| own_mask_pass(draft, segment, time, extent))
        .flatten();
    if edge.is_none() {
        passes.extend(mask.take());
    }
    // A selection is measured on the media's whole frame, which a fill or
    // a crop shows only part of.
    if let Some(selection) = cutlass_effects::segment_selection(draft, segment)
        && let Some(alpha) = selection.alpha()
        && let Some(whole) = selection_frame(draft, segment, time, (width, height))
    {
        #[allow(clippy::cast_possible_truncation)]
        let frame = whole.0.map(|value| value as f32);
        passes.push(GpuLayer::cut(
            GpuSource::Select(SelectionCut {
                width: selection.width,
                height: selection.height,
                alpha,
                invert: selection.invert,
                frame,
            }),
            width,
            height,
        ));
    }
    passes.extend(edge);
    passes.extend(mask);
    passes
}

/// `segment`'s own masks at `time` as a pass over what is drawn of it alone,
/// what [`own_masked`] cuts on the CPU. `None` without a mask, or for a clip
/// with no frame on the canvas, which the CPU leaves whole.
pub(crate) fn own_mask_pass(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    extent: Extent,
) -> Option<GpuLayer> {
    let masks = drawn_masks(draft, segment, cutlass_effects::MASK, time);
    if masks.is_empty() {
        return None;
    }
    let frame = clip_frame(draft, segment, time, (extent.width, extent.height))?;
    #[allow(clippy::cast_possible_truncation)]
    let frame = frame.0.map(|value| value as f32);
    Some(GpuLayer::cut(
        GpuSource::Cut(cutlass_effects::CanvasMasks {
            masks,
            frame,
            aspect: clip_aspect(draft, segment, time),
        }),
        extent.width,
        extent.height,
    ))
}

/// The grain's seed at `time`: it moves once a frame at 30 frames a second.
fn grain_seed(time: Micros) -> u32 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let seed = (time.0 / 33_333) as u32;
    seed
}

/// A recipe effect at one frame: where it sits among the layers, its steps
/// at that time, the clip it runs over alone, as track and segment index,
/// when it is bound to one, and the mask it shows inside, if any.
pub(crate) struct RecipeMark {
    pub(crate) key: (i32, usize, usize),
    pub(crate) steps: Vec<Step>,
    pub(crate) bound: Option<(usize, usize)>,
    pub(crate) mask: Option<cutlass_effects::CanvasMasks>,
    /// The slot of the map it leaves for the next effect on its clip, and
    /// the places of its passes that read the one left before it.
    pub(crate) leaves: Option<u8>,
    pub(crate) reads_left: Vec<usize>,
    /// Run just under the clip at `key`, over what is drawn before it,
    /// not over the clip: a shape's frost or glass.
    pub(crate) under: bool,
    /// A glass shape: what is under it, after `steps`, bent through its
    /// edge. Its steps may be empty, for clear glass.
    pub(crate) glass: Option<crate::GlassPass>,
}

/// What a frosted shape does to the picture behind it: a blur, and a
/// little grain so the blur does not band. The shape's own fill tints it.
const FROST: &str = r#"{
  "version": 1,
  "id": "shape-frost",
  "name": "Frost",
  "category": "Blur",
  "controls": [
    {"id": "blur", "name": "Blur", "default": 1, "min": 0, "max": 3, "unit": "percent", "scale": [[0, "radius"]]},
    {"id": "grain", "name": "Grain", "default": 1, "min": 0, "max": 1, "unit": "percent", "scale": [[1, "amount"]]}
  ],
  "passes": [
    {"block": "blur", "params": {"radius": 0.012}},
    {"block": "noise", "params": {"amount": 0.05, "seed": 3}}
  ]
}"#;

pub(crate) fn frost_recipe() -> Option<&'static cutlass_effects::Recipe> {
    static RECIPE: std::sync::OnceLock<Option<cutlass_effects::Recipe>> =
        std::sync::OnceLock::new();
    RECIPE
        .get_or_init(|| cutlass_effects::Recipe::read(FROST.as_bytes()).ok())
        .as_ref()
}

/// The frost and glass of each shape drawn at `time` that has some. Frost
/// is a blur of what is drawn under the shape, kept to its outline where
/// the shape sits, so it moves, turns and resizes with it. Glass bends
/// that, frosted or not, through the shape's rounded edge. Each is the
/// shape's amount times the clip's opacity, so a tile that fades in
/// frosts and bends more as it comes, as glass gathers rather than fades.
fn frost_marks(
    draft: &Draft,
    time: Micros,
    extent: Extent,
    painted: &cutlass_model::PaintLayers,
) -> Vec<RecipeMark> {
    let Some(recipe) = frost_recipe() else {
        return Vec::new();
    };
    let mut marks = Vec::new();
    for (track_index, track) in draft.tracks.iter().enumerate() {
        if track.attribute.contains(TrackAttribute::HIDE) {
            continue;
        }
        for (segment_index, segment) in track.segments.iter().enumerate() {
            if !segment.visible
                || !covers(segment.target.start.0, segment.target.duration.0, time.0)
            {
                continue;
            }
            let Some(MaterialRef::Shape(stored)) =
                draft.materials.get(segment.material_id.as_str())
            else {
                continue;
            };
            let keyed =
                cutlass_model::shape_style_at(stored, segment, &draft.keyframe_graph_list, time);
            let shape = keyed.as_ref().unwrap_or(stored);
            let opacity = cutlass_model::animated_at(draft, segment, time)
                .map_or(1.0, |(clip, _)| clip.alpha.clamp(0.0, 1.0));
            let frost = shape.frost.clamp(0.0, cutlass_model::MAX_SHAPE_FROST) * opacity;
            let frosted = frost.is_finite() && frost > 0.0;
            let glass = shape
                .glass
                .as_ref()
                .filter(|_| opacity > 0.0)
                .and_then(|glass| glass_pass(draft, segment, shape, glass, opacity, time, extent));
            if !frosted && glass.is_none() {
                continue;
            }
            let Some(mask) = frost_mask(draft, segment, shape, time, extent) else {
                continue;
            };
            let steps = if frosted {
                #[allow(clippy::cast_possible_truncation)]
                let controls = [
                    ("blur".to_owned(), frost as f32),
                    ("grain".to_owned(), opacity as f32),
                ]
                .into_iter()
                .collect();
                recipe.steps_with(Micros(0), &controls)
            } else {
                Vec::new()
            };
            marks.push(RecipeMark {
                key: (
                    painted.at(track_index, segment_index),
                    track_index,
                    segment_index,
                ),
                steps,
                bound: None,
                mask: Some(mask),
                leaves: None,
                reads_left: Vec::new(),
                under: true,
                glass,
            });
        }
    }
    marks
}

/// `shape`'s glass at `time` for the renderer: its field, where its clip
/// sits, and its look faded by `opacity`. `None` for a line, a shape not
/// drawn then, or glass that bends, shines and splits nothing.
fn glass_pass(
    draft: &Draft,
    segment: &Segment,
    shape: &cutlass_model::MaterialShape,
    glass: &cutlass_model::ShapeGlass,
    opacity: f64,
    time: Micros,
    extent: Extent,
) -> Option<crate::GlassPass> {
    let amount = |value: f64| {
        #[allow(clippy::cast_possible_truncation)]
        let value = (value.clamp(0.0, 1.0) * opacity) as f32;
        if value.is_finite() { value } else { 0.0 }
    };
    let (bend, shine, split) = (amount(glass.bend), amount(glass.shine), amount(glass.split));
    if bend <= 0.0 && shine <= 0.0 && split <= 0.0 {
        return None;
    }
    let field = crate::glass::glass_field(shape)?;
    let frame = clip_frame(draft, segment, time, (extent.width, extent.height))?;
    let (width, height) = shape.size();
    #[allow(clippy::cast_possible_truncation)]
    Some(crate::GlassPass {
        field,
        frame: frame.0.map(|value| value as f32),
        half: [(width.abs() / 2.0) as f32, (height.abs() / 2.0) as f32],
        edge: glass.edge.clamp(0.0, 1.0) as f32,
        bend,
        shine,
        split,
        light: if glass.light.is_finite() {
            glass.light.rem_euclid(360.0) as f32
        } else {
            0.0
        },
    })
}

/// `shape`'s outline as a mask in its clip's own frame at `time`: a drawn
/// outline that fills the frame, which runs -1 to 1 across the shape.
/// `None` for a line, or a shape that is not drawn then.
fn frost_mask(
    draft: &Draft,
    segment: &Segment,
    shape: &cutlass_model::MaterialShape,
    time: Micros,
    extent: Extent,
) -> Option<cutlass_effects::CanvasMasks> {
    let cubics = cutlass_generated::shape_outline(shape);
    let (width, height) = shape.size();
    let (half_w, half_h) = (width.abs() / 2.0, height.abs() / 2.0);
    if cubics.is_empty() || !(half_w > 0.0 && half_h > 0.0) {
        return None;
    }
    let part = |[x, y]: [f64; 2]| [x / half_w, y / half_h];
    let offset = |from: [f64; 2], to: [f64; 2]| part([to[0] - from[0], to[1] - from[1]]);
    let points = (0..cubics.len())
        .map(|index| {
            let leaving = &cubics[index];
            let arriving = &cubics[(index + cubics.len() - 1) % cubics.len()];
            cutlass_model::ShapePoint {
                at: part(leaving[0]),
                handle_in: offset(arriving[3], arriving[2]),
                handle_out: offset(leaving[0], leaving[1]),
                round: 0.0,
            }
        })
        .collect();
    let mut mask = cutlass_effects::Mask::new(cutlass_effects::MaskShape::Pen);
    mask.width = 1.0;
    mask.height = 1.0;
    // It fills the shape's own box, so there is nothing to keep true.
    mask.true_shape = false;
    // Drawn about as large as the shape itself, not as the canvas.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let drawn = |side: f64| side.abs().ceil().clamp(1.0, f64::from(u16::MAX)) as u32;
    let art = crate::mask_art::art_picture(
        &cutlass_effects::MaskArt::Pen { points },
        &mask,
        (drawn(width), drawn(height)),
        1.0,
    )?;
    let frame = clip_frame(draft, segment, time, (extent.width, extent.height))?;
    #[allow(clippy::cast_possible_truncation)]
    let frame = frame.0.map(|value| value as f32);
    Some(cutlass_effects::CanvasMasks {
        masks: vec![cutlass_effects::DrawnMask {
            mask,
            art: Some(art),
        }],
        frame,
        aspect: 1.0,
    })
}

/// The recipe effects covering `time`, back to front. Their steps
/// are worked out at `time` less the segment's start. An effect bound to a
/// clip the draft no longer has is not run.
pub(crate) fn recipe_marks(
    draft: &Draft,
    time: Micros,
    extent: Extent,
    stack: &[StackLayer<'_>],
) -> Vec<RecipeMark> {
    let painted = crate::media::painted(draft, time, (extent.width, extent.height));
    let main_video = main_video_key(draft, time, &painted);
    let mut marks: Vec<RecipeMark> = effect_segments(draft, time, stack)
        .filter_map(|(track_index, segment_index, segment, id)| {
            let recipe = find_recipe(id)?;
            let bound = match segment.bound_clip() {
                Some(clip) => Some(find_segment(draft, &clip)?),
                None => None,
            };
            // Over the main row alone: drawn just after its clip, before
            // any overlay. With no main clip here it has nothing to run on.
            let key = if segment.on_main_video() {
                main_video?
            } else {
                (
                    painted.at(track_index, segment_index),
                    track_index,
                    segment_index,
                )
            };
            let offset = Micros(time.0.saturating_sub(segment.target.start.0));
            let (stored, fit) = match draft.materials.get(segment.material_id.as_str()) {
                Some(MaterialRef::VideoEffect(effect)) => {
                    (cutlass_effects::stored_controls(effect), effect.cutlass_fit)
                }
                _ => (std::collections::BTreeMap::new(), false),
            };
            let controls = cutlass_effects::keyed_controls(
                recipe,
                stored,
                segment,
                &draft.keyframe_graph_list,
                time,
            );
            let mut steps = if fit {
                recipe.steps_fitted(offset, segment.target.duration, &controls)
            } else {
                recipe.steps_with(offset, &controls)
            };
            if bound.is_some() {
                keep_clip_alpha(&mut steps);
            }
            Some(RecipeMark {
                key,
                steps,
                bound,
                mask: effect_mask(draft, segment, time, extent),
                leaves: recipe.leaves_slot(),
                reads_left: recipe.reads_left(),
                under: false,
                glass: None,
            })
        })
        .collect();
    marks.extend(frost_marks(draft, time, extent, &painted));
    marks.sort_by_key(|mark| drawn_at(mark.key));
    marks
}

/// Where an effect that runs over the main row alone is drawn at `time`:
/// just after the last of the main row's clips drawn there, so the
/// overlays, titles and stickers drawn after it are left as they are.
/// `None` when no main clip is drawn at `time`.
fn main_video_key(
    draft: &Draft,
    time: Micros,
    painted: &cutlass_model::PaintLayers,
) -> Option<(i32, usize, usize)> {
    let (track_index, track) = draft
        .tracks
        .iter()
        .enumerate()
        .find(|(_, track)| track.is_main())?;
    if track.attribute.contains(TrackAttribute::HIDE) {
        return None;
    }
    track
        .segments
        .iter()
        .enumerate()
        .filter(|(_, segment)| {
            segment.visible && covers(segment.target.start.0, segment.target.duration.0, time.0)
        })
        .map(|(index, _)| painted.at(track_index, index))
        .max()
        .map(|place| (place, track_index, usize::MAX))
}

/// The place of a flash's `cover` among its values.
const FLASH_COVER: usize = 4;

/// `steps` as they run over one clip's own canvas: a flash colours only
/// what the clip draws and keeps its see-through parts see-through, so a
/// colour effect bound to a round picture does not tint the canvas round
/// it.
pub(crate) fn keep_clip_alpha(steps: &mut [Step]) {
    for step in steps.iter_mut().filter(|step| step.block == Block::Flash) {
        step.values[FLASH_COVER] = 0.0;
    }
}

/// The box a clip's `drawn` layers cover on a `width` by `height` canvas,
/// in canvas pixels (left, top, right, bottom), kept to the canvas. The
/// whole canvas when a layer fills it (a colour, a backdrop, a compound's
/// canvas) or cannot be traced back to it, such as a card seen edge on.
pub(crate) fn drawn_box(drawn: &[GpuLayer], width: u32, height: u32) -> [f64; 4] {
    let (w, h) = (f64::from(width), f64::from(height));
    let whole = [0.0, 0.0, w, h];
    let mut found: Option<[f64; 4]> = None;
    let mut add = |x: f64, y: f64| {
        let next = found.map_or([x, y, x, y], |[left, top, right, bottom]| {
            [left.min(x), top.min(y), right.max(x), bottom.max(y)]
        });
        found = Some(next);
    };
    for layer in drawn {
        if let GpuSource::Model(frame) = &layer.source {
            let Some(corners) = model_corners(frame) else {
                return whole;
            };
            corners.into_iter().for_each(|(x, y)| add(x, y));
            continue;
        }
        let placed = matches!(
            layer.source,
            GpuSource::Rgba(_) | GpuSource::Yuv { .. } | GpuSource::Vector(_)
        );
        if !placed || layer.backdrop.is_some() {
            return whole;
        }
        let Some(back) = layer.placement.to_picture.inverse() else {
            return whole;
        };
        let (pw, ph) = (
            f64::from(layer.placement.picture.0),
            f64::from(layer.placement.picture.1),
        );
        for (u, v) in [(0.0, 0.0), (pw, 0.0), (0.0, ph), (pw, ph)] {
            let Some((x, y)) = back.apply(u, v) else {
                return whole;
            };
            add(x, y);
        }
    }
    match found {
        Some([left, top, right, bottom]) => {
            let kept = [left.max(0.0), top.max(0.0), right.min(w), bottom.min(h)];
            if kept[0] < kept[2] && kept[1] < kept[3] {
                kept
            } else {
                whole
            }
        }
        None => whole,
    }
}

/// Where the corners of the box round a posed model are drawn: all of the
/// model is between them, its shadow not. `None` when one is not ahead of
/// the camera, so that nothing bounds what is seen.
fn model_corners(frame: &crate::ModelFrame) -> Option<[(f64, f64); 8]> {
    let bounds = &frame.pose.bounds;
    let mut corners = [(0.0, 0.0); 8];
    for (corner, place) in corners.iter_mut().enumerate() {
        let point = [0, 1, 2].map(|axis| {
            let side = if corner >> axis & 1 == 0 {
                bounds.min
            } else {
                bounds.max
            };
            f64::from(side[axis])
        });
        *place = frame.view.project(point)?;
    }
    Some(corners)
}

/// The places of a dissolve's `size`, `x`, `y`, `stretch` and `angle`
/// among its values.
const DISSOLVE_SIZE: usize = 3;
const DISSOLVE_X: usize = 7;
const DISSOLVE_Y: usize = 8;
const DISSOLVE_STRETCH: usize = 9;
const DISSOLVE_ANGLE: usize = 10;

/// The smallest share of the frame a clip's box counts as, so the noise
/// of a clip a few pixels across is not stretched without end.
const LEAST_BOX_SHARE: f64 = 0.02;

/// `steps` with each dissolve's noise laid over `clip`, the box a bound
/// clip covers on a `width` by `height` canvas, as it is laid over the
/// whole frame: a small title then sees the same spread of noise as a
/// full-frame picture, so it reveals over the same run instead of all at
/// once. A box that fills the frame leaves them as they are.
pub(crate) fn over_box(steps: &[Step], clip: [f64; 4], width: u32, height: u32) -> Vec<Step> {
    let (w, h) = (f64::from(width), f64::from(height));
    let short = w.min(h);
    let share = ((clip[2] - clip[0]) / w).max((clip[3] - clip[1]) / h);
    let mut steps = steps.to_vec();
    if !(share.is_finite() && short > 0.0 && share < 1.0) {
        return steps;
    }
    let share = share.max(LEAST_BOX_SHARE);
    // The box's middle from the frame's, in shorter sides, y down, as the
    // noise places a pixel.
    let middle = (
        ((clip[0] + clip[2]) / 2.0 - w / 2.0) / short,
        ((clip[1] + clip[3]) / 2.0 - h / 2.0) / short,
    );
    for step in steps
        .iter_mut()
        .filter(|step| step.block == Block::Dissolve)
    {
        let values = &mut step.values;
        // The noise turns and stretches a pixel's place before it is
        // moved and sized; the box's middle goes the same way.
        let (sin, cos) = (-f64::from(values[DISSOLVE_ANGLE]).to_radians()).sin_cos();
        let stretch = f64::from(values[DISSOLVE_STRETCH]).max(0.01);
        let turned = (
            (cos * middle.0 - sin * middle.1) / stretch,
            sin * middle.0 + cos * middle.1,
        );
        values[DISSOLVE_SIZE] = (f64::from(values[DISSOLVE_SIZE]) * share) as f32;
        values[DISSOLVE_X] = (f64::from(values[DISSOLVE_X]) * share - turned.0) as f32;
        values[DISSOLVE_Y] = (f64::from(values[DISSOLVE_Y]) * share - turned.1) as f32;
    }
    steps
}

/// The recipe effects that run as one chain with the effect clip `effect`
/// at `time`, bottom first, each with its controls' values there: the
/// unmasked effects bound to the same clip, or `effect` alone when it is
/// not bound or has a mask. What "Save as preset" merges. Empty when
/// `effect` is not a recipe effect covering `time`.
#[must_use]
pub fn effect_stack(
    draft: &Draft,
    effect: &SegmentId,
    time: Micros,
) -> Vec<(
    &'static cutlass_effects::Recipe,
    std::collections::BTreeMap<String, f32>,
)> {
    let extent = Extent {
        width: 16,
        height: 16,
    };
    let painted = cutlass_model::PaintLayers::of(draft);
    let mut found: Vec<_> = effect_segments(draft, time, &[])
        .filter_map(|(track_index, segment_index, segment, id)| {
            let recipe = find_recipe(id)?;
            let masked = effect_mask(draft, segment, time, extent).is_some();
            Some((
                drawn_at((
                    painted.at(track_index, segment_index),
                    track_index,
                    segment_index,
                )),
                segment,
                recipe,
                masked,
            ))
        })
        .collect();
    let Some((_, chosen, _, chosen_masked)) = found
        .iter()
        .find(|(_, segment, _, _)| &segment.id == effect)
    else {
        return Vec::new();
    };
    let bound = chosen.bound_clip();
    let alone = bound.is_none() || *chosen_masked;
    let chosen_id = chosen.id.clone();
    found.retain(|(_, segment, _, masked)| {
        if alone {
            segment.id == chosen_id
        } else {
            !masked && segment.bound_clip() == bound
        }
    });
    found.sort_by_key(|(order, _, _, _)| *order);
    found
        .into_iter()
        .map(|(_, segment, recipe, _)| {
            let stored = match draft.materials.get(segment.material_id.as_str()) {
                Some(MaterialRef::VideoEffect(effect)) => cutlass_effects::stored_controls(effect),
                _ => std::collections::BTreeMap::new(),
            };
            let controls = cutlass_effects::keyed_controls(
                recipe,
                stored,
                segment,
                &draft.keyframe_graph_list,
                time,
            );
            (recipe, controls)
        })
        .collect()
}

/// The recipe effect clips of `draft` that cover any of `range`, by id, a
/// compound's own in its place: what [`crate::layers_in`] draws on the GPU
/// and [`crate::frame_in`] leaves out, so a caller with no GPU can say
/// which clips its picture is missing.
///
/// A hidden clip, a clip on a hidden row and an effect bound to a clip the
/// draft no longer has are drawn by neither, and are not named. A compound
/// that covers any of `range` names every recipe effect clip its child
/// has, whichever part of the child it plays, and a multi-camera clip only
/// those of the angle it shows.
#[must_use]
pub fn recipe_effect_clips(draft: &Draft, range: &TimeRange) -> Vec<SegmentId> {
    let mut clips = Vec::new();
    let rows = cutlass_model::PlayedRows::plain();
    let mut left = crate::nest::MAX_WALKED_COMPOUNDS;
    recipe_clips_in(draft, &rows, Some(range), &[], &mut left, &mut clips);
    clips
}

fn recipe_clips_in(
    draft: &Draft,
    rows: &cutlass_model::PlayedRows<'_>,
    range: Option<&TimeRange>,
    ancestors: &[DraftId],
    left: &mut u32,
    clips: &mut Vec<SegmentId>,
) {
    let shown = draft
        .tracks
        .iter()
        .filter(|track| rows.drawn(track))
        .flat_map(|track| &track.segments)
        .filter(|segment| {
            segment.visible
                && range.is_none_or(|range| segment.target.overlaps(range).unwrap_or(false))
        });
    for segment in shown {
        match draft.materials.get(segment.material_id.as_str()) {
            Some(MaterialRef::Draft(material)) => {
                let Some(child) = material.draft.as_deref() else {
                    continue;
                };
                if segment.source_range.is_some()
                    && !crate::nest::skips_child(draft, child, ancestors)
                    && crate::nest::take(left)
                {
                    let chain = crate::nest::descend(ancestors, &draft.id);
                    let rows = cutlass_model::PlayedRows::of(material, segment);
                    recipe_clips_in(child, &rows, None, &chain, left, clips);
                }
            }
            Some(MaterialRef::Effect(_) | MaterialRef::VideoEffect(_) | MaterialRef::Plugin(_)) => {
                let recipe = segment_package_id(draft, segment).and_then(find_recipe);
                // An angle the multi-camera clip does not show is not there
                // to run on either.
                let bound_to_nothing = segment.bound_clip().is_some_and(|clip| {
                    find_segment(draft, &clip).is_none_or(|(row, _)| {
                        let row = &draft.tracks[row];
                        rows.is_angle(row) && !rows.drawn(row)
                    })
                });
                if recipe.is_some() && !bound_to_nothing {
                    clips.push(segment.id.clone());
                }
            }
            _ => {}
        }
    }
}

/// `segment`'s colour masks placed on an `extent` canvas at `time`: where
/// on the canvas the effect acts, as for an adjustment layer.
fn effect_mask(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    extent: Extent,
) -> Option<cutlass_effects::CanvasMasks> {
    let masks = drawn_masks(draft, segment, cutlass_effects::COLOR_MASK, time);
    if masks.is_empty() {
        return None;
    }
    let frame = clip_frame(draft, segment, time, (extent.width, extent.height))?;
    #[allow(clippy::cast_possible_truncation)]
    let frame = frame.0.map(|value| value as f32);
    Some(cutlass_effects::CanvasMasks {
        masks,
        frame,
        aspect: clip_aspect(draft, segment, time),
    })
}

/// `segment`'s masks of `kind` as their keys move them at `time`, each
/// with the picture a drawn mask is read from.
pub(crate) fn drawn_masks(
    draft: &Draft,
    segment: &Segment,
    kind: &str,
    time: Micros,
) -> Vec<cutlass_effects::DrawnMask> {
    let canvas = (
        u32::try_from(draft.canvas_config.width).unwrap_or(1),
        u32::try_from(draft.canvas_config.height).unwrap_or(1),
    );
    let aspect = clip_aspect(draft, segment, time);
    cutlass_effects::listed_masks(draft, segment, kind)
        .iter()
        .map(|listed| {
            let mask = listed.at(segment, &draft.keyframe_graph_list, time);
            let art = listed
                .art_at(segment, &draft.keyframe_graph_list, time)
                .and_then(|art| crate::mask_art::art_picture(&art, &mask, canvas, aspect));
            cutlass_effects::DrawnMask { mask, art }
        })
        .collect()
}

/// Visible effect segments on visible rows that cover `time` and are not
/// drawn themselves, with their package id.
fn effect_segments<'a>(
    draft: &'a Draft,
    time: Micros,
    stack: &[StackLayer<'_>],
) -> impl Iterator<Item = (usize, usize, &'a Segment, &'a str)> {
    let drawn_now: Vec<(usize, usize)> = stack
        .iter()
        .map(|layer| (layer.track_index, layer.segment_index))
        .collect();
    draft
        .tracks
        .iter()
        .enumerate()
        .filter(|(_, track)| !track.attribute.contains(TrackAttribute::HIDE))
        .flat_map(|(track_index, track)| {
            track
                .segments
                .iter()
                .enumerate()
                .map(move |(segment_index, segment)| (track_index, segment_index, segment))
        })
        .filter(move |(track_index, segment_index, segment)| {
            segment.visible
                && !drawn_now.contains(&(*track_index, *segment_index))
                && covers(segment.target.start.0, segment.target.duration.0, time.0)
                && is_effect_material(draft, segment)
        })
        .filter_map(move |(track_index, segment_index, segment)| {
            segment_package_id(draft, segment).map(|id| (track_index, segment_index, segment, id))
        })
}

/// Whether a visible body effect reads clip `id`'s subject: a recipe
/// whose steps read the subject of what they run over, bound to the clip,
/// or on a lane of its own drawn over the clip at some of the same time
/// when the clip is a video or photo, whose people it then lights.
#[must_use]
pub fn body_bound(draft: &Draft, id: &SegmentId) -> bool {
    BodyEffects::of(draft).read(id)
}

/// The visible body effects of a draft, found once to ask about many clips.
pub(crate) struct BodyEffects<'a> {
    draft: &'a Draft,
    painted: cutlass_model::PaintLayers,
    /// Each with its track and its place there.
    marks: Vec<(usize, usize, &'a Segment)>,
}

impl<'a> BodyEffects<'a> {
    pub(crate) fn of(draft: &'a Draft) -> Self {
        let pools = &draft.materials;
        let effects: HashSet<&str> = (pools.effects.iter().map(|item| item.id.as_str()))
            .chain(pools.video_effects.iter().map(|item| item.id.as_str()))
            .chain(pools.plugin_effects.iter().map(|item| item.id.as_str()))
            .collect();
        let marks: Vec<_> = draft
            .tracks
            .iter()
            .enumerate()
            .filter(|(_, track)| !track.attribute.contains(TrackAttribute::HIDE))
            .flat_map(|(track_index, track)| {
                let segments = track.segments.iter().enumerate();
                segments.map(move |(index, segment)| (track_index, index, segment))
            })
            .filter(|(_, _, segment)| {
                segment.visible
                    && effects.contains(segment.material_id.as_str())
                    && is_effect_material(draft, segment)
                    && segment_package_id(draft, segment)
                        .and_then(find_recipe)
                        .is_some_and(cutlass_effects::Recipe::reads_subject)
            })
            .collect();
        let painted = if marks.is_empty() {
            cutlass_model::PaintLayers::default()
        } else {
            cutlass_model::PaintLayers::of(draft)
        };
        Self {
            draft,
            painted,
            marks,
        }
    }

    /// Whether one of them reads clip `id`'s subject; see [`body_bound`].
    pub(crate) fn read(&self, id: &SegmentId) -> bool {
        if self.marks.is_empty() {
            return false;
        }
        let place = |track_index, index| {
            drawn_at((self.painted.at(track_index, index), track_index, index))
        };
        let picture = find_segment(self.draft, id).and_then(|(track_index, index)| {
            let track = &self.draft.tracks[track_index];
            (track.kind == cutlass_model::TrackType::Video
                && !track.attribute.contains(TrackAttribute::HIDE))
            .then(|| (&track.segments[index].target, place(track_index, index)))
        });
        let span = |range: &TimeRange| {
            let start = range.start.0;
            (start, start.saturating_add(range.duration.0))
        };
        self.marks.iter().any(
            |&(track_index, index, segment)| match segment.bound_clip() {
                Some(clip) => &clip == id,
                None => picture.as_ref().is_some_and(|(clip, drawn)| {
                    let (start, end) = span(clip);
                    let (from, to) = span(&segment.target);
                    place(track_index, index) > *drawn && from < end && start < to
                }),
            },
        )
    }
}

fn find_segment(draft: &Draft, id: &SegmentId) -> Option<(usize, usize)> {
    draft
        .tracks
        .iter()
        .enumerate()
        .find_map(|(track_index, track)| {
            track
                .segments
                .iter()
                .position(|segment| &segment.id == id)
                .map(|segment_index| (track_index, segment_index))
        })
}

fn is_effect_material(draft: &Draft, segment: &Segment) -> bool {
    matches!(
        draft.materials.get(segment.material_id.as_str()),
        Some(MaterialRef::Effect(_) | MaterialRef::VideoEffect(_) | MaterialRef::Plugin(_))
    )
}

fn clip_filter(draft: &Draft, track_index: usize, segment_index: usize) -> ClipFilter {
    let Some(segment) = segment(draft, track_index, segment_index) else {
        return ClipFilter::None;
    };
    let Some(id) = extra_package(draft, segment) else {
        return ClipFilter::None;
    };
    match entry(id).map(|row| row.kind) {
        Some(PackageKind::Blend(_)) => ClipFilter::Blend,
        Some(PackageKind::Transition(_)) => ClipFilter::None,
        Some(PackageKind::Distort(_) | PackageKind::TextAnim(_)) | None => ClipFilter::Unary,
    }
}

/// The colour work on a drawn clip at `time`, keyed sliders as keyed
/// there, when any is set.
fn clip_adjust(
    draft: &Draft,
    track_index: usize,
    segment_index: usize,
    time: Micros,
) -> Option<Colour> {
    let colour = cutlass_effects::segment_colour_at(
        draft,
        segment(draft, track_index, segment_index)?,
        time,
    );
    (!colour.is_identity()).then_some(colour)
}

/// Whether the clip has colour work at `time` or a cut-out: the work of
/// its own, besides its masks, that would otherwise run over a transition's
/// mix.
pub(crate) fn has_own_look(
    draft: &Draft,
    track_index: usize,
    segment_index: usize,
    time: Micros,
) -> bool {
    clip_adjust(draft, track_index, segment_index, time).is_some()
        || clip_has_selection(draft, track_index, segment_index)
}

fn clip_masks(
    draft: &Draft,
    track_index: usize,
    segment_index: usize,
) -> Vec<cutlass_effects::ListedMask> {
    segment(draft, track_index, segment_index)
        .map(|segment| cutlass_effects::segment_masks(draft, segment))
        .unwrap_or_default()
}

fn clip_has_selection(draft: &Draft, track_index: usize, segment_index: usize) -> bool {
    segment(draft, track_index, segment_index)
        .is_some_and(|segment| cutlass_effects::segment_has_selection(draft, segment))
}

/// `input`, a canvas-sized picture of `segment`, cut down to `selection`
/// in the clip's own frame at `time`.
fn selected(
    selection: &cutlass_effects::Selection,
    draft: &Draft,
    segment: &Segment,
    input: CpuBytes,
    time: Micros,
) -> CpuBytes {
    let (width, height) = (input.width(), input.height());
    let Some(frame) = selection_frame(draft, segment, time, (width, height)) else {
        return input;
    };
    let mut rgba = input.rgba().to_vec();
    #[allow(clippy::cast_possible_truncation)]
    selection.apply(&mut rgba, width, |x, y| {
        let (u, v) = frame.apply(f64::from(x), f64::from(y))?;
        Some((u as f32, v as f32))
    });
    CpuBytes::new(width, height, rgba).unwrap_or(input)
}

/// `input`, a canvas-sized picture of `segment` at `time`, with what is
/// not `done` of its own work: its colour work, its masks and its
/// selection. With an `edge`, that comes after the colour work and the
/// selection, so a grade or a cut-out leaves the border whole, and before
/// the masks, which cut the finished card.
pub(crate) fn own_worked(
    draft: &Draft,
    segment: &Segment,
    input: CpuBytes,
    time: Micros,
    done: Done,
    edge: Option<&EdgeField>,
) -> CpuBytes {
    if done == Done::All {
        return input;
    }
    let colour = cutlass_effects::segment_colour_at(draft, segment, time);
    let input = if colour.is_identity() {
        input
    } else {
        adjusted_in(&colour, input, time, draft, segment)
    };
    // Decoded once for this frame, not once per sample.
    let selection = cutlass_effects::segment_selection(draft, segment);
    let selected = |input| match &selection {
        Some(selection) => selected(selection, draft, segment, input, time),
        None => input,
    };
    let masked = |input| match done {
        Done::Nothing => own_masked(draft, segment, input, time),
        Done::Masks | Done::All => input,
    };
    match edge {
        Some(edge) => masked(edge.apply(selected(input))),
        None => selected(masked(input)),
    }
}

/// `input`, a canvas-sized picture of `segment` at `time`, cut by the
/// clip's own masks then, as it is drawn: one side of a transition, cut
/// before the two are mixed.
pub(crate) fn own_masked(
    draft: &Draft,
    segment: &Segment,
    input: CpuBytes,
    time: Micros,
) -> CpuBytes {
    let drawn = drawn_masks(draft, segment, cutlass_effects::MASK, time);
    if drawn.is_empty() {
        return input;
    }
    masked(&drawn, draft, segment, input, time)
}

/// `input`, a canvas-sized picture of `segment`, with `masks` cut in the
/// clip's own frame at `time`.
fn masked(
    masks: &[cutlass_effects::DrawnMask],
    draft: &Draft,
    segment: &Segment,
    input: CpuBytes,
    time: Micros,
) -> CpuBytes {
    let (width, height) = (input.width(), input.height());
    let Some(frame) = clip_frame(draft, segment, time, (width, height)) else {
        return input;
    };
    let mut rgba = input.rgba().to_vec();
    let aspect = clip_aspect(draft, segment, time);
    #[allow(clippy::cast_possible_truncation)]
    cutlass_effects::apply_drawn(masks, aspect, &mut rgba, width, |x, y| {
        let (u, v) = frame.apply(f64::from(x), f64::from(y))?;
        Some((u as f32, v as f32))
    });
    CpuBytes::new(width, height, rgba).unwrap_or(input)
}

/// `input` with `colour` run over it where `segment`'s colour masks keep,
/// keyed and in the segment's frame at `time`; all over without one.
fn adjusted_in(
    colour: &Colour,
    input: CpuBytes,
    time: Micros,
    draft: &Draft,
    segment: &Segment,
) -> CpuBytes {
    let (width, height) = (input.width(), input.height());
    let masks = drawn_masks(draft, segment, cutlass_effects::COLOR_MASK, time);
    let frame = clip_frame(draft, segment, time, (width, height));
    let Some(frame) = frame.filter(|_| !masks.is_empty()) else {
        return adjusted(colour, input, time);
    };
    let before = input.rgba().to_vec();
    let after = adjusted(colour, input, time);
    let mut rgba = after.rgba().to_vec();
    let aspect = clip_aspect(draft, segment, time);
    #[allow(clippy::cast_possible_truncation)]
    cutlass_effects::limit_drawn(&masks, aspect, &before, &mut rgba, width, |x, y| {
        let (u, v) = frame.apply(f64::from(x), f64::from(y))?;
        Some((u as f32, v as f32))
    });
    CpuBytes::new(width, height, rgba).unwrap_or(after)
}

/// `input` with `adjust` run over it, its grain at `time`.
fn adjusted(colour: &Colour, input: CpuBytes, time: Micros) -> CpuBytes {
    let (width, height) = (input.width(), input.height());
    let mut rgba = input.rgba().to_vec();
    colour.apply(&mut rgba, width, height, grain_seed(time));
    CpuBytes::new(width, height, rgba).unwrap_or(input)
}

fn extra_package<'a>(draft: &'a Draft, segment: &Segment) -> Option<&'a str> {
    segment
        .extra_material_refs
        .iter()
        .find_map(|id| draft.materials.get(id.as_str()).and_then(package_of))
}

fn package_of(material: MaterialRef<'_>) -> Option<&str> {
    match material {
        MaterialRef::Effect(effect) => package_id(effect),
        MaterialRef::VideoEffect(effect) => video_package_id(effect),
        MaterialRef::Plugin(effect) => plugin_package_id(effect),
        MaterialRef::Animations(group) => group
            .animations
            .iter()
            .filter(|animation| cutlass_model::animation_preset(animation).is_none())
            .find_map(animation_package_id),
        MaterialRef::Video(_)
        | MaterialRef::Audio(_)
        | MaterialRef::Text(_)
        | MaterialRef::Speed(_)
        | MaterialRef::Fade(_)
        | MaterialRef::Transition(_)
        | MaterialRef::Canvas(_)
        | MaterialRef::Draft(_)
        | MaterialRef::Hsl(_)
        | MaterialRef::Shape(_)
        | MaterialRef::Color(_)
        | MaterialRef::Camera(_)
        | MaterialRef::Other(_)
        | MaterialRef::Extra(_) => None,
    }
}

fn segment(draft: &Draft, track_index: usize, segment_index: usize) -> Option<&Segment> {
    draft.tracks.get(track_index)?.segments.get(segment_index)
}

fn apply_unary(
    store: &dyn PackageStore,
    draft: &Draft,
    segment: &Segment,
    input: CpuBytes,
    extent: Extent,
    time: Micros,
) -> CpuBytes {
    let picture = Picture::Cpu(input.clone());
    let Ok(source) = EffectSource::open_segment(store, draft, segment, &picture, None, None) else {
        return input;
    };
    match source.sample(time) {
        Sample::Ready(Picture::Cpu(bytes)) if canvas_bytes(&bytes, extent) => bytes,
        Sample::Ready(_) | Sample::Miss => input,
    }
}

fn try_blend(
    store: &dyn PackageStore,
    draft: &Draft,
    segment: &Segment,
    input: &CpuBytes,
    backdrop: &CpuBytes,
    extent: Extent,
    time: Micros,
) -> Option<CpuBytes> {
    // A blend mode the app ships needs no package.
    if let Some(mode) = cutlass_effects::segment_blend(draft, segment) {
        if !canvas_bytes(input, extent) || !canvas_bytes(backdrop, extent) {
            return None;
        }
        let mut rgba = backdrop.rgba().to_vec();
        for (out, source) in rgba
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(input.rgba().as_chunks::<4>().0)
        {
            *out = cutlass_effects::blend_pixel(mode, *source, *out);
        }
        return CpuBytes::new(extent.width, extent.height, rgba).ok();
    }
    let input = Picture::Cpu(input.clone());
    let backdrop = Picture::Cpu(backdrop.clone());
    let source =
        EffectSource::open_segment(store, draft, segment, &input, Some(&backdrop), None).ok()?;
    match source.sample(time) {
        Sample::Ready(Picture::Cpu(bytes)) if canvas_bytes(&bytes, extent) => Some(bytes),
        Sample::Ready(_) | Sample::Miss => None,
    }
}

fn canvas_bytes(bytes: &CpuBytes, extent: Extent) -> bool {
    bytes.width() == extent.width
        && bytes.height() == extent.height
        && rgba_len(extent.width, extent.height).is_some_and(|len| bytes.rgba().len() == len)
}

fn sample_cpu(source: &dyn PictureSource, time: Micros) -> Option<CpuBytes> {
    match source.sample(time) {
        Sample::Ready(Picture::Cpu(bytes)) => Some(bytes),
        Sample::Ready(Picture::Platform(_)) | Sample::Miss => None,
    }
}

fn cpu_of<E>(frame: Frame, extent: Extent) -> Result<CpuBytes, EvalError<E>> {
    CpuBytes::new(extent.width, extent.height, frame.rgba)
        .map_err(|_| EvalError::Compose(ComposeError::Extent))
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
mod box_tests {
    use cutlass_effects::{Block, Step};
    use cutlass_gpu::{Affine, Placement};
    use cutlass_picture::CpuBytes;

    use super::{drawn_box, over_box};
    use crate::gpu::{GpuLayer, GpuSource};

    const W: u32 = 200;
    const H: u32 = 100;

    fn dissolve(size: f32, x: f32, y: f32, stretch: f32, angle: f32) -> Step {
        let mut values = [0.0; cutlass_effects::MAX_VALUES];
        for (slot, param) in values.iter_mut().zip(Block::Dissolve.params()) {
            *slot = param.default;
        }
        values[3] = size;
        values[7] = x;
        values[8] = y;
        values[9] = stretch;
        values[10] = angle;
        Step::new(Block::Dissolve, values)
    }

    /// Where the noise reads canvas pixel `(px, py)`, as the dissolve's
    /// shader places it.
    fn noise_at(step: &Step, px: f64, py: f64) -> (f64, f64) {
        let short = f64::from(W.min(H));
        let m = (
            (px - f64::from(W) / 2.0) / short,
            (py - f64::from(H) / 2.0) / short,
        );
        let v = |i: usize| f64::from(step.values[i]);
        let (sin, cos) = (-v(10).to_radians()).sin_cos();
        let p = ((cos * m.0 - sin * m.1) / v(9), sin * m.0 + cos * m.1);
        ((p.0 + v(7)) / v(3), (p.1 + v(8)) / v(3))
    }

    #[test]
    fn a_dissolve_on_a_small_box_reads_the_noise_the_frame_would() {
        let step = dissolve(0.5, 0.1, -0.2, 1.4, 30.0);
        // A box a quarter of the frame wide, off to the right and down.
        let clip = [130.0, 55.0, 180.0, 80.0];
        let laid = over_box(&[step], clip, W, H);
        let share = 0.25;
        for (u, v) in [(0.5, 0.5), (0.0, 0.0), (1.0, 1.0), (0.2, 0.9)] {
            // The same place across the box and across the frame.
            let inside = (130.0 + 50.0 * u, 55.0 + 25.0 * v);
            let across = (
                f64::from(W) / 2.0 + (inside.0 - 155.0) / share,
                f64::from(H) / 2.0 + (inside.1 - 67.5) / share,
            );
            let (a, b) = (
                noise_at(&laid[0], inside.0, inside.1),
                noise_at(&step, across.0, across.1),
            );
            assert!(
                (a.0 - b.0).abs() < 1e-3 && (a.1 - b.1).abs() < 1e-3,
                "{a:?} {b:?}"
            );
        }
    }

    #[test]
    fn a_box_that_fills_the_frame_and_other_blocks_are_left_alone() {
        let steps = [
            dissolve(0.5, 0.0, 0.0, 1.0, 0.0),
            Step::new(Block::Blur, [0.02; cutlass_effects::MAX_VALUES]),
        ];
        let whole = [0.0, 0.0, f64::from(W), f64::from(H)];
        assert_eq!(over_box(&steps, whole, W, H), steps.to_vec());
        let small = over_box(&steps, [10.0, 10.0, 30.0, 30.0], W, H);
        assert_eq!(small[1], steps[1], "a blur is not a noise reveal");
        assert!(small[0].values[3] < steps[0].values[3]);
    }

    #[test]
    fn a_placed_picture_gives_its_box_and_a_fill_the_whole_canvas() {
        let picture = CpuBytes::new(10, 20, vec![255; 10 * 20 * 4]).expect("picture");
        // Canvas to picture: the picture's 10 by 20 pixels drawn at 2x
        // from canvas pixel (40, 30).
        let placed = GpuLayer {
            source: GpuSource::Rgba(picture),
            placement: Placement {
                to_picture: Affine([0.5, 0.0, -20.0, 0.0, 0.5, -15.0]).into(),
                ..Placement::canvas(10, 20)
            },
            backdrop: None,
        };
        let found = drawn_box(std::slice::from_ref(&placed), W, H);
        for (got, wanted) in found.iter().zip([40.0, 30.0, 60.0, 70.0]) {
            assert!((got - wanted).abs() < 1e-9, "{found:?}");
        }
        let pixel = CpuBytes::new(1, 1, vec![0, 0, 0, 255]).expect("pixel");
        let whole = [0.0, 0.0, f64::from(W), f64::from(H)];
        assert_eq!(drawn_box(&[placed, GpuLayer::fill(pixel)], W, H), whole);
        assert_eq!(drawn_box(&[], W, H), whole);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use cutlass_effects::{INVERT, MULTIPLY, SOURCE_OVER, package::Located};
    use cutlass_engine::ReaderFactory;
    use cutlass_model::{
        Clip, Draft, MaterialColorConfig, MaterialDraft, MaterialEffect, MaterialPluginEffect,
        MaterialVideoEffect, Micros, Segment, TimeRange, Track, TrackAttribute, TrackType,
    };
    use cutlass_renderer_software::SoftwareDevice;
    use cutlass_storage::ResourceId;

    use crate::frame::{Snapshot, frame};
    use crate::media::OpenClips;

    use super::PackageStore;

    const RED: [u8; 4] = [255, 0, 0, 255];
    const CYAN: [u8; 4] = [0, 255, 255, 255];
    const BLUE: [u8; 4] = [0, 0, 255, 255];

    struct Temp {
        path: PathBuf,
    }

    impl Temp {
        fn new(label: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "cutlass-eval-effect-{label}-{}-{n}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("temp");
            Self { path }
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    struct Store {
        files: BTreeMap<String, Located>,
    }

    impl Store {
        fn new() -> Self {
            Self {
                files: BTreeMap::new(),
            }
        }

        fn publish(&mut self, temp: &Temp, id: &str, bytes: &[u8], size: u64) {
            let path = temp.path.join(id);
            fs::write(&path, bytes).expect("package");
            self.files.insert(
                id.to_owned(),
                Located {
                    path,
                    size,
                    checksum_hex: None,
                },
            );
        }
    }

    impl PackageStore for Store {
        fn locate(&self, id: &ResourceId) -> Result<Located, cutlass_effects::PackageError> {
            self.files.get(id.as_str()).cloned().ok_or_else(|| {
                cutlass_effects::PackageError::Missing {
                    id: id.as_str().to_owned(),
                }
            })
        }
    }

    fn draw(draft: &Draft, store: &Store, time: i64) -> Vec<u8> {
        let mut device = SoftwareDevice::new();
        let media = ReaderFactory::new();
        let mut clips = OpenClips::new();
        frame(
            &Snapshot::with_packages(draft, store),
            Micros(time),
            &mut device,
            &media,
            &mut clips,
            0,
        )
        .expect("frame")
        .rgba
    }

    fn red_draft() -> Draft {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 1;
        draft.canvas_config.height = 1;
        add_color(&mut draft, "color", "0xFFFF0000", 0);
        draft
    }

    fn add_color(draft: &mut Draft, id: &str, packed: &str, render_index: i32) {
        draft.materials.material_colors.push(MaterialColorConfig {
            id: id.into(),
            is_color_clip: true,
            solid_color: packed.to_owned(),
            ..MaterialColorConfig::default()
        });
        let mut segment = Segment::new(id, id, TimeRange::new(0, 1_000_000));
        segment.render_index = render_index;
        draft.tracks[0].segments.push(segment);
    }

    fn add_global(draft: &mut Draft, id: &str, package: &str, render_index: i32, duration: i64) {
        let mut effect = MaterialEffect::new(id);
        effect.effect_id = package.to_owned();
        draft.materials.effects.push(effect);
        let mut segment = Segment::new(id, id, TimeRange::new(0, duration));
        segment.render_index = render_index;
        let mut track = Track::main(id);
        track.kind = TrackType::Effect;
        track.segments.push(segment);
        // A new effect row opens at the top, over what is already there.
        draft.tracks.insert(0, track);
    }

    fn publish_invert(temp: &Temp, store: &mut Store) {
        let len = u64::try_from(b"zzzz".len()).expect("len");
        store.publish(temp, INVERT, b"zzzz", len);
    }

    #[test]
    fn an_effect_segment_inverts_the_picture_below_it() {
        let temp = Temp::new("invert");
        let mut store = Store::new();
        publish_invert(&temp, &mut store);
        let mut draft = red_draft();
        add_global(&mut draft, "fx", INVERT, 11_000, 1_000_000);
        let before = draft.clone();
        assert_eq!(draw(&draft, &store, 0), CYAN);
        assert_eq!(draw(&draft, &store, 1_000_000), [0, 0, 0, 0]);
        assert_eq!(draft, before);

        add_global(&mut draft, "fx2", INVERT, 12_000, 1_000_000);
        assert_eq!(draw(&draft, &store, 0), RED);
    }

    #[test]
    fn a_missing_package_a_hidden_track_and_no_store_leave_the_picture() {
        let temp = Temp::new("miss");
        let mut store = Store::new();
        publish_invert(&temp, &mut store);
        let mut draft = red_draft();
        add_global(&mut draft, "fx", INVERT, 11_000, 500_000);
        assert_eq!(draw(&draft, &store, 500_000), RED);

        let mut hidden = red_draft();
        add_global(&mut hidden, "fx", INVERT, 11_000, 1_000_000);
        hidden.tracks[0].attribute = TrackAttribute(TrackAttribute::HIDE);
        assert_eq!(draw(&hidden, &store, 0), RED);

        let mut invisible = red_draft();
        add_global(&mut invisible, "fx", INVERT, 11_000, 1_000_000);
        invisible.tracks[0].segments[0].visible = false;
        assert_eq!(draw(&invisible, &store, 0), RED);

        let mut missing = red_draft();
        add_global(&mut missing, "fx", INVERT, 11_000, 1_000_000);
        let empty = Store::new();
        let before = missing.clone();
        assert_eq!(draw(&missing, &empty, 0), RED);
        assert_eq!(missing, before);

        let mut device = SoftwareDevice::new();
        let media = ReaderFactory::new();
        let mut clips = OpenClips::new();
        let rgba = frame(
            &Snapshot::new(&missing),
            Micros(0),
            &mut device,
            &media,
            &mut clips,
            0,
        )
        .expect("frame")
        .rgba;
        assert_eq!(rgba, RED);
    }

    #[test]
    fn the_rows_decide_whether_the_effect_sees_the_solid() {
        let temp = Temp::new("order");
        let mut store = Store::new();
        publish_invert(&temp, &mut store);

        // On a row under the solid's, the effect has nothing under it to
        // change, whatever its layer number, and the solid covers it.
        let mut below = red_draft();
        add_global(&mut below, "fx", INVERT, 11_000, 1_000_000);
        let effect = below.tracks.remove(0);
        below.tracks.push(effect);
        assert_eq!(draw(&below, &store, 0), RED);

        // Between two rows it changes the lower and the upper covers it.
        let mut between = red_draft();
        add_global(&mut between, "fx", INVERT, 11_000, 1_000_000);
        add_color(&mut between, "blue", "0xFF0000FF", 0);
        let blue = between.tracks[0].segments.pop().expect("blue");
        let mut row = Track::main("blue");
        row.segments.push(blue);
        between.tracks.insert(0, row);
        assert_eq!(draw(&between, &store, 0), BLUE);
        // Free layer leaves the effect on its row.
        between.config.free_layer = true;
        assert_eq!(draw(&between, &store, 0), BLUE);
    }

    #[test]
    fn a_clip_effect_filters_that_segment_and_a_blend_uses_the_picture_below() {
        let temp = Temp::new("clip");
        let mut store = Store::new();
        let len = u64::try_from(b"zzzz".len()).expect("len");
        store.publish(&temp, INVERT, b"zzzz", len);
        store.publish(&temp, MULTIPLY, b"zzzz", len);

        let mut inverted = red_draft();
        let mut effect = MaterialEffect::new("fx");
        effect.effect_id = INVERT.to_owned();
        inverted.materials.effects.push(effect);
        inverted.tracks[0].segments[0]
            .extra_material_refs
            .push("fx".into());
        let before = inverted.clone();
        assert_eq!(draw(&inverted, &store, 0), CYAN);
        assert_eq!(inverted, before);

        let mut blended = red_draft();
        blended.materials.material_colors[0].solid_color = "0xFF640000".to_owned();
        add_color(&mut blended, "upper", "0xFFC80000", 1);
        let mut multiply = MaterialEffect::new("mul");
        multiply.effect_id = MULTIPLY.to_owned();
        blended.materials.effects.push(multiply);
        blended.tracks[0].segments[1]
            .extra_material_refs
            .push("mul".into());
        assert_eq!(draw(&blended, &store, 0), [78, 0, 0, 255]);
    }

    #[test]
    fn a_keyed_adjust_slider_changes_the_picture_over_the_clip() {
        let store = Store::new();
        let mut draft = red_draft();
        let segment = &mut draft.tracks[0].segments[0];
        let brightness = cutlass_effects::AdjustKey::Brightness.keyframe();
        cutlass_model::put_key(segment, brightness, Micros(0), 0.0);
        cutlass_model::put_key(segment, brightness, Micros(1_000_000), -1.0);
        assert_eq!(draw(&draft, &store, 0), RED);
        let late = draw(&draft, &store, 900_000);
        let middle = draw(&draft, &store, 500_000);
        assert!(
            late[0] < middle[0] && middle[0] < RED[0],
            "{late:?} {middle:?}"
        );
        // The same draft and time give the same frame.
        assert_eq!(draw(&draft, &store, 500_000), middle);
    }

    #[test]
    fn a_keyed_hsl_slider_changes_the_picture_over_the_clip() {
        let store = Store::new();
        let mut draft = red_draft();
        let segment = &mut draft.tracks[0].segments[0];
        let red_lightness = cutlass_effects::hsl_keys(0, 2)[0];
        cutlass_model::put_key(segment, red_lightness, Micros(0), 0.0);
        cutlass_model::put_key(segment, red_lightness, Micros(1_000_000), -1.0);
        assert_eq!(draw(&draft, &store, 0), RED);
        let late = draw(&draft, &store, 900_000);
        assert!(late[0] < RED[0], "{late:?}");
    }

    #[test]
    fn a_blend_on_an_effect_segment_leaves_the_picture() {
        let temp = Temp::new("blend");
        let mut store = Store::new();
        let len = u64::try_from(b"zzzz".len()).expect("len");
        store.publish(&temp, SOURCE_OVER, b"zzzz", len);
        let mut draft = red_draft();
        draft.materials.material_colors[0].solid_color = "0x80FF0000".to_owned();
        add_global(&mut draft, "fx", SOURCE_OVER, 11_000, 1_000_000);
        assert_eq!(draw(&draft, &store, 0), [255, 0, 0, 128]);
    }

    #[test]
    fn a_video_effect_and_a_plugin_use_the_same_stand_in() {
        let temp = Temp::new("kinds");
        let mut store = Store::new();
        publish_invert(&temp, &mut store);

        let mut video = red_draft();
        let effect = MaterialVideoEffect {
            id: "fx".into(),
            effect_id: INVERT.to_owned(),
            ..MaterialVideoEffect::default()
        };
        video.materials.video_effects.push(effect);
        let mut segment = Segment::new("fx", "fx", TimeRange::new(0, 1_000_000));
        segment.render_index = 11_000;
        let mut track = Track::main("fx");
        track.kind = TrackType::Effect;
        track.segments.push(segment);
        video.tracks.insert(0, track);
        assert_eq!(draw(&video, &store, 0), CYAN);

        let mut plugin = red_draft();
        let effect = MaterialPluginEffect {
            id: "fx".into(),
            plugin_id: INVERT.to_owned(),
            ..MaterialPluginEffect::default()
        };
        plugin.materials.plugin_effects.push(effect);
        let mut segment = Segment::new("fx", "fx", TimeRange::new(0, 1_000_000));
        segment.render_index = 11_000;
        let mut track = Track::main("fx");
        track.kind = TrackType::PluginEffect;
        track.segments.push(segment);
        plugin.tracks.insert(0, track);
        assert_eq!(draw(&plugin, &store, 0), CYAN);
    }

    #[test]
    fn a_bad_package_leaves_the_picture_and_a_nested_effect_is_the_child() {
        let temp = Temp::new("nest");
        let mut store = Store::new();
        store.publish(&temp, INVERT, b"zzzz", 1);
        let mut broken = red_draft();
        add_global(&mut broken, "fx", INVERT, 11_000, 1_000_000);
        let before = broken.clone();
        assert_eq!(draw(&broken, &store, 0), RED);
        assert_eq!(broken, before);

        let mut child = red_draft();
        add_global(&mut child, "fx", INVERT, 11_000, 1_000_000);
        let len = u64::try_from(b"zzzz".len()).expect("len");
        store.publish(&temp, INVERT, b"zzzz", len);
        let mut parent = Draft::empty("parent");
        parent.canvas_config.width = 1;
        parent.canvas_config.height = 1;
        parent.materials.drafts.push(MaterialDraft {
            id: "nest".into(),
            draft: Some(Box::new(child)),
            ..MaterialDraft::default()
        });
        let mut segment = Segment::new("compound", "nest", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        parent.tracks[0].segments.push(segment);
        assert_eq!(draw(&parent, &store, 0), CYAN);

        parent.tracks[0].segments[0].clip = Clip {
            alpha: 0.0,
            ..Clip::default()
        };
        assert_eq!(draw(&parent, &store, 0), [0, 0, 0, 0]);
    }

    /// One row of effect clips over an empty draft: `(id, effect, range)`.
    fn recipes(clips: &[(&str, &str, (i64, i64))]) -> Draft {
        let mut draft = Draft::empty("draft");
        let mut row = Track::main("effects");
        row.kind = TrackType::Effect;
        for (id, effect, range) in clips {
            draft.materials.video_effects.push(MaterialVideoEffect {
                id: (*id).into(),
                effect_id: (*effect).to_owned(),
                ..MaterialVideoEffect::default()
            });
            row.segments
                .push(Segment::new(*id, *id, TimeRange::new(range.0, range.1)));
        }
        draft.tracks.push(row);
        draft
    }

    fn named(draft: &Draft, range: (i64, i64)) -> Vec<String> {
        super::recipe_effect_clips(draft, &TimeRange::new(range.0, range.1))
            .iter()
            .map(ToString::to_string)
            .collect()
    }

    #[test]
    fn the_recipe_clips_in_a_range_are_named_and_no_others() {
        let draft = recipes(&[
            ("early", "recipe/vignette", (0, 1_000_000)),
            ("late", "recipe/invert", (1_000_000, 1_000_000)),
            ("unknown", "recipe/no-such-effect", (0, 2_000_000)),
        ]);
        let before = draft.clone();
        assert_eq!(named(&draft, (0, 2_000_000)), ["early", "late"]);
        // A range ends before its end, and a clip before its own.
        assert_eq!(named(&draft, (0, 1_000_000)), ["early"]);
        assert_eq!(named(&draft, (999_999, 1)), ["early"]);
        assert_eq!(named(&draft, (1_000_000, 1)), ["late"]);
        assert!(named(&draft, (2_000_000, 1_000_000)).is_empty());
        // An empty range covers nothing, and an empty draft has nothing.
        assert!(named(&draft, (0, 0)).is_empty());
        assert!(named(&Draft::empty("none"), (0, 1_000_000)).is_empty());
        assert_eq!(draft, before);
    }

    #[test]
    fn a_recipe_clip_no_frame_draws_is_not_named() {
        let whole = (0, 1_000_000);
        let mut draft = recipes(&[("fx", "recipe/vignette", whole)]);
        assert_eq!(named(&draft, whole), ["fx"]);
        draft.tracks[1].segments[0].visible = false;
        assert!(named(&draft, whole).is_empty());
        draft.tracks[1].segments[0].visible = true;
        draft.tracks[1].attribute = TrackAttribute(TrackAttribute::HIDE);
        assert!(named(&draft, whole).is_empty());
        draft.tracks[1].attribute = TrackAttribute::default();
        // Bound to a clip the draft has, it is drawn; to one it lost, not.
        let clip = Segment::new("clip", "missing", TimeRange::new(0, 1_000_000));
        draft.tracks[1].segments[0].bind_to(Some(&clip.id));
        assert!(named(&draft, whole).is_empty());
        draft.tracks[0].segments.push(clip);
        assert_eq!(named(&draft, whole), ["fx"]);
    }

    #[test]
    fn a_compound_in_the_range_names_its_childs_recipe_clips() {
        let mut child = recipes(&[("inner", "recipe/invert", (5_000_000, 1_000_000))]);
        child.id = "child".into();
        let mut parent = recipes(&[("outer", "recipe/vignette", (0, 1_000_000))]);
        parent.materials.drafts.push(MaterialDraft {
            id: "nest".into(),
            draft: Some(Box::new(child)),
            ..MaterialDraft::default()
        });
        let mut compound = Segment::new("compound", "nest", TimeRange::new(1_000_000, 1_000_000));
        compound.source_range = Some(TimeRange::new(0, 1_000_000));
        parent.tracks[0].segments.push(compound);
        assert_eq!(named(&parent, (0, 2_000_000)), ["inner", "outer"]);
        assert_eq!(named(&parent, (0, 1_000_000)), ["outer"]);
        assert_eq!(named(&parent, (1_000_000, 1_000_000)), ["inner"]);
        // A draft nested in itself is not walked for ever.
        let mut looped = parent.clone();
        looped.materials.drafts[0].draft = Some(Box::new(parent.clone()));
        assert_eq!(named(&looped, (0, 1_000_000)), ["outer"]);
    }
}
