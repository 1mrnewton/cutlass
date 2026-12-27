//! A compound segment is the child draft's picture.
//!
//! Parent time is mapped with the engine placement: freeze, then speed,
//! then reverse. That microsecond is where the child is evaluated, on the
//! child's canvas. The parent then places that picture with the compound
//! clip. A crop quad on the compound material is sampled from that picture
//! first. An all-zero quad keeps the child picture. A cycle, a chain past
//! [`MAX_COMPOUND_DEPTH`], one past [`MAX_PLACED_COMPOUNDS`], or a material with
//! no inlined draft contributes no picture. A file path on the material is
//! not opened, and `precompile_combination` does not replace the draft.
//! A flat compound whose child has no camera row of its own is seen by the
//! parent's camera: its clips in 3D keep their depth (see
//! [`cutlass_model::lend_camera`]). A compound put in 3D is one card.
//! A frameless compound is a group instead: its clips are drawn straight
//! onto a canvas the parent's size through the compound's pose (see
//! [`cutlass_model::GroupPose`]), so nothing is cut at its canvas's edge
//! and, in 3D, its clips keep their own depth and turn about its pivot.
//! A multi-camera clip's child is played with only the angle it shows
//! drawn (see [`cutlass_model::played_inside`]).
//! Playback does not read `sub_draft_stack`.

use cutlass_compositor::Device;
use cutlass_effects::PackageStore;
use cutlass_engine::{DisplayQuarter, ReaderFactory, map_timeline, placement_of};
use cutlass_gpu::{Affine, Placement};
use cutlass_model::{Crop, Draft, DraftId, MaterialRef, Micros, Segment, TrackAttribute};
use cutlass_picture::{CpuBytes, Picture, PictureSource, Sample};

use crate::canvas::over_backdrop;
use crate::frame::{EvalError, Fonts, Snapshot, compose, compose_layers};
use crate::gpu::{FrameLayers, GpuBackdrop, GpuLayer, GpuSource};
use crate::media::solid::Placing;
use crate::media::{
    CardPlace, NestKey, OpenClips, PictureTransform, apply_crop, backdrop_for, gpu_cover, gpu_crop,
    place_with, posed_transform,
};

/// Compound drafts above this many ancestors are not drawn.
pub(crate) const MAX_COMPOUND_DEPTH: usize = 32;

/// Compounds placed in one frame, each time counted. A compound that plays
/// the one inside it three times over makes three times the work at every
/// level, so a small file twenty levels deep would never finish a frame.
/// The ones past this are not drawn.
pub(crate) const MAX_PLACED_COMPOUNDS: u32 = 1_000;

/// Compounds one walk of a whole project goes into, or one window of its
/// sound mixes, counted the same way.
pub(crate) const MAX_WALKED_COMPOUNDS: u32 = 20_000;

/// Take one from `left`, or say there is none.
pub(crate) fn take(left: &mut u32) -> bool {
    let any = *left > 0;
    *left = left.saturating_sub(1);
    any
}

pub(crate) struct NestedLayer {
    pub(crate) paint_layer: i32,
    pub(crate) track_index: usize,
    pub(crate) segment_index: usize,
    pub(crate) placed: NestedPicture,
}

pub(crate) struct NestedPicture {
    child: Child,
    canvas_w: u32,
    canvas_h: u32,
    transform: PictureTransform,
    backdrop: crate::canvas::Backdrop,
}

/// The child frame a compound places.
enum Child {
    /// Composed on the CPU, then cropped.
    Cpu(CpuBytes),
    /// Left as layers for the GPU, with the crop still to apply.
    Gpu(FrameLayers, Crop),
}

impl PictureSource for NestedPicture {
    fn sample(&self, _time: Micros) -> Sample {
        let Child::Cpu(bytes) = &self.child else {
            return Sample::Miss;
        };
        let Sample::Ready(Picture::Cpu(placed)) = place_with(
            self.canvas_w,
            self.canvas_h,
            bytes.clone(),
            self.transform,
            DisplayQuarter::Zero,
        ) else {
            return Sample::Miss;
        };
        let sharp = matches!(self.backdrop, crate::canvas::Backdrop::Blur(_)).then_some(bytes);
        Sample::Ready(Picture::Cpu(over_backdrop(placed, sharp, &self.backdrop)))
    }
}

impl NestedPicture {
    /// See [`crate::media::depth_row`]: the child frame as cropped.
    pub(crate) fn depth_row(&self) -> Option<[f64; 3]> {
        let card = self.card()?;
        crate::media::depth_row(card.transform, card.picture, (self.canvas_w, self.canvas_h))
    }

    /// Where the compound is drawn, and the size of its child frame there.
    pub(crate) fn card(&self) -> Option<CardPlace> {
        let picture = match &self.child {
            Child::Cpu(bytes) => (bytes.width(), bytes.height()),
            Child::Gpu(layers, crop) => gpu_crop(*crop, 1.0, (layers.width, layers.height))?.1,
        };
        Some(CardPlace {
            transform: self.transform,
            picture,
        })
    }

    /// The compound as GPU layers: a color or image backdrop, if any, then
    /// the child frame placed like a picture, over a blurred copy of it when
    /// the backdrop is a blur. `None` for a child composed on the CPU, which
    /// the caller samples instead.
    pub(crate) fn gpu(&self) -> Option<Vec<GpuLayer>> {
        let Child::Gpu(layers, crop) = &self.child else {
            return None;
        };
        let size = (layers.width, layers.height);
        let source = GpuSource::Nested(Box::new(layers.clone()));
        let (to_oriented, picture) = gpu_crop(*crop, 1.0, size)?;
        let placing = Placing::of(self.transform, picture, (self.canvas_w, self.canvas_h))?;
        let placement = Placement {
            to_picture: placing.to_picture(),
            picture,
            to_oriented,
            oriented: size,
            to_texture: Affine::IDENTITY,
            opacity: f64::from(self.transform.opacity()) / 255.0,
        };
        let canvas = (self.canvas_w, self.canvas_h);
        let mut layers = Vec::new();
        let mut backdrop = None;
        match &self.backdrop {
            crate::canvas::Backdrop::None => {}
            crate::canvas::Backdrop::Color(pixel) => {
                layers.push(GpuLayer::fill(CpuBytes::new(1, 1, pixel.to_vec()).ok()?));
            }
            // The CPU draws an image of another size as no backdrop.
            crate::canvas::Backdrop::Image(image) => {
                if (image.width(), image.height()) == canvas {
                    layers.push(GpuLayer::canvas(image.clone()));
                }
            }
            crate::canvas::Backdrop::Blur(radius) => {
                backdrop = Some(GpuBackdrop {
                    cover: Placement {
                        to_picture: gpu_cover(picture, canvas)?.into(),
                        opacity: 1.0,
                        ..placement
                    },
                    radius: *radius,
                });
            }
        }
        layers.extend(placing.layers(GpuLayer {
            source,
            placement,
            backdrop,
        }));
        Some(layers)
    }
}

pub(crate) struct NestPass<'a, D: Device> {
    pub(crate) media: &'a ReaderFactory,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) time: Micros,
    pub(crate) fonts: &'a dyn Fonts,
    pub(crate) packages: &'a dyn PackageStore,
    pub(crate) device: &'a mut D,
    pub(crate) clips: &'a mut OpenClips,
    pub(crate) revision: u64,
    pub(crate) ancestors: &'a [DraftId],
    /// Leave each child as GPU layers instead of composing it.
    pub(crate) gpu: bool,
}

pub(crate) fn nest_layers<D: Device>(
    draft: &Draft,
    pass: &mut NestPass<'_, D>,
) -> Result<Vec<NestedLayer>, EvalError<D::Error>> {
    let painted = crate::media::painted(draft, pass.time, (pass.width, pass.height));
    let mut layers = Vec::new();
    for (track_index, track) in draft.tracks.iter().enumerate() {
        if track.attribute.contains(TrackAttribute::HIDE) {
            continue;
        }
        for (segment_index, segment) in track.segments.iter().enumerate() {
            if !segment.visible || segment.source_range.is_none() {
                continue;
            }
            if !covers(
                segment.target.start.0,
                segment.target.duration.0,
                pass.time.0,
            ) {
                continue;
            }
            let Some(placed) = place_child(draft, segment, pass.time, pass, pass.gpu)? else {
                continue;
            };
            layers.push(NestedLayer {
                paint_layer: painted.at(track_index, segment_index),
                track_index,
                segment_index,
                placed,
            });
        }
    }
    Ok(layers)
}

/// The compound picture at `time`, placed on the parent canvas.
///
/// `time` must fall inside the segment. A segment that is not a compound,
/// a skipped child, or a child that does not draw returns nothing.
pub(crate) fn picture_at<D: Device>(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    pass: &mut NestPass<'_, D>,
) -> Result<Option<CpuBytes>, EvalError<D::Error>> {
    let Some(placed) = place_child(draft, segment, time, pass, false)? else {
        return Ok(None);
    };
    match placed.sample(time) {
        Sample::Ready(Picture::Cpu(bytes)) => Ok(Some(bytes)),
        Sample::Ready(Picture::Platform(_)) | Sample::Miss => Ok(None),
    }
}

/// The compound at `time` as GPU layers, its child left undrawn, or its
/// picture when the GPU does not place it. Otherwise as [`picture_at`].
pub(crate) fn side_at<D: Device>(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    pass: &mut NestPass<'_, D>,
) -> Result<Option<Vec<GpuLayer>>, EvalError<D::Error>> {
    let Some(placed) = place_child(draft, segment, time, pass, true)? else {
        return Ok(None);
    };
    if let Some(layers) = placed.gpu() {
        return Ok(Some(layers));
    }
    let picture = picture_at(draft, segment, time, pass)?;
    Ok(picture.map(|picture| vec![GpuLayer::canvas(picture)]))
}

/// Where [`side_at`] puts the compound `segment` at `time`: its card, from
/// its child's canvas and its crop. `None` for a frameless one, which has
/// none.
pub(crate) fn card_at(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    canvas: (u32, u32),
) -> Option<CardPlace> {
    let Some(MaterialRef::Draft(material)) = draft.materials.get(segment.material_id.as_str())
    else {
        return None;
    };
    if segment.frameless {
        return None;
    }
    let child = &material.draft.as_deref()?.canvas_config;
    let size = (
        u32::try_from(child.width).ok()?,
        u32::try_from(child.height).ok()?,
    );
    let (clip, uniform) = cutlass_model::animated_at(draft, segment, time)?;
    Some(CardPlace {
        transform: posed_transform(draft, time, &clip, &uniform, canvas.0, canvas.1)?,
        picture: gpu_crop(material.crop, 1.0, size)?.1,
    })
}

fn place_child<D: Device>(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    pass: &mut NestPass<'_, D>,
    gpu: bool,
) -> Result<Option<NestedPicture>, EvalError<D::Error>> {
    if !segment.visible || segment.source_range.is_none() {
        return Ok(None);
    }
    if !covers(segment.target.start.0, segment.target.duration.0, time.0) {
        return Ok(None);
    }
    let Some(MaterialRef::Draft(material)) = draft.materials.get(segment.material_id.as_str())
    else {
        return Ok(None);
    };
    let crop = material.crop;
    let Some(child) = pass.clips.played(material, segment) else {
        return Ok(None);
    };
    let child = &*child;
    if skips_child(draft, child, pass.ancestors) {
        return Ok(None);
    }
    let Some((clip, uniform)) = cutlass_model::animated_at(draft, segment, time) else {
        return Ok(None);
    };
    let Some(transform) = posed_transform(draft, time, &clip, &uniform, pass.width, pass.height)
    else {
        return Ok(None);
    };
    if transform.omitted() {
        return Ok(None);
    }
    let Ok(map) = placement_of(draft, segment) else {
        return Ok(None);
    };
    let Ok(mapped) = map_timeline(&map, time) else {
        return Ok(None);
    };
    if !pass.clips.place_compound() {
        return Ok(None);
    }
    let key = NestKey::of(draft, material, segment);
    if segment.frameless {
        return grouped(
            draft,
            (segment, &key),
            child,
            (time, mapped),
            transform,
            pass,
            gpu,
        );
    }
    // A flat compound is a group of the parent's layers: its clips in 3D
    // keep their depth under the parent's camera, unless it has its own.
    // Put in 3D itself, it is one card the camera sees.
    let lent = if segment.clip.space.on {
        None
    } else {
        cutlass_model::lend_camera(draft, time, child, mapped)
    };
    let child = lent.as_ref().unwrap_or(child);
    let backdrop = backdrop_for(
        draft,
        segment,
        pass.media,
        pass.clips,
        pass.width,
        pass.height,
        time,
    );
    let child = if gpu {
        let Some(layers) = child_layers(draft, child, &key, mapped, pass)? else {
            return Ok(None);
        };
        Child::Gpu(layers, crop)
    } else {
        let Some(rendered) = child_frame(draft, child, &key, mapped, pass)? else {
            return Ok(None);
        };
        let Ok(bytes) = CpuBytes::new(rendered.extent.width, rendered.extent.height, rendered.rgba)
        else {
            return Ok(None);
        };
        Child::Cpu(apply_crop(bytes, crop, 1.0))
    };
    Ok(Some(NestedPicture {
        child,
        canvas_w: pass.width,
        canvas_h: pass.height,
        transform,
        backdrop,
    }))
}

/// A frameless compound: its child drawn on a canvas the parent's size
/// with every clip placed through the compound's pose and seen by the
/// parent's camera, then laid on the parent as it is, at the compound's
/// opacity. The child's own camera rows, canvas colour and size, and the
/// compound's crop and canvas backdrop are not used.
fn grouped<D: Device>(
    draft: &Draft,
    (segment, key): (&Segment, &NestKey),
    child: &Draft,
    (time, mapped): (Micros, Micros),
    transform: PictureTransform,
    pass: &mut NestPass<'_, D>,
    gpu: bool,
) -> Result<Option<NestedPicture>, EvalError<D::Error>> {
    let canvas = (pass.width, pass.height);
    let (Some(pose), Ok(width), Ok(height)) = (
        transform.group_pose(canvas, segment.clip.space.on),
        i32::try_from(pass.width),
        i32::try_from(pass.height),
    ) else {
        return Ok(None);
    };
    let mut group = child.clone();
    group
        .tracks
        .retain(|track| track.kind != cutlass_model::TrackType::Camera);
    if let Some(lent) = cutlass_model::lend_camera(draft, time, &group, mapped) {
        group = lent;
    }
    group.canvas_config.width = width;
    group.canvas_config.height = height;
    group.canvas_config.background = None;
    group.group_pose = Some(pose);
    let child = if gpu {
        let Some(layers) = child_layers(draft, &group, key, mapped, pass)? else {
            return Ok(None);
        };
        Child::Gpu(layers, Crop::default())
    } else {
        let Some(rendered) = child_frame(draft, &group, key, mapped, pass)? else {
            return Ok(None);
        };
        let Ok(bytes) = CpuBytes::new(rendered.extent.width, rendered.extent.height, rendered.rgba)
        else {
            return Ok(None);
        };
        Child::Cpu(bytes)
    };
    Ok(Some(NestedPicture {
        child,
        canvas_w: pass.width,
        canvas_h: pass.height,
        transform: PictureTransform::plain(transform.opacity()),
        backdrop: crate::canvas::Backdrop::None,
    }))
}

fn child_frame<D: Device>(
    draft: &Draft,
    child: &Draft,
    key: &NestKey,
    time: Micros,
    pass: &mut NestPass<'_, D>,
) -> Result<Option<crate::Frame>, EvalError<D::Error>> {
    let child_clips = pass.clips.child(key);
    // This frame is drawn at the child's own size, however it is shown.
    child_clips.set_shown_scale(1.0);
    let chain = descend(pass.ancestors, &draft.id);
    match compose(
        &Snapshot::with_fonts_and_packages(child, pass.fonts, pass.packages),
        time,
        pass.device,
        pass.media,
        child_clips,
        pass.revision,
        &chain,
    ) {
        Ok(frame) => Ok(Some(frame)),
        Err(EvalError::Canvas) => Ok(None),
        Err(error) => Err(error),
    }
}

/// The child draft at `time` as GPU layers, or its CPU frame when it needs one.
fn child_layers<D: Device>(
    draft: &Draft,
    child: &Draft,
    key: &NestKey,
    time: Micros,
    pass: &mut NestPass<'_, D>,
) -> Result<Option<FrameLayers>, EvalError<D::Error>> {
    let Some(size) = crate::frame::canvas_extent(child) else {
        return Ok(None);
    };
    let canvas = (pass.width, pass.height);
    let shown = pass.clips.shown_scale_in(canvas, (size.width, size.height));
    let child_clips = pass.clips.child(key);
    child_clips.set_shown_scale(shown);
    let chain = descend(pass.ancestors, &draft.id);
    match compose_layers(
        &Snapshot::with_fonts_and_packages(child, pass.fonts, pass.packages),
        time,
        pass.device,
        pass.media,
        child_clips,
        pass.revision,
        &chain,
    ) {
        Ok(composed) => Ok(Some(composed)),
        Err(EvalError::Canvas) => Ok(None),
        Err(error) => Err(error),
    }
}

pub(crate) fn skips_child(draft: &Draft, child: &Draft, ancestors: &[DraftId]) -> bool {
    ancestors.len() >= MAX_COMPOUND_DEPTH
        || child.id == draft.id
        || ancestors.iter().any(|id| id == &child.id)
}

pub(crate) fn descend(ancestors: &[DraftId], here: &DraftId) -> Vec<DraftId> {
    let mut chain = Vec::with_capacity(ancestors.len().saturating_add(1));
    chain.extend_from_slice(ancestors);
    chain.push(here.clone());
    chain
}

fn covers(start: i64, duration: i64, time: i64) -> bool {
    let Some(end) = start.checked_add(duration) else {
        return false;
    };
    time >= start && time < end
}

#[cfg(test)]
mod flatten_tests;

#[cfg(test)]
mod frameless_tests;

#[cfg(test)]
mod multicam_tests;

#[cfg(test)]
pub(crate) mod tests {
    use cutlass_engine::ReaderFactory;
    use cutlass_model::{
        Crop, Draft, DraftId, MaterialColorConfig, MaterialDraft, Micros, Segment, TimeRange,
        TrackAttribute,
    };
    use cutlass_renderer_software::SoftwareDevice;

    use super::*;
    use crate::frame::{Snapshot, frame};
    use crate::media::OpenClips;

    fn pixels(draft: &Draft, time: i64) -> Vec<u8> {
        let mut device = SoftwareDevice::new();
        let media = ReaderFactory::new();
        let mut clips = OpenClips::new();
        frame(
            &Snapshot::new(draft),
            Micros(time),
            &mut device,
            &media,
            &mut clips,
            0,
        )
        .expect("frame")
        .rgba
    }

    fn painted(id: &str, spans: &[(&str, i64, i64)]) -> Draft {
        let mut draft = Draft::empty(id);
        draft.canvas_config.width = 1;
        draft.canvas_config.height = 1;
        for (index, (color, start, duration)) in spans.iter().enumerate() {
            let material = format!("color-{index}");
            draft.materials.material_colors.push(MaterialColorConfig {
                id: material.clone().into(),
                is_color_clip: true,
                solid_color: (*color).to_owned(),
                ..MaterialColorConfig::default()
            });
            draft.tracks[0].segments.push(Segment::new(
                format!("segment-{index}"),
                material,
                TimeRange::new(*start, *duration),
            ));
        }
        draft
    }

    fn compound(id: &str, child: Draft, source: TimeRange, target: TimeRange) -> Draft {
        let mut draft = Draft::empty(id);
        draft.canvas_config.width = 1;
        draft.canvas_config.height = 1;
        draft.materials.drafts.push(MaterialDraft {
            id: "nest".into(),
            draft: Some(Box::new(child)),
            ..MaterialDraft::default()
        });
        let mut segment = Segment::new("compound", "nest", target);
        segment.source_range = Some(source);
        segment.render_index = 1;
        draft.tracks[0].segments.push(segment);
        draft
    }

    fn solid(draft: &mut Draft, color: &str) {
        draft.materials.material_colors.push(MaterialColorConfig {
            id: "solid".into(),
            is_color_clip: true,
            solid_color: color.to_owned(),
            ..MaterialColorConfig::default()
        });
        draft.tracks[0]
            .segments
            .push(Segment::new("solid", "solid", TimeRange::new(0, 2_000)));
    }

    /// A 32 by 32 draft with a red 12 px square in 3D at depth `z` on a
    /// sticker row.
    fn square_in_3d(id: &str, z: f64) -> Draft {
        let mut draft = Draft::empty(id);
        draft.canvas_config.width = 32;
        draft.canvas_config.height = 32;
        let mut square = cutlass_model::MaterialShape::preset(
            "sq".into(),
            cutlass_model::ShapeKind::Rectangle,
            12.0,
            12.0,
        );
        square.color = "#ff0000".to_owned();
        draft.materials.shapes.push(square);
        let mut row = cutlass_model::Track::main("stickers");
        row.kind = cutlass_model::TrackType::Sticker;
        let mut segment = Segment::new("shape", "sq", TimeRange::new(0, 1_000_000));
        segment.clip.space.on = true;
        segment.clip.space.z = z;
        row.segments.push(segment);
        draft.tracks.push(row);
        draft
    }

    #[test]
    fn a_flat_compound_keeps_its_clips_depth_under_the_parents_camera() {
        let child = square_in_3d("child", -1.0);
        let mut parent = compound(
            "parent",
            child.clone(),
            TimeRange::new(0, 1_000_000),
            TimeRange::new(0, 1_000_000),
        );
        parent.canvas_config.width = 32;
        parent.canvas_config.height = 32;
        let still = pixels(&parent, 500_000);
        // A camera moved right and in on the parent.
        let mut row = cutlass_model::Track::main("cameras");
        row.kind = cutlass_model::TrackType::Camera;
        let mut camera = Segment::new("cam", "cam", TimeRange::new(0, 1_000_000));
        camera.clip.space.on = true;
        camera.clip.space.z = -0.8;
        camera.clip.transform.x = 0.4;
        row.segments.push(camera);
        parent.tracks.insert(0, row);
        parent
            .materials
            .cameras
            .push(cutlass_model::MaterialCamera {
                id: "cam".into(),
                ..cutlass_model::MaterialCamera::default()
            });
        let seen = pixels(&parent, 500_000);
        assert_ne!(seen, still, "the camera moves what the compound shows");
        // Just as the child drawn through that camera itself.
        let through =
            cutlass_model::lend_camera(&parent, Micros(500_000), &child, Micros(500_000)).unwrap();
        assert_eq!(seen, pixels(&through, 500_000));
        // Put in 3D, the compound is one card: its picture, flat, moved
        // by the camera as a card on the canvas plane, without the
        // square's own parallax.
        let mut card = parent.clone();
        card.tracks[1].segments[0].clip.space.on = true;
        assert_ne!(pixels(&card, 500_000), seen);
        // A child with a camera row of its own keeps seeing through it.
        let mut own = child.clone();
        own.tracks.insert(0, parent.tracks[0].clone());
        own.tracks[0].segments[0].clip.transform.x = 0.0;
        own.tracks[0].segments[0].clip.space.z = 0.0;
        own.materials
            .cameras
            .push(parent.materials.cameras[0].clone());
        let mut keeps = parent.clone();
        assert!(matches!(
            keeps.materials.get("nest"),
            Some(MaterialRef::Draft(_))
        ));
        keeps.materials.drafts[0].draft = Some(Box::new(own));
        assert_eq!(pixels(&keeps, 500_000), still);
    }

    #[test]
    fn a_group_on_a_coloured_canvas_shows_what_is_under_it() {
        use cutlass_session::{Request, Session};

        let mut draft = Draft::empty("d");
        draft.canvas_config.width = 32;
        draft.canvas_config.height = 32;
        let mut session = Session::open(draft);
        let shape = |id: &str, size: f64, color: &str| {
            [
                Request::AddShape {
                    track_id: format!("row-{id}").as_str().into(),
                    segment_id: id.into(),
                    material_id: format!("{id}-shape").as_str().into(),
                    start: Micros(0),
                    duration: Micros(1_000_000),
                    kind: cutlass_model::ShapeKind::Rectangle,
                },
                Request::SetShapeSize {
                    segment_id: id.into(),
                    width: size,
                    height: size,
                },
                Request::SetShapeFill {
                    segment_id: id.into(),
                    color: color.to_owned(),
                    opacity: 1.0,
                },
            ]
        };
        let mut edit = vec![Request::SetCanvasBackground {
            color: "#00ff00".to_owned(),
        }];
        edit.extend(shape("under", 24.0, "#0000ff"));
        edit.extend(shape("over", 8.0, "#ff0000"));
        session.apply(0, &edit).unwrap();
        let apart = pixels(session.draft(), 0);
        session
            .apply(
                1,
                &[Request::CreateCompound {
                    segment_ids: vec!["over".into()],
                    segment_id: "group".into(),
                    material_id: "group-draft".into(),
                }],
            )
            .unwrap();
        let grouped = pixels(session.draft(), 0);
        let at = |pixels: &[u8], x: usize, y: usize| {
            <[u8; 4]>::try_from(&pixels[(y * 32 + x) * 4..][..4]).unwrap()
        };
        assert_eq!(at(&grouped, 16, 16), [255, 0, 0, 255], "the grouped shape");
        assert_eq!(at(&grouped, 7, 7), [0, 0, 255, 255], "the shape under it");
        assert_eq!(at(&grouped, 1, 1), [0, 255, 0, 255], "the canvas");
        assert_eq!(grouped, apart);
    }

    #[test]
    fn a_nested_draft_is_the_child_picture() {
        let child = painted("child", &[("0xFFFF0000", 0, 1_000)]);
        let draft = compound(
            "parent",
            child,
            TimeRange::new(0, 1_000),
            TimeRange::new(0, 1_000),
        );
        let before = draft.clone();
        let mut faded = compound(
            "parent",
            painted("child", &[("0xFFC80000", 0, 1_000)]),
            TimeRange::new(0, 1_000),
            TimeRange::new(0, 1_000),
        );
        faded.tracks[0].segments[0].clip.alpha = 0.5;
        assert_eq!(pixels(&draft, 0), vec![255, 0, 0, 255]);
        assert_eq!(pixels(&faded, 0), vec![100, 0, 0, 128]);
        assert_eq!(draft, before);

        let offset = compound(
            "parent",
            painted(
                "child",
                &[("0xFFFF0000", 0, 1_000), ("0xFF0000FF", 1_000, 1_000)],
            ),
            TimeRange::new(1_000, 1_000),
            TimeRange::new(0, 1_000),
        );
        assert_eq!(pixels(&offset, 0), vec![0, 0, 255, 255]);

        let inner = painted("inner", &[("0xFFFF0000", 0, 1_000)]);
        let mid = compound(
            "mid",
            inner,
            TimeRange::new(0, 1_000),
            TimeRange::new(0, 1_000),
        );
        let outer = compound(
            "outer",
            mid,
            TimeRange::new(0, 1_000),
            TimeRange::new(0, 1_000),
        );
        assert_eq!(pixels(&outer, 0), vec![255, 0, 0, 255]);
    }

    #[test]
    fn speed_and_reverse_choose_the_child_time() {
        let child = painted(
            "child",
            &[("0xFFFF0000", 0, 1_000), ("0xFF0000FF", 1_000, 1_000)],
        );
        let mut draft = compound(
            "parent",
            child,
            TimeRange::new(0, 2_000),
            TimeRange::new(0, 1_000),
        );
        draft.tracks[0].segments[0].speed = 2.0;
        assert_eq!(pixels(&draft, 0), vec![255, 0, 0, 255]);
        assert_eq!(pixels(&draft, 500), vec![0, 0, 255, 255]);

        let mut reversed = compound(
            "parent",
            painted("child", &[("0xFFFF0000", 0, 500), ("0xFF0000FF", 500, 500)]),
            TimeRange::new(0, 1_000),
            TimeRange::new(0, 1_000),
        );
        reversed.tracks[0].segments[0].reverse = true;
        assert_eq!(pixels(&reversed, 0), vec![0, 0, 255, 255]);
        assert_eq!(pixels(&reversed, 999), vec![255, 0, 0, 255]);
    }

    #[test]
    fn a_crop_on_the_compound_keeps_the_middle() {
        let mut child = Draft::empty("child");
        child.canvas_config.width = 4;
        child.canvas_config.height = 4;
        child.materials.material_colors.push(MaterialColorConfig {
            id: "solid".into(),
            is_color_clip: true,
            solid_color: "0xFFFF0000".to_owned(),
            ..MaterialColorConfig::default()
        });
        child.tracks[0]
            .segments
            .push(Segment::new("solid", "solid", TimeRange::new(0, 1_000)));
        let mut draft = compound(
            "parent",
            child,
            TimeRange::new(0, 1_000),
            TimeRange::new(0, 1_000),
        );
        draft.canvas_config.width = 4;
        draft.canvas_config.height = 4;
        let full = pixels(&draft, 0);
        assert_eq!(&full[0..4], &[255, 0, 0, 255]);
        // The middle two columns, 2x4, fit the 4x4 canvas as 2x4 again.
        draft.materials.drafts[0].crop = Crop {
            upper_left_x: 0.25,
            upper_left_y: 0.0,
            upper_right_x: 0.75,
            upper_right_y: 0.0,
            lower_left_x: 0.25,
            lower_left_y: 1.0,
            lower_right_x: 0.75,
            lower_right_y: 1.0,
        };
        let cropped = pixels(&draft, 0);
        assert_eq!(&cropped[0..4], &[0, 0, 0, 0]);
        assert_eq!(&cropped[4..8], &[255, 0, 0, 255]);
        assert_eq!(&cropped[8..12], &[255, 0, 0, 255]);
        assert_eq!(&cropped[12..16], &[0, 0, 0, 0]);
    }

    #[test]
    fn a_cycle_a_missing_draft_and_a_bad_child_leave_the_other_layers() {
        let cycle = compound(
            "parent",
            painted("parent", &[("0xFF00FF00", 0, 1_000)]),
            TimeRange::new(0, 1_000),
            TimeRange::new(0, 1_000),
        );
        assert_eq!(pixels(&cycle, 0), vec![0, 0, 0, 0]);

        let mut unmapped = compound(
            "parent",
            painted("child", &[("0xFF00FF00", 0, 1_000)]),
            TimeRange::new(0, 1_000),
            TimeRange::new(0, 1_000),
        );
        unmapped.tracks[0].segments[0].source_range = None;
        assert_eq!(pixels(&unmapped, 0), vec![0, 0, 0, 0]);

        let back = compound(
            "mid",
            painted("outer", &[("0xFF00FF00", 0, 1_000)]),
            TimeRange::new(0, 1_000),
            TimeRange::new(0, 1_000),
        );
        let mut outer = compound(
            "outer",
            back,
            TimeRange::new(0, 1_000),
            TimeRange::new(0, 1_000),
        );
        solid(&mut outer, "0xFF0000FF");
        assert_eq!(pixels(&outer, 0), vec![0, 0, 255, 255]);

        let mut path = Draft::empty("parent");
        path.canvas_config.width = 1;
        path.canvas_config.height = 1;
        path.materials.drafts.push(MaterialDraft {
            id: "nest".into(),
            draft_file_path: "missing.json".into(),
            ..MaterialDraft::default()
        });
        let mut segment = Segment::new("compound", "nest", TimeRange::new(0, 1_000));
        segment.source_range = Some(TimeRange::new(0, 1_000));
        path.tracks[0].segments.push(segment);
        assert_eq!(pixels(&path, 0), vec![0, 0, 0, 0]);

        let mut hidden = compound(
            "parent",
            painted("child", &[("0xFFFF0000", 0, 1_000)]),
            TimeRange::new(0, 1_000),
            TimeRange::new(0, 1_000),
        );
        hidden.tracks[0].attribute = TrackAttribute(TrackAttribute::HIDE);
        assert_eq!(pixels(&hidden, 0), vec![0, 0, 0, 0]);

        let mut stalled = compound(
            "parent",
            painted("child", &[("0xFFFF0000", 0, 1_000)]),
            TimeRange::new(0, 1_000),
            TimeRange::new(0, 1_000),
        );
        stalled.tracks[0].segments[0].speed = 0.0;
        solid(&mut stalled, "0xFF0000FF");
        assert_eq!(pixels(&stalled, 0), vec![0, 0, 255, 255]);

        let mut broken = painted("child", &[("0xFFFF0000", 0, 1_000)]);
        broken.canvas_config.width = -1;
        let mut parent = compound(
            "parent",
            broken,
            TimeRange::new(0, 1_000),
            TimeRange::new(0, 1_000),
        );
        solid(&mut parent, "0xFF0000FF");
        assert_eq!(pixels(&parent, 0), vec![0, 0, 255, 255]);
    }

    /// `levels` compounds, each playing the one inside it three times over
    /// at once, with a red clip at the bottom: 3 to the power of `levels`
    /// pictures of it.
    pub(crate) fn thrice(levels: usize) -> Draft {
        let mut draft = painted("bottom", &[("0xFFFF0000", 0, 1_000)]);
        for level in 0..levels {
            let mut outer = compound(
                &format!("level-{level}"),
                draft,
                TimeRange::new(0, 1_000),
                TimeRange::new(0, 1_000),
            );
            let clip = outer.tracks[0].segments[0].clone();
            for copy in 1..3 {
                let mut again = clip.clone();
                again.id = format!("compound-{copy}").into();
                outer.tracks[0].segments.push(again);
            }
            draft = outer;
        }
        draft
    }

    #[test]
    fn compounds_played_over_and_over_inside_each_other_still_draw() {
        assert_eq!(pixels(&thrice(5), 0), vec![255, 0, 0, 255]);
        // Drawn in full, 20 levels are 3.4 billion pictures. The first few
        // reach the bottom, and each frame starts the count again.
        let deep = thrice(20);
        let mut device = SoftwareDevice::new();
        let media = ReaderFactory::new();
        let mut clips = OpenClips::new();
        for time in 0..3 {
            let drawn = frame(
                &Snapshot::new(&deep),
                Micros(time),
                &mut device,
                &media,
                &mut clips,
                0,
            )
            .expect("frame");
            assert_eq!(drawn.rgba, vec![255, 0, 0, 255], "{time}");
        }
    }

    #[test]
    fn a_chain_past_the_depth_limit_is_not_drawn() {
        let draft = compound(
            "parent",
            painted("child", &[("0xFFFF0000", 0, 1_000)]),
            TimeRange::new(0, 1_000),
            TimeRange::new(0, 1_000),
        );
        let deep: Vec<DraftId> = (0..MAX_COMPOUND_DEPTH)
            .map(|index| DraftId::new(format!("above-{index}")))
            .collect();
        assert!(layers(&draft, &deep).is_empty());
        let under: Vec<DraftId> = (0..MAX_COMPOUND_DEPTH - 1)
            .map(|index| DraftId::new(format!("above-{index}")))
            .collect();
        assert_eq!(layers(&draft, &under).len(), 1);
    }

    fn layers(draft: &Draft, ancestors: &[DraftId]) -> Vec<NestedLayer> {
        let mut device = SoftwareDevice::new();
        let media = ReaderFactory::new();
        let mut clips = OpenClips::new();
        let fonts = crate::frame::NoFonts;
        let packages = cutlass_effects::MissingPackages;
        let mut pass = NestPass {
            media: &media,
            width: 1,
            height: 1,
            time: Micros(0),
            fonts: &fonts,
            packages: &packages,
            device: &mut device,
            clips: &mut clips,
            revision: 0,
            ancestors,
            gpu: false,
        };
        nest_layers(draft, &mut pass).expect("layers")
    }
}
