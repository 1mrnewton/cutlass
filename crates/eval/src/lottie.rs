//! Lottie stickers: a video material whose file is a `.json` animation.
//!
//! The clip's own time comes from the segment's playback map, as a movie's
//! does, so speed, reverse and freeze apply; the animation plays round and
//! round for as long as the clip lasts, as an animated GIF does. The frame
//! is drawn at the animation's own size (at most [`MAX_RASTER_EDGE`] on its
//! longer edge), fitted and placed with the clip like any picture. The GPU
//! path hands the frame's geometry to the renderer; the CPU path draws it
//! with `cutlass-lottie`'s rasterizer, which the GPU matches. A file that
//! does not read or parse leaves the clip off the frame.

use std::cell::OnceCell;
use std::collections::HashMap;
use std::sync::Arc;

use cutlass_engine::DisplayQuarter;
use cutlass_gpu::{Affine, Placement};
use cutlass_lottie::{Scene, is_lottie_path, rasterize};
use cutlass_model::{Draft, MaterialRef, Micros, SegmentId, TrackAttribute};
use cutlass_picture::{CpuBytes, PictureSource, Sample};

use crate::gpu::{GpuLayer, GpuSource};
use crate::media::solid::Placing;
use crate::media::{KeptShape, OpenClips, PictureTransform, place_with, posed_transform};

/// The longest edge a Lottie frame is drawn at.
pub(crate) const MAX_RASTER_EDGE: f64 = 2_048.0;
/// Above this many sample-edge tests the frame is drawn on the CPU, which
/// walks edges once per row instead of once per pixel.
const MAX_GPU_COST: u64 = 1 << 31;

/// Above this many pixels of canvases for the groups of one frame, half a
/// gigabyte, the frame is drawn on the CPU too: the GPU holds them all at
/// once, and the CPU one inside another, each no larger than its group.
const MAX_GPU_CANVAS_PIXELS: u64 = 1 << 27;

pub(crate) struct LottieLayer {
    pub(crate) paint_layer: i32,
    pub(crate) track_index: usize,
    pub(crate) segment_index: usize,
    pub(crate) placed: PlacedLottie,
}

pub(crate) struct PlacedLottie {
    scene: Arc<Scene>,
    width: u32,
    height: u32,
    transform: PictureTransform,
    raster: OnceCell<Option<CpuBytes>>,
    /// Drawn before, as a shape is: the GPU takes the picture rather than
    /// drawing the geometry again.
    kept: bool,
}

impl PlacedLottie {
    fn raster(&self) -> Option<&CpuBytes> {
        self.raster
            .get_or_init(|| {
                CpuBytes::new(self.scene.width, self.scene.height, rasterize(&self.scene)).ok()
            })
            .as_ref()
    }

    /// See [`crate::media::depth_row`].
    pub(crate) fn depth_row(&self) -> Option<[f64; 3]> {
        let size = (self.scene.width, self.scene.height);
        crate::media::depth_row(self.transform, size, (self.width, self.height))
    }

    /// The frame as one vector layer, placed as [`PictureSource::sample`]
    /// places the raster. `None` when the frame costs the GPU too much.
    pub(crate) fn gpu(&self) -> Option<Vec<GpuLayer>> {
        let size = (self.scene.width, self.scene.height);
        let placing = Placing::of(self.transform, size, (self.width, self.height))?;
        // A solid's faces each take a part of the picture, so it is drawn
        // first.
        let kept = if self.kept || matches!(placing, Placing::Solid(_)) {
            Some(self.raster()?.clone())
        } else {
            None
        };
        if kept.is_none()
            && (self.scene.gpu_cost() > MAX_GPU_COST
                || self.scene.gpu_canvas_pixels() > MAX_GPU_CANVAS_PIXELS)
        {
            return None;
        }
        let placement = Placement {
            to_picture: placing.to_picture(),
            picture: size,
            to_oriented: Affine::IDENTITY,
            oriented: size,
            to_texture: Affine::IDENTITY,
            opacity: f64::from(self.transform.opacity()) / 255.0,
        };
        Some(placing.layers(GpuLayer {
            source: kept.map_or_else(
                || GpuSource::Vector(Arc::clone(&self.scene)),
                GpuSource::Rgba,
            ),
            placement,
            backdrop: None,
        }))
    }
}

impl PictureSource for PlacedLottie {
    fn sample(&self, _time: Micros) -> Sample {
        let Some(raster) = self.raster() else {
            return Sample::Miss;
        };
        place_with(
            self.width,
            self.height,
            raster.clone(),
            self.transform,
            DisplayQuarter::Zero,
        )
    }
}

/// The size a `width` by `height` animation is drawn at.
/// Shape clips at `time`, each a vector scene drawn at the clip's scale so
/// it stays sharp, placed like a picture at its own size in canvas pixels.
///
/// A shape is drawn once at the density its scale asks for and the picture
/// is kept in `kept`, shown on every frame after, and after moves and other
/// clips' edits; only a change to the shape, or a scale that crosses a
/// quarter step, draws it again. On a canvas shown at `shown_scale` times
/// its size it has that many more pixels.
pub(crate) fn shape_layers(
    draft: &Draft,
    width: u32,
    height: u32,
    time: Micros,
    (kept, shown_scale): (&mut HashMap<SegmentId, KeptShape>, f64),
) -> Vec<LottieLayer> {
    let painted = crate::media::painted(draft, time, (width, height));
    let mut layers = Vec::new();
    for (track_index, track) in draft.tracks.iter().enumerate() {
        if track.attribute.contains(TrackAttribute::HIDE) {
            continue;
        }
        for (segment_index, segment) in track.segments.iter().enumerate() {
            if !segment.visible {
                continue;
            }
            let start = segment.target.start.0;
            let Some(end) = start.checked_add(segment.target.duration.0) else {
                continue;
            };
            if time.0 < start || time.0 >= end {
                continue;
            }
            let Some(MaterialRef::Shape(stored)) =
                draft.materials.get(segment.material_id.as_str())
            else {
                continue;
            };
            // A keyed shape is drawn as it is at `time`; the kept picture
            // is compared with that, so it is redrawn only when it moves.
            let keyed =
                cutlass_model::shape_style_at(stored, segment, &draft.keyframe_graph_list, time);
            let shape = keyed.as_ref().unwrap_or(stored);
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
            let canvas = (width, height);
            let wanted = shape_wanted(shape, &clip, &uniform, transform, canvas, shown_scale);
            let known = kept
                .get(&segment.id)
                .filter(|known| known.wanted == wanted && known.shape == *shape)
                .cloned();
            let Some(shape) = known.or_else(|| {
                let (picture_w, picture_h, bytes, drawn) =
                    cutlass_generated::shape_picture(shape, wanted)?;
                let raster = CpuBytes::new(picture_w, picture_h, bytes).ok()?;
                let drawn = KeptShape {
                    shape: shape.clone(),
                    wanted,
                    drawn,
                    raster,
                };
                make_room(draft, time, &drawn, kept);
                kept.insert(segment.id.clone(), drawn.clone());
                Some(drawn)
            }) else {
                continue;
            };
            let (picture_w, picture_h) = (shape.raster.width(), shape.raster.height());
            layers.push(LottieLayer {
                paint_layer: painted.at(track_index, segment_index),
                track_index,
                segment_index,
                placed: PlacedLottie {
                    // The size the picture is placed by; the geometry is
                    // not drawn again.
                    scene: Arc::new(Scene {
                        width: picture_w,
                        height: picture_h,
                        items: Vec::new(),
                    }),
                    width,
                    height,
                    transform: transform.dense(shape.drawn),
                    raster: OnceCell::from(Some(shape.raster)),
                    kept: true,
                },
            });
        }
    }
    layers
}

/// The density a shape clip is drawn at: its scale, up in quarter steps so
/// a pinch does not redraw at every move, and at least 1.
pub(crate) fn shape_density(
    clip: &cutlass_model::Clip,
    uniform: &cutlass_model::UniformScale,
    shown_scale: f64,
) -> f64 {
    let scale = if uniform.on {
        uniform.value.abs()
    } else {
        clip.scale.x.abs().max(clip.scale.y.abs())
    } * shown_scale;
    if scale.is_finite() && scale > 1.0 {
        ((scale * 4.0).ceil() / 4.0).min(MAX_SHAPE_DENSITY)
    } else {
        1.0
    }
}

/// The density shape clip `shape` is drawn at: [`shape_density`] for its
/// scale, or more for one in 3D that its camera shows larger, so a camera
/// pushed in close sees sharp edges.
pub(crate) fn shape_wanted(
    shape: &cutlass_model::MaterialShape,
    clip: &cutlass_model::Clip,
    uniform: &cutlass_model::UniformScale,
    transform: PictureTransform,
    canvas: (u32, u32),
    shown_scale: f64,
) -> f64 {
    let wanted = shape_density(clip, uniform, shown_scale);
    if transform.depth().is_none() {
        return wanted;
    }
    let Some((half_w, half_h)) = cutlass_generated::shape_picture_half(shape) else {
        return wanted;
    };
    let edge = |half: f64| {
        let edge = (2.0 * half)
            .ceil()
            .clamp(1.0, cutlass_generated::MAX_SHAPE_EDGE);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let edge = edge as u32;
        edge
    };
    let base = (edge(half_w), edge(half_h));
    let stretch = crate::media::camera_stretch(transform.native(), base, canvas)
        .map(|stretch| stretch * shown_scale);
    crate::media::stretched_density(wanted, stretch, MAX_SHAPE_DENSITY)
}

/// The most shape pictures kept at once.
const MAX_KEPT_SHAPES: usize = 64;

/// The most those pictures hold together: a screen-sized shape is 6 MB, and
/// a project may flash one after another.
const MAX_KEPT_SHAPE_BYTES: usize = 64 << 20;

/// Make room in `kept` for `next`: once there are many pictures, or large
/// ones, those of shapes not on screen at `time` go. A shape on screen
/// keeps its own, so it is not drawn again at every frame others flash by.
fn make_room(
    draft: &Draft,
    time: Micros,
    next: &KeptShape,
    kept: &mut HashMap<SegmentId, KeptShape>,
) {
    let held: usize = kept.values().map(|shape| shape.raster.rgba().len()).sum();
    if kept.len() < MAX_KEPT_SHAPES && held + next.raster.rgba().len() <= MAX_KEPT_SHAPE_BYTES {
        return;
    }
    let shown: std::collections::HashSet<&SegmentId> = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .filter(|segment| {
            let past = time.0.saturating_sub(segment.target.start.0);
            (0..segment.target.duration.0).contains(&past)
        })
        .map(|segment| &segment.id)
        .collect();
    kept.retain(|id, _| shown.contains(id));
}

/// The most picture pixels a shape is drawn with per shown pixel.
const MAX_SHAPE_DENSITY: f64 = 8.0;

fn raster_size(width: f64, height: f64) -> (u32, u32) {
    let scale = (MAX_RASTER_EDGE / width.max(height)).min(1.0);
    let edge = |value: f64| (value * scale).round().clamp(1.0, MAX_RASTER_EDGE) as u32;
    (edge(width), edge(height))
}

/// Visible Lottie stickers covering `time`, each at its own frame.
pub(crate) fn lottie_layers(
    draft: &Draft,
    width: u32,
    height: u32,
    time: Micros,
    clips: &mut OpenClips,
) -> Vec<LottieLayer> {
    let painted = crate::media::painted(draft, time, (width, height));
    let mut layers = Vec::new();
    for (track_index, track) in draft.tracks.iter().enumerate() {
        if track.attribute.contains(TrackAttribute::HIDE) {
            continue;
        }
        for (segment_index, segment) in track.segments.iter().enumerate() {
            if !segment.visible || segment.source_range.is_none() {
                continue;
            }
            let start = segment.target.start.0;
            let Some(end) = start.checked_add(segment.target.duration.0) else {
                continue;
            };
            if time.0 < start || time.0 >= end {
                continue;
            }
            let Some(MaterialRef::Video(video)) = draft.materials.get(segment.material_id.as_str())
            else {
                continue;
            };
            if !is_lottie_path(&video.path) {
                continue;
            }
            let Some((clip, uniform)) = cutlass_model::animated_at(draft, segment, time) else {
                continue;
            };
            let Some(transform) = posed_transform(draft, time, &clip, &uniform, width, height)
            else {
                continue;
            };
            if transform.omitted() {
                continue;
            }
            let Some(animation) = clips.lottie(&video.path) else {
                continue;
            };
            let Some(own) = cutlass_engine::placement_of(draft, segment)
                .ok()
                .and_then(|map| cutlass_engine::map_timeline(&map, time).ok())
            else {
                continue;
            };
            let frame = animation.frame_at(own.0 as f64 / 1_000_000.0);
            let (raster_w, raster_h) = raster_size(animation.width(), animation.height());
            let Ok(scene) = animation.scene(frame, raster_w, raster_h) else {
                continue;
            };
            layers.push(LottieLayer {
                paint_layer: painted.at(track_index, segment_index),
                track_index,
                segment_index,
                placed: PlacedLottie {
                    scene: Arc::new(scene),
                    width,
                    height,
                    transform,
                    raster: OnceCell::new(),
                    kept: false,
                },
            });
        }
    }
    layers
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use cutlass_engine::ReaderFactory;
    use cutlass_model::{MaterialVideo, Segment, TimeRange, Track, TrackType};
    use cutlass_renderer_software::SoftwareDevice;

    use super::raster_size;
    use super::*;
    use crate::{Snapshot, frame_in, layers_in};

    const SQUARE: &str = include_str!("../../lottie/tests/fixtures/square.json");

    /// A folder of its own for one test.
    fn folder(name: &str) -> PathBuf {
        let path =
            std::env::temp_dir().join(format!("cutlass-eval-lottie-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    /// A 100 by 100 draft with the square sticker on a sticker row from 1 s
    /// for 3 s.
    fn sticker_draft(path: &Path, speed: f64) -> Draft {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 100;
        draft.canvas_config.height = 100;
        let mut video = MaterialVideo::new("sticker");
        video.kind = "sticker".to_owned();
        video.path = path.display().to_string();
        video.width = 100;
        video.height = 100;
        draft.materials.videos.push(video);
        let mut row = Track::main("stickers");
        row.kind = TrackType::Sticker;
        let mut segment = Segment::new("sticker", "sticker", TimeRange::new(1_000_000, 3_000_000));
        segment.source_range = Some(TimeRange::new(0, (3_000_000.0 * speed) as i64));
        segment.speed = speed;
        row.segments.push(segment);
        draft.tracks.push(row);
        draft
    }

    fn red_at(rgba: &[u8], x: usize, y: usize) -> bool {
        let at = (y * 100 + x) * 4;
        rgba[at..at + 4] == [255, 0, 0, 255]
    }

    fn cpu(draft: &Draft, time: i64, clips: &mut OpenClips, revision: u64) -> Vec<u8> {
        cpu_in(draft, time, clips, revision, None)
    }

    fn cpu_in(
        draft: &Draft,
        time: i64,
        clips: &mut OpenClips,
        revision: u64,
        root: Option<&Path>,
    ) -> Vec<u8> {
        let media = ReaderFactory::new();
        let mut device = SoftwareDevice::new();
        frame_in(
            &Snapshot::new(draft),
            Micros(time),
            &mut device,
            &media,
            clips,
            revision,
            root,
        )
        .unwrap()
        .rgba
    }

    #[test]
    fn a_shape_draws_at_its_own_size_where_its_clip_puts_it() {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 100;
        draft.canvas_config.height = 100;
        let mut square = cutlass_model::MaterialShape::preset(
            "sq".into(),
            cutlass_model::ShapeKind::Rectangle,
            20.0,
            20.0,
        );
        square.color = "#ff0000".to_owned();
        draft.materials.shapes.push(square);
        let mut row = Track::main("stickers");
        row.kind = TrackType::Sticker;
        row.segments
            .push(Segment::new("shape", "sq", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(row);
        let mut clips = OpenClips::new();
        // A 20 pixel square in the middle of the 100 pixel canvas.
        let picture = cpu(&draft, 0, &mut clips, 0);
        assert!(red_at(&picture, 50, 50));
        assert!(red_at(&picture, 41, 59));
        assert!(!red_at(&picture, 38, 50));
        assert!(!red_at(&picture, 50, 62));
        // Doubled by the clip's scale, and still sharp at its edge.
        draft.tracks[1].segments[0].uniform_scale.value = 2.0;
        let picture = cpu(&draft, 0, &mut clips, 1);
        assert!(red_at(&picture, 31, 50));
        assert!(red_at(&picture, 69, 69));
        assert!(!red_at(&picture, 28, 50));
        // After the clip: nothing.
        assert!(
            cpu(&draft, 1_000_000, &mut clips, 2)
                .iter()
                .all(|byte| *byte == 0)
        );
    }

    /// A red `size` rectangle on a `canvas` sized draft, its clip moved
    /// `x` half canvas widths right.
    fn wide_shape(canvas: (i32, i32), size: (f64, f64), x: f64) -> Draft {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = canvas.0;
        draft.canvas_config.height = canvas.1;
        let mut shape = cutlass_model::MaterialShape::preset(
            "wide".into(),
            cutlass_model::ShapeKind::Rectangle,
            size.0,
            size.1,
        );
        shape.color = "#ff0000".to_owned();
        draft.materials.shapes.push(shape);
        let mut row = Track::main("stickers");
        row.kind = TrackType::Sticker;
        let mut segment = Segment::new("shape", "wide", TimeRange::new(0, 1_000_000));
        segment.clip.transform.x = x;
        row.segments.push(segment);
        draft.tracks.push(row);
        draft
    }

    /// The first and last red columns of row `y`, and how many rows of
    /// column `x` are red, on a canvas `width` wide.
    fn red_extent(rgba: &[u8], width: usize, (x, y): (usize, usize)) -> (usize, usize, usize) {
        let red = |x: usize, y: usize| rgba[(y * width + x) * 4] > 128;
        let columns: Vec<usize> = (0..width).filter(|&column| red(column, y)).collect();
        let rows = rgba.len() / 4 / width;
        let tall = (0..rows).filter(|&row| red(x, row)).count();
        (
            columns.first().copied().unwrap_or(0),
            columns.last().copied().unwrap_or(0),
            tall,
        )
    }

    /// Two white strips 100 by 50 on a black 100 by 100 canvas, one atop
    /// the other, keyed down the canvas together at 30 frames a second,
    /// `shift` of the canvas up from meeting at row 50, each with `blur`
    /// frames of move blur; the lower one keyed `apart` faster.
    fn stacked_strips(shift: f64, blur: f64, apart: f64) -> Draft {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 100;
        draft.canvas_config.height = 100;
        draft.canvas_config.background = Some("#000000".to_owned());
        draft.fps = 30.0;
        for (name, y, fall) in [("upper", 0.5, 2.0), ("lower", -0.5, 2.0 + apart)] {
            let mut shape = cutlass_model::MaterialShape::preset(
                name.into(),
                cutlass_model::ShapeKind::Rectangle,
                100.0,
                50.0,
            );
            shape.color = "#ffffff".to_owned();
            draft.materials.shapes.push(shape);
            let mut row = Track::main(name);
            row.kind = TrackType::Sticker;
            let mut segment = Segment::new(name, name, TimeRange::new(0, 1_000_000));
            segment.move_blur = blur;
            cutlass_model::put_key(&mut segment, "KFTypePositionY", Micros(0), y + shift);
            cutlass_model::put_key(
                &mut segment,
                "KFTypePositionY",
                Micros(1_000_000),
                y + shift - fall,
            );
            row.segments.push(segment);
            draft.tracks.push(row);
        }
        draft
    }

    /// Column 50 of a 100 wide canvas, rows 40 to 79, red only.
    fn seam_column(rgba: &[u8]) -> Vec<u8> {
        (40..80).map(|y| rgba[(y * 100 + 50) * 4]).collect()
    }

    fn gpu(draft: &Draft, time: i64, clips: &mut OpenClips, revision: u64) -> crate::FrameLayers {
        let media = ReaderFactory::new();
        let mut device = SoftwareDevice::new();
        layers_in(
            &Snapshot::new(draft),
            Micros(time),
            &mut device,
            &media,
            clips,
            revision,
            None,
        )
        .unwrap()
    }

    /// How many move blur passes `frame` runs, wherever they are.
    fn smears(frame: &crate::FrameLayers) -> usize {
        frame
            .layers
            .iter()
            .map(|layer| match &layer.source {
                GpuSource::MoveBlur(_) => 1,
                GpuSource::Nested(child) => smears(child),
                _ => 0,
            })
            .sum()
    }

    #[test]
    fn strips_that_move_together_are_smeared_as_one_and_leave_no_seam() {
        let mut clips = OpenClips::new();
        // Still and meeting on a pixel's edge, they leave no seam.
        let still = cpu(&stacked_strips(0.0, 0.0, 0.0), 0, &mut clips, 0);
        assert!(seam_column(&still).iter().all(|&red| red == 255));
        // Moving together with a move blur, they are smeared as one: each
        // smeared alone would fade over the other's fading edge, and the
        // black would show through where they meet.
        let moving = cpu(&stacked_strips(0.0, 2.0, 0.0), 100_000, &mut clips, 1);
        let column = seam_column(&moving);
        assert!(column.iter().all(|&red| red == 255), "{column:?}");
        let layers = gpu(&stacked_strips(0.0, 2.0, 0.0), 100_000, &mut clips, 1);
        assert_eq!(smears(&layers), 1, "one smear for both");
        // Moving apart, each is smeared along its own path, so the black
        // between them shows through.
        let apart = stacked_strips(0.0, 2.0, 1.0);
        let column = seam_column(&cpu(&apart, 100_000, &mut clips, 2));
        assert!(column.iter().any(|&red| red < 200), "{column:?}");
        assert_eq!(smears(&gpu(&apart, 100_000, &mut clips, 2)), 2);
        // Still, meeting across a pixel, each strip covers part of that
        // pixel's row: the part one leaves the other does not fill, and the
        // row is darker. Overlap the strips, or draw them in one shape, to
        // close it.
        let halfway = cpu(&stacked_strips(0.01, 0.0, 0.0), 0, &mut clips, 3);
        let column = seam_column(&halfway);
        assert_eq!(
            column.iter().filter(|&&red| red < 255).count(),
            1,
            "{column:?}"
        );
    }

    #[test]
    fn a_card_lying_just_in_front_of_a_tipped_picture_is_drawn_over_it() {
        // A blue 200 square picture tipped back 60 degrees, and a red 20
        // square on it a pixel in front, 60 up its face toward the far
        // edge: the red one's middle is farther from the camera than the
        // picture's, yet it lies on the picture's near side.
        let card = |id: &str, color: &str, side: f64, y: f64, z: f64| {
            let mut shape = cutlass_model::MaterialShape::preset(
                id.into(),
                cutlass_model::ShapeKind::Rectangle,
                side,
                side,
            );
            shape.color = color.to_owned();
            let mut row = Track::main(id);
            row.kind = TrackType::Sticker;
            let mut segment = Segment::new(id, id, TimeRange::new(0, 1_000_000));
            segment.clip.space.on = true;
            segment.clip.space.rotation_x = 60.0;
            segment.clip.transform.y = y;
            segment.clip.space.z = z;
            row.segments.push(segment);
            (shape, row)
        };
        let (sin, cos) = 60_f64.to_radians().sin_cos();
        // Up its face 60, then a pixel out along its front, in half widths.
        let (up, out) = (60.0 * cos + sin, -60.0 * sin + cos);
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 200;
        draft.canvas_config.height = 200;
        draft.canvas_config.background = Some("#000000".to_owned());
        for (shape, row) in [
            card("overlay", "#ff0000", 20.0, up / 100.0, out / 100.0),
            card("picture", "#0000ff", 200.0, 0.0, 0.0),
        ] {
            draft.materials.shapes.push(shape);
            draft.tracks.push(row);
        }
        // The overlay on the row above the picture.
        let row = |draft: &Draft, id: &str| {
            draft
                .tracks
                .iter()
                .position(|track| track.id.as_str() == id)
                .unwrap_or(usize::MAX)
        };
        let over = |draft: &Draft| {
            let painted = crate::media::painted(draft, Micros(0), (200, 200));
            painted.order(row(draft, "overlay"), 0) > painted.order(row(draft, "picture"), 0)
        };
        assert!(row(&draft, "overlay") < row(&draft, "picture"));
        assert!(over(&draft), "drawn over");
        let mut clips = OpenClips::new();
        let drawn = cpu(&draft, 0, &mut clips, 0);
        let red = drawn
            .chunks(4)
            .filter(|pixel| pixel[0] > 200 && pixel[2] < 50)
            .count();
        assert!(red > 50, "{red} red pixels show");
        // Moved to a row under the picture's, it still lies in front.
        let (overlay, picture) = (row(&draft, "overlay"), row(&draft, "picture"));
        draft.tracks.swap(overlay, picture);
        assert!(over(&draft), "still over");
    }

    #[test]
    fn a_shape_larger_than_the_canvas_keeps_its_size_past_the_edge() {
        let mut clips = OpenClips::new();
        // 600 by 100 on a 400 by 200 canvas, moved 150 pixels left: its
        // right edge is at 200 - 150 + 300 = 350, and it is still 100 tall.
        let draft = wide_shape((400, 200), (600.0, 100.0), -0.75);
        let drawn = cpu(&draft, 0, &mut clips, 0);
        let (left, right, tall) = red_extent(&drawn, 400, (200, 100));
        assert_eq!((left, right, tall), (0, 349, 100));
        // Taller than the canvas, it is cut top and bottom, not shrunk.
        let draft = wide_shape((400, 200), (100.0, 300.0), 0.0);
        let drawn = cpu(&draft, 0, &mut clips, 1);
        assert_eq!(red_extent(&drawn, 400, (200, 100)), (150, 249, 200));
    }

    #[test]
    fn a_shape_past_the_largest_picture_is_drawn_coarser_at_its_own_size() {
        let edge = cutlass_generated::MAX_SHAPE_EDGE;
        let wide = 1.5 * edge;
        let shape = cutlass_model::MaterialShape::preset(
            "wide".into(),
            cutlass_model::ShapeKind::Rectangle,
            wide,
            100.0,
        );
        let (width, _, _, drawn) = cutlass_generated::shape_picture(&shape, 1.0).unwrap();
        assert!(f64::from(width) <= edge && drawn < 1.0, "{width} {drawn}");
        // Moved so its right edge, half its width right of its middle,
        // lands 300 pixels into the 400 pixel canvas.
        let x = (300.0 - 200.0 - wide / 2.0) / 200.0;
        let draft = wide_shape((400, 200), (wide, 100.0), x);
        let drawn = cpu(&draft, 0, &mut OpenClips::new(), 0);
        let (left, right, tall) = red_extent(&drawn, 400, (100, 100));
        assert_eq!(left, 0);
        assert!(right.abs_diff(299) <= 1, "{right}");
        assert!(tall.abs_diff(100) <= 2, "{tall}");
    }

    #[test]
    fn a_mask_on_a_shape_is_measured_against_the_shape() {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 100;
        draft.canvas_config.height = 100;
        let mut square = cutlass_model::MaterialShape::preset(
            "sq".into(),
            cutlass_model::ShapeKind::Rectangle,
            40.0,
            40.0,
        );
        square.color = "#ff0000".to_owned();
        draft.materials.shapes.push(square);
        let mut row = Track::main("stickers");
        row.kind = TrackType::Sticker;
        row.segments
            .push(Segment::new("shape", "sq", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(row);
        let mut session = cutlass_session::Session::open(draft);
        let mut mask = cutlass_effects::Mask::new(cutlass_effects::MaskShape::Rectangle);
        mask.width = 0.5;
        mask.height = 0.5;
        mask.feather = 0.0;
        session
            .apply(
                0,
                &[cutlass_session::Request::SetMask {
                    art: None,
                    segment_id: SegmentId::new("shape"),
                    material_id: "mask".into(),
                    mask: Some(mask),
                }],
            )
            .unwrap();
        let mut draft = session.draft().clone();
        let mut clips = OpenClips::new();
        // Half of the 40 pixel square: 20 pixels, not half the canvas.
        let picture = cpu(&draft, 0, &mut clips, 0);
        assert!(red_at(&picture, 50, 50));
        assert!(red_at(&picture, 41, 58));
        assert!(!red_at(&picture, 37, 50));
        assert!(!red_at(&picture, 50, 63));
        // Doubled by the clip's scale, the mask doubles with the square.
        draft.tracks[1].segments[0].uniform_scale.value = 2.0;
        let picture = cpu(&draft, 0, &mut clips, 1);
        assert!(red_at(&picture, 31, 50));
        assert!(red_at(&picture, 50, 68));
        assert!(!red_at(&picture, 27, 50));
        assert!(!red_at(&picture, 50, 73));
    }

    #[test]
    fn a_feathered_mask_on_a_shape_fades_out_inside_the_shape() {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 100;
        draft.canvas_config.height = 100;
        let mut disc = cutlass_model::MaterialShape::preset(
            "disc".into(),
            cutlass_model::ShapeKind::Circle,
            80.0,
            80.0,
        );
        disc.color = "#ff0000".to_owned();
        draft.materials.shapes.push(disc);
        let mut row = Track::main("stickers");
        row.kind = TrackType::Sticker;
        row.segments
            .push(Segment::new("shape", "disc", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(row);
        let mut session = cutlass_session::Session::open(draft);
        let mut mask = cutlass_effects::Mask::new(cutlass_effects::MaskShape::Circle);
        mask.width = 0.3;
        mask.height = 0.3;
        mask.feather = 0.6;
        session
            .apply(
                0,
                &[cutlass_session::Request::SetMask {
                    art: None,
                    segment_id: SegmentId::new("shape"),
                    material_id: "mask".into(),
                    mask: Some(mask),
                }],
            )
            .unwrap();
        let picture = cpu(session.draft(), 0, &mut OpenClips::new(), 0);
        let alpha = |x: usize| picture[(50 * 100 + x) * 4 + 3];
        // The soft edge runs from the middle out to twice the mask's
        // 12 pixel radius, and is gone well before the disc's edge at 40.
        assert!(alpha(50) > 200);
        assert!((1..255).contains(&alpha(62)));
        assert!(alpha(68) < 40);
        assert_eq!(alpha(76), 0);
        assert_eq!(alpha(88), 0);
    }

    #[test]
    fn a_shape_is_drawn_once_and_again_only_when_it_changes() {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 100;
        draft.canvas_config.height = 100;
        draft
            .materials
            .shapes
            .push(cutlass_model::MaterialShape::preset(
                "sq".into(),
                cutlass_model::ShapeKind::Rectangle,
                20.0,
                20.0,
            ));
        let mut row = Track::main("stickers");
        row.kind = TrackType::Sticker;
        row.segments
            .push(Segment::new("shape", "sq", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(row);
        let mut kept = HashMap::new();
        let shown = |draft: &Draft, kept: &mut HashMap<SegmentId, KeptShape>, time: i64| {
            let layers = shape_layers(draft, 100, 100, Micros(time), (kept, 1.0));
            let placed = &layers[0].placed;
            assert!(placed.kept);
            placed.raster().unwrap().clone()
        };
        let first = shown(&draft, &mut kept, 0);
        assert_eq!(kept.len(), 1);
        // Mark the kept picture: a later frame and a move show the mark,
        // so neither drew the shape again.
        let id = SegmentId::new("shape");
        let marked =
            CpuBytes::new(first.width(), first.height(), vec![7; first.rgba().len()]).unwrap();
        kept.get_mut(&id).unwrap().raster = marked.clone();
        assert_eq!(shown(&draft, &mut kept, 500_000), marked);
        draft.tracks[1].segments[0].clip.transform.x = 0.5;
        assert_eq!(shown(&draft, &mut kept, 0), marked);
        // A new fill draws it again.
        draft.materials.shapes[0].color = "#ff0000".to_owned();
        assert_ne!(shown(&draft, &mut kept, 0), marked);
        // So does a scale past the next quarter step, at the denser size.
        kept.get_mut(&id).unwrap().raster = marked.clone();
        draft.tracks[1].segments[0].uniform_scale.value = 2.0;
        let dense = shown(&draft, &mut kept, 0);
        assert!(dense.width() > first.width());
    }

    /// Shapes that flash by one after another do not make one that stays
    /// on screen be drawn again, nor fill the memory.
    #[test]
    fn flashing_shapes_make_room_without_dropping_one_on_screen() {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 100;
        draft.canvas_config.height = 100;
        let mut row = Track::main("stickers");
        row.kind = TrackType::Sticker;
        let mut flash = Track::main("flashes");
        flash.kind = TrackType::Sticker;
        for at in 0..40_i64 {
            let id = format!("s{at}");
            let mut shape = cutlass_model::MaterialShape::preset(
                id.as_str().into(),
                cutlass_model::ShapeKind::Rectangle,
                1_000.0,
                1_000.0,
            );
            shape.color = format!("#0000{at:02x}");
            draft.materials.shapes.push(shape);
            let time = TimeRange::new(at * 1_000, 1_000);
            flash
                .segments
                .push(Segment::new(id.as_str(), id.as_str(), time));
        }
        row.segments
            .push(Segment::new("stays", "s0", TimeRange::new(0, 40_000)));
        draft.tracks.push(flash);
        draft.tracks.push(row);
        let mut kept = HashMap::new();
        let mut first = None;
        for at in 0..40 {
            let layers = shape_layers(&draft, 100, 100, Micros(at * 1_000), (&mut kept, 1.0));
            assert_eq!(layers.len(), 2);
            let stays = layers[1].placed.raster().unwrap();
            let first = first.get_or_insert_with(|| stays.clone());
            assert!(stays.shares(first), "drawn again at frame {at}");
            let held: usize = kept.values().map(|shape| shape.raster.rgba().len()).sum();
            assert!(held <= MAX_KEPT_SHAPE_BYTES, "{held} bytes at frame {at}");
        }
    }

    #[test]
    fn a_shape_in_3d_brought_close_to_the_camera_is_drawn_at_its_shown_size() {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 100;
        draft.canvas_config.height = 100;
        let mut square = cutlass_model::MaterialShape::preset(
            "sq".into(),
            cutlass_model::ShapeKind::Rectangle,
            20.0,
            20.0,
        );
        square.color = "#ff0000".to_owned();
        draft.materials.shapes.push(square);
        let mut row = Track::main("stickers");
        row.kind = TrackType::Sticker;
        row.segments
            .push(Segment::new("shape", "sq", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(row);
        let mut kept = HashMap::new();
        let flat = shape_layers(&draft, 100, 100, Micros(0), (&mut kept, 1.0))[0]
            .placed
            .raster()
            .unwrap()
            .clone();
        // On a canvas shown at twice its size it has twice the pixels.
        let shown = shape_layers(&draft, 100, 100, Micros(0), (&mut HashMap::new(), 2.0))[0]
            .placed
            .raster()
            .unwrap()
            .clone();
        assert!(
            shown.width().abs_diff(flat.width() * 2) <= 2,
            "{} {}",
            shown.width(),
            flat.width()
        );
        // Halfway to the default camera, which stands 100/36 half widths
        // off, it is shown twice as large, and drawn that large.
        let space = &mut draft.tracks[1].segments[0].clip.space;
        space.on = true;
        space.z = 50.0 / 36.0;
        let near = shape_layers(&draft, 100, 100, Micros(0), (&mut kept, 1.0))[0]
            .placed
            .raster()
            .unwrap()
            .clone();
        assert_eq!(kept[&SegmentId::new("shape")].drawn, 2.0);
        assert!(
            near.width().abs_diff(flat.width() * 2) <= 2,
            "{} {}",
            near.width(),
            flat.width()
        );
        let mut clips = OpenClips::new();
        let picture = cpu(&draft, 0, &mut clips, 0);
        assert!(red_at(&picture, 31, 50));
        assert!(red_at(&picture, 69, 69));
        assert!(!red_at(&picture, 28, 50));
        // A mask measures it as drawn: its right edge is 1 across.
        let segment = &draft.tracks[1].segments[0];
        let frame = crate::media::clip_frame(&draft, segment, Micros(0), (100, 100)).unwrap();
        let (across, up) = frame.apply(70.0, 50.0).unwrap();
        assert!(
            (across - 1.0).abs() < 0.02 && up.abs() < 0.02,
            "{across} {up}"
        );
    }

    #[test]
    fn a_keyed_shape_colour_draws_as_keyed_at_each_frame() {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 100;
        draft.canvas_config.height = 100;
        draft
            .materials
            .shapes
            .push(cutlass_model::MaterialShape::preset(
                "sq".into(),
                cutlass_model::ShapeKind::Rectangle,
                40.0,
                40.0,
            ));
        let mut row = Track::main("stickers");
        row.kind = TrackType::Sticker;
        let mut segment = Segment::new("shape", "sq", TimeRange::new(0, 1_000_000));
        for (at, rgb) in [(0, [1.0, 0.0, 0.0]), (500_000, [0.0, 0.0, 1.0])] {
            for (name, value) in cutlass_model::SHAPE_FILL_COLOR_KEYS.iter().zip(rgb) {
                cutlass_model::put_key(&mut segment, name, Micros(at), value);
            }
        }
        row.segments.push(segment);
        draft.tracks.push(row);
        let mut clips = OpenClips::new();
        let middle = |picture: &[u8]| {
            let at = (50 * 100 + 50) * 4;
            [picture[at], picture[at + 1], picture[at + 2]]
        };
        assert_eq!(middle(&cpu(&draft, 0, &mut clips, 0)), [255, 0, 0]);
        assert_eq!(middle(&cpu(&draft, 500_000, &mut clips, 0)), [0, 0, 255]);
    }

    #[test]
    fn a_keyed_shape_setting_draws_as_keyed_at_each_frame() {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 100;
        draft.canvas_config.height = 100;
        draft
            .materials
            .shapes
            .push(cutlass_model::MaterialShape::preset(
                "sq".into(),
                cutlass_model::ShapeKind::Rectangle,
                20.0,
                20.0,
            ));
        let mut row = Track::main("stickers");
        row.kind = TrackType::Sticker;
        let mut segment = Segment::new("shape", "sq", TimeRange::new(0, 1_000_000));
        let width = cutlass_model::ShapeStyleKey::Size.names()[0];
        cutlass_model::put_key(&mut segment, width, Micros(0), 20.0);
        cutlass_model::put_key(&mut segment, width, Micros(1_000_000), 60.0);
        row.segments.push(segment);
        draft.tracks.push(row);
        let mut kept = HashMap::new();
        let mut drawn = |time: i64| {
            let layers = shape_layers(&draft, 100, 100, Micros(time), (&mut kept, 1.0));
            layers[0].placed.raster().unwrap().clone()
        };
        let start = drawn(0);
        let middle = drawn(500_000);
        // Wider halfway along, and the height is left as it was.
        assert!(middle.width() > start.width());
        assert_eq!(middle.height(), start.height());
        // The same frame again is the kept picture.
        assert_eq!(drawn(500_000), middle);
    }

    #[test]
    fn a_lottie_sticker_plays_from_its_clip_start_and_loops() {
        let folder = folder("plays");
        let path = folder.join("square.json");
        std::fs::write(&path, SQUARE).unwrap();
        let draft = sticker_draft(&path, 1.0);
        let mut clips = OpenClips::new();
        // Before the clip: nothing.
        assert!(
            cpu(&draft, 500_000, &mut clips, 0)
                .iter()
                .all(|byte| *byte == 0)
        );
        // The clip's first frame: the square at x 20 to 40.
        let first = cpu(&draft, 1_000_000, &mut clips, 0);
        assert!(red_at(&first, 30, 50));
        assert!(!red_at(&first, 50, 50));
        // Ten frames in (a third of a second): x 40 to 60.
        let later = cpu(&draft, 1_333_334, &mut clips, 0);
        assert!(red_at(&later, 50, 50));
        assert!(!red_at(&later, 30, 50));
        // One play is a second; the second play starts over.
        let again = cpu(&draft, 2_000_000, &mut clips, 0);
        assert_eq!(again, first);
        // After the clip: nothing.
        assert!(
            cpu(&draft, 4_000_000, &mut clips, 0)
                .iter()
                .all(|byte| *byte == 0)
        );
        let _ = std::fs::remove_dir_all(folder);
    }

    #[test]
    fn the_clip_speed_runs_the_animation_faster() {
        let folder = folder("speed");
        let path = folder.join("square.json");
        std::fs::write(&path, SQUARE).unwrap();
        let draft = sticker_draft(&path, 2.0);
        let mut clips = OpenClips::new();
        // A sixth of a second at twice the speed is ten frames in.
        let later = cpu(&draft, 1_166_667, &mut clips, 0);
        assert!(red_at(&later, 50, 50));
        let _ = std::fs::remove_dir_all(folder);
    }

    #[test]
    fn the_gpu_path_hands_over_the_geometry_placed_like_the_raster() {
        let folder = folder("gpu");
        let path = folder.join("square.json");
        std::fs::write(&path, SQUARE).unwrap();
        let draft = sticker_draft(&path, 1.0);
        let media = ReaderFactory::new();
        let mut device = SoftwareDevice::new();
        let mut clips = OpenClips::new();
        let layers = layers_in(
            &Snapshot::new(&draft),
            Micros(1_000_000),
            &mut device,
            &media,
            &mut clips,
            0,
            None,
        )
        .unwrap();
        let vectors: Vec<_> = layers
            .layers
            .iter()
            .filter_map(|layer| match &layer.source {
                GpuSource::Vector(scene) => Some((scene, layer.placement)),
                _ => None,
            })
            .collect();
        assert_eq!(vectors.len(), 1);
        let (scene, placement) = vectors[0];
        assert_eq!((scene.width, scene.height), (100, 100));
        assert_eq!(placement.picture, (100, 100));
        assert_eq!(placement.to_picture, cutlass_gpu::Projective::IDENTITY);
        assert!((placement.opacity - 1.0).abs() < 1e-12);
        let _ = std::fs::remove_dir_all(folder);
    }

    #[test]
    fn a_broken_file_draws_nothing_and_is_read_once_a_revision() {
        let folder = folder("broken");
        let path = folder.join("square.json");
        std::fs::write(&path, SQUARE).unwrap();
        let draft = sticker_draft(&path, 1.0);
        let mut clips = OpenClips::new();
        let first = cpu(&draft, 1_000_000, &mut clips, 0);
        assert!(red_at(&first, 30, 50));
        // The same revision keeps the animation it read.
        std::fs::write(&path, b"{ not json").unwrap();
        assert_eq!(cpu(&draft, 1_000_000, &mut clips, 0), first);
        // A new revision reads the file again, and a broken file is left out.
        assert!(
            cpu(&draft, 1_000_000, &mut clips, 1)
                .iter()
                .all(|byte| *byte == 0)
        );
        // A missing file and a path that leaves the project are left out too.
        let missing = sticker_draft(&folder.join("gone.json"), 1.0);
        assert!(
            cpu(&missing, 1_000_000, &mut clips, 2)
                .iter()
                .all(|byte| *byte == 0)
        );
        let inner = folder.join("project");
        std::fs::create_dir_all(&inner).unwrap();
        std::fs::write(&path, SQUARE).unwrap();
        let outside = sticker_draft(Path::new("../square.json"), 1.0);
        let drawn = cpu_in(&outside, 1_000_000, &mut clips, 3, Some(&inner));
        assert!(drawn.iter().all(|byte| *byte == 0));
        let _ = std::fs::remove_dir_all(folder);
    }

    #[test]
    fn a_relative_path_is_read_from_the_project_folder() {
        let folder = folder("relative");
        std::fs::write(folder.join("square.json"), SQUARE).unwrap();
        let draft = sticker_draft(Path::new("square.json"), 1.0);
        let mut clips = OpenClips::new();
        let drawn = cpu_in(&draft, 1_000_000, &mut clips, 0, Some(&folder));
        assert!(red_at(&drawn, 30, 50));
        let _ = std::fs::remove_dir_all(folder);
    }

    #[test]
    fn a_large_animation_is_drawn_at_most_the_raster_edge() {
        assert_eq!(raster_size(512.0, 256.0), (512, 256));
        assert_eq!(raster_size(8_192.0, 4_096.0), (2_048, 1_024));
        assert_eq!(raster_size(0.2, 0.2), (1, 1));
    }
}
