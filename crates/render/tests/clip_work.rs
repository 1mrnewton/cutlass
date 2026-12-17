//! A clip's colour work, mask and selection, and a look or adjustment
//! layer's colour work, draw the same frame on the GPU path as on the CPU.

#![cfg(test)]

use cutlass_effects::{Located, Mask, MaskShape, PackageError, PackageStore, Selection};
use cutlass_eval::{GpuSource, Micros, OpenClips, ReaderFactory, Snapshot};
use cutlass_model::{
    Draft, MaterialColorConfig, MaterialEffect, Segment, SegmentId, TimeRange, Track, TrackType,
};
use cutlass_render::Renderer;
use cutlass_renderer_software::SoftwareDevice;
use cutlass_session::{Request, Session};
use cutlass_storage::ResourceId;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 40;

fn renderer() -> Option<Renderer> {
    let renderer = Renderer::for_test().expect("a GPU is required");
    if renderer.is_none() {
        eprintln!("skipped: no GPU");
    }
    renderer
}

/// Two colour clips on a grey canvas: a blue one under the whole frame and
/// an orange one, shrunk, turned and moved off the middle, over it. The
/// orange row is first, the top row, so it is drawn over the blue one.
fn scene() -> Draft {
    let mut draft = Draft::empty("draft");
    draft.canvas_config.width = WIDTH as i32;
    draft.canvas_config.height = HEIGHT as i32;
    draft.canvas_config.background = Some("#808080".to_owned());
    for (id, colour) in [("blue", "0xFF2A5FB0"), ("orange", "0xFFE08A2C")] {
        draft.materials.material_colors.push(MaterialColorConfig {
            id: id.into(),
            is_color_clip: true,
            solid_color: colour.to_owned(),
            ..MaterialColorConfig::default()
        });
    }
    draft.tracks[0]
        .segments
        .push(Segment::new("under", "blue", TimeRange::new(0, 1_000_000)));
    let mut over = Segment::new("clip", "orange", TimeRange::new(0, 1_000_000));
    over.clip.scale = cutlass_model::Point::new(0.6, 0.7);
    over.clip.transform = cutlass_model::Point::new(0.2, -0.1);
    over.clip.rotation = 12.0;
    let mut row = Track::main("over");
    row.segments.push(over);
    draft.tracks.insert(0, row);
    draft
}

/// The orange clip.
fn orange(draft: &mut Draft) -> &mut Segment {
    draft
        .tracks
        .iter_mut()
        .flat_map(|track| track.segments.iter_mut())
        .find(|segment| segment.id == clip())
        .expect("the orange clip")
}

fn apply(draft: Draft, requests: &[Request]) -> Draft {
    let mut session = Session::open(draft);
    session.apply(0, requests).expect("requests");
    session.draft().clone()
}

fn clip() -> SegmentId {
    SegmentId::new("clip")
}

/// The frame on both paths, with no effect packages.
fn both(renderer: &Renderer, draft: &Draft, time: i64) -> (Vec<u8>, Vec<u8>, Vec<GpuSource>) {
    both_with(renderer, draft, time, &cutlass_effects::MissingPackages)
}

/// The frame on both paths, packages read from `store`. The GPU one must
/// not fall back to the CPU.
fn both_with(
    renderer: &Renderer,
    draft: &Draft,
    time: i64,
    store: &dyn PackageStore,
) -> (Vec<u8>, Vec<u8>, Vec<GpuSource>) {
    let media = ReaderFactory::new();
    let snapshot = Snapshot::with_packages(draft, store);
    let mut device = SoftwareDevice::new();
    let mut clips = OpenClips::new();
    let cpu = cutlass_eval::frame(&snapshot, Micros(time), &mut device, &media, &mut clips, 0)
        .expect("cpu frame");
    let layers = cutlass_eval::layers_in(
        &snapshot,
        Micros(time),
        &mut device,
        &media,
        &mut clips,
        0,
        None,
    )
    .expect("layers");
    let canvas = renderer.canvas(WIDTH, HEIGHT).expect("canvas");
    renderer.draw_frame(&canvas, &layers).expect("draw");
    let sources = layers
        .layers
        .iter()
        .map(|layer| layer.source.clone())
        .collect();
    (renderer.read(&canvas).expect("read"), cpu.rgba, sources)
}

/// Every byte within two of the CPU's and nearly all within one.
fn agree(label: &str, gpu: &[u8], cpu: &[u8]) {
    assert_eq!(gpu.len(), cpu.len(), "{label}");
    let mut near = 0;
    for (index, (a, b)) in gpu.iter().zip(cpu).enumerate() {
        let off = a.abs_diff(*b);
        assert!(
            off <= 2,
            "{label}: byte {index} (pixel {}, {}) is {a} on the GPU and {b} on the CPU",
            (index / 4) as u32 % WIDTH,
            (index / 4) as u32 / WIDTH,
        );
        near += usize::from(off <= 1);
    }
    assert!(
        near * 100 >= gpu.len() * 98,
        "{label}: {near} bytes within one"
    );
}

fn check(renderer: &Renderer, label: &str, draft: &Draft) -> Vec<GpuSource> {
    let plain = both(renderer, &scene(), 0).1;
    let (gpu, cpu, sources) = both(renderer, draft, 40_000);
    assert_ne!(cpu, plain, "{label} changes the frame");
    agree(label, &gpu, &cpu);
    sources
}

fn adjust(key: &str, value: f64, id: &str) -> Request {
    Request::SetAdjust {
        segment_id: clip(),
        material_id: id.into(),
        key: key.to_owned(),
        value,
    }
}

#[test]
fn a_clips_sliders_match_inside_its_colour_mask() {
    let Some(renderer) = renderer() else { return };
    let draft = apply(
        scene(),
        &[
            adjust("exposure", 0.4, "a"),
            adjust("contrast", 0.3, "b"),
            adjust("saturation", -0.4, "c"),
            adjust("clear", 0.6, "d"),
            adjust("sharpen", 0.5, "e"),
            adjust("vignetting", 0.7, "f"),
            adjust("particle", 0.5, "g"),
        ],
    );
    check(&renderer, "sliders", &draft);
    let masked = apply(
        draft,
        &[Request::SetColorMask {
            segment_id: clip(),
            material_id: "where".into(),
            mask: Some(Mask {
                feather: 0.5,
                rotation: 30.0,
                ..Mask::new(MaskShape::Rectangle)
            }),
        }],
    );
    check(&renderer, "sliders in a colour mask", &masked);
}

#[test]
fn a_clips_grade_lut_and_key_match() {
    let Some(renderer) = renderer() else { return };
    let mut cube = String::from("LUT_3D_SIZE 3\n");
    for b in 0..3 {
        for g in 0..3 {
            for r in 0..3 {
                let at = |index: i32| f64::from(index) / 2.0;
                cube.push_str(&format!("{} {} {}\n", at(g), at(b) * 0.8, at(r)));
            }
        }
    }
    let draft = apply(
        scene(),
        &[
            Request::SetCurve {
                segment_id: clip(),
                material_id: "curves".into(),
                channel: "rgb".to_owned(),
                points: vec![[0.0, 0.1], [0.5, 0.6], [1.0, 0.9]],
            },
            Request::SetWheel {
                segment_id: clip(),
                material_id: "wheels".into(),
                wheel: "gain".to_owned(),
                x: 0.3,
                y: -0.4,
                luma: 0.1,
            },
            Request::SetHsl {
                segment_id: clip(),
                material_id: "hsl-orange".into(),
                color: 1,
                hue: 0.6,
                saturation: -0.3,
                lightness: 0.2,
            },
            Request::SetLut {
                segment_id: clip(),
                material_id: "lut".into(),
                name: "turn".to_owned(),
                cube: Some(cube),
                strength: 0.6,
            },
            Request::SetChroma {
                segment_id: SegmentId::new("under"),
                material_id: "key".into(),
                color: "#2a5fb0".to_owned(),
                strength: 0.4,
                shadow: 0.3,
                feather: 0.5,
                clean_up: 0.3,
            },
        ],
    );
    check(&renderer, "grade, lut and key", &draft);
}

#[test]
fn a_clips_mask_and_selection_match() {
    let Some(renderer) = renderer() else { return };
    let masked = apply(
        scene(),
        &[Request::SetMask {
            art: None,
            segment_id: clip(),
            material_id: "mask".into(),
            mask: Some(Mask {
                feather: 0.4,
                ..Mask::new(MaskShape::Heart)
            }),
        }],
    );
    check(&renderer, "mask", &masked);
    // A diagonal object, on a frame smaller than the clip shows.
    let (w, h) = (24u32, 16u32);
    let alpha: Vec<u8> = (0..w * h)
        .map(|index| if index % w + index / w > 14 { 255 } else { 0 })
        .collect();
    let selection = Selection::from_alpha(w, h, &alpha, Micros(0)).expect("selection");
    let selected = apply(
        masked,
        &[
            Request::SetSelection {
                segment_id: clip(),
                material_id: "object".into(),
                selection: Some(selection),
            },
            adjust("exposure", -0.5, "dark"),
        ],
    );
    check(&renderer, "colour, mask and selection", &selected);
}

#[test]
fn a_clips_masks_and_colour_masks_joined_by_their_modes_match() {
    let Some(renderer) = renderer() else { return };
    let x = cutlass_model::mask_key(cutlass_model::MASK_KEYS[0], Some("hole"));
    let draft = apply(
        scene(),
        &[
            Request::AddMask {
                art: None,
                segment_id: clip(),
                material_id: "band".into(),
                mask: Mask {
                    width: 0.9,
                    height: 0.4,
                    feather: 0.2,
                    ..Mask::new(MaskShape::Rectangle)
                },
                color: false,
            },
            Request::AddMask {
                art: None,
                segment_id: clip(),
                material_id: "hole".into(),
                mask: Mask {
                    x: 0.4,
                    width: 0.25,
                    height: 0.25,
                    mode: cutlass_effects::MaskMode::Subtract,
                    ..Mask::new(MaskShape::Star)
                },
                color: false,
            },
            Request::AddMask {
                art: None,
                segment_id: clip(),
                material_id: "meet".into(),
                mask: Mask {
                    rotation: 30.0,
                    mode: cutlass_effects::MaskMode::Intersect,
                    ..Mask::new(MaskShape::Mirror)
                },
                color: false,
            },
            Request::KeyValues {
                segment_id: clip(),
                offset: Micros(0),
                values: vec![(x.clone(), -0.3)],
            },
            Request::KeyValues {
                segment_id: clip(),
                offset: Micros(1_000_000),
                values: vec![(x, 0.5)],
            },
            adjust("exposure", 0.7, "bright"),
            Request::AddMask {
                art: None,
                segment_id: clip(),
                material_id: "lit".into(),
                mask: Mask::new(MaskShape::Circle),
                color: true,
            },
            Request::AddMask {
                art: None,
                segment_id: clip(),
                material_id: "unlit".into(),
                mask: Mask {
                    x: 0.2,
                    width: 0.2,
                    height: 0.6,
                    mode: cutlass_effects::MaskMode::Subtract,
                    ..Mask::new(MaskShape::Rectangle)
                },
                color: true,
            },
        ],
    );
    for time in [0, 500_000] {
        let (gpu, cpu, sources) = both(&renderer, &draft, time);
        agree(&format!("masks at {time}"), &gpu, &cpu);
        let cut = sources.iter().find_map(|source| match source {
            GpuSource::Nested(child) => child.layers.iter().find_map(|layer| match &layer.source {
                GpuSource::Cut(masks) => Some(masks.masks.len()),
                _ => None,
            }),
            _ => None,
        });
        assert_eq!(cut, Some(3), "{sources:?}");
    }
}

#[test]
fn drawn_masks_pen_brush_and_text_match() {
    use cutlass_effects::{BrushStroke, MaskArt, MaskMode};
    use cutlass_model::ShapePoint;
    let Some(renderer) = renderer() else { return };
    let at = |x: f64, y: f64| ShapePoint {
        at: [x, y],
        ..ShapePoint::default()
    };
    let pen = MaskArt::Pen {
        points: vec![at(-0.9, -0.7), at(0.8, -0.8), at(0.6, 0.9), at(-0.5, 0.6)],
    };
    let brush = MaskArt::Brush {
        strokes: vec![
            BrushStroke {
                points: vec![[-0.8, 0.0], [0.0, 0.3], [0.8, 0.0]],
                size: 0.3,
                erase: false,
            },
            BrushStroke {
                points: vec![[0.0, 0.3]],
                size: 0.15,
                erase: true,
            },
        ],
    };
    const TTF: &[u8] = include_bytes!("../../font/fixtures/sample.ttf");
    let text = cutlass_eval::text_mask_art(TTF, "sample.ttf", "AB").expect("text art");
    let add = |id: &str, mask: Mask, art: MaskArt| Request::AddMask {
        segment_id: clip(),
        material_id: id.into(),
        mask,
        art: Some(art),
        color: false,
    };
    let draft = apply(
        scene(),
        &[
            add(
                "pen",
                Mask {
                    feather: 0.15,
                    ..Mask::new(MaskShape::Pen)
                },
                pen,
            ),
            add(
                "brush",
                Mask {
                    mode: MaskMode::Subtract,
                    ..Mask::new(MaskShape::Brush)
                },
                brush,
            ),
            add(
                "text",
                Mask {
                    width: 0.8,
                    height: 0.5,
                    rotation: 10.0,
                    mode: MaskMode::Add,
                    ..Mask::new(MaskShape::Text)
                },
                text,
            ),
        ],
    );
    let (gpu, cpu, sources) = both(&renderer, &draft, 0);
    agree("drawn masks", &gpu, &cpu);
    // The masks cut: the frame is not the one without them.
    let (plain, _, _) = both(&renderer, &scene(), 0);
    let changed = plain.iter().zip(&gpu).filter(|(a, b)| a != b).count();
    assert!(changed > plain.len() / 20, "{changed}");
    let drawn = sources.iter().find_map(|source| match source {
        GpuSource::Nested(child) => child.layers.iter().find_map(|layer| match &layer.source {
            GpuSource::Cut(masks) => {
                Some(masks.masks.iter().filter(|mask| mask.art.is_some()).count())
            }
            _ => None,
        }),
        _ => None,
    });
    assert_eq!(drawn, Some(3), "{sources:?}");
}

#[test]
fn an_adjustment_layer_matches_over_the_clips_below_it() {
    let Some(renderer) = renderer() else { return };
    let layer = SegmentId::new("layer");
    let draft = apply(
        scene(),
        &[
            Request::AddAdjustment {
                track_id: "look".into(),
                segment_id: layer.clone(),
                material_id: "adj".into(),
                start: Micros(0),
                duration: Micros(1_000_000),
            },
            Request::SetAdjust {
                segment_id: layer.clone(),
                material_id: "warm".into(),
                key: "temperature".to_owned(),
                value: 0.7,
            },
            Request::SetAdjust {
                segment_id: layer.clone(),
                material_id: "fade".into(),
                key: "fade".to_owned(),
                value: 0.4,
            },
            Request::SetColorMask {
                segment_id: layer,
                material_id: "where".into(),
                mask: Some(Mask::new(MaskShape::Circle)),
            },
        ],
    );
    let sources = check(&renderer, "adjustment layer", &draft);
    assert!(
        matches!(
            sources.last(),
            Some(GpuSource::Colour { mask: Some(_), .. })
        ),
        "{sources:?}"
    );
}

#[test]
fn a_bundled_filter_matches_over_the_clips_below_it() {
    let Some(renderer) = renderer() else { return };
    let draft = apply(
        scene(),
        &[Request::AddFilter {
            track_id: "looks".into(),
            segment_id: SegmentId::new("look"),
            material_id: "f".into(),
            start: Micros(0),
            duration: Micros(1_000_000),
            filter_id: "look/bright".to_owned(),
        }],
    );
    check(&renderer, "filter", &draft);
}

/// Every catalog package, published from a scratch folder.
struct Store {
    folder: std::path::PathBuf,
    files: std::collections::BTreeMap<String, Located>,
}

impl Store {
    fn new(label: &str) -> Self {
        let folder =
            std::env::temp_dir().join(format!("cutlass-clip-work-{label}-{}", std::process::id()));
        std::fs::create_dir_all(&folder).expect("folder");
        let mut files = std::collections::BTreeMap::new();
        for row in cutlass_effects::entries() {
            let path = folder.join(row.id);
            std::fs::write(&path, b"zzzz").expect("package");
            files.insert(
                row.id.to_owned(),
                Located {
                    path,
                    size: 4,
                    checksum_hex: None,
                },
            );
        }
        Self { folder, files }
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.folder);
    }
}

impl PackageStore for Store {
    fn locate(&self, id: &ResourceId) -> Result<Located, PackageError> {
        self.files
            .get(id.as_str())
            .cloned()
            .ok_or_else(|| PackageError::Missing {
                id: id.as_str().to_owned(),
            })
    }
}

/// An effect segment running `package` over everything below it, on a row
/// of its own at `row` from the top: rows are drawn bottom first.
fn global(draft: &mut Draft, id: &str, package: &str, row: usize) {
    let mut effect = MaterialEffect::new(id);
    effect.effect_id = package.to_owned();
    draft.materials.effects.push(effect);
    let segment = Segment::new(id, id, TimeRange::new(0, 1_000_000));
    let mut track = Track::main(id);
    track.kind = TrackType::Effect;
    track.segments.push(segment);
    draft.tracks.insert(row, track);
}

/// `package` on the orange clip itself.
fn on_clip(draft: &mut Draft, id: &str, package: &str) {
    let mut effect = MaterialEffect::new(id);
    effect.effect_id = package.to_owned();
    draft.materials.effects.push(effect);
    orange(draft).extra_material_refs.push(id.into());
}

/// `draft` on both paths, which must agree, and differ from `draft`
/// without its packages.
fn packaged(renderer: &Renderer, store: &Store, label: &str, draft: &Draft) -> Vec<GpuSource> {
    let mut unpackaged = draft.clone();
    unpackaged.materials.effects.clear();
    let plain = both_with(renderer, &unpackaged, 300_000, store).1;
    let (gpu, cpu, sources) = both_with(renderer, draft, 300_000, store);
    assert_ne!(cpu, plain, "{label} changes the frame");
    agree(label, &gpu, &cpu);
    sources
}

#[test]
fn effect_packages_over_the_clips_below_match() {
    let Some(renderer) = renderer() else { return };
    let store = Store::new("global");
    // A feathered edge, so pixelating has steps to keep.
    let edged = apply(
        scene(),
        &[Request::SetMask {
            art: None,
            segment_id: clip(),
            material_id: "mask".into(),
            mask: Some(Mask {
                feather: 0.6,
                ..Mask::new(MaskShape::Heart)
            }),
        }],
    );
    // Contrast doubles the edge's one-level rounding, so it runs on the
    // flat clips, which both paths draw alike.
    for (package, base) in [
        (cutlass_effects::INVERT, &edged),
        (cutlass_effects::CONTRAST, &scene()),
        (cutlass_effects::PIXELATE, &edged),
    ] {
        let mut draft = base.clone();
        global(&mut draft, "fx", package, 0);
        let sources = packaged(&renderer, &store, package, &draft);
        assert!(
            matches!(sources.last(), Some(GpuSource::Package(_))),
            "{package}: {sources:?}"
        );
    }
    // Two, with a clip drawn between them.
    let mut draft = scene();
    global(&mut draft, "first", cutlass_effects::PIXELATE, 1);
    global(&mut draft, "second", cutlass_effects::INVERT, 0);
    packaged(&renderer, &store, "pixelate under, invert over", &draft);
}

#[test]
fn a_clips_own_package_runs_after_its_colour_and_mask() {
    let Some(renderer) = renderer() else { return };
    let store = Store::new("clip");
    let mut draft = apply(
        scene(),
        &[
            adjust("exposure", 0.4, "a"),
            Request::SetMask {
                art: None,
                segment_id: clip(),
                material_id: "mask".into(),
                mask: Some(Mask {
                    feather: 0.3,
                    ..Mask::new(MaskShape::Circle)
                }),
            },
        ],
    );
    on_clip(&mut draft, "fx", cutlass_effects::INVERT);
    packaged(&renderer, &store, "inverted clip", &draft);
    let mut faded = scene();
    on_clip(&mut faded, "fx", cutlass_effects::ANIM_IN);
    packaged(&renderer, &store, "fading in", &faded);
}

#[test]
fn a_blend_package_mixes_its_clip_with_the_clips_below() {
    let Some(renderer) = renderer() else { return };
    let store = Store::new("blend");
    for row in cutlass_effects::entries() {
        if !matches!(row.kind, cutlass_effects::PackageKind::Blend(_)) {
            continue;
        }
        let mut draft = scene();
        on_clip(&mut draft, "fx", row.id);
        let (gpu, cpu, sources) = both_with(&renderer, &draft, 300_000, &store);
        agree(row.id, &gpu, &cpu);
        assert!(
            sources
                .iter()
                .any(|source| matches!(source, GpuSource::Blend { .. })),
            "{}: {sources:?}",
            row.id
        );
    }
}

#[test]
fn a_package_the_store_does_not_have_leaves_the_picture() {
    let Some(renderer) = renderer() else { return };
    let store = Store::new("none");
    let mut draft = scene();
    global(&mut draft, "fx", "not-published", 0);
    on_clip(&mut draft, "mul", "not-published-either");
    let (gpu, cpu, sources) = both_with(&renderer, &draft, 300_000, &store);
    assert_eq!(cpu, both_with(&renderer, &scene(), 300_000, &store).1);
    agree("missing", &gpu, &cpu);
    assert!(
        !sources
            .iter()
            .any(|source| matches!(source, GpuSource::Package(_) | GpuSource::Blend { .. })),
        "{sources:?}"
    );
}

/// The orange clip made a compound, shrunk, with `canvas` behind it.
fn compound_over(canvas: cutlass_model::MaterialCanvas) -> Draft {
    let mut draft = apply(
        scene(),
        &[Request::CreateCompound {
            segment_ids: vec![clip()],
            segment_id: "nest".into(),
            material_id: "inside".into(),
        }],
    );
    let nest = draft
        .tracks
        .iter_mut()
        .flat_map(|track| track.segments.iter_mut())
        .find(|segment| segment.id.as_str() == "nest")
        .expect("the compound");
    nest.clip.scale = cutlass_model::Point::new(0.5, 0.6);
    nest.clip.transform = cutlass_model::Point::new(-0.2, 0.1);
    nest.extra_material_refs.push(canvas.id.clone());
    draft.materials.canvases.push(canvas);
    draft
}

#[test]
fn a_compound_over_a_blurred_copy_of_itself_matches() {
    let Some(renderer) = renderer() else {
        return;
    };
    let plain = compound_over(cutlass_model::MaterialCanvas {
        id: "canvas".into(),
        kind: "canvas_color".to_owned(),
        color: "#00000000".to_owned(),
        ..cutlass_model::MaterialCanvas::default()
    });
    let blurred = compound_over(cutlass_model::MaterialCanvas {
        id: "canvas".into(),
        kind: "canvas_blur".to_owned(),
        blur: 0.1,
        ..cutlass_model::MaterialCanvas::default()
    });
    let before = both(&renderer, &plain, 40_000).1;
    let (gpu, cpu, sources) = both(&renderer, &blurred, 40_000);
    assert_ne!(cpu, before, "the blur changes the frame");
    agree("compound blur", &gpu, &cpu);
    // Drawn as a compound on the GPU, not a picture composed on the CPU.
    assert!(
        sources
            .iter()
            .any(|source| matches!(source, GpuSource::Nested(_))),
        "{sources:?}"
    );
}

/// The scene with a camera over it keeping the canvas plane sharp at full
/// blur, and the orange clip, cut to a hard-edged square so it has an edge
/// to soften, in 3D `z` half widths toward the viewer.
fn focused(z: f64) -> Draft {
    let mut draft = apply(
        scene(),
        &[
            Request::SetMask {
                art: None,
                segment_id: clip(),
                material_id: "mask".into(),
                mask: Some(Mask::new(MaskShape::Rectangle)),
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
            Request::SetCameraFocus {
                segment_id: "camera".into(),
                depth: 0.0,
                blur: 1.0,
            },
        ],
    );
    let space = &mut orange(&mut draft).clip.space;
    space.on = true;
    space.z = z;
    draft
}

#[test]
fn a_clip_off_the_cameras_focus_is_as_soft_on_both_paths() {
    let Some(renderer) = renderer() else {
        return;
    };
    let defocused = |sources: &[GpuSource]| {
        sources.iter().any(|source| match source {
            GpuSource::Nested(child) | GpuSource::Blend { layers: child, .. } => child
                .layers
                .iter()
                .any(|layer| matches!(layer.source, GpuSource::Defocus(_))),
            _ => false,
        })
    };
    // At the focus, the orange clip is as sharp as with no blur.
    let at_focus = focused(0.0);
    let (gpu, cpu, sources) = both(&renderer, &at_focus, 0);
    let mut sharp = at_focus.clone();
    sharp.materials.cameras[0].blur = 0.0;
    assert_eq!(cpu, both(&renderer, &sharp, 0).1, "sharp at its focus");
    agree("at the focus", &gpu, &cpu);
    assert!(!defocused(&sources));
    // Behind it, softened alike; the blue clip, flat, stays sharp.
    let behind = focused(-1.6);
    let plain = {
        let mut sharp = behind.clone();
        sharp.materials.cameras[0].blur = 0.0;
        both(&renderer, &sharp, 0).1
    };
    let (gpu, cpu, sources) = both(&renderer, &behind, 0);
    assert_ne!(cpu, plain, "softened");
    agree("behind the focus", &gpu, &cpu);
    assert!(defocused(&sources), "{sources:?}");
    // Over the canvas's top edge, its turned edge crossing it, the blur
    // reads the picture mirrored there on both paths.
    let mut edge = behind.clone();
    orange(&mut edge).clip.transform.y = 0.85;
    let (gpu, cpu, sources) = both(&renderer, &edge, 0);
    agree("over the edge", &gpu, &cpu);
    assert!(defocused(&sources), "{sources:?}");
    // Tipped back at the focus: sharp across its middle, softer up and
    // down it, alike on both paths.
    let mut tipped = focused(0.0);
    orange(&mut tipped).clip.space.rotation_x = 55.0;
    let (gpu, cpu, sources) = both(&renderer, &tipped, 0);
    agree("tipped", &gpu, &cpu);
    assert!(defocused(&sources), "{sources:?}");
    let mut sharp = tipped.clone();
    sharp.materials.cameras[0].blur = 0.0;
    assert_ne!(cpu, both(&renderer, &sharp, 0).1, "tipped is softened");
    // A small card far behind, a highlight spread into a wide disc of
    // many rows, alike on both paths.
    let mut highlight = focused(-6.0);
    let small = &mut orange(&mut highlight).clip.scale;
    (small.x, small.y) = (0.08, 0.08);
    let (gpu, cpu, sources) = both(&renderer, &highlight, 0);
    agree("a highlight far behind", &gpu, &cpu);
    assert!(defocused(&sources), "{sources:?}");
    // Through irises of five and six blades, the highlight spreads into
    // their shapes alike on both paths, unlike the round one.
    let round = cpu;
    for blades in [5, 6] {
        let mut bladed = highlight.clone();
        bladed.materials.cameras[0].blades = blades;
        let (gpu, cpu, sources) = both(&renderer, &bladed, 0);
        agree(&format!("{blades} blades"), &gpu, &cpu);
        assert!(defocused(&sources), "{sources:?}");
        assert_ne!(cpu, round, "{blades} blades shape it");
    }
    // Softened before it mixes with what is below.
    let screened = apply(
        behind,
        &[Request::SetBlend {
            segment_id: clip(),
            material_id: "mix".into(),
            mode: "blend-screen".to_owned(),
        }],
    );
    let (gpu, cpu, sources) = both(&renderer, &screened, 0);
    agree("softened and screened", &gpu, &cpu);
    assert!(defocused(&sources), "{sources:?}");
}

#[test]
fn a_colour_clip_in_3d_is_a_card_on_both_paths() {
    let Some(renderer) = renderer() else {
        return;
    };
    let mut draft = scene();
    let flat = both(&renderer, &draft, 0).1;
    // Flat, the colour fills the canvas whatever its transform.
    let corner = |rgba: &[u8]| rgba[..3].to_vec();
    assert_eq!(corner(&flat), [0xE0, 0x8A, 0x2C]);
    let space = &mut orange(&mut draft).clip.space;
    space.on = true;
    space.z = -0.3;
    space.rotation_x = 20.0;
    space.rotation_y = -30.0;
    let (gpu, cpu, _) = both(&renderer, &draft, 0);
    agree("a colour card", &gpu, &cpu);
    // In 3D it is a card the canvas's size, shrunk and moved: the blue
    // clip under it shows at the corner, and orange where the card is.
    assert_eq!(corner(&cpu), [0x2A, 0x5F, 0xB0]);
    let middle = ((HEIGHT / 2 * WIDTH + WIDTH / 2 + WIDTH / 10) * 4) as usize;
    assert_eq!(&cpu[middle..middle + 3], [0xE0, 0x8A, 0x2C]);
}

/// [`scene`] with a colour card `colour` on a row of its own over it, a
/// half-size card turned and moved off the middle, taken as the orange
/// clip's track matte by `mode`, inverted with `invert`.
fn matted(colour: &str, mode: cutlass_model::MatteMode, invert: bool) -> Draft {
    let mut draft = scene();
    draft.materials.material_colors.push(MaterialColorConfig {
        id: "window".into(),
        is_color_clip: true,
        solid_color: colour.to_owned(),
        ..MaterialColorConfig::default()
    });
    let mut window = Segment::new("window", "window", TimeRange::new(0, 1_000_000));
    window.clip.space.on = true;
    window.clip.scale = cutlass_model::Point::new(0.5, 0.5);
    window.clip.rotation = 20.0;
    window.clip.transform = cutlass_model::Point::new(-0.2, 0.1);
    let mut row = Track::main("window-row");
    row.segments.push(window);
    draft.tracks.insert(0, row);
    apply(
        draft,
        &[Request::SetMatte {
            segment_id: clip(),
            source_id: Some(SegmentId::new("window")),
            mode,
            invert,
        }],
    )
}

fn pixel(rgba: &[u8], x: u32, y: u32) -> [u8; 3] {
    let at = ((y * WIDTH + x) * 4) as usize;
    [rgba[at], rgba[at + 1], rgba[at + 2]]
}

#[test]
fn a_track_matte_cuts_its_clip_alike_on_both_paths() {
    let Some(renderer) = renderer() else {
        return;
    };
    let window = matted("0xFFFFFFFF", cutlass_model::MatteMode::Alpha, false);
    let (gpu, cpu, sources) = both(&renderer, &window, 40_000);
    agree("an alpha matte", &gpu, &cpu);
    assert!(
        sources
            .iter()
            .any(|source| matches!(source, GpuSource::Nested(child)
                if child.layers.iter().any(|layer| matches!(layer.source, GpuSource::Matte { .. })))),
        "the matte runs on the GPU: {sources:?}"
    );
    // Orange shows inside the window, the blue clip under it outside, and
    // the white window itself is drawn nowhere.
    let (middle_x, middle_y) = (WIDTH / 2 - WIDTH / 10, HEIGHT / 2 - HEIGHT / 20);
    assert_eq!(pixel(&cpu, middle_x, middle_y), [0xE0, 0x8A, 0x2C]);
    assert_eq!(pixel(&cpu, WIDTH - 2, HEIGHT - 2), [0x2A, 0x5F, 0xB0]);
    assert!(
        cpu.chunks(4).all(|pixel| pixel[..3] != [0xFF, 0xFF, 0xFF]),
        "the matte's source is not drawn on its own"
    );
    let luma = matted("0xFF404040", cutlass_model::MatteMode::Luma, true);
    let (gpu, cpu, _) = both(&renderer, &luma, 40_000);
    agree("an inverted luma matte", &gpu, &cpu);
    // Outside the dark window the orange is kept whole; inside, three
    // quarters of it over the blue.
    assert_eq!(pixel(&cpu, WIDTH - 2, HEIGHT - 2), [0xE0, 0x8A, 0x2C]);
    let inside = pixel(&cpu, middle_x, middle_y);
    assert_ne!(inside, [0xE0, 0x8A, 0x2C]);
    assert_ne!(inside, [0x2A, 0x5F, 0xB0]);
}

/// A compound of a green square shape half past its canvas's right
/// edge, halved, moved and turned in 3D: frameless or not.
fn grouped(frameless: bool) -> Draft {
    let mut draft = scene();
    let mut square = cutlass_model::MaterialShape::preset(
        "square".into(),
        cutlass_model::ShapeKind::Rectangle,
        24.0,
        24.0,
    );
    square.color = "#20c040".to_owned();
    draft.materials.shapes.push(square);
    let mut row = Track::main("stickers");
    row.kind = TrackType::Sticker;
    let mut shape = Segment::new("shape", "square", TimeRange::new(0, 1_000_000));
    shape.clip.transform = cutlass_model::Point::new(1.0, 0.0);
    row.segments.push(shape);
    draft.tracks.insert(0, row);
    let mut draft = apply(
        draft,
        &[Request::CreateCompound {
            segment_ids: vec![SegmentId::new("shape")],
            segment_id: "nest".into(),
            material_id: "inside".into(),
        }],
    );
    let nest = draft
        .tracks
        .iter_mut()
        .flat_map(|track| track.segments.iter_mut())
        .find(|segment| segment.id.as_str() == "nest")
        .expect("the compound");
    nest.uniform_scale.value = 0.5;
    nest.clip.transform = cutlass_model::Point::new(-0.3, 0.1);
    nest.clip.space.on = true;
    nest.clip.space.rotation_y = 25.0;
    nest.frameless = frameless;
    draft
}

#[test]
fn a_frameless_compound_matches_on_both_paths() {
    let Some(renderer) = renderer() else {
        return;
    };
    let (gpu, cpu, _) = both(&renderer, &grouped(true), 40_000);
    agree("a frameless compound in 3D", &gpu, &cpu);
    // The half past its canvas's edge is drawn, so more of the square
    // shows than of the compound drawn as one picture cut at that edge.
    let (_, cut, _) = both(&renderer, &grouped(false), 40_000);
    let green = |rgba: &[u8]| {
        rgba.chunks(4)
            .filter(|pixel| pixel[..3] == [0x20, 0xC0, 0x40])
            .count()
    };
    assert!(
        green(&cpu) > green(&cut) + green(&cut) / 2,
        "{} {}",
        green(&cpu),
        green(&cut)
    );
}

/// The orange clip in 3D, turned `turn` degrees and tipped a little, as a
/// slab `thickness` deep with `edge` sides, bent `bend` degrees and pushed
/// by a wave `wave` high, its back hidden or not.
fn solid(thickness: f64, edge: &str, [bend, wave, turn]: [f64; 3], hide: bool) -> Draft {
    apply(
        scene(),
        &[
            Request::SetSpace {
                segment_id: clip(),
                on: true,
                z: 0.0,
                rotation_x: 10.0,
                rotation_y: turn,
            },
            Request::SetThickness {
                segment_id: clip(),
                thickness,
                edge: edge.to_owned(),
            },
            Request::SetBend {
                segment_id: clip(),
                bend,
                wave,
                wave_length: 0.8,
                wave_phase: 30.0,
            },
            Request::SetHideBack {
                segment_id: clip(),
                hide,
            },
        ],
    )
}

#[test]
fn a_thick_bent_or_waved_card_draws_the_same_on_both_paths() {
    let Some(renderer) = renderer() else {
        return;
    };
    for (label, draft, plane) in [
        (
            "thick and turned",
            solid(0.2, "#3060c0", [0.0, 0.0, 50.0], false),
            solid(0.0, "", [0.0, 0.0, 50.0], false),
        ),
        (
            "thick and edge on",
            solid(0.2, "", [0.0, 0.0, 90.0], false),
            solid(0.0, "", [0.0, 0.0, 90.0], false),
        ),
        (
            "thick, its back",
            solid(0.1, "", [0.0, 0.0, 160.0], false),
            solid(0.0, "", [0.0, 0.0, 160.0], false),
        ),
        (
            "thick, its back hidden",
            solid(0.1, "#ff0000", [0.0, 0.0, 160.0], true),
            solid(0.0, "", [0.0, 0.0, 160.0], true),
        ),
        (
            "bent",
            solid(0.0, "", [120.0, 0.0, 20.0], false),
            solid(0.0, "", [0.0, 0.0, 20.0], false),
        ),
        (
            "waved",
            solid(0.0, "", [0.0, 0.15, 0.0], false),
            solid(0.0, "", [0.0, 0.0, 0.0], false),
        ),
        (
            "thick and bent",
            solid(0.1, "", [60.0, 0.0, 30.0], false),
            solid(0.0, "", [0.0, 0.0, 30.0], false),
        ),
    ] {
        let (gpu, cpu, sources) = both(&renderer, &draft, 0);
        agree(label, &gpu, &cpu);
        let (_, flat, plain) = both(&renderer, &plane, 0);
        assert_ne!(cpu, flat, "{label} is not the plane");
        assert!(
            sources.len() > plain.len(),
            "{label}: drawn as faces on the GPU"
        );
    }
}
