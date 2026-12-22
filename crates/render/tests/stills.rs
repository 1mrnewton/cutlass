//! A still photo draws the same frame on the GPU path as on the CPU, and
//! takes the GPU path: placed as RGBA, not read again for every canvas
//! pixel on the CPU each frame.

#![cfg(test)]

use std::fs::File;
use std::path::{Path, PathBuf};

use cutlass_codec::CodecId;
use cutlass_container::{Demux, Input, OpenError, Probe, ProbeResult};
use cutlass_decode::{CodecError, CodecParams, Decoder};
use cutlass_eval::{GpuSource, Micros, OpenClips, ReaderFactory, Snapshot};
use cutlass_model::{Draft, MaterialVideo, Segment, TimeRange};
use cutlass_png::PngDecoder;
use cutlass_render::Renderer;
use cutlass_renderer_software::SoftwareDevice;
use cutlass_still::{StillDemux, StillProbe, still_limits};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 40;

fn renderer() -> Option<Renderer> {
    let renderer = Renderer::for_test().expect("a GPU is required");
    if renderer.is_none() {
        eprintln!("skipped: no GPU");
    }
    renderer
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

/// An 8-bit grey PNG of `grey`, `width` pixels a row, stored uncompressed.
fn grey_png(width: u32, height: u32, grey: &[u8]) -> Vec<u8> {
    fn crc(bytes: &[u8]) -> u32 {
        let mut crc = 0xffff_ffff_u32;
        for byte in bytes {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                crc = if crc & 1 == 1 {
                    (crc >> 1) ^ 0xedb8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }
    fn chunk(out: &mut Vec<u8>, kind: &[u8], data: &[u8]) {
        out.extend_from_slice(&u32::try_from(data.len()).unwrap().to_be_bytes());
        let mut body = kind.to_vec();
        body.extend_from_slice(data);
        out.extend_from_slice(&body);
        out.extend_from_slice(&crc(&body).to_be_bytes());
    }
    let mut raw = Vec::new();
    for row in grey.chunks(width as usize) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let (mut a, mut b) = (1_u32, 0_u32);
    for byte in &raw {
        a = (a + u32::from(*byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    let mut zlib = vec![0x78, 0x01, 1];
    let len = u16::try_from(raw.len()).unwrap();
    zlib.extend_from_slice(&len.to_le_bytes());
    zlib.extend_from_slice(&(!len).to_le_bytes());
    zlib.extend_from_slice(&raw);
    zlib.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut header = Vec::new();
    header.extend_from_slice(&width.to_be_bytes());
    header.extend_from_slice(&height.to_be_bytes());
    header.extend_from_slice(&[8, 0, 0, 0, 0]);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    chunk(&mut out, b"IHDR", &header);
    chunk(&mut out, b"IDAT", &zlib);
    chunk(&mut out, b"IEND", &[]);
    out
}

/// A photo `width` by `height` of fine stripes over a slope, written to
/// a folder of its own.
fn photo(label: &str, width: u32, height: u32) -> PathBuf {
    let folder =
        std::env::temp_dir().join(format!("cutlass-stills-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).expect("folder");
    let grey: Vec<u8> = (0..height)
        .flat_map(|y| {
            (0..width).map(move |x| {
                let stripe = if (x / 2 + y / 3) % 2 == 0 { 70 } else { 0 };
                (x * 150 / width + stripe) as u8
            })
        })
        .collect();
    let path = folder.join("photo.png");
    std::fs::write(&path, grey_png(width, height, &grey)).expect("photo");
    path
}

/// The photo at `path`, shrunk, turned and moved off the middle of a dark
/// canvas, as a drag on the preview leaves it.
fn placed(path: &Path) -> Draft {
    let mut draft = Draft::empty("draft");
    draft.canvas_config.width = WIDTH as i32;
    draft.canvas_config.height = HEIGHT as i32;
    draft.canvas_config.background = Some("#202020".to_owned());
    let mut video = MaterialVideo::new("photo");
    video.path = path.display().to_string();
    draft.materials.videos.push(video);
    let mut segment = Segment::new("photo", "photo", TimeRange::new(0, 1_000_000));
    segment.source_range = Some(TimeRange::new(0, 1_000_000));
    segment.clip.scale = cutlass_model::Point::new(0.7, 0.7);
    segment.clip.transform = cutlass_model::Point::new(0.15, -0.1);
    segment.clip.rotation = 9.0;
    draft.tracks[0].segments.push(segment);
    draft
}

/// The frame on both paths, and the GPU layers' sources.
fn both(renderer: &Renderer, draft: &Draft) -> (Vec<u8>, Vec<u8>, Vec<GpuSource>) {
    both_at(renderer, draft, Micros(0))
}

/// [`both`] at `time`.
fn both_at(renderer: &Renderer, draft: &Draft, time: Micros) -> (Vec<u8>, Vec<u8>, Vec<GpuSource>) {
    let media = stills();
    let snapshot = Snapshot::new(draft);
    let mut device = SoftwareDevice::new();
    let mut clips = OpenClips::new();
    let (width, height) = (
        draft.canvas_config.width.cast_unsigned(),
        draft.canvas_config.height.cast_unsigned(),
    );
    let cpu = cutlass_eval::frame(&snapshot, time, &mut device, &media, &mut clips, 0)
        .expect("cpu frame");
    let layers = cutlass_eval::layers_in(&snapshot, time, &mut device, &media, &mut clips, 0, None)
        .expect("layers");
    let canvas = renderer.canvas(width, height).expect("canvas");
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

#[test]
fn a_placed_photo_matches_on_the_gpu_at_any_size() {
    let Some(renderer) = renderer() else { return };
    // Larger than the canvas, read many times a drawn pixel; about its
    // size; and smaller, stretched.
    for (label, width, height) in [("large", 240, 150), ("even", 64, 40), ("small", 23, 17)] {
        let path = photo(label, width, height);
        let (gpu, cpu, sources) = both(&renderer, &placed(&path));
        // Over the canvas fill, the photo is one RGBA layer of its own
        // size, not a canvas-sized picture drawn on the CPU.
        let sizes: Vec<_> = sources
            .iter()
            .map(|source| match source {
                GpuSource::Rgba(picture) => Some((picture.width(), picture.height())),
                _ => None,
            })
            .collect();
        assert_eq!(sizes, [Some((1, 1)), Some((width, height))], "{label}");
        agree(label, &gpu, &cpu);
        let _ = std::fs::remove_dir_all(path.parent().expect("folder"));
    }
}

/// A photo filled over a white canvas leaves none of it showing down an
/// edge, though its crop rounds to a size a hair narrower than the
/// canvas's shape: 263 rows of a 3 to 4 crop are 197.25 columns.
#[test]
fn a_filled_photo_leaves_no_line_of_the_canvas_at_an_edge() {
    let Some(renderer) = renderer() else { return };
    let (width, height) = (198_u32, 263_u32);
    let path = photo("edge", width, height);
    let mut draft = placed(&path);
    draft.canvas_config.width = 300;
    draft.canvas_config.height = 400;
    draft.canvas_config.background = Some("#ffffff".to_owned());
    draft.materials.videos[0].width = 198;
    draft.materials.videos[0].height = 263;
    draft.tracks[0].segments[0].clip = cutlass_model::Clip::default();
    let mut session = cutlass_session::Session::open(draft);
    session
        .apply(
            0,
            &[cutlass_session::Request::SetFit {
                segment_id: "photo".into(),
                fit: cutlass_session::CanvasFit::Fill,
                focus: None,
            }],
        )
        .expect("filled");
    let (gpu, cpu, _) = both(&renderer, session.draft());
    // The photo is at most 220, the canvas 255.
    for (way, frame) in [("GPU", &gpu), ("CPU", &cpu)] {
        for (index, pixel) in frame.as_chunks::<4>().0.iter().enumerate() {
            assert!(
                pixel[0] < 230,
                "{way}: canvas at {}, {}",
                index % 300,
                index / 300
            );
        }
    }
    let _ = std::fs::remove_dir_all(path.parent().expect("folder"));
}

/// Written as a PPM when `CUTLASS_LOOK` names a folder, to look at.
fn look(name: &str, size: (u32, u32), rgba: &[u8]) {
    let Some(folder) = std::env::var_os("CUTLASS_LOOK") else {
        return;
    };
    let mut bytes = format!("P6 {} {} 255\n", size.0, size.1).into_bytes();
    bytes.extend(
        rgba.as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]]),
    );
    std::fs::write(PathBuf::from(folder).join(format!("{name}.ppm")), bytes).expect("written");
}

/// A photo filling a black canvas of its own shape, cut by `mask`.
fn masked_photo(
    path: &Path,
    (width, height): (u32, u32),
    mask: cutlass_effects::Mask,
    art: Option<cutlass_effects::MaskArt>,
) -> Draft {
    let mut draft = placed(path);
    draft.canvas_config.width = width as i32;
    draft.canvas_config.height = height as i32;
    draft.canvas_config.background = Some("#000000".to_owned());
    draft.materials.videos[0].width = width as i32;
    draft.materials.videos[0].height = height as i32;
    draft.tracks[0].segments[0].clip = cutlass_model::Clip::default();
    let mut session = cutlass_session::Session::open(draft);
    session
        .apply(
            0,
            &[cutlass_session::Request::AddMask {
                segment_id: "photo".into(),
                material_id: "mask".into(),
                mask,
                art,
                color: false,
            }],
        )
        .expect("masked");
    session.draft().clone()
}

/// On a tall photo a line at 45 degrees leans 45 degrees and a round corner
/// is round, on the GPU as on the CPU; a mask saved before that was so is
/// drawn as it was, leaning past 60.
#[test]
fn a_turned_mask_on_a_tall_photo_leans_as_asked_and_an_old_one_as_it_did() {
    use cutlass_effects::{BrushStroke, Mask, MaskArt, MaskShape};
    let Some(renderer) = renderer() else { return };
    let size = (180_u32, 320_u32);
    let path = photo("lean", size.0, size.1);
    let flat = vec![200_u8; (size.0 * size.1) as usize];
    std::fs::write(&path, grey_png(size.0, size.1, &flat)).expect("grey");
    let lit = |frame: &[u8], x: u32, y: u32| frame[((y * size.0 + x) * 4) as usize] > 100;
    let draw = |name: &str, mask: Mask, art: Option<MaskArt>| {
        let (gpu, cpu, _) = both(&renderer, &masked_photo(&path, size, mask, art));
        look(name, size, &gpu);
        for (index, (a, b)) in gpu.iter().zip(&cpu).enumerate() {
            assert!(a.abs_diff(*b) <= 3, "{name}: byte {index}: {a} and {b}");
        }
        gpu
    };
    for (true_shape, lean) in [(true, 45.0_f64), (false, 60.64)] {
        let line = Mask {
            rotation: 45.0,
            true_shape,
            ..Mask::new(MaskShape::Linear)
        };
        let frame = draw(&format!("line-{true_shape}"), line, None);
        // Where the edge crosses two columns.
        let crossing = |x: u32| {
            (1..size.1)
                .find(|&y| lit(&frame, x, y) != lit(&frame, x, y - 1))
                .expect("an edge")
        };
        let rise = f64::from(crossing(60)) - f64::from(crossing(120));
        let degrees = (rise / 60.0).atan().to_degrees();
        assert!((degrees - lean).abs() < 1.0, "{true_shape}: {degrees}");
    }
    // A card's corner takes as much off its side as off its top.
    let card = Mask {
        width: 0.8,
        height: 0.8,
        round: 0.5,
        ..Mask::new(MaskShape::Rectangle)
    };
    let frame = draw("card", card, None);
    let (left, top) = (18, 32);
    let along = (left..90).find(|&x| lit(&frame, x, top + 1)).unwrap() - left;
    let down = (top..160).find(|&y| lit(&frame, left + 1, y)).unwrap() - top;
    assert!(along > 15 && along.abs_diff(down) <= 1, "{along} {down}");
    // A brush's dab is as high as it is wide.
    let dab = MaskArt::Brush {
        strokes: vec![BrushStroke {
            points: vec![[0.0, 0.0]],
            size: 0.8,
            erase: false,
        }],
    };
    let frame = draw("dab", Mask::new(MaskShape::Brush), Some(dab));
    let wide = (0..size.0).filter(|&x| lit(&frame, x, 160)).count();
    let high = (0..size.1).filter(|&y| lit(&frame, 90, y)).count();
    assert!(wide > 20 && wide.abs_diff(high) <= 2, "{wide} by {high}");
    for (name, shape) in [("heart", MaskShape::Heart), ("star", MaskShape::Star)] {
        let soft = Mask {
            rotation: 20.0,
            feather: 0.1,
            ..Mask::new(shape)
        };
        draw(name, soft, None);
    }
    let _ = std::fs::remove_dir_all(path.parent().expect("folder"));
}

/// The photo at `path`, 240 by 150, on a dark canvas with `corners` and a
/// red border.
fn card(path: &Path, corners: f64, border: f64) -> Draft {
    let mut draft = placed(path);
    (draft.canvas_config.width, draft.canvas_config.height) = (240, 200);
    draft.materials.videos[0].width = 240;
    draft.materials.videos[0].height = 150;
    let clip = &mut draft.tracks[0].segments[0];
    clip.clip = cutlass_model::Clip::default();
    clip.edge = Some(cutlass_model::ClipEdge {
        corners,
        border_width: border,
        border_color: "#ff0000".to_owned(),
        ..cutlass_model::ClipEdge::default()
    });
    draft
}

/// A border is as wide as asked inside the clip's edge, the corners are
/// round and clear, and both halve with the clip.
#[test]
fn a_clips_corners_and_border_are_canvas_pixels_that_scale_with_it() {
    let Some(renderer) = renderer() else { return };
    let path = photo("card", 240, 150);
    for scale in [1.0, 0.5] {
        let mut draft = card(&path, 24.0, 12.0);
        draft.tracks[0].segments[0].clip.scale = cutlass_model::Point::new(scale, scale);
        draft.tracks[0].segments[0].uniform_scale.value = scale;
        let (gpu, cpu, _) = both(&renderer, &draft);
        look(&format!("edge-{scale}"), (240, 200), &gpu);
        // A preview at half the size shows the same card, half as large.
        let layers = cutlass_eval::layers_in(
            &Snapshot::new(&draft),
            Micros(0),
            &mut SoftwareDevice::new(),
            &stills(),
            &mut OpenClips::new(),
            0,
            None,
        )
        .expect("layers");
        let small = renderer.canvas(120, 100).expect("canvas");
        renderer.draw_frame_scaled(&small, &layers).expect("draw");
        let small = renderer.read(&small).expect("read");
        let small_at = |x: f64, y: f64| {
            let (x, y) = (60.0 + x * scale / 2.0, 50.0 + y * scale / 2.0);
            small[(y as usize * 120 + x as usize) * 4..][..3].to_vec()
        };
        assert_eq!(small_at(-114.0, 0.0), [255, 0, 0], "small {scale}: border");
        assert_eq!(small_at(-117.0, -73.0), [0x20; 3], "small {scale}: corner");
        for (path, frame) in [("GPU", &gpu), ("CPU", &cpu)] {
            let at = |x: f64, y: f64| {
                let (x, y) = (120.0 + x * scale, 100.0 + y * scale);
                let index = (y as usize * 240 + x as usize) * 4;
                [frame[index], frame[index + 1], frame[index + 2]]
            };
            let (red, dark) = ([255, 0, 0], [0x20; 3]);
            // The card is 240 by 150 round the canvas's middle.
            assert_eq!(at(-119.0, 0.0), red, "{path} {scale}: at the edge");
            assert_eq!(at(-110.0, 0.0), red, "{path} {scale}: 10 in");
            assert_ne!(at(-105.0, 0.0), red, "{path} {scale}: 15 in");
            assert_eq!(at(0.0, 73.0), red, "{path} {scale}: at the foot");
            assert_eq!(at(-117.0, -73.0), dark, "{path} {scale}: a corner");
            assert_eq!(at(0.0, -79.0), dark, "{path} {scale}: past the top");
            // On the corner's own diagonal: 24 round, so 7 px in from it.
            assert_eq!(at(-109.0, -64.0), red, "{path} {scale}: in the bend");
        }
    }
    let _ = std::fs::remove_dir_all(path.parent().expect("folder"));
}

/// Both paths draw the edge alike however the clip is placed and whatever
/// else is on it, and a clip with its edge taken off is drawn as one that
/// never had one.
#[test]
fn a_clips_edge_is_the_same_on_both_paths() {
    let Some(renderer) = renderer() else { return };
    let path = photo("cards", 240, 150);
    let mut cases: Vec<(&str, Draft)> = Vec::new();
    let mut add = |name, change: &dyn Fn(&mut Draft)| {
        let mut draft = card(&path, 30.0, 8.0);
        change(&mut draft);
        cases.push((name, draft));
    };
    let turn = |draft: &mut Draft| {
        let clip = &mut draft.tracks[0].segments[0];
        clip.uniform_scale.value = 0.7;
        clip.clip.scale = cutlass_model::Point::new(0.7, 0.7);
        clip.clip.rotation = 9.0;
        clip.clip.transform = cutlass_model::Point::new(0.15, -0.1);
    };
    add("whole", &|_| {});
    add("turned", &turn);
    add("faded", &|draft| {
        turn(draft);
        draft.tracks[0].segments[0].clip.alpha = 0.5;
    });
    add("cropped", &|draft| {
        turn(draft);
        let crop = &mut draft.materials.videos[0].crop;
        (crop.upper_left_x, crop.lower_left_x) = (0.3, 0.3);
        (crop.upper_right_x, crop.lower_right_x) = (0.7, 0.7);
        (crop.upper_left_y, crop.upper_right_y) = (0.0, 0.0);
        (crop.lower_left_y, crop.lower_right_y) = (1.0, 1.0);
    });
    add("tilted", &|draft| {
        turn(draft);
        let space = &mut draft.tracks[0].segments[0].clip.space;
        space.on = true;
        space.rotation_y = 40.0;
        space.rotation_x = 15.0;
    });
    add("masked", &|draft| {
        turn(draft);
        let mask = cutlass_effects::Mask::new(cutlass_effects::MaskShape::Linear);
        draft
            .materials
            .common_mask
            .push(cutlass_model::RawMaterial {
                id: "round".into(),
                kind: cutlass_effects::MASK.to_owned(),
                fields: mask.to_fields(),
            });
        draft.tracks[0].segments[0]
            .extra_material_refs
            .push("round".into());
    });
    let nest = |draft: &mut Draft| {
        let mut child = draft.clone();
        child.id = cutlass_model::DraftId::new("child");
        child.tracks[0].segments[0].edge = None;
        child.canvas_config.width = 90;
        child.canvas_config.height = 120;
        child.canvas_config.background = Some("#3060a0".to_owned());
        draft.materials.videos.clear();
        draft
            .materials
            .drafts
            .push(cutlass_model::MaterialDraft::compound(
                "photo".into(),
                "Card",
                child,
            ));
    };
    add("compound", &|draft| {
        nest(draft);
        turn(draft);
    });
    add("matte", &|draft| {
        // The card is what shows of a clip filling the canvas.
        turn(draft);
        let mut under = draft.tracks[0].segments[0].clone();
        under.id = cutlass_model::SegmentId::new("under");
        under.edge = None;
        under.clip = cutlass_model::Clip::default();
        under.matte = Some(cutlass_model::Matte::new(
            "photo",
            cutlass_model::MatteMode::Alpha,
            false,
        ));
        let mut track = draft.tracks[0].clone();
        track.id = cutlass_model::TrackId::new("second");
        track.segments = vec![under];
        draft.tracks.push(track);
    });
    for (name, draft) in &cases {
        let (gpu, cpu, _) = both(&renderer, draft);
        look(&format!("edge-{name}"), (240, 200), &gpu);
        for (index, (a, b)) in gpu.iter().zip(&cpu).enumerate() {
            assert!(
                a.abs_diff(*b) <= 3,
                "{name}: byte {index} is {a} on the GPU and {b} on the CPU"
            );
        }
        let mut bare = draft.clone();
        for track in &mut bare.tracks {
            for clip in &mut track.segments {
                clip.edge = None;
            }
        }
        let (plain, _, _) = both(&renderer, &bare);
        assert!(plain != gpu, "{name}: the edge shows");
    }
    let _ = std::fs::remove_dir_all(path.parent().expect("folder"));
}

/// In a transition each side keeps its own corners, on both paths, and the
/// colour work on a clip leaves its border the colour asked.
#[test]
fn a_card_keeps_its_edge_through_a_transition_and_a_grade() {
    let Some(renderer) = renderer() else { return };
    let path = photo("mixed", 240, 150);
    let mut draft = card(&path, 40.0, 10.0);
    let mut second = draft.tracks[0].segments[0].clone();
    second.id = cutlass_model::SegmentId::new("next");
    second.target = TimeRange::new(1_000_000, 1_000_000);
    second.clip.scale = cutlass_model::Point::new(0.5, 0.5);
    second.uniform_scale.value = 0.5;
    if let Some(edge) = second.edge.as_mut() {
        edge.border_color = "#00ff00".to_owned();
    }
    draft.tracks[0].segments.push(second);
    draft
        .materials
        .transitions
        .push(cutlass_model::MaterialTransition {
            id: "blend".into(),
            effect_id: "cutlass-dissolve".to_owned(),
            duration: Micros(500_000),
            is_overlap: false,
            ..cutlass_model::MaterialTransition::default()
        });
    draft.tracks[0].segments[0]
        .extra_material_refs
        .push("blend".into());
    // The first clip is drawn dark: its border is not.
    let mut session = cutlass_session::Session::open(draft);
    let dark = cutlass_session::Request::SetAdjust {
        segment_id: "photo".into(),
        material_id: "adjust".into(),
        key: "brightness".to_owned(),
        value: -1.0,
    };
    session.apply(0, &[dark]).expect("graded");
    let draft = session.draft().clone();
    let (whole, _, _) = both(&renderer, &draft);
    look("edge-graded", (240, 200), &whole);
    assert_eq!(
        whole[(100 * 240 + 4) * 4..][..3],
        [255, 0, 0],
        "a graded card"
    );
    let (gpu, cpu, sources) = both_at(&renderer, &draft, Micros(750_000));
    look("edge-transition", (240, 200), &gpu);
    assert!(
        sources
            .iter()
            .any(|source| matches!(source, GpuSource::Transition { .. })),
        "{sources:?}"
    );
    for (index, (a, b)) in gpu.iter().zip(&cpu).enumerate() {
        assert!(a.abs_diff(*b) <= 3, "byte {index}: {a} and {b}");
    }
    let _ = std::fs::remove_dir_all(path.parent().expect("folder"));
}

/// Corners and a border that are only keyed are drawn as the keys have them
/// at each time, with nothing stored on the clip.
#[test]
fn a_keyed_edge_grows_as_its_keys_say() {
    let Some(renderer) = renderer() else { return };
    let path = photo("keyed", 240, 150);
    let mut draft = card(&path, 0.0, 0.0);
    let clip = &mut draft.tracks[0].segments[0];
    clip.edge = None;
    for (name, end) in [("KFTypeClipCorners", 60.0), ("KFTypeClipBorderWidth", 40.0)] {
        cutlass_model::put_key(clip, name, Micros(0), 0.0);
        cutlass_model::put_key(clip, name, Micros(800_000), end);
    }
    // White, the colour a border has until one is set, from the left edge.
    let wide = |time: i64| {
        let (gpu, cpu, _) = both_at(&renderer, &draft, Micros(time));
        for (index, (a, b)) in gpu.iter().zip(&cpu).enumerate() {
            assert!(a.abs_diff(*b) <= 3, "{time}: byte {index}: {a} and {b}");
        }
        gpu[100 * 240 * 4..]
            .as_chunks::<4>()
            .0
            .iter()
            .take_while(|pixel| **pixel == [255; 4])
            .count()
    };
    assert_eq!([wide(0), wide(400_000), wide(800_000)], [0, 20, 40]);
    let _ = std::fs::remove_dir_all(path.parent().expect("folder"));
}
