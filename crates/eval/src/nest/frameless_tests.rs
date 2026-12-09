//! A frameless compound draws its clips straight onto the canvas below
//! through its pose: nothing is cut at its own canvas's edge, and in 3D its
//! clips turn about its pivot.

use cutlass_engine::ReaderFactory;
use cutlass_model::{
    Draft, MaterialColorConfig, MaterialDraft, MaterialShape, Micros, Segment, ShapeKind,
    TimeRange, Track, TrackType,
};
use cutlass_renderer_software::SoftwareDevice;

use crate::frame::{Snapshot, frame};
use crate::media::OpenClips;

const SIDE: u32 = 32;

fn pixels(draft: &Draft) -> Vec<u8> {
    let mut device = SoftwareDevice::new();
    let media = ReaderFactory::new();
    let mut clips = OpenClips::new();
    frame(
        &Snapshot::new(draft),
        Micros(500_000),
        &mut device,
        &media,
        &mut clips,
        0,
    )
    .expect("frame")
    .rgba
}

fn at(rgba: &[u8], x: u32, y: u32) -> [u8; 4] {
    let start = ((y * SIDE + x) * 4) as usize;
    [
        rgba[start],
        rgba[start + 1],
        rgba[start + 2],
        rgba[start + 3],
    ]
}

/// A square canvas with a red 8 px square shape, its middle `x` half
/// widths right of the canvas's middle.
fn square_at(id: &str, x: f64) -> Draft {
    let mut draft = Draft::empty(id);
    draft.canvas_config.width = SIDE as i32;
    draft.canvas_config.height = SIDE as i32;
    let mut square = MaterialShape::preset("sq".into(), ShapeKind::Rectangle, 8.0, 8.0);
    square.color = "#ff0000".to_owned();
    draft.materials.shapes.push(square);
    let mut row = Track::main("stickers");
    row.kind = TrackType::Sticker;
    let mut segment = Segment::new("shape", "sq", TimeRange::new(0, 1_000_000));
    segment.clip.transform.x = x;
    row.segments.push(segment);
    draft.tracks.push(row);
    draft
}

/// `child` as one compound clip filling a canvas the same size.
fn compound(child: Draft, frameless: bool) -> Draft {
    let mut draft = Draft::empty("parent");
    draft.canvas_config.width = SIDE as i32;
    draft.canvas_config.height = SIDE as i32;
    draft.materials.drafts.push(MaterialDraft {
        id: "nest".into(),
        draft: Some(Box::new(child)),
        ..MaterialDraft::default()
    });
    let mut segment = Segment::new("compound", "nest", TimeRange::new(0, 1_000_000));
    segment.source_range = Some(TimeRange::new(0, 1_000_000));
    segment.frameless = frameless;
    draft.tracks[0].segments.push(segment);
    draft
}

const RED: [u8; 4] = [255, 0, 0, 255];
const CLEAR: [u8; 4] = [0; 4];

#[test]
fn a_frameless_compound_keeps_what_lies_past_its_canvas() {
    // The square sits past the child canvas's right edge, at 40 px.
    let child = square_at("child", 1.5);
    for frameless in [false, true] {
        let mut draft = compound(child.clone(), frameless);
        // Halved, its middle comes to 12 px right of the middle: 28 px.
        draft.tracks[0].segments[0].uniform_scale.value = 0.5;
        let halved = pixels(&draft);
        // Panned left by a quarter of the canvas: 20 px.
        draft.tracks[0].segments[0].clip.transform.x = -0.5;
        let panned = pixels(&draft);
        if frameless {
            assert_eq!(at(&halved, 28, 16), RED);
            assert_eq!(at(&panned, 20, 16), RED);
            assert_eq!(at(&panned, 28, 16), CLEAR);
        } else {
            assert_eq!(at(&halved, 28, 16), CLEAR, "the compound's canvas cuts it");
            assert_eq!(at(&panned, 20, 16), CLEAR);
        }
    }
}

#[test]
fn a_frameless_compound_at_rest_looks_as_it_did() {
    // A square inside the canvas, a colour clip under it and a fade on the
    // compound: drawn alike either way while nothing is cut.
    let mut child = square_at("child", 0.25);
    child.materials.material_colors.push(MaterialColorConfig {
        id: "blue".into(),
        is_color_clip: true,
        solid_color: "0xFF0000FF".to_owned(),
        ..MaterialColorConfig::default()
    });
    child.tracks[0]
        .segments
        .push(Segment::new("under", "blue", TimeRange::new(0, 1_000_000)));
    let mut plain = compound(child.clone(), false);
    plain.tracks[0].segments[0].clip.alpha = 0.5;
    let mut group = plain.clone();
    group.tracks[0].segments[0].frameless = true;
    assert_eq!(pixels(&group), pixels(&plain));
    // Scaled down, the colour clip is a card the compound's size.
    for draft in [&mut plain, &mut group] {
        draft.tracks[0].segments[0].clip.alpha = 1.0;
        draft.tracks[0].segments[0].uniform_scale.value = 0.5;
    }
    let (plain, group) = (pixels(&plain), pixels(&group));
    for (x, y) in [(2, 2), (9, 9), (16, 16), (20, 16), (29, 29)] {
        assert_eq!(at(&group, x, y), at(&plain, x, y), "at {x}, {y}");
    }
}

#[test]
fn a_frameless_compound_in_3d_turns_its_clips_about_its_pivot() {
    // The square a quarter of the canvas right of the middle, in a
    // compound turned 60 degrees about its upright line.
    let mut group = compound(square_at("child", 0.5), true);
    let space = &mut group.tracks[0].segments[0].clip.space;
    space.on = true;
    space.rotation_y = 60.0;
    let turned = red_box(&pixels(&group));
    // Turned about the canvas's middle, its edges 4 and 12 px from it go
    // to 2 and 6 px across and 3.5 and 10.4 px away; the default camera,
    // 44.4 px off with a focal length of 44.4 px, draws them 1.9 and 4.9
    // px right of the middle, and its near edge 3.7 px up and down: the
    // pixels whose centres fall in 17.9 to 20.9 across and 12.3 to 19.7
    // down.
    assert_eq!(
        (turned.0, turned.1, turned.2, turned.3),
        (18, 12, 20, 19),
        "{turned:?}"
    );
    // Not where it would be turned about its own middle.
    let mut own = square_at("own", 0.5);
    let clip = &mut own.tracks[1].segments[0].clip;
    clip.space.on = true;
    clip.space.rotation_y = 60.0;
    assert_ne!(turned, red_box(&pixels(&own)));
}

/// The left, top, right and bottom of the mostly red pixels, and how many.
fn red_box(rgba: &[u8]) -> (u32, u32, u32, u32, usize) {
    let mut out = (SIDE, SIDE, 0, 0, 0);
    for (index, pixel) in rgba.as_chunks::<4>().0.iter().enumerate() {
        if pixel[0] > 128 && pixel[3] > 128 {
            let index = index as u32;
            let (x, y) = (index % SIDE, index / SIDE);
            out = (
                out.0.min(x),
                out.1.min(y),
                out.2.max(x),
                out.3.max(y),
                out.4 + 1,
            );
        }
    }
    out
}

#[test]
fn a_clip_in_3d_inside_keeps_its_depth_in_the_group() {
    // A square nearer the viewer than the compound's plane moves more
    // than the compound when the compound slides: it is seen in the
    // parent's space, not flattened onto the compound's picture.
    let mut child = square_at("child", 0.0);
    let clip = &mut child.tracks[1].segments[0].clip;
    clip.space.on = true;
    clip.space.z = 0.5;
    let mut group = compound(child, true);
    let mut card = group.clone();
    card.tracks[0].segments[0].frameless = false;
    for draft in [&mut group, &mut card] {
        let clip = &mut draft.tracks[0].segments[0].clip;
        clip.space.on = true;
        clip.space.rotation_y = 30.0;
    }
    assert_ne!(pixels(&group), pixels(&card));
}

#[test]
fn a_frameless_compound_inside_another_takes_both_poses() {
    // The square past the edge, in a frameless compound, in a frameless
    // compound halved: it comes to 28 px as if it were in the outer one.
    let mut inner = compound(square_at("child", 1.5), true);
    inner.id = "inner".into();
    let mut outer = compound(inner.clone(), true);
    outer.tracks[0].segments[0].uniform_scale.value = 0.5;
    assert_eq!(at(&pixels(&outer), 28, 16), RED);
    // An inner compound that is not frameless cuts it at its own canvas.
    inner.tracks[0].segments[0].frameless = false;
    let mut cut = compound(inner, true);
    cut.tracks[0].segments[0].uniform_scale.value = 0.5;
    assert_eq!(at(&pixels(&cut), 28, 16), CLEAR);
}

#[test]
fn a_flat_frameless_compound_keeps_its_flat_clips_flat_under_a_camera() {
    // A camera moved right and in: it sees clips in 3D only. The flat
    // square in a flat frameless compound stays put, as the compound's
    // own picture would; in a compound in 3D it is a card the camera sees.
    let with_camera = |mut draft: Draft| {
        let mut row = Track::main("cameras");
        row.kind = TrackType::Camera;
        let mut camera = Segment::new("cam", "cam", TimeRange::new(0, 1_000_000));
        camera.clip.space.on = true;
        camera.clip.space.z = -0.5;
        camera.clip.transform.x = 0.3;
        row.segments.push(camera);
        draft.tracks.insert(0, row);
        draft.materials.cameras.push(cutlass_model::MaterialCamera {
            id: "cam".into(),
            ..cutlass_model::MaterialCamera::default()
        });
        draft
    };
    let flat = compound(square_at("child", 0.25), true);
    let still = pixels(&flat);
    assert_eq!(pixels(&with_camera(flat.clone())), still);
    let mut card = flat;
    card.tracks[0].segments[0].clip.space.on = true;
    assert_eq!(
        pixels(&card),
        still,
        "at rest the default camera sees it flat"
    );
    assert_ne!(pixels(&with_camera(card)), still);
}
