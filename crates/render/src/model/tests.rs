//! The mesh pass on a real GPU, against what the camera and the format say.

use std::sync::Arc;

use cutlass_eval::{FrameLayers, GpuLayer, GpuSource, Micros, ModelFrame, ModelView, model_layer};
use cutlass_glb::testing::{Glb, cube, png};
use cutlass_glb::{Model, Play};
use cutlass_model::{
    Draft, GroupPose, MaterialCamera, Point, Segment, TimeRange, Track, TrackType,
};
use serde_json::{Value, json};

use crate::{RenderError, Renderer, model_store};

pub(super) const WIDTH: u32 = 320;
pub(super) const HEIGHT: u32 = 180;

pub(super) fn renderer() -> Option<Renderer> {
    let renderer = Renderer::for_test().expect("a GPU is required");
    if renderer.is_none() {
        eprintln!("skipped: no GPU");
    }
    renderer
}

pub(super) fn read(glb: &Glb) -> Arc<Model> {
    Arc::new(Model::parse(&glb.bytes()).expect("a model"))
}

/// `model` as a clip of a square picture changed by `change`.
pub(super) fn layer(model: &Arc<Model>, change: impl FnOnce(&mut Draft, &mut Segment)) -> GpuLayer {
    let mut draft = Draft::empty("draft");
    let mut segment = Segment::new("clip", "model", TimeRange::new(0, 1_000_000));
    segment.clip.space.on = true;
    change(&mut draft, &mut segment);
    model_layer(
        &draft,
        &segment,
        Micros(0),
        (WIDTH, HEIGHT),
        (100, 100),
        Arc::clone(model),
        model.pose(0.0, Play::First, true),
    )
    .expect("a layer")
}

pub(super) fn view(layer: &GpuLayer) -> ModelView {
    let GpuSource::Model(frame) = &layer.source else {
        panic!("not a model");
    };
    frame.view
}

fn frame(layers: Vec<GpuLayer>) -> FrameLayers {
    FrameLayers {
        width: WIDTH,
        height: HEIGHT,
        layers,
    }
}

pub(super) struct Picture {
    pub(super) rgba: Vec<u8>,
    width: u32,
}

impl Picture {
    pub(super) fn at(&self, x: u32, y: u32) -> [u8; 4] {
        let at = ((y * self.width + x) * 4) as usize;
        [0, 1, 2, 3].map(|part| self.rgba[at + part])
    }

    pub(super) fn middle(&self) -> [u8; 4] {
        self.at(WIDTH / 2, HEIGHT / 2)
    }

    pub(super) fn shown(&self) -> usize {
        self.rgba.chunks(4).filter(|pixel| pixel[3] > 0).count()
    }
}

pub(super) fn draw(renderer: &Renderer, layers: Vec<GpuLayer>) -> Picture {
    let canvas = renderer.canvas(WIDTH, HEIGHT).expect("a canvas");
    renderer.draw_frame(&canvas, &frame(layers)).expect("drawn");
    Picture {
        rgba: renderer.read(&canvas).expect("read"),
        width: WIDTH,
    }
}

/// `model` at rest, seen from the front.
pub(super) fn front(renderer: &Renderer, model: &Arc<Model>) -> Picture {
    draw(renderer, vec![layer(model, |_, _| {})])
}

pub(super) fn close(label: &str, got: [u8; 4], wanted: [u8; 4], by: u8) {
    let near = got.iter().zip(&wanted).all(|(a, b)| a.abs_diff(*b) <= by);
    assert!(near, "{label}: {got:?} is not {wanted:?}");
}

/// The 8-bit sRGB value of `linear`.
pub(super) fn coded(linear: f64) -> u8 {
    let value = if linear <= 0.003_130_8 {
        linear * 12.92
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    };
    (value * 255.0).round() as u8
}

/// A square two units a side facing the viewer at depth `z`, `material` on
/// it, with its texture upright.
pub(super) fn square(glb: &mut Glb, z: f32, material: usize) -> usize {
    let places = glb.floats(&[
        [-1.0, -1.0, z],
        [1.0, -1.0, z],
        [1.0, 1.0, z],
        [-1.0, 1.0, z],
    ]);
    let normals = glb.floats(&[[0.0, 0.0, 1.0]; 4]);
    let uvs = glb.floats(&[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]);
    let corners = glb.indices(&[0, 1, 2, 0, 2, 3]);
    glb.mesh(json!([{
        "attributes": {"POSITION": places, "NORMAL": normals, "TEXCOORD_0": uvs},
        "indices": corners,
        "material": material,
    }]))
}

/// The colour alone, with no light on it.
fn unlit(mut material: Value) -> Value {
    material["extensions"] = json!({"KHR_materials_unlit": {}});
    material
}

pub(super) fn plain(color: [f64; 4]) -> Value {
    unlit(json!({"pbrMetallicRoughness": {"baseColorFactor": color}}))
}

/// Squares one behind another, each a depth and a material.
pub(super) fn squares(list: &[(f32, Value)]) -> Glb {
    let mut glb = Glb::new();
    for (z, material) in list {
        let material = glb.push("materials", material.clone());
        let mesh = square(&mut glb, *z, material);
        glb.root(json!({"mesh": mesh}));
    }
    glb
}

/// A square with a texture of `rgba`, and `change` made to its material.
fn textured(
    (width, height): (u32, u32),
    rgba: &[u8],
    filter: Option<u32>,
    change: Value,
) -> Arc<Model> {
    let mut glb = Glb::new();
    let texture = glb.texture(&png(width, height, rgba).expect("a png"));
    if let Some(filter) = filter {
        let sampler = glb.push(
            "samplers",
            json!({"magFilter": filter, "minFilter": filter, "wrapS": 33071, "wrapT": 33071}),
        );
        glb.json["textures"][texture]["sampler"] = json!(sampler);
    }
    let mut material = unlit(json!({
        "pbrMetallicRoughness": {"baseColorTexture": {"index": texture}},
    }));
    for (key, value) in change.as_object().expect("an object") {
        material[key] = value.clone();
    }
    let material = glb.push("materials", material);
    let mesh = square(&mut glb, 0.0, material);
    glb.root(json!({"mesh": mesh}));
    read(&glb)
}

const NEAREST: Option<u32> = Some(9728);

type Change = fn(&mut Draft, &mut Segment);

fn posed(_: &mut Draft, segment: &mut Segment) {
    let clip = &mut segment.clip;
    clip.rotation = 15.0;
    clip.transform = Point::new(0.2, -0.1);
    clip.space.z = 0.2;
    clip.space.rotation_x = 25.0;
    clip.space.rotation_y = -40.0;
}

fn filmed(draft: &mut Draft, segment: &mut Segment) {
    posed(draft, segment);
    let mut row = Track::main("cameras");
    row.kind = TrackType::Camera;
    let mut held = Segment::new("cam", "cam", TimeRange::new(0, 1_000_000));
    held.clip.space.on = true;
    held.clip.transform = Point::new(0.3, -0.2);
    held.clip.space.z = -0.4;
    held.clip.space.rotation_x = 8.0;
    held.clip.space.rotation_y = 12.0;
    held.clip.rotation = -20.0;
    row.segments.push(held);
    draft.tracks.push(row);
    draft.materials.cameras.push(MaterialCamera {
        id: "cam".into(),
        lens: 35.0,
        ..MaterialCamera::default()
    });
}

fn own_camera(draft: &mut Draft, segment: &mut Segment) {
    posed(draft, segment);
    segment.clip.space.own_lens = 20.0;
}

fn grouped(draft: &mut Draft, segment: &mut Segment) {
    filmed(draft, segment);
    draft.group_pose = Some(GroupPose {
        linear: [[0.0, -0.7, 0.0], [0.7, 0.0, 0.0], [0.0, 0.0, 0.7]],
        offset: [30.0, -10.0, 20.0],
        in_space: true,
    });
}

const VIEWS: [(&str, Change); 5] = [
    ("at rest", |_, _| {}),
    ("posed", posed),
    ("the scene's camera", filmed),
    ("its own camera", own_camera),
    ("in a frameless compound", grouped),
];

/// The outline around `points`, counter-clockwise as y runs down.
pub(super) fn hull(mut points: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    points.sort_by(|a, b| a.partial_cmp(b).expect("numbers"));
    let half = |points: &mut dyn Iterator<Item = (f64, f64)>| {
        let mut line: Vec<(f64, f64)> = Vec::new();
        for p in points {
            while let [.., a, b] = line[..] {
                if (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0) > 0.0 {
                    break;
                }
                line.pop();
            }
            line.push(p);
        }
        line.pop();
        line
    };
    let mut line = half(&mut points.iter().copied());
    line.extend(half(&mut points.iter().rev().copied()));
    line
}

/// How far `p` is inside the outline; below 0 outside it.
pub(super) fn inside(hull: &[(f64, f64)], p: (f64, f64)) -> f64 {
    (0..hull.len())
        .map(|at| {
            let (a, b) = (hull[at], hull[(at + 1) % hull.len()]);
            let (x, y) = (b.0 - a.0, b.1 - a.1);
            (x * (p.1 - a.1) - y * (p.0 - a.0)) / x.hypot(y)
        })
        .fold(f64::INFINITY, f64::min)
}

/// A cube's corners as the camera has them, drawn at `scale` of the canvas.
fn outline(view: &ModelView, scale: f64) -> Vec<(f64, f64)> {
    let corners = (0..8).map(|corner| {
        let at = [0, 1, 2].map(|axis| if corner >> axis & 1 == 0 { -1.0 } else { 1.0 });
        let (x, y) = view.project(at).expect("ahead");
        (x * scale, y * scale)
    });
    hull(corners.collect())
}

/// Checks each pixel against the outline: a sample lies at most this far
/// from its pixel's middle, so one farther in is covered and one farther out
/// is not. A corner drawn half a pixel off moves an edge past some of them.
pub(super) fn agrees(label: &str, picture: &Picture, outline: &[(f64, f64)]) {
    const REACH: f64 = 0.55;
    let (mut full, mut part) = (0, 0);
    for (at, pixel) in picture.rgba.chunks(4).enumerate() {
        let (x, y) = (at as u32 % picture.width, at as u32 / picture.width);
        let depth = inside(outline, (f64::from(x) + 0.5, f64::from(y) + 0.5));
        if depth > REACH {
            assert_eq!(pixel[3], 255, "{label}: {x}, {y} is {depth} inside");
            full += 1;
        } else if depth < -REACH {
            assert_eq!(pixel[3], 0, "{label}: {x}, {y} is {depth} outside");
        } else {
            part += usize::from(pixel[3] > 0 && pixel[3] < 255);
        }
    }
    assert!(full > 1_000, "{label}: only {full} pixels");
    // An edge straight along a row of pixels may cover them all.
    let straight = outline
        .iter()
        .any(|a| outline.iter().any(|b| a != b && (a.1 - b.1).abs() < 1e-9));
    assert!(
        straight || part > 30,
        "{label}: only {part} soft edge pixels"
    );
}

#[test]
fn a_cubes_corners_land_where_the_camera_puts_them() {
    let Some(renderer) = renderer() else { return };
    let model = read(&cube(json!({})));
    for (label, change) in VIEWS {
        let layer = layer(&model, change);
        let outline = outline(&view(&layer), 1.0);
        agrees(label, &draw(&renderer, vec![layer]), &outline);
    }
}

/// The check above is a real one: half a pixel is enough to fail it.
#[test]
#[should_panic(expected = "nudged")]
fn half_a_pixel_off_is_noticed() {
    let Some(renderer) = renderer() else {
        panic!("nudged: no GPU to check on");
    };
    let model = read(&cube(json!({})));
    let layer = layer(&model, posed);
    let outline: Vec<_> = outline(&view(&layer), 1.0)
        .into_iter()
        .map(|(x, y)| (x + 0.5, y))
        .collect();
    agrees("nudged", &draw(&renderer, vec![layer]), &outline);
}

#[test]
fn a_reduced_preview_has_the_same_layout() {
    let Some(renderer) = renderer() else { return };
    let model = read(&cube(json!({})));
    let layer = layer(&model, filmed);
    let outline = outline(&view(&layer), 0.5);
    let canvas = renderer.canvas(WIDTH / 2, HEIGHT / 2).expect("a canvas");
    renderer
        .draw_frame_scaled(&canvas, &frame(vec![layer]))
        .expect("drawn");
    let picture = Picture {
        rgba: renderer.read(&canvas).expect("read"),
        width: WIDTH / 2,
    };
    agrees("at half size", &picture, &outline);
}

#[test]
fn what_is_near_hides_what_is_far_in_any_order() {
    let Some(renderer) = renderer() else { return };
    let red = || (0.5, plain([1.0, 0.0, 0.0, 1.0]));
    let blue = || (-0.5, plain([0.0, 0.0, 1.0, 1.0]));
    let first = front(&renderer, &read(&squares(&[red(), blue()])));
    let last = front(&renderer, &read(&squares(&[blue(), red()])));
    assert_eq!(first.middle(), [255, 0, 0, 255]);
    assert_eq!(first.rgba, last.rgba);
    // Seen from behind, by two-sided squares, the other one is in front.
    let both = |mut square: (f32, Value)| {
        square.1["doubleSided"] = json!(true);
        square
    };
    let model = read(&squares(&[both(red()), both(blue())]));
    let turned = layer(&model, |_, segment| {
        segment.clip.space.rotation_y = 180.0;
    });
    assert_eq!(draw(&renderer, vec![turned]).middle(), [0, 0, 255, 255]);
}

#[test]
fn a_texture_keeps_its_colours_through_linear_light() {
    let Some(renderer) = renderer() else { return };
    for color in [
        [0, 0, 0],
        [255, 255, 255],
        [200, 100, 50],
        [3, 12, 24],
        [128, 64, 190],
        [250, 251, 1],
    ] {
        let [r, g, b] = color;
        let model = textured((2, 2), &[r, g, b, 255].repeat(4), None, json!({}));
        close(
            "a flat colour",
            front(&renderer, &model).middle(),
            [r, g, b, 255],
            1,
        );
    }
    // A factor is linear.
    let model = read(&squares(&[(0.0, plain([0.5, 0.2, 0.001, 1.0]))]));
    let wanted = [coded(0.5), coded(0.2), coded(0.001), 255];
    close("a factor", front(&renderer, &model).middle(), wanted, 1);
}

#[test]
fn a_vertex_colour_and_a_moved_texture_are_used() {
    let Some(renderer) = renderer() else { return };
    let mut glb = squares(&[(0.0, plain([1.0; 4]))]);
    let colors = glb.floats(&[[0.25_f32, 0.5, 1.0]; 4]);
    glb.json["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"] = json!(colors);
    let wanted = [coded(0.25), coded(0.5), 255, 255];
    close(
        "a vertex colour",
        front(&renderer, &read(&glb)).middle(),
        wanted,
        1,
    );

    // Four texels; the square shows only the one the transform goes to.
    let texels = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
    ];
    let whole = textured((2, 2), &texels.concat(), NEAREST, json!({}));
    let picture = front(&renderer, &whole);
    let (x, y) = (WIDTH / 2, HEIGHT / 2);
    for (index, (dx, dy)) in [(-20, -20), (20, -20), (-20, 20), (20, 20)]
        .into_iter()
        .enumerate()
    {
        let at = picture.at(x.saturating_add_signed(dx), y.saturating_add_signed(dy));
        assert_eq!(at, texels[index], "texel {index} is upright");
        let offset = [0.5 * (index % 2) as f64, 0.5 * (index / 2) as f64];
        let part = textured(
            (2, 2),
            &texels.concat(),
            NEAREST,
            json!({"pbrMetallicRoughness": {"baseColorTexture": {"index": 0, "extensions": {
                "KHR_texture_transform": {"offset": offset, "scale": [0.5, 0.5]},
            }}}}),
        );
        let picture = front(&renderer, &part);
        assert_eq!(
            picture.at(x - 20, y - 20),
            texels[index],
            "moved to {index}"
        );
        assert_eq!(
            picture.at(x + 20, y + 20),
            texels[index],
            "moved to {index}"
        );
    }
}

#[test]
fn see_through_squares_mix_in_linear_light_from_the_farthest() {
    let Some(renderer) = renderer() else { return };
    let glass = |z, color: [f64; 3]| {
        let mut material = plain([color[0], color[1], color[2], 0.5]);
        material["alphaMode"] = json!("BLEND");
        (z, material)
    };
    let green = || glass(0.0, [0.0, 1.0, 0.0]);
    let red = || glass(-0.5, [1.0, 0.0, 0.0]);

    // Alone, on a clear canvas: half there, at its own colour.
    let alone = front(&renderer, &read(&squares(&[green()])));
    close("alone", alone.middle(), [0, 128, 0, 128], 1);

    // Two: green over red, whichever the file has first.
    let one = front(&renderer, &read(&squares(&[green(), red()])));
    let other = front(&renderer, &read(&squares(&[red(), green()])));
    let shown = |linear: f64| (f64::from(coded(linear / 0.75)) * 0.75).round() as u8;
    close("two", one.middle(), [shown(0.25), shown(0.5), 0, 191], 1);
    assert_eq!(one.rgba, other.rgba);

    // Over a solid one it is all there; behind one it is not seen.
    let wall = |z| (z, plain([1.0, 0.0, 0.0, 1.0]));
    let over = front(&renderer, &read(&squares(&[green(), wall(-0.5)])));
    close("over", over.middle(), [coded(0.5), coded(0.5), 0, 255], 1);
    let behind = front(&renderer, &read(&squares(&[wall(0.5), green()])));
    assert_eq!(behind.middle(), [255, 0, 0, 255]);

    // The clip's own opacity fades what was drawn.
    let model = read(&squares(&[wall(0.0)]));
    let faded = layer(&model, |_, segment| segment.clip.alpha = 0.4);
    close(
        "faded",
        draw(&renderer, vec![faded]).middle(),
        [102, 0, 0, 102],
        1,
    );
}

#[test]
fn a_two_sided_glass_box_shows_its_far_side_through_its_near_one() {
    let Some(renderer) = renderer() else { return };
    let mut material = plain([1.0, 1.0, 1.0, 0.5]);
    material["alphaMode"] = json!("BLEND");
    let one = front(&renderer, &read(&cube(material.clone())));
    close("one side", one.middle(), [128; 4], 1);
    material["doubleSided"] = json!(true);
    let two = front(&renderer, &read(&cube(material)));
    close("two sides", two.middle(), [191; 4], 1);
}

#[test]
fn a_cut_out_shows_where_its_alpha_reaches_the_cutoff() {
    let Some(renderer) = renderer() else { return };
    let (x, y) = (WIDTH / 2, HEIGHT / 2);
    // Clear on the left, a colour that is all there on the right.
    let texels = [[9, 9, 9, 0], [200, 100, 50, 255]].concat();
    let mask = json!({"alphaMode": "MASK"});
    let picture = front(&renderer, &textured((2, 1), &texels, NEAREST, mask.clone()));
    assert_eq!(picture.at(x - 30, y), [0; 4]);
    close("shown", picture.at(x + 30, y), [200, 100, 50, 255], 1);
    // What a cut-out shows is all there, and hides what is behind it.
    for (alpha, cutoff, shown) in [
        (0.6, 0.5, true),
        (0.5, 0.5, true),
        (0.4, 0.5, false),
        (0.3, 0.2, true),
        (1.0, 1.0, true),
        (0.0, 0.0, true),
        (1.0, 1.5, false),
    ] {
        let mut material = plain([1.0, 1.0, 1.0, alpha]);
        material["alphaMode"] = json!("MASK");
        material["alphaCutoff"] = json!(cutoff);
        let wall = (-0.5, plain([1.0, 0.0, 0.0, 1.0]));
        let picture = front(&renderer, &read(&squares(&[(0.0, material), wall])));
        let wanted = if shown { [255; 4] } else { [255, 0, 0, 255] };
        assert_eq!(picture.middle(), wanted, "{alpha} at a cutoff of {cutoff}");
    }
    // The cut itself is as soft as an edge of the mesh, on a texture whose
    // alpha rises across it.
    let picture = front(&renderer, &textured((2, 1), &texels, Some(9729), mask));
    let soft = |y: u32| {
        (x - 60..x + 60)
            .filter(|&x| (1..255).contains(&picture.at(x, y)[3]))
            .count()
    };
    let tilted = textured(
        (2, 1),
        &texels,
        Some(9729),
        json!({"alphaMode": "MASK", "alphaCutoff": 0.503}),
    );
    let tilted = layer(&tilted, |_, segment| segment.clip.rotation = 20.0);
    let tilted = draw(&renderer, vec![tilted]);
    let soft_rows = (y - 40..y + 40)
        .filter(|&y| (x - 30..x + 30).any(|x| (1..255).contains(&tilted.at(x, y)[3])))
        .count();
    assert!(soft(y) <= 2, "the cut is a pixel wide at most");
    assert!(soft_rows > 40, "only {soft_rows} rows have a soft cut");
}

#[test]
fn a_surface_with_one_side_is_not_seen_from_behind() {
    let Some(renderer) = renderer() else { return };
    let lit = |two_sided: bool| json!({"doubleSided": two_sided});
    let behind = |two_sided| {
        let model = read(&squares(&[(0.0, lit(two_sided))]));
        let layer = layer(&model, |_, segment| segment.clip.space.rotation_y = 180.0);
        draw(&renderer, vec![layer])
    };
    assert_eq!(behind(false).shown(), 0);
    // A two-sided one is lit there as it is from the front.
    let front = front(&renderer, &read(&squares(&[(0.0, lit(true))])));
    let back = behind(true);
    assert!(front.middle()[0] > 100);
    close("its back", back.middle(), front.middle(), 1);
}

/// A cube is the same mirrored, but its triangles run the other way round.
#[test]
fn a_mirrored_model_keeps_its_front_and_its_light() {
    let Some(renderer) = renderer() else { return };
    let model = read(&cube(json!({})));
    let straight = draw(&renderer, vec![layer(&model, posed)]);
    let mut glb = cube(json!({}));
    glb.json["nodes"][0]["scale"] = json!([-1.0, 1.0, 1.0]);
    let node = draw(&renderer, vec![layer(&read(&glb), posed)]);
    let clip = draw(
        &renderer,
        vec![layer(&model, |draft, segment| {
            posed(draft, segment);
            segment.clip.flip.horizontal = true;
        })],
    );
    for (label, picture) in [("its node", node), ("its clip", clip)] {
        assert_eq!(picture.shown(), straight.shown(), "{label}");
        for (a, b) in picture.rgba.iter().zip(&straight.rgba) {
            assert!(a.abs_diff(*b) <= 1, "{label}: {a} against {b}");
        }
    }
}

/// The light stands still while the model turns under it.
#[test]
fn a_face_is_brighter_the_more_it_faces_the_light() {
    let Some(renderer) = renderer() else { return };
    let model = read(&squares(&[(0.0, json!({"doubleSided": true}))]));
    let turned = |degrees: f64| {
        let layer = layer(&model, |_, segment| {
            segment.clip.space.rotation_x = degrees;
        });
        draw(&renderer, vec![layer]).middle()[0]
    };
    // Tipped back it faces up, to the light; tipped forward, away from it.
    let (back, rest, forward) = (turned(35.0), turned(0.0), turned(-60.0));
    assert!(
        back > rest + 5 && rest > forward + 40,
        "{back} {rest} {forward}"
    );
}

/// A node's place, turn and size, and those of the one it hangs from.
#[test]
fn nodes_put_their_meshes_in_their_places() {
    let Some(renderer) = renderer() else { return };
    let mut glb = Glb::new();
    let material = glb.push("materials", plain([1.0, 0.0, 0.0, 1.0]));
    let mesh = square(&mut glb, 0.0, material);
    // A square of side 2, sized to a half, turned an eighth in its plane,
    // three to the right of its parent, which is one up.
    let (sin, cos) = 22.5_f32.to_radians().sin_cos();
    let child = glb.push(
        "nodes",
        json!({
            "mesh": mesh,
            "translation": [3.0, 0.0, 0.0],
            "rotation": [0.0, 0.0, sin, cos],
            "scale": [0.5, 0.5, 0.5],
        }),
    );
    glb.root(json!({"translation": [0.0, 1.0, 0.0], "children": [child]}));
    glb.root(json!({"mesh": mesh, "translation": [-1.0, -1.0, 0.0]}));
    let layer = layer(&read(&glb), |_, _| {});
    let view = view(&layer);
    let picture = draw(&renderer, vec![layer]);
    let shown = |x: f64, y: f64| {
        let (x, y) = view.project([x, y, 0.0]).expect("ahead");
        picture.at(x as u32, y as u32)[3] == 255
    };
    // On its corner it reaches 0.7 along its sides and less between them.
    assert!(shown(3.0, 1.0) && shown(3.6, 1.0) && shown(3.0, 0.4));
    assert!(!shown(3.45, 1.45) && !shown(2.55, 0.55));
    assert!(shown(-1.0, -1.0) && shown(-0.1, -0.1) && !shown(0.5, 0.5));
}

/// A floor that runs from far ahead to far behind the camera shows below the
/// horizon and nowhere else.
#[test]
fn a_floor_through_the_camera_is_cut_there() {
    let Some(renderer) = renderer() else { return };
    let mut glb = Glb::new();
    let mut material = plain([1.0; 4]);
    material["doubleSided"] = json!(true);
    let material = glb.push("materials", material);
    let mesh = square(&mut glb, 0.0, material);
    glb.root(json!({"mesh": mesh}));
    let model = read(&glb);
    // Laid flat, below the camera's middle, and far larger than the canvas.
    let layer = layer(&model, |_, segment| {
        segment.clip.space.rotation_x = 90.0;
        segment.clip.transform.y = -0.6;
        segment.clip.scale = Point::new(60.0, 60.0);
        segment.uniform_scale.on = false;
    });
    let view = view(&layer);
    let behind = (0..4)
        .map(|corner| {
            let at = [corner & 1, corner >> 1].map(|side| f64::from(side) * 2.0 - 1.0);
            view.sees([at[0], at[1], 0.0])[2]
        })
        .filter(|z| *z > 0.0)
        .count();
    assert_eq!(behind, 2, "half of it is behind the camera");
    let picture = draw(&renderer, vec![layer]);
    // The far edge is just under the horizon, which is the middle row.
    let far = view.project([0.0, 1.0, 0.0]).expect("ahead").1;
    assert!(far > 90.0 && far < 96.0, "{far}");
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let alpha = picture.at(x, y)[3];
            if f64::from(y) + 1.1 < far {
                assert_eq!(alpha, 0, "{x}, {y} is over the horizon");
            } else if f64::from(y) - 0.1 > far {
                assert_eq!(alpha, 255, "{x}, {y} is floor");
            }
        }
    }
}

#[test]
fn a_model_behind_the_camera_is_not_drawn() {
    let Some(renderer) = renderer() else { return };
    let model = read(&cube(json!({})));
    let passed = layer(&model, |_, segment| segment.clip.space.z = 4.0);
    assert_eq!(draw(&renderer, vec![passed]).shown(), 0);
    // Around the camera, only the inside of its far walls could show, and
    // they have one side.
    let around = layer(&model, |_, segment| {
        segment.clip.space.z = 50.0 / 18.0;
    });
    assert_eq!(draw(&renderer, vec![around]).shown(), 0);
}

#[test]
fn a_small_copy_of_a_texture_is_its_mean_in_linear_light() {
    let Some(renderer) = renderer() else { return };
    // Black and white by turns, far finer than the canvas shows.
    let side = 1024_u32;
    let checks: Vec<u8> = (0..side * side)
        .flat_map(|at| {
            let on = (at % side + at / side).is_multiple_of(2);
            let value = if on { 255 } else { 0 };
            [value, value, value, 255]
        })
        .collect();
    let picture = front(&renderer, &textured((side, side), &checks, None, json!({})));
    let grey = coded(0.5);
    for (x, y) in [(150, 80), (160, 90), (171, 103)] {
        close("checks", picture.at(x, y), [grey, grey, grey, 255], 2);
    }
    // Clear texels hold black that is never seen; it does not darken the
    // red beside it, also where a side does not halve evenly.
    let side = 777_u32;
    let holes: Vec<u8> = (0..side * side)
        .flat_map(|at| {
            let on = (at % side + at / side).is_multiple_of(2);
            if on { [255, 0, 0, 255] } else { [0, 0, 0, 0] }
        })
        .collect();
    let see_through = json!({"alphaMode": "BLEND"});
    let picture = front(
        &renderer,
        &textured((side, side), &holes, None, see_through),
    );
    for (x, y) in [(150, 80), (160, 90), (171, 103)] {
        let [red, green, blue, alpha] = picture.at(x, y);
        assert!(alpha.abs_diff(128) <= 2, "alpha {alpha}");
        assert!(red.abs_diff(alpha) <= 1 && green == 0 && blue == 0);
    }
}

#[test]
fn a_model_goes_to_the_gpu_once_and_leaves_with_its_last_owner() {
    let Some(renderer) = renderer() else { return };
    let model = textured((64, 64), &[90; 64 * 64 * 4], None, json!({}));
    assert_eq!(renderer.model_bytes(), 0);
    let layers = || vec![layer(&model, |_, _| {}), layer(&model, posed)];
    let first = draw(&renderer, layers());
    let bytes = renderer.model_bytes();
    // Four points, six corners, the texture with a third more, a white texel,
    // the material's numbers, and one empty texel of what bends it.
    let texture = (0..=6)
        .map(|level| (64_u64 >> level).pow(2) * 4)
        .sum::<u64>();
    assert_eq!(
        bytes,
        4 * super::VERTEX + 6 * 4 + texture + 4 + super::LOOK + 16
    );
    let made = renderer.pool.created();
    let second = draw(&renderer, layers());
    assert_eq!(first.rgba, second.rgba);
    assert_eq!(renderer.models.uploads(), 1, "kept for both, and for later");
    assert_eq!(renderer.pool.created(), made, "a frame like the last");
    assert_eq!(renderer.model_bytes(), bytes);

    // A frame without it keeps it; one after its last owner lets it go.
    draw(&renderer, Vec::new());
    assert_eq!(renderer.model_bytes(), bytes);
    drop(model);
    draw(&renderer, Vec::new());
    assert_eq!(renderer.model_bytes(), 0);
}

/// Each model's light is read by the pass right after it and never again.
#[test]
fn one_more_model_takes_no_more_than_its_picture() {
    let Some(renderer) = renderer() else { return };
    let models = [0.2, 0.5, 0.9].map(|red| read(&cube(plain([red, 0.1, 0.0, 1.0]))));
    // Side by side, each with its own shadow.
    let layers = |count: usize| {
        let placed = models.iter().zip([-0.6, 0.0, 0.6]).take(count);
        placed
            .map(|(model, x)| {
                layer(model, |_, segment| {
                    segment.clip.transform.x = x;
                    segment.clip.space.rotation_x = -20.0;
                    segment.clip.scale = Point::new(0.3, 0.3);
                    segment.model = Some(cutlass_model::ModelLook {
                        shadow: true,
                        ..cutlass_model::ModelLook::default()
                    });
                })
            })
            .collect::<Vec<_>>()
    };
    let one = draw(&renderer, layers(1));
    let first = renderer.texture_bytes();
    let all = draw(&renderer, layers(3));
    let canvas = u64::from(WIDTH) * u64::from(HEIGHT) * 4;
    assert_eq!(renderer.texture_bytes() - first, 2 * canvas);
    // Sharing mixes nothing up: it is the three laid over each other.
    let alone = |index: usize| draw(&renderer, vec![layers(3).remove(index)]);
    let apart = [one, alone(1), alone(2)];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let laid = apart.iter().fold([0.0; 4], |under, picture| {
                let over = picture.at(x, y).map(f64::from);
                [0, 1, 2, 3].map(|part| over[part] + under[part] * (1.0 - over[3] / 255.0))
            });
            let laid = laid.map(|part| part.round() as u8);
            close("laid over each other", all.at(x, y), laid, 2);
        }
    }
    for (picture, x) in apart.iter().zip([WIDTH / 5, WIDTH / 2, WIDTH * 4 / 5]) {
        assert!((0..HEIGHT).any(|y| picture.at(x, y)[3] == 255), "{x}");
    }
}

#[test]
fn past_the_cap_the_model_drawn_longest_ago_goes_first() {
    let Some(mut renderer) = renderer() else {
        return;
    };
    let models = [0.2, 0.5, 0.9].map(|red| read(&squares(&[(0.0, plain([red, 0.0, 0.0, 1.0]))])));
    let only = |model| vec![layer(model, |_, _| {})];
    draw(&renderer, only(&models[0]));
    let one = renderer.model_bytes();
    // Room for two.
    renderer.models = model_store::Store::new(one * 2);
    for (model, uploads) in [(0, 1), (1, 2), (0, 2), (2, 3), (0, 3), (1, 4)] {
        let picture = draw(&renderer, only(&models[model]));
        assert_eq!(renderer.models.uploads(), uploads, "after {model}");
        assert!(renderer.model_bytes() <= one * 2);
        let red = coded([0.2, 0.5, 0.9][model]);
        close("its own colour", picture.middle(), [red, 0, 0, 255], 1);
    }
    // One frame that needs more than there is room for has it.
    renderer.models = model_store::Store::new(1);
    let all = || models.iter().flat_map(only).collect::<Vec<_>>();
    draw(&renderer, all());
    draw(&renderer, all());
    assert_eq!(renderer.models.uploads(), 3);
}

#[test]
fn a_model_past_what_a_buffer_holds_is_refused_by_its_size() {
    let model = read(&cube(json!({})));
    let points: usize = model.meshes[0].primitives[0].positions.len();
    let exact = points as u64 * super::VERTEX;
    assert!(super::packed(&model, exact).is_ok());
    let Err(RenderError::Model(reason)) = super::packed(&model, exact - 1) else {
        panic!("it was packed");
    };
    assert!(reason.contains("this GPU takes"), "{reason}");
}

/// A window asks at each repaint, and an upload takes long.
#[test]
fn a_refused_model_is_not_sent_again_at_the_next_frame() {
    let store = model_store::Store::new(1);
    let [model, other] = [0, 1].map(|_| read(&cube(json!({}))));
    let tried = std::cell::Cell::new(0);
    let ask = |model: &Arc<Model>| {
        let refused = store.of(model, || {
            tried.set(tried.get() + 1);
            Err(RenderError::Model("too large".to_owned()))
        });
        assert!(matches!(refused, Err(RenderError::Model(reason)) if reason == "too large"));
    };
    for _ in 0..4 {
        ask(&model);
    }
    assert_eq!(tried.get(), 1);
    ask(&other);
    assert_eq!(tried.get(), 2);
    // Read again, it is another model and is tried.
    ask(&read(&cube(json!({}))));
    assert_eq!(tried.get(), 3);
}

/// Ask as a preview does at each frame, until the model is there.
fn arrive(renderer: &Arc<Renderer>, model: &Arc<Model>) {
    let started = std::time::Instant::now();
    while !renderer.model_ready(model) {
        assert!(started.elapsed().as_secs() < 60, "it never came");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// Packing a large model on the thread that draws froze the window for as
/// long.
#[test]
fn a_model_asked_for_ahead_is_sent_by_another_thread_and_drawn_the_same() {
    let Some(renderer) = renderer() else { return };
    let renderer = Arc::new(renderer);
    let picture: Vec<u8> = (0..300 * 200 * 4_u32).map(|at| (at % 251) as u8).collect();
    let model = || textured((300, 200), &picture, None, json!({}));
    let wanted = front(&renderer, &model());
    let model = model();
    assert_eq!(renderer.models.uploads(), 1);
    assert!(!renderer.model_ready(&model), "the frame is not to wait");
    arrive(&renderer, &model);
    assert!(!renderer.model_coming(&model));
    assert_eq!(renderer.models.uploads(), 2);
    let got = front(&renderer, &model);
    assert_eq!(renderer.models.uploads(), 2, "the frame sent nothing");
    assert_eq!(got.rgba, wanted.rgba);

    // One nobody waits for any more does not stay.
    let gone = read(&cube(json!({})));
    // Held back until then: one sent before it is let go stays until a
    // frame is drawn, and none is here.
    let turn = renderer.sending.lock().unwrap();
    assert!(!renderer.model_ready(&gone));
    let left = Arc::downgrade(&gone);
    drop(gone);
    drop(turn);
    while left.strong_count() > 0 {
        std::thread::yield_now();
    }
    let started = std::time::Instant::now();
    while renderer.models.entries() > 1 {
        assert!(started.elapsed().as_secs() < 60, "it stays");
        std::thread::yield_now();
    }
}

/// Where two models are more than there is room for, each sent ahead must
/// not push out the other, or no frame would ever have both.
#[test]
fn models_asked_for_together_stay_until_their_frame() {
    let Some(mut renderer) = renderer() else {
        return;
    };
    renderer.models = model_store::Store::new(1);
    let renderer = Arc::new(renderer);
    let models = [0.2, 0.5].map(|red| read(&cube(plain([red, 0.0, 0.0, 1.0]))));
    for _ in 0..2_000 {
        let ready = models.each_ref().map(|model| renderer.model_ready(model));
        // Meanwhile the preview draws the rest.
        draw(&renderer, Vec::new());
        if ready == [true; 2] {
            let uploads = renderer.models.uploads();
            assert!(uploads <= 4, "{uploads}");
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    panic!("they never came together");
}

#[test]
fn a_model_refused_ahead_of_its_frame_is_the_frames_to_explain() {
    let store = model_store::Store::new(1);
    let model = read(&cube(json!({})));
    assert_eq!(store.stand(&model), model_store::Stand::Wanted(false));
    assert_eq!(store.stand(&model), model_store::Stand::Coming);
    assert!(store.coming(&model));
    let refused = Err(RenderError::Model("too large".to_owned()));
    store.arrived(Arc::clone(&model), Some(refused));
    assert_eq!(store.stand(&model), model_store::Stand::Ready);
    let error = store.of(&model, || panic!("it was tried")).unwrap_err();
    assert!(matches!(error, RenderError::Model(reason) if reason == "too large"));
    // A thread that died says so too, and is not started at each frame.
    let other = read(&cube(json!({})));
    assert_eq!(store.stand(&other), model_store::Stand::Wanted(false));
    store.arrived(Arc::clone(&other), None);
    assert_eq!(store.stand(&other), model_store::Stand::Ready);
    assert!(store.of(&other, || panic!("it was tried")).is_err());
}

#[test]
fn a_renderer_at_rest_holds_no_pictures_and_no_model_nobody_has() {
    let Some(renderer) = renderer() else { return };
    let [kept, gone] = [0, 1].map(|_| textured((64, 64), &[90; 64 * 64 * 4], None, json!({})));
    let wanted = front(&renderer, &kept);
    let one = renderer.model_bytes();
    front(&renderer, &gone);
    drop(gone);
    assert!(renderer.texture_bytes() > 0);
    renderer.rest();
    assert_eq!(renderer.texture_bytes(), 0);
    assert_eq!(renderer.model_bytes(), one);
    assert_eq!(front(&renderer, &kept).rgba, wanted.rgba);
}

#[test]
fn a_copy_that_was_changed_is_a_model_of_its_own() {
    let Some(renderer) = renderer() else { return };
    let model = read(&squares(&[(0.0, plain([1.0, 0.0, 0.0, 1.0]))]));
    draw(&renderer, vec![layer(&model, |_, _| {})]);
    let mut changed = Model::clone(&model);
    for position in &mut changed.meshes[0].primitives[0].positions {
        position[0] *= 0.25;
    }
    let narrow = draw(&renderer, vec![layer(&Arc::new(changed), |_, _| {})]);
    assert_eq!(narrow.at(WIDTH / 2 + 40, HEIGHT / 2), [0; 4]);
    assert_eq!(narrow.middle(), [255, 0, 0, 255]);
}

#[test]
fn a_gpu_that_cannot_draw_models_says_so() {
    let Some(mut renderer) = renderer() else {
        return;
    };
    let pool = Arc::clone(&renderer.pool);
    let device = renderer.device().clone();
    // No device takes three samples a pixel.
    let refused = super::Meshes::sampled(&device, pool, 3)
        .err()
        .expect("refused");
    assert!(refused.starts_with("this GPU cannot draw 3D models ("));
    renderer.model = crate::on_use::OnUse::new("model", move || Err(refused.clone()));
    let model = read(&cube(json!({})));
    let canvas = renderer.canvas(WIDTH, HEIGHT).expect("a canvas");
    let error = renderer
        .draw_frame(&canvas, &frame(vec![layer(&model, |_, _| {})]))
        .expect_err("refused");
    assert!(matches!(error, RenderError::Model(_)));
    assert!(error.to_string().contains("this GPU cannot draw 3D models"));
    // Frames with no model still draw.
    renderer
        .draw_frame(&canvas, &frame(Vec::new()))
        .expect("drawn");
}

#[test]
fn a_model_laid_out_for_another_canvas_is_refused() {
    let Some(renderer) = renderer() else { return };
    let model = read(&cube(json!({})));
    let mut layer = layer(&model, |_, _| {});
    if let GpuSource::Model(held) = &mut layer.source {
        let mut other = ModelFrame::clone(held);
        other.view.canvas = (WIDTH * 2, HEIGHT);
        *held = Arc::new(other);
    }
    let canvas = renderer.canvas(WIDTH, HEIGHT).expect("a canvas");
    assert!(matches!(
        renderer.draw_frame(&canvas, &frame(vec![layer])),
        Err(RenderError::Size { .. })
    ));
}

/// A part pressed flat, and one shrunk to nothing, break nothing.
#[test]
fn a_node_with_no_depth_or_no_size_is_drawn_as_it_is() {
    let Some(renderer) = renderer() else { return };
    let mut glb = cube(json!({}));
    glb.json["nodes"][0]["scale"] = json!([1.0, 1.0, 0.0]);
    let flat = front(&renderer, &read(&glb));
    assert_eq!(flat.middle()[3], 255);
    assert!(flat.middle()[0] > 60, "lit: {:?}", flat.middle());
    // One more, shrunk to nothing.
    glb.root(json!({"mesh": 0, "scale": [0.0, 0.0, 0.0]}));
    assert_eq!(front(&renderer, &read(&glb)).rgba, flat.rgba);
}
