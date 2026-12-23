//! Models that move, on a real GPU: against the places their animation puts
//! them, and against the same shape worked out here vertex by vertex.

use std::sync::Arc;

use cutlass_eval::{GpuLayer, GpuSource, ModelFrame};
use cutlass_glb::testing::{Glb, png};
use cutlass_glb::{Model, Play, Pose};
use serde_json::{Value, json};

use super::light_tests::{surface, under};
use super::tests::{
    HEIGHT, Picture, WIDTH, agrees, close, coded, draw, front, hull, inside, layer, plain, read,
    renderer, view,
};
use crate::Renderer;

const IDENTITY: [f32; 16] = super::IDENTITY;

/// What a target adds to the places, and to the normals.
type Adds = (Vec<[f32; 3]>, Option<Vec<[f32; 3]>>);

/// What a file says of a mesh, more of it than most tests use.
#[derive(Clone, Default)]
struct Shape {
    points: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    corners: Vec<u32>,
    /// Sets of four joints and their weights.
    sets: Vec<Vec<([u16; 4], [f32; 4])>>,
    targets: Vec<Adds>,
}

impl Shape {
    /// A flat grid in the plane z = 0 from `low` to `high`, facing the
    /// viewer.
    fn grid(low: [f32; 2], high: [f32; 2], steps: [u32; 2]) -> Self {
        let mut out = Self::default();
        for y in 0..=steps[1] {
            for x in 0..=steps[0] {
                let along = [x as f32 / steps[0] as f32, y as f32 / steps[1] as f32];
                let at = [0, 1].map(|side| low[side] + (high[side] - low[side]) * along[side]);
                out.points.push([at[0], at[1], 0.0]);
                out.normals.push([0.0, 0.0, 1.0]);
                out.uvs.push([along[0], 1.0 - along[1]]);
            }
        }
        for y in 0..steps[1] {
            for x in 0..steps[0] {
                let at = y * (steps[0] + 1) + x;
                let over = at + steps[0] + 1;
                out.corners
                    .extend([at, at + 1, over + 1, at, over + 1, over]);
            }
        }
        out
    }

    /// Each vertex's joints and their weights, from where it is.
    fn pulled(mut self, by: impl Fn([f32; 3]) -> ([u16; 4], [f32; 4])) -> Self {
        self.sets
            .push(self.points.iter().copied().map(by).collect());
        self
    }

    /// One more target, which takes each vertex and its normal elsewhere.
    fn target(mut self, to: impl Fn([f32; 3]) -> ([f32; 3], [f32; 3])) -> Self {
        let (mut places, mut turns) = (Vec::new(), Vec::new());
        for (point, normal) in self.points.iter().zip(&self.normals) {
            let (place, turned) = to(*point);
            places.push([0, 1, 2].map(|side| place[side] - point[side]));
            turns.push([0, 1, 2].map(|side| turned[side] - normal[side]));
        }
        self.targets.push((places, Some(turns)));
        self
    }

    /// The primitive in `glb`, with `material` on it.
    fn part(&self, glb: &mut Glb, material: Value) -> Value {
        let mut attributes = json!({
            "POSITION": glb.floats(&self.points),
            "NORMAL": glb.floats(&self.normals),
            "TEXCOORD_0": glb.floats(&self.uvs),
        });
        for (number, set) in self.sets.iter().enumerate() {
            let joints: Vec<u8> = set
                .iter()
                .flat_map(|(joints, _)| joints.iter().flat_map(|joint| joint.to_le_bytes()))
                .collect();
            let weights: Vec<[f32; 4]> = set.iter().map(|(_, weights)| *weights).collect();
            attributes[format!("JOINTS_{number}")] = json!(glb.accessor(
                cutlass_glb::testing::UNSIGNED_SHORT,
                "VEC4",
                set.len(),
                &joints
            ));
            attributes[format!("WEIGHTS_{number}")] = json!(glb.floats(&weights));
        }
        let targets: Vec<Value> = self
            .targets
            .iter()
            .map(|(places, turns)| {
                let mut target = json!({"POSITION": glb.floats(places)});
                if let Some(turns) = turns {
                    target["NORMAL"] = json!(glb.floats(turns));
                }
                target
            })
            .collect();
        let corners = glb.indices(&self.corners);
        let material = glb.push("materials", material);
        let mut part = json!({
            "attributes": attributes, "indices": corners, "material": material,
        });
        if !targets.is_empty() {
            part["targets"] = json!(targets);
        }
        part
    }

    fn glb(&self, material: Value) -> Glb {
        let mut glb = Glb::new();
        let part = self.part(&mut glb, material);
        let mesh = glb.mesh(json!([part]));
        glb.root(json!({"mesh": mesh}));
        glb
    }
}

/// Gives node 0 a skin of `joints`, each a node of its own at `at`.
fn skinned(glb: &mut Glb, at: &[[f32; 3]]) -> Vec<usize> {
    let joints: Vec<usize> = at
        .iter()
        .map(|at| glb.root(json!({"translation": at})))
        .collect();
    let binds: Vec<[f32; 16]> = at
        .iter()
        .map(|at| {
            let mut bind = IDENTITY;
            for side in 0..3 {
                bind[12 + side] = -at[side];
            }
            bind
        })
        .collect();
    let binds = glb.floats(&binds);
    let skin = glb.push(
        "skins",
        json!({"joints": joints, "inverseBindMatrices": binds}),
    );
    glb.json["nodes"][0]["skin"] = json!(skin);
    joints
}

/// Adds an animation a second long: at its end each node's `path` is as
/// given, from what it was at its start.
fn animated(glb: &mut Glb, moves: &[(usize, &str, Vec<f32>, Vec<f32>)]) {
    let times = glb.floats(&[[0.0], [1.0]]);
    let (mut samplers, mut channels) = (Vec::new(), Vec::new());
    for (node, path, from, to) in moves {
        let values: Vec<u8> = from
            .iter()
            .chain(to)
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let (kind, count) = match *path {
            "weights" => ("SCALAR", from.len() * 2),
            "rotation" => ("VEC4", 2),
            _ => ("VEC3", 2),
        };
        let values = glb.accessor(cutlass_glb::testing::FLOAT, kind, count, &values);
        channels.push(json!({"sampler": samplers.len(), "target": {"node": node, "path": path}}));
        samplers.push(json!({"input": times, "output": values}));
    }
    glb.push(
        "animations",
        json!({"samplers": samplers, "channels": channels}),
    );
}

const STILL: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

/// A turn of `degrees` about `axis`.
fn turn(axis: usize, degrees: f32) -> [f32; 4] {
    let (sin, cos) = (degrees.to_radians() / 2.0).sin_cos();
    let mut out = [0.0, 0.0, 0.0, cos];
    out[axis] = sin;
    out
}

/// `layer` with its model in `pose`.
fn standing(mut layer: GpuLayer, pose: Pose) -> GpuLayer {
    if let GpuSource::Model(held) = &mut layer.source {
        let mut other = ModelFrame::clone(held);
        other.pose = pose;
        *held = Arc::new(other);
    }
    layer
}

/// `model` from the front, `seconds` into its first animation.
fn at(model: &Arc<Model>, seconds: f64) -> GpuLayer {
    standing(
        layer(model, |_, _| {}),
        model.pose(seconds, Play::First, false),
    )
}

/// The picture of `model` in `pose` with each vertex moved here, and none by
/// the shader: seen as `layer` sees it.
fn worked_out(renderer: &Renderer, model: &Model, pose: &Pose, like: &GpuLayer) -> Picture {
    let mut still = model.clone();
    let mut flat = pose.clone();
    for (at, node) in model.draws.iter().enumerate() {
        let (Some(mesh), draw) = (model.nodes[*node].mesh, &pose.draws[at]) else {
            continue;
        };
        let weights = &pose.weights[draw.weights.clone()];
        let joints = &pose.joints[draw.joints.clone()];
        let mut moved = false;
        for part in &mut still.meshes[mesh].primitives {
            for vertex in 0..part.positions.len() {
                let mut place = part.positions[vertex].map(f64::from);
                let mut normal = part.normals[vertex].map(f64::from);
                for (morph, weight) in part.morphs.iter().zip(weights) {
                    let add = |to: &mut [f64; 3], list: &Option<Vec<[f32; 3]>>| {
                        if let Some(list) = list {
                            for side in 0..3 {
                                to[side] += f64::from(list[vertex][side]) * f64::from(*weight);
                            }
                        }
                    };
                    add(&mut place, &morph.positions);
                    add(&mut normal, &morph.normals);
                }
                if let Some(influences) = part.influences.as_ref().filter(|_| !joints.is_empty()) {
                    moved = true;
                    let mut mean = [0.0_f64; 16];
                    for (joint, weight) in influences.of(vertex) {
                        for (slot, by) in mean.iter_mut().zip(joints[usize::from(joint)]) {
                            *slot += f64::from(by) * f64::from(weight);
                        }
                    }
                    let row = |row: usize, at: [f64; 3], one: f64| {
                        mean[row] * at[0]
                            + mean[4 + row] * at[1]
                            + mean[8 + row] * at[2]
                            + mean[12 + row] * one
                    };
                    place = [0, 1, 2].map(|side| row(side, place, 1.0));
                    // Two lines along the surface, moved, and square to both.
                    let any = if normal[0].abs() < 0.8 * length(normal) {
                        [1.0, 0.0, 0.0]
                    } else {
                        [0.0, 1.0, 0.0]
                    };
                    let one = cross(normal, any);
                    let two = cross(normal, one);
                    let along = |line: [f64; 3]| [0, 1, 2].map(|side| row(side, line, 0.0));
                    let square = cross(along(one), along(two));
                    // Outward as a mirrored shape's outside is.
                    let out = along(normal);
                    let same: f64 = (0..3).map(|side| square[side] * out[side]).sum();
                    normal = square.map(|part| if same < 0.0 { -part } else { part });
                }
                let size = length(normal);
                part.positions[vertex] = place.map(|side| side as f32);
                part.normals[vertex] = normal.map(|side| (side / size) as f32);
            }
            part.influences = None;
            part.morphs.clear();
        }
        if moved {
            flat.nodes[*node] = IDENTITY;
        }
        flat.draws[at].joints = 0..0;
        flat.draws[at].weights = 0..0;
    }
    let mut same = like.clone();
    if let GpuSource::Model(held) = &mut same.source {
        let mut other = ModelFrame::clone(held);
        other.model = Arc::new(still);
        other.pose = flat;
        *held = Arc::new(other);
    }
    draw(renderer, vec![same])
}

fn length(v: [f64; 3]) -> f64 {
    v.iter().map(|side| side * side).sum::<f64>().sqrt()
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Checks that two pictures are the same but for rounding: a few pixels on
/// an edge may have a sample more or less.
fn same(label: &str, got: &Picture, wanted: &Picture) {
    assert!(wanted.shown() > 1_000, "{label}: {} shown", wanted.shown());
    let pairs = got.rgba.chunks(4).zip(wanted.rgba.chunks(4));
    let apart = |(a, b): (&[u8], &[u8])| a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).max();
    let far = pairs.filter(|pair| apart(*pair).unwrap_or(0) > 2).count();
    assert!(far <= 6, "{label}: {far} pixels differ");
}

fn differ(got: &Picture, other: &Picture) -> usize {
    let pairs = got.rgba.chunks(4).zip(other.rgba.chunks(4));
    pairs.filter(|(a, b)| a != b).count()
}

/// Checks a model in the pose it has at `seconds` against the shape worked
/// out here, lit so that a wrong normal shows, and that it did move.
fn follows(renderer: &Renderer, label: &str, model: &Arc<Model>, seconds: f64) {
    let pose = model.pose(seconds, Play::First, false);
    let lit = standing(under(model, "hard", 0.0, 0.0), pose.clone());
    let picture = draw(renderer, vec![lit.clone()]);
    same(label, &picture, &worked_out(renderer, model, &pose, &lit));
    let rest = draw(renderer, vec![under(model, "hard", 0.0, 0.0)]);
    let moved = differ(&picture, &rest);
    assert!(moved > 500, "{label}: only {moved} pixels moved");
}

/// Where the camera of `layer` draws the corners `points`.
fn outline(layer: &GpuLayer, points: &[[f64; 3]]) -> Vec<(f64, f64)> {
    let view = view(layer);
    hull(
        points
            .iter()
            .map(|point| view.project(*point).expect("ahead"))
            .collect(),
    )
}

#[test]
fn a_bar_of_two_joints_bends_to_where_they_put_it() {
    let Some(renderer) = renderer() else { return };
    // Two units tall. The lower half goes with the first joint, the upper
    // half, which has points of its own, with the second, at the middle.
    let half = |low: f32, joint: u16| {
        Shape::grid([-0.25, low], [0.25, low + 1.0], [1, 4])
            .pulled(move |_| ([joint, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]))
    };
    let mut glb = Glb::new();
    let lower = half(0.0, 0).part(&mut glb, plain([1.0, 0.0, 0.0, 1.0]));
    let upper = half(1.0, 1).part(&mut glb, plain([0.0, 0.0, 1.0, 1.0]));
    let mesh = glb.mesh(json!([lower, upper]));
    glb.root(json!({"mesh": mesh}));
    let joints = skinned(&mut glb, &[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    let quarter = turn(2, 90.0).to_vec();
    animated(
        &mut glb,
        &[(joints[1], "rotation", STILL.to_vec(), quarter)],
    );
    let model = read(&glb);
    for degrees in [0.0_f64, 30.0, 90.0] {
        let layer = at(&model, degrees / 90.0);
        let below = [[-0.25, 0.0], [0.25, 0.0], [0.25, 1.0], [-0.25, 1.0]];
        let above = [[-0.25, 0.0], [0.25, 0.0], [0.25, 1.0], [-0.25, 1.0]];
        // About the joint, one up.
        let (sin, cos) = degrees.to_radians().sin_cos();
        let below = outline(&layer, &below.map(|[x, y]| [x, y, 0.0]));
        let above = outline(
            &layer,
            &above.map(|[x, y]| [x * cos - y * sin, 1.0 + x * sin + y * cos, 0.0]),
        );
        let picture = draw(&renderer, vec![layer]);
        let mut seen = [0, 0];
        for (index, pixel) in picture.rgba.chunks(4).enumerate() {
            let (x, y) = (index as u32 % WIDTH, index as u32 / WIDTH);
            let middle = (f64::from(x) + 0.5, f64::from(y) + 0.5);
            let (low, high) = (inside(&below, middle), inside(&above, middle));
            // Where one lies over the other either may show.
            let wanted: &[u8] = if low > 0.55 && high < -0.55 {
                seen[0] += 1;
                &[255, 0, 0, 255]
            } else if high > 0.55 && low < -0.55 {
                seen[1] += 1;
                &[0, 0, 255, 255]
            } else if low < -0.55 && high < -0.55 {
                &[0; 4]
            } else {
                continue;
            };
            assert_eq!(pixel, wanted, "{degrees} degrees: {x}, {y}");
        }
        assert!(seen.iter().all(|count| *count > 500), "{degrees}: {seen:?}");
    }
}

#[test]
fn a_quad_goes_to_its_target_and_half_way_at_a_half() {
    let Some(renderer) = renderer() else { return };
    // Its right side goes up and out, its left side stays.
    let quad = Shape::grid([-1.0, -1.0], [1.0, 1.0], [1, 1]).target(|[x, y, z]| {
        let by = if x > 0.0 { [0.6, 0.5, 0.4] } else { [0.0; 3] };
        ([x + by[0], y + by[1], z + by[2]], [0.0, 0.0, 1.0])
    });
    let mut glb = quad.glb(plain([1.0; 4]));
    animated(&mut glb, &[(0, "weights", vec![0.0], vec![1.0])]);
    let model = read(&glb);
    for weight in [0.0, 0.5, 1.0] {
        let layer = at(&model, weight);
        let corners = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]].map(|[x, y]| {
            let by = if x > 0.0 { weight } else { 0.0 };
            [x + 0.6 * by, y + 0.5 * by, 0.4 * by]
        });
        let outline = outline(&layer, &corners);
        agrees(
            &format!("weight {weight}"),
            &draw(&renderer, vec![layer]),
            &outline,
        );
    }
}

/// A square tipped by its joint, by its target, or by its node is lit the
/// same, also where it has a normal map and where it is stretched.
#[test]
fn light_falls_on_a_bent_surface_as_on_one_that_was_turned() {
    let Some(renderer) = renderer() else { return };
    let slopes: Vec<u8> = (0..64)
        .flat_map(|at| match at / 8 % 2 {
            0 => [128, 190, 220, 255],
            _ => [80, 128, 230, 255],
        })
        .collect();
    let picture = png(8, 8, &slopes).expect("a png");
    let square = Shape::grid([-1.0, -1.0], [1.0, 1.0], [2, 2]);
    for (bumps, size) in [
        (false, [1.0, 1.0, 1.0]),
        (true, [1.0, 1.0, 1.0]),
        (false, [1.0, 0.5, 1.0]),
        (true, [-1.0, 1.0, 1.0]),
    ] {
        let label = format!("bumps {bumps}, size {size:?}");
        let dress = |mut glb: Glb| {
            if bumps {
                let texture = glb.texture(&picture);
                glb.json["materials"][0]["normalTexture"] = json!({"index": texture});
            }
            glb
        };
        let cloth = || surface([0.8, 0.7, 0.6], 0.0, 0.5);
        let tip = turn(0, -50.0);
        let mut by_node = dress(square.glb(cloth()));
        by_node.json["nodes"][0]["rotation"] = json!(tip);
        by_node.json["nodes"][0]["scale"] = json!(size);
        let by_node = read(&by_node);
        let wanted = draw(&renderer, vec![under(&by_node, "hard", 0.0, 0.0)]);

        let jointed = square
            .clone()
            .pulled(|_| ([1, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]));
        let mut by_joint = dress(jointed.glb(cloth()));
        let joints = skinned(&mut by_joint, &[[5.0, 0.0, 0.0], [0.0, 0.0, 0.0]]);
        by_joint.json["nodes"][joints[1]]["rotation"] = json!(tip);
        by_joint.json["nodes"][joints[1]]["scale"] = json!(size);
        let by_joint = read(&by_joint);
        let got = draw(&renderer, vec![under(&by_joint, "hard", 0.0, 0.0)]);
        same(&format!("{label}, by its joint"), &got, &wanted);

        if !bumps && size == [1.0; 3] {
            let (sin, cos) = (-50.0_f32).to_radians().sin_cos();
            let tipped = square
                .clone()
                .target(|[x, y, _]| ([x, y * cos, y * sin], [0.0, -sin, cos]));
            let mut glb = tipped.glb(cloth());
            glb.json["meshes"][0]["weights"] = json!([1.0]);
            let by_target = read(&glb);
            let got = draw(&renderer, vec![under(&by_target, "hard", 0.0, 0.0)]);
            same(&format!("{label}, by its target"), &got, &wanted);
            // Were the normal left as it was, it would show.
            glb.json["meshes"][0]["primitives"][0]["targets"][0]
                .as_object_mut()
                .expect("a target")
                .remove("NORMAL");
            let stiff = read(&glb);
            let stiff = draw(&renderer, vec![under(&stiff, "hard", 0.0, 0.0)]);
            assert!(differ(&stiff, &wanted) > 1_000);
        }
    }
}

/// A long strip that several joints pull at in turn, and targets move at the
/// same time: the largest lists, over many rows of both textures.
#[test]
fn many_joints_and_targets_put_every_vertex_where_the_format_says() {
    let Some(renderer) = renderer() else { return };
    let grid = || Shape::grid([-1.0, -1.0], [1.0, 1.0], [70, 70]);
    let sway = |glb: &mut Glb, joints: &[usize]| {
        let moves: Vec<_> = joints
            .iter()
            .enumerate()
            .map(|(at, joint)| {
                let to = turn(at % 3, 20.0 + 9.0 * at as f32).to_vec();
                (*joint, "rotation", STILL.to_vec(), to)
            })
            .collect();
        animated(glb, &moves);
    };
    // How much joint `at` of `count` over the height pulls at `y`.
    let pull = |y: f32, at: usize, count: usize| {
        let place = (y + 1.0) / 2.0 * (count - 1) as f32;
        (1.0 - (place - at as f32).abs() / 2.5).max(0.0)
    };
    let places = |count: usize| -> Vec<[f32; 3]> {
        (0..count)
            .map(|at| [0.0, at as f32 / (count - 1) as f32 * 2.0 - 1.0, 0.0])
            .collect()
    };
    let cloth = || {
        let mut cloth = surface([0.7, 0.8, 0.9], 0.0, 0.4);
        cloth["doubleSided"] = json!(true);
        cloth
    };

    let four = grid().pulled(|[_, y, _]| {
        let weights = [0, 1, 2, 3].map(|at| pull(y, at, 4));
        let sum: f32 = weights.iter().sum();
        ([0, 1, 2, 3], weights.map(|weight| weight / sum))
    });
    let mut glb = four.glb(cloth());
    let joints = skinned(&mut glb, &places(4));
    sway(&mut glb, &joints);
    let model = read(&glb);
    for seconds in [0.4, 1.0] {
        follows(&renderer, "four joints", &model, seconds);
    }

    let mut eight = grid();
    for set in [0_u16, 4] {
        eight = eight.pulled(|[x, y, _]| {
            let all: f32 = (0..8).map(|at| pull(y, at, 8) + 0.05 + 0.02 * x).sum();
            let joints = [0, 1, 2, 3].map(|at| at + set);
            let weights = joints.map(|at| (pull(y, usize::from(at), 8) + 0.05 + 0.02 * x) / all);
            (joints, weights)
        });
    }
    let mut glb = eight.glb(cloth());
    let joints = skinned(&mut glb, &places(8));
    sway(&mut glb, &joints);
    let model = read(&glb);
    let influences = model.meshes[0].primitives[0].influences.as_ref();
    assert_eq!(influences.expect("joints").each, 8);
    follows(&renderer, "eight joints", &model, 1.0);

    // 64 targets, five of which show, on a part joints move as well.
    let mut shape = four;
    for target in 0..64 {
        let wide = 1.0 + target as f32 / 16.0;
        shape = shape.target(|[x, y, _]| {
            let (sin, cos) = (x * wide).sin_cos();
            let slope = -0.3 * wide * cos;
            let size = slope.hypot(1.0);
            ([x, y, 0.3 * sin], [slope / size, 0.0, 1.0 / size])
        });
    }
    let mut glb = shape.glb(cloth());
    let joints = skinned(&mut glb, &places(4));
    sway(&mut glb, &joints);
    let mut to = vec![0.0; 64];
    for (target, weight) in [(0, 0.5), (7, -0.25), (31, 0.4), (62, 0.3), (63, 1.0)] {
        to[target] = weight;
    }
    let weights = glb.floats(
        &[vec![0.0; 64], to]
            .concat()
            .iter()
            .map(|w| [*w])
            .collect::<Vec<_>>(),
    );
    let animation = &mut glb.json["animations"][0];
    let input = animation["samplers"][0]["input"].clone();
    animation["samplers"]
        .as_array_mut()
        .expect("samplers")
        .push(json!({"input": input, "output": weights}));
    animation["channels"]
        .as_array_mut()
        .expect("channels")
        .push(json!({"sampler": 4, "target": {"node": 0, "path": "weights"}}));
    let model = read(&glb);
    assert_eq!(model.pose(1.0, Play::First, false).weights.len(), 64);
    for seconds in [0.5, 1.0] {
        follows(&renderer, "targets and joints", &model, seconds);
    }
}

/// Joints that mirror most of a part turn its triangles over, and it is still the
/// outside that shows.
#[test]
fn joints_that_mirror_a_part_do_not_turn_it_inside_out() {
    let Some(renderer) = renderer() else { return };
    let shape = Shape::grid([0.0, -1.0], [1.0, 1.0], [2, 2])
        .pulled(|_| ([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]));
    let mut glb = shape.glb(plain([0.0, 1.0, 0.0, 1.0]));
    let joints = skinned(&mut glb, &[[0.0; 3]]);
    glb.json["nodes"][joints[0]]["scale"] = json!([-1.0, 1.0, 1.0]);
    let model = read(&glb);
    assert_eq!(front(&renderer, &model).middle(), [0, 255, 0, 255]);
    // From behind it is not there, as one that is not mirrored is not.
    let behind = layer(&model, |_, segment| {
        segment.clip.space.rotation_y = 180.0;
    });
    assert_eq!(draw(&renderer, vec![behind]).shown(), 0);
}

#[test]
fn a_moving_node_takes_its_mesh_along_and_the_model_keeps_its_size() {
    let Some(renderer) = renderer() else { return };
    let small = Shape::grid([-0.5, -0.5], [0.5, 0.5], [1, 1]);
    let mut glb = small.glb(plain([1.0; 4]));
    animated(
        &mut glb,
        &[
            (0, "translation", vec![0.0; 3], vec![0.6, 0.2, 0.0]),
            (0, "rotation", STILL.to_vec(), turn(2, 45.0).to_vec()),
        ],
    );
    let model = read(&glb);
    for seconds in [0.0, 0.5, 1.0] {
        let layer = at(&model, seconds);
        assert_eq!(view(&layer), view(&at(&model, 0.0)), "one fit for all");
        let (sin, cos) = (45.0 * seconds).to_radians().sin_cos();
        let corners = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]].map(|[x, y]| {
            [
                0.6 * seconds + x * cos - y * sin,
                0.2 * seconds + x * sin + y * cos,
                0.0,
            ]
        });
        let outline = outline(&layer, &corners);
        agrees(
            &format!("at {seconds} s"),
            &draw(&renderer, vec![layer]),
            &outline,
        );
    }
}

/// What an animation brings far nearer than the model at rest is not cut off
/// by a near plane made for the rest.
#[test]
fn a_part_that_comes_near_the_camera_is_still_whole() {
    let Some(renderer) = renderer() else { return };
    let shape = Shape::grid([-1.0, -1.0], [1.0, 1.0], [1, 1])
        .pulled(|_| ([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]));
    let mut glb = shape.glb(plain([0.0, 0.0, 1.0, 1.0]));
    let joints = skinned(&mut glb, &[[0.0; 3]]);
    let rest = layer(&read(&glb), |_, _| {});
    let away = -view(&rest).sees([0.0; 3])[2] / view(&rest).to_camera[2][2];
    let near = vec![0.0, 0.0, (away * 0.97) as f32];
    animated(&mut glb, &[(joints[0], "translation", vec![0.0; 3], near)]);
    let model = read(&glb);
    // So near that it fills the picture.
    let picture = draw(&renderer, vec![at(&model, 1.0)]);
    assert_eq!(picture.shown(), (WIDTH * HEIGHT) as usize);
}

/// See-through parts are put in order by where the pose has them.
#[test]
fn glass_that_joints_or_targets_move_is_drawn_from_the_farthest() {
    let Some(renderer) = renderer() else { return };
    let glass = |color: [f64; 3]| {
        let mut glass = plain([color[0], color[1], color[2], 0.5]);
        glass["alphaMode"] = json!("BLEND");
        glass
    };
    let square = || Shape::grid([-1.0, -1.0], [1.0, 1.0], [1, 1]);
    let mixed = |near: [f64; 3], far: [f64; 3]| {
        let light = [0, 1, 2].map(|side| (near[side] * 0.5 + far[side] * 0.25) / 0.75);
        let [r, g, b] = light
            .map(|part| coded(part) as f64 * 0.75)
            .map(|part| part.round() as u8);
        [r, g, b, 191]
    };
    let (red, blue) = ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);

    // The red one is half a unit in front, and its joint or target takes it
    // half a unit behind the blue one.
    for by_joint in [true, false] {
        let mut glb = Glb::new();
        let mut front = square();
        front.points.iter_mut().for_each(|point| point[2] = 0.5);
        let front = if by_joint {
            front.pulled(|_| ([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]))
        } else {
            front.target(|[x, y, z]| ([x, y, z - 1.0], [0.0, 0.0, 1.0]))
        };
        let part = front.part(&mut glb, glass(red));
        let mesh = glb.mesh(json!([part]));
        glb.root(json!({"mesh": mesh}));
        let part = square().part(&mut glb, glass(blue));
        let mesh = glb.mesh(json!([part]));
        glb.root(json!({"mesh": mesh}));
        if by_joint {
            let joints = skinned(&mut glb, &[[0.0, 3.0, 0.0]]);
            let back = vec![0.0, 3.0, -1.0];
            animated(
                &mut glb,
                &[(joints[0], "translation", vec![0.0, 3.0, 0.0], back)],
            );
        } else {
            animated(&mut glb, &[(0, "weights", vec![0.0], vec![1.0])]);
        }
        let model = read(&glb);
        for (seconds, wanted) in [(0.0, mixed(red, blue)), (1.0, mixed(blue, red))] {
            let picture = draw(&renderer, vec![at(&model, seconds)]);
            let label = format!("joint {by_joint}, at {seconds}");
            close(&label, picture.middle(), wanted, 2);
        }
    }
}

/// A strip of cloth that swings by two joints and swells by a target.
fn swinging() -> Arc<Model> {
    let shape = Shape::grid([-0.2, -1.0], [0.2, 1.0], [6, 20])
        .pulled(|[_, y, _]| {
            let up = (y + 1.0) / 2.0;
            ([0, 1, 0, 0], [1.0 - up, up, 0.0, 0.0])
        })
        .target(|[x, y, _]| ([x * 1.8, y, 0.0], [0.0, 0.0, 1.0]));
    let mut glb = shape.glb(surface([0.9, 0.5, 0.2], 0.0, 0.5));
    let joints = skinned(&mut glb, &[[0.0, -1.0, 0.0], [0.0, 0.0, 0.0]]);
    animated(
        &mut glb,
        &[
            (
                joints[1],
                "rotation",
                turn(2, -70.0).to_vec(),
                turn(2, 70.0).to_vec(),
            ),
            (0, "weights", vec![0.0], vec![1.0]),
        ],
    );
    read(&glb)
}

#[test]
fn two_clips_of_one_file_show_two_moments_in_one_frame() {
    let Some(renderer) = renderer() else { return };
    let model = swinging();
    let clip = |seconds: f64, x: f64| {
        let placed = layer(&model, |_, segment| {
            segment.clip.transform = cutlass_model::Point::new(x, 0.0);
        });
        standing(placed, model.pose(seconds, Play::First, false))
    };
    let (left, right) = (clip(0.1, -0.5), clip(0.9, 0.5));
    let both = draw(&renderer, vec![left.clone(), right.clone()]);
    assert_eq!(renderer.models.uploads(), 1);
    let (left, right) = (draw(&renderer, vec![left]), draw(&renderer, vec![right]));
    assert!(left.shown() > 1_000 && right.shown() > 1_000);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let alone = if x < WIDTH / 2 { &left } else { &right };
            let other = if x < WIDTH / 2 { &right } else { &left };
            assert_eq!(other.at(x, y), [0; 4], "they stand apart");
            assert_eq!(both.at(x, y), alone.at(x, y), "{x}, {y}");
        }
    }
}

/// A frame of an animation writes the pose and nothing else.
#[test]
fn a_new_moment_uploads_no_part_of_the_model() {
    let Some(renderer) = renderer() else { return };
    let model = swinging();
    let first = draw(&renderer, vec![at(&model, 0.2)]);
    let (bytes, made) = (renderer.model_bytes(), renderer.pool.created());
    let mut last = first;
    for step in 1..8 {
        let next = draw(&renderer, vec![at(&model, 0.2 + 0.1 * f64::from(step))]);
        assert!(differ(&next, &last) > 100, "it moves");
        last = next;
    }
    assert_eq!(renderer.models.uploads(), 1);
    assert_eq!(renderer.model_bytes(), bytes);
    assert_eq!(renderer.pool.created(), made, "its textures are used again");
}

/// A target that turns the tangent turns the slopes of the normal map too.
#[test]
fn a_target_turns_the_tangent_as_it_says() {
    let Some(renderer) = renderer() else { return };
    let slopes = png(1, 1, &[230, 128, 180, 255]).expect("a png");
    let square = Shape::grid([-1.0, -1.0], [1.0, 1.0], [1, 1]);
    let with = |tangent: [f32; 4], to: Option<[f32; 3]>| {
        let shape = match to {
            Some(_) => square.clone().target(|at| (at, [0.0, 0.0, 1.0])),
            None => square.clone(),
        };
        let mut glb = shape.glb(surface([0.8; 3], 0.0, 0.5));
        let texture = glb.texture(&slopes);
        glb.json["materials"][0]["normalTexture"] = json!({"index": texture});
        let tangents = glb.floats(&[tangent; 4]);
        let adds = to.map(|to| {
            let add = [0, 1, 2].map(|side| to[side] - tangent[side]);
            glb.floats(&[add; 4])
        });
        let mesh = &mut glb.json["meshes"][0];
        mesh["primitives"][0]["attributes"]["TANGENT"] = json!(tangents);
        if let Some(adds) = adds {
            mesh["primitives"][0]["targets"][0]["TANGENT"] = json!(adds);
            mesh["weights"] = json!([1.0]);
        }
        draw(&renderer, vec![under(&read(&glb), "hard", 0.0, 0.0)])
    };
    let right = with([1.0, 0.0, 0.0, 1.0], None);
    let up = with([0.0, 1.0, 0.0, 1.0], None);
    let turned = with([1.0, 0.0, 0.0, 1.0], Some([0.0, 1.0, 0.0]));
    assert!(differ(&right, &up) > 1_000);
    same("turned up", &turned, &up);
}
