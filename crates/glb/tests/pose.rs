//! Where things stand at a time: which animation, which moment of it, and
//! what that does to nodes, joints, morph weights and the box around them.

use std::time::{Duration, Instant};

use cutlass_glb::testing::{Glb, UNSIGNED_BYTE, cube, everything, triangle};
use cutlass_glb::{Bounds, GlbError, Model, Play, Pose};
use serde_json::{Value, json};

const UNMOVED: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

fn read(glb: &Glb) -> Result<Model, GlbError> {
    Model::parse(&glb.bytes())
}

fn close<const N: usize>(left: [f32; N], right: [f32; N]) -> bool {
    left.iter()
        .zip(right)
        .all(|(left, right)| (left - right).abs() < 1e-5)
}

fn moved(x: f32, y: f32, z: f32) -> [f32; 16] {
    let mut out = UNMOVED;
    out[12..15].copy_from_slice(&[x, y, z]);
    out
}

/// Adds an animation of one channel; `target` is `(node, path)`.
fn animate<const N: usize>(
    glb: &mut Glb,
    (node, path): (usize, &str),
    times: &[f32],
    values: &[[f32; N]],
    interpolation: &str,
) -> usize {
    let times: Vec<[f32; 1]> = times.iter().map(|time| [*time]).collect();
    let (times, values) = (glb.floats(&times), glb.floats(values));
    glb.push(
        "animations",
        json!({
            "samplers": [{"input": times, "output": values, "interpolation": interpolation}],
            "channels": [{"sampler": 0, "target": {"node": node, "path": path}}],
        }),
    )
}

/// A triangle that goes from x 10 at one second to x 30 at three.
fn sliding() -> Glb {
    let mut glb = triangle();
    let places = [[10.0, 0.0, 0.0], [30.0, 0.0, 0.0]];
    animate(&mut glb, (0, "translation"), &[1.0, 3.0], &places, "LINEAR");
    glb
}

fn x(model: &Model, seconds: f64, looped: bool) -> f32 {
    model.pose(seconds, Play::First, looped).nodes[0][12]
}

#[test]
fn a_held_animation_stops_at_either_end() {
    let model = read(&sliding()).unwrap();
    for (seconds, expected) in [
        (-5.0, 10.0),
        (0.0, 10.0),
        (0.9, 10.0),
        (1.0, 10.0),
        (2.0, 20.0),
        (2.5, 25.0),
        (3.0, 30.0),
        (3.1, 30.0),
        (1e12, 30.0),
    ] {
        assert_eq!(x(&model, seconds, false), expected, "at {seconds}");
    }
}

#[test]
fn a_looped_animation_goes_round_and_starts_again_at_its_end() {
    let model = read(&sliding()).unwrap();
    for (seconds, expected) in [
        (0.0, 10.0),
        (2.0, 20.0),
        (2.5, 25.0),
        // The round is from 0 to the last key, the wait before the first
        // key with it.
        (3.0, 10.0),
        (4.0, 10.0),
        (5.0, 20.0),
        (3.0 * 1_000_000.0 + 2.5, 25.0),
        (-0.5, 25.0),
        (-1.0, 20.0),
    ] {
        assert_eq!(x(&model, seconds, true), expected, "at {seconds}");
    }
}

#[test]
fn a_time_that_is_no_number_is_the_start() {
    let model = read(&sliding()).unwrap();
    for seconds in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for looped in [false, true] {
            assert_eq!(x(&model, seconds, looped), 10.0);
        }
    }
}

#[test]
fn an_animation_of_no_length_shows_its_one_key() {
    for (times, values) in [
        (&[0.0][..], &[[7.0, 0.0, 0.0]][..]),
        (&[0.0, 0.0], &[[1.0, 0.0, 0.0], [7.0, 0.0, 0.0]]),
        (&[2.0], &[[7.0, 0.0, 0.0]]),
    ] {
        for interpolation in ["STEP", "LINEAR"] {
            let mut glb = triangle();
            animate(&mut glb, (0, "translation"), times, values, interpolation);
            let model = read(&glb).unwrap();
            for seconds in [-1.0, 0.0, 0.5, 2.0, 9.0] {
                for looped in [false, true] {
                    assert_eq!(x(&model, seconds, looped), 7.0, "{times:?} at {seconds}");
                }
            }
        }
    }
    let mut glb = triangle();
    let key = [[9.0; 3], [7.0, 0.0, 0.0], [9.0; 3]];
    animate(&mut glb, (0, "translation"), &[0.0], &key, "CUBICSPLINE");
    assert_eq!(x(&read(&glb).unwrap(), 4.0, true), 7.0);
}

#[test]
fn the_animation_asked_for_plays_and_one_that_is_not_there_is_the_first() {
    let mut glb = triangle();
    for to in [1.0, 2.0] {
        let animation = animate(
            &mut glb,
            (0, "translation"),
            &[0.0],
            &[[to, 0.0, 0.0]],
            "STEP",
        );
        glb.json["animations"][animation]["name"] = json!(format!("Go to {to}"));
    }
    let model = read(&glb).unwrap();
    for (play, expected) in [
        (Play::Still, 0.0),
        (Play::First, 1.0),
        (Play::Number(0), 1.0),
        (Play::Number(1), 2.0),
        (Play::Number(2), 1.0),
        (Play::Number(usize::MAX), 1.0),
    ] {
        assert_eq!(
            model.pose(0.0, play, true).nodes[0][12],
            expected,
            "{play:?}"
        );
    }
    assert_eq!(model.animation(Play::Number(1)).unwrap().name, "Go to 2");
    assert_eq!(model.animation(Play::Still), None);
    let still = read(&triangle()).unwrap();
    assert_eq!(still.animation(Play::First), None);
    assert_eq!(
        still.pose(1.0, Play::Number(3), true),
        still.pose(0.0, Play::Still, false)
    );
}

#[test]
fn turn_and_size_and_place_come_together_and_reach_the_children() {
    let mut glb = triangle();
    let child = glb.push("nodes", json!({"mesh": 0, "translation": [1, 0, 0]}));
    glb.json["nodes"][0]["children"] = json!([child]);
    let half = std::f32::consts::FRAC_1_SQRT_2;
    let times = glb.floats(&[[0.0], [2.0]]);
    let places = glb.floats(&[[0.0; 3], [0.0, 20.0, 0.0]]);
    // To half a turn about z; half way there it is a quarter.
    let turns = glb.floats(&[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]]);
    let sizes = glb.floats(&[[1.0; 3], [5.0, 3.0, 1.0]]);
    let samplers = [places, turns, sizes].map(|output| json!({"input": times, "output": output}));
    let paths = ["translation", "rotation", "scale"];
    let channels: Vec<Value> = paths
        .iter()
        .enumerate()
        .map(|(at, path)| json!({"sampler": at, "target": {"node": 0, "path": path}}))
        .collect();
    glb.push(
        "animations",
        json!({"samplers": samplers, "channels": channels}),
    );
    let pose = read(&glb).unwrap().pose(1.0, Play::First, false);
    // Scale 3 and 2, then a quarter turn, then 10 up.
    let parent = [
        0.0, 3.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 10.0, 0.0, 1.0,
    ];
    assert!(close(pose.nodes[0], parent), "{:?}", pose.nodes[0]);
    let mut below = parent;
    below[13] = 13.0;
    assert!(close(pose.nodes[1], below), "{:?}", pose.nodes[1]);
    // The parent covers y 10 to 13 and x -2 to 0; the child is 3 higher.
    assert!(
        close(pose.bounds.min, [-2.0, 10.0, 0.0]),
        "{:?}",
        pose.bounds
    );
    assert!(
        close(pose.bounds.max, [0.0, 16.0, 0.0]),
        "{:?}",
        pose.bounds
    );

    // A turn on its own that keeps its place.
    let mut glb = triangle();
    glb.json["nodes"][0]["translation"] = json!([5, 0, 0]);
    let turn = [[0.0, 0.0, half, half]];
    animate(&mut glb, (0, "rotation"), &[0.0], &turn, "STEP");
    let node = read(&glb).unwrap().pose(0.0, Play::First, true).nodes[0];
    assert!(close(
        node,
        [
            0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 5.0, 0.0, 0.0, 1.0
        ]
    ));
}

/// A strip one wide and two high on two joints: a hip at the origin and a
/// knee one above it, which bends a quarter turn about z in a second. The
/// bottom follows the hip, the top the knee, the middle both.
fn leg() -> Glb {
    let mut glb = Glb::new();
    let places = [0.0_f32, 1.0, 2.0].map(|y| [[0.0, y, 0.0], [1.0, y, 0.0]]);
    let places = glb.floats(places.as_flattened());
    let corners = glb.indices(&[0, 1, 2, 2, 1, 3, 2, 3, 4, 4, 3, 5]);
    let joints = [[0, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0]].map(|four: [u8; 4]| [four, four]);
    let joints: Vec<u8> = joints.into_iter().flatten().flatten().collect();
    let joints = glb.accessor(UNSIGNED_BYTE, "VEC4", 6, &joints);
    let one = [1.0, 0.0, 0.0, 0.0];
    let both = [0.5, 0.5, 0.0, 0.0];
    let weights = glb.floats(&[one, one, both, both, one, one]);
    let mesh = glb.mesh(json!([{"indices": corners, "attributes": {
        "POSITION": places, "JOINTS_0": joints, "WEIGHTS_0": weights,
    }}]));
    let knee = glb.push("nodes", json!({"translation": [0, 1, 0]}));
    let hip = glb.root(json!({"children": [knee]}));
    let binds = glb.floats(&[UNMOVED, moved(0.0, -1.0, 0.0)]);
    let skin = glb.push(
        "skins",
        json!({"joints": [hip, knee], "inverseBindMatrices": binds}),
    );
    // Far off: a skinned mesh does not follow its own node.
    glb.root(json!({"mesh": mesh, "skin": skin, "translation": [100, 0, 0]}));
    let half = std::f32::consts::FRAC_1_SQRT_2;
    let turns = [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, half, half]];
    animate(&mut glb, (knee, "rotation"), &[0.0, 1.0], &turns, "LINEAR");
    glb
}

#[test]
fn two_joints_bend_a_skin() {
    let model = read(&leg()).unwrap();
    let still = model.pose(0.0, Play::First, false);
    assert_eq!(still.joints, [UNMOVED; 2]);
    let bent = model.pose(1.0, Play::First, false);
    assert_eq!((bent.joints.len(), bent.draws.len()), (2, 1));
    assert_eq!(bent.draws[0].joints, 0..2);
    assert_eq!(bent.joints[0], UNMOVED);
    // A quarter turn about the point (0, 1): x goes to y - and the knee
    // itself stays.
    let knee = [
        0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
    ];
    assert!(close(bent.joints[1], knee), "{:?}", bent.joints[1]);
    // Half way: 45 degrees.
    let part = std::f32::consts::FRAC_1_SQRT_2;
    let knee = [
        part,
        part,
        0.0,
        0.0,
        -part,
        part,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        part,
        1.0 - part,
        0.0,
        1.0,
    ];
    let half = model.pose(0.5, Play::First, false);
    assert!(close(half.joints[1], knee), "{:?}", half.joints[1]);
    // The bend puts the top at x -1 and y 1 to 2.
    assert!(
        close(bent.bounds.min, [-1.0, 0.0, 0.0]),
        "{:?}",
        bent.bounds
    );
    assert!(close(bent.bounds.max, [1.0, 2.0, 0.0]), "{:?}", bent.bounds);
}

#[test]
fn draws_with_one_skin_share_its_joints() {
    let mut glb = leg();
    let skin = json!({"mesh": 0, "skin": 0});
    glb.root(skin);
    glb.root(json!({"mesh": 0}));
    let joints: Value = glb.json["skins"][0]["joints"][1].clone();
    let other = glb.push("skins", json!({"joints": [joints, 1]}));
    glb.root(json!({"mesh": 0, "skin": other}));
    let pose = read(&glb).unwrap().pose(1.0, Play::First, true);
    let used: Vec<_> = pose.draws.iter().map(|draw| draw.joints.clone()).collect();
    assert_eq!(used, [0..2, 0..2, 0..0, 2..4]);
    assert_eq!(pose.joints.len(), 4);
}

/// The triangle with two morph targets: one lifts its top by 4 along y, the
/// other pulls it by 2 along z.
fn morphing() -> Glb {
    let mut glb = triangle();
    let lift = glb.floats(&[[0.0; 3], [0.0; 3], [0.0, 4.0, 0.0]]);
    let pull = glb.floats(&[[0.0; 3], [0.0; 3], [0.0, 0.0, 2.0]]);
    let mesh = &mut glb.json["meshes"][0];
    mesh["primitives"][0]["targets"] = json!([{"POSITION": lift}, {"POSITION": pull}]);
    mesh["weights"] = json!([0.25, 0.0]);
    glb
}

#[test]
fn morph_weights_follow_their_keys() {
    let linear = [[0.0], [1.0], [1.0], [0.5]];
    let mut glb = morphing();
    animate(&mut glb, (0, "weights"), &[0.0, 2.0], &linear, "LINEAR");
    let model = read(&glb).unwrap();
    assert_eq!(model.pose(0.0, Play::Still, true).weights, [0.25, 0.0]);
    let pose = model.pose(1.0, Play::First, true);
    assert_eq!(
        (&pose.weights[..], &pose.draws[0].weights),
        (&[0.5, 0.75][..], &(0..2))
    );
    assert_eq!(
        pose.bounds,
        Bounds {
            min: [0.0; 3],
            max: [1.0, 3.0, 1.5]
        }
    );

    // Cubic: at each key both slopes in, both weights, both slopes out.
    let cubic = [
        9.0, 9.0, 0.0, 1.0, 1.0, 0.0, //
        0.0, 2.0, 1.0, 0.5, 9.0, 9.0,
    ]
    .map(|value| [value]);
    let mut glb = morphing();
    animate(&mut glb, (0, "weights"), &[0.0, 2.0], &cubic, "CUBICSPLINE");
    let model = read(&glb).unwrap();
    // The mean, and a quarter of the difference of the slopes.
    assert_eq!(model.pose(1.0, Play::First, true).weights, [0.75, 0.25]);
    assert_eq!(model.pose(2.0, Play::First, false).weights, [1.0, 0.5]);
}

#[test]
fn weights_go_to_the_node_that_is_animated() {
    let mut glb = morphing();
    let second = glb.root(json!({"mesh": 0, "weights": [0.0, 0.125]}));
    glb.root(json!({"mesh": 0}));
    animate(
        &mut glb,
        (second, "weights"),
        &[0.0],
        &[[0.5], [1.0]],
        "STEP",
    );
    let pose = read(&glb).unwrap().pose(0.0, Play::First, true);
    assert_eq!(pose.weights, [0.25, 0.0, 0.5, 1.0, 0.25, 0.0]);
    assert_eq!(pose.draws[1].weights, 2..4);
}

/// Every vertex of a pose, worked out one by one.
fn vertices(model: &Model, pose: &Pose) -> Vec<[f32; 3]> {
    let place = |matrix: &[f32; 16], point: [f32; 3]| {
        [0, 1, 2].map(|row| {
            matrix[row] * point[0]
                + matrix[4 + row] * point[1]
                + matrix[8 + row] * point[2]
                + matrix[12 + row]
        })
    };
    let mut out = Vec::new();
    for (node, draw) in model.draws.iter().zip(&pose.draws) {
        let weights = &pose.weights[draw.weights.clone()];
        let joints = &pose.joints[draw.joints.clone()];
        let mesh = model.nodes[*node].mesh.map(|mesh| &model.meshes[mesh]);
        for part in mesh.into_iter().flat_map(|mesh| &mesh.primitives) {
            for (at, position) in part.positions.iter().enumerate() {
                let mut point = *position;
                for (morph, weight) in part.morphs.iter().zip(weights) {
                    if let Some(deltas) = &morph.positions {
                        point = [0, 1, 2].map(|side| point[side] + deltas[at][side] * weight);
                    }
                }
                out.push(match &part.influences {
                    Some(influences) if !joints.is_empty() => {
                        let mut sum = [0.0; 3];
                        for (joint, by) in influences.joints[at].iter().zip(influences.weights[at])
                        {
                            let moved = place(&joints[usize::from(*joint)], point);
                            sum = [0, 1, 2].map(|side| sum[side] + moved[side] * by);
                        }
                        sum
                    }
                    _ => place(&pose.nodes[*node], point),
                });
            }
        }
    }
    out
}

#[test]
fn the_box_of_every_moment_holds_every_vertex() {
    let mut spinning = cube(json!({}));
    let turns = [
        [0.0, 0.0, 0.0, 1.0],
        [0.6, 0.0, 0.8, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ];
    animate(
        &mut spinning,
        (0, "rotation"),
        &[0.0, 0.4, 1.0],
        &turns,
        "LINEAR",
    );
    let mut bending = morphing();
    let weights = [[-1.0], [2.0], [3.0], [-0.5]];
    animate(
        &mut bending,
        (0, "weights"),
        &[0.0, 1.0],
        &weights,
        "LINEAR",
    );
    // A skinned part and a stiff one in a mesh, both morphed.
    let mut mixed = leg();
    let stiff = mixed.floats(&[[0.0; 3], [3.0, 0.0, 0.0], [0.0, 0.0, 3.0]]);
    let deltas = mixed.floats(&[[0.5, -2.0, 0.0]; 6]);
    let parts = &mut mixed.json["meshes"][0]["primitives"];
    parts[0]["targets"] = json!([{"POSITION": deltas}]);
    let other = json!({"attributes": {"POSITION": stiff}, "targets": [{}]});
    parts.as_array_mut().unwrap().push(other);
    mixed.json["meshes"][0]["weights"] = json!([0.75]);

    for glb in [spinning, bending, leg(), mixed, everything().unwrap()] {
        let model = read(&glb).unwrap();
        for step in 0..=20 {
            let pose = model.pose(f64::from(step) / 20.0, Play::First, false);
            let mut exact = Bounds {
                min: [f32::MAX; 3],
                max: [f32::MIN; 3],
            };
            for vertex in vertices(&model, &pose) {
                for side in 0..3 {
                    exact.min[side] = exact.min[side].min(vertex[side]);
                    exact.max[side] = exact.max[side].max(vertex[side]);
                }
            }
            for side in 0..3 {
                assert!(
                    pose.bounds.min[side] <= exact.min[side] + 1e-5
                        && pose.bounds.max[side] >= exact.max[side] - 1e-5,
                    "step {step}: {:?} is not around {exact:?}",
                    pose.bounds
                );
            }
        }
        let still = model.pose(0.3, Play::Still, false);
        assert_eq!(still.bounds, model.bounds);
    }
}

#[test]
fn the_box_of_a_morph_fully_on_fits() {
    // The far corner comes in to the middle. Adding the most any part moves
    // to every part would put the box at x -1.
    let mut glb = triangle();
    let pull = glb.floats(&[[0.0; 3], [-1.0, 0.0, 0.0], [0.0; 3]]);
    let mesh = &mut glb.json["meshes"][0];
    mesh["primitives"][0]["targets"] = json!([{"POSITION": pull}]);
    animate(
        &mut glb,
        (0, "weights"),
        &[0.0, 1.0],
        &[[0.0], [1.0]],
        "LINEAR",
    );
    let model = read(&glb).unwrap();
    for (seconds, right) in [(0.0, 1.0), (0.5, 0.5), (1.0, 0.0)] {
        let bounds = model.pose(seconds, Play::First, false).bounds;
        assert_eq!(
            bounds,
            Bounds {
                min: [0.0; 3],
                max: [right, 1.0, 0.0]
            },
            "at {seconds}"
        );
    }
}

#[test]
fn a_flat_model_that_morphs_keeps_its_box() {
    // All of it at one x, which rounding must not turn inside out.
    let mut glb = Glb::new();
    let places = glb.floats(&[[0.1, 0.0, 0.0], [0.1, 1.0, 0.0], [0.1, 0.0, 1.0]]);
    let targets = [0.7, 0.3].map(|x| json!({"POSITION": glb.floats(&[[x, 0.0, 0.0]; 3])}));
    let mesh = glb.mesh(json!([{"attributes": {"POSITION": places}, "targets": targets}]));
    let node = glb.root(json!({"mesh": mesh}));
    let weights = [[0.0], [0.9], [0.8], [0.1]];
    animate(&mut glb, (node, "weights"), &[0.0, 1.0], &weights, "LINEAR");
    let model = read(&glb).unwrap();
    for step in 0..=1_000 {
        let along = step as f32 / 1_000.0;
        let pose = model.pose(f64::from(along), Play::First, false);
        let x = 0.1 + along * 0.8 * 0.7 + (0.9 - along * 0.8) * 0.3;
        assert!(close(pose.bounds.min, [x, 0.0, 0.0]), "{step}: {pose:?}");
        assert!(close(pose.bounds.max, [x, 1.0, 1.0]), "{step}: {pose:?}");
    }
}

#[test]
fn an_animation_may_shrink_a_model_to_nothing() {
    let mut glb = triangle();
    animate(
        &mut glb,
        (0, "scale"),
        &[0.0, 1.0],
        &[[1.0; 3], [0.0; 3]],
        "LINEAR",
    );
    let bounds = read(&glb).unwrap().pose(1.0, Play::First, false).bounds;
    assert_eq!(
        bounds,
        Bounds {
            min: [0.0; 3],
            max: [0.0; 3]
        }
    );
}

#[test]
fn a_moment_too_far_away_to_count_shows_the_model_still() {
    let mut glb = triangle();
    let child = glb.push("nodes", json!({"mesh": 0, "translation": [0, 1, 0]}));
    glb.json["nodes"][0]["children"] = json!([child]);
    let far = [[1.0; 3], [f32::MAX; 3]];
    animate(&mut glb, (0, "scale"), &[0.0, 1.0], &far, "LINEAR");
    animate(&mut glb, (child, "scale"), &[0.0], &[[f32::MAX; 3]], "STEP");
    glb.json["nodes"][0]["scale"] = json!([2, 2, 2]);
    let model = read(&glb).unwrap();
    let still = model.pose(0.0, Play::Still, false);
    assert_ne!(model.pose(0.0, Play::First, false), still);
    assert_eq!(model.pose(1.0, Play::First, false), still);
    assert_eq!(model.pose(0.0, Play::Number(1), false), still);

    // A file that is too far away before anything plays is refused, even
    // where only a joint nothing hangs from is.
    let mut glb = leg();
    let far = glb.push("nodes", json!({"scale": [3e38, 1, 1]}));
    glb.root(json!({"children": [far], "scale": [3e38, 1, 1]}));
    assert_eq!(
        Model::parse(&glb.bytes()).unwrap_err(),
        GlbError::Damaged("its parts are too far away to place")
    );
}

#[test]
fn a_pose_costs_the_same_for_many_vertices() {
    // 300,000 vertices on two joints, posed 2,000 times. Looking at every
    // vertex each time would take seconds even on a fast machine.
    let mut glb = leg();
    let count = 300_000;
    let places: Vec<[f32; 3]> = (0..count)
        .map(|at| [(at % 7) as f32, (at / 7) as f32, 0.0])
        .collect();
    let (places, joints) = (
        glb.floats(&places),
        glb.accessor(UNSIGNED_BYTE, "VEC4", count, &[0, 1, 0, 0].repeat(count)),
    );
    let weights = glb.floats(&vec![[0.5, 0.5, 0.0, 0.0]; count]);
    glb.json["meshes"][0]["primitives"] = json!([{"attributes": {
        "POSITION": places, "JOINTS_0": joints, "WEIGHTS_0": weights,
    }}]);
    let model = read(&glb).unwrap();
    assert_eq!(model.triangles_drawn(), 100_000);
    let start = Instant::now();
    for step in 0..2_000 {
        let pose = model.pose(f64::from(step) / 2_000.0, Play::First, true);
        assert_eq!(pose.joints.len(), 2);
    }
    let took = start.elapsed();
    assert!(took < Duration::from_millis(500), "took {took:?}");
}
