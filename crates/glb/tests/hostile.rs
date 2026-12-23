//! Files made to do harm: an error, or a model whose every index is good;
//! never a panic, a hang, or memory for what is only claimed.

use std::time::{Duration, Instant};

use cutlass_encode::CodecError;
use cutlass_glb::testing::{BYTE, FLOAT, Glb, UNSIGNED_INT, container, cube, everything, triangle};
use cutlass_glb::{GlbError, Model, Play};
use serde_json::{Value, json};

/// Long enough for a busy machine; a refusal takes well under a
/// millisecond, and filling memory for billions of claims far longer.
const SOON: Duration = Duration::from_secs(2);

/// Every index inside its list and every list as long as it says.
fn sound(model: &Model) -> bool {
    let nodes = model.nodes.iter().enumerate().all(|(at, node)| {
        node.parent.is_none_or(|parent| parent < at)
            && node.mesh.is_none_or(|mesh| {
                model.meshes.get(mesh).is_some_and(|mesh| {
                    mesh.primitives
                        .iter()
                        .all(|part| part.morphs.len() == node.weights.len())
                })
            })
            && node.skin.is_none_or(|skin| skin < model.skins.len())
    });
    let draws = model
        .draws
        .iter()
        .all(|node| model.nodes[*node].mesh.is_some());
    let parts = model.meshes.iter().flat_map(|mesh| &mesh.primitives);
    let parts = parts.into_iter().all(|part| {
        let count = part.positions.len();
        let numbers = part.positions.iter().chain(&part.normals).flatten();
        let tangents = part.tangents.iter().flatten().flatten();
        part.material < model.materials.len()
            && !part.indices.is_empty()
            && part.indices.len().is_multiple_of(3)
            && part.indices.iter().all(|corner| (*corner as usize) < count)
            && part.normals.len() == count
            && part
                .tangents
                .as_ref()
                .is_none_or(|list| list.len() == count)
            && part.uvs.iter().flatten().all(|list| list.len() == count)
            && part.colors.as_ref().is_none_or(|list| list.len() == count)
            && part.influences.as_ref().is_none_or(|influences| {
                matches!(influences.each, 4 | 8)
                    && influences.joints.len() == count * influences.each
                    && influences.weights.len() == count * influences.each
            })
            && part.morphs.iter().all(|morph| {
                [&morph.positions, &morph.normals, &morph.tangents]
                    .into_iter()
                    .flatten()
                    .all(|list| list.len() == count)
            })
            && numbers.chain(tangents).all(|number| number.is_finite())
    });
    let looks = model.materials.iter().all(|material| {
        [
            material.base_color_texture,
            material.metallic_roughness_texture,
            material.normal_texture,
            material.occlusion_texture,
            material.emissive_texture,
        ]
        .into_iter()
        .flatten()
        .all(|used| used.uv < 2 && used.texture < model.textures.len())
    });
    let pictures = model.images.iter().all(|image| {
        image.rgba.len() == image.width as usize * image.height as usize * 4
            && !image.rgba.is_empty()
    });
    let moves = model.animations.iter().all(|animation| {
        animation.channels.iter().all(|channel| {
            channel.node < model.nodes.len() && channel.track < animation.tracks.len()
        }) && animation.tracks.iter().all(|track| {
            !track.times.is_empty() && track.values.len() % (track.times.len() * track.width) == 0
        })
    });
    let sides = model.bounds.min.iter().zip(model.bounds.max);
    nodes
        && draws
        && parts
        && looks
        && pictures
        && moves
        && model
            .textures
            .iter()
            .all(|texture| texture.image < model.images.len())
        && model.skins.iter().all(|skin| {
            skin.joints.len() == skin.inverse_binds.len()
                && skin.joints.iter().all(|joint| *joint < model.nodes.len())
        })
        && sides.into_iter().all(|(low, high)| *low <= high)
}

/// Every number of every moment tried is finite, and every list as long as
/// the model says.
fn poses(model: &Model) -> bool {
    let plays = (0..model.animations.len()).map(Play::Number);
    plays.chain([Play::Still]).all(|play| {
        [-1.0, 0.0, 0.3, 0.5, 1.0, 1e9].into_iter().all(|seconds| {
            let pose = model.pose(seconds, play, seconds > 0.4);
            let sides = pose.bounds.min.iter().zip(pose.bounds.max);
            let numbers = pose.nodes.iter().chain(&pose.joints).flatten();
            pose.nodes.len() == model.nodes.len()
                && pose.draws.len() == model.draws.len()
                && numbers
                    .chain(&pose.weights)
                    .all(|number| number.is_finite())
                && sides.into_iter().all(|(low, high)| *low <= high)
        })
    })
}

/// The refusal, which must come soon, or `None` for a sound model.
fn refusal(bytes: &[u8]) -> Option<GlbError> {
    let start = Instant::now();
    let model = Model::parse(bytes);
    let took = start.elapsed();
    assert!(took < SOON, "took {took:?}");
    match model {
        Ok(model) => {
            assert!(sound(&model) && poses(&model));
            None
        }
        Err(error) => {
            assert!(!error.to_string().is_empty());
            Some(error)
        }
    }
}

fn damaged(glb: &Glb, what: &'static str) {
    assert_eq!(refusal(&glb.bytes()), Some(GlbError::Damaged(what)));
}

#[test]
fn every_cut_of_a_file_is_refused() -> Result<(), CodecError> {
    let bytes = everything()?.bytes();
    assert_eq!(refusal(&bytes), None);
    for end in 0..bytes.len() {
        assert!(refusal(&bytes[..end]).is_some(), "cut at {end}");
        // Again with the length in the header made to agree, so that the
        // cut is met further in.
        let mut cut = bytes[..end].to_vec();
        if let Some(length) = cut.get_mut(8..12) {
            length.copy_from_slice(&(end as u32).to_le_bytes());
            assert!(refusal(&cut).is_some(), "cut and relabelled at {end}");
        }
    }
    Ok(())
}

#[test]
fn no_changed_byte_breaks_the_reader() -> Result<(), CodecError> {
    for bytes in [triangle().bytes(), everything()?.bytes()] {
        let mut read = 0;
        for at in 0..bytes.len() {
            for flip in [0x01, 0x02, 0x10, 0x80, 0xff] {
                let mut changed = bytes.clone();
                changed[at] ^= flip;
                read += usize::from(refusal(&changed).is_none());
            }
        }
        // Many changes are harmless; if none were, this would test nothing
        // past the first check.
        assert!(read > bytes.len() / 4, "{read} of {}", bytes.len());
    }
    Ok(())
}

/// Calls `change` once for every value in the scene description.
fn each_place(value: &Value, path: &str, change: &mut impl FnMut(&str)) {
    if !path.is_empty() {
        change(path);
    }
    match value {
        Value::Array(items) => {
            for (at, item) in items.iter().enumerate() {
                each_place(item, &format!("{path}/{at}"), change);
            }
        }
        Value::Object(fields) => {
            for (key, item) in fields {
                each_place(item, &format!("{path}/{key}"), change);
            }
        }
        _ => {}
    }
}

#[test]
fn no_wrong_value_anywhere_breaks_the_reader() -> Result<(), CodecError> {
    let glb = everything()?;
    let mut places = Vec::new();
    each_place(&glb.json, "", &mut |path| places.push(path.to_owned()));
    assert!(places.len() > 300);
    let wrong = [
        json!(null),
        json!(true),
        json!(-1),
        json!(0),
        json!(1),
        json!(3),
        json!(0.5),
        json!(1e38),
        json!(1e300),
        json!(4_294_967_295_u32),
        json!(4_294_967_296_u64),
        json!(u64::MAX),
        json!("text"),
        json!([]),
        json!([0]),
        json!({}),
    ];
    for place in &places {
        for value in &wrong {
            let mut changed = glb.clone();
            if let Some(slot) = changed.json.pointer_mut(place) {
                *slot = value.clone();
            }
            refusal(&changed.bytes());
        }
    }
    Ok(())
}

#[test]
fn a_claim_of_billions_is_refused_at_once() {
    let huge = [
        u64::from(u32::MAX),
        1 << 32,
        1 << 62,
        u64::MAX / 12,
        u64::MAX / 4,
        u64::MAX,
    ];
    for count in huge {
        // With too few bytes for them.
        let mut glb = triangle();
        glb.json["accessors"][0]["count"] = json!(count);
        assert!(refusal(&glb.bytes()).is_some());
        // With no bytes at all: all zeros, says the format.
        let mut glb = triangle();
        glb.json["accessors"][0] = json!({"componentType": FLOAT, "type": "VEC3", "count": count});
        assert!(refusal(&glb.bytes()).is_some());
        // As corners of real vertices.
        let mut glb = triangle();
        glb.push(
            "accessors",
            json!({"componentType": UNSIGNED_INT, "type": "SCALAR", "count": count}),
        );
        glb.json["meshes"][0]["primitives"][0]["indices"] = json!(1);
        assert!(refusal(&glb.bytes()).is_some());
        // As keys of an animation.
        let mut glb = triangle();
        let empty = |kind: &str| json!({"componentType": FLOAT, "type": kind, "count": count});
        let input = glb.push("accessors", empty("SCALAR"));
        let output = glb.push("accessors", empty("VEC3"));
        glb.push(
            "animations",
            json!({
                "samplers": [{"input": input, "output": output}],
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "scale"}}],
            }),
        );
        assert!(refusal(&glb.bytes()).is_some());
    }
}

#[test]
fn a_few_sparse_values_do_not_make_billions_of_vertices() {
    let mut glb = triangle();
    let spots = glb.view(&[0; 4]);
    let values = glb.view(&[0; 12]);
    let sparse = json!({
        "count": 1,
        "indices": {"bufferView": spots, "componentType": UNSIGNED_INT},
        "values": {"bufferView": values},
    });
    glb.json["accessors"][0] = json!({
        "componentType": FLOAT, "type": "VEC3", "count": 3_999_999, "sparse": sparse
    });
    damaged(&glb, "a mesh has no bytes for its positions");
    // More stand-ins than elements, and more than there are bytes for.
    for count in [0_u64, 4, 1 << 40] {
        let mut glb = triangle();
        let mut sparse = sparse.clone();
        sparse["count"] = json!(count);
        glb.view(&[0; 4]);
        glb.view(&[0; 12]);
        glb.json["accessors"][0]["sparse"] = sparse;
        assert_eq!(refusal(&glb.bytes()), Some(GlbError::Field("sparse")));
    }
}

#[test]
fn offsets_that_overflow_or_point_past_the_end_are_refused() {
    for (list, key) in [
        ("accessors", "byteOffset"),
        ("bufferViews", "byteOffset"),
        ("bufferViews", "byteLength"),
    ] {
        for value in [1, 37, u64::from(u32::MAX), u64::MAX - 11, u64::MAX] {
            let mut glb = triangle();
            glb.json[list][0][key] = json!(value);
            assert!(refusal(&glb.bytes()).is_some(), "{list} {key} {value}");
        }
    }
    let mut glb = triangle();
    for stride in [1, 3, 8, 16, 252, 253, u64::MAX] {
        glb.json["bufferViews"][0]["byteStride"] = json!(stride);
        assert!(refusal(&glb.bytes()).is_some(), "stride {stride}");
    }
    glb.json["bufferViews"][0]["byteStride"] = json!(12);
    assert_eq!(refusal(&glb.bytes()), None);
    // The container's own lengths.
    for at in [8, 12] {
        let mut bytes = triangle().bytes();
        bytes[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            refusal(&bytes),
            Some(GlbError::Damaged("the file is cut short"))
        );
    }
}

#[test]
fn nodes_in_a_circle_or_with_two_parents_are_refused() {
    let round = "its nodes go round in a circle";
    let shared = "a node has two parents";
    for (children, expected) in [
        (vec![vec![0]], round),
        (vec![vec![1], vec![0]], round),
        (vec![vec![], vec![2], vec![3], vec![1]], round),
        (vec![vec![2], vec![2], vec![]], shared),
        (vec![vec![1, 1], vec![]], shared),
        (vec![vec![1], vec![2], vec![1]], shared),
    ] {
        let mut glb = triangle();
        glb.json["nodes"] = children
            .iter()
            .map(|children| json!({"mesh": 0, "children": children}))
            .collect();
        damaged(&glb, expected);
    }
}

#[test]
fn numbers_that_are_not_finite_are_refused() -> Result<(), CodecError> {
    let bad = "it holds numbers that are not finite";
    for number in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut glb = triangle();
        glb.bin[..4].copy_from_slice(&number.to_le_bytes());
        damaged(&glb, bad);
    }
    // In every float list of a file that has them all.
    let glb = everything()?;
    let accessors = glb.json["accessors"].as_array().cloned();
    let mut lists = 0;
    for accessor in accessors.unwrap_or_default() {
        let view = &glb.json["bufferViews"][accessor["bufferView"].as_u64().unwrap_or(0) as usize];
        if accessor["componentType"] != json!(FLOAT) || accessor.get("bufferView").is_none() {
            continue;
        }
        let start = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        let mut glb = glb.clone();
        glb.bin[start..start + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        damaged(&glb, bad);
        lists += 1;
    }
    assert_eq!(lists, 8);
    // In a matrix, by way of a number too large for a float.
    let mut glb = triangle();
    glb.json["nodes"][0]["translation"] = json!([1e39, 0, 0]);
    assert_eq!(refusal(&glb.bytes()), Some(GlbError::Field("translation")));
    // Finite, but not once they are put together.
    glb.json["nodes"][0] = json!({"mesh": 0, "scale": [1e38, 1, 1], "children": [1]});
    glb.push("nodes", json!({"mesh": 0, "scale": [1e38, 1, 1]}));
    damaged(&glb, "its parts are too far away to place");
    Ok(())
}

#[test]
fn an_index_outside_its_list_is_refused() -> Result<(), CodecError> {
    let good = everything()?;
    for path in [
        "/scene",
        "/scenes/0/nodes/0",
        "/nodes/1/children/0",
        "/nodes/2/mesh",
        "/nodes/2/skin",
        "/skins/0/joints/0",
        "/skins/0/inverseBindMatrices",
        "/meshes/0/primitives/0/indices",
        "/meshes/0/primitives/0/material",
        "/meshes/0/primitives/0/attributes/POSITION",
        "/meshes/0/primitives/0/attributes/NORMAL",
        "/meshes/0/primitives/0/targets/0/POSITION",
        "/materials/0/normalTexture/index",
        "/textures/0/source",
        "/textures/1/sampler",
        "/images/0/bufferView",
        "/accessors/0/bufferView",
        "/bufferViews/0/buffer",
        "/animations/0/channels/0/sampler",
        "/animations/0/channels/0/target/node",
        "/animations/0/samplers/0/input",
        "/animations/0/samplers/0/output",
    ] {
        let mut glb = good.clone();
        let slot = glb.json.pointer_mut(path);
        assert!(slot.is_some(), "{path}");
        if let Some(slot) = slot {
            *slot = json!(9999);
        }
        assert!(refusal(&glb.bytes()).is_some(), "{path}");
    }
    // A corner that names a vertex past the last, and a joint past the last.
    let mut glb = triangle();
    let corners = glb.indices(&[0, 1, 3]);
    glb.json["meshes"][0]["primitives"][0]["indices"] = json!(corners);
    damaged(&glb, "a triangle names a vertex that is not there");
    let mut glb = good;
    glb.json["skins"][0]["joints"] = json!([0]);
    damaged(&glb, "a mesh names a joint that is not there");
    Ok(())
}

#[test]
fn keys_that_run_backwards_or_do_not_match_are_refused() {
    let animate = |times: &[[f32; 1]], values: usize, kind: &str| {
        let mut glb = triangle();
        let input = glb.floats(times);
        let output = glb.floats(&vec![[1.0; 3]; values]);
        glb.push(
            "animations",
            json!({
                "samplers": [{"input": input, "output": output, "interpolation": kind}],
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "scale"}}],
            }),
        );
        refusal(&glb.bytes())
    };
    let order = Some(GlbError::Damaged("an animation's keys are out of order"));
    let count = Some(GlbError::Damaged(
        "an animation's keys and values do not match",
    ));
    assert_eq!(animate(&[[0.0], [1.0]], 2, "LINEAR"), None);
    assert_eq!(animate(&[[0.0], [1.0]], 6, "CUBICSPLINE"), None);
    assert_eq!(animate(&[[1.0], [0.5]], 2, "LINEAR"), order);
    assert_eq!(animate(&[[-1.0], [0.5]], 2, "STEP"), order);
    assert_eq!(animate(&[[0.0], [1.0]], 3, "LINEAR"), count);
    assert_eq!(animate(&[[0.0], [1.0]], 2, "CUBICSPLINE"), count);
}

#[test]
fn many_small_parts_that_share_one_large_list_do_not_take_forever() {
    // Were each part to look at the whole list, this would be 30 000 times
    // a million steps.
    let mut glb = Glb::new();
    let count = 1_000_000;
    let mut places = vec![0_u8; count * 4];
    places[4] = 1;
    places[9] = 1;
    let view = glb.view(&places);
    glb.json["bufferViews"][view]["byteStride"] = json!(4);
    let places = glb.push(
        "accessors",
        json!({"bufferView": view, "componentType": BYTE, "type": "VEC3", "count": count}),
    );
    let corners = glb.indices(&[0, 1, 2]);
    let part = json!({"attributes": {"POSITION": places}, "indices": corners});
    glb.mesh(json!(vec![part; 30_000]));
    glb.root(json!({"mesh": 0}));
    assert_eq!(refusal(&glb.bytes()), None);
}

#[test]
fn many_faces_on_one_edge_do_not_take_forever() {
    // Pairing each face on the edge with each other one would be ten
    // thousand million steps.
    let count = 100_000;
    let mut glb = cube(json!({"normalTexture": {"index": 0}}));
    let picture = cutlass_glb::testing::png(1, 1, &[128, 128, 255, 255]).unwrap();
    glb.texture(&picture);
    let corners = glb.indices(&[0, 1, 2].repeat(count));
    glb.json["meshes"][0]["primitives"][0]["indices"] = json!(corners);
    assert_eq!(refusal(&glb.bytes()), None);
    // The same with a new third vertex each time.
    let mut places = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let mut corners = Vec::new();
    for at in 0..count as u32 {
        places.push([0.0, 1.0, at as f32]);
        corners.extend([0, 1, at + 2]);
    }
    let normals = vec![[0.0, 0.0, 1.0]; places.len()];
    let uvs: Vec<[f32; 2]> = places.iter().map(|[x, y, _]| [*x, *y]).collect();
    let (places, normals, uvs) = (glb.floats(&places), glb.floats(&normals), glb.floats(&uvs));
    let corners = glb.indices(&corners);
    let part = &mut glb.json["meshes"][0]["primitives"][0];
    part["attributes"] = json!({"POSITION": places, "NORMAL": normals, "TEXCOORD_0": uvs});
    part["indices"] = json!(corners);
    assert_eq!(refusal(&glb.bytes()), None);
}

#[test]
fn a_scene_description_made_to_swell_is_refused_before_it_is_parsed() {
    // Each of these is many times larger once parsed.
    for (piece, count) in [
        ("{\"a\":0},", 1_000_000),
        ("0,", 4_000_000),
        ("[],", 4_000_000),
    ] {
        let mut text = String::from("{\"asset\":{\"version\":\"2.0\"},\"extras\":[");
        text.push_str(&piece.repeat(count));
        text.push_str("0]}");
        let error = refusal(&container(2, text.as_bytes(), None));
        assert!(
            matches!(
                error,
                Some(GlbError::Limit(cutlass_glb::limits::Cap::JsonValues, _))
            ),
            "{error:?}"
        );
    }
    // Deep instead of wide.
    let deep = "[".repeat(100_000);
    assert!(matches!(
        refusal(&container(2, deep.as_bytes(), None)),
        Some(GlbError::Json(_))
    ));
}
