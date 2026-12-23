//! Files this crate does not read say why and what to do, and files past a
//! cap name it.

use cutlass_encode::CodecError;
use cutlass_glb::limits::{Cap, Limits};
use cutlass_glb::testing::{FLOAT, Glb, UNSIGNED_BYTE, container, cube, everything, png, triangle};
use cutlass_glb::{Compression, GlbError, Model};
use serde_json::{Value, json};

fn refusal(glb: &Glb) -> Option<GlbError> {
    Model::parse(&glb.bytes()).err()
}

fn words(glb: &Glb) -> String {
    refusal(glb).map_or_else(|| "it was read".to_owned(), |error| error.to_string())
}

const COMPRESSED: &str = "this model uses compressed geometry; export it again without compression";
const BASIS: &str = "this model uses Basis textures; export it again with PNG or JPEG textures";
const OLD: &str = "this model is glTF 1.0; export it again as glTF 2.0";
const SIDE: &str =
    "this model keeps part of itself in another file; export it again as one GLB file";

#[test]
fn a_required_extension_is_refused_by_name() {
    let mut glb = triangle();
    for (name, expected) in [
        ("KHR_draco_mesh_compression", COMPRESSED),
        ("EXT_meshopt_compression", COMPRESSED),
        ("KHR_meshopt_compression", COMPRESSED),
        ("KHR_texture_basisu", BASIS),
        (
            "KHR_materials_transmission",
            "this model needs KHR_materials_transmission, which Cutlass does not read; \
             export it again without it",
        ),
        (
            "BAD\u{0}\u{1b}[31m",
            "this model needs BAD[31m, which Cutlass does not read; export it again without it",
        ),
    ] {
        glb.json["extensionsRequired"] = json!([name]);
        assert_eq!(words(&glb), expected);
    }
    // The one a person can act on is named, wherever it is in the list.
    glb.json["extensionsRequired"] = json!(["X_other", "KHR_draco_mesh_compression"]);
    assert_eq!(
        refusal(&glb),
        Some(GlbError::Compressed(Compression::Draco))
    );
    glb.json["extensionsRequired"] = json!(["X".repeat(10_000)]);
    assert!(words(&glb).len() < 200);
    for read in [
        "EXT_texture_webp",
        "KHR_mesh_quantization",
        "KHR_texture_transform",
        "KHR_materials_unlit",
        "KHR_materials_emissive_strength",
    ] {
        glb.json["extensionsRequired"] = json!([read]);
        assert_eq!(refusal(&glb), None, "{read}");
    }
}

#[test]
fn draco_that_can_be_done_without_is_ignored_and_draco_alone_is_refused() {
    let mut glb = cube(json!({}));
    let view = glb.view(b"compressed");
    glb.json["extensionsUsed"] = json!(["KHR_draco_mesh_compression"]);
    glb.json["meshes"][0]["primitives"][0]["extensions"] = json!({
        "KHR_draco_mesh_compression": {"bufferView": view, "attributes": {"POSITION": 0}}
    });
    let model = Model::parse(&glb.bytes()).unwrap();
    assert_eq!(model.triangles_drawn(), 12);
    // Any one accessor left empty for the decoder to fill.
    for accessor in 0..4 {
        let mut glb = glb.clone();
        glb.json["accessors"][accessor]
            .as_object_mut()
            .unwrap()
            .remove("bufferView");
        assert_eq!(words(&glb), COMPRESSED);
        assert_eq!(
            refusal(&glb),
            Some(GlbError::Compressed(Compression::Draco))
        );
    }
}

#[test]
fn meshopt_that_can_be_done_without_is_ignored_and_meshopt_alone_is_refused() {
    for name in ["EXT_meshopt_compression", "KHR_meshopt_compression"] {
        let mut glb = triangle();
        glb.json["extensionsUsed"] = json!([name]);
        glb.json["bufferViews"][0]["extensions"] =
            json!({name: {"buffer": 0, "byteLength": 4, "byteStride": 12, "count": 3}});
        assert_eq!(refusal(&glb), None);
        // The plain copy was left out: its buffer has a size and no bytes.
        glb.json["buffers"] = json!([
            {"byteLength": 36},
            {"byteLength": 36, "extensions": {name: {"fallback": true}}},
        ]);
        glb.json["bufferViews"][0]["buffer"] = json!(1);
        assert_eq!(words(&glb), COMPRESSED);
        assert_eq!(
            refusal(&glb),
            Some(GlbError::Compressed(Compression::Meshopt))
        );
    }
}

#[test]
fn basis_with_a_plain_picture_beside_it_is_ignored_and_basis_alone_is_refused() {
    let mut glb = cube(json!({"normalTexture": {"index": 0}}));
    glb.texture(&png(1, 1, &[1, 2, 3, 4]).unwrap());
    let view = glb.view(b"\xabKTX 20\xbb\r\n\x1a\n and so on");
    let image = glb.push(
        "images",
        json!({"bufferView": view, "mimeType": "image/ktx2"}),
    );
    let basis = json!({"KHR_texture_basisu": {"source": image}});
    glb.json["textures"][0]["extensions"] = basis.clone();
    assert_eq!(refusal(&glb), None);
    glb.json["textures"][0] = json!({"extensions": basis});
    assert_eq!(words(&glb), BASIS);
    // Named as if it were an ordinary picture.
    glb.json["textures"][0] = json!({"source": image});
    assert_eq!(words(&glb), BASIS);
}

#[test]
fn another_version_is_refused() {
    let json = triangle().json.to_string();
    let error = |version| {
        Model::parse(&container(version, json.as_bytes(), None))
            .unwrap_err()
            .to_string()
    };
    let new = "this model needs a newer glTF than 2.0; export it again as glTF 2.0";
    assert_eq!(error(1), OLD);
    assert_eq!(error(3), new);
    let mut glb = triangle();
    for (asset, expected) in [
        (json!({"version": "1.0"}), OLD),
        (json!({"version": "1.1"}), OLD),
        (json!({"version": "3.0"}), new),
        (json!({"version": "2.1", "minVersion": "2.1"}), new),
        (
            json!({"version": "2.1", "minVersion": "2.0"}),
            "it was read",
        ),
        (json!({"version": "2.1"}), "it was read"),
        (
            json!({"version": 2.0}),
            "this model is damaged: its \"version\" is not valid",
        ),
        (
            json!({}),
            "this model is damaged: its \"version\" is not valid",
        ),
    ] {
        glb.json["asset"] = asset;
        assert_eq!(words(&glb), expected);
    }
}

#[test]
fn parts_in_another_file_are_refused_and_never_looked_for() {
    for address in [
        "side.bin",
        "../../etc/passwd",
        "file:///etc/passwd",
        "https://x.test/a",
    ] {
        let mut glb = triangle();
        glb.json["buffers"] = json!([{"byteLength": 36, "uri": address}]);
        assert_eq!(words(&glb), SIDE);
        let mut glb = cube(json!({"normalTexture": {"index": 0}}));
        glb.push("textures", json!({"source": 0}));
        glb.push("images", json!({"uri": address}));
        assert_eq!(words(&glb), SIDE);
    }
}

#[test]
fn a_texture_that_cannot_be_read_says_so() {
    let with = |picture: &[u8]| {
        let mut glb = cube(json!({"normalTexture": {"index": 0}}));
        glb.texture(picture);
        words(&glb)
    };
    assert_eq!(
        with(b"GIF89a and so on"),
        "a texture in this model cannot be read: it is not a PNG, JPEG or WebP picture"
    );
    assert_eq!(
        with(b"\x89PNG\r\n\x1a\n"),
        "a texture in this model cannot be read: it is cut short"
    );
    let mut picture = png(4, 4, &[7; 64]).unwrap();
    picture.truncate(picture.len() - 20);
    assert!(with(&picture).starts_with("a texture in this model cannot be read: "));
}

#[test]
fn a_file_with_no_surface_is_refused() {
    let nothing = "this model has nothing to draw: it holds no surfaces";
    assert_eq!(words(&Glb::new()), nothing);
    for mode in 0..4 {
        let mut glb = triangle();
        glb.json["meshes"][0]["primitives"][0]["mode"] = json!(mode);
        assert_eq!(words(&glb), nothing);
    }
    // Every vertex in one place.
    let mut glb = triangle();
    glb.bin = vec![0; 36];
    assert_eq!(words(&glb), nothing);
    // A mesh in the file that the scene does not show.
    let mut glb = triangle();
    glb.json["scenes"][0]["nodes"] = json!([]);
    assert_eq!(words(&glb), nothing);
}

#[test]
fn bytes_that_are_not_a_model_are_refused() {
    for bytes in [
        &b""[..],
        b"glT",
        b"FBX file",
        b"{\"asset\":{\"version\":\"2.0\"}}",
    ] {
        assert_eq!(Model::parse(bytes).err(), Some(GlbError::NotGlb));
    }
    assert_eq!(GlbError::NotGlb.to_string(), "this is not a GLB file");
    let words = Model::parse(&container(2, b"{\"asset\"", None))
        .unwrap_err()
        .to_string();
    assert!(
        words.starts_with("this model is damaged: its JSON says "),
        "{words}"
    );
}

/// The caps for a phone or a test: everything tiny.
fn within(change: impl FnOnce(&mut Limits)) -> Limits {
    let mut limits = Limits::default();
    change(&mut limits);
    limits
}

fn outcome(glb: &Glb, limits: &Limits) -> Result<(), GlbError> {
    Model::parse_within(&glb.bytes(), limits).map(|_| ())
}

/// `glb` is read at `most`, and refused with `cap` one below it.
fn check(cap: Cap, glb: &Glb, most: usize, set: impl Fn(&mut Limits, usize)) {
    assert_eq!(
        outcome(glb, &within(|limits| set(limits, most))),
        Ok(()),
        "{cap:?} at {most}"
    );
    assert_eq!(
        outcome(glb, &within(|limits| set(limits, most - 1))),
        Err(GlbError::Limit(cap, most as u64 - 1)),
        "{cap:?} past {}",
        most - 1
    );
}

fn json_length(glb: &Glb) -> usize {
    let bytes = glb.bytes();
    u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize
}

#[test]
fn every_cap_reads_at_its_limit_and_refuses_just_past_it() -> Result<(), CodecError> {
    let all = everything()?;
    check(Cap::FileBytes, &all, all.bytes().len(), |limits, most| {
        limits.file_bytes = most;
    });
    check(Cap::JsonBytes, &all, json_length(&all), |limits, most| {
        limits.json_bytes = most;
    });
    // Two triangles of the strip, two of the fan.
    check(Cap::Triangles, &all, 4, |limits, most| {
        limits.triangles = most
    });
    // The strip keeps four; the flat fan needs three for each triangle.
    check(Cap::Vertices, &all, 10, |limits, most| {
        limits.vertices = most
    });
    check(Cap::Draws, &all, 2, |limits, most| limits.draws = most);
    check(Cap::Images, &all, 2, |limits, most| limits.images = most);
    check(Cap::ImageEdge, &all, 2, |limits, most| {
        limits.image_edge_read = most as u32;
    });
    check(Cap::ImageBytes, &all, 32, |limits, most| {
        limits.image_bytes = most
    });
    check(Cap::Nodes, &all, 4, |limits, most| limits.nodes = most);
    check(Cap::Depth, &all, 2, |limits, most| limits.depth = most);
    check(Cap::Joints, &all, 2, |limits, most| limits.joints = most);
    check(Cap::JointsDrawn, &all, 2, |limits, most| {
        limits.joints_drawn = most
    });
    check(Cap::MorphTargets, &all, 1, |limits, most| {
        limits.morph_targets = most
    });
    check(Cap::MorphVertices, &all, 4, |limits, most| {
        limits.morph_vertices = most
    });
    check(Cap::Animations, &all, 1, |limits, most| {
        limits.animations = most
    });
    check(Cap::AnimationSeconds, &all, 1, |limits, most| {
        limits.animation_seconds = most as f32;
    });
    check(Cap::Keys, &all, 6, |limits, most| limits.keys = most);

    // Values and objects are held to a count of marks that may be a little
    // high, so the edge is found here, not counted.
    let least = |set: fn(&mut Limits, usize)| {
        let reads = |most| outcome(&all, &within(|limits| set(limits, most))).is_ok();
        let least = (0..10_000).find(|most| reads(*most)).unwrap_or(0);
        check(Cap::JsonValues, &all, least, set);
        least
    };
    let values = least(|limits, most| limits.json_values = most);
    let objects = least(|limits, most| limits.json_objects = most);
    assert!(objects > 50 && values > objects, "{values} {objects}");
    Ok(())
}

#[test]
fn a_mesh_shown_again_counts_again() {
    let mut glb = triangle();
    for _ in 0..9 {
        glb.root(json!({"mesh": 0}));
    }
    check(Cap::Triangles, &glb, 10, |limits, most| {
        limits.triangles = most
    });
    check(Cap::Draws, &glb, 10, |limits, most| limits.draws = most);
    // It is held once.
    check(Cap::Vertices, &glb, 3, |limits, most| {
        limits.vertices = most
    });
}

#[test]
fn a_texture_too_large_to_keep_is_halved_and_counted_at_that_size() -> Result<(), CodecError> {
    let mut texels = Vec::new();
    for _ in 0..8 {
        texels.extend([0, 0, 0, 255, 255, 255, 255, 255]);
    }
    let mut glb = cube(json!({"occlusionTexture": {"index": 0}}));
    glb.texture(&png(16, 1, &texels)?);
    let limits = within(|limits| limits.image_edge_kept = 8);
    let model = Model::parse_within(&glb.bytes(), &limits).unwrap();
    assert_eq!((model.images[0].width, model.images[0].height), (8, 1));
    assert_eq!(model.images[0].rgba, [128, 128, 128, 255].repeat(8));
    // What is kept is what counts.
    assert_eq!(
        outcome(
            &glb,
            &Limits {
                image_bytes: 32,
                ..limits
            }
        ),
        Ok(())
    );
    Ok(())
}

/// A PNG that says it is `width` by `height`; its body is never reached.
fn claims(width: u32, height: u32) -> Vec<u8> {
    let mut picture = b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR".to_vec();
    picture.extend(width.to_be_bytes());
    picture.extend(height.to_be_bytes());
    picture.extend([8, 6, 0, 0, 0, 0, 0, 0, 0]);
    picture
}

#[test]
fn the_shipped_caps_are_the_ones_agreed() {
    // The file itself.
    let huge = vec![0; (256 << 20) + 1];
    assert_eq!(
        Model::parse(&huge).unwrap_err().to_string(),
        "this model's file is too large; the most is 256 MB"
    );
    drop(huge);
    let text = vec![b' '; (32 << 20) + 4];
    assert_eq!(
        Model::parse(&container(2, &text, None))
            .unwrap_err()
            .to_string(),
        "this model's scene description is too large; the most is 32 MB"
    );
    drop(text);

    // Pictures, by what their headers say.
    let mut glb = cube(json!({"normalTexture": {"index": 0}}));
    glb.texture(&claims(8193, 1));
    assert_eq!(
        words(&glb),
        "a texture in this model is too large; the most is 8,192 pixels a side"
    );
    // Eight that are kept at 4096 fill the room; a ninth is one too many.
    let mut glb = Glb::new();
    let places = glb.floats(&[[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    let mut parts = Vec::new();
    for _ in 0..9 {
        let texture = glb.texture(&claims(8192, 8192));
        let material = glb.push("materials", json!({"normalTexture": {"index": texture}}));
        parts.push(json!({"attributes": {"POSITION": places}, "material": material}));
    }
    glb.mesh(json!(parts));
    glb.root(json!({"mesh": 0}));
    assert_eq!(
        words(&glb),
        "this model's textures are too large together; the most is 512 MB"
    );

    // Two thousand triangles a thousand times, and one more time.
    let mut glb = triangle();
    let corners = glb.accessor(UNSIGNED_BYTE, "SCALAR", 6000, &[0, 1, 2].repeat(2000));
    glb.json["meshes"][0]["primitives"][0]["indices"] = json!(corners);
    for _ in 0..999 {
        glb.root(json!({"mesh": 0}));
    }
    assert_eq!(refusal(&glb), None);
    glb.root(json!({"mesh": 0}));
    assert_eq!(
        words(&glb),
        "this model has too many triangles; the most is 2,000,000"
    );

    // Triangles with no normals share no vertex, and there is still room for
    // as many of them as a model may have: five parts of a third of a million
    // pass every cap, and are refused only for having no size.
    let mut glb = Glb::new();
    let count = 1_000_000;
    let view = glb.view(&vec![0; count * 4]);
    glb.json["bufferViews"][view]["byteStride"] = json!(4);
    let places = glb.push(
        "accessors",
        json!({"bufferView": view, "componentType": 5120, "type": "VEC3", "count": count - 1}),
    );
    let part = json!({"attributes": {"POSITION": places}});
    glb.mesh(json!(vec![part; 5]));
    glb.root(json!({"mesh": 0}));
    assert_eq!(refusal(&glb), Some(GlbError::Nothing));
    assert_eq!(
        GlbError::Limit(Cap::Vertices, 6_000_000).to_string(),
        "this model has too many vertices; the most is 6,000,000"
    );
    let limits = Limits::default();
    assert_eq!(limits.vertices, limits.triangles * 3);

    let mut glb = triangle();
    let nodes = |count: usize| -> Vec<Value> { vec![json!({}); count] };
    glb.json["nodes"] = json!(nodes(20_000));
    glb.json["nodes"][0]["mesh"] = json!(0);
    assert_eq!(refusal(&glb), None);
    glb.push("nodes", json!({}));
    assert_eq!(
        words(&glb),
        "this model has too many nodes; the most is 20,000"
    );
    let chain = |depth: usize| {
        let mut glb = triangle();
        let last = json!({"mesh": 0});
        glb.json["nodes"] = (1..depth)
            .map(|next| json!({"children": [next]}))
            .chain([last])
            .collect();
        glb
    };
    assert_eq!(refusal(&chain(128)), None);
    assert_eq!(
        words(&chain(129)),
        "this model has too many nodes inside each other; the most is 128"
    );

    let mut glb = triangle();
    glb.json["animations"] = json!(vec![json!({}); 256]);
    assert_eq!(refusal(&glb), None);
    glb.push("animations", json!({}));
    assert_eq!(
        words(&glb),
        "this model has too many animations; the most is 256"
    );
    let lasting = |seconds: f32| {
        let mut glb = triangle();
        let times = glb.floats(&[[0.0], [seconds]]);
        let places = glb.floats(&[[0.0; 3]; 2]);
        glb.push(
            "animations",
            json!({
                "samplers": [{"input": times, "output": places}],
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "scale"}}],
            }),
        );
        glb
    };
    assert_eq!(refusal(&lasting(600.0)), None);
    assert_eq!(
        words(&lasting(600.1)),
        "an animation in this model is too long; the most is 600 seconds"
    );

    let mut glb = triangle();
    glb.json["meshes"][0]["primitives"][0]["targets"] = json!(vec![json!({}); 64]);
    assert_eq!(refusal(&glb), None);
    glb.json["meshes"][0]["primitives"][0]["targets"] = json!(vec![json!({}); 65]);
    assert_eq!(
        words(&glb),
        "this model has too many morph targets in a mesh; the most is 64"
    );

    let jointed = |count: usize| {
        let mut glb = triangle();
        let joints = glb.accessor(UNSIGNED_BYTE, "VEC4", 3, &[0; 12]);
        let weights = glb.accessor(FLOAT, "VEC4", 3, &[0; 48]);
        let attributes = &mut glb.json["meshes"][0]["primitives"][0]["attributes"];
        attributes["JOINTS_0"] = json!(joints);
        attributes["WEIGHTS_0"] = json!(weights);
        glb.push("skins", json!({"joints": vec![0; count]}));
        glb.json["nodes"][0]["skin"] = json!(0);
        glb
    };
    assert_eq!(refusal(&jointed(1024)), None);
    assert_eq!(
        words(&jointed(1025)),
        "this model has too many joints in a skin; the most is 1,024"
    );
    assert_eq!(
        GlbError::Limit(Cap::Images, 128).to_string(),
        "this model has too many textures; the most is 128"
    );
}
