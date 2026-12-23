//! What a file holds is what comes out, to the last number.

use cutlass_encode::CodecError;
use cutlass_glb::testing::{
    BYTE, Glb, SHORT, UNSIGNED_BYTE, UNSIGNED_SHORT, container, cube, everything, jpeg, png,
    triangle, webp,
};
use cutlass_glb::{
    AlphaMode, Bounds, Channel, Filter, GlbError, Interpolation, Local, Material, Model, Sampler,
    Target, TextureUse, UvTransform, Wrap,
};
use serde_json::{Value, json};

fn read(glb: &Glb) -> Result<Model, GlbError> {
    Model::parse(&glb.bytes())
}

fn close<const N: usize>(left: [f32; N], right: [f32; N]) -> bool {
    left.iter()
        .zip(right)
        .all(|(left, right)| (left - right).abs() < 1e-5)
}

/// A file of one primitive.
fn with_primitive(build: impl FnOnce(&mut Glb) -> Value) -> Glb {
    let mut glb = Glb::new();
    let primitive = build(&mut glb);
    let mesh = glb.mesh(json!([primitive]));
    glb.root(json!({"mesh": mesh}));
    glb
}

const SQUARE: [[f32; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
];

#[test]
fn the_smallest_file_reads_with_flat_normals_and_the_plain_material() {
    let model = read(&triangle()).unwrap();
    assert_eq!(model.draws, [0]);
    let primitive = &model.meshes[0].primitives[0];
    assert_eq!(
        primitive.positions,
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    );
    assert_eq!(primitive.normals, [[0.0, 0.0, 1.0]; 3]);
    assert_eq!(primitive.indices, [0, 1, 2]);
    assert_eq!(primitive.tangents, None);
    assert_eq!(primitive.uvs, [None, None]);
    assert_eq!(model.materials, [Material::default()]);
    assert!(model.images.is_empty() && model.animations.is_empty());
    assert_eq!(
        model.bounds,
        Bounds {
            min: [0.0; 3],
            max: [1.0, 1.0, 0.0]
        }
    );
}

#[test]
fn every_model_has_a_number_of_its_own() {
    let bytes = triangle().bytes();
    let first = Model::parse(&bytes).unwrap();
    let second = Model::parse(&bytes).unwrap();
    assert_ne!(first.id(), second.id());
    assert_eq!(first.clone().id(), first.id());
}

#[test]
fn a_cube_keeps_its_vertices_normals_and_coordinates() {
    let model = read(&cube(json!({}))).unwrap();
    let primitive = &model.meshes[0].primitives[0];
    assert_eq!(primitive.positions.len(), 24);
    assert_eq!(primitive.positions[0], [-1.0, -1.0, 1.0]);
    assert_eq!(primitive.normals[4], [0.0, 0.0, -1.0]);
    assert_eq!(primitive.uvs[0].as_ref().unwrap()[2], [1.0, 0.0]);
    assert_eq!(primitive.indices[..6], [0, 1, 2, 0, 2, 3]);
    assert_eq!(model.triangles_drawn(), 12);
    assert_eq!(
        model.bounds,
        Bounds {
            min: [-1.0; 3],
            max: [1.0; 3]
        }
    );
    // Every face looks away from the middle, as its corners' order says.
    for triangle in primitive.indices.as_chunks::<3>().0 {
        let [a, b, c] = triangle.map(|corner| primitive.positions[corner as usize]);
        let u = [0, 1, 2].map(|at| b[at] - a[at]);
        let v = [0, 1, 2].map(|at| c[at] - a[at]);
        let normal = primitive.normals[triangle[0] as usize];
        let along = (u[1] * v[2] - u[2] * v[1]) * normal[0]
            + (u[2] * v[0] - u[0] * v[2]) * normal[1]
            + (u[0] * v[1] - u[1] * v[0]) * normal[2];
        assert_eq!(along, 4.0);
    }
}

#[test]
fn strips_and_fans_become_triangles_the_same_way_round() {
    let build = |mode: u32, corners: Option<Vec<u32>>| {
        let model = read(&with_primitive(|glb| {
            let places = glb.floats(&[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 2.0, 0.0],
            ]);
            let normals = glb.floats(&[[0.0, 0.0, 1.0]; 5]);
            let mut primitive =
                json!({"mode": mode, "attributes": {"POSITION": places, "NORMAL": normals}});
            if let Some(corners) = corners {
                primitive["indices"] = json!(glb.indices(&corners));
            }
            primitive
        }))
        .unwrap();
        model.meshes[0].primitives[0].indices.clone()
    };
    assert_eq!(build(5, None), [0, 1, 2, 1, 3, 2, 2, 3, 4]);
    assert_eq!(build(6, None), [1, 2, 0, 2, 3, 0, 3, 4, 0]);
    // Two corners left over make no triangle.
    assert_eq!(build(4, None), [0, 1, 2]);
    // A strip jumps by naming a vertex twice.
    assert_eq!(
        build(5, Some(vec![0, 1, 2, 2, 1, 1, 3, 4])),
        [0, 1, 2, 1, 4, 3]
    );
}

#[test]
fn only_the_vertices_a_part_uses_are_kept() {
    let model = read(&with_primitive(|glb| {
        let mut places = vec![[9.0, 9.0, 9.0]; 100];
        places[10] = [0.0, 0.0, 0.0];
        places[40] = [1.0, 0.0, 0.0];
        places[99] = [0.0, 1.0, 0.0];
        let places = glb.floats(&places);
        let normals = glb.floats(&[[0.0, 0.0, 2.0]; 100]);
        json!({
            "attributes": {"POSITION": places, "NORMAL": normals},
            "indices": glb.indices(&[99, 10, 40]),
        })
    }))
    .unwrap();
    let primitive = &model.meshes[0].primitives[0];
    assert_eq!(
        primitive.positions,
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    );
    assert_eq!(primitive.indices, [2, 0, 1]);
    assert_eq!(primitive.normals, [[0.0, 0.0, 1.0]; 3]);
}

#[test]
fn flat_normals_give_each_face_its_own_vertices() {
    let model = read(&with_primitive(|glb| {
        let places = glb.floats(&[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]);
        // A tangent with no normal is ignored.
        let tangents = glb.floats(&[[0.0, 0.0, 1.0, 1.0]; 4]);
        json!({
            "attributes": {"POSITION": places, "TANGENT": tangents},
            "indices": glb.indices(&[0, 1, 2, 0, 3, 1]),
        })
    }))
    .unwrap();
    let primitive = &model.meshes[0].primitives[0];
    assert_eq!(primitive.indices, [0, 1, 2, 3, 4, 5]);
    assert_eq!(primitive.normals[..3], [[0.0, 0.0, 1.0]; 3]);
    assert_eq!(primitive.normals[3..], [[0.0, 1.0, 0.0]; 3]);
    assert_eq!(primitive.positions[4], [0.0, 0.0, 1.0]);
}

#[test]
fn a_normal_of_no_length_is_taken_from_the_faces() {
    let model = read(&with_primitive(|glb| {
        let places = glb.floats(&[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let normals = glb.floats(&[[0.0; 3], [0.0, 3.0, 4.0], [0.0; 3]]);
        json!({"attributes": {"POSITION": places, "NORMAL": normals}})
    }))
    .unwrap();
    let normals = &model.meshes[0].primitives[0].normals;
    assert_eq!(normals[0], [1.0, 0.0, 0.0]);
    assert!(close(normals[1], [0.0, 0.6, 0.8]));
    assert_eq!(normals[2], [1.0, 0.0, 0.0]);
}

/// A square mapped by `uvs`, with a normal map on it.
fn mapped(
    corners: &[u32],
    places: &[[f32; 3]],
    uvs: &[[f32; 2]],
    extra: Value,
) -> Result<Glb, CodecError> {
    let normals = vec![[0.0, 0.0, 1.0]; places.len()];
    let mut glb = Glb::new();
    let texture = glb.texture(&png(1, 1, &[128, 128, 255, 255])?);
    let mut normal = json!({"index": texture});
    normal["extensions"] = extra;
    let material = glb.push("materials", json!({"normalTexture": normal}));
    let (places, normals, uvs) = (glb.floats(places), glb.floats(&normals), glb.floats(uvs));
    let corners = glb.indices(corners);
    let mesh = glb.mesh(json!([{
        "attributes": {"POSITION": places, "NORMAL": normals, "TEXCOORD_0": uvs},
        "indices": corners,
        "material": material,
    }]));
    glb.root(json!({"mesh": mesh}));
    Ok(glb)
}

const PICTURE_UPRIGHT: [[f32; 2]; 4] = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];

#[test]
fn tangents_follow_the_picture_when_the_file_has_none() {
    let tangents = |uvs: &[[f32; 2]], extra: Value| {
        let model = read(&mapped(&[0, 1, 2, 0, 2, 3], &SQUARE, uvs, extra).unwrap()).unwrap();
        let primitive = &model.meshes[0].primitives[0];
        assert_eq!(primitive.positions, SQUARE);
        primitive.tangents.clone().unwrap()
    };
    // The picture stands upright on the square, so its green, up in the
    // picture, is up on the square: normal × tangent × side = +y.
    assert_eq!(
        tangents(&PICTURE_UPRIGHT, json!({})),
        [[1.0, 0.0, 0.0, 1.0]; 4]
    );
    // Seen from behind, or mirrored: u rises to the left.
    let mirrored = PICTURE_UPRIGHT.map(|[u, v]| [1.0 - u, v]);
    assert_eq!(tangents(&mirrored, json!({})), [[-1.0, 0.0, 0.0, -1.0]; 4]);
    // Turned by the transform the material puts on the picture: the example
    // in KHR_texture_transform, where u rises with -y of the square.
    let turned = tangents(
        &PICTURE_UPRIGHT,
        json!({"KHR_texture_transform": {"rotation": std::f32::consts::FRAC_PI_2}}),
    );
    for tangent in turned {
        assert!(close(tangent, [0.0, -1.0, 0.0, 1.0]), "{tangent:?}");
    }
}

#[test]
fn a_mirrored_seam_gives_its_vertices_two_tangents() {
    // Two squares side by side, the right one the left one mirrored, sharing
    // the two vertices between them.
    let places = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [2.0, 1.0, 0.0],
    ];
    let uvs = [
        [0.0, 1.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 0.0],
    ];
    let corners = [0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4];
    let model = read(&mapped(&corners, &places, &uvs, json!({})).unwrap()).unwrap();
    let primitive = &model.meshes[0].primitives[0];
    let tangents = primitive.tangents.as_ref().unwrap();
    assert_eq!(primitive.positions.len(), 8);
    assert_eq!(primitive.normals.len(), 8);
    assert_eq!(primitive.uvs[0].as_ref().unwrap().len(), 8);
    for (at, corner) in primitive.indices.iter().enumerate() {
        let corner = *corner as usize;
        assert_eq!(primitive.positions[corner], places[corners[at] as usize]);
        let expected = if at < 6 {
            [1.0, 0.0, 0.0, 1.0]
        } else {
            [-1.0, 0.0, 0.0, -1.0]
        };
        assert_eq!(tangents[corner], expected, "corner {at}");
    }
}

#[test]
fn tangents_do_not_depend_on_how_the_file_numbers_its_vertices() {
    // A bent strip, once with shared vertices and once with none shared.
    let place = |at: usize| {
        let angle = at as f32 * 0.4;
        [angle.sin(), (at % 2) as f32, angle.cos()]
    };
    let build = |shared: bool| {
        let mut glb = Glb::new();
        let texture = glb.texture(&png(1, 1, &[128, 128, 255, 255]).unwrap());
        let material = glb.push("materials", json!({"normalTexture": {"index": texture}}));
        let corners: Vec<usize> = (0..4)
            .flat_map(|quad| [0, 2, 3, 0, 3, 1].map(|corner| quad * 2 + corner))
            .collect();
        let kept: Vec<usize> = if shared {
            (0..10).collect()
        } else {
            corners.clone()
        };
        let row = |at: usize| at / 2 * 2;
        let places: Vec<_> = kept
            .iter()
            .map(|at| [place(row(*at))[0], (at % 2) as f32, place(row(*at))[2]])
            .collect();
        let normals: Vec<_> = kept
            .iter()
            .map(|at| [place(row(*at))[0], 0.0, place(row(*at))[2]])
            .collect();
        let uvs: Vec<_> = kept
            .iter()
            .map(|at| [(at / 2) as f32 / 4.0, 1.0 - (at % 2) as f32])
            .collect();
        let (places, normals, uvs) = (glb.floats(&places), glb.floats(&normals), glb.floats(&uvs));
        let mut primitive = json!({
            "attributes": {"POSITION": places, "NORMAL": normals, "TEXCOORD_0": uvs},
            "material": material,
        });
        if shared {
            let corners: Vec<u32> = corners.iter().map(|corner| *corner as u32).collect();
            primitive["indices"] = json!(glb.indices(&corners));
        }
        let mesh = glb.mesh(json!([primitive]));
        glb.root(json!({"mesh": mesh}));
        let model = read(&glb).unwrap();
        let primitive = &model.meshes[0].primitives[0];
        let tangents = primitive.tangents.clone().unwrap();
        let corners: Vec<_> = primitive
            .indices
            .iter()
            .map(|corner| {
                let corner = *corner as usize;
                (primitive.normals[corner], tangents[corner])
            })
            .collect();
        corners
    };
    let (shared, apart) = (build(true), build(false));
    assert_eq!(shared.len(), 24);
    for (left, right) in shared.iter().zip(&apart) {
        assert!(close(left.1, right.1), "{left:?} {right:?}");
        let ([nx, ny, nz], [x, y, z, side]) = *left;
        assert!((nx * x + ny * y + nz * z).abs() < 1e-5);
        assert!((x * x + y * y + z * z - 1.0).abs() < 1e-5);
        // The bitangent points up the picture, which is up the strip.
        assert!((nz * x - nx * z) * side > 0.99);
    }
}

#[test]
fn a_mapping_with_no_area_still_gives_a_tangent() {
    let model =
        read(&mapped(&[0, 1, 2, 0, 2, 3], &SQUARE, &[[0.5, 0.5]; 4], json!({})).unwrap()).unwrap();
    for tangent in model.meshes[0].primitives[0].tangents.as_ref().unwrap() {
        let [x, y, z, side] = *tangent;
        assert!((x * x + y * y - 1.0).abs() < 1e-6 && z == 0.0 && side == 1.0);
    }
}

#[test]
fn the_files_own_tangents_are_kept_at_length_one() {
    let mut glb = mapped(&[0, 1, 2, 0, 2, 3], &SQUARE, &PICTURE_UPRIGHT, json!({})).unwrap();
    let tangents = glb.floats(&[
        [0.0, 2.0, 0.0, -1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 0.5],
        [0.0, 0.0, 0.0, 1.0],
    ]);
    glb.json["meshes"][0]["primitives"][0]["attributes"]["TANGENT"] = json!(tangents);
    let model = read(&glb).unwrap();
    assert_eq!(
        model.meshes[0].primitives[0].tangents.as_ref().unwrap()[..],
        [
            [0.0, 1.0, 0.0, -1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 1.0]
        ]
    );
    // With no normal map nothing needs them.
    glb.json["materials"][0] = json!({});
    assert_eq!(read(&glb).unwrap().meshes[0].primitives[0].tangents, None);
}

#[test]
fn packed_numbers_read_as_the_format_says() {
    let model = read(&with_primitive(|glb| {
        // Positions as whole shorts, eight bytes apart.
        let places: Vec<u8> = [[0_i16, 0, 0, 7], [100, 0, 0, 7], [0, -200, 0, 7]]
            .iter()
            .flatten()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let places = glb.accessor(SHORT, "VEC3", 3, &places);
        glb.json["bufferViews"][0]["byteStride"] = json!(8);
        let normals = [0, 0, 127, 0, 0, 0, 127, 0, 0, 0, 127, 0_i8].map(i8::cast_unsigned);
        let normals = glb.accessor(BYTE, "VEC3", 3, &normals);
        glb.json["accessors"][normals]["normalized"] = json!(true);
        glb.json["bufferViews"][1]["byteStride"] = json!(4);
        let uvs: Vec<u8> = [0_u16, 65_535, 13_107, 0, 0, 0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let uvs = glb.accessor(UNSIGNED_SHORT, "VEC2", 3, &uvs);
        glb.json["accessors"][uvs]["normalized"] = json!(true);
        let other = glb.floats(&[[2.0, -3.0]; 3]);
        let colors = glb.accessor(UNSIGNED_BYTE, "VEC3", 3, &[255, 0, 51, 0, 0, 0, 0, 0, 0]);
        glb.json["accessors"][colors]["normalized"] = json!(true);
        json!({"attributes": {
            "POSITION": places, "NORMAL": normals, "TEXCOORD_0": uvs, "TEXCOORD_1": other,
            "COLOR_0": colors,
        }})
    }))
    .unwrap();
    let primitive = &model.meshes[0].primitives[0];
    assert_eq!(primitive.positions[1], [100.0, 0.0, 0.0]);
    assert_eq!(primitive.positions[2], [0.0, -200.0, 0.0]);
    assert_eq!(primitive.normals, [[0.0, 0.0, 1.0]; 3]);
    assert_eq!(
        primitive.uvs[0].as_ref().unwrap()[..2],
        [[0.0, 1.0], [0.2, 0.0]]
    );
    assert_eq!(primitive.uvs[1].as_ref().unwrap()[0], [2.0, -3.0]);
    assert_eq!(
        primitive.colors.as_ref().unwrap()[..2],
        [[1.0, 0.0, 0.2, 1.0], [0.0, 0.0, 0.0, 1.0]]
    );
}

#[test]
fn sparse_values_stand_in_for_the_ones_under_them() {
    let mut glb = triangle();
    let spots = glb.view(&[2, 0, 0, 0]);
    let values: Vec<u8> = [5.0_f32, 6.0, 7.0]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let values = glb.view(&values);
    glb.json["accessors"][0]["sparse"] = json!({
        "count": 1,
        "indices": {"bufferView": spots, "componentType": 5121},
        "values": {"bufferView": values},
    });
    assert_eq!(
        read(&glb).unwrap().meshes[0].primitives[0].positions,
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 6.0, 7.0]]
    );
}

#[test]
fn a_material_comes_out_whole() {
    let model = read(&everything().unwrap()).unwrap();
    let plain = |texture, uv| {
        Some(TextureUse {
            texture,
            uv,
            transform: UvTransform::default(),
        })
    };
    assert_eq!(
        model.materials[0],
        Material {
            base_color: [0.5, 0.25, 1.0, 0.75],
            base_color_texture: plain(0, 0),
            metallic: 0.5,
            roughness: 0.25,
            metallic_roughness_texture: plain(0, 1),
            normal_texture: Some(TextureUse {
                texture: 1,
                uv: 0,
                transform: UvTransform {
                    offset: [0.5, 0.0],
                    rotation: 0.5,
                    scale: [2.0, 2.0],
                },
            }),
            normal_scale: 0.5,
            occlusion_texture: plain(0, 0),
            occlusion_strength: 0.5,
            emissive: [4.0, 2.0, 0.0],
            emissive_texture: plain(0, 0),
            alpha: AlphaMode::Mask(0.25),
            double_sided: true,
            unlit: true,
        }
    );
    // The fan names no material.
    assert_eq!(model.materials[1], Material::default());
    assert_eq!(model.meshes[1].primitives[0].material, 1);
    assert_eq!(model.textures[0].sampler, Sampler::default());
    assert_eq!(
        model.textures[1].sampler,
        Sampler {
            mag: Filter::Nearest,
            min: Filter::Linear,
            mip: Some(Filter::Nearest),
            wrap_u: Wrap::Mirror,
            wrap_v: Wrap::Repeat,
        }
    );
}

#[test]
fn a_texture_transform_does_what_the_extensions_example_shows() {
    // "Only the lower left quadrant of the source image, rotated clockwise."
    let transform = UvTransform {
        offset: [0.0, 1.0],
        rotation: std::f32::consts::FRAC_PI_2,
        scale: [0.5, 0.5],
    };
    assert!(close(transform.apply([0.0, 0.0]), [0.0, 1.0]));
    assert!(close(transform.apply([1.0, 0.0]), [0.0, 0.5]));
    assert!(close(transform.apply([0.0, 1.0]), [0.5, 1.0]));
}

const TEXELS: [u8; 16] = [
    255, 0, 0, 255, 0, 255, 0, 200, 0, 0, 255, 0, 10, 20, 30, 255,
];

/// A cube with `picture` on it.
fn pictured(picture: &[u8]) -> Glb {
    let mut glb = cube(json!({"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}));
    glb.texture(picture);
    glb
}

#[test]
fn texels_come_out_as_they_went_in() {
    for picture in [png(2, 2, &TEXELS).unwrap(), webp(2, 2, &TEXELS).unwrap()] {
        let model = read(&pictured(&picture)).unwrap();
        assert_eq!((model.images[0].width, model.images[0].height), (2, 2));
        assert_eq!(model.images[0].rgba, TEXELS);
    }
    // JPEG loses a little; one flat colour loses next to nothing.
    let flat = [200, 100, 50, 255].repeat(16 * 8);
    let model = read(&pictured(&jpeg(16, 8, &flat).unwrap())).unwrap();
    assert_eq!((model.images[0].width, model.images[0].height), (16, 8));
    assert_eq!(model.images[0].rgba.len(), flat.len());
    for (out, went_in) in model.images[0].rgba.iter().zip(&flat) {
        assert!(out.abs_diff(*went_in) <= 3, "{out} {went_in}");
    }
}

#[test]
fn a_texture_and_a_buffer_may_be_written_into_the_scene() {
    let mut glb = pictured(b"unused");
    // The 2x2 PNG above in base64, made here with the same alphabet.
    let encode = |bytes: &[u8]| {
        const LETTERS: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for group in bytes.chunks(3) {
            let mut three = [0; 3];
            three[..group.len()].copy_from_slice(group);
            let bits = u32::from_be_bytes([0, three[0], three[1], three[2]]);
            for at in 0..4 {
                if at <= group.len() {
                    let letter = LETTERS[(bits >> (18 - 6 * at) & 63) as usize];
                    out.push(char::from(letter));
                } else {
                    out.push('=');
                }
            }
        }
        out
    };
    let picture = encode(&png(2, 2, &TEXELS).unwrap());
    glb.json["images"][0] = json!({"uri": format!("data:image/png;base64,{picture}")});
    let bin = std::mem::take(&mut glb.bin);
    let address = format!("data:application/octet-stream;base64,{}", encode(&bin));
    glb.json["buffers"] = json!([{"byteLength": bin.len(), "uri": address}]);
    let model = read(&glb).unwrap();
    assert_eq!(model.images[0].rgba, TEXELS);
    assert_eq!(model.meshes[0].primitives[0].positions.len(), 24);
}

#[test]
fn what_nothing_uses_is_not_read() {
    let mut glb = pictured(&png(2, 2, &TEXELS).unwrap());
    glb.texture(b"not a picture");
    glb.push("materials", json!({"normalTexture": {"index": 1}}));
    glb.mesh(json!([{"attributes": {"POSITION": 999}}]));
    let model = read(&glb).unwrap();
    assert_eq!(model.images.len(), 1);
    assert_eq!(model.materials.len(), 1);
    assert_eq!(model.meshes.len(), 1);
}

#[test]
fn joints_weights_and_binds_come_out_sorted_and_whole() {
    let model = read(&everything().unwrap()).unwrap();
    let influences = model.meshes[0].primitives[0].influences.as_ref().unwrap();
    assert_eq!(influences.each, 4);
    assert_eq!(influences.weights[4..8], [0.5, 0.5, 0.0, 0.0]);
    assert_eq!(influences.joints[4..8], [0, 1, 0, 0]);
    assert!(influences.of(1).eq([(0, 0.5), (1, 0.5)]));
    assert_eq!(influences.of(99).count(), 0);
    // A joint with no weight is named 0.
    assert_eq!(influences.joints[..4], [0; 4]);
    // The file lists the tip first; here a parent comes before its child.
    assert_eq!(model.skins[0].joints, [0, 1]);
    assert_eq!(model.nodes[1].parent, Some(0));
    assert_eq!(model.skins[0].inverse_binds.len(), 2);
    assert_eq!(model.nodes[2].skin, Some(0));
}

/// A triangle in a skin of eight joints, each of its vertices pulled by all
/// of them as `light` and `heavy` say.
fn eight_joints(light: [f32; 4], heavy: [f32; 4]) -> Glb {
    let mut glb = triangle();
    let first = glb.accessor(UNSIGNED_BYTE, "VEC4", 3, &[0, 1, 2, 3].repeat(3));
    let second = glb.accessor(UNSIGNED_BYTE, "VEC4", 3, &[4, 5, 6, 7].repeat(3));
    let light = glb.floats(&[light; 3]);
    let heavy = glb.floats(&[heavy; 3]);
    let attributes = &mut glb.json["meshes"][0]["primitives"][0]["attributes"];
    attributes["JOINTS_0"] = json!(first);
    attributes["WEIGHTS_0"] = json!(light);
    attributes["JOINTS_1"] = json!(second);
    attributes["WEIGHTS_1"] = json!(heavy);
    let joints: Vec<usize> = (0..8).map(|_| glb.root(json!({}))).collect();
    let skin = glb.push("skins", json!({"joints": joints}));
    glb.json["nodes"][0]["skin"] = json!(skin);
    glb
}

#[test]
fn both_sets_of_joints_are_kept_when_a_vertex_needs_them() {
    let model = read(&eight_joints([0.1, 0.2, 0.0, 0.05], [0.3, 0.0, 0.2, 0.15])).unwrap();
    let influences = model.meshes[0].primitives[0].influences.as_ref().unwrap();
    assert_eq!(influences.each, 8);
    assert_eq!(influences.joints.len(), 24);
    let (joints, weights): (Vec<u16>, Vec<f32>) = influences.of(2).unzip();
    assert_eq!(joints, [4, 1, 6, 7, 0, 3]);
    assert!(close(
        weights.try_into().unwrap(),
        [0.3, 0.2, 0.2, 0.15, 0.1, 0.05]
    ));

    // Four are enough here, though they are spread over both.
    let model = read(&eight_joints([0.5, 0.0, 0.0, 0.25], [0.0, 1.0, 0.25, 0.0])).unwrap();
    let influences = model.meshes[0].primitives[0].influences.as_ref().unwrap();
    assert_eq!((influences.each, influences.joints.len()), (4, 12));
    assert_eq!(influences.joints[8..], [5, 0, 3, 6]);
    assert_eq!(influences.weights[8..], [0.5, 0.25, 0.125, 0.125]);

    // With no weight at all a vertex goes with the first joint it names.
    let model = read(&eight_joints([0.0; 4], [0.0; 4])).unwrap();
    let influences = model.meshes[0].primitives[0].influences.as_ref().unwrap();
    assert!(influences.of(0).eq([(0, 1.0)]));
}

#[test]
fn morph_targets_keep_what_they_add() {
    let model = read(&everything().unwrap()).unwrap();
    let primitive = &model.meshes[0].primitives[0];
    let morph = &primitive.morphs[0];
    let added = morph.positions.as_ref().unwrap();
    assert_eq!(added.len(), primitive.positions.len());
    for (place, added) in primitive.positions.iter().zip(added) {
        let expected = match place {
            [1.0, 0.0, _] => 1.0,
            [1.0, 1.0, _] => 2.0,
            _ => 0.0,
        };
        assert_eq!(*added, [0.0, 0.0, expected]);
    }
    assert_eq!(morph.normals, None);
    assert_eq!(model.nodes[2].weights, [0.5]);
}

#[test]
fn a_flat_face_that_is_morphed_turns_its_normal() {
    let mut glb = triangle();
    let lift = glb.floats(&[[0.0; 3], [0.0; 3], [0.0, -1.0, 1.0]]);
    glb.json["meshes"][0]["primitives"][0]["targets"] = json!([{"POSITION": lift}]);
    let model = read(&glb).unwrap();
    let morph = &model.meshes[0].primitives[0].morphs[0];
    // From facing +z to facing -y.
    assert_eq!(morph.normals.as_ref().unwrap()[..], [[0.0, -1.0, -1.0]; 3]);
}

#[test]
fn animations_come_out_as_data() {
    let model = read(&everything().unwrap()).unwrap();
    let wave = &model.animations[0];
    assert_eq!((wave.name.as_str(), wave.seconds), ("Wave", 1.0));
    assert_eq!(
        wave.channels,
        [
            Channel {
                node: 1,
                target: Target::Rotation,
                track: 0
            },
            Channel {
                node: 2,
                target: Target::Weights,
                track: 1
            },
        ]
    );
    let [turn, bend] = &wave.tracks[..] else {
        panic!("two tracks");
    };
    assert_eq!(turn.times, [0.0, 0.5, 1.0]);
    assert_eq!(turn.interpolation, Interpolation::Linear);
    assert_eq!((turn.width, turn.values.len()), (4, 12));
    assert_eq!(turn.values[4..8], [0.0, 0.0, 0.5, 0.866_025_4]);
    assert_eq!(bend.interpolation, Interpolation::Cubic);
    assert_eq!((bend.width, bend.values.len()), (1, 9));
}

#[test]
fn an_animation_keeps_its_place_when_nothing_in_it_can_move() {
    let mut glb = triangle();
    glb.json["nodes"][0]["matrix"] = json!([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 0, 0, 1]);
    let times = glb.floats(&[[0.0], [2.0]]);
    let places = glb.floats(&[[0.0; 3], [1.0; 3]]);
    let mut animation = json!({
        "samplers": [{"input": times, "output": places}],
        "channels": [
            {"sampler": 0, "target": {"node": 0, "path": "translation"}},
            {"sampler": 0, "target": {"path": "translation"}},
            {"sampler": 0, "target": {"node": 0, "path": "pointer"}},
            {"sampler": 0, "target": {"node": 0, "path": "weights"}},
        ],
    });
    glb.push("animations", animation.clone());
    let free = glb.root(json!({}));
    animation["channels"][0]["target"]["node"] = json!(free);
    animation["name"] = json!("Move\u{7}\n");
    glb.push("animations", animation);
    let model = read(&glb).unwrap();
    assert!(model.animations[0].channels.is_empty());
    assert_eq!(model.animations[0].seconds, 0.0);
    assert_eq!(model.animations[1].name, "Move");
    assert_eq!(model.animations[1].seconds, 2.0);
}

#[test]
fn the_box_follows_nodes_morphs_and_joints() {
    // A node inside a node: turned a quarter about y, moved, scaled.
    let mut glb = triangle();
    let half = std::f32::consts::FRAC_1_SQRT_2;
    let inner = glb.push(
        "nodes",
        json!({"mesh": 0, "scale": [2, 2, 2], "rotation": [0, half, 0, half]}),
    );
    glb.json["nodes"][0] = json!({"translation": [10, 0, 0], "children": [inner]});
    let bounds = read(&glb).unwrap().bounds;
    assert!(close(bounds.min, [10.0, 0.0, -2.0]), "{bounds:?}");
    assert!(close(bounds.max, [10.0, 2.0, 0.0]), "{bounds:?}");

    // The strip: its corner at z 0.5, lifted by half of 2; its joints move
    // the right side by a half and a quarter of one up; the fan is at x 3.
    let bounds = read(&everything().unwrap()).unwrap().bounds;
    assert!(close(bounds.min, [0.0, 0.0, 0.0]), "{bounds:?}");
    assert!(close(bounds.max, [5.0, 2.0, 1.5]), "{bounds:?}");
}

#[test]
fn only_the_scene_named_is_shown_and_a_mesh_shown_twice_is_held_once() {
    let mut glb = triangle();
    glb.root(json!({"mesh": 0, "translation": [5, 0, 0]}));
    glb.push("nodes", json!({"mesh": 0, "translation": [50, 0, 0]}));
    glb.push("scenes", json!({"nodes": [2]}));
    let model = read(&glb).unwrap();
    assert_eq!(model.draws, [0, 1]);
    assert_eq!((model.meshes.len(), model.triangles_drawn()), (1, 2));
    assert_eq!(model.bounds.max[0], 6.0);
    glb.json["scene"] = json!(1);
    assert_eq!(read(&glb).unwrap().draws, [2]);
    // With no scenes the whole file is shown.
    glb.json.as_object_mut().unwrap().remove("scenes");
    glb.json.as_object_mut().unwrap().remove("scene");
    assert_eq!(read(&glb).unwrap().draws, [0, 1, 2]);
}

#[test]
fn points_and_lines_are_skipped() {
    let mut glb = triangle();
    for mode in 0..4 {
        glb.json["meshes"][0]["primitives"]
            .as_array_mut()
            .unwrap()
            .push(json!({"mode": mode, "attributes": {"POSITION": 0}}));
    }
    assert_eq!(read(&glb).unwrap().meshes[0].primitives.len(), 1);
}

#[test]
fn a_matrix_that_does_nothing_leaves_a_node_free_to_move() {
    let mut glb = triangle();
    glb.json["nodes"][0]["matrix"] = json!([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    assert!(matches!(
        read(&glb).unwrap().nodes[0].local,
        Local::Parts { .. }
    ));
}

#[test]
fn a_container_may_be_padded_and_carry_chunks_of_its_own() {
    let mut bytes = triangle().bytes();
    let whole = bytes.len();
    // After the file's own length: not read.
    bytes.extend(b"trailing");
    assert!(Model::parse(&bytes).is_ok());
    // Inside it: a chunk no one knows.
    bytes.truncate(whole);
    bytes.extend(4_u32.to_le_bytes());
    bytes.extend(b"XTRA1234");
    let length = bytes.len() as u32;
    bytes[8..12].copy_from_slice(&length.to_le_bytes());
    assert!(Model::parse(&bytes).is_ok());
    // Zeros where the format asks for spaces.
    let glb = triangle();
    let mut json: Value = glb.json.clone();
    json["buffers"] = json!([{"byteLength": glb.bin.len()}]);
    let mut text = json.to_string().into_bytes();
    text.resize(text.len().next_multiple_of(4) + 4, 0);
    assert!(Model::parse(&container(2, &text, Some(&glb.bin))).is_ok());
}

#[test]
fn the_picture_is_as_wide_as_the_model_is_from_any_side() {
    let model = |size: [f32; 3]| {
        let mut glb = Glb::new();
        let [x, y, z] = size;
        let places = glb.floats(&[[-x, 0.0, 0.0], [x, y, z], [0.0, 0.0, -z]]);
        let mesh = glb.mesh(json!([{"attributes": {"POSITION": places}}]));
        glb.root(json!({"mesh": mesh}));
        read(&glb).unwrap().picture_size()
    };
    assert_eq!(model([1.0, 1.0, 0.5]), (1000, 500));
    // Deeper than it is wide.
    assert_eq!(model([0.5, 4.0, 1.0]), (500, 1000));
    // A sheet and a line keep a side, and neither end of the numbers breaks.
    assert_eq!(model([1.0, 0.0, 1.0]), (1000, 1));
    assert_eq!(model([0.0, 1.0, 0.0]), (1, 1000));
    assert_eq!(model([1e18, 1e18, 0.0]), (1000, 500));
}
