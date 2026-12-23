//! Small GLB files built in test code, for this crate's tests and for those
//! of the crates that draw and place models. Behind the `test-support`
//! feature; the apps do not have it.

use cutlass_encode::{
    BitDepth, CodecError, CodecId, CodecParams, ColorType, CpuFrame, Encoder, FrameInput,
    FrameTime, PictureInput, PixelFormat, StillImage,
};
use serde_json::{Value, json};

pub const BYTE: u32 = 5120;
pub const UNSIGNED_BYTE: u32 = 5121;
pub const SHORT: u32 = 5122;
pub const UNSIGNED_SHORT: u32 = 5123;
pub const UNSIGNED_INT: u32 = 5125;
pub const FLOAT: u32 = 5126;

/// A GLB file being put together. `json` and `bin` are open so that a test
/// can break them.
#[derive(Clone, Debug)]
pub struct Glb {
    pub json: Value,
    pub bin: Vec<u8>,
}

impl Default for Glb {
    fn default() -> Self {
        Self::new()
    }
}

impl Glb {
    /// A file with one empty scene.
    #[must_use]
    pub fn new() -> Self {
        Self {
            json: json!({
                "asset": {"version": "2.0"},
                "scene": 0,
                "scenes": [{"nodes": []}],
            }),
            bin: Vec::new(),
        }
    }

    /// Adds `item` to the top list named `list` and returns its number.
    pub fn push(&mut self, list: &str, item: Value) -> usize {
        let items = &mut self.json[list];
        if !items.is_array() {
            *items = json!([]);
        }
        let Some(items) = items.as_array_mut() else {
            return 0;
        };
        items.push(item);
        items.len() - 1
    }

    /// Adds a buffer view over `bytes`.
    pub fn view(&mut self, bytes: &[u8]) -> usize {
        self.bin.resize(self.bin.len().next_multiple_of(4), 0);
        let start = self.bin.len();
        self.bin.extend_from_slice(bytes);
        self.push(
            "bufferViews",
            json!({"buffer": 0, "byteOffset": start, "byteLength": bytes.len()}),
        )
    }

    /// Adds an accessor over `bytes`; `kind` is `"SCALAR"`, `"VEC3"` and so
    /// on.
    pub fn accessor(&mut self, component: u32, kind: &str, count: usize, bytes: &[u8]) -> usize {
        let view = self.view(bytes);
        self.push(
            "accessors",
            json!({"bufferView": view, "componentType": component, "type": kind, "count": count}),
        )
    }

    /// Adds an accessor of `N` floats an element.
    pub fn floats<const N: usize>(&mut self, values: &[[f32; N]]) -> usize {
        let kind = match N {
            1 => "SCALAR",
            2 => "VEC2",
            3 => "VEC3",
            4 => "VEC4",
            _ => "MAT4",
        };
        let bytes: Vec<u8> = values
            .iter()
            .flatten()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        self.accessor(FLOAT, kind, values.len(), &bytes)
    }

    /// Adds an accessor of triangle corners.
    pub fn indices(&mut self, corners: &[u32]) -> usize {
        let bytes: Vec<u8> = corners
            .iter()
            .flat_map(|corner| corner.to_le_bytes())
            .collect();
        self.accessor(UNSIGNED_INT, "SCALAR", corners.len(), &bytes)
    }

    /// Adds a mesh of `primitives`.
    pub fn mesh(&mut self, primitives: Value) -> usize {
        self.push("meshes", json!({"primitives": primitives}))
    }

    /// Adds a node at the top of the scene.
    pub fn root(&mut self, node: Value) -> usize {
        let index = self.push("nodes", node);
        if let Some(roots) = self.json["scenes"][0]["nodes"].as_array_mut() {
            roots.push(json!(index));
        }
        index
    }

    /// Adds a picture's bytes, and a texture of it.
    pub fn texture(&mut self, picture: &[u8]) -> usize {
        let view = self.view(picture);
        let image = self.push(
            "images",
            json!({"bufferView": view, "mimeType": "image/png"}),
        );
        self.push("textures", json!({"source": image}))
    }

    /// The same model as a `.gltf`: its text, and the files that go beside
    /// it by name. The buffer is `scene.bin`; each image kept in the buffer
    /// becomes `textures/image N`, whatever it is.
    #[must_use]
    pub fn apart(&self) -> (Vec<u8>, Vec<(String, Vec<u8>)>) {
        let mut json = self.json.clone();
        let mut files = Vec::new();
        if !self.bin.is_empty() {
            json["buffers"] = json!([{"byteLength": self.bin.len(), "uri": "scene.bin"}]);
            files.push(("scene.bin".to_owned(), self.bin.clone()));
        }
        let views = &self.json["bufferViews"];
        let images = json.get_mut("images").and_then(Value::as_array_mut);
        for (at, image) in images.into_iter().flatten().enumerate() {
            let Some(view) = image["bufferView"].as_u64() else {
                continue;
            };
            let view = &views[view as usize];
            let part = |key| view[key].as_u64().unwrap_or(0) as usize;
            let start = part("byteOffset");
            let bytes = self.bin.get(start..start + part("byteLength"));
            files.push((
                format!("textures/image {at}"),
                bytes.unwrap_or(&[]).to_vec(),
            ));
            *image = json!({"uri": format!("textures/image%20{at}")});
        }
        (json.to_string().into_bytes(), files)
    }

    /// The file.
    #[must_use]
    pub fn bytes(&self) -> Vec<u8> {
        let mut json = self.json.clone();
        if !self.bin.is_empty() && json.get("buffers").is_none() {
            json["buffers"] = json!([{"byteLength": self.bin.len()}]);
        }
        let bin = (!self.bin.is_empty()).then_some(self.bin.as_slice());
        container(2, json.to_string().as_bytes(), bin)
    }
}

/// A GLB file around `json` and `bin`, whatever they hold.
#[must_use]
pub fn container(version: u32, json: &[u8], bin: Option<&[u8]>) -> Vec<u8> {
    let mut out = b"glTF".to_vec();
    out.extend(version.to_le_bytes());
    out.extend([0; 4]);
    let mut chunk = |kind: &[u8; 4], body: &[u8], fill: u8| {
        let length = body.len().next_multiple_of(4);
        out.extend((length as u32).to_le_bytes());
        out.extend(kind);
        out.extend_from_slice(body);
        out.resize(out.len() + length - body.len(), fill);
    };
    chunk(b"JSON", json, b' ');
    if let Some(bin) = bin {
        chunk(b"BIN\0", bin, 0);
    }
    let length = out.len() as u32;
    out[8..12].copy_from_slice(&length.to_le_bytes());
    out
}

/// A PNG file of straight RGBA texels.
///
/// # Errors
///
/// The texels do not fill the picture.
pub fn png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, CodecError> {
    let params = CodecParams::video(CodecId::Png, width, height);
    encoded(cutlass_png::PngEncoder::open(&params)?, width, height, rgba)
}

/// A WebP file, with no loss, of straight RGBA texels.
///
/// # Errors
///
/// The texels do not fill the picture.
pub fn webp(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, CodecError> {
    let mut params = CodecParams::video(CodecId::Webp, width, height);
    params.extra = cutlass_webp::WebpOptions {
        exact: true,
        ..cutlass_webp::WebpOptions::lossless()
    }
    .to_extra();
    encoded(
        cutlass_webp::WebpEncoder::open(&params)?,
        width,
        height,
        rgba,
    )
}

/// A JPEG file of the texels, their alpha left out.
///
/// # Errors
///
/// The texels do not fill the picture.
pub fn jpeg(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, CodecError> {
    let params = CodecParams::video(CodecId::Jpeg, width, height);
    let samples = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|[red, green, blue, _]| [*red, *green, *blue].map(u16::from))
        .collect();
    let image = StillImage::from_samples(width, height, ColorType::Rgb, BitDepth::Eight, samples);
    let packets =
        cutlass_jpeg::JpegEncoder::open(&params)?.push_picture(&PictureInput { image })?;
    Ok(packets.into_iter().flat_map(|packet| packet.data).collect())
}

fn encoded(
    mut encoder: impl Encoder,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<Vec<u8>, CodecError> {
    let time = FrameTime::new(0, 1, 1)?;
    let frame = CpuFrame::new(width, height, PixelFormat::Rgba8, rgba.to_vec(), time)?;
    let mut packets = encoder.push_frame(&FrameInput::Cpu(frame))?;
    packets.extend(encoder.drain()?);
    Ok(packets.into_iter().flat_map(|packet| packet.data).collect())
}

/// One triangle facing the viewer, a unit along x and y, with no normals
/// and no material: the smallest file that draws.
#[must_use]
pub fn triangle() -> Glb {
    let mut glb = Glb::new();
    let places = glb.floats(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    let mesh = glb.mesh(json!([{"attributes": {"POSITION": places}}]));
    glb.root(json!({"mesh": mesh}));
    glb
}

/// The sides of [`cube`]: the way each faces, and the way its texture's u
/// rises.
const SIDES: [([f32; 3], [f32; 3]); 6] = [
    ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
    ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]),
    ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
    ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
    ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
    ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0]),
];

/// A cube around the middle, two units a side, with normals and texture
/// coordinates, and `material` on it: 24 vertices, 12 triangles.
#[must_use]
pub fn cube(material: Value) -> Glb {
    let mut glb = Glb::new();
    let (mut places, mut normals, mut uvs) = (Vec::new(), Vec::new(), Vec::new());
    let mut corners = Vec::new();
    for (n, u) in SIDES {
        let up = [
            n[1] * u[2] - n[2] * u[1],
            n[2] * u[0] - n[0] * u[2],
            n[0] * u[1] - n[1] * u[0],
        ];
        let first = places.len() as u32;
        for (right, rise) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            places.push([0, 1, 2].map(|at| n[at] + u[at] * right + up[at] * rise));
            normals.push(n);
            uvs.push([(right + 1.0) / 2.0, (1.0 - rise) / 2.0]);
        }
        corners.extend([0, 1, 2, 0, 2, 3].map(|corner| first + corner));
    }
    let (places, normals, uvs) = (glb.floats(&places), glb.floats(&normals), glb.floats(&uvs));
    let corners = glb.indices(&corners);
    let material = glb.push("materials", material);
    let mesh = glb.mesh(json!([{
        "attributes": {"POSITION": places, "NORMAL": normals, "TEXCOORD_0": uvs},
        "indices": corners,
        "material": material,
    }]));
    glb.root(json!({"mesh": mesh}));
    glb
}

/// A small file with some of everything this crate reads: a textured,
/// normal-mapped, morphed, skinned and animated strip, and a quantized fan
/// under a matrix.
///
/// # Errors
///
/// Its pictures could not be written.
pub fn everything() -> Result<Glb, CodecError> {
    let mut glb = Glb::new();
    let texels = [
        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 128, 128, 128, 255, 255,
    ];
    let color = glb.texture(&png(2, 2, &texels)?);
    let view = glb.view(&webp(2, 2, &texels)?);
    let image = glb.push(
        "images",
        json!({"bufferView": view, "mimeType": "image/webp"}),
    );
    let sampler = glb.push(
        "samplers",
        json!({"magFilter": 9728, "minFilter": 9985, "wrapS": 33648}),
    );
    let bumps = glb.push(
        "textures",
        json!({"sampler": sampler, "extensions": {"EXT_texture_webp": {"source": image}}}),
    );
    let material = glb.push(
        "materials",
        json!({
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.5, 0.25, 1.0, 0.75],
                "baseColorTexture": {"index": color},
                "metallicRoughnessTexture": {"index": color, "texCoord": 1},
                "metallicFactor": 0.5,
                "roughnessFactor": 0.25,
            },
            "normalTexture": {"index": bumps, "scale": 0.5, "extensions": {
                "KHR_texture_transform": {"offset": [0.5, 0.0], "rotation": 0.5, "scale": [2.0, 2.0]}
            }},
            "occlusionTexture": {"index": color, "strength": 0.5},
            "emissiveTexture": {"index": color},
            "emissiveFactor": [1.0, 0.5, 0.0],
            "alphaMode": "MASK",
            "alphaCutoff": 0.25,
            "doubleSided": true,
            "extensions": {
                "KHR_materials_emissive_strength": {"emissiveStrength": 4.0},
                "KHR_materials_unlit": {}
            },
        }),
    );

    let places = glb.floats(&[
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.5],
    ]);
    let normals = glb.floats(&[[0.0, 0.0, 1.0]; 4]);
    let uvs = glb.floats(&[[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]]);
    let colors = glb.accessor(UNSIGNED_BYTE, "VEC4", 4, &[255; 16]);
    glb.json["accessors"][colors]["normalized"] = json!(true);
    let joints = glb.accessor(
        UNSIGNED_BYTE,
        "VEC4",
        4,
        &[0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
    );
    let weights = glb.floats(&[
        [1.0, 0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.75, 0.25, 0.0, 0.0],
    ]);
    let spots = glb.view(&[1, 0, 3, 0]);
    let moves = [[0.0_f32, 0.0, 1.0], [0.0, 0.0, 2.0]];
    let moves: Vec<u8> = moves
        .iter()
        .flatten()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let moves = glb.view(&moves);
    let deltas = glb.push(
        "accessors",
        json!({"componentType": FLOAT, "type": "VEC3", "count": 4, "sparse": {
            "count": 2,
            "indices": {"bufferView": spots, "componentType": UNSIGNED_SHORT},
            "values": {"bufferView": moves},
        }}),
    );
    let strip = glb.accessor(UNSIGNED_BYTE, "SCALAR", 4, &[0, 1, 2, 3]);
    let mesh = glb.push(
        "meshes",
        json!({"weights": [0.5], "primitives": [{
            "mode": 5,
            "indices": strip,
            "material": material,
            "targets": [{"POSITION": deltas}],
            "attributes": {
                "POSITION": places, "NORMAL": normals, "TEXCOORD_0": uvs, "TEXCOORD_1": uvs,
                "COLOR_0": colors, "JOINTS_0": joints, "WEIGHTS_0": weights,
            },
        }]}),
    );
    let binds = glb.floats(&[IDENTITY, IDENTITY]);
    let tip = glb.push("nodes", json!({"translation": [0.0, 1.0, 0.0]}));
    let hip = glb.root(json!({"children": [tip], "rotation": [0.0, 0.0, 0.0, 1.0]}));
    let skin = glb.push(
        "skins",
        json!({"joints": [hip, tip], "inverseBindMatrices": binds}),
    );
    let body = glb.root(json!({"mesh": mesh, "skin": skin}));

    let small = [0_i8, 0, 0, 0, 127, 0, 0, 0, 127, 127, 0, 0, 0, 127, 0, 0].map(i8::cast_unsigned);
    let small = glb.accessor(BYTE, "VEC3", 4, &small);
    glb.json["accessors"][small]["normalized"] = json!(true);
    if let Some(view) = glb.json["accessors"][small]["bufferView"].as_u64() {
        glb.json["bufferViews"][view as usize]["byteStride"] = json!(4);
    }
    let fan = glb.mesh(json!([{"mode": 6, "attributes": {"POSITION": small}}]));
    glb.root(json!({"mesh": fan, "matrix": [
        2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 3.0, 0.0, 0.0, 1.0
    ]}));

    let times = glb.floats(&[[0.0], [0.5], [1.0]]);
    let turns = glb.floats(&[
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.5, 0.866_025_4],
        [0.0, 0.0, 0.0, 1.0],
    ]);
    let bends = glb.floats(&[[0.0]; 9]);
    glb.push(
        "animations",
        json!({
            "name": "Wave",
            "samplers": [
                {"input": times, "output": turns},
                {"input": times, "output": bends, "interpolation": "CUBICSPLINE"},
            ],
            "channels": [
                {"sampler": 0, "target": {"node": tip, "path": "rotation"}},
                {"sampler": 1, "target": {"node": body, "path": "weights"}},
            ],
        }),
    );
    glb.json["extensionsUsed"] = json!([
        "EXT_texture_webp",
        "KHR_texture_transform",
        "KHR_mesh_quantization",
        "KHR_materials_unlit",
        "KHR_materials_emissive_strength",
    ]);
    glb.json["extensionsRequired"] = json!(["EXT_texture_webp", "KHR_mesh_quantization"]);
    Ok(glb)
}

const IDENTITY: [f32; 16] = crate::math::IDENTITY;
