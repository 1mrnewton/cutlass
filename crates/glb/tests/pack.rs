//! A `.gltf` and its files put into one GLB, on real folders: what comes out
//! is what went in, and no address reaches outside the folder.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use cutlass_glb::limits::{Cap, Limits};
use cutlass_glb::testing::{Glb, cube, everything, png, triangle};
use cutlass_glb::{Compression, GlbError, Model, pack, pack_text, pack_within, side_files};
use serde_json::{Value, json};

/// A folder of its own, `inner` in it for the model, gone when dropped.
struct Folder(PathBuf);

impl Folder {
    fn new() -> io::Result<Self> {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let number = NEXT.fetch_add(1, Ordering::Relaxed);
        let name = format!("cutlass-glb-pack-{}-{number}", std::process::id());
        let root = std::env::temp_dir().join(name);
        fs::create_dir_all(root.join("inner"))?;
        Ok(Self(root))
    }

    /// Writes a file; `name` starts in the outer folder.
    fn write(&self, name: &str, bytes: &[u8]) -> io::Result<PathBuf> {
        let path = self.0.join(name);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&path, bytes)?;
        Ok(path)
    }

    /// Writes `glb` as a `.gltf` and its files, and returns the `.gltf`.
    fn lay_out(&self, glb: &Glb) -> io::Result<PathBuf> {
        let (text, files) = glb.apart();
        for (name, bytes) in files {
            self.write(&format!("inner/{name}"), &bytes)?;
        }
        self.write("inner/model.gltf", &text)
    }

    /// Writes a scene as `model.gltf` beside whatever is there.
    fn scene(&self, scene: &Value) -> io::Result<PathBuf> {
        self.write("inner/model.gltf", scene.to_string().as_bytes())
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Everything but the numbers the models go by.
fn same(left: &Model, right: &Model) -> bool {
    left.nodes == right.nodes
        && left.draws == right.draws
        && left.meshes == right.meshes
        && left.materials == right.materials
        && left.textures == right.textures
        && left.images == right.images
        && left.skins == right.skins
        && left.animations == right.animations
        && left.bounds == right.bounds
}

/// The scene description and the buffer of a GLB file, each length in it
/// checked.
fn open(glb: &[u8]) -> (Value, Vec<u8>) {
    let word = |at: usize| u32::from_le_bytes([glb[at], glb[at + 1], glb[at + 2], glb[at + 3]]);
    assert_eq!((&glb[..4], word(4)), (&b"glTF"[..], 2));
    assert_eq!(word(8) as usize, glb.len());
    let text = word(12) as usize;
    assert_eq!((&glb[16..20], text % 4), (&b"JSON"[..], 0));
    let json: Value = serde_json::from_slice(&glb[20..20 + text]).unwrap_or_default();
    assert!(json.is_object());
    let rest = &glb[20 + text..];
    if rest.is_empty() {
        return (json, Vec::new());
    }
    let length = word(20 + text) as usize;
    assert_eq!((&rest[4..8], rest.len()), (&b"BIN\0"[..], length + 8));
    assert_eq!(length % 4, 0);
    // Exactly one buffer with its bytes in the file, each view inside it.
    assert_eq!(json["buffers"][0]["byteLength"], length);
    assert_eq!(json["buffers"][0].get("uri"), None);
    (json, rest[8..].to_vec())
}

fn refusal(path: &Path) -> Option<GlbError> {
    pack(path).err()
}

#[test]
fn a_gltf_with_a_buffer_and_pictures_reads_back_as_it_was() {
    for glb in [
        everything().unwrap(),
        triangle(),
        cube(json!({"pbrMetallicRoughness": {"roughnessFactor": 0.1}})),
    ] {
        let folder = Folder::new().unwrap();
        let packed = pack(&folder.lay_out(&glb).unwrap()).unwrap();
        let (scene, _) = open(&packed);
        let images = scene["images"].as_array().cloned().unwrap_or_default();
        assert!(images.iter().all(|image| image.get("uri").is_none()));
        let kinds: Vec<_> = images.iter().map(|image| &image["mimeType"]).collect();
        assert!(kinds.is_empty() || kinds == ["image/png", "image/webp"]);
        let original = Model::parse(&glb.bytes()).unwrap();
        assert!(same(&Model::parse(&packed).unwrap(), &original));
    }
}

#[test]
fn a_bin_and_a_png_beside_it_go_in() {
    let picture = png(2, 1, &[10, 20, 30, 255, 40, 50, 60, 70]).unwrap();
    let mut glb = cube(json!({"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}));
    glb.texture(&picture);
    let folder = Folder::new().unwrap();
    let path = folder.lay_out(&glb).unwrap();
    let model = Model::parse(&pack(&path).unwrap()).unwrap();
    assert_eq!(model.images[0].rgba, [10, 20, 30, 255, 40, 50, 60, 70]);
    assert!(same(&model, &Model::parse(&glb.bytes()).unwrap()));
}

#[test]
fn the_files_a_gltf_names_are_told_there_or_not_and_none_outside_its_folder() {
    let folder = Folder::new().unwrap();
    let path = folder
        .scene(&json!({
            "asset": {"version": "2.0"},
            "extensionsRequired": ["KHR_draco_mesh_compression"],
            "buffers": [
                {"uri": "robot%20arm.bin", "byteLength": 4},
                {"uri": "data:application/octet-stream;base64,AAAA", "byteLength": 3},
                {"byteLength": 4},
                7,
            ],
            "images": [
                {"uri": "textures/skin.png"},
                {"uri": "robot%20arm.bin"},
                {"uri": "../inner/up.png"},
                {"uri": "/etc/passwd"},
                {"uri": "https://example.com/a.png"},
                {"uri": 7},
                {"bufferView": 0},
            ],
        }))
        .unwrap();
    let inner = folder.0.join("inner");
    assert_eq!(
        side_files(&path),
        [
            inner.join("robot arm.bin"),
            inner.join("textures").join("skin.png")
        ]
    );
    for scene in [
        "",
        "[]",
        "{\"buffers\": 3, \"images\": {}}",
        "{\"buffers\": [",
    ] {
        let path = folder.write("inner/model.gltf", scene.as_bytes()).unwrap();
        assert!(side_files(&path).is_empty(), "{scene}");
    }
    assert!(side_files(&inner).is_empty());
    assert!(side_files(&inner.join("gone.gltf")).is_empty());
}

/// The triangle, its corners and its places in two files of odd lengths,
/// with a picture as `data:` and a file used by two images.
#[test]
fn several_buffers_become_one_and_a_file_named_twice_is_held_once() {
    let folder = Folder::new().unwrap();
    let mut places = vec![9; 5];
    for value in [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
        places.extend(value.to_le_bytes());
    }
    places.push(9);
    folder.write("inner/data/places.bin", &places).unwrap();
    folder.write("inner/corners.bin", &[9, 0, 1, 2, 9]).unwrap();
    let picture = png(1, 1, &[1, 2, 3, 255]).unwrap();
    folder.write("inner/my picture.png", &picture).unwrap();
    let texture = json!({"index": 0});
    let path = folder.scene(&json!({
        "asset": {"version": "2.0", "generator": "a test"},
        "extras": {"kept": 0.1},
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 1}, "indices": 0, "material": 0}]}],
        "materials": [{
            "pbrMetallicRoughness": {"baseColorTexture": texture},
            "emissiveTexture": {"index": 1},
            "occlusionTexture": {"index": 2},
        }],
        "textures": [{"source": 0}, {"source": 1}, {"source": 2}],
        "images": [
            {"uri": "my%20picture.png", "name": "Skin"},
            {"uri": "./my picture.png", "mimeType": "image/jpeg"},
            {"uri": "data:image/png;base64,iVBORw0KGgo="},
        ],
        "buffers": [
            {"byteLength": 5, "uri": "corners.bin"},
            {"byteLength": 42, "uri": "data\\places.bin"},
            {"byteLength": 3, "uri": "data:;base64,AAEC"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 1, "byteLength": 3},
            {"buffer": 1, "byteOffset": 5, "byteLength": 36, "byteStride": 12},
            {"buffer": 2, "byteLength": 3},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5121, "type": "SCALAR", "count": 3},
            {"bufferView": 1, "componentType": 5126, "type": "VEC3", "count": 3},
        ],
    }));
    let packed = pack(&path.unwrap()).unwrap();
    let (scene, bin) = open(&packed);
    assert_eq!(scene["extras"], json!({"kept": 0.1}));
    assert_eq!(scene["asset"]["generator"], "a test");
    assert_eq!(scene["images"][0]["name"], "Skin");
    assert_eq!(scene["images"][1]["mimeType"], "image/png");
    let views = scene["bufferViews"].as_array().unwrap();
    let bytes: Vec<&[u8]> = views
        .iter()
        .map(|view| {
            assert_eq!(view["buffer"], 0);
            let start = view["byteOffset"].as_u64().unwrap() as usize;
            &bin[start..start + view["byteLength"].as_u64().unwrap() as usize]
        })
        .collect();
    assert_eq!(bytes[0], [0, 1, 2]);
    assert_eq!(bytes[1], &places[5..41]);
    assert_eq!(views[1]["byteStride"], 12);
    assert_eq!(bytes[2], [0, 1, 2]);
    assert_eq!((bytes[3], bytes[4]), (&picture[..], &picture[..]));
    assert_eq!(views[3], views[4]);
    assert_eq!(bytes[5], b"\x89PNG\r\n\x1a\n");
    // Each rounded up to a multiple of four: 5, 42, 3, the picture once, 8.
    let picture = picture.len().next_multiple_of(4);
    assert_eq!(bin.len(), 8 + 44 + 4 + picture + 8);
}

#[test]
fn a_scene_with_everything_written_into_it_needs_no_folder() {
    let glb = triangle();
    let mut scene = glb.json.clone();
    // The nine numbers of the triangle.
    let data = "AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA";
    let uri = format!("data:application/gltf-buffer;base64,{data}");
    scene["buffers"] = json!([{"byteLength": 36, "uri": uri}]);
    let nowhere = Path::new("/no/such/folder");
    let text = scene.to_string().into_bytes();
    let packed = pack_text(text.clone(), nowhere, &Limits::default()).unwrap();
    let original = Model::parse(&glb.bytes()).unwrap();
    assert!(same(&Model::parse(&packed).unwrap(), &original));
    // With the mark some editors put first.
    let marked = [b"\xef\xbb\xbf", &text[..]].concat();
    let again = pack_text(marked, nowhere, &Limits::default());
    assert_eq!(again.as_ref(), Ok(&packed));

    // The text may be longer than a scene description may be, as long as
    // what is left without the data is not.
    let left = open(&packed).0.to_string().len();
    let within = |json_bytes| Limits {
        json_bytes,
        ..Limits::default()
    };
    assert!(left < text.len());
    let fits = pack_text(text.clone(), nowhere, &within(left));
    assert_eq!(fits.as_ref(), Ok(&packed));
    assert_eq!(
        pack_text(text, nowhere, &within(left - 1)),
        Err(GlbError::Limit(Cap::JsonBytes, left as u64 - 1))
    );
}

#[test]
fn a_glb_under_the_other_name_is_left_as_it_is() {
    let folder = Folder::new().unwrap();
    let bytes = triangle().bytes();
    let path = folder.write("inner/model.gltf", &bytes).unwrap();
    assert_eq!(pack(&path), Ok(bytes));
}

/// Packs a scene whose buffer, and one whose picture, is at `address`.
fn asked_for(folder: &Folder, address: &str) -> io::Result<[Option<GlbError>; 2]> {
    let mut buffer = triangle().json;
    buffer["buffers"] = json!([{"byteLength": 36, "uri": address}]);
    let picture = json!({"asset": {"version": "2.0"}, "images": [{"uri": address}]});
    Ok([
        refusal(&folder.scene(&buffer)?),
        refusal(&folder.scene(&picture)?),
    ])
}

#[test]
fn no_address_leaves_the_folder() {
    let folder = Folder::new().unwrap();
    // It is there, and long enough: only the address is wrong.
    let secret = folder.write("secret.bin", &[0; 64]).unwrap();
    folder.write("inner/sub/a.bin", &[0; 64]).unwrap();
    let secret = secret.to_str().unwrap();
    let encoded = secret.replace('/', "%2F");
    let file = format!("file://{secret}");
    for address in [
        "../secret.bin",
        "sub/../../secret.bin",
        "sub/../sub/a.bin",
        "..\\secret.bin",
        "%2e%2e/secret.bin",
        "%2E%2E%2Fsecret.bin",
        ".%2e%5Csecret.bin",
        secret,
        &encoded,
        &file,
        "file%3A//secret.bin",
        "http://127.0.0.1/secret.bin",
        "https://example.test/secret.bin",
        "C:\\secret.bin",
        "\\\\host\\secret.bin",
    ] {
        let shown: String = address.chars().take(128).collect();
        let expected = Some(GlbError::Outside(shown));
        assert_eq!(
            asked_for(&folder, address).unwrap(),
            [expected.clone(), expected]
        );
    }
    let words = GlbError::Outside("../secret.bin".to_owned()).to_string();
    assert_eq!(
        words,
        "this model asks for \"../secret.bin\", which is outside its own folder; \
         export it again as one GLB file"
    );
}

#[cfg(unix)]
#[test]
fn a_link_is_followed_only_inside_the_folder() {
    use std::os::unix::fs::symlink;

    let folder = Folder::new().unwrap();
    let bin = triangle().bin;
    let secret = folder.write("secret.bin", &bin).unwrap();
    folder.write("outer/a.bin", &bin).unwrap();
    folder.write("inner/sub/a.bin", &bin).unwrap();
    let inner = folder.0.join("inner");
    symlink(&secret, inner.join("whole.bin")).unwrap();
    symlink("../secret.bin", inner.join("short.bin")).unwrap();
    symlink("short.bin", inner.join("twice.bin")).unwrap();
    symlink("../outer", inner.join("folder")).unwrap();
    symlink("sub/a.bin", inner.join("good.bin")).unwrap();
    symlink("nowhere.bin", inner.join("broken.bin")).unwrap();
    symlink("round.bin", inner.join("round.bin")).unwrap();
    // A folder whose name only starts like the model's.
    folder.write("inner-other/a.bin", &bin).unwrap();
    symlink("../inner-other/a.bin", inner.join("near.bin")).unwrap();
    for address in [
        "whole.bin",
        "short.bin",
        "twice.bin",
        "folder/a.bin",
        "near.bin",
    ] {
        let expected = Some(GlbError::Outside(address.to_owned()));
        assert_eq!(
            asked_for(&folder, address).unwrap(),
            [expected.clone(), expected]
        );
    }
    let missing = Some(GlbError::Missing("broken.bin".to_owned()));
    assert_eq!(asked_for(&folder, "broken.bin").unwrap()[0], missing);
    assert!(matches!(
        &asked_for(&folder, "round.bin").unwrap()[0],
        Some(GlbError::Unreadable(name, _)) if name == "round.bin"
    ));
    assert_eq!(asked_for(&folder, "good.bin").unwrap()[0], None);

    // The model itself reached through a linked folder.
    symlink("inner", folder.0.join("door")).unwrap();
    let mut scene = triangle().json;
    scene["buffers"] = json!([{"byteLength": 36, "uri": "sub/a.bin"}]);
    folder.scene(&scene).unwrap();
    assert_eq!(refusal(&folder.0.join("door/model.gltf")), None);
}

#[test]
fn a_file_that_is_not_there_is_named() {
    let folder = Folder::new().unwrap();
    for address in ["scene.bin", "sub/my%20scene.bin"] {
        let expected = Some(GlbError::Missing(address.to_owned()));
        assert_eq!(
            asked_for(&folder, address).unwrap(),
            [expected.clone(), expected]
        );
    }
    assert_eq!(
        GlbError::Missing("scene.bin".to_owned()).to_string(),
        "this model needs \"scene.bin\", which is missing; put it back beside the model, \
         or export the model again as one GLB file"
    );
    let error = refusal(&folder.0.join("inner/none.gltf")).unwrap();
    assert_eq!(
        error.to_string(),
        "\"none.gltf\" cannot be read: it is not there"
    );
}

#[test]
fn only_a_real_file_is_opened() {
    let folder = Folder::new().unwrap();
    fs::create_dir(folder.0.join("inner/sub")).unwrap();
    let expected = GlbError::Unreadable("sub".to_owned(), "it is not a file".to_owned());
    assert_eq!(
        asked_for(&folder, "sub").unwrap()[0].as_ref(),
        Some(&expected)
    );
    #[cfg(unix)]
    {
        // As a pipe would be, which would never open.
        let _socket = std::os::unix::net::UnixListener::bind(folder.0.join("inner/s")).unwrap();
        let expected = GlbError::Unreadable("s".to_owned(), "it is not a file".to_owned());
        assert_eq!(
            asked_for(&folder, "s").unwrap()[0].as_ref(),
            Some(&expected)
        );
    }
    assert!(matches!(
        refusal(&folder.0.join("inner")),
        Some(GlbError::Unreadable(..))
    ));
}

#[test]
fn the_files_together_are_held_to_the_cap() {
    let folder = Folder::new().unwrap();
    let path = folder.lay_out(&everything().unwrap()).unwrap();
    let inner = folder.0.join("inner");
    let size = |name: &str| fs::metadata(inner.join(name)).unwrap().len() as usize;
    let names = [
        "model.gltf",
        "scene.bin",
        "textures/image 0",
        "textures/image 1",
    ];
    let read: usize = names.into_iter().map(size).sum();
    let packed = pack(&path).unwrap().len();
    let within = |file_bytes| {
        let limits = Limits {
            file_bytes,
            ..Limits::default()
        };
        pack_within(&path, &limits).map(|bytes| bytes.len())
    };
    let least = read.max(packed);
    assert_eq!(within(least), Ok(packed));
    // At each file: one byte short of the text, of the text and the buffer,
    // and of all of them.
    for most in [
        size("model.gltf") - 1,
        size("model.gltf") + size("scene.bin") - 1,
        read - 1,
        least - 1,
    ] {
        assert_eq!(
            within(most),
            Err(GlbError::Limit(Cap::FileBytes, most as u64)),
            "{most}"
        );
    }
}

#[test]
fn what_is_wrong_with_the_scene_is_said_before_a_file_is_looked_for() {
    let folder = Folder::new().unwrap();
    let refused = |change: &dyn Fn(&mut Value)| {
        let mut scene = triangle().json;
        scene["buffers"] = json!([{"byteLength": 36, "uri": "missing.bin"}]);
        change(&mut scene);
        refusal(&folder.scene(&scene).unwrap()).unwrap()
    };
    assert_eq!(
        refused(&|scene| scene["asset"] = json!({"version": "1.0"})),
        GlbError::OldVersion
    );
    assert_eq!(
        refused(&|scene| scene["extensionsRequired"] = json!(["KHR_draco_mesh_compression"])),
        GlbError::Compressed(Compression::Draco)
    );
    assert_eq!(
        refused(&|scene| scene["extensionsRequired"] = json!(["KHR_texture_basisu"])),
        GlbError::BasisTextures
    );
    let path = folder.write("inner/model.gltf", b"{\"asset\"").unwrap();
    assert!(matches!(refusal(&path), Some(GlbError::Json(_))));
    let path = folder.write("inner/model.gltf", b"").unwrap();
    assert!(matches!(refusal(&path), Some(GlbError::Json(_))));
}

#[test]
fn a_broken_scene_is_refused() {
    let folder = Folder::new().unwrap();
    folder.write("inner/scene.bin", &triangle().bin).unwrap();
    folder.write("inner/empty.png", b"").unwrap();
    let refused = |change: &dyn Fn(&mut Value)| {
        let mut scene = triangle().json;
        scene["buffers"] = json!([{"byteLength": 36, "uri": "scene.bin"}]);
        change(&mut scene);
        refusal(&folder.scene(&scene).unwrap())
    };
    let outside = GlbError::Damaged("a buffer view is outside its buffer");
    assert_eq!(refused(&|_| {}), None);
    assert_eq!(
        refused(&|scene| scene["buffers"][0]["byteLength"] = json!(37)),
        Some(GlbError::Damaged("a buffer is cut short"))
    );
    // Past the end there would be the next file's bytes.
    for (key, value) in [
        ("byteOffset", json!(1)),
        ("byteLength", json!(37)),
        ("byteOffset", json!(u64::MAX)),
    ] {
        let change = |scene: &mut Value| scene["bufferViews"][0][key] = value.clone();
        assert_eq!(refused(&change), Some(outside.clone()));
    }
    for (list, item, field) in [
        ("buffers", json!([{"uri": "scene.bin"}]), "byteLength"),
        ("buffers", json!([{"byteLength": 36, "uri": 3}]), "uri"),
        ("buffers", json!({}), "buffers"),
        ("buffers", json!([]), "buffer"),
        ("bufferViews", json!([{"byteLength": 1}]), "buffer"),
        ("bufferViews", json!([{"buffer": 0}]), "byteLength"),
        ("bufferViews", json!([7]), "buffer"),
        ("bufferViews", json!("x"), "bufferViews"),
        ("images", json!([[]]), "uri"),
        ("images", json!([{"uri": ""}]), "uri"),
        ("images", json!(1), "images"),
    ] {
        let change = |scene: &mut Value| scene[list] = item.clone();
        assert_eq!(refused(&change), Some(GlbError::Field(field)), "{item}");
    }
    assert!(matches!(
        refused(&|scene| scene["images"] = json!([{"uri": "empty.png"}])),
        Some(GlbError::Texture(_))
    ));
}

#[test]
fn a_buffer_left_out_by_a_compressor_is_still_known_as_one() {
    let folder = Folder::new().unwrap();
    folder.write("inner/small.bin", &[5; 10]).unwrap();
    folder.write("inner/other.bin", &[6; 3]).unwrap();
    let mut scene = triangle().json;
    let fallback = json!({"EXT_meshopt_compression": {"fallback": true}});
    scene["buffers"] = json!([
        {"byteLength": 36, "extensions": fallback},
        {"byteLength": 3, "uri": "other.bin"},
        {"byteLength": 10, "uri": "small.bin"},
    ]);
    scene["bufferViews"][0]["extensions"] = json!({"EXT_meshopt_compression": {
        "buffer": 2, "byteOffset": 2, "byteLength": 8, "byteStride": 12, "count": 3,
        "mode": "ATTRIBUTES",
    }});
    let packed = pack(&folder.scene(&scene).unwrap()).unwrap();
    let (scene, bin) = open(&packed);
    let view = &scene["bufferViews"][0];
    assert_eq!(
        (&view["buffer"], &view["byteLength"]),
        (&json!(1), &json!(36))
    );
    assert_eq!(scene["buffers"][1], json!({"byteLength": 36}));
    let compressed = &view["extensions"]["EXT_meshopt_compression"];
    assert_eq!(
        (&compressed["buffer"], &compressed["byteOffset"]),
        (&json!(0), &json!(6))
    );
    assert_eq!(bin[6..14], [5; 8]);
    assert_eq!(
        Model::parse(&packed).unwrap_err(),
        GlbError::Compressed(Compression::Meshopt)
    );
}

#[test]
fn no_wrong_value_or_cut_breaks_the_packer() {
    let folder = Folder::new().unwrap();
    let (text, files) = everything().unwrap().apart();
    for (name, bytes) in files {
        folder.write(&format!("inner/{name}"), &bytes).unwrap();
    }
    let inner = folder.0.join("inner");
    let limits = Limits::default();
    let mut good = 0;
    let mut check = |text: Vec<u8>| {
        if let Ok(packed) = pack_text(text, &inner, &limits) {
            // It opens as a GLB, whatever is in it.
            open(&packed);
            good += usize::from(Model::parse(&packed).is_ok());
        }
    };
    for end in (0..text.len()).step_by(7) {
        check(text[..end].to_vec());
    }
    for at in 0..text.len() {
        for with in *b"0\"}-" {
            let mut text = text.clone();
            text[at] = with;
            check(text);
        }
    }
    // Some changes do no harm, such as one to a name.
    assert!(good > 100, "{good}");
}
