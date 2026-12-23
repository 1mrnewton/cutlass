//! What every other clip can do, done to a 3D model: each test draws a
//! project through the same path as the preview and the export and looks at
//! its pixels.

#![cfg(test)]

use std::path::{Path, PathBuf};

use cutlass_codec::CodecId;
use cutlass_container::{Demux, Input, OpenError, Probe, ProbeResult};
use cutlass_decode::{CodecError, CodecParams, Decoder};
use cutlass_eval::{Micros, OpenClips, ReaderFactory, Snapshot};
use cutlass_glb::testing::{Glb, cube, png};
use cutlass_model::{Draft, MaterialColorConfig, MaterialVideo, Segment, TimeRange, Track};
use cutlass_render::Renderer;
use cutlass_renderer_software::SoftwareDevice;
use cutlass_session::{Request, Session};
use cutlass_still::{StillDemux, StillProbe, still_limits};
use serde_json::{Value, json};

const WIDTH: u32 = 320;
const HEIGHT: u32 = 180;
const SECOND: i64 = 1_000_000;
/// How long every clip here is.
const LENGTH: i64 = 2 * SECOND;

fn renderer() -> Option<Renderer> {
    let renderer = Renderer::for_test().expect("a GPU is required");
    if renderer.is_none() {
        eprintln!("skipped: no GPU");
    }
    renderer
}

/// A folder of its own, gone when dropped, with the models and the photo.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("cutlass-model-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        let folder = Self(path);
        folder.glb("robot", &robot());
        folder.glb("green", &cube(matt([0.05, 0.6, 0.1])));
        let orange = [230, 120, 20, 255].repeat(32 * 18);
        std::fs::write(folder.file("photo.png"), png(32, 18, &orange).unwrap()).unwrap();
        folder
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn glb(&self, name: &str, glb: &Glb) {
        std::fs::write(self.file(&format!("{name}.glb")), glb.bytes()).unwrap();
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn matt([r, g, b]: [f64; 3]) -> Value {
    json!({"pbrMetallicRoughness": {
        "baseColorFactor": [r, g, b, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.9,
    }})
}

/// `glb` with a cube `side` units a side at `at`, coloured `color`.
fn block(glb: &mut Glb, color: [f64; 3], at: [f64; 3], side: [f64; 3]) -> usize {
    let material = glb.push("materials", matt(color));
    let mut part = glb.json["meshes"][0]["primitives"][0].clone();
    part["material"] = json!(material);
    let mesh = glb.mesh(json!([part]));
    glb.root(json!({"mesh": mesh, "translation": at, "scale": side.map(|side| side / 2.0)}))
}

/// A white cube two units a side with a red nose on its front, so that every
/// turn of it looks different.
fn robot() -> Glb {
    let mut glb = cube(matt([0.8, 0.8, 0.8]));
    block(&mut glb, [0.7, 0.02, 0.02], [0.0, 0.0, 1.0], [0.7; 3]);
    glb
}

fn probe_still(header: &[u8]) -> ProbeResult {
    StillProbe.probe(header)
}

fn open_still(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let failed = |error: std::io::Error| OpenError::Source {
        message: error.to_string(),
    };
    let file = std::fs::File::open(path).map_err(failed)?;
    let len = file.metadata().map_err(failed)?.len();
    let input = Input::random(file, len, still_limits());
    Ok(Box::new(StillDemux::open(input)?))
}

fn open_png(params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
    Ok(Box::new(cutlass_png::PngDecoder::open(params)?))
}

/// An empty canvas with the materials of `folder`: the models `robot` and
/// `green`, and the orange `photo`.
fn empty(folder: &Folder) -> Draft {
    let mut draft = Draft::empty("draft");
    draft.canvas_config.width = WIDTH as i32;
    draft.canvas_config.height = HEIGHT as i32;
    for name in ["robot", "green"] {
        draft.materials.videos.push(MaterialVideo {
            id: name.into(),
            kind: MaterialVideo::MODEL.to_owned(),
            path: folder
                .file(&format!("{name}.glb"))
                .to_string_lossy()
                .into_owned(),
            width: 180,
            height: 180,
            duration: Micros(LENGTH),
            ..MaterialVideo::default()
        });
    }
    draft.materials.videos.push(MaterialVideo {
        id: "photo".into(),
        kind: "photo".to_owned(),
        path: folder.file("photo.png").to_string_lossy().into_owned(),
        width: 32,
        height: 18,
        duration: Micros(3 * LENGTH),
        ..MaterialVideo::default()
    });
    draft.tracks.clear();
    draft
}

/// Clips of `materials` one after another on a row of their own, each named
/// after its material, half the canvas's size, over the rows before.
fn lay(draft: &mut Draft, row: &str, materials: &[&str]) {
    let mut track = Track::main(row);
    for (place, name) in (0..).zip(materials) {
        let mut segment = Segment::new(*name, *name, TimeRange::new(place * LENGTH, LENGTH));
        segment.source_range = Some(TimeRange::new(0, LENGTH));
        if *name != "photo" {
            segment.clip.space.on = true;
            segment.uniform_scale.on = true;
            segment.uniform_scale.value = 0.5;
        }
        track.segments.push(segment);
    }
    draft.tracks.insert(0, track);
}

/// `draft` after `requests`, as the app or the assistant makes them.
fn asked(draft: &Draft, requests: Value) -> Draft {
    let requests: Vec<Request> = serde_json::from_value(requests).unwrap();
    let mut session = Session::open(draft.clone());
    let revision = session.revision();
    session.apply(revision, &requests).unwrap();
    session.draft().clone()
}

/// The robot alone on a black canvas.
fn alone(folder: &Folder) -> Draft {
    let mut draft = empty(folder);
    lay(&mut draft, "models", &["robot"]);
    draft
}

/// The robot over a canvas of one `color`.
fn over(folder: &Folder, color: &str) -> Draft {
    let mut draft = empty(folder);
    draft.materials.material_colors.push(MaterialColorConfig {
        id: "back".into(),
        is_color_clip: true,
        solid_color: color.replace('#', "0xFF"),
        ..MaterialColorConfig::default()
    });
    let mut track = Track::main("back");
    let whole = TimeRange::new(0, LENGTH);
    track.segments.push(Segment::new("back", "back", whole));
    draft.tracks.push(track);
    lay(&mut draft, "models", &["robot"]);
    draft
}

/// How the clip `id` stands, in place of how it does.
fn stood(draft: &Draft, id: &str, z: f64, tilt: f64, turn: f64) -> Draft {
    asked(
        draft,
        json!([{
            "op": "set_space", "segment_id": id, "on": true,
            "z": z, "rotation_x": tilt, "rotation_y": turn,
        }]),
    )
}

type Pixel = [u8; 4];

#[derive(Clone, PartialEq)]
struct Shot(Vec<Pixel>);

fn shoot(renderer: &Renderer, draft: &Draft, time: i64) -> Shot {
    let mut media = ReaderFactory::new();
    media.register_container(probe_still, open_still);
    media.decoders_mut().register(CodecId::Png, open_png);
    let mut clips = OpenClips::new();
    clips.set_patient(true);
    let layers = cutlass_eval::layers_in(
        &Snapshot::new(draft),
        Micros(time),
        &mut SoftwareDevice::new(),
        &media,
        &mut clips,
        0,
        None,
    )
    .unwrap();
    let size = &draft.canvas_config;
    let canvas = renderer
        .canvas(size.width as u32, size.height as u32)
        .unwrap();
    renderer.draw_frame(&canvas, &layers).unwrap();
    let bytes = renderer.read(&canvas).unwrap();
    Shot(bytes.as_chunks::<4>().0.to_vec())
}

fn white(pixel: Pixel) -> bool {
    let [r, g, b, _] = pixel.map(i32::from);
    g > 70 && (r - g).abs() < 20 && (g - b).abs() < 20
}

fn red(pixel: Pixel) -> bool {
    let [r, g, b, _] = pixel.map(i32::from);
    r > 60 && r > 2 * g && r > 2 * b && g < 60
}

fn green(pixel: Pixel) -> bool {
    let [r, g, b, _] = pixel.map(i32::from);
    g > 40 && 2 * g > 3 * r && 2 * g > 3 * b
}

fn orange(pixel: Pixel) -> bool {
    let [r, g, b, _] = pixel.map(i32::from);
    r > 150 && (r - 2 * g).abs() < 40 && b < 60
}

/// Not the black canvas.
fn drawn(pixel: Pixel) -> bool {
    pixel[..3].iter().any(|part| *part > 12)
}

impl Shot {
    fn at(&self, x: u32, y: u32) -> Pixel {
        self.0[(y * WIDTH + x) as usize]
    }

    fn places(&self, wanted: impl Fn(Pixel) -> bool) -> Vec<(u32, u32)> {
        (0..)
            .zip(&self.0)
            .filter(|(_, pixel)| wanted(**pixel))
            .map(|(at, _): (u32, _)| (at % WIDTH, at / WIDTH))
            .collect()
    }

    fn count(&self, wanted: impl Fn(Pixel) -> bool) -> usize {
        self.places(wanted).len()
    }

    /// The box round the pixels `wanted`: left, top, right, bottom.
    fn round(&self, wanted: impl Fn(Pixel) -> bool) -> [f64; 4] {
        bounds(&self.places(wanted))
    }

    /// The middle of the pixels `wanted`.
    fn middle(&self, wanted: impl Fn(Pixel) -> bool) -> (f64, f64) {
        let places = self.places(wanted);
        assert!(!places.is_empty(), "nothing to find the middle of");
        let count = places.len() as f64;
        let sum = |side: fn(&(u32, u32)) -> u32| -> f64 {
            places.iter().map(|place| f64::from(side(place))).sum()
        };
        (sum(|place| place.0) / count, sum(|place| place.1) / count)
    }

    /// How many pixels are more than `by` from `other`'s.
    fn apart(&self, other: &Self, by: u8) -> usize {
        let far = |(a, b): (&Pixel, &Pixel)| a.iter().zip(b).any(|(a, b)| a.abs_diff(*b) > by);
        self.0
            .iter()
            .zip(&other.0)
            .filter(|pair| far(*pair))
            .count()
    }

    fn keep(&self, name: &str) {
        if let Some(folder) = std::env::var_os("CUTLASS_KEEP_PICTURES") {
            let height = self.0.len() as u32 / WIDTH;
            if let Ok(png) = png(WIDTH, height, self.0.as_flattened()) {
                std::fs::write(Path::new(&folder).join(name), png).unwrap();
            }
        }
    }
}

fn bounds(places: &[(u32, u32)]) -> [f64; 4] {
    let mut found = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for &(x, y) in places {
        let (x, y) = (f64::from(x), f64::from(y));
        found = [
            found[0].min(x),
            found[1].min(y),
            found[2].max(x + 1.0),
            found[3].max(y + 1.0),
        ];
    }
    found
}

/// The same picture but for the odd pixel on an edge.
fn same(label: &str, got: &Shot, wanted: &Shot) {
    let apart = got.apart(wanted, 6);
    if apart > 12 {
        got.keep(&format!("{label}-got.png"));
        wanted.keep(&format!("{label}-wanted.png"));
    }
    assert!(apart <= 12, "{label}: {apart} pixels are not the same");
}

fn differs(label: &str, got: &Shot, other: &Shot) {
    let apart = got.apart(other, 24);
    assert!(apart > 200, "{label}: only {apart} pixels changed");
}

fn shaded(draft: &Draft, id: &str) -> Draft {
    asked(
        draft,
        json!([{"op": "set_model", "segment_id": id, "shadow": true}]),
    )
}

/// How much darker each pixel of a white canvas is with the shadow on, by
/// place, for `draft`'s model as it stands.
fn shadow(renderer: &Renderer, draft: &Draft, id: &str, time: i64) -> Vec<((u32, u32), u8)> {
    let off = shoot(renderer, draft, time);
    let on = shoot(renderer, &shaded(draft, id), time);
    (0..)
        .zip(off.0.iter().zip(&on.0))
        .filter_map(|(at, (off, on)): (u32, _)| {
            assert!(on[1] <= off[1].saturating_add(2), "a shadow only darkens");
            let dark = off[1].saturating_sub(on[1]);
            (dark > 3).then_some(((at % WIDTH, at / WIDTH), dark))
        })
        .collect()
}

#[test]
fn a_shadow_is_off_until_asked_for_and_darkens_only_the_ground_under_the_model() {
    let Some(renderer) = renderer() else { return };
    let folder = Folder::new("shadow");
    let draft = stood(&over(&folder, "#ffffff"), "robot", 0.0, -25.0, 30.0);
    // The model is where the picture without one is not black.
    let model = shoot(
        &renderer,
        &stood(&alone(&folder), "robot", 0.0, -25.0, 30.0),
        0,
    );
    let off = shoot(&renderer, &draft, 0);
    let grey = |pixel: Pixel| pixel != [255; 4];
    for (x, y) in off.places(grey) {
        assert!(drawn(model.at(x, y)), "off, {x}, {y} is not the model's");
    }

    let on = shoot(&renderer, &shaded(&draft, "robot"), 0);
    on.keep("shadow.png");
    let dark = shadow(&renderer, &draft, "robot", 0);
    assert!(dark.len() > 400, "{} pixels are darker", dark.len());
    let most = dark.iter().map(|(_, dark)| *dark).max().unwrap();
    assert!((50..170).contains(&most), "the darkest is {most}");
    // What stands in front of the ground hides it, but for its smooth edge.
    let inside = |x: u32, y: u32| {
        (x - 1..=x + 1).all(|x| (y - 1..=y + 1).all(|y| y < HEIGHT && drawn(model.at(x, y))))
    };
    for ((x, y), _) in &dark {
        assert!(!inside(*x, *y), "{x}, {y} of the model went dark");
    }
    // Under it: beside its feet, not beside its head, and near.
    let places: Vec<_> = dark.iter().map(|(place, _)| *place).collect();
    let body = model.round(drawn);
    let around = bounds(&places);
    let (tall, wide) = (body[3] - body[1], body[2] - body[0]);
    assert!(
        around[1] > body[1] + 0.3 * tall,
        "{around:?} under {body:?}"
    );
    assert!(
        around[3] > body[3],
        "{around:?} reaches past the feet of {body:?}"
    );
    assert!(around[0] > body[0] - 0.7 * wide && around[2] < body[2] + 0.7 * wide);

    // Seen from below there is no ground to lie on.
    let below = stood(&over(&folder, "#ffffff"), "robot", 0.0, 25.0, 30.0);
    assert!(shadow(&renderer, &below, "robot", 0).is_empty());
}

/// A flat slab that an animation lifts `rise` units over two seconds.
fn lifted(rise: f32) -> Glb {
    let mut glb = cube(matt([0.8; 3]));
    glb.json["nodes"][0]["scale"] = json!([1.0, 0.1, 1.0]);
    let times = glb.floats(&[[0.0], [2.0]]);
    let places = glb.floats(&[[0.0; 3], [0.0, rise, 0.0]]);
    glb.push(
        "animations",
        json!({
            "samplers": [{"input": times, "output": places}],
            "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
        }),
    );
    glb
}

#[test]
fn a_shadow_follows_the_animation_and_is_softer_when_the_model_is_higher() {
    let Some(renderer) = renderer() else { return };
    let folder = Folder::new("lifted");
    folder.glb("robot", &lifted(3.0));
    let draft = stood(&over(&folder, "#ffffff"), "robot", 0.0, -40.0, 0.0);
    // How dark the shadow is, and how many pixels its left edge takes to
    // go from a fifth of that to four fifths, along its darkest row.
    let seen = |time: i64| {
        let dark = shadow(&renderer, &draft, "robot", time);
        shoot(&renderer, &shaded(&draft, "robot"), time).keep(&format!("lifted-{time}.png"));
        let mut rows = std::collections::BTreeMap::<u32, Vec<u8>>::new();
        for ((x, y), dark) in dark {
            if x < WIDTH / 2 {
                rows.entry(y).or_default().push(dark);
            }
        }
        let total = |row: &&Vec<u8>| row.iter().map(|dark| u32::from(*dark)).sum::<u32>();
        let row = rows.values().max_by_key(total).expect("a shadow");
        let most = f64::from(*row.iter().max().unwrap());
        let edge = row
            .iter()
            .filter(|dark| (0.2 * most..0.8 * most).contains(&f64::from(**dark)))
            .count();
        (most, edge)
    };
    let low = seen(SECOND / 2);
    let high = seen(LENGTH - 1);
    assert!(high.0 + 15.0 < low.0, "fainter: {low:?} then {high:?}");
    assert!(high.1 > low.1 + 3, "softer: {low:?} then {high:?}");
    // It stays on the ground: the slab has left the canvas it lay on.
    let places = |time| {
        let dark = shadow(&renderer, &draft, "robot", time);
        bounds(&dark.iter().map(|(place, _)| *place).collect::<Vec<_>>())
    };
    let (low, high) = (places(SECOND), places(LENGTH - 1));
    assert!((low[3] - high[3]).abs() < 25.0, "{low:?} then {high:?}");
}

#[test]
fn a_shadow_turns_with_the_model_and_shows_through_glass() {
    let Some(renderer) = renderer() else { return };
    let folder = Folder::new("turned-shadow");
    let mut bar = cube(matt([0.8; 3]));
    bar.json["nodes"][0]["scale"] = json!([1.0, 0.2, 0.15]);
    folder.glb("robot", &bar);
    let width = |turn: f64| {
        let draft = stood(&over(&folder, "#ffffff"), "robot", 0.0, -30.0, turn);
        let dark = shadow(&renderer, &draft, "robot", 0);
        let [left, _, right, _] = bounds(&dark.iter().map(|(place, _)| *place).collect::<Vec<_>>());
        right - left
    };
    let (long, short) = (width(0.0), width(90.0));
    assert!(long > 1.3 * short, "{long} across, then {short}");

    // A pane of glass over a block keeps the shadow seen through it.
    let mut glass = cube(matt([0.8; 3]));
    glass.json["nodes"][0]["scale"] = json!([0.5, 0.2, 0.5]);
    let pane = glass.push(
        "materials",
        json!({"alphaMode": "BLEND", "pbrMetallicRoughness": {
            "baseColorFactor": [1.0, 1.0, 1.0, 0.1], "metallicFactor": 0.0,
        }}),
    );
    let mut part = glass.json["meshes"][0]["primitives"][0].clone();
    part["material"] = json!(pane);
    let mesh = glass.mesh(json!([part]));
    glass.root(json!({"mesh": mesh, "translation": [0.0, 0.0, 1.0], "scale": [1.0, 0.4, 0.02]}));
    folder.glb("robot", &glass);
    let draft = stood(&over(&folder, "#ffffff"), "robot", 0.0, -20.0, 0.0);
    let dark = shadow(&renderer, &draft, "robot", 0);
    let without = shoot(&renderer, &draft, 0);
    let through = dark
        .iter()
        .filter(|((x, y), dark)| *dark > 20 && without.at(*x, *y) != [255; 4])
        .count();
    assert!(
        through > 30,
        "{through} pixels of it show through the glass"
    );
}

#[test]
fn a_shadow_is_the_same_in_a_small_preview_and_a_large_export() {
    let Some(renderer) = renderer() else { return };
    let folder = Folder::new("sizes");
    let draft = shaded(
        &stood(&over(&folder, "#ffffff"), "robot", 0.0, -25.0, 30.0),
        "robot",
    );
    let small = shoot(&renderer, &draft, 0);
    let mut large = draft;
    large.canvas_config.width = 4 * WIDTH as i32;
    large.canvas_config.height = 4 * HEIGHT as i32;
    let large = shoot(&renderer, &large, 0);
    let mut most = 0.0_f64;
    for (x, y) in small.places(|_| true) {
        let mut mean = 0.0;
        for at in 0..16 {
            let (x, y) = (4 * x + at % 4, 4 * y + at / 4);
            mean += f64::from(large.0[(y * 4 * WIDTH + x) as usize][1]) / 16.0;
        }
        // Away from the model's own edges.
        let level = f64::from(small.at(x, y)[1]);
        let flat = [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ]
        .into_iter()
        .filter(|&(x, y)| x < WIDTH && y < HEIGHT)
        .all(|(x, y)| (f64::from(small.at(x, y)[1]) - level).abs() < 14.0);
        if flat {
            most = most.max((mean - level).abs());
        }
    }
    assert!(most < 12.0, "a pixel is {most} from the export's");
}

/// How wide the model's outline fades, as the share of its pixels neither
/// the model's own nor the canvas's.
fn softness(shot: &Shot) -> f64 {
    let (all, full) = (shot.count(drawn), shot.count(|pixel| pixel[0] > 100));
    (all - full) as f64 / all as f64
}

/// `draft` seen by a camera that keeps the plane at `depth` sharp.
fn focused(draft: &Draft, depth: f64) -> Draft {
    asked(
        draft,
        json!([
            {
                "op": "add_camera", "track_id": "camera", "segment_id": "camera",
                "material_id": "camera-m", "start": 0, "duration": 2 * LENGTH, "lens": 50.0,
            },
            {"op": "set_camera_focus", "segment_id": "camera", "depth": depth, "blur": 1.0},
        ]),
    )
}

#[test]
fn a_model_at_rest_is_sharp_on_the_plane_of_focus_and_soft_off_it() {
    let Some(renderer) = renderer() else { return };
    let folder = Folder::new("focus");
    let draft = alone(&folder);
    let plain = shoot(&renderer, &draft, 0);
    let sharp = shoot(&renderer, &focused(&draft, 0.0), 0);
    same("in-focus", &sharp, &plain);
    let soft = shoot(&renderer, &focused(&draft, -1.0), 0);
    soft.keep("out-of-focus.png");
    let (plain, soft) = (softness(&plain), softness(&soft));
    assert!(soft > plain + 0.15, "{plain} on the plane, {soft} off it");
}

#[test]
fn a_model_an_animation_moved_keeps_its_focus_as_a_transition_starts() {
    let Some(renderer) = renderer() else { return };
    let folder = Folder::new("focus-cut");
    // Its animation stands it three units nearer than it is at rest.
    let mut nearer = cube(matt([0.8; 3]));
    let times = nearer.floats(&[[0.0], [2.0]]);
    let places = nearer.floats(&[[0.0, 0.0, 3.0]; 2]);
    nearer.push(
        "animations",
        json!({
            "samplers": [{"input": times, "output": places}],
            "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
        }),
    );
    folder.glb("robot", &nearer);
    let mut draft = empty(&folder);
    lay(&mut draft, "models", &["robot", "green"]);
    let hard = focused(&draft, -0.5);
    // Just begun: next to nothing of the other clip shows.
    let begun = joined(&hard, "robot", "dissolve", 1_000_000);
    let time = LENGTH - 490_000;
    let (before, after) = (
        shoot(&renderer, &hard, time),
        shoot(&renderer, &begun, time),
    );
    let sharp = shoot(&renderer, &draft, time);
    differs("the focus is off it", &before, &sharp);
    same("focus-as-a-cut-starts", &after, &before);
}

#[test]
fn move_blur_smears_a_model_along_the_path_of_its_middle() {
    let Some(renderer) = renderer() else { return };
    let folder = Folder::new("smear");
    let moved = |keys: Value| {
        let draft = alone(&folder);
        let mut requests = Vec::new();
        for (offset, values) in [(0, &keys[0]), (LENGTH, &keys[1])] {
            requests.push(json!({
                "op": "key_values", "segment_id": "robot", "offset": offset, "values": values,
            }));
        }
        let sharp = asked(&draft, json!(requests));
        requests.push(json!({"op": "set_move_blur", "segment_id": "robot", "frames": 3.0}));
        let blurred = asked(&draft, json!(requests));
        (
            shoot(&renderer, &sharp, SECOND),
            shoot(&renderer, &blurred, SECOND),
        )
    };
    let (sharp, blurred) = moved(json!([
        [["KFTypePositionX", -0.8]],
        [["KFTypePositionX", 0.8]]
    ]));
    blurred.keep("move-blur.png");
    let (a, b) = (sharp.round(drawn), blurred.round(drawn));
    let wider = (b[2] - b[0]) - (a[2] - a[0]);
    let taller = (b[3] - b[1]) - (a[3] - a[1]);
    assert!(wider > 8.0 && taller < 3.0, "{a:?} became {b:?}");

    // One that only turns on the spot has a middle that stays.
    let (sharp, blurred) = moved(json!([
        [["KFTypeRotationY", 0.0]],
        [["KFTypeRotationY", 170.0]]
    ]));
    same("turning-on-the-spot", &blurred, &sharp);
}

#[test]
fn a_turntable_turns_a_model_a_quarter_in_two_seconds_and_closes_its_round() {
    let Some(renderer) = renderer() else { return };
    let folder = Folder::new("turntable");
    let mut draft = alone(&folder);
    let segment = &mut draft.tracks[0].segments[0];
    segment.target.duration = Micros(20 * SECOND);
    segment.source_range = Some(TimeRange::new(0, 20 * SECOND));
    let turned = |draft: &Draft, id: &str, tilt: f64, turn: f64| {
        asked(
            &stood(draft, id, 0.0, tilt, turn),
            json!([{
                "op": "set_animation", "segment_id": id, "kind": "loop",
                "animation": "cutlass-anim-loop-turntable", "duration": 8 * SECOND,
            }]),
        )
    };
    let turning = turned(&draft, "robot", 0.0, 20.0);
    let at = |time: i64| shoot(&renderer, &turning, time);
    let held = |turn: f64| {
        let draft = stood(&draft, "robot", 0.0, 0.0, turn);
        shoot(&renderer, &draft, 0)
    };
    let start = at(0);
    same("turntable-start", &start, &held(20.0));
    let quarter = at(2 * SECOND);
    quarter.keep("turntable-quarter.png");
    same("turntable-quarter", &quarter, &held(110.0));
    differs("a quarter", &quarter, &start);
    same("turntable-half", &at(4 * SECOND), &held(200.0));
    same("turntable-round", &at(8 * SECOND), &start);
    same("turntable-just-before", &at(8 * SECOND - 100), &start);
    same("turntable-second-round", &at(10 * SECOND), &quarter);

    // Tipped toward the viewer it stays so, and does not swing to its side:
    // a cube looks the same each quarter, however it is tipped.
    let mut draft = empty(&folder);
    lay(&mut draft, "models", &["green"]);
    let segment = &mut draft.tracks[0].segments[0];
    segment.target.duration = Micros(8 * SECOND);
    segment.source_range = Some(TimeRange::new(0, 8 * SECOND));
    let tipped = turned(&draft, "green", -20.0, 0.0);
    let start = shoot(&renderer, &tipped, 0);
    for quarter in 1..4 {
        let time = quarter * 2 * SECOND;
        same("turntable-tipped", &shoot(&renderer, &tipped, time), &start);
    }
}

#[test]
fn every_part_of_a_models_pose_can_be_keyed() {
    let Some(renderer) = renderer() else { return };
    let folder = Folder::new("keys");
    let base = alone(&folder);
    let position =
        |x: f64, y: f64| json!({"op": "set_position", "segment_id": "robot", "x": x, "y": y});
    let space = |z: f64, tilt: f64, turn: f64| {
        json!({
            "op": "set_space", "segment_id": "robot", "on": true,
            "z": z, "rotation_x": tilt, "rotation_y": turn,
        })
    };
    let apart = json!({"op": "set_uniform_scale", "segment_id": "robot", "on": false});
    let axes =
        |x: f64, y: f64| json!({"op": "set_scale_axes", "segment_id": "robot", "x": x, "y": y});
    let scale = |scale: f64| json!({"op": "set_scale", "segment_id": "robot", "scale": scale});
    let turned =
        |degrees: f64| json!({"op": "set_rotation", "segment_id": "robot", "degrees": degrees});
    let faded =
        |opacity: f64| json!({"op": "set_opacity", "segment_id": "robot", "opacity": opacity});
    type Held<'a> = &'a dyn Fn(f64) -> Value;
    let fields: [(&str, [f64; 2], Held<'_>); 10] = [
        ("KFTypePositionX", [0.0, 0.5], &|v| {
            json!([position(v, 0.0)])
        }),
        ("KFTypePositionY", [0.0, 0.5], &|v| {
            json!([position(0.0, v)])
        }),
        ("KFTypePositionZ", [0.0, 0.6], &|v| {
            json!([space(v, 0.0, 0.0)])
        }),
        ("KFTypeScale", [0.5, 0.9], &|v| json!([scale(v)])),
        ("KFTypeScaleX", [0.5, 0.9], &|v| {
            json!([apart, axes(v, 0.5)])
        }),
        ("KFTypeScaleY", [0.5, 0.9], &|v| {
            json!([apart, axes(0.5, v)])
        }),
        ("KFTypeRotation", [0.0, 60.0], &|v| json!([turned(v)])),
        ("KFTypeRotationX", [0.0, 60.0], &|v| {
            json!([space(0.0, v, 0.0)])
        }),
        ("KFTypeRotationY", [0.0, 60.0], &|v| {
            json!([space(0.0, 0.0, v)])
        }),
        ("KFTypeAlpha", [1.0, 0.2], &|v| json!([faded(v)])),
    ];
    for (name, [from, to], held) in fields {
        let start = asked(&base, held(from));
        let key = |offset: i64, value: f64| {
            json!({
                "op": "key_values", "segment_id": "robot", "offset": offset,
                "values": [[name, value]],
            })
        };
        let keyed = asked(&start, json!([key(0, from), key(SECOND, to)]));
        let first = shoot(&renderer, &keyed, 0);
        same(
            &format!("{name}-first"),
            &first,
            &shoot(&renderer, &start, 0),
        );
        for (time, value) in [(SECOND / 2, (from + to) / 2.0), (SECOND, to)] {
            let got = shoot(&renderer, &keyed, time);
            differs(name, &got, &first);
            let wanted = shoot(&renderer, &asked(&base, held(value)), 0);
            same(&format!("{name}-{time}"), &got, &wanted);
        }
    }
}

#[test]
fn a_camera_moves_round_and_toward_a_model() {
    let Some(renderer) = renderer() else { return };
    let folder = Folder::new("camera");
    let filmed = |preset: &str| {
        let draft = asked(
            &alone(&folder),
            json!([{
                "op": "add_camera", "track_id": "camera", "segment_id": "camera",
                "material_id": "camera-m", "start": 0, "duration": LENGTH, "lens": 50.0,
                "preset": preset,
            }]),
        );
        (
            shoot(&renderer, &draft, 0),
            shoot(&renderer, &draft, LENGTH - 1),
        )
    };
    let (far, near) = filmed("cutlass-camera-push-in");
    assert!(near.count(drawn) as f64 > 1.1 * far.count(drawn) as f64);
    // A body has sides: going round it shows the nose from one, and more
    // of it than a card turned as far would.
    let mut noses = Vec::new();
    for preset in ["cutlass-camera-orbit-left", "cutlass-camera-orbit-right"] {
        for shot in <[Shot; 2]>::from(filmed(preset)) {
            let [left, _, right, _] = shot.round(drawn);
            noses.push((shot.middle(red).0 - (left + right) / 2.0) / (right - left));
        }
    }
    let [a, b, c, d] = noses[..] else {
        panic!("four shots");
    };
    assert!((a - b).abs() > 0.05 && (c - d).abs() > 0.05, "{noses:?}");
    assert!((b - a) * (d - c) < 0.0, "left is not right: {noses:?}");
}

/// `draft` with the transition `kind` on the cut after `clip`.
fn joined(draft: &Draft, clip: &str, kind: &str, duration: i64) -> Draft {
    asked(
        draft,
        json!([{
            "op": "set_transition", "segment_id": clip,
            "transition": {
                "id": "join", "type": "transition", "name": kind,
                "effect_id": format!("cutlass-{kind}"), "duration": duration, "is_overlap": true,
            },
        }]),
    )
}

#[test]
fn a_transition_shows_a_model_on_both_sides_of_the_cut() {
    let Some(renderer) = renderer() else { return };
    let folder = Folder::new("cuts");
    type Is = fn(Pixel) -> bool;
    // Two models, a model and a picture, and the picture and a model.
    let cuts: [([&str; 2], [Is; 2]); 3] = [
        (["robot", "green"], [white, green]),
        (["robot", "photo"], [white, orange]),
        (["photo", "robot"], [orange, white]),
    ];
    for (clips, [first, second]) in cuts {
        let mut draft = empty(&folder);
        lay(&mut draft, "models", &clips);
        let label = clips.join("-");
        let wiped = joined(&draft, clips[0], "wipe-left", SECOND);
        for (side, time) in [("before", LENGTH - 60_000), ("after", LENGTH + 60_000)] {
            let hard = shoot(&renderer, &draft, time);
            let (own, other) = if side == "before" {
                (first, second)
            } else {
                (second, first)
            };
            assert!(hard.count(own) > 1000 && hard.count(other) < 20, "{label}");
            // Half way across, each is on its side.
            let shot = shoot(&renderer, &wiped, time);
            shot.keep(&format!("cut-{label}-{side}.png"));
            for (name, is) in [("first", first), ("second", second)] {
                let count = shot.count(is);
                assert!(count > 500, "{label} {side}: {count} pixels of the {name}");
            }
            let (one, two) = (shot.middle(first).0, shot.middle(second).0);
            assert!((one - two).abs() > 15.0, "{label} {side}: {one} and {two}");
        }
        // A dissolve half way is the mean of the two, model and all.
        let mixed = shoot(
            &renderer,
            &joined(&draft, clips[0], "dissolve", SECOND),
            LENGTH,
        );
        let sides = [LENGTH - 1, LENGTH].map(|time| shoot(&renderer, &draft, time));
        let middle = |shot: &Shot| shot.at(WIDTH / 2 + 30, HEIGHT / 2).map(i32::from);
        let [a, b, got] = [&sides[0], &sides[1], &mixed].map(middle);
        for part in 0..3 {
            let mean = (a[part] + b[part]) / 2;
            assert!(
                (got[part] - mean).abs() < 12,
                "{label}: {got:?} of {a:?} and {b:?}"
            );
        }
    }
}

/// `draft` with the recipe `effect` over it all, bound to `clip` or free.
fn under_effect(draft: &Draft, effect: &str, clip: Option<&str>) -> Draft {
    asked(
        draft,
        json!([
            {
                "op": "add_effect", "track_id": "fx", "segment_id": "fx", "material_id": "fx-m",
                "start": 0, "duration": LENGTH, "effect_id": format!("recipe/{effect}"),
            },
            {"op": "bind_effect", "segment_id": "fx", "clip": clip},
        ]),
    )
}

#[test]
fn an_effect_changes_a_model_and_bound_to_it_nothing_else() {
    let Some(renderer) = renderer() else { return };
    let folder = Folder::new("effects");
    let draft = over(&folder, "#2040c0");
    let plain = shoot(&renderer, &draft, 500_000);
    assert!(plain.count(red) > 200);
    for bound in [true, false] {
        let clip = bound.then_some("robot");
        let shot = shoot(
            &renderer,
            &under_effect(&draft, "black-white", clip),
            500_000,
        );
        assert_eq!(shot.count(red), 0, "the nose lost its colour");
        let blue = shot.at(5, 5);
        assert_eq!(blue == plain.at(5, 5), bound, "the canvas is {blue:?}");
    }
}

/// How much of the robot shows at `time`, as a share of all of it.
fn share(renderer: &Renderer, draft: &Draft, effect: &str, time: i64) -> f64 {
    let whole = shoot(renderer, draft, time).places(drawn);
    let shot = shoot(renderer, &under_effect(draft, effect, Some("robot")), time);
    let shown = whole.iter().filter(|(x, y)| drawn(shot.at(*x, *y))).count();
    shown as f64 / whole.len() as f64
}

#[test]
fn a_reveal_runs_over_the_models_own_box_at_any_size() {
    let Some(renderer) = renderer() else { return };
    let folder = Folder::new("reveal");
    let times = [350_000, 500_000, 650_000, 800_000, 950_000, 1_100_000];
    let run = |scale: f64, x: f64| {
        let draft = asked(
            &alone(&folder),
            json!([
                {"op": "set_scale", "segment_id": "robot", "scale": scale},
                {"op": "set_position", "segment_id": "robot", "x": x, "y": 0.0},
            ]),
        );
        times.map(|time| share(&renderer, &draft, "smoke-reveal", time))
    };
    let (small, large) = (run(0.2, 0.6), run(1.0, 0.0));
    for shares in [&small, &large] {
        assert!(shares[0] < 0.5 && shares[5] > 0.8, "{shares:?}");
    }
    for (a, b) in small.iter().zip(&large) {
        assert!((a - b).abs() < 0.17, "small {small:?} and large {large:?}");
    }
}

#[test]
fn a_body_effect_goes_round_the_model_and_not_round_its_shadow() {
    let Some(renderer) = renderer() else { return };
    let folder = Folder::new("body");
    let draft = stood(&over(&folder, "#101010"), "robot", 0.0, -25.0, 30.0);
    let plain = shoot(&renderer, &draft, SECOND);
    let ringed = |draft: &Draft| {
        let draft = under_effect(draft, "neon-outline", Some("robot"));
        shoot(&renderer, &draft, SECOND)
    };
    let ring = ringed(&draft);
    ring.keep("body.png");
    let lit = |pixel: Pixel| pixel[..3].iter().any(|part| *part > 60);
    let (body, all) = (plain.round(lit), ring.round(lit));
    assert!(ring.count(lit) > plain.count(lit) + 150, "a ring is lit");
    for side in 0..4 {
        let out = (all[side] - body[side]).abs();
        assert!(out < 45.0, "{all:?} is close round {body:?}");
    }
    assert!(all[0] < body[0] && all[2] > body[2], "{all:?} and {body:?}");
    // With a shadow the light runs where it did.
    let shaded = ringed(&shaded(&draft, "robot"));
    let (one, two) = (ring.round(lit), shaded.round(lit));
    for side in 0..4 {
        assert!((one[side] - two[side]).abs() < 4.0, "{one:?} and {two:?}");
    }
}

#[test]
fn an_adjustment_layer_and_a_clips_own_colour_change_a_model() {
    let Some(renderer) = renderer() else { return };
    let folder = Folder::new("colour");
    let draft = over(&folder, "#2040c0");
    let plain = shoot(&renderer, &draft, 0);
    let grey = asked(
        &draft,
        json!([
            {
                "op": "add_adjustment", "track_id": "adjust", "segment_id": "adjust",
                "material_id": "adjust-m", "start": 0, "duration": LENGTH,
            },
            {
                "op": "set_adjust", "segment_id": "adjust", "material_id": "less",
                "key": "saturation", "value": -1.0,
            },
        ]),
    );
    let grey = shoot(&renderer, &grey, 0);
    assert!(plain.count(red) > 200 && grey.count(red) == 0);
    assert_ne!(grey.at(5, 5), plain.at(5, 5), "all below it changes");

    let inverted = "LUT_3D_SIZE 2\n1 1 1\n0 1 1\n1 0 1\n0 0 1\n1 1 0\n0 1 0\n1 0 0\n0 0 0\n";
    let own = [
        json!({"op": "set_adjust", "segment_id": "robot", "material_id": "m", "key": "exposure", "value": -0.8}),
        json!({"op": "set_hsl", "segment_id": "robot", "material_id": "m", "color": 0, "hue": 0.9, "saturation": -0.9, "lightness": 0.5}),
        json!({"op": "set_curve", "segment_id": "robot", "material_id": "m", "channel": "rgb", "points": [[0.0, 0.0], [1.0, 0.3]]}),
        json!({"op": "set_lut", "segment_id": "robot", "material_id": "m", "name": "inverted", "cube": inverted, "strength": 1.0}),
    ];
    for request in own {
        let label = request["op"].as_str().unwrap().to_owned();
        let shot = shoot(&renderer, &asked(&draft, json!([request])), 0);
        differs(&label, &shot, &plain);
        assert_eq!(
            shot.at(5, 5),
            plain.at(5, 5),
            "{label} is the model's alone"
        );
        let round = |shot: &Shot| shot.round(|pixel| pixel != plain.at(5, 5));
        for (a, b) in round(&shot).into_iter().zip(round(&plain)) {
            assert!((a - b).abs() < 3.0, "{label} keeps its outline");
        }
    }
}

#[test]
fn a_blend_mode_and_an_opacity_mix_a_model_with_what_is_below() {
    let Some(renderer) = renderer() else { return };
    let folder = Folder::new("blend");
    let draft = over(&folder, "#2040c0");
    let (x, y) = (WIDTH / 2 + 30, HEIGHT / 2);
    let below = [0x20, 0x40, 0xc0];
    let top = shoot(&renderer, &draft, 0).at(x, y).map(i32::from);
    assert!(white(shoot(&renderer, &draft, 0).at(x, y)));
    type Mix = fn(i32, i32) -> i32;
    let modes: [(&str, Mix); 2] = [
        ("blend-multiply", |a, b| a * b / 255),
        ("blend-screen", |a, b| 255 - (255 - a) * (255 - b) / 255),
    ];
    let check = |label: &str, request: Value, mix: &dyn Fn(i32, i32) -> i32| {
        let shot = shoot(&renderer, &asked(&draft, json!([request])), 0);
        let got = shot.at(x, y).map(i32::from);
        for part in 0..3 {
            let wanted = mix(top[part], below[part]);
            assert!(
                (got[part] - wanted).abs() <= 3,
                "{label}: {got:?}, part {part} not {wanted}"
            );
        }
        let corner = shot.at(5, 5);
        for part in 0..3 {
            assert!(
                (i32::from(corner[part]) - below[part]).abs() <= 1,
                "{label}: {corner:?}"
            );
        }
    };
    for (mode, mix) in modes {
        let request = json!({
            "op": "set_blend", "segment_id": "robot", "material_id": "blend-m", "mode": mode,
        });
        check(mode, request, &mix);
    }
    let half = json!({"op": "set_opacity", "segment_id": "robot", "opacity": 0.5});
    check("half", half, &|a, b| (a + b) / 2);
}

#[test]
fn a_mask_cuts_a_model() {
    let Some(renderer) = renderer() else { return };
    let folder = Folder::new("mask");
    let draft = alone(&folder);
    let plain = shoot(&renderer, &draft, 0);
    let masked = |invert: bool| {
        // Parts of the canvas, over a model a third of it high.
        let mask = json!({
            "shape": "circle", "x": 0.0, "y": 0.0, "width": 0.2, "height": 0.2,
            "rotation": 0.0, "feather": 0.0, "round": 0.0, "invert": invert,
        });
        let request = json!({
            "op": "set_mask", "segment_id": "robot", "material_id": "mask", "mask": mask,
        });
        shoot(&renderer, &asked(&draft, json!([request])), 0)
    };
    let (inside, outside) = (masked(false), masked(true));
    inside.keep("mask.png");
    let (all, kept, cut) = (
        plain.count(drawn),
        inside.count(drawn),
        outside.count(drawn),
    );
    assert!(kept * 10 > all && kept * 10 < 9 * all, "{kept} of {all}");
    assert!(
        (kept + cut).abs_diff(all) < all / 10,
        "{kept} and {cut} of {all}"
    );
    let middle = (WIDTH / 2, HEIGHT / 2);
    assert!(drawn(inside.at(middle.0, middle.1)) && !drawn(outside.at(middle.0, middle.1)));
}

#[test]
fn a_mask_on_a_model_stays_where_it_is_on_the_canvas_as_the_model_turns_and_moves() {
    let Some(renderer) = renderer() else { return };
    let folder = Folder::new("mask-turn");
    let base = alone(&folder);
    // The upper half of the canvas, to a row of pixels.
    let upper = |draft: &Draft| {
        let mask = json!({
            "shape": "rectangle", "x": 0.0, "y": 0.5, "width": 1.0, "height": 0.5,
            "rotation": 0.0, "feather": 0.0, "round": 0.0, "invert": false,
        });
        asked(
            draft,
            json!([{
                "op": "set_mask", "segment_id": "robot", "material_id": "mask", "mask": mask,
            }]),
        )
    };
    let halves = |label: &str, draft: &Draft, time: i64| {
        let whole = shoot(&renderer, draft, time);
        let cut = shoot(&renderer, &upper(draft), time);
        let at = (WIDTH * (HEIGHT / 2)) as usize;
        let (kept, gone) = cut.0.split_at(at);
        same(label, &Shot(kept.to_vec()), &Shot(whole.0[..at].to_vec()));
        let row = WIDTH as usize;
        let left = gone[row..].iter().filter(|pixel| drawn(**pixel)).count();
        if left > 0 {
            cut.keep(&format!("{label}-left.png"));
        }
        assert_eq!(left, 0, "{label}: drawn under the mask");
        assert!(whole.count(drawn) > 1000, "{label}: nothing to cut");
    };
    for turn in [0.0, 60.0, 85.0, 90.0, 95.0, 180.0] {
        halves(
            &format!("mask-turn-{turn}"),
            &stood(&base, "robot", 0.0, 0.0, turn),
            0,
        );
    }
    halves("mask-tilt", &stood(&base, "robot", 0.0, 90.0, 0.0), 0);
    let turntable = asked(
        &base,
        json!([{
            "op": "set_animation", "segment_id": "robot", "kind": "loop",
            "animation": "cutlass-anim-loop-turntable", "duration": 4 * SECOND,
        }]),
    );
    for time in [0, SECOND / 2, SECOND * 19 / 20, SECOND] {
        halves(&format!("mask-turntable-{time}"), &turntable, time);
    }
    let moved = asked(
        &base,
        json!([
            {"op": "set_position", "segment_id": "robot", "x": 0.4, "y": 0.2},
            {"op": "set_rotation", "segment_id": "robot", "degrees": 30.0},
        ]),
    );
    halves("mask-moved", &moved, 0);
    // The colour kept to a mask is kept to the same place.
    let bright = asked(
        &stood(&base, "robot", 0.0, 0.0, 90.0),
        json!([
            {"op": "add_mask", "segment_id": "robot", "material_id": "part", "color": true,
             "mask": {"shape": "rectangle", "x": 0.0, "y": 0.5, "width": 1.0, "height": 0.5,
                "rotation": 0.0, "feather": 0.0, "round": 0.0, "invert": false}},
            {"op": "set_adjust", "segment_id": "robot", "material_id": "dark",
             "key": "exposure", "value": -0.8},
        ]),
    );
    let plain = shoot(&renderer, &stood(&base, "robot", 0.0, 0.0, 90.0), 0);
    let bright = shoot(&renderer, &bright, 0);
    let at = (WIDTH * (HEIGHT / 2)) as usize;
    let row = WIDTH as usize;
    let half = |shot: &Shot, from: usize, to: usize| Shot(shot.0[from..to].to_vec());
    let end = plain.0.len();
    differs("mask-colour", &half(&bright, 0, at), &half(&plain, 0, at));
    same(
        "mask-colour",
        &half(&bright, at + row, end),
        &half(&plain, at + row, end),
    );
}

#[test]
fn a_model_is_a_track_matte_and_takes_one() {
    let Some(renderer) = renderer() else { return };
    let folder = Folder::new("matte");
    // The orange photo fills the canvas under the robot.
    let mut draft = empty(&folder);
    lay(&mut draft, "photos", &["photo"]);
    lay(&mut draft, "models", &["robot"]);
    let model = shoot(&renderer, &alone(&folder), 0);
    let matte = |clip: &str, source: &str, mode: &str, invert: bool| {
        let request = json!({
            "op": "set_matte", "segment_id": clip, "source_id": source,
            "mode": mode, "invert": invert,
        });
        shoot(&renderer, &asked(&draft, json!([request])), 0)
    };
    // The photo in the shape of the model, then round it.
    let shaped = matte("photo", "robot", "alpha", false);
    shaped.keep("matte-source.png");
    let all = model.count(drawn);
    let kept = shaped.count(drawn);
    assert!(kept.abs_diff(all) < all / 20, "{kept} of {all}");
    let whole = shaped.count(orange);
    assert!(whole > all * 9 / 10, "{whole} of {all} whole");
    assert_eq!(
        shaped.count(white) + shaped.count(red),
        0,
        "it is not drawn itself"
    );
    let round = matte("photo", "robot", "alpha", true);
    let rest = (WIDTH * HEIGHT) as usize - all;
    assert!(round.count(orange).abs_diff(rest) < all / 20);
    // By brightness the red nose keeps less than the white face.
    let bright = matte("photo", "robot", "luma", false);
    let (x, y) = model.middle(red);
    let nose = bright.at(x as u32, y as u32);
    let face = bright.at(x as u32 + 28, y as u32);
    assert!(
        face[0] > nose[0] + 40,
        "{face:?} by the face, {nose:?} by the nose"
    );

    // The model where the green one is, a little to the right.
    lay(&mut draft, "greens", &["green"]);
    let moved = json!([
        {"op": "set_position", "segment_id": "green", "x": 0.2, "y": 0.0},
        {"op": "set_active", "segment_id": "photo", "active": false},
        {
            "op": "set_matte", "segment_id": "robot", "source_id": "green",
            "mode": "alpha", "invert": false,
        },
    ]);
    let cut = shoot(&renderer, &asked(&draft, moved), 0);
    cut.keep("matte-target.png");
    let (whole, kept) = (model.round(drawn), cut.round(drawn));
    assert_eq!(cut.count(green), 0);
    assert!(
        kept[0] > whole[0] + 15.0 && (kept[2] - whole[2]).abs() < 2.0,
        "{kept:?} of {whole:?}"
    );
}

#[test]
fn a_model_in_a_compound_is_drawn_as_it_was_and_turns_with_a_frameless_one() {
    let Some(renderer) = renderer() else { return };
    let folder = Folder::new("compound");
    let draft = stood(&alone(&folder), "robot", 0.0, -10.0, 25.0);
    let plain = shoot(&renderer, &draft, 0);
    let grouped = |more: &[Value]| {
        let mut requests = vec![json!({
            "op": "create_compound", "segment_ids": ["robot"], "segment_id": "group",
            "material_id": "group-m",
        })];
        requests.extend_from_slice(more);
        shoot(&renderer, &asked(&draft, json!(requests)), 0)
    };
    same("compound", &grouped(&[]), &plain);
    let frameless = json!({"op": "set_frameless", "segment_id": "group", "on": true});
    same(
        "frameless",
        &grouped(std::slice::from_ref(&frameless)),
        &plain,
    );

    // Turned, a plain compound is a card with a picture of the model on it,
    // and a frameless one takes the body itself along.
    let turn = json!({
        "op": "set_space", "segment_id": "group", "on": true,
        "z": 0.0, "rotation_x": 0.0, "rotation_y": 70.0,
    });
    let card = grouped(std::slice::from_ref(&turn));
    let body = grouped(&[frameless, turn]);
    body.keep("frameless-turned.png");
    let wide = |shot: &Shot| {
        let [left, _, right, _] = shot.round(drawn);
        right - left
    };
    assert!(wide(&card) < 0.6 * wide(&plain), "a card seen edge on");
    assert!(wide(&body) > 0.85 * wide(&plain), "a body has a side");
    // Turned 95 degrees in all, the front it had is gone.
    assert!(body.count(red) < plain.count(red));
}

#[test]
fn every_built_in_transition_draws_with_models_on_both_sides() {
    let Some(renderer) = renderer() else { return };
    let folder = Folder::new("all-cuts");
    let mut draft = empty(&folder);
    lay(&mut draft, "models", &["robot", "green"]);
    for kind in cutlass_effects::TransitionKind::ALL {
        let id = kind.effect_id();
        let mut joined = joined(&draft, "robot", "dissolve", SECOND);
        joined.materials.transitions[0].effect_id = id.clone();
        for time in [LENGTH - 20_000, LENGTH + 20_000] {
            let (hard, shot) = (
                shoot(&renderer, &draft, time),
                shoot(&renderer, &joined, time),
            );
            assert!(
                shot.apart(&hard, 12) > 100,
                "{id} at {time} shows a hard cut"
            );
        }
    }
}
