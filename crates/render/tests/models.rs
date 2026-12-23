//! A 3D model clip in a draft, drawn with the cards round it.

#![cfg(test)]

use std::path::{Path, PathBuf};

use cutlass_eval::{Micros, OpenClips, ReaderFactory, Snapshot};
use cutlass_glb::testing::{Glb, cube};
use cutlass_model::{
    Draft, MaterialColorConfig, MaterialVideo, ModelAnimation, ModelLook, Point, Segment,
    TimeRange, Track,
};
use cutlass_render::Renderer;
use cutlass_renderer_software::SoftwareDevice;
use serde_json::json;

const WIDTH: u32 = 320;
const HEIGHT: u32 = 180;

/// A folder of its own, gone when dropped.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("cutlass-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `material` standing `z` toward the viewer, on a row of its own.
fn row(draft: &mut Draft, id: &str, z: f64) {
    let mut segment = Segment::new(id, id, TimeRange::new(0, 1_000_000));
    segment.source_range = Some(TimeRange::new(0, 1_000_000));
    segment.clip.space.on = true;
    segment.clip.space.z = z;
    let mut track = Track::main(id);
    track.segments.push(segment);
    draft.tracks.push(track);
}

fn clip<'a>(draft: &'a mut Draft, id: &str) -> &'a mut Segment {
    draft
        .tracks
        .iter_mut()
        .flat_map(|track| &mut track.segments)
        .find(|segment| segment.id == id.into())
        .unwrap()
}

/// A white cube between a red card in front, over the left half, and a
/// blue one behind that fills the canvas. The rows are the other way
/// round: the blue one is the top row, so only depth can order them.
fn scene(model: &Path) -> Draft {
    let mut draft = Draft::empty("draft");
    draft.canvas_config.width = WIDTH as i32;
    draft.canvas_config.height = HEIGHT as i32;
    for (id, colour) in [("blue", "0xFF2040C0"), ("red", "0xFFC03020")] {
        draft.materials.material_colors.push(MaterialColorConfig {
            id: id.into(),
            is_color_clip: true,
            solid_color: colour.to_owned(),
            ..MaterialColorConfig::default()
        });
    }
    draft.materials.videos.push(MaterialVideo {
        id: "cube".into(),
        kind: MaterialVideo::MODEL.to_owned(),
        path: model.to_string_lossy().into_owned(),
        width: 180,
        height: 180,
        duration: Micros(1_000_000),
        ..MaterialVideo::default()
    });
    draft.tracks.clear();
    row(&mut draft, "blue", -0.6);
    row(&mut draft, "cube", 0.0);
    row(&mut draft, "red", 0.6);
    let scale = |segment: &mut Segment, by: f64| {
        segment.uniform_scale.on = true;
        segment.uniform_scale.value = by;
    };
    scale(clip(&mut draft, "blue"), 2.0);
    clip(&mut draft, "cube").clip.space.rotation_y = 30.0;
    clip(&mut draft, "cube").clip.space.rotation_x = 20.0;
    scale(clip(&mut draft, "red"), 0.25);
    clip(&mut draft, "red").clip.transform = Point::new(-0.3, 0.0);
    draft
}

fn draw(renderer: &Renderer, draft: &Draft) -> Vec<u8> {
    draw_at(renderer, draft, Micros(0))
}

fn draw_at(renderer: &Renderer, draft: &Draft, time: Micros) -> Vec<u8> {
    let media = ReaderFactory::new();
    let snapshot = Snapshot::new(draft);
    let mut device = SoftwareDevice::new();
    let mut clips = OpenClips::new();
    clips.set_patient(true);
    let layers =
        cutlass_eval::layers_in(&snapshot, time, &mut device, &media, &mut clips, 0, None).unwrap();
    let canvas = renderer.canvas(WIDTH, HEIGHT).unwrap();
    renderer.draw_frame(&canvas, &layers).unwrap();
    renderer.read(&canvas).unwrap()
}

/// Which of the three is seen at `x`, `y`.
fn seen(picture: &[u8], x: u32, y: u32) -> &'static str {
    let at = ((y * WIDTH + x) * 4) as usize;
    let [r, g, b] = [picture[at], picture[at + 1], picture[at + 2]].map(i32::from);
    if (r - g).abs() < 24 && (g - b).abs() < 24 && r > 20 {
        "cube"
    } else if r > b {
        "red"
    } else {
        "blue"
    }
}

/// Keep `picture` where `CUTLASS_KEEP_PICTURES` says, to be looked at.
fn keep(name: &str, picture: &[u8]) {
    if let Some(folder) = std::env::var_os("CUTLASS_KEEP_PICTURES") {
        let png = cutlass_glb::testing::png(WIDTH, HEIGHT, picture).unwrap();
        std::fs::write(Path::new(&folder).join(name), png).unwrap();
    }
}

#[test]
fn a_model_stands_between_two_cards_in_the_order_of_their_depths() {
    let Some(renderer) = Renderer::for_test().expect("a GPU is required") else {
        eprintln!("skipped: no GPU");
        return;
    };
    let folder = Folder::new("models-between");
    let file = folder.0.join("cube.glb");
    let white = json!({"pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.9}});
    std::fs::write(&file, cube(white).bytes()).unwrap();
    let mut draft = scene(&file);
    let (middle, left, right) = (HEIGHT / 2, WIDTH / 2 - 30, WIDTH / 2 + 30);
    let picture = draw(&renderer, &draft);
    keep("between.png", &picture);
    // The red card is over the cube's left, the cube over the blue one.
    assert_eq!(seen(&picture, left, middle), "red");
    assert_eq!(seen(&picture, right, middle), "cube");
    assert_eq!(seen(&picture, WIDTH - 5, 5), "blue");

    // Nearer than both, it covers both.
    clip(&mut draft, "cube").clip.space.z = 1.0;
    let picture = draw(&renderer, &draft);
    keep("nearest.png", &picture);
    assert_eq!(seen(&picture, left, middle), "cube");
    assert_eq!(seen(&picture, right, middle), "cube");

    // Behind both, only the two cards are seen.
    clip(&mut draft, "cube").clip.space.z = -2.5;
    let picture = draw(&renderer, &draft);
    keep("behind.png", &picture);
    assert_eq!(seen(&picture, left, middle), "red");
    assert_eq!(seen(&picture, right, middle), "blue");
}

/// A white square two units a side with two animations of two seconds: a
/// joint takes it a unit to the right, and a morph target a unit up.
fn square() -> Glb {
    let mut glb = Glb::new();
    let places = glb.floats(&[
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ]);
    let normals = glb.floats(&[[0.0, 0.0, 1.0]; 4]);
    let up = glb.floats(&[[0.0, 1.0, 0.0]; 4]);
    let joints = glb.accessor(cutlass_glb::testing::UNSIGNED_BYTE, "VEC4", 4, &[0; 16]);
    let weights = glb.floats(&[[1.0, 0.0, 0.0, 0.0]; 4]);
    let corners = glb.indices(&[0, 1, 2, 0, 2, 3]);
    let white = glb.push(
        "materials",
        json!({"extensions": {"KHR_materials_unlit": {}}}),
    );
    let mesh = glb.mesh(json!([{
        "attributes": {
            "POSITION": places, "NORMAL": normals, "JOINTS_0": joints, "WEIGHTS_0": weights,
        },
        "targets": [{"POSITION": up}],
        "indices": corners,
        "material": white,
    }]));
    let body = glb.root(json!({"mesh": mesh}));
    let joint = glb.root(json!({}));
    let skin = glb.push("skins", json!({"joints": [joint]}));
    glb.json["nodes"][body]["skin"] = json!(skin);
    let times = glb.floats(&[[0.0], [2.0]]);
    let right = glb.floats(&[[0.0; 3], [1.0, 0.0, 0.0]]);
    let shown = glb.floats(&[[0.0], [1.0]]);
    for (output, node, path) in [(right, joint, "translation"), (shown, body, "weights")] {
        glb.push(
            "animations",
            json!({
                "samplers": [{"input": times, "output": output}],
                "channels": [{"sampler": 0, "target": {"node": node, "path": path}}],
            }),
        );
    }
    glb
}

/// A clip plays the animation it names, by its own time: each frame has the
/// square where that moment puts it.
#[test]
fn a_clip_plays_its_choice_of_animation_at_its_own_speed_and_either_way() {
    let Some(renderer) = Renderer::for_test().expect("a GPU is required") else {
        eprintln!("skipped: no GPU");
        return;
    };
    let folder = Folder::new("models-playing");
    let file = folder.0.join("square.glb");
    std::fs::write(&file, square().bytes()).unwrap();
    // The middle of what is drawn, in units of the model right and up.
    let middle = |change: &dyn Fn(&mut Segment), seconds: f64| {
        let mut draft = scene(&file);
        draft.tracks.retain(|track| track.id == "cube".into());
        let segment = clip(&mut draft, "cube");
        segment.target = TimeRange::new(0, 4_000_000);
        segment.source_range = Some(TimeRange::new(0, 4_000_000));
        segment.clip.space.rotation_x = 0.0;
        segment.clip.space.rotation_y = 0.0;
        change(segment);
        let picture = draw_at(&renderer, &draft, Micros((seconds * 1e6) as i64));
        let (mut sum, mut count) = ([0.0; 2], 0.0);
        for (at, pixel) in picture.chunks(4).enumerate() {
            if pixel[0] > 200 {
                let at = at as u32;
                sum[0] += f64::from(at % WIDTH) + 0.5;
                sum[1] += f64::from(at / WIDTH) + 0.5;
                count += 1.0;
            }
        }
        // It fills four fifths of the height, whatever plays.
        let side = 0.8 * f64::from(HEIGHT);
        let unit = side / 2.0;
        [
            (sum[0] / count - f64::from(WIDTH) / 2.0) / unit,
            (f64::from(HEIGHT) / 2.0 - sum[1] / count) / unit,
        ]
    };
    let look = |animation: ModelAnimation, repeats: bool| {
        move |segment: &mut Segment| {
            segment.model = Some(ModelLook {
                animation,
                repeats,
                ..ModelLook::default()
            });
        }
    };
    let two_seconds = |segment: &mut Segment| {
        segment.target = TimeRange::new(0, 2_000_000);
        segment.source_range = Some(TimeRange::new(0, 2_000_000));
    };
    let close = |label: &str, got: [f64; 2], wanted: [f64; 2]| {
        let far = (got[0] - wanted[0]).hypot(got[1] - wanted[1]);
        assert!(far < 0.02, "{label}: {got:?} is not {wanted:?}");
    };
    // Up by no more than a fifth: past that it leaves the picture.
    let first = look(ModelAnimation::First, true);
    close("the first", middle(&first, 1.0), [0.5, 0.0]);
    close("gone round", middle(&first, 2.5), [0.25, 0.0]);
    let held = look(ModelAnimation::First, false);
    close("held", middle(&held, 2.5), [1.0, 0.0]);
    let second = look(ModelAnimation::Number(1), true);
    close("the second", middle(&second, 0.3), [0.0, 0.15]);
    let none = look(ModelAnimation::Still, true);
    close("none", middle(&none, 1.0), [0.0, 0.0]);
    let lacking = look(ModelAnimation::Number(7), true);
    close("one the file lacks", middle(&lacking, 1.0), [0.5, 0.0]);
    let back = |segment: &mut Segment| {
        two_seconds(segment);
        segment.reverse = true;
    };
    close("backwards", middle(&back, 0.5), [0.75, 0.0]);
    let fast = |segment: &mut Segment| {
        two_seconds(segment);
        segment.target.duration = Micros(1_000_000);
        segment.speed = 2.0;
    };
    close("twice as fast", middle(&fast, 0.75), [0.75, 0.0]);
}
