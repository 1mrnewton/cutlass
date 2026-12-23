//! A 3D model clip in a draft, drawn with the cards round it.

#![cfg(test)]

use std::path::{Path, PathBuf};

use cutlass_eval::{Micros, OpenClips, ReaderFactory, Snapshot};
use cutlass_glb::testing::cube;
use cutlass_model::{Draft, MaterialColorConfig, MaterialVideo, Point, Segment, TimeRange, Track};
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
    let media = ReaderFactory::new();
    let snapshot = Snapshot::new(draft);
    let mut device = SoftwareDevice::new();
    let mut clips = OpenClips::new();
    clips.set_patient(true);
    let layers = cutlass_eval::layers_in(
        &snapshot,
        Micros(0),
        &mut device,
        &media,
        &mut clips,
        0,
        None,
    )
    .unwrap();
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
