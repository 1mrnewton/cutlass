//! The library poster and the timeline picture of a 3D model: one render of
//! it, lit as a new clip is, on a device of its own so that a heavy model
//! never holds up the preview.

use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use cutlass_engine::{THUMB_HEIGHT, Thumb, ThumbDrawer, ThumbKey};
use cutlass_eval::{FrameLayers, GpuLayer, GpuSource, Micros, model_layer, read_model};
use cutlass_glb::{Model, Play, Pose};
use cutlass_model::{Draft, Segment, TimeRange};
use cutlass_picture::CpuBytes;
use cutlass_render::{Placement, Renderer};

use super::OpenRenderer;
use super::model_import::named_glb;

/// The picture's size: a library card's shape, on a sharp screen.
const SIZE: (u32, u32) = (THUMB_HEIGHT * 3 / 2, THUMB_HEIGHT);

/// The gray behind the model, at the top and at the foot of the picture:
/// between the darkest and the lightest models, so that both stand out.
const BACKDROP: (u8, u8) = (150, 92);

/// The share of the picture a model may fill. The turn below widens it.
const FILL: f64 = 0.74;

/// How the model is turned, in degrees, so that it shows it has depth.
const TILT: f64 = -14.0;
const TURN: f64 = 28.0;

pub(super) struct ModelDrawer {
    open: OpenRenderer,
    device: Mutex<Device>,
}

enum Device {
    /// Opened by the next model.
    Unopened,
    Open(Box<Renderer>),
    /// This machine has none.
    Absent,
}

impl ModelDrawer {
    pub(super) fn new(open: OpenRenderer) -> Self {
        Self {
            open,
            device: Mutex::new(Device::Unopened),
        }
    }
}

impl ThumbDrawer for ModelDrawer {
    fn draws(&self, path: &Path) -> bool {
        named_glb(path)
    }

    fn draw(&self, key: &ThumbKey) -> Option<Thumb> {
        let mut device = self.device.lock().unwrap_or_else(PoisonError::into_inner);
        if matches!(*device, Device::Unopened) {
            *device = match (self.open)() {
                Ok(renderer) => Device::Open(Box::new(renderer)),
                Err(error) => {
                    cutlass_logger::warn!("3D models get no thumbnail: {error}");
                    Device::Absent
                }
            };
        }
        let Device::Open(renderer) = &*device else {
            return None;
        };
        let model = read_model(&key.path)
            .inspect_err(|error| {
                cutlass_logger::warn!("no thumbnail of {}: {error}", key.path.display());
            })
            .ok()?;
        let drawn = picture(renderer, &model);
        // The next picture is another model's, so this one's room is given
        // back rather than held until then.
        drop(model);
        let _ = render(renderer, Vec::new());
        drawn
    }

    /// An open device takes a hundred megabytes, and a finished picture is
    /// kept, so most projects need it for a moment only.
    fn rest(&self) {
        let mut device = self.device.lock().unwrap_or_else(PoisonError::into_inner);
        if matches!(*device, Device::Open(_)) {
            *device = Device::Unopened;
        }
    }
}

/// `model` as its first animation starts, or at rest when that shows
/// nothing, as with one that grows from a point.
fn picture(renderer: &Renderer, model: &Arc<Model>) -> Option<Thumb> {
    let empty = render(renderer, vec![backdrop()?])?;
    let posed = |play| render(renderer, layers(model, model.pose(0.0, play, true))?);
    let started = posed(Play::First)?;
    let rgba = if started == empty {
        posed(Play::Still)?
    } else {
        started
    };
    Some(Thumb {
        width: SIZE.0,
        height: SIZE.1,
        rgba,
    })
}

fn layers(model: &Arc<Model>, pose: Pose) -> Option<Vec<GpuLayer>> {
    let draft = Draft::empty("thumbnail");
    let mut clip = Segment::new("model", "model", TimeRange::new(0, 1_000_000));
    clip.uniform_scale.on = true;
    clip.uniform_scale.value = FILL;
    clip.clip.space.on = true;
    clip.clip.space.rotation_x = TILT;
    clip.clip.space.rotation_y = TURN;
    let mut layers = vec![backdrop()?];
    layers.extend(model_layer(
        &draft,
        &clip,
        Micros(0),
        SIZE,
        model.picture_size(),
        Arc::clone(model),
        pose,
    ));
    Some(layers)
}

fn backdrop() -> Option<GpuLayer> {
    let (width, height) = SIZE;
    let (top, foot) = (f32::from(BACKDROP.0), f32::from(BACKDROP.1));
    let rgba = (0..height)
        .flat_map(|row| {
            let gray = top + (foot - top) * row as f32 / height as f32;
            let gray = gray.round() as u8;
            [gray, gray, gray, u8::MAX].repeat(width as usize)
        })
        .collect();
    Some(GpuLayer {
        source: GpuSource::Rgba(CpuBytes::new(width, height, rgba).ok()?),
        placement: Placement::canvas(width, height),
        backdrop: None,
    })
}

fn render(renderer: &Renderer, layers: Vec<GpuLayer>) -> Option<Vec<u8>> {
    let (width, height) = SIZE;
    let canvas = renderer.canvas(width, height).ok()?;
    let frame = FrameLayers {
        width,
        height,
        layers,
    };
    renderer.draw_frame(&canvas, &frame).ok()?;
    renderer.read(&canvas).ok()
}

#[cfg(test)]
mod tests {
    use cutlass_glb::testing::{cube, triangle};
    use serde_json::json;

    use super::*;
    use crate::shell::tests::Temp;

    fn key(path: &Path) -> ThumbKey {
        ThumbKey {
            path: path.to_path_buf(),
            time: Micros(0),
        }
    }

    #[test]
    fn a_machine_with_no_gpu_is_asked_for_one_only_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static ASKED: AtomicUsize = AtomicUsize::new(0);
        let drawer = ModelDrawer::new(|| {
            ASKED.fetch_add(1, Ordering::Relaxed);
            crate::shell::offscreen::tests::absent()
        });
        assert!(drawer.draws(Path::new("/a/robot.GLB")));
        assert!(!drawer.draws(Path::new("/a/robot.gltf")));
        for _ in 0..2 {
            assert!(drawer.draw(&key(Path::new("/a/robot.glb"))).is_none());
            drawer.rest();
        }
        assert_eq!(ASKED.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn a_drawn_model_is_let_go_and_a_bad_file_stops_nothing() {
        let Some(renderer) = Renderer::for_test().expect("a GPU is required") else {
            eprintln!("skipped: no GPU");
            return;
        };
        let drawer = ModelDrawer {
            open: || panic!("it is open"),
            device: Mutex::new(Device::Open(Box::new(renderer))),
        };
        let temp = Temp::new();
        let bad = temp.path.join("bad.glb");
        std::fs::write(&bad, b"glTF and no more").unwrap();
        assert!(drawer.draw(&key(&bad)).is_none());
        assert!(drawer.draw(&key(&temp.path.join("gone.glb"))).is_none());
        // One that grows from nothing is shown grown.
        let mut growing = cube(json!({}));
        let times = growing.floats(&[[0.0], [1.0]]);
        growing.json["accessors"][times]["min"] = json!([0.0]);
        growing.json["accessors"][times]["max"] = json!([1.0]);
        let sizes = growing.floats(&[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]);
        growing.push(
            "animations",
            json!({
                "samplers": [{"input": times, "output": sizes}],
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "scale"}}],
            }),
        );
        for (name, glb) in [("still.glb", triangle()), ("growing.glb", growing)] {
            let path = temp.path.join(name);
            std::fs::write(&path, glb.bytes()).unwrap();
            let thumb = drawer.draw(&key(&path)).unwrap();
            let gray = |row: usize| thumb.rgba[row * SIZE.0 as usize * 4];
            // Some pixel is not the backdrop's gray of its row.
            let drawn = thumb
                .rgba
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
                .filter(|(at, pixel)| pixel[0].abs_diff(gray(at / SIZE.0 as usize)) > 8)
                .count();
            assert!(drawn > 500, "{name}: {drawn}");
        }
        let device = drawer.device.lock().unwrap();
        let Device::Open(renderer) = &*device else {
            panic!("the device closed");
        };
        assert_eq!(renderer.model_bytes(), 0);
        drop(device);
        drawer.rest();
        assert!(matches!(*drawer.device.lock().unwrap(), Device::Unopened));
    }

    #[test]
    fn a_device_that_was_let_go_is_opened_again_for_the_next_model() {
        if Renderer::for_test().expect("a GPU is required").is_none() {
            eprintln!("skipped: no GPU");
            return;
        }
        let temp = Temp::new();
        let path = temp.path.join("still.glb");
        std::fs::write(&path, triangle().bytes()).unwrap();
        let drawer = ModelDrawer::new(|| {
            Renderer::for_test().map(|renderer| renderer.expect("it opened before"))
        });
        let first = drawer.draw(&key(&path)).unwrap();
        drawer.rest();
        assert!(matches!(*drawer.device.lock().unwrap(), Device::Unopened));
        assert!(drawer.draw(&key(&path)).unwrap() == first);
    }

    /// Writes the thumbnail of each GLB file in `CUTLASS_MODELS` to
    /// `CUTLASS_RENDER_DIR`, to be looked at.
    #[test]
    #[ignore = "writes pictures to be judged by eye"]
    fn thumbnails_of_real_models() {
        let from = std::env::var_os("CUTLASS_MODELS").expect("CUTLASS_MODELS");
        let to = std::env::var_os("CUTLASS_RENDER_DIR").expect("CUTLASS_RENDER_DIR");
        let drawer = ModelDrawer::new(Renderer::headless);
        for file in std::fs::read_dir(from).unwrap().flatten() {
            let path = file.path();
            let started = std::time::Instant::now();
            let Some(thumb) = drawer.draw(&key(&path)) else {
                eprintln!("{}: none", path.display());
                continue;
            };
            eprintln!("{}: {:.0?}", path.display(), started.elapsed());
            let name = path.with_extension("png");
            image::RgbaImage::from_raw(thumb.width, thumb.height, thumb.rgba)
                .unwrap()
                .save(Path::new(&to).join(name.file_name().unwrap()))
                .unwrap();
        }
    }
}
