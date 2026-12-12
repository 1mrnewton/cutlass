//! Times each picking model on this device, on the CPU or the GPU, on a
//! made-up frame, through the same model code the jobs run: what the
//! phones' picks modes print, as `cutlass_ai::bench` does for the other
//! AI tools.

use std::path::Path;
use std::time::{Duration, Instant};

use cutlass_vision::{
    Click, Compute, Detector, Follower, Image, Inpainter, Matter, Prompt, Selector,
};

use crate::PickModel;

/// The picking models a bench can time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bench {
    /// Auto removal's BiRefNet_lite, reading squares of this side.
    Auto(u32),
    /// Portrait matting, MODNet.
    Portrait,
    /// PP-HumanSeg v2 Lite, the person finder body effects draw with, from
    /// the `humanseg` folder beside the picking models'.
    People,
    /// MobileSAM: reading a frame, then a selection from one click.
    Select,
    /// The follower, SAM 2.1 tiny: one frame of a run, reading squares of
    /// `side` and looking back at `recent` frames, in 16-bit floats when
    /// `half`.
    Follow { side: u32, recent: u32, half: bool },
    /// LaMa: one frame filled.
    Inpaint,
    /// A face detector on one frame.
    Face,
}

/// A frame every pixel of which differs, so no model sees a flat picture.
fn pattern(width: u32, height: u32, shift: u32) -> Vec<u8> {
    (0..height)
        .flat_map(|y| {
            (0..width).flat_map(move |x| {
                let x = x + shift;
                let v = |c: u32| ((x * (3 + c) + y * (7 - c) + (x * y) % (11 + c)) % 256) as u8;
                [v(0), v(1), v(2)]
            })
        })
        .collect()
}

fn median(mut times: Vec<Duration>) -> Duration {
    times.sort_unstable();
    times.get(times.len() / 2).copied().unwrap_or_default()
}

fn ms(time: Duration) -> f64 {
    time.as_secs_f64() * 1e3
}

/// Time `bench` with the models in `models` on `compute`, on a `width` by
/// `height` frame, `runs` times (at least 2): one line saying how long it
/// took to load, its first run (which builds what the GPU keeps) and the
/// middle of the others. Select says the read and a click apart.
///
/// # Errors
///
/// Why the model did not load or run.
/// Where a run of Auto removal's model reading a `side` square goes on
/// this machine's GPU, as lines of text (see `cutlass_vision::matting_profile`),
/// its weights from the Cutlass folder's `models`.
///
/// # Errors
///
/// Why the model or the GPU could not be used.
pub fn profile_auto(models: &Path, side: u32) -> Result<String, String> {
    cutlass_vision::matting_profile(&models.join(PickModel::Auto.folder()), side)
        .map_err(|error| error.to_string())
}

pub fn time_pick_model(
    models: &Path,
    bench: Bench,
    compute: Compute,
    (width, height): (u32, u32),
    runs: usize,
) -> Result<String, String> {
    let runs = runs.max(2);
    let text = |error: cutlass_vision::VisionError| error.to_string();
    let frames: Vec<Vec<u8>> = (0..2).map(|at| pattern(width, height, at * 3)).collect();
    let image = |at: usize| Image {
        width,
        height,
        rgb: &frames[at % 2],
    };
    let dir = |model: PickModel| models.join(model.folder());
    let started = Instant::now();
    let mut times = Vec::with_capacity(runs);
    let mut also = String::new();
    let load;
    match bench {
        Bench::Auto(side) => {
            let mut matter = cutlass_vision::Matting::load_at(&dir(PickModel::Auto), compute, side)
                .map_err(text)?;
            load = started.elapsed();
            for at in 0..runs {
                let run = Instant::now();
                matter.matte(&image(at)).map_err(text)?;
                times.push(run.elapsed());
            }
        }
        Bench::Portrait => {
            let mut matter =
                cutlass_vision::Portrait::load(&dir(PickModel::Portrait), compute).map_err(text)?;
            load = started.elapsed();
            for at in 0..runs {
                let run = Instant::now();
                matter.matte(&image(at)).map_err(text)?;
                times.push(run.elapsed());
            }
        }
        Bench::People => {
            let mut matter =
                cutlass_vision::HumanSeg::load(&dir(PickModel::People), compute).map_err(text)?;
            load = started.elapsed();
            for at in 0..runs {
                let run = Instant::now();
                matter.matte(&image(at)).map_err(text)?;
                times.push(run.elapsed());
            }
        }
        Bench::Select => {
            let mut sam =
                cutlass_vision::MobileSam::load(&dir(PickModel::Select), compute).map_err(text)?;
            load = started.elapsed();
            let mut clicks = Vec::with_capacity(runs);
            for at in 0..runs {
                let run = Instant::now();
                sam.encode(&image(at)).map_err(text)?;
                times.push(run.elapsed());
                let click = Instant::now();
                let point = Click {
                    x: (width / 2) as f32 + at as f32,
                    y: (height / 2) as f32,
                    keep: true,
                };
                sam.select(&[point]).map_err(text)?;
                clicks.push(click.elapsed());
            }
            also = format!(", a click {:.1} ms", ms(median(clicks)));
        }
        Bench::Follow { side, recent, half } => {
            let mut follower = cutlass_vision::FollowModel::load_sized(
                &dir(PickModel::Follow),
                compute,
                side,
                recent as usize,
                half,
            )
            .map_err(text)?;
            load = started.elapsed();
            let prompt = Prompt {
                clicks: vec![Click {
                    x: (width / 2) as f32,
                    y: (height / 2) as f32,
                    keep: true,
                }],
                mask: None,
            };
            for at in 0..runs {
                let run = Instant::now();
                follower
                    .step(&image(at), (at == 0).then_some(&prompt))
                    .map_err(text)?;
                times.push(run.elapsed());
            }
            // Once it looks back at every frame it keeps, a frame costs
            // what it will for the rest of a clip.
            let full = recent as usize + 1;
            if times.len() > full {
                also = format!(
                    ", with a full memory {:.1} ms",
                    ms(median(times[full..].to_vec()))
                );
            }
        }
        Bench::Inpaint => {
            let fill = Inpainter::load(&dir(PickModel::Inpaint), compute).map_err(text)?;
            load = started.elapsed();
            let hole: Vec<u8> = (0..height)
                .flat_map(|y| {
                    (0..width).map(move |x| {
                        let inside = x > width * 2 / 5
                            && x < width * 3 / 5
                            && y > height * 2 / 5
                            && y < height * 3 / 5;
                        if inside { 255 } else { 0 }
                    })
                })
                .collect();
            for at in 0..runs {
                let run = Instant::now();
                fill.fill(&image(at), &hole).map_err(text)?;
                times.push(run.elapsed());
            }
        }
        Bench::Face => {
            let part = cutlass_vision::Part::Face;
            let detector = Detector::load(&dir(PickModel::Detect(part)), part).map_err(text)?;
            load = started.elapsed();
            for at in 0..runs {
                let run = Instant::now();
                detector.find(&image(at)).map_err(text)?;
                times.push(run.elapsed());
            }
        }
    }
    let first = times.remove(0);
    // What the GPU kept for these runs goes back to the phone.
    cutlass_vision::release_gpu_memory();
    Ok(format!(
        "{bench:?} on the {compute:?} at {width}x{height}: load {:.0} ms, first {:.0} ms, then {:.1} ms{also}",
        ms(load),
        ms(first),
        ms(median(times)),
    ))
}

/// How long the follower in `models` takes a frame on `compute` once its
/// memory is full, reading frames as `at` says: a run of 720 by 1280
/// frames, the middle of the frames after the memory filled, in ms. What
/// a phone decides by whether its Custom removal can follow a video.
/// A frame after the first that takes over `enough_ms` ends it there with
/// that time: a frame before the memory is full is quicker than one
/// after, so a full one would take longer still (a slow phone learns it in
/// two frames, not eight).
///
/// # Errors
///
/// Why the model did not load or run.
pub fn follow_frame_ms(
    models: &Path,
    compute: Compute,
    at: crate::jobs::FollowAt,
    enough_ms: Option<f64>,
) -> Result<f64, String> {
    let (width, height) = (720, 1280);
    let text = |error: cutlass_vision::VisionError| error.to_string();
    let frames: Vec<Vec<u8>> = (0..2).map(|at| pattern(width, height, at * 3)).collect();
    let mut follower = cutlass_vision::FollowModel::load_sized(
        &models.join(PickModel::Follow.folder()),
        compute,
        at.side,
        at.recent,
        at.half,
    )
    .map_err(text)?;
    let prompt = Prompt {
        clicks: vec![Click {
            x: (width / 2) as f32,
            y: (height / 2) as f32,
            keep: true,
        }],
        mask: None,
    };
    let full = at.recent + 1;
    let mut times = Vec::new();
    for k in 0..full + 4 {
        let image = Image {
            width,
            height,
            rgb: &frames[k % 2],
        };
        let run = Instant::now();
        follower
            .step(&image, (k == 0).then_some(&prompt))
            .map_err(text)?;
        let took = run.elapsed();
        if k > 0 && enough_ms.is_some_and(|enough| ms(took) > enough) {
            times = vec![took];
            break;
        }
        if k >= full {
            times.push(took);
        }
    }
    drop(follower);
    cutlass_vision::release_gpu_memory();
    Ok(ms(median(times)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_model_is_an_error_and_not_a_time() {
        let nowhere = std::env::temp_dir().join("cutlass-picks-bench-none");
        for bench in [
            Bench::Auto(512),
            Bench::Portrait,
            Bench::People,
            Bench::Select,
            Bench::Follow {
                side: 1024,
                recent: 6,
                half: false,
            },
            Bench::Inpaint,
            Bench::Face,
        ] {
            assert!(time_pick_model(&nowhere, bench, Compute::Cpu, (64, 48), 2).is_err());
        }
    }

    #[test]
    fn mobile_sam_is_timed_when_it_is_here() {
        let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files/models");
        if !PickModel::Select.ready_in(&models.join(PickModel::Select.folder())) {
            return;
        }
        let line = time_pick_model(&models, Bench::Select, Compute::Cpu, (320, 180), 2).unwrap();
        assert!(line.starts_with("Select on the Cpu at 320x180"), "{line}");
        assert!(line.contains("a click"), "{line}");
    }
}
