//! Times each model on this device, on the CPU or the GPU, on a made-up
//! frame the size a job hands it: what the phones' bench modes print, so a
//! model's speed is measured on the device itself, through the same code
//! the jobs run.

use std::time::{Duration, Instant};

use cutlass_vision::{
    BeatModel, Compute, Denoiser, DepthModel, Enhancer, Image, Interpolator, RELIGHT_SIDE,
    noise_for_level,
};

use crate::{AiModel, ModelDirs};

/// One model's times on one processor.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelTimes {
    pub model: AiModel,
    pub compute: Compute,
    /// The frame's width and height (for Auto beats, the seconds heard
    /// and 0).
    pub size: (u32, u32),
    pub load: Duration,
    /// The first run, which builds what the GPU keeps for the rest.
    pub first: Duration,
    /// The middle of the other runs: one frame (Optical flow: one frame
    /// prepared and one made between two; Reduce image noise: one frame of
    /// a stream), or for Auto beats the whole sound.
    pub median: Duration,
}

impl std::fmt::Display for ModelTimes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:?} on the {:?} at {}x{}: load {:.0} ms, first {:.0} ms, then {:.1} ms",
            self.model,
            self.compute,
            self.size.0,
            self.size.1,
            self.load.as_secs_f64() * 1e3,
            self.first.as_secs_f64() * 1e3,
            self.median.as_secs_f64() * 1e3
        )
    }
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

/// Time `model` from `dirs` on `compute`: loaded once, then run `runs`
/// times (at least 2) on a `width` by `height` frame (Auto beats and the
/// voice model hear 30 seconds and ignore the size).
///
/// # Errors
///
/// Why the model did not load or run.
pub fn time_model(
    dirs: ModelDirs<'_>,
    model: AiModel,
    compute: Compute,
    (width, height): (u32, u32),
    runs: usize,
) -> Result<ModelTimes, String> {
    let runs = runs.max(2);
    let text = |error: cutlass_vision::VisionError| error.to_string();
    let dir = dirs(model);
    let frames: Vec<Vec<u8>> = (0..2).map(|at| pattern(width, height, at * 3)).collect();
    let image = |at: usize| Image {
        width,
        height,
        rgb: &frames[at % 2],
    };
    let started = Instant::now();
    let mut times = Vec::with_capacity(runs);
    let mut size = (width, height);
    let load;
    match model {
        AiModel::Enhance => {
            let enhancer = Enhancer::load(&dir, compute).map_err(text)?;
            load = started.elapsed();
            for at in 0..runs {
                let run = Instant::now();
                enhancer.enhance(&image(at)).map_err(text)?;
                times.push(run.elapsed());
            }
        }
        AiModel::Denoise => {
            let denoiser = Denoiser::load(&dir, compute).map_err(text)?;
            load = started.elapsed();
            let mut stream = denoiser
                .stream(runs, width, height, noise_for_level(1))
                .map_err(text)?;
            for _ in 0..runs {
                let run = Instant::now();
                stream
                    .next(&mut |at| Ok(frames[at % 2].clone()))
                    .map_err(text)?;
                times.push(run.elapsed());
            }
        }
        AiModel::Interpolate => {
            let interpolator = Interpolator::load(&dir, compute).map_err(text)?;
            load = started.elapsed();
            let mut last = interpolator.prepare(&image(0)).map_err(text)?;
            for at in 0..runs {
                let run = Instant::now();
                let next = interpolator.prepare(&image(at + 1)).map_err(text)?;
                interpolator.between(&last, &next, 0.5).map_err(text)?;
                times.push(run.elapsed());
                last = next;
            }
        }
        AiModel::Depth => {
            let depth = DepthModel::load(&dir, compute).map_err(text)?;
            load = started.elapsed();
            for at in 0..runs {
                let run = Instant::now();
                depth.estimate_at(&image(at), RELIGHT_SIDE).map_err(text)?;
                times.push(run.elapsed());
            }
        }
        AiModel::Voice => {
            // DeepFilterNet3 runs on the processor only.
            let denoiser = cutlass_audio::voice::Denoiser::load(&dir).map_err(|e| e.to_string())?;
            load = started.elapsed();
            let rate = cutlass_audio::voice::RATE as usize;
            let sound: Vec<f32> = (0..rate * 30)
                .map(|at| 0.3 * ((at % 97) as f32 / 97.0 - 0.5))
                .collect();
            size = (30, 0);
            for _ in 0..runs {
                let run = Instant::now();
                denoiser
                    .denoise(&sound, None, &mut |_| true)
                    .map_err(|e| e.to_string())?;
                times.push(run.elapsed());
            }
        }
        AiModel::Beats => {
            let beats = BeatModel::load(&dir, compute).map_err(text)?;
            load = started.elapsed();
            let rate = cutlass_vision::BEATS_RATE as usize;
            let sound: Vec<f32> = (0..rate * 30)
                .map(|at| if at % (rate / 2) < 200 { 0.8 } else { 0.0 })
                .collect();
            size = (30, 0);
            for _ in 0..runs {
                let run = Instant::now();
                beats.find(&sound, &mut |_| true).map_err(text)?;
                times.push(run.elapsed());
            }
        }
    }
    let first = times.remove(0);
    cutlass_vision::release_gpu_memory();
    Ok(ModelTimes {
        model,
        compute,
        size,
        load,
        first,
        median: median(times),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_model_is_an_error_and_not_a_time() {
        let nowhere = std::env::temp_dir().join("cutlass-ai-bench-none");
        let dirs = |model: AiModel| nowhere.join(model.folder());
        assert!(time_model(&dirs, AiModel::Enhance, Compute::Cpu, (64, 48), 2).is_err());
    }

    #[test]
    fn the_beat_model_is_timed_when_it_is_here() {
        let models =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files/models");
        if !AiModel::Beats.ready(&models) {
            return;
        }
        let dirs = |model: AiModel| model.dir(&models);
        let times = time_model(&dirs, AiModel::Beats, Compute::Cpu, (0, 0), 2).unwrap();
        assert_eq!(times.size, (30, 0));
        assert!(times.median > Duration::ZERO);
        assert!(times.to_string().starts_with("Beats on the Cpu"));
    }
}
