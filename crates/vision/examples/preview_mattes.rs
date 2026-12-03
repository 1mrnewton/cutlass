//! Finds the subject of each preview scene a body effect card is shown
//! over, with Auto removal's model, and writes its matte beside the scene
//! as `NAME.matte`: one byte a pixel, row by row, at the scene's size.
//!
//! ```text
//! cargo run --release -p cutlass-vision --example preview_mattes -- MODEL_DIR OUT_DIR
//! ```
//!
//! `MODEL_DIR` holds `birefnet_lite.safetensors` as published (see
//! `tools/vision-models/scripts/fetch_matting.sh`);
//! `OUT_DIR` is `crates/effects/previews`.

use std::path::Path;
use std::process::ExitCode;

use cutlass_effects::{SUBJECT_SCENES, preview_scene};
use cutlass_vision::{Compute, Image, MATTING_SIDE, Matter, Matting};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [models, out] = args.as_slice() else {
        return say("usage: preview_mattes MODEL_DIR OUT_DIR", ExitCode::FAILURE);
    };
    let mut model = match Matting::load_at(Path::new(models), Compute::Gpu, MATTING_SIDE) {
        Ok(model) => model,
        Err(error) => return say(&error.to_string(), ExitCode::FAILURE),
    };
    for name in SUBJECT_SCENES {
        let Some(scene) = preview_scene(name) else {
            return say(&format!("no scene {name}"), ExitCode::FAILURE);
        };
        let rgb: Vec<u8> = scene
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|[r, g, b, _]| [*r, *g, *b])
            .collect();
        let image = Image {
            width: scene.width,
            height: scene.height,
            rgb: &rgb,
        };
        let matte = match model.matte(&image) {
            Ok(matte) => matte,
            Err(error) => return say(&format!("{name}: {error}"), ExitCode::FAILURE),
        };
        let to = Path::new(out).join(format!("{name}.matte"));
        if let Err(error) = std::fs::write(&to, &matte.alpha) {
            return say(&format!("{}: {error}", to.display()), ExitCode::FAILURE);
        }
        let _ = say(&format!("wrote {}", to.display()), ExitCode::SUCCESS);
    }
    ExitCode::SUCCESS
}

/// A standalone tool with no logger; the message is its output.
fn say(message: &str, code: ExitCode) -> ExitCode {
    let _ = std::io::Write::write_all(&mut std::io::stderr(), format!("{message}\n").as_bytes());
    code
}
