//! Writes the small files the `glb` fuzz target starts from into the folder
//! named on the command line. `fuzz/seeds.py` runs it.

use std::error::Error;
use std::path::PathBuf;

use cutlass_glb::testing::{cube, everything, triangle};
use serde_json::json;

fn main() -> Result<(), Box<dyn Error>> {
    let folder = PathBuf::from(std::env::args_os().nth(1).ok_or("name a folder")?);
    std::fs::create_dir_all(&folder)?;
    let metal = json!({"pbrMetallicRoughness": {"metallicFactor": 1.0, "roughnessFactor": 0.2}});
    for (name, glb) in [
        ("triangle", triangle()),
        ("cube", cube(metal)),
        ("everything", everything()?),
    ] {
        std::fs::write(folder.join(name), glb.bytes())?;
    }
    Ok(())
}
