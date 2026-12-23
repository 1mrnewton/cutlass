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
        // The same in the target's second form, which is easier to change.
        let mut json = glb.json.clone();
        json["buffers"] = json!([{"byteLength": glb.bin.len()}]);
        let mut open = json.to_string().into_bytes();
        open.extend([0xff; 4]);
        open.extend(&glb.bin);
        std::fs::write(folder.join(format!("{name}-open")), open)?;
        // And as a `.gltf` with its buffer written into it.
        json["buffers"][0]["uri"] = json!(data_uri(&glb.bin));
        std::fs::write(folder.join(format!("{name}-gltf")), json.to_string())?;
    }
    Ok(())
}

fn data_uri(bytes: &[u8]) -> String {
    const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = "data:;base64,".to_owned();
    for group in bytes.chunks(3) {
        let bits = group
            .iter()
            .fold(0_u32, |bits, byte| bits << 8 | u32::from(*byte));
        let bits = bits << (8 * (3 - group.len()));
        for at in 0..=group.len() {
            let letter = LETTERS[(bits >> (18 - 6 * at) & 63) as usize];
            out.push(char::from(letter));
        }
    }
    out
}
