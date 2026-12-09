//! Rules every WGSL file in the workspace keeps, for GPU drivers we cannot
//! test on.
//!
//! No function takes a texture or sampler as an argument. Mali's Vulkan
//! shader compiler (Pixel 6 Pro, `spir2lir::image_addr_is_yuv`) crashed the
//! whole app while building a pipeline whose shader passed a texture to a
//! helper; a driver crash cannot be caught. Helpers read the global binding
//! instead.

use std::path::{Path, PathBuf};

fn wgsl_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        if path.is_dir() {
            if name != "target" && name != "node_modules" && name != ".git" {
                wgsl_files(&path, out);
            }
        } else if path.extension().is_some_and(|e| e == "wgsl") {
            out.push(path);
        }
    }
}

/// The parameter lists of every `fn` in `source`, comments taken out.
fn parameter_lists(source: &str) -> Vec<(String, String)> {
    let code: String = source
        .lines()
        .map(|line| line.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");
    let mut lists = Vec::new();
    let mut rest = code.as_str();
    while let Some(at) = rest.find("fn ") {
        let before_ok = at == 0
            || !rest[..at]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric() || c == '_');
        rest = &rest[at + 3..];
        if !before_ok {
            continue;
        }
        let (Some(open), Some(close)) = (rest.find('('), rest.find(')')) else {
            break;
        };
        if open < close {
            lists.push((
                rest[..open].trim().to_owned(),
                rest[open + 1..close].to_owned(),
            ));
        }
    }
    lists
}

#[test]
fn no_shader_function_takes_a_texture_or_sampler() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut files = Vec::new();
    wgsl_files(&crates, &mut files);
    assert!(files.len() > 50, "found only {} WGSL files", files.len());
    let mut bad = Vec::new();
    for file in &files {
        let source = std::fs::read_to_string(file).unwrap();
        for (name, params) in parameter_lists(&source) {
            if params.contains("texture_") || params.contains("sampler") {
                bad.push(format!("{}: fn {name}({})", file.display(), params.trim()));
            }
        }
    }
    assert!(
        bad.is_empty(),
        "shader functions take textures or samplers as arguments (read the global binding instead):\n{}",
        bad.join("\n")
    );
}

#[test]
fn the_rule_sees_a_texture_argument() {
    let lists = parameter_lists(
        "// fn note(t: texture_2d<f32>)\nfn helper(\n    t: texture_2d<f32>,\n    uv: vec2<f32>,\n) -> f32 { return 0.0; }",
    );
    assert_eq!(lists.len(), 1);
    assert!(lists[0].1.contains("texture_2d"));
}
