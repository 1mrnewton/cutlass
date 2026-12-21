use std::collections::HashSet;
use std::path::{Path, PathBuf};

use cutlass_decode::{BitDepth, CodecId, CodecParams, ColorType, Decoder, Packet, StillImage};
use cutlass_encode::{Encoder, PictureInput};
use cutlass_png::{PngDecoder, PngEncoder};

use super::*;

const GROUPS: [&str; 7] = [
    "Gradients",
    "Patterns",
    "Textures",
    "Shapes",
    "Nature",
    "Holiday",
    "Characters",
];

fn preset(name: &str) -> &'static Preset {
    presets()
        .iter()
        .find(|p| p.name == name)
        .unwrap_or_else(|| panic!("no preset {name}"))
}

fn slug(name: &str) -> String {
    name.to_lowercase().replace(' ', "-")
}

#[test]
fn presets_parse() {
    let all = presets();
    assert_eq!(all.len(), 53);
    let names: HashSet<&str> = all.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names.len(), all.len(), "names are unique");
    for group in GROUPS {
        assert!(all.iter().any(|p| p.group == group), "{group} is empty");
    }
    // Groups come in picker order, each in one run.
    let mut order: Vec<&str> = all.iter().map(|p| p.group.as_str()).collect();
    order.dedup();
    assert_eq!(order, GROUPS);
    for p in all {
        assert_eq!(p.pattern.name, p.name);
        assert!(p.pattern.kind <= 16 && p.pattern.kind != 17);
        assert!(!p.pattern.colors.is_empty() && p.pattern.colors.len() <= 6);
        assert_eq!(p.pattern.seed, 1.0);
    }
}

#[test]
fn bad_json_gives_no_presets() {
    assert!(parse_presets("not json").is_empty());
    assert!(parse_presets("[{\"name\": 1}]").is_empty());
}

#[test]
fn every_preset_draws_and_is_not_flat() {
    for p in presets() {
        let px = draw(&p.pattern, 32, 24);
        assert_eq!(px.len(), 32 * 24 * 4, "{}", p.name);
        assert!(
            px.as_chunks::<4>().0.iter().all(|c| c[3] == 255),
            "{} is opaque",
            p.name
        );
        let first = &px[..3];
        assert!(
            px.as_chunks::<4>().0.iter().any(|c| &c[..3] != first),
            "{} draws more than one colour",
            p.name
        );
    }
}

#[test]
fn sizes() {
    let p = &preset("Aurora").pattern;
    assert!(draw(p, 0, 10).is_empty());
    assert!(draw(p, 10, 0).is_empty());
    assert_eq!(draw(p, 1, 1).len(), 4);
    assert_eq!(draw(p, 7, 3).len(), 7 * 3 * 4);
    assert_eq!(draw(p, 3, 200).len(), 3 * 200 * 4);
}

#[test]
fn unknown_kind_draws_colour_zero() {
    let p = CanvasPattern {
        kind: 99,
        colors: vec!["#336699".into(), "#FFFFFF".into()],
        ..CanvasPattern::default()
    };
    let px = draw(&p, 4, 4);
    assert!(
        px.as_chunks::<4>()
            .0
            .iter()
            .all(|c| *c == [0x33, 0x66, 0x99, 255])
    );
    let none = CanvasPattern {
        kind: 99,
        ..CanvasPattern::default()
    };
    assert!(
        draw(&none, 4, 4)
            .as_chunks::<4>()
            .0
            .iter()
            .all(|c| *c == [0, 0, 0, 255])
    );
    let bad = CanvasPattern {
        kind: 99,
        colors: vec!["#12345".into()],
        ..CanvasPattern::default()
    };
    assert!(
        draw(&bad, 2, 2)
            .as_chunks::<4>()
            .0
            .iter()
            .all(|c| *c == [0, 0, 0, 255])
    );
}

#[test]
fn odd_recipes_do_not_panic() {
    // Every kind with no colours, zero numbers and wild numbers.
    for kind in 0..=18 {
        for (a, b) in [
            ([0.0; 4], [0.0; 2]),
            ([1e9, -1e9, 1e9, f64::NAN], [f64::INFINITY, -3.0]),
            ([-0.5, 5.0, -2.0, 1.0], [7.0, 1.0]),
        ] {
            let p = CanvasPattern {
                kind,
                a,
                b,
                grain: 0.5,
                seed: -12.5,
                ..CanvasPattern::default()
            };
            assert_eq!(draw(&p, 9, 5).len(), 9 * 5 * 4);
        }
    }
    let many = CanvasPattern {
        kind: 13,
        colors: vec!["#FF0000".into(); 9],
        a: [0.2, 0.0, 0.03, 1.0],
        b: [5.0, 1.0],
        ..CanvasPattern::default()
    };
    assert_eq!(draw(&many, 8, 8).len(), 8 * 8 * 4);
}

#[test]
fn same_recipe_same_picture() {
    for name in ["Confetti", "Peekaboo", "String lights", "Ruby bokeh"] {
        let p = &preset(name).pattern;
        assert_eq!(draw(p, 61, 47), draw(p, 61, 47), "{name}");
    }
}

#[test]
fn seed_changes_the_picture() {
    let p = preset("Confetti").pattern.clone();
    let other = CanvasPattern {
        seed: 4.7,
        ..p.clone()
    };
    assert_ne!(draw(&p, 64, 64), draw(&other, 64, 64));
}

// MARK: Golden pictures

const GOLDEN_SIDE: u32 = 48;

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden")
}

fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) {
    let samples = rgba.iter().map(|&b| u16::from(b)).collect();
    let image = StillImage::from_samples(width, height, ColorType::Rgba, BitDepth::Eight, samples);
    let mut encoder =
        PngEncoder::open(&CodecParams::video(CodecId::Png, width, height)).expect("png encoder");
    let packets = encoder
        .push_picture(&PictureInput { image })
        .expect("png encode");
    let bytes: Vec<u8> = packets.into_iter().flat_map(|p| p.data).collect();
    std::fs::write(path, bytes).expect("write png");
}

fn read_png(path: &Path) -> (u32, u32, Vec<u8>) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut decoder =
        PngDecoder::open(&CodecParams::video(CodecId::Png, 1, 1)).expect("png decoder");
    let outputs = decoder
        .decode_picture(&Packet::video(bytes, 0, 0, 0, true))
        .expect("png decode");
    let image = &outputs[0].image;
    assert_eq!(image.color, ColorType::Rgba, "{}", path.display());
    assert_eq!(image.depth, BitDepth::Eight, "{}", path.display());
    let rgba = image.samples.iter().map(|&v| v as u8).collect();
    (image.width, image.height, rgba)
}

/// Mean absolute difference per channel (RGB), and the share of pixels
/// where some channel is off by more than `far`.
fn compare(a: &[u8], b: &[u8], far: u8) -> (f64, f64) {
    let mut sum = 0u64;
    let mut off = 0usize;
    let pixels = a.len() / 4;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
        let mut worst = 0;
        for i in 0..3 {
            let d = pa[i].abs_diff(pb[i]);
            sum += u64::from(d);
            worst = worst.max(d);
        }
        if worst > far {
            off += 1;
        }
    }
    (sum as f64 / (pixels * 3) as f64, off as f64 / pixels as f64)
}

/// Draws every preset small and compares it with the picture kept in
/// `tests/golden`. `CUTLASS_BLESS=1` writes them anew. The tolerance allows
/// for sin, pow and exp differing a little between processors.
#[test]
fn golden_pictures() {
    let bless = std::env::var("CUTLASS_BLESS").is_ok_and(|v| v == "1");
    let dir = golden_dir();
    if bless {
        std::fs::create_dir_all(&dir).expect("golden folder");
    }
    let mut failures = Vec::new();
    for p in presets() {
        let side = GOLDEN_SIDE;
        let px = draw(&p.pattern, side, side);
        let path = dir.join(format!("{}.png", slug(&p.name)));
        if bless {
            write_png(&path, side, side, &px);
            continue;
        }
        let (w, h, want) = read_png(&path);
        assert_eq!((w, h), (side, side), "{}", p.name);
        let (mean, far) = compare(&px, &want, 24);
        if mean > 1.5 || far > 0.02 {
            failures.push(format!(
                "{}: mean {mean:.2}, far {:.1}%",
                p.name,
                far * 100.0
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "golden pictures differ:\n{}",
        failures.join("\n")
    );
}
