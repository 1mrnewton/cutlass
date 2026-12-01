use std::path::{Path, PathBuf};

use super::*;

/// Set in a tagged run, the tests that need the real weights fail when
/// they are missing instead of skipping.
const REQUIRE: &str = "CUTLASS_REQUIRE_INPAINT_MODEL";

fn local_models() -> PathBuf {
    crate::matte_frame::real::models("inpaint")
}

/// The fill model from the local models, or `None` when it was not
/// fetched.
fn model() -> Option<Inpainter> {
    let dir = local_models();
    if !dir.join(INPAINT_WEIGHTS).is_file() {
        assert!(
            std::env::var_os(REQUIRE).is_none(),
            "{REQUIRE} is set and {} is missing",
            dir.join(INPAINT_WEIGHTS).display()
        );
        return None;
    }
    Some(Inpainter::load(&dir, Compute::Cpu).unwrap())
}

#[test]
fn a_fill_changes_only_the_hole_and_its_edge() {
    let Some(model) = model() else {
        return;
    };
    let (w, h) = (700_usize, 600_usize);
    let rgb: Vec<u8> = (0..w * h)
        .flat_map(|at| {
            let (x, y) = (at % w, at / w);
            [(x / 8 % 2 * 200) as u8, 90, (y / 8 % 2 * 200) as u8]
        })
        .collect();
    let mut hole = vec![0u8; w * h];
    for y in 300..360 {
        for x in 500..580 {
            hole[y * w + x] = 255;
        }
    }
    let mut marked = rgb.clone();
    for (at, value) in hole.iter().enumerate() {
        if *value > 0 {
            marked[at * 3..at * 3 + 3].copy_from_slice(&[255, 0, 255]);
        }
    }
    let image = Image {
        width: w as u32,
        height: h as u32,
        rgb: &marked,
    };
    let filled = model.fill(&image, &hole).unwrap();
    // Far from the hole nothing moves; inside it the magenta is gone.
    for y in 0..h {
        for x in 0..w {
            let at = (y * w + x) * 3;
            let near = (497..583).contains(&x) && (297..363).contains(&y);
            if !near {
                assert_eq!(&filled[at..at + 3], &marked[at..at + 3], "{x},{y}");
            }
        }
    }
    let at = (330 * w + 540) * 3;
    assert_ne!(&filled[at..at + 3], &[255, 0, 255]);
}

#[test]
fn no_hole_leaves_the_picture() {
    let Some(model) = model() else {
        return;
    };
    let rgb = vec![7u8; 30 * 20 * 3];
    let image = Image {
        width: 30,
        height: 20,
        rgb: &rgb,
    };
    assert_eq!(model.fill(&image, &[0; 600]).unwrap(), rgb);
}

#[test]
fn the_network_sees_the_crop_at_most_512_long_in_eights() {
    let crop = |side_w, side_h| Crop {
        left: 0,
        top: 0,
        side_w,
        side_h,
    };
    assert_eq!(network_size(crop(512, 512)), (512, 512));
    assert_eq!(network_size(crop(576, 956)), (312, 512));
    assert_eq!(network_size(crop(100, 60)), (104, 64));
    assert_eq!(network_size(crop(3, 2)), (8, 8));
}

/// A zip of `entries` (name, data, deflated) as a zip writer lays it out.
fn zip(entries: &[(&str, &[u8], bool)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    for (name, data, deflate) in entries {
        let packed = if *deflate {
            let wrapped = cutlass_png_deflate(data);
            wrapped[2..wrapped.len() - 4].to_vec()
        } else {
            data.to_vec()
        };
        let method: u16 = if *deflate { 8 } else { 0 };
        let local = out.len() as u32;
        out.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04, 20, 0, 0, 0]);
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&[0; 8]);
        out.extend_from_slice(&(packed.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&packed);
        central.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02, 20, 0, 20, 0, 0, 0]);
        central.extend_from_slice(&method.to_le_bytes());
        central.extend_from_slice(&[0; 8]);
        central.extend_from_slice(&(packed.len() as u32).to_le_bytes());
        central.extend_from_slice(&(data.len() as u32).to_le_bytes());
        central.extend_from_slice(&(name.len() as u16).to_le_bytes());
        central.extend_from_slice(&[0; 12]);
        central.extend_from_slice(&local.to_le_bytes());
        central.extend_from_slice(name.as_bytes());
    }
    let start = out.len() as u32;
    out.extend_from_slice(&central);
    out.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06, 0, 0, 0, 0]);
    let count = entries.len() as u16;
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&(central.len() as u32).to_le_bytes());
    out.extend_from_slice(&start.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    out
}

/// zlib-wrapped deflate of `data`, through the PNG encoder's own stream:
/// an image one row tall whose row is `data`.
fn cutlass_png_deflate(data: &[u8]) -> Vec<u8> {
    // Stored blocks are deflate too: one block per 65535 bytes.
    let mut out = vec![0x78, 0x01];
    let chunks: Vec<&[u8]> = data.chunks(65_535).collect();
    for (i, chunk) in chunks.iter().enumerate() {
        out.push(u8::from(i + 1 == chunks.len()));
        let len = chunk.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out.extend_from_slice(&[0; 4]);
    out
}

#[test]
fn a_zip_entry_is_found_stored_or_deflated() {
    let text: Vec<u8> = (0..70_000_u32).map(|i| (i % 251) as u8).collect();
    let bytes = zip(&[("a.txt", b"first", false), (CHECKPOINT, &text, true)]);
    assert_eq!(zip_entry(&bytes, CHECKPOINT, 1 << 20).unwrap(), text);
    assert_eq!(zip_entry(&bytes, "a.txt", 10).unwrap(), b"first");
    assert_eq!(zip_entry(&bytes, "missing", 10), None);
    assert_eq!(zip_entry(&bytes, CHECKPOINT, 1000), None);
    assert_eq!(
        zip_entry(&bytes[..bytes.len() - 30], CHECKPOINT, 1 << 20),
        None
    );
}

#[test]
fn a_zip_without_the_checkpoint_is_refused_and_kept() {
    let dir = std::env::temp_dir().join(format!("cutlass-inpaint-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join(INPAINT_SOURCE);
    std::fs::write(&file, zip(&[("other", b"x", false)])).unwrap();
    assert!(prepare_inpaint(&file, &dir).is_err());
    assert!(file.is_file());
    assert!(!dir.join(INPAINT_WEIGHTS).exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Writes the fill model from the authors' zip beside the repository
/// (`local-files/models/lama-src/big-lama.zip`, kept) into the local
/// models' inpaint folder. Run by hand once after fetching.
#[test]
#[ignore = "reads the 381 MB zip"]
fn prepare_the_local_model() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../local-files/models/lama-src")
        .join(INPAINT_SOURCE);
    let dir = local_models();
    std::fs::create_dir_all(&dir).unwrap();
    let copy = dir.join(INPAINT_SOURCE);
    std::fs::copy(&source, &copy).unwrap();
    prepare_inpaint(&copy, &dir).unwrap();
    assert!(!copy.exists());
    assert!(dir.join(INPAINT_WEIGHTS).is_file());
}

#[test]
fn the_crop_stays_inside_the_picture() {
    let (w, h) = (1920, 1080);
    let mut hole = vec![0u8; w * h];
    hole[5 * w + 1910] = 255;
    let crop = crop_around(&hole, w, h).unwrap();
    assert_eq!(
        crop,
        Crop {
            left: w - 512,
            top: 0,
            side_w: 512,
            side_h: 512
        }
    );
    let mut wide = vec![0u8; w * h];
    for x in 100..1800 {
        wide[500 * w + x] = 200;
    }
    let crop = crop_around(&wide, w, h).unwrap();
    assert_eq!((crop.side_w, crop.side_h), (w, h));
    assert_eq!((crop.left, crop.top), (0, 0));
    assert!(crop_around(&vec![127u8; w * h], w, h).is_none());
}

/// How long the fill model takes on the GPU at a few sizes, each run a
/// few times after a first that warms it up. Run by hand.
#[test]
#[ignore = "times the real model"]
fn time_the_model() {
    if !crate::gpu_available() {
        return;
    }
    let dir = local_models();
    let model = Inpainter::load(&dir, Compute::Gpu).unwrap();
    for (h, w) in [(512, 312), (512, 512), (384, 232), (256, 160)] {
        let input: Vec<f32> = (0..h * w * 4).map(|i| (i % 97) as f32 / 97.0).collect();
        model.run(&input, h, w).unwrap();
        let started = std::time::Instant::now();
        let runs = 5;
        for _ in 0..runs {
            model.run(&input, h, w).unwrap();
        }
        eprintln!("{w}x{h}: {:.1?} a run", started.elapsed() / runs);
    }
}
