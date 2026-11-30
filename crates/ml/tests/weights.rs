//! The weight reader against checkpoints PyTorch wrote
//! (`tools/vision-models/scripts/weights_fixtures.py`), each with the
//! names, shapes and values it must read.

#![cfg(test)]

use std::path::{Path, PathBuf};

use cutlass_ml::MlError;
use cutlass_ml::weights::Weights;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/weights")
        .join(name)
}

/// `NAME.expect`: name, shape and values of each float tensor.
fn expected(name: &str) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let text = std::fs::read_to_string(fixture(&format!("{name}.expect"))).unwrap();
    text.lines()
        .map(|line| {
            let mut parts = line.split('\t');
            let name = parts.next().unwrap().to_owned();
            let shape = parts.next().unwrap();
            let shape = shape
                .split(',')
                .filter(|d| !d.is_empty())
                .map(|d| d.parse().unwrap())
                .collect();
            let values = parts
                .next()
                .unwrap()
                .split(' ')
                .filter(|v| !v.is_empty())
                // Each is a float32 written as a double, so exact.
                .map(|v| v.parse::<f64>().unwrap() as f32)
                .collect();
            (name, shape, values)
        })
        .collect()
}

/// Reads `file` and checks every name, shape and value against
/// `expect`, bit for bit.
fn check(file: &str, expect: &str) -> Weights {
    let weights = Weights::read(&fixture(file)).unwrap();
    let want = expected(expect);
    let mut names: Vec<_> = want.iter().map(|(name, _, _)| name.as_str()).collect();
    names.sort_unstable();
    assert_eq!(weights.names().collect::<Vec<_>>(), names, "{file}");
    for (name, shape, values) in &want {
        assert_eq!(weights.shape(name), Some(shape.as_slice()), "{file} {name}");
        let got = weights.get(name, shape).unwrap();
        let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
        let values: Vec<u32> = values.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got, values, "{file} {name}");
    }
    weights
}

#[test]
fn a_zip_state_dict_reads_and_skips_integer_buffers() {
    let weights = check("zip.pth", "zip");
    assert_eq!(weights.len(), 6);
    assert_eq!(weights.shape("0.weight"), Some(&[4, 3, 3, 3][..]));
    assert_eq!(weights.shape("1.num_batches_tracked"), None);
}

#[test]
fn a_legacy_state_dict_reads() {
    let weights = check("legacy.pth", "legacy");
    assert_eq!(weights.shape("half"), Some(&[3, 2][..]));
    assert_eq!(weights.shape("view"), Some(&[4][..]));
    assert_eq!(weights.shape("1.num_batches_tracked"), None);
}

#[test]
fn a_nested_dict_reads_under_its_key() {
    let weights = check("nested.pth", "nested").under("params");
    assert_eq!(
        weights.names().collect::<Vec<_>>(),
        ["body.0.bias", "body.0.weight"]
    );
    assert_eq!(
        weights.get("body.0.weight", &[2, 1, 3, 3]).unwrap().len(),
        18
    );
}

#[test]
fn half_bf16_double_and_views_read() {
    let weights = check("dtypes.pth", "dtypes");
    assert_eq!(weights.shape("ints"), None);
    assert_eq!(weights.shape("flags"), None);
    assert_eq!(weights.get("scalar", &[]).unwrap(), [1.5]);
}

#[test]
fn a_lightning_checkpoint_reads_past_its_objects() {
    let weights = check("lightning.pth", "lightning");
    let model = weights.under("state_dict");
    assert_eq!(
        model.names().collect::<Vec<_>>(),
        ["net.bias", "net.weight"]
    );
}

#[test]
fn a_safetensors_file_reads_and_skips_integers() {
    let weights = check("tensors.safetensors", "tensors");
    assert_eq!(weights.shape("i64"), None);
    assert_eq!(weights.shape("mask"), None);
    let bytes = std::fs::read(fixture("tensors.safetensors")).unwrap();
    assert_eq!(Weights::safetensors(&bytes).unwrap(), weights);
    assert_eq!(Weights::pytorch(&bytes), Err(MlError::File));
}

#[test]
fn a_wrong_shape_or_name_is_refused() {
    let mut weights = Weights::read(&fixture("nested.pth")).unwrap();
    assert_eq!(weights.get("params.body.0.bias", &[3]), Err(MlError::File));
    assert_eq!(
        weights.get("params.body.0.bias", &[2, 1]),
        Err(MlError::File)
    );
    assert_eq!(weights.get("body.0.bias", &[2]), Err(MlError::File));
    assert_eq!(weights.take("params.body.0.bias", &[3]), Err(MlError::File));
    let bias = weights.get("params.body.0.bias", &[2]).unwrap().to_vec();
    assert_eq!(weights.take("params.body.0.bias", &[2]).unwrap(), bias);
    assert_eq!(weights.shape("params.body.0.bias"), None);
    assert_eq!(Weights::read(&fixture("missing.pth")), Err(MlError::File));
    assert_eq!(Weights::parse(&[]), Err(MlError::File));
}

const FILES: [&str; 6] = [
    "zip.pth",
    "legacy.pth",
    "nested.pth",
    "dtypes.pth",
    "lightning.pth",
    "tensors.safetensors",
];

#[test]
fn every_cut_short_file_is_refused() {
    for file in FILES {
        let bytes = std::fs::read(fixture(file)).unwrap();
        for length in 0..bytes.len() {
            assert!(
                Weights::parse(&bytes[..length]).is_err(),
                "{file} cut at {length}"
            );
        }
    }
}

#[test]
fn every_changed_byte_reads_or_is_refused() {
    for file in FILES {
        let mut bytes = std::fs::read(fixture(file)).unwrap();
        for at in 0..bytes.len() {
            for flip in [0xff, 0x01, 0x80] {
                bytes[at] ^= flip;
                // Either answer is fine; reaching it without a panic is
                // the test.
                let _ = Weights::parse(&bytes);
                bytes[at] ^= flip;
            }
        }
    }
}

#[test]
fn a_compressed_zip_entry_is_refused() {
    let mut bytes = std::fs::read(fixture("nested.pth")).unwrap();
    // The first central directory record's method: deflate.
    let central = bytes
        .windows(4)
        .position(|w| w == [0x50, 0x4b, 0x01, 0x02])
        .unwrap();
    bytes[central + 10] = 8;
    assert_eq!(Weights::pytorch(&bytes), Err(MlError::File));
}

/// The folder beside the checkout the published checkpoints are kept
/// in; a worktree finds the same one further up.
fn local_models() -> Option<PathBuf> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .map(|dir| dir.join("local-files/models"))
        .find(|dir| dir.is_dir())
}

#[test]
#[ignore = "needs the published checkpoints in local-files"]
fn the_published_checkpoints_read() {
    let models = local_models().expect("no local-files/models");
    for file in [
        "enhance/realesr-general-x4v3.pth",
        "denoise/model_clipped_noise.pth",
        "interpolate/flownet_v4.26.pkl",
        "beats/hf/small0.ckpt",
        "beats/hf/beat_this_small.safetensors",
        "humanseg/pphumanseg-lite.safetensors",
        "matting/birefnet_lite.safetensors",
        "relight/depth_anything_v2_small.safetensors",
    ] {
        let path = models.join(file);
        let started = std::time::Instant::now();
        let weights = Weights::read(&path).unwrap_or_else(|e| panic!("{file}: {e}"));
        let elapsed = started.elapsed();
        let (mut count, mut sum) = (0_usize, 0.0_f64);
        let mut tops = std::collections::BTreeSet::new();
        for name in weights.names() {
            let values = weights.get(name, weights.shape(name).unwrap()).unwrap();
            count += values.len();
            sum += values.iter().map(|&v| f64::from(v)).sum::<f64>();
            tops.insert(name.split('.').next().unwrap());
        }
        println!(
            "{file}: {} tensors, {count} values summing to {sum:.6}, in {elapsed:.0?}; first parts {tops:?}",
            weights.len(),
        );
        for name in weights.names().take(6) {
            println!("    {name} {:?}", weights.shape(name).unwrap());
        }
        assert!(!weights.is_empty(), "{file}");
    }
}
