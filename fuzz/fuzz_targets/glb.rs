//! The GLB reader. A file as it is, or, when the bytes do not start as one,
//! a scene description and a buffer with a line of 0xff bytes between them,
//! put into a container whose lengths are right, so that the fuzzer spends
//! its time past the first check.
//!
//! A model that is read is posed: every number of every moment is finite.
//! Bytes that start as text are also packed as a `.gltf` whose folder is not
//! there, and what comes out opens as a GLB.
//!
//! The caps are the shipped ones but for those that only cost time, so one
//! input stays fast.

#![no_main]

use std::path::Path;

use cutlass_glb::limits::Limits;
use cutlass_glb::testing::container;
use cutlass_glb::{GlbError, Model, Play, pack_text};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let limits = Limits {
        triangles: 20_000,
        vertices: 40_000,
        image_edge_read: 512,
        image_edge_kept: 16,
        ..Limits::default()
    };
    let wrapped;
    let bytes = if data.starts_with(b"glTF") {
        data
    } else {
        let split = data.windows(4).position(|four| four == [0xff; 4]);
        let (json, bin) = match split {
            Some(at) => (&data[..at], Some(&data[at + 4..])),
            None => (data, None),
        };
        wrapped = container(2, json, bin);
        &wrapped
    };
    if data.starts_with(b"{") {
        let text = data.split(|byte| *byte == 0xff).next().unwrap_or(data);
        if let Ok(packed) = pack_text(text.to_vec(), Path::new("/no/such/folder"), &limits) {
            let read = Model::parse_within(&packed, &limits);
            assert!(!matches!(read, Err(GlbError::NotGlb | GlbError::Json(_))));
        }
    }
    if let Ok(model) = Model::parse_within(bytes, &limits) {
        assert!(!model.draws.is_empty() && model.triangles_drawn() > 0);
        for part in model.meshes.iter().flat_map(|mesh| &mesh.primitives) {
            let count = part.positions.len();
            assert!(part.indices.iter().all(|corner| (*corner as usize) < count));
            assert_eq!(part.normals.len(), count);
            assert!(
                part.tangents
                    .as_ref()
                    .is_none_or(|list| list.len() == count)
            );
        }
        // A few of them: a file may hold many, each as long as the last.
        let plays = (0..model.animations.len().min(4)).map(Play::Number);
        for play in plays.chain([Play::Still]) {
            for (seconds, looped) in [
                (-0.1, true),
                (0.0, false),
                (0.4, false),
                (1.0, true),
                (1e9, false),
            ] {
                let pose = model.pose(seconds, play, looped);
                assert_eq!(pose.nodes.len(), model.nodes.len());
                assert_eq!(pose.draws.len(), model.draws.len());
                let numbers = pose.nodes.iter().chain(&pose.joints).flatten();
                assert!(
                    numbers
                        .chain(&pose.weights)
                        .all(|number| number.is_finite())
                );
                for (low, high) in pose.bounds.min.iter().zip(pose.bounds.max) {
                    assert!(low.is_finite() && high.is_finite() && *low <= high);
                }
            }
        }
    }
});
