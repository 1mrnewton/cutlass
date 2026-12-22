//! The GLB reader. A file as it is, or, when the bytes do not start as one,
//! a scene description and a buffer with a line of 0xff bytes between them,
//! put into a container whose lengths are right, so that the fuzzer spends
//! its time past the first check.
//!
//! The caps are the shipped ones but for those that only cost time, so one
//! input stays fast.

#![no_main]

use cutlass_glb::Model;
use cutlass_glb::limits::Limits;
use cutlass_glb::testing::container;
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
    if let Ok(model) = Model::parse_within(bytes, &limits) {
        assert!(!model.draws.is_empty() && model.triangles_drawn() > 0);
        for part in model.meshes.iter().flat_map(|mesh| &mesh.primitives) {
            let count = part.positions.len();
            assert!(part.indices.iter().all(|corner| (*corner as usize) < count));
            assert_eq!(part.normals.len(), count);
            assert!(part.tangents.as_ref().is_none_or(|list| list.len() == count));
        }
    }
});
