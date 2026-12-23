//! One small edit on a row of very many clips.

use std::time::{Duration, Instant};

use cutlass_model::{
    Draft, LinkageSettings, MaterialId, MaterialTransition, Micros, Segment, TimeRange,
};

use super::{apply_all, test_draft};
use crate::request::Request;

/// `count` clips end to end on the main row, each with the blend `cross`.
fn row(count: i64) -> Draft {
    let mut draft = test_draft("D");
    draft.materials.transitions.push(MaterialTransition {
        id: MaterialId::new("cross"),
        duration: Micros(400),
        is_overlap: true,
        ..MaterialTransition::default()
    });
    draft.tracks[0].segments = (0..count)
        .map(|at| {
            let mut clip = Segment::new(format!("c{at}"), "m", TimeRange::new(at * 1_000, 1_000));
            clip.extra_material_refs.push(MaterialId::new("cross"));
            clip
        })
        .collect();
    draft
}

#[test]
fn a_small_edit_does_not_hold_every_clip_against_every_other() {
    let mut draft = row(60_000);
    // One gap, so every clip after it is packed along too.
    for clip in draft.tracks[0].segments.iter_mut().skip(1) {
        clip.target.start.0 += 500;
    }
    let started = Instant::now();
    apply_all(
        &mut draft,
        &[Request::SetProjectName {
            name: "named".to_owned(),
        }],
        &LinkageSettings::default(),
        0,
    )
    .unwrap();
    let took = started.elapsed();
    assert_eq!(draft.tracks[0].segments[59_999].target.start.0, 59_999_000);
    assert_eq!(super::transition::on_cuts(&draft).len(), 59_999);
    assert!(took < Duration::from_secs(15), "{took:?}");
}
