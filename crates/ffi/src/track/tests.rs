use cutlass_model::{TrackMode, TrackPath, TrackSample};
use cutlass_storage::Home;

use super::*;
use crate::tests::{Roots, Temp, fixture, still};

fn movie(duration: i64) -> crate::Probed {
    crate::Probed::Video {
        meta: cutlass_model::MetaType::Video,
        width: 16,
        height: 16,
        duration,
        has_audio: false,
    }
}

#[test]
fn a_text_over_a_video_tracks_it_in_one_step_and_stops_in_one() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let home = Home::at(temp.path.join("home")).unwrap();
    let id = host
        .import_probed(&fixture("pattern.png"), movie(3_000_000))
        .unwrap();
    let video = host.append(&id).unwrap();
    let text = host.add_text("Hi", "", Micros(0)).unwrap();

    // The video cannot follow itself; the text follows the video under it.
    assert!(host.track_target(&video, Micros(500_000)).is_err());
    assert_eq!(host.track_target(&text, Micros(500_000)).unwrap(), video);
    assert!(host.following(&text).is_none());
    let start = host.track_start(&text, Micros(500_000)).unwrap();
    assert!(start.low.0 < start.high.0 && start.low.1 < start.high.1);

    let tracking = host
        .tracking(&home, &text, Micros(500_000), start.high, start.low)
        .unwrap();
    // Nothing found: refused, and nothing changes.
    let before = host.revision();
    let empty = TrackPath {
        mode: TrackMode::Object,
        samples: Vec::new(),
    };
    assert!(host.land_tracking(&tracking, empty).is_err());
    assert_eq!(host.revision(), before);

    let sample = |time: i64| TrackSample {
        time: Micros(time),
        corners: [(-0.1, 0.1), (0.1, 0.1), (0.1, -0.1), (-0.1, -0.1)],
    };
    let path = TrackPath {
        mode: TrackMode::Object,
        samples: vec![sample(0), sample(1_000_000)],
    };
    host.land_tracking(&tracking, path.clone()).unwrap();
    let following = host.following(&text).unwrap();
    assert_eq!(following.target, video);
    // A track made before an edit does not land after it.
    assert!(host.land_tracking(&tracking, path).is_err());

    host.stop_following(&text).unwrap();
    assert!(host.following(&text).is_none());
    assert!(host.stop_following(&text).is_err());
    host.undo().unwrap();
    assert!(host.following(&text).is_some());
}

#[test]
fn a_text_over_a_photo_has_nothing_to_follow() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let id = host
        .import_probed(&fixture("pattern.png"), still(3_000_000))
        .unwrap();
    host.append(&id).unwrap();
    let text = host.add_text("Hi", "", Micros(0)).unwrap();
    assert!(host.track_target(&text, Micros(500_000)).is_err());
    assert!(host.track_start(&text, Micros(500_000)).is_err());
}

/// A second item tracked in a project gets a tracking id of its own: an
/// iPhone was refused with "the material id is already in a pool".
#[test]
fn two_items_tracked_in_one_project_each_get_their_own_tracking() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let home = Home::at(temp.path.join("home")).unwrap();
    let id = host
        .import_probed(&fixture("pattern.png"), movie(3_000_000))
        .unwrap();
    let video = host.append(&id).unwrap();
    let path = TrackPath {
        mode: TrackMode::Object,
        samples: [0, 1_000_000]
            .into_iter()
            .map(|time| TrackSample {
                time: Micros(time),
                corners: [(-0.1, 0.1), (0.1, 0.1), (0.1, -0.1), (-0.1, -0.1)],
            })
            .collect(),
    };
    for word in ["One", "Two"] {
        let text = host.add_text(word, "", Micros(0)).unwrap();
        let start = host.track_start(&text, Micros(500_000)).unwrap();
        let tracking = host
            .tracking(&home, &text, Micros(500_000), start.high, start.low)
            .unwrap();
        host.land_tracking(&tracking, path.clone()).unwrap();
        assert_eq!(host.following(&text).unwrap().target, video);
    }
}
