//! A 3D model clip where the editor treats other clips as footage.

#![cfg(test)]

use cutlass_editor::{
    Panel, Pointer, SyncMiss, TimelineScale, TrimGesture, panel_of, skin_sliders, slip_window,
    stable_level, sync_plan, trim_gesture,
};
use cutlass_model::{
    Draft, MaterialVideo, Medium, Micros, Segment, SegmentId, SlotTakes, TimeRange,
};
use cutlass_session::TrimEdge;

/// The first 2 s of the 5 s file at `path` on the main row.
fn showing(path: &str) -> Draft {
    let mut draft = Draft::empty("D");
    draft.config.maintrack_adsorb = false;
    draft.materials.videos.push(MaterialVideo {
        kind: "video".to_owned(),
        path: path.to_owned(),
        width: 100,
        height: 100,
        duration: Micros(5_000_000),
        ..MaterialVideo::new("m")
    });
    let mut clip = Segment::new("clip", "m", TimeRange::new(0, 2_000_000));
    clip.source_range = Some(TimeRange::new(0, 2_000_000));
    draft.tracks[0].segments.push(clip);
    draft
}

fn pulled_to(draft: &Draft, seconds: i64) -> i64 {
    let scale = TimelineScale {
        lane_height: 20.0,
        pixel_size: 0.0001,
        empty_lanes: false,
    };
    trim_gesture(
        draft,
        &TrimGesture {
            segment_id: "clip".into(),
            edge: TrimEdge::End,
            pointer: Pointer {
                x: seconds as f64 * 100.0,
                y: 8.0,
            },
            scale,
            playhead: Micros(0),
            snap_threshold: Micros(0),
        },
    )
    .unwrap()
    .time
    .0
}

#[test]
fn the_edge_of_a_model_is_pulled_past_its_file_and_a_films_is_not() {
    assert_eq!(pulled_to(&showing("car.glb"), 60), 60_000_000);
    assert_eq!(pulled_to(&showing("film.mp4"), 60), 5_000_000);
}

#[test]
fn a_model_offers_no_tool_that_reads_frames() {
    let clip = SegmentId::new("clip");
    let (model, film) = (showing("car.glb"), showing("film.mp4"));
    let panel = |draft: &Draft| panel_of(draft, &draft.tracks[0], &draft.tracks[0].segments[0]);
    assert_eq!(panel(&model), Panel::Main { still: true });
    assert_eq!(panel(&film), Panel::Main { still: false });
    assert!(slip_window(&model, &clip).is_none() && slip_window(&film, &clip).is_some());
    assert!(stable_level(&model, &clip).is_none() && stable_level(&film, &clip).is_some());
    let time = Micros(0);
    assert!(skin_sliders(&model, &clip, time).is_none());
    assert!(skin_sliders(&film, &clip, time).is_some());
    let two = [clip.clone(), clip];
    assert!(matches!(sync_plan(&model, &two), Err(SyncMiss::TooFew)));
}

#[test]
fn no_slot_takes_a_model() {
    let draft = showing("car.glb");
    let medium = Medium::of(&draft.materials.videos[0]);
    assert_eq!(medium, Medium::Model);
    for takes in [
        SlotTakes::Either,
        SlotTakes::Video,
        SlotTakes::Photo,
        SlotTakes::Sticker,
    ] {
        assert!(!takes.accepts(medium));
    }
}
