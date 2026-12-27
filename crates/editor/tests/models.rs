//! A 3D model clip where the editor treats other clips as footage.

#![cfg(test)]

use cutlass_editor::{
    MapItem, MapView, ModelBody, NoText, Panel, Pointer, StageAlign, SyncMiss, TextSizes,
    TimelineScale, TrimGesture, panel_of, scene_map, skin_sliders, slip_window, stable_level,
    stage_align, stage_box, stage_gesture, stage_pick, sync_plan, trim_gesture,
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
    assert_eq!(panel(&model), Panel::Model { main: true });
    assert_eq!(panel(&model).title(), "3D model");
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

/// A cube as wide, tall and deep as a model may be on its card, in the
/// middle of the canvas.
fn stood(edit: impl FnOnce(&mut Segment)) -> Draft {
    let mut draft = showing("car.glb");
    (
        draft.canvas_config.width,
        draft.canvas_config.height,
        draft.materials.videos[0].width,
        draft.materials.videos[0].height,
    ) = (1000, 1000, 500, 500);
    let segment = &mut draft.tracks[0].segments[0];
    segment.uniform_scale.value = 0.5;
    edit(segment);
    draft
}

/// The least and greatest corner of what is drawn round the clip.
fn drawn(draft: &Draft, sizes: &dyn TextSizes) -> [(f64, f64); 2] {
    let stage = stage_box(draft, &"clip".into(), Micros(0), sizes).expect("a box");
    let far = f64::INFINITY;
    stage
        .outline()
        .iter()
        .fold([(far, far), (-far, -far)], |[low, high], p| {
            [
                (low.0.min(p.0), low.1.min(p.1)),
                (high.0.max(p.0), high.1.max(p.1)),
            ]
        })
}

#[test]
fn a_model_turned_side_on_keeps_a_box_that_can_be_held() {
    // The front of a 400 wide cube, half that before the canvas plane.
    let front = drawn(&stood(|_| {}), &NoText);
    assert!(front[0].0 < 300.0 && front[1].0 > 700.0, "{front:?}");
    let side = stood(|clip| clip.clip.space.rotation_y = 90.0);
    let turned = drawn(&side, &NoText);
    for (a, b) in front.iter().zip(&turned) {
        assert!((a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6);
    }
    // A press well off the middle, where a card on edge has nothing.
    let pick = |x| stage_pick(&side, Micros(0), (x, 400.0), &NoText);
    assert!(pick(320.0).is_some() && pick(680.0).is_some());
    assert!(pick(250.0).is_none());
    let stage = stage_box(&side, &"clip".into(), Micros(0), &NoText).unwrap();
    assert!(stage.shown_corners().is_some());
    // Pulled twice as far from the middle it is twice as large.
    let pinch = stage.pinch((600.0, 500.0), (700.0, 500.0));
    assert!((pinch - 2.0).abs() < 1e-9, "{pinch}");
}

#[test]
fn a_models_box_is_what_its_host_says_it_fills() {
    struct Wide;
    impl TextSizes for Wide {
        fn text_size(&self, _: &Segment, _: Micros) -> Option<(f64, f64)> {
            None
        }
        fn model_body(&self, _: &Segment, _: Micros) -> Option<ModelBody> {
            Some(ModelBody {
                low: [-0.4, -0.1, 0.0],
                high: [0.2, 0.1, 0.0],
            })
        }
    }
    let [low, high] = drawn(&stood(|_| {}), &Wide);
    let near = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).abs() + (a.1 - b.1).abs() < 1e-6;
    assert!(near(low, (300.0, 450.0)) && near(high, (600.0, 550.0)));
    // Flipped, its long side is on the right.
    let [low, high] = drawn(&stood(|clip| clip.clip.flip.horizontal = true), &Wide);
    assert!(near(low, (400.0, 450.0)) && near(high, (700.0, 550.0)));
}

#[test]
fn seen_from_behind_a_model_spins_the_way_the_pointer_goes() {
    let turned = |angle| {
        let draft = stood(|clip| clip.clip.space.rotation_y = angle);
        let stage = stage_box(&draft, &"clip".into(), Micros(0), &NoText).unwrap();
        stage.twist((500.0, 300.0), (700.0, 500.0))
    };
    assert!((turned(0.0) - 90.0).abs() < 1e-6);
    assert!((turned(180.0) + 90.0).abs() < 1e-6);
}

#[test]
fn a_models_drawn_edge_meets_the_canvas_edge() {
    let draft = stood(|clip| {
        clip.clip.space.rotation_y = 35.0;
        clip.clip.space.z = -0.6;
    });
    let clip = SegmentId::new("clip");
    for (align, axis, high, target) in [
        (StageAlign::Left, 0, false, 0.0),
        (StageAlign::Right, 0, true, 1000.0),
        (StageAlign::Top, 1, false, 0.0),
        (StageAlign::Bottom, 1, true, 1000.0),
    ] {
        let (x, y) = stage_align(&draft, &clip, Micros(0), &NoText, align).unwrap();
        let mut moved = draft.clone();
        let place = &mut moved.tracks[0].segments[0].clip.transform;
        (place.x, place.y) = (x, y);
        let corner = drawn(&moved, &NoText)[usize::from(high)];
        let edge = if axis == 0 { corner.0 } else { corner.1 };
        assert!((edge - target).abs() < 0.01, "{align:?}: {edge}");
    }
    // Dragged to within a few pixels of the edge it goes the rest itself.
    let (x, _) = stage_align(&draft, &clip, Micros(0), &NoText, StageAlign::Left).unwrap();
    let gesture = stage_gesture(&draft, &clip, Micros(0), &NoText).unwrap();
    let step = gesture.step(x * 500.0 + 8.0, 120.0, 1.0, 0.0);
    assert!((step.pose.x - x).abs() < 1e-6, "{} {x}", step.pose.x);
    assert!(!step.guides.vertical);
    let free = gesture.step(x * 500.0 + 60.0, 120.0, 1.0, 0.0);
    assert!((free.pose.x - (x + 0.12)).abs() < 1e-9);
}

#[test]
fn the_map_shows_the_ground_a_model_covers_and_where_it_faces() {
    let draft = stood(|clip| {
        clip.clip.space.on = false;
        clip.clip.space.rotation_y = 90.0;
        clip.clip.space.z = -0.5;
    });
    let map = scene_map(&draft, Micros(0), &NoText, MapView::Top).expect("on the map");
    let body = map.cards[0].body.as_ref().expect("a body");
    assert_eq!(body.outline.len(), 4, "{:?}", body.outline);
    for corner in &body.outline {
        assert!((corner[0].abs() - 0.4).abs() < 1e-9);
        assert!(((corner[1] + 0.5).abs() - 0.4).abs() < 1e-9);
    }
    // Turned a quarter, its front is on the right.
    let [middle, front] = body.front;
    assert!(front[0] > middle[0] + 0.3 && (front[1] - middle[1]).abs() < 1e-9);
    // Pressed anywhere on it.
    let clip = MapItem::Card("clip".into());
    assert_eq!(map.pick([0.3, -0.2], 0.01), Some(clip.clone()));
    assert_eq!(map.pick([0.5, -0.2], 0.01), None);
    let side = scene_map(&draft, Micros(0), &NoText, MapView::Side).unwrap();
    assert_eq!(side.pick([-0.2, 0.3], 0.01), Some(clip));
    let [low, high] = side.framed();
    assert!(low[0] <= -0.9 + 1e-9 && high[1] >= 0.4 - 1e-9);
}
