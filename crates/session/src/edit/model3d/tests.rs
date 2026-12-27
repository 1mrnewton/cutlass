use cutlass_model::{
    Crop, Draft, FreezeInfo, MaterialVideo, MetaType, Micros, ModelAnimation, ModelLook, Segment,
    SegmentId, SlotTakes, TemplateMark, TimeRange,
};
use serde_json::json;

use crate::ReplaceScope;
use crate::edit::EditError;
use crate::request::{CanvasFit, Request, TrimEdge};
use crate::session::Session;

const S: i64 = 1_000_000;

fn video(id: &str, kind: &str, path: &str, seconds: i64) -> MaterialVideo {
    MaterialVideo {
        id: id.into(),
        kind: kind.to_owned(),
        path: path.to_owned(),
        width: 100,
        height: 100,
        duration: Micros(seconds * S),
        ..MaterialVideo::default()
    }
}

/// The magnet off, with a 5 s model, another one, a 10 s film and a photo
/// in the library, and nothing on the timeline.
fn library() -> Session {
    let mut draft = Draft::empty("D");
    draft.config.maintrack_adsorb = false;
    draft.tracks[0].id = "main".into();
    draft.materials.videos.extend([
        video("car", MaterialVideo::MODEL, "media/car.glb", 5),
        video("van", MaterialVideo::MODEL, "media/VAN.GLB", 5),
        video("film", MetaType::Video.as_str(), "media/film.mp4", 10),
        video("photo", MetaType::Photo.as_str(), "media/photo.png", 5),
    ]);
    Session::open(draft)
}

fn place(segment: Segment) -> Request {
    Request::Place {
        track_id: "main".into(),
        segment: Box::new(segment),
    }
}

fn apply(session: &mut Session, request: Request) -> Result<u64, EditError> {
    session.apply(session.revision(), &[request])
}

/// `material` on the timeline as clip `a`, from 2 s for 5 s.
fn with(material: &str) -> Session {
    let mut session = library();
    let clip = Segment::new("a", material, TimeRange::new(2 * S, 5 * S));
    apply(&mut session, place(clip)).unwrap();
    session
}

fn clip(session: &Session) -> &Segment {
    &session.draft().tracks[0].segments[0]
}

fn reads(request: serde_json::Value) -> Request {
    serde_json::from_value(request).unwrap()
}

fn is_refused(result: Result<u64, EditError>, why: &str) {
    match result {
        Err(EditError::Model(reason)) => assert!(reason.contains(why), "{reason}"),
        other => panic!("not refused for {why}: {other:?}"),
    }
}

#[test]
fn a_model_stands_in_3d_when_placed_with_nothing_of_a_card() {
    let mut session = library();
    let mut segment = Segment::new("a", "car", TimeRange::new(0, 60 * S));
    segment.clip.space.thickness = 0.2;
    segment.clip.space.hide_back = true;
    segment.clip.space.rotation_y = 30.0;
    segment.edge = Some(cutlass_model::ClipEdge::default());
    apply(&mut session, place(segment)).unwrap();
    let clip = clip(&session);
    assert!(clip.clip.space.on && !clip.clip.space.hide_back);
    assert!(clip.clip.space.thickness == 0.0 && clip.clip.space.rotation_y == 30.0);
    assert!(clip.edge.is_none());
    // Longer than its material says, from the file's start.
    assert_eq!(clip.source_range, Some(TimeRange::new(0, 60 * S)));
    let photo = with("photo");
    assert!(!photo.draft().tracks[0].segments[0].clip.space.on);
}

#[test]
fn what_a_model_cannot_take_is_refused_with_the_reason() {
    let crop = Crop {
        upper_left_x: 0.2,
        ..Crop::default()
    };
    let cases = [
        (
            json!({"op":"set_space","segment_id":"a","on":false,"z":0.0,"rotation_x":0.0,"rotation_y":0.0}),
            "always in 3D",
        ),
        (
            json!({"op":"set_thickness","segment_id":"a","thickness":0.1}),
            "body",
        ),
        (
            json!({"op":"set_bend","segment_id":"a","bend":20.0}),
            "body",
        ),
        (
            json!({"op":"set_bend","segment_id":"a","bend":0.0,"wave":0.2}),
            "body",
        ),
        (
            json!({"op":"set_hide_back","segment_id":"a","hide":true}),
            "back",
        ),
        (
            json!({"op":"key_values","segment_id":"a","offset":0,"values":[["KFTypeBend",9.0]]}),
            "body",
        ),
        (
            json!({"op":"set_clip_edge","segment_id":"a","corners":12.0}),
            "edge",
        ),
        (
            json!({"op":"set_letterbox","segment_id":"a","color":"#ff0000","canvas_id":"c"}),
            "no bars",
        ),
        (
            json!({"op":"set_letterbox_blur","segment_id":"a","blur":0.5,"canvas_id":"c"}),
            "no bars",
        ),
        (
            json!({"op":"set_enhance","segment_id":"a","level":1}),
            "footage",
        ),
        (
            json!({"op":"set_denoise","segment_id":"a","level":1}),
            "footage",
        ),
        (
            json!({"op":"set_deflicker","segment_id":"a","level":1}),
            "footage",
        ),
        (
            json!({"op":"set_interpolate","segment_id":"a","fps":60}),
            "footage",
        ),
        (
            json!({"op":"set_stable","segment_id":"a","level":1}),
            "footage",
        ),
        (
            json!({"op":"set_relight","segment_id":"a","preset":"custom","strength":0.5,"color":"","angle":0.0}),
            "footage",
        ),
        (
            json!({"op":"set_reframe","segment_id":"a","ratio":"9:16","stability":2,"speed":2}),
            "footage",
        ),
        (
            json!({"op":"set_motion_blur","segment_id":"a","on":true,"blur":0.5,"blend":0.0,"direction":0,"times":1}),
            "footage",
        ),
        (
            json!({"op":"set_chroma","segment_id":"a","material_id":"c","color":"#00ff00","strength":0.5,"shadow":0.0}),
            "footage",
        ),
        (
            json!({"op":"set_color_correction","segment_id":"a","material_id":"c","measured":{"exposure":0.2},"intensity":0.8}),
            "footage",
        ),
        (
            json!({"op":"set_color_correction","segment_id":"a","material_id":"c","measured":null,"intensity":0.5}),
            "footage",
        ),
        (
            json!({"op":"set_clean_voice","segment_id":"a","reduce_noise":true}),
            "no sound",
        ),
        (
            json!({"op":"extract_audio","source_id":"a","track_id":"t","segment_id":"s","material_id":"m"}),
            "no sound",
        ),
    ];
    let mut session = with("car");
    let before = session.draft().clone();
    for (request, why) in cases {
        is_refused(apply(&mut session, reads(request)), why);
    }
    for request in [
        Request::SetCrop {
            segment_id: "a".into(),
            crop,
        },
        Request::SetFit {
            segment_id: "a".into(),
            fit: CanvasFit::Fill,
            focus: None,
        },
    ] {
        is_refused(apply(&mut session, request), "edge");
    }
    let mark = |takes| Request::SetTemplateMark {
        segment_id: "a".into(),
        mark: Some(TemplateMark::slot(takes)),
    };
    is_refused(apply(&mut session, mark(SlotTakes::Either)), "slot");
    assert_eq!(session.draft(), &before);
    // Taking off what it never has is no refusal.
    apply(
        &mut session,
        reads(json!({"op":"set_color_correction","segment_id":"a","material_id":"c","measured":null,"intensity":0.0})),
    )
    .unwrap();
    // The same asked of a photo is not a model's business.
    let mut photo = with("photo");
    apply(&mut photo, mark(SlotTakes::Either)).unwrap();
    apply(
        &mut photo,
        reads(json!({"op":"set_thickness","segment_id":"a","thickness":0.1})),
    )
    .unwrap();
}

#[test]
fn a_model_takes_its_pose_pivot_and_own_camera() {
    let mut session = with("car");
    for request in [
        json!({"op":"set_space","segment_id":"a","on":true,"z":0.4,"rotation_x":10.0,"rotation_y":20.0}),
        json!({"op":"set_pivot_depth","segment_id":"a","depth":-0.5}),
        json!({"op":"set_own_camera","segment_id":"a","lens":35.0}),
        // Taking off what it never has changes nothing.
        json!({"op":"set_bend","segment_id":"a","bend":0.0}),
        json!({"op":"set_hide_back","segment_id":"a","hide":false}),
    ] {
        apply(&mut session, reads(request)).unwrap();
    }
    let space = &clip(&session).clip.space;
    assert_eq!((space.z, space.pivot_z, space.own_lens), (0.4, -0.5, 35.0));
}

#[test]
fn set_model_changes_only_what_it_names_in_one_undo_step() {
    let mut session = with("car");
    let set = |more: serde_json::Value| {
        let mut request = json!({"op":"set_model","segment_id":"a"});
        for (key, value) in more.as_object().unwrap() {
            request[key] = value.clone();
        }
        reads(request)
    };
    apply(
        &mut session,
        set(json!({"light":"hard","light_angle":-30.0,"animation":2,"loop":false})),
    )
    .unwrap();
    let first = ModelLook {
        light: "hard".to_owned(),
        light_angle: -30.0,
        animation: ModelAnimation::Number(2),
        repeats: false,
        ..ModelLook::default()
    };
    assert_eq!(clip(&session).model.as_ref(), Some(&first));
    apply(
        &mut session,
        set(json!({"shadow":true,"light_height":15.0,"animation":"none"})),
    )
    .unwrap();
    assert_eq!(
        clip(&session).model,
        Some(ModelLook {
            shadow: true,
            light_height: 15.0,
            animation: ModelAnimation::Still,
            ..first.clone()
        })
    );
    session.undo().unwrap();
    assert_eq!(clip(&session).model, Some(first));
    session.undo().unwrap();
    assert_eq!(clip(&session).model, None);
    for (bad, why) in [
        (json!({"light":"sunset"}), "studio"),
        (json!({"light_angle":181.0}), "degrees"),
        (json!({"light_height":-91.0}), "degrees"),
        (json!({"animation":"walk"}), "number"),
        (json!({"animation":-1}), "number"),
    ] {
        is_refused(apply(&mut session, set(bad)), why);
    }
    let mut photo = with("photo");
    is_refused(apply(&mut photo, set(json!({"shadow":true}))), "only a 3D");
}

#[test]
fn a_model_stretches_past_its_length_both_ways() {
    let mut session = with("car");
    let trim = |edge, seconds: i64| Request::Trim {
        segment_id: "a".into(),
        edge,
        time: Micros(seconds * S),
    };
    apply(&mut session, trim(TrimEdge::End, 60)).unwrap();
    assert_eq!(clip(&session).source_range, Some(TimeRange::new(0, 58 * S)));
    // Left past the file's start, what it showed stays at its times.
    apply(&mut session, trim(TrimEdge::Start, 0)).unwrap();
    assert_eq!(clip(&session).target, TimeRange::new(0, 60 * S));
    assert_eq!(
        clip(&session).source_range,
        Some(TimeRange::new(-2 * S, 60 * S))
    );
    // And right again.
    apply(&mut session, trim(TrimEdge::Start, 3)).unwrap();
    assert_eq!(clip(&session).source_range, Some(TimeRange::new(S, 57 * S)));
    // A still has one picture, so it keeps a plain range.
    let mut photo = with("photo");
    apply(&mut photo, trim(TrimEdge::Start, 0)).unwrap();
    assert_eq!(clip(&photo).source_range, Some(TimeRange::new(0, 7 * S)));
    let slipped = apply(
        &mut session,
        Request::Slip {
            segment_id: "a".into(),
            source_start: Micros(S),
        },
    );
    assert_eq!(slipped, Err(EditError::NothingToSlip));
    // Film still ends where it ends.
    let mut film = with("film");
    assert_eq!(
        apply(&mut film, trim(TrimEdge::End, 60)),
        Err(EditError::SourceBounds)
    );
}

#[test]
fn a_reversed_model_grows_at_its_end_without_moving_what_it_showed() {
    let mut session = with("car");
    apply(
        &mut session,
        reads(json!({"op":"set_reverse","segment_id":"a","reverse":true,"path":""})),
    )
    .unwrap();
    apply(
        &mut session,
        Request::Trim {
            segment_id: "a".into(),
            edge: TrimEdge::End,
            time: Micros(8 * S),
        },
    )
    .unwrap();
    // It plays from the end of its range, which is still at 5 s.
    assert_eq!(clip(&session).source_range, Some(TimeRange::new(-S, 6 * S)));
}

#[test]
fn a_model_lifted_from_before_its_clip_keeps_the_clips_moments() {
    let mut session = with("car");
    apply(
        &mut session,
        reads(
            json!({"op":"lift","segment_id":"a","lift_id":"up","track_id":"carry",
            "start":S,"end":7 * S}),
        ),
    )
    .unwrap();
    let up = &session.draft().tracks[0].segments[0];
    assert_eq!(up.id.as_str(), "up");
    assert_eq!(up.target, TimeRange::new(S, 6 * S));
    assert_eq!(up.source_range, Some(TimeRange::new(-S, 6 * S)));
}

#[test]
fn a_film_in_place_of_a_model_that_starts_early_plays_from_its_own_start() {
    for swap in [replace, everywhere] {
        let mut session = with("car");
        apply(
            &mut session,
            Request::Trim {
                segment_id: "a".into(),
                edge: TrimEdge::Start,
                time: Micros(0),
            },
        )
        .unwrap();
        apply(&mut session, swap("film")).unwrap();
        assert_eq!(clip(&session).source_range, Some(TimeRange::new(0, 7 * S)));
    }
}

fn replace(material: &str) -> Request {
    Request::ReplaceMedia {
        segment_id: "a".into(),
        material_id: material.into(),
        keep: crate::request::ReplaceKeep::default(),
    }
}

fn everywhere(material: &str) -> Request {
    Request::ReplaceMediaEverywhere {
        segment_id: "a".into(),
        material_id: material.into(),
        scope: ReplaceScope::Project,
    }
}

#[test]
fn a_clip_changes_into_a_model_and_back() {
    for swap in [replace, everywhere] {
        let mut session = with("photo");
        apply(
            &mut session,
            reads(json!({"op":"set_thickness","segment_id":"a","thickness":0.1})),
        )
        .unwrap();
        apply(&mut session, swap("car")).unwrap();
        assert!(clip(&session).clip.space.on && clip(&session).clip.space.thickness == 0.0);
        apply(
            &mut session,
            reads(json!({"op":"set_model","segment_id":"a","shadow":true})),
        )
        .unwrap();
        // Another model keeps the look; other media has no use for it.
        apply(&mut session, swap("van")).unwrap();
        assert!(
            clip(&session)
                .model
                .as_ref()
                .is_some_and(|look| look.shadow)
        );
        apply(&mut session, swap("film")).unwrap();
        assert!(clip(&session).model.is_none());
    }
}

#[test]
fn a_film_replaced_by_a_model_leaves_what_only_film_has_and_keeps_the_rest() {
    let film_only = [
        json!({"op":"set_chroma","segment_id":"a","material_id":"key","color":"#00ff00",
            "strength":0.5,"shadow":0.0}),
        json!({"op":"set_color_correction","segment_id":"a","material_id":"corrected",
            "measured":{"exposure":0.8},"intensity":1.0}),
        json!({"op":"set_skin","segment_id":"a","material_id":"skin","key":"skin_smooth","value":0.6}),
        json!({"op":"set_matting","segment_id":"a","material_id":"cut","matting":{"mode":"auto",
            "feather":0.2,"clean_up":0.0,"picks":[]}}),
        json!({"op":"set_removal","segment_id":"a","material_id":"removed","removal":{"picks":[
            {"frame":0,"clicks":[{"x":0.62,"y":0.4,"keep":true}],"brushes":[]}],"grow":0.3}}),
        json!({"op":"set_selection","segment_id":"a","material_id":"selected","selection":{
            "width":4,"height":2,"runs":[1,2,2,2,1],"frame":0,"invert":false}}),
        json!({"op":"lock_object","segment_id":"a","lock_id":"lock","anchor":2 * S,
            "picture":[1.0,1.0],"canvas_id":"backdrop","path":{"mode":"object","samples":[
                {"time":2 * S,"corners":[[-0.2,0.2],[0.2,0.2],[0.2,-0.2],[-0.2,-0.2]]},
                {"time":3 * S,"corners":[[0.1,0.2],[0.5,0.2],[0.5,-0.2],[0.1,-0.2]]}]},
            "with":{"fit":true,"keep_size":false,"blur":true}}),
        json!({"op":"set_clean_voice","segment_id":"a","reduce_noise":true}),
        json!({"op":"key_values","segment_id":"a","offset":0,"values":[["KFTypeBend",9.0],
            ["KFTypeSkinSmooth",0.5],["KFTypeChromaIntensity",0.5]]}),
    ];
    let any_clip = [
        json!({"op":"key_values","segment_id":"a","offset":S,"values":[["KFTypeAlpha",0.5]]}),
        json!({"op":"set_mask","segment_id":"a","material_id":"shape","mask":{"shape":"circle",
            "x":0.0,"y":0.0,"width":0.5,"height":0.5,"rotation":0.0,"feather":0.0,"round":0.0,
            "invert":false}}),
        json!({"op":"set_adjust","segment_id":"a","material_id":"bright","key":"brightness",
            "value":0.2}),
    ];
    for swap in [replace, everywhere] {
        let mut plain = with("film");
        let mut session = with("film");
        for request in &any_clip {
            apply(&mut plain, reads(request.clone())).unwrap();
        }
        for request in film_only.iter().chain(&any_clip) {
            apply(&mut session, reads(request.clone())).unwrap();
        }
        assert!(clip(&session).extra_material_refs.len() >= 9);
        for session in [&mut plain, &mut session] {
            apply(session, swap("car")).unwrap();
        }
        // As if the film had never had any of it.
        assert_eq!(clip(&session), clip(&plain));
        assert_eq!(clip(&session).extra_material_refs.len(), 2);
        assert_eq!(clip(&session).common_keyframes.len(), 1);
        // One undo gives the film all of it back.
        session.undo().unwrap();
        assert!(clip(&session).extra_material_refs.len() >= 9);
        // And another film keeps what is film's.
        apply(&mut session, swap("photo")).unwrap();
        assert!(clip(&session).extra_material_refs.contains(&"key".into()));
    }
}

#[test]
fn a_frozen_model_swapped_for_another_holds_the_same_moment() {
    let mut session = with("car");
    apply(
        &mut session,
        Request::Trim {
            segment_id: "a".into(),
            edge: TrimEdge::Start,
            time: Micros(4 * S),
        },
    )
    .unwrap();
    let freeze = |seconds: i64| Request::SetFreeze {
        segment_id: "a".into(),
        freeze: Some(FreezeInfo {
            timestamp: Micros(seconds * S),
            ..FreezeInfo::default()
        }),
    };
    assert!(matches!(
        apply(&mut session, freeze(9)),
        Err(EditError::FreezeRange { .. })
    ));
    apply(&mut session, freeze(3)).unwrap();
    apply(&mut session, everywhere("van")).unwrap();
    let id = clip(&session).material_id.clone();
    let video = session
        .draft()
        .materials
        .videos
        .iter()
        .find(|video| video.id == id)
        .unwrap();
    assert!(video.is_model() && video.path.contains("VAN"));
    assert_eq!(video.freeze.as_ref().unwrap().timestamp, Micros(3 * S));
    assert_eq!(
        clip(&session).source_range,
        Some(TimeRange::new(2 * S, 3 * S))
    );
}

/// The pieces of a split model go on from each other, whichever of the two
/// replaces changes them.
#[test]
fn a_model_in_place_of_another_plays_the_same_moments() {
    for request in [replace("van"), everywhere("van")] {
        let mut session = with("car");
        apply(
            &mut session,
            Request::Trim {
                segment_id: "a".into(),
                edge: TrimEdge::Start,
                time: Micros(5 * S),
            },
        )
        .unwrap();
        let before = clip(&session).source_range.clone();
        assert_eq!(before, Some(TimeRange::new(3 * S, 2 * S)));
        apply(&mut session, request).unwrap();
        assert_eq!(clip(&session).source_range, before);
    }
    // One that starts before its animation does too, and a photo has no
    // moments to keep.
    let mut session = with("car");
    apply(
        &mut session,
        Request::Trim {
            segment_id: "a".into(),
            edge: TrimEdge::Start,
            time: Micros(S),
        },
    )
    .unwrap();
    apply(&mut session, replace("van")).unwrap();
    let early = Some(TimeRange::new(-S, 6 * S));
    assert_eq!(clip(&session).source_range, early);
    apply(&mut session, replace("photo")).unwrap();
    let still = Some(TimeRange::new(0, 6 * S));
    assert_eq!(clip(&session).source_range, still);
}

#[test]
fn a_slot_is_never_filled_with_a_model() {
    let mut session = with("photo");
    apply(
        &mut session,
        Request::SetTemplateMark {
            segment_id: "a".into(),
            mark: Some(TemplateMark::slot(SlotTakes::Either)),
        },
    )
    .unwrap();
    is_refused(apply(&mut session, replace("car")), "slot");
    is_refused(apply(&mut session, everywhere("car")), "slot");
    let mut marked = Segment::new("b", "car", TimeRange::new(20 * S, S));
    marked.template_mark = Some(TemplateMark::slot(SlotTakes::Either));
    is_refused(apply(&mut session, place(marked)), "slot");
}

#[test]
fn a_model_is_linked_to_a_model_and_pasted_onto_stays_in_3d() {
    let link = |material: &str, path: &str| Request::LinkMedia {
        material_id: material.into(),
        path: path.to_owned(),
        width: 10,
        height: 20,
        duration: Micros(5 * S),
    };
    let mut session = with("car");
    is_refused(apply(&mut session, link("car", "media/x.png")), "GLB");
    is_refused(apply(&mut session, link("photo", "media/x.glb")), "GLB");
    apply(&mut session, link("car", "media/x.glb")).unwrap();
    let flat = crate::ClipAttributes {
        clip: Some(cutlass_model::Clip::default()),
        uniform_scale: None,
        volume: None,
    };
    apply(
        &mut session,
        Request::PasteAttributes {
            segment_ids: vec![SegmentId::new("a")],
            attributes: Box::new(flat),
        },
    )
    .unwrap();
    assert!(clip(&session).clip.space.on);
}
