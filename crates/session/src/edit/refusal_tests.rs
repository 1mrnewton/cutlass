//! Each refusal names what is wrong: the request's clip or id, the field,
//! and the range or names it takes. Each is sent as the JSON a model
//! sends, and each leaves the draft as it was.

use cutlass_model::Draft;

use crate::request::Request;
use crate::session::Session;

use super::EditError;

/// A session with a 1.17 s picture clip `a` on `main`, the title `t` on
/// `text-1`, the shape `s` on `shapes`, the effect `fx` (recipe/blur-in)
/// on `fx-row` and the music clip `m` on `music`.
fn open() -> Session {
    let mut session = Session::open(Draft::empty("refusals"));
    apply(
        &mut session,
        r#"[
            {"op":"import","medium":{"video":{"id":"m-a","type":"video","path":"/media/a.mp4","width":1920,"height":1080,"duration":10000000,"has_audio":true}}},
            {"op":"import","medium":{"audio":{"id":"m-m","type":"music","path":"/media/m.m4a","duration":10000000}}},
            {"op":"place","track_id":"main","segment":{"id":"a","material_id":"m-a","target_timerange":{"start":0,"duration":1170000},"source_timerange":{"start":0,"duration":1170000}}},
            {"op":"insert_track","track_id":"music","kind":"audio"},
            {"op":"place","track_id":"music","segment":{"id":"m","material_id":"m-m","target_timerange":{"start":0,"duration":2000000},"source_timerange":{"start":0,"duration":2000000}}},
            {"op":"add_text","track_id":"text-1","segment_id":"t","material_id":"t-text","start":0,"duration":2000000,"content":"Hi","face":"Inter[opsz,wght].ttf"},
            {"op":"add_shape","track_id":"shapes","segment_id":"s","material_id":"s-shape","start":0,"duration":2000000,"kind":"rectangle"},
            {"op":"add_effect","track_id":"fx-row","segment_id":"fx","material_id":"fx-effect","start":0,"duration":1000000,"effect_id":"recipe/blur-in"}
        ]"#,
    );
    session
}

/// The clip `id`.
fn clip<'a>(session: &'a Session, id: &str) -> &'a cutlass_model::Segment {
    session
        .draft()
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| segment.id.as_str() == id)
        .unwrap()
}

fn apply(session: &mut Session, json: &str) {
    let requests: Vec<Request> = serde_json::from_str(json).unwrap();
    for request in requests {
        let revision = session.revision();
        session
            .apply(revision, std::slice::from_ref(&request))
            .unwrap_or_else(|error| panic!("{error}: {request:?}"));
    }
}

/// The refusal of `json`, one request, checked to leave the draft and
/// the revision as they were.
fn refusal(session: &mut Session, json: &str) -> EditError {
    let request: Request = serde_json::from_str(json).unwrap();
    let before = session.draft().clone();
    let revision = session.revision();
    let error = session.apply(revision, &[request]).unwrap_err();
    assert_eq!(session.draft(), &before, "{json}");
    assert_eq!(session.revision(), revision, "{json}");
    error
}

#[test]
fn a_missing_lane_is_named_with_the_way_to_make_one() {
    let mut session = open();
    for json in [
        r#"{"op":"place","track_id":"grid-1","segment":{"id":"new","material_id":"m-a","target_timerange":{"start":0,"duration":1000000}}}"#,
        r#"{"op":"move","segment_id":"a","track_id":"grid-1","start":0}"#,
        r#"{"op":"rename_track","track_id":"grid-1","name":"Grid"}"#,
        r#"{"op":"remove_track","track_id":"grid-1"}"#,
    ] {
        assert_eq!(
            refusal(&mut session, json).to_string(),
            "no track has the id \"grid-1\"; add that lane with insert_track first, or name one \
             the project has",
            "{json}"
        );
    }
}

#[test]
fn a_key_outside_its_clip_names_the_clip_the_offset_and_the_span() {
    let mut session = open();
    for json in [
        r#"{"op":"key_values","segment_id":"a","offset":1260000,"values":[["KFTypeAlpha",0.0]]}"#,
        r#"{"op":"key_pose","segment_id":"a","offset":1260000,"x":0.5}"#,
        r#"{"op":"add_keyframe","segment_id":"a","offset":1260000}"#,
        r#"{"op":"set_keyframe_graph","segment_id":"a","offset":1260000,"graph":"Ease"}"#,
    ] {
        let error = refusal(&mut session, json);
        assert_eq!(
            error,
            EditError::KeyTime {
                segment: "a".into(),
                offset: cutlass_model::Micros(1_260_000),
                length: cutlass_model::Micros(1_170_000),
            },
            "{json}"
        );
        assert_eq!(
            error.to_string(),
            "the key at offset 1260000 (1.26 s) is outside clip \"a\": its keys run from 0 to its \
             length 1170000 (1.17 s), both ends included"
        );
    }
    let early = refusal(
        &mut session,
        r#"{"op":"key_values","segment_id":"a","offset":-22,"values":[["KFTypeAlpha",0.0]]}"#,
    );
    assert!(
        early
            .to_string()
            .starts_with("the key at offset -22 (-0.000022 s) is outside clip \"a\""),
        "{early}"
    );
}

#[test]
fn a_key_on_the_clips_last_moment_is_taken() {
    // A key exactly at the clip's length is on the clip: it is where the
    // clip's last frame eases toward.
    let mut session = open();
    apply(
        &mut session,
        r#"[
            {"op":"key_values","segment_id":"a","offset":0,"values":[["KFTypeAlpha",1.0]]},
            {"op":"key_values","segment_id":"a","offset":1170000,"values":[["KFTypeAlpha",0.0]]},
            {"op":"key_pose","segment_id":"a","offset":0,"x":0.0,"key":true},
            {"op":"key_pose","segment_id":"a","offset":1170000,"x":0.5,"key":true},
            {"op":"set_keyframe_graph","segment_id":"a","offset":1170000,"graph":"Ease Out"},
            {"op":"add_keyframe","segment_id":"a","offset":1170000}
        ]"#,
    );
    let segment = clip(&session, "a");
    assert_eq!(
        cutlass_model::key_offsets(segment),
        [cutlass_model::Micros(0), cutlass_model::Micros(1_170_000)]
    );
    // Half way the fade has eased past half way.
    let (clip, _) = cutlass_model::clip_at(
        segment,
        &session.draft().keyframe_graph_list,
        cutlass_model::Micros(585_000),
    )
    .unwrap();
    assert!(clip.transform.x > 0.25, "{}", clip.transform.x);
}

#[test]
fn a_key_under_half_a_frame_past_the_end_goes_on_the_end() {
    // Frames counted and rounded to microseconds land one past a length
    // rounded down: 26 frames at 30 a second in a clip 866666 long. Half a
    // frame at 30 a second is 16666.7 microseconds.
    let mut session = open();
    let end = cutlass_model::Micros(1_170_000);
    apply(
        &mut session,
        r#"[
            {"op":"key_values","segment_id":"a","offset":0,"values":[["KFTypeAlpha",1.0]]},
            {"op":"key_values","segment_id":"a","offset":1170001,"values":[["KFTypeAlpha",0.0]]},
            {"op":"set_keyframe_graph","segment_id":"a","offset":1170002,"graph":"Ease Out"},
            {"op":"key_pose","segment_id":"a","offset":1186666,"x":0.5,"key":true}
        ]"#,
    );
    assert_eq!(
        cutlass_model::key_offsets(clip(&session, "a")),
        [cutlass_model::Micros(0), end]
    );
    apply(
        &mut session,
        r#"[{"op":"unkey_values","segment_id":"a","offset":1170001,"properties":["KFTypeAlpha"]}]"#,
    );
    let past = refusal(
        &mut session,
        r#"{"op":"key_values","segment_id":"a","offset":1186667,"values":[["KFTypeAlpha",0.0]]}"#,
    );
    assert!(matches!(past, EditError::KeyTime { .. }), "{past}");
}

#[test]
fn a_clashing_clip_id_is_named() {
    let mut session = open();
    let error = refusal(
        &mut session,
        r#"{"op":"add_effect","track_id":"fx-2","segment_id":"s","material_id":"s2-effect","start":0,"duration":1000000,"effect_id":"recipe/blur-in"}"#,
    );
    assert_eq!(error, EditError::duplicate_segment("s"));
    assert_eq!(
        error.to_string(),
        "clip id \"s\" is already used by another clip; give each new clip its own id"
    );
    let empty = refusal(
        &mut session,
        r#"{"op":"split","segment_id":"a","at":500000,"right_id":""}"#,
    );
    assert_eq!(
        empty.to_string(),
        "the clip id is empty; give each new clip an id"
    );
}

#[test]
fn a_clashing_material_id_is_named() {
    let mut session = open();
    let error = refusal(
        &mut session,
        r#"{"op":"add_text","track_id":"text-2","segment_id":"t2","material_id":"t-text","start":0,"duration":1000000,"content":"Hi","face":"Inter[opsz,wght].ttf"}"#,
    );
    assert_eq!(error, EditError::duplicate_material("t-text"));
    assert_eq!(
        error.to_string(),
        "material id \"t-text\" is already used; give each new material its own id"
    );
}

#[test]
fn an_overlap_names_the_clip_in_the_way_and_by_how_much() {
    let mut session = open();
    let error = refusal(
        &mut session,
        r#"{"op":"place","track_id":"music","segment":{"id":"m2","material_id":"m-m","target_timerange":{"start":1950000,"duration":1000000},"source_timerange":{"start":0,"duration":1000000}}}"#,
    );
    assert_eq!(
        error,
        EditError::Overlap {
            clip: "m".into(),
            by: cutlass_model::Micros(50_000),
        }
    );
    assert_eq!(
        error.to_string(),
        "it would overlap clip \"m\" on that track by 50000 microseconds (0.05 s)"
    );
}

#[test]
fn an_unknown_graph_lists_the_graphs() {
    let mut session = open();
    apply(
        &mut session,
        r#"[
            {"op":"key_pose","segment_id":"a","offset":0,"x":0.0,"key":true},
            {"op":"key_pose","segment_id":"a","offset":500000,"x":0.5,"key":true}
        ]"#,
    );
    let error = refusal(
        &mut session,
        r#"{"op":"set_keyframe_graph","segment_id":"a","offset":500000,"graph":"Cubic In Out"}"#,
    );
    let said = error.to_string();
    assert!(
        said.starts_with("\"Cubic In Out\" is not one of the graphs; the names are Linear, "),
        "{said}"
    );
    for preset in cutlass_model::GRAPH_PRESETS {
        assert!(said.contains(preset.name), "{said}");
    }
    assert!(said.ends_with("(or null for straight)"), "{said}");
}

#[test]
fn a_curve_on_a_clips_first_key_says_it_needs_an_earlier_one() {
    let mut session = open();
    apply(
        &mut session,
        r#"[
            {"op":"key_pose","segment_id":"a","offset":200000,"x":0.0,"key":true},
            {"op":"key_pose","segment_id":"a","offset":800000,"x":0.5,"key":true}
        ]"#,
    );
    let first = refusal(
        &mut session,
        r#"{"op":"set_keyframe_graph","segment_id":"a","offset":200000,"graph":"Ease"}"#,
    );
    assert_eq!(
        first.to_string(),
        "the key at offset 200000 is the first on its settings: a curve eases the span that \
         ends at a key, so it needs an earlier key"
    );
    // Where no key is, that is what it says.
    let none = refusal(
        &mut session,
        r#"{"op":"set_keyframe_graph","segment_id":"a","offset":500000,"graph":"Ease"}"#,
    );
    assert_eq!(none, EditError::NoKey);
}

#[test]
fn an_effect_control_says_whether_the_name_or_the_value_is_wrong() {
    let mut session = open();
    let value = refusal(
        &mut session,
        r#"{"op":"set_effect_control","segment_id":"fx","material_id":"fx-effect","control":"speed","value":3.2}"#,
    );
    assert_eq!(
        value.to_string(),
        "the value for control \"speed\" of recipe/blur-in is outside its range 0.25 to 3"
    );
    let name = refusal(
        &mut session,
        r#"{"op":"set_effect_control","segment_id":"fx","material_id":"fx-effect","control":"pace","value":1.0}"#,
    );
    let said = name.to_string();
    assert!(
        said.starts_with("recipe/blur-in has no control \"pace\"; its controls are "),
        "{said}"
    );
    assert!(said.contains("speed"), "{said}");
}

#[test]
fn a_key_out_of_range_names_the_key_and_its_range() {
    let mut session = open();
    let scale = refusal(
        &mut session,
        r#"{"op":"key_values","segment_id":"a","offset":0,"values":[["KFTypeScaleX",0.0]]}"#,
    );
    assert_eq!(
        scale.to_string(),
        "the key on KFTypeScaleX takes a number above 0 (1 is the clip's own size); 0 is \
         refused, so squash to a small amount such as 0.01"
    );
    // Letter spacing takes keys; 40 is outside its range, not a name
    // that takes none.
    let spacing = refusal(
        &mut session,
        r#"{"op":"key_values","segment_id":"t","offset":0,"values":[["KFTypeTextLetterSpacing",40.0]]}"#,
    );
    assert_eq!(
        spacing,
        EditError::KeyRange {
            name: "KFTypeTextLetterSpacing".to_owned(),
            range: cutlass_model::TextStyleKey::LetterSpacing.range(),
        }
    );
    assert!(
        spacing.to_string().starts_with(
            "the key on KFTypeTextLetterSpacing takes -1 to 4 (a share of the text size"
        ),
        "{spacing}"
    );
    let name = refusal(
        &mut session,
        r#"{"op":"key_values","segment_id":"a","offset":0,"values":[["KFTypeBrightness",0.5]]}"#,
    );
    assert_eq!(
        name.to_string(),
        "\"KFTypeBrightness\" is not a setting that takes keys here; draft.query \"ops \
         key_values\" lists the names"
    );
}

#[test]
fn a_mask_on_a_row_that_takes_none_says_where_masks_go() {
    let mut session = open();
    let mask = r#"{"shape":"circle","x":0.0,"y":0.0,"width":0.5,"height":0.5,"rotation":0.0,"feather":0.0,"round":0.0,"invert":false}"#;
    let music = refusal(
        &mut session,
        &format!(r#"{{"op":"set_mask","segment_id":"m","material_id":"m-mask","mask":{mask}}}"#),
    );
    assert_eq!(
        music,
        EditError::MaskTarget {
            row: "audio",
            wants: "video, sticker or text".to_owned(),
        }
    );
    assert_eq!(
        music.to_string(),
        "a mask goes on a clip on a video, sticker or text row, and this clip is on an audio row"
    );
    // A title takes a mask of its own.
    apply(
        &mut session,
        &format!(r#"[{{"op":"add_mask","segment_id":"t","material_id":"t-mask","mask":{mask}}}]"#),
    );
    let masked = clip(&session, "t");
    assert!(
        masked
            .extra_material_refs
            .iter()
            .any(|id| id.as_str() == "t-mask")
    );
}

#[test]
fn a_pen_mask_with_the_wrong_art_says_how_one_is_written() {
    let mut session = open();
    let error = refusal(
        &mut session,
        r#"{"op":"add_mask","segment_id":"a","material_id":"a-pen","mask":{"shape":"circle","x":0.0,"y":0.0,"width":1.0,"height":1.0,"rotation":0.0,"feather":0.0,"round":0.0,"invert":false},"art":{"kind":"pen","points":[{"at":[0.0,0.5],"handle_in":[0.0,0.0],"handle_out":[0.0,0.0],"round":0.0},{"at":[0.5,-0.5],"handle_in":[0.0,0.0],"handle_out":[0.0,0.0],"round":0.0},{"at":[-0.5,-0.5],"handle_in":[0.0,0.0],"handle_out":[0.0,0.0],"round":0.0}]}}"#,
    );
    assert_eq!(error, EditError::MaskArt);
    assert!(
        error
            .to_string()
            .contains("a pen mask is mask.shape \"pen\" with its drawing in art"),
        "{error}"
    );
    // Written that way it is taken.
    apply(
        &mut session,
        r#"[{"op":"add_mask","segment_id":"a","material_id":"a-pen","mask":{"shape":"pen","x":0.0,"y":0.0,"width":1.0,"height":1.0,"rotation":0.0,"feather":0.0,"round":0.0,"invert":false},"art":{"kind":"pen","points":[{"at":[0.0,0.5],"handle_in":[0.0,0.0],"handle_out":[0.0,0.0],"round":0.0},{"at":[0.5,-0.5],"handle_in":[0.0,0.0],"handle_out":[0.0,0.0],"round":0.0},{"at":[-0.5,-0.5],"handle_in":[0.0,0.0],"handle_out":[0.0,0.0],"round":0.0}]}}]"#,
    );
    assert_eq!(clip(&session, "a").extra_material_refs.len(), 1);
}

#[test]
fn a_move_blur_says_its_limit_or_that_the_clip_has_no_picture() {
    let mut session = open();
    let long = refusal(
        &mut session,
        r#"{"op":"set_move_blur","segment_id":"s","frames":5.0}"#,
    );
    assert_eq!(long, EditError::MoveBlur);
    assert_eq!(long.to_string(), "the move blur is outside 0 to 4 frames");
    let sound = refusal(
        &mut session,
        r#"{"op":"set_move_blur","segment_id":"m","frames":1.0}"#,
    );
    assert_eq!(sound, EditError::MoveBlurTarget);
    assert_eq!(
        sound.to_string(),
        "a sound, effect or filter clip has no picture to blur along its movement"
    );
}

#[test]
fn seconds_are_written_with_the_decimals_they_need() {
    use cutlass_model::Micros;
    assert_eq!(super::seconds(Micros(0)), "0");
    assert_eq!(super::seconds(Micros(2_000_000)), "2");
    assert_eq!(super::seconds(Micros(1_260_000)), "1.26");
    assert_eq!(super::seconds(Micros(22)), "0.000022");
    assert_eq!(super::seconds(Micros(-500_000)), "-0.5");
    assert_eq!(super::seconds(Micros(-1_500_000)), "-1.5");
}
