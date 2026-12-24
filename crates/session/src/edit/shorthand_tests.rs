//! Fields a request may leave out or write short: the record id of a
//! request on a clip's look, a shape's corner radius as one number, and a
//! stroke's style.

use cutlass_model::Draft;

use crate::request::Request;
use crate::session::Session;

/// A session with the picture clip `a` on `main` and the shape `s`.
fn open() -> Session {
    let mut session = Session::open(Draft::empty("shorthand"));
    apply(
        &mut session,
        r#"[
            {"op":"import","medium":{"video":{"id":"m-a","type":"video","path":"/media/a.mp4","width":1920,"height":1080,"duration":10000000,"has_audio":true}}},
            {"op":"place","track_id":"main","segment":{"id":"a","material_id":"m-a","target_timerange":{"start":0,"duration":2000000},"source_timerange":{"start":0,"duration":2000000}}},
            {"op":"add_shape","track_id":"shapes","segment_id":"s","material_id":"s-shape","start":0,"duration":2000000,"kind":"rectangle"}
        ]"#,
    );
    session
}

fn apply(session: &mut Session, json: &str) {
    let requests: Vec<Request> = serde_json::from_str(json).unwrap();
    let revision = session.revision();
    session
        .apply(revision, &requests)
        .unwrap_or_else(|error| panic!("{error}: {json}"));
}

fn has(session: &Session, id: &str) -> bool {
    session.draft().materials.get(id).is_some()
}

#[test]
fn a_look_request_without_a_record_id_is_named_by_the_host() {
    let mut session = open();
    apply(
        &mut session,
        r#"[
            {"op":"set_blend","segment_id":"a","mode":"blend-screen"},
            {"op":"set_adjust","segment_id":"a","key":"saturation","value":-1},
            {"op":"set_adjust","segment_id":"a","key":"contrast","value":0.3},
            {"op":"set_mask","segment_id":"a","mask":{"shape":"rectangle","x":0,"y":0,"width":0.2,"height":1,"rotation":0,"feather":0,"round":0,"invert":false}},
            {"op":"add_mask","segment_id":"a","mask":{"shape":"rectangle","x":0.5,"y":0,"width":0.2,"height":1,"rotation":0,"feather":0,"round":0,"invert":false,"mode":"add"}}
        ]"#,
    );
    assert!(has(&session, "a-blend"));
    assert!(has(&session, "a-saturation"));
    assert!(has(&session, "a-contrast"));
    // The second mask's name is taken, so it gets the next one.
    assert!(has(&session, "a-mask"));
    assert!(has(&session, "a-mask-2"));
    // Editing a mask by its index needs no id either.
    apply(
        &mut session,
        r#"[{"op":"edit_mask","segment_id":"a","index":1,"mask":{"shape":"rectangle","x":0.6,"y":0,"width":0.1,"height":1,"rotation":0,"feather":0,"round":0,"invert":false,"mode":"add"}}]"#,
    );
}

#[test]
fn a_named_record_id_is_kept() {
    let mut session = open();
    apply(
        &mut session,
        r#"[{"op":"set_blend","segment_id":"a","material_id":"mine","mode":"blend-screen"}]"#,
    );
    assert!(has(&session, "mine"));
    assert!(!has(&session, "a-blend"));
}

#[test]
fn a_corner_radius_may_be_one_number_and_a_stroke_style_left_out() {
    let one: Request =
        serde_json::from_str(r#"{"op":"set_shape_corners","segment_id":"s","radius":60}"#).unwrap();
    let list: Request =
        serde_json::from_str(r#"{"op":"set_shape_corners","segment_id":"s","radius":[60]}"#)
            .unwrap();
    assert_eq!(format!("{one:?}"), format!("{list:?}"));
    let mut session = open();
    apply(
        &mut session,
        r##"[
            {"op":"set_shape_corners","segment_id":"s","radius":60},
            {"op":"set_shape_stroke","segment_id":"s","width":10,"color":"#ffffff","opacity":1}
        ]"##,
    );
}

#[test]
fn an_ellipse_is_another_name_for_a_circle() {
    let add = |kind: &str| {
        format!(
            r#"[{{"op":"add_shape","track_id":"shapes","segment_id":"round","material_id":"round-shape","start":2000000,"duration":1000000,"kind":"{kind}"}}]"#
        )
    };
    let (mut circle, mut ellipse) = (open(), open());
    apply(&mut circle, &add("circle"));
    apply(&mut ellipse, &add("ellipse"));
    assert_eq!(circle.draft(), ellipse.draft());
}
