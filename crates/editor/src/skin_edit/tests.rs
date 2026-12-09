use cutlass_effects::SkinKey;
use cutlass_model::{
    Draft, MaterialId, MaterialVideo, Micros, Segment, SegmentId, TimeRange, Track, TrackType,
};
use cutlass_session::{Request, Session};

use super::*;

/// A movie clip `a` from 0 to 2 s, a photo `p` over it and a title `t`.
fn project() -> Session {
    let mut draft = Draft::empty("D");
    draft.fps = 30.0;
    for (id, kind) in [("m", "video"), ("still", "photo")] {
        draft.materials.videos.push(MaterialVideo {
            kind: kind.to_owned(),
            ..MaterialVideo::new(id)
        });
    }
    draft.tracks[0]
        .segments
        .push(Segment::new("a", "m", TimeRange::new(0, 2_000_000)));
    let mut overlay = Track::main("overlay");
    overlay.kind = TrackType::Video;
    overlay
        .segments
        .push(Segment::new("p", "still", TimeRange::new(0, 1_000_000)));
    draft.tracks.push(overlay);
    let mut titles = Track::main("titles");
    titles.kind = TrackType::Text;
    titles
        .segments
        .push(Segment::new("t", "words", TimeRange::new(0, 1_000_000)));
    draft.tracks.push(titles);
    Session::open_project(draft)
}

fn slider(session: &Session, clip: &str, key: SkinKey, at: i64) -> SkinSlider {
    skin_sliders(session.draft(), &SegmentId::new(clip), Micros(at))
        .unwrap()
        .into_iter()
        .find(|slider| slider.key == key)
        .unwrap()
}

fn set(session: &mut Session, clip: &str, key: &str, value: f64, at: i64, name: &str) {
    let request = skin_request(
        session.draft(),
        &SegmentId::new(clip),
        Micros(at),
        key,
        value,
        MaterialId::new(name),
    )
    .unwrap();
    session.apply(session.revision(), &[request]).unwrap();
}

fn toggle(session: &mut Session, clip: &str, key: &str, at: i64) {
    let request = skin_key_toggle(session.draft(), &SegmentId::new(clip), Micros(at), key).unwrap();
    session.apply(session.revision(), &[request]).unwrap();
}

#[test]
fn a_movie_and_a_photo_list_the_eight_sliders_and_a_title_none() {
    let session = project();
    for clip in ["a", "p"] {
        let sliders = skin_sliders(session.draft(), &SegmentId::new(clip), Micros(0)).unwrap();
        assert_eq!(
            sliders.iter().map(|slider| slider.key).collect::<Vec<_>>(),
            SkinKey::ALL
        );
        assert!(
            sliders
                .iter()
                .all(|slider| slider.value == 0.0 && !slider.keyed && !slider.key_here)
        );
    }
    assert_eq!(skin_sliders(session.draft(), &"t".into(), Micros(0)), None);
    assert_eq!(
        skin_sliders(session.draft(), &"gone".into(), Micros(0)),
        None
    );
}

#[test]
fn a_plain_slider_is_stored_and_a_keyed_one_is_keyed_where_the_playhead_is() {
    let mut session = project();
    set(&mut session, "a", "skin_smooth", 0.25, 0, "s1");
    let stored = slider(&session, "a", SkinKey::Smooth, 1_000_000);
    assert_eq!((stored.value, stored.keyed), (0.25, false));
    // The button keys it as it plays; another slider is not keyed by it.
    toggle(&mut session, "a", "skin_smooth", 0);
    let keyed = slider(&session, "a", SkinKey::Smooth, 0);
    assert!(keyed.keyed && keyed.key_here);
    assert_eq!(keyed.value, 0.25);
    assert!(!slider(&session, "a", SkinKey::Even, 0).keyed);
    assert!(!slider(&session, "a", SkinKey::Smooth, 1_000_000).key_here);
    // A change later on the clip keys it there, and between plays between.
    set(&mut session, "a", "skin_smooth", 0.75, 2_000_000, "unused");
    assert!(slider(&session, "a", SkinKey::Smooth, 2_000_000).key_here);
    let between = slider(&session, "a", SkinKey::Smooth, 1_000_000).value;
    assert!((between - 0.5).abs() < 0.01, "{between}");
    assert_eq!(slider(&session, "a", SkinKey::Smooth, 0).value, 0.25);
    // The button on a key takes it off; the last one leaves the slider
    // unkeyed.
    toggle(&mut session, "a", "skin_smooth", 2_000_000);
    assert!(!slider(&session, "a", SkinKey::Smooth, 2_000_000).key_here);
    toggle(&mut session, "a", "skin_smooth", 0);
    assert!(!slider(&session, "a", SkinKey::Smooth, 0).keyed);
}

#[test]
fn bad_clips_sliders_values_and_moments_are_refused() {
    let mut session = project();
    let draft = session.draft();
    let id = || MaterialId::new("s");
    let a = SegmentId::new("a");
    assert_eq!(
        skin_request(draft, &"t".into(), Micros(0), "skin_clear", 0.5, id()),
        Err(SkinRefusal::Clip)
    );
    assert_eq!(
        skin_request(draft, &a, Micros(0), "temperature", 0.5, id()),
        Err(SkinRefusal::Slider)
    );
    for bad in [-0.1, 1.5, f64::NAN] {
        assert_eq!(
            skin_request(draft, &a, Micros(0), "skin_clear", bad, id()),
            Err(SkinRefusal::Value)
        );
    }
    // A stored slider needs no playhead on the clip; a key does.
    assert!(skin_request(draft, &a, Micros(5_000_000), "skin_clear", 0.5, id()).is_ok());
    assert_eq!(
        skin_key_toggle(draft, &a, Micros(5_000_000), "skin_clear"),
        Err(SkinRefusal::OffClip)
    );
    assert_eq!(
        skin_key_toggle(draft, &"t".into(), Micros(0), "skin_clear"),
        Err(SkinRefusal::Clip)
    );
    assert_eq!(
        skin_key_toggle(draft, &a, Micros(500_000), "plump"),
        Err(SkinRefusal::Slider)
    );
    toggle(&mut session, "a", "skin_clear", 500_000);
    assert_eq!(
        skin_request(
            session.draft(),
            &a,
            Micros(5_000_000),
            "skin_clear",
            0.5,
            id()
        ),
        Err(SkinRefusal::OffClip)
    );
    assert!(SkinRefusal::OffClip.message().contains("playhead"));
}

#[test]
fn reset_takes_every_slider_and_its_keys_off_in_one_step_and_keeps_other_keys() {
    let mut session = project();
    let a = SegmentId::new("a");
    let mut n = 0;
    let mut fresh = || {
        n += 1;
        MaterialId::new(format!("zero-{n}"))
    };
    assert!(skin_reset(session.draft(), &a, &mut fresh).is_empty());
    assert!(skin_reset(session.draft(), &"t".into(), &mut fresh).is_empty());
    set(&mut session, "a", "skin_smooth", 0.5, 0, "s1");
    set(&mut session, "a", "skin_even", 0.8, 0, "s2");
    toggle(&mut session, "a", "skin_even", 0);
    toggle(&mut session, "a", "skin_dark_circles", 1_000_000);
    // A pose key of the clip's own stays.
    session
        .apply(
            session.revision(),
            &[Request::AddKeyframe {
                segment_id: a.clone(),
                offset: Micros(0),
                properties: Vec::new(),
            }],
        )
        .unwrap();
    let pose_keys = session.draft().tracks[0].segments[0].common_keyframes.len() - 2;
    assert!(pose_keys > 0);
    let before = session.revision();
    let requests = skin_reset(session.draft(), &a, &mut fresh);
    session.apply(before, &requests).unwrap();
    let sliders = skin_sliders(session.draft(), &a, Micros(0)).unwrap();
    assert!(
        sliders
            .iter()
            .all(|slider| slider.value == 0.0 && !slider.keyed),
        "{sliders:?}"
    );
    assert_eq!(
        session.draft().tracks[0].segments[0].common_keyframes.len(),
        pose_keys
    );
    // One step back and they are all there again.
    session.undo().unwrap();
    assert_eq!(slider(&session, "a", SkinKey::Smooth, 0).value, 0.5);
    assert!(slider(&session, "a", SkinKey::Even, 0).key_here);
    assert!(slider(&session, "a", SkinKey::DarkCircles, 1_000_000).keyed);
}
