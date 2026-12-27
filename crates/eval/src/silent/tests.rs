use cutlass_model::{Draft, Micros, TimeRange};
use cutlass_session::{AngleClip, AngleCut, NewAngle, Request, Session};

use super::sounds_same;

const SECOND: i64 = 1_000_000;

/// Eight seconds of two cameras and a recorder, as the app makes them.
fn session(follow: bool) -> Session {
    let mut draft = Draft::empty("cameras");
    draft.tracks.clear();
    for name in ["one", "two"] {
        let mut video = cutlass_model::MaterialVideo::new(format!("{name}-file"));
        video.kind = "video".to_owned();
        video.has_audio = true;
        video.duration = Micros(8 * SECOND);
        draft.materials.videos.push(video);
        let mut row = cutlass_model::Track::main(format!("{name}-row"));
        let span = TimeRange::new(0, 8 * SECOND);
        let mut clip = cutlass_model::Segment::new(name, format!("{name}-file"), span.clone());
        clip.source_range = Some(span);
        row.segments.push(clip);
        draft.tracks.push(row);
    }
    let mut session = Session::open(draft);
    apply(
        &mut session,
        Request::CreateMulticam {
            segment_id: "cams".into(),
            material_id: "cams-inside".into(),
            angles: ["one", "two"]
                .map(|name| NewAngle {
                    id: name.to_owned(),
                    clips: vec![AngleClip {
                        segment_id: name.into(),
                        start: Micros(0),
                    }],
                    ..NewAngle::default()
                })
                .into(),
            angle: Some("one".to_owned()),
            sound: Some("one".to_owned()),
            follow,
        },
    );
    session
}

fn apply(session: &mut Session, request: Request) {
    session
        .apply(session.revision(), &[request])
        .expect("applied");
}

/// Whether `request` leaves the sound as it was.
fn silent(session: &mut Session, request: Request) -> bool {
    let before = session.draft().clone();
    apply(session, request);
    let same = sounds_same(&before, session.draft());
    assert_eq!(same, sounds_same(session.draft(), &before), "both ways");
    same
}

fn switch(clip: &str, at: i64, angle: &str, right: &str) -> Request {
    Request::SwitchAngle {
        segment_id: clip.into(),
        at: Micros(at),
        angle: angle.to_owned(),
        right_id: right.into(),
    }
}

#[test]
fn a_change_of_camera_is_silent_with_one_sound_kept() {
    let mut session = session(false);
    assert!(silent(&mut session, switch("cams", 1_234_567, "two", "b")));
    assert!(silent(&mut session, switch("b", 3 * SECOND, "one", "c")));
    assert!(silent(
        &mut session,
        Request::SetAngle {
            segment_id: "b".into(),
            angle: "one".to_owned(),
        }
    ));
    assert!(silent(
        &mut session,
        Request::RenameAngle {
            segment_id: "b".into(),
            angle: "one".to_owned(),
            name: "Left".to_owned(),
        }
    ));
    // The whole list rewritten, and taken back.
    let before = session.draft().clone();
    apply(
        &mut session,
        Request::CutAngles {
            segment_id: "b".into(),
            cuts: vec![AngleCut {
                at: Micros(5 * SECOND),
                angle: "two".to_owned(),
                segment_id: "d".into(),
            }],
            replace: true,
        },
    );
    assert!(sounds_same(&before, session.draft()));
    session.undo().expect("undone");
    assert!(sounds_same(&before, session.draft()));
}

#[test]
fn a_change_of_camera_is_heard_when_the_sound_follows_it() {
    let mut session = session(true);
    assert!(!silent(&mut session, switch("cams", SECOND, "two", "b")));
    assert!(!silent(
        &mut session,
        Request::SetAngle {
            segment_id: "b".into(),
            angle: "one".to_owned(),
        }
    ));
}

#[test]
fn an_edit_that_may_be_heard_is_not_silent() {
    let mut session = session(false);
    apply(&mut session, switch("cams", 2 * SECOND, "two", "b"));
    for request in [
        Request::SetMulticamSound {
            segment_id: "b".into(),
            angle: Some("two".to_owned()),
            follow: false,
        },
        Request::SetVolume {
            segment_id: "b".into(),
            volume: 0.5,
        },
        Request::SetConstantSpeed {
            segment_id: "cams".into(),
            speed: 2.0,
        },
    ] {
        assert!(!silent(&mut session, request.clone()), "{request:?}");
    }
    // The clip left has a volume of its own, and both halves of it do.
    assert!(silent(&mut session, switch("b", 4 * SECOND, "one", "c")));
}

#[test]
fn a_cut_across_a_fade_or_a_speed_is_not_taken_for_silent() {
    let mut faded = session(false);
    apply(
        &mut faded,
        Request::SetFade {
            segment_id: "cams".into(),
            fade_id: "".into(),
            fade_in: Micros(SECOND),
            fade_out: Micros(SECOND),
        },
    );
    assert!(!silent(&mut faded, switch("cams", 4 * SECOND, "two", "b")));
    // Showing another camera with no cut is.
    assert!(silent(&mut faded, switch("cams", 0, "two", "")));

    let mut fast = session(false);
    apply(
        &mut fast,
        Request::SetConstantSpeed {
            segment_id: "cams".into(),
            speed: 2.0,
        },
    );
    assert!(!silent(&mut fast, switch("cams", 2 * SECOND, "two", "b")));
}

/// Two touching cuts whose lengths do not add up to a time are left as two.
#[test]
fn cuts_of_an_impossible_length_are_compared_without_overflowing() {
    let mut session = session(false);
    apply(&mut session, switch("cams", 4 * SECOND, "two", "later"));
    let mut hostile = session.draft().clone();
    let row = hostile
        .tracks
        .iter_mut()
        .find(|row| row.segments.len() == 2);
    let cuts = &mut row.unwrap().segments;
    let far = i64::MAX - 10;
    cuts[0].target = TimeRange::new(-20, 20);
    cuts[0].source_range = Some(TimeRange::new(-20, 20));
    cuts[1].target = TimeRange::new(0, far);
    cuts[1].source_range = Some(TimeRange::new(0, far));
    let mut other = hostile.clone();
    let row = other.tracks.iter_mut().find(|row| row.segments.len() == 2);
    row.unwrap().segments[1].angle = Some("one".to_owned());
    assert!(sounds_same(&hostile, &other));
}
