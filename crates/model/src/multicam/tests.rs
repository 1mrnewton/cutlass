use serde_json::json;

use super::*;
use crate::id::MaterialId;
use crate::materials::{MaterialAudio, MaterialVideo};

/// Two cameras on video rows, a recorder on an audio row and a title row,
/// in an inside where only camera 2 is known to have sound.
fn inside() -> Draft {
    let mut inside = Draft::empty("inside");
    inside.tracks.clear();
    for (row, kind, material) in [
        ("title", TrackType::Text, "words"),
        ("row-1", TrackType::Video, "one"),
        ("row-2", TrackType::Video, "two"),
        ("row-3", TrackType::Audio, "tape"),
    ] {
        let mut track = Track::main(row);
        track.kind = kind;
        track
            .segments
            .push(Segment::new(material, material, TimeRange::new(0, 100)));
        inside.tracks.push(track);
    }
    for (id, has_audio) in [("one", false), ("two", true)] {
        let mut video = MaterialVideo::new(id);
        video.kind = "video".to_owned();
        video.has_audio = has_audio;
        inside.materials.videos.push(video);
    }
    inside.materials.audios.push(MaterialAudio {
        id: "tape".into(),
        ..MaterialAudio::default()
    });
    inside
}

fn angle(id: &str, row: &str) -> Angle {
    Angle {
        id: id.to_owned(),
        track: row.into(),
        ..Angle::default()
    }
}

fn material() -> MaterialDraft {
    let mut material = MaterialDraft::compound("cam".into(), "Interview", inside());
    material.multicam = Some(Multicam {
        angles: vec![
            angle("a1", "row-1"),
            angle("a2", "row-2"),
            angle("a3", "row-3"),
        ],
        ..Multicam::default()
    });
    material
}

fn cut(shows: Option<&str>) -> Segment {
    let mut segment = Segment::new("cut", "cam", TimeRange::new(0, 100));
    segment.angle = shows.map(str::to_owned);
    segment
}

/// The rows drawn and the rows heard when a cut shows `shows`, from the
/// borrowed answer, after checking the marked copy says the same.
fn played(material: &MaterialDraft, shows: Option<&str>) -> (Vec<String>, Vec<String>) {
    let segment = cut(shows);
    let rows = PlayedRows::of(material, &segment);
    let inside = material.draft.as_deref().unwrap();
    let marked = material.played(&segment).unwrap();
    let ids = |keep: &dyn Fn(&Track) -> bool, draft: &Draft| -> Vec<String> {
        draft
            .tracks
            .iter()
            .filter(|row| keep(row))
            .map(|row| row.id.to_string())
            .collect()
    };
    let drawn = ids(&|row| rows.drawn(row), inside);
    let heard = ids(&|row| rows.heard(row), inside);
    let plain = PlayedRows::plain();
    assert_eq!(drawn, ids(&|row| plain.drawn(row), &marked));
    assert_eq!(heard, ids(&|row| plain.heard(row), &marked));
    (drawn, heard)
}

fn owned(rows: &[&str]) -> Vec<String> {
    rows.iter().map(|row| (*row).to_owned()).collect()
}

#[test]
fn each_cut_draws_its_angle_and_every_cut_sounds_the_kept_one() {
    let mut material = material();
    // Unset, it is the first angle known to have sound.
    for shows in ["a1", "a2"] {
        let row = format!("row-{}", &shows[1..]);
        let (drawn, heard) = played(&material, Some(shows));
        assert_eq!(drawn, owned(&["title", &row]));
        assert_eq!(heard, owned(&["title", "row-2"]));
    }
    // A recorder with no picture is heard under any of them.
    material.multicam.as_mut().unwrap().sound = Some("a3".to_owned());
    let (drawn, heard) = played(&material, Some("a2"));
    assert_eq!(drawn, owned(&["title", "row-2"]));
    assert_eq!(heard, owned(&["title", "row-3"]));
    // An angle that is gone falls back.
    material.multicam.as_mut().unwrap().sound = Some("gone".to_owned());
    assert_eq!(played(&material, None).1, owned(&["title", "row-2"]));
}

#[test]
fn a_movie_read_and_found_silent_has_no_sound_and_one_not_read_may() {
    let mut material = material();
    let multicam = material.multicam.clone().unwrap();
    let inside = material.draft.as_deref_mut().unwrap();
    assert!(multicam.has_sound(inside, "a1") && !multicam.surely_sounds(inside, "a1"));
    let stored = serde_json::to_value(&inside.materials.videos[0]).unwrap();
    assert!(stored.get("cutlass_no_sound").is_none());
    inside.materials.videos[0].note_sound(false);
    assert!(!multicam.has_sound(inside, "a1"));
    let stored = serde_json::to_value(&inside.materials.videos[0]).unwrap();
    assert_eq!(stored["cutlass_no_sound"], true);
    let read: MaterialVideo = serde_json::from_value(stored).unwrap();
    assert!(read.no_sound);
    // A photo's silence is not worth a word.
    let mut photo = MaterialVideo::new("photo");
    photo.kind = "photo".to_owned();
    photo.note_sound(false);
    assert!(!photo.no_sound);
}

#[test]
fn a_cut_with_no_angle_to_show_shows_the_first_with_a_picture() {
    let mut material = material();
    // Named by none, by a word no angle has, and by an angle of sound only.
    for shows in [None, Some(""), Some("gone"), Some("a3")] {
        assert_eq!(played(&material, shows).0, owned(&["title", "row-1"]));
    }
    // An angle whose row is gone, or holds nothing, has no picture.
    material.draft.as_mut().unwrap().tracks[1].segments.clear();
    assert_eq!(
        played(&material, Some("a1")).0,
        owned(&["title", "row-2"]),
        "an empty row"
    );
    material.draft.as_mut().unwrap().tracks.remove(1);
    assert_eq!(played(&material, Some("a1")).0, owned(&["title", "row-2"]));
}

#[test]
fn with_follow_a_cut_sounds_the_angle_it_shows() {
    let mut material = material();
    material.multicam.as_mut().unwrap().follow = true;
    assert_eq!(
        played(&material, Some("a1")).1,
        owned(&["title", "row-1"]),
        "an angle with no sound is silent, not another's"
    );
    assert_eq!(played(&material, Some("a2")).1, owned(&["title", "row-2"]));
}

#[test]
fn marks_on_an_angles_row_do_not_change_which_angle_plays() {
    let mut material = material();
    let every = TrackAttribute::HIDE
        | TrackAttribute::MUTE
        | TrackAttribute::MUTE_BY_SOLO
        | TrackAttribute::LOCK;
    for row in &mut material.draft.as_mut().unwrap().tracks {
        row.attribute = TrackAttribute(every);
    }
    // The title's own marks stand; the angles' do not.
    let (drawn, heard) = played(&material, Some("a1"));
    assert_eq!(drawn, owned(&["row-1"]));
    assert_eq!(heard, owned(&["row-2"]));
    // Marks that are not about playing stay.
    let segment = cut(Some("a1"));
    let marked = material.played(&segment).unwrap();
    assert!(
        marked
            .tracks
            .iter()
            .all(|row| row.attribute.contains(TrackAttribute::LOCK))
    );
}

#[test]
fn a_plain_compound_is_played_as_stored_without_a_copy() {
    let mut material = material();
    material.multicam = None;
    let mut draft = Draft::empty("outer");
    draft.materials.drafts.push(material.clone());
    let segment = cut(Some("a2"));
    let inside = draft.materials.drafts[0].draft.as_deref().unwrap();
    match played_inside(&draft, &segment) {
        Some(Cow::Borrowed(played)) => assert!(std::ptr::eq(played, inside)),
        other => panic!("{other:?}"),
    }
    assert_eq!(played(&material, None).0.len(), 4);
    // Nothing that is not a compound with a draft inside is gone into.
    let mut hollow = draft.clone();
    hollow.materials.drafts[0].draft = None;
    assert!(played_inside(&hollow, &segment).is_none());
    let other = Segment::new("x", "missing", TimeRange::new(0, 1));
    assert!(played_inside(&draft, &other).is_none());
}

#[test]
fn a_multi_camera_clip_already_marked_as_it_plays_is_not_copied() {
    let mut material = material();
    let segment = cut(Some("a1"));
    assert!(matches!(material.played(&segment), Some(Cow::Owned(_))));
    let marked = material.played(&segment).unwrap().into_owned();
    material.draft = Some(Box::new(marked));
    assert!(matches!(material.played(&segment), Some(Cow::Borrowed(_))));
}

#[test]
fn the_rows_an_older_build_should_not_sound_are_muted() {
    let mut material = material();
    let mut multicam = material.multicam.clone().unwrap();
    let inside = material.draft.as_mut().unwrap();
    let muted = |inside: &Draft| -> Vec<bool> {
        inside
            .tracks
            .iter()
            .map(|row| row.attribute.is_muted())
            .collect()
    };
    multicam.sound = Some("a1".to_owned());
    multicam.mute_unheard(inside);
    assert_eq!(muted(inside), [false, false, true, true]);
    // Another choice unmutes its row again, and a title's row is left be.
    multicam.sound = Some("a3".to_owned());
    multicam.follow = true;
    multicam.mute_unheard(inside);
    assert_eq!(muted(inside), [false, true, true, false]);
}

#[test]
fn defaults_are_left_out_and_unknown_keys_and_words_come_back() {
    let material = MaterialDraft::compound("m".into(), "x", Draft::empty("in"));
    let stored = serde_json::to_value(&material).unwrap();
    assert!(stored.get("cutlass_multicam").is_none());
    let plain = serde_json::to_value(Segment::new("s", "m", TimeRange::new(0, 1))).unwrap();
    assert!(plain.get("cutlass_angle").is_none());
    assert_eq!(
        serde_json::to_value(Multicam::default()).unwrap(),
        json!({})
    );

    let stored = json!({
        "angles": [
            { "id": "a1", "name": "Wide", "track": "row-1", "sync": "sound",
              "confidence": 0.97, "drift_ppm": -12.5, "lens": { "mm": 35 } },
            { "id": "a2", "track": "row-2", "sync": "genlock" },
        ],
        "sound": "a1",
        "follow": true,
        "layout": [1, 2],
    });
    let read: Multicam = serde_json::from_value(stored.clone()).unwrap();
    assert_eq!(read.angles[0].name, "Wide");
    assert_eq!(read.angles[0].confidence, Some(0.97));
    assert_eq!(read.angles[0].drift_ppm, Some(-12.5));
    assert_eq!(read.angles[1].sync, "genlock");
    assert_eq!(read.sound.as_deref(), Some("a1"));
    assert!(read.follow);
    assert_eq!(serde_json::to_value(&read).unwrap(), stored);
}

#[test]
fn a_bad_value_reads_as_the_default_and_is_saved_back_until_it_is_set() {
    let stored = json!({
        "angles": [{ "id": 7, "name": null, "track": ["x"], "sync": {}, "confidence": "high" }],
        "sound": 3,
        "follow": "yes",
    });
    let mut read: Multicam = serde_json::from_value(stored.clone()).unwrap();
    assert_eq!(read.angles.len(), 1);
    assert_eq!(read.angles[0].id, "");
    assert_eq!(read.sound, None);
    assert!(!read.follow);
    assert_eq!(serde_json::to_value(&read).unwrap(), stored);
    // Setting one replaces the bad value: a key is never written twice.
    read.follow = true;
    read.sound = Some("a1".to_owned());
    read.angles[0].id = "a1".to_owned();
    let text = serde_json::to_string(&read).unwrap();
    assert_eq!(text.matches("\"follow\"").count(), 1, "{text}");
    let back: Multicam = serde_json::from_str(&text).unwrap();
    assert!(back.follow);
    assert_eq!(back.sound.as_deref(), Some("a1"));
    assert_eq!(back.angles[0].id, "a1");
    // Angles that are not a list of angles are none, and are kept.
    let odd = json!({ "angles": [1, "two"] });
    let read: Multicam = serde_json::from_value(odd.clone()).unwrap();
    assert!(read.angles.is_empty());
    assert_eq!(serde_json::to_value(&read).unwrap(), odd);
    // A number JSON cannot hold is left out rather than written as null.
    let lost = Angle {
        confidence: Some(f64::NAN),
        drift_ppm: Some(f64::INFINITY),
        ..Angle::default()
    };
    assert_eq!(serde_json::to_value(&lost).unwrap(), json!({}));
}

#[test]
fn a_project_with_bad_multi_camera_values_opens_as_a_plain_compound() {
    for bad in [json!(null), json!(5), json!("x"), json!([]), json!([1])] {
        let material: MaterialDraft =
            serde_json::from_value(json!({ "id": "m", "cutlass_multicam": bad })).unwrap();
        assert_eq!(material.multicam, None);
        assert_eq!(material.id, MaterialId::new("m"));
        let mut segment =
            serde_json::to_value(Segment::new("s", "m", TimeRange::new(0, 1))).unwrap();
        segment["cutlass_angle"] = bad.clone();
        let segment: Segment = serde_json::from_value(segment).unwrap();
        assert_eq!(
            segment.angle.as_deref(),
            bad.as_str(),
            "only a word is an angle"
        );
    }
    // Angles that name no row leave every row playing.
    let mut material = material();
    material.multicam = Some(Multicam {
        angles: vec![angle("a1", "nowhere"), Angle::default()],
        ..Multicam::default()
    });
    assert_eq!(played(&material, Some("a1")).0.len(), 4);
}

#[test]
fn thousands_of_hostile_angles_are_decided_quickly() {
    let mut material = material();
    let inside = material.draft.as_mut().unwrap();
    for index in 0..20_000 {
        inside.tracks.push(Track::main(format!("spare-{index}")));
    }
    // Every angle names the last row, which has no picture.
    material.multicam.as_mut().unwrap().angles = (0..20_000)
        .map(|index| angle(&format!("a{index}"), "spare-19999"))
        .collect();
    let started = std::time::Instant::now();
    let (drawn, _) = played(&material, Some("a5"));
    assert_eq!(drawn.len(), 20_004 - 1, "all but the empty angle's row");
    assert!(started.elapsed().as_secs() < 5, "{:?}", started.elapsed());
}

#[test]
fn an_angles_gaps_are_where_its_recording_was_not_running() {
    let mut inside = inside();
    let row = inside
        .tracks
        .iter_mut()
        .find(|row| row.id.as_str() == "row-2");
    let clips = [("late", 60, 20), ("early", 10, 30), ("over", 20, 5)];
    row.unwrap().segments = clips
        .map(|(id, start, long)| Segment::new(id, "two", TimeRange::new(start, long)))
        .into();
    let material = material();
    let multicam = material.multicam.as_ref().unwrap();
    let gaps = |id: &str, start: i64, long: i64| -> Vec<(i64, i64)> {
        let within = TimeRange::new(start, long);
        let gaps = multicam.gaps(&inside, id, &within);
        gaps.iter().map(|gap| (gap.start.0, gap.end().0)).collect()
    };
    assert_eq!(gaps("a2", 0, 100), [(0, 10), (40, 60), (80, 100)]);
    assert_eq!(gaps("a2", 15, 20), []);
    assert_eq!(gaps("a2", 30, 20), [(40, 50)]);
    assert_eq!(gaps("a2", 45, 10), [(45, 55)]);
    assert_eq!(gaps("a2", 90, 10), [(90, 100)]);
    assert_eq!(gaps("a1", 0, 100), []);
    assert_eq!(gaps("gone", 0, 5), [(0, 5)]);
}
