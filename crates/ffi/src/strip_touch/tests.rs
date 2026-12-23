use cutlass_model::TrackId;
use serde_json::{Value, json};

use super::*;

mod held;
mod held_host;
mod reorder;

const ROWS: &str = include_str!("../../tests/data/strip/rows.json");

fn cases() -> Vec<Value> {
    cases_of(ROWS)
}

fn cases_of(text: &str) -> Vec<Value> {
    let file: Value = serde_json::from_str(text).unwrap();
    list(&file["cases"]).to_vec()
}

fn list(value: &Value) -> &[Value] {
    value.as_array().unwrap()
}

fn number(value: &Value) -> f64 {
    value.as_f64().unwrap()
}

fn index(value: &Value) -> usize {
    usize::try_from(value.as_u64().unwrap()).unwrap()
}

/// The iPhone's answer wherever the phones differ.
fn chosen(value: &Value) -> Value {
    match value {
        Value::Object(fields) => match fields.get("iphone") {
            Some(iphone) => iphone.clone(),
            None => fields
                .iter()
                .map(|(name, inner)| (name.clone(), chosen(inner)))
                .collect(),
        },
        Value::Array(items) => items.iter().map(chosen).collect(),
        other => other.clone(),
    }
}

fn group(value: &Value) -> Option<RowGroup> {
    value.as_str().map(|name| match name {
        "overlays" => RowGroup::Overlays,
        "audio" => RowGroup::Audio,
        "text" => RowGroup::TextAndStickers,
        "effects" => RowGroup::Effects,
        other => panic!("{other}"),
    })
}

fn group_name(group: Option<RowGroup>) -> Value {
    group.map_or(Value::Null, |group| {
        json!(match group {
            RowGroup::Overlays => "overlays",
            RowGroup::Audio => "audio",
            RowGroup::TextAndStickers => "text",
            RowGroup::Effects => "effects",
        })
    })
}

const KINDS: [(&str, TrackType); 6] = [
    ("video", TrackType::Video),
    ("audio", TrackType::Audio),
    ("text", TrackType::Text),
    ("sticker", TrackType::Sticker),
    ("effect", TrackType::Effect),
    ("other", TrackType::None),
];

fn kind(value: &Value) -> TrackType {
    let found = KINDS.iter().find(|(name, _)| *value == json!(name));
    found.unwrap().1.clone()
}

fn kind_name(kind: &TrackType) -> &'static str {
    KINDS.iter().find(|(_, own)| own == kind).unwrap().0
}

fn clip(id: &str, start: i64, duration: i64) -> PhoneClip {
    PhoneClip {
        id: SegmentId::new(id),
        name: id.to_owned(),
        start: Micros(start),
        duration: Micros(duration),
        volume: 1.0,
        speed: 1.0,
        beats: Vec::new(),
    }
}

fn lane(id: &str, kind: TrackType, group: Option<RowGroup>, clips: Vec<PhoneClip>) -> PhoneLane {
    PhoneLane {
        track_id: TrackId::new(id),
        kind,
        main: false,
        group,
        locked: false,
        muted: false,
        off: false,
        clips,
    }
}

fn main_lane(clips: Vec<PhoneClip>) -> PhoneLane {
    PhoneLane {
        main: true,
        ..lane("main", TrackType::Video, None, clips)
    }
}

fn overlay(id: &str, clips: Vec<PhoneClip>) -> PhoneLane {
    lane(id, TrackType::Video, Some(RowGroup::Overlays), clips)
}

fn song(id: &str, clips: Vec<PhoneClip>) -> PhoneLane {
    lane(id, TrackType::Audio, Some(RowGroup::Audio), clips)
}

/// Two overlays above main, and a song under it.
fn some_lanes() -> Vec<PhoneLane> {
    vec![
        overlay("o1", vec![clip("a", 0, 10)]),
        overlay("o2", vec![clip("b", 20, 10)]),
        main_lane(vec![clip("m", 0, 100)]),
        song("s", vec![clip("s", 0, 50)]),
    ]
}

fn lanes(case: &Value) -> Vec<PhoneLane> {
    list(&case["in"]["lanes"])
        .iter()
        .map(|given| PhoneLane {
            main: given["main"] == true,
            locked: given["locked"] == true,
            muted: given["muted"] == true,
            off: given["off"] == true,
            ..lane(
                given["id"].as_str().unwrap(),
                kind(&given["kind"]),
                group(&given["group"]),
                list(&given["clips"])
                    .iter()
                    .map(|held| {
                        clip(
                            held[0].as_str().unwrap(),
                            held[1].as_i64().unwrap(),
                            held[2].as_i64().unwrap(),
                        )
                    })
                    .collect(),
            )
        })
        .collect()
}

/// A strip as `case` has it: measured, then given its lanes, then scrolled.
fn strip(case: &Value) -> (StripTouch, StripRows) {
    let mut strip = StripTouch::new();
    strip.set_view(390.0, number(&case["in"]["shown"]), FIRST_PIXEL_SIZE);
    let rows = strip.set_lanes(lanes(case), group(&case["in"]["focus"]));
    strip.scroll_to(number(&case["in"]["scroll"]));
    (strip, rows)
}

fn near(ours: f64, theirs: &Value, what: &str) {
    assert!(
        (ours - number(theirs)).abs() < 1e-6,
        "{what}: {ours}, not {theirs}"
    );
}

/// As near as the phones had to be to each other to count as one answer.
fn close(ours: f64, theirs: &Value, what: &str) {
    assert!(
        (ours - number(theirs)).abs() < 0.01,
        "{what}: {ours}, not {theirs}"
    );
}

/// What a phone draws `row` from: the merged lane, or its one lane.
fn drawn_lane<'a>(strip: &'a StripTouch, row: &'a StripRow) -> &'a PhoneLane {
    assert_eq!(row.summary, row.merged.is_some());
    row.merged.as_ref().unwrap_or(&strip.lanes[row.lanes[0]])
}

#[test]
fn the_rows_are_the_ones_the_phones_drew() {
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        let answer = chosen(&case["answer"]);
        let (strip, rows) = strip(&case);
        assert_eq!(
            json!(rows.add_audio.is_some()),
            answer["add_audio"],
            "{name}"
        );
        assert_eq!(json!(rows.add_text.is_some()), answer["add_text"], "{name}");
        near(rows.height, &answer["rows_height"], name);
        // The phones stacked the "+ Add" rows under the others.
        let last = rows.rows.last();
        let mut under = last.map_or(0.0, |row| row.top + row.height + ROW_GAP);
        for add in [rows.add_audio, rows.add_text].into_iter().flatten() {
            assert_eq!((add.top, add.height), (under, 34.0), "{name}");
            under += add.height + ROW_GAP;
        }
        assert_eq!(under, rows.height, "{name}");
        near(strip.scroll, &answer["scroll"], name);
        assert_eq!(rows.rows.len(), list(&answer["rows"]).len(), "{name}");
        for (index, row) in rows.rows.iter().enumerate() {
            let theirs = &answer["rows"][index];
            let lane = drawn_lane(&strip, row);
            let clips: Vec<Value> = lane
                .clips
                .iter()
                .map(|clip| json!([clip.id.as_str(), clip.start.0, clip.duration.0]))
                .collect();
            let mut stacked: Vec<&str> = row.stacked.iter().map(SegmentId::as_str).collect();
            stacked.sort_unstable();
            stacked.dedup();
            let ours = json!({
                "id": lane.track_id.as_str(),
                "kind": kind_name(&lane.kind),
                "main": lane.main,
                "lane_group": group_name(lane.group),
                "group": group_name(row.group),
                "locked": lane.locked,
                "muted": lane.muted,
                "off": lane.off,
                "summary": row.summary,
                "lanes": row.lanes,
                "stacked": stacked,
                "clips": clips,
                "height": theirs["height"],
            });
            assert_eq!(&ours, theirs, "{name}");
            near(row.height, &theirs["height"], name);
            let shown = row.top + if lane.main { 0.0 } else { strip.scroll };
            near(shown, &answer["tops"][index], name);
        }
    }
}

#[test]
fn the_drops_and_gaps_are_the_ones_the_phones_gave() {
    let (mut drops, mut gaps) = (0, 0);
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        let answer = chosen(&case["answer"]);
        let (strip, _) = strip(&case);
        for (asked, answers) in list(&case["in"]["drops"])
            .iter()
            .zip(list(&answer["drops"]))
        {
            let clip = SegmentId::new(asked["clip"].as_str().unwrap());
            let from = index(&asked["row"]);
            assert_eq!(list(&asked["dy"]).len(), list(answers).len());
            for (dy, theirs) in list(&asked["dy"]).iter().zip(list(answers)) {
                let drawn = strip.drawn_spot(from, number(dy));
                let spot = strip.drop_spot(&clip, from, number(dy));
                let ours = json!([drawn.row, drawn.between, spot.row, spot.between]);
                assert_eq!(&ours, theirs, "{name}: {clip:?} from {from} by {dy}");
                drops += 1;
            }
        }
        for (asked, theirs) in list(&case["in"]["gaps"]).iter().zip(list(&answer["gaps"])) {
            let clip = SegmentId::new(asked["clip"].as_str().unwrap());
            let lane = index(&asked["lane"]);
            assert_eq!(json!(strip.drawn_gap(&clip, lane)), theirs["drawn"]);
            near(strip.gap_y(&clip, lane), &theirs["y"], name);
            gaps += 1;
        }
    }
    assert!(drops > 500 && gaps > 100, "{drops} drops, {gaps} gaps");
}

/// Android drew the last clip of two that share an id, and the iPhone the
/// first. No project has two, so either will do: it is the first.
#[test]
fn of_two_clips_with_one_id_the_first_is_drawn_for_both() {
    let mut strip = StripTouch::new();
    let rows = strip.set_lanes(
        vec![
            main_lane(Vec::new()),
            song("s1", vec![clip("same", 10, 5)]),
            song("s2", vec![clip("same", 0, 7)]),
        ],
        None,
    );
    let drawn = &rows.rows[1].merged.as_ref().unwrap().clips;
    assert_eq!(*drawn, [clip("same", 10, 5), clip("same", 10, 5)]);
}

/// The iPhone counted "+ Add" rows while a kind was open, and then showed
/// none; Android counted none. Here they are neither counted nor shown.
#[test]
fn an_open_kind_shows_no_add_rows() {
    let mut strip = StripTouch::new();
    let lanes = vec![
        overlay("o", vec![clip("a", 0, 10)]),
        main_lane(vec![clip("m", 0, 100)]),
    ];
    let all = strip.set_lanes(lanes, None);
    let add = |top| Some(StripAdd { top, height: 34.0 });
    assert_eq!((all.add_audio, all.add_text), (add(112.0), add(154.0)));
    assert_eq!(all.height, 56.0 + 8.0 + 40.0 + 8.0 + 2.0 * (34.0 + 8.0));
    let open = strip.set_focus(Some(RowGroup::Overlays));
    assert_eq!((open.add_audio, open.add_text), (None, None));
    assert_eq!(open.height, 56.0 + 8.0 + 40.0 + 8.0);
}

#[test]
fn a_new_focus_gives_the_rows_its_lanes_would() {
    let focuses = [
        None,
        Some(RowGroup::Overlays),
        Some(RowGroup::Audio),
        Some(RowGroup::TextAndStickers),
        Some(RowGroup::Effects),
    ];
    for case in cases() {
        let (mut kept, _) = strip(&case);
        for focus in focuses {
            let mut fresh = StripTouch::new();
            fresh.set_view(390.0, number(&case["in"]["shown"]), FIRST_PIXEL_SIZE);
            fresh.scroll = kept.scroll;
            assert_eq!(
                kept.set_focus(focus),
                fresh.set_lanes(lanes(&case), focus),
                "{}, {focus:?}",
                case["name"]
            );
        }
    }
}

#[test]
fn the_focus_follows_the_selected_clip() {
    let mut strip = StripTouch::new();
    strip.set_lanes(some_lanes(), Some(RowGroup::Audio));
    let after = |strip: &StripTouch, id: &str| strip.focus_after(Some(&SegmentId::new(id)));
    assert_eq!(after(&strip, "b"), Some(RowGroup::Overlays));
    assert_eq!(after(&strip, "m"), Some(RowGroup::Audio), "main keeps it");
    assert_eq!(after(&strip, "gone"), None);
    assert_eq!(strip.focus_after(None), None);
    assert_eq!(after(&strip, "m"), Some(RowGroup::Audio), "asking is free");
    strip.set_focus(None);
    assert_eq!(after(&strip, "m"), None);
}

#[test]
fn the_kinds_not_in_focus_are_lines() {
    let mut strip = StripTouch::new();
    assert!(strip.set_lanes(some_lanes(), None).lines.is_empty());
    assert_eq!(
        strip.set_focus(Some(RowGroup::Audio)).lines,
        [StripLine {
            group: RowGroup::Overlays,
            above: true,
            spans: vec![(Micros(0), Micros(10)), (Micros(20), Micros(30))],
        }]
    );
    assert_eq!(
        strip.set_focus(Some(RowGroup::Overlays)).lines,
        [StripLine {
            group: RowGroup::Audio,
            above: false,
            spans: vec![(Micros(0), Micros(50))],
        }]
    );
}

#[test]
fn a_summary_row_is_locked_muted_or_off_when_all_its_lanes_are() {
    let mut lanes = some_lanes();
    lanes[0].locked = true;
    lanes[0].muted = true;
    lanes[1].muted = true;
    lanes[1].off = true;
    let rows = StripTouch::new().set_lanes(lanes, None);
    let merged = rows.rows[1].merged.as_ref().unwrap();
    assert_eq!(
        (merged.locked, merged.muted, merged.off),
        (false, true, false)
    );
    assert_eq!(merged.group, Some(RowGroup::Overlays));
}

#[test]
fn with_no_lanes_there_is_nothing_to_be_over() {
    let mut strip = StripTouch::new();
    assert_eq!(strip.set_lanes(Vec::new(), None), StripRows::default());
    assert_eq!(strip.set_focus(Some(RowGroup::Audio)), StripRows::default());
    assert_eq!(strip.set_view(390.0, 300.0, 0.001), 0.0);
    assert_eq!(strip.scroll_to(-50.0), 0.0);
    let gone = SegmentId::new("gone");
    assert_eq!(strip.focus_after(Some(&gone)), None);
    assert_eq!(strip.gap_y(&gone, 0), 0.0);
    assert_eq!(strip.gap_y(&gone, usize::MAX), 0.0);
    assert_eq!(
        strip.drop_spot(&gone, 0, 10.0),
        DropSpot {
            row: 0,
            between: false
        }
    );
}

#[test]
fn with_only_main_every_drop_is_on_main() {
    let mut strip = StripTouch::new();
    let rows = strip.set_lanes(vec![main_lane(vec![clip("m", 0, 100)])], None);
    assert_eq!(rows.rows.len(), 1);
    assert_eq!((rows.rows[0].top, rows.rows[0].height), (0.0, 56.0));
    let held = SegmentId::new("m");
    for dy in [f64::NEG_INFINITY, -100.0, 0.0, 30.0, 500.0, f64::INFINITY] {
        assert_eq!(
            strip.drop_spot(&held, 0, dy),
            DropSpot {
                row: 0,
                between: false
            },
            "{dy}"
        );
    }
}

/// A clip that has gone, or a row that is not there, goes to no lane: one
/// past the last, which the editor takes for a new one.
#[test]
fn an_unknown_clip_or_row_never_names_another_clips_place() {
    let mut strip = StripTouch::new();
    strip.set_lanes(some_lanes(), Some(RowGroup::Overlays));
    let past = DropSpot {
        row: 4,
        between: false,
    };
    for from in [3, 99, usize::MAX] {
        assert_eq!(strip.drop_spot(&SegmentId::new("a"), from, 0.0), past);
        assert_eq!(strip.drop_spot(&SegmentId::new("gone"), from, 0.0), past);
    }
    // Over main, a clip that has gone has no row of its own to stay on.
    assert_eq!(strip.drop_spot(&SegmentId::new("gone"), 1, -900.0), past);
    let under_the_rows = 56.0 + 8.0 + 40.0 + 8.0 + 40.0 + 4.0;
    assert_eq!(
        strip.gap_y(&SegmentId::new("a"), usize::MAX),
        under_the_rows
    );
}

#[test]
fn sizes_that_are_not_sizes_leave_the_view_alone() {
    let mut strip = StripTouch::new();
    strip.set_lanes(some_lanes(), Some(RowGroup::Overlays));
    // 56 and two of 40, each with a gap of 8, less the 100 that show.
    let furthest = 100.0 - 160.0;
    strip.set_view(390.0, 100.0, 0.001);
    assert_eq!(strip.scroll_to(-1_000.0), furthest);
    let view = strip.view();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(strip.set_view(bad, bad, bad), furthest, "{bad}");
        assert_eq!(strip.view(), view, "{bad}");
    }
    for zoom in [0.0, -0.0, -1.0] {
        strip.set_view(390.0, 100.0, zoom);
        assert_eq!(strip.view(), view, "{zoom}");
    }
    // A strip with no room, as one is before it is laid out.
    for none in [0.0, -36.0] {
        assert_eq!(strip.set_view(none, none, 0.001), furthest);
        assert_eq!((strip.view().width, strip.view().shown), (0.0, 0.0));
        assert_eq!(strip.scroll_to(-1_000.0), -160.0);
        assert_eq!(strip.set_view(390.0, 100.0, 0.001), furthest);
    }
}

#[test]
fn places_that_are_not_numbers_move_nothing() {
    let mut strip = StripTouch::new();
    strip.set_lanes(some_lanes(), Some(RowGroup::Overlays));
    strip.set_view(390.0, 100.0, 0.001);
    assert_eq!(strip.scroll_to(-20.0), -20.0);
    assert_eq!(strip.scroll_to(f64::NAN), -20.0);
    assert_eq!(strip.scroll_to(f64::INFINITY), 0.0);
    assert_eq!(strip.scroll_to(f64::NEG_INFINITY), -60.0);
    assert_eq!(strip.scroll_to(0.0), 0.0);
    let held = SegmentId::new("a");
    assert_eq!(
        strip.drop_spot(&held, 1, f64::NAN),
        strip.drop_spot(&held, 1, 0.0)
    );
    assert_eq!(
        strip.drop_spot(&held, 1, f64::INFINITY),
        DropSpot {
            row: 2,
            between: true
        }
    );
}

/// Fewer rows, or a taller strip, pull the scroll back with them.
#[test]
fn the_scroll_stays_in_the_limits_as_they_change() {
    let mut strip = StripTouch::new();
    strip.set_view(390.0, 100.0, 0.001);
    strip.set_lanes(some_lanes(), Some(RowGroup::Overlays));
    assert_eq!(strip.scroll_to(-60.0), -60.0);
    assert_eq!(strip.set_view(390.0, 130.0, 0.001), -30.0);
    assert_eq!(strip.set_focus(Some(RowGroup::Audio)).scroll, 0.0);
    assert_eq!(strip.set_view(390.0, 500.0, 0.001), 0.0);
}

/// Clips off the ends of time are drawn without going round.
#[test]
fn clips_at_the_ends_of_time_do_not_overflow() {
    let mut strip = StripTouch::new();
    let lanes = vec![
        main_lane(vec![clip("m", 0, 1)]),
        overlay("o", vec![clip("a", 0, 1)]),
        song("s1", vec![clip("late", i64::MAX - 1, i64::MAX)]),
        song("s2", vec![clip("back", i64::MIN, i64::MIN)]),
    ];
    let rows = strip.set_lanes(lanes, None);
    let drawn = &rows.rows[2].merged.as_ref().unwrap().clips;
    assert_eq!(drawn[0].id.as_str(), "back");
    let lines = strip.set_focus(Some(RowGroup::Overlays)).lines;
    assert_eq!(
        lines[0].spans,
        [(Micros(i64::MAX - 1), Micros(i64::MAX))],
        "a clip that covers no time is left out"
    );
}
