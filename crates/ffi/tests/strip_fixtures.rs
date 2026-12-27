//! What the phones' own strip code answered before it moved here.
//!
//! `tests/data/strip` holds one grid of questions, asked of the Swift and
//! the Kotlin functions copied word for word from the commit each file
//! names. Where the phones agree there is one answer; where they do not,
//! both are kept, with why. These tests check that the record is whole and
//! that it was asked about the rows Rust gives today.

#![cfg(test)]

use std::collections::{BTreeMap, BTreeSet};

use cutlass_editor::{RowGroup, StackClip, grouped_rows, stack_clips};
use serde_json::Value;

const ROWS: &str = include_str!("data/strip/rows.json");
const HELD: &str = include_str!("data/strip/held.json");
const REORDER: &str = include_str!("data/strip/reorder.json");

fn cases(text: &str) -> Vec<Value> {
    let file: Value = serde_json::from_str(text).unwrap();
    file["cases"].as_array().unwrap().clone()
}

fn all_cases() -> Vec<Value> {
    [ROWS, HELD, REORDER].into_iter().flat_map(cases).collect()
}

/// The cases of `text` recorded as covering `what`; at least one.
fn covering(text: &str, what: &str) -> Vec<Value> {
    let found: Vec<Value> = cases(text)
        .into_iter()
        .filter(|case| list(&case["covers"]).iter().any(|cover| cover == what))
        .collect();
    assert!(!found.is_empty(), "no case covers {what}");
    found
}

fn list(value: &Value) -> &[Value] {
    value.as_array().unwrap()
}

fn number(value: &Value) -> f64 {
    value.as_f64().unwrap()
}

/// Where the phones differ under `value`: the field, why, and both answers.
fn differences(field: &str, value: &Value, found: &mut Vec<(String, String, Value, Value)>) {
    match value {
        Value::Object(fields) if fields.contains_key("iphone") => {
            assert_eq!(fields.len(), 3, "{field}: {value}");
            let why = fields["why"].as_str().unwrap().to_owned();
            assert_ne!(fields["iphone"], fields["android"], "{field}");
            found.push((
                field.to_owned(),
                why,
                fields["iphone"].clone(),
                fields["android"].clone(),
            ));
        }
        Value::Object(fields) => {
            for (name, inner) in fields {
                differences(name, inner, found);
            }
        }
        Value::Array(items) => {
            for item in items {
                differences(field, item, found);
            }
        }
        _ => {}
    }
}

#[test]
fn every_file_says_where_its_answers_came_from() {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/strip");
    let mut files: Vec<String> = std::fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    files.sort();
    assert_eq!(files, ["held.json", "reorder.json", "rows.json"]);

    let mut names = BTreeSet::new();
    for text in [ROWS, HELD, REORDER] {
        let file: Value = serde_json::from_str(text).unwrap();
        let from = &file["from"];
        assert!(from["commit"].as_str().unwrap().len() >= 9);
        assert!(!list(&from["functions"]).is_empty());
        for case in list(&file["cases"]) {
            let name = case["name"].as_str().unwrap();
            assert!(names.insert(name.to_owned()), "two cases named {name}");
            assert!(!list(&case["covers"]).is_empty(), "{name}");
            assert!(case["in"].is_object(), "{name}");
            assert!(
                case["answer"].as_object().is_some_and(|a| !a.is_empty()),
                "{name}"
            );
        }
    }
}

/// Every drop recorded in `case`: where it was drawn and where Rust is told
/// it goes, each a row and whether it is the gap above it.
fn drops(case: &Value) -> Vec<(u64, bool, u64, bool)> {
    let asked = list(&case["in"]["drops"]);
    let answered = list(&case["answer"]["drops"]);
    assert_eq!(asked.len(), answered.len());
    asked
        .iter()
        .zip(answered)
        .flat_map(|(asked, answered)| {
            assert_eq!(list(&asked["dy"]).len(), list(answered).len());
            list(answered).iter().map(|spot| {
                (
                    spot[0].as_u64().unwrap(),
                    spot[1].as_bool().unwrap(),
                    spot[2].as_u64().unwrap(),
                    spot[3].as_bool().unwrap(),
                )
            })
        })
        .collect()
}

#[test]
fn the_rows_cover_drops_scrolling_and_focus() {
    for case in covering(ROWS, "drop on a row") {
        assert!(drops(&case).iter().any(|spot| !spot.1), "{}", case["name"]);
    }
    for case in covering(ROWS, "drop between rows") {
        assert!(drops(&case).iter().any(|spot| spot.1), "{}", case["name"]);
    }
    let opened = covering(ROWS, "drop between rows")
        .iter()
        .flat_map(drops)
        .any(|spot| spot.3);
    assert!(opened, "no drop opens a row");

    for case in covering(ROWS, "behind main with the rows scrolled") {
        assert!(number(&case["answer"]["scroll"]) < 0.0, "{}", case["name"]);
        // Main covers the rows behind it, so it still takes the drop.
        assert!(
            drops(&case)
                .iter()
                .any(|spot| (spot.0, spot.1) == (0, false))
        );
    }
    let mut clamped = [false; 2];
    for case in covering(ROWS, "scroll limits") {
        let asked = number(&case["in"]["scroll"]);
        let kept = number(&case["answer"]["scroll"]);
        clamped[0] |= asked > 0.0 && kept == 0.0;
        clamped[1] |= asked < kept;
        assert!(asked != kept, "{}", case["name"]);
    }
    assert_eq!(clamped, [true; 2], "both scroll limits");

    for case in covering(ROWS, "summary row") {
        let summary = |row: &Value| row["summary"] == true;
        assert!(list(&case["answer"]["rows"]).iter().any(summary));
    }
    for case in covering(ROWS, "focus on") {
        assert_eq!(case["answer"]["focused"], true, "{}", case["name"]);
    }
    for case in covering(ROWS, "focus off") {
        assert_eq!(case["answer"]["focused"], false, "{}", case["name"]);
    }
    covering(ROWS, "focus on a kind with no row");
    for case in covering(ROWS, "new-row line") {
        assert_eq!(
            list(&case["in"]["gaps"]).len(),
            list(&case["answer"]["gaps"]).len()
        );
    }
}

#[test]
fn the_held_clips_cover_the_sides_trims_and_late_answers() {
    // A finger near a side slides time only once it has led 12 points there.
    for case in covering(HELD, "near a side with the lead") {
        let points = list(&case["in"]["sides"]);
        let answers = list(&case["answer"]["sides"]);
        assert_eq!(points.len(), answers.len());
        let width = number(&case["in"]["strip_width"]);
        let mut slid = [0; 2];
        let mut still = 0;
        for (point, answer) in points.iter().zip(answers) {
            let near = number(&point[0]) < 32.0 || width - number(&point[0]) < 32.0;
            let led = (number(&point[0]) - number(&point[1])).abs();
            // The two that sit on the lead itself may round apart.
            let Some(speed) = answer["speed"].as_f64() else {
                assert!((led - 12.0).abs() < 1e-6);
                continue;
            };
            slid[0] += usize::from(speed < 0.0);
            slid[1] += usize::from(speed > 0.0);
            still += usize::from(near && led < 11.95 && speed == 0.0);
        }
        assert!(slid[0] > 0 && slid[1] > 0 && still > 0, "{}", case["name"]);
    }
    covering(HELD, "near a side without the lead");

    for case in covering(HELD, "long clip zoomed in") {
        let size = number(&case["in"]["pixel_size"]);
        let clip = &case["in"]["clip"];
        let length = list(&case["in"]["lanes"])
            .iter()
            .flat_map(|lane| list(&lane["clips"]))
            .find(|held| held[0] == *clip)
            .map(|held| number(&held[2]))
            .unwrap();
        assert!(length * size > 100_000.0, "{}", case["name"]);
    }
    for case in covering(HELD, "trim past the media's end") {
        // Pulled back to where the media stops, with no line to show.
        assert!(number(&case["answer"]["shift"]).abs() > 100.0);
        assert!(case["answer"]["line_us"].is_null());
        assert_ne!(case["answer"]["edge_us"], case["answer"]["drop_us"]);
    }
    for case in covering(HELD, "least width") {
        assert_eq!(number(&case["answer"]["width"]), 4.0, "{}", case["name"]);
    }
    for case in covering(HELD, "main row packed behind a trimmed end") {
        assert_eq!(list(&case["answer"]["pushed"]).len(), 3);
    }
    for case in covering(HELD, "start of the first main clip pulled out") {
        assert!(number(&case["answer"]["lead"]) < 0.0, "{}", case["name"]);
    }
    for case in covering(HELD, "late snap for an old drag") {
        assert_eq!(
            list(&case["in"]["steps"]).len(),
            list(&case["answer"]["steps"]).len()
        );
    }
    let mut grabs = BTreeSet::new();
    for case in covering(HELD, "snapped") {
        grabs.insert(case["in"]["grab"].as_str().unwrap().to_owned());
    }
    assert_eq!(grabs.len(), 3, "{grabs:?}");
    covering(HELD, "time slid under the clip");
}

fn main_clips(case: &Value) -> usize {
    list(&case["in"]["lanes"])
        .iter()
        .find(|lane| lane["main"] == true)
        .map_or(0, |lane| list(&lane["clips"]).len())
}

#[test]
fn the_squares_cover_one_clip_many_and_exact_halves() {
    for case in covering(REORDER, "one clip") {
        assert_eq!(main_clips(&case), 1, "{}", case["name"]);
    }
    let many = covering(REORDER, "many clips");
    assert!(many.iter().any(|case| main_clips(case) == 40));
    covering(REORDER, "where the squares gather");
    covering(REORDER, "long clip zoomed in");
    covering(REORDER, "the held clip has gone");

    let mut halves = [0; 2];
    for case in covering(REORDER, "exact half squares, left") {
        let press = number(&case["in"]["press"]);
        for (point, answer) in list(&case["in"]["points"])
            .iter()
            .zip(list(&case["answer"]["points"]))
        {
            let steps = (number(&answer["held"]) - press - number(&point[1])) / 58.0;
            if steps.fract().abs() == 0.5 {
                halves[usize::from(steps > 0.0)] += 1;
            }
        }
    }
    assert!(halves[0] >= 3 && halves[1] >= 3, "{halves:?}");

    let mut scrolled = [false; 2];
    for case in covering(REORDER, "scrolling near a side") {
        for (point, answer) in list(&case["in"]["points"])
            .iter()
            .zip(list(&case["answer"]["points"]))
        {
            let moved = number(&answer["scrolled"]) - number(&point[1]);
            scrolled[0] |= moved < 0.0;
            scrolled[1] |= moved > 0.0;
        }
    }
    assert_eq!(scrolled, [true; 2]);
}

/// The phones are known to differ in these ways and no others. A shared
/// strip has to pick a side in each.
#[test]
fn the_phones_differ_only_where_it_is_known() {
    let mut rules: BTreeMap<String, usize> = BTreeMap::new();
    let mut rounded: BTreeMap<String, usize> = BTreeMap::new();
    for case in all_cases() {
        let mut found = Vec::new();
        differences("", &case["answer"], &mut found);
        for (field, why, iphone, android) in found {
            match why.as_str() {
                "rule" => {
                    if field == "place" {
                        // Swift rounds a half away from zero, Kotlin up.
                        assert_eq!(number(&android) - number(&iphone), 1.0);
                    }
                    *rules.entry(field).or_default() += 1;
                }
                "rounding" => {
                    if ["width", "on_screen"].contains(&field.as_str()) {
                        // 32-bit points on an hour zoomed all the way in.
                        assert!((number(&iphone) - number(&android)).abs() < 1.0);
                    }
                    *rounded.entry(field).or_default() += 1;
                }
                other => panic!("{}: {other}", case["name"]),
            }
        }
    }
    // `clips`: one clip id on two lanes of a kind, which no project has.
    assert_eq!(
        rules.keys().collect::<Vec<_>>(),
        ["clips", "place", "slots"]
    );
    // `speed` and `playhead_us`: a finger exactly 12 points from its start.
    assert_eq!(
        rounded.keys().collect::<Vec<_>>(),
        ["on_screen", "playhead_us", "shown_us", "speed", "width"]
    );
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

/// The phones were handed the rows by the program that asked them, so
/// those must be the rows Rust gives.
#[test]
fn the_phones_were_asked_about_the_rows_rust_gives() {
    for case in cases(ROWS) {
        let lanes = list(&case["in"]["lanes"]);
        let kinds: Vec<_> = lanes
            .iter()
            .map(|lane| (group(&lane["group"]), lane["main"] == true))
            .collect();
        let rows = grouped_rows(&kinds, group(&case["in"]["focus"]));
        let asked = list(&case["in"]["grouped"]);
        assert_eq!(rows.len(), asked.len(), "{}", case["name"]);
        for (row, asked) in rows.iter().zip(asked) {
            assert_eq!(serde_json::json!(row.lanes), asked["lanes"]);
            assert_eq!(row.group, group(&asked["group"]));
            assert_eq!(row.summary, asked["summary"] == true);
            let clips: Vec<(usize, &Value)> = row
                .lanes
                .iter()
                .enumerate()
                .flat_map(|(place, lane)| {
                    list(&lanes[*lane]["clips"])
                        .iter()
                        .map(move |clip| (place, clip))
                })
                .filter(|_| row.summary)
                .collect();
            let spans: Vec<StackClip> = clips
                .iter()
                .map(|(lane, clip)| {
                    let start = clip[1].as_i64().unwrap();
                    StackClip {
                        lane: *lane,
                        start,
                        end: start + clip[2].as_i64().unwrap(),
                    }
                })
                .collect();
            let stack = stack_clips(&spans);
            let order: Vec<&Value> = stack.iter().map(|(clip, _)| &clips[*clip].1[0]).collect();
            let stacked: Vec<&Value> = stack
                .iter()
                .filter(|(_, stacked)| *stacked)
                .map(|(clip, _)| &clips[*clip].1[0])
                .collect();
            assert_eq!(serde_json::json!(order), asked["order"], "{}", case["name"]);
            assert_eq!(serde_json::json!(stacked), asked["stacked"]);
        }
    }
}
