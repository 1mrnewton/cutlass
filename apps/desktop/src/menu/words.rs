//! The menus' words in another language: each row of each table is a message,
//! and a stretched one is drawn whole.

use cutlass_i18n::{Language, within};

use super::*;

const TABLES: &[&[Entry<'static>]] = &[
    VIDEO,
    VIDEO_SILENT,
    VIDEO_COMPOUND,
    VIDEO_COMPOUND_SILENT,
    VIDEO_MULTICAM,
    VIDEO_MULTICAM_SILENT,
    MODEL,
    AUDIO,
    TEXT,
    STICKER,
    EFFECT,
    FILTER,
    ADJUST,
    COMPOSITION,
    OTHER,
    MULTI,
    MULTI_SOUND,
    MULTI_COMPOUND,
    MULTI_SOUND_COMPOUND,
    GAP_ROW,
    TRACK_HEAD,
    LIBRARY_CARD,
    LIBRARY_CARD_PROXIED,
    LIBRARY_FOLDER,
    OWN_STICKER,
    LIBRARY_EMPTY,
];

fn stretched() -> Language {
    Language::from_tag("en-XA").expect("a debug build has it")
}

fn bracketed(words: &str) -> bool {
    words.starts_with('[') && words.ends_with(']')
}

fn items<'a>(entries: &'a [Entry<'a>]) -> impl Iterator<Item = &'a Item<'a>> {
    entries.iter().filter_map(|entry| match entry {
        Entry::Item(item) => Some(item),
        Entry::Separator => None,
    })
}

/// Every table, and every submenu in one.
fn every_menu() -> Vec<&'static [Entry<'static>]> {
    let submenus = TABLES
        .iter()
        .flat_map(|table| items(table))
        .map(|item| item.children)
        .filter(|children| !children.is_empty());
    TABLES.iter().copied().chain(submenus).collect()
}

/// The words drawn in `shape`, with where they are.
fn words(shape: &egui::Shape, into: &mut Vec<(String, Rect)>) {
    match shape {
        egui::Shape::Text(text) => {
            into.push((text.galley.text().to_owned(), text.visual_bounding_rect()));
        }
        egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| words(shape, into)),
        _ => {}
    }
}

/// Draw `entries` as a menu, and give its panel and the words in it.
fn drawn(entries: &'static [Entry<'static>]) -> (Rect, Vec<(String, Rect)>) {
    let ctx = Context::default();
    let mut panel = Rect::NOTHING;
    let mut found = Vec::new();
    // The first pass learns the fonts.
    for _ in 0..2 {
        let mut output = ctx.run_ui(
            egui::RawInput {
                // Tall enough that the longest menu does not have to scroll.
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 1400.0))),
                ..Default::default()
            },
            |ui| {
                let (_, rects) = show_in(
                    ui.ctx(),
                    Id::unique("words"),
                    ui.ctx().content_rect().shrink(EDGE),
                    Pos2::new(40.0, 40.0),
                    entries,
                    &|_| true,
                );
                panel = rects[0];
            },
        );
        output.textures_delta.clear();
        found.clear();
        for clipped in &output.shapes {
            words(&clipped.shape, &mut found);
        }
    }
    (panel, found)
}

/// An id English lacks would show its own words, without the brackets.
#[test]
fn every_row_the_app_names_is_a_message() {
    for menu in every_menu() {
        for item in items(menu) {
            assert!(matches!(item.label, Label::Id(_)), "{item:?}");
            let english = item.label.text();
            assert!(!english.is_empty() && !bracketed(english), "{item:?}");
            let words = within(stretched(), || item.label.text());
            assert!(bracketed(words), "{:?} shows {words}", item.label);
        }
    }
}

#[test]
fn a_stretched_menu_draws_every_row_whole_and_none_in_english() {
    let english: Vec<&str> = every_menu()
        .into_iter()
        .flat_map(items)
        .map(|item| item.label.text())
        .chain([t!("menu-later")])
        .collect();
    for menu in every_menu() {
        let (panel, found, rows, later) = within(stretched(), || {
            let (panel, found) = drawn(menu);
            let rows: Vec<&str> = items(menu).map(|item| item.label.text()).collect();
            (panel, found, rows, t!("menu-later"))
        });
        let key_names: Vec<&str> = items(menu)
            .flat_map(|item| keys(item.shortcut, MAC))
            .filter_map(|key| match key {
                Key::Text(name) => Some(name),
                _ => None,
            })
            .collect();
        let drawn_as = |words: &str| found.iter().filter(|(text, _)| text == words).count();
        for row in &rows {
            assert_eq!(drawn_as(row), 1, "{row} in {found:?}");
        }
        assert_eq!(
            drawn_as(later),
            items(menu).filter(|item| !item.built).count()
        );
        for (index, (text, rect)) in found.iter().enumerate() {
            assert!(!english.contains(&text.as_str()), "{text} is English");
            assert!(
                bracketed(text) || key_names.contains(&text.as_str()),
                "{text} is neither a message nor a key"
            );
            assert!(
                panel.contains_rect(*rect),
                "{text} at {rect:?} leaves the menu at {panel:?}"
            );
            for (other, beside) in &found[index + 1..] {
                assert!(
                    !rect.shrink(1.0).intersects(beside.shrink(1.0)),
                    "{text} runs into {other}"
                );
            }
        }
    }
}

#[test]
fn a_name_made_at_run_time_stays_as_it_is() {
    let Entry::Item(item) = named("edit-effects:0", "Glow & menu-copy") else {
        unreachable!("a named row is an item");
    };
    assert_eq!(item.label, Label::Text("Glow & menu-copy"));
    assert_eq!(
        within(stretched(), || item.label.text()),
        "Glow & menu-copy"
    );
    let notice = |name: &str| t!("menu-not-built", name = name);
    assert_eq!(notice("Glow"), "Glow is not built yet");
}
