//! Every control on the window's screens has a name a screen reader reads,
//! and the words around them are light enough to read.

use cutlass_model::{
    MaterialAudio, MaterialVideo, Micros, Segment, SegmentId, TimeRange, Track, TrackType,
};
use cutlass_settings::Settings;
use egui::accesskit::Action;
use egui_kittest::kittest::{NodeT as _, Queryable as _, by};

use super::{SettingsTab, Shelf, ViewState, cover, inspector, show, template};
use crate::shell::Shell;
use crate::tokens;

type Window<'a> = egui_kittest::Harness<'a, (Shell, ViewState)>;

/// A project with two video clips that touch and a sound, their files gone.
fn project(folder: &std::path::Path) {
    let mut draft = cutlass_model::Draft::empty("Lake");
    draft.canvas_config.width = 1920;
    draft.canvas_config.height = 1080;
    draft.duration = Micros(4_000_000);
    draft.materials.videos.push(MaterialVideo {
        id: "movie".into(),
        width: 1920,
        height: 1080,
        duration: Micros(4_000_000),
        path: "missing.mp4".into(),
        ..MaterialVideo::default()
    });
    draft.materials.audios.push(MaterialAudio {
        id: "song".into(),
        duration: Micros(4_000_000),
        path: "missing.wav".into(),
        ..MaterialAudio::default()
    });
    for (id, start) in [("first", 0), ("second", 2_000_000)] {
        let mut clip = Segment::new(id, "movie", TimeRange::new(start, 2_000_000));
        clip.source_range = Some(TimeRange::new(start, 2_000_000));
        draft.tracks[0].segments.push(clip);
    }
    let mut sound = Track::main("sound");
    sound.kind = TrackType::Audio;
    let mut clip = Segment::new("song", "song", TimeRange::new(0, 4_000_000));
    clip.source_range = Some(TimeRange::new(0, 4_000_000));
    sound.segments.push(clip);
    draft.tracks.push(sound);
    cutlass_store::Folder::new(draft).save(folder).unwrap();
}

fn window<'a>(name: &str) -> (Window<'a>, std::path::PathBuf) {
    let root = std::env::temp_dir().join(format!("cutlass-names-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let folder = root.join("Lake");
    project(&folder);
    let (decoders, encoders) = crate::register_codecs();
    let mut shell = Shell::new(decoders, encoders, Settings::default());
    shell.open_folder(&folder).unwrap();
    let mut view = ViewState::new();
    view.projects_root = Some(root.clone());
    let mut window = egui_kittest::Harness::builder()
        .with_size(egui::Vec2::new(1440.0, 900.0))
        .build_ui_state(
            |ui, (shell, view): &mut (Shell, ViewState)| show(shell, ui, view, None),
            (shell, view),
        );
    window.run_steps(3);
    (window, root)
}

/// The controls shown that take a click and the keyboard and have no name.
/// Returns how many controls there are.
fn unnamed(window: &mut Window<'_>, screen: &str, bad: &mut Vec<String>) -> usize {
    window.run_steps(3);
    let mut controls = 0;
    for node in window.query_all(by().predicate(|node| {
        let data = node.data();
        data.supports_action(Action::Click) && data.supports_action(Action::Focus)
    })) {
        controls += 1;
        let node = node.accesskit_node();
        if node.label().is_none_or(|label| label.trim().is_empty()) {
            let place = node.bounding_box();
            bad.push(format!("{screen}: {:?} {place:?}", node.role()));
        }
    }
    controls
}

fn assert_named(bad: &mut Vec<String>) {
    bad.sort();
    bad.dedup();
    assert!(bad.is_empty(), "{} unnamed:\n{}", bad.len(), bad.join("\n"));
}

#[test]
fn every_control_at_home_has_a_name() {
    let (mut window, root) = window("home");
    window.state_mut().0.close_project().unwrap();
    let mut bad = Vec::new();
    assert!(unnamed(&mut window, "projects", &mut bad) >= 5);
    assert!(
        window.query_by_label("Lake").is_some(),
        "the project's card"
    );
    window.state_mut().1.template.tab = template::HomeTab::Templates;
    unnamed(&mut window, "templates", &mut bad);
    window.state_mut().1.template.tab = template::HomeTab::Trash;
    unnamed(&mut window, "trash", &mut bad);
    assert_named(&mut bad);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn every_control_around_the_timeline_and_the_preview_has_a_name() {
    let (mut window, root) = window("editor");
    let mut bad = Vec::new();
    for shelf in Shelf::ALL {
        window.state_mut().1.library_shelf = shelf;
        let controls = unnamed(&mut window, shelf.label(), &mut bad);
        assert!(controls > 40, "{}: {controls}", shelf.label());
    }
    let _ = window.get_by_label("Play");
    let _ = window.get_by_label("Export still frame");
    window.state_mut().0.play();
    let _ = {
        window.run_steps(1);
        window.get_by_label("Pause")
    };
    window.state_mut().0.pause();
    let (shell, view) = window.state_mut();
    view.assistant.open = true;
    shell.mark_playhead().unwrap();
    unnamed(&mut window, "assistant and marker", &mut bad);
    let (shell, view) = window.state_mut();
    view.assistant.open = false;
    shell.toggle_blade();
    unnamed(&mut window, "split tool", &mut bad);
    let (shell, _) = window.state_mut();
    shell.clear_blade();
    shell.start_drawing().unwrap();
    unnamed(&mut window, "drawing", &mut bad);
    let (shell, view) = window.state_mut();
    shell.stop_drawing();
    view.preview_full = true;
    unnamed(&mut window, "full screen", &mut bad);
    assert_named(&mut bad);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn every_control_in_the_inspector_has_a_name() {
    let (mut window, root) = window("inspector");
    let mut bad = Vec::new();
    type Add = fn(&mut Shell);
    let cards: [(&str, Add); 7] = [
        ("video", |shell| shell.select(Some(SegmentId::new("first")))),
        ("sound", |shell| shell.select(Some(SegmentId::new("song")))),
        ("title", |shell| {
            let card = cutlass_editor::TITLE_STYLES[0].card_id();
            shell.add_title(&card).unwrap();
        }),
        ("shape", |shell| shell.add_shape("shape:Rectangle").unwrap()),
        ("sticker", |shell| {
            shell.add_sticker("sticker:heart").unwrap();
        }),
        ("adjustment", |shell| shell.add_adjustment().unwrap()),
        ("nothing", |shell| shell.select(None)),
    ];
    for (clip, pick) in cards {
        pick(&mut window.state_mut().0);
        walk_inspector(&mut window, clip, &mut bad);
    }
    assert_named(&mut bad);
    let _ = std::fs::remove_dir_all(&root);
}

/// Walk every tab and page of the inspector for the selected clip, its
/// folds opened, and note the controls with no name.
fn walk_inspector(window: &mut Window<'_>, clip: &str, bad: &mut Vec<String>) {
    window.run_steps(2);
    let shell = &window.state().0;
    let tabs = shell
        .panel()
        .map_or(1, |panel| inspector::tab_labels(panel).len());
    for tab in 0..tabs {
        for page in 0..4 {
            let inspector = &mut window.state_mut().1.inspector;
            (inspector.tab, inspector.page) = (tab, page);
            window.run_steps(2);
            // Unfold what is folded, by the names of the folds.
            for _ in 0..30 {
                let Some(fold) = window
                    .query_all(by().predicate(|node| {
                        node.label().is_some_and(|name| name.starts_with("Show "))
                            && node.data().supports_action(Action::Click)
                            && node
                                .bounding_box()
                                .is_some_and(|at| at.x0 > 1000.0 && at.width() < 14.0)
                    }))
                    .next()
                else {
                    break;
                };
                fold.click_accesskit();
                window.run_steps(2);
            }
            unnamed(window, &format!("{clip} {tab} {page}"), bad);
        }
    }
}

/// The text boxes shown, by name.
fn text_boxes(window: &Window<'_>) -> Vec<String> {
    window
        .query_all(by().predicate(|node| {
            matches!(
                node.role(),
                egui::accesskit::Role::TextInput | egui::accesskit::Role::MultilineTextInput
            )
        }))
        .map(|node| node.accesskit_node().label().unwrap_or_default())
        .collect()
}

#[test]
fn every_text_box_of_a_caption_and_of_a_rename_has_a_name() {
    let (mut window, root) = window("typing");
    let mut bad = Vec::new();

    // A caption read from a file: one box per paragraph and, under Words,
    // one per word.
    let file = root.join("said.srt");
    std::fs::write(&file, "1\n00:00:00,500 --> 00:00:02,000\nHello there\n").unwrap();
    let (shell, _) = window.state_mut();
    shell.import_captions(&file).unwrap();
    let caption = shell
        .draft()
        .and_then(|draft| {
            draft
                .tracks
                .iter()
                .filter(|track| track.kind == TrackType::Text)
                .flat_map(|track| &track.segments)
                .next()
                .map(|segment| segment.id.clone())
        })
        .expect("the caption");
    shell.select(Some(caption));
    walk_inspector(&mut window, "caption", &mut bad);
    // Its Text tab, after the list of captions.
    let inspector = &mut window.state_mut().1.inspector;
    (inspector.tab, inspector.page) = (1, 0);
    window.run_steps(2);
    assert!(
        text_boxes(&window).contains(&"Paragraph 1".to_owned()),
        "{:?}",
        text_boxes(&window)
    );
    window
        .query_all(by().predicate(|node| {
            node.label().is_some_and(|name| name == "Words")
                && node.data().supports_action(Action::Click)
        }))
        .next()
        .expect("the Words fold")
        .click_accesskit();
    unnamed(&mut window, "caption words", &mut bad);
    let words = text_boxes(&window)
        .iter()
        .filter(|name| name.starts_with("Word at "))
        .count();
    assert_eq!(words, 2, "{:?}", text_boxes(&window));

    // A track's name as it is typed over.
    let (shell, view) = window.state_mut();
    shell.select(None);
    let track = shell.lanes()[0].track_id.clone();
    view.renaming = Some((track, "Shots".to_owned()));
    unnamed(&mut window, "track name", &mut bad);
    assert!(
        text_boxes(&window).contains(&"Track name".to_owned()),
        "{:?}",
        text_boxes(&window)
    );

    // A media folder's name as it is typed over.
    let (shell, view) = window.state_mut();
    view.renaming = None;
    view.library_shelf = Shelf::Media;
    let folder = shell.new_library_folder("", &[]).unwrap();
    view.library_renaming = Some((folder, "Takes".to_owned()));
    unnamed(&mut window, "folder name", &mut bad);
    assert!(
        text_boxes(&window).contains(&"Folder name".to_owned()),
        "{:?}",
        text_boxes(&window)
    );
    assert_named(&mut bad);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn every_control_in_the_dialogs_has_a_name() {
    let (mut window, root) = window("dialogs");
    let mut bad = Vec::new();
    for tab in [
        SettingsTab::General,
        SettingsTab::Assistant,
        SettingsTab::Shortcuts,
    ] {
        let view = &mut window.state_mut().1;
        view.settings_open = true;
        view.settings_tab = tab;
        unnamed(&mut window, &format!("settings {tab:?}"), &mut bad);
    }
    window.state_mut().1.settings_open = false;
    window.state_mut().1.export_open = true;
    unnamed(&mut window, "export", &mut bad);
    let (shell, view) = window.state_mut();
    view.export_open = false;
    view.project_dialog = shell.draft().map(cutlass_editor::project_settings);
    unnamed(&mut window, "project settings", &mut bad);
    // A picker reads as its row and its value, and so do its choices.
    window
        .get_by_role_and_label(egui::accesskit::Role::ComboBox, "Ratio")
        .click();
    unnamed(&mut window, "a picker", &mut bad);
    let _ = window.get_by_label("16:9");
    window.state_mut().1.project_performance = true;
    unnamed(&mut window, "performance", &mut bad);
    let _ = window.get_by_role_and_label(egui::accesskit::Role::CheckBox, "Proxy");
    let (shell, view) = window.state_mut();
    view.project_dialog = None;
    view.cover = Some(cover::CoverDialog::open(shell));
    unnamed(&mut window, "cover", &mut bad);
    let view = &mut window.state_mut().1;
    view.cover = None;
    view.clearing_history = true;
    unnamed(&mut window, "clear history", &mut bad);
    let (shell, view) = window.state_mut();
    view.clearing_history = false;
    view.template.open_save(shell);
    unnamed(&mut window, "save as template", &mut bad);
    let view = &mut window.state_mut().1;
    view.template.save = None;
    view.licenses = Some(cutlass_licenses::notices());
    unnamed(&mut window, "licenses", &mut bad);
    assert_named(&mut bad);
    let _ = std::fs::remove_dir_all(&root);
}

/// Words drawn in the faintest ink, which is for what cannot be used.
fn faint_words(window: &mut Window<'_>, screen: &str, found: &mut Vec<String>) {
    fn walk(shape: &egui::Shape, screen: &str, found: &mut Vec<String>) {
        match shape {
            egui::Shape::Vec(shapes) => shapes.iter().for_each(|each| walk(each, screen, found)),
            egui::Shape::Text(text) => {
                let own = |color| match color {
                    egui::Color32::PLACEHOLDER => text.fallback_color,
                    color => color,
                };
                let faint = match text.override_text_color {
                    Some(color) => color == tokens::FAINT,
                    None => (text.galley.job.sections.iter())
                        .any(|section| own(section.format.color) == tokens::FAINT),
                };
                let words = text.galley.text();
                if faint && words.chars().any(char::is_alphanumeric) {
                    found.push(format!("{screen}: {words}"));
                }
            }
            _ => {}
        }
    }
    window.run_steps(3);
    for clipped in &window.output().shapes {
        walk(&clipped.shape, screen, found);
    }
}

#[test]
fn words_people_need_are_never_in_the_faintest_ink() {
    let (mut window, root) = window("faint");
    let mut found = Vec::new();
    for shelf in Shelf::ALL {
        window.state_mut().1.library_shelf = shelf;
        faint_words(&mut window, shelf.label(), &mut found);
    }
    window.state_mut().0.select(Some(SegmentId::new("first")));
    faint_words(&mut window, "inspector", &mut found);
    window.state_mut().1.assistant.open = true;
    faint_words(&mut window, "assistant", &mut found);
    window.state_mut().1.assistant.open = false;
    for tab in [
        SettingsTab::General,
        SettingsTab::Assistant,
        SettingsTab::Shortcuts,
    ] {
        let view = &mut window.state_mut().1;
        view.settings_open = true;
        view.settings_tab = tab;
        faint_words(&mut window, &format!("settings {tab:?}"), &mut found);
    }
    let (shell, view) = window.state_mut();
    view.settings_open = false;
    view.project_dialog = shell.draft().map(cutlass_editor::project_settings);
    faint_words(&mut window, "project settings", &mut found);
    window.state_mut().1.project_performance = true;
    faint_words(&mut window, "performance", &mut found);
    let view = &mut window.state_mut().1;
    view.project_dialog = None;
    view.export_open = true;
    faint_words(&mut window, "export", &mut found);
    let view = &mut window.state_mut().1;
    view.export_open = false;
    view.licenses = Some(cutlass_licenses::notices());
    faint_words(&mut window, "licenses", &mut found);
    window.state_mut().1.licenses = None;
    window.state_mut().0.close_project().unwrap();
    faint_words(&mut window, "home", &mut found);
    found.sort();
    found.dedup();
    assert!(found.is_empty(), "too faint:\n{}", found.join("\n"));
    let _ = std::fs::remove_dir_all(&root);
}
