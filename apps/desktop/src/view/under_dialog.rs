//! Whether a dialog is up over the window. A dialog's scrim takes only the
//! pointer, so whoever runs a key or a menu bar item on the project asks
//! here first: a Backspace pressed in Export must not delete the clip behind
//! it.

use super::ViewState;
use crate::shell::Shell;

/// Whether a dialog or sheet is up over the window, so a key or a menu item
/// must not edit, play or select what lies under it. Every dialog the window
/// draws is named here; the ones over the project count only where they are
/// drawn, on the editing layout.
pub(super) fn under_dialog(shell: &Shell, view: &ViewState) -> bool {
    let over_window = view.settings_open
        || view.licenses.is_some()
        || view.approval.is_some()
        || view.linkage_kinds.is_some()
        || shell.wants_speech_model()
        || shell.wants_voice_model()
        || shell.update_offer().is_some()
        || view.asking_quit
        || view.deleting_project.is_some();
    let over_project = !view.preview_full
        && shell.draft().is_some()
        && (view.export_open
            || view.clearing_history
            || view.project_dialog.is_some()
            || view.cover.is_some()
            || view.template.save.is_some()
            || shell.asked_transition().is_some());
    over_window || over_project
}

#[cfg(test)]
mod tests {
    use egui::{Pos2, Rect, Vec2};

    use super::super::{Approval, ViewState, cover, menu_chosen, show};
    use crate::shell::Shell;
    use cutlass_model::SegmentId;
    use cutlass_settings::Settings;
    use egui_kittest::kittest::Queryable as _;

    /// A project with one selected clip, in a window that has drawn twice.
    fn stage(name: &str) -> (std::path::PathBuf, Shell, ViewState, egui::Context) {
        let temp = std::env::temp_dir().join(format!(
            "cutlass-under-dialog-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&temp);
        let mut draft = cutlass_model::Draft::empty("draft");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        draft.duration = cutlass_model::Micros(1_000_000);
        draft.materials.videos.push(cutlass_model::MaterialVideo {
            id: "clip".into(),
            width: 1920,
            height: 1080,
            path: "missing.mp4".into(),
            ..cutlass_model::MaterialVideo::default()
        });
        let range = cutlass_model::TimeRange::new(0, 1_000_000);
        let mut clip = cutlass_model::Segment::new("clip", "clip", range.clone());
        clip.source_range = Some(range);
        draft.tracks[0].segments.push(clip);
        cutlass_store::Folder::new(draft).save(&temp).unwrap();
        let (decoders, encoders) = crate::register_codecs();
        let mut shell = Shell::new(decoders, encoders, Settings::default());
        shell.open_folder(&temp).unwrap();
        shell.select(Some(SegmentId::new("clip")));
        let mut view = ViewState::new();
        let ctx = egui::Context::default();
        frame(&ctx, Vec::new(), &mut shell, &mut view);
        frame(&ctx, Vec::new(), &mut shell, &mut view);
        (temp, shell, view, ctx)
    }

    fn frame(
        ctx: &egui::Context,
        events: Vec<egui::Event>,
        shell: &mut Shell,
        view: &mut ViewState,
    ) {
        let screen = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0)));
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: screen,
                events,
                ..Default::default()
            },
            |ui| show(shell, ui, view, None),
        );
        output.textures_delta.clear();
    }

    /// Press and let go of `key`, a frame each.
    fn press(ctx: &egui::Context, key: egui::Key, shell: &mut Shell, view: &mut ViewState) {
        for pressed in [true, false] {
            let event = egui::Event::Key {
                key,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            };
            frame(ctx, vec![event], shell, view);
        }
    }

    fn clips(shell: &Shell) -> usize {
        shell.draft().map_or(0, |draft| {
            draft.tracks.iter().map(|track| track.segments.len()).sum()
        })
    }

    #[test]
    fn with_no_dialog_the_keys_reach_the_project() {
        let (temp, mut shell, mut view, ctx) = stage("none");
        press(&ctx, egui::Key::Space, &mut shell, &mut view);
        assert!(shell.playing(), "Space plays");
        press(&ctx, egui::Key::Space, &mut shell, &mut view);
        press(&ctx, egui::Key::Backspace, &mut shell, &mut view);
        assert_eq!(clips(&shell), 0, "Backspace deletes the selected clip");
        let _ = std::fs::remove_dir_all(&temp);
    }

    /// Tab to the button called `name`, as a person with no mouse does.
    fn tab_to(harness: &mut egui_kittest::Harness<'_, (Shell, ViewState)>, name: &str) -> Rect {
        for _ in 0..200 {
            harness.key_press(egui::Key::Tab);
            harness.run_steps(2);
            let focused = harness.ctx.memory(|memory| memory.focused());
            let Some(control) = focused.and_then(|id| harness.ctx.read_response(id)) else {
                continue;
            };
            let found = harness
                .query_all_by_label(name)
                .any(|node| node.rect() == control.rect);
            if found {
                return control.rect;
            }
        }
        panic!("Tab never reached {name}");
    }

    fn driven<'a>(shell: Shell, view: ViewState) -> egui_kittest::Harness<'a, (Shell, ViewState)> {
        let mut harness = egui_kittest::Harness::builder()
            .with_size(Vec2::new(1280.0, 800.0))
            .build_ui_state(
                |ui, (shell, view): &mut (Shell, ViewState)| show(shell, ui, view, None),
                (shell, view),
            );
        harness.run_steps(3);
        harness
    }

    /// Whether the last frame drew the ring round the focused control.
    fn ringed(harness: &egui_kittest::Harness<'_, (Shell, ViewState)>) -> bool {
        let stroke = egui::Stroke::new(crate::tokens::FOCUS_WIDTH, crate::tokens::ACCENT);
        harness.output().shapes.iter().any(
            |clipped| matches!(&clipped.shape, egui::Shape::Rect(rect) if rect.stroke == stroke),
        )
    }

    #[test]
    fn space_and_the_arrows_are_the_focused_buttons_and_no_shortcut() {
        let (temp, shell, view, _) = stage("focus-keys");
        let mut harness = driven(shell, view);
        assert!(!ringed(&harness));
        tab_to(&mut harness, "Assistant");
        assert!(ringed(&harness), "the focused button shows no ring");
        let playhead = harness.state().0.playhead();
        harness.key_press(egui::Key::ArrowLeft);
        harness.run_steps(2);
        harness.key_press(egui::Key::ArrowRight);
        harness.run_steps(2);
        assert_eq!(harness.state().0.playhead(), playhead, "an arrow stepped");
        tab_to(&mut harness, "Assistant");
        let was = harness.state().1.assistant.open;
        harness.key_press(egui::Key::Space);
        harness.run_steps(2);
        let (shell, view) = harness.state();
        assert_ne!(view.assistant.open, was, "Space presses the button");
        assert!(!shell.playing(), "Space also played the film");
        // Escape lets go of the button, and Space plays again.
        harness.key_press(egui::Key::Escape);
        harness.run_steps(2);
        assert!(!ringed(&harness));
        harness.key_press(egui::Key::Space);
        harness.run_steps(2);
        assert!(harness.state().0.playing());
        let _ = std::fs::remove_dir_all(&temp);
    }

    #[test]
    fn every_tab_stop_in_the_window_is_shown() {
        let (temp, shell, view, _) = stage("focus-stops");
        let mut harness = driven(shell, view);
        for stop in 0..60 {
            harness.key_press(egui::Key::Tab);
            harness.run_steps(2);
            assert!(
                ringed(&harness) || harness.ctx.text_edit_focused(),
                "stop {stop} shows nothing"
            );
        }
        let _ = std::fs::remove_dir_all(&temp);
    }

    #[test]
    fn tab_stays_in_a_dialog_and_enter_presses_nothing_under_it() {
        let (temp, shell, view, _) = stage("focus-dialog");
        let mut harness = driven(shell, view);
        tab_to(&mut harness, "Export");
        harness.key_press(egui::Key::Enter);
        harness.run_steps(3);
        assert!(harness.state().1.export_open, "Enter opens Export");
        let sheet = Rect::from_center_size(egui::pos2(640.0, 400.0), Vec2::new(520.0, 768.0));
        for stop in 0..80 {
            let id = harness.ctx.memory(|memory| memory.focused());
            let at = id
                .and_then(|id| harness.ctx.read_response(id))
                .map(|control| control.rect)
                .unwrap_or_else(|| panic!("stop {stop} has no focus"));
            assert!(
                at.left() >= sheet.left() && at.right() <= sheet.right(),
                "stop {stop} is under the dialog: {at:?}"
            );
            harness.key_press(egui::Key::Tab);
            harness.run_steps(2);
        }
        assert!(harness.state().1.export_open);
        let _ = std::fs::remove_dir_all(&temp);
    }

    /// The control the keyboard is on.
    fn focused(harness: &egui_kittest::Harness<'_, (Shell, ViewState)>) -> Option<egui::Id> {
        harness.ctx.memory(|memory| memory.focused())
    }

    #[test]
    fn the_first_tab_goes_to_a_dialog_opened_with_nothing_focused_and_stays() {
        let (temp, shell, view, _) = stage("first-tab");
        let mut harness = driven(shell, view);
        // Every stop of the window with no dialog up.
        let mut under = std::collections::HashSet::new();
        for _ in 0..80 {
            harness.key_press(egui::Key::Tab);
            harness.run_steps(2);
            under.extend(focused(&harness));
        }
        assert!(under.len() > 20, "{}", under.len());
        let _ = std::fs::remove_dir_all(&temp);
        for (name, open) in DIALOGS {
            let (temp, mut shell, mut view, _) = stage(&format!("first-tab-{name}"));
            open(&mut shell, &mut view);
            let mut harness = driven(shell, view);
            assert_eq!(focused(&harness), None);
            for shift in [false, false, false, true, true, true, true] {
                let modifiers = egui::Modifiers {
                    shift,
                    ..egui::Modifiers::NONE
                };
                harness.key_press_modifiers(modifiers, egui::Key::Tab);
                harness.run_steps(2);
                let at = focused(&harness);
                assert!(
                    at.is_some_and(|id| !under.contains(&id)),
                    "{name}: a stop is under the dialog: {at:?}"
                );
            }
            let _ = std::fs::remove_dir_all(&temp);
        }
    }

    #[test]
    fn escape_closes_export_and_leaves_the_project_open() {
        let (temp, shell, mut view, _) = stage("escape-export");
        view.export_open = true;
        let mut harness = driven(shell, view);
        harness.key_press(egui::Key::Escape);
        harness.run_steps(2);
        let (shell, view) = harness.state();
        assert!(!view.export_open, "Escape leaves Export up");
        assert!(shell.draft().is_some());
        let _ = std::fs::remove_dir_all(&temp);
    }

    type Open = fn(&mut Shell, &mut ViewState);

    /// Every dialog a test can put up without a download or a second clip.
    const DIALOGS: [(&str, Open); 10] = [
        ("export", |_, view| view.export_open = true),
        ("history", |_, view| view.clearing_history = true),
        ("project", |shell, view| {
            view.project_dialog = shell.project_settings();
        }),
        ("cover", |shell, view| {
            view.cover = Some(cover::CoverDialog::open(shell));
        }),
        ("template", |shell, view| view.template.open_save(shell)),
        ("linkage", |_, view| {
            view.linkage_kinds = Some(cutlass_model::KindSwitches::default());
        }),
        ("approval", |_, view| {
            view.approval = Some(Approval {
                settings: Box::new(Settings::default()),
                actions: Vec::new(),
            });
        }),
        ("licenses", |_, view| {
            view.licenses = Some(cutlass_licenses::notices());
        }),
        ("settings", |_, view| view.settings_open = true),
        ("update", |shell, _| {
            let platform = cutlass_update::Platform::current().unwrap();
            let name = platform.asset_name();
            let json = format!(
                r#"{{"tag_name":"v99.0.0","body":"Faster","assets":[
                {{"name":"{name}","browser_download_url":"https://example.test/p"}},
                {{"name":"{name}.sha256","browser_download_url":"https://example.test/s"}}]}}"#
            );
            let running = cutlass_update::Version::parse("0.1.0").unwrap();
            let offer = cutlass_update::offer(&json, &running, platform)
                .unwrap()
                .unwrap();
            shell.offer_update(offer);
        }),
    ];

    #[test]
    fn under_a_dialog_no_key_deletes_or_plays() {
        for (name, open) in DIALOGS {
            let (temp, mut shell, mut view, ctx) = stage(name);
            open(&mut shell, &mut view);
            assert!(super::under_dialog(&shell, &view), "{name} is up");
            // Pressed in the frame the dialog first shows, and again once
            // it has been drawn.
            for _ in 0..2 {
                for key in [egui::Key::Backspace, egui::Key::Delete, egui::Key::Space] {
                    press(&ctx, key, &mut shell, &mut view);
                    assert_eq!(clips(&shell), 1, "{name}: {key:?} deleted the clip");
                    assert!(!shell.playing(), "{name}: {key:?} started playback");
                }
                press(&ctx, egui::Key::S, &mut shell, &mut view);
                assert_eq!(clips(&shell), 1, "{name}: S split the clip");
            }
            assert!(super::under_dialog(&shell, &view), "{name} is still up");
            let _ = std::fs::remove_dir_all(&temp);
        }
    }

    #[test]
    fn under_a_dialog_the_menu_bar_edits_nothing_and_still_opens_windows() {
        for (name, open) in DIALOGS {
            let (temp, mut shell, mut view, ctx) = stage(&format!("menu-{name}"));
            open(&mut shell, &mut view);
            for id in ["delete", "cut", "split", "play"] {
                menu_chosen(&mut shell, &mut view, &ctx, None, id);
                assert_eq!(clips(&shell), 1, "{name}: the {id} item edited");
                assert!(!shell.playing(), "{name}: the {id} item played");
            }
            let _ = std::fs::remove_dir_all(&temp);
        }
        // A window command still runs, and with no dialog the item edits.
        let (temp, mut shell, mut view, ctx) = stage("menu-none");
        view.clearing_history = true;
        menu_chosen(&mut shell, &mut view, &ctx, None, crate::menubar::EXPORT);
        assert!(view.export_open);
        view.clearing_history = false;
        view.export_open = false;
        menu_chosen(&mut shell, &mut view, &ctx, None, "delete");
        assert_eq!(clips(&shell), 0);
        let _ = std::fs::remove_dir_all(&temp);
    }

    #[test]
    fn a_key_in_the_frame_a_dialog_closes_is_not_a_key_for_the_project() {
        // Cancel closes the sheet while it is being drawn, so it is gone
        // from the view by the time the keys are read. A dialog drawn in
        // the frame holds them all the same.
        let (temp, shell, mut view, _) = stage("closing");
        view.clearing_history = true;
        let mut harness = egui_kittest::Harness::builder()
            .with_size(Vec2::new(1280.0, 800.0))
            .build_ui_state(
                |ui, (shell, view): &mut (Shell, ViewState)| show(shell, ui, view, None),
                (shell, view),
            );
        harness.run_steps(3);
        // The harness finds the button; it runs a frame for each event, so
        // the frames with two events are run by hand.
        let cancel = harness.get_by_label("Cancel").rect().center();
        let (mut shell, mut view) = harness.into_state();
        let ctx = egui::Context::default();
        let button = |pressed| egui::Event::PointerButton {
            pos: cancel,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        let backspace = egui::Event::Key {
            key: egui::Key::Backspace,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        };
        frame(&ctx, Vec::new(), &mut shell, &mut view);
        frame(&ctx, Vec::new(), &mut shell, &mut view);
        let moved = egui::Event::PointerMoved(cancel);
        frame(&ctx, vec![moved], &mut shell, &mut view);
        frame(&ctx, vec![button(true)], &mut shell, &mut view);
        assert!(view.clearing_history, "still up while pressed");
        frame(&ctx, vec![button(false), backspace], &mut shell, &mut view);
        assert!(!view.clearing_history, "Cancel closed it");
        assert_eq!(clips(&shell), 1, "Backspace deleted the clip");
        let _ = std::fs::remove_dir_all(&temp);
    }

    #[test]
    fn a_dialog_kept_for_the_editing_layout_does_not_hold_keys_elsewhere() {
        let (temp, mut shell, mut view, _) = stage("elsewhere");
        view.export_open = true;
        view.preview_full = true;
        assert!(!super::under_dialog(&shell, &view), "not drawn full screen");
        view.preview_full = false;
        assert!(super::under_dialog(&shell, &view));
        shell.close_project().unwrap();
        assert!(
            !super::under_dialog(&shell, &view),
            "not drawn on the home page"
        );
        let _ = std::fs::remove_dir_all(&temp);
    }
}
