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
        || view.asking_quit;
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
        use egui_kittest::kittest::Queryable as _;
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
