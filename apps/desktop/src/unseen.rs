//! The work that goes on while the window is not shown.
//!
//! eframe draws no ui for a window that is minimised or wholly covered by
//! another: it calls only the app's `logic`. The ui pass is also where the
//! window answers the calls other hosts send it (`cutlass mcp` driving the
//! open project from a chat or terminal window that covers this one), lands
//! finished jobs and saves the project. Left to the ui alone, each of
//! those waits until the window is looked at again: a forwarded call for
//! as long as its caller will wait, and an edit not yet saved through a
//! crash. So the same work runs here on every pass that has no ui.
//!
//! What only shows something (a notice of an update, the library shelf an
//! import opens) still waits for the window.

use std::time::Duration;

use crate::shell::Shell;
use crate::view::ViewState;

/// Whether eframe runs no ui for the window: it is minimised, or the
/// system says another window covers it. Not known is taken as shown,
/// since then the ui runs and does this work itself.
#[must_use]
pub fn unseen(ctx: &egui::Context) -> bool {
    ctx.input(|input| input.viewport().visible()) == Some(false)
}

/// Answer forwarded calls, land finished jobs and proxies, run the
/// assistant's turn, save, and let go of what has gone unused, when the
/// window is not shown, and ask for the next pass while any of it is still
/// going. True when it ran.
pub fn work(shell: &mut Shell, view: &mut ViewState, ctx: &egui::Context) -> bool {
    if !unseen(ctx) {
        return false;
    }
    // No pointer is held on a window that is not shown, and no ui pass
    // comes to say it was let go: an edit made from here is its own step.
    shell.hold_edits(false);
    let mut again: Option<Duration> = None;
    let mut within = |wait: Duration| again = Some(again.map_or(wait, |sooner| sooner.min(wait)));
    if shell.poll_job() {
        within(Duration::from_millis(100));
    }
    if shell.poll_proxies() {
        within(Duration::from_millis(100));
    }
    if shell.serve_forwarded() {
        within(Duration::ZERO);
    }
    view.assistant
        .follow_for(shell.assistant_chat_file(), &shell.assistant_chat_project());
    if view.assistant.poll(shell) {
        within(Duration::from_millis(50));
    }
    if let Some(wait) = shell.autosave() {
        within(wait);
    }
    if let Some(wait) = shell.rest_idle() {
        within(wait);
    }
    if let Some(wait) = again {
        ctx.request_repaint_after(wait);
    }
    true
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    use cutlass_agent::{Forward, ToolCall, ToolOutcome, ToolSink};
    use cutlass_model::{Draft, Segment, TimeRange};
    use cutlass_store::Folder;

    use super::{unseen, work};
    use crate::shell::Shell;
    use crate::view::ViewState;

    struct Temp(PathBuf);

    impl Temp {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "cutlass-desktop-unseen-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A window holding a project of one colour clip, listening for other
    /// hosts, and the address and token they reach it by.
    fn window(folder: &Path) -> (Shell, String, String) {
        let mut draft = Draft::empty("draft");
        draft
            .materials
            .material_colors
            .push(cutlass_model::MaterialColorConfig {
                id: "color".into(),
                is_color_clip: true,
                solid_color: "0xFF336699".to_owned(),
                ..cutlass_model::MaterialColorConfig::default()
            });
        draft.tracks[0]
            .segments
            .push(Segment::new("one", "color", TimeRange::new(0, 2_000_000)));
        draft.duration = cutlass_model::Micros(2_000_000);
        Folder::new(draft).save(folder).unwrap();
        let (decoders, encoders) = crate::register_codecs();
        let mut shell = Shell::new(decoders, encoders, cutlass_settings::Settings::default());
        shell.open_folder(folder).unwrap();
        shell.listen(Arc::new(|| {}));
        let (address, token) = cutlass_store::held_address(folder).unwrap();
        (shell, address, token)
    }

    /// What eframe hands `logic` for the main window in the state given.
    fn input(minimized: Option<bool>, occluded: Option<bool>) -> egui::RawInput {
        let mut raw = egui::RawInput::default();
        raw.viewports.insert(
            egui::ViewportId::ROOT,
            egui::ViewportInfo {
                minimized,
                occluded,
                ..egui::ViewportInfo::default()
            },
        );
        raw
    }

    /// One pass as eframe runs it for a window it draws no ui for: the
    /// app's `logic` and nothing else.
    fn logic_pass(
        ctx: &egui::Context,
        raw: &egui::RawInput,
        shell: &mut Shell,
        view: &mut ViewState,
    ) {
        let _ = ctx.run_logic(raw, |ctx| crate::window::logic(shell, view, ctx));
    }

    /// Another host splitting the clip through the window.
    fn split_from_another_host(
        address: String,
        token: String,
        revision: u64,
    ) -> std::thread::JoinHandle<ToolOutcome> {
        std::thread::spawn(move || {
            let mut forward = Forward::connect(&address, &token).unwrap();
            let split = serde_json::json!({
                "expected_revision": revision,
                "requests": [{"op": "split", "segment_id": "one", "at": 1_000_000, "right_id": "two"}],
            });
            forward.run_tool(&ToolCall {
                id: "1".to_owned(),
                name: "draft.apply".to_owned(),
                arguments: split.to_string(),
            })
        })
    }

    #[test]
    fn only_a_minimised_or_covered_window_counts_as_unseen() {
        let ctx = egui::Context::default();
        for (minimized, occluded, hidden) in [
            (Some(true), Some(false), true),
            (Some(false), Some(true), true),
            (Some(true), None, true),
            (None, Some(true), true),
            (Some(false), Some(false), false),
            // Not known, as on a system that does not say: the ui runs.
            (Some(false), None, false),
            (None, None, false),
        ] {
            let _ = ctx.run_logic(&input(minimized, occluded), |ctx| {
                assert_eq!(unseen(ctx), hidden, "{minimized:?} {occluded:?}");
            });
        }
    }

    #[test]
    fn a_covered_or_minimised_window_still_answers_other_hosts_and_saves() {
        for (minimized, occluded) in [(Some(false), Some(true)), (Some(true), None)] {
            let temp = Temp::new();
            let (mut shell, address, token) = window(&temp.0);
            let mut view = ViewState::new();
            let ctx = egui::Context::default();
            let raw = input(minimized, occluded);
            let revision = shell.revision().unwrap();
            let caller = split_from_another_host(address, token, revision);
            // The call is answered by logic passes alone, well inside the
            // ten minutes its caller would wait.
            let until = Instant::now() + Duration::from_secs(20);
            while !caller.is_finished() && Instant::now() < until {
                logic_pass(&ctx, &raw, &mut shell, &mut view);
                std::thread::sleep(Duration::from_millis(2));
            }
            assert!(
                caller.is_finished(),
                "the call was not answered while the window was not shown"
            );
            let edit = caller.join().unwrap();
            assert!(!edit.is_error, "{}", edit.content);
            assert_eq!(shell.draft().unwrap().tracks[0].segments.len(), 2);
            // The edit is not saved yet, and the pass asks to be run again
            // for it, as nothing else will wake a window nobody sees.
            assert!(shell.unsaved());
            logic_pass(&ctx, &raw, &mut shell, &mut view);
            assert!(ctx.has_requested_repaint(), "no pass was asked for");
            // It reaches the disk without the window being shown.
            let until = Instant::now() + Duration::from_secs(20);
            while shell.unsaved() && Instant::now() < until {
                logic_pass(&ctx, &raw, &mut shell, &mut view);
                std::thread::sleep(Duration::from_millis(10));
            }
            assert!(!shell.unsaved(), "the edit was not saved");
            let stored = Folder::read(&temp.0).unwrap().draft;
            assert_eq!(stored.tracks[0].segments.len(), 2, "the split is on disk");
            // One undo step, as any edit from another host.
            shell.undo().unwrap();
            assert_eq!(shell.draft().unwrap().tracks[0].segments.len(), 1);
        }
    }

    #[test]
    fn a_shown_window_leaves_this_work_to_its_ui() {
        let temp = Temp::new();
        let (mut shell, address, token) = window(&temp.0);
        let mut view = ViewState::new();
        let ctx = egui::Context::default();
        let revision = shell.revision().unwrap();
        let caller = split_from_another_host(address, token, revision);
        // Every pass a shown window gets runs its logic first: the call
        // is still there for the ui afterwards.
        let raw = input(Some(false), Some(false));
        let until = Instant::now() + Duration::from_secs(20);
        let mut waiting = Vec::new();
        while waiting.is_empty() && !caller.is_finished() && Instant::now() < until {
            let _ = ctx.run_logic(&raw, |ctx| {
                assert!(!work(&mut shell, &mut view, ctx));
            });
            logic_pass(&ctx, &raw, &mut shell, &mut view);
            waiting = shell.take_forwarded();
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(waiting.len(), 1, "the logic pass left the call to the ui");
        assert_eq!(shell.draft().unwrap().tracks[0].segments.len(), 1);
        drop(waiting);
        let _ = caller.join();
    }
}
