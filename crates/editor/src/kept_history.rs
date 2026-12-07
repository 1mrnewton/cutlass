//! The undo history kept beside a project's main timeline, so Undo and
//! Redo carry on after the project is closed and opened again: read back
//! on open, written after the draft on save. Every shell (the desktop
//! window, `cutlass mcp` and the phones) opens and saves through these, so
//! a history one writes, another takes back.
//!
//! The file itself, its fingerprint and its version are
//! `cutlass-store`'s; the steps and their patches are the session's.

use std::path::Path;

use cutlass_session::{SavedHistory, Session};
use cutlass_store::{Folder, NoHistory, StoreError};

/// Take back the undo history saved beside timeline `main_timeline` of
/// the project at `path`, when it ends at `session`'s draft, the draft as
/// opened. Any other leaves undo fresh, with a line in the log.
/// Answers whether a history was taken back.
pub fn read_back_history(path: &Path, main_timeline: &str, session: &mut Session) -> bool {
    match cutlass_store::read_history(path, main_timeline, session.draft()) {
        Ok(saved) => match session.load_history(&saved) {
            Ok(()) => {
                cutlass_logger::info!("undo history read back");
                true
            }
            Err(error) => {
                cutlass_logger::warn!("the saved undo history does not load: {error}");
                false
            }
        },
        Err(NoHistory::None) => false,
        Err(why) => {
            cutlass_logger::info!("{why}; undo starts fresh");
            false
        }
    }
}

/// Write `folder` at `path`, then its undo history: the patches are worked
/// out here, on a saving thread when the caller is one. A history that
/// cannot be worked out is left out, and the one on disk no longer
/// matches the draft.
///
/// # Errors
///
/// [`StoreError`] when the folder or the history file cannot be written.
pub fn write_with_history(
    folder: &Folder,
    path: &Path,
    history: &SavedHistory,
) -> Result<(), StoreError> {
    let saved = match history.to_value(&folder.draft) {
        Ok(saved) => Some(saved),
        Err(error) => {
            cutlass_logger::warn!("the undo history was not saved: {error}");
            None
        }
    };
    folder.save_with_history(path, saved.as_ref())
}

#[cfg(test)]
mod tests {
    use cutlass_model::Draft;
    use cutlass_session::Request;

    use super::*;

    struct Temp(std::path::PathBuf);

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn temp(name: &str) -> Temp {
        let path = std::env::temp_dir().join(format!(
            "cutlass-kept-history-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Temp(path)
    }

    fn rename(session: &mut Session, name: &str) {
        let revision = session.revision();
        session
            .apply(
                revision,
                &[Request::SetProjectName {
                    name: name.to_owned(),
                }],
            )
            .unwrap();
    }

    #[test]
    fn a_saved_history_is_read_back_and_undoes_and_redoes() {
        let temp = temp("round");
        let mut folder = Folder::new(Draft::empty("D"));
        folder.save(&temp.0).unwrap();
        let opened = cutlass_store::open(&temp.0).unwrap().folder;
        let main = opened.project.main_timeline_id.clone();
        let mut session = Session::open_project(opened.draft.clone());
        assert!(!read_back_history(&temp.0, &main, &mut session));
        rename(&mut session, "One");
        rename(&mut session, "Two");
        session.undo().unwrap();
        folder = opened;
        folder.draft = session.draft().clone();
        if let Some(timeline) = folder.timelines.get_mut(&main) {
            *timeline = session.draft().clone();
        }
        write_with_history(&folder, &temp.0, &session.history_to_save()).unwrap();

        let reopened = cutlass_store::open(&temp.0).unwrap().folder;
        let mut again = Session::open_project(reopened.draft.clone());
        assert!(read_back_history(&temp.0, &main, &mut again));
        assert_eq!(again.draft().name, "One");
        again.redo().unwrap();
        assert_eq!(again.draft().name, "Two");
        again.undo().unwrap();
        again.undo().unwrap();
        assert_eq!(again.draft().name, Draft::empty("D").name);
        assert!(again.undo().is_err());
    }

    #[test]
    fn a_draft_changed_since_starts_undo_fresh() {
        let temp = temp("other");
        let folder = Folder::new(Draft::empty("D"));
        folder.save(&temp.0).unwrap();
        let mut opened = cutlass_store::open(&temp.0).unwrap().folder;
        let main = opened.project.main_timeline_id.clone();
        let mut session = Session::open_project(opened.draft.clone());
        rename(&mut session, "Kept");
        opened.draft = session.draft().clone();
        if let Some(timeline) = opened.timelines.get_mut(&main) {
            *timeline = session.draft().clone();
        }
        write_with_history(&opened, &temp.0, &session.history_to_save()).unwrap();
        // Another app writes the draft and not the history.
        let mut other = cutlass_store::open(&temp.0).unwrap().folder;
        other.draft.name = "Elsewhere".to_owned();
        if let Some(timeline) = other.timelines.get_mut(&main) {
            timeline.name = "Elsewhere".to_owned();
        }
        other.save(&temp.0).unwrap();
        let reopened = cutlass_store::open(&temp.0).unwrap().folder;
        let mut again = Session::open_project(reopened.draft.clone());
        assert!(!read_back_history(&temp.0, &main, &mut again));
        assert!(!again.can_undo());
    }
}
