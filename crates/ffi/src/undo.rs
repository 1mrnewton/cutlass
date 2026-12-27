//! Undo kept across a reopen, on a phone: the history is saved beside the
//! draft with every save and taken back on open (see
//! [`cutlass_editor::read_back_history`]), as on the desktop. Clear undo
//! history forgets it and writes the project at once, so what was deleted
//! leaves the folder with the saved steps: its media too (see
//! [`crate::leftover`]).

use crate::{FfiError, PhoneHost};

/// What Clear undo history asks before it forgets every step: the
/// desktop's question.
pub const CLEAR_UNDO_QUESTION: &str = "Undo and Redo forget every step, the ones saved with \
    the project too, and what was deleted from it leaves its folder. This cannot be undone.";

impl PhoneHost {
    /// Forget every undo and redo step of the project, at every level of
    /// compound clips open, write it at once, and remove the media files
    /// nothing in the project names any more. Refused while a gesture is
    /// open.
    pub fn clear_undo_history(&mut self) -> Result<(), FfiError> {
        self.clear_every_history()?;
        cutlass_logger::info!("undo history cleared");
        self.save()?;
        // Saved and cleared: files that stay behind are no failure of that.
        match crate::leftover::remove_unnamed(self.root(), &self.awaited) {
            Ok((files, bytes)) => {
                cutlass_logger::info!(
                    "{} files of deleted media removed, {bytes} bytes",
                    files.len()
                );
                // The strip keeps pictures and waveforms by path while the
                // project is open: a name that went is not given out again.
                self.retired.extend(files);
            }
            Err(error) => cutlass_logger::warn!("the files of deleted media stay: {error}"),
        }
        Ok(())
    }

    /// Whether there is a step to undo, and one to redo.
    #[must_use]
    pub fn can_undo_redo(&self) -> (bool, bool) {
        self.commands.can_undo_redo()
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use cutlass_session::Request;

    use crate::tests::{Roots, Temp};

    fn rename(host: &mut crate::PhoneHost, name: &str) {
        host.apply(
            host.revision(),
            &[Request::SetProjectName {
                name: name.to_owned(),
            }],
        )
        .unwrap();
    }

    #[test]
    fn undo_and_redo_carry_on_after_the_project_is_opened_again() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        rename(&mut host, "One");
        rename(&mut host, "Two");
        rename(&mut host, "Three");
        host.undo().unwrap();
        host.save_soon().unwrap();
        drop(host);

        let mut host = roots.open();
        assert_eq!(host.draft().name, "Two");
        assert_eq!(host.can_undo_redo(), (true, true));
        host.redo().unwrap();
        assert_eq!(host.draft().name, "Three");
        host.undo().unwrap();
        host.undo().unwrap();
        assert_eq!(host.draft().name, "One");
        host.save().unwrap();
        drop(host);

        // And again, from a save made after the reopen.
        let mut host = roots.open();
        assert_eq!(host.draft().name, "One");
        host.redo().unwrap();
        host.redo().unwrap();
        assert_eq!(host.draft().name, "Three");
    }

    #[test]
    fn a_process_that_ends_without_closing_keeps_what_each_edit_saved() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        rename(&mut host, "Edited");
        host.save_soon().unwrap();
        host.settle().unwrap();
        // Killed: nothing more runs, the host is never dropped.
        let _killed = Box::leak(Box::new(host));
        let mut host = roots.open();
        assert_eq!(host.draft().name, "Edited");
        host.undo().unwrap();
        assert_ne!(host.draft().name, "Edited");
    }

    #[test]
    fn clearing_forgets_every_step_and_writes_the_folder() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        rename(&mut host, "Secret");
        rename(&mut host, "Public");
        host.save().unwrap();
        let file = host.root().join("Timelines/D/cutlass_history.json");
        let file = if file.is_file() {
            file
        } else {
            // The main timeline's folder, whatever its id.
            let timelines = host.root().join("Timelines");
            fs::read_dir(&timelines)
                .unwrap()
                .map(|entry| entry.unwrap().path().join("cutlass_history.json"))
                .find(|path| path.is_file())
                .unwrap()
        };
        assert!(fs::read_to_string(&file).unwrap().contains("Secret"));
        host.clear_undo_history().unwrap();
        assert_eq!(host.can_undo_redo(), (false, false));
        assert!(!fs::read_to_string(&file).unwrap().contains("Secret"));
        drop(host);
        let mut host = roots.open();
        assert_eq!(host.draft().name, "Public");
        assert!(host.undo().is_err());
    }

    #[test]
    fn a_save_inside_a_compound_clip_keeps_the_projects_history() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(
                &crate::tests::fixture("pattern.png"),
                crate::tests::still(2_000_000),
            )
            .unwrap();
        let a = host.append(&id).unwrap();
        let b = host.append(&id).unwrap();
        let compound = host.create_compound(&[a, b]).unwrap();
        host.open_compound(&compound).unwrap();
        let first = host.draft().tracks[0].segments[0].id.clone();
        host.remove(&first).unwrap();
        host.save_soon().unwrap();
        drop(host);

        let mut host = roots.open();
        // The inside's edit, then making the compound clip, then the
        // appends, come back one undo at a time.
        assert_eq!(host.draft().tracks[0].segments.len(), 1);
        host.undo().unwrap();
        host.undo().unwrap();
        assert_eq!(host.draft().tracks[0].segments.len(), 2);
    }
}
