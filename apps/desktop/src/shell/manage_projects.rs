//! What the projects page does to a project without opening it: a new name,
//! a copy, and Cutlass's own Trash with the way back out of it.

use std::path::{Path, PathBuf};
use std::time::Duration;

use cutlass_store::Hold;

use super::{Shell, ShellError};

/// How long a project waits for its card picture to be drawn before it is
/// moved.
const PICTURE_WAIT: Duration = Duration::from_secs(1);

impl Shell {
    /// Take the hold on the project at `path`. One that is open, here or in
    /// another Cutlass, or that a job still reads, is refused, and so is a
    /// folder that holds no project.
    fn hold_closed_project(&mut self, path: &Path) -> Result<Hold, ShellError> {
        if cutlass_store::listed_project(path).is_none() {
            return Err(ShellError::MissingFolder(path.to_path_buf()));
        }
        if self
            .job
            .as_ref()
            .is_some_and(|running| running.project.as_deref() == Some(path))
        {
            self.refuse_busy()?;
        }
        self.finish_background_save();
        cutlass_store::hold(path).map_err(ShellError::Store)
    }

    /// Give the project at `path` another name.
    pub fn rename_project(&mut self, path: &Path, name: &str) -> Result<(), ShellError> {
        let _hold = self.hold_closed_project(path)?;
        cutlass_store::rename_project(path, name).map_err(ShellError::Store)
    }

    /// Copy the project at `path` beside it, as a job: its media is copied
    /// too, which can take a while.
    pub fn duplicate_project(&mut self, path: &Path) -> Result<(), ShellError> {
        let project = path.to_path_buf();
        // i18n: not shown: the job's label; `job_name` has the words for it.
        self.start_app_job("Duplicate", move |_| {
            let copied = cutlass_store::duplicate_project(&project);
            Box::new(move |shell: &mut Self| {
                let copy = copied.map_err(ShellError::Store)?;
                shell.note_if_elsewhere(&copy);
                Ok(())
            })
        })?;
        // The job reads this project, which is not the open one.
        if let Some(running) = self.job.as_mut() {
            running.project = Some(path.to_path_buf());
        }
        Ok(())
    }

    /// Move the project at `path` with everything in its folder to `trash`.
    pub fn trash_project(&mut self, path: &Path, trash: &Path) -> Result<(), ShellError> {
        // Having the hold proves no other Cutlass has it open. It is let go
        // before the folder moves, as Windows moves none with an open file.
        drop(self.hold_closed_project(path)?);
        self.wait_for_project_picture(path, PICTURE_WAIT);
        // Read before the folder goes, while its links can still be followed.
        let noted = crate::plain_path::full_path(path).unwrap_or_else(|_| path.to_path_buf());
        let entry = cutlass_store::trash_project(path, trash).map_err(ShellError::Store)?;
        cutlass_logger::info!("trashed project {} as {}", path.display(), entry.display());
        self.update_settings(|settings| {
            settings
                .recent_projects
                .retain(|recent| recent != path && *recent != noted);
        });
        Ok(())
    }

    /// Move the trashed project `trashed` back to where it was, or among
    /// `projects` when that place is gone, and return its folder.
    pub fn restore_project(
        &mut self,
        trashed: &cutlass_store::TrashedProject,
        projects: &Path,
    ) -> Result<PathBuf, ShellError> {
        self.wait_for_project_picture(&trashed.project.path, PICTURE_WAIT);
        let back =
            cutlass_store::restore_project(&trashed.entry, projects).map_err(ShellError::Store)?;
        cutlass_logger::info!("restored project {}", back.display());
        self.note_if_elsewhere(&back);
        Ok(back)
    }

    /// Delete the trashed project `trashed` for good.
    pub fn delete_trashed(
        &mut self,
        trashed: &cutlass_store::TrashedProject,
    ) -> Result<(), ShellError> {
        self.wait_for_project_picture(&trashed.project.path, PICTURE_WAIT);
        cutlass_store::delete_trashed(&trashed.entry).map_err(ShellError::Store)?;
        cutlass_logger::info!("deleted project {} for good", trashed.entry.display());
        Ok(())
    }

    /// Note the project at `path` as a recent one: the page shows those
    /// outside the projects folder, which it would not find otherwise, and
    /// leaves out the rest.
    fn note_if_elsewhere(&mut self, path: &Path) {
        let path = crate::plain_path::full_path(path).unwrap_or_else(|_| path.to_path_buf());
        self.update_settings(|settings| settings.note_recent(&path));
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::Shell;
    use crate::shell::ShellError;
    use crate::shell::tests::{Temp, land_job, shell};

    /// A home with one project in its projects folder: the home, the
    /// project, and the trash folder.
    fn one_project() -> (Temp, PathBuf, PathBuf) {
        let temp = Temp::new();
        let project = Shell::create_project(&temp.path.join("Projects")).unwrap();
        let trash = temp.path.join("Trash");
        (temp, project, trash)
    }

    #[test]
    fn a_trashed_project_is_no_longer_recent_until_it_is_restored() {
        let (temp, project, trash) = one_project();
        let mut desktop = shell();
        desktop.open_folder(&project).unwrap();
        desktop.close_project().unwrap();
        assert_eq!(desktop.settings().recent_projects.len(), 1);
        desktop.trash_project(&project, &trash).unwrap();
        assert!(!project.exists());
        assert!(desktop.settings().recent_projects.is_empty());
        let trashed = cutlass_store::list_trash(&trash);
        let back = desktop
            .restore_project(&trashed[0], &temp.path.join("Projects"))
            .unwrap();
        assert!(project.is_dir());
        // From elsewhere, it shows among the recent ones again.
        assert_eq!(desktop.recent_projects(&temp.path.join("Other")).len(), 1);
        desktop.open_folder(&back).unwrap();
    }

    #[test]
    fn a_project_open_anywhere_is_neither_trashed_nor_renamed() {
        let (_temp, project, trash) = one_project();
        let mut other = shell();
        other.open_folder(&project).unwrap();
        for desktop in [&mut shell(), &mut other] {
            let refused = desktop.trash_project(&project, &trash);
            assert!(matches!(refused, Err(ShellError::Store(_))), "{refused:?}");
            let refused = desktop.rename_project(&project, "New");
            assert!(matches!(refused, Err(ShellError::Store(_))), "{refused:?}");
        }
        assert!(project.is_dir());
        other.close_project().unwrap();
        other.rename_project(&project, "New").unwrap();
        assert_eq!(cutlass_store::listed_project(&project).unwrap().name, "New");
        other.trash_project(&project, &trash).unwrap();
    }

    #[test]
    fn a_project_an_export_still_reads_is_not_trashed() {
        let (temp, project, trash) = one_project();
        let other = Shell::create_project(&temp.path.join("Projects")).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&project).unwrap();
        let (go, wait) = std::sync::mpsc::channel::<()>();
        desktop
            .start_app_job("Export", move |_| {
                let _ = wait.recv();
                Box::new(|_: &mut Shell| Ok(()))
            })
            .unwrap();
        desktop.close_project().unwrap();
        let refused = desktop.trash_project(&project, &trash).unwrap_err();
        assert!(refused.to_string().contains("still running"), "{refused}");
        assert!(project.is_dir());
        // Another project is not the export's.
        desktop.trash_project(&other, &trash).unwrap();
        go.send(()).unwrap();
        land_job(&mut desktop);
        desktop.trash_project(&project, &trash).unwrap();
    }

    #[test]
    fn a_duplicate_is_made_beside_the_project() {
        let (temp, project, _) = one_project();
        std::fs::write(project.join("take.wav"), b"sound").unwrap();
        let mut desktop = shell();
        desktop.duplicate_project(&project).unwrap();
        land_job(&mut desktop);
        let listed = Shell::list_projects(&temp.path.join("Projects"));
        assert_eq!(listed.len(), 2);
        assert!(listed.iter().all(|one| one.path.join("take.wav").is_file()));
    }
}
