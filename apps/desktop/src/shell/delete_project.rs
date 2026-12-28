//! Deleting a project from home. Its folder goes to the system's Trash, or
//! the Recycle Bin, so it can be brought back; where there is none the
//! project stays, and the window says why.

use std::path::Path;
use std::time::Duration;

use cutlass_i18n::t;

use super::{Shell, ShellError};

/// How long a delete waits for the project's card picture to be drawn.
const PICTURE_WAIT: Duration = Duration::from_secs(1);

impl Shell {
    /// Move the project at `path` to the Trash with everything in its
    /// folder. One that is open, here or in another Cutlass, or that a job
    /// still reads, is refused, and so is a folder that holds no project.
    pub fn delete_project(&mut self, path: &Path) -> Result<(), ShellError> {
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
        self.wait_for_project_picture(path, PICTURE_WAIT);
        // Having the hold proves no other Cutlass has it open. It is let go
        // before the folder moves, as Windows moves none with an open file.
        drop(cutlass_store::hold(path).map_err(ShellError::Store)?);
        // Read before the folder goes, while its links can still be followed.
        let noted = crate::plain_path::full_path(path).unwrap_or_else(|_| path.to_path_buf());
        move_to_trash(path).map_err(|error| {
            ShellError::Io(if cfg!(target_os = "windows") {
                t!("refusal-project-bin", error = error)
            } else {
                t!("refusal-project-trash", error = error)
            })
        })?;
        cutlass_logger::info!("moved project {} to the trash", path.display());
        self.update_settings(|settings| {
            settings
                .recent_projects
                .retain(|recent| recent != path && *recent != noted);
        });
        Ok(())
    }
}

/// Move the folder at `path` to the system's Trash, or say why it stayed.
#[cfg_attr(test, allow(dead_code))]
fn system_trash(path: &Path) -> Result<(), String> {
    #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
    let mut trash = trash::TrashContext::new();
    // The other way asks Finder, for which macOS asks the user's permission.
    #[cfg(target_os = "macos")]
    {
        use trash::macos::{DeleteMethod, TrashContextExtMacos};
        trash.set_delete_method(DeleteMethod::NsFileManager);
    }
    trash.delete(path).map_err(|error| error.to_string())
}

#[cfg(not(test))]
use system_trash as move_to_trash;

/// Tests leave the computer's own Trash alone: the folder goes to `.trash`
/// beside it, and stays when a file has that name.
#[cfg(test)]
fn move_to_trash(path: &Path) -> Result<(), String> {
    let (Some(root), Some(name)) = (path.parent(), path.file_name()) else {
        return Err("no folder".to_owned());
    };
    let bin = root.join(".trash");
    std::fs::create_dir_all(&bin)
        .and_then(|()| std::fs::rename(path, bin.join(name)))
        .map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::Shell;
    use crate::shell::ShellError;
    use crate::shell::tests::{Temp, land_job, shell};

    /// A projects folder with one project in it.
    fn one_project() -> (Temp, PathBuf) {
        let temp = Temp::new();
        let project = Shell::create_project(&temp.path).unwrap();
        (temp, project)
    }

    #[test]
    fn a_deleted_project_is_whole_in_the_trash_and_no_longer_recent() {
        let (temp, project) = one_project();
        std::fs::write(project.join("take.wav"), b"sound").unwrap();
        let mut desktop = shell();
        desktop.open_folder(&project).unwrap();
        desktop.close_project().unwrap();
        assert_eq!(desktop.settings().recent_projects.len(), 1);
        desktop.delete_project(&project).unwrap();
        assert!(!project.exists());
        assert!(Shell::list_projects(&temp.path).is_empty());
        assert!(desktop.settings().recent_projects.is_empty());
        let trashed = temp.path.join(".trash").join(project.file_name().unwrap());
        assert_eq!(std::fs::read(trashed.join("take.wav")).unwrap(), b"sound");
        assert!(cutlass_store::listed_project(&trashed).is_some());
    }

    #[test]
    fn a_project_open_anywhere_is_not_deleted() {
        let (_temp, project) = one_project();
        let mut other = shell();
        other.open_folder(&project).unwrap();
        let refused = shell().delete_project(&project);
        assert!(matches!(refused, Err(ShellError::Store(_))), "{refused:?}");
        let refused = other.delete_project(&project);
        assert!(matches!(refused, Err(ShellError::Store(_))), "{refused:?}");
        assert!(project.is_dir());
        other.close_project().unwrap();
        other.delete_project(&project).unwrap();
    }

    #[test]
    fn a_project_an_export_still_reads_is_not_deleted() {
        let (temp, project) = one_project();
        let other = Shell::create_project(&temp.path).unwrap();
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
        let refused = desktop.delete_project(&project).unwrap_err();
        assert!(refused.to_string().contains("still running"), "{refused}");
        assert!(project.is_dir());
        // Another project is not the export's.
        desktop.delete_project(&other).unwrap();
        go.send(()).unwrap();
        land_job(&mut desktop);
        desktop.delete_project(&project).unwrap();
    }

    #[test]
    fn a_project_the_trash_does_not_take_stays_and_so_does_a_plain_folder() {
        let (temp, project) = one_project();
        let mut desktop = shell();
        std::fs::write(temp.path.join(".trash"), b"in the way").unwrap();
        let refused = desktop.delete_project(&project);
        assert!(matches!(refused, Err(ShellError::Io(_))), "{refused:?}");
        assert!(cutlass_store::listed_project(&project).is_some());
        let plain = temp.path.join("Photos");
        std::fs::create_dir_all(&plain).unwrap();
        assert!(desktop.delete_project(&plain).is_err());
        assert!(plain.is_dir());
    }

    #[test]
    #[ignore = "leaves an empty project in this computer's own Trash"]
    fn the_systems_trash_takes_a_project() {
        let (_temp, project) = one_project();
        super::system_trash(&project).unwrap();
        assert!(!project.exists());
    }
}
