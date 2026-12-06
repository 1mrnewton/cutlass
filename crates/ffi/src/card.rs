//! The picture on a project's card in a phone's projects list: the same file
//! the desktop's list shows, drawn by [`cutlass_export::write_card`].

use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use cutlass_playback::FaceTable;

/// The faces cards are drawn with and the folders they were found in, so a
/// list of cards scans the folders once. Held while a card is drawn, so
/// cards are drawn one after another.
static FACES: Mutex<Option<(Vec<PathBuf>, FaceTable)>> = Mutex::new(None);

/// The card picture of the project at `project`, drawn first when it is
/// missing or older than the project's last save; `None` when the folder
/// holds no project or the picture did not draw. Text is set in the faces
/// in `font_folders` and those that ship with the program. It draws on the
/// calling thread and waits for the GPU, so a screen calls it off its main
/// thread.
#[must_use]
pub fn project_card(project: &Path, font_folders: &[PathBuf]) -> Option<PathBuf> {
    let file = cutlass_export::card_file(project);
    if cutlass_export::card_is_stale(project) {
        let mut faces = FACES.lock().unwrap_or_else(PoisonError::into_inner);
        // Another call may have drawn it while this one waited.
        if cutlass_export::card_is_stale(project) {
            let faces = match &mut *faces {
                Some((folders, faces)) if folders.as_slice() == font_folders => faces,
                slot => {
                    let scanned = crate::shipped_faces(FaceTable::scan(font_folders));
                    &slot.insert((font_folders.to_vec(), scanned)).1
                }
            };
            // Without a GPU the card is drawn on the CPU, without effect clips.
            let renderer = crate::gpu::renderer().ok();
            let drawn = cutlass_export::write_card(
                project,
                &crate::readers(),
                &crate::export::encoders(),
                faces,
                renderer.as_deref(),
            );
            if let Err(error) = drawn {
                cutlass_logger::warn!("project card for {}: {error}", project.display());
            }
        }
    }
    file.is_file().then_some(file)
}

#[cfg(test)]
mod tests {
    use cutlass_model::THUMBNAIL_FILE;

    use super::project_card;
    use crate::tests::{Roots, Temp, fixture, still};

    #[test]
    fn a_projects_card_is_drawn_once_and_again_after_a_save() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(2_000_000))
            .unwrap();
        host.append(&id).unwrap();
        host.save().unwrap();
        let project = host.root().to_path_buf();
        let file = project.join(THUMBNAIL_FILE);

        assert_eq!(project_card(&project, &[]), Some(file.clone()));
        let bytes = std::fs::read(&file).unwrap();
        assert_eq!(&bytes[..2], &[0xff, 0xd8]);
        let drawn = std::fs::metadata(&file).unwrap().modified().unwrap();

        // Not saved since: kept.
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert_eq!(project_card(&project, &[]), Some(file.clone()));
        assert_eq!(std::fs::metadata(&file).unwrap().modified().unwrap(), drawn);

        // Saved again: drawn again.
        host.save().unwrap();
        assert_eq!(project_card(&project, &[]), Some(file.clone()));
        assert!(std::fs::metadata(&file).unwrap().modified().unwrap() > drawn);
    }

    #[test]
    fn a_folder_without_a_project_has_no_card() {
        let temp = Temp::new();
        assert_eq!(project_card(&temp.path, &[]), None);
    }
}
