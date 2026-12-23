//! How much disk the renders and pre-processed clips may take.
//!
//! Each file is named by the project, or the inside of a clip, as it was
//! drawn, so an edit leaves it behind for good unless an undo comes back to
//! it. The folder is held to [`RENDER_BYTES`]: when a file is added and when
//! a project opens, the ones used longest ago go until it fits. What the
//! open project plays now always stays.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use super::{Shell, precompile};

/// The most the folder keeps, in bytes: about twenty minutes of full-size
/// 1080p renders.
pub(super) const RENDER_BYTES: u64 = 4 << 30;

/// The key in the name of a render or a pre-processed clip, or `None` for a
/// file that is neither.
fn key_in(name: &str) -> Option<u64> {
    cutlass_export::read_render_name(name)
        .map(|(key, _, _)| key)
        .or_else(|| precompile::read_file_name(name))
}

/// Mark `file` as used now, so it outlasts the ones left behind.
pub(super) fn touch(file: &Path) {
    // One that cannot be marked only goes sooner.
    let _ = std::fs::File::options()
        .append(true)
        .open(file)
        .and_then(|file| file.set_modified(SystemTime::now()));
}

/// Delete the files of `folder` used longest ago until its renders and
/// pre-processed clips take no more than `budget` bytes. The ones whose key
/// is in `kept`, asked for only when something has to go, stay. Returns
/// whether any went.
fn prune(folder: &Path, budget: u64, kept: impl FnOnce() -> HashSet<u64>) -> bool {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return false;
    };
    let mut files: Vec<(SystemTime, u64, u64, PathBuf)> = entries
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let key = key_in(entry.file_name().to_str()?)?;
            let meta = entry.metadata().ok().filter(std::fs::Metadata::is_file)?;
            let used = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            Some((used, meta.len(), key, entry.path()))
        })
        .collect();
    let mut total: u64 = files.iter().map(|(_, bytes, _, _)| *bytes).sum();
    if total <= budget {
        return false;
    }
    let kept = kept();
    files.sort();
    let mut went = false;
    for (_, bytes, key, path) in files {
        if total <= budget {
            break;
        }
        if !kept.contains(&key) && std::fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(bytes);
            went = true;
        }
    }
    went
}

impl Shell {
    /// Hold the folder of renders and pre-processed clips to its budget.
    pub(super) fn prune_renders(&mut self) {
        let went = prune(&self.renders_folder(), self.renders.budget(), || {
            self.keys_played()
        });
        if went {
            self.renders.forget_gone();
            // Its copy may name a file that went.
            self.precompiled.forget();
        }
    }

    /// The keys of every file the open project can play as it is: the
    /// renders and the pre-processed clips of the draft in the window and,
    /// with a compound clip open, of each level above it. Back from the
    /// inside shows those levels again without another look in the folder.
    fn keys_played(&self) -> HashSet<u64> {
        let mut keys: HashSet<u64> = self.render_key_now().into_iter().collect();
        let above = self.outer_drafts();
        keys.extend(above.clone().map(cutlass_export::render_key));
        keys.extend(
            self.draft()
                .into_iter()
                .chain(above)
                .flat_map(|draft| &draft.materials.drafts)
                .filter_map(|material| material.draft.as_deref())
                .map(precompile::key_of),
        );
        keys
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use cutlass_model::{SegmentId, TimeRange};

    use super::*;
    use crate::shell::tests::{Temp, land_job, movie_project, shell};

    /// A file of `bytes` named `name`, last used `ago` seconds ago.
    fn file(folder: &Path, name: &str, bytes: usize, ago: u64) {
        let path = folder.join(name);
        std::fs::write(&path, vec![0_u8; bytes]).unwrap();
        std::fs::File::options()
            .append(true)
            .open(&path)
            .unwrap()
            .set_modified(SystemTime::now() - Duration::from_secs(ago))
            .unwrap();
    }

    fn names(folder: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(folder)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn the_files_used_longest_ago_go_and_only_past_the_budget() {
        let temp = Temp::new();
        let render = |key| cutlass_export::render_name(key, &TimeRange::new(0, 1_000_000), 540);
        file(&temp.path, &render(1), 100, 50);
        file(&temp.path, &render(2), 100, 40);
        file(&temp.path, "compound-0000000000000003.webp", 100, 30);
        file(&temp.path, &render(4), 100, 20);
        // Not one of ours, and one still being written.
        file(&temp.path, "holiday.mp4", 100, 90);
        file(&temp.path, &format!(".{}.part", render(5)), 100, 90);

        let all = names(&temp.path);
        assert!(!prune(&temp.path, 400, || panic!("nothing has to go")));
        assert_eq!(names(&temp.path), all);

        // The oldest is what the project plays, so the next ones go.
        assert!(prune(&temp.path, 250, || HashSet::from([1])));
        let mut left = vec![
            render(1),
            render(4),
            "holiday.mp4".to_owned(),
            format!(".{}.part", render(5)),
        ];
        left.sort();
        assert_eq!(names(&temp.path), left);

        // One used again outlasts one written later.
        touch(&temp.path.join(render(1)));
        assert!(prune(&temp.path, 100, HashSet::new));
        assert!(temp.path.join(render(1)).is_file());
        assert!(!temp.path.join(render(4)).exists());
        assert!(!prune(&temp.path.join("missing"), 0, HashSet::new));
    }

    #[test]
    fn an_edit_and_a_new_render_do_not_pile_up_files() {
        let temp = Temp::new();
        movie_project(&temp.path);
        let renders = temp.path.join("renders");
        let mut desktop = shell();
        desktop.set_renders_folder(renders.clone());
        // Room for no more than what the project plays.
        desktop.set_renders_budget(1);
        desktop.open_folder(&temp.path).unwrap();
        for (round, volume) in [0.9, 0.8, 0.7].into_iter().enumerate() {
            desktop.select(Some(SegmentId::new("two")));
            desktop.set_volume(volume).unwrap();
            desktop.render_selected(false).unwrap();
            land_job(&mut desktop);
            assert_eq!(names(&renders).len(), 1, "after render {}", round + 1);
            assert_eq!(desktop.rendered_spans().len(), 1, "the new one plays");
        }
        // Back at a state whose render went, the ruler does not claim one.
        desktop.undo().unwrap();
        assert!(desktop.rendered_spans().is_empty());
        desktop.redo().unwrap();
        assert_eq!(desktop.rendered_spans().len(), 1);

        // Left by an earlier build, it goes when a project opens; what that
        // project plays stays.
        desktop.save().unwrap();
        let kept = names(&renders);
        file(
            &renders,
            &cutlass_export::render_name(7, &TimeRange::new(0, 1_000_000), 540),
            100,
            0,
        );
        drop(desktop);
        let mut again = shell();
        again.set_renders_folder(renders.clone());
        again.set_renders_budget(1);
        again.open_folder(&temp.path).unwrap();
        assert_eq!(names(&renders), kept);
        assert_eq!(again.rendered_spans().len(), 1);
    }
}
