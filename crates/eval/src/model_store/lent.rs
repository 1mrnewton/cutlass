//! Models just brought into a project, held for a short while.
//!
//! An import reads the whole file to say what is in it. Its library picture
//! wants the model next, and then the preview, once the clip is placed.
//! Nobody holds it in between, so each would read the file again. The one
//! the import read is lent to them here until they had time to ask.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, PoisonError, Weak};
use std::time::{Duration, Instant};

use cutlass_glb::Model;

use super::{Entry, Stamp, Store, locked, store};

/// How long a model waits for whoever wants it next: time to find the card
/// of a file just imported and drag it to the timeline.
const LENT_FOR: Duration = Duration::from_secs(30);

/// What the models waiting may take together, in bytes. The last one
/// brought in waits whatever it takes.
const MOST: usize = 512 << 20;

/// Rung when a model is lent, as its time may be up before the others'.
static LENT: Condvar = Condvar::new();

pub(super) struct Lent {
    /// The folder of the project it was brought into.
    project: PathBuf,
    model: Arc<Model>,
    until: Instant,
}

/// Hold `model`, which [`super::read_model`] gave for the file at `source`,
/// for a short while as the one in the file at `stored`: the same file, or
/// the copy of it just made for the project in the folder `project`. Does
/// nothing when the file changed since it was read.
pub fn lend_model(project: &Path, source: &Path, stored: &Path, model: Arc<Model>) {
    lend_for(project, source, stored, model, LENT_FOR);
}

pub(super) fn lend_for(
    project: &Path,
    source: &Path,
    stored: &Path,
    model: Arc<Model>,
    time: Duration,
) {
    let (Some(now), Some(stamp)) = (Stamp::of(source), Stamp::of(stored)) else {
        return;
    };
    let mut store = locked(store());
    let read = match store.files.get(source) {
        Some((read, Entry::Read(held))) => {
            *read == now && read.length == stamp.length && Weak::as_ptr(held) == Arc::as_ptr(&model)
        }
        _ => false,
    };
    if !read {
        return;
    }
    if stored != source {
        store.remember(stored, stamp, &model);
        let entry = Entry::Read(Arc::downgrade(&model));
        store.files.insert(stored.to_path_buf(), (stamp, entry));
    }
    store.lent.push(Lent {
        project: project.to_path_buf(),
        model,
        until: Instant::now() + time,
    });
    LENT.notify_all();
    let mut gone = store.over(MOST);
    if !store.timing {
        let timer = std::thread::Builder::new().name("cutlass-3d-lent".to_owned());
        store.timing = timer.spawn(wait_out).is_ok();
        if !store.timing {
            gone.append(&mut store.lent);
        }
    }
    // Letting go of a large model takes a while: not under the lock.
    drop(store);
    drop(gone);
}

/// Lets go of each lent model as its time is up, until there is none.
fn wait_out() {
    let mut store = locked(store());
    loop {
        let now = Instant::now();
        let gone = store.take_lent(|lent| lent.until <= now);
        let next = store.lent.iter().map(|lent| lent.until).min();
        store.timing = next.is_some();
        if !gone.is_empty() {
            drop(store);
            drop(gone);
            if next.is_none() {
                return;
            }
            store = locked(super::store());
            continue;
        }
        let Some(next) = next else { return };
        store = LENT
            .wait_timeout(store, next.saturating_duration_since(now))
            .unwrap_or_else(PoisonError::into_inner)
            .0;
    }
}

/// Stop holding what [`lend_model`] holds for the project in the folder
/// `project`, which was closed.
pub fn recall_models(project: &Path) {
    let gone = locked(store()).take_lent(|lent| lent.project == project);
    drop(gone);
}

impl Store {
    fn take_lent(&mut self, wanted: impl Fn(&Lent) -> bool) -> Vec<Lent> {
        self.lent.extract_if(.., |lent| wanted(lent)).collect()
    }

    /// Takes the models lent longest ago until the rest take `most` bytes
    /// or only the last is left.
    fn over(&mut self, most: usize) -> Vec<Lent> {
        let mut total: usize = self.lent.iter().map(|lent| lent.model.bytes()).sum();
        let mut count = 0;
        for lent in self.lent.iter().rev().skip(1).rev() {
            if total <= most {
                break;
            }
            total = total.saturating_sub(lent.model.bytes());
            count += 1;
        }
        self.lent.drain(..count).collect()
    }
}

#[cfg(test)]
mod tests {
    use cutlass_glb::testing::triangle;

    use super::super::tests::{Folder, reads};
    use super::super::{held_model, read_model};
    use super::*;

    const LONG: Duration = Duration::from_secs(600);

    fn bring(folder: &Folder, project: &Path, name: &str, time: Duration) -> PathBuf {
        let source = folder.file(name, &triangle().bytes());
        let stored = folder.0.join(format!("copy of {name}"));
        let model = read_model(&source).unwrap();
        std::fs::copy(&source, &stored).unwrap();
        lend_for(project, &source, &stored, model, time);
        stored
    }

    #[test]
    fn an_import_its_picture_and_the_preview_read_the_file_once() {
        let folder = Folder::new();
        let project = folder.0.join("project");
        let stored = bring(&folder, &project, "a.glb", LONG);
        let first = read_model(&stored).unwrap().id();
        assert_eq!(read_model(&stored).unwrap().id(), first);
        assert_eq!(super::super::model_motions(&stored).unwrap().len(), 0);
        assert_eq!(reads(&folder.0.join("a.glb")), 1);
        assert_eq!(reads(&stored), 0);
        // Another project closing takes nothing from it; its own does.
        recall_models(&folder.0.join("other"));
        assert!(held_model(&stored).is_some());
        recall_models(&project);
        assert!(held_model(&stored).is_none());
    }

    #[test]
    fn a_lent_model_goes_when_its_time_is_up() {
        let folder = Folder::new();
        let project = folder.0.join("project");
        let stays = bring(&folder, &project, "long.glb", LONG);
        let short = bring(&folder, &project, "short.glb", Duration::from_millis(1));
        let started = Instant::now();
        while held_model(&short).is_some() {
            assert!(started.elapsed() < Duration::from_secs(60), "never let go");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(held_model(&stays).is_some());
        recall_models(&project);
    }

    #[test]
    fn past_what_they_may_take_the_first_lent_goes_and_the_last_stays() {
        let mut store = Store::default();
        for name in ["a", "b", "c"] {
            store.lent.push(Lent {
                project: PathBuf::from(name),
                model: Arc::new(Model::parse(&triangle().bytes()).unwrap()),
                until: Instant::now(),
            });
        }
        let one = store.lent[0].model.bytes();
        assert!(one >= 3 * (12 + 12 + 4), "{one}");
        assert!(store.over(one * 3).is_empty());
        let names = |lent: &[Lent]| {
            let names = lent.iter().map(|lent| lent.project.display().to_string());
            names.collect::<String>()
        };
        assert_eq!(names(&store.over(one * 2)), "a");
        assert_eq!(names(&store.over(0)), "b");
        assert_eq!(names(&store.lent), "c");
    }

    #[test]
    fn a_file_that_changed_since_it_was_read_is_not_lent() {
        let folder = Folder::new();
        let source = folder.file("a.glb", &triangle().bytes());
        let model = read_model(&source).unwrap();
        folder.file("a.glb", &[triangle().bytes(), vec![0; 4]].concat());
        lend_for(&folder.0, &source, &source, Arc::clone(&model), LONG);
        assert_eq!(Arc::strong_count(&model), 1);
        let gone = folder.0.join("gone.glb");
        lend_for(&folder.0, &gone, &source, Arc::clone(&model), LONG);
        assert_eq!(Arc::strong_count(&model), 1);
    }
}
