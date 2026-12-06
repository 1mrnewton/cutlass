use std::cell::Cell;
use std::path::{Path, PathBuf};

use cutlass_model::Micros;

use super::*;
use crate::tests::{Roots, Temp, fixture, still, tone};

/// Hears a job and stops it after `stop_after` fractions.
struct Watch {
    stages: std::cell::RefCell<Vec<String>>,
    heard: Cell<usize>,
    stop_after: usize,
}

impl Watch {
    fn new(stop_after: usize) -> Self {
        Self {
            stages: std::cell::RefCell::default(),
            heard: Cell::new(0),
            stop_after,
        }
    }
}

impl Job for Watch {
    fn stage(&self, text: &str) {
        self.stages.borrow_mut().push(text.to_owned());
    }

    fn fraction(&self, _: f32) {
        self.heard.set(self.heard.get() + 1);
    }

    fn cancelled(&self) -> bool {
        self.heard.get() >= self.stop_after
    }
}

fn local(name: &str) -> Option<PathBuf> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../local-files")
        .join(name);
    path.exists().then_some(path)
}

/// The first 0.4 s of a real movie, as its own clip.
fn short_movie(host: &mut PhoneHost) -> Option<SegmentId> {
    let movie = local("16929689_1920_1080_30fps.mp4")?;
    let material = host.import(&movie).unwrap();
    let clip = host.append(&material).unwrap();
    let start = clip::locate(host.draft(), &clip).unwrap().0.target.start;
    host.split(&clip, Micros(start.0 + 400_000)).unwrap();
    Some(clip)
}

#[test]
fn a_photo_is_refused_and_a_level_not_offered_is_refused() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let id = host
        .import_probed(&fixture("pattern.png"), still(2_000_000))
        .unwrap();
    let photo = host.append(&id).unwrap();
    assert!(host.copy_levels(&photo).is_none());
    assert!(host.copying(&photo, CopyKind::Enhance, 1).is_err());
    assert!(host.relighting(&photo, "warm_key", 1.0, "", 0.0).is_err());
    assert!(host.reframing(&photo, "9:16", 2, 2).is_err());
    assert!(host.beat_finding(&photo).is_err());
    let before = host.revision();
    let Some(movie) = short_movie(&mut host) else {
        return;
    };
    let after = host.revision();
    assert!(after > before);
    assert!(host.copying(&movie, CopyKind::Enhance, 3).is_err());
    assert!(host.copying(&movie, CopyKind::Interpolate, 45).is_err());
    assert!(
        host.relighting(&movie, "no such light", 1.0, "", 0.0)
            .is_err()
    );
    assert!(host.reframing(&movie, "7:5", 2, 2).is_err());
    assert_eq!(host.revision(), after, "a refusal changes nothing");
}

#[test]
fn a_copy_is_made_by_a_job_and_lands_its_level_in_one_undo_step() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let Some(clip) = short_movie(&mut host) else {
        return;
    };
    assert_eq!(host.copy_levels(&clip), Some(ClipLevels::default()));
    // Remove flicker needs no model.
    let mut job = host
        .copying(&clip, CopyKind::Deflicker, 1)
        .unwrap()
        .expect("no copy yet");
    assert!(job.models().is_empty());
    let models = temp.path.join("Models");
    // Stopped at once: nothing is kept and the level waits.
    let stop = Watch::new(0);
    assert!(job.run(&models, Compute::Cpu, &stop).is_err());
    assert_eq!(host.copy_levels(&clip).unwrap().deflicker, 0);
    let watch = Watch::new(usize::MAX);
    job.run(&models, Compute::Cpu, &watch).unwrap();
    assert!(watch.heard.get() > 0);
    assert_eq!(*watch.stages.borrow(), ["Processing"]);
    assert_eq!(host.land_ai(&job).unwrap(), 0);
    assert_eq!(host.copy_levels(&clip).unwrap().deflicker, 1);
    host.undo().unwrap();
    assert_eq!(host.copy_levels(&clip).unwrap().deflicker, 0);
    // The copy is in the project now: the level lands at once.
    assert!(
        host.copying(&clip, CopyKind::Deflicker, 1)
            .unwrap()
            .is_none()
    );
    assert_eq!(host.copy_levels(&clip).unwrap().deflicker, 1);
    // Turning it off needs no copy.
    assert!(
        host.copying(&clip, CopyKind::Deflicker, 0)
            .unwrap()
            .is_none()
    );
    assert_eq!(host.copy_levels(&clip).unwrap().deflicker, 0);
}

#[test]
fn a_job_whose_model_is_not_here_says_which_and_changes_nothing() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let Some(clip) = short_movie(&mut host) else {
        return;
    };
    let models = temp.path.join("Models");
    let revision = host.revision();
    let mut job = host.copying(&clip, CopyKind::Enhance, 1).unwrap().unwrap();
    assert_eq!(job.models(), [AiModel::Enhance]);
    let error = job
        .run(&models, Compute::Cpu, &Watch::new(usize::MAX))
        .unwrap_err();
    assert!(error.to_string().contains("Enhance quality"), "{error}");
    let mut job = host
        .relighting(&clip, "warm_key", 0.8, "", 0.0)
        .unwrap()
        .unwrap();
    assert_eq!(job.models(), [AiModel::Depth]);
    assert!(
        job.run(&models, Compute::Cpu, &Watch::new(usize::MAX))
            .is_err()
    );
    let job = host.reframing(&clip, "9:16", 2, 2).unwrap().unwrap();
    assert_eq!(job.models(), [AiModel::Depth]);
    assert_eq!(host.revision(), revision);
    assert!(host.relight_of(&clip).is_none());
    assert!(host.reframe_of(&clip).is_none());
    // Off needs no job.
    assert!(host.relighting(&clip, "", 0.0, "", 0.0).unwrap().is_none());
    assert!(host.reframing(&clip, "", 2, 2).unwrap().is_none());
}

#[test]
fn a_job_for_a_clip_that_went_does_not_land() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let Some(clip) = short_movie(&mut host) else {
        return;
    };
    let job = host
        .copying(&clip, CopyKind::Deflicker, 1)
        .unwrap()
        .unwrap();
    host.remove(&clip).unwrap();
    let revision = host.revision();
    assert!(host.land_ai(&job).is_err());
    assert_eq!(host.revision(), revision);
}

#[test]
fn beats_are_found_on_audio_only_and_marked_in_one_undo_step() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let file = temp.path.join("tone.wav");
    tone(&file, 12);
    let material = host.import(&file).unwrap();
    let song = host.append(&material).unwrap();
    let mut job = host.beat_finding(&song).unwrap();
    assert_eq!(job.models(), [AiModel::Beats]);
    let Some(models) = local("models") else {
        return;
    };
    if !AiModel::Beats.ready(&models) {
        return;
    }
    let watch = Watch::new(usize::MAX);
    job.run(&models, Compute::Cpu, &watch).unwrap();
    assert_eq!(
        *watch.stages.borrow(),
        [
            "Listening to the clip",
            "Loading the model",
            "Finding the beats"
        ]
    );
    let marks = |host: &PhoneHost| {
        host.lanes()
            .into_iter()
            .flat_map(|lane| lane.clips)
            .map(|clip| clip.beats.len())
            .sum::<usize>()
    };
    assert_eq!(marks(&host), 0);
    let marked = host.land_ai(&job).unwrap();
    assert_eq!(usize::try_from(marked).unwrap(), marks(&host));
    if marked > 0 {
        host.undo().unwrap();
        assert_eq!(marks(&host), 0);
        // The same beats again are all marked already... once redone.
        host.redo().unwrap();
        assert_eq!(host.land_ai(&job).unwrap(), 0);
    }
}
