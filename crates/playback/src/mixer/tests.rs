use cutlass_model::Mastering;

use super::*;
use crate::preview::tests::{draft, readers, write_tone_of};

/// A second of full-scale tone in a file of its own, and its draft, played
/// at half volume.
struct Tone {
    path: PathBuf,
    draft: Draft,
}

impl Tone {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("cutlass-mix-{}-{name}", std::process::id()));
        write_tone_of(&path, 48_000);
        let mut draft = draft(&path);
        draft.mastering.ceiling = None;
        Self { path, draft }
    }

    fn program<'a>(draft: &'a Draft, readers: &'a ReaderFactory, revision: u64) -> Program<'a> {
        Program {
            draft,
            revision,
            root: None,
            readers,
            gain_db: 0.0,
        }
    }

    fn job(&self, readers: &ReaderFactory) -> MixJob {
        MixJob {
            draft: self.draft.clone(),
            revision: 1,
            root: None,
            start: Micros(100_000),
            end: END,
            mastering: Self::program(&self.draft, readers, 1).mastering(),
        }
    }
}

impl Drop for Tone {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

const END: Micros = Micros(1_000_000);

fn volume(draft: &mut Draft) -> &mut f64 {
    let clip = draft
        .tracks
        .iter_mut()
        .flat_map(|track| &mut track.segments);
    &mut clip.last().expect("the clip").volume
}

/// The left samples in `bytes`.
fn left(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<FRAME_BYTES>()
        .0
        .iter()
        .map(|frame| f32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]))
        .collect()
}

#[test]
fn an_edit_that_cannot_be_heard_leaves_the_job_playing_as_it_is() {
    let tone = Tone::new("same.wav");
    let readers = readers();
    let mut state = State::default();
    state.start(Some(tone.job(&readers)));
    state.mixed = 960;
    let (generation, job) = (state.generation, state.job.clone().expect("job"));
    let mut edited = tone.draft.clone();
    edited.canvas_config.width += 2;
    let next = changed(&job, &Tone::program(&edited, &readers, 2), END);
    assert!(next.is_none(), "nothing to mix again");
    assert!(state.follow(2, next));
    assert_eq!(state.revision, Some(2));
    assert!(Arc::ptr_eq(&job, state.job.as_ref().expect("job")));
    assert_eq!((state.generation, state.mixed), (generation, 960));
}

#[test]
fn an_edit_taken_on_leaves_the_mix_and_later_edits_are_compared_with_it() {
    let tone = Tone::new("taken.wav");
    let readers = readers();
    let mut state = State::default();
    state.start(Some(tone.job(&readers)));
    let job = state.job.clone().expect("job");
    // The caller says this one cannot be heard; here it could be.
    let mut taken = tone.draft.clone();
    *volume(&mut taken) = 0.25;
    assert!(!state.adopt(7, &taken, 2), "not what plays");
    assert!(state.adopt(1, &taken, 2));
    assert_eq!(state.revision, Some(2));
    assert!(Arc::ptr_eq(&job, state.job.as_ref().expect("job")));
    let known = state.known().cloned().expect("job");
    assert_eq!((known.revision, known.start), (2, job.start));
    let same = changed(&known, &Tone::program(&taken, &readers, 3), END);
    assert!(same.is_none(), "it sounds as the draft taken on");
    // The next edit that is heard is mixed, and nothing is kept of the one
    // taken on.
    let heard = changed(&known, &Tone::program(&tone.draft, &readers, 3), END);
    assert!(state.follow(3, heard));
    assert!(state.taken.is_none());
    assert_eq!(state.known().map(|job| job.revision), Some(3));
}

#[test]
fn an_edit_that_can_be_heard_goes_on_in_the_same_stream() {
    let tone = Tone::new("heard.wav");
    let readers = readers();
    let mut state = State::default();
    state.start(Some(tone.job(&readers)));
    state.mixed = 1_920;
    let generation = state.generation;
    let job = state.job.clone().expect("job");
    let (mut heard, mut stream) = (Heard::new(), PlayStream::new(&job));
    let mut played = Vec::new();
    for _ in 0..2 {
        played.extend(stream.step(&job, &readers, &mut heard).bytes);
    }

    let mut edited = tone.draft.clone();
    *volume(&mut edited) = 0.25;
    let next = changed(&job, &Tone::program(&edited, &readers, 2), END);
    assert!(state.follow(2, next));
    assert_eq!((state.generation, state.mixed), (generation, 1_920));
    let job = state.job.clone().expect("job");
    assert_eq!((job.revision, job.start), (2, Micros(100_000)));
    let step = stream.step(&job, &readers, &mut heard);
    assert_eq!(step.mixed.map(|(first, _)| first), Some(1_920));
    played.extend(step.bytes);

    let samples = left(&played);
    assert_eq!(samples.len(), 3 * WINDOW as usize, "no frame lost or added");
    let (before, after) = samples.split_at(1_920);
    assert!(before.iter().all(|sample| (sample - 0.5).abs() < 0.001));
    assert!(after.iter().all(|sample| (sample - 0.25).abs() < 0.001));
}

#[test]
fn a_change_of_mastering_loses_no_frame_of_the_stream() {
    let tone = Tone::new("master.wav");
    let readers = readers();
    let mut job = tone.job(&readers);
    let (mut heard, mut stream) = (Heard::new(), PlayStream::new(&job));
    let mut frames = 0;
    let mut windows = 0;
    // The limiter off, on, then at another ceiling, two windows each.
    for ceiling in [None, Some(Mastering::DEFAULT_CEILING), Some(-9.0)] {
        let mut edited = tone.draft.clone();
        edited.mastering.ceiling = ceiling;
        if let Some(next) = changed(&job, &Tone::program(&edited, &readers, 2), END) {
            job = next;
        }
        for _ in 0..2 {
            frames += stream.step(&job, &readers, &mut heard).bytes.len() / FRAME_BYTES;
            windows += 1;
        }
    }
    let held = stream.mastered.finish().len() / FRAME_BYTES;
    assert!(held > 0, "the limiter runs");
    assert_eq!(frames + held, windows * WINDOW as usize);
}

#[test]
fn a_job_mixed_to_its_end_is_played_anew_when_an_edit_can_be_heard() {
    let tone = Tone::new("ended.wav");
    let readers = readers();
    let mut state = State::default();
    state.start(Some(tone.job(&readers)));
    state.ended = true;
    let job = state.job.clone().expect("job");
    let same = changed(&job, &Tone::program(&tone.draft, &readers, 2), END);
    assert!(state.follow(2, same), "a picture edit needs no new stream");
    // The cut now goes on past where the mix ended.
    let longer = changed(
        &job,
        &Tone::program(&tone.draft, &readers, 3),
        Micros(1_500_000),
    );
    assert!(!state.follow(3, longer));
    assert_eq!(state.revision, Some(2));
}

#[test]
fn a_cut_made_longer_during_the_last_step_is_not_lost() {
    let tone = Tone::new("race.wav");
    let readers = readers();
    let mut state = State::default();
    state.start(Some(tone.job(&readers)));
    let job = state.job.clone().expect("job");
    // A step that ends the job it was made of leaves it be.
    state.stepped(&job, true);
    assert!(state.ended && state.job.is_some());
    // One the job was changed under: the next tick starts a new stream.
    state.start(Some(tone.job(&readers)));
    let job = state.job.clone().expect("job");
    let longer = changed(
        &job,
        &Tone::program(&tone.draft, &readers, 2),
        Micros(1_500_000),
    );
    assert!(state.follow(2, longer));
    state.stepped(&job, false);
    assert!(state.job.is_some(), "still being mixed");
    state.stepped(&job, true);
    assert!(state.job.is_none() && state.revision.is_none());
}
