use std::cell::Cell;
use std::path::{Path, PathBuf};

use cutlass_model::{Micros, TrackType};

use super::*;
use crate::tests::{Roots, Temp, fixture, still, tone};

/// Hears a job, and stops it after `stop_after` fractions.
struct Watch {
    heard: Cell<usize>,
    stop_after: usize,
}

impl Watch {
    fn new(stop_after: usize) -> Self {
        Self {
            heard: Cell::new(0),
            stop_after,
        }
    }
}

impl Job for Watch {
    fn stage(&self, _: &str) {}

    fn fraction(&self, done: f32) {
        assert!((0.0..=1.0).contains(&done), "{done}");
        self.heard.set(self.heard.get() + 1);
    }

    fn cancelled(&self) -> bool {
        self.heard.get() >= self.stop_after
    }
}

/// A `Models` folder under `temp` holding the voice model, prepared from
/// the author's checkpoint, or `None` when this machine has none.
fn models(temp: &Temp) -> Option<PathBuf> {
    let checkpoint = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../local-files/models/voice/model_120.ckpt.best");
    if !checkpoint.is_file() {
        assert!(
            std::env::var_os("CUTLASS_REQUIRE_VOICE_MODEL").is_none(),
            "CUTLASS_REQUIRE_VOICE_MODEL is set and {} is missing",
            checkpoint.display()
        );
        return None;
    }
    let models = temp.path.join("Models");
    let dir = AiModel::Voice.dir(&models);
    std::fs::create_dir_all(&dir).unwrap();
    let prepared =
        cutlass_audio::clean::Denoiser::prepare(&std::fs::read(&checkpoint).unwrap()).unwrap();
    std::fs::write(dir.join(AiModel::Voice.weights()), prepared).unwrap();
    assert!(AiModel::Voice.ready(&models));
    Some(models)
}

/// A project with one sound clip: two seconds of a tone.
fn sound_project(temp: &Temp) -> (PhoneHost, SegmentId) {
    let roots = Roots::new(temp);
    let mut host = roots.create();
    let file = temp.path.join("tone.wav");
    tone(&file, 2);
    let material = host.import(&file).unwrap();
    let clip = host.append(&material).unwrap();
    (host, clip)
}

/// How loud the cut's mix is, in LUFS, as export hears it; `None` when it
/// is too quiet to read.
fn loudness(host: &PhoneHost) -> Option<f64> {
    host.measure_mix(crate::PhoneMastering {
        ceiling: None,
        loudness: None,
    })
    .unwrap()
    .levels
    .integrated
}

fn volume(host: &PhoneHost, clip: &SegmentId) -> f64 {
    clip::locate(host.draft(), clip).unwrap().0.volume
}

fn sound_clips(host: &PhoneHost) -> usize {
    host.draft()
        .tracks
        .iter()
        .filter(|track| track.kind == TrackType::Audio)
        .map(|track| track.segments.len())
        .sum()
}

#[test]
fn a_clip_with_no_sound_of_its_own_has_no_voice_tools() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let id = host
        .import_probed(&fixture("pattern.png"), still(2_000_000))
        .unwrap();
    let photo = host.append(&id).unwrap();
    assert_eq!(host.clean_voice_of(&photo), None);
    let revision = host.revision();
    let error = host
        .cleaning_voice(&photo, true, None)
        .err()
        .unwrap()
        .to_string();
    assert_eq!(error, "the clip has no sound of its own");
    assert!(host.isolating_voice(&photo, false).is_err());
    let gone = SegmentId::new("gone");
    assert_eq!(host.clean_voice_of(&gone), None);
    assert!(host.cleaning_voice(&gone, true, None).is_err());
    assert!(host.isolating_voice(&gone, true).is_err());
    assert_eq!(host.revision(), revision);
}

#[test]
fn turning_a_tool_on_waits_for_its_sound_and_off_is_stored_at_once() {
    let temp = Temp::new();
    let (mut host, clip) = sound_project(&temp);
    let off = PhoneCleanVoice {
        reduce_noise: false,
        enhance: None,
        made: false,
        isolate_refusal: String::new(),
    };
    assert_eq!(host.clean_voice_of(&clip), Some(off.clone()));
    let revision = host.revision();
    // Both off already: nothing to make and no step.
    assert!(host.cleaning_voice(&clip, false, None).unwrap().is_none());
    for intensity in [-1.0, 100.5, f64::NAN] {
        assert!(
            host.cleaning_voice(&clip, false, Some(intensity)).is_err(),
            "{intensity}"
        );
    }
    // On, the project lacks the sound: a job, and the draft waits for it.
    let mut job = host
        .cleaning_voice(&clip, true, Some(CleanVoice::DEFAULT_INTENSITY))
        .unwrap()
        .unwrap();
    assert_eq!(job.model(), AiModel::Voice);
    assert_eq!(host.revision(), revision);
    assert_eq!(host.clean_voice_of(&clip), Some(off.clone()));
    // With no model on the phone the job says so and changes nothing.
    let error = job
        .run(&temp.path.join("NoModels"), &Watch::new(usize::MAX))
        .unwrap_err()
        .to_string();
    assert!(error.contains("model is not on this device"), "{error}");
    assert_eq!(host.revision(), revision);
    assert_eq!(host.clean_voice_of(&clip), Some(off));
}

#[test]
fn a_clip_of_more_than_an_hour_is_refused_before_a_job_starts() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let file = temp.path.join("tone.wav");
    tone(&file, 1);
    let long = host
        .import_probed(
            &file,
            crate::Probed::Audio {
                duration: cutlass_ai::clean_voice::LONGEST + 1_000_000,
            },
        )
        .unwrap();
    let clip = host.append(&long).unwrap();
    let said = cutlass_ai::clean_voice::TOO_LONG;
    assert_eq!(
        host.cleaning_voice(&clip, true, None)
            .err()
            .unwrap()
            .to_string(),
        said
    );
    assert_eq!(
        host.isolating_voice(&clip, false)
            .err()
            .unwrap()
            .to_string(),
        said
    );
}

#[test]
fn a_cleaned_sound_lands_its_setting_in_one_undo_step() {
    let temp = Temp::new();
    let Some(models) = models(&temp) else {
        return;
    };
    let (mut host, clip) = sound_project(&temp);
    let revision = host.revision();
    let recorded = loudness(&host).unwrap();

    // Stopped, the job changes nothing.
    let mut stopped = host.cleaning_voice(&clip, true, None).unwrap().unwrap();
    let error = stopped.run(&models, &Watch::new(2)).unwrap_err();
    assert_eq!(error.to_string(), "stopped");
    assert_eq!(host.revision(), revision);
    assert!(!host.clean_voice_of(&clip).unwrap().reduce_noise);

    let mut job = host.cleaning_voice(&clip, true, None).unwrap().unwrap();
    let watch = Watch::new(usize::MAX);
    job.run(&models, &watch).unwrap();
    assert!(watch.heard.get() > 2);
    assert_eq!(host.revision(), revision, "the sound is made apart");
    host.land_voice(&job).unwrap();
    let on = host.clean_voice_of(&clip).unwrap();
    assert!(on.reduce_noise && on.made);
    assert_eq!(on.enhance, None);
    let landed = host.revision();
    // The cut now plays the cleaned sound, not the file: a bare tone is
    // noise to the model, and most of it is gone.
    let cleaned = loudness(&host);
    println!("recorded {recorded:.1} LUFS, cleaned {cleaned:?}");
    assert!(cleaned.is_none_or(|cleaned| cleaned < recorded - 6.0));
    // The same setting, its sound made: no job and no step.
    assert!(host.cleaning_voice(&clip, true, None).unwrap().is_none());
    assert_eq!(host.revision(), landed);

    // Its sound gone from the project (made on another device, say), the
    // same setting makes it again and stores nothing new.
    let sounds = host.root().join("Resources").join("audio_voice");
    assert!(sounds.is_dir(), "{}", sounds.display());
    std::fs::remove_dir_all(&sounds).unwrap();
    assert!(!host.clean_voice_of(&clip).unwrap().made);
    assert_eq!(
        loudness(&host),
        Some(recorded),
        "it plays its file meanwhile"
    );
    let mut again = host.cleaning_voice(&clip, true, None).unwrap().unwrap();
    again.run(&models, &Watch::new(usize::MAX)).unwrap();
    host.land_voice(&again).unwrap();
    assert_eq!(host.revision(), landed);
    assert!(host.clean_voice_of(&clip).unwrap().made);

    // Off is stored at once, and each change undoes on its own.
    assert!(host.cleaning_voice(&clip, false, None).unwrap().is_none());
    assert!(!host.clean_voice_of(&clip).unwrap().reduce_noise);
    host.undo().unwrap();
    assert!(host.clean_voice_of(&clip).unwrap().reduce_noise);
    host.undo().unwrap();
    assert!(!host.clean_voice_of(&clip).unwrap().reduce_noise);
}

#[test]
fn a_clip_that_changed_while_its_sound_was_made_keeps_its_setting() {
    let temp = Temp::new();
    let Some(models) = models(&temp) else {
        return;
    };
    let (mut host, clip) = sound_project(&temp);
    let mut job = host
        .cleaning_voice(&clip, false, Some(50.0))
        .unwrap()
        .unwrap();
    job.run(&models, &Watch::new(usize::MAX)).unwrap();
    // Cut in two meanwhile, the clip plays another stretch of its file.
    let start = clip::locate(host.draft(), &clip).unwrap().0.target.start;
    host.split(&clip, Micros(start.0 + 500_000)).unwrap();
    let revision = host.revision();
    let error = host.land_voice(&job).unwrap_err().to_string();
    assert_eq!(error, "the clip changed while its sound was cleaned");
    assert_eq!(host.revision(), revision);
    assert_eq!(host.clean_voice_of(&clip).unwrap().enhance, None);
}

#[test]
fn an_isolated_voice_lands_on_its_own_clip_and_the_clip_goes_silent() {
    let temp = Temp::new();
    let Some(models) = models(&temp) else {
        return;
    };
    let (mut host, clip) = sound_project(&temp);
    host.set_volume(&clip, 0.8).unwrap();
    let before = host.draft().clone();
    let revision = host.revision();
    assert_eq!(sound_clips(&host), 1);

    let mut stopped = host.isolating_voice(&clip, true).unwrap();
    // Landed before it ran, or stopped, it changes nothing.
    assert!(host.land_voice(&stopped).is_err());
    let error = stopped.run(&models, &Watch::new(2)).unwrap_err();
    assert_eq!(error.to_string(), "stopped");
    assert!(host.land_voice(&stopped).is_err());
    assert_eq!(host.revision(), revision);

    let mut job = host.isolating_voice(&clip, true).unwrap();
    job.run(&models, &Watch::new(usize::MAX)).unwrap();
    assert_eq!(host.revision(), revision);
    host.land_voice(&job).unwrap();
    // The voice and the rest play under the clip at its volume, and the
    // clip itself is not heard a second time.
    assert_eq!(sound_clips(&host), 3);
    assert_eq!(volume(&host, &clip), 0.0);
    let target = clip::locate(host.draft(), &clip).unwrap().0.target.clone();
    let new: Vec<_> = host
        .draft()
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .filter(|segment| segment.id != clip)
        .collect();
    assert_eq!(new.len(), 2);
    for segment in &new {
        assert_eq!(segment.target, target);
        assert_eq!(segment.volume, 0.8);
    }
    let names: Vec<Option<&str>> = host
        .draft()
        .materials
        .audios
        .iter()
        .filter(|audio| audio.path.contains("audio_separated"))
        .map(|audio| audio.name())
        .collect();
    assert_eq!(names, [Some("tone voice"), Some("tone rest")]);
    for audio in &host.draft().materials.audios {
        if audio.path.contains("audio_separated") {
            assert!(audio.path.starts_with("Resources/"), "{}", audio.path);
            assert!(host.root().join(&audio.path).is_file());
        }
    }
    // One undo step brings everything back.
    host.undo().unwrap();
    assert_eq!(host.draft(), &before);
    assert_eq!(volume(&host, &clip), 0.8);
}

#[test]
fn a_clip_on_a_speed_curve_is_refused_as_on_the_desktop() {
    let movie = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../local-files/16929689_1920_1080_30fps.mp4");
    if !movie.exists() {
        return;
    }
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let material = host.import(&movie).unwrap();
    let clip = host.append(&material).unwrap();
    assert_eq!(
        host.clean_voice_of(&clip).unwrap().isolate_refusal,
        String::new()
    );
    host.set_speed_curve(&clip, &[(0.0, 1.0), (1.0, 2.0)])
        .unwrap();
    let said = "Isolate voice takes a clip at one speed; take its speed curve off first";
    assert_eq!(host.clean_voice_of(&clip).unwrap().isolate_refusal, said);
    assert_eq!(
        host.isolating_voice(&clip, false)
            .err()
            .unwrap()
            .to_string(),
        said
    );
}

#[test]
fn a_sweep_makes_the_sounds_that_went_missing_and_an_export_waits_for_it() {
    let temp = Temp::new();
    let Some(models) = models(&temp) else {
        return;
    };
    let (mut host, clip) = sound_project(&temp);
    let photo = host
        .import_probed(&fixture("pattern.png"), still(2_000_000))
        .unwrap();
    host.append(&photo).unwrap();
    let end = |time: i64| crate::Drag {
        row: 0,
        time: Micros(time),
        snap: Micros(0),
        playhead: Micros(0),
    };
    host.trim(&clip, false, end(1_000_000)).unwrap();
    assert!(
        host.sweeping_voices(false).unwrap().is_none(),
        "no tool is on"
    );
    let mut job = host.cleaning_voice(&clip, true, None).unwrap().unwrap();
    job.run(&models, &Watch::new(usize::MAX)).unwrap();
    host.land_voice(&job).unwrap();
    assert!(host.sweeping_voices(false).unwrap().is_none());

    // Trimmed longer, the clip plays more of its file than was cleaned.
    host.trim(&clip, false, end(2_000_000)).unwrap();
    assert!(!host.clean_voice_of(&clip).unwrap().made);
    let out = temp.path.join("cut.mp4");
    let refused = host.export(&out, 720, &mut |_, _| true).unwrap_err();
    assert_eq!(refused.to_string(), UNCLEANED);
    assert!(!out.exists());

    // A stopped sweep is not started again after the next edit.
    let sweep = host.sweeping_voices(false).unwrap().unwrap();
    assert_eq!(sweep.sounds(), 1);
    let stopped = sweep.run(&models, &Watch::new(2)).unwrap_err();
    assert_eq!(stopped.to_string(), "stopped");
    host.hold_voices(&sweep);
    assert!(host.sweeping_voices(false).unwrap().is_none());
    assert!(host.export(&out, 720, &mut |_, _| true).is_err());

    // The export asks again, and goes out with the cleaned sound.
    let sweep = host.sweeping_voices(true).unwrap().unwrap();
    let revision = host.revision();
    sweep.run(&models, &Watch::new(usize::MAX)).unwrap();
    assert_eq!(host.revision(), revision, "the sound is made apart");
    assert!(host.clean_voice_of(&clip).unwrap().made);
    assert!(host.sweeping_voices(true).unwrap().is_none());
    host.export(&out, 720, &mut |_, _| true).unwrap();
    assert!(out.is_file());
}
