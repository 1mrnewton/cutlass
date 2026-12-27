use std::cell::{Cell, RefCell};
use std::fs::File;
use std::path::{Path, PathBuf};

use cutlass_container::{Demux, OpenError};
use cutlass_engine::ReaderFactory;
use cutlass_model::{
    CleanVoice, Draft, MaterialAudio, MaterialDraft, MaterialId, Micros, Segment, TimeRange, Track,
    TrackType,
};

use super::*;

fn open_wav(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let file = File::open(path).map_err(|error| OpenError::Source {
        message: error.to_string(),
    })?;
    let length = file
        .metadata()
        .map_err(|error| OpenError::Source {
            message: error.to_string(),
        })?
        .len();
    Ok(Box::new(cutlass_riff::WavDemux::open(file, length)?))
}

fn readers() -> ReaderFactory {
    let mut readers = ReaderFactory::new();
    readers.register_container(cutlass_riff::probe, open_wav);
    cutlass_pcm::register_decoders(readers.decoders_mut());
    readers
}

#[derive(Default)]
struct TestJob {
    stop: Cell<bool>,
    stop_at: Option<f32>,
    stages: RefCell<Vec<String>>,
    last: Cell<f32>,
}

impl Job for TestJob {
    fn stage(&self, text: &str) {
        self.stages.borrow_mut().push(text.to_owned());
    }
    fn fraction(&self, done: f32) {
        assert!((0.0..=1.0).contains(&done), "{done}");
        self.last.set(done);
        if self.stop_at.is_some_and(|at| done >= at) {
            self.stop.set(true);
        }
    }
    fn cancelled(&self) -> bool {
        self.stop.get()
    }
}

struct Temp(PathBuf);

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn temp(name: &str) -> Temp {
    let dir = std::env::temp_dir().join(format!("cutlass-ai-voice-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    Temp(dir)
}

/// Two seconds of stereo at 44.1 kHz: hiss throughout, and from 0.6 s to
/// 1.4 s a buzzing vowel, on the left and quieter on the right.
fn talk() -> Vec<f32> {
    let rate = 44_100.0;
    let mut seed = 7_u32;
    (0..88_200)
        .flat_map(|i| {
            let t = i as f32 / rate;
            let swell = if (0.6..1.4).contains(&t) {
                0.5 - 0.5 * (std::f32::consts::TAU * (t - 0.6) / 0.8).cos()
            } else {
                0.0
            };
            let voice: f32 = (1..12)
                .map(|h| (std::f32::consts::TAU * 150.0 * h as f32 * t).sin() / h as f32)
                .sum::<f32>()
                * 0.15
                * swell;
            let mut hiss = || {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 8) as f32 / 16_777_216.0 - 0.5
            };
            [voice + 0.05 * hiss(), 0.5 * voice + 0.05 * hiss()]
        })
        .collect()
}

/// A project holding `talk.wav` and a draft playing 1.5 s of it from
/// 0.25 s in, with `voice`.
fn project(name: &str, voice: Option<CleanVoice>) -> (Temp, Draft) {
    let root = temp(name);
    let mut file = File::create(root.0.join("talk.wav")).unwrap();
    write_float_wav(&mut file, 44_100, 2, &talk()).unwrap();
    let mut draft = Draft::empty("draft");
    draft.duration = Micros(1_500_000);
    draft.materials.audios.push(MaterialAudio {
        id: MaterialId::new("talk"),
        path: "talk.wav".to_owned(),
        duration: Micros(2_000_000),
        ..MaterialAudio::default()
    });
    let mut track = Track::main("sound");
    track.kind = TrackType::Audio;
    let mut segment = Segment::new("clip", "talk", TimeRange::new(0, 1_500_000));
    segment.source_range = Some(TimeRange::new(250_000, 1_500_000));
    segment.clean_voice = voice;
    track.segments.push(segment);
    draft.tracks = vec![track];
    (root, draft)
}

fn noise() -> Option<CleanVoice> {
    Some(CleanVoice {
        reduce_noise: true,
        ..CleanVoice::default()
    })
}

/// The model's folder: the author's checkpoint prepared into `into`, or
/// `None` when this machine has no checkpoint.
fn model_dir(into: &Path) -> Option<PathBuf> {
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
    let dir = into.join("voice");
    std::fs::create_dir_all(&dir).unwrap();
    let prepared = Denoiser::prepare(&std::fs::read(&checkpoint).unwrap()).unwrap();
    std::fs::write(dir.join(cutlass_audio::clean::VOICE_WEIGHTS), prepared).unwrap();
    Some(dir)
}

fn write_float_wav(
    file: &mut File,
    rate: u32,
    channels: usize,
    samples: &[f32],
) -> std::io::Result<()> {
    let shape = Shape {
        rate,
        channels,
        frames: samples.len() / channels,
    };
    file.write_all(&wav_head(shape)?)?;
    write_floats(file, samples)
}

/// The whole of a WAV in the project, read as the player reads it.
fn read_all(path: &Path) -> (Vec<f32>, u32, usize) {
    let mut media = readers().open(path).unwrap();
    let rate = media
        .info()
        .streams
        .iter()
        .find_map(|stream| stream.sample_rate)
        .unwrap();
    let pcm = media.audio_from(Micros(0), 400_000).unwrap();
    (pcm.as_f32().unwrap().to_vec(), rate, pcm.layout.len())
}

fn rms(samples: &[f32]) -> f32 {
    (samples.iter().map(|x| x * x).sum::<f32>() / samples.len().max(1) as f32).sqrt()
}

#[test]
fn a_float_wave_reads_back_sample_for_sample() {
    let root = temp("wav");
    let path = root.0.join("x.wav");
    let samples: Vec<f32> = (0..300).map(|i| (i as f32 / 300.0) - 0.5).collect();
    let mut file = File::create(&path).unwrap();
    write_float_wav(&mut file, 32_000, 3, &samples).unwrap();
    drop(file);
    let (read, rate, channels) = read_all(&path);
    assert_eq!((rate, channels), (32_000, 3));
    assert_eq!(read, samples);
}

#[test]
fn only_clips_with_a_tool_on_and_no_sound_yet_are_missing() {
    let (root, mut draft) = project("missing", noise());
    let asks = missing_sounds(&draft, &root.0);
    assert_eq!(asks.len(), 1);
    assert_eq!(asks[0].range, TimeRange::new(250_000, 1_500_000));
    assert_eq!(
        missing_sound(&draft, &root.0, &SegmentId::new("clip")).unwrap(),
        Some(asks[0].clone())
    );
    draft.tracks[0].segments[0].clean_voice = None;
    assert!(missing_sounds(&draft, &root.0).is_empty());
    assert!(missing_sound(&draft, &root.0, &SegmentId::new("clip")).is_err());
}

#[cfg(unix)]
#[test]
fn a_sound_is_not_written_through_a_link_left_beside_it() {
    let (root, draft) = project("linked", noise());
    let ask = missing_sounds(&draft, &root.0).remove(0);
    let path = sound_file(&root.0, ask.clean.kind(), &ask.key(), &ask.range).unwrap();
    let mine = root.0.join("mine");
    std::fs::write(&mine, b"mine").unwrap();
    std::os::unix::fs::symlink(&mine, path.with_extension("wav.part")).unwrap();
    let shape = Shape {
        rate: 48_000,
        channels: 1,
        frames: 64,
    };
    let mut sound = SoundFile::create(&root.0, &ask, shape).unwrap();
    sound.write(&[0.5; 64]).unwrap();
    assert_eq!(sound.finish().unwrap(), path);
    assert_eq!(std::fs::read(&mine).unwrap(), b"mine");
}

#[test]
fn a_clip_inside_a_compound_clip_is_swept_too() {
    let (root, inner) = project("grouped", noise());
    let asks = missing_sounds(&inner, &root.0);
    let mut draft = Draft::empty("outer");
    draft.duration = inner.duration;
    let whole = TimeRange::new(0, inner.duration.0);
    let mut group = Segment::new("group", "inside", whole.clone());
    group.source_range = Some(whole);
    draft.tracks[0].segments.push(group);
    draft.materials.drafts.push(MaterialDraft {
        id: "inside".into(),
        draft: Some(Box::new(inner)),
        ..MaterialDraft::default()
    });
    assert_eq!(asks.len(), 1);
    assert_eq!(due_sounds(&draft, &root.0, &HashSet::new()), asks);
}

#[test]
fn a_sweep_makes_what_is_missing_but_not_what_failed() {
    let (root, mut draft) = project("sweep", noise());
    let mut failed = HashSet::new();
    let due = due_sounds(&draft, &root.0, &failed);
    assert_eq!(due, missing_sounds(&draft, &root.0));
    assert_eq!(due.len(), 1);
    // A failed sound is not started again, sweep after sweep.
    failed.insert(failure_key(&due[0]));
    assert!(due_sounds(&draft, &root.0, &failed).is_empty());
    // Trimmed, the clip asks for another stretch: that one is due.
    let clip = &mut draft.tracks[0].segments[0];
    let range = clip.source_range.as_mut().unwrap();
    range.duration = Micros(range.duration.0 + 100_000);
    clip.target.duration = Micros(clip.target.duration.0 + 100_000);
    let again = due_sounds(&draft, &root.0, &failed);
    assert_eq!(again.len(), 1);
    assert_ne!(failure_key(&again[0]), failure_key(&due[0]));
}

#[test]
fn without_the_model_the_job_says_so_and_makes_nothing() {
    let (root, draft) = project("no-model", noise());
    let asks = missing_sounds(&draft, &root.0);
    let empty = root.0.join("models");
    let dirs = |model: AiModel| model.dir(&empty);
    let job = TestJob::default();
    let error = make_sounds(&readers(), &dirs, &asks, &root.0, &job).unwrap_err();
    assert_eq!(
        error,
        JobError::Failed(
            "the Reduce noise, Enhance voice and Isolate voice model is not on this device"
                .to_owned()
        )
    );
    assert!(!asks[0].made(&root.0));
    // Nothing asked, nothing to do, even without the model.
    assert_eq!(make_sounds(&readers(), &dirs, &[], &root.0, &job), Ok(()));
}

#[test]
fn reduce_noise_makes_a_cleaned_sound_lined_up_with_the_file() {
    let (root, draft) = project("clean", noise());
    let Some(dir) = model_dir(&root.0) else {
        return;
    };
    let dirs = |_: AiModel| dir.clone();
    let asks = missing_sounds(&draft, &root.0);
    let job = TestJob::default();
    make_sounds(&readers(), &dirs, &asks, &root.0, &job).unwrap();
    assert!(asks[0].made(&root.0));
    assert!(missing_sounds(&draft, &root.0).is_empty());
    assert_eq!(job.last.get(), 1.0);
    assert_eq!(*job.stages.borrow(), [LOADING, READING, PROCESSING]);
    let (path, _) = find_sound(
        &root.0,
        asks[0].clean.kind(),
        &asks[0].key(),
        &asks[0].range,
    )
    .unwrap();
    let (cleaned, rate, channels) = read_all(&path);
    assert_eq!((rate, channels, cleaned.len()), (44_100, 2, 66_150 * 2));
    // The hiss goes: before the vowel comes in, the cleaned sound is much
    // quieter than the file; under the vowel it keeps most of it.
    let file = talk();
    let start = 11_025 * 2;
    let quiet = |samples: &[f32]| rms(&samples[..4_410 * 2]);
    assert!(
        quiet(&cleaned) < 0.3 * quiet(&file[start..]),
        "{} against {}",
        quiet(&cleaned),
        quiet(&file[start..])
    );
    let middle = (44_100 - 11_025) * 2;
    let loud = |samples: &[f32]| rms(&samples[middle..middle + 4_410 * 2]);
    assert!(
        loud(&cleaned) > 0.5 * loud(&file[start..]),
        "{} against {}",
        loud(&cleaned),
        loud(&file[start..])
    );
}

#[test]
fn stopping_keeps_no_sound() {
    // Enhance voice is stopped while it polishes the voice it put aside.
    let enhance = Some(CleanVoice {
        enhance: Some(75.0),
        ..CleanVoice::default()
    });
    for (name, voice, stop_at) in [("stop", noise(), 0.3), ("stop-late", enhance, 0.95)] {
        let (root, draft) = project(name, voice);
        let Some(dir) = model_dir(&root.0) else {
            return;
        };
        let dirs = |_: AiModel| dir.clone();
        let asks = missing_sounds(&draft, &root.0);
        assert_eq!(asks.len(), 1);
        let job = TestJob {
            stop_at: Some(stop_at),
            ..TestJob::default()
        };
        assert_eq!(
            make_sounds(&readers(), &dirs, &asks, &root.0, &job),
            Err(JobError::Stopped)
        );
        assert!(!asks[0].made(&root.0));
        assert!(job.last.get() < 1.0);
        let folder = root.0.join("Resources/audio_voice");
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 0, "{name}");
    }
}

/// A sweep after an edit is stopped as an export starts its own for the
/// same sound: the first job hears the stop only after the second has
/// begun to write.
#[test]
fn a_job_stopped_after_the_next_began_the_same_sound_leaves_that_one_its_files() {
    let (root, draft) = project("twice", noise());
    let ask = &missing_sounds(&draft, &root.0)[0];
    let shape = Shape {
        rate: 44_100,
        channels: 2,
        frames: 4,
    };
    let folder = root.0.join("Resources/audio_voice");
    let files = || std::fs::read_dir(&folder).unwrap().count();

    let first = SoundFile::create(&root.0, ask, shape).unwrap();
    let first_voice = Aside::create(&first.path).unwrap();
    let mut second = SoundFile::create(&root.0, ask, shape).unwrap();
    let mut second_voice = Aside::create(&second.path).unwrap();
    assert_eq!(files(), 4, "each job has its own two files");
    // The first job is stopped: its files go, the second's stay.
    drop(first_voice);
    drop(first);
    assert_eq!(files(), 2);
    second_voice.write(&[0.5; 8]).unwrap();
    second_voice.back_to_start().unwrap();
    let mut voice = Vec::new();
    second_voice.read(8, &mut voice).unwrap();
    assert_eq!(voice, [0.5; 8]);
    second.write(&voice).unwrap();
    drop(second_voice);
    let made = second.finish().unwrap();
    assert!(ask.made(&root.0));
    assert_eq!(read_all(&made).0, [0.5; 8]);
    assert_eq!(files(), 1, "only the sound is left");
}

/// An app closed in the middle of a job leaves that job's files.
#[test]
fn the_files_a_dead_job_left_go_when_the_sound_is_made_again() {
    let (root, draft) = project("left", noise());
    let ask = &missing_sounds(&draft, &root.0)[0];
    let shape = Shape {
        rate: 44_100,
        channels: 2,
        frames: 4,
    };
    let running = SoundFile::create(&root.0, ask, shape).unwrap();
    let name = running
        .path
        .file_name()
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let folder = running.path.parent().unwrap().to_path_buf();
    // Left by jobs that are gone, the last two as they were first named.
    let left = ["77-0.part", "77-0.voice", "part", "voice"].map(|end| format!("{name}.{end}"));
    // Another sound's, whose setting has changed since: nothing asks for
    // it by that name again.
    let left = left.map(String::from).into_iter().chain([
        format!("other-{name}.77-0.part"),
        format!("other-{name}.voice"),
    ]);
    let left: Vec<String> = left.collect();
    // Not a job's: a sound, a file of some other kind, and one a job has
    // made and not yet locked.
    let kept = [
        format!("other-{name}"),
        format!("{name}.txt"),
        format!("{name}.78-0.part"),
    ];
    for file in left.iter().chain(&kept) {
        let made: &[u8] = if file.ends_with("78-0.part") {
            b""
        } else {
            b"old"
        };
        std::fs::write(folder.join(file), made).unwrap();
    }
    let mut next = SoundFile::create(&root.0, ask, shape).unwrap();
    for file in &left {
        assert!(!folder.join(file).exists(), "{file}");
    }
    for file in &kept {
        assert!(folder.join(file).exists(), "{file}");
    }
    // The job still running kept its own, and both end well.
    assert!(running.scratch.path.exists());
    next.write(&[0.25; 8]).unwrap();
    next.finish().unwrap();
    running.finish().unwrap();
    assert!(ask.made(&root.0));
}

#[test]
fn enhance_leaves_only_its_sound_in_the_project() {
    let (root, draft) = project(
        "enhance",
        Some(CleanVoice {
            enhance: Some(75.0),
            ..CleanVoice::default()
        }),
    );
    let Some(dir) = model_dir(&root.0) else {
        return;
    };
    let dirs = |_: AiModel| dir.clone();
    let asks = missing_sounds(&draft, &root.0);
    make_sounds(&readers(), &dirs, &asks, &root.0, &TestJob::default()).unwrap();
    let left: Vec<PathBuf> = std::fs::read_dir(root.0.join("Resources/audio_voice"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    assert_eq!(left.len(), 1, "{left:?}");
    // The samples the cleaning makes of the stretch held whole.
    let (made, rate, channels) = read_all(&left[0]);
    let start = 11_025 * 2;
    let whole = cutlass_audio::clean::clean(
        &Denoiser::load(&dir).unwrap(),
        &talk()[start..start + 66_150 * 2],
        channels,
        rate,
        how(asks[0].clean),
        &mut |_| true,
    )
    .unwrap();
    assert!(made == whole);
}

/// The sound is in the project's file as it is made, not held to the end.
#[test]
fn a_long_clip_is_written_as_it_is_read() {
    let root = temp("long");
    let Some(dir) = model_dir(&root.0) else {
        return;
    };
    let mut file = File::create(root.0.join("talk.wav")).unwrap();
    let seconds = 40;
    let shape = Shape {
        rate: 48_000,
        channels: 1,
        frames: 48_000 * seconds,
    };
    file.write_all(&wav_head(shape).unwrap()).unwrap();
    let talk: Vec<f32> = talk()[..96_000].to_vec();
    for _ in 0..seconds / 2 {
        write_floats(&mut file, &talk).unwrap();
    }
    drop(file);
    let ask = VoiceAsk {
        source: root.0.join("talk.wav"),
        range: TimeRange::new(0, seconds as i64 * 1_000_000),
        clean: VoiceClean::Voice,
    };
    /// Notes how much of the sound is in the project at each step.
    struct Watch(PathBuf, RefCell<Vec<u64>>);
    impl Job for Watch {
        fn stage(&self, _: &str) {}
        fn fraction(&self, _: f32) {
            let written = std::fs::read_dir(&self.0)
                .into_iter()
                .flatten()
                .map(|entry| entry.unwrap().metadata().unwrap().len())
                .sum();
            self.1.borrow_mut().push(written);
        }
        fn cancelled(&self) -> bool {
            false
        }
    }
    let kind = ask.clean.kind();
    let path = sound_file(&root.0, kind, &ask.key(), &ask.range).unwrap();
    let job = Watch(path.parent().unwrap().to_path_buf(), RefCell::default());
    let dirs = |_: AiModel| dir.clone();
    isolate(&readers(), &dirs, &ask, false, &root.0, &job).unwrap();
    let written = job.1.borrow();
    let half = written[written.len() / 2];
    let whole = path.metadata().unwrap().len();
    assert!(half > whole / 4, "{half} of {whole} bytes half way through");
}

#[test]
fn isolate_makes_a_voice_and_a_rest_that_add_back_to_the_file() {
    let (root, draft) = project("isolate", None);
    let Some(dir) = model_dir(&root.0) else {
        return;
    };
    let dirs = |_: AiModel| dir.clone();
    let ask = cutlass_eval::isolate_ask(
        &draft,
        Some(&root.0),
        &SegmentId::new("clip"),
        VoiceClean::Voice,
    )
    .unwrap();
    let job = TestJob::default();
    let made = isolate(&readers(), &dirs, &ask, true, &root.0, &job).unwrap();
    let rest = made.rest.clone().unwrap();
    let (voice, _, _) = read_all(&made.voice);
    let (others, _, _) = read_all(&rest);
    let file = talk();
    let start = 11_025 * 2;
    let worst = voice
        .iter()
        .zip(&others)
        .zip(&file[start..])
        .map(|((v, r), x)| (v + r - x).abs())
        .fold(0.0_f32, f32::max);
    assert!(worst < 1e-6, "{worst}");
    assert_eq!(voice.len(), 66_150 * 2);
    // Made once: asked again, the same files come back without a model.
    let none = |model: AiModel| model.dir(Path::new("/nowhere"));
    assert_eq!(
        isolate(&readers(), &none, &ask, true, &root.0, &job),
        Ok(made.clone())
    );
    let voice_only = isolate(&readers(), &none, &ask, false, &root.0, &job).unwrap();
    assert_eq!((voice_only.voice, voice_only.rest), (made.voice, None));
}

#[test]
fn a_clip_longer_than_an_hour_or_with_no_file_is_refused() {
    let (root, draft) = project("refused", noise());
    let mut ask = missing_sounds(&draft, &root.0).remove(0);
    let part_job = TestJob::default();
    let part = Part {
        job: &part_job,
        from: 0.0,
        share: 1.0,
    };
    ask.range = TimeRange::new(0, LONGEST);
    assert_eq!(fits(&ask), Ok(()));
    ask.range = TimeRange::new(0, LONGEST + 1);
    assert_eq!(fits(&ask), Err(TOO_LONG));
    assert_eq!(
        Stretch::open(&readers(), &ask, &part).err(),
        Some(JobError::Failed(TOO_LONG.to_owned()))
    );
    ask.range = TimeRange::new(0, 1_000);
    ask.source = root.0.join("gone.wav");
    assert!(Stretch::open(&readers(), &ask, &part).is_err());
}

#[test]
fn each_setting_runs_its_own_tool() {
    let clean = |reduce_noise, enhance| VoiceClean::Clean {
        reduce_noise,
        enhance,
    };
    assert_eq!(how(clean(true, None)), Clean::ReduceNoise);
    assert_eq!(
        how(clean(false, Some(75))),
        Clean::EnhanceVoice { intensity: 75.0 }
    );
    assert_eq!(how(clean(true, Some(20))), Clean::Both { intensity: 20.0 });
    assert_eq!(how(VoiceClean::Rest), Clean::Rest);
}
