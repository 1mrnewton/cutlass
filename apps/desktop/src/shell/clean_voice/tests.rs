use std::path::PathBuf;

use cutlass_model::{Draft, MaterialAudio, MaterialVideo, Micros, Segment, TimeRange, Track};
use cutlass_settings::Settings;

use super::*;

/// One second of a 16-bit mono WAV at 48 kHz: a buzz in hiss.
fn talk_wav() -> Vec<u8> {
    let mut seed = 3_u32;
    let samples: Vec<i16> = (0..48_000)
        .map(|i| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let hiss = (seed >> 16) as f32 / 65_536.0 - 0.5;
            let buzz = (std::f32::consts::TAU * 180.0 * i as f32 / 48_000.0).sin();
            ((0.2 * buzz + 0.05 * hiss) * 32_767.0) as i16
        })
        .collect();
    let data = u32::try_from(samples.len() * 2).unwrap();
    let mut bytes = b"RIFF".to_vec();
    bytes.extend_from_slice(&(36 + data).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    for field in [16_u32, 0x0001_0001, 48_000, 96_000, 0x0010_0002] {
        bytes.extend_from_slice(&field.to_le_bytes());
    }
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data.to_le_bytes());
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    bytes
}

/// A project with sound clip `s` playing `talk.wav` and a photo clip `p`.
fn open(name: &str) -> (Shell, PathBuf) {
    let temp = std::env::temp_dir().join(format!("cutlass-voice-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp);
    let mut draft = Draft::empty("draft");
    draft.duration = Micros(1_000_000);
    draft.materials.audios.push(MaterialAudio {
        id: "talk".into(),
        path: "talk.wav".into(),
        duration: Micros(1_000_000),
        ..MaterialAudio::default()
    });
    let mut photo = MaterialVideo::new("still");
    photo.kind = "photo".into();
    photo.path = "still.png".into();
    draft.materials.videos.push(photo);
    draft.tracks[0]
        .segments
        .push(Segment::new("p", "still", TimeRange::new(0, 1_000_000)));
    let mut sound = Track::main("sound");
    sound.kind = cutlass_model::TrackType::Audio;
    let mut clip = Segment::new("s", "talk", TimeRange::new(0, 1_000_000));
    clip.source_range = Some(TimeRange::new(0, 1_000_000));
    sound.segments.push(clip);
    draft.tracks.push(sound);
    cutlass_store::Folder::new(draft).save(&temp).unwrap();
    std::fs::write(temp.join("talk.wav"), talk_wav()).unwrap();
    let (decoders, encoders) = crate::register_codecs();
    let mut shell = Shell::new(decoders, encoders, Settings::default());
    shell.open_folder(&temp).unwrap();
    (shell, temp)
}

/// A `Models` folder holding the voice model, prepared from the author's
/// checkpoint in the checkout's `local-files`; `None` without one.
fn models(temp: &Path) -> Option<PathBuf> {
    let checkpoint = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../local-files/models/voice/model_120.ckpt.best");
    let bytes = std::fs::read(checkpoint).ok()?;
    let models = temp.join("Models");
    let dir = AiModel::Voice.dir(&models);
    std::fs::create_dir_all(&dir).unwrap();
    let prepared = cutlass_audio::clean::Denoiser::prepare(&bytes).unwrap();
    std::fs::write(dir.join(AiModel::Voice.weights()), prepared).unwrap();
    Some(models)
}

/// Wait for the running job to land, two minutes at most.
fn land(shell: &mut Shell) {
    let until = std::time::Instant::now() + std::time::Duration::from_secs(120);
    while shell.poll_job() && std::time::Instant::now() < until {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

#[test]
fn without_the_model_turning_a_tool_on_is_refused_and_changes_nothing() {
    let (mut shell, temp) = open("refused");
    shell.select(Some("s".into()));
    let before = shell.draft().unwrap().clone();
    let empty = temp.join("no-models");
    let refused = shell.set_voice_in(true, None, empty.clone()).unwrap_err();
    assert!(
        refused.to_string().contains("not on this machine"),
        "{refused}"
    );
    assert_eq!(shell.draft().unwrap(), &before);
    assert!(shell.isolate_voice_with(true, empty).is_err());
    assert!(shell.job().is_none());
    // A photo has no sound to clean.
    shell.select(Some("p".into()));
    assert!(!shell.isolate_enabled());
    assert!(shell.set_reduce_noise(true).is_err());
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn reduce_noise_cleans_the_clip_as_a_job_and_undo_plays_the_file_again() {
    let (mut shell, temp) = open("clean");
    let Some(models) = models(&temp) else {
        let _ = std::fs::remove_dir_all(&temp);
        return;
    };
    shell.select(Some("s".into()));
    assert!(!shell.reduce_noise_on());
    shell.set_voice_in(true, None, models.clone()).unwrap();
    assert!(shell.reduce_noise_on());
    assert!(shell.voice_progress().is_some());
    land(&mut shell);
    assert!(shell.voice_made());
    // Enhance voice at its default makes another sound; the first stays.
    shell
        .set_voice_in(true, Some(CleanVoice::DEFAULT_INTENSITY), models)
        .unwrap();
    assert_eq!(shell.enhance_voice(), Some(75.0));
    assert!(!shell.voice_made());
    land(&mut shell);
    assert!(shell.voice_made());
    // Each change is one undo step.
    shell.undo().unwrap();
    assert_eq!(shell.enhance_voice(), None);
    assert!(shell.reduce_noise_on() && shell.voice_made());
    shell.undo().unwrap();
    assert!(!shell.reduce_noise_on() && !shell.voice_made());
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn isolate_voice_puts_the_voice_and_the_rest_under_the_clip_in_one_undo_step() {
    let (mut shell, temp) = open("isolate");
    let Some(models) = models(&temp) else {
        let _ = std::fs::remove_dir_all(&temp);
        return;
    };
    shell.select(Some("s".into()));
    assert!(shell.isolate_enabled());
    let before = shell.draft().unwrap().clone();
    shell.isolate_voice_with(true, models).unwrap();
    assert!(shell.isolate_progress().is_some());
    land(&mut shell);
    let draft = shell.draft().unwrap();
    let paths: Vec<&str> = draft
        .materials
        .audios
        .iter()
        .map(|audio| audio.path.as_str())
        .filter(|path| path.starts_with("Resources/audio_separated/"))
        .collect();
    assert_eq!(paths.len(), 2, "{:?}", draft.materials.audios);
    assert!(paths.iter().all(|path| temp.join(path).is_file()));
    let clips = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .filter(|segment| segment.id.as_str().starts_with("voice"))
        .count();
    assert_eq!(clips, 2);
    let mut names: Vec<String> = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .filter(|segment| segment.id.as_str().starts_with("voice"))
        .map(|segment| super::super::clip_name(draft, segment))
        .collect();
    names.sort();
    assert_eq!(names, ["talk rest", "talk voice"]);
    let (clip, _) = placed(draft, &"s".into()).unwrap();
    assert_eq!(clip.volume, 0.0);
    shell.undo().unwrap();
    assert_eq!(shell.draft().unwrap(), &before);
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn a_material_path_inside_the_project_is_kept_from_its_folder() {
    let temp = std::env::temp_dir().join(format!("cutlass-voice-path-{}", std::process::id()));
    std::fs::create_dir_all(temp.join("Resources")).unwrap();
    let inside = temp.join("Resources/v.wav");
    std::fs::write(&inside, b"x").unwrap();
    assert_eq!(stored_path(&temp, &inside), "Resources/v.wav");
    let outside = std::env::temp_dir().join("cutlass-voice-elsewhere.wav");
    assert_eq!(
        stored_path(&temp, &outside),
        outside.to_string_lossy().into_owned()
    );
    let _ = std::fs::remove_dir_all(&temp);
}
