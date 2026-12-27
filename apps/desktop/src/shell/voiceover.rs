//! Text to speech: a text or caption clip said by a voice on this machine
//! (`cutlass-voice`, Kokoro-82M), placed as sound under it.
//!
//! The speech is made as a job into the cache (`Cache/Speech`, named by
//! text, voice and speed, so the same line is made once:
//! `cutlass_voice::make`), copied into the project like an import, and
//! placed in one undo step by the rules the phones share
//! (`cutlass_editor::speech_requests`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use cutlass_editor::{FreshIds, SpokenFile, speech_lines, speech_requests};
use cutlass_model::{Draft, Micros, Segment, TimeRange, Track, TrackType};
use cutlass_voice::{Slot, Stage, Work, catalog};

pub use cutlass_editor::SpeechLine;
pub use cutlass_voice::{FASTEST, SLOWEST};

use super::{CopyGuard, Probed, Shell, ShellError, place_in_project, probe};

/// The voice model while the window runs: loaded once and kept for the
/// next job. The voice and speed picked last are in the settings.
#[derive(Default)]
pub(crate) struct VoiceState {
    speaker: Arc<Slot>,
    /// A Generate or preview found the model missing; the window offers it.
    wants: bool,
    /// What each of the assistant's speech jobs made, by id: the file in
    /// the project and its length, or why it failed.
    said: std::collections::HashMap<String, Result<String, String>>,
    sayings: u64,
}

/// The model's folder: the one in `Models`, or in a debug build the
/// checkout's `local-files` copy when `Models` has none.
fn voice_model_dir() -> PathBuf {
    let installed = catalog::folder(&Shell::home().models());
    if catalog::present(&installed) {
        return installed;
    }
    #[cfg(debug_assertions)]
    {
        let checkout = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files")
            .join(catalog::FOLDER);
        if catalog::present(&checkout) {
            return checkout;
        }
    }
    installed
}

/// Where made speech is kept between uses.
fn speech_cache() -> PathBuf {
    Shell::home().cache().join("Speech")
}

/// How long the speech file at `path` plays, in microseconds.
fn spoken_length(path: &Path) -> Result<i64, ShellError> {
    match probe::probe(path).map_err(|error| ShellError::Probe(error.to_string()))? {
        Probed::Audio { duration } | Probed::Video { duration, .. } => Ok(duration),
        Probed::Model { .. } => Err(ShellError::Probe("the speech is not sound".to_owned())),
    }
}

/// Make `lines` into WAV files in `cache`, said by `voice` at `speed`,
/// loading the model into `speaker` first when it is not. A line made
/// before is used again. The files, in the order of `lines`.
fn make_speech(
    speaker: &Slot,
    lines: &[SpeechLine],
    voice: &str,
    speed: f32,
    cache: &Path,
    progress: &crate::jobs::Progress,
) -> Result<Vec<PathBuf>, ShellError> {
    let texts: Vec<String> = lines.iter().map(|line| line.text.clone()).collect();
    let work = Work {
        cancelled: &|| progress.cancelled(),
        stage: &|stage| {
            progress.stage(&match stage {
                Stage::Loading => "Loading the voice model".to_owned(),
                Stage::Speaking { count: 1, .. } => "Making the speech".to_owned(),
                Stage::Speaking { index, count } => {
                    format!("Making line {} of {count}", index + 1)
                }
            });
        },
        fraction: &|part| progress.fraction(part),
    };
    cutlass_voice::make(
        speaker,
        &voice_model_dir(),
        cache,
        &texts,
        voice,
        speed,
        &work,
    )
    .map_err(|error| match error {
        cutlass_voice::VoiceError::Cancelled => ShellError::Unavailable("stopped".to_owned()),
        other => ShellError::Unavailable(format!("the speech was not made: {other}")),
    })
}

impl Shell {
    /// Whether the voice model is on this machine.
    #[must_use]
    pub fn voice_model_present(&self) -> bool {
        catalog::present(&voice_model_dir())
    }

    /// Whether a Generate or preview found no voice model, so the window
    /// should offer the download.
    #[must_use]
    pub fn wants_voice_model(&self) -> bool {
        self.voice.wants
    }

    /// What the user is asked before the voice model downloads.
    #[must_use]
    pub fn voice_model_question(&self) -> String {
        catalog::question()
    }

    /// The user said not now.
    pub fn decline_voice_model(&mut self) {
        self.voice.wants = false;
    }

    /// Download the voice model as a job. Ask the user first
    /// ([`Self::voice_model_question`]).
    pub fn download_voice_model(&mut self) -> Result<(), ShellError> {
        self.voice.wants = false;
        if self.voice_model_present() {
            return Ok(());
        }
        let models = Shell::home().models();
        self.start_app_job("Download the voice model", move |progress| {
            progress.stage("Downloading the voice model");
            let result = catalog::download(&models, &|| progress.cancelled(), &|fraction| {
                progress.fraction(fraction);
            });
            Box::new(move |shell: &mut Shell| match result {
                Ok(()) => {
                    shell.set_notice("The voice model is ready");
                    Ok(())
                }
                Err(message) => Err(ShellError::Unavailable(format!(
                    "the voice model did not download: {message}"
                ))),
            })
        })
    }

    /// The voice picked last, by id, as the settings keep it: Kokoro's
    /// first voice at first.
    #[must_use]
    pub fn speech_voice(&self) -> &'static catalog::VoiceEntry {
        catalog::voice(&self.settings.voice.voice)
    }

    /// Pick voice `id` and keep it for the next launch.
    pub fn set_speech_voice(&mut self, id: &str) {
        let id = catalog::voice(id).id;
        self.update_settings(|settings| id.clone_into(&mut settings.voice.voice));
    }

    /// The speed picked last, as the settings keep it: 1 at first.
    #[must_use]
    pub fn speech_speed(&self) -> f32 {
        self.settings.voice.speed.clamp(SLOWEST, FASTEST)
    }

    /// Pick a speed and keep it for the next launch.
    pub fn set_speech_speed(&mut self, speed: f32) {
        let speed = speed.clamp(SLOWEST, FASTEST);
        // A held speed is already in the settings and not yet in the file.
        if std::mem::take(&mut self.speech_speed_held) && self.settings.voice.speed == speed {
            self.save_settings();
            return;
        }
        self.update_settings(|settings| settings.voice.speed = speed);
    }

    /// Take a speed from a slider that is still held. It is used at once
    /// and written to the settings file by [`Self::keep_speech_speed`] when
    /// the slider is let go: each settings write waits for the disk, so a
    /// drag is one write and not one for every value it passes.
    pub fn hold_speech_speed(&mut self, speed: f32) {
        let speed = speed.clamp(SLOWEST, FASTEST);
        if self.settings.voice.speed != speed {
            self.settings.voice.speed = speed;
            self.speech_speed_held = true;
        }
    }

    /// Write a held speed to the settings file. Nothing held writes nothing.
    pub fn keep_speech_speed(&mut self) {
        if std::mem::take(&mut self.speech_speed_held) {
            self.save_settings();
        }
    }

    /// What the selected clip would say: one line for a text clip, one per
    /// caption on a caption's list. Empty for other clips and for clips
    /// with no words.
    #[must_use]
    pub fn speech_lines(&self) -> Vec<SpeechLine> {
        let (Some(draft), Some(segment_id)) = (self.draft(), self.selected()) else {
            return Vec::new();
        };
        speech_lines(draft, segment_id)
    }

    /// Say a few words in voice `id` at the picked speed, as a job, and
    /// play them when it lands.
    pub fn preview_voice(&mut self, id: &str) -> Result<(), ShellError> {
        let entry = catalog::voice(id);
        let line = SpeechLine {
            start: Micros(0),
            text: cutlass_voice::sample_text(entry.id),
        };
        let speed = self.speech_speed();
        self.speak_with(&[line], entry.id, speed, |shell, files| {
            let file = files.first().ok_or(ShellError::NoProject)?;
            shell.play_sound_file(file)
        })
    }

    /// Say the selected text clip, or every caption on the selected
    /// caption's list, in the picked voice and speed, as a job. The sound
    /// lands on audio rows under the words, in one undo step.
    pub fn speak_selected(&mut self) -> Result<(), ShellError> {
        let lines = self.speech_lines();
        if lines.is_empty() {
            return Err(ShellError::Unavailable(
                "pick a text or caption clip with words to say".to_owned(),
            ));
        }
        let project = self.path.clone().ok_or(ShellError::NoProject)?;
        let voice = self.speech_voice().id;
        let speed = self.speech_speed();
        let starts: Vec<Micros> = lines.iter().map(|line| line.start).collect();
        self.speak_with(&lines, voice, speed, move |shell, files| {
            let mut placed = Vec::with_capacity(files.len());
            let mut copies = Vec::with_capacity(files.len());
            for file in files {
                let duration = spoken_length(file)?;
                let (stored, copied) = place_in_project(&project, file, None, false)?;
                copies.push(CopyGuard(copied));
                placed.push(SpokenFile {
                    stored,
                    duration: Micros(duration),
                });
            }
            shell.place_speech(&starts, placed)?;
            for copy in &mut copies {
                copy.keep();
            }
            shell.set_notice(match files.len() {
                1 => "The speech is on the timeline".to_owned(),
                n => format!("{n} lines of speech are on the timeline"),
            });
            Ok(())
        })
    }

    /// Make `lines` as a job, then hand the files to `landed`. A missing
    /// model asks for its download instead.
    fn speak_with(
        &mut self,
        lines: &[SpeechLine],
        voice: &'static str,
        speed: f32,
        landed: impl FnOnce(&mut Shell, &[PathBuf]) -> Result<(), ShellError> + Send + 'static,
    ) -> Result<(), ShellError> {
        if !self.voice_model_present() {
            self.voice.wants = true;
            return Err(ShellError::Unavailable(
                "the voice model is not on this machine".to_owned(),
            ));
        }
        let speaker = Arc::clone(&self.voice.speaker);
        let lines = lines.to_vec();
        let cache = speech_cache();
        self.start_job("Text to speech", move |progress| {
            let made = make_speech(&speaker, &lines, voice, speed, &cache, progress);
            Box::new(move |shell: &mut Shell| {
                let files = made?;
                landed(shell, &files)
            })
        })
    }

    /// Import each of `spoken` and place it from its start in `starts`, on
    /// free audio rows, as one undo step.
    fn place_speech(
        &mut self,
        starts: &[Micros],
        spoken: Vec<SpokenFile>,
    ) -> Result<(), ShellError> {
        let mut ids = FreshIds::new(self.session_draft()?, self.next_id);
        let mut fresh = |prefix: &str| ids.make(prefix);
        let requests = speech_requests(self.session_draft()?, starts, spoken, &mut fresh);
        let next_id = ids.next;
        self.next_id = next_id;
        self.apply_requests(&requests)
    }

    /// Say `text` for the assistant as a job, in voice `voice` (an id,
    /// empty for the default) at `speed`, into a WAV file copied into the
    /// project. Nothing is placed; [`Self::saying`] names the file.
    pub fn start_saying(
        &mut self,
        text: &str,
        voice: &str,
        speed: Option<f32>,
    ) -> Result<String, ShellError> {
        let text = cutlass_voice::words(text)
            .ok_or_else(|| ShellError::Unavailable("there are no words to say".to_owned()))?;
        if !voice.is_empty() && !catalog::VOICES.iter().any(|entry| entry.id == voice) {
            let ids: Vec<&str> = catalog::VOICES.iter().map(|entry| entry.id).collect();
            return Err(ShellError::Unavailable(format!(
                "there is no voice {voice}; the voices are {}",
                ids.join(", ")
            )));
        }
        if !self.voice_model_present() {
            self.voice.wants = true;
            return Err(ShellError::Unavailable(
                "the voice model is not on this machine; the window offers its download".to_owned(),
            ));
        }
        let project = self.path.clone().ok_or(ShellError::NoProject)?;
        self.refuse_busy()?;
        let voice = catalog::voice(voice).id;
        let speed = speed.unwrap_or(1.0).clamp(SLOWEST, FASTEST);
        self.voice.sayings = self.voice.sayings.saturating_add(1);
        let id = format!("voice-{}", self.voice.sayings);
        let landed = id.clone();
        let speaker = Arc::clone(&self.voice.speaker);
        let cache = speech_cache();
        let line = SpeechLine {
            start: Micros(0),
            text,
        };
        self.start_job("Text to speech", move |progress| {
            let made = make_speech(&speaker, &[line], voice, speed, &cache, progress)
                .and_then(|files| {
                    let file = files.first().ok_or(ShellError::NoProject)?;
                    let duration = spoken_length(file)?;
                    let (stored, _) = place_in_project(&project, file, None, false)?;
                    // The import tool takes a full path.
                    let full = project.join(stored);
                    Ok(format!("path={} duration_us={duration}", full.display()))
                })
                .map_err(|error| error.to_string());
            Box::new(move |shell: &mut Shell| {
                shell.voice.said.insert(landed, made);
                Ok(())
            })
        })?;
        Ok(id)
    }

    /// What the assistant's speech job `id` made: `path=` (the copy's full
    /// path) and `duration_us=`, or `None` while it is still saying.
    pub fn saying(&mut self, id: &str) -> Result<Option<String>, ShellError> {
        self.poll_job();
        match self.voice.said.get(id) {
            Some(Ok(made)) => Ok(Some(made.clone())),
            Some(Err(error)) => Err(ShellError::Unavailable(error.clone())),
            None if self.job().is_some_and(|job| job.label == "Text to speech") => Ok(None),
            None => Err(ShellError::Unavailable(format!("no speech job {id}"))),
        }
    }

    /// Play the sound file at `path` from its start, alone, with the
    /// timeline paused.
    fn play_sound_file(&mut self, path: &Path) -> Result<(), ShellError> {
        let Probed::Audio { duration } =
            probe::probe(path).map_err(|error| ShellError::Probe(error.to_string()))?
        else {
            return Err(ShellError::Unavailable(
                "the sample is not sound".to_owned(),
            ));
        };
        if self.playing {
            self.pause();
        }
        let draft = sample_draft(path, duration);
        self.transport.start(
            cutlass_playback::Program {
                draft: &draft,
                // Never a project's: the mixer reads this one afresh.
                revision: u64::MAX,
                root: None,
                readers: &self.readers,
                gain_db: 0.0,
            },
            Micros(0),
            Micros(duration),
        );
        Ok(())
    }
}

/// A draft of one sound clip, the whole of the file at `path`.
fn sample_draft(path: &Path, duration: i64) -> Draft {
    let mut draft = Draft::empty("voice sample");
    draft.duration = Micros(duration);
    draft.materials.audios.push(cutlass_model::MaterialAudio {
        id: cutlass_model::MaterialId::new("sample"),
        path: path.to_string_lossy().into_owned(),
        duration: Micros(duration),
        ..cutlass_model::MaterialAudio::default()
    });
    let mut track = Track::main("sample");
    track.kind = TrackType::Audio;
    let mut segment = Segment::new("sample", "sample", TimeRange::new(0, duration));
    segment.source_range = Some(TimeRange::new(0, duration));
    track.segments.push(segment);
    draft.tracks.push(track);
    draft
}

#[cfg(test)]
mod tests {
    use super::{FASTEST, SLOWEST};
    use crate::shell::tests::shell;

    #[test]
    fn the_voice_and_speed_picked_are_kept_in_the_settings() {
        let mut desktop = shell();
        assert_eq!(desktop.speech_voice().id, "af_heart");
        assert_eq!(desktop.speech_speed(), 1.0);
        desktop.set_speech_voice("bm_george");
        desktop.set_speech_speed(9.0);
        assert_eq!(desktop.settings.voice.voice, "bm_george");
        assert_eq!(desktop.settings.voice.speed, FASTEST);
        assert_eq!(desktop.speech_voice().id, "bm_george");
        // A voice this build does not have is the default, and a speed a
        // file names out of range is held.
        desktop.set_speech_voice("zz_nobody");
        assert_eq!(desktop.settings.voice.voice, "af_heart");
        desktop.update_settings(|settings| settings.voice.speed = 0.0);
        assert_eq!(desktop.speech_speed(), SLOWEST);
    }

    #[test]
    fn a_held_speed_slider_writes_the_settings_once_when_it_is_let_go() {
        let folder =
            std::env::temp_dir().join(format!("cutlass-held-speed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join("settings.json");
        let mut desktop = shell();
        desktop.keep_settings_file(file.clone(), 0);
        desktop.set_speech_speed(1.5);
        let generation = |file: &std::path::Path| cutlass_settings::load(file).unwrap().generation;
        assert_eq!(generation(&file), 1);
        // Forty values pass under the pointer: each is the speed spoken at
        // once, and none is a write.
        for step in 0..40_u8 {
            desktop.hold_speech_speed(0.6 + f32::from(step) * 0.01);
            assert_eq!(generation(&file), 1);
        }
        assert_eq!(desktop.speech_speed(), 0.6 + 39.0 * 0.01);
        // Let go: one write, with the last value. Nothing held, no write.
        desktop.keep_speech_speed();
        assert_eq!(generation(&file), 2);
        let kept = cutlass_settings::load(&file).unwrap().settings;
        assert_eq!(kept.voice.speed, 0.6 + 39.0 * 0.01);
        desktop.keep_speech_speed();
        assert_eq!(generation(&file), 2);
        // A value typed while one is held, the same or another, is written.
        desktop.hold_speech_speed(1.2);
        desktop.set_speech_speed(1.2);
        assert_eq!(generation(&file), 3);
        desktop.hold_speech_speed(1.3);
        desktop.set_speech_speed(1.4);
        assert_eq!(generation(&file), 4);
        desktop.keep_speech_speed();
        assert_eq!(generation(&file), 4);
        assert_eq!(
            cutlass_settings::load(&file).unwrap().settings.voice.speed,
            1.4
        );
        // Another setting saved during a drag carries the held speed.
        desktop.hold_speech_speed(0.9);
        desktop.update_settings(|settings| settings.step_cap = 9);
        assert_eq!(
            cutlass_settings::load(&file).unwrap().settings.voice.speed,
            0.9
        );
        let _ = std::fs::remove_dir_all(&folder);
    }

    /// Half a second of silence as a sound file, for the Mac's test below.
    #[cfg(target_os = "macos")]
    fn write_quiet(path: &std::path::Path) {
        let data = 8_000_u32;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&8_000_u32.to_le_bytes());
        bytes.extend_from_slice(&16_000_u32.to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data.to_le_bytes());
        bytes.extend(std::iter::repeat_n(0_u8, data as usize));
        std::fs::write(path, bytes).unwrap();
    }

    /// A sample plays with the timeline paused, so nothing ticks it: its
    /// stream held the Mac's device, and the Mac awake, until the next play
    /// and pause.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "needs an audio output device"]
    fn a_macs_device_is_let_go_after_a_voice_sample() {
        use std::time::{Duration, Instant};

        let temp = crate::shell::tests::Temp::new();
        let sample = temp.path.join("sample.wav");
        write_quiet(&sample);
        let mut desktop = shell();
        desktop.open_preview_audio(cutlass_playback::AudioHost::current());
        if desktop.transport.output().clock().is_none() {
            eprintln!("skipped: no audio device");
            return;
        }
        desktop.play_sound_file(&sample).unwrap();
        assert!(desktop.transport.is_streaming());
        let began = Instant::now();
        // As the window does: nothing but a look when asked to.
        while let Some(wait) = desktop.rest_idle() {
            desktop.advance(16_667);
            assert!(began.elapsed() < Duration::from_secs(8), "still held");
            std::thread::sleep(wait.min(Duration::from_millis(100)));
        }
        assert!(!desktop.transport.is_streaming(), "the sample is over");
        assert!(
            began.elapsed() >= Duration::from_millis(3_400),
            "{:?}",
            began.elapsed()
        );
        let sink = desktop.transport.output().sink().expect("sink");
        sink.append(&[0_u8; 48_000]);
        let before = desktop.transport.output().clock().expect("clock").played;
        std::thread::sleep(Duration::from_millis(300));
        let taken = desktop.transport.output().clock().expect("clock").played - before;
        assert_eq!(taken, 0, "the device still runs after the sample");
    }
}
