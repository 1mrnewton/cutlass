//! Text to speech: a text or caption clip said by a voice on this machine
//! (`cutlass-voice`, Kokoro-82M), placed as sound under it.
//!
//! The speech is made as a job into the cache (`Cache/Speech`, named by
//! text, voice and speed, so the same line is made once), copied into the
//! project like an import, and placed in one undo step: each line on the
//! first audio row free over its time, or a new one. A text clip gives one
//! line. A caption gives one line per caption on its list, each starting
//! with its caption, so the voice follows the captions as they were timed;
//! a line longer than its caption runs on, and the next goes to another row
//! rather than cutting it short.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use cutlass_model::{
    Draft, MaterialRef, Micros, Segment, SegmentId, TimeRange, Track, TrackAttribute, TrackId,
    TrackType,
};
use cutlass_session::{ImportedMedium, Request};
use cutlass_voice::{RATE, Speaker, catalog};

use super::{CopyGuard, Probed, Shell, ShellError, locate, place_in_project, probe};

/// Speeds the picker offers, as the model takes them (1 is its own pace).
pub const SLOWEST: f32 = 0.5;
pub const FASTEST: f32 = 2.0;

/// The voice model while the window runs: loaded once, kept for the next
/// job, and what the user last picked.
#[derive(Default)]
pub(crate) struct VoiceState {
    speaker: Arc<Mutex<Option<Speaker>>>,
    /// A Generate or preview found the model missing; the window offers it.
    wants: bool,
    voice: String,
    speed: Option<f32>,
    /// What each of the assistant's speech jobs made, by id: the file in
    /// the project and its length, or why it failed.
    said: std::collections::HashMap<String, Result<String, String>>,
    sayings: u64,
}

/// One line to say, and where its sound starts.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechLine {
    pub start: Micros,
    pub text: String,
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

/// Make `lines` into WAV files in `cache`, said by `voice` at `speed`,
/// loading the model into `speaker` first when it is not. A line made
/// before is used again. The files, in the order of `lines`.
fn make_speech(
    speaker: &Mutex<Option<Speaker>>,
    lines: &[SpeechLine],
    voice: &str,
    speed: f32,
    cache: &Path,
    progress: &crate::jobs::Progress,
) -> Result<Vec<PathBuf>, ShellError> {
    let failed = |error: cutlass_voice::VoiceError| match error {
        cutlass_voice::VoiceError::Cancelled => ShellError::Unavailable("stopped".to_owned()),
        other => ShellError::Unavailable(format!("the speech was not made: {other}")),
    };
    let mut guard = speaker
        .lock()
        .map_err(|_| ShellError::Unavailable("the voice model failed before".to_owned()))?;
    if guard.is_none() {
        progress.stage("Loading the voice model");
        *guard = Some(Speaker::load(&voice_model_dir()).map_err(failed)?);
    }
    let speaker = guard
        .as_mut()
        .ok_or_else(|| ShellError::Unavailable("the voice model did not load".to_owned()))?;
    let mut files = Vec::with_capacity(lines.len());
    let count = lines.len().max(1) as f32;
    for (index, line) in lines.iter().enumerate() {
        progress.stage(&if lines.len() == 1 {
            "Making the speech".to_owned()
        } else {
            format!("Making line {} of {}", index + 1, lines.len())
        });
        let file = cache.join(format!(
            "{}.wav",
            cutlass_voice::key(&line.text, voice, speed)
        ));
        if !file.is_file() {
            let samples = speaker
                .say(
                    &line.text,
                    voice,
                    speed,
                    &|| progress.cancelled(),
                    &|part| {
                        progress.fraction((index as f32 + part) / count);
                    },
                )
                .map_err(failed)?;
            cutlass_voice::wav::write(&file, &samples, RATE).map_err(failed)?;
        }
        progress.fraction((index + 1) as f32 / count);
        files.push(file);
    }
    Ok(files)
}

/// The audio row each of `spans` goes on, in order, and whether that row
/// is new: the first unlocked audio row free over the span, counting the
/// spans placed before it, else a new row from `fresh`.
fn speech_rows(
    draft: &Draft,
    spans: &[TimeRange],
    fresh: &mut dyn FnMut() -> TrackId,
) -> Vec<(TrackId, bool)> {
    let free = |taken: &[TimeRange], span: &TimeRange| {
        taken
            .iter()
            .all(|other| other.overlaps(span).ok() == Some(false))
    };
    let mut rows: Vec<(TrackId, bool, Vec<TimeRange>)> = draft
        .tracks
        .iter()
        .filter(|track: &&Track| {
            track.kind == TrackType::Audio && !track.attribute.contains(TrackAttribute::LOCK)
        })
        .map(|track| {
            let taken = track.segments.iter().map(|s| s.target.clone()).collect();
            (track.id.clone(), false, taken)
        })
        .collect();
    let mut out = Vec::with_capacity(spans.len());
    for span in spans {
        let found = rows.iter_mut().find(|(_, _, taken)| free(taken, span));
        let row = match found {
            Some(row) => row,
            None => {
                rows.push((fresh(), true, Vec::new()));
                let last = rows.len() - 1;
                &mut rows[last]
            }
        };
        row.2.push(span.clone());
        // A row this batch opens is inserted once, before its first clip.
        out.push((row.0.clone(), row.1 && row.2.len() == 1));
    }
    out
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
        self.start_job("Download the voice model", move |progress| {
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

    /// The voice picked last, by id: Kokoro's first voice at first.
    #[must_use]
    pub fn speech_voice(&self) -> &'static catalog::VoiceEntry {
        catalog::voice(&self.voice.voice)
    }

    pub fn set_speech_voice(&mut self, id: &str) {
        catalog::voice(id).id.clone_into(&mut self.voice.voice);
    }

    /// The speed picked last: 1 at first.
    #[must_use]
    pub fn speech_speed(&self) -> f32 {
        self.voice.speed.unwrap_or(1.0)
    }

    pub fn set_speech_speed(&mut self, speed: f32) {
        self.voice.speed = Some(speed.clamp(SLOWEST, FASTEST));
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
            text: format!("Hi, I'm {}. This is how your words will sound.", entry.name),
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
                let probed =
                    probe::probe(file).map_err(|error| ShellError::Probe(error.to_string()))?;
                let (stored, copied) = place_in_project(&project, file, None, false)?;
                copies.push(CopyGuard(copied));
                placed.push((probed, stored));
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

    /// Import each `(probed, stored)` and place it from its start in
    /// `starts`, on free audio rows, as one undo step.
    fn place_speech(
        &mut self,
        starts: &[Micros],
        placed: Vec<(Probed, String)>,
    ) -> Result<(), ShellError> {
        let mut requests = Vec::new();
        let mut spans = Vec::new();
        let mut materials = Vec::new();
        for ((probed, stored), start) in placed.into_iter().zip(starts) {
            let duration = match &probed {
                Probed::Audio { duration } | Probed::Video { duration, .. } => *duration,
            };
            let import = self.medium_request(probed, stored);
            let material_id = match &import {
                Request::Import {
                    medium: ImportedMedium::Audio(audio),
                } => audio.id.as_str().to_owned(),
                _ => {
                    return Err(ShellError::Unavailable(
                        "the speech file did not read as sound".to_owned(),
                    ));
                }
            };
            requests.push(import);
            spans.push(TimeRange::new(start.0, duration));
            materials.push(material_id);
        }
        let mut new_rows = Vec::new();
        let rows = {
            let draft = self.session_draft()?;
            let mut fresh = || {
                let id = TrackId::new(format!("speech-row-{}", new_rows.len()));
                new_rows.push(id.clone());
                id
            };
            speech_rows(draft, &spans, &mut fresh)
        };
        // The placeholder ids become fresh ones the draft has not used.
        let named: Vec<TrackId> = new_rows
            .iter()
            .map(|_| TrackId::new(self.fresh("sound")))
            .collect();
        let rename = |id: &TrackId| {
            new_rows
                .iter()
                .position(|row| row == id)
                .and_then(|index| named.get(index).cloned())
                .unwrap_or_else(|| id.clone())
        };
        for ((row, new), (span, material_id)) in rows.iter().zip(spans.iter().zip(&materials)) {
            let track_id = rename(row);
            if *new {
                requests.push(Request::InsertTrack {
                    track_id: track_id.clone(),
                    kind: TrackType::Audio,
                });
            }
            let mut segment = Segment::new(
                SegmentId::new(self.fresh("seg")),
                material_id.as_str(),
                span.clone(),
            );
            segment.source_range = Some(TimeRange::new(0, span.duration.0));
            requests.push(Request::Place {
                track_id,
                segment: Box::new(segment),
            });
        }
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
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if !text.chars().any(char::is_alphanumeric) {
            return Err(ShellError::Unavailable(
                "there are no words to say".to_owned(),
            ));
        }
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
                    let duration = match probe::probe(file)
                        .map_err(|error| ShellError::Probe(error.to_string()))?
                    {
                        Probed::Audio { duration } | Probed::Video { duration, .. } => duration,
                    };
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

/// The lines clip `segment_id` says: every caption on its list, or its
/// own words.
fn speech_lines(draft: &Draft, segment_id: &SegmentId) -> Vec<SpeechLine> {
    let rows = cutlass_editor::caption_rows(draft, segment_id);
    let lines: Vec<SpeechLine> = if rows.is_empty() {
        locate(draft, segment_id)
            .and_then(
                |(segment, _)| match draft.materials.get(segment.material_id.as_str()) {
                    Some(MaterialRef::Text(text)) => Some(SpeechLine {
                        start: segment.target.start,
                        text: text.content.clone(),
                    }),
                    _ => None,
                },
            )
            .into_iter()
            .collect()
    } else {
        rows.into_iter()
            .map(|row| SpeechLine {
                start: row.target.start,
                text: row.text,
            })
            .collect()
    };
    lines
        .into_iter()
        .map(|line| SpeechLine {
            text: line.text.split_whitespace().collect::<Vec<_>>().join(" "),
            ..line
        })
        .filter(|line| line.text.chars().any(char::is_alphanumeric))
        .collect()
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Draft, Segment, TimeRange, Track, TrackAttribute, TrackId, TrackType};

    use super::speech_rows;

    fn audio_row(id: &str, spans: &[(i64, i64)]) -> Track {
        let mut track = Track::main(id);
        track.kind = TrackType::Audio;
        for (index, (start, duration)) in spans.iter().enumerate() {
            track.segments.push(Segment::new(
                format!("{id}-{index}").as_str(),
                "m",
                TimeRange::new(*start, *duration),
            ));
        }
        track
    }

    #[test]
    fn lines_take_free_rows_and_open_new_ones_once() {
        let mut draft = Draft::empty("t");
        draft.tracks.push(audio_row("music", &[(0, 2_000_000)]));
        let mut locked = audio_row("locked", &[]);
        locked.attribute = TrackAttribute(TrackAttribute::LOCK);
        draft.tracks.push(locked);
        let spans = [
            // Over the music: a new row.
            TimeRange::new(1_000_000, 1_500_000),
            // Runs into the next line's start.
            TimeRange::new(3_000_000, 2_000_000),
            // Starts before the line above ends: the new row is free there.
            TimeRange::new(4_000_000, 500_000),
            // Over the second line only: the new row again.
            TimeRange::new(5_500_000, 100_000),
        ];
        let mut made = 0;
        let mut fresh = || {
            made += 1;
            TrackId::new(format!("new-{made}"))
        };
        let rows = speech_rows(&draft, &spans, &mut fresh);
        let named: Vec<(&str, bool)> = rows.iter().map(|(id, new)| (id.as_str(), *new)).collect();
        assert_eq!(
            named,
            [
                ("new-1", true),
                ("music", false),
                ("new-1", false),
                ("music", false)
            ]
        );
        assert_eq!(made, 1);
    }
}
