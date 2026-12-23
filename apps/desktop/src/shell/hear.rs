//! Speech for the assistant and `cutlass mcp`: hear a stretch of the
//! timeline as a job and answer with its words on the timeline clock, one
//! line each: start and end in microseconds, then the word.

use cutlass_model::TrackAttribute;
use cutlass_transcription::HeardClip;

use super::{Shell, ShellError, heard_words_or_silence, load_speech};
use cutlass_speech::MediaSource;

/// One word a hearing answers with: where it starts and ends on the
/// timeline, in microseconds, and the word.
type Word = (i64, i64, String);

/// A clip that has sound and could not be heard: its id, the part of the
/// asked stretch it plays in, and why.
struct Unheard {
    clip: String,
    from: i64,
    to: i64,
    why: String,
}

/// What a hearing answers: the words in the order they are said, one a
/// line, or why there are none.
///
/// Words are answered only when every clip with sound was heard. A stretch
/// with one clip's words missing has a gap where that clip plays, and a
/// reader that takes gaps for silence, as removing pauses does, would cut
/// speech it was never shown. So the answer is the clips that could not be
/// heard, for the caller to ask again without them or mend their files.
fn answer(mut words: Vec<Word>, unheard: &[Unheard]) -> Result<String, String> {
    if !unheard.is_empty() {
        let named: Vec<String> = unheard
            .iter()
            .map(|miss| {
                format!(
                    "{} from {} to {} ({})",
                    miss.clip, miss.from, miss.to, miss.why
                )
            })
            .collect();
        return Err(format!(
            "could not hear every clip in that stretch, so no words are given, as the parts \
             not heard would read as silence: {}. Hear a stretch without them, or mend their \
             files",
            named.join("; ")
        ));
    }
    if words.is_empty() {
        return Err("nothing was heard".to_owned());
    }
    words.sort();
    Ok(words
        .iter()
        .map(|(from, to, text)| format!("{from} {to} {text}"))
        .collect::<Vec<_>>()
        .join("\n"))
}

impl Shell {
    /// Start hearing `[start_us, start_us + duration_us)`: every clip with
    /// sound that plays there, on a track that is not muted. Returns the
    /// job's id for [`Self::hearing`].
    ///
    /// `model` and `language` are as [`Self::speech_ask`] takes them: empty
    /// for the settings' choice.
    pub fn start_hearing(
        &mut self,
        start_us: i64,
        duration_us: i64,
        model: &str,
        language: &str,
    ) -> Result<String, ShellError> {
        let (model, language) = self.speech_ask(model, language)?;
        if start_us < 0 || duration_us <= 0 {
            return Err(ShellError::Unavailable(
                "the stretch to hear is empty".to_owned(),
            ));
        }
        let end = start_us.saturating_add(duration_us);
        let draft = self.session_draft()?;
        let mut clips: Vec<(HeardClip, std::path::PathBuf)> = Vec::new();
        // What the cuts of multi-camera clips sound, heard as one stretch
        // where one file runs on under several of them.
        let mut angles: Vec<HeardClip> = Vec::new();
        for track in &draft.tracks {
            if track.attribute.contains(TrackAttribute::MUTE) {
                continue;
            }
            for segment in &track.segments {
                let (from, to) = (
                    segment.target.start.0,
                    segment
                        .target
                        .start
                        .0
                        .saturating_add(segment.target.duration.0),
                );
                if !segment.visible || to <= start_us || from >= end {
                    continue;
                }
                let Ok(sound) = cutlass_transcription::heard_sound(draft, &segment.id) else {
                    continue;
                };
                if sound.clip.path.is_empty() {
                    angles.extend(sound.parts);
                } else if let Ok(file) = self.sound_file(&sound.clip.path) {
                    clips.push((sound.clip, file));
                }
            }
        }
        for part in cutlass_transcription::run_on(angles) {
            let plays = part.target.start.0 < end && part.target.end().0 > start_us;
            if plays && let Ok(file) = self.sound_file(&part.path) {
                clips.push((part, file));
            }
        }
        if clips.is_empty() {
            return Err(ShellError::Unavailable(
                "nothing with sound plays in that stretch".to_owned(),
            ));
        }
        self.refuse_busy()?;
        let loaded = self.take_speech(model)?;
        self.hearings = self.hearings.saturating_add(1);
        let id = format!("speech-{}", self.hearings);
        let landed = id.clone();
        let readers = self.readers.clone();
        self.start_job("Transcribe", move |progress| {
            let recognizer = load_speech(loaded, model, language.as_deref(), progress);
            let mut words: Vec<Word> = Vec::new();
            let mut unheard = Vec::new();
            if let Ok(recognizer) = &recognizer {
                progress.stage("Listening");
                for (clip, file) in &clips {
                    let base = clip.target.start.0;
                    match heard_words_or_silence(
                        recognizer,
                        &mut MediaSource::new(&readers, file),
                        clip,
                    ) {
                        Ok(Some(heard)) => {
                            for ((start, end_ms), text) in
                                heard.start_time.iter().zip(&heard.end_time).zip(heard.text)
                            {
                                let from = base.saturating_add(start.saturating_mul(1000));
                                let to = base.saturating_add(end_ms.saturating_mul(1000));
                                if to > start_us && from < end {
                                    words.push((from, to, text));
                                }
                            }
                        }
                        // The clip's file has no sound in it: it was
                        // heard, and says nothing.
                        Ok(None) => {}
                        Err(error) => unheard.push(Unheard {
                            clip: clip.source_id.as_str().to_owned(),
                            from: base.max(start_us),
                            to: base.saturating_add(clip.target.duration.0).min(end),
                            why: error.to_string(),
                        }),
                    }
                }
            }
            let heard = match &recognizer {
                Err(error) => Err(error.to_string()),
                Ok(_) => answer(words, &unheard),
            };
            let kept = recognizer.ok();
            Box::new(move |shell: &mut Shell| {
                if kept.is_some() {
                    shell.speech.replace(kept);
                }
                shell.heard.insert(landed, heard);
                Ok(())
            })
        })?;
        Ok(id)
    }

    /// What job `id` heard: `None` while it is still listening.
    pub fn hearing(&mut self, id: &str) -> Result<Option<String>, ShellError> {
        self.poll_job();
        match self.heard.get(id) {
            Some(Ok(words)) => Ok(Some(words.clone())),
            Some(Err(error)) => Err(ShellError::Unavailable(error.clone())),
            None if self.job().is_some_and(|job| job.label == "Transcribe") => Ok(None),
            None => Err(ShellError::Unavailable(format!("no transcription {id}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use cutlass_agent::{ApprovalAction, ToolCall};
    use cutlass_model::{Draft, MaterialAudio, Micros, Segment, TimeRange};
    use cutlass_store::Folder;

    use crate::shell::tests::{Temp, shell};

    /// The settings choose the model and its language; a language the
    /// model does not hear, or a model this build does not know, falls
    /// back to the defaults.
    #[test]
    fn the_settings_choose_the_speech_model_and_language() {
        use cutlass_speech::model::{PARAKEET, WHISPER};

        let mut desktop = shell();
        assert_eq!(desktop.speech_choice(), (&PARAKEET, None));
        desktop.update_settings(|settings| {
            settings.speech.model = WHISPER.id.to_owned();
            settings.speech.language = "fr".to_owned();
        });
        assert_eq!(desktop.speech_choice(), (&WHISPER, Some("fr".to_owned())));
        assert!(desktop.speech_model_question().contains("MIT"));
        desktop.update_settings(|settings| settings.speech.language = "xx".to_owned());
        assert_eq!(desktop.speech_choice(), (&WHISPER, None));
        desktop.update_settings(|settings| settings.speech.model = "newer".to_owned());
        assert_eq!(desktop.speech_choice(), (&PARAKEET, None));
    }

    /// One hearing can ask for its own model and language; what it leaves
    /// out is the settings', and what the catalogue lacks is refused.
    #[test]
    fn a_hearing_asks_for_its_own_model_and_language() {
        use cutlass_speech::model::{PARAKEET, WHISPER};

        let mut desktop = shell();
        desktop.update_settings(|settings| {
            settings.speech.model = WHISPER.id.to_owned();
            settings.speech.language = "fr".to_owned();
        });
        let ask = |desktop: &crate::shell::Shell, model: &str, language: &str| {
            desktop
                .speech_ask(model, language)
                .map_err(|error| error.to_string())
        };
        assert_eq!(ask(&desktop, "", ""), Ok((&WHISPER, Some("fr".to_owned()))));
        assert_eq!(
            ask(&desktop, "", "de"),
            Ok((&WHISPER, Some("de".to_owned())))
        );
        assert_eq!(
            ask(&desktop, WHISPER.id, ""),
            Ok((&WHISPER, Some("fr".to_owned())))
        );
        // Another model leaves the language to it.
        assert_eq!(ask(&desktop, PARAKEET.id, ""), Ok((&PARAKEET, None)));
        assert_eq!(ask(&desktop, PARAKEET.id, "en"), Ok((&PARAKEET, None)));
        let refused = ask(&desktop, PARAKEET.id, "fr").unwrap_err();
        assert!(
            refused.contains("does not hear the language fr"),
            "{refused}"
        );
        let refused = ask(&desktop, "tiny", "").unwrap_err();
        assert!(
            refused.contains(WHISPER.id) && refused.contains(PARAKEET.id),
            "{refused}"
        );
    }

    #[test]
    fn words_are_answered_only_when_every_clip_with_sound_was_heard() {
        use super::{Unheard, answer};
        let said = |from: i64, text: &str| (from, from + 400_000, text.to_owned());
        // Every clip heard: the words, in the order they are said.
        let heard = answer(
            vec![said(2_000_000, "there"), said(1_000_000, "hello")],
            &[],
        );
        assert_eq!(
            heard.unwrap(),
            "1000000 1400000 hello\n2000000 2400000 there"
        );
        // One clip of two could not be read. Its words would be a gap, so
        // none are given, and the clip and where it plays are named.
        let offline = Unheard {
            clip: "b".to_owned(),
            from: 3_000_000,
            to: 5_000_000,
            why: "the clip has no sound to hear".to_owned(),
        };
        let partial = answer(vec![said(1_000_000, "hello")], &[offline]).unwrap_err();
        assert!(!partial.contains("hello"), "{partial}");
        assert!(
            partial.contains("b from 3000000 to 5000000 (the clip has no sound to hear)"),
            "{partial}"
        );
        assert!(partial.contains("would read as silence"), "{partial}");
        // No words and nothing unheard is a stretch where no one speaks.
        assert_eq!(answer(Vec::new(), &[]).unwrap_err(), "nothing was heard");
    }

    #[test]
    fn hearing_needs_a_stretch_with_sound_and_names_its_job() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.materials.audios.push(MaterialAudio {
            id: "song".into(),
            path: temp.path.join("missing.wav").display().to_string(),
            ..MaterialAudio::default()
        });
        let mut track = cutlass_model::Track::main("a");
        track.kind = cutlass_model::TrackType::Audio;
        track
            .segments
            .push(Segment::new("sound", "song", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(track);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        assert!(
            desktop.start_hearing(0, 0, "", "").is_err(),
            "an empty stretch"
        );
        let error = desktop
            .start_hearing(2_000_000, 500_000, "", "")
            .unwrap_err();
        assert!(error.to_string().contains("nothing with sound"), "{error}");
        assert!(desktop.hearing("speech-9").is_err(), "an unknown job");
        // With sound there, it runs where the model is and says so where not.
        match desktop.start_hearing(0, 500_000, "", "") {
            Ok(id) => {
                assert_eq!(id, "speech-1");
                crate::shell::tests::land_job(&mut desktop);
                // The file is missing, so the job answers with why.
                assert!(desktop.hearing(&id).is_err());
            }
            Err(error) => {
                assert!(error.to_string().contains("speech model"), "{error}");
                // The window offers the download, until the user says no.
                assert!(desktop.wants_speech_model());
                desktop.decline_speech_model();
                assert!(!desktop.wants_speech_model());
            }
        }
        assert!(
            !desktop.wants_speech_model()
                || !super::super::speech_model::speech_model_here(&cutlass_speech::model::PARAKEET)
        );
    }

    /// The assistant hears four seconds of a talk placed one second into the
    /// timeline, with the real model, and polls until the words land.
    #[test]
    fn the_assistant_hears_a_stretch_with_the_real_model() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        let sound = root.join("Expo - You Don't Need a Mac to Build iOS Apps Anymore.m4a");
        if !sound.is_file()
            || !super::super::speech_model::speech_model_here(&cutlass_speech::model::PARAKEET)
        {
            cutlass_transcription::weights_missing("the sound or the speech model");
            eprintln!("skipped: the sound or the speech model is missing");
            return;
        }
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.materials.audios.push(MaterialAudio {
            id: "talk".into(),
            path: sound.display().to_string(),
            duration: Micros(6_000_000),
            ..MaterialAudio::default()
        });
        let mut track = cutlass_model::Track::main("sound");
        track.kind = cutlass_model::TrackType::Audio;
        let mut segment = Segment::new("talk", "talk", TimeRange::new(1_000_000, 6_000_000));
        segment.source_range = Some(TimeRange::new(0, 6_000_000));
        track.segments.push(segment);
        draft.tracks.push(track);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let call = |name: &str, arguments: &str| ToolCall {
            id: "1".to_owned(),
            name: name.to_owned(),
            arguments: arguments.to_owned(),
        };
        let allowed: &[ApprovalAction] = &[];
        let started = desktop.run_agent_tool(&call("speech.start", "2000000 4000000"), allowed);
        assert!(!started.outcome.is_error, "{}", started.outcome.content);
        assert!(
            started.outcome.content.starts_with("job=speech-1"),
            "{}",
            started.outcome.content
        );
        let until = std::time::Instant::now() + std::time::Duration::from_secs(300);
        let words = loop {
            let polled = desktop.run_agent_tool(&call("speech.poll", "speech-1"), allowed);
            assert!(!polled.outcome.is_error, "{}", polled.outcome.content);
            if polled.outcome.content != "pending" {
                break polled.outcome.content;
            }
            assert!(
                std::time::Instant::now() < until,
                "the hearing took too long"
            );
            std::thread::sleep(std::time::Duration::from_millis(50));
        };
        let words = words.strip_prefix("words=").expect("words");
        let lines: Vec<&str> = words.lines().collect();
        assert!(lines.len() >= 3, "{words}");
        for line in lines {
            let mut parts = line.splitn(3, ' ');
            let from: i64 = parts.next().unwrap().parse().unwrap();
            let to: i64 = parts.next().unwrap().parse().unwrap();
            assert!(!parts.next().unwrap().is_empty());
            assert!(
                to > 2_000_000 && from < 6_000_000,
                "{line} is outside the stretch"
            );
            assert!(from >= 1_000_000, "{line} is before the clip");
        }
    }

    /// With Whisper and French chosen in the settings, the assistant hears
    /// a French clip in French. Skipped without Whisper or the clip, a
    /// macOS voice reading two sentences.
    #[test]
    fn the_assistant_hears_french_with_whisper() {
        use cutlass_speech::model::WHISPER;

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        let sound = root.join("speech-fr-say.wav");
        if !sound.is_file() || !super::super::speech_model::speech_model_here(&WHISPER) {
            cutlass_transcription::weights_missing("the French clip or Whisper");
            eprintln!("skipped: the French clip or Whisper is missing");
            return;
        }
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.materials.audios.push(MaterialAudio {
            id: "talk".into(),
            path: sound.display().to_string(),
            duration: Micros(9_000_000),
            ..MaterialAudio::default()
        });
        let mut track = cutlass_model::Track::main("sound");
        track.kind = cutlass_model::TrackType::Audio;
        let mut segment = Segment::new("talk", "talk", TimeRange::new(0, 9_000_000));
        segment.source_range = Some(TimeRange::new(0, 9_000_000));
        track.segments.push(segment);
        draft.tracks.push(track);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.update_settings(|settings| {
            settings.speech.model = WHISPER.id.to_owned();
            settings.speech.language = "fr".to_owned();
        });
        desktop.open_folder(&temp.path).unwrap();
        let call = |name: &str, arguments: &str| ToolCall {
            id: "1".to_owned(),
            name: name.to_owned(),
            arguments: arguments.to_owned(),
        };
        let allowed: &[ApprovalAction] = &[];
        let started = desktop.run_agent_tool(&call("speech.start", "0 9000000"), allowed);
        assert!(!started.outcome.is_error, "{}", started.outcome.content);
        let until = std::time::Instant::now() + std::time::Duration::from_secs(600);
        let words = loop {
            let polled = desktop.run_agent_tool(&call("speech.poll", "speech-1"), allowed);
            assert!(!polled.outcome.is_error, "{}", polled.outcome.content);
            if polled.outcome.content != "pending" {
                break polled.outcome.content;
            }
            assert!(
                std::time::Instant::now() < until,
                "the hearing took too long"
            );
            std::thread::sleep(std::time::Duration::from_millis(50));
        };
        let words = words.strip_prefix("words=").expect("words");
        let text: Vec<&str> = words
            .lines()
            .filter_map(|line| line.splitn(3, ' ').nth(2))
            .collect();
        assert!(text.starts_with(&["Bonjour", "à", "tous."]), "{words}");
        assert!(text.contains(&"ordinateur."), "{words}");
    }
}
