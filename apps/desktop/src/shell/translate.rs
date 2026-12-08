//! Translate captions with the assistant's model, as a job: the lines go
//! to the model off the window's thread, and the translation lands on a new
//! lane beside the captions it came from, as one undo step. A failure, a
//! stop, or captions that changed meanwhile land nothing.

use cutlass_agent::CaptionLine;
use cutlass_editor::CaptionRow;
use cutlass_model::{MaterialId, SegmentId, TimeRange, TrackId, WordColumns};
use cutlass_session::{Request, TranslatedLine};
use cutlass_settings::Settings;
use cutlass_transcription::HeardClip;

use super::{Shell, ShellError};

/// `words` heard on `clip`, split into lines as Transcribe splits them and
/// each line translated into `language` with the model `settings` choose,
/// its words spread over the line's time. Nothing comes back unless every
/// line was translated and passed the checks.
pub(crate) fn translated_lines(
    settings: &Settings,
    clip: &HeardClip,
    words: &WordColumns,
    language: &str,
    stopped: &dyn Fn() -> bool,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<(TimeRange, WordColumns)>, String> {
    let lines = cutlass_transcription::lines_on_clip(clip, words)
        .map_err(|miss| super::heard_error(miss).to_string())?;
    let texts: Vec<CaptionLine> = lines
        .iter()
        .map(|(_, words)| CaptionLine {
            text: line_text(words),
        })
        .collect();
    let mut model = crate::assistant::caption_translator(settings)?;
    let translated = cutlass_agent::translate(model.as_mut(), &texts, language, stopped, progress)
        .map_err(|error| error.to_string())?;
    Ok(lines
        .into_iter()
        .zip(translated)
        .map(|((target, _), text)| {
            let length_ms = target.duration.0 / 1_000;
            (target, cutlass_session::words_over(&text, length_ms))
        })
        .collect())
}

/// What a line of words says, a line break word as a line break.
fn line_text(words: &WordColumns) -> String {
    let mut text = String::new();
    for word in &words.text {
        if word.trim_matches('\n').is_empty() {
            if !word.is_empty() && !text.is_empty() {
                text.push('\n');
            }
            continue;
        }
        if !text.is_empty() && !text.ends_with('\n') {
            text.push(' ');
        }
        text.push_str(word.trim());
    }
    text
}

/// The languages captions can be translated into, by code and English name,
/// in the order of their names.
#[must_use]
pub fn translation_languages() -> Vec<(&'static str, &'static str)> {
    let mut languages = cutlass_speech::WHISPER_LANGUAGES.to_vec();
    languages.sort_by_key(|(_, name)| *name);
    languages
}

impl Shell {
    /// The language caption `caption`'s lane holds translated captions in,
    /// when it is such a lane.
    pub(crate) fn translated_lane(&self, caption: &SegmentId) -> Option<String> {
        self.draft()?
            .tracks
            .iter()
            .find(|track| track.segments.iter().any(|segment| &segment.id == caption))
            .map(|track| track.translated_to.trim().to_owned())
            .filter(|language| !language.is_empty())
    }

    /// The captions Translate would send: every caption on the selected
    /// caption's lane, or with `only_selected` the selected ones on it.
    #[must_use]
    pub fn captions_to_translate(&self, only_selected: bool) -> Vec<CaptionRow> {
        let rows = self.caption_rows();
        if !only_selected {
            return rows;
        }
        rows.into_iter()
            .filter(|row| self.is_selected(&row.segment_id))
            .collect()
    }

    /// Translate the captions [`Self::captions_to_translate`] picks into
    /// `language`, a name such as "French", with the assistant's model, as
    /// a job with progress and a stop. The translation lands on a new lane
    /// named for the language, each line at its caption's time and in its
    /// look; the captions stay as they are.
    pub fn translate_captions(
        &mut self,
        language: &str,
        only_selected: bool,
    ) -> Result<(), ShellError> {
        let language = language.trim().to_owned();
        if language.is_empty() {
            return Err(ShellError::Unavailable(
                "choose a language to translate into".to_owned(),
            ));
        }
        let rows = self.captions_to_translate(only_selected);
        if rows.is_empty() {
            return Err(ShellError::Unavailable(if only_selected {
                "select the captions to translate".to_owned()
            } else {
                "select a caption to translate its lane".to_owned()
            }));
        }
        let settings = self.settings().clone();
        crate::assistant::translator_note(&settings).map_err(ShellError::Unavailable)?;
        self.refuse_busy()?;
        let lines: Vec<CaptionLine> = rows
            .iter()
            .map(|row| CaptionLine {
                text: row.text.clone(),
            })
            .collect();
        self.start_job("Translate captions", move |progress| {
            progress.stage("Reaching the model");
            let translated =
                crate::assistant::caption_translator(&settings).and_then(|mut model| {
                    progress.stage(&format!("Translating into {language}"));
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "a count of caption lines is far below 2^24"
                    )]
                    let mut report = |done: usize, total: usize| {
                        progress.fraction(done as f32 / total.max(1) as f32);
                    };
                    cutlass_agent::translate(
                        model.as_mut(),
                        &lines,
                        &language,
                        &|| progress.cancelled(),
                        &mut report,
                    )
                    .map_err(|error| error.to_string())
                });
            Box::new(move |shell: &mut Shell| {
                let texts = translated.map_err(ShellError::Unavailable)?;
                shell.land_translation(&rows, &texts, &language)
            })
        })
    }

    /// Place `texts`, the translations of `rows` into `language`, on a new
    /// lane in one step, unless a caption changed while it was translated.
    pub(crate) fn land_translation(
        &mut self,
        rows: &[CaptionRow],
        texts: &[String],
        language: &str,
    ) -> Result<(), ShellError> {
        let changed = || {
            ShellError::Unavailable(
                "the captions changed while they were translated, so nothing was added; translate again"
                    .to_owned(),
            )
        };
        if rows.is_empty() || rows.len() != texts.len() {
            return Err(changed());
        }
        let draft = self.session_draft()?;
        let now = cutlass_editor::caption_rows(draft, &rows[0].segment_id);
        let same = rows.iter().all(|row| {
            now.iter()
                .any(|line| line.segment_id == row.segment_id && line.text == row.text)
        });
        if !same {
            return Err(changed());
        }
        let track_id = TrackId::new(self.fresh("translation"));
        let lines: Vec<TranslatedLine> = rows
            .iter()
            .zip(texts)
            .map(|(row, text)| TranslatedLine {
                like: row.segment_id.clone(),
                segment_id: SegmentId::new(self.fresh("caption")),
                material_id: MaterialId::new(self.fresh("caption")),
                text: text.clone(),
            })
            .collect();
        let first = lines.first().map(|line| line.segment_id.clone());
        let count = lines.len();
        self.apply_requests(&[Request::TranslateCaptions {
            track_id,
            name: language.to_owned(),
            language: language.to_owned(),
            lines,
        }])?;
        // The list shows the new lane, so the translation can be read over.
        self.select(first);
        let captions = if count == 1 { "caption" } else { "captions" };
        self.set_notice(format!(
            "Translated {count} {captions} into {language} on a new lane"
        ));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    use cutlass_model::{Draft, Segment, TimeRange, WordColumns};
    use cutlass_session::{Request, Session, SubtitleCue};
    use cutlass_settings::Settings;
    use cutlass_store::Folder;
    use serde_json::{Value, json};

    use crate::shell::Shell;

    /// A model runner on this machine that lists `test-model` and answers
    /// each chat request with the next of `replies` (the message's content),
    /// telling the test what it was asked. A reply of `None` holds the
    /// request until the test lets it go.
    fn runner(replies: Vec<Option<String>>) -> (u16, mpsc::Receiver<Value>, mpsc::Sender<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (asked, asks) = mpsc::channel();
        let (release, held) = mpsc::channel::<()>();
        std::thread::spawn(move || {
            let mut replies = replies.into_iter();
            for stream in listener.incoming() {
                let Ok(stream) = stream else { return };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut head = String::new();
                reader.read_line(&mut head).unwrap();
                let mut length = 0;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line.trim().is_empty() {
                        break;
                    }
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = value.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                let answer = if head.starts_with("GET") {
                    json!({ "data": [{ "id": "test-model" }] }).to_string()
                } else {
                    let _ = asked.send(serde_json::from_slice::<Value>(&body).unwrap());
                    let Some(reply) = replies.next() else { return };
                    let content = match reply {
                        Some(content) => content,
                        None => {
                            let _ = held.recv();
                            r#"{"lines":[{"id":"1","text":"Tard"},{"id":"2","text":"Plus tard"}]}"#
                                .to_owned()
                        }
                    };
                    json!({ "choices": [{ "message": { "role": "assistant", "content": content } }] })
                        .to_string()
                };
                let mut stream = stream;
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{answer}",
                    answer.len()
                );
            }
        });
        (port, asks, release)
    }

    fn cue(id: &str, start: i64, text: &str) -> SubtitleCue {
        SubtitleCue {
            segment_id: id.into(),
            material_id: id.into(),
            target: TimeRange::new(start, 1_000_000),
            words: WordColumns {
                start_time: vec![0],
                end_time: vec![1_000],
                text: vec![text.to_owned()],
                rest: Default::default(),
            },
        }
    }

    /// A shell with a project holding two captions, "Hello" and "Bye", the
    /// first selected, and the local model at `port`.
    fn shell_with_captions(name: &str, port: u16) -> (Shell, std::path::PathBuf) {
        let path =
            std::env::temp_dir().join(format!("cutlass-translate-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        let mut draft = Draft::empty("draft");
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "missing", TimeRange::new(0, 3_000_000)));
        let mut session = Session::open(draft);
        session
            .apply(
                0,
                &[Request::AddSubtitles {
                    track_id: "subs".into(),
                    cues: vec![cue("hello", 0, "Hello"), cue("bye", 1_500_000, "Bye")],
                    face: "sample.ttf".to_owned(),
                }],
            )
            .unwrap();
        Folder::new(session.draft().clone()).save(&path).unwrap();
        let mut settings = Settings::default();
        settings.model.local_url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        settings.model.local_name = "test-model".to_owned();
        let (decoders, encoders) = crate::register_codecs();
        let mut shell = Shell::new(decoders, encoders, settings);
        shell.open_folder(&path).unwrap();
        shell.select(Some("hello".into()));
        (shell, path)
    }

    fn finish(shell: &mut Shell) {
        let deadline = Instant::now() + Duration::from_secs(20);
        while shell.poll_job() {
            assert!(Instant::now() < deadline, "the job did not finish");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn texts(shell: &Shell, lane: &str) -> Vec<(String, TimeRange)> {
        let draft = shell.draft().unwrap();
        let Some(track) = draft.tracks.iter().find(|track| track.name == lane) else {
            return Vec::new();
        };
        track
            .segments
            .iter()
            .map(|segment| {
                let text = match draft.materials.get(segment.material_id.as_str()) {
                    Some(cutlass_model::MaterialRef::Text(text)) => text.content.clone(),
                    _ => String::new(),
                };
                (text, segment.target.clone())
            })
            .collect()
    }

    #[test]
    fn captions_are_translated_onto_a_new_lane_as_one_undo_step() {
        let (port, asks, _release) = runner(vec![Some(
            r#"{"lines":[{"id":"2","text":"Au revoir"},{"id":"1","text":"Bonjour"}]}"#.to_owned(),
        )]);
        let (mut shell, path) = shell_with_captions("lands", port);
        let before = shell.draft().unwrap().clone();
        assert_eq!(shell.captions_to_translate(false).len(), 2);
        assert_eq!(shell.captions_to_translate(true).len(), 1);
        shell.translate_captions("French", false).unwrap();
        assert_eq!(
            shell.job().map(|job| job.label),
            Some("Translate captions".to_owned())
        );
        finish(&mut shell);
        assert!(
            shell.notice().contains("Translated 2 captions into French"),
            "{}",
            shell.notice()
        );
        assert_eq!(
            texts(&shell, "French"),
            [
                ("Bonjour".to_owned(), TimeRange::new(0, 1_000_000)),
                ("Au revoir".to_owned(), TimeRange::new(1_500_000, 1_000_000)),
            ]
        );
        // The lane sits right after the captions' lane and keeps its language.
        let tracks = &shell.draft().unwrap().tracks;
        let subs = tracks
            .iter()
            .position(|track| track.id.as_str() == "subs")
            .unwrap();
        assert_eq!(tracks[subs + 1].name, "French");
        assert_eq!(tracks[subs + 1].translated_to, "French");
        // What was sent: the captions' words, under short ids, with no tools.
        let sent = asks.recv().unwrap();
        assert!(sent.get("tools").is_none());
        let ask: Value =
            serde_json::from_str(sent["messages"][1]["content"].as_str().unwrap()).unwrap();
        assert_eq!(ask["target_language"], "French");
        assert_eq!(ask["lines"][0], json!({ "id": "1", "text": "Hello" }));
        // The new lane's first caption is selected, so its list shows.
        let rows = shell.caption_rows();
        assert_eq!(rows.first().map(|row| row.text.as_str()), Some("Bonjour"));
        // The captions it came from are as they were, and one undo takes it off.
        shell.undo().unwrap();
        assert_eq!(shell.draft().unwrap(), &before);
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn only_the_selected_captions_are_sent_when_asked() {
        let (port, asks, _release) = runner(vec![Some(
            r#"{"lines":[{"id":"1","text":"Hola"}]}"#.to_owned(),
        )]);
        let (mut shell, path) = shell_with_captions("selected", port);
        shell.translate_captions("Spanish", true).unwrap();
        finish(&mut shell);
        assert_eq!(
            texts(&shell, "Spanish"),
            [("Hola".to_owned(), TimeRange::new(0, 1_000_000))]
        );
        let sent = asks.recv().unwrap();
        let ask: Value =
            serde_json::from_str(sent["messages"][1]["content"].as_str().unwrap()).unwrap();
        assert_eq!(ask["lines"].as_array().unwrap().len(), 1);
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn a_bad_answer_twice_leaves_the_draft_and_says_why() {
        let (port, asks, _release) = runner(vec![
            Some("Bonjour!".to_owned()),
            Some(r#"{"lines":[{"id":"1","text":"Bonjour"}]}"#.to_owned()),
        ]);
        let (mut shell, path) = shell_with_captions("bad", port);
        let before = shell.draft().unwrap().clone();
        shell.translate_captions("French", false).unwrap();
        finish(&mut shell);
        assert_eq!(shell.draft().unwrap(), &before);
        let notice = shell.notice();
        assert!(notice.contains("not a usable translation"), "{notice}");
        assert!(notice.contains("1 lines for the 2 sent"), "{notice}");
        assert_eq!(asks.try_iter().count(), 2);
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn a_stopped_translation_lands_nothing() {
        let (port, asks, release) = runner(vec![None]);
        let (mut shell, path) = shell_with_captions("stop", port);
        let before = shell.draft().unwrap().clone();
        shell.translate_captions("French", false).unwrap();
        // The model has the captions; the user stops before it answers.
        asks.recv_timeout(Duration::from_secs(10)).unwrap();
        shell.cancel_job();
        assert_eq!(
            shell.job().map(|job| job.stage),
            Some("Stopping".to_owned())
        );
        release.send(()).unwrap();
        finish(&mut shell);
        assert_eq!(shell.draft().unwrap(), &before);
        assert!(shell.job().is_none());
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn captions_edited_while_they_were_translated_land_nothing() {
        let (port, asks, release) = runner(vec![None]);
        let (mut shell, path) = shell_with_captions("edited", port);
        shell.translate_captions("French", false).unwrap();
        asks.recv_timeout(Duration::from_secs(10)).unwrap();
        shell
            .set_caption_line(&"hello".into(), "Hello there")
            .unwrap();
        let edited = shell.draft().unwrap().clone();
        release.send(()).unwrap();
        finish(&mut shell);
        assert_eq!(shell.draft().unwrap(), &edited);
        assert!(
            shell
                .notice()
                .contains("changed while they were translated"),
            "{}",
            shell.notice()
        );
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn no_model_set_up_or_none_running_is_said_and_nothing_changes() {
        // Nothing listens on this port.
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let (mut shell, path) = shell_with_captions("unreachable", port);
        let before = shell.draft().unwrap().clone();
        shell.translate_captions("French", false).unwrap();
        finish(&mut shell);
        assert_eq!(shell.draft().unwrap(), &before);
        assert!(
            shell.notice().contains("no local model answered"),
            "{}",
            shell.notice()
        );
        // Both models off: refused before a job starts.
        shell.update_settings(|settings| settings.model.local = false);
        let error = shell
            .translate_captions("French", false)
            .unwrap_err()
            .to_string();
        assert!(error.contains("Settings › Assistant"), "{error}");
        assert!(shell.job().is_none());
        // No language, and no caption selected.
        assert!(shell.translate_captions(" ", false).is_err());
        shell.select(None);
        assert!(shell.translate_captions("French", false).is_err());
        assert_eq!(shell.draft().unwrap(), &before);
        let _ = std::fs::remove_dir_all(&path);
    }

    struct Heard(Vec<&'static str>);

    impl cutlass_transcription::Recognizer for Heard {
        fn sample_rate(&self) -> u32 {
            16_000
        }

        fn recognize(
            &self,
            _: &cutlass_transcription::Pcm,
        ) -> Result<Vec<cutlass_transcription::Utterance>, cutlass_transcription::RecognizeError>
        {
            let words = self
                .0
                .iter()
                .zip(0_i64..)
                .map(|(text, at)| cutlass_transcription::RecognizedWord {
                    text: (*text).to_owned(),
                    start_ms: at * 400,
                    end_ms: at * 400 + 400,
                })
                .collect();
            Ok(vec![cutlass_transcription::Utterance { words }])
        }
    }

    struct Tone;

    impl cutlass_transcription::PcmSource for Tone {
        fn read(
            &mut self,
            _: &TimeRange,
        ) -> Result<cutlass_transcription::Pcm, cutlass_transcription::PrepareError> {
            Ok(cutlass_transcription::Pcm {
                sample_rate: 16_000,
                samples: vec![0.0; 16],
            })
        }
    }

    /// The text of each caption on the lane `pick` finds.
    fn lane_texts(shell: &Shell, pick: impl Fn(&cutlass_model::Track) -> bool) -> Vec<String> {
        let draft = shell.draft().unwrap();
        draft
            .tracks
            .iter()
            .filter(|track| pick(track))
            .flat_map(|track| &track.segments)
            .map(
                |segment| match draft.materials.get(segment.material_id.as_str()) {
                    Some(cutlass_model::MaterialRef::Text(text)) => text.content.clone(),
                    _ => String::new(),
                },
            )
            .collect()
    }

    #[test]
    fn a_rerun_on_a_translated_lane_translates_what_it_hears_again_or_lands_nothing() {
        let (port, asks, _release) = runner(vec![
            Some(r#"{"lines":[{"id":"1","text":"Salut toi"}]}"#.to_owned()),
            Some(r#"{"lines":[{"id":"1","text":"Bonjour"}]}"#.to_owned()),
        ]);
        let path =
            std::env::temp_dir().join(format!("cutlass-translate-rerun-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        let mut draft = Draft::empty("draft");
        let mut video = cutlass_model::MaterialVideo::new("picture");
        video.path = "clip".to_owned();
        video.duration = cutlass_model::Micros(2_000_000);
        draft.materials.videos.push(video);
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 2_000_000),
        ));
        Folder::new(draft).save(&path).unwrap();
        let mut settings = Settings::default();
        settings.model.local_url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        settings.model.local_name = "test-model".to_owned();
        let (decoders, encoders) = crate::register_codecs();
        let mut shell = Shell::new(decoders, encoders, settings);
        shell.open_folder(&path).unwrap();
        shell.select(Some("picture".into()));
        shell
            .transcribe_with(&Heard(vec!["hi", "there"]), &mut Tone)
            .unwrap();
        let heard = |track: &cutlass_model::Track| {
            track.kind == cutlass_model::TrackType::Text && track.translated_to.is_empty()
        };
        let french = |track: &cutlass_model::Track| track.translated_to == "French";
        assert_eq!(lane_texts(&shell, heard), ["hi there"]);
        let caption = shell
            .draft()
            .unwrap()
            .tracks
            .iter()
            .find(|t| heard(t))
            .unwrap()
            .segments[0]
            .id
            .clone();
        shell.select(Some(caption));
        shell.translate_captions("French", false).unwrap();
        finish(&mut shell);
        assert_eq!(lane_texts(&shell, french), ["Salut toi"]);
        let translated = shell
            .draft()
            .unwrap()
            .tracks
            .iter()
            .find(|t| french(t))
            .unwrap()
            .segments[0]
            .id
            .clone();
        assert_eq!(
            shell.translated_lane(&translated).as_deref(),
            Some("French")
        );
        // Re-run on the translated caption hears the clip and translates the new words.
        shell.select(Some(translated.clone()));
        assert!(shell.rerun_caption_enabled());
        let before = shell.draft().unwrap().clone();
        shell
            .rerun_caption_with(&Heard(vec!["hello"]), &mut Tone)
            .unwrap();
        assert_eq!(lane_texts(&shell, french), ["Bonjour"]);
        assert_eq!(lane_texts(&shell, heard), ["hi there"]);
        let sent: Vec<Value> = asks.try_iter().collect();
        let ask: Value =
            serde_json::from_str(sent[1]["messages"][1]["content"].as_str().unwrap()).unwrap();
        assert_eq!(ask["target_language"], "French");
        assert_eq!(ask["lines"][0]["text"], "hello");
        // The new line records no hearing, and the lane keeps its language.
        let draft = shell.draft().unwrap();
        assert!(
            draft
                .materials
                .texts
                .iter()
                .any(|text| text.content == "Bonjour" && text.speech_model.is_empty())
        );
        assert!(draft.tracks.iter().any(french));
        shell.undo().unwrap();
        assert_eq!(shell.draft().unwrap(), &before);
        // No model answers: nothing lands, and the message says how to fix it.
        let dead = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        shell.update_settings(|settings| {
            settings.model.local_url = format!("http://127.0.0.1:{dead}/v1/chat/completions");
        });
        shell.select(Some(translated.clone()));
        let error = shell
            .rerun_caption_with(&Heard(vec!["hello"]), &mut Tone)
            .unwrap_err()
            .to_string();
        assert!(error.contains("no local model answered"), "{error}");
        assert_eq!(shell.draft().unwrap(), &before);
        // No model set up: the re-run is refused before any job starts.
        shell.update_settings(|settings| settings.model.local = false);
        let error = shell.rerun_caption().unwrap_err().to_string();
        assert!(error.contains("Settings › Assistant"), "{error}");
        assert!(shell.job().is_none());
        assert_eq!(shell.draft().unwrap(), &before);
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn a_heard_line_reads_with_its_breaks() {
        let words = WordColumns {
            start_time: vec![0, 1, 2, 3],
            end_time: vec![1, 2, 2, 4],
            text: ["one", "two", "\n", "three"].map(str::to_owned).to_vec(),
            rest: Default::default(),
        };
        assert_eq!(super::line_text(&words), "one two\nthree");
        assert_eq!(super::line_text(&WordColumns::default()), "");
    }

    /// A real translation by the model the settings name, on a runner on
    /// this machine (Ollama with qwen2.5:7b by default):
    /// `cargo test -p cutlass --lib real_local_translation -- --ignored --nocapture`.
    #[test]
    #[ignore = "needs a local model runner at the default address"]
    fn a_real_local_translation_lands() {
        let (mut shell, path) = shell_with_captions("real", 0);
        shell.update_settings(|settings| {
            settings.model.local_url = cutlass_settings::DEFAULT_LOCAL_URL.to_owned();
            settings.model.local_name = cutlass_settings::DEFAULT_LOCAL_NAME.to_owned();
        });
        let started = Instant::now();
        shell.translate_captions("French", false).unwrap();
        let deadline = Instant::now() + Duration::from_secs(300);
        while shell.poll_job() {
            assert!(Instant::now() < deadline, "the job did not finish");
            std::thread::sleep(Duration::from_millis(50));
        }
        let lines = texts(&shell, "French");
        println!(
            "{:?} in {:.1?}: {}",
            lines,
            started.elapsed(),
            shell.notice()
        );
        assert_eq!(lines.len(), 2, "{}", shell.notice());
        assert!(lines.iter().all(|(text, _)| !text.trim().is_empty()));
        let _ = std::fs::remove_dir_all(&path);
    }
}
