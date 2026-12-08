//! Text to speech on the timeline: what a text or caption clip says, and
//! the requests that put the made sound under it.
//!
//! A text clip gives one line. A caption gives one line per caption on its
//! list, each starting with its caption, so the voice follows the captions
//! as they were timed. Each line's sound is imported as an audio material
//! and placed from its start on the first audio row free over its time, or
//! a new one; a line longer than its caption runs on, and the next goes to
//! another row rather than cutting it short. Every shell places speech
//! through here, so a project reads the same wherever it was made.

use cutlass_model::{
    Draft, MaterialAudio, MaterialId, MaterialRef, MetaType, Micros, Segment, SegmentId,
    TimeRange, TrackAttribute, TrackId, TrackType,
};
use cutlass_session::{ImportedMedium, Request};

use crate::caption_list::caption_rows;

/// One line to say, and where its sound starts.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechLine {
    pub start: Micros,
    pub text: String,
}

/// The sound made for one line: where the project stores its file, and
/// how long it plays.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpokenFile {
    /// The path the draft stores, inside the project.
    pub stored: String,
    pub duration: Micros,
}

/// The lines clip `segment_id` says: every caption on its list, or a text
/// clip's own words. Each line's spaces and line ends are one space. Empty
/// for other clips, and a line with no letter or digit is left out.
#[must_use]
pub fn speech_lines(draft: &Draft, segment_id: &SegmentId) -> Vec<SpeechLine> {
    let rows = caption_rows(draft, segment_id);
    let lines: Vec<SpeechLine> = if rows.is_empty() {
        draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| &segment.id == segment_id)
            .and_then(
                |segment| match draft.materials.get(segment.material_id.as_str()) {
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

/// The audio row each of `spans` goes on, in order, and whether that row
/// is new: the first unlocked audio row free over the span, counting the
/// spans placed before it, else a new row from `fresh`.
pub fn speech_rows(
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
        .filter(|track| {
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

/// The requests that import each of `spoken` and place it from its start
/// in `starts`, on free audio rows: applied together they are one undo
/// step. `fresh` names the new materials (`mat`), rows (`sound`) and clips
/// (`seg`). A sound with no length is left out.
pub fn speech_requests(
    draft: &Draft,
    starts: &[Micros],
    spoken: Vec<SpokenFile>,
    fresh: &mut dyn FnMut(&str) -> String,
) -> Vec<Request> {
    let mut requests = Vec::new();
    let mut spans = Vec::new();
    let mut materials = Vec::new();
    for (file, start) in spoken.into_iter().zip(starts) {
        if file.duration.0 <= 0 {
            continue;
        }
        let id = fresh("mat");
        requests.push(Request::Import {
            medium: ImportedMedium::Audio(Box::new(MaterialAudio {
                id: MaterialId::new(&id),
                kind: MetaType::Music.as_str().to_owned(),
                path: file.stored,
                duration: file.duration,
                ..MaterialAudio::default()
            })),
        });
        spans.push(TimeRange::new(start.0, file.duration.0));
        materials.push(id);
    }
    let rows = speech_rows(draft, &spans, &mut || TrackId::new(fresh("sound")));
    for ((track_id, new), (span, material_id)) in rows.into_iter().zip(spans.iter().zip(&materials))
    {
        if new {
            requests.push(Request::InsertTrack {
                track_id: track_id.clone(),
                kind: TrackType::Audio,
            });
        }
        let mut segment = Segment::new(
            SegmentId::new(fresh("seg")),
            material_id.as_str(),
            span.clone(),
        );
        segment.source_range = Some(TimeRange::new(0, span.duration.0));
        requests.push(Request::Place {
            track_id,
            segment: Box::new(segment),
        });
    }
    requests
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Track, TrackFlag};
    use cutlass_session::Session;

    use super::*;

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

    fn counter() -> impl FnMut(&str) -> String {
        let mut next = 0;
        move |prefix: &str| {
            next += 1;
            format!("{prefix}-{next}")
        }
    }

    /// Captions "four five" 4–5 s, "one  two" 0–1 s and "..." 3–4 s on a
    /// subtitle lane, stored out of order.
    fn captions() -> Session {
        let srt = "00:00:04,000 --> 00:00:05,000\nfour\nfive\n\n00:00:00,000 --> 00:00:01,000\none  two\n\n00:00:03,000 --> 00:00:04,000\n...\n";
        let mut fresh = counter();
        let request =
            crate::subtitle_request(srt, crate::SubtitleFormat::Srt, "sample.ttf", &mut fresh)
                .unwrap();
        let mut session = Session::open(Draft::empty("D"));
        session.apply(0, &[request]).unwrap();
        session
    }

    fn caption(session: &Session) -> SegmentId {
        session
            .draft()
            .tracks
            .iter()
            .find(|track| track.flag == TrackFlag::TextSubtitle)
            .unwrap()
            .segments[0]
            .id
            .clone()
    }

    #[test]
    fn a_caption_says_its_whole_list_in_time_order_without_wordless_lines() {
        let session = captions();
        let lines = speech_lines(session.draft(), &caption(&session));
        assert_eq!(
            lines,
            [
                SpeechLine {
                    start: Micros(0),
                    text: "one two".to_owned()
                },
                SpeechLine {
                    start: Micros(4_000_000),
                    text: "four five".to_owned()
                },
            ]
        );
        assert!(speech_lines(session.draft(), &SegmentId::new("nobody")).is_empty());
    }

    #[test]
    fn a_text_clip_says_its_own_words_and_other_clips_nothing() {
        let mut draft = Draft::empty("t");
        draft.materials.texts.push(cutlass_model::MaterialText {
            id: MaterialId::new("words"),
            content: " Hello\nthere ".to_owned(),
            ..cutlass_model::MaterialText::default()
        });
        draft.materials.texts.push(cutlass_model::MaterialText {
            id: MaterialId::new("dots"),
            content: "…".to_owned(),
            ..cutlass_model::MaterialText::default()
        });
        let mut text = Track::main("text");
        text.kind = TrackType::Text;
        text.segments.push(Segment::new(
            "title",
            "words",
            TimeRange::new(2_000_000, 1_000_000),
        ));
        text.segments
            .push(Segment::new("dots", "dots", TimeRange::new(5_000_000, 1)));
        draft.tracks.push(text);
        draft.tracks.push(audio_row("music", &[(0, 1_000_000)]));
        assert_eq!(
            speech_lines(&draft, &SegmentId::new("title")),
            [SpeechLine {
                start: Micros(2_000_000),
                text: "Hello there".to_owned()
            }]
        );
        assert!(speech_lines(&draft, &SegmentId::new("dots")).is_empty());
        assert!(speech_lines(&draft, &SegmentId::new("music-0")).is_empty());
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

    fn sounds(session: &Session) -> Vec<(String, i64, i64, String)> {
        let draft = session.draft();
        let mut out = Vec::new();
        for track in &draft.tracks {
            if track.kind != TrackType::Audio {
                continue;
            }
            for segment in &track.segments {
                let Some(MaterialRef::Audio(audio)) =
                    draft.materials.get(segment.material_id.as_str())
                else {
                    panic!("a speech clip plays an audio material");
                };
                assert_eq!(audio.kind, MetaType::Music.as_str());
                assert_eq!(audio.duration, segment.target.duration);
                assert_eq!(
                    segment.source_range,
                    Some(TimeRange::new(0, segment.target.duration.0))
                );
                out.push((
                    track.id.as_str().to_owned(),
                    segment.target.start.0,
                    segment.target.duration.0,
                    audio.path.clone(),
                ));
            }
        }
        out.sort_by_key(|sound| sound.1);
        out
    }

    #[test]
    fn speech_lands_under_its_lines_as_one_undo_step() {
        let mut session = captions();
        let lines = speech_lines(session.draft(), &caption(&session));
        let starts: Vec<Micros> = lines.iter().map(|line| line.start).collect();
        let spoken = vec![
            // Longer than its caption, and still clear of the next line.
            SpokenFile {
                stored: "Resources/a.wav".to_owned(),
                duration: Micros(1_500_000),
            },
            SpokenFile {
                stored: "Resources/b.wav".to_owned(),
                duration: Micros(700_000),
            },
        ];
        let mut fresh = counter();
        // Past the caption import's own ids.
        for _ in 0..20 {
            fresh("skip");
        }
        let requests = speech_requests(session.draft(), &starts, spoken.clone(), &mut fresh);
        // Two imports, one new row, two clips.
        assert_eq!(requests.len(), 5);
        let before = session.draft().clone();
        let revision = session.revision();
        session.apply(revision, &requests).unwrap();
        let placed = sounds(&session);
        assert_eq!(placed.len(), 2);
        assert_eq!(placed[0].0, placed[1].0, "both lines fit one new row");
        assert_eq!(
            (placed[0].1, placed[0].2, placed[0].3.as_str()),
            (0, 1_500_000, "Resources/a.wav")
        );
        assert_eq!(
            (placed[1].1, placed[1].2, placed[1].3.as_str()),
            (4_000_000, 700_000, "Resources/b.wav")
        );
        // Said again over the first: the row is taken, so another opens.
        let again = speech_requests(session.draft(), &starts, spoken, &mut fresh);
        let revision = session.revision();
        session.apply(revision, &again).unwrap();
        let rows: std::collections::HashSet<String> =
            sounds(&session).into_iter().map(|sound| sound.0).collect();
        assert_eq!(rows.len(), 2);
        session.undo().unwrap();
        session.undo().unwrap();
        assert_eq!(session.draft().tracks, before.tracks);
        assert!(session.draft().materials.audios.is_empty());
    }

    #[test]
    fn a_sound_with_no_length_is_not_placed() {
        let draft = Draft::empty("t");
        let spoken = vec![SpokenFile {
            stored: "Resources/empty.wav".to_owned(),
            duration: Micros(0),
        }];
        let mut fresh = counter();
        assert!(speech_requests(&draft, &[Micros(0)], spoken, &mut fresh).is_empty());
        assert!(speech_requests(&draft, &[], Vec::new(), &mut fresh).is_empty());
    }
}
