//! Subtitle sidecars.
//!
//! SRT and plain text carry the words. Font, shadow, and motion stay out of
//! the file. ASS is refused. Times are those of the file the captions go
//! with: they count from where its range starts on the timeline, and a cue
//! that crosses an edge of the range is cut at it.

use std::path::{Path, PathBuf};

use cutlass_model::{Draft, MaterialRef, MaterialText, Micros, Segment, TimeRange};

use crate::config::{ExportError, SidecarKind};

struct Cue {
    start_ms: i64,
    end_ms: i64,
    text: String,
}

/// The sidecar body for the part of the timeline in `range`, with times
/// counted from the start of the range, as the times of a file written
/// from it are. ASS is an error. A truncated word list is an error.
pub fn sidecar_text(
    draft: &Draft,
    range: &TimeRange,
    kind: SidecarKind,
) -> Result<String, ExportError> {
    sidecar_text_from(draft, range, range.start, kind)
}

/// [`sidecar_text`] with times counted from `origin` on the timeline: a
/// movie's file starts at the first frame in its range, which may be a
/// part of a frame after the range starts.
pub(crate) fn sidecar_text_from(
    draft: &Draft,
    range: &TimeRange,
    origin: Micros,
    kind: SidecarKind,
) -> Result<String, ExportError> {
    if kind == SidecarKind::Ass {
        return Err(ExportError::Ass);
    }
    if range.duration.0 <= 0 || range.start.0.checked_add(range.duration.0).is_none() {
        return Err(ExportError::Range);
    }
    let shown = Shown {
        start: range.start.0,
        end: range.start.0.saturating_add(range.duration.0),
        origin: origin.0,
    };
    let cues = collect_cues(draft, &shown)?;
    match kind {
        SidecarKind::Srt => render_srt(&cues),
        SidecarKind::Plain => Ok(render_plain(&cues)),
        SidecarKind::Ass => Err(ExportError::Ass),
    }
}

/// The part of the timeline a file shows, and the time on the timeline
/// its own clock starts at, in microseconds.
struct Shown {
    start: i64,
    end: i64,
    origin: i64,
}

impl Shown {
    /// The cue for words shown from `start` to `end` on the timeline, in
    /// the file's milliseconds: only the part inside the file, and none
    /// for words wholly outside it.
    fn cue(&self, start: i64, end: i64, text: &str) -> Option<Cue> {
        let start = start.max(self.start);
        let end = end.min(self.end);
        if end <= start {
            return None;
        }
        let start_ms = start.saturating_sub(self.origin).max(0) / 1_000;
        let end_ms = end.saturating_sub(self.origin).max(0) / 1_000;
        (end_ms > start_ms).then(|| Cue {
            start_ms,
            end_ms,
            text: text.to_owned(),
        })
    }
}

/// Writes `text` as `file_name` inside `dir`.
///
/// `file_name` is a single path component. A name that leaves `dir` is refused
/// before a file is created.
pub fn write_sidecar(dir: &Path, file_name: &str, text: &str) -> Result<PathBuf, ExportError> {
    if !single_component(file_name) || !dir.is_dir() {
        return Err(ExportError::Path);
    }
    let path = dir.join(file_name);
    let parent = path.parent().ok_or(ExportError::Path)?;
    let dir_canon = dir
        .canonicalize()
        .map_err(|error| ExportError::Io(error.to_string()))?;
    let parent_canon = parent
        .canonicalize()
        .map_err(|error| ExportError::Io(error.to_string()))?;
    if parent_canon != dir_canon {
        return Err(ExportError::Path);
    }
    cutlass_files::replace_here(&path, text.as_bytes())
        .map_err(|error| ExportError::Io(error.to_string()))?;
    Ok(path)
}

pub(crate) fn file_name(kind: SidecarKind, stem: &str) -> Result<String, ExportError> {
    if kind == SidecarKind::Ass {
        return Err(ExportError::Ass);
    }
    if !safe_stem(stem) {
        return Err(ExportError::Path);
    }
    let extension = match kind {
        SidecarKind::Srt => "srt",
        SidecarKind::Plain => "txt",
        SidecarKind::Ass => return Err(ExportError::Ass),
    };
    Ok(format!("{stem}.{extension}"))
}

fn collect_cues(draft: &Draft, shown: &Shown) -> Result<Vec<Cue>, ExportError> {
    let mut cues = Vec::new();
    for track in &draft.tracks {
        for segment in &track.segments {
            let Some(MaterialRef::Text(text)) = draft.materials.get(segment.material_id.as_str())
            else {
                continue;
            };
            cues.extend(cues_from_text(text, segment, shown)?);
        }
    }
    cues.sort_by(|left, right| {
        left.start_ms
            .cmp(&right.start_ms)
            .then(left.end_ms.cmp(&right.end_ms))
    });
    Ok(cues)
}

/// The cues of one text clip. Word times are milliseconds from the start
/// of the clip, as the words are drawn; a word is a cue while the clip is
/// on the timeline, and a line break between words is none.
fn cues_from_text(
    text: &MaterialText,
    segment: &Segment,
    shown: &Shown,
) -> Result<Vec<Cue>, ExportError> {
    let words = &text.words;
    let empty = words.start_time.is_empty() && words.end_time.is_empty() && words.text.is_empty();
    if !empty {
        if words.start_time.len() != words.end_time.len()
            || words.start_time.len() != words.text.len()
        {
            return Err(ExportError::Truncated);
        }
        let placed_at = segment.target.start.0;
        let placed_end = segment.target.end().0;
        let mut cues = Vec::new();
        for index in 0..words.start_time.len() {
            let start_ms = words.start_time[index];
            let end_ms = words.end_time[index];
            if words.text[index] == "\n" && start_ms >= 0 && end_ms >= start_ms {
                continue;
            }
            if start_ms < 0 || end_ms <= start_ms {
                return Err(ExportError::Truncated);
            }
            let start = on_timeline(placed_at, start_ms)?;
            let end = on_timeline(placed_at, end_ms)?.min(placed_end);
            cues.extend(shown.cue(start, end, &words.text[index]));
        }
        return Ok(cues);
    }
    content_cue(text, segment, shown)
}

/// The time on the timeline `millis` after a clip placed at `placed_at`.
fn on_timeline(placed_at: i64, millis: i64) -> Result<i64, ExportError> {
    millis
        .checked_mul(1_000)
        .and_then(|micros| micros.checked_add(placed_at))
        .ok_or(ExportError::Range)
}

fn content_cue(
    text: &MaterialText,
    segment: &Segment,
    shown: &Shown,
) -> Result<Vec<Cue>, ExportError> {
    if text.content.is_empty() {
        return Ok(Vec::new());
    }
    let start_us = segment.target.start.0;
    let end_us = segment.target.end().0;
    if start_us < 0 || end_us <= start_us {
        return Err(ExportError::Range);
    }
    Ok(shown
        .cue(start_us, end_us, &text.content)
        .into_iter()
        .collect())
}

fn render_srt(cues: &[Cue]) -> Result<String, ExportError> {
    let mut out = String::new();
    for (index, cue) in cues.iter().enumerate() {
        let number = index + 1;
        out.push_str(&format!(
            "{number}\n{} --> {}\n{}\n\n",
            srt_stamp(cue.start_ms)?,
            srt_stamp(cue.end_ms)?,
            cue.text
        ));
    }
    Ok(out)
}

fn render_plain(cues: &[Cue]) -> String {
    let mut out = String::new();
    for (index, cue) in cues.iter().enumerate() {
        if index > 0 {
            out.push('\n');
        }
        out.push_str(&cue.text);
    }
    if !cues.is_empty() {
        out.push('\n');
    }
    out
}

fn srt_stamp(ms: i64) -> Result<String, ExportError> {
    if ms < 0 {
        return Err(ExportError::Range);
    }
    let hours = ms / 3_600_000;
    let minutes = (ms / 60_000) % 60;
    let seconds = (ms / 1_000) % 60;
    let millis = ms % 1_000;
    Ok(format!("{hours:02}:{minutes:02}:{seconds:02},{millis:03}"))
}

fn safe_stem(stem: &str) -> bool {
    !stem.is_empty()
        && stem.len() <= 128
        && stem.chars().all(|character| {
            character.is_ascii_alphanumeric() || character == '-' || character == '_'
        })
}

fn single_component(name: &str) -> bool {
    !name.is_empty()
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
        && Path::new(name).components().count() == 1
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::{file_name, sidecar_text, write_sidecar};
    use crate::config::{ExportError, SidecarKind};
    use cutlass_model::{Draft, MaterialText, Segment, TimeRange, WordColumns};

    fn draft_with_words() -> Draft {
        let mut draft = Draft::empty("draft");
        let mut text = MaterialText::new("words");
        text.font_name = "StyledFace".to_owned();
        text.shadow_color = "0xFF000000".to_owned();
        text.content = "styled motion".to_owned();
        text.words = WordColumns {
            start_time: vec![0, 1_000, 5_000],
            end_time: vec![500, 1_500, 6_000],
            text: vec!["Hello".to_owned(), "there".to_owned(), "later".to_owned()],
            ..WordColumns::default()
        };
        draft.materials.texts.push(text);
        draft.tracks[0].segments.push(Segment::new(
            "caption",
            "words",
            TimeRange::new(0, 2_000_000),
        ));
        draft
    }

    #[test]
    fn srt_and_plain_text_omit_style_and_cues_outside_the_range() {
        let draft = draft_with_words();
        let range = TimeRange::new(0, 2_000_000);
        let srt = sidecar_text(&draft, &range, SidecarKind::Srt).expect("srt");
        assert!(srt.contains("Hello"));
        assert!(srt.contains("there"));
        assert!(!srt.contains("later"));
        assert!(srt.contains("-->"));
        assert!(srt.contains("00:00:00,000 --> 00:00:00,500"));
        assert!(!srt.contains("StyledFace"));
        assert!(!srt.contains("styled motion"));
        assert!(!srt.contains("0xFF000000"));

        let plain = sidecar_text(&draft, &range, SidecarKind::Plain).expect("plain");
        assert_eq!(plain, "Hello\nthere\n");
        assert!(!plain.contains("-->"));
        assert!(!plain.contains("StyledFace"));
    }

    /// A caption of plain words from 11 s to 12 s, and one with timed
    /// words placed at 12.5 s.
    fn draft_with_late_captions() -> Draft {
        let mut draft = Draft::empty("draft");
        let mut plain = MaterialText::new("plain");
        plain.content = "Plain words".to_owned();
        draft.materials.texts.push(plain);
        draft.tracks[0].segments.push(Segment::new(
            "plain",
            "plain",
            TimeRange::new(11_000_000, 1_000_000),
        ));
        let mut timed = MaterialText::new("timed");
        timed.content = "One two".to_owned();
        timed.words = WordColumns {
            start_time: vec![0, 300, 300, 900],
            end_time: vec![200, 300, 700, 1_400],
            text: vec![
                "One".to_owned(),
                "\n".to_owned(),
                "two".to_owned(),
                "three".to_owned(),
            ],
            ..WordColumns::default()
        };
        draft.materials.texts.push(timed);
        draft.tracks[0].segments.push(Segment::new(
            "timed",
            "timed",
            TimeRange::new(12_500_000, 1_000_000),
        ));
        draft
    }

    #[test]
    fn a_range_past_the_start_counts_cue_times_from_where_it_starts() {
        let draft = draft_with_late_captions();
        // In at 10 s, Out at 13 s: the file is three seconds long.
        let range = TimeRange::new(10_000_000, 3_000_000);
        let srt = sidecar_text(&draft, &range, SidecarKind::Srt).expect("srt");
        assert_eq!(
            srt,
            "1\n00:00:01,000 --> 00:00:02,000\nPlain words\n\n\
             2\n00:00:02,500 --> 00:00:02,700\nOne\n\n\
             3\n00:00:02,800 --> 00:00:03,000\ntwo\n\n"
        );
        // The whole timeline keeps the timeline's times; the last word is
        // cut where its clip ends.
        let whole = TimeRange::new(0, 20_000_000);
        let srt = sidecar_text(&draft, &whole, SidecarKind::Srt).expect("srt");
        assert!(srt.contains("00:00:11,000 --> 00:00:12,000\nPlain words"));
        assert!(srt.contains("00:00:12,500 --> 00:00:12,700\nOne"));
        assert!(srt.contains("00:00:13,400 --> 00:00:13,500\nthree"));
        assert_eq!(
            sidecar_text(&draft, &whole, SidecarKind::Plain).expect("plain"),
            "Plain words\nOne\ntwo\nthree\n"
        );
    }

    #[test]
    fn a_cue_that_crosses_an_edge_of_the_range_is_cut_at_it() {
        let draft = draft_with_late_captions();
        // In inside the first caption, Out inside the second one's "One".
        let range = TimeRange::new(11_400_000, 1_200_000);
        let srt = sidecar_text(&draft, &range, SidecarKind::Srt).expect("srt");
        assert_eq!(
            srt,
            "1\n00:00:00,000 --> 00:00:00,600\nPlain words\n\n\
             2\n00:00:01,100 --> 00:00:01,200\nOne\n\n"
        );
        // A file whose clock starts a part of a frame into the range.
        let srt = super::sidecar_text_from(
            &draft,
            &range,
            cutlass_model::Micros(11_420_000),
            SidecarKind::Srt,
        )
        .expect("srt");
        assert!(srt.starts_with("1\n00:00:00,000 --> 00:00:00,580\nPlain words"));
        // A range with no caption in it.
        let before = TimeRange::new(0, 10_000_000);
        assert_eq!(
            sidecar_text(&draft, &before, SidecarKind::Srt),
            Ok(String::new())
        );
    }

    #[test]
    fn ass_and_truncated_words_are_refused() {
        let draft = draft_with_words();
        let range = TimeRange::new(0, 1_000);
        assert_eq!(
            sidecar_text(&draft, &range, SidecarKind::Ass),
            Err(ExportError::Ass)
        );
        assert_eq!(
            file_name(SidecarKind::Ass, "captions"),
            Err(ExportError::Ass)
        );

        let mut truncated = draft_with_words();
        truncated.materials.texts[0].words.end_time.pop();
        assert_eq!(
            sidecar_text(&truncated, &range, SidecarKind::Srt),
            Err(ExportError::Truncated)
        );
        assert_eq!(
            file_name(SidecarKind::Srt, "../secret"),
            Err(ExportError::Path)
        );
        assert_eq!(file_name(SidecarKind::Plain, ""), Err(ExportError::Path));
    }

    #[test]
    fn a_sidecar_is_written_inside_the_destination() {
        let dir =
            std::env::temp_dir().join(format!("cutlass-export-sidecar-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("dir");
        let name = file_name(SidecarKind::Srt, "captions").expect("name");
        let path = write_sidecar(&dir, &name, "1\n").expect("write");
        assert_eq!(fs::read_to_string(&path).expect("read"), "1\n");
        assert!(path.starts_with(&dir));
        // Written again, it replaces a link at its name.
        #[cfg(unix)]
        {
            let mine = dir.join("mine");
            fs::write(&mine, "mine").expect("mine");
            fs::remove_file(&path).expect("remove");
            std::os::unix::fs::symlink(&mine, &path).expect("link");
            write_sidecar(&dir, &name, "2\n").expect("write");
            assert_eq!(fs::read_to_string(&mine).expect("mine"), "mine");
            assert_eq!(fs::read_to_string(&path).expect("read"), "2\n");
        }
        assert_eq!(
            write_sidecar(&dir, "../secret.srt", "nope"),
            Err(ExportError::Path)
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
