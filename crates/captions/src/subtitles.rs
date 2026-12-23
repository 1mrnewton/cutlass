//! Subtitle files read as timed captions.
//!
//! A cue is a stretch of the timeline and the words said in it. Cue times
//! are milliseconds from the start of the file; word times are milliseconds
//! from the start of their cue, as a caption stores them. A cue's words
//! share its time by letters, since a subtitle file times lines, not words.

use std::error::Error;
use std::fmt;

use cutlass_model::WordColumns;

/// The most cues one file may bring in.
pub const MAX_CUES: usize = 20_000;

/// The most text the lines of a lyric file may come to, in bytes, a line
/// counted once for each time it is sung. A real one is a few kilobytes,
/// but a line of a few megabytes may name thousands of times.
pub const MAX_LYRIC_BYTES: usize = 4 << 20;

/// One caption a subtitle file brings in.
#[derive(Clone, Debug, PartialEq)]
pub struct Cue {
    /// Milliseconds from the start of the file.
    pub start_ms: i64,
    /// Milliseconds from the start of the file, after `start_ms`.
    pub end_ms: i64,
    /// Word times are milliseconds from `start_ms`. A line break between
    /// lines of the cue is a `"\n"` word with no length.
    pub words: WordColumns,
}

/// Why a subtitle file was refused. Lines count from 1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubtitleError {
    /// No cue with words and a length.
    Empty,
    /// A cue has no time line, or its time does not read.
    BadTime { line: usize },
    /// A cue ends before it starts.
    Backwards { line: usize },
    /// More than [`MAX_CUES`] cues.
    TooMany,
    /// More than [`MAX_LYRIC_BYTES`] of repeated lines.
    TooLong,
}

impl fmt::Display for SubtitleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "the subtitle file has no timed lines"),
            Self::BadTime { line } => write!(f, "line {line} is not a subtitle time"),
            Self::Backwards { line } => write!(f, "the cue on line {line} ends before it starts"),
            Self::TooMany => write!(f, "the subtitle file has more than {MAX_CUES} cues"),
            Self::TooLong => write!(f, "the lyric file repeats too much text"),
        }
    }
}

impl Error for SubtitleError {}

/// Read an SRT file.
///
/// Blocks are separated by blank lines. A block is an optional number, a
/// time line `00:00:01,000 --> 00:00:02,500` (a dot also separates the
/// milliseconds, and anything after the end time is ignored), and its text.
/// Markup in `<...>` and `{...}` is dropped. A cue with no words or no
/// length is skipped. Cues come back in time order; a cue that runs into the
/// next one ends where the next starts.
pub fn parse_srt(text: &str) -> Result<Vec<Cue>, SubtitleError> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut lines = text.lines().enumerate().peekable();
    let mut cues = Vec::new();
    loop {
        while lines.next_if(|(_, line)| line.trim().is_empty()).is_some() {}
        let Some((number, mut first)) = lines.next() else {
            break;
        };
        let mut line_number = number + 1;
        if !first.contains("-->") {
            // The cue's number; the time is on the next line.
            match lines.next() {
                Some((number, line)) => {
                    first = line;
                    line_number = number + 1;
                }
                None => return Err(SubtitleError::BadTime { line: line_number }),
            }
        }
        let (start_ms, end_ms) =
            srt_times(first).ok_or(SubtitleError::BadTime { line: line_number })?;
        if end_ms < start_ms {
            return Err(SubtitleError::Backwards { line: line_number });
        }
        let mut body = Vec::new();
        while let Some((_, line)) = lines.next_if(|(_, line)| !line.trim().is_empty()) {
            body.push(line);
        }
        push_cue(&mut cues, start_ms, end_ms, &body)?;
    }
    finish(cues)
}

fn push_cue(
    cues: &mut Vec<Cue>,
    start_ms: i64,
    end_ms: i64,
    lines: &[&str],
) -> Result<(), SubtitleError> {
    let lines: Vec<Vec<String>> = lines
        .iter()
        .map(|line| {
            strip_markup(line)
                .split_whitespace()
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .filter(|words| !words.is_empty())
        .collect();
    if lines.is_empty() || end_ms <= start_ms {
        return Ok(());
    }
    if cues.len() == MAX_CUES {
        return Err(SubtitleError::TooMany);
    }
    cues.push(Cue {
        start_ms,
        end_ms,
        words: WordColumns::default(),
    });
    if let Some(cue) = cues.last_mut() {
        cue.words = words_by_letters(&lines, end_ms - start_ms);
    }
    Ok(())
}

/// Sort by start and end each cue where the next begins.
fn finish(mut cues: Vec<Cue>) -> Result<Vec<Cue>, SubtitleError> {
    cues.sort_by_key(|cue| (cue.start_ms, cue.end_ms));
    let starts: Vec<i64> = cues.iter().map(|cue| cue.start_ms).skip(1).collect();
    for (cue, next) in cues.iter_mut().zip(starts) {
        if next < cue.end_ms {
            let length = next - cue.start_ms;
            let lines = lines_of(&cue.words);
            cue.end_ms = next;
            cue.words = words_by_letters(&lines, length);
        }
    }
    cues.retain(|cue| cue.end_ms > cue.start_ms);
    if cues.is_empty() {
        return Err(SubtitleError::Empty);
    }
    Ok(cues)
}

/// The words of each line, back out of `words`.
fn lines_of(words: &WordColumns) -> Vec<Vec<String>> {
    let mut lines = vec![Vec::new()];
    for word in &words.text {
        if word == "\n" {
            lines.push(Vec::new());
        } else if let Some(line) = lines.last_mut() {
            line.push(word.clone());
        }
    }
    lines
}

/// Lay `lines` over `length_ms`, each word as long as its letters.
fn words_by_letters(lines: &[Vec<String>], length_ms: i64) -> WordColumns {
    let letters: i64 = lines
        .iter()
        .flatten()
        .map(|word| i64::try_from(word.chars().count()).unwrap_or(i64::MAX))
        .fold(0, i64::saturating_add)
        .max(1);
    let at = |done: i64| {
        let scaled = i128::from(length_ms) * i128::from(done) / i128::from(letters);
        i64::try_from(scaled).unwrap_or(length_ms)
    };
    let mut words = WordColumns::default();
    let mut done = 0_i64;
    for (index, line) in lines.iter().enumerate() {
        if index > 0 {
            let here = at(done);
            words.start_time.push(here);
            words.end_time.push(here);
            words.text.push("\n".to_owned());
        }
        for word in line {
            let start = at(done);
            done = done.saturating_add(i64::try_from(word.chars().count()).unwrap_or(i64::MAX));
            words.start_time.push(start);
            words.end_time.push(at(done));
            words.text.push(word.clone());
        }
    }
    words
}

/// Drop `<i>`-style tags and `{\an8}`-style overrides.
fn strip_markup(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut closing = None;
    for ch in line.chars() {
        match closing {
            Some(end) if ch == end => closing = None,
            Some(_) => {}
            None if ch == '<' => closing = Some('>'),
            None if ch == '{' => closing = Some('}'),
            None => out.push(ch),
        }
    }
    out
}

fn srt_times(line: &str) -> Option<(i64, i64)> {
    let (start, rest) = line.split_once("-->")?;
    let end = rest.split_whitespace().next()?;
    Some((srt_stamp(start.trim())?, srt_stamp(end)?))
}

/// `HH:MM:SS,mmm`, with a comma or a dot before the milliseconds. Hours may
/// have any number of digits; minutes and seconds stay under 60.
fn srt_stamp(stamp: &str) -> Option<i64> {
    let (clock, millis) = stamp.split_once([',', '.'])?;
    let mut parts = clock.split(':');
    let hours = number(parts.next()?)?;
    let minutes = number(parts.next()?)?;
    let seconds = number(parts.next()?)?;
    if parts.next().is_some() || minutes >= 60 || seconds >= 60 {
        return None;
    }
    if millis.is_empty() || millis.len() > 3 {
        return None;
    }
    // "5" is 500 ms and "05" is 50 ms, as a decimal fraction.
    let millis = number(millis)? * 10_i64.pow(3 - u32::try_from(millis.len()).ok()?);
    hours
        .checked_mul(3_600_000)?
        .checked_add(minutes * 60_000)?
        .checked_add(seconds * 1_000)?
        .checked_add(millis)
}

fn number(digits: &str) -> Option<i64> {
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// How long the last line of a lyric file shows when the file gives no
/// `[length:]`.
pub const LAST_LYRIC_MS: i64 = 5_000;

/// Read an LRC lyric file.
///
/// A line is one or more time tags `[mm:ss.xx]` and its words; each tag
/// starts a cue with those words. A cue runs until the next tag in time,
/// and a tag with no words only ends the one before it. The last cue runs
/// to `[length: mm:ss]` when that is later, or for [`LAST_LYRIC_MS`]; the
/// length is the song's, so the offset does not move it.
/// `[offset: ms]` moves every line earlier by that much (later when
/// negative); a cue moved before zero starts at zero. Other `[key: value]`
/// tags and untagged lines are skipped. Word time tags `<mm:ss.xx>` are
/// dropped and the words share the line's time by letters.
pub fn parse_lrc(text: &str) -> Result<Vec<Cue>, SubtitleError> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut stamps: Vec<(i64, usize, &str)> = Vec::new();
    let mut offset = 0_i64;
    let mut length = None;
    let mut sung = 0_usize;
    for (index, line) in text.lines().enumerate() {
        let number = index + 1;
        let mut rest = line.trim();
        let mut times = Vec::new();
        while let Some(inner) = rest.strip_prefix('[') {
            let Some((tag, after)) = inner.split_once(']') else {
                break;
            };
            rest = after;
            if tag.starts_with(|ch: char| ch.is_ascii_digit()) {
                times.push(lrc_stamp(tag).ok_or(SubtitleError::BadTime { line: number })?);
            } else if let Some((key, value)) = tag.split_once(':') {
                match key.trim().to_ascii_lowercase().as_str() {
                    "offset" => {
                        let value = value.trim();
                        let value = value.strip_prefix('+').unwrap_or(value);
                        offset = value
                            .parse()
                            .map_err(|_| SubtitleError::BadTime { line: number })?;
                    }
                    "length" => {
                        length = Some(
                            lrc_stamp(value.trim())
                                .ok_or(SubtitleError::BadTime { line: number })?,
                        );
                    }
                    _ => {}
                }
            }
        }
        for time in times {
            if stamps.len() > MAX_CUES * 2 {
                return Err(SubtitleError::TooMany);
            }
            sung = sung.saturating_add(rest.len());
            if sung > MAX_LYRIC_BYTES.max(text.len()) {
                return Err(SubtitleError::TooLong);
            }
            stamps.push((time, number, rest));
        }
    }
    stamps.sort_by_key(|(time, number, _)| (*time, *number));
    let shift = |time: i64| time.saturating_sub(offset).max(0);
    let mut cues = Vec::new();
    for (index, (time, _, words)) in stamps.iter().enumerate() {
        let start = shift(*time);
        let end = match stamps.get(index + 1) {
            Some((next, _, _)) => shift(*next),
            None => length
                .filter(|end| *end > start)
                .unwrap_or_else(|| start.saturating_add(LAST_LYRIC_MS)),
        };
        push_cue(&mut cues, start, end, &[words])?;
    }
    finish(cues)
}

/// `mm:ss`, `mm:ss.x` to `mm:ss.xxx`, or `mm:ss:xx`. Minutes may run past
/// 59; seconds stay under 60.
fn lrc_stamp(stamp: &str) -> Option<i64> {
    let (minutes, rest) = stamp.split_once(':')?;
    let (seconds, fraction) = match rest.split_once(['.', ':']) {
        Some((seconds, fraction)) => (seconds, Some(fraction)),
        None => (rest, None),
    };
    let minutes = number(minutes)?;
    let seconds = number(seconds)?;
    if seconds >= 60 {
        return None;
    }
    let millis = match fraction {
        None => 0,
        Some(digits) if !digits.is_empty() && digits.len() <= 3 => {
            number(digits)? * 10_i64.pow(3 - u32::try_from(digits.len()).ok()?)
        }
        Some(_) => return None,
    };
    minutes
        .checked_mul(60_000)?
        .checked_add(seconds * 1_000)?
        .checked_add(millis)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TWO: &str = "1\n00:00:01,000 --> 00:00:02,000\nHello <i>big</i> world\n\n2\n00:00:03,500 --> 00:00:04,500 X1:0 X2:10\n{\\an8}Second\nline here\n";

    #[test]
    fn cues_keep_their_times_and_words_share_them_by_letters() {
        let cues = parse_srt(TWO).unwrap();
        assert_eq!(cues.len(), 2);
        assert_eq!((cues[0].start_ms, cues[0].end_ms), (1_000, 2_000));
        assert_eq!(cues[0].words.text, ["Hello", "big", "world"]);
        // 13 letters over 1000 ms: 5, 3 and 5 of them.
        assert_eq!(cues[0].words.start_time, [0, 384, 615]);
        assert_eq!(cues[0].words.end_time, [384, 615, 1_000]);
        assert_eq!((cues[1].start_ms, cues[1].end_ms), (3_500, 4_500));
        assert_eq!(cues[1].words.text, ["Second", "\n", "line", "here"]);
        assert_eq!(cues[1].words.start_time[1], cues[1].words.end_time[1]);
        assert_eq!(cues[1].words.end_time.last(), Some(&1_000));
    }

    #[test]
    fn windows_lines_a_mark_dots_and_no_numbers_read_too() {
        let text = "\u{feff}00:00:00.5 --> 00:00:01.25\r\nOne\r\n\r\n\r\n10:00:00,000 --> 10:00:01,000\r\nTwo\r\n";
        let cues = parse_srt(text).unwrap();
        assert_eq!((cues[0].start_ms, cues[0].end_ms), (500, 1_250));
        assert_eq!(cues[1].start_ms, 36_000_000);
        assert_eq!(cues[1].words.text, ["Two"]);
    }

    #[test]
    fn out_of_order_and_overlapping_cues_are_sorted_and_cut() {
        let text = "00:00:05,000 --> 00:00:06,000\nlast\n\n00:00:01,000 --> 00:00:04,000\nfirst one\n\n00:00:03,000 --> 00:00:05,500\nmiddle\n\n00:00:03,000 --> 00:00:03,000\nnothing\n\n00:00:07,000 --> 00:00:08,000\n<b></b>\n";
        let cues = parse_srt(text).unwrap();
        let times: Vec<_> = cues.iter().map(|cue| (cue.start_ms, cue.end_ms)).collect();
        assert_eq!(times, [(1_000, 3_000), (3_000, 5_000), (5_000, 6_000)]);
        assert_eq!(cues[0].words.end_time, [1_250, 2_000]);
        assert_eq!(cues[1].words.text, ["middle"]);
    }

    #[test]
    fn broken_or_hostile_files_are_refused_with_the_line() {
        assert_eq!(parse_srt(""), Err(SubtitleError::Empty));
        assert_eq!(parse_srt("\n\n  \n"), Err(SubtitleError::Empty));
        assert_eq!(parse_srt("1\n"), Err(SubtitleError::BadTime { line: 1 }));
        assert_eq!(
            parse_srt("1\nhello\n"),
            Err(SubtitleError::BadTime { line: 2 })
        );
        assert_eq!(
            parse_srt("\n\n00:00:61,000 --> 00:01:00,000\nx\n"),
            Err(SubtitleError::BadTime { line: 3 })
        );
        assert_eq!(
            parse_srt("00:00:02,000 --> 00:00:01,000\nx\n"),
            Err(SubtitleError::Backwards { line: 1 })
        );
        assert_eq!(
            parse_srt("99999999999999999:00:00,000 --> 99999999999999999:00:01,000\nx\n"),
            Err(SubtitleError::BadTime { line: 1 })
        );
        assert_eq!(
            parse_srt("-1:00:00,000 --> 00:00:01,000\nx\n"),
            Err(SubtitleError::BadTime { line: 1 })
        );
        assert_eq!(
            parse_srt("00:00:00,0000 --> 00:00:01,000\nx\n"),
            Err(SubtitleError::BadTime { line: 1 })
        );
        let mut many = String::new();
        for index in 0..=MAX_CUES {
            let start = index * 10;
            many.push_str(&format!(
                "00:{:02}:{:02},{:03} --> 00:{:02}:{:02},{:03}\nx\n\n",
                start / 60_000,
                start / 1_000 % 60,
                start % 1_000,
                (start + 5) / 60_000,
                (start + 5) / 1_000 % 60,
                (start + 5) % 1_000,
            ));
        }
        assert_eq!(parse_srt(&many), Err(SubtitleError::TooMany));
    }

    #[test]
    fn a_long_file_reads_in_one_pass() {
        let mut text = String::new();
        for index in 0..MAX_CUES {
            let start = index * 10;
            text.push_str(&format!(
                "{index}\n00:{:02}:{:02},{:03} --> 00:{:02}:{:02},{:03}\nsome words here\n\n",
                start / 60_000,
                start / 1_000 % 60,
                start % 1_000,
                (start + 5) / 60_000,
                (start + 5) / 1_000 % 60,
                (start + 5) % 1_000,
            ));
        }
        let cues = parse_srt(&text).unwrap();
        assert_eq!(cues.len(), MAX_CUES);
        assert!(
            cues.windows(2)
                .all(|pair| pair[0].end_ms <= pair[1].start_ms)
        );
    }

    #[test]
    fn each_lyric_line_runs_until_the_next_one() {
        let text = "[ti:Song]\n[ar:Someone]\n[length: 00:20]\n[00:01.00]First <00:01.50>line\n[00:04.5][00:10.00]Again\nplain text\n[00:06.00]\n[00:12:50]Last\n";
        let cues = parse_lrc(text).unwrap();
        let times: Vec<_> = cues.iter().map(|cue| (cue.start_ms, cue.end_ms)).collect();
        assert_eq!(
            times,
            [
                (1_000, 4_500),
                (4_500, 6_000),
                (10_000, 12_500),
                (12_500, 20_000)
            ]
        );
        assert_eq!(cues[0].words.text, ["First", "line"]);
        assert_eq!(cues[2].words.text, ["Again"]);
    }

    #[test]
    fn an_offset_moves_lines_earlier_and_the_last_line_has_a_default_length() {
        let cues = parse_lrc("[offset:+500]\n[00:00.20]a\n[00:02.00]b\n").unwrap();
        let times: Vec<_> = cues.iter().map(|cue| (cue.start_ms, cue.end_ms)).collect();
        assert_eq!(times, [(0, 1_500), (1_500, 1_500 + LAST_LYRIC_MS)]);
        let cues = parse_lrc("[offset:-1000]\n[length:00:01]\n[00:00.00]a\n").unwrap();
        assert_eq!(
            (cues[0].start_ms, cues[0].end_ms),
            (1_000, 1_000 + LAST_LYRIC_MS)
        );
    }

    #[test]
    fn broken_lyric_files_are_refused_with_the_line() {
        assert_eq!(parse_lrc(""), Err(SubtitleError::Empty));
        assert_eq!(parse_lrc("[ti:x]\nhello\n"), Err(SubtitleError::Empty));
        assert_eq!(parse_lrc("[00:01.00]\n"), Err(SubtitleError::Empty));
        assert_eq!(
            parse_lrc("[ti:x]\n[00:61.00]x\n"),
            Err(SubtitleError::BadTime { line: 2 })
        );
        assert_eq!(
            parse_lrc("[00:01.0000]x\n"),
            Err(SubtitleError::BadTime { line: 1 })
        );
        assert_eq!(
            parse_lrc("[offset:soon]\n[00:01.00]x\n"),
            Err(SubtitleError::BadTime { line: 1 })
        );
        assert_eq!(
            parse_lrc("[999999999999999999:00.00]x\n"),
            Err(SubtitleError::BadTime { line: 1 })
        );
        let many = "[00:00.00]x\n".repeat(MAX_CUES * 2 + 2);
        assert_eq!(parse_lrc(&many), Err(SubtitleError::TooMany));
    }

    #[test]
    fn a_long_line_sung_many_times_is_refused() {
        let line = |tags: usize, words: usize| {
            let times: String = (0..tags)
                .map(|index| format!("[{:02}:{:02}]", index / 60, index % 60))
                .collect();
            format!("{times}{}\n", "a b ".repeat(words))
        };
        assert_eq!(parse_lrc(&line(400, 200)).unwrap().len(), 400);
        assert_eq!(parse_lrc(&line(4_000, 4_000)), Err(SubtitleError::TooLong));
        // Even when every time is the same one, and no cue has a length.
        let at_once = format!("{}{}\n", "[0:0]".repeat(4_000), "a b ".repeat(4_000));
        assert_eq!(parse_lrc(&at_once), Err(SubtitleError::TooLong));
    }
}
