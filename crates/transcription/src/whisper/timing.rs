//! Word times from where the decoder looks, as OpenAI's `timing.py` finds
//! them: a few cross-attention heads that follow the speech are
//! (named in `generation_config.json`) softmaxed over the frames heard, standardised over the tokens, median
//! filtered over time, averaged, and a dynamic time warp of the tokens
//! against the frames gives each word the frame its first token starts
//! at.

use super::tokens::{END, Tokens};

/// The median filter's width.
const FILTER: usize = 7;
/// Encoder frames a second.
pub(crate) const FRAMES_A_SECOND: f32 = 50.0;
/// Punctuation that joins the word after it.
const LEADING: &str = "\"'\u{201c}\u{bf}([{-";
/// Punctuation that joins the word before it.
const TRAILING: &str = "\"'.\u{3002},\u{ff0c}!\u{ff01}?\u{ff1f}:\u{ff1a}\u{201d})]}\u{3001}";

/// A word, its tokens, and its times in seconds from the window's start.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Timed {
    pub(crate) text: String,
    pub(crate) tokens: Vec<u32>,
    pub(crate) start: f32,
    pub(crate) end: f32,
}

/// The tokens of `tokens` grouped into whole characters, then (when the
/// language is `spaced`) into words: a piece starting with a space, a
/// special token or punctuation starts a new word.
pub(crate) fn split_words(
    vocabulary: &Tokens,
    tokens: &[u32],
    spaced: bool,
) -> Vec<(String, Vec<u32>)> {
    let mut pieces: Vec<(String, Vec<u32>)> = Vec::new();
    let mut current = Vec::new();
    let mut bytes = Vec::new();
    for token in tokens {
        current.push(*token);
        bytes.extend_from_slice(vocabulary.bytes(*token));
        if let Ok(text) = std::str::from_utf8(&bytes) {
            pieces.push((text.to_owned(), std::mem::take(&mut current)));
            bytes.clear();
        }
    }
    if !current.is_empty() {
        pieces.push((String::from_utf8_lossy(&bytes).into_owned(), current));
    }
    if !spaced {
        return pieces;
    }
    let mut words: Vec<(String, Vec<u32>)> = Vec::new();
    for (piece, tokens) in pieces {
        let special = tokens.first().is_some_and(|token| *token >= END);
        let spaced = piece.starts_with(' ');
        let trimmed = piece.trim();
        let punctuation =
            trimmed.chars().count() == 1 && trimmed.chars().all(|c| c.is_ascii_punctuation());
        match words.last_mut() {
            Some((word, word_tokens)) if !(special || spaced || punctuation) => {
                word.push_str(&piece);
                word_tokens.extend(tokens);
            }
            _ => words.push((piece, tokens)),
        }
    }
    words
}

/// `x` padded by reflection, then each value the median of the
/// [`FILTER`] around it.
fn median(row: &[f32]) -> Vec<f32> {
    let reach = FILTER / 2;
    if row.len() <= reach {
        return row.to_vec();
    }
    let last = row.len() - 1;
    let at = |index: isize| -> f32 {
        let mut index = index.unsigned_abs();
        if index > last {
            index = 2 * last - index;
        }
        row.get(index).copied().unwrap_or_default()
    };
    (0..row.len())
        .map(|centre| {
            let mut window: Vec<f32> = (0..FILTER)
                .map(|step| at(centre as isize + step as isize - reach as isize))
                .collect();
            window.sort_by(f32::total_cmp);
            window.get(reach).copied().unwrap_or_default()
        })
        .collect()
}

/// The warp of `cost`, `rows` by `columns`: for each step, the row and
/// the column, from the first of both to the last of both.
fn warp(cost: &[f32], rows: usize, columns: usize) -> Vec<(usize, usize)> {
    let width = columns + 1;
    let mut total = vec![f32::INFINITY; (rows + 1) * width];
    let mut trace = vec![0u8; (rows + 1) * width];
    if let Some(first) = total.first_mut() {
        *first = 0.0;
    }
    for j in 1..=columns {
        for i in 1..=rows {
            let diagonal = total[(i - 1) * width + j - 1];
            let up = total[(i - 1) * width + j];
            let left = total[i * width + j - 1];
            let (best, step) = if diagonal < up && diagonal < left {
                (diagonal, 0)
            } else if up < diagonal && up < left {
                (up, 1)
            } else {
                (left, 2)
            };
            total[i * width + j] = cost[(i - 1) * columns + j - 1] + best;
            trace[i * width + j] = step;
        }
    }
    let (mut i, mut j) = (rows, columns);
    let mut path = Vec::new();
    while i > 0 || j > 0 {
        path.push((i.wrapping_sub(1), j.wrapping_sub(1)));
        let step = if i == 0 {
            2
        } else if j == 0 {
            1
        } else {
            trace[i * width + j]
        };
        match step {
            0 => {
                i -= 1;
                j -= 1;
            }
            1 => i -= 1,
            _ => j -= 1,
        }
    }
    path.reverse();
    path
}

/// The words of `text` (a window's text tokens) and their times.
/// `scores` holds, for each of [`HEADS`], a row of frames per token of
/// the pass `[start, language, transcribe, no times, text…, end]`;
/// `frames` is how many encoder frames hold speech.
pub(crate) fn align(
    vocabulary: &Tokens,
    spaced: bool,
    text: &[u32],
    scores: &[Vec<f32>],
    stride: usize,
    frames: usize,
) -> Vec<Timed> {
    const PROMPT: usize = 3;
    let rows = PROMPT + 1 + text.len() + 1;
    let frames = frames.min(stride);
    if text.is_empty() || frames == 0 {
        return Vec::new();
    }
    let mut matrix = vec![0.0f32; rows * frames];
    for head in scores {
        // Softmax over the frames heard.
        let mut weights: Vec<f32> = Vec::with_capacity(rows * frames);
        for row in head.chunks(stride).take(rows) {
            let row = row.get(..frames).unwrap_or_default();
            let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|v| (v - top).exp()).collect();
            let sum: f32 = exps.iter().sum();
            weights.extend(exps.iter().map(|v| v / sum));
        }
        if weights.len() != rows * frames {
            return Vec::new();
        }
        // Standardised over the tokens, for each frame.
        for frame in 0..frames {
            let column = || weights.iter().skip(frame).step_by(frames);
            let mean = column().sum::<f32>() / rows as f32;
            let spread = column().map(|v| (v - mean) * (v - mean)).sum::<f32>() / rows as f32;
            let deviation = spread.sqrt();
            for value in weights.iter_mut().skip(frame).step_by(frames) {
                *value = (*value - mean) / deviation;
            }
        }
        for (row, out) in weights.chunks(frames).zip(matrix.chunks_mut(frames)) {
            for (out, value) in out.iter_mut().zip(median(row)) {
                *out += value / scores.len() as f32;
            }
        }
    }
    // The prompt's rows and the end's row go; the no-times row stays, as
    // the row that says the first text token.
    let kept = rows - PROMPT - 1;
    let cost: Vec<f32> = matrix
        .get(PROMPT * frames..(PROMPT + kept) * frames)
        .unwrap_or_default()
        .iter()
        .map(|v| -v)
        .collect();
    let path = warp(&cost, kept, frames);
    // The frame at which each token's row is first reached.
    let mut jumps = Vec::new();
    let mut previous = None;
    for (row, column) in path {
        if previous != Some(row) {
            jumps.push(column as f32 / FRAMES_A_SECOND);
            previous = Some(row);
        }
    }
    let mut with_end = text.to_vec();
    with_end.push(END);
    let words = split_words(vocabulary, &with_end, spaced);
    let mut timed = Vec::new();
    let mut boundary = 0;
    for (text, tokens) in words.iter().take(words.len().saturating_sub(1)) {
        let next = boundary + tokens.len();
        let (Some(start), Some(end)) = (jumps.get(boundary), jumps.get(next)) else {
            break;
        };
        timed.push(Timed {
            text: text.clone(),
            tokens: tokens.clone(),
            start: *start,
            end: *end,
        });
        boundary = next;
    }
    timed
}

/// Joins leading punctuation to the word after it and trailing
/// punctuation to the word before it, leaving empty words where they were.
pub(crate) fn merge_punctuation(words: &mut [Timed]) {
    if words.len() >= 2 {
        let mut following = words.len() - 1;
        for previous in (0..words.len() - 1).rev() {
            let joins = {
                let word = &words[previous].text;
                word.starts_with(' ') && !word.trim().is_empty() && LEADING.contains(word.trim())
            };
            if joins {
                let (text, tokens) = (
                    std::mem::take(&mut words[previous].text),
                    std::mem::take(&mut words[previous].tokens),
                );
                let after = &mut words[following];
                after.text = text + &after.text;
                after.tokens.splice(0..0, tokens);
            } else {
                following = previous;
            }
        }
    }
    let mut previous = 0;
    for following in 1..words.len() {
        let joins = {
            let word = &words[following].text;
            !words[previous].text.ends_with(' ')
                && !word.is_empty()
                && TRAILING.contains(word.as_str())
        };
        if joins {
            let (text, tokens) = (
                std::mem::take(&mut words[following].text),
                std::mem::take(&mut words[following].tokens),
            );
            let before = &mut words[previous];
            before.text.push_str(&text);
            before.tokens.extend(tokens);
        } else {
            previous = following;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_median_reflects_at_the_edges() {
        let row = [5.0, 1.0, 2.0, 9.0, 3.0, 4.0, 8.0, 0.0];
        // Index 0's window reflected: 9 2 1 [5] 1 2 9 → 2.
        assert_eq!(median(&row)[0], 2.0);
        assert_eq!(median(&row)[3], 4.0);
        assert_eq!(median(&[1.0, 2.0]), vec![1.0, 2.0]);
    }

    #[test]
    fn the_warp_is_openais() {
        // Two tokens over four frames: the first is cheap in frames 0-1,
        // the second in 2-3. OpenAI's `dtw_cpu` on the same cost steps
        // down a row before it steps right, as here.
        let cost = [-1.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0];
        let path = warp(&cost, 2, 4);
        assert_eq!(path, vec![(0, 0), (0, 1), (1, 1), (1, 2), (1, 3)]);
    }

    #[test]
    fn punctuation_joins_its_word() {
        let word = |text: &str| Timed {
            text: text.to_owned(),
            tokens: vec![1],
            start: 0.0,
            end: 0.0,
        };
        let mut words = vec![
            word(" \""),
            word("Hello"),
            word(","),
            word(" world"),
            word("."),
        ];
        merge_punctuation(&mut words);
        let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, vec!["", " \"Hello,", "", " world.", ""]);
        assert_eq!(words[1].tokens.len(), 3);
    }
}
