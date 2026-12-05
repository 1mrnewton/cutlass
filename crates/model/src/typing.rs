//! How many of a title's characters are typed at a moment, and whether
//! its caret is lit.
//!
//! Characters are counted in the words as they are stored, spaces and line
//! breaks included, so each takes the same time. A key on
//! [`TEXT_TYPED_KEYS`] says how many are typed, whole characters, and
//! comes before the title's own typing; without either every character
//! shows.

use crate::keyframe::{KeyframeGraph, sample};
use crate::materials::MaterialText;
use crate::segment::Segment;
use crate::time::Micros;

/// How many characters of a title are typed. A Cutlass name.
pub static TEXT_TYPED_KEYS: [&str; 1] = ["KFTypeTextTyped"];

/// A title's typing at a moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Typed {
    /// The characters shown, from the first.
    pub shown: usize,
    /// Of all of them.
    pub characters: usize,
    /// The caret is drawn now: it has one and it is lit.
    pub caret: bool,
}

/// `micros` in seconds, without a lossy cast: whole seconds and the rest,
/// each held to what an `i32` holds.
fn seconds(micros: i64) -> f64 {
    let whole = i32::try_from(micros.div_euclid(1_000_000)).unwrap_or(if micros < 0 {
        i32::MIN
    } else {
        i32::MAX
    });
    let rest = i32::try_from(micros.rem_euclid(1_000_000)).unwrap_or(0);
    f64::from(whole) + f64::from(rest) / 1_000_000.0
}

/// `material`'s typing on `segment` at timeline `time`; `None` when it is
/// neither typed nor keyed, and every character shows.
#[must_use]
pub fn typed_at(
    material: &MaterialText,
    segment: &Segment,
    graphs: &[KeyframeGraph],
    time: Micros,
) -> Option<Typed> {
    let offset = time.0.saturating_sub(segment.target.start.0);
    let keyed = sample(&segment.common_keyframes, graphs, &TEXT_TYPED_KEYS, offset).flatten();
    let typing = material.typing.as_ref();
    if keyed.is_none() && typing.is_none() {
        return None;
    }
    let characters = material.words().map_or(0, |words| words.chars().count());
    let all: f64 = (0..characters).map(|_| 1.0).sum();
    let typed = match (keyed, typing) {
        (Some(value), _) => value,
        (None, Some(typing)) => {
            let since = seconds(offset - typing.delay.max(0));
            if typing.rate > 0.0 && typing.rate.is_finite() {
                since * typing.rate
            } else {
                let span = if typing.duration > 0 {
                    seconds(typing.duration)
                } else {
                    seconds(segment.target.duration.0 - typing.delay.max(0))
                };
                if span > 0.0 { all * since / span } else { all }
            }
        }
        (None, None) => all,
    };
    let typed = if typed.is_finite() { typed } else { all };
    // Whole characters: the most whose count is at most what is typed.
    let mut shown = 0;
    let mut count = 0.0;
    while shown < characters && count + 1.0 <= typed {
        shown += 1;
        count += 1.0;
    }
    // The caret stays lit while characters come, and blinks before the
    // first and after the last.
    let caret = typing
        .and_then(|typing| typing.caret.as_ref())
        .is_some_and(|caret| {
            let typing = 0 < shown && shown < characters;
            if typing || !(caret.blink > 0.0 && caret.blink.is_finite()) {
                return true;
            }
            (seconds(offset) * caret.blink).rem_euclid(1.0) < 0.5
        });
    Some(Typed {
        shown,
        characters,
        caret,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::materials::{TextCaret, TextTyping};
    use crate::time::TimeRange;

    fn title(words: &str, typing: Option<TextTyping>) -> MaterialText {
        let mut text = MaterialText::new("t");
        text.content = words.to_owned();
        text.typing = typing;
        text
    }

    fn typing(rate: f64, duration: i64, delay: i64, blink: Option<f64>) -> TextTyping {
        TextTyping::new(
            rate,
            duration,
            delay,
            blink.map(|blink| TextCaret::new("", crate::materials::CARET_WIDTH, blink)),
        )
    }

    fn clip() -> Segment {
        Segment::new("s", "t", TimeRange::new(1_000_000, 4_000_000))
    }

    #[test]
    fn a_title_is_typed_evenly_at_its_rate_or_over_its_time() {
        let at = |text: &MaterialText, time: i64| {
            typed_at(text, &clip(), &[], Micros(time)).map(|typed| typed.shown)
        };
        // Neither typed nor keyed: all show.
        assert_eq!(at(&title("Hi you", None), 2_000_000), None);
        // Ten a second, after half a second: each character a tenth.
        let fast = title("Hi you", Some(typing(10.0, 0, 500_000, None)));
        assert_eq!(at(&fast, 1_000_000), Some(0));
        assert_eq!(at(&fast, 1_500_000), Some(0));
        assert_eq!(at(&fast, 1_599_999), Some(0));
        assert_eq!(at(&fast, 1_600_000), Some(1));
        // The space takes its turn like a letter.
        assert_eq!(at(&fast, 1_800_000), Some(3));
        assert_eq!(at(&fast, 3_000_000), Some(6));
        // Over 600 ms: one a tenth again; over the clip: six in four
        // seconds.
        let timed = title("Hi you", Some(typing(0.0, 600_000, 0, None)));
        assert_eq!(at(&timed, 1_300_000), Some(3));
        let whole = title("Hi you", Some(typing(0.0, 0, 0, None)));
        assert_eq!(at(&whole, 3_000_000), Some(3));
        assert_eq!(at(&whole, 5_000_000), Some(6));
    }

    #[test]
    fn a_key_says_how_many_are_typed_and_the_caret_blinks_when_idle() {
        let mut segment = clip();
        crate::keyframe::put_key(&mut segment, TEXT_TYPED_KEYS[0], Micros(0), 0.0);
        crate::keyframe::put_key(&mut segment, TEXT_TYPED_KEYS[0], Micros(1_000_000), 4.0);
        let keyed = title("Hi you", None);
        let at = |time: i64| typed_at(&keyed, &segment, &[], Micros(time)).unwrap();
        assert_eq!(at(1_500_000).shown, 2);
        assert_eq!(at(2_500_000).shown, 4);
        assert!(!at(2_500_000).caret, "no caret asked for");
        // A caret blinking twice a second: lit while typing, on and off
        // before and after.
        let blinking = title("Hi you", Some(typing(2.0, 0, 1_000_000, Some(2.0))));
        let lit = |time: i64| {
            typed_at(&blinking, &clip(), &[], Micros(time))
                .unwrap()
                .caret
        };
        assert!(lit(1_000_000) && !lit(1_250_000) && lit(1_500_000));
        assert!(lit(2_600_000) && lit(2_850_000));
        assert!(lit(6_000_000) && !lit(4_750_000 + 1_000_000));
        let steady = title("Hi you", Some(typing(2.0, 0, 0, Some(0.0))));
        assert!(
            typed_at(&steady, &clip(), &[], Micros(4_900_000))
                .unwrap()
                .caret
        );
    }
}
