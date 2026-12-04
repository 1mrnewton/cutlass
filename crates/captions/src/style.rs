//! Caption styles: how unread, spoken and read words look, and how many
//! words a page shows.
//!
//! White is the caption's own color, so a style that leaves a word white
//! keeps whatever color the caption has. A lift is a share of the font
//! size, up; a box is drawn behind the word being spoken.

use crate::{Channel, Key, PageLimits, Pulse, RangeStyles, Shake, ShakeAxis, StyleCurves, Wave};

/// How one kind of word looks: its color, the box behind it, its size,
/// how far it is lifted, in ems, and how it moves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WordLook {
    /// Straight RGBA, 0 to 1; white keeps the caption's color.
    pub color: [f64; 4],
    /// Straight RGBA; a clear box is none.
    pub background: [f64; 4],
    pub scale: f64,
    pub lift: f64,
    /// Degrees clockwise, about the word's middle.
    pub turn: f64,
    /// Where the word starts from as it begins, settling to this look
    /// over [`GROW_MS`]; none grows a sized word from its own size and
    /// holds the rest.
    pub enter: Option<Enter>,
    /// A word that shakes: across or up and down by ems, or turning by
    /// degrees, flipping each half period.
    pub shake: Option<WordShake>,
    /// A word that throbs: its size grows by this share and back, each
    /// period.
    pub pulse: Option<Pulse>,
    /// Its letters rise and fall in a wave that travels across the page.
    pub wave: Option<WordWave>,
}

/// A wave across the letters: each rises `lift` ems and falls as far, once
/// each `period_ms`, the next letter `spacing_ms` later.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WordWave {
    pub lift: f64,
    pub period_ms: i64,
    pub spacing_ms: i64,
}

/// How a word shakes; [`WordShake::amount`] is ems for a move and degrees
/// for a turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WordShake {
    pub axis: ShakeAxis,
    pub amount: f64,
    pub period_ms: i64,
}

/// The pose a word enters from: its size, turn in degrees, lift in ems,
/// and a share of its opacity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Enter {
    pub scale: f64,
    pub turn: f64,
    pub lift: f64,
    pub alpha: f64,
}

impl Enter {
    /// Entering from where it rests: no entrance.
    pub const REST: Self = Self {
        scale: 1.0,
        turn: 0.0,
        lift: 0.0,
        alpha: 1.0,
    };
}

const PLAIN: WordLook = WordLook {
    color: [1.0, 1.0, 1.0, 1.0],
    background: [0.0, 0.0, 0.0, 0.0],
    scale: 1.0,
    lift: 0.0,
    turn: 0.0,
    enter: None,
    shake: None,
    pulse: None,
    wave: None,
};

const fn color(red: u8, green: u8, blue: u8, alpha: f64) -> [f64; 4] {
    [
        red as f64 / 255.0,
        green as f64 / 255.0,
        blue as f64 / 255.0,
        alpha,
    ]
}

const fn ink(color: [f64; 4]) -> WordLook {
    WordLook { color, ..PLAIN }
}

/// One style on the Captions panel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CaptionStyle {
    pub key: &'static str,
    pub name: &'static str,
    pub limits: PageLimits,
    pub unread: WordLook,
    pub reading: WordLook,
    pub read: WordLook,
    /// The spoken word stays spoken through a pause, until the next word
    /// on its page starts, so a box or size does not blink off between
    /// words.
    pub hold: bool,
    /// How a marked word looks, over its time look; none draws it as the
    /// spoken word.
    pub keyword: Option<WordLook>,
    /// How the other words on the line being spoken look; none leaves
    /// them unread and read. A box here and on the spoken word in one
    /// color draws one box behind the whole line.
    pub line: Option<WordLook>,
}

const fn limits(words_per_line: usize, lines_per_page: usize) -> PageLimits {
    PageLimits {
        words_per_line,
        lines_per_page,
    }
}

const YELLOW: [f64; 4] = color(0xFF, 0xE1, 0x4A, 1.0);

/// The colour a new word arrives in before it settles to the caption's own.
const ORANGE: [f64; 4] = color(0xFF, 0x8A, 0x3D, 1.0);

/// The box a pill line draws behind its line.
const PILL: [f64; 4] = color(0x14, 0x14, 0x18, 0.85);

/// Letters rising and falling in a wave across the line.
const WAVING: WordLook = WordLook {
    wave: Some(WordWave {
        lift: 0.08,
        period_ms: 1_000,
        spacing_ms: 70,
    }),
    ..PLAIN
};

/// The styles, in the order the panel shows them.
pub static CAPTION_STYLES: [CaptionStyle; 21] = [
    CaptionStyle {
        key: "classic",
        name: "Classic",
        limits: limits(6, 2),
        unread: PLAIN,
        reading: PLAIN,
        read: PLAIN,
        hold: true,
        keyword: None,
        line: None,
    },
    CaptionStyle {
        key: "karaoke",
        name: "Karaoke",
        limits: limits(5, 2),
        unread: PLAIN,
        reading: ink(YELLOW),
        read: ink(YELLOW),
        hold: true,
        keyword: None,
        line: None,
    },
    CaptionStyle {
        key: "highlight",
        name: "Highlight",
        limits: limits(4, 2),
        unread: PLAIN,
        reading: WordLook {
            color: color(0x11, 0x11, 0x11, 1.0),
            background: YELLOW,
            ..PLAIN
        },
        read: PLAIN,
        hold: true,
        keyword: None,
        line: None,
    },
    CaptionStyle {
        key: "pop",
        name: "Pop",
        limits: limits(4, 1),
        unread: PLAIN,
        reading: WordLook {
            color: YELLOW,
            scale: 1.25,
            ..PLAIN
        },
        read: PLAIN,
        hold: true,
        keyword: None,
        line: None,
    },
    CaptionStyle {
        key: "word-by-word",
        name: "Word by word",
        limits: limits(4, 2),
        unread: ink(color(0xFF, 0xFF, 0xFF, 0.0)),
        reading: WordLook {
            scale: 1.15,
            ..PLAIN
        },
        read: PLAIN,
        hold: true,
        keyword: None,
        line: None,
    },
    CaptionStyle {
        key: "one-word",
        name: "One word",
        limits: limits(1, 1),
        unread: PLAIN,
        reading: WordLook {
            scale: 1.2,
            ..PLAIN
        },
        read: PLAIN,
        hold: true,
        keyword: None,
        line: None,
    },
    CaptionStyle {
        key: "neon",
        name: "Neon",
        limits: limits(5, 2),
        unread: ink(color(0xFF, 0xFF, 0xFF, 0.7)),
        reading: ink(color(0x3D, 0xE0, 0xFF, 1.0)),
        read: ink(color(0xFF, 0xFF, 0xFF, 0.7)),
        hold: true,
        keyword: None,
        line: None,
    },
    CaptionStyle {
        key: "bold-box",
        name: "Bold box",
        limits: limits(3, 1),
        unread: PLAIN,
        reading: WordLook {
            background: color(0xFF, 0x3B, 0x6B, 1.0),
            scale: 1.1,
            ..PLAIN
        },
        read: PLAIN,
        hold: true,
        keyword: None,
        line: None,
    },
    CaptionStyle {
        key: "fade",
        name: "Fade",
        limits: limits(6, 2),
        unread: PLAIN,
        reading: PLAIN,
        read: ink(color(0xFF, 0xFF, 0xFF, 0.45)),
        hold: true,
        keyword: None,
        line: None,
    },
    CaptionStyle {
        key: "rise",
        name: "Rise",
        limits: limits(4, 1),
        unread: PLAIN,
        reading: WordLook {
            color: color(0x7C, 0xFF, 0x9B, 1.0),
            lift: 0.15,
            ..PLAIN
        },
        read: PLAIN,
        hold: true,
        keyword: None,
        line: None,
    },
    CaptionStyle {
        key: "tilt",
        name: "Tilt in",
        limits: limits(4, 1),
        unread: PLAIN,
        reading: WordLook {
            color: YELLOW,
            enter: Some(Enter {
                turn: -12.0,
                scale: 1.2,
                ..Enter::REST
            }),
            ..PLAIN
        },
        read: PLAIN,
        hold: true,
        keyword: None,
        line: None,
    },
    CaptionStyle {
        key: "line-sweep",
        name: "Line sweep",
        limits: limits(3, 2),
        unread: ink(color(0xFF, 0xFF, 0xFF, 0.45)),
        reading: ink(YELLOW),
        read: ink(color(0xFF, 0xFF, 0xFF, 0.45)),
        hold: true,
        keyword: None,
        line: Some(PLAIN),
    },
    CaptionStyle {
        key: "pill",
        name: "Pill line",
        limits: limits(4, 1),
        unread: PLAIN,
        reading: WordLook {
            color: YELLOW,
            background: PILL,
            ..PLAIN
        },
        read: PLAIN,
        hold: true,
        keyword: None,
        line: Some(WordLook {
            background: PILL,
            ..PLAIN
        }),
    },
    CaptionStyle {
        key: "wave",
        name: "Wave",
        limits: limits(5, 1),
        unread: WAVING,
        reading: WordLook {
            color: color(0x3D, 0xE0, 0xFF, 1.0),
            ..WAVING
        },
        read: WAVING,
        hold: true,
        keyword: None,
        line: None,
    },
    CaptionStyle {
        key: "letters",
        name: "Letter by letter",
        limits: limits(6, 2),
        unread: ink(color(0xFF, 0xFF, 0xFF, 0.0)),
        reading: WordLook {
            enter: Some(Enter {
                alpha: 0.0,
                lift: 0.15,
                ..Enter::REST
            }),
            ..PLAIN
        },
        read: PLAIN,
        hold: true,
        keyword: None,
        line: None,
    },
    CaptionStyle {
        key: "keyword-punch",
        name: "Keyword punch",
        limits: limits(4, 2),
        unread: PLAIN,
        reading: ink(YELLOW),
        read: PLAIN,
        hold: true,
        keyword: Some(WordLook {
            color: color(0xFF, 0x3B, 0x3B, 1.0),
            scale: 1.15,
            shake: Some(WordShake {
                axis: ShakeAxis::Rotation,
                amount: 3.0,
                period_ms: 140,
            }),
            ..PLAIN
        }),
        line: None,
    },
    CaptionStyle {
        key: "jelly",
        name: "Jelly",
        limits: limits(3, 1),
        unread: PLAIN,
        reading: WordLook {
            color: color(0xFF, 0x6F, 0xC8, 1.0),
            enter: Some(Enter {
                scale: 0.6,
                ..Enter::REST
            }),
            pulse: Some(Pulse {
                amplitude: 0.06,
                period_ms: 360,
            }),
            ..PLAIN
        },
        read: PLAIN,
        hold: true,
        keyword: None,
        line: None,
    },
    CaptionStyle {
        key: "slam",
        name: "Slam",
        limits: limits(1, 1),
        unread: PLAIN,
        reading: WordLook {
            enter: Some(Enter {
                scale: 1.9,
                alpha: 0.0,
                ..Enter::REST
            }),
            ..PLAIN
        },
        read: PLAIN,
        hold: true,
        keyword: None,
        line: None,
    },
    CaptionStyle {
        key: "drop",
        name: "Drop in",
        limits: limits(4, 1),
        unread: PLAIN,
        reading: WordLook {
            color: color(0xB6, 0xFF, 0x3B, 1.0),
            enter: Some(Enter {
                lift: 0.4,
                alpha: 0.4,
                ..Enter::REST
            }),
            ..PLAIN
        },
        read: PLAIN,
        hold: true,
        keyword: None,
        line: None,
    },
    CaptionStyle {
        key: "focus",
        name: "Focus",
        limits: limits(5, 2),
        unread: ink(color(0xFF, 0xFF, 0xFF, 0.35)),
        reading: PLAIN,
        read: ink(color(0xFF, 0xFF, 0xFF, 0.35)),
        hold: true,
        keyword: None,
        line: None,
    },
    CaptionStyle {
        key: "new-word",
        name: "New word",
        limits: limits(6, 2),
        unread: ink(color(0xFF, 0xFF, 0xFF, 0.0)),
        reading: ink(ORANGE),
        read: PLAIN,
        hold: true,
        keyword: None,
        line: None,
    },
];

/// The style stored as `key`, if it is one.
#[must_use]
pub fn caption_style(key: &str) -> Option<&'static CaptionStyle> {
    CAPTION_STYLES.iter().find(|style| style.key == key)
}

/// How a Plain caption, or one in a style Cutlass does not know, pages:
/// as Classic does, so a long caption shows the page being spoken and
/// moves on, instead of every word at once.
pub const PLAIN_LIMITS: PageLimits = limits(6, 2);

/// How caption style `key` pages its words; Plain and unknown styles page
/// by [`PLAIN_LIMITS`].
#[must_use]
pub fn caption_limits(key: &str) -> PageLimits {
    caption_style(key).map_or(PLAIN_LIMITS, |style| style.limits)
}

impl CaptionStyle {
    /// The curves [`crate::sample_caption`] reads, for a caption drawn at
    /// `font_size` pixels: one held value each.
    #[must_use]
    pub fn styles(&self, font_size: f64) -> RangeStyles {
        self.styles_in(font_size, None)
    }

    /// The colour the style marks its words in, as red, green and blue:
    /// the first box or ink among its looks that is a hue of its own
    /// rather than a white, a grey or a black. `None` for a style that
    /// marks by size, place or opacity alone.
    #[must_use]
    pub fn accent(&self) -> Option<[f64; 3]> {
        let keyword = self.keyword.unwrap_or(self.reading);
        let line = self.line.unwrap_or(PLAIN);
        [
            self.reading.background,
            self.reading.color,
            keyword.color,
            keyword.background,
            line.background,
            line.color,
            self.read.color,
            self.unread.color,
        ]
        .into_iter()
        .find(|color| hued(*color))
        .map(|[red, green, blue, _]| [red, green, blue])
    }

    /// [`Self::styles`] with the style's [`Self::accent`] drawn as `accent`
    /// wherever a look uses it, each use keeping its own opacity. A style
    /// with no accent, or no `accent` given, is drawn as it is.
    #[must_use]
    pub fn styles_in(&self, font_size: f64, accent: Option<[f64; 3]>) -> RangeStyles {
        let swap = self.accent().zip(accent);
        let look = |look: WordLook| match swap {
            Some((from, to)) => WordLook {
                color: recolored(look.color, from, to),
                background: recolored(look.background, from, to),
                ..look
            },
            None => look,
        };
        let keyword = self.keyword.unwrap_or(self.reading);
        RangeStyles {
            unread: curves(look(self.unread), font_size),
            reading: curves(look(self.reading), font_size),
            read: curves(look(self.read), font_size),
            keyword: curves(look(keyword), font_size),
            line: self.line.map(|line| curves(look(line), font_size)),
        }
    }
}

/// How far apart a colour's channels must be for it to be a hue.
const HUE_SPREAD: f64 = 0.15;

/// Whether `color` shows and is a hue of its own, not a white, grey or
/// black.
fn hued([red, green, blue, alpha]: [f64; 4]) -> bool {
    let most = red.max(green).max(blue);
    let least = red.min(green).min(blue);
    alpha > 0.0 && most - least > HUE_SPREAD
}

/// `color` as `to` when it is `from`, keeping its own opacity.
fn recolored(color: [f64; 4], from: [f64; 3], to: [f64; 3]) -> [f64; 4] {
    if color[..3] == from {
        [to[0], to[1], to[2], color[3]]
    } else {
        color
    }
}

fn held(value: f64) -> Channel {
    Channel {
        keys: vec![Key { millis: 0, value }],
    }
}

/// How long a sized word takes to grow to its size, in milliseconds.
pub const GROW_MS: i64 = 120;

/// From its own size to `scale` over [`GROW_MS`], then held.
fn grow(scale: f64) -> Channel {
    Channel {
        keys: vec![
            Key {
                millis: 0,
                value: 1.0,
            },
            Key {
                millis: GROW_MS,
                value: scale,
            },
        ],
    }
}

/// From `from` to `to` over [`GROW_MS`], then held.
fn settle(from: f64, to: f64) -> Channel {
    Channel {
        keys: vec![
            Key {
                millis: 0,
                value: from,
            },
            Key {
                millis: GROW_MS,
                value: to,
            },
        ],
    }
}

fn curves(look: WordLook, font_size: f64) -> StyleCurves {
    let mut curves = StyleCurves::identity();
    if look.color != PLAIN.color {
        curves.color = look.color.map(held);
    }
    if look.background[3] > 0.0 {
        curves.background = look.background.map(held);
    }
    if let Some(enter) = look.enter {
        // Every part of the pose settles from where it enters.
        curves.from_word_start = true;
        curves.scale_x = settle(enter.scale, look.scale);
        curves.scale_y = settle(enter.scale, look.scale);
        curves.rotation = settle(enter.turn, look.turn);
        curves.position_y = settle(-enter.lift * font_size, -look.lift * font_size);
        if enter.alpha != 1.0 {
            curves.color = look.color.map(held);
            curves.color[3] = settle(look.color[3] * enter.alpha, look.color[3]);
        }
    } else {
        if look.scale != 1.0 {
            // A sized word grows to its size as it starts.
            curves.scale_x = grow(look.scale);
            curves.scale_y = grow(look.scale);
            curves.from_word_start = true;
        }
        if look.lift != 0.0 {
            curves.position_y = held(-look.lift * font_size);
        }
        if look.turn != 0.0 {
            curves.rotation = held(look.turn);
        }
    }
    curves.shake = look.shake.map(|shake| Shake {
        axis: shake.axis,
        amplitude: match shake.axis {
            ShakeAxis::PositionX | ShakeAxis::PositionY => shake.amount * font_size,
            ShakeAxis::Rotation => shake.amount,
        },
        period_ms: shake.period_ms,
    });
    curves.pulse = look.pulse;
    curves.wave = look.wave.map(|wave| Wave {
        amplitude: wave.lift * font_size,
        period_ms: wave.period_ms,
        spacing_ms: wave.spacing_ms,
    });
    curves
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_style_has_its_own_key_and_paging() {
        let keys: std::collections::HashSet<_> =
            CAPTION_STYLES.iter().map(|style| style.key).collect();
        assert_eq!(keys.len(), CAPTION_STYLES.len());
        assert!(
            CAPTION_STYLES
                .iter()
                .all(|style| style.limits.words_per_line > 0)
        );
        assert_eq!(caption_style("pop").map(|style| style.name), Some("Pop"));
        assert_eq!(caption_style("loud"), None);
        // The model knows them by the same keys, so an edit can check one.
        assert_eq!(
            CAPTION_STYLES.map(|style| style.key),
            cutlass_model::CAPTION_STYLE_KEYS
        );
    }

    #[test]
    fn a_keyword_takes_its_own_look_or_the_spoken_one() {
        let karaoke = caption_style("karaoke").unwrap();
        assert_eq!(karaoke.styles(64.0).keyword, karaoke.styles(64.0).reading);
        let marked = CaptionStyle {
            keyword: Some(WordLook {
                color: color(0xFF, 0x00, 0x00, 1.0),
                scale: 1.4,
                ..PLAIN
            }),
            ..*karaoke
        };
        let keyword = marked.styles(64.0).keyword.sample(GROW_MS).unwrap();
        assert_eq!(keyword.color.green, 0.0);
        assert_eq!(keyword.scale_x, 1.4);
        // The spoken look is left as it was.
        assert_eq!(marked.styles(64.0).reading, karaoke.styles(64.0).reading);
    }

    #[test]
    fn a_shaken_word_moves_by_ems_and_a_pulsed_one_throbs() {
        let shaken = WordLook {
            shake: Some(WordShake {
                axis: ShakeAxis::PositionX,
                amount: 0.05,
                period_ms: 80,
            }),
            pulse: Some(Pulse {
                amplitude: 0.1,
                period_ms: 400,
            }),
            ..PLAIN
        };
        let curves = curves(shaken, 100.0);
        assert!((curves.sample(10).unwrap().position_x - 5.0).abs() < 1e-9);
        assert!((curves.sample(50).unwrap().position_x + 5.0).abs() < 1e-9);
        assert!((curves.sample(200).unwrap().scale_x - 1.1).abs() < 1e-9);
        // A plain look neither shakes nor pulses.
        let plain = super::curves(PLAIN, 100.0);
        assert_eq!(plain.shake, None);
        assert_eq!(plain.pulse, None);
    }

    #[test]
    fn a_word_enters_from_its_pose_and_settles_to_its_look() {
        let tilt = WordLook {
            turn: 0.0,
            scale: 1.1,
            enter: Some(Enter {
                turn: -8.0,
                lift: 0.5,
                alpha: 0.0,
                ..Enter::REST
            }),
            ..PLAIN
        };
        let curves = curves(tilt, 100.0);
        assert!(curves.from_word_start);
        let start = curves.sample(0).unwrap();
        assert_eq!(start.rotation, -8.0);
        assert_eq!(start.position_y, -50.0);
        assert_eq!(start.color.alpha, 0.0);
        assert_eq!(start.scale_x, 1.0);
        let half = curves.sample(GROW_MS / 2).unwrap();
        assert!(half.rotation > -8.0 && half.rotation < 0.0);
        let settled = curves.sample(GROW_MS * 3).unwrap();
        assert_eq!(settled.rotation, 0.0);
        assert_eq!(settled.position_y, 0.0);
        assert_eq!(settled.color.alpha, 1.0);
        assert_eq!(settled.scale_x, 1.1);
        // Without an entrance a turn is held from the start.
        let held = super::curves(WordLook { turn: 6.0, ..PLAIN }, 100.0);
        assert!(!held.from_word_start);
        assert_eq!(held.sample(-500).unwrap().rotation, 6.0);
    }

    #[test]
    fn a_sized_word_grows_in_from_its_start() {
        let pop = caption_style("pop").unwrap().styles(64.0);
        assert!(pop.reading.from_word_start);
        assert_eq!(pop.reading.sample(-10).unwrap().scale_x, 1.0);
        let half = pop.reading.sample(GROW_MS / 2).unwrap().scale_x;
        assert!(half > 1.0 && half < 1.25, "{half}");
        assert_eq!(pop.reading.sample(GROW_MS).unwrap().scale_x, 1.25);
        // Held looks keep the caption's clock.
        let karaoke = caption_style("karaoke").unwrap().styles(64.0);
        assert!(!karaoke.reading.from_word_start);
    }

    #[test]
    fn a_style_samples_to_its_looks_and_plain_stays_identity() {
        let pop = caption_style("pop").unwrap().styles(64.0);
        let reading = pop.reading.sample(1_234).unwrap();
        assert_eq!(reading.scale_x, 1.25);
        assert!((reading.color.green - f64::from(0xE1_u8) / 255.0).abs() < 1e-9);
        let unread = pop.unread.sample(0).unwrap();
        assert_eq!(unread, crate::SampledStyle::identity());
        let rise = caption_style("rise").unwrap().styles(100.0);
        assert!((rise.reading.sample(5).unwrap().position_y + 15.0).abs() < 1e-9);
        let highlight = caption_style("highlight").unwrap().styles(64.0);
        assert_eq!(highlight.reading.sample(0).unwrap().background.alpha, 1.0);
    }

    #[test]
    fn a_style_names_the_colour_it_marks_words_in() {
        let rgb = |color: [f64; 4]| Some([color[0], color[1], color[2]]);
        // An ink, a box behind the word, and a new word's colour.
        assert_eq!(caption_style("karaoke").unwrap().accent(), rgb(YELLOW));
        assert_eq!(caption_style("highlight").unwrap().accent(), rgb(YELLOW));
        assert_eq!(caption_style("new-word").unwrap().accent(), rgb(ORANGE));
        // The spoken colour comes before a keyword's own.
        assert_eq!(
            caption_style("keyword-punch").unwrap().accent(),
            rgb(YELLOW)
        );
        // A near-black box is not a hue, so the ink over it is the accent.
        assert_eq!(caption_style("pill").unwrap().accent(), rgb(YELLOW));
        // Size and opacity alone are no accent.
        for plain in ["classic", "word-by-word", "focus"] {
            assert_eq!(caption_style(plain).unwrap().accent(), None, "{plain}");
        }
    }

    #[test]
    fn an_accent_replaces_the_styles_own_and_nothing_else() {
        let green = [0.0, 1.0, 0.0];
        let is_green = |color: crate::Rgba| (color.red, color.green, color.blue) == (0.0, 1.0, 0.0);

        // An ink: the spoken and the read word both take it.
        let karaoke = caption_style("karaoke").unwrap();
        let tinted = karaoke.styles_in(64.0, Some(green));
        assert!(is_green(tinted.reading.sample(0).unwrap().color));
        assert!(is_green(tinted.read.sample(0).unwrap().color));
        assert_eq!(tinted.unread, karaoke.styles(64.0).unread);

        // A box: the box takes it, the dark ink over it stays.
        let highlight = caption_style("highlight").unwrap();
        let own = highlight.styles(64.0).reading.sample(0).unwrap();
        let boxed = highlight
            .styles_in(64.0, Some(green))
            .reading
            .sample(0)
            .unwrap();
        assert!(is_green(boxed.background));
        assert_eq!(boxed.background.alpha, own.background.alpha);
        assert_eq!(boxed.color, own.color);

        // A keyword's own colour is not the accent, so it stays.
        let punch = caption_style("keyword-punch").unwrap();
        let tinted = punch.styles_in(64.0, Some(green));
        assert!(is_green(tinted.reading.sample(0).unwrap().color));
        assert_eq!(tinted.keyword, punch.styles(64.0).keyword);

        // A use of the accent keeps its own opacity.
        let faint = CaptionStyle {
            read: ink([YELLOW[0], YELLOW[1], YELLOW[2], 0.4]),
            ..*karaoke
        };
        let read = faint.styles_in(64.0, Some(green)).read.sample(0).unwrap();
        assert!(is_green(read.color));
        assert_eq!(read.color.alpha, 0.4);

        // No accent given, or a style with none, draws as it did.
        assert_eq!(karaoke.styles_in(64.0, None), karaoke.styles(64.0));
        let classic = caption_style("classic").unwrap();
        assert_eq!(classic.styles_in(64.0, Some(green)), classic.styles(64.0));
    }

    #[test]
    fn a_new_word_arrives_coloured_and_settles_to_the_captions_own() {
        let style = caption_style("new-word").unwrap();
        assert!(style.hold);
        let looks = style.styles(64.0);
        // A word not yet said is not drawn.
        assert_eq!(looks.unread.sample(0).unwrap().color.alpha, 0.0);
        // The word being said is orange, at its own size and place.
        let reading = looks.reading.sample(0).unwrap();
        assert_eq!(reading.color.alpha, 1.0);
        assert_eq!(reading.color.red, 1.0);
        assert!((reading.color.green - f64::from(0x8A_u8) / 255.0).abs() < 1e-9);
        assert!((reading.color.blue - f64::from(0x3D_u8) / 255.0).abs() < 1e-9);
        assert_eq!(reading.scale_x, 1.0);
        assert!(!looks.reading.from_word_start);
        // A word already said takes the caption's own colour.
        assert_eq!(
            looks.read.sample(0).unwrap(),
            crate::SampledStyle::identity()
        );
    }
}
