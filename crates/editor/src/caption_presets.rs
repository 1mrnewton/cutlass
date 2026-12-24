//! Caption presets every shell offers: a caption style, the caption
//! animation that plays in the loop slot, a letter stagger, and the base
//! look of the words: their face, ink, outline, shadow and glow, and
//! sometimes their letter case. A keyword is drawn in the style's keyword
//! look.
//!
//! A preset is the app's own; the reference editor's presets are
//! downloaded packages. Picking one records it on the caption as its
//! `caption_template_info`.

use cutlass_model::{ANIMATION_PRESETS, AnimType, Draft, MaterialId, Micros, SegmentId};
use cutlass_session::Request;

use crate::LetterCase;
use crate::caption_list::{caption_case_requests, caption_rows, main_caption_lane};

/// One caption preset.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CaptionPreset {
    /// Stored as the caption's preset resource id.
    pub id: &'static str,
    pub name: &'static str,
    /// A key of [`cutlass_model::CAPTION_STYLE_KEYS`].
    pub style: &'static str,
    /// The loop preset the caption animation plays, if any.
    pub animation: Option<&'static str>,
    /// Milliseconds each letter starts after the one before it.
    pub stagger_ms: i64,
    /// The words' color.
    pub color: &'static str,
    /// The outline color and width in ems; an empty color has none.
    pub outline: (&'static str, f64),
    /// The face file the words are set in; empty keeps the caption's.
    pub font: &'static str,
    /// The shadow's color, distance in hundredths of an em, angle in
    /// degrees and blur from 0 to 1; an empty color has none.
    pub shadow: (&'static str, f64, f64, f64),
    /// The glow's color, strength and range from 0 to 1; an empty color
    /// has none.
    pub glow: (&'static str, f64, f64),
    /// The groups the Presets page files it under, as
    /// [`PRESET_CATEGORIES`] names them.
    pub categories: &'static [&'static str],
    /// The letter case the words are rewritten in, each keeping its time;
    /// none leaves them as typed.
    pub case: Option<LetterCase>,
}

const NO_SHADOW: (&str, f64, f64, f64) = ("", 0.0, 0.0, 0.0);
const NO_GLOW: (&str, f64, f64) = ("", 0.0, 0.0);
/// A soft shadow under the words, down and to the right.
const SOFT_SHADOW: (&str, f64, f64, f64) = ("#000000", 6.0, -45.0, 0.8);
/// A hard shadow offset like a print.
const HARD_SHADOW: (&str, f64, f64, f64) = ("#000000", 10.0, -45.0, 0.0);

const WHITE: &str = "#FFFFFF";
const INK: &str = "#111111";
const YELLOW: &str = "#FFD400";
const PINK: &str = "#FF4FA3";
const LIME: &str = "#B6FF3B";
const CYAN: &str = "#3EE6FF";
const ORANGE: &str = "#FF8A00";

/// The groups the Presets page offers, in its order.
pub const PRESET_CATEGORIES: &[&str] = &[
    "Trending",
    "Classic",
    "Word",
    "Highlight",
    "Glow",
    "Bold",
    "Soft",
];

/// The presets, in the order the Presets page shows them.
pub const CAPTION_PRESETS: &[CaptionPreset] = &[
    CaptionPreset {
        id: "cutlass-caption-clean",
        name: "Clean",
        style: "classic",
        animation: None,
        stagger_ms: 0,
        color: WHITE,
        outline: (INK, 0.06),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Trending", "Classic"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-karaoke",
        name: "Sing along",
        style: "karaoke",
        animation: None,
        stagger_ms: 0,
        color: WHITE,
        outline: (INK, 0.08),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Trending", "Highlight"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-marker",
        name: "Marker",
        style: "highlight",
        animation: None,
        stagger_ms: 0,
        color: WHITE,
        outline: ("", 0.0),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Highlight"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-pop",
        name: "Pop up",
        style: "pop",
        animation: Some("cutlass-anim-loop-pulse"),
        stagger_ms: 30,
        color: WHITE,
        outline: (INK, 0.1),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Trending", "Bold"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-reveal",
        name: "Reveal",
        style: "word-by-word",
        animation: None,
        stagger_ms: 40,
        color: WHITE,
        outline: (INK, 0.06),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Word"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-neon",
        name: "Neon float",
        style: "neon",
        animation: Some("cutlass-anim-loop-float"),
        stagger_ms: 0,
        color: WHITE,
        outline: ("", 0.0),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Glow"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-punch",
        name: "Punch",
        style: "bold-box",
        animation: Some("cutlass-anim-loop-shake"),
        stagger_ms: 0,
        color: WHITE,
        outline: (INK, 0.08),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Bold"],
        case: Some(LetterCase::Upper),
    },
    CaptionPreset {
        id: "cutlass-caption-glide",
        name: "Glide",
        style: "rise",
        animation: Some("cutlass-anim-loop-breathe"),
        stagger_ms: 60,
        color: WHITE,
        outline: (INK, 0.06),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Soft"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-sunny",
        name: "Sunny",
        style: "classic",
        animation: None,
        stagger_ms: 0,
        color: YELLOW,
        outline: (INK, 0.08),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Trending", "Classic"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-subtitle",
        name: "Subtitle",
        style: "classic",
        animation: None,
        stagger_ms: 0,
        color: WHITE,
        outline: ("", 0.0),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Classic", "Soft"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-headline",
        name: "Headline",
        style: "one-word",
        animation: Some("cutlass-anim-loop-pulse"),
        stagger_ms: 0,
        color: WHITE,
        outline: (INK, 0.12),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Word", "Bold"],
        case: Some(LetterCase::Upper),
    },
    CaptionPreset {
        id: "cutlass-caption-spotlight",
        name: "Spotlight",
        style: "one-word",
        animation: None,
        stagger_ms: 0,
        color: YELLOW,
        outline: (INK, 0.1),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Trending", "Word"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-typewriter",
        name: "Typewriter",
        style: "word-by-word",
        animation: None,
        stagger_ms: 80,
        color: WHITE,
        outline: ("", 0.0),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Word", "Soft"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-duet",
        name: "Duet",
        style: "karaoke",
        animation: None,
        stagger_ms: 0,
        color: PINK,
        outline: (INK, 0.08),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Highlight"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-chorus",
        name: "Chorus",
        style: "karaoke",
        animation: Some("cutlass-anim-loop-breathe"),
        stagger_ms: 0,
        color: LIME,
        outline: (INK, 0.08),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Highlight"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-ink-marker",
        name: "Ink marker",
        style: "highlight",
        animation: None,
        stagger_ms: 0,
        color: INK,
        outline: ("", 0.0),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Highlight", "Classic"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-night-glow",
        name: "Night glow",
        style: "neon",
        animation: None,
        stagger_ms: 0,
        color: CYAN,
        outline: ("", 0.0),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Trending", "Glow"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-flicker",
        name: "Flicker",
        style: "neon",
        animation: Some("cutlass-anim-loop-flicker"),
        stagger_ms: 0,
        color: PINK,
        outline: ("", 0.0),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Glow"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-bounce",
        name: "Bounce",
        style: "pop",
        animation: Some("cutlass-anim-loop-float"),
        stagger_ms: 40,
        color: YELLOW,
        outline: (INK, 0.1),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Bold"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-block",
        name: "Block",
        style: "bold-box",
        animation: None,
        stagger_ms: 0,
        color: WHITE,
        outline: (INK, 0.06),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Bold", "Classic"],
        case: Some(LetterCase::Upper),
    },
    CaptionPreset {
        id: "cutlass-caption-drift",
        name: "Drift",
        style: "fade",
        animation: Some("cutlass-anim-loop-float"),
        stagger_ms: 30,
        color: WHITE,
        outline: ("", 0.0),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Soft"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-whisper",
        name: "Whisper",
        style: "fade",
        animation: None,
        stagger_ms: 0,
        color: WHITE,
        outline: (INK, 0.04),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Soft"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-lift",
        name: "Lift",
        style: "rise",
        animation: None,
        stagger_ms: 40,
        color: YELLOW,
        outline: (INK, 0.08),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Word"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-swing",
        name: "Swing",
        style: "pop",
        animation: Some("cutlass-anim-loop-swing"),
        stagger_ms: 20,
        color: ORANGE,
        outline: (INK, 0.1),
        font: "",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Trending", "Bold"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-tilt-pop",
        name: "Tilt pop",
        style: "tilt",
        animation: None,
        stagger_ms: 0,
        color: WHITE,
        outline: (INK, 0.08),
        font: "Poppins-Black.ttf",
        shadow: SOFT_SHADOW,
        glow: NO_GLOW,
        categories: &["Trending", "Bold"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-sweep",
        name: "Sweep",
        style: "line-sweep",
        animation: None,
        stagger_ms: 0,
        color: WHITE,
        outline: (INK, 0.06),
        font: "Poppins-Bold.ttf",
        shadow: SOFT_SHADOW,
        glow: NO_GLOW,
        categories: &["Trending", "Highlight"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-pill",
        name: "Pill",
        style: "pill",
        animation: None,
        stagger_ms: 0,
        color: WHITE,
        outline: ("", 0.0),
        font: "Poppins-SemiBold.ttf",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Trending", "Highlight"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-night-pill",
        name: "Night pill",
        style: "pill",
        animation: None,
        stagger_ms: 0,
        color: CYAN,
        outline: ("", 0.0),
        font: "Righteous-Regular.ttf",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Highlight", "Glow"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-wave",
        name: "Wave",
        style: "wave",
        animation: None,
        stagger_ms: 0,
        color: WHITE,
        outline: (INK, 0.08),
        font: "Righteous-Regular.ttf",
        shadow: SOFT_SHADOW,
        glow: NO_GLOW,
        categories: &["Soft", "Trending"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-ocean",
        name: "Ocean",
        style: "wave",
        animation: None,
        stagger_ms: 0,
        color: WHITE,
        outline: ("", 0.0),
        font: "Poppins-Bold.ttf",
        shadow: NO_SHADOW,
        glow: (CYAN, 0.6, 0.5),
        categories: &["Glow", "Soft"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-letters",
        name: "Letters",
        style: "letters",
        animation: None,
        stagger_ms: 35,
        color: WHITE,
        outline: ("", 0.0),
        font: "Poppins-SemiBold.ttf",
        shadow: SOFT_SHADOW,
        glow: NO_GLOW,
        categories: &["Word", "Soft"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-marker-type",
        name: "Marker type",
        style: "letters",
        animation: None,
        stagger_ms: 50,
        color: YELLOW,
        outline: (INK, 0.06),
        font: "PermanentMarker-Regular.ttf",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Word"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-keyword-punch",
        name: "Keyword punch",
        style: "keyword-punch",
        animation: None,
        stagger_ms: 0,
        color: WHITE,
        outline: (INK, 0.1),
        font: "Anton-Regular.ttf",
        shadow: HARD_SHADOW,
        glow: NO_GLOW,
        categories: &["Trending", "Bold"],
        case: Some(LetterCase::Upper),
    },
    CaptionPreset {
        id: "cutlass-caption-jelly",
        name: "Jelly",
        style: "jelly",
        animation: None,
        stagger_ms: 0,
        color: WHITE,
        outline: (INK, 0.1),
        font: "Bangers-Regular.ttf",
        shadow: NO_SHADOW,
        glow: NO_GLOW,
        categories: &["Bold"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-bubblegum",
        name: "Bubblegum",
        style: "jelly",
        animation: None,
        stagger_ms: 20,
        color: WHITE,
        outline: ("", 0.0),
        font: "Poppins-Black.ttf",
        shadow: NO_SHADOW,
        glow: (PINK, 0.7, 0.5),
        categories: &["Glow", "Bold"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-slam",
        name: "Slam",
        style: "slam",
        animation: None,
        stagger_ms: 0,
        color: WHITE,
        outline: (INK, 0.12),
        font: "Anton-Regular.ttf",
        shadow: HARD_SHADOW,
        glow: NO_GLOW,
        categories: &["Trending", "Word", "Bold"],
        case: Some(LetterCase::Upper),
    },
    CaptionPreset {
        id: "cutlass-caption-impact",
        name: "Impact",
        style: "slam",
        animation: None,
        stagger_ms: 0,
        color: YELLOW,
        outline: (INK, 0.1),
        font: "BebasNeue-Regular.ttf",
        shadow: SOFT_SHADOW,
        glow: NO_GLOW,
        categories: &["Word", "Bold"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-drop",
        name: "Drop",
        style: "drop",
        animation: None,
        stagger_ms: 25,
        color: WHITE,
        outline: (INK, 0.08),
        font: "Poppins-Bold.ttf",
        shadow: SOFT_SHADOW,
        glow: NO_GLOW,
        categories: &["Word", "Soft"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-focus",
        name: "Focus",
        style: "focus",
        animation: None,
        stagger_ms: 0,
        color: WHITE,
        outline: ("", 0.0),
        font: "Poppins-SemiBold.ttf",
        shadow: SOFT_SHADOW,
        glow: NO_GLOW,
        categories: &["Classic", "Soft"],
        case: None,
    },
    CaptionPreset {
        id: "cutlass-caption-cinema",
        name: "Cinema",
        style: "focus",
        animation: None,
        stagger_ms: 0,
        color: WHITE,
        outline: ("", 0.0),
        font: "AbrilFatface-Regular.ttf",
        shadow: SOFT_SHADOW,
        glow: NO_GLOW,
        categories: &["Classic"],
        case: None,
    },
];

/// The preset stored as `id`, if it is one.
#[must_use]
pub fn caption_preset(id: &str) -> Option<&'static CaptionPreset> {
    CAPTION_PRESETS.iter().find(|preset| preset.id == id)
}

/// The requests that style one caption as `preset`; a glow it lights is
/// a bloom effect named `glow_id`.
fn styled(segment_id: &SegmentId, preset: &CaptionPreset, glow_id: MaterialId) -> Vec<Request> {
    let duration = preset
        .animation
        .and_then(|id| {
            ANIMATION_PRESETS
                .iter()
                .find(|preset| preset.resource_id == id && preset.kind == AnimType::Loop)
        })
        .map_or(Micros(0), |preset| preset.duration);
    let (shadow, distance, angle, blur) = preset.shadow;
    let (glow, strength, range) = preset.glow;
    let mut requests = Vec::with_capacity(9);
    if !preset.font.is_empty() {
        requests.push(Request::SetTextFont {
            segment_id: segment_id.clone(),
            face: preset.font.to_owned(),
        });
    }
    requests.extend([
        Request::SetCaptionStyle {
            segment_id: segment_id.clone(),
            style: preset.style.to_owned(),
        },
        Request::SetCaptionStagger {
            segment_id: segment_id.clone(),
            millis: preset.stagger_ms,
        },
        Request::SetTextColor {
            segment_id: segment_id.clone(),
            color: preset.color.to_owned(),
            face: String::new(),
        },
        Request::SetTextOutline {
            segment_id: segment_id.clone(),
            color: preset.outline.0.to_owned(),
            width: preset.outline.1,
        },
        Request::SetTextShadow {
            segment_id: segment_id.clone(),
            color: shadow.to_owned(),
            distance,
            angle,
            blur,
        },
        Request::SetTextGlow {
            segment_id: segment_id.clone(),
            glow_id,
            color: glow.to_owned(),
            strength,
            range,
            rays: None,
            lean: None,
            even: None,
        },
        Request::SetAnimation {
            segment_id: segment_id.clone(),
            kind: AnimType::Caption,
            animation: preset.animation.map(str::to_owned),
            duration,
        },
        Request::SetCaptionTemplate {
            segment_id: segment_id.clone(),
            resource_id: preset.id.to_owned(),
            name: preset.name.to_owned(),
        },
    ]);
    requests
}

/// The requests that style caption `segment_id` as `preset`, as one undo
/// step. With `all` and the caption on a subtitle lane, every caption on
/// that lane takes it. Each caption's glow is a bloom effect of its own,
/// named by `glow_id`.
#[must_use]
pub fn caption_preset_requests(
    draft: &Draft,
    segment_id: &SegmentId,
    preset: &CaptionPreset,
    all: bool,
    glow_id: &mut dyn FnMut() -> MaterialId,
) -> Vec<Request> {
    let clips: Vec<SegmentId> = if all && main_caption_lane(draft, segment_id).is_some() {
        caption_rows(draft, segment_id)
            .into_iter()
            .map(|row| row.segment_id)
            .collect()
    } else {
        vec![segment_id.clone()]
    };
    let mut requests = Vec::new();
    for clip in &clips {
        requests.extend(styled(clip, preset, glow_id()));
        if let Some(case) = preset.case {
            // A caption with no timed words has nothing to rewrite.
            requests.extend(caption_case_requests(draft, clip, case, false).unwrap_or_default());
        }
    }
    requests
}

/// The requests that take caption `segment_id`'s preset off: the plain
/// style, no stagger and no caption animation, and the look a new caption
/// has, white letters with no outline, shadow or glow. The face and the
/// words stay. With `all` and the caption on a subtitle lane, every
/// caption on that lane is plain again.
#[must_use]
pub fn plain_caption_requests(draft: &Draft, segment_id: &SegmentId, all: bool) -> Vec<Request> {
    let clips: Vec<SegmentId> = if all && main_caption_lane(draft, segment_id).is_some() {
        caption_rows(draft, segment_id)
            .into_iter()
            .map(|row| row.segment_id)
            .collect()
    } else {
        vec![segment_id.clone()]
    };
    clips
        .into_iter()
        .flat_map(|clip| {
            [
                Request::SetCaptionStyle {
                    segment_id: clip.clone(),
                    style: String::new(),
                },
                Request::SetCaptionStagger {
                    segment_id: clip.clone(),
                    millis: 0,
                },
                // An empty color is a new caption's own white.
                Request::SetTextColor {
                    segment_id: clip.clone(),
                    color: String::new(),
                    face: String::new(),
                },
                Request::SetTextOutline {
                    segment_id: clip.clone(),
                    color: String::new(),
                    width: 0.0,
                },
                Request::SetTextShadow {
                    segment_id: clip.clone(),
                    color: String::new(),
                    distance: 0.0,
                    angle: 0.0,
                    blur: 0.0,
                },
                Request::SetTextGlow {
                    segment_id: clip.clone(),
                    glow_id: MaterialId::new(""),
                    color: String::new(),
                    strength: 0.0,
                    range: 0.0,
                    rays: None,
                    lean: None,
                    even: None,
                },
                Request::SetAnimation {
                    segment_id: clip.clone(),
                    kind: AnimType::Caption,
                    animation: None,
                    duration: Micros(0),
                },
                Request::SetCaptionTemplate {
                    segment_id: clip,
                    resource_id: String::new(),
                    name: String::new(),
                },
            ]
        })
        .collect()
}

/// The preset caption `segment_id` was styled with, by its id.
#[must_use]
pub fn caption_preset_of(draft: &Draft, segment_id: &SegmentId) -> Option<String> {
    let segment = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == segment_id)?;
    let text = draft
        .materials
        .texts
        .iter()
        .find(|text| text.id == segment.material_id)?;
    text.caption_template_info
        .get()
        .map(|info| info.resource_id.clone())
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use cutlass_model::{CAPTION_STYLE_KEYS, TrackFlag, segment_animations};
    use cutlass_session::Session;

    use super::*;

    fn session() -> Session {
        let srt =
            "00:00:00,000 --> 00:00:02,000\none two\n\n00:00:03,000 --> 00:00:05,000\nthree\n";
        let mut ids = 0;
        let request = crate::subtitle_request(
            srt,
            crate::SubtitleFormat::Srt,
            "sample.ttf",
            &mut |p: &str| {
                ids += 1;
                format!("{p}-{ids}")
            },
        )
        .unwrap();
        let mut session = Session::open(Draft::empty("D"));
        session.apply(0, &[request]).unwrap();
        session
    }

    /// Glow ids, a new one each call.
    fn glows() -> impl FnMut() -> MaterialId {
        let mut made = 0;
        move || {
            made += 1;
            MaterialId::new(format!("glow-{made}"))
        }
    }

    fn clips(session: &Session) -> Vec<SegmentId> {
        session
            .draft()
            .tracks
            .iter()
            .find(|track| track.flag == TrackFlag::TextSubtitle)
            .unwrap()
            .segments
            .iter()
            .map(|segment| segment.id.clone())
            .collect()
    }

    #[test]
    fn every_preset_face_is_one_the_app_carries() {
        let carried: HashSet<&str> = cutlass_fonts::files().map(|(name, _)| name).collect();
        for preset in CAPTION_PRESETS
            .iter()
            .filter(|preset| !preset.font.is_empty())
        {
            // A weight of a variable face is named after an `@`.
            let file = preset.font.split('@').next().unwrap_or_default();
            assert!(carried.contains(file), "{}: {}", preset.id, preset.font);
        }
    }

    #[test]
    fn every_preset_names_a_style_and_a_loop_animation_once() {
        let mut ids = HashSet::new();
        for preset in CAPTION_PRESETS {
            assert!(ids.insert(preset.id), "{}", preset.id);
            assert!(CAPTION_STYLE_KEYS.contains(&preset.style), "{}", preset.id);
            if let Some(animation) = preset.animation {
                assert!(
                    ANIMATION_PRESETS
                        .iter()
                        .any(|p| p.resource_id == animation && p.kind == AnimType::Loop),
                    "{animation}"
                );
            }
            assert!((0..=cutlass_session::MAX_CAPTION_STAGGER_MS).contains(&preset.stagger_ms));
            assert_eq!(caption_preset(preset.id), Some(preset));
        }
        assert_eq!(caption_preset("nope"), None);
    }

    #[test]
    fn a_preset_styles_every_main_caption_in_one_step() {
        let mut session = session();
        let ids = clips(&session);
        let before = session.draft().clone();
        let pop = caption_preset("cutlass-caption-pop").unwrap();
        let requests = caption_preset_requests(session.draft(), &ids[0], pop, true, &mut glows());
        session.apply(1, &requests).unwrap();
        let draft = session.draft();
        for id in &ids {
            assert_eq!(caption_preset_of(draft, id).as_deref(), Some(pop.id));
            let segment = draft
                .tracks
                .iter()
                .flat_map(|t| &t.segments)
                .find(|s| &s.id == id)
                .unwrap();
            let text = draft
                .materials
                .texts
                .iter()
                .find(|t| t.id == segment.material_id)
                .unwrap();
            assert_eq!(text.caption_style, "pop");
            assert_eq!(text.caption_stagger_ms, 30);
            assert_eq!(text.border_color, "#111111");
            let row = segment_animations(draft, segment).unwrap();
            assert_eq!(row.animations[0].kind, "caption");
            assert_eq!(row.animations[0].resource_id, "cutlass-anim-loop-pulse");
        }
        session.undo().unwrap();
        assert_eq!(session.draft(), &before);

        // One at a time, a preset reaches its own caption only; one with
        // no animation takes a caption animation off.
        let requests = caption_preset_requests(session.draft(), &ids[0], pop, false, &mut glows());
        session.apply(session.revision(), &requests).unwrap();
        let clean = caption_preset("cutlass-caption-clean").unwrap();
        let requests =
            caption_preset_requests(session.draft(), &ids[0], clean, false, &mut glows());
        session.apply(session.revision(), &requests).unwrap();
        let draft = session.draft();
        assert_eq!(caption_preset_of(draft, &ids[0]).as_deref(), Some(clean.id));
        assert_eq!(caption_preset_of(draft, &ids[1]), None);
        assert!(draft.materials.material_animations.is_empty());
    }

    #[test]
    fn a_preset_sets_the_face_shadow_and_a_glow_of_each_captions_own() {
        let mut session = session();
        let ids = clips(&session);
        let glowing = CaptionPreset {
            font: "Anton-Regular.ttf",
            shadow: ("#000000", 6.0, -45.0, 0.3),
            glow: (CYAN, 0.6, 0.4),
            ..*caption_preset("cutlass-caption-neon").unwrap()
        };
        let requests =
            caption_preset_requests(session.draft(), &ids[0], &glowing, true, &mut glows());
        session.apply(session.revision(), &requests).unwrap();
        let text_of = |draft: &Draft, id: &SegmentId| {
            let segment = draft
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .find(|segment| &segment.id == id)
                .unwrap()
                .clone();
            let text = draft
                .materials
                .texts
                .iter()
                .find(|text| text.id == segment.material_id)
                .unwrap()
                .clone();
            (segment, text)
        };
        let mut glow_refs = HashSet::new();
        for id in &ids {
            let (segment, text) = text_of(session.draft(), id);
            assert_eq!(text.font_path, "Anton-Regular.ttf");
            assert!(text.has_shadow);
            assert_eq!(text.shadow_color, "#000000");
            let glow = crate::text_look(session.draft(), &segment)
                .unwrap()
                .glow_color;
            assert_eq!(glow.to_uppercase(), CYAN);
            glow_refs.insert(segment.extra_material_refs.clone());
        }
        assert_eq!(glow_refs.len(), ids.len(), "a glow of each caption's own");
        // A preset with none takes the shadow and glow off, and keeps the face.
        let clean = caption_preset("cutlass-caption-clean").unwrap();
        let requests = caption_preset_requests(session.draft(), &ids[0], clean, true, &mut glows());
        session.apply(session.revision(), &requests).unwrap();
        for id in &ids {
            let (segment, text) = text_of(session.draft(), id);
            assert_eq!(text.font_path, "Anton-Regular.ttf");
            assert!(!text.has_shadow);
            assert!(
                crate::text_look(session.draft(), &segment)
                    .unwrap()
                    .glow_color
                    .is_empty()
            );
        }
    }

    #[test]
    fn a_preset_with_a_case_rewrites_every_caption_and_keeps_the_times() {
        let mut session = session();
        let ids = clips(&session);
        let words = |session: &Session| -> Vec<cutlass_model::WordColumns> {
            ids.iter()
                .map(|id| {
                    let draft = session.draft();
                    let segment = draft
                        .tracks
                        .iter()
                        .flat_map(|t| &t.segments)
                        .find(|s| &s.id == id)
                        .unwrap();
                    draft
                        .materials
                        .texts
                        .iter()
                        .find(|t| t.id == segment.material_id)
                        .unwrap()
                        .words
                        .clone()
                })
                .collect()
        };
        let before = words(&session);
        let slam = caption_preset("cutlass-caption-slam").unwrap();
        assert_eq!(slam.case, Some(LetterCase::Upper));
        let requests = caption_preset_requests(session.draft(), &ids[0], slam, true, &mut glows());
        session.apply(1, &requests).unwrap();
        let after = words(&session);
        assert_eq!(after[0].text, ["ONE", "TWO"]);
        assert_eq!(after[1].text, ["THREE"]);
        for (was, now) in before.iter().zip(&after) {
            assert_eq!(was.start_time, now.start_time);
            assert_eq!(was.end_time, now.end_time);
        }
        // A preset with no case leaves the words as they are.
        let pop = caption_preset("cutlass-caption-pop").unwrap();
        let requests = caption_preset_requests(session.draft(), &ids[0], pop, true, &mut glows());
        session.apply(session.revision(), &requests).unwrap();
        assert_eq!(words(&session), after);
    }

    #[test]
    fn none_takes_the_preset_off_and_its_look_with_it() {
        let mut session = session();
        let ids = clips(&session);
        let mut glows = glows();
        // Sunny paints the letters yellow with an ink outline; Ocean lights
        // a cyan glow. None takes either look off and keeps the face.
        for id in ["cutlass-caption-sunny", "cutlass-caption-ocean"] {
            let preset = caption_preset(id).unwrap();
            let revision = session.revision();
            let requests =
                caption_preset_requests(session.draft(), &ids[0], preset, true, &mut glows);
            session.apply(revision, &requests).unwrap();
            let face = session.draft().materials.texts[0].font_path.clone();
            let revision = session.revision();
            let requests = plain_caption_requests(session.draft(), &ids[0], true);
            session.apply(revision, &requests).unwrap();
            for clip in &ids {
                assert_eq!(caption_preset_of(session.draft(), clip), None);
                let draft = session.draft();
                let segment = draft
                    .tracks
                    .iter()
                    .flat_map(|track| &track.segments)
                    .find(|segment| &segment.id == clip)
                    .unwrap();
                let text = draft
                    .materials
                    .texts
                    .iter()
                    .find(|text| text.id == segment.material_id)
                    .unwrap();
                assert!(text.caption_style.is_empty());
                assert_eq!(text.caption_stagger_ms, 0);
                assert_eq!(text.text_color, "", "{id}");
                assert_eq!(text.border_color, "", "{id}");
                assert_eq!(text.shadow_color, "", "{id}");
                assert!(
                    cutlass_model::segment_bloom(&draft.materials, segment).is_none(),
                    "{id} keeps its glow"
                );
                assert!(
                    segment_animations(draft, segment)
                        .is_none_or(|row| row.animations.iter().all(|a| a.kind != "caption"))
                );
            }
            assert_eq!(session.draft().materials.texts[0].font_path, face);
        }
    }
}
