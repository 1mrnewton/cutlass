//! A used template on the result screen: each clip on its own, its words
//! and its music, and the edits made to one clip there.

use cutlass_ffi::{Micros, SegmentId};

use crate::template::{SlotKind, kind};
use crate::{Editor, EditorError};

/// The part of its video a clip plays, which can slide along the video.
#[derive(Clone, Debug, uniffi::Record)]
pub struct ResultTrim {
    pub start_us: i64,
    pub length_us: i64,
    /// How long the whole video is.
    pub media_us: i64,
}

/// One clip of the template.
#[derive(Clone, Debug, uniffi::Record)]
pub struct ResultClip {
    pub slot_id: String,
    pub takes: SlotKind,
    /// The person's own media is in it, not the sample.
    pub filled: bool,
    /// Linked clips share a number, from 0; nil for a clip alone.
    pub link: Option<u32>,
    /// The other clips linked to it, by their place from 0.
    pub linked: Vec<u32>,
    /// Ask about the linked clips before replacing this one: one of them
    /// holds the person's own media. Otherwise they take the new one too.
    pub asks: bool,
    /// Where it starts in the project.
    pub start_us: i64,
    /// The seconds it plays, as its tile says them, such as `3.9s`.
    pub length: String,
    /// How much of a video it plays; one shorter than this does not fit.
    pub needs_us: i64,
    pub file: Option<String>,
    /// How loud its video plays; nil for a still.
    pub volume: Option<f64>,
    /// Nil for a still, or a video with nothing more to show.
    pub trim: Option<ResultTrim>,
}

/// One text of the template a person may change.
#[derive(Clone, Debug, uniffi::Record)]
pub struct ResultWords {
    pub text_id: String,
    pub words: String,
    /// The middle of it in the project, where it shows in full.
    pub middle_us: i64,
}

/// The music of the template a person may swap.
#[derive(Clone, Debug, uniffi::Record)]
pub struct ResultMusic {
    pub name: String,
    pub volume: f64,
}

/// A template clip as the result screen shows it.
#[derive(Clone, Debug, uniffi::Record)]
pub struct TemplateResult {
    /// In fill order, the order the picker's places have.
    pub clips: Vec<ResultClip>,
    pub texts: Vec<ResultWords>,
    pub music: Option<ResultMusic>,
    /// Clips may be added and taken out.
    pub flexible: bool,
}

fn number(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

fn shown(clip: cutlass_ffi::ResultClip) -> ResultClip {
    ResultClip {
        slot_id: clip.slot.as_str().to_owned(),
        takes: kind(clip.takes),
        filled: clip.filled,
        link: clip.link.map(number),
        linked: clip.linked.into_iter().map(number).collect(),
        asks: clip.asks,
        start_us: clip.start.0,
        length: cutlass_ffi::place_length(clip.length),
        needs_us: clip.needs.0,
        file: clip.file.map(|file| file.display().to_string()),
        volume: clip.volume,
        trim: clip.trim.map(|trim| ResultTrim {
            start_us: trim.start.0,
            length_us: trim.length.0,
            media_us: trim.media.0,
        }),
    }
}

/// A length as a template's tiles say it, such as `3.9s`, rounded up.
#[uniffi::export]
#[must_use]
pub fn place_length(length_us: i64) -> String {
    cutlass_ffi::place_length(Micros(length_us))
}

#[uniffi::export]
impl Editor {
    /// The person went on from the template to the timeline: the project
    /// opens there from now on. Not an undo step.
    pub fn set_on_timeline(&self) -> Result<(), EditorError> {
        self.edit(|host| host.set_on_timeline())
    }

    /// The template clip as the result screen shows it; nil for any other
    /// clip.
    pub fn template_result(&self, clip_id: String) -> Result<Option<TemplateResult>, EditorError> {
        self.run(move |host| {
            let result = host.template_result(&SegmentId::new(clip_id))?;
            Some(TemplateResult {
                clips: result.clips.into_iter().map(shown).collect(),
                texts: result
                    .texts
                    .into_iter()
                    .map(|text| ResultWords {
                        text_id: text.text.as_str().to_owned(),
                        words: text.words,
                        middle_us: text.middle.0,
                    })
                    .collect(),
                music: result.music.map(|music| ResultMusic {
                    name: music.name,
                    volume: music.volume,
                }),
                flexible: result.flexible,
            })
        })
    }

    /// How loud the video in one clip of the template plays; 1 is as it
    /// was recorded.
    pub fn set_result_volume(
        &self,
        clip_id: String,
        slot_id: String,
        volume: f64,
    ) -> Result<(), EditorError> {
        self.edit(move |host| {
            host.set_result_volume(&SegmentId::new(clip_id), &SegmentId::new(slot_id), volume)
        })
    }

    /// Play the video in one clip of the template from `start_us` of it.
    pub fn trim_result(
        &self,
        clip_id: String,
        slot_id: String,
        start_us: i64,
    ) -> Result<(), EditorError> {
        self.edit(move |host| {
            host.trim_result(
                &SegmentId::new(clip_id),
                &SegmentId::new(slot_id),
                Micros(start_us),
            )
        })
    }
}
