//! Template clips for the phones: the clip with its places, words and
//! music, and the edits that fill them. Rust builds every edit.

use std::path::PathBuf;

use cutlass_ffi::{PhoneTemplateMark, SegmentId, SlotTakes};

use crate::{Editor, EditorError};

/// What a place of a template takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum SlotKind {
    Either,
    Video,
    Photo,
    Sticker,
}

/// How a clip is marked for its project's template.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum TemplateMarkKind {
    None,
    Slot,
    Text,
    Music,
}

/// One place of a template clip a person fills.
#[derive(Clone, Debug, uniffi::Record)]
pub struct TemplatePlace {
    pub slot_id: String,
    /// How many slots this place fills together.
    pub slots: u32,
    pub takes: SlotKind,
    pub filled: bool,
    /// How long it plays, in microseconds.
    pub length_us: i64,
    /// The file in it now, for its thumbnail; nil when it is missing.
    pub file: Option<String>,
    /// The time in that file of the frame that stands for it.
    pub poster_us: i64,
    /// Whether its video plays its sound; nil for a still or sticker.
    pub sound: Option<bool>,
}

/// One editable text of a template clip.
#[derive(Clone, Debug, uniffi::Record)]
pub struct TemplateWords {
    pub text_id: String,
    pub words: String,
}

/// A template clip, as the editor shows it.
#[derive(Clone, Debug, uniffi::Record)]
pub struct TemplateView {
    pub clip_id: String,
    pub name: String,
    pub badge: String,
    pub places: Vec<TemplatePlace>,
    pub unfilled: u32,
    pub texts: Vec<TemplateWords>,
    /// Whether it has music a person may swap.
    pub has_music: bool,
    pub music_volume: f64,
    /// Whether places may be added and taken out.
    pub flexible: bool,
}

pub(crate) const fn kind(takes: SlotTakes) -> SlotKind {
    match takes {
        SlotTakes::Either => SlotKind::Either,
        SlotTakes::Video => SlotKind::Video,
        SlotTakes::Photo => SlotKind::Photo,
        SlotTakes::Sticker => SlotKind::Sticker,
    }
}

#[uniffi::export]
impl Editor {
    /// The clip as a template; nil for any other clip.
    pub fn template_view(&self, clip_id: String) -> Result<Option<TemplateView>, EditorError> {
        self.run(move |host| {
            let clip = SegmentId::new(clip_id);
            let view = host.template_view(&clip)?;
            Some(TemplateView {
                clip_id: clip.as_str().to_owned(),
                name: view.name,
                badge: host.template_badge(&clip).unwrap_or_default(),
                places: view
                    .slots
                    .into_iter()
                    .map(|place| TemplatePlace {
                        slot_id: place.slot.segment_id.as_str().to_owned(),
                        slots: u32::try_from(place.slots).unwrap_or(u32::MAX),
                        takes: kind(place.slot.takes),
                        filled: place.slot.filled,
                        length_us: place.slot.length.0,
                        file: place.file.map(|file| file.display().to_string()),
                        poster_us: place.poster_at.0,
                        sound: place.sound,
                    })
                    .collect(),
                unfilled: u32::try_from(view.unfilled).unwrap_or(u32::MAX),
                texts: view
                    .texts
                    .into_iter()
                    .map(|text| TemplateWords {
                        text_id: text.segment_id.as_str().to_owned(),
                        words: text.words,
                    })
                    .collect(),
                has_music: view.music.is_some(),
                music_volume: view.music.map_or(1.0, |(_, volume)| volume),
                flexible: view.flexible,
            })
        })
    }

    /// The picture of the place `slot_id`, `side` pixels on its long
    /// side; nil when its file cannot be read.
    pub fn template_poster(
        &self,
        clip_id: String,
        slot_id: String,
        side: u32,
    ) -> Result<Option<crate::Frame>, EditorError> {
        self.run(move |host| {
            host.template_poster(&SegmentId::new(clip_id), &SegmentId::new(slot_id), side)
                .map(|picture| crate::Frame {
                    width: picture.width,
                    height: picture.height,
                    rgba: picture.rgba,
                })
        })
    }

    /// How the clip is marked for its project's template.
    pub fn template_mark(&self, clip_id: String) -> Result<TemplateMarkKind, EditorError> {
        self.run(
            move |host| match host.template_mark(&SegmentId::new(clip_id)) {
                PhoneTemplateMark::None => TemplateMarkKind::None,
                PhoneTemplateMark::Slot => TemplateMarkKind::Slot,
                PhoneTemplateMark::Text => TemplateMarkKind::Text,
                PhoneTemplateMark::Music => TemplateMarkKind::Music,
            },
        )
    }

    /// Mark the clip for its project's template, or take the mark off.
    pub fn set_template_mark(
        &self,
        clip_id: String,
        mark: TemplateMarkKind,
    ) -> Result<(), EditorError> {
        let mark = match mark {
            TemplateMarkKind::None => PhoneTemplateMark::None,
            TemplateMarkKind::Slot => PhoneTemplateMark::Slot,
            TemplateMarkKind::Text => PhoneTemplateMark::Text,
            TemplateMarkKind::Music => PhoneTemplateMark::Music,
        };
        self.edit(move |host| host.set_template_mark(&SegmentId::new(clip_id), mark))
    }

    /// Put the photo or video at `path` in the place `slot_id`.
    pub fn fill_template_slot(
        &self,
        clip_id: String,
        slot_id: String,
        path: String,
    ) -> Result<(), EditorError> {
        self.edit(move |host| {
            host.fill_template_slot(
                &SegmentId::new(clip_id),
                &SegmentId::new(slot_id),
                &PathBuf::from(path),
            )
        })
    }

    /// Give the text `text_id` new words.
    pub fn set_template_text(
        &self,
        clip_id: String,
        text_id: String,
        words: String,
    ) -> Result<(), EditorError> {
        self.edit(move |host| {
            host.set_template_text(&SegmentId::new(clip_id), &SegmentId::new(text_id), &words)
        })
    }

    /// Play the sound at `path` in place of the template's music.
    pub fn set_template_music(&self, clip_id: String, path: String) -> Result<(), EditorError> {
        self.edit(move |host| {
            host.set_template_music(&SegmentId::new(clip_id), &PathBuf::from(path))
        })
    }

    /// How loud the template's music plays; 1 is as the author left it.
    pub fn set_template_music_volume(
        &self,
        clip_id: String,
        volume: f64,
    ) -> Result<(), EditorError> {
        self.edit(move |host| host.set_template_music_volume(&SegmentId::new(clip_id), volume))
    }

    /// Turn the sound of the place `slot_id` on or off.
    pub fn set_slot_sound(
        &self,
        clip_id: String,
        slot_id: String,
        on: bool,
    ) -> Result<(), EditorError> {
        self.edit(move |host| {
            host.set_slot_sound(&SegmentId::new(clip_id), &SegmentId::new(slot_id), on)
        })
    }

    /// Add one more place after `slot_id`, when the template allows it.
    pub fn add_template_place(&self, clip_id: String, slot_id: String) -> Result<(), EditorError> {
        self.edit(move |host| {
            host.add_template_place(&SegmentId::new(clip_id), &SegmentId::new(slot_id))
        })
    }

    /// Take the place `slot_id` out, when the template allows it.
    pub fn remove_template_place(
        &self,
        clip_id: String,
        slot_id: String,
    ) -> Result<(), EditorError> {
        self.edit(move |host| {
            host.remove_template_place(&SegmentId::new(clip_id), &SegmentId::new(slot_id))
        })
    }
}
