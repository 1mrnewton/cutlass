//! The caption list for the phones: every caption on a caption's lane, a
//! line edited with its word times kept, a caption added after one, find
//! and replace, letter case, presets and "Apply to all main captions".

use cutlass_ffi::{CAPTION_PRESETS, LetterCase, PRESET_CATEGORIES, SegmentId};

use crate::{Editor, EditorError};

/// One caption as the list shows it.
#[derive(Clone, Debug, uniffi::Record)]
pub struct CaptionLine {
    pub clip_id: String,
    pub start_us: i64,
    pub duration_us: i64,
    pub text: String,
}

/// A letter case to rewrite caption words in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum CaptionCase {
    Upper,
    Lower,
    Title,
}

/// A caption preset as the Presets page lists it.
#[derive(Clone, Debug, uniffi::Record)]
pub struct CaptionPresetCard {
    pub id: String,
    pub name: String,
    /// The words' color, `#rrggbb`.
    pub color: String,
    /// The outline's color, empty for none.
    pub outline: String,
    /// The groups it is filed under.
    pub categories: Vec<String>,
}

/// The caption presets in the order the Presets page shows them.
#[uniffi::export]
pub fn caption_presets() -> Vec<CaptionPresetCard> {
    CAPTION_PRESETS
        .iter()
        .map(|preset| CaptionPresetCard {
            id: preset.id.to_owned(),
            name: preset.name.to_owned(),
            color: preset.color.to_owned(),
            outline: preset.outline.0.to_owned(),
            categories: preset
                .categories
                .iter()
                .map(|&name| name.to_owned())
                .collect(),
        })
        .collect()
}

/// The groups the Presets page offers, in its order.
#[uniffi::export]
pub fn caption_preset_categories() -> Vec<String> {
    PRESET_CATEGORIES
        .iter()
        .map(|&name| name.to_owned())
        .collect()
}

#[uniffi::export]
impl Editor {
    /// Every caption on the clip's lane, in timeline order. Empty when the
    /// clip is not a caption.
    pub fn caption_lines(&self, clip_id: String) -> Result<Vec<CaptionLine>, EditorError> {
        self.run(move |host| {
            host.caption_rows(&SegmentId::new(clip_id))
                .into_iter()
                .map(|row| CaptionLine {
                    clip_id: row.segment_id.as_str().to_owned(),
                    start_us: row.target.start.0,
                    duration_us: row.target.duration.0,
                    text: row.text,
                })
                .collect()
        })
    }

    /// Whether the clip is a caption on a subtitle lane, where "Apply to
    /// all main captions" reaches.
    pub fn is_main_caption(&self, clip_id: String) -> Result<bool, EditorError> {
        self.run(move |host| host.is_main_caption(&SegmentId::new(clip_id)))
    }

    /// Whether a caption's look and place changes reach every caption on
    /// its subtitle lane.
    pub fn all_captions(&self) -> Result<bool, EditorError> {
        self.run(|host| host.all_captions())
    }

    pub fn set_all_captions(&self, on: bool) -> Result<(), EditorError> {
        self.run(move |host| host.set_all_captions(on))
    }

    /// Make the caption say `text`, keeping the times of the words that
    /// stay. One undo step.
    pub fn set_caption_line(&self, clip_id: String, text: String) -> Result<(), EditorError> {
        self.edit(move |host| host.set_caption_line(&SegmentId::new(clip_id), &text))
    }

    /// Add a caption after this one, looking like it. Returns the new one.
    pub fn add_caption_after(&self, clip_id: String) -> Result<String, EditorError> {
        self.run(move |host| host.add_caption_after(&SegmentId::new(clip_id)))?
            .map(|id| id.as_str().to_owned())
            .map_err(EditorError::from)
    }

    /// Rewrite the caption's words in `letters`; every main caption while
    /// "Apply to all main captions" is on.
    pub fn set_caption_case(
        &self,
        clip_id: String,
        letters: CaptionCase,
    ) -> Result<(), EditorError> {
        let case = match letters {
            CaptionCase::Upper => LetterCase::Upper,
            CaptionCase::Lower => LetterCase::Lower,
            CaptionCase::Title => LetterCase::Title,
        };
        self.edit(move |host| host.set_caption_case(&SegmentId::new(clip_id), case))
    }

    /// Replace `find` with `with`, case ignored, in every caption on the
    /// clip's lane. Returns how many were replaced.
    pub fn replace_in_captions(
        &self,
        clip_id: String,
        find: String,
        with: String,
    ) -> Result<u32, EditorError> {
        self.run(move |host| host.replace_in_captions(&SegmentId::new(clip_id), &find, &with))?
            .map_err(EditorError::from)
    }

    /// The preset the caption was styled with, by its id.
    pub fn caption_preset_of(&self, clip_id: String) -> Result<Option<String>, EditorError> {
        self.run(move |host| host.caption_preset_of(&SegmentId::new(clip_id)))
    }

    /// Style the caption as preset `id`; every main caption while "Apply
    /// to all main captions" is on.
    pub fn set_caption_preset(&self, clip_id: String, id: String) -> Result<(), EditorError> {
        self.edit(move |host| host.set_caption_preset(&SegmentId::new(clip_id), &id))
    }

    /// Take the caption's preset off.
    pub fn clear_caption_preset(&self, clip_id: String) -> Result<(), EditorError> {
        self.edit(move |host| host.clear_caption_preset(&SegmentId::new(clip_id)))
    }
}
