//! Compound clips for the phones: put picked clips together, open one to
//! edit inside, go back, change its titles and ungroup it.

use cutlass_ffi::SegmentId;

use crate::{Editor, EditorError};

/// A title inside a compound clip.
#[derive(Clone, Debug, uniffi::Record)]
pub struct CompoundWords {
    pub text_id: String,
    pub words: String,
}

#[uniffi::export]
impl Editor {
    /// Whether the clip is a compound clip.
    pub fn is_compound(&self, clip_id: String) -> Result<bool, EditorError> {
        self.run(move |host| host.is_compound(&SegmentId::new(clip_id)))
    }

    /// Where the playhead is, in microseconds.
    pub fn playhead_us(&self) -> Result<i64, EditorError> {
        self.run(|host| host.playhead().0)
    }

    /// How many compound clips deep the editor is: 0 on the project.
    pub fn compound_depth(&self) -> Result<u32, EditorError> {
        self.run(|host| u32::try_from(host.compound_depth()).unwrap_or(u32::MAX))
    }

    /// Put the picked clips together as one compound clip. Returns it.
    pub fn create_compound(&self, clip_ids: Vec<String>) -> Result<String, EditorError> {
        let ids: Vec<SegmentId> = clip_ids.into_iter().map(SegmentId::new).collect();
        self.run(move |host| host.create_compound(&ids))?
            .map(|id| id.as_str().to_owned())
            .map_err(EditorError::from)
    }

    /// Put the compound clip's clips back on the timeline in its place.
    pub fn ungroup(&self, clip_id: String) -> Result<(), EditorError> {
        self.edit(move |host| host.ungroup(&SegmentId::new(clip_id)))
    }

    /// Whether the compound clip is drawn frameless, so a clip past its
    /// frame shows uncut; nil for any other clip.
    pub fn frameless(&self, clip_id: String) -> Result<Option<bool>, EditorError> {
        self.run(move |host| host.frameless(&SegmentId::new(clip_id)))
    }

    /// Draw the compound clip frameless, or as one picture of its own
    /// canvas. One undo step.
    pub fn set_frameless(&self, clip_id: String, on: bool) -> Result<(), EditorError> {
        self.edit(move |host| host.set_frameless(&SegmentId::new(clip_id), on))
    }

    /// The titles inside the compound clip, first first.
    pub fn compound_texts(&self, clip_id: String) -> Result<Vec<CompoundWords>, EditorError> {
        self.run(move |host| {
            host.compound_texts(&SegmentId::new(clip_id))
                .into_iter()
                .map(|text| CompoundWords {
                    text_id: text.segment_id.as_str().to_owned(),
                    words: text.words,
                })
                .collect()
        })
    }

    /// Set the words of the title `text_id` inside the compound clip.
    pub fn set_compound_text(
        &self,
        clip_id: String,
        text_id: String,
        words: String,
    ) -> Result<(), EditorError> {
        self.edit(move |host| {
            host.set_compound_text(&SegmentId::new(clip_id), &SegmentId::new(text_id), &words)
        })
    }

    /// Edit inside the compound clip: every call works on its inside until
    /// [`Self::close_compound`].
    pub fn open_compound(&self, clip_id: String) -> Result<(), EditorError> {
        self.edit(move |host| host.open_compound(&SegmentId::new(clip_id)))
    }

    /// Leave the open compound clip, keeping what changed inside as one
    /// undo step. Returns the compound clip, to select again.
    pub fn close_compound(&self) -> Result<String, EditorError> {
        self.run(|host| host.close_compound())?
            .map(|id| id.as_str().to_owned())
            .map_err(EditorError::from)
    }
}
