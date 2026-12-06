//! The caption list on a phone: every caption on a caption's lane, each
//! line edited with its word times kept, a caption added after one, find
//! and replace, letter case and presets, and "Apply to all main captions",
//! which makes a look or place change reach every caption on its subtitle
//! lane. The editor crate builds every request, as on the desktop.

use cutlass_editor::{CaptionListMiss, CaptionRow, LetterCase};
use cutlass_model::{MaterialId, SegmentId};
use cutlass_session::Request;

use crate::{FfiError, PhoneHost};

fn refused(reason: &str) -> FfiError {
    FfiError::Refused {
        reason: reason.to_owned(),
    }
}

fn miss(miss: CaptionListMiss) -> FfiError {
    refused(miss.reason())
}

impl PhoneHost {
    /// Whether a caption's look and place changes reach every caption on
    /// its subtitle lane. On at first, as on the desktop.
    #[must_use]
    pub fn all_captions(&self) -> bool {
        self.all_captions
    }

    /// Style every caption on a subtitle lane together, or one at a time.
    pub fn set_all_captions(&mut self, on: bool) {
        self.all_captions = on;
    }

    /// `requests` for every caption on the subtitle lane of the clip each
    /// names while "Apply to all main captions" is on; only look and place
    /// changes fan out.
    pub(crate) fn every_caption(&self, requests: &[Request]) -> Vec<Request> {
        if !self.all_captions {
            return requests.to_vec();
        }
        requests
            .iter()
            .flat_map(|request| cutlass_editor::for_every_caption(self.draft(), request))
            .collect()
    }

    /// Every caption on caption `segment_id`'s lane, in timeline order.
    /// Empty when it is not a caption.
    #[must_use]
    pub fn caption_rows(&self, segment_id: &SegmentId) -> Vec<CaptionRow> {
        cutlass_editor::caption_rows(self.draft(), segment_id)
    }

    /// Whether `segment_id` is a caption on a subtitle lane, where "Apply
    /// to all main captions" reaches.
    #[must_use]
    pub fn is_main_caption(&self, segment_id: &SegmentId) -> bool {
        cutlass_editor::main_caption_lane(self.draft(), segment_id).is_some()
    }

    /// Make caption `segment_id` say `text`, its words rematched so the
    /// ones that stay keep their times. One undo step.
    pub fn set_caption_line(&mut self, segment_id: &SegmentId, text: &str) -> Result<(), FfiError> {
        let request = cutlass_editor::caption_text_request(self.draft(), segment_id, text.trim())
            .map_err(miss)?;
        if let Some(request) = request {
            self.apply(self.revision(), &[request])?;
        }
        Ok(())
    }

    /// Add a caption after `segment_id`, looking like it: in the gap after
    /// it, or in the second half of its time. One undo step; the new
    /// caption's id.
    pub fn add_caption_after(&mut self, segment_id: &SegmentId) -> Result<SegmentId, FfiError> {
        let before: Vec<SegmentId> = self
            .caption_rows(segment_id)
            .into_iter()
            .map(|row| row.segment_id)
            .collect();
        let mut ids = cutlass_editor::FreshIds::new(self.draft(), 0);
        let requests =
            cutlass_editor::add_after_requests(self.draft(), segment_id, &mut |prefix| {
                ids.make(prefix)
            })
            .map_err(miss)?;
        self.apply(self.revision(), &requests)?;
        self.caption_rows(segment_id)
            .into_iter()
            .map(|row| row.segment_id)
            .find(|id| !before.contains(id))
            .ok_or_else(|| refused("the caption was not added"))
    }

    /// Rewrite caption `segment_id`'s words in `case`, each keeping its
    /// time; every caption on its lane while "Apply to all main captions"
    /// is on. Words already in that case are not an undo step.
    pub fn set_caption_case(
        &mut self,
        segment_id: &SegmentId,
        case: LetterCase,
    ) -> Result<(), FfiError> {
        let requests = cutlass_editor::caption_case_requests(
            self.draft(),
            segment_id,
            case,
            self.all_captions,
        )
        .map_err(miss)?;
        if !requests.is_empty() {
            self.apply(self.revision(), &requests)?;
        }
        Ok(())
    }

    /// Replace `find` with `with`, case ignored, in every caption on
    /// caption `segment_id`'s lane. One undo step; how many were replaced.
    pub fn replace_in_captions(
        &mut self,
        segment_id: &SegmentId,
        find: &str,
        with: &str,
    ) -> Result<u32, FfiError> {
        if find.trim().is_empty() {
            return Err(refused("type the words to find"));
        }
        let replaced =
            cutlass_editor::replace_in_captions(self.draft(), segment_id, find, with.trim())
                .map_err(|missed| match missed {
                    CaptionListMiss::Empty => {
                        refused("that would leave a caption with no words; delete it instead")
                    }
                    missed => miss(missed),
                })?;
        if replaced.count == 0 {
            return Err(refused("no caption says that"));
        }
        if !replaced.requests.is_empty() {
            self.apply(self.revision(), &replaced.requests)?;
        }
        Ok(u32::try_from(replaced.count).unwrap_or(u32::MAX))
    }

    /// The preset caption `segment_id` was styled with, by its id.
    #[must_use]
    pub fn caption_preset_of(&self, segment_id: &SegmentId) -> Option<String> {
        cutlass_editor::caption_preset_of(self.draft(), segment_id)
    }

    /// Style caption `segment_id` as preset `id`: its style, caption
    /// animation, stagger and look; every caption on its subtitle lane
    /// while "Apply to all main captions" is on. One undo step.
    pub fn set_caption_preset(&mut self, segment_id: &SegmentId, id: &str) -> Result<(), FfiError> {
        let preset = cutlass_editor::caption_preset(id)
            .ok_or_else(|| refused("there is no such caption preset"))?;
        let reached = self.caption_rows(segment_id).len();
        if reached == 0 {
            return Err(miss(CaptionListMiss::NotCaption));
        }
        // Every caption the preset reaches takes a glow of its own.
        let mut ids = cutlass_editor::FreshIds::new(self.draft(), 0);
        let mut glows: Vec<MaterialId> = (0..reached)
            .map(|_| MaterialId::new(ids.make("glow")))
            .collect();
        let requests = cutlass_editor::caption_preset_requests(
            self.draft(),
            segment_id,
            preset,
            self.all_captions,
            &mut || {
                glows
                    .pop()
                    .unwrap_or_else(|| MaterialId::new("caption-glow"))
            },
        );
        self.apply(self.revision(), &requests)?;
        Ok(())
    }

    /// Take caption `segment_id`'s preset off: the plain style, no stagger,
    /// no caption animation and a new caption's white letters with no
    /// outline, shadow or glow; every caption on its lane while "Apply to
    /// all main captions" is on. One undo step.
    pub fn clear_caption_preset(&mut self, segment_id: &SegmentId) -> Result<(), FfiError> {
        if self.caption_rows(segment_id).is_empty() {
            return Err(miss(CaptionListMiss::NotCaption));
        }
        let requests =
            cutlass_editor::plain_caption_requests(self.draft(), segment_id, self.all_captions);
        self.apply(self.revision(), &requests)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use cutlass_editor::LetterCase;

    use crate::tests::{Roots, Temp};

    const SRT: &str = "1\n00:00:00,000 --> 00:00:02,000\nthe cat sat\n\n2\n00:00:03,000 --> 00:00:05,000\nThe Cat ran\n";

    fn texts(host: &crate::PhoneHost, clip: &cutlass_model::SegmentId) -> Vec<String> {
        host.caption_rows(clip)
            .into_iter()
            .map(|row| row.text)
            .collect()
    }

    #[test]
    fn the_caption_list_edits_adds_replaces_cases_and_styles_in_single_steps() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        host.import_subtitles("words.srt", SRT).unwrap();
        let clip = host
            .lanes()
            .into_iter()
            .flat_map(|lane| lane.clips)
            .map(|clip| clip.id)
            .find(|id| !host.caption_rows(id).is_empty())
            .unwrap();
        assert!(host.is_main_caption(&clip));
        assert_eq!(texts(&host, &clip), ["the cat sat", "The Cat ran"]);

        host.set_caption_line(&clip, "the dog sat").unwrap();
        assert_eq!(texts(&host, &clip)[0], "the dog sat");
        host.undo().unwrap();
        assert_eq!(texts(&host, &clip)[0], "the cat sat");

        assert_eq!(host.replace_in_captions(&clip, "CAT", "fox").unwrap(), 2);
        assert_eq!(texts(&host, &clip), ["the fox sat", "The fox ran"]);
        assert!(host.replace_in_captions(&clip, "zebra", "x").is_err());

        host.set_caption_case(&clip, LetterCase::Upper).unwrap();
        assert_eq!(texts(&host, &clip), ["THE FOX SAT", "THE FOX RAN"]);
        host.undo().unwrap();
        host.set_all_captions(false);
        host.set_caption_case(&clip, LetterCase::Upper).unwrap();
        assert_eq!(texts(&host, &clip), ["THE FOX SAT", "The fox ran"]);
        host.set_all_captions(true);

        let added = host.add_caption_after(&clip).unwrap();
        let rows = host.caption_rows(&clip);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[1].segment_id, added);
        assert_eq!(rows[1].text, cutlass_editor::NEW_CAPTION_TEXT);

        let preset = cutlass_editor::CAPTION_PRESETS[0].id;
        host.set_caption_preset(&clip, preset).unwrap();
        for row in host.caption_rows(&clip) {
            assert_eq!(
                host.caption_preset_of(&row.segment_id).as_deref(),
                Some(preset)
            );
        }
        host.clear_caption_preset(&clip).unwrap();
        assert_eq!(host.caption_preset_of(&clip), None);
    }
}
