//! Captions for several picked cuts of a multi-camera clip in one job.

use std::collections::HashSet;

use cutlass_editor::FreshIds;
use cutlass_model::{SegmentId, WordColumns};
use cutlass_session::HeardBy;
use cutlass_transcription::HeardCuts;

use super::is_cut;
use crate::shell::{Shell, ShellError, heard_error};

impl Shell {
    /// The cuts of multi-camera clips among the picked clips.
    #[must_use]
    pub fn picked_cuts(&self) -> Vec<SegmentId> {
        let picked = self.selection();
        let Some(draft) = self.draft().filter(|_| !picked.is_empty()) else {
            return Vec::new();
        };
        // One pass: the toolbar asks this on every frame.
        let picked: HashSet<&SegmentId> = picked.iter().collect();
        draft
            .tracks
            .iter()
            .flat_map(|row| &row.segments)
            .filter(|clip| picked.contains(&clip.id) && is_cut(draft, clip))
            .map(|clip| clip.id.clone())
            .collect()
    }

    /// What the picked cuts sound together. `None` when fewer than two are
    /// picked, so there is one clip to hear.
    pub(in crate::shell) fn cuts_speech(&self) -> Result<Option<HeardCuts>, ShellError> {
        let picked = self.picked_cuts();
        if picked.len() < 2 {
            return Ok(None);
        }
        for id in &picked {
            self.refuse_locked(id)?;
        }
        let heard = cutlass_transcription::heard_cuts(self.session_draft()?, &picked)
            .map_err(heard_error)?;
        // Two at once would be written over one another on the row.
        let together = heard
            .cuts
            .windows(2)
            .any(|pair| pair[0].target.end() > pair[1].target.start);
        if together {
            return Err(ShellError::Unavailable(
                "two of the picked cuts play at the same time; pick the cuts of one track"
                    .to_owned(),
            ));
        }
        Ok(Some(heard))
    }

    /// Hear the cuts of `heard` as one job and caption each, as one undo
    /// step, unless one of them changed meanwhile.
    pub(in crate::shell) fn caption_cuts(
        &mut self,
        heard: HeardCuts,
        choice: (&'static cutlass_speech::model::SpeechModel, Option<String>),
    ) -> Result<(), ShellError> {
        let was = heard.clone();
        let still = move |shell: &Shell, _: &_| shell.still_the_cuts(&was);
        self.hear_job_then(
            "Transcribe",
            heard.sound.clone(),
            choice,
            still,
            |_, _, words, by| Ok((words, by)),
            move |shell, _, (words, by)| shell.write_cut_captions(&heard, &words, &by),
        )
    }

    /// Refuse words heard from cuts that are not as they were.
    pub(in crate::shell) fn still_the_cuts(&self, was: &HeardCuts) -> Result<(), ShellError> {
        let ids: Vec<SegmentId> = was.cuts.iter().map(|cut| cut.source_id.clone()).collect();
        let now = cutlass_transcription::heard_cuts(self.session_draft()?, &ids);
        if now.as_ref() == Ok(was) {
            return Ok(());
        }
        Err(ShellError::Unavailable(
            "the cuts changed while they were heard".to_owned(),
        ))
    }

    pub(in crate::shell) fn write_cut_captions(
        &mut self,
        heard: &HeardCuts,
        words: &WordColumns,
        by: &HeardBy,
    ) -> Result<(), ShellError> {
        let mut ids = FreshIds::new(self.session_draft()?, self.next_id);
        let face = self.face.name().to_owned();
        let requests = cutlass_transcription::cut_caption_requests(
            self.session_draft()?,
            heard,
            words,
            &face,
            by,
            &mut |prefix| ids.make(prefix),
        )
        .map_err(heard_error);
        self.next_id = ids.next;
        self.apply_requests(&requests?)?;
        self.set_notice(format!("Captioned {} cuts", heard.cuts.len()));
        Ok(())
    }

    /// Say that only the cut `id` was captioned, when it is one of several.
    pub(in crate::shell) fn say_one_cut(&mut self, id: &SegmentId) {
        let several = self
            .draft()
            .is_some_and(|draft| cutlass_session::cut_run(draft, id).len() > 1);
        if several {
            self.set_notice(
                "Captioned this cut only; pick all the cuts to caption them in one go".to_owned(),
            );
        }
    }
}
