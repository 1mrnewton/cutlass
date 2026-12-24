use cutlass_model::{Draft, LinkageSettings, MaterialVideo};
use serde_json::Value;

use crate::edit::{EditError, apply_all_under};
use crate::history::{History, SavedHistory};
use crate::request::Request;

/// The open draft, the revision a write must name, and one undo stack.
#[derive(Clone, Debug)]
pub struct Session {
    draft: Draft,
    revision: u64,
    pub(crate) history: History,
    linkage: LinkageSettings,
    /// How many compound clips this draft is inside of: 0 for a project.
    above: usize,
}

impl Session {
    /// Revision starts at 0. The first apply must send 0.
    #[must_use]
    pub fn open(draft: Draft) -> Self {
        // The user effects it carries run by their ids from now on.
        cutlass_effects::register_draft(&draft);
        Self {
            draft,
            revision: 0,
            history: History::default(),
            linkage: LinkageSettings::default(),
            above: 0,
        }
    }

    /// Open a project read from disk: `open`, after dropping every lane other
    /// than main that holds no clips. Edits already drop a lane they empty;
    /// this clears the ones a project saved before that rule still holds. A
    /// project marked [`DraftConfig::lanes_kept`](cutlass_model::DraftConfig)
    /// had a lane added on purpose since, so its empty lanes are meant and
    /// stay. It is a load repair, not an edit: the revision is 0 and there
    /// is nothing to undo.
    #[must_use]
    pub fn open_project(mut draft: Draft) -> Self {
        if !draft.config.lanes_kept {
            drop_empty_lanes(&mut draft);
        }
        Self::open(draft)
    }

    /// Count this session's revisions from `revision`, not from 0. A host
    /// that opens one draft after another gives each a different start, so
    /// a revision read from an earlier one, or from another process that
    /// held the same project, matches nothing here and its write is
    /// refused. Meant for a session nothing has been applied to yet.
    #[must_use]
    pub fn starting_at(mut self, revision: u64) -> Self {
        self.revision = revision;
        self
    }

    /// Say that this draft is the inside of a compound clip `levels` down
    /// from the project: 1 for a compound clip on the project's own
    /// timeline, and one more than [`Self::levels_above`] of the session
    /// that clip is in. An edit here is stored up through each of those
    /// levels, so they count toward how deep compound clips may nest: an
    /// edit that fits this draft alone but not the project is refused here,
    /// where it can be said, and not when the project is saved.
    #[must_use]
    pub fn under(mut self, levels: usize) -> Self {
        self.above = levels;
        self
    }

    /// How many compound clips this draft is inside of: 0 for a project.
    #[must_use]
    pub fn levels_above(&self) -> usize {
        self.above
    }

    /// Follow and cut switches. A new draft starts with all of them on.
    #[must_use]
    pub fn linkage(&self) -> LinkageSettings {
        self.linkage
    }

    /// Replace the switches. The open draft and its pairs stay as they are.
    pub fn set_linkage(&mut self, linkage: LinkageSettings) {
        self.linkage = linkage;
    }

    /// Keep that the movies `silent` picks have no sound track, inside
    /// compound clips too, as a host read from their files. A project that
    /// took its media in before that was kept says nothing of it. It is what
    /// the files are, not an edit: the revision stays and there is nothing
    /// to undo.
    pub fn note_silent(&mut self, silent: impl Fn(&MaterialVideo) -> bool) {
        // A saved last step starts from the draft as it is now.
        self.history.hold_top(&self.draft);
        let mut drafts = vec![&mut self.draft];
        while let Some(draft) = drafts.pop() {
            for video in &mut draft.materials.videos {
                if !video.no_sound && silent(video) {
                    video.note_sound(false);
                }
            }
            let inside = draft.materials.drafts.iter_mut();
            drafts.extend(inside.filter_map(|material| material.draft.as_deref_mut()));
        }
    }

    #[must_use]
    pub fn draft(&self) -> &Draft {
        &self.draft
    }

    #[must_use]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Apply every request, or leave the draft untouched.
    ///
    /// An empty list does not push history and does not change the revision.
    /// A mismatch returns before any request runs.
    pub fn apply(&mut self, expected: u64, requests: &[Request]) -> Result<u64, EditError> {
        if expected != self.revision {
            return Err(EditError::RevisionMismatch {
                expected,
                actual: self.revision,
            });
        }
        if requests.is_empty() {
            return Ok(self.revision);
        }
        let mut next = self.draft.clone();
        apply_all_under(&mut next, requests, &self.linkage, self.above)?;
        self.history
            .push_undo(std::mem::replace(&mut self.draft, next));
        self.history.clear_redo();
        self.revision = self.revision.saturating_add(1);
        Ok(self.revision)
    }

    /// The draft as `requests` would leave it, with nothing recorded: the
    /// draft, revision and history stay as they are. A gesture shows its
    /// outcome from it while the finger is down.
    pub fn preview(&self, requests: &[Request]) -> Result<Draft, EditError> {
        let mut next = self.draft.clone();
        apply_all_under(&mut next, requests, &self.linkage, self.above)?;
        Ok(next)
    }

    /// The first of `requests` that would leave the clip it places with a
    /// source range too short for the clip's length, and the refusal that
    /// says so. Such a clip turns black and silent part of the way. A host
    /// that takes requests from outside asks before it applies them; a clip
    /// copied within the app is pasted as it is, even one saved like that.
    /// `None` too when `requests` do not apply, as [`Self::apply`] says why.
    #[must_use]
    pub fn short_source(&self, requests: &[Request]) -> Option<(usize, EditError)> {
        if !requests.iter().any(crate::edit::may_run_short) {
            return None;
        }
        let done = self.preview(requests).ok()?;
        crate::edit::short_source(&done, requests)
    }

    /// Apply every request into the last undo step instead of a new one, so
    /// a gesture that changes the draft many times undoes in one go. Redo
    /// is cleared and the revision advances, as for [`Self::apply`]. With no
    /// undo step yet this is [`Self::apply`].
    pub fn fold(&mut self, expected: u64, requests: &[Request]) -> Result<u64, EditError> {
        // A saved last step starts from the draft as it is now.
        self.history.hold_top(&self.draft);
        if !self.history.can_undo() {
            return self.apply(expected, requests);
        }
        if expected != self.revision {
            return Err(EditError::RevisionMismatch {
                expected,
                actual: self.revision,
            });
        }
        if requests.is_empty() {
            return Ok(self.revision);
        }
        let mut next = self.draft.clone();
        apply_all_under(&mut next, requests, &self.linkage, self.above)?;
        self.draft = next;
        self.history.clear_redo();
        self.revision = self.revision.saturating_add(1);
        Ok(self.revision)
    }

    /// Whether [`Session::undo`] has a step to restore.
    #[must_use]
    pub fn can_undo(&self) -> bool {
        self.history.can_undo()
    }

    /// Whether [`Session::redo`] has a step to reapply.
    #[must_use]
    pub fn can_redo(&self) -> bool {
        self.history.can_redo()
    }

    /// Restore the draft from before the last apply. The revision still
    /// advances. Refused while a transaction is open.
    pub fn undo(&mut self) -> Result<u64, EditError> {
        if self.history.is_open() {
            return Err(EditError::HistoryOpen);
        }
        let previous = self
            .history
            .pop_undo(&self.draft)
            .ok_or(EditError::EmptyUndo)?;
        let current = std::mem::replace(&mut self.draft, previous);
        self.history.push_redo(current);
        self.revision = self.revision.saturating_add(1);
        Ok(self.revision)
    }

    /// Reapply the draft that undo removed. The revision advances again.
    /// Refused while a transaction is open.
    pub fn redo(&mut self) -> Result<u64, EditError> {
        if self.history.is_open() {
            return Err(EditError::HistoryOpen);
        }
        let next = self
            .history
            .pop_redo(&self.draft)
            .ok_or(EditError::EmptyRedo)?;
        let current = std::mem::replace(&mut self.draft, next);
        self.history.push_undo(current);
        self.revision = self.revision.saturating_add(1);
        Ok(self.revision)
    }

    /// Put the draft back to `earlier`, a state this session was in before,
    /// as one undo step: an undo brings back the draft it replaced, however
    /// many steps lay between the two. Redo is cleared and the revision
    /// advances, as for [`Self::apply`]. A draft the same as the open one
    /// changes nothing. Refused on a stale revision, and while a transaction
    /// is open.
    pub fn restore(&mut self, expected: u64, earlier: Draft) -> Result<u64, EditError> {
        if self.history.is_open() {
            return Err(EditError::HistoryOpen);
        }
        if expected != self.revision {
            return Err(EditError::RevisionMismatch {
                expected,
                actual: self.revision,
            });
        }
        if earlier == self.draft {
            return Ok(self.revision);
        }
        self.history
            .push_undo(std::mem::replace(&mut self.draft, earlier));
        self.history.clear_redo();
        self.revision = self.revision.saturating_add(1);
        Ok(self.revision)
    }

    /// Open a transaction: the applies until [`Self::commit`] are one undo
    /// step.
    pub fn begin(&mut self) -> Result<(), EditError> {
        self.history.begin(&self.draft)
    }

    /// Open a recording, or mark the transaction `begin` already opened.
    pub fn record(&mut self) -> Result<(), EditError> {
        self.history.record(&self.draft)
    }

    #[must_use]
    pub fn is_recording(&self) -> bool {
        self.history.is_recording()
    }

    /// Close the transaction. A changed draft is one undo step.
    pub fn commit(&mut self) -> Result<(), EditError> {
        self.history.commit(&self.draft)
    }

    /// Close the transaction into the undo step before it.
    pub fn amend(&mut self) -> Result<(), EditError> {
        self.history.amend(&self.draft)
    }

    /// Put the open draft back where it was at [`Self::begin`] or
    /// [`Self::record`]. The revision advances, as for any change a reader
    /// of the draft must notice.
    pub fn rollback(&mut self) -> Result<(), EditError> {
        self.draft = self.history.rollback()?;
        self.revision = self.revision.saturating_add(1);
        Ok(())
    }

    #[must_use]
    pub fn recorded_steps(&self) -> usize {
        self.history.recorded_steps()
    }

    /// The history to write beside this session's draft, its steps shared
    /// with this one; [`SavedHistory::to_value`] works out what is written.
    #[must_use]
    pub fn history_to_save(&self) -> SavedHistory {
        self.history.to_save(&self.draft)
    }

    /// Take the history a save wrote beside this session's draft, read
    /// back when the project opens again, in place of this one. Its steps
    /// stay patches until they are undone or redone. The host checks that
    /// the history ends at this draft first: a patch put on another draft
    /// does not fit, and the undo it was for is refused as empty.
    pub fn load_history(&mut self, saved: &Value) -> Result<(), serde_json::Error> {
        self.history.load(saved)
    }

    /// Forget every undo and redo step. The draft stays; the revision
    /// advances, so a host that saves on a new revision writes the empty
    /// history, and a copy handed back is taken up. Refused while a
    /// transaction is open.
    pub fn clear_history(&mut self) -> Result<u64, EditError> {
        self.history.clear()?;
        self.revision = self.revision.saturating_add(1);
        Ok(self.revision)
    }

    #[must_use]
    pub fn recorded_before(&self) -> Option<&Draft> {
        self.history.recorded_before()
    }

    #[must_use]
    pub fn recorded_after(&self) -> Option<&Draft> {
        self.history.recorded_after()
    }
}

/// Take every lane other than main that holds no clips.
pub fn drop_empty_lanes(draft: &mut Draft) {
    draft
        .tracks
        .retain(|track| track.is_main() || !track.segments.is_empty());
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        ConstantSpeedError, MaterialAudioFade, MaterialId, MaterialSpeed, MaterialText,
        MaterialTransition, Micros, Segment, SegmentId, SpeedMode, SpeedPoint, TimeRange, Track,
        TrackAttribute, TrackId, WordColumns,
    };

    use super::*;
    use crate::request::{Request, TrimEdge};

    fn session() -> (Session, TrackId) {
        let mut draft = crate::edit::test_draft("D");
        // These cases check the requested span. Packing is covered in the magnet tests.
        draft.config.maintrack_adsorb = false;
        let track_id = TrackId::new("main");
        draft.tracks[0].id = track_id.clone();
        (Session::open(draft), track_id)
    }

    #[test]
    fn a_project_opens_without_its_empty_lanes_but_keeps_main_and_full_ones() {
        let mut draft = crate::edit::test_draft("D");
        draft.tracks[0].segments.clear();
        let mut sound = Track::main(TrackId::new("sound"));
        sound.kind = cutlass_model::TrackType::Audio;
        sound.flag = cutlass_model::TrackFlag::None;
        sound.attribute = TrackAttribute(TrackAttribute::MUTE);
        let mut words = Track::main(TrackId::new("words"));
        words.kind = cutlass_model::TrackType::Text;
        words.flag = cutlass_model::TrackFlag::None;
        words
            .segments
            .push(Segment::new("hello", "text", TimeRange::new(0, 1_000_000)));
        draft.tracks.insert(0, words);
        draft.tracks.push(sound.clone());
        sound.id = TrackId::new("sound-2");
        draft.tracks.push(sound);

        let session = Session::open_project(draft);
        let ids: Vec<&str> = session
            .draft()
            .tracks
            .iter()
            .map(|track| track.id.as_str())
            .collect();
        assert_eq!(
            ids.len(),
            2,
            "the empty main stays and the text lane stays: {ids:?}"
        );
        assert_eq!(ids[0], "words");
        assert!(session.draft().tracks[1].is_main());
        assert_eq!(session.revision(), 0);
        assert!(!session.can_undo());
    }

    #[test]
    fn a_lane_added_on_purpose_stays_empty_across_a_reopen() {
        let mut session = Session::open(crate::edit::test_draft("D"));
        let added = Request::InsertTrackAt {
            track_id: TrackId::new("later"),
            kind: cutlass_model::TrackType::Video,
            index: 0,
        };
        session.apply(session.revision(), &[added]).unwrap();
        // Saved and read back, as a host does between processes.
        let saved = serde_json::to_value(session.draft()).unwrap();
        assert_eq!(saved["config"]["cutlass_lanes_kept"], true);
        let read: Draft = serde_json::from_value(saved).unwrap();
        let reopened = Session::open_project(read);
        assert!(
            reopened
                .draft()
                .tracks
                .iter()
                .any(|track| track.id.as_str() == "later" && track.segments.is_empty())
        );
    }

    fn place(track_id: &TrackId, id: &str, start: i64, duration: i64) -> Request {
        Request::Place {
            track_id: track_id.clone(),
            segment: Box::new(Segment::new(id, "media", TimeRange::new(start, duration))),
        }
    }

    #[test]
    fn a_fold_joins_the_last_undo_step() {
        let (mut session, track) = session();
        session.apply(0, &[place(&track, "a", 0, 10)]).unwrap();
        session.apply(1, &[place(&track, "b", 10, 10)]).unwrap();
        let revision = session.fold(2, &[place(&track, "c", 20, 10)]).unwrap();
        assert_eq!(revision, 3);
        assert_eq!(session.draft().tracks[0].segments.len(), 3);
        assert!(matches!(
            session.fold(2, &[]),
            Err(EditError::RevisionMismatch { .. })
        ));
        session.undo().unwrap();
        assert_eq!(session.draft().tracks[0].segments.len(), 1);
    }

    #[test]
    fn a_preview_shows_the_outcome_and_records_nothing() {
        let (mut session, track) = session();
        session.apply(0, &[place(&track, "a", 0, 10)]).unwrap();
        let before = session.draft().clone();
        let seen = session.preview(&[place(&track, "b", 10, 10)]).unwrap();
        assert_eq!(seen.tracks[0].segments.len(), 2);
        assert_eq!(session.draft(), &before);
        assert_eq!(session.revision(), 1);
        session.undo().unwrap();
        assert!(session.draft().tracks[0].segments.is_empty());
        assert!(!session.can_undo());
    }

    #[test]
    fn a_fold_with_nothing_to_undo_is_a_step_of_its_own() {
        let (mut session, track) = session();
        session.fold(0, &[place(&track, "a", 0, 10)]).unwrap();
        session.undo().unwrap();
        assert!(session.draft().tracks[0].segments.is_empty());
    }

    #[test]
    fn a_place_is_one_undo_and_sets_the_duration() {
        let (mut session, track) = session();
        let revision = session
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap();
        assert_eq!(revision, 1);
        assert_eq!(session.draft().duration, Micros(1_000_000));
        assert_eq!(session.draft().tracks[0].segments.len(), 1);
        session.undo().unwrap();
        assert_eq!(session.draft().duration, Micros(0));
        assert!(session.draft().tracks[0].segments.is_empty());
        assert_eq!(session.revision(), 2);
    }

    #[test]
    fn a_restore_takes_back_many_steps_and_is_one_undo_itself() {
        let (mut session, track) = session();
        session
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap();
        let earlier = session.draft().clone();
        session
            .apply(1, &[place(&track, "b", 1_000_000, 500_000)])
            .unwrap();
        session
            .apply(2, &[place(&track, "c", 1_500_000, 500_000)])
            .unwrap();
        // An undone step waits to be redone; the restore clears it, as an
        // edit does.
        session
            .apply(3, &[place(&track, "d", 2_000_000, 500_000)])
            .unwrap();
        session.undo().unwrap();
        assert!(session.can_redo());
        let later = session.draft().clone();
        assert_eq!(later.tracks[0].segments.len(), 3);

        let revision = session.restore(5, earlier.clone()).unwrap();
        assert_eq!(revision, 6);
        assert_eq!(session.draft(), &earlier);
        assert!(!session.can_redo());
        // One undo brings back all that was restored over.
        session.undo().unwrap();
        assert_eq!(session.draft(), &later);
        // And the steps under it are still there.
        session.undo().unwrap();
        assert_eq!(session.draft().tracks[0].segments.len(), 2);
    }

    #[test]
    fn a_restore_is_refused_when_stale_or_mid_edit_and_the_same_draft_is_no_step() {
        let (mut session, track) = session();
        let empty = session.draft().clone();
        session
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap();
        let placed = session.draft().clone();
        // The revision moved since the caller read it.
        assert_eq!(
            session.restore(0, empty.clone()),
            Err(EditError::RevisionMismatch {
                expected: 0,
                actual: 1
            })
        );
        assert_eq!(session.draft(), &placed);
        // A drag is open.
        session.begin().unwrap();
        assert_eq!(
            session.restore(1, empty.clone()),
            Err(EditError::HistoryOpen)
        );
        session.rollback().unwrap();
        assert_eq!(session.draft(), &placed);
        // The draft it already is: no step and no new revision.
        let revision = session.revision();
        assert_eq!(session.restore(revision, placed.clone()), Ok(revision));
        session.undo().unwrap();
        assert_eq!(session.draft(), &empty);
        assert!(!session.can_undo());
    }

    #[test]
    fn two_places_in_one_apply_undo_together() {
        let (mut session, track) = session();
        session
            .apply(
                0,
                &[
                    place(&track, "a", 0, 1_000_000),
                    place(&track, "b", 1_000_000, 500_000),
                ],
            )
            .unwrap();
        assert_eq!(session.draft().tracks[0].segments.len(), 2);
        session.undo().unwrap();
        assert!(session.draft().tracks[0].segments.is_empty());
    }

    #[test]
    fn a_failed_request_keeps_the_earlier_requests_off_the_draft() {
        let (mut session, track) = session();
        let error = session
            .apply(
                0,
                &[
                    place(&track, "a", 0, 1_000_000),
                    place(&track, "b", 500_000, 500_000),
                ],
            )
            .unwrap_err();
        assert_eq!(
            error,
            EditError::Overlap {
                clip: "a".into(),
                by: Micros(500000),
            }
        );
        assert!(session.draft().tracks[0].segments.is_empty());
        assert_eq!(session.revision(), 0);
    }

    #[test]
    fn a_stale_revision_writes_nothing() {
        let (mut session, track) = session();
        session
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap();
        let error = session
            .apply(0, &[place(&track, "b", 1_000_000, 1_000_000)])
            .unwrap_err();
        assert_eq!(
            error,
            EditError::RevisionMismatch {
                expected: 0,
                actual: 1
            }
        );
        assert_eq!(session.draft().tracks[0].segments.len(), 1);
    }

    #[test]
    fn a_session_counts_from_where_it_is_started() {
        let (session, track) = session();
        let mut session = session.starting_at(7_000);
        assert_eq!(session.revision(), 7_000);
        // A revision read from a session that started at 0 is stale here.
        let error = session
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap_err();
        assert_eq!(
            error,
            EditError::RevisionMismatch {
                expected: 0,
                actual: 7_000
            }
        );
        assert!(session.draft().tracks[0].segments.is_empty());
        let placed = session
            .apply(7_000, &[place(&track, "a", 0, 1_000_000)])
            .unwrap();
        assert_eq!(placed, 7_001);
        assert_eq!(session.undo().unwrap(), 7_002);
        assert_eq!(session.redo().unwrap(), 7_003);
    }

    #[test]
    fn ranges_that_only_touch_both_land() {
        let (mut session, track) = session();
        session
            .apply(
                0,
                &[
                    place(&track, "a", 0, 1_000_000),
                    place(&track, "b", 1_000_000, 1_000_000),
                ],
            )
            .unwrap();
        assert_eq!(session.draft().duration, Micros(2_000_000));
    }

    #[test]
    fn a_locked_track_refuses_the_place() {
        let (mut session, track) = session();
        session.draft.tracks[0].attribute = TrackAttribute(TrackAttribute::LOCK);
        let error = session
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap_err();
        assert_eq!(error, EditError::LockedTrack);
    }

    #[test]
    fn move_and_trim_then_undo_restores_the_first_span() {
        let (mut session, track) = session();
        session
            .apply(0, &[place(&track, "a", 0, 2_000_000)])
            .unwrap();
        session
            .apply(
                1,
                &[Request::Move {
                    segment_id: "a".into(),
                    track_id: track.clone(),
                    start: Micros(500_000),
                }],
            )
            .unwrap();
        session
            .apply(
                2,
                &[Request::Trim {
                    segment_id: "a".into(),
                    edge: TrimEdge::End,
                    time: Micros(1_500_000),
                }],
            )
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(segment.target, TimeRange::new(500_000, 1_000_000));
        assert_eq!(session.draft().duration, Micros(1_500_000));
        session.undo().unwrap();
        assert_eq!(
            session.draft().tracks[0].segments[0].target,
            TimeRange::new(500_000, 2_000_000)
        );
        session.redo().unwrap();
        assert_eq!(
            session.draft().tracks[0].segments[0].target,
            TimeRange::new(500_000, 1_000_000)
        );
    }

    #[test]
    fn trimming_the_start_moves_a_unit_speed_source() {
        let (mut session, track) = session();
        let mut segment = Segment::new("a", "media", TimeRange::new(0, 2_000_000));
        segment.source_range = Some(TimeRange::new(100, 2_000_000));
        session
            .apply(
                0,
                &[Request::Place {
                    track_id: track,
                    segment: Box::new(segment),
                }],
            )
            .unwrap();
        session
            .apply(
                1,
                &[Request::Trim {
                    segment_id: "a".into(),
                    edge: TrimEdge::Start,
                    time: Micros(500_000),
                }],
            )
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(segment.target, TimeRange::new(500_000, 1_500_000));
        assert_eq!(
            segment.source_range.as_ref().map(|range| range.start),
            Some(Micros(500_100))
        );
        assert_eq!(
            segment.source_range.as_ref().map(|range| range.duration),
            Some(Micros(1_500_000))
        );
    }

    #[test]
    fn set_words_is_one_undo_and_a_failed_combo_keeps_the_material() {
        let (mut session, track) = session();
        let material_id = MaterialId::new("caption");
        session
            .draft
            .materials
            .texts
            .push(MaterialText::new(material_id.clone()));
        session
            .apply(
                0,
                &[Request::SetWords {
                    material_id: material_id.clone(),
                    words: WordColumns {
                        start_time: vec![0],
                        end_time: vec![250],
                        text: vec!["hi".to_owned()],
                        rest: Default::default(),
                    },
                }],
            )
            .unwrap();
        assert_eq!(session.draft().materials.texts[0].content, "hi");
        assert_eq!(session.revision(), 1);
        let error = session
            .apply(
                1,
                &[
                    Request::SetWords {
                        material_id,
                        words: WordColumns {
                            start_time: vec![0],
                            end_time: vec![10],
                            text: vec!["no".to_owned()],
                            rest: Default::default(),
                        },
                    },
                    place(&track, "overlap-a", 0, 1_000_000),
                    place(&track, "overlap-b", 0, 1_000_000),
                ],
            )
            .unwrap_err();
        assert_eq!(
            error,
            EditError::Overlap {
                clip: "overlap-a".into(),
                by: Micros(1000000),
            }
        );
        assert_eq!(session.draft().materials.texts[0].content, "hi");
        assert_eq!(session.revision(), 1);
        session.undo().unwrap();
        assert!(session.draft().materials.texts[0].content.is_empty());
        assert!(session.draft().materials.texts[0].words.text.is_empty());
    }

    #[test]
    fn a_constant_speed_maps_target_duration_and_trim_maps_the_source() {
        let (mut session, track) = session();
        let mut segment = Segment::new("a", "media", TimeRange::new(0, 2_000_000));
        segment.source_range = Some(TimeRange::new(0, 2_000_000));
        segment.volume = 0.4;
        segment.extra_material_refs.push(MaterialId::new("spd"));
        session.draft.materials.speeds.push(MaterialSpeed {
            id: MaterialId::new("spd"),
            mode: SpeedMode::Normal,
            speed: 1.0,
            ..MaterialSpeed::default()
        });
        session
            .apply(
                0,
                &[Request::Place {
                    track_id: track.clone(),
                    segment: Box::new(segment),
                }],
            )
            .unwrap();
        session
            .apply(
                1,
                &[Request::SetConstantSpeed {
                    segment_id: "a".into(),
                    speed: 2.0,
                }],
            )
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(segment.speed, 2.0);
        assert_eq!(segment.target, TimeRange::new(0, 1_000_000));
        assert_eq!(segment.source_range, Some(TimeRange::new(0, 2_000_000)));
        assert_eq!(segment.volume, 0.4);
        assert_eq!(session.draft().materials.speeds[0].speed, 2.0);
        assert_eq!(session.draft().materials.speeds[0].mode, SpeedMode::Normal);
        assert_eq!(session.draft().duration, Micros(1_000_000));

        session
            .apply(
                2,
                &[Request::Trim {
                    segment_id: "a".into(),
                    edge: TrimEdge::Start,
                    time: Micros(200_000),
                }],
            )
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(segment.target, TimeRange::new(200_000, 800_000));
        assert_eq!(
            segment.source_range,
            Some(TimeRange::new(400_000, 1_600_000))
        );
        assert_eq!(segment.volume, 0.4);

        session
            .apply(
                3,
                &[Request::Trim {
                    segment_id: "a".into(),
                    edge: TrimEdge::End,
                    time: Micros(600_000),
                }],
            )
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(segment.target, TimeRange::new(200_000, 400_000));
        assert_eq!(segment.source_range, Some(TimeRange::new(400_000, 800_000)));
    }

    fn speed_point(x: f64, y: f64) -> SpeedPoint {
        SpeedPoint {
            x,
            y,
            rest: Default::default(),
        }
    }

    #[test]
    fn undo_and_redo_say_when_they_have_a_step() {
        let (mut session, track) = session();
        assert!(!session.can_undo() && !session.can_redo());
        session
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap();
        assert!(session.can_undo() && !session.can_redo());
        session.undo().unwrap();
        assert!(!session.can_undo() && session.can_redo());
    }

    #[test]
    fn undo_keeps_only_the_newest_steps_up_to_the_limit() {
        let (mut session, track) = session();
        let steps = crate::UNDO_LIMIT + 5;
        for i in 0..steps {
            let start = i64::try_from(i).unwrap() * 10;
            session
                .apply(
                    session.revision(),
                    &[place(&track, &format!("s{i}"), start, 10)],
                )
                .unwrap();
        }
        for _ in 0..crate::UNDO_LIMIT {
            session.undo().unwrap();
        }
        // The five oldest steps were dropped, so undo stops at five clips.
        assert!(matches!(session.undo(), Err(EditError::EmptyUndo)));
        assert_eq!(session.draft().tracks[0].segments.len(), 5);
        for _ in 0..crate::UNDO_LIMIT {
            session.redo().unwrap();
        }
        assert_eq!(session.draft().tracks[0].segments.len(), steps);
    }

    #[test]
    fn a_split_reversed_clip_gives_each_half_what_it_was_playing() {
        for speed in [1.0, 2.0] {
            let (mut session, track) = session();
            let mut segment = Segment::new("a", "media", TimeRange::new(0, 4_000_000));
            segment.reverse = true;
            segment.speed = speed;
            let length = (4_000_000.0 * speed) as i64;
            segment.source_range = Some(TimeRange::new(1_000_000, length));
            session
                .apply(
                    0,
                    &[
                        Request::Place {
                            track_id: track.clone(),
                            segment: Box::new(segment),
                        },
                        Request::Split {
                            segment_id: "a".into(),
                            at: Micros(1_000_000),
                            right_id: "b".into(),
                        },
                    ],
                )
                .unwrap();
            // The first second played the last of the source.
            let first = (1_000_000.0 * speed) as i64;
            let clips = &session.draft().tracks[0].segments;
            assert_eq!(
                clips[0].source_range,
                Some(TimeRange::new(1_000_000 + length - first, first))
            );
            assert_eq!(
                clips[1].source_range,
                Some(TimeRange::new(1_000_000, length - first))
            );
        }
    }

    #[test]
    fn a_split_reversed_curve_clip_gives_the_left_half_the_end_of_its_source() {
        let (mut session, track) = session();
        let mut segment = Segment::new("a", "media", TimeRange::new(0, 4_000_000));
        segment.reverse = true;
        segment.source_range = Some(TimeRange::new(500_000, 4_000_000));
        session
            .apply(
                0,
                &[
                    Request::Place {
                        track_id: track,
                        segment: Box::new(segment),
                    },
                    Request::SetCurveSpeed {
                        segment_id: "a".into(),
                        speed_id: MaterialId::new("curve"),
                        points: vec![speed_point(0.0, 0.5), speed_point(1.0, 4.0)],
                        ease: false,
                    },
                ],
            )
            .unwrap();
        let half = session.draft().tracks[0].segments[0].target.duration.0 / 2;
        session
            .apply(
                1,
                &[Request::Split {
                    segment_id: "a".into(),
                    at: Micros(half),
                    right_id: "b".into(),
                }],
            )
            .unwrap();
        let clips = &session.draft().tracks[0].segments;
        let left = clips[0].source_range.clone().unwrap();
        let right = clips[1].source_range.clone().unwrap();
        assert_eq!(right.start.0, 500_000);
        assert_eq!(right.end(), left.start);
        assert_eq!(left.end().0, 4_500_000);
        // The curve starts slow, so the first half plays less of it.
        assert!(left.duration < right.duration);
    }

    #[test]
    fn a_new_curve_on_a_copy_leaves_the_clip_it_was_copied_from() {
        let (mut session, track) = session();
        let mut segment = Segment::new("a", "media", TimeRange::new(0, 4_000_000));
        segment.source_range = Some(TimeRange::new(0, 4_000_000));
        let curve = |id: &str, from: f64, to: f64| Request::SetCurveSpeed {
            segment_id: id.into(),
            speed_id: MaterialId::new(format!("curve-{id}")),
            points: vec![speed_point(0.0, from), speed_point(1.0, to)],
            ease: false,
        };
        session
            .apply(
                0,
                &[
                    Request::Place {
                        track_id: track.clone(),
                        segment: Box::new(segment),
                    },
                    curve("a", 1.0, 3.0),
                ],
            )
            .unwrap();
        let mut copy = session.draft().tracks[0].segments[0].clone();
        let original = copy.clone();
        copy.id = "b".into();
        copy.target.start = Micros(10_000_000);
        session
            .apply(
                1,
                &[
                    Request::Place {
                        track_id: track,
                        segment: Box::new(copy),
                    },
                    curve("b", 2.0, 2.0),
                ],
            )
            .unwrap();
        let draft = session.draft();
        let clips = &draft.tracks[0].segments;
        assert_eq!(clips[0], original);
        let points = |clip: &Segment| {
            cutlass_model::segment_speed_curve(&draft.materials.speeds, clip)
                .unwrap()
                .iter()
                .map(|point| point.y)
                .collect::<Vec<_>>()
        };
        assert_eq!(points(&clips[0]), [1.0, 3.0]);
        assert_eq!(points(&clips[1]), [2.0, 2.0]);
    }

    #[test]
    fn taking_a_curve_away_plays_the_clip_at_normal_speed_and_length() {
        let (mut session, track) = session();
        let mut segment = Segment::new("a", "media", TimeRange::new(0, 2_000_000));
        segment.source_range = Some(TimeRange::new(0, 2_000_000));
        session
            .apply(
                0,
                &[Request::Place {
                    track_id: track,
                    segment: Box::new(segment),
                }],
            )
            .unwrap();
        let curve = |points: Vec<SpeedPoint>| Request::SetCurveSpeed {
            segment_id: SegmentId::new("a"),
            speed_id: MaterialId::new("curve"),
            points,
            ease: false,
        };
        session
            .apply(
                1,
                &[curve(vec![
                    SpeedPoint::new(0.0, 1.0),
                    SpeedPoint::new(1.0, 3.0),
                ])],
            )
            .unwrap();
        assert_eq!(session.draft().tracks[0].segments[0].speed, 2.0);
        session.apply(2, &[curve(Vec::new())]).unwrap();
        let draft = session.draft();
        let clip = &draft.tracks[0].segments[0];
        assert_eq!(clip.speed, 1.0);
        assert_eq!(clip.target.duration, Micros(2_000_000));
        assert_eq!(draft.materials.speeds[0].speed, 1.0);
    }

    #[test]
    fn an_eased_curve_stores_its_s_and_the_clip_takes_its_length() {
        let (mut session, track) = session();
        let mut segment = Segment::new("a", "media", TimeRange::new(0, 4_000_000));
        segment.source_range = Some(TimeRange::new(0, 4_000_000));
        session
            .apply(
                0,
                &[Request::Place {
                    track_id: track,
                    segment: Box::new(segment),
                }],
            )
            .unwrap();
        let before = session.draft().clone();
        // Left out, as a request read from JSON leaves it, `ease` is off.
        let read: Request = serde_json::from_str(
            r#"{"op":"set_curve_speed","segment_id":"a","speed_id":"curve","points":[{"x":0.0,"y":1.0},{"x":1.0,"y":4.0}]}"#,
        )
        .unwrap();
        let Request::SetCurveSpeed { ease, points, .. } = read.clone() else {
            panic!("not a curve");
        };
        assert!(!ease);
        let eased = cutlass_model::eased_curve(&points);
        assert_eq!(eased.len(), cutlass_model::MOST_CURVE_POINTS);
        let Request::SetCurveSpeed {
            segment_id,
            speed_id,
            points,
            ..
        } = read
        else {
            panic!("not a curve");
        };
        session
            .apply(
                1,
                &[Request::SetCurveSpeed {
                    segment_id,
                    speed_id,
                    points: points.clone(),
                    ease: true,
                }],
            )
            .unwrap();
        let draft = session.draft();
        let stored = draft.materials.speeds[0]
            .curve_speed
            .clone()
            .unwrap()
            .speed_points;
        assert_eq!(stored, eased);
        let length = |points: &[SpeedPoint]| {
            cutlass_model::curve_target_duration(Micros(4_000_000), points).unwrap()
        };
        assert_eq!(draft.tracks[0].segments[0].target.duration, length(&eased));
        assert_ne!(length(&eased), length(&points));
        // Its mean speed is stored as the speed, on the clip and the curve.
        let mean = cutlass_model::curve_mean_speed(&eased).unwrap();
        assert_eq!(draft.tracks[0].segments[0].speed, mean);
        assert_eq!(draft.materials.speeds[0].speed, mean);
        session.undo().unwrap();
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn a_split_curve_clip_gives_each_half_its_stretch_of_the_curve() {
        let (mut session, track) = session();
        let mut segment = Segment::new("a", "media", TimeRange::new(0, 4_000_000));
        segment.source_range = Some(TimeRange::new(0, 4_000_000));
        session
            .apply(
                0,
                &[Request::Place {
                    track_id: track.clone(),
                    segment: Box::new(segment),
                }],
            )
            .unwrap();
        let revision = session
            .apply(
                1,
                &[Request::SetCurveSpeed {
                    segment_id: "a".into(),
                    speed_id: MaterialId::new("curve"),
                    points: vec![speed_point(0.0, 0.5), speed_point(1.0, 4.0)],
                    ease: false,
                }],
            )
            .unwrap();
        let whole = session.draft().tracks[0].segments[0].target.clone();
        let at = whole.start.0 + whole.duration.0 / 2;
        session
            .apply(
                revision,
                &[Request::Split {
                    segment_id: "a".into(),
                    at: Micros(at),
                    right_id: "b".into(),
                }],
            )
            .unwrap();
        let draft = session.draft();
        let (left, right) = (&draft.tracks[0].segments[0], &draft.tracks[0].segments[1]);
        let points = |segment: &Segment| {
            let id = &segment.extra_material_refs[0];
            draft
                .materials
                .speeds
                .iter()
                .find(|speed| &speed.id == id)
                .and_then(|speed| speed.curve_speed.clone())
                .unwrap()
                .speed_points
        };
        assert_ne!(left.extra_material_refs, right.extra_material_refs);
        for segment in [left, right] {
            let source = segment.source_range.clone().unwrap().duration;
            let mapped = cutlass_model::curve_target_duration(source, &points(segment)).unwrap();
            assert!(
                (mapped.0 - segment.target.duration.0).abs() <= 2,
                "{mapped:?}"
            );
        }
        // Slow at the start, so the first half of the time covers less than
        // half the footage.
        let left_source = left.source_range.clone().unwrap().duration.0;
        assert!(left_source < 2_000_000, "{left_source}");
        assert_eq!(
            left_source + right.source_range.clone().unwrap().duration.0,
            4_000_000
        );
    }

    #[test]
    fn change_pitch_turns_on_and_off_and_a_preset_curve_sets_the_length() {
        let (mut session, track) = session();
        let mut segment = Segment::new("a", "media", TimeRange::new(0, 2_000_000));
        segment.source_range = Some(TimeRange::new(0, 2_000_000));
        session
            .apply(
                0,
                &[Request::Place {
                    track_id: track.clone(),
                    segment: Box::new(segment),
                }],
            )
            .unwrap();
        let points = cutlass_model::SpeedPreset::FlashIn.points();
        session
            .apply(
                1,
                &[
                    Request::SetChangePitch {
                        segment_id: "a".into(),
                        on: true,
                    },
                    Request::SetCurveSpeed {
                        segment_id: "a".into(),
                        speed_id: MaterialId::new("curve"),
                        points: points.clone(),
                        ease: false,
                    },
                ],
            )
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert!(segment.is_tone_modify);
        let factor = cutlass_model::curve_speed_factor(&points).unwrap();
        #[allow(clippy::cast_possible_truncation)]
        let length = (2_000_000.0 * factor).round() as i64;
        assert_eq!(segment.target.duration, Micros(length));
        session
            .apply(
                2,
                &[Request::SetChangePitch {
                    segment_id: "a".into(),
                    on: false,
                }],
            )
            .unwrap();
        assert!(!session.draft().tracks[0].segments[0].is_tone_modify);
    }

    #[test]
    fn a_curve_speed_maps_duration_by_its_mean_and_trim_uses_that_factor() {
        let (mut session, track) = session();
        let mut segment = Segment::new("a", "media", TimeRange::new(0, 2_000_000));
        segment.source_range = Some(TimeRange::new(0, 2_000_000));
        segment.volume = 0.4;
        session
            .apply(
                0,
                &[Request::Place {
                    track_id: track.clone(),
                    segment: Box::new(segment),
                }],
            )
            .unwrap();
        session
            .apply(
                1,
                &[Request::SetCurveSpeed {
                    segment_id: "a".into(),
                    speed_id: MaterialId::new("curve"),
                    points: vec![speed_point(0.0, 2.0), speed_point(1.0, 2.0)],
                    ease: false,
                }],
            )
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        // The curve's mean speed is the clip's speed, as the format stores it.
        assert_eq!(segment.speed, 2.0);
        assert_eq!(segment.volume, 0.4);
        assert_eq!(segment.target, TimeRange::new(0, 1_000_000));
        assert_eq!(segment.source_range, Some(TimeRange::new(0, 2_000_000)));
        assert_eq!(session.draft().materials.speeds[0].mode, SpeedMode::Curve);
        assert_eq!(
            session.draft().materials.speeds[0]
                .curve_speed
                .as_ref()
                .map(|curve| curve.speed_points.clone()),
            Some(vec![speed_point(0.0, 2.0), speed_point(1.0, 2.0)])
        );
        session
            .apply(
                2,
                &[Request::Trim {
                    segment_id: "a".into(),
                    edge: TrimEdge::Start,
                    time: Micros(200_000),
                }],
            )
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(segment.target, TimeRange::new(200_000, 800_000));
        assert_eq!(
            segment.source_range,
            Some(TimeRange::new(400_000, 1_600_000))
        );
        assert_eq!(segment.volume, 0.4);
    }

    #[test]
    fn a_curve_point_at_or_below_zero_leaves_the_draft() {
        let (mut session, track) = session();
        let mut segment = Segment::new("a", "media", TimeRange::new(0, 2_000_000));
        segment.source_range = Some(TimeRange::new(0, 2_000_000));
        session
            .apply(
                0,
                &[
                    Request::Place {
                        track_id: track.clone(),
                        segment: Box::new(segment),
                    },
                    place(&track, "b", 2_000_000, 100_000),
                ],
            )
            .unwrap();
        let before = session.draft().clone();
        let error = session
            .apply(
                1,
                &[Request::SetCurveSpeed {
                    segment_id: "a".into(),
                    speed_id: MaterialId::new("curve"),
                    points: vec![speed_point(0.0, 0.0), speed_point(1.0, 1.0)],
                    ease: false,
                }],
            )
            .unwrap_err();
        assert_eq!(
            error,
            EditError::Speed(ConstantSpeedError::NonPositiveSpeed)
        );
        assert_eq!(session.draft(), &before);
        let error = session
            .apply(
                1,
                &[Request::SetCurveSpeed {
                    segment_id: "a".into(),
                    speed_id: MaterialId::new("curve"),
                    points: vec![speed_point(0.0, 0.5), speed_point(1.0, 0.5)],
                    ease: false,
                }],
            )
            .unwrap_err();
        assert_eq!(
            error,
            EditError::Overlap {
                clip: "b".into(),
                by: Micros(100_000),
            }
        );
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn a_speed_that_cannot_map_leaves_the_draft() {
        let (mut session, track) = session();
        let mut segment = Segment::new("a", "media", TimeRange::new(0, 2_000_000));
        segment.source_range = Some(TimeRange::new(0, 2_000_000));
        session
            .apply(
                0,
                &[
                    Request::Place {
                        track_id: track.clone(),
                        segment: Box::new(segment),
                    },
                    place(&track, "b", 2_000_000, 100_000),
                ],
            )
            .unwrap();
        let before = session.draft().clone();
        let error = session
            .apply(
                1,
                &[Request::SetConstantSpeed {
                    segment_id: "a".into(),
                    speed: 0.5,
                }],
            )
            .unwrap_err();
        assert_eq!(
            error,
            EditError::Overlap {
                clip: "b".into(),
                by: Micros(100_000),
            }
        );
        assert_eq!(session.draft(), &before);
        let error = session
            .apply(
                1,
                &[Request::SetConstantSpeed {
                    segment_id: "a".into(),
                    speed: 0.0,
                }],
            )
            .unwrap_err();
        assert_eq!(
            error,
            EditError::Speed(ConstantSpeedError::NonPositiveSpeed)
        );
        assert_eq!(session.draft(), &before);
        session.draft.tracks[0].segments[0].speed = 0.0;
        let before = session.draft().clone();
        let error = session
            .apply(
                1,
                &[Request::Trim {
                    segment_id: "a".into(),
                    edge: TrimEdge::End,
                    time: Micros(1_000_000),
                }],
            )
            .unwrap_err();
        assert_eq!(
            error,
            EditError::Speed(ConstantSpeedError::NonPositiveSpeed)
        );
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn an_empty_apply_does_not_move_the_revision() {
        let (mut session, _) = session();
        assert_eq!(session.apply(0, &[]).unwrap(), 0);
        assert_eq!(session.undo().unwrap_err(), EditError::EmptyUndo);
    }

    #[test]
    fn rollback_restores_the_draft_from_begin_and_bumps_the_revision() {
        let (mut session, track) = session();
        session
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap();
        let at_begin = session.draft().clone();
        session.begin().unwrap();
        session
            .apply(1, &[place(&track, "b", 1_000_000, 500_000)])
            .unwrap();
        assert_eq!(session.draft().tracks[0].segments.len(), 2);
        session.rollback().unwrap();
        assert_eq!(session.draft(), &at_begin);
        // The apply was 2; the rollback changed the draft again.
        assert_eq!(session.revision(), 3);
        assert_eq!(session.recorded_steps(), 0);
        session.undo().unwrap();
        assert!(session.draft().tracks[0].segments.is_empty());
        assert_eq!(session.undo().unwrap_err(), EditError::EmptyUndo);
    }

    #[test]
    fn a_committed_transaction_is_one_undo_step() {
        let (mut session, track) = session();
        session.begin().unwrap();
        session
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap();
        session
            .apply(1, &[place(&track, "b", 1_000_000, 500_000)])
            .unwrap();
        assert!(!session.can_undo(), "no step until the commit");
        assert_eq!(session.undo().unwrap_err(), EditError::HistoryOpen);
        session.commit().unwrap();
        assert_eq!(session.recorded_steps(), 1);
        assert_eq!(
            session.recorded_before().map(|draft| draft.duration),
            Some(Micros(0))
        );
        assert_eq!(
            session.recorded_after().map(|draft| draft.duration),
            Some(Micros(1_500_000))
        );
        assert!(session.commit().is_err());
        session.undo().unwrap();
        assert!(session.draft().tracks[0].segments.is_empty());
        assert_eq!(session.undo().unwrap_err(), EditError::EmptyUndo);
        session.redo().unwrap();
        assert_eq!(session.draft().tracks[0].segments.len(), 2);
    }

    #[test]
    fn a_transaction_that_changes_nothing_adds_no_step() {
        let (mut session, track) = session();
        session.begin().unwrap();
        session.commit().unwrap();
        assert!(!session.can_undo());
        session.begin().unwrap();
        session
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap();
        session
            .apply(
                1,
                &[Request::Remove {
                    segment_id: SegmentId::new("a"),
                }],
            )
            .unwrap();
        session.commit().unwrap();
        assert!(!session.can_undo());
    }

    #[test]
    fn amend_joins_the_open_transaction_to_the_step_before_it() {
        let (mut edited, track) = session();
        edited
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap();
        edited.begin().unwrap();
        edited
            .apply(1, &[place(&track, "b", 1_000_000, 500_000)])
            .unwrap();
        edited.amend().unwrap();
        assert_eq!(edited.draft().tracks[0].segments.len(), 2);
        edited.undo().unwrap();
        assert!(edited.draft().tracks[0].segments.is_empty());
        assert_eq!(edited.undo().unwrap_err(), EditError::EmptyUndo);

        // With no step before it, amend is a commit.
        let (mut fresh, track) = session();
        fresh.begin().unwrap();
        fresh.apply(0, &[place(&track, "a", 0, 1_000_000)]).unwrap();
        fresh.amend().unwrap();
        fresh.undo().unwrap();
        assert!(fresh.draft().tracks[0].segments.is_empty());
    }

    #[test]
    fn record_then_commit_is_one_step_and_a_second_record_keeps_the_snapshot() {
        let (mut session, track) = session();
        session.record().unwrap();
        assert!(session.is_recording());
        session
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap();
        session.record().unwrap();
        session
            .apply(1, &[place(&track, "b", 1_000_000, 500_000)])
            .unwrap();
        session.rollback().unwrap();
        assert!(!session.is_recording());
        assert!(session.draft().tracks[0].segments.is_empty());
        assert_eq!(session.revision(), 3);
        session.record().unwrap();
        session.apply(3, &[place(&track, "c", 0, 250_000)]).unwrap();
        session.commit().unwrap();
        assert!(!session.is_recording());
        assert_eq!(session.recorded_steps(), 1);
        assert_eq!(session.draft().tracks[0].segments.len(), 1);
        session.undo().unwrap();
        assert!(session.draft().tracks[0].segments.is_empty());
    }

    #[test]
    fn the_undo_stack_stays_in_its_byte_budget_and_drops_the_oldest_steps_last() {
        let (mut stack, track) = session();
        let step = crate::history::draft_bytes(stack.draft());
        // Room for about three steps of this size.
        stack.history.set_byte_budget(step * 3 + step / 2);
        for index in 0..6_u64 {
            let start = i64::try_from(index).unwrap() * 1_000_000;
            stack
                .apply(
                    index,
                    &[place(&track, &format!("c{index}"), start, 1_000_000)],
                )
                .unwrap();
        }
        assert!(
            stack.history.undo_bytes() <= step * 3 + step / 2,
            "the stack kept too much"
        );
        let mut undone = 0;
        while stack.undo().is_ok() {
            undone += 1;
        }
        // The oldest are held as patches, and none is lost.
        assert_eq!(undone, 6);
        assert_eq!(stack.history.undo_bytes(), 0);

        // A single step larger than the budget still stays.
        let (mut tight, track) = session();
        tight.history.set_byte_budget(1);
        tight.apply(0, &[place(&track, "a", 0, 1_000_000)]).unwrap();
        tight
            .apply(1, &[place(&track, "b", 1_000_000, 1_000_000)])
            .unwrap();
        tight.undo().unwrap();
        assert_eq!(tight.undo().unwrap_err(), EditError::EmptyUndo);
    }

    #[test]
    fn a_place_naming_no_material_is_refused_and_the_draft_stays() {
        let (mut session, track) = session();
        let before = session.draft().clone();
        let stray = Request::Place {
            track_id: track.clone(),
            segment: Box::new(Segment::new("a", "nowhere", TimeRange::new(0, 1_000_000))),
        };
        assert_eq!(
            session.apply(0, &[stray]).unwrap_err(),
            EditError::MissingMaterial
        );
        assert_eq!(session.draft(), &before);
        assert_eq!(session.revision(), 0);
        session
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap();
    }

    #[test]
    fn a_closed_history_call_leaves_the_draft() {
        let (mut session, track) = session();
        let before = session.draft().clone();
        assert_eq!(session.rollback().unwrap_err(), EditError::HistoryClosed);
        assert_eq!(session.commit().unwrap_err(), EditError::HistoryClosed);
        assert_eq!(session.amend().unwrap_err(), EditError::HistoryClosed);
        assert_eq!(session.revision(), 0);
        session.begin().unwrap();
        assert_eq!(session.begin().unwrap_err(), EditError::HistoryOpen);
        assert_eq!(session.draft(), &before);
        session
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap();
        let placed = session.draft().clone();
        assert_eq!(session.begin().unwrap_err(), EditError::HistoryOpen);
        assert_eq!(session.draft(), &placed);
    }

    #[test]
    fn mute_hide_and_solo_do_not_change_volume_or_fade() {
        let (mut session, track) = session();
        let other = TrackId::new("over");
        session.draft.tracks.push(Track::main(other.clone()));
        session
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap();
        session.draft.tracks[0].segments[0].volume = 0.25;
        session.draft.materials.audio_fades.push(MaterialAudioFade {
            id: MaterialId::new("fade"),
            fade_in_duration: Micros(80_000),
            fade_out_duration: Micros(120_000),
            ..MaterialAudioFade::default()
        });
        session.draft.tracks[0].segments[0]
            .extra_material_refs
            .push(MaterialId::new("fade"));

        let mut expected = session.draft().clone();
        expected.tracks[0].attribute = TrackAttribute(TrackAttribute::MUTE);
        session
            .apply(
                1,
                &[Request::SetTrackAttribute {
                    track_id: track.clone(),
                    bit: TrackAttribute::MUTE,
                    on: true,
                }],
            )
            .unwrap();
        assert_eq!(session.draft(), &expected);
        assert_eq!(session.draft().tracks[0].segments[0].volume, 0.25);

        expected.tracks[0].attribute = TrackAttribute(TrackAttribute::MUTE | TrackAttribute::HIDE);
        session
            .apply(
                2,
                &[Request::SetTrackAttribute {
                    track_id: track.clone(),
                    bit: TrackAttribute::HIDE,
                    on: true,
                }],
            )
            .unwrap();
        assert_eq!(session.draft(), &expected);

        expected.tracks[0].attribute =
            TrackAttribute(TrackAttribute::MUTE | TrackAttribute::HIDE | TrackAttribute::SOLO);
        expected.tracks[1].attribute = TrackAttribute(TrackAttribute::MUTE_BY_SOLO);
        session
            .apply(
                3,
                &[Request::SetTrackAttribute {
                    track_id: track.clone(),
                    bit: TrackAttribute::SOLO,
                    on: true,
                }],
            )
            .unwrap();
        assert_eq!(session.draft(), &expected);
        assert_eq!(
            session.draft().materials.audio_fades[0].fade_in_duration,
            Micros(80_000)
        );

        expected.tracks[1].attribute = TrackAttribute(TrackAttribute::SOLO);
        expected.tracks[0].attribute = TrackAttribute(
            TrackAttribute::MUTE | TrackAttribute::HIDE | TrackAttribute::MUTE_BY_SOLO,
        );
        session
            .apply(
                4,
                &[
                    Request::SetTrackAttribute {
                        track_id: track.clone(),
                        bit: TrackAttribute::SOLO,
                        on: false,
                    },
                    Request::SetTrackAttribute {
                        track_id: other.clone(),
                        bit: TrackAttribute::SOLO,
                        on: true,
                    },
                ],
            )
            .unwrap();
        assert_eq!(session.draft(), &expected);

        expected.tracks[1].attribute = TrackAttribute(0);
        expected.tracks[0].attribute = TrackAttribute(TrackAttribute::MUTE | TrackAttribute::HIDE);
        session
            .apply(
                5,
                &[Request::SetTrackAttribute {
                    track_id: other,
                    bit: TrackAttribute::SOLO,
                    on: false,
                }],
            )
            .unwrap();
        assert_eq!(session.draft(), &expected);
    }

    #[test]
    fn a_missing_track_attribute_leaves_the_draft() {
        let (mut session, track) = session();
        session
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap();
        let before = session.draft().clone();
        let error = session
            .apply(
                1,
                &[
                    place(&track, "b", 1_000_000, 100_000),
                    Request::SetTrackAttribute {
                        track_id: TrackId::new("missing"),
                        bit: TrackAttribute::MUTE,
                        on: true,
                    },
                ],
            )
            .unwrap_err();
        assert_eq!(
            error,
            EditError::MissingTrack {
                id: "missing".into()
            }
        );
        assert_eq!(session.draft(), &before);
        let error = session
            .apply(
                1,
                &[Request::SetTrackAttribute {
                    track_id: track.clone(),
                    bit: 32,
                    on: true,
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::UnknownAttribute);
        assert_eq!(session.draft(), &before);

        let mut expected = before.clone();
        expected.tracks[0].attribute = TrackAttribute(TrackAttribute::MUTE_BY_SOLO);
        session
            .apply(
                1,
                &[Request::SetTrackAttribute {
                    track_id: track,
                    bit: TrackAttribute::MUTE_BY_SOLO,
                    on: true,
                }],
            )
            .unwrap();
        assert_eq!(session.draft(), &expected);
        assert_eq!(session.draft().tracks[0].segments[0].volume, 1.0);
    }

    #[test]
    fn a_failed_request_inside_a_transaction_keeps_begin() {
        let (mut session, track) = session();
        session
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap();
        session.begin().unwrap();
        let error = session
            .apply(1, &[place(&track, "b", 500_000, 500_000)])
            .unwrap_err();
        assert_eq!(
            error,
            EditError::Overlap {
                clip: "a".into(),
                by: Micros(500000),
            }
        );
        assert_eq!(session.draft().tracks[0].segments.len(), 1);
        session.rollback().unwrap();
        assert_eq!(session.draft().tracks[0].segments.len(), 1);
        assert_eq!(session.revision(), 2);
    }

    fn blend(id: &str, duration: i64, overlap: bool) -> MaterialTransition {
        MaterialTransition {
            id: MaterialId::new(id),
            duration: Micros(duration),
            is_overlap: overlap,
            ..MaterialTransition::default()
        }
    }

    /// Two touching clips `a` and `b` and a third, `c`, after a gap, with a
    /// blend on the cut between the first two.
    fn blended() -> (Session, TrackId) {
        let (mut session, track) = session();
        session
            .apply(
                0,
                &[
                    place(&track, "a", 0, 1_000_000),
                    place(&track, "b", 1_000_000, 1_000_000),
                    place(&track, "c", 5_000_000, 1_000_000),
                    Request::SetTransition {
                        segment_id: "a".into(),
                        transition: Box::new(blend("blend", 200_000, true)),
                    },
                ],
            )
            .unwrap();
        (session, track)
    }

    fn blends(session: &Session) -> Vec<(String, usize)> {
        session
            .draft()
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .map(|segment| {
                (
                    segment.id.as_str().to_owned(),
                    segment.extra_material_refs.len(),
                )
            })
            .filter(|(_, refs)| *refs > 0)
            .collect()
    }

    #[test]
    fn a_blend_is_removed_by_request_and_a_clip_without_one_refuses() {
        let (mut session, _) = blended();
        assert_eq!(blends(&session), [("a".to_owned(), 1)]);
        let before = session.draft().clone();
        let error = session
            .apply(
                1,
                &[Request::RemoveTransition {
                    segment_id: "b".into(),
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::MissingMaterial);
        assert_eq!(session.draft(), &before);
        session
            .apply(
                1,
                &[Request::RemoveTransition {
                    segment_id: "a".into(),
                }],
            )
            .unwrap();
        assert!(blends(&session).is_empty());
        assert!(session.draft().materials.transitions.is_empty());
        // Neither clip moved.
        assert_eq!(
            session.draft().tracks[0].segments[1].target,
            TimeRange::new(1_000_000, 1_000_000)
        );
        session.undo().unwrap();
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn a_blend_goes_when_its_clips_part_and_stays_while_they_meet() {
        // The incoming clip moved away, and deleted.
        for parting in [
            Request::Move {
                segment_id: "b".into(),
                track_id: TrackId::new("main"),
                start: Micros(2_000_000),
            },
            Request::Remove {
                segment_id: "b".into(),
            },
            Request::Trim {
                segment_id: "a".into(),
                edge: TrimEdge::End,
                time: Micros(900_000),
            },
        ] {
            let (mut session, track) = blended();
            let before = session.draft().clone();
            let parting = match parting {
                Request::Move {
                    segment_id, start, ..
                } => Request::Move {
                    segment_id,
                    track_id: track.clone(),
                    start,
                },
                other => other,
            };
            session.apply(1, std::slice::from_ref(&parting)).unwrap();
            assert!(blends(&session).is_empty(), "{parting:?}");
            assert!(
                session.draft().materials.transitions.is_empty(),
                "{parting:?}"
            );
            // Undo brings the blend back with the cut.
            session.undo().unwrap();
            assert_eq!(session.draft(), &before);
        }

        // An edit that leaves the cut alone leaves the blend.
        let (mut session, track) = blended();
        session
            .apply(
                1,
                &[Request::Move {
                    segment_id: "c".into(),
                    track_id: track,
                    start: Micros(7_000_000),
                }],
            )
            .unwrap();
        assert_eq!(blends(&session), [("a".to_owned(), 1)]);

        // A blend stored where no clip follows was never on a cut, so an
        // edit elsewhere does not take it.
        let (mut session, _) = blended();
        session
            .apply(
                1,
                &[
                    Request::SetTransition {
                        segment_id: "c".into(),
                        transition: Box::new(blend("alone", 100_000, false)),
                    },
                    Request::SetActive {
                        segment_id: "a".into(),
                        active: false,
                    },
                ],
            )
            .unwrap();
        assert_eq!(blends(&session).len(), 2);
    }

    #[test]
    fn a_blend_stays_on_the_outgoing_segment_and_a_split_inside_it_is_refused() {
        let (mut session, track) = session();
        let mut outgoing = Segment::new("a", "media", TimeRange::new(0, 1_000_000));
        outgoing.source_range = Some(TimeRange::new(0, 1_000_000));
        outgoing.volume = 0.4;
        session
            .apply(
                0,
                &[
                    Request::Place {
                        track_id: track.clone(),
                        segment: Box::new(outgoing),
                    },
                    place(&track, "b", 1_000_000, 1_000_000),
                ],
            )
            .unwrap();
        session
            .apply(
                1,
                &[Request::SetTransition {
                    segment_id: "a".into(),
                    transition: Box::new(blend("blend", 200_000, false)),
                }],
            )
            .unwrap();
        assert_eq!(
            session.draft().tracks[0].segments[0].target,
            TimeRange::new(0, 1_000_000)
        );
        assert_eq!(
            session.draft().tracks[0].segments[1].target,
            TimeRange::new(1_000_000, 1_000_000)
        );
        assert_eq!(session.draft().tracks[0].segments[0].volume, 0.4);
        assert_eq!(session.draft().materials.transitions[0].path, "");
        assert_eq!(
            session.draft().materials.transitions[0].duration,
            Micros(200_000)
        );
        assert!(!session.draft().materials.transitions[0].is_overlap);
        let before = session.draft().clone();
        let error = session
            .apply(
                2,
                &[Request::Split {
                    segment_id: "a".into(),
                    at: Micros(800_000),
                    right_id: "a-right".into(),
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::TransitionWindow);
        assert_eq!(session.draft(), &before);
        let error = session
            .apply(
                2,
                &[
                    Request::SetTransition {
                        segment_id: "a".into(),
                        transition: Box::new(blend("other", 10, false)),
                    },
                    Request::Split {
                        segment_id: "a".into(),
                        at: Micros(999_995),
                        right_id: "a-right".into(),
                    },
                ],
            )
            .unwrap_err();
        assert_eq!(error, EditError::TransitionWindow);
        assert_eq!(session.draft(), &before);
        session
            .apply(
                2,
                &[Request::Split {
                    segment_id: "a".into(),
                    at: Micros(700_000),
                    right_id: "a-right".into(),
                }],
            )
            .unwrap();
        let segments = &session.draft().tracks[0].segments;
        assert_eq!(segments[0].target, TimeRange::new(0, 700_000));
        assert_eq!(segments[0].source_range, Some(TimeRange::new(0, 700_000)));
        assert!(segments[0].extra_material_refs.is_empty());
        assert_eq!(segments[0].volume, 0.4);
        assert_eq!(segments[1].target, TimeRange::new(700_000, 300_000));
        assert_eq!(
            segments[1].source_range,
            Some(TimeRange::new(700_000, 300_000))
        );
        assert_eq!(
            segments[1].extra_material_refs,
            vec![MaterialId::new("blend")]
        );
        assert_eq!(segments[1].volume, 0.4);
        assert_eq!(segments[2].target.start, Micros(1_000_000));
        assert_eq!(session.draft().materials.transitions[0].path, "");
    }

    #[test]
    fn an_overlap_window_crosses_the_cut_and_a_split_there_leaves_the_draft() {
        let (mut session, track) = session();
        session
            .apply(
                0,
                &[
                    place(&track, "a", 0, 1_000_000),
                    place(&track, "b", 1_000_000, 1_000_000),
                ],
            )
            .unwrap();
        session
            .apply(
                1,
                &[Request::SetTransition {
                    segment_id: "a".into(),
                    transition: Box::new(blend("blend", 101, true)),
                }],
            )
            .unwrap();
        assert!(session.draft().materials.transitions[0].is_overlap);
        assert_eq!(
            session.draft().tracks[0].segments[0].target.end(),
            session.draft().tracks[0].segments[1].target.start
        );
        let before = session.draft().clone();
        for (segment_id, at) in [("a", 999_950_i64), ("b", 1_000_050)] {
            let error = session
                .apply(
                    2,
                    &[Request::Split {
                        segment_id: segment_id.into(),
                        at: Micros(at),
                        right_id: "right".into(),
                    }],
                )
                .unwrap_err();
            assert_eq!(error, EditError::TransitionWindow);
            assert_eq!(session.draft(), &before);
        }
    }

    #[test]
    fn a_hard_cut_keeps_a_missing_package_and_still_splits() {
        let (mut session, track) = session();
        session
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap();
        session
            .apply(
                1,
                &[Request::SetTransition {
                    segment_id: "a".into(),
                    transition: Box::new(blend("blend", 0, false)),
                }],
            )
            .unwrap();
        session
            .apply(
                2,
                &[Request::Split {
                    segment_id: "a".into(),
                    at: Micros(400_000),
                    right_id: "a-right".into(),
                }],
            )
            .unwrap();
        assert_eq!(session.draft().materials.transitions[0].duration, Micros(0));
        assert_eq!(session.draft().materials.transitions[0].path, "");
        assert_eq!(
            session.draft().tracks[0].segments[0].target,
            TimeRange::new(0, 400_000)
        );
        assert_eq!(
            session.draft().tracks[0].segments[1].target,
            TimeRange::new(400_000, 600_000)
        );
        assert_eq!(
            session.draft().tracks[0].segments[1].extra_material_refs,
            vec![MaterialId::new("blend")]
        );
    }

    #[test]
    fn a_negative_duration_is_stored_and_played_as_a_hard_cut() {
        let (mut session, track) = session();
        session
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap();
        session
            .apply(
                1,
                &[Request::SetTransition {
                    segment_id: "a".into(),
                    transition: Box::new(blend("blend", -5, true)),
                }],
            )
            .unwrap();
        let stored = session.draft().clone();
        session
            .apply(
                2,
                &[Request::Split {
                    segment_id: "a".into(),
                    at: Micros(500_000),
                    right_id: "a-right".into(),
                }],
            )
            .unwrap();
        assert_eq!(
            session.draft().materials.transitions,
            stored.materials.transitions
        );
        assert_eq!(
            session.draft().materials.transitions[0].duration,
            Micros(-5)
        );
    }

    #[test]
    fn a_locked_track_refuses_the_blend_and_the_split() {
        let (mut session, track) = session();
        session
            .apply(0, &[place(&track, "a", 0, 1_000_000)])
            .unwrap();
        session.draft.tracks[0].attribute = TrackAttribute(TrackAttribute::LOCK);
        let before = session.draft().clone();
        let error = session
            .apply(
                1,
                &[Request::SetTransition {
                    segment_id: "a".into(),
                    transition: Box::new(blend("blend", 10, false)),
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::LockedTrack);
        assert_eq!(session.draft(), &before);
        let error = session
            .apply(
                1,
                &[Request::Split {
                    segment_id: "a".into(),
                    at: Micros(400_000),
                    right_id: "a-right".into(),
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::LockedTrack);
        assert_eq!(session.draft(), &before);
    }
}
