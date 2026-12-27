//! Compound clips in the window: make one from the selection, open it to
//! edit what is inside, go back, and ungroup it.
//!
//! An open compound clip swaps the window's session for one on its inside
//! draft; the project's session waits underneath. Back stores the inside
//! on the compound clip as one undo step. A save while inside writes the
//! whole project with the inside as it is now.

use std::borrow::Cow;
use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;

use cutlass_model::{Draft, MaterialId, MaterialRef, Micros, SegmentId, TrackType};
use cutlass_session::{EditError, Request, SavedHistory, Session};

use super::multicam::inside_words;
use super::{Shell, ShellError, locate};

/// A level the window went into: the session it left, the compound clip
/// it opened, and where the playhead was.
pub(crate) struct Outer {
    session: Session,
    segment_id: SegmentId,
    material_id: MaterialId,
    /// The inside as it was opened, so Back stores it only when it moved.
    opened: Draft,
    playhead: Micros,
    saved: Option<(u64, Instant)>,
}

/// The open inside as the preview draws it while the levels above have a
/// camera: a copy seeing through it, and the frames drawn from that copy.
#[derive(Default)]
pub(crate) struct Lent {
    /// What the copy was made from and the copy.
    made: RefCell<Option<(LentKey, Rc<Session>)>>,
    /// Pictures of the copy, apart from the timeline's.
    pub(crate) cache: RefCell<cutlass_playback::FrameCache>,
}

/// What makes one copy differ from another. Not the time: while the camera
/// and the inside run at one pace, one copy shows them all the way.
#[derive(PartialEq, Eq)]
struct LentKey {
    draft: String,
    revision: u64,
    /// The level the camera clip is on, outermost 0, and the clip.
    camera: (usize, SegmentId),
    /// How far the inside's time is from that level's, in microseconds:
    /// where the camera clip lies on the copy.
    shift: i64,
}

impl Shell {
    /// The selected clip plays a compound draft: its material and inside.
    /// A template clip is not one: it is closed, and is never opened or
    /// ungrouped.
    fn selected_compound(&self) -> Option<(SegmentId, MaterialId, Draft)> {
        let draft = self.draft()?;
        let id = self.selected()?;
        let (segment, _) = locate(draft, id)?;
        match draft.materials.get(segment.material_id.as_str())? {
            MaterialRef::Draft(material) if !material.template => Some((
                segment.id.clone(),
                material.id.clone(),
                material.draft.as_deref()?.clone(),
            )),
            _ => None,
        }
    }

    /// The selected clip is a compound clip.
    #[must_use]
    pub fn compound_selected(&self) -> bool {
        self.selected_compound().is_some()
    }

    /// Refuse to replace the file of the selected clip when it plays none:
    /// a clip made of other clips. Say what to do instead. Asked before a
    /// file is chosen, as no file will do.
    pub fn ensure_replaceable(&self) -> Result<(), ShellError> {
        let made_of = self.draft().zip(self.selected()).and_then(|(draft, id)| {
            let (segment, _) = locate(draft, id)?;
            match draft.materials.get(segment.material_id.as_str())? {
                MaterialRef::Draft(material) => Some(material),
                _ => None,
            }
        });
        let words = match made_of {
            None => return Ok(()),
            Some(material) if material.template => {
                "a template clip has no file of its own to replace"
            }
            Some(material) if material.multicam.is_some() => {
                "a multi-camera clip has no file of its own; open it, right-click a camera's clip and choose Replace clip"
            }
            Some(_) => {
                "a compound clip has no file of its own; open it, right-click a clip in it and choose Replace clip"
            }
        };
        Err(ShellError::Unavailable(words.to_owned()))
    }

    /// The titles inside the selected compound clip, which its Text tab
    /// shows; empty for any other clip.
    #[must_use]
    pub fn compound_texts(&self) -> Vec<cutlass_editor::CompoundText> {
        match (self.draft(), self.selected()) {
            (Some(draft), Some(id)) => cutlass_editor::compound_texts(draft, id),
            _ => Vec::new(),
        }
    }

    /// Set the words of the title `text` inside the compound clip `clip`,
    /// as one undo step. Unchanged words change nothing.
    pub fn set_compound_text(
        &mut self,
        clip: &SegmentId,
        text: &SegmentId,
        words: &str,
    ) -> Result<(), ShellError> {
        self.refuse_locked(clip)?;
        let draft = self.session_draft()?;
        match cutlass_editor::compound_text_request(draft, clip, text, words) {
            Some(request) => self.apply(request),
            None => Ok(()),
        }
    }

    /// The draft of each level above the open compound clip, the project
    /// first; none on the project.
    pub(super) fn outer_drafts(&self) -> impl Iterator<Item = &Draft> + Clone {
        self.outer.iter().map(|outer| outer.session.draft())
    }

    /// How many compound clips deep the window is: 0 on the project.
    #[must_use]
    pub fn compound_depth(&self) -> usize {
        self.outer.len()
    }

    /// Make the selected clips one compound clip, and select it.
    pub fn create_compound(&mut self) -> Result<(), ShellError> {
        if self.selection.is_empty() {
            return Err(ShellError::Unavailable("nothing is selected".to_owned()));
        }
        for id in self.selection.clone() {
            self.refuse_locked(&id)?;
        }
        let segment_id = SegmentId::new(self.fresh("compound"));
        let material_id = MaterialId::new(self.fresh("inside"));
        self.apply(Request::CreateCompound {
            segment_ids: self.selection.clone(),
            segment_id: segment_id.clone(),
            material_id,
        })?;
        self.select(Some(segment_id));
        Ok(())
    }

    /// Whether the selected compound clip is drawn frameless, as a group;
    /// `None` when no compound clip is selected.
    #[must_use]
    pub fn frameless(&self) -> Option<bool> {
        let (segment_id, _, _) = self.selected_compound()?;
        let (segment, _) = locate(self.draft()?, &segment_id)?;
        Some(segment.frameless)
    }

    /// Draw the selected compound clip frameless when `on`: its clips
    /// straight onto the canvas through its pose. One undo step.
    pub fn set_frameless(&mut self, on: bool) -> Result<(), ShellError> {
        let (segment_id, _, _) = self
            .selected_compound()
            .ok_or_else(|| ShellError::Unavailable("pick a compound clip".to_owned()))?;
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetFrameless { segment_id, on })
    }

    /// Put the selected compound clip's clips back on the timeline.
    pub fn ungroup_compound(&mut self) -> Result<(), ShellError> {
        let (segment_id, _, _) = self
            .selected_compound()
            .ok_or_else(|| ShellError::Unavailable("pick a compound clip".to_owned()))?;
        self.refuse_locked(&segment_id)?;
        self.apply(Request::Ungroup { segment_id })?;
        self.select(None);
        Ok(())
    }

    /// Edit the inside of the selected compound clip in the window.
    pub fn open_compound(&mut self) -> Result<(), ShellError> {
        let (segment_id, material_id, inside) = self
            .selected_compound()
            .ok_or_else(|| ShellError::Unavailable("pick a compound clip".to_owned()))?;
        let multicam = self.multicam().is_some();
        if self.unsaved() {
            self.save()?;
        }
        let session = self.session.take().ok_or(ShellError::NoProject)?;
        // The inside counts from its own start: a revision read from the
        // project, or from an earlier visit, is not one of its revisions.
        // It is also told how many compound clips it is inside of, so an
        // edit that would nest the project too deep is refused where it
        // is made and not when the project is saved.
        let mut opened = Session::open(inside.clone())
            .starting_at(super::opening_revision())
            .under(session.levels_above() + 1);
        opened.set_linkage(session.linkage());
        let opened_at = opened.revision();
        self.outer.push(Outer {
            session,
            segment_id,
            material_id,
            opened: inside,
            playhead: self.playhead,
            saved: self.saved,
        });
        self.session = Some(opened);
        self.saved = Some((opened_at, Instant::now()));
        self.swapped(Micros(0));
        if multicam {
            self.set_notice(inside_words::OPENED.to_owned());
        }
        Ok(())
    }

    /// Leave the open compound clip. What changed inside is stored on it as
    /// one undo step, and the compound clip is selected again. When the
    /// inside cannot be stored the window stays in it, with every edit of
    /// the visit and its undo steps: they are nowhere else yet.
    pub fn close_compound(&mut self) -> Result<(), ShellError> {
        let outer = self
            .outer
            .pop()
            .ok_or_else(|| ShellError::Unavailable("no compound clip is open".to_owned()))?;
        let Some(inner) = self.session.take() else {
            self.outer.push(outer);
            return Err(ShellError::NoProject);
        };
        let inside = inner.draft().clone();
        let (inner_saved, inner_playhead) = (self.saved, self.playhead);
        let Outer {
            session,
            segment_id,
            material_id,
            opened,
            playhead,
            saved,
        } = outer;
        self.session = Some(session);
        self.saved = saved;
        self.swapped(playhead);
        let mut said = None;
        if inside != opened {
            let before = self.session_draft()?.clone();
            let stored = self.apply(Request::SetInside {
                material_id: material_id.clone(),
                inside: Box::new(inside.clone()),
            });
            if let Err(error) = stored {
                if let Some(session) = self.session.take() {
                    self.outer.push(Outer {
                        session,
                        segment_id,
                        material_id,
                        opened,
                        playhead,
                        saved,
                    });
                }
                self.session = Some(inner);
                self.saved = inner_saved;
                self.swapped(inner_playhead);
                return Err(error);
            }
            let after = self.session_draft()?;
            said = inside_words::back(&before, &inside, after, &material_id);
        }
        self.select(Some(segment_id));
        if let Some(said) = said {
            self.set_notice(said);
        }
        Ok(())
    }

    /// Each open level's time while the inside is at `time`, outermost
    /// first: where its compound clip shows that picture. `None` when a
    /// level's clip shows no picture of it, or is put in 3D itself (a
    /// card, whose camera does not reach inside).
    fn outer_times(&self, time: Micros) -> Option<Vec<Micros>> {
        let mut times = vec![time];
        for outer in self.outer.iter().rev() {
            let draft = outer.session.draft();
            let (segment, _) = locate(draft, &outer.segment_id)?;
            if segment.clip.space.on {
                return None;
            }
            let map = cutlass_engine::placement_of(draft, segment).ok()?;
            let inside = *times.last()?;
            times.push(cutlass_engine::timeline_for_source(&map, inside)?);
        }
        times.reverse();
        Some(times)
    }

    /// `inside`, the open inside at `time`, seen through the camera seeing
    /// the project there, lent down through every open level, so its clips
    /// in 3D keep the depth the project shows them at. `None` on the
    /// project, or when no camera reaches the inside then (no camera
    /// above, a clip in 3D on the way, or a camera row of its own).
    pub(super) fn lent_inside(&self, inside: &Draft, time: Micros) -> Option<Draft> {
        let times = self.outer_times(time)?;
        let mut seen: Option<Draft> = None;
        for (level, outer) in self.outer.iter().enumerate() {
            let parent = seen.as_ref().unwrap_or_else(|| outer.session.draft());
            let child = match self.outer.get(level + 1) {
                Some(next) => next.session.draft(),
                None => inside,
            };
            let (&at, &child_at) = (times.get(level)?, times.get(level + 1)?);
            seen = cutlass_model::lend_camera(parent, at, child, child_at);
        }
        seen
    }

    /// The camera clip [`Self::lent_inside`] lends `inside` when the levels
    /// are at `times`, and the level it is on: the nearest with a camera
    /// row, whose camera is the one lent down from there. `None` where
    /// that lends nothing.
    fn lent_camera(&self, inside: &Draft, times: &[Micros]) -> Option<(usize, SegmentId)> {
        let has_row = |draft: &Draft| {
            let mut kinds = draft.tracks.iter().map(|track| &track.kind);
            kinds.any(|kind| *kind == TrackType::Camera)
        };
        if has_row(inside) {
            return None;
        }
        let mut levels = self.outer.iter().zip(times).enumerate().rev();
        let (level, (outer, &time)) =
            levels.find(|(_, (outer, _))| has_row(outer.session.draft()))?;
        let clip = cutlass_model::camera_clip_at(outer.session.draft(), time)?;
        Some((level, clip.clone()))
    }

    /// The open draft as clips are seen on the preview at the playhead:
    /// inside a compound clip, through the project's camera.
    pub(super) fn seen_draft(&self) -> Option<Cow<'_, Draft>> {
        let draft = self.draft()?;
        Some(match self.lent_inside(draft, self.playhead) {
            Some(lent) => Cow::Owned(lent),
            None => Cow::Borrowed(draft),
        })
    }

    /// The session the preview draws `base` from at `time` inside a
    /// compound clip a camera above reaches, and its frames: a copy made
    /// again only when `base` changes, another camera clip takes over, or
    /// the inside runs at another pace than the camera, as in a compound
    /// clip sped up. `None` on the project or where no camera reaches.
    pub(super) fn lent_session(&self, base: &Session, time: Micros) -> Option<Rc<Session>> {
        let times = self.outer_times(time)?;
        let camera = self.lent_camera(base.draft(), &times)?;
        let key = LentKey {
            draft: base.draft().id.to_string(),
            revision: base.revision(),
            shift: time.0.checked_sub(times.get(camera.0)?.0)?,
            camera,
        };
        if let Some((made, session)) = self.lent.made.borrow().as_ref()
            && *made == key
        {
            return Some(Rc::clone(session));
        }
        let mut copy = self.lent_inside(base.draft(), time)?;
        // Its own id per copy, so a picture drawn from one is never taken
        // for another's.
        let (level, clip) = &key.camera;
        copy.id = format!(
            "{}-lent-{}-{}-{level}-{}",
            key.draft,
            key.revision,
            key.shift,
            clip.as_str()
        )
        .into();
        // The frames' open files stay: those the new copy reads the same
        // way are used again.
        let session = Rc::new(Session::open(copy));
        *self.lent.made.borrow_mut() = Some((key, Rc::clone(&session)));
        Some(session)
    }

    /// The project's draft with every open inside stored in place: what a
    /// save writes. An inside a level above cannot hold is refused with
    /// the reason, as Back from it would be.
    pub(super) fn root_draft(&self) -> Result<Draft, ShellError> {
        let session = self.session.as_ref().ok_or(ShellError::NoProject)?;
        let mut draft = session.draft().clone();
        for outer in self.outer.iter().rev() {
            draft =
                cutlass_editor::try_with_inside(outer.session.draft(), &outer.material_id, draft)
                    .map_err(ShellError::Edit)?;
        }
        Ok(draft)
    }

    /// The project's undo history as a save writes it beside
    /// [`Self::root_draft`]: the project session's, and while a compound
    /// clip is open, one more step back to that session's draft, the step
    /// Back would make.
    pub(super) fn root_history(&self) -> Option<SavedHistory> {
        match self.outer.first() {
            None => Some(self.session.as_ref()?.history_to_save()),
            Some(root) => Some(
                root.session
                    .history_to_save()
                    .with_draft(root.session.draft().clone()),
            ),
        }
    }

    /// Forget the undo history of every level a compound clip was opened
    /// from.
    pub(super) fn clear_outer_histories(&mut self) -> Result<(), EditError> {
        for outer in &mut self.outer {
            outer.session.clear_history()?;
        }
        Ok(())
    }

    /// Drop the copy lent the camera above it, and what was drawn from it.
    pub(super) fn forget_lent(&self) {
        *self.lent.made.borrow_mut() = None;
        self.lent.cache.borrow_mut().clear();
    }

    /// The window shows another session now: what it drew and played for
    /// the last one goes.
    fn swapped(&mut self, playhead: Micros) {
        self.pause();
        self.lanes_cache.replace(None);
        self.cut_draft.take();
        self.bars_cache.replace(None);
        self.preview_cache.borrow_mut().clear();
        self.angles.rest();
        self.forget_lent();
        self.transport.forget_mixer();
        self.transport.forget_files();
        self.selection.clear();
        self.clip_menu = None;
        self.cancel_clip_drag();
        self.selected_marker = None;
        self.selected_beat = None;
        self.marks.clear();
        self.playhead = playhead;
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Draft, MaterialRef, MaterialVideo, Micros, Segment, SegmentId, TimeRange};
    use cutlass_store::Folder;

    use crate::shell::tests::{Temp, shell};

    fn project(temp: &Temp) -> crate::shell::Shell {
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("v");
        video.kind = "video".to_owned();
        video.duration = Micros(20_000_000);
        draft.materials.videos.push(video);
        for (id, start) in [("a", 0), ("b", 2_000_000), ("c", 4_000_000)] {
            let mut clip = Segment::new(id, "v", TimeRange::new(start, 2_000_000));
            clip.source_range = Some(TimeRange::new(0, 2_000_000));
            draft.tracks[0].segments.push(clip);
        }
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop
    }

    /// How many compound clips are inside each other in `draft`.
    fn depth(draft: &Draft) -> usize {
        let insides = draft.materials.drafts.iter();
        insides
            .map(|material| 1 + material.draft.as_deref().map_or(0, depth))
            .max()
            .unwrap_or(0)
    }

    fn ids(desktop: &crate::shell::Shell) -> Vec<String> {
        desktop.draft().unwrap().tracks[0]
            .segments
            .iter()
            .map(|segment| segment.id.as_str().to_owned())
            .collect()
    }

    /// Each compound is made inside the last one, open for editing. Making
    /// one too deep is refused there, not when Back stores what was made.
    #[test]
    fn compounds_made_inside_open_ones_go_as_deep_as_the_project_can() {
        let temp = Temp::new();
        let mut desktop = project(&temp);
        desktop.select(Some(SegmentId::new("a")));
        for _ in 0..cutlass_session::MAX_NESTED {
            desktop.create_compound().unwrap();
            desktop.open_compound().unwrap();
            let clip = desktop.draft().unwrap().tracks[0].segments[0].id.clone();
            desktop.select(Some(clip));
        }
        assert!(desktop.create_compound().is_err());
        desktop.save().unwrap();
        cutlass_store::open(&temp.path).unwrap();
        for _ in 0..cutlass_session::MAX_NESTED {
            desktop.close_compound().unwrap();
        }
        assert_eq!(desktop.compound_depth(), 0);
    }

    #[test]
    fn a_save_inside_a_compound_clip_keeps_the_way_back_out_and_past_it() {
        let temp = Temp::new();
        let mut desktop = project(&temp);
        let before = desktop.draft().unwrap().clone();
        desktop.select(Some(SegmentId::new("a")));
        desktop.toggle_selected(SegmentId::new("b"));
        desktop.create_compound().unwrap();
        let grouped = desktop.draft().unwrap().clone();
        desktop.open_compound().unwrap();
        desktop
            .apply(cutlass_session::Request::SetOpacity {
                segment_id: SegmentId::new("a"),
                opacity: 0.5,
            })
            .unwrap();
        desktop.save().unwrap();
        drop(desktop);

        let mut reopened = shell();
        reopened.open_folder(&temp.path).unwrap();
        // The project opens with the inside as it was saved, and one undo
        // goes back to before the change inside, as Back then undo would.
        let saved = reopened.draft().unwrap().clone();
        assert_ne!(saved, grouped);
        reopened.undo().unwrap();
        assert_eq!(reopened.draft().unwrap(), &grouped);
        reopened.undo().unwrap();
        assert_eq!(reopened.draft().unwrap(), &before);
        reopened.redo().unwrap();
        reopened.redo().unwrap();
        assert_eq!(reopened.draft().unwrap(), &saved);
    }

    #[test]
    fn a_compound_of_titles_shows_and_changes_their_words() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        let mut row = cutlass_model::Track::main("words");
        row.kind = cutlass_model::TrackType::Text;
        for (id, words, start) in [("one", "Hello", 0), ("two", "World", 2_000_000)] {
            let mut text = cutlass_model::MaterialText::new(format!("{id}-m"));
            text.set_words(words);
            draft.materials.texts.push(text);
            row.segments.push(Segment::new(
                id,
                format!("{id}-m"),
                TimeRange::new(start, 2_000_000),
            ));
        }
        draft.tracks.insert(0, row);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        // A title alone has no compound texts.
        desktop.select(Some(SegmentId::new("one")));
        assert!(desktop.compound_texts().is_empty());
        desktop.toggle_selected(SegmentId::new("two"));
        desktop.create_compound().unwrap();
        let compound = desktop.selected().cloned().unwrap();
        let words = |desktop: &crate::shell::Shell| -> Vec<String> {
            desktop
                .compound_texts()
                .into_iter()
                .map(|text| text.words)
                .collect()
        };
        assert_eq!(words(&desktop), ["Hello", "World"]);
        desktop
            .set_compound_text(&compound, &SegmentId::new("two"), "There")
            .unwrap();
        assert_eq!(words(&desktop), ["Hello", "There"]);
        desktop.undo().unwrap();
        assert_eq!(words(&desktop), ["Hello", "World"]);
    }

    #[test]
    fn an_opened_compound_is_seen_through_the_projects_camera() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 160;
        draft.canvas_config.height = 90;
        let mut video = MaterialVideo::new("v");
        video.path = "clip.mp4".to_owned();
        (video.width, video.height) = (160, 90);
        video.duration = Micros(5_000_000);
        draft.materials.videos.push(video);
        let mut card = Segment::new("card", "v", TimeRange::new(0, 5_000_000));
        card.source_range = Some(TimeRange::new(0, 5_000_000));
        card.clip.space.on = true;
        card.clip.space.z = -0.3;
        card.clip.space.rotation_y = 30.0;
        draft.tracks[0].segments.push(card);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.add_camera("camera:cutlass-camera-push-in").unwrap();
        desktop.set_camera_pan(-20.0).unwrap();
        let card = SegmentId::new("card");
        desktop.seek(Micros(1_000_000));
        let seen = |desktop: &crate::shell::Shell| desktop.stage_box(&card).unwrap().seen.unwrap();
        let outside = seen(&desktop);
        desktop.select(Some(card.clone()));
        desktop.create_compound().unwrap();
        desktop.seek(Micros(1_000_000));
        let parent = desktop.preview_bytes().unwrap();
        desktop.open_compound().unwrap();
        // The inside has no camera of its own: the project's one sees it,
        // as the project shows it at the same time.
        assert!(
            desktop
                .draft()
                .unwrap()
                .tracks
                .iter()
                .all(|track| track.kind != cutlass_model::TrackType::Camera)
        );
        desktop.seek(Micros(1_000_000));
        let inside = seen(&desktop);
        for (a, b) in inside
            .corners
            .unwrap()
            .iter()
            .zip(outside.corners.unwrap().iter())
        {
            assert!(
                (a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6,
                "{inside:?} {outside:?}"
            );
        }
        let picture = desktop.preview_bytes().unwrap();
        assert_eq!(picture.rgba, parent.rgba, "drawn as the project shows it");
        // The map shows that camera turned, but not as a clip here to move.
        let camera = desktop
            .scene_map(cutlass_editor::MapView::Top)
            .unwrap()
            .camera;
        assert!(camera.look[0].abs() > 0.1, "{camera:?}");
        assert_eq!(camera.segment_id, None);
        // A compound inside it is seen through the same camera, lent down
        // both levels.
        desktop.select(Some(card.clone()));
        desktop.create_compound().unwrap();
        desktop.open_compound().unwrap();
        assert_eq!(desktop.compound_depth(), 2);
        desktop.seek(Micros(1_000_000));
        let deeper = seen(&desktop);
        for (a, b) in deeper
            .corners
            .unwrap()
            .iter()
            .zip(outside.corners.unwrap().iter())
        {
            assert!(
                (a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6,
                "{deeper:?}"
            );
        }
        assert_eq!(desktop.preview_bytes().unwrap().rgba, parent.rgba);
        desktop.close_compound().unwrap();
        // Back on the project, nothing lent stays.
        desktop.close_compound().unwrap();
        assert!(
            desktop
                .draft()
                .unwrap()
                .tracks
                .iter()
                .all(|track| { track.id.as_str() != cutlass_model::LENT_CAMERA_ROW })
        );
    }

    /// The copy was made again for every time drawn, and each one opened
    /// every media file inside again.
    #[test]
    fn playing_inside_under_the_projects_camera_keeps_one_copy() {
        let temp = Temp::new();
        let mut desktop = project(&temp);
        desktop.add_camera("camera:cutlass-camera-push-in").unwrap();
        desktop.select(Some(SegmentId::new("a")));
        desktop.toggle_selected(SegmentId::new("b"));
        desktop.create_compound().unwrap();
        desktop.open_compound().unwrap();
        let copy_at = |desktop: &crate::shell::Shell, time: i64| {
            let session = desktop.session.as_ref().unwrap();
            desktop.lent_session(session, Micros(time))
        };
        let first = copy_at(&desktop, 100_000).expect("a camera reaches the inside");
        for frame in 1..10 {
            let next = copy_at(&desktop, 100_000 + frame * 33_333).unwrap();
            assert!(std::rc::Rc::ptr_eq(&first, &next), "frame {frame}");
            // One copy shows what a copy made for that time would.
            let time = Micros(100_000 + frame * 33_333);
            let inside = desktop.draft().unwrap();
            let fresh = desktop.lent_inside(inside, time).unwrap();
            assert_eq!(
                cutlass_model::camera_at(first.draft(), time),
                cutlass_model::camera_at(&fresh, time)
            );
        }
    }

    /// What a job lands (a matte, a depth map, a proxy) changes no revision,
    /// so the one copy now kept through play went on drawing the clip as
    /// it was first read, until the next edit. A file that turns up stands
    /// in here for what a job writes.
    #[test]
    fn a_redraw_reads_the_files_again_inside_under_the_projects_camera() {
        let temp = Temp::new();
        let picture = temp.path.join("late.png");
        let mut draft = Draft::empty("draft");
        (draft.canvas_config.width, draft.canvas_config.height) = (64, 64);
        let mut still = MaterialVideo::new("v");
        still.kind = "photo".to_owned();
        still.path = picture.to_string_lossy().into_owned();
        (still.width, still.height) = (16, 16);
        draft.materials.videos.push(still);
        for (id, start) in [("a", 0), ("b", 2_000_000)] {
            let mut clip = Segment::new(id, "v", TimeRange::new(start, 2_000_000));
            clip.source_range = Some(TimeRange::new(0, 2_000_000));
            draft.tracks[0].segments.push(clip);
        }
        draft.duration = Micros(4_000_000);
        let folder = temp.path.join("project");
        Folder::new(draft).save(&folder).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&folder).unwrap();
        desktop.add_camera("camera:cutlass-camera-push-in").unwrap();
        desktop.select(Some(SegmentId::new("a")));
        desktop.toggle_selected(SegmentId::new("b"));
        desktop.create_compound().unwrap();
        desktop.open_compound().unwrap();
        desktop.seek(Micros(500_000));
        let session = desktop.session.as_ref().unwrap();
        let copy = desktop.lent_session(session, Micros(500_000));
        let copy = copy.expect("a camera reaches the inside");
        let without = desktop.preview_bytes().unwrap().rgba;

        let pattern = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        std::fs::copy(pattern, &picture).unwrap();
        desktop.redraw_preview();
        let with = desktop.preview_bytes().unwrap().rgba;
        assert!(with != without, "the clip is still drawn as first read");
        // The copy itself stays: only what it read is read again.
        let session = desktop.session.as_ref().unwrap();
        let after = desktop.lent_session(session, Micros(500_000)).unwrap();
        assert!(std::rc::Rc::ptr_eq(&copy, &after));
        // And it is the picture a window that never saw the file missing
        // draws there.
        desktop.forget_lent();
        desktop.redraw_preview();
        assert!(desktop.preview_bytes().unwrap().rgba == with);
    }

    /// An inside emptied to be built again, or cut shorter than where its
    /// trimmed clip starts, was refused on the way out: every save failed
    /// with "no project is open", and Back dropped the visit's edits.
    #[test]
    fn an_emptied_or_shortened_inside_still_saves_and_goes_back_with_its_edits() {
        let temp = Temp::new();
        let mut desktop = project(&temp);
        desktop.select(Some(SegmentId::new("a")));
        desktop.toggle_selected(SegmentId::new("b"));
        desktop.create_compound().unwrap();
        let compound = desktop.selected().cloned().unwrap();
        let material_of = |draft: &Draft| draft.tracks[0].segments[0].material_id.clone();
        let inside_clips = |draft: &Draft| {
            let Some(MaterialRef::Draft(material)) =
                draft.materials.get(material_of(draft).as_str())
            else {
                panic!("the project lost its compound clip");
            };
            material.draft.as_ref().unwrap().tracks[0].segments.len()
        };
        // Cut the compound clip to start 3 s into its inside, then cut
        // the inside to 2 s: it no longer reaches where the clip starts.
        desktop
            .apply(cutlass_session::Request::Trim {
                segment_id: compound.clone(),
                edge: cutlass_session::TrimEdge::Start,
                time: Micros(3_000_000),
            })
            .unwrap();
        let trimmed = desktop.draft().unwrap().tracks[0].segments[0].clone();
        assert_eq!(
            trimmed.source_range,
            Some(TimeRange::new(3_000_000, 1_000_000))
        );
        desktop.select(Some(compound.clone()));
        desktop.open_compound().unwrap();
        desktop.select(Some(SegmentId::new("b")));
        desktop.remove_selected().unwrap();
        desktop.save().unwrap();
        assert!(!desktop.unsaved());
        let saved = cutlass_store::open(&temp.path).unwrap().folder.draft;
        assert_eq!(inside_clips(&saved), 1);
        // Then everything: an empty inside, to build again.
        desktop.select(Some(SegmentId::new("a")));
        desktop.remove_selected().unwrap();
        assert!(ids(&desktop).is_empty());
        desktop.save().unwrap();
        let saved = cutlass_store::open(&temp.path).unwrap().folder.draft;
        assert_eq!(inside_clips(&saved), 0);
        desktop.close_compound().unwrap();
        assert_eq!(desktop.compound_depth(), 0);
        assert_eq!(desktop.selected(), Some(&compound));
        let draft = desktop.draft().unwrap();
        assert_eq!(inside_clips(draft), 0);
        // The clip keeps its place and its cut, with nothing to play.
        assert_eq!(draft.tracks[0].segments[0], trimmed);
        // Back is one undo step, and the inside is whole again.
        desktop.undo().unwrap();
        assert_eq!(inside_clips(desktop.draft().unwrap()), 2);
        desktop.redo().unwrap();
        desktop.save().unwrap();
        drop(desktop);
        // The saved project opens, and the emptied clip mixes as silence.
        let mut reopened = shell();
        reopened.open_folder(&temp.path).unwrap();
        assert_eq!(inside_clips(reopened.draft().unwrap()), 0);
        assert_eq!(reopened.draft().unwrap().tracks[0].segments[0], trimmed);
        reopened.measure_mix(None, None).unwrap();
    }

    /// Back stores the inside on the project. When that is refused, the
    /// window stays inside with the visit's edits and their undo steps.
    /// Sixteen deep with the outermost open, one more compound clip inside
    /// was let through, as the inside alone is fifteen deep. The project
    /// was then seventeen: every save said no project was open, and Back
    /// was refused.
    #[test]
    fn a_compound_clip_made_inside_an_open_one_counts_the_levels_above() {
        let temp = Temp::new();
        let mut desktop = project(&temp);
        desktop.select(Some(SegmentId::new("a")));
        for _ in 0..16 {
            desktop.create_compound().unwrap();
        }
        desktop.save().unwrap();
        let outermost = desktop.selected().unwrap().clone();
        assert_eq!(depth(desktop.draft().unwrap()), 16);
        // On the project a seventeenth is refused, as before.
        assert_eq!(
            desktop.create_compound().unwrap_err().to_string(),
            "compound clips nest at most 16 deep"
        );

        desktop.open_compound().unwrap();
        let inner = desktop.draft().unwrap().tracks[0].segments[0].id.clone();
        desktop.select(Some(inner.clone()));
        desktop
            .apply(cutlass_session::Request::SetOpacity {
                segment_id: inner.clone(),
                opacity: 0.25,
            })
            .unwrap();
        // The one more is refused here, by name, and nothing changes.
        let inside = desktop.draft().unwrap().clone();
        assert_eq!(
            desktop.create_compound().unwrap_err().to_string(),
            "compound clips nest at most 16 deep"
        );
        assert_eq!(desktop.draft().unwrap(), &inside);
        // So the visit still saves, and goes back with its edit.
        desktop.save().unwrap();
        desktop.close_compound().unwrap();
        assert_eq!(desktop.compound_depth(), 0);
        assert_eq!(desktop.selected(), Some(&outermost));
        desktop.save().unwrap();
        drop(desktop);
        let mut reopened = shell();
        reopened.open_folder(&temp.path).unwrap();
        let saved = reopened.draft().unwrap();
        assert_eq!(depth(saved), 16);
        let stored = saved
            .materials
            .drafts
            .iter()
            .filter_map(|material| material.draft.as_deref())
            .find(|inside| depth(inside) == 15)
            .unwrap();
        assert!(
            (stored.tracks[0].segments[0].clip.alpha - 0.25).abs() < 1e-6,
            "the edit made inside is in the saved project"
        );

        // Two levels open count two: fourteen inside, and no more.
        reopened.select(Some(outermost));
        reopened.open_compound().unwrap();
        let second = reopened.draft().unwrap().tracks[0].segments[0].id.clone();
        reopened.select(Some(second));
        reopened.open_compound().unwrap();
        assert_eq!(reopened.compound_depth(), 2);
        let third = reopened.draft().unwrap().tracks[0].segments[0].id.clone();
        reopened.select(Some(third));
        assert_eq!(
            reopened.create_compound().unwrap_err().to_string(),
            "compound clips nest at most 16 deep"
        );
        reopened.save().unwrap();
        reopened.close_compound().unwrap();
        reopened.close_compound().unwrap();
    }

    /// A save that cannot store the open inside says why, where it said
    /// no project was open.
    #[test]
    fn a_save_that_cannot_store_the_inside_says_why() {
        let temp = Temp::new();
        let mut desktop = project(&temp);
        desktop.select(Some(SegmentId::new("a")));
        desktop.create_compound().unwrap();
        desktop.open_compound().unwrap();
        // The project no longer has the material the inside belongs to.
        desktop.outer[0].material_id = "gone".into();
        desktop
            .apply(cutlass_session::Request::SetOpacity {
                segment_id: SegmentId::new("a"),
                opacity: 0.5,
            })
            .unwrap();
        let error = desktop.save().unwrap_err().to_string();
        assert_ne!(error, "no project is open");
        assert_eq!(error, desktop.close_compound().unwrap_err().to_string());
    }

    #[test]
    fn a_way_back_that_cannot_store_the_inside_keeps_the_visit() {
        let temp = Temp::new();
        let mut desktop = project(&temp);
        desktop.select(Some(SegmentId::new("a")));
        desktop.toggle_selected(SegmentId::new("b"));
        desktop.create_compound().unwrap();
        let compound = desktop.selected().cloned().unwrap();
        desktop.open_compound().unwrap();
        desktop.select(Some(SegmentId::new("b")));
        desktop.remove_selected().unwrap();
        desktop.seek(Micros(1_000_000));
        // The project no longer has the material the inside belongs to.
        let material = std::mem::replace(&mut desktop.outer[0].material_id, "gone".into());
        assert!(desktop.close_compound().is_err());
        assert_eq!(desktop.compound_depth(), 1);
        assert_eq!(ids(&desktop), ["a"]);
        assert_eq!(desktop.playhead(), Micros(1_000_000));
        assert!(desktop.unsaved());
        desktop.undo().unwrap();
        assert_eq!(ids(&desktop), ["a", "b"]);
        desktop.redo().unwrap();
        desktop.outer[0].material_id = material;
        desktop.close_compound().unwrap();
        assert_eq!(desktop.compound_depth(), 0);
        assert_eq!(desktop.selected(), Some(&compound));
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0]
                .target
                .duration,
            Micros(2_000_000)
        );
    }

    #[test]
    fn a_compound_clip_is_made_opened_edited_saved_and_ungrouped() {
        let temp = Temp::new();
        let mut desktop = project(&temp);
        desktop.select(Some(SegmentId::new("a")));
        desktop.toggle_selected(SegmentId::new("b"));
        desktop.create_compound().unwrap();
        assert_eq!(ids(&desktop).len(), 2);
        assert!(desktop.compound_selected());
        let compound = desktop.selected().cloned().unwrap();

        let outside = desktop.revision().unwrap();
        desktop.open_compound().unwrap();
        assert_eq!(desktop.compound_depth(), 1);
        assert_eq!(ids(&desktop), ["a", "b"]);
        assert_eq!(desktop.playhead(), Micros(0));
        // The inside counts its own revisions: one read from the project
        // is not one of them, and nothing is unsaved on the way in.
        assert_ne!(desktop.revision(), Some(outside));
        assert!(!desktop.unsaved());
        // Remove b inside; the window undoes inside edits on their own.
        desktop.select(Some(SegmentId::new("b")));
        desktop.remove_selected().unwrap();
        assert_eq!(ids(&desktop), ["a"]);
        // A save while inside writes the whole project with the edit.
        desktop.save().unwrap();
        let saved = cutlass_store::open(&temp.path).unwrap().folder.draft;
        assert_eq!(saved.tracks[0].segments.len(), 2);
        let Some(MaterialRef::Draft(material)) = saved
            .materials
            .get(saved.tracks[0].segments[0].material_id.as_str())
        else {
            panic!("the saved project lost its compound clip");
        };
        assert_eq!(material.draft.as_ref().unwrap().tracks[0].segments.len(), 1);

        desktop.close_compound().unwrap();
        assert_eq!(desktop.compound_depth(), 0);
        assert_eq!(desktop.selected(), Some(&compound));
        let draft = desktop.draft().unwrap();
        assert_eq!(
            draft.tracks[0].segments[0].target.duration,
            Micros(2_000_000)
        );
        // Back is one undo step on the project.
        desktop.undo().unwrap();
        assert_eq!(
            desktop.draft().unwrap().tracks[0].segments[0]
                .target
                .duration,
            Micros(4_000_000)
        );
        // Drawn as a group and back, each one undo step.
        desktop.select(Some(compound.clone()));
        assert_eq!(desktop.frameless(), Some(false));
        desktop.set_frameless(true).unwrap();
        assert_eq!(desktop.frameless(), Some(true));
        desktop.undo().unwrap();
        assert_eq!(desktop.frameless(), Some(false));
        desktop.select(Some(compound));
        desktop.ungroup_compound().unwrap();
        assert_eq!(ids(&desktop), ["a", "b", "c"]);
        // A clip that is not a compound has no such switch.
        desktop.select(Some(SegmentId::new("c")));
        assert_eq!(desktop.frameless(), None);
        assert!(desktop.set_frameless(true).is_err());
        assert!(desktop.close_compound().is_err());
        desktop.select(Some(SegmentId::new("a")));
        assert!(!desktop.compound_selected());
        assert!(desktop.open_compound().is_err());
    }
}
