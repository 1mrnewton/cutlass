//! Compound clips on a phone: make one from picked clips, put its clips
//! back, change the titles inside it, and open it to edit what is inside.
//!
//! An open compound clip swaps the host's session for one on its inside
//! draft; the project's session waits underneath, as on the desktop. Back
//! stores the inside on the compound clip as one undo step, and a save
//! while inside writes the whole project with the inside as it is now.

use cutlass_model::{Draft, MaterialId, MaterialRef, Micros, SegmentId};
use cutlass_session::{Request, SavedHistory};

use crate::host::Commands;
use crate::leftover::without_unplayed;
use crate::{FfiError, PhoneHost, clip};

/// A level the host went into: the session it left, the compound clip it
/// opened, and where the playhead was.
pub(crate) struct Outer {
    commands: Commands,
    segment_id: SegmentId,
    material_id: MaterialId,
    /// The inside as it was opened, so Back stores it only when it moved.
    opened: Draft,
    playhead: Micros,
}

/// A title inside a compound clip, with its words now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhoneCompoundText {
    pub segment_id: SegmentId,
    pub words: String,
}

fn refused(reason: &str) -> FfiError {
    FfiError::Refused {
        reason: reason.to_owned(),
    }
}

/// Each visit inside starts its revisions this far past the last, so a
/// picture drawn for one visit is never taken for another's.
const VISIT_SPAN: u64 = 1 << 40;

impl PhoneHost {
    /// Clip `segment_id` plays a compound draft that is not a template:
    /// its material and inside.
    fn compound_of(&self, segment_id: &SegmentId) -> Option<(MaterialId, Draft)> {
        let (segment, _) = clip::locate(self.draft(), segment_id)?;
        match self.draft().materials.get(segment.material_id.as_str())? {
            MaterialRef::Draft(material) if !material.template => {
                Some((material.id.clone(), material.draft.as_deref()?.clone()))
            }
            _ => None,
        }
    }

    /// Whether clip `segment_id` is a compound clip.
    #[must_use]
    pub fn is_compound(&self, segment_id: &SegmentId) -> bool {
        self.compound_of(segment_id).is_some()
    }

    /// How many compound clips deep the host is: 0 on the project.
    #[must_use]
    pub fn compound_depth(&self) -> usize {
        self.outer.len()
    }

    /// Make clips `segment_ids` one compound clip, and return its id. One
    /// undo step.
    pub fn create_compound(&mut self, segment_ids: &[SegmentId]) -> Result<SegmentId, FfiError> {
        if segment_ids.is_empty() {
            return Err(refused("pick the clips to put together"));
        }
        for id in segment_ids {
            clip::unlocked(self.draft(), id)?;
        }
        let mut ids = cutlass_editor::FreshIds::new(self.draft(), 0);
        let segment_id = SegmentId::new(ids.make("compound"));
        let material_id = MaterialId::new(ids.make("inside"));
        self.apply(
            self.revision(),
            &[Request::CreateCompound {
                segment_ids: segment_ids.to_vec(),
                segment_id: segment_id.clone(),
                material_id,
            }],
        )?;
        Ok(segment_id)
    }

    /// Put compound clip `segment_id`'s clips back on the timeline in its
    /// place. One undo step.
    pub fn ungroup(&mut self, segment_id: &SegmentId) -> Result<(), FfiError> {
        if !self.is_compound(segment_id) {
            return Err(refused("pick a compound clip"));
        }
        clip::unlocked(self.draft(), segment_id)?;
        self.apply(
            self.revision(),
            &[Request::Ungroup {
                segment_id: segment_id.clone(),
            }],
        )?;
        Ok(())
    }

    /// Whether compound clip `segment_id` is drawn frameless: its clips
    /// straight onto the canvas through its pose, so one past its frame
    /// shows uncut. `None` for any other clip.
    #[must_use]
    pub fn frameless(&self, segment_id: &SegmentId) -> Option<bool> {
        self.compound_of(segment_id)?;
        clip::locate(self.draft(), segment_id).map(|(segment, _)| segment.frameless)
    }

    /// Draw compound clip `segment_id` frameless when `on`, or as one
    /// picture of its own canvas when not. One undo step.
    pub fn set_frameless(&mut self, segment_id: &SegmentId, on: bool) -> Result<(), FfiError> {
        if !self.is_compound(segment_id) {
            return Err(refused("pick a compound clip"));
        }
        clip::unlocked(self.draft(), segment_id)?;
        self.apply(
            self.revision(),
            &[Request::SetFrameless {
                segment_id: segment_id.clone(),
                on,
            }],
        )?;
        Ok(())
    }

    /// The titles inside compound clip `segment_id`, first first.
    #[must_use]
    pub fn compound_texts(&self, segment_id: &SegmentId) -> Vec<PhoneCompoundText> {
        cutlass_editor::compound_texts(self.draft(), segment_id)
            .into_iter()
            .map(|text| PhoneCompoundText {
                segment_id: text.segment_id,
                words: text.words,
            })
            .collect()
    }

    /// Set the words of title `text` inside compound clip `clip`. One undo
    /// step; the same words change nothing.
    pub fn set_compound_text(
        &mut self,
        clip: &SegmentId,
        text: &SegmentId,
        words: &str,
    ) -> Result<(), FfiError> {
        clip::unlocked(self.draft(), clip)?;
        if let Some(request) =
            cutlass_editor::compound_text_request(self.draft(), clip, text, words)
        {
            self.apply(self.revision(), &[request])?;
        }
        Ok(())
    }

    /// Edit the inside of compound clip `segment_id`: the host's draft is
    /// its inside until [`Self::close_compound`]. The project is saved first.
    pub fn open_compound(&mut self, segment_id: &SegmentId) -> Result<(), FfiError> {
        let (material_id, inside) = self
            .compound_of(segment_id)
            .ok_or_else(|| refused("pick a compound clip"))?;
        self.save()?;
        self.pause();
        self.visits += 1;
        let start = self.visits.saturating_mul(VISIT_SPAN);
        let mut opened = Commands::open(inside.clone(), self.commands.linkage());
        opened.start_at(start);
        // One more made inside counts the levels above it, and is refused
        // where it is made and not on the way back out.
        opened.under(self.commands.levels_above() + 1);
        let playhead = self.playhead();
        let outer = std::mem::replace(&mut self.commands, opened);
        self.outer.push(Outer {
            commands: outer,
            segment_id: segment_id.clone(),
            material_id,
            opened: inside,
            playhead,
        });
        self.left_draft(Micros(0));
        Ok(())
    }

    /// Leave the open compound clip, storing what changed inside on it as
    /// one undo step. Returns the compound clip, to select again. When the
    /// inside cannot be stored the host stays in it, with every edit of the
    /// visit and its undo steps: they are nowhere else yet.
    pub fn close_compound(&mut self) -> Result<SegmentId, FfiError> {
        let Outer {
            commands,
            segment_id,
            material_id,
            opened,
            playhead,
        } = self
            .outer
            .pop()
            .ok_or_else(|| refused("no compound clip is open"))?;
        self.pause();
        let inner_playhead = self.playhead();
        let inner = std::mem::replace(&mut self.commands, commands);
        let inside = inner.draft().clone();
        self.left_draft(playhead);
        if inside != opened
            && let Err(error) = self.apply(
                self.revision(),
                &[Request::SetInside {
                    material_id: material_id.clone(),
                    inside: Box::new(inside),
                }],
            )
        {
            let commands = std::mem::replace(&mut self.commands, inner);
            self.outer.push(Outer {
                commands,
                segment_id,
                material_id,
                opened,
                playhead,
            });
            self.left_draft(inner_playhead);
            return Err(error);
        }
        Ok(segment_id)
    }

    /// Leave every open compound clip, as Back from each would.
    pub fn close_all_compounds(&mut self) -> Result<(), FfiError> {
        while !self.outer.is_empty() {
            self.close_compound()?;
        }
        Ok(())
    }

    /// The project's draft with every open inside stored in place: what a
    /// save writes.
    pub(crate) fn root_draft(&self) -> Result<Draft, FfiError> {
        let mut draft = self.commands.draft().clone();
        for outer in self.outer.iter().rev() {
            draft =
                cutlass_editor::try_with_inside(outer.commands.draft(), &outer.material_id, draft)?;
        }
        Ok(draft)
    }

    /// The host shows another draft now: what a gesture held for the last
    /// one goes, and the playhead moves to `playhead`.
    /// The project's undo history as a save writes it: while a compound
    /// clip is open, the project's own, plus the step back to it as it was
    /// when the clip was opened, which is the step Back makes.
    pub(crate) fn root_history(&self) -> SavedHistory {
        match self.outer.first() {
            None => self.commands.history_to_save(),
            Some(root) => root
                .commands
                .history_to_save()
                .with_draft(root.commands.draft().clone()),
        }
    }

    /// Forget every undo and redo step, at every level of compound clips
    /// open, and with them the media only those steps played. What changed
    /// inside an open compound clip is stored on it now, so Back from it is
    /// no step to one of the forgotten drafts.
    pub(crate) fn clear_every_history(&mut self) -> Result<(), FfiError> {
        let library = self.project.library();
        let mut inside = without_unplayed(self.commands.draft(), library)?;
        let mut levels = vec![inside.clone()];
        for outer in self.outer.iter().rev() {
            let around =
                cutlass_editor::with_inside(outer.commands.draft(), &outer.material_id, inside)
                    .ok_or_else(|| refused("the compound clip is gone"))?;
            inside = without_unplayed(&around, library)?;
            levels.push(inside.clone());
        }
        let mut levels = levels.into_iter();
        if let Some(draft) = levels.next() {
            self.commands.start_over(draft)?;
        }
        let mut opened = self.commands.draft().clone();
        for (outer, draft) in self.outer.iter_mut().rev().zip(levels) {
            outer.opened = std::mem::replace(&mut opened, draft.clone());
            outer.commands.start_over(draft)?;
        }
        Ok(())
    }

    fn left_draft(&mut self, playhead: Micros) {
        self.live = None;
        self.mask_live = None;
        self.typing = None;
        self.styling = None;
        self.seek(playhead);
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::{MaterialRef, SegmentId};

    use crate::tests::{Roots, Temp, fixture, still};

    #[test]
    fn picked_clips_become_one_compound_that_opens_edits_and_ungroups() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(2_000_000))
            .unwrap();
        let a = host.append(&id).unwrap();
        let b = host.append(&id).unwrap();
        let compound = host.create_compound(&[a, b]).unwrap();
        assert!(host.is_compound(&compound));
        assert_eq!(host.clip_bar(&compound), Some(crate::Bar::CompoundClip));
        assert_eq!(host.draft().tracks[0].segments.len(), 1);
        assert_eq!(host.draft().duration.0, 4_000_000);
        assert_eq!(host.compound_texts(&compound), Vec::new());

        host.open_compound(&compound).unwrap();
        assert_eq!(host.compound_depth(), 1);
        assert_eq!(host.draft().tracks[0].segments.len(), 2);
        let first = host.draft().tracks[0].segments[0].id.clone();
        host.remove(&first).unwrap();
        // A save while inside writes the whole project with the inside now.
        host.save().unwrap();
        let saved = cutlass_store::open(host.root()).unwrap().folder.draft;
        assert_eq!(saved.tracks[0].segments.len(), 1);
        let Some(MaterialRef::Draft(stored)) = saved
            .materials
            .get(saved.tracks[0].segments[0].material_id.as_str())
        else {
            panic!("not a compound");
        };
        assert_eq!(stored.draft.as_ref().unwrap().tracks[0].segments.len(), 1);
        let back = host.close_compound().unwrap();
        assert_eq!(back, compound);
        assert_eq!(host.compound_depth(), 0);
        let Some(MaterialRef::Draft(material)) = host
            .draft()
            .materials
            .get(host.draft().tracks[0].segments[0].material_id.as_str())
        else {
            panic!("not a compound");
        };
        assert_eq!(material.draft.as_ref().unwrap().tracks[0].segments.len(), 1);
        host.undo().unwrap();

        host.ungroup(&compound).unwrap();
        assert_eq!(host.draft().tracks[0].segments.len(), 2);
        assert!(host.ungroup(&SegmentId::new("nope")).is_err());
        assert!(host.close_compound().is_err());
    }

    /// Each compound is made inside the last one, open for editing. The
    /// project opens after a save there, and nothing made is lost on Back.
    #[test]
    fn compounds_made_inside_open_ones_go_as_deep_as_the_project_can() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(2_000_000))
            .unwrap();
        let clip = host.append(&id).unwrap();
        for level in 0..cutlass_session::MAX_NESTED {
            let compound = host.create_compound(std::slice::from_ref(&clip)).unwrap();
            host.open_compound(&compound).unwrap();
            assert_eq!(host.compound_depth(), level + 1);
        }
        assert!(host.create_compound(std::slice::from_ref(&clip)).is_err());
        host.save().unwrap();
        cutlass_store::open(host.root()).unwrap();
        host.close_all_compounds().unwrap();
        assert_eq!(host.compound_depth(), 0);
        host.save().unwrap();
        cutlass_store::open(host.root()).unwrap();
    }

    /// Sixteen deep with the outermost open, one more inside was let
    /// through. Saving then said the compound clip was gone, and Back was
    /// refused after it had already left: the visit's edits were dropped.
    #[test]
    fn a_compound_made_inside_an_open_one_counts_the_levels_above() {
        fn depth(draft: &cutlass_model::Draft) -> usize {
            let insides = draft.materials.drafts.iter();
            insides
                .map(|material| 1 + material.draft.as_deref().map_or(0, depth))
                .max()
                .unwrap_or(0)
        }
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(2_000_000))
            .unwrap();
        let mut outermost = host.append(&id).unwrap();
        for _ in 0..16 {
            outermost = host.create_compound(&[outermost]).unwrap();
        }
        assert_eq!(depth(host.draft()), 16);
        host.save().unwrap();
        host.open_compound(&outermost).unwrap();
        let inner = host.draft().tracks[0].segments[0].id.clone();
        host.set_opacity(&inner, 0.25).unwrap();
        // Refused where it is made, by name, and nothing changes.
        let inside = host.draft().clone();
        let refused = host
            .create_compound(std::slice::from_ref(&inner))
            .unwrap_err();
        assert!(refused.to_string().contains("16 deep"), "{refused}");
        assert_eq!(host.draft(), &inside);
        // So the visit saves, goes back, and its edit is in the project.
        host.save().unwrap();
        assert_eq!(host.close_compound().unwrap(), outermost);
        assert_eq!(host.compound_depth(), 0);
        host.save().unwrap();
        let saved = cutlass_store::open(host.root()).unwrap().folder.draft;
        assert_eq!(depth(&saved), 16);
        let stored = saved
            .materials
            .drafts
            .iter()
            .filter_map(|material| material.draft.as_deref())
            .find(|inside| depth(inside) == 15)
            .unwrap();
        assert!((stored.tracks[0].segments[0].clip.alpha - 0.25).abs() < 1e-6);
    }

    /// Back left the compound clip before it stored the inside, and a
    /// refusal there dropped the inside's session: every edit of the visit
    /// and its undo steps.
    #[test]
    fn a_way_back_that_cannot_store_the_inside_keeps_the_visit() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(2_000_000))
            .unwrap();
        let a = host.append(&id).unwrap();
        let b = host.append(&id).unwrap();
        let compound = host.create_compound(&[a, b]).unwrap();
        host.open_compound(&compound).unwrap();
        let first = host.draft().tracks[0].segments[0].id.clone();
        host.remove(&first).unwrap();
        let edited = host.draft().clone();
        let revision = host.revision();
        // The project no longer has the material the inside belongs to.
        let material = std::mem::replace(&mut host.outer[0].material_id, "gone".into());
        let refused = host.close_compound().unwrap_err();
        assert_eq!(host.compound_depth(), 1, "still inside");
        assert_eq!(host.draft(), &edited, "with the visit's edit");
        assert_eq!(host.revision(), revision);
        assert!(host.can_undo_redo().0, "and its undo step");
        // A save says the same as Back, not that the clip is gone.
        assert_eq!(host.save().unwrap_err().to_string(), refused.to_string());
        // With the material back, Back stores the edit.
        host.outer[0].material_id = material;
        assert_eq!(host.close_compound().unwrap(), compound);
        let Some(MaterialRef::Draft(stored)) = host
            .draft()
            .materials
            .get(host.draft().tracks[0].segments[0].material_id.as_str())
        else {
            panic!("not a compound");
        };
        assert_eq!(stored.draft.as_ref().unwrap().tracks[0].segments.len(), 1);
    }

    #[test]
    fn a_compound_is_drawn_frameless_and_back_one_step_each() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(2_000_000))
            .unwrap();
        let a = host.append(&id).unwrap();
        let b = host.append(&id).unwrap();
        assert_eq!(host.frameless(&a), None);
        let compound = host.create_compound(&[a.clone(), b]).unwrap();
        assert_eq!(host.frameless(&compound), Some(false));
        host.set_frameless(&compound, true).unwrap();
        assert_eq!(host.frameless(&compound), Some(true));
        host.set_frameless(&compound, false).unwrap();
        assert_eq!(host.frameless(&compound), Some(false));
        host.undo().unwrap();
        assert_eq!(host.frameless(&compound), Some(true));
        host.undo().unwrap();
        assert_eq!(host.frameless(&compound), Some(false));
        let revision = host.revision();
        assert!(host.set_frameless(&SegmentId::new("nope"), true).is_err());
        assert_eq!(host.revision(), revision);
    }
}
