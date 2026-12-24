//! Undo and redo, and the history a save writes beside the draft.
//!
//! A step made in this run holds its whole draft. A step read back from a
//! saved history holds only the patch from the draft above it, and turns
//! into a draft when it is undone or redone: opening a project with a long
//! history stays fast and small. Where the drafts would take more than
//! [`UNDO_BYTES`], the oldest steps are packed into such patches too.

use std::sync::{Arc, Mutex, Weak};

use cutlass_model::Draft;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::draft_diff::diff_drafts;
use crate::edit::EditError;
use crate::patch::{Patch, apply};

#[derive(Clone, Debug)]
struct OpenHistory {
    /// The draft at `begin` or `record`.
    draft: Arc<Draft>,
    /// The redo stack at that moment, which `rollback` gives back.
    redo: Vec<Step>,
}

#[derive(Clone, Debug, PartialEq)]
struct RecordedStep {
    before: Arc<Draft>,
    after: Arc<Draft>,
}

/// Undo steps kept. An uncapped stack grows with project size times session
/// length; the oldest step goes first.
pub const UNDO_LIMIT: usize = 100;

/// Bytes of memory the undo steps may hold, and the redo steps, counted
/// from what each step is as JSON ([`DRAFT_HELD`], [`PATCH_HELD`]). Past it the oldest drafts become
/// patches, so a big project keeps its [`UNDO_LIMIT`] steps; if the patches
/// alone are more than this the oldest go. The newest step always stays a
/// draft. A phone holds less, beside its decoders and pictures: a captioned
/// project of forty minutes took 315 MB here after a hundred edits.
pub const UNDO_BYTES: usize = if cfg!(any(target_os = "android", target_os = "ios")) {
    64 * 1024 * 1024
} else {
    256 * 1024 * 1024
};

/// Bytes of memory a draft takes for each byte of it as JSON. Measured in
/// drafts of clips, effects, colours and 2,400 captions: 1.0 to 2.2.
const DRAFT_HELD: usize = 2;

/// Bytes of memory a patch takes for each byte of it as JSON: its values
/// are held as maps. Measured on the same drafts: 6.8 to 8.0.
const PATCH_HELD: usize = 8;

/// Bytes of patches a saved history holds, newest first; the older steps
/// past it are left out of the file. A step that replaced a whole draft is
/// as big as the draft, and the file must stay well inside what the store
/// reads back.
pub const SAVED_BYTES: usize = 64 * 1024 * 1024;

/// What a step keeps of its draft.
#[derive(Clone, Debug)]
enum Kept {
    /// The draft itself.
    Draft(Arc<Draft>),
    /// A step read back from a saved history, or packed to save memory:
    /// the patch that turns the draft above it into its own.
    Saved(Arc<Patch>),
}

/// The patch a save worked out for a step, and the step above it that the
/// patch starts from.
#[derive(Debug)]
struct Worked {
    above: Weak<Draft>,
    patch: Arc<Patch>,
}

/// One undo or redo step and its size.
///
/// A step's draft is never changed once it is on the stack, so the copies
/// of a history share it: a host that edits a copy of the session and
/// hands it back, as the assistant's tools do on every call, copies the
/// open draft and not the hundred behind it. The patch a save works out
/// for it is shared the same way, so the next save works out only the
/// steps added since.
#[derive(Clone, Debug)]
struct Step {
    kept: Kept,
    /// The memory it takes, counted for the steps of a [`History`].
    bytes: usize,
    worked: Arc<Mutex<Option<Worked>>>,
}

impl Step {
    fn of(draft: Arc<Draft>) -> Self {
        Self {
            kept: Kept::Draft(draft),
            bytes: 0,
            worked: Arc::default(),
        }
    }

    fn measured(draft: Arc<Draft>) -> Self {
        Self {
            bytes: draft_bytes(&draft),
            ..Self::of(draft)
        }
    }

    fn saved(patch: Patch) -> Self {
        Self {
            bytes: patch_bytes(&patch),
            kept: Kept::Saved(Arc::new(patch)),
            worked: Arc::default(),
        }
    }

    /// This step as the patch from `above`, the step above it: the one a
    /// save worked out, or worked out now. `None` when either holds no
    /// draft or cannot be written.
    fn packed(&self, above: &Self) -> Option<Self> {
        let (Kept::Draft(draft), Kept::Draft(above)) = (&self.kept, &above.kept) else {
            return None;
        };
        let patch = match self.worked_from(above) {
            Some(patch) => patch,
            // Two drafts the same are a step that changes nothing.
            None => Arc::new(diff_drafts(above, draft).ok()?.unwrap_or_default()),
        };
        Some(Self {
            bytes: patch_bytes(&patch),
            kept: Kept::Saved(patch),
            worked: Arc::default(),
        })
    }

    /// The step's draft, `above` being the draft above it; `None` for a
    /// saved step whose patch does not fit `above`.
    fn draft(self, above: &Draft) -> Option<Draft> {
        match self.kept {
            Kept::Draft(draft) => Some(opened(draft)),
            Kept::Saved(patch) => patched(above, &patch),
        }
    }

    /// The patch a save worked out for this step, when it started from
    /// `above`. The weak handle keeps `above`'s place from being taken by
    /// another draft, so the same address is the same draft.
    fn worked_from(&self, above: &Arc<Draft>) -> Option<Arc<Patch>> {
        let worked = self.worked.lock().ok()?;
        worked
            .as_ref()
            .filter(|worked| std::ptr::eq(worked.above.as_ptr(), Arc::as_ptr(above)))
            .map(|worked| Arc::clone(&worked.patch))
    }

    fn keep_worked(&self, above: &Arc<Draft>, patch: &Arc<Patch>) {
        if let Ok(mut worked) = self.worked.lock() {
            *worked = Some(Worked {
                above: Arc::downgrade(above),
                patch: Arc::clone(patch),
            });
        }
    }
}

/// The draft a step held, for the session to open: taken when this
/// history is the only one that holds it, copied when a copy of the
/// history holds it too.
fn opened(draft: Arc<Draft>) -> Draft {
    Arc::try_unwrap(draft).unwrap_or_else(|shared| (*shared).clone())
}

/// `above` with `patch` put on it; `None` when the patch does not fit. The
/// draft may carry user effects this run has not met, as an opened one
/// may, so they are registered the same way.
fn patched(above: &Draft, patch: &Patch) -> Option<Draft> {
    let mut value = serde_json::to_value(above).ok()?;
    apply(&mut value, patch).ok()?;
    let draft: Draft = serde_json::from_value(value).ok()?;
    cutlass_effects::register_draft(&draft);
    Some(draft)
}

/// Undo and redo stacks, and one open transaction.
///
/// Outside a transaction each `apply` is one undo step, and the stack keeps
/// at most [`UNDO_LIMIT`] of them. `begin` or `record` opens a transaction:
/// the applies inside it push nothing, and `commit` turns the whole of it
/// into one undo step, or none when the draft ended where it began.
/// `amend` closes it into the undo step before it instead. `rollback` puts
/// the draft and the redo stack back where they were at `begin`.
#[derive(Clone, Debug)]
pub struct History {
    undo: Vec<Step>,
    /// The most the undo steps, and the redo steps, may add up to,
    /// [`UNDO_BYTES`] outside tests.
    byte_budget: usize,
    redo: Vec<Step>,
    open: Option<OpenHistory>,
    recording: bool,
    /// The last recorded step alone: each holds two whole drafts, and a
    /// long session records one for every drag.
    last_recorded: Option<RecordedStep>,
    /// How many were recorded.
    recorded: usize,
}

impl Default for History {
    fn default() -> Self {
        Self {
            undo: Vec::new(),
            byte_budget: UNDO_BYTES,
            redo: Vec::new(),
            open: None,
            recording: false,
            last_recorded: None,
            recorded: 0,
        }
    }
}

/// The bytes `steps` hold.
fn held(steps: &[Step]) -> usize {
    steps
        .iter()
        .fold(0, |sum: usize, step| sum.saturating_add(step.bytes))
}

/// Bring `steps`, oldest first, within `budget` bytes: the oldest drafts
/// become patches from the step above them, which keeps the saved and
/// packed ones below every draft; with none left to pack, the oldest steps
/// go. The newest stays as it is.
fn fit(steps: &mut Vec<Step>, budget: usize) {
    let mut bytes = held(steps);
    while bytes > budget && steps.len() > 1 {
        let oldest = steps
            .iter()
            .position(|step| matches!(step.kept, Kept::Draft(_)));
        if let Some(place) = oldest
            && let Some(above) = steps.get(place + 1)
        {
            if let Some(packed) = steps[place].packed(above) {
                steps[place] = packed;
            } else {
                // Nothing below it can be reached without it.
                steps.drain(..=place);
            }
        } else {
            steps.remove(0);
        }
        bytes = held(steps);
    }
}

/// The memory `draft` takes, near enough for a budget.
pub(crate) fn draft_bytes(draft: &Draft) -> usize {
    json_bytes(draft).saturating_mul(DRAFT_HELD)
}

/// As [`draft_bytes`], for a patch.
fn patch_bytes(patch: &Patch) -> usize {
    json_bytes(patch).saturating_mul(PATCH_HELD)
}

/// How many bytes `value` takes written as JSON, counted without keeping
/// them. A value that cannot be written counts as nothing.
fn json_bytes<T: Serialize + ?Sized>(value: &T) -> usize {
    struct Count(usize);
    impl std::io::Write for Count {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self.0.saturating_add(bytes.len());
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut count = Count(0);
    match serde_json::to_writer(&mut count, value) {
        Ok(()) => count.0,
        Err(_) => 0,
    }
}

/// A saved history as it is written: the undo patches oldest first, and the
/// redo patches the same way up.
#[derive(Serialize, Deserialize)]
#[serde(bound(deserialize = "P: Deserialize<'de>"))]
struct SavedBody<P> {
    #[serde(default)]
    undo: Vec<P>,
    #[serde(default)]
    redo: Vec<P>,
}

impl History {
    /// Push one step. Past [`UNDO_LIMIT`] the oldest step is dropped.
    /// Inside a transaction nothing is pushed: `commit` makes the step.
    pub fn push_undo(&mut self, draft: Draft) {
        if self.open.is_some() {
            return;
        }
        self.push_step(Arc::new(draft));
    }

    fn push_step(&mut self, draft: Arc<Draft>) {
        self.undo.push(Step::measured(draft));
        self.trim();
    }

    /// Drop the oldest undo steps past [`UNDO_LIMIT`], and fit both stacks
    /// in the byte budget.
    fn trim(&mut self) {
        let over = self.undo.len().saturating_sub(UNDO_LIMIT);
        self.undo.drain(..over);
        fit(&mut self.undo, self.byte_budget);
        fit(&mut self.redo, self.byte_budget);
    }

    /// Sets how many bytes the undo steps may add up to.
    #[cfg(test)]
    pub(crate) fn set_byte_budget(&mut self, bytes: usize) {
        self.byte_budget = bytes;
    }

    /// The undo steps' sizes added up.
    #[cfg(test)]
    pub(crate) fn undo_bytes(&self) -> usize {
        held(&self.undo)
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    /// The draft before `current`. A saved step whose patch does not fit
    /// `current` takes every step below it too, since each starts from the
    /// one above: there is then nothing to undo.
    pub fn pop_undo(&mut self, current: &Draft) -> Option<Draft> {
        let step = self.undo.pop()?;
        let draft = step.draft(current);
        if draft.is_none() {
            self.undo.clear();
        }
        draft
    }

    pub fn push_redo(&mut self, draft: Draft) {
        self.redo.push(Step::measured(Arc::new(draft)));
        self.trim();
    }

    /// The draft after `current`, as [`Self::pop_undo`] the other way.
    pub fn pop_redo(&mut self, current: &Draft) -> Option<Draft> {
        let draft = self.redo.pop()?.draft(current);
        if draft.is_none() {
            self.redo.clear();
        }
        draft
    }

    pub fn clear_redo(&mut self) {
        self.redo.clear();
    }

    /// Turn a saved undo step on top into its draft. Its patch starts from
    /// `current`, so this comes before the draft changes with no step of
    /// its own: a fold, or the applies inside a transaction.
    pub fn hold_top(&mut self, current: &Draft) {
        let Some(top) = self.undo.last() else {
            return;
        };
        let Kept::Saved(patch) = &top.kept else {
            return;
        };
        let held = patched(current, patch);
        self.undo.pop();
        match held {
            Some(draft) => self.push_step(Arc::new(draft)),
            None => self.undo.clear(),
        }
    }

    /// The history as a save writes it beside `current`, its steps shared
    /// with this one. A transaction still open that changed the draft is
    /// one more undo step, as `commit` would make it.
    #[must_use]
    pub fn to_save(&self, current: &Draft) -> SavedHistory {
        let mut saved = SavedHistory {
            undo: self.undo.clone(),
            redo: self.redo.clone(),
        };
        if let Some(open) = &self.open
            && *open.draft != *current
        {
            saved = saved.with_step(Arc::clone(&open.draft));
        }
        saved
    }

    /// Take the steps of a history a save wrote, in place of these. Each
    /// stays a patch until it is undone or redone. The newest
    /// [`UNDO_LIMIT`] undo steps are kept.
    pub fn load(&mut self, saved: &Value) -> Result<(), serde_json::Error> {
        let body = SavedBody::<Patch>::deserialize(saved)?;
        let skip = body.undo.len().saturating_sub(UNDO_LIMIT);
        self.undo = body.undo.into_iter().skip(skip).map(Step::saved).collect();
        self.redo = body.redo.into_iter().map(Step::saved).collect();
        self.trim();
        Ok(())
    }

    /// Forget every undo and redo step. Refused while a transaction is
    /// open, whose `rollback` needs the redo steps.
    pub fn clear(&mut self) -> Result<(), EditError> {
        if self.open.is_some() {
            return Err(EditError::HistoryOpen);
        }
        self.undo.clear();
        self.redo.clear();
        Ok(())
    }

    /// Whether a transaction is open.
    #[must_use]
    pub fn is_open(&self) -> bool {
        self.open.is_some()
    }

    pub fn begin(&mut self, draft: &Draft) -> Result<(), EditError> {
        if self.open.is_some() {
            return Err(EditError::HistoryOpen);
        }
        // The edits inside change the draft a saved top step starts from.
        self.hold_top(draft);
        self.open = Some(OpenHistory {
            draft: Arc::new(draft.clone()),
            redo: self.redo.clone(),
        });
        Ok(())
    }

    /// Start a recording. The first call opens the transaction `commit` closes.
    pub fn record(&mut self, draft: &Draft) -> Result<(), EditError> {
        if self.open.is_none() {
            self.begin(draft)?;
        }
        self.recording = true;
        Ok(())
    }

    pub fn is_recording(&self) -> bool {
        self.recording
    }

    /// Close the transaction. A draft that changed becomes one undo step,
    /// and one recorded step.
    pub fn commit(&mut self, draft: &Draft) -> Result<(), EditError> {
        let Some(open) = self.open.take() else {
            return Err(EditError::HistoryClosed);
        };
        self.recording = false;
        if *open.draft != *draft {
            // The step and the record of it hold the one draft.
            let before = open.draft;
            self.recorded = self.recorded.saturating_add(1);
            self.last_recorded = Some(RecordedStep {
                before: Arc::clone(&before),
                after: Arc::new(draft.clone()),
            });
            self.push_step(before);
        }
        Ok(())
    }

    /// Close the open transaction into the undo step before it, so one undo
    /// takes back both. With no step before it, this is `commit`.
    pub fn amend(&mut self, draft: &Draft) -> Result<(), EditError> {
        if self.open.is_none() {
            return Err(EditError::HistoryClosed);
        }
        if self.undo.is_empty() {
            return self.commit(draft);
        }
        self.open = None;
        self.recording = false;
        if let Some(last) = &mut self.last_recorded {
            last.after = Arc::new(draft.clone());
        }
        Ok(())
    }

    /// Close the transaction and hand back the draft from `begin` or
    /// `record`. The redo stack is as it was then; the undo stack was not
    /// touched inside the transaction.
    pub fn rollback(&mut self) -> Result<Draft, EditError> {
        let Some(open) = self.open.take() else {
            return Err(EditError::HistoryClosed);
        };
        self.redo = open.redo;
        self.recording = false;
        Ok(opened(open.draft))
    }

    #[must_use]
    pub fn recorded_steps(&self) -> usize {
        self.recorded
    }

    #[must_use]
    pub fn recorded_before(&self) -> Option<&Draft> {
        self.last_recorded.as_ref().map(|step| &*step.before)
    }

    #[must_use]
    pub fn recorded_after(&self) -> Option<&Draft> {
        self.last_recorded.as_ref().map(|step| &*step.after)
    }
}

/// A history as a save writes it: its steps, shared with the session's,
/// worked out into patches by [`Self::to_value`] wherever the save runs,
/// off the window's thread for an autosave.
#[derive(Clone, Debug, Default)]
pub struct SavedHistory {
    undo: Vec<Step>,
    redo: Vec<Step>,
}

impl SavedHistory {
    /// Put `draft` on as the newest undo step, and drop redo. For a save
    /// that writes a draft other than the session's own, such as the whole
    /// project while a compound clip is open inside it: the step back to
    /// the session's draft.
    #[must_use]
    pub fn with_draft(self, draft: Draft) -> Self {
        self.with_step(Arc::new(draft))
    }

    fn with_step(mut self, draft: Arc<Draft>) -> Self {
        self.undo.push(Step::of(draft));
        if self.undo.len() > UNDO_LIMIT {
            self.undo.remove(0);
        }
        self.redo.clear();
        self
    }

    /// Whether there is a step to write.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.undo.is_empty() && self.redo.is_empty()
    }

    /// The history as JSON, ending at `saved`, the draft the save writes:
    /// each undo step the patch that turns the draft above it into its own,
    /// oldest first, and each redo step the same. A step that changes
    /// nothing is left out, and so are the oldest past [`SAVED_BYTES`].
    pub fn to_value(&self, saved: &Draft) -> Result<Value, serde_json::Error> {
        let mut room = SAVED_BYTES;
        let undo = worked_out(&self.undo, saved, &mut room);
        let redo = worked_out(&self.redo, saved, &mut room);
        serde_json::to_value(SavedBody {
            undo: undo.iter().map(|patch| &**patch).collect(),
            redo: redo.iter().map(|patch| &**patch).collect(),
        })
    }
}

/// The patches of `steps`, oldest first, the newest starting from `top`.
/// Where `room` runs out, after at least one, the older are left out; so
/// are any below a step that cannot be worked out.
fn worked_out(steps: &[Step], top: &Draft, room: &mut usize) -> Vec<Arc<Patch>> {
    let mut patches = Vec::new();
    // The step above the one looked at, none for the top.
    let mut above: Option<&Arc<Draft>> = None;
    let mut below_saved = false;
    for step in steps.iter().rev() {
        let patch = match &step.kept {
            Kept::Saved(patch) => {
                // Only saved steps lie below a saved step.
                below_saved = true;
                (!patch.0.is_empty()).then(|| Arc::clone(patch))
            }
            Kept::Draft(_) if below_saved => break,
            Kept::Draft(draft) => {
                let patch = match above.and_then(|above| step.worked_from(above)) {
                    Some(patch) => Some(patch),
                    None => {
                        let from = above.map_or(top, |above| &**above);
                        let Ok(patch) = diff_drafts(from, draft) else {
                            break;
                        };
                        let patch = patch.map(Arc::new);
                        if let (Some(above), Some(patch)) = (above, &patch) {
                            step.keep_worked(above, patch);
                        }
                        patch
                    }
                };
                above = Some(draft);
                patch
            }
        };
        let Some(patch) = patch else {
            continue;
        };
        let bytes = json_bytes(&*patch);
        if bytes > *room && !patches.is_empty() {
            break;
        }
        *room = room.saturating_sub(bytes);
        patches.push(patch);
    }
    patches.reverse();
    patches
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cutlass_model::Draft;

    use cutlass_model::{Micros, Segment, TimeRange, TrackId};
    use serde_json::Value;

    use super::{History, Kept, Step, worked_out};
    use crate::draft_diff::diff_drafts;
    use crate::edit::EditError;
    use crate::{Request, Session};

    fn named(name: &str) -> Draft {
        let mut draft = Draft::empty("draft");
        name.clone_into(&mut draft.name);
        draft
    }

    /// The draft a step made in this run holds.
    fn drafted(step: &Step) -> &Arc<Draft> {
        match &step.kept {
            Kept::Draft(draft) => draft,
            Kept::Saved(_) => panic!("a saved step"),
        }
    }

    #[test]
    fn a_copy_of_a_history_shares_its_steps_and_neither_changes_the_others() {
        let mut history = History::default();
        for name in ["one", "two", "three"] {
            history.push_undo(named(name));
        }
        history.push_redo(named("ahead"));
        let mut copy = history.clone();
        // Steps made in this run hold their drafts, whatever they follow.
        let here = named("here");
        // The copy holds the same drafts, not copies of them: copying a
        // session costs its open draft, however long its history.
        assert_eq!(copy.undo.len(), 3);
        for (ours, theirs) in history.undo.iter().zip(&copy.undo) {
            assert!(Arc::ptr_eq(drafted(ours), drafted(theirs)));
        }
        assert!(Arc::ptr_eq(
            drafted(&history.redo[0]),
            drafted(&copy.redo[0])
        ));
        assert_eq!(copy.undo_bytes(), history.undo_bytes());
        // Each steps back and forward on its own, through the same drafts.
        assert_eq!(copy.pop_undo(&here).unwrap().name, "three");
        assert_eq!(copy.pop_undo(&here).unwrap().name, "two");
        assert_eq!(copy.pop_redo(&here).unwrap().name, "ahead");
        assert_eq!(history.undo.len(), 3);
        assert_eq!(history.pop_undo(&here).unwrap().name, "three");
        assert_eq!(history.pop_redo(&here).unwrap().name, "ahead");
        assert_eq!(history.pop_undo(&here).unwrap().name, "two");
        assert_eq!(history.pop_undo(&here).unwrap().name, "one");
        assert!(history.pop_undo(&here).is_none());
        assert_eq!(history.undo_bytes(), 0);
        // What the copy took stays as it was after the first is done.
        assert_eq!(copy.pop_undo(&here).unwrap().name, "one");
        // A step made after the copy is the maker's alone.
        history.push_undo(named("later"));
        assert!(!copy.can_undo());
        // A transaction's step and the record of it are the one draft.
        let mut recorded = History::default();
        recorded.begin(&named("before")).unwrap();
        recorded.commit(&named("after")).unwrap();
        assert!(Arc::ptr_eq(
            drafted(&recorded.undo[0]),
            &recorded.last_recorded.as_ref().unwrap().before
        ));
        assert_eq!(recorded.recorded_before().unwrap().name, "before");
        assert_eq!(recorded.recorded_after().unwrap().name, "after");
    }

    #[test]
    fn a_long_session_holds_the_last_recorded_step_alone() {
        let mut history = History::default();
        let mut afters = Vec::new();
        for step in 0..300 {
            history.begin(&named(&step.to_string())).unwrap();
            history.commit(&named(&format!("{step} done"))).unwrap();
            let last = history.last_recorded.as_ref().unwrap();
            afters.push(Arc::downgrade(&last.after));
        }
        let held = afters.iter().filter(|draft| draft.strong_count() > 0);
        assert_eq!(held.count(), 1);
        assert_eq!(history.recorded_steps(), 300);
        assert_eq!(history.recorded_before().unwrap().name, "299");
        assert_eq!(history.recorded_after().unwrap().name, "299 done");
    }

    fn place(id: &str, start: i64) -> Request {
        Request::Place {
            track_id: TrackId::new("main"),
            segment: Box::new(Segment::new(id, "media", TimeRange::new(start, 2_000_000))),
        }
    }

    /// A session after five real edits, the last one undone, and each draft
    /// it went through, oldest first.
    fn edited() -> (Session, Vec<Draft>) {
        let mut draft = crate::edit::test_draft("D");
        draft.config.maintrack_adsorb = false;
        draft.tracks[0].id = TrackId::new("main");
        let mut session = Session::open(draft);
        let edits = [
            vec![place("a", 0), place("b", 2_000_000)],
            vec![Request::AddText {
                track_id: "titles".into(),
                segment_id: "t".into(),
                material_id: "t-text".into(),
                start: Micros(0),
                duration: Micros(1_000_000),
                content: "Hi".to_owned(),
                face: "Inter[opsz,wght].ttf".to_owned(),
            }],
            vec![Request::SetOpacity {
                segment_id: "a".into(),
                opacity: 0.3,
            }],
            vec![Request::Split {
                segment_id: "b".into(),
                at: Micros(3_000_000),
                right_id: "b2".into(),
            }],
            vec![Request::Move {
                segment_id: "a".into(),
                track_id: TrackId::new("main"),
                start: Micros(6_000_000),
            }],
        ];
        let mut drafts = vec![session.draft().clone()];
        for requests in &edits {
            session.apply(session.revision(), requests).unwrap();
            drafts.push(session.draft().clone());
        }
        session.undo().unwrap();
        (session, drafts)
    }

    /// What `session` saves, written as text and read back, as a file holds it.
    fn saved(session: &Session) -> Value {
        let value = session.history_to_save().to_value(session.draft()).unwrap();
        serde_json::from_str(&serde_json::to_string(&value).unwrap()).unwrap()
    }

    /// `session`'s draft opened again with the history it saved.
    fn reopened(session: &Session) -> Session {
        let mut reopened = Session::open(session.draft().clone());
        reopened.load_history(&saved(session)).unwrap();
        reopened
    }

    #[test]
    fn a_saved_history_undoes_and_redoes_through_the_same_drafts_after_reopening() {
        let (session, drafts) = edited();
        // Five steps as patches take less than one whole draft.
        let text = serde_json::to_string(&saved(&session)).unwrap();
        assert!(
            text.len() < super::json_bytes(&drafts[5]),
            "{} bytes: {text}",
            text.len()
        );
        let mut reopened = reopened(&session);
        assert!(reopened.can_undo() && reopened.can_redo());
        reopened.redo().unwrap();
        assert_eq!(reopened.draft(), &drafts[5]);
        for want in drafts[..5].iter().rev() {
            reopened.undo().unwrap();
            assert_eq!(reopened.draft(), want);
        }
        assert_eq!(reopened.undo(), Err(EditError::EmptyUndo));
        for want in &drafts[1..] {
            reopened.redo().unwrap();
            assert_eq!(reopened.draft(), want);
        }
        assert_eq!(reopened.redo(), Err(EditError::EmptyRedo));
    }

    #[test]
    fn steps_made_after_reopening_sit_on_the_saved_ones_and_save_again() {
        let (session, drafts) = edited();
        let mut first = reopened(&session);
        first.undo().unwrap();
        assert_eq!(first.draft(), &drafts[3]);
        first
            .apply(first.revision(), &[place("c", 9_000_000)])
            .unwrap();
        let added = first.draft().clone();
        first
            .apply(
                first.revision(),
                &[Request::SetOpacity {
                    segment_id: "c".into(),
                    opacity: 0.5,
                }],
            )
            .unwrap();
        let mut second = reopened(&first);
        assert!(!second.can_redo());
        second.undo().unwrap();
        assert_eq!(second.draft(), &added);
        for want in drafts[..4].iter().rev() {
            second.undo().unwrap();
            assert_eq!(second.draft(), want);
        }
        assert!(!second.can_undo());
    }

    #[test]
    fn a_patch_a_save_worked_out_is_kept_for_the_next_save() {
        let (session, _) = edited();
        let history = session.history_to_save();
        let first = history.to_value(session.draft()).unwrap();
        // Each step below the top kept its patch from the step above; the
        // top one starts from the open draft, which moves.
        let kept: Vec<bool> = history
            .undo
            .iter()
            .map(|step| step.worked.lock().unwrap().is_some())
            .collect();
        assert_eq!(kept, [true, true, true, false]);
        assert_eq!(history.to_value(session.draft()).unwrap(), first);
        // A copy of the session shares them.
        let copy = session.clone().history_to_save();
        assert!(copy.undo[0].worked.lock().unwrap().is_some());
    }

    #[test]
    fn a_fold_or_a_transaction_on_a_saved_top_step_joins_it() {
        let (session, drafts) = edited();
        let dim = |session: &mut Session| {
            let revision = session.revision();
            session
                .fold(
                    revision,
                    &[Request::SetOpacity {
                        segment_id: "b".into(),
                        opacity: 0.1,
                    }],
                )
                .unwrap();
        };
        let mut folded = reopened(&session);
        dim(&mut folded);
        folded.undo().unwrap();
        assert_eq!(folded.draft(), &drafts[3]);
        let mut amended = reopened(&session);
        amended.begin().unwrap();
        let revision = amended.revision();
        amended
            .apply(
                revision,
                &[Request::SetOpacity {
                    segment_id: "b".into(),
                    opacity: 0.1,
                }],
            )
            .unwrap();
        amended.amend().unwrap();
        amended.undo().unwrap();
        assert_eq!(amended.draft(), &drafts[3]);
    }

    #[test]
    fn a_save_while_a_transaction_is_open_holds_the_step_commit_would_make() {
        let (mut session, drafts) = edited();
        session.begin().unwrap();
        let revision = session.revision();
        session.apply(revision, &[place("c", 9_000_000)]).unwrap();
        let mut reopened = reopened(&session);
        assert!(!reopened.can_redo());
        reopened.undo().unwrap();
        assert_eq!(reopened.draft(), &drafts[4]);
        reopened.undo().unwrap();
        assert_eq!(reopened.draft(), &drafts[3]);
        // Opened and nothing changed yet: no step, and redo stays.
        let (mut untouched, _) = edited();
        untouched.begin().unwrap();
        let reopened = super::tests::reopened(&untouched);
        assert!(reopened.can_redo());
    }

    #[test]
    fn a_draft_put_on_top_is_the_step_back_to_it_and_drops_redo() {
        let (session, drafts) = edited();
        // As a save inside a compound clip writes the whole project.
        let mut whole = drafts[5].clone();
        "outside".clone_into(&mut whole.name);
        let value = session
            .history_to_save()
            .with_draft(session.draft().clone())
            .to_value(&whole)
            .unwrap();
        let mut reopened = Session::open(whole);
        reopened.load_history(&value).unwrap();
        assert!(!reopened.can_redo());
        reopened.undo().unwrap();
        assert_eq!(reopened.draft(), &drafts[4]);
        reopened.undo().unwrap();
        assert_eq!(reopened.draft(), &drafts[3]);
        // The same draft on top is no step.
        let value = session
            .history_to_save()
            .with_draft(session.draft().clone())
            .to_value(session.draft())
            .unwrap();
        assert_eq!(value["undo"].as_array().unwrap().len(), 4);
    }

    #[test]
    fn a_saved_history_that_does_not_fit_the_draft_leaves_nothing_to_undo() {
        let (session, _) = edited();
        let mut other = Session::open(Draft::empty("other"));
        other.load_history(&saved(&session)).unwrap();
        assert!(other.can_undo());
        assert_eq!(other.undo(), Err(EditError::EmptyUndo));
        assert!(!other.can_undo());
        assert_eq!(other.draft(), &Draft::empty("other"));
        // Nor does a body of another shape load.
        assert!(other.load_history(&serde_json::json!({"undo": 5})).is_err());
    }

    #[test]
    fn the_oldest_steps_past_the_room_are_left_out_and_the_newest_always_stays() {
        let (session, drafts) = edited();
        let history = session.history_to_save();
        let top = session.draft();
        let all = worked_out(&history.undo, top, &mut usize::MAX.clone());
        assert_eq!(all.len(), 4);
        let newest = super::json_bytes(&*all[3]);
        let two = newest + super::json_bytes(&*all[2]);
        let kept = worked_out(&history.undo, top, &mut two.clone());
        assert_eq!(kept, all[2..]);
        let kept = worked_out(&history.undo, top, &mut 0);
        assert_eq!(kept, all[3..]);
        // What is left still undoes from the top.
        let mut reopened = Session::open(session.draft().clone());
        reopened
            .load_history(&serde_json::json!({"undo": [&*kept[0]]}))
            .unwrap();
        reopened.undo().unwrap();
        assert_eq!(reopened.draft(), &drafts[3]);
        assert!(!reopened.can_undo());
    }

    #[test]
    fn clearing_forgets_both_stacks_and_waits_for_an_open_transaction() {
        let (mut session, _) = edited();
        let draft = session.draft().clone();
        let revision = session.revision();
        session.begin().unwrap();
        assert_eq!(session.clear_history(), Err(EditError::HistoryOpen));
        session.rollback().unwrap();
        assert_eq!(session.clear_history(), Ok(revision + 2));
        assert!(!session.can_undo() && !session.can_redo());
        assert_eq!(session.draft(), &draft);
        assert!(session.history_to_save().is_empty());
    }

    /// A session of twenty clips after `edits` edits that each change one of
    /// them, with room for about three of its drafts, and each draft it went
    /// through, oldest first. With `save`, each edit is saved as the phones
    /// save it.
    fn crowded(edits: usize, save: bool) -> (Session, Vec<Draft>) {
        let mut draft = crate::edit::test_draft("D");
        draft.config.maintrack_adsorb = false;
        draft.tracks[0].id = TrackId::new("main");
        let mut session = Session::open(draft);
        let places: Vec<Request> = (0..20)
            .map(|index| place(&format!("s{index}"), index * 2_000_000))
            .collect();
        session.apply(0, &places).unwrap();
        let mut session = Session::open(session.draft().clone());
        let room = super::draft_bytes(session.draft()) * 7 / 2;
        session.history.set_byte_budget(room);
        let mut drafts = vec![session.draft().clone()];
        for edit in 0..edits {
            #[allow(clippy::cast_precision_loss)]
            let dim = Request::SetOpacity {
                segment_id: format!("s{}", edit % 20).as_str().into(),
                opacity: 0.9 - edit as f64 / 100.0,
            };
            session.apply(session.revision(), &[dim]).unwrap();
            drafts.push(session.draft().clone());
            if save {
                saved(&session);
            }
        }
        (session, drafts)
    }

    fn drafts_in(steps: &[Step]) -> usize {
        steps
            .iter()
            .filter(|step| matches!(step.kept, Kept::Draft(_)))
            .count()
    }

    #[test]
    fn old_steps_of_a_big_project_are_packed_and_none_is_lost() {
        for save in [true, false] {
            let (mut session, drafts) = crowded(40, save);
            let room = session.history.byte_budget;
            let within = |session: &Session| {
                let history = &session.history;
                assert!(super::held(&history.undo) <= room);
                assert!(super::held(&history.redo) <= room);
                assert!(drafts_in(&history.undo) <= 3 && drafts_in(&history.redo) <= 3);
            };
            within(&session);
            assert_eq!(session.history.undo.len(), 40);
            assert!(
                drafts_in(&session.history.undo) >= 2,
                "the newest are quick"
            );
            // All the way back and forward through the same drafts, twice.
            for _ in 0..2 {
                for want in drafts[..40].iter().rev() {
                    session.undo().unwrap();
                    assert_eq!(session.draft(), want);
                    within(&session);
                }
                assert_eq!(session.undo(), Err(EditError::EmptyUndo));
                for want in &drafts[1..] {
                    session.redo().unwrap();
                    assert_eq!(session.draft(), want);
                    within(&session);
                }
                assert_eq!(session.redo(), Err(EditError::EmptyRedo));
            }
        }
    }

    #[test]
    fn a_packed_history_saves_and_edits_as_one_of_whole_drafts() {
        let (mut packed, drafts) = crowded(30, true);
        let (mut whole, _) = crowded(0, false);
        whole.history.set_byte_budget(usize::MAX);
        for draft in &drafts[1..] {
            whole.restore(whole.revision(), draft.clone()).unwrap();
        }
        assert_eq!(drafts_in(&whole.history.undo), 30);
        assert_eq!(saved(&packed), saved(&whole));
        // Back past the packed ones, then a fold, a transaction and an edit.
        for _ in 0..25 {
            packed.undo().unwrap();
            whole.undo().unwrap();
        }
        for session in [&mut packed, &mut whole] {
            let dim = |id: &str| Request::SetOpacity {
                segment_id: id.into(),
                opacity: 0.05,
            };
            session.fold(session.revision(), &[dim("s1")]).unwrap();
            session.begin().unwrap();
            session.apply(session.revision(), &[dim("s2")]).unwrap();
            session.commit().unwrap();
            session.apply(session.revision(), &[dim("s3")]).unwrap();
        }
        assert_eq!(saved(&packed), saved(&whole));
        loop {
            assert_eq!(packed.draft(), whole.draft());
            let undone = packed.undo();
            assert_eq!(undone.is_ok(), whole.undo().is_ok());
            if undone.is_err() {
                break;
            }
        }
        assert_eq!(packed.draft(), &drafts[0]);
    }

    #[test]
    fn a_step_counts_for_the_memory_it_takes_and_not_for_its_json() {
        let (session, _) = crowded(1, false);
        let step = &session.history.undo[0];
        let Kept::Draft(draft) = &step.kept else {
            panic!("the newest step is a draft");
        };
        // The clips alone, without the words and lists each points to.
        let clips = draft.tracks[0].segments.len() * size_of::<Segment>();
        let json = super::json_bytes(&**draft);
        assert!(step.bytes >= clips && step.bytes >= json * 2);
        // A patch's values are maps, which take far more than their text.
        let patch = diff_drafts(&Draft::empty("D"), draft).unwrap().unwrap();
        let json = super::json_bytes(&patch);
        assert!(Step::saved(patch).bytes >= json * 7);
    }

    #[test]
    fn a_step_that_changed_nothing_is_still_a_step_once_packed() {
        let mut history = History::default();
        history.set_byte_budget(super::draft_bytes(&named("same")) * 3 / 2);
        for name in ["first", "same", "same", "last"] {
            history.push_undo(named(name));
        }
        assert_eq!(drafts_in(&history.undo), 1);
        let mut current = named("here");
        for want in ["last", "same", "same", "first"] {
            current = history.pop_undo(&current).unwrap();
            assert_eq!(current.name, want);
        }
        assert!(!history.can_undo());
    }
}
