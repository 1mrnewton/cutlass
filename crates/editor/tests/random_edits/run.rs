//! One run: a session, the steps taken in it, and what must hold after each.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use cutlass_editor::{read_back_history, write_with_history};
use cutlass_model::{Draft, KindSwitches, LinkageSettings};
use cutlass_session::{EditError, Request, Session, UNDO_LIMIT, drop_empty_lanes};
use cutlass_store::Folder;

use crate::check::{broken, difference, unlike_when_read_back};
use crate::rng::Rng;
use crate::world::{World, start};
use crate::{cuts, looks, rest, suit};

/// The longest one step may take in a debug build, on a machine with other
/// work: far past any that is right, and short of one that never ends.
const SLOW: Duration = Duration::from_secs(5);

#[derive(Clone, Debug)]
pub enum Step {
    Edit(Vec<Request>),
    /// An edit folded into the step before it.
    Fold(Vec<Request>),
    /// Edits between a begin and a commit, or a rollback.
    Drag(Vec<Vec<Request>>, bool),
    Undo,
    Redo,
    Linkage(LinkageSettings),
    /// Save, close and open again, with the undo history.
    Reopen,
}

/// How often each request was taken and refused, and the slowest step.
#[derive(Default)]
pub struct Tally {
    pub taken: BTreeMap<String, (u64, u64)>,
    pub steps: u64,
    pub refused: u64,
    pub undone: u64,
    pub reopened: u64,
    pub slowest: Duration,
    /// The slowest step that was not a save.
    pub slow_step: String,
    pub most_clips: usize,
}

impl Tally {
    fn count(&mut self, requests: &[Request], taken: bool) {
        for request in requests {
            let op = serde_json::to_value(request)
                .ok()
                .and_then(|value| value.get("op")?.as_str().map(str::to_owned))
                .unwrap_or_else(|| "?".to_owned());
            let counts = self.taken.entry(op).or_default();
            if taken {
                counts.0 += 1;
            } else {
                counts.1 += 1;
            }
        }
        if !taken {
            self.refused += 1;
        }
    }
}

pub struct Run {
    session: Session,
    /// The drafts undo and redo must bring back, the next one last.
    before: Vec<Draft>,
    after: Vec<Draft>,
    folder: PathBuf,
    pub tally: Tally,
}

impl Drop for Run {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.folder);
    }
}

thread_local! {
    static PANIC: RefCell<String> = const { RefCell::new(String::new()) };
}

/// Keep what a panic says for the report, in place of printing it.
pub fn hear_panics() {
    std::panic::set_hook(Box::new(|info| {
        PANIC.with(|heard| *heard.borrow_mut() = info.to_string());
    }));
}

impl Run {
    pub fn new(name: &str) -> Self {
        let folder = std::env::temp_dir().join(format!(
            "cutlass-random-edits-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&folder);
        Self {
            session: Session::open(start()),
            before: Vec::new(),
            after: Vec::new(),
            folder,
            tally: Tally::default(),
        }
    }

    /// The next step a person might take.
    pub fn plan(&self, rng: &mut Rng, made: &mut u64) -> Step {
        let draft = self.session.draft();
        let mut edit_of = |rng: &mut Rng, draft: &Draft| {
            let mut world = World::new(rng, draft, made);
            let mut requests = if world.rng.chance(60) {
                cuts::edit(&mut world)
            } else if world.rng.chance(15) {
                vec![rest::edit(&mut world)]
            } else {
                looks::edit(&mut world)
            };
            // One in four stays refused, as refusals are checked too.
            if requests.len() == 1 && rng.chance(75) {
                let request = requests.remove(0);
                requests.push(suit::suited(rng, draft, request));
            }
            requests
        };
        // Edits made one after another, each of the draft the last left.
        let mut several = |rng: &mut Rng, count: usize| {
            let mut after = Session::open(draft.clone());
            let mut edits = Vec::new();
            for _ in 0..count {
                let requests = edit_of(rng, after.draft());
                // One refused is part of the run, and changes nothing. One
                // that panics is left for the run to find.
                let _ = catch_unwind(AssertUnwindSafe(|| {
                    let _ = after.apply(after.revision(), &requests);
                }));
                edits.push(requests);
            }
            edits
        };
        match rng.below(100) {
            0..=7 => Step::Undo,
            8..=11 => Step::Redo,
            12 => Step::Reopen,
            13 => {
                let mut kinds = || {
                    if rng.flip() {
                        KindSwitches::ALL
                    } else {
                        KindSwitches {
                            overlay: rng.flip(),
                            text: rng.flip(),
                            sticker: rng.flip(),
                            effect: rng.flip(),
                            filter: rng.flip(),
                            adjust: rng.flip(),
                            audio: rng.flip(),
                        }
                    }
                };
                let (follow, cut) = (kinds(), kinds());
                Step::Linkage(LinkageSettings {
                    enabled: rng.chance(75),
                    follow,
                    cut,
                })
            }
            14..=16 => Step::Fold(several(rng, 1).concat()),
            17..=19 => {
                let count = rng.below(4);
                Step::Drag(several(rng, count), rng.chance(70))
            }
            20..=27 => {
                // Several things in one step, as a template or an agent does.
                let count = rng.below(3) + 1;
                Step::Edit(several(rng, count).concat())
            }
            _ => Step::Edit(several(rng, 1).concat()),
        }
    }

    /// Take `step`, and say what it broke.
    pub fn take(&mut self, step: &Step) -> Result<(), String> {
        let began = Instant::now();
        let done = catch_unwind(AssertUnwindSafe(|| self.step(step)))
            .unwrap_or_else(|_| Err(format!("panic: {}", PANIC.with(|heard| heard.take()))));
        done?;
        let took = began.elapsed();
        self.tally.steps += 1;
        // Writing and reading a project is the disk's time, not an edit's.
        if took > self.tally.slowest && !matches!(step, Step::Reopen) {
            self.tally.slowest = took;
            self.tally.slow_step = told(step);
        }
        if took > SLOW {
            return Err(format!("slow: a step took {took:?}"));
        }
        Ok(())
    }

    fn step(&mut self, step: &Step) -> Result<(), String> {
        match step {
            Step::Edit(requests) => {
                let before = self.session.draft().clone();
                if self.apply(requests, Session::apply)? && !requests.is_empty() {
                    self.before.push(before);
                    self.after.clear();
                }
            }
            Step::Fold(requests) => {
                let before = self.session.draft().clone();
                let alone = self.before.is_empty();
                if self.apply(requests, Session::fold)? && !requests.is_empty() {
                    if alone {
                        self.before.push(before);
                    }
                    self.after.clear();
                }
            }
            Step::Drag(edits, keep) => self.drag(edits, *keep)?,
            Step::Undo => self.undo()?,
            Step::Redo => self.redo()?,
            Step::Linkage(linkage) => self.session.set_linkage(*linkage),
            Step::Reopen => self.reopen()?,
        }
        let extra = self.before.len().saturating_sub(UNDO_LIMIT);
        self.before.drain(..extra);
        Ok(())
    }

    /// Whether `requests` were taken. Refused, nothing may have changed.
    fn apply(
        &mut self,
        requests: &[Request],
        how: fn(&mut Session, u64, &[Request]) -> Result<u64, EditError>,
    ) -> Result<bool, String> {
        let before = self.session.draft().clone();
        let revision = self.session.revision();
        let result = how(&mut self.session, revision, requests);
        self.tally.count(requests, result.is_ok());
        let clips = self
            .session
            .draft()
            .tracks
            .iter()
            .map(|track| track.segments.len())
            .sum();
        self.tally.most_clips = self.tally.most_clips.max(clips);
        match result {
            Err(error) => {
                if self.session.revision() != revision || *self.session.draft() != before {
                    return Err(format!(
                        "refused ({error}) and changed: {}",
                        difference(&before, self.session.draft())
                    ));
                }
                Ok(false)
            }
            Ok(now) => {
                let expected = revision + u64::from(!requests.is_empty());
                if now != expected || self.session.revision() != expected {
                    return Err(format!("the revision went from {revision} to {now}"));
                }
                self.sound()?;
                Ok(true)
            }
        }
    }

    fn sound(&self) -> Result<(), String> {
        let draft = self.session.draft();
        match broken(draft).or_else(|| unlike_when_read_back(draft)) {
            Some(why) => Err(why),
            None => Ok(()),
        }
    }

    fn drag(&mut self, edits: &[Vec<Request>], keep: bool) -> Result<(), String> {
        let before = self.session.draft().clone();
        self.session.begin().map_err(|error| error.to_string())?;
        let mut changed = false;
        for requests in edits {
            changed |= self.apply(requests, Session::apply)? && !requests.is_empty();
        }
        if self.session.undo().is_ok() {
            return Err("undo ran inside a drag".to_owned());
        }
        if keep {
            self.session.commit().map_err(|error| error.to_string())?;
            if *self.session.draft() != before {
                self.before.push(before);
                self.after.clear();
            } else if changed {
                self.after.clear();
            }
        } else {
            self.session.rollback().map_err(|error| error.to_string())?;
            if *self.session.draft() != before {
                return Err(format!(
                    "a drag let go changed: {}",
                    difference(&before, self.session.draft())
                ));
            }
            // What was redone before the drag may be gone with its edits.
            if changed && !self.session.can_redo() {
                self.after.clear();
            }
        }
        Ok(())
    }

    fn undo(&mut self) -> Result<(), String> {
        let now = self.session.draft().clone();
        match (self.session.undo(), self.before.pop()) {
            (Err(EditError::EmptyUndo), None) => return Ok(()),
            (Ok(_), Some(expected)) if *self.session.draft() == expected => {}
            (Ok(_), Some(expected)) => {
                return Err(format!(
                    "undo brought back another draft: {}",
                    difference(&expected, self.session.draft())
                ));
            }
            (result, expected) => {
                return Err(format!(
                    "undo gave {result:?} with a step to undo: {}",
                    expected.is_some()
                ));
            }
        }
        self.after.push(now);
        self.tally.undone += 1;
        Ok(())
    }

    fn redo(&mut self) -> Result<(), String> {
        let now = self.session.draft().clone();
        match (self.session.redo(), self.after.pop()) {
            (Err(EditError::EmptyRedo), None) => return Ok(()),
            (Ok(_), Some(expected)) if *self.session.draft() == expected => {}
            (Ok(_), Some(expected)) => {
                return Err(format!(
                    "redo brought back another draft: {}",
                    difference(&expected, self.session.draft())
                ));
            }
            (result, expected) => {
                return Err(format!(
                    "redo gave {result:?} with a step to redo: {}",
                    expected.is_some()
                ));
            }
        }
        self.before.push(now);
        Ok(())
    }

    fn reopen(&mut self) -> Result<(), String> {
        let said = |error: cutlass_store::StoreError| format!("saving or opening failed: {error}");
        let now = self.session.draft().clone();
        let folder = Folder::new(now.clone());
        write_with_history(&folder, &self.folder, &self.session.history_to_save()).map_err(said)?;
        let opened = cutlass_store::open(&self.folder).map_err(said)?;
        let linkage = self.session.linkage();
        let main = opened.folder.project.main_timeline_id.clone();
        let mut session = Session::open_project(opened.folder.draft);
        let mut expected = now;
        if !expected.config.lanes_kept {
            drop_empty_lanes(&mut expected);
        }
        if *session.draft() != expected {
            return Err(format!(
                "the project opened different: {}",
                difference(&expected, session.draft())
            ));
        }
        let steps = !self.before.is_empty() || !self.after.is_empty();
        if !read_back_history(&self.folder, &main, &mut session) && steps {
            return Err("the undo history did not come back".to_owned());
        }
        session.set_linkage(linkage);
        self.session = session;
        self.tally.reopened += 1;
        // A step that changed nothing is not saved.
        self.before.push(expected);
        self.before.dedup();
        let now = self.before.pop().into_iter();
        self.after.extend(now);
        self.after.dedup();
        self.after.pop();
        Ok(())
    }

    /// Undo everything there is and do it all again: the first draft and
    /// the last come back.
    pub fn there_and_back(&mut self) -> Result<(), String> {
        let last = self.session.draft().clone();
        let steps = self.before.len();
        for _ in 0..steps {
            self.take(&Step::Undo)?;
        }
        if self.session.can_undo() {
            return Err(format!("more than {steps} steps to undo"));
        }
        for _ in 0..steps {
            self.take(&Step::Redo)?;
        }
        if *self.session.draft() != last {
            return Err(format!(
                "undo and redo ended at another draft: {}",
                difference(&last, self.session.draft())
            ));
        }
        Ok(())
    }
}

/// What a run came to: the steps it took, and what broke at the last.
pub struct Outcome {
    pub steps: Vec<Step>,
    pub broke: Option<String>,
    pub tally: Tally,
}

/// `length` steps from `seed`, or up to the first that breaks something.
pub fn random(seed: u64, length: usize) -> Outcome {
    let mut rng = Rng::new(seed);
    let mut made = 0;
    let mut run = Run::new(&format!("seed-{seed}"));
    let mut steps = Vec::new();
    let mut broke = None;
    for _ in 0..length {
        let step = match catch_unwind(AssertUnwindSafe(|| run.plan(&mut rng, &mut made))) {
            Ok(step) => step,
            Err(_) => {
                broke = Some(format!(
                    "panic while planning: {}",
                    PANIC.with(|heard| heard.take())
                ));
                break;
            }
        };
        steps.push(step.clone());
        if let Err(why) = run.take(&step) {
            broke = Some(why);
            break;
        }
    }
    if broke.is_none() {
        broke = run.there_and_back().err();
    }
    Outcome {
        steps,
        broke,
        tally: std::mem::take(&mut run.tally),
    }
}

/// `step` for a report: its requests as JSON, without what is empty or zero.
pub fn told(step: &Step) -> String {
    fn bare(value: serde_json::Value) -> Option<serde_json::Value> {
        use serde_json::Value;
        match value {
            Value::Null | Value::Bool(false) => None,
            Value::String(text) if text.is_empty() => None,
            Value::Number(number) if number.as_f64() == Some(0.0) => None,
            Value::Array(items) if items.is_empty() => None,
            Value::Array(items) => Some(Value::Array(
                items
                    .into_iter()
                    .map(|item| bare(item).unwrap_or(Value::from(0)))
                    .collect(),
            )),
            Value::Object(map) => {
                let map: serde_json::Map<_, _> = map
                    .into_iter()
                    .filter_map(|(key, item)| Some((key, bare(item)?)))
                    .collect();
                (!map.is_empty()).then_some(Value::Object(map))
            }
            other => Some(other),
        }
    }
    let list = |requests: &[Request]| {
        requests
            .iter()
            .map(|request| {
                if let Request::RestoreMaterials { materials } = request {
                    return format!("restore_materials {:?}", materials.by_id().keys());
                }
                serde_json::to_value(request)
                    .ok()
                    .and_then(bare)
                    .map_or_else(|| format!("{request:?}"), |value| value.to_string())
            })
            .collect::<Vec<_>>()
            .join("\n    ")
    };
    match step {
        Step::Edit(requests) => format!("edit\n    {}", list(requests)),
        Step::Fold(requests) => format!("fold\n    {}", list(requests)),
        Step::Drag(edits, keep) => format!(
            "drag, kept: {keep}\n    {}",
            edits
                .iter()
                .map(|requests| list(requests))
                .collect::<Vec<_>>()
                .join("\n    --\n    ")
        ),
        other => format!("{other:?}"),
    }
}

/// What `steps` break, taken from the start.
pub fn replay(steps: &[Step]) -> Option<String> {
    let mut run = Run::new("replay");
    for step in steps {
        if let Err(why) = run.take(step) {
            return Some(why);
        }
    }
    run.there_and_back().err()
}

/// A failure without its ids and numbers, so two of one kind compare equal.
pub fn kind(why: &str) -> String {
    why.split_whitespace()
        .filter(|word| !word.chars().any(|letter| letter.is_ascii_digit()))
        .take(14)
        .collect::<Vec<_>>()
        .join(" ")
}

/// The fewest of `steps` that still break in the same way.
pub fn shrink(steps: &[Step], why: &str) -> Vec<Step> {
    let same = |steps: &[Step]| replay(steps).is_some_and(|now| kind(&now) == kind(why));
    let mut steps = steps.to_vec();
    if !same(&steps) {
        return steps;
    }
    let mut size = steps.len().div_ceil(2);
    loop {
        let mut at = 0;
        let mut fewer = false;
        while at < steps.len() {
            let mut without = steps.clone();
            without.drain(at..(at + size).min(steps.len()));
            if same(&without) {
                steps = without;
                fewer = true;
            } else {
                at += size;
            }
        }
        if size > 1 {
            size = size.div_ceil(2);
        } else if !fewer {
            break;
        }
    }
    // Then the edits within each drag, and the requests within each step.
    for at in 0..steps.len() {
        let mut index = 0;
        loop {
            let mut without = steps.clone();
            let Step::Drag(edits, _) = &mut without[at] else {
                break;
            };
            if index >= edits.len() {
                break;
            }
            edits.remove(index);
            if same(&without) {
                steps = without;
            } else {
                index += 1;
            }
        }
    }
    for at in 0..steps.len() {
        let mut index = 0;
        loop {
            let mut without = steps.clone();
            let (Step::Edit(requests) | Step::Fold(requests)) = &mut without[at] else {
                break;
            };
            if index >= requests.len() || requests.len() == 1 {
                break;
            }
            // Without what a paste puts back, its clips name nothing.
            let kept = matches!(requests[index], Request::RestoreMaterials { .. });
            requests.remove(index);
            if !kept && same(&without) {
                steps = without;
            } else {
                index += 1;
            }
        }
    }
    steps
}
