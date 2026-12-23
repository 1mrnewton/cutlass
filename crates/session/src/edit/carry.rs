//! What a packed main row takes along.
//!
//! With the magnet on, one edit of a main clip moves many: the clip goes to
//! its place, and the clips behind it close the gap or make room. Each takes
//! the clips linked to it and grouped with it along. All of them move once,
//! by how far their main clip went from where it was before the edit to
//! where the magnet left it, and are held against their rows only then:
//! where a clip passes on the way is no place it stays.
//!
//! A clip that follows can still end over one that stays where it is, as one
//! that follows nothing does. The order of the main row is what was asked
//! for, so the clip that follows goes to a row opened right over its own, and
//! keeps its time over its main clip. It never goes to a row that was there
//! for something else, as what is drawn over what would then change, now or
//! at a later edit. It comes back to its own row, and the opened one goes,
//! once an edit leaves room for it there.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use cutlass_model::{
    Draft, LinkageSettings, Micros, Segment, SegmentId, TimeRange, Track, TrackId,
};

use super::linkage::{self, Segments};
use super::{EditError, ensure_unlocked};

/// The draft as it was before a request.
pub struct Before {
    pub(super) segments: Segments,
    /// The clips of the main row, in its order.
    pub(super) main: Vec<SegmentId>,
}

impl Before {
    #[must_use]
    pub fn of(draft: &Draft) -> Self {
        let main = draft.tracks.iter().find(|track| track.is_main());
        let mut main: Vec<&Segment> = main.iter().flat_map(|track| &track.segments).collect();
        main.sort_by_key(|segment| segment.target.start.0);
        Self {
            segments: linkage::segments_of(draft),
            main: main.iter().map(|segment| segment.id.clone()).collect(),
        }
    }
}

/// What a request left for [`follow_main`] once the main row is packed.
#[derive(Default)]
pub struct Waiting {
    /// Each main clip the request itself moved or resized, before and after.
    pub(super) edits: Vec<(Segment, Segment)>,
    /// The clips that moved with a clip on another row, that one included.
    pub(super) moved: BTreeSet<SegmentId>,
}

/// Bring the clips on the packed main row that are grouped with `old`, or
/// follow it, along to where the request put it, for the magnet to pack.
/// Those that sat right before and after it stay so.
pub(super) fn bring_main_mates(
    draft: &mut Draft,
    before: &Before,
    old: &Segment,
    delta: i64,
    settings: &LinkageSettings,
) -> Result<(), EditError> {
    let mut mates = linkage::group_mates(draft, old);
    mates.extend(linkage::following(draft, &old.id, settings));
    let Some(row) = draft.tracks.iter_mut().find(|track| track.is_main()) else {
        return Ok(());
    };
    mates.retain(|id| row.segments.iter().any(|segment| &segment.id == id));
    if mates.is_empty() {
        return Ok(());
    }
    let beside = |ids: &mut dyn Iterator<Item = &SegmentId>| -> Vec<SegmentId> {
        ids.take_while(|id| mates.contains(*id)).cloned().collect()
    };
    let here = row.segments.iter().find(|segment| segment.id == old.id);
    let here = here.map(|segment| segment.target.start);
    let at = before.main.iter().position(|id| id == &old.id);
    let (mut ahead, behind) = match (here, at) {
        (Some(_), Some(at)) => (
            beside(&mut before.main[..at].iter().rev()),
            beside(&mut before.main[at + 1..].iter()),
        ),
        _ => (Vec::new(), Vec::new()),
    };
    ahead.reverse();
    let mut lifted: HashMap<SegmentId, Segment> = HashMap::new();
    let mut rest = Vec::with_capacity(row.segments.len());
    for mut segment in std::mem::take(&mut row.segments) {
        if ahead.contains(&segment.id) || behind.contains(&segment.id) {
            lifted.insert(segment.id.clone(), segment);
            continue;
        }
        if mates.contains(&segment.id) {
            segment.target.start = later(segment.target.start, delta)?;
        }
        rest.push(segment);
    }
    // The magnet keeps clips of one start in this order.
    let mut take = |ids: &[SegmentId]| -> Vec<Segment> {
        let clips = ids.iter().filter_map(|id| lifted.remove(id));
        clips
            .map(|mut segment| {
                segment.target.start = here.unwrap_or(segment.target.start);
                segment
            })
            .collect()
    };
    let (ahead, behind) = (take(&ahead), take(&behind));
    let at = rest.iter().position(|segment| segment.id == old.id);
    let at = at.unwrap_or(rest.len());
    let after = (at + 1).min(rest.len());
    rest.splice(after..after, behind);
    rest.splice(at..at, ahead);
    row.segments = rest;
    Ok(())
}

/// How far a main clip took what rides on it.
struct Shift<'a> {
    id: SegmentId,
    group: String,
    /// From before the request.
    whole: i64,
    /// From just before the magnet packed the row.
    packed: i64,
    /// The clip before and after, when the request itself changed it.
    edit: Option<&'a (Segment, Segment)>,
}

/// Move what is linked to each main clip, or grouped with it, by as much as
/// the clip moved, now that the main row is packed. `unpacked` holds where
/// the main clips started just before that.
pub(super) fn follow_main(
    draft: &mut Draft,
    before: &Before,
    unpacked: &HashMap<SegmentId, i64>,
    waiting: &Waiting,
    settings: &LinkageSettings,
) -> Result<(), EditError> {
    let shifts = shifts(draft, before, unpacked, waiting)?;
    if shifts.is_empty() {
        return Ok(());
    }
    let riders = Riders::of(draft, settings);
    let moves = riders.moves(&shifts, &waiting.moved);

    // Each edit that made its clip longer or shorter, with its followers.
    let mut resized = Vec::new();
    for (old, new) in shifts.iter().filter_map(|shift| shift.edit) {
        if new.target.duration != old.target.duration {
            let sounds = linkage::trimmed_sounds(draft, old, new, riders.following(&old.id));
            resized.push((old, new, sounds));
        }
    }
    // Room is made before it is taken.
    let shorter = |old: &Segment, new: &Segment| new.target.duration < old.target.duration;
    for (old, new, sounds) in resized.iter().filter(|(old, new, _)| shorter(old, new)) {
        linkage::scale_durations(draft, old, new, sounds, false)?;
    }
    shift(draft, &moves)?;
    for (old, new, sounds) in resized.iter().filter(|(old, new, _)| !shorter(old, new)) {
        linkage::scale_durations(draft, old, new, sounds, false)?;
    }
    let mut changed: HashMap<SegmentId, (u8, i64)> = moves
        .into_iter()
        .map(|(id, moved)| (id, (if moved.asked { 2 } else { 1 }, moved.by)))
        .collect();
    for (_, _, sounds) in resized {
        for (id, _) in &sounds {
            changed.entry(id.clone()).or_insert((1, 0));
        }
        linkage::play_parts(draft, sounds)?;
    }

    let spans: HashMap<SegmentId, TimeRange> = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .map(|segment| (segment.id.clone(), segment.target.clone()))
        .collect();
    // One that ends where it was, as long as it was, leaves none behind.
    let went = |shift: &&Shift<'_>| {
        let resized = |(old, new): &(Segment, Segment)| old.target.duration != new.target.duration;
        shift.whole != 0 || shift.edit.is_some_and(resized)
    };
    for shift in shifts.iter().filter(went) {
        for id in riders.following(&shift.id) {
            let (Some(clip), Some(rider)) = (spans.get(&shift.id), spans.get(id)) else {
                continue;
            };
            if linkage::entirely_outside(rider, clip)? {
                linkage::reap_one(draft, &shift.id, id)?;
            }
        }
    }
    settle(draft, &before.segments, &changed)
}

/// Every main clip that moved, or that the request changed, those of the
/// request first.
fn shifts<'a>(
    draft: &Draft,
    before: &Before,
    unpacked: &HashMap<SegmentId, i64>,
    waiting: &'a Waiting,
) -> Result<Vec<Shift<'a>>, EditError> {
    let row = draft.tracks.iter().find(|track| track.is_main());
    let row = row.map(|track| track.segments.as_slice()).unwrap_or(&[]);
    let starts: HashMap<&SegmentId, i64> = row
        .iter()
        .map(|segment| (&segment.id, segment.target.start.0))
        .collect();
    let mut shifts = Vec::new();
    let mut seen = BTreeSet::new();
    for edit in &waiting.edits {
        let (old, new) = edit;
        // One that left the main row is where the request put it.
        let start = starts.get(&old.id).copied().unwrap_or(new.target.start.0);
        let whole = apart(start, old.target.start.0)?;
        seen.insert(&old.id);
        shifts.push(Shift {
            id: old.id.clone(),
            group: old.group_id.clone(),
            whole,
            packed: whole,
            edit: Some(edit),
        });
    }
    for segment in row.iter().filter(|segment| !seen.contains(&segment.id)) {
        let start = segment.target.start.0;
        let packed = apart(start, unpacked.get(&segment.id).copied().unwrap_or(start))?;
        // One the request put here has come from nowhere else.
        let whole = match before.segments.get(&segment.id) {
            Some(old) => apart(start, old.target.start.0)?,
            None => packed,
        };
        if whole != 0 || packed != 0 {
            shifts.push(Shift {
                id: segment.id.clone(),
                group: segment.group_id.clone(),
                whole,
                packed,
                edit: None,
            });
        }
    }
    Ok(shifts)
}

/// How far a clip goes, and whether the clip it goes with is the one the
/// request moved, not one the magnet pushed.
struct Moved {
    by: i64,
    asked: bool,
}

/// The clips on other rows that go with the main clips.
struct Riders {
    following: HashMap<SegmentId, Vec<SegmentId>>,
    groups: HashMap<String, Vec<SegmentId>>,
}

impl Riders {
    fn of(draft: &Draft, settings: &LinkageSettings) -> Self {
        let mut allowed: BTreeSet<&SegmentId> = BTreeSet::new();
        let mut groups: HashMap<String, Vec<SegmentId>> = HashMap::new();
        for track in draft.tracks.iter().filter(|track| !track.is_main()) {
            for segment in &track.segments {
                if settings.enabled && settings.follow.allows(track) {
                    allowed.insert(&segment.id);
                }
                if !segment.group_id.is_empty() {
                    let group = groups.entry(segment.group_id.clone()).or_default();
                    group.push(segment.id.clone());
                }
            }
        }
        let mut following: HashMap<SegmentId, Vec<SegmentId>> = HashMap::new();
        for pair in linkage::pairs(draft) {
            if allowed.contains(&pair.dependent) {
                let ids = following.entry(pair.owner).or_default();
                ids.push(pair.dependent);
            }
        }
        Self { following, groups }
    }

    fn following(&self, owner: &SegmentId) -> &[SegmentId] {
        self.following.get(owner).map_or(&[], Vec::as_slice)
    }

    /// How far each clip goes. A group goes once, though it may have two
    /// clips on the main row, and a clip that follows one main clip and is
    /// grouped with another goes with the one it follows. The clips in
    /// `moved` took their main clip along, so they only go back with it.
    fn moves(
        &self,
        shifts: &[Shift<'_>],
        moved: &BTreeSet<SegmentId>,
    ) -> BTreeMap<SegmentId, Moved> {
        let mut groups: BTreeSet<&str> = BTreeSet::new();
        let mut grouped: BTreeMap<SegmentId, Moved> = BTreeMap::new();
        let mut followed: BTreeMap<SegmentId, Moved> = BTreeMap::new();
        for shift in shifts {
            let go = |id: &SegmentId| Moved {
                by: if moved.contains(id) && moved.contains(&shift.id) {
                    shift.packed
                } else {
                    shift.whole
                },
                asked: shift.edit.is_some(),
            };
            let goes = shift.whole != 0 || shift.packed != 0;
            if goes && !shift.group.is_empty() && groups.insert(&shift.group) {
                let mates = self.groups.get(&shift.group).into_iter().flatten();
                let mates = mates.filter(|id| **id != shift.id);
                grouped.extend(mates.map(|id| (id.clone(), go(id))));
            }
            for id in self.following(&shift.id) {
                followed.entry(id.clone()).or_insert_with(|| go(id));
            }
        }
        // One whose own clip ends where it was stays with it.
        grouped.extend(followed);
        grouped.retain(|_, moved| moved.by != 0);
        grouped
    }
}

/// Move each clip by its distance, holding none against its row.
fn shift(draft: &mut Draft, moves: &BTreeMap<SegmentId, Moved>) -> Result<(), EditError> {
    if moves.is_empty() {
        return Ok(());
    }
    for track in &mut draft.tracks {
        let mut any = false;
        for segment in &mut track.segments {
            if let Some(moved) = moves.get(&segment.id) {
                ensure_unlocked(track.attribute)?;
                segment.target.start = later(segment.target.start, moved.by)?;
                any = true;
            }
        }
        if any {
            track.segments.sort_by_key(|segment| segment.target.start.0);
        }
    }
    Ok(())
}

/// Clips of one row that touch and moved by as much. They stay on one row,
/// so a transition between two holds and captions stay together.
struct Run {
    ids: Vec<SegmentId>,
    start: i64,
    end: i64,
    /// The row it is on, counted up from the lowest of its stack.
    from: usize,
    /// 0 for clips that stayed, 1 for those the magnet pushed, 2 for those
    /// of the clip the request moved.
    rank: u8,
}

/// The clips put on one row, by their start: the end of each, and where the
/// clip was before the edit.
type Level = BTreeMap<i64, (i64, Option<TimeRange>)>;

fn over(level: &Level, start: i64, end: i64) -> impl Iterator<Item = &Option<TimeRange>> {
    let clips = level.range(..end).rev();
    clips
        .take_while(move |(_, (until, _))| *until > start)
        .map(|(_, (_, was))| was)
}

/// Hold the clips the edit `changed` against their rows: it holds their
/// rank, as in [`Run`], and how far each went. `was` has the clips as they
/// were before the edit.
///
/// A row and the rows opened from it are one stack. Each of its clips goes
/// to the lowest row of the stack with room, or to a new one on top, over
/// each clip it was drawn over before. So one that comes to lie over
/// another goes up, and comes back down when an edit makes the room.
pub(super) fn settle(
    draft: &mut Draft,
    was: &Segments,
    changed: &HashMap<SegmentId, (u8, i64)>,
) -> Result<(), EditError> {
    let mut at = 0;
    while at < draft.tracks.len() {
        let rows = stack(&draft.tracks[at..]);
        let stacked = &draft.tracks[at..at + rows];
        let clips = || stacked.iter().flat_map(|track| &track.segments);
        let mut any = false;
        for segment in clips().filter(|segment| changed.contains_key(&segment.id)) {
            any = true;
            if segment.target.duration.0 <= 0 {
                return Err(EditError::Range(
                    cutlass_model::RangeError::NonPositiveDuration,
                ));
            }
        }
        at += rows;
        if any && (rows > 1 || overlaps(&stacked[0])) {
            at += restack(draft, at - rows..at, was, changed);
        }
    }
    Ok(())
}

/// After an edit of many requests, let the clips on the rows it opened, those
/// not in `rows`, back down to where there is room at the end of it.
pub(super) fn tidy(draft: &mut Draft, rows: &BTreeSet<TrackId>) {
    let new = |track: &Track| home(&track.id) != track.id.as_str() && !rows.contains(&track.id);
    if !draft.tracks.iter().any(new) {
        return;
    }
    let now = linkage::segments_of(draft);
    let mut at = 0;
    while at < draft.tracks.len() {
        let rows = stack(&draft.tracks[at..]);
        at += rows;
        if draft.tracks[at - rows..at].iter().any(new) {
            at += restack(draft, at - rows..at, &now, &HashMap::new());
        }
    }
}

/// How many of `tracks`, from the first, are one stack: opened from one row
/// and with the same settings.
fn stack(tracks: &[Track]) -> usize {
    let Some(first) = tracks.first().filter(|track| !track.is_main()) else {
        return 1;
    };
    let same = |track: &&Track| {
        !track.is_main()
            && home(&track.id) == home(&first.id)
            && track.kind == first.kind
            && track.flag == first.flag
            && track.attribute == first.attribute
            && track.translated_to == first.translated_to
    };
    tracks.iter().take_while(same).count()
}

fn overlaps(track: &Track) -> bool {
    let mut end = i64::MIN;
    track.segments.iter().any(|segment| {
        let over = segment.target.start.0 < end;
        end = end.max(segment.target.end().0);
        over
    })
}

/// Lay out the stack at `rows` again, as [`settle`] says. Answers how many
/// rows it opened.
fn restack(
    draft: &mut Draft,
    rows: std::ops::Range<usize>,
    was: &Segments,
    changed: &HashMap<SegmentId, (u8, i64)>,
) -> usize {
    let (top, bottom) = (rows.start, rows.end);
    let mut runs: Vec<Run> = Vec::new();
    for (from, track) in draft.tracks[rows].iter().rev().enumerate() {
        runs.extend(runs_of(track, from, changed));
    }
    // From the lowest row up, so what a clip was drawn over has its place
    // before it. On one row the clips that stayed come first.
    runs.sort_by_key(|run| (run.from, run.rank));
    let mut levels: Vec<Level> = Vec::new();
    let mut to: HashMap<SegmentId, usize> = HashMap::new();
    let ends: HashMap<&SegmentId, &TimeRange> = (draft.tracks[top..bottom].iter())
        .flat_map(|track| &track.segments)
        .map(|segment| (&segment.id, &segment.target))
        .collect();
    for run in &runs {
        let level = if run.from == 0 && run.rank == 0 {
            0
        } else {
            let was_over = |level: &Level| {
                run.ids.iter().any(|id| {
                    let (Some(now), Some(old)) = (ends.get(id), was.get(id)) else {
                        return false;
                    };
                    over(level, now.start.0, now.end().0)
                        .flatten()
                        .any(|under| meet(under, &old.target))
                })
            };
            let floor = levels.iter().rposition(was_over).map_or(0, |at| at + 1);
            let free = |level: &Level| over(level, run.start, run.end).next().is_none();
            let room = levels[floor..].iter().position(free);
            room.map_or(levels.len(), |at| floor + at)
        };
        if level >= levels.len() {
            levels.resize_with(level + 1, Level::new);
        }
        for id in &run.ids {
            if let Some(now) = ends.get(id) {
                let old = was.get(id).map(|segment| segment.target.clone());
                levels[level].insert(now.start.0, (now.end().0, old));
            }
            if level != run.from {
                to.insert(id.clone(), level);
            }
        }
    }
    if to.is_empty() {
        return 0;
    }
    let opened = levels.len().saturating_sub(bottom - top);
    for _ in 0..opened {
        let row = &draft.tracks[top];
        let track = opened_from(row, new_row_id(draft, &row.id));
        draft.tracks.insert(top, track);
    }
    let bottom = bottom + opened;
    let mut lifted: Vec<(usize, Segment)> = Vec::new();
    for track in &mut draft.tracks[top..bottom] {
        for segment in std::mem::take(&mut track.segments) {
            match to.get(&segment.id) {
                Some(&level) => lifted.push((level, segment)),
                None => track.segments.push(segment),
            }
        }
    }
    for (level, segment) in lifted {
        draft.tracks[bottom - 1 - level].segments.push(segment);
    }
    for track in &mut draft.tracks[top..bottom] {
        track.segments.sort_by_key(|segment| segment.target.start.0);
    }
    opened
}

/// Whether two clips were on screen at one time.
fn meet(one: &TimeRange, other: &TimeRange) -> bool {
    one.start < other.end() && other.start < one.end()
}

/// The clips of `track` in runs.
fn runs_of(track: &Track, from: usize, changed: &HashMap<SegmentId, (u8, i64)>) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    // The run each distance is in now, as two can lie over each other.
    let mut open: HashMap<Option<i64>, usize> = HashMap::new();
    for segment in &track.segments {
        let (rank, by) = match changed.get(&segment.id) {
            Some(&(rank, by)) => (rank, Some(by)),
            None => (0, None),
        };
        let (start, end) = (segment.target.start.0, segment.target.end().0);
        match open.get(&by).map(|&at| &mut runs[at]) {
            Some(run) if run.end == start => {
                run.ids.push(segment.id.clone());
                run.end = end;
                run.rank = run.rank.max(rank);
            }
            _ => {
                open.insert(by, runs.len());
                runs.push(Run {
                    ids: vec![segment.id.clone()],
                    start,
                    end,
                    from,
                    rank,
                });
            }
        }
    }
    runs
}

/// An empty row with the settings of `track`.
fn opened_from(track: &Track, id: TrackId) -> Track {
    Track {
        id,
        kind: track.kind.clone(),
        flag: track.flag,
        attribute: track.attribute,
        name: track.name.clone(),
        is_default_name: track.is_default_name,
        translated_to: track.translated_to.clone(),
        segments: Vec::new(),
        rest: track.rest.clone(),
    }
}

/// The name of the row a stack began with: `id`, without the end that
/// [`new_row_id`] gives.
fn home(id: &TrackId) -> &str {
    match id.as_str().rsplit_once("+row") {
        Some((name, number)) if number.parse::<u64>().is_ok() => name,
        _ => id.as_str(),
    }
}

/// An id for a row opened next to `row` that no row has.
fn new_row_id(draft: &Draft, row: &TrackId) -> TrackId {
    let ids: BTreeSet<&str> = draft.tracks.iter().map(|track| track.id.as_str()).collect();
    // A row opened next to one opened so is named after the first.
    let name = home(row);
    let mut number = 2_u64;
    loop {
        let id = format!("{name}+row{number}");
        if !ids.contains(id.as_str()) {
            return TrackId::new(id);
        }
        number += 1;
    }
}

fn apart(to: i64, from: i64) -> Result<i64, EditError> {
    to.checked_sub(from).ok_or(FAR)
}

fn later(start: Micros, by: i64) -> Result<Micros, EditError> {
    start.0.checked_add(by).map(Micros).ok_or(FAR)
}

const FAR: EditError = EditError::Range(cutlass_model::RangeError::EndOverflow);
