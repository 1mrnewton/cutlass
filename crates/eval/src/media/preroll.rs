//! Opening clips before they are drawn, inside compound clips too, and
//! which cuts of a multi-camera clip share their files.
//!
//! A cut of a multi-camera clip names one compound clip many times along a
//! row. Its cuts draw from one set of open files, so each camera's file is
//! opened once for the row however often it is cut to, and stays open while
//! another camera is shown.

use std::cell::Cell;
use std::collections::HashSet;

use cutlass_engine::{ReaderFactory, map_timeline, placement_of};
use cutlass_model::{
    Draft, DraftId, MaterialDraft, MaterialId, MaterialRef, Micros, PlayedRows, Segment, SegmentId,
    Track, TrackId,
};

use super::{OpenClips, Subject};
use crate::nest::{MAX_WALKED_COMPOUNDS, descend, skips_child};
use crate::transition::{drawn_until, first_drawn, has_transition};

/// Frames a camera goes undrawn before its decoded pictures are dropped.
/// Its file stays open.
const REST_AFTER: u64 = 8;
const PHONE: bool = cfg!(any(target_os = "ios", target_os = "android"));
/// Clips left open besides those on screen, over all of a project's clips
/// and compounds. An open clip holds its file open twice, a decode thread
/// and the pictures decoded ahead, and a Mac gives a process 256 files:
/// without a limit, a long row of short takes, times nine cameras side by
/// side, runs out of them. The ones wanted last stay, so going back over a
/// cut or to a camera opens nothing. A phone keeps fewer: a 4K clip holds a
/// video decoder and some 150 MB of pictures, and iOS ends an app that takes
/// too much.
pub(super) const IDLE_OPEN: usize = if PHONE { 8 } else { 16 };
/// Clips opened before they are drawn, the soonest first, over the project
/// too. More than [`IDLE_OPEN`] on a desktop, so nine cameras side by side
/// can each have their next two takes ready; clips that have played close for
/// them. Every clip of the next cut is opened, whatever the count.
pub(super) const AHEAD_OPEN: usize = if PHONE { 8 } else { 24 };
/// How much of the movie a clip stays open for after an export last drew it,
/// so one that comes and goes is not opened again and again.
const LINGER: i64 = 1_000_000;
/// Cuts whose inside times are this close play on from one to the next.
const RUNS_ON: u64 = 50_000;

/// How many clips may be open besides those on screen.
#[derive(Clone, Copy, Debug)]
pub(super) struct Limits {
    /// Left open once they have played: [`IDLE_OPEN`].
    idle: usize,
    /// Opened before they are drawn: [`AHEAD_OPEN`].
    ahead: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            idle: IDLE_OPEN,
            ahead: AHEAD_OPEN,
        }
    }
}

/// Whose files a compound clip draws from.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum NestKey {
    /// This clip's alone.
    Clip(SegmentId),
    /// Every cut of the multi-camera clip `material` on `row`. The same
    /// clip on another row has its own, as the two can play at once.
    Cameras {
        row: TrackId,
        material: MaterialId,
        /// Two cuts that meet and want different pictures of one camera
        /// alternate between two sets, so neither pulls the other's file
        /// away from it.
        second: bool,
    },
}

impl NestKey {
    /// The files `segment` of `draft`, a clip of `material`, draws from.
    pub(crate) fn of(draft: &Draft, material: &MaterialDraft, segment: &Segment) -> Self {
        if material.multicam.is_none() {
            return Self::Clip(segment.id.clone());
        }
        draft
            .tracks
            .iter()
            .find_map(|row| {
                let place = row.segments.iter().position(|clip| clip.id == segment.id)?;
                Some(Self::at(draft, row, place, material))
            })
            .unwrap_or_else(|| Self::Clip(segment.id.clone()))
    }

    /// [`Self::of`] for the clip at `place` on `row`.
    fn at(draft: &Draft, row: &Track, place: usize, material: &MaterialDraft) -> Self {
        let second = place % 2 == 1
            && (fights(draft, row, place, material)
                || place
                    .checked_sub(1)
                    .is_some_and(|before| fights(draft, row, before, material)));
        Self::Cameras {
            row: row.id.clone(),
            material: material.id.clone(),
            second,
        }
    }
}

/// Whether the clip at `place` on `row` and the one after it want different
/// pictures of one camera of `material` around their cut: across a
/// transition, or where the inside does not play on.
fn fights(draft: &Draft, row: &Track, place: usize, material: &MaterialDraft) -> bool {
    let (Some(one), Some(next)) = (row.segments.get(place), row.segments.get(place + 1)) else {
        return false;
    };
    let same = |clip: &Segment| clip.material_id.as_str() == material.id.as_str();
    let end = one.target.start.0.saturating_add(one.target.duration.0);
    if !same(one) || !same(next) || end != next.target.start.0 {
        return false;
    }
    let runs_on = match (
        inside_time(draft, one, Micros(end.saturating_sub(1))),
        inside_time(draft, next, next.target.start),
    ) {
        (Some(last), Some(first)) => {
            one.reverse == next.reverse && last.0.abs_diff(first.0) <= RUNS_ON
        }
        _ => false,
    };
    if runs_on && !has_transition(draft, one) {
        return false;
    }
    let Some(inside) = material.draft.as_deref() else {
        return false;
    };
    let (one, next) = (
        PlayedRows::of(material, one),
        PlayedRows::of(material, next),
    );
    inside.tracks.iter().any(|camera| {
        one.drawn(camera)
            && next.drawn(camera)
            && camera.segments.iter().any(|clip| {
                matches!(
                    inside.materials.get(clip.material_id.as_str()),
                    Some(MaterialRef::Video(_) | MaterialRef::Draft(_))
                )
            })
    })
}

/// The time inside compound clip `segment` that it plays at `time`.
fn inside_time(draft: &Draft, segment: &Segment, time: Micros) -> Option<Micros> {
    map_timeline(&placement_of(draft, segment).ok()?, time).ok()
}

/// When an open clip was last wanted, counted in frames drawn.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Wanted {
    /// Drawn, or `None` when only looked ahead at.
    drawn: Option<u64>,
    /// Drawn or looked ahead at.
    pub(super) last: u64,
    /// Its decoded pictures were dropped. Only cameras rest.
    resting: bool,
}

impl Wanted {
    /// Neither frame `now` nor the one before it drew it. The one before
    /// counts, as `now` most likely draws the same and may not have come to
    /// it yet.
    fn off_screen(&self, now: u64) -> bool {
        self.drawn.is_none_or(|drawn| drawn.saturating_add(1) < now)
    }

    /// Neither frame `now` nor the one before it drew it or looked ahead at
    /// it.
    fn passed(&self, now: u64) -> bool {
        self.last.saturating_add(1) < now
    }

    /// Nothing has wanted it for a while at frame `now`.
    fn idle(&self, now: u64) -> bool {
        self.last.saturating_add(REST_AFTER) < now
    }
}

/// The stretch of a draft that is about to play, from where it is now to
/// where it will be. It runs backward inside a reversed clip.
#[derive(Clone, Copy)]
struct Sweep {
    from: i64,
    to: i64,
    /// What is at `from` is on screen already.
    seen: bool,
    /// How long until `from` plays: 0 but inside a compound still to come.
    wait: u64,
}

/// One look ahead, the same all the way down.
struct Look<'a> {
    media: &'a ReaderFactory,
    revision: u64,
    count: u64,
    /// How many more compound clips are gone into.
    left: Cell<u32>,
    /// How many more clips may be open ahead of the time they are drawn.
    ahead: Cell<usize>,
    /// How long until the soonest cut found so far. Its clips are opened
    /// even past the count. Inside a compound the time is the compound's.
    next: Cell<u64>,
}

/// A clip a sweep reaches.
struct Reached<'a> {
    row: &'a Track,
    place: usize,
    segment: &'a Segment,
    /// The timeline time first drawn of it.
    at: i64,
    /// Drawn where the sweep starts.
    now: bool,
    /// How far into the sweep it is first drawn.
    after: u64,
}

impl Sweep {
    /// Whether the clip at `place` of track `index` is drawn in the sweep,
    /// and where it comes on.
    fn reaches<'a>(self, draft: &'a Draft, index: usize, place: usize) -> Option<Reached<'a>> {
        let row = draft.tracks.get(index)?;
        let segment = row.segments.get(place)?;
        if !segment.visible || segment.source_range.is_none() || segment.target.duration.0 <= 0 {
            return None;
        }
        let (start, length) = (segment.target.start.0, segment.target.duration.0);
        let end = start.saturating_add(length);
        let (low, high) = (self.from.min(self.to), self.from.max(self.to));
        // A transition into a clip is never longer than the clip, and one
        // out of it ends inside the clip after it. So most of a long row is
        // passed by without a look at its transitions.
        if start.saturating_sub(length) > high
            || (end <= low
                && row
                    .segments
                    .get(place + 1)
                    .is_none_or(|next| next.target.start.0 > high))
        {
            return None;
        }
        let first = first_drawn(draft, index, place)?.0;
        let until = drawn_until(draft, index, place)?.0;
        if first > high || until <= low {
            return None;
        }
        let last = end - 1;
        let now = first <= self.from && self.from < until;
        let (at, after) = if now {
            (self.from.clamp(start, last), 0)
        } else if self.to >= self.from {
            (start, first.abs_diff(self.from))
        } else {
            (last, self.from.abs_diff(until - 1))
        };
        Some(Reached {
            row,
            place,
            segment,
            at,
            now,
            after,
        })
    }
}

impl OpenClips {
    /// Open the video clips that start after `time` and are first drawn
    /// within `horizon`, by a transition or at their own start, and start
    /// decoding each one's first picture, so playback reaching a cut finds
    /// it ready instead of opening and seeking on that frame. A compound
    /// clip's are its inside's, at the inside times it will play, on the
    /// rows it will draw. Past [`AHEAD_OPEN`] clips the ones after the next
    /// cut wait. This
    /// draws no frame: the clips the last one drew still count as on screen,
    /// and none of them closes for one opened ahead.
    pub fn preroll(
        &mut self,
        media: &ReaderFactory,
        draft: &Draft,
        revision: u64,
        time: Micros,
        horizon: Micros,
    ) {
        self.prepare(draft, revision);
        let until = Micros(time.0.saturating_add(horizon.0));
        self.models
            .preroll(self.root.as_deref(), draft, time, until);
        self.looks = self.looks.wrapping_add(1);
        let look = Look {
            media,
            revision,
            count: self.looks,
            left: Cell::new(MAX_WALKED_COMPOUNDS),
            ahead: Cell::new(self.limits.ahead),
            next: Cell::new(u64::MAX),
        };
        let sweep = Sweep {
            from: time.0,
            to: time.0.saturating_add(horizon.0),
            seen: true,
            wait: 0,
        };
        self.look_ahead(&look, draft, &PlayedRows::plain(), &[], sweep);
        // What was opened takes the place of what has played.
        self.close_passed(self.drawn);
    }

    fn look_ahead(
        &mut self,
        look: &Look<'_>,
        draft: &Draft,
        rows: &PlayedRows<'_>,
        ancestors: &[DraftId],
        sweep: Sweep,
    ) {
        self.prepare(draft, look.revision);
        if self.claimed.0 != look.count {
            self.claimed.0 = look.count;
            self.claimed.1.clear();
        }
        let mut reached = Vec::new();
        for (index, row) in draft.tracks.iter().enumerate() {
            if rows.drawn(row) {
                let places = 0..row.segments.len();
                reached.extend(places.filter_map(|place| sweep.reaches(draft, index, place)));
            }
        }
        // What is on screen has its files first, then the soonest.
        reached.sort_by_key(|clip| (!clip.now, clip.after));
        for clip in reached {
            match draft.materials.get(clip.segment.material_id.as_str()) {
                Some(MaterialRef::Video(video))
                    if !cutlass_lottie::is_lottie_path(&video.path) && !video.is_model() =>
                {
                    self.look_at(look, draft, &clip, sweep);
                }
                Some(MaterialRef::Draft(material)) => {
                    self.look_inside(look, draft, material, ancestors, &clip, sweep);
                }
                _ => {}
            }
        }
    }

    /// Open one video clip and start its first picture, unless it is being
    /// drawn or a sooner cut has its file.
    fn look_at(&mut self, look: &Look<'_>, draft: &Draft, clip: &Reached<'_>, sweep: Sweep) {
        let id = &clip.segment.id;
        let first = !self.claimed.1.contains(id);
        // Drawn now, not only held at its first frame by a transition.
        let seen = clip.now && sweep.seen && clip.segment.target.start.0 <= sweep.from;
        if first && !seen {
            let wait = sweep.wait.saturating_add(clip.after);
            match look.ahead.get().checked_sub(1) {
                Some(left) => look.ahead.set(left),
                None if wait <= look.next.get() => {}
                None => return,
            }
            // One a transition holds is on screen, not a cut to come.
            if wait > 0 {
                look.next.set(look.next.get().min(wait));
            }
        }
        self.claimed.1.insert(id.clone());
        let wanted = self.wanted.entry(id.clone()).or_default();
        wanted.last = self.drawn;
        wanted.resting = false;
        if seen {
            return;
        }
        if self.ensure_clip(look.media, draft, id)
            && first
            && let Some(source) = self.sources.get(id)
        {
            source.prefetch(Micros(clip.at));
        }
    }

    /// Go into a compound clip, over the inside times it will play.
    fn look_inside(
        &mut self,
        look: &Look<'_>,
        draft: &Draft,
        material: &MaterialDraft,
        ancestors: &[DraftId],
        clip: &Reached<'_>,
        sweep: Sweep,
    ) {
        let Some(inside) = material.draft.as_deref() else {
            return;
        };
        if skips_child(draft, inside, ancestors) || look.left.get() == 0 {
            return;
        }
        look.left.set(look.left.get() - 1);
        let Ok(map) = placement_of(draft, clip.segment) else {
            return;
        };
        let target = &clip.segment.target;
        let last = target.start.0.saturating_add(target.duration.0 - 1);
        let ends = sweep.to.clamp(target.start.0, last);
        let (Ok(from), Ok(to)) = (
            map_timeline(&map, Micros(clip.at)),
            map_timeline(&map, Micros(ends)),
        ) else {
            return;
        };
        let key = if material.multicam.is_some() {
            NestKey::at(draft, clip.row, clip.place, material)
        } else {
            NestKey::Clip(clip.segment.id.clone())
        };
        let inner = Sweep {
            from: from.0,
            to: to.0,
            seen: sweep.seen && clip.now,
            wait: sweep.wait.saturating_add(clip.after),
        };
        let rows = PlayedRows::of(material, clip.segment);
        let chain = descend(ancestors, &draft.id);
        self.child(&key)
            .look_ahead(look, inside, &rows, &chain, inner);
    }

    /// The clip `id` is drawn at `time`. A camera that was not on the frame
    /// before has just come on.
    pub(super) fn note_drawn(&mut self, id: &SegmentId, time: Micros) {
        let wanted = self.wanted.entry(id.clone()).or_default();
        let came_on = wanted
            .drawn
            .is_none_or(|drawn| drawn.saturating_add(1) < self.drawn);
        *wanted = Wanted {
            drawn: Some(self.drawn),
            last: self.drawn,
            resting: false,
        };
        if !self.cameras {
            return;
        }
        let Some(source) = self.sources.get(id) else {
            return;
        };
        if !self.holding {
            source.hold_from(None);
        } else if came_on {
            source.hold_from(Some(time));
        }
    }

    /// A frame of the project starts. Cameras nothing has wanted for a
    /// while drop their decoded pictures, and of all the clips not on
    /// screen, only the last [`IDLE_OPEN`] wanted stay open.
    pub(crate) fn begin_frame(&mut self) {
        self.drawn = self.drawn.wrapping_add(1);
        self.rest_idle(self.drawn);
        self.close_passed(self.drawn);
    }

    /// Close the clips wanted longest ago at frame `now`, until no more than
    /// [`IDLE_OPEN`] are open besides those on screen. One that was wanted
    /// on this frame or the one before stays, whatever the count.
    fn close_passed(&mut self, now: u64) {
        let mut others = Vec::new();
        self.open_wanted(&mut others);
        others.retain(|other| other.off_screen(now));
        self.close_past(others, self.limits.idle, now);
        self.drop_passed_nests(now, self.limits.idle, false);
    }

    /// Close the clips wanted longest ago until `keep` are open in all, and
    /// the compounds asked for longest ago until each draft has `keep`. One
    /// that the last two frames drew or looked ahead at stays, whatever the
    /// count. For a phone's preview, which keeps fewer than play does.
    pub fn close_all_but(&mut self, keep: usize) {
        let mut open = Vec::new();
        self.open_wanted(&mut open);
        self.close_past(open, keep, self.drawn);
        self.drop_passed_nests(self.drawn, keep, true);
    }

    /// Say that the next frame is drawn at `time` by a run that only goes
    /// forward, as an export does, and close the clips and compounds it last
    /// drew more than [`LINGER`] of the movie ago. A clip drawn again after
    /// that is opened again. Call it before each frame.
    pub fn forward_to(&mut self, time: Micros) {
        if self.forward.back().is_some_and(|(_, last)| *last > time) {
            self.forward.clear();
        }
        self.forward.push_back((self.drawn.saturating_add(1), time));
        let old = |(_, at): &(u64, Micros)| time.0.saturating_sub(at.0) > LINGER;
        let mut passed = false;
        while self.forward.front().is_some_and(old) {
            self.forward.pop_front();
            passed = true;
        }
        if passed && let Some((first, _)) = self.forward.front() {
            self.close_until(first.saturating_sub(1));
        }
    }

    /// Close every clip and compound last wanted by frame `last`.
    fn close_until(&mut self, last: u64) {
        let mut same = usize::MAX;
        self.close_before(last, &mut same);
        self.drop_nests_until(last);
    }

    fn drop_nests_until(&mut self, last: u64) {
        for nests in [&mut self.nests, &mut self.kept_nests] {
            nests.retain(|_, nest| nest.drawn > last);
            for nest in nests.values_mut() {
                nest.drop_nests_until(last);
            }
        }
    }

    /// Keep at most `most` clips open besides those on screen, for a test.
    #[cfg(test)]
    pub(super) fn keep_open(&mut self, most: usize) {
        self.limits = Limits {
            idle: most,
            ahead: most,
        };
    }

    /// Of the open clips `open`, close those past the `keep` wanted last,
    /// but none wanted on frame `now` or the one before.
    fn close_past(&mut self, mut open: Vec<Wanted>, keep: usize, now: u64) {
        if open.len() <= keep {
            return;
        }
        open.sort_unstable_by_key(|one| std::cmp::Reverse(one.last));
        let mut over = open.iter().skip(keep).filter(|one| one.passed(now));
        if let Some(newest) = over.next().map(|wanted| wanted.last) {
            // Of those last wanted on that same frame only some may go.
            let mut same = 1 + over.filter(|wanted| wanted.last == newest).count();
            self.close_before(newest, &mut same);
        }
    }

    /// When each open clip was last wanted.
    fn open_wanted(&self, found: &mut Vec<Wanted>) {
        found.extend(
            self.wanted
                .iter()
                .filter(|(id, _)| self.is_open(id))
                .map(|(_, wanted)| *wanted),
        );
        for nest in self.nests.values().chain(self.kept_nests.values()) {
            nest.open_wanted(found);
        }
    }

    /// Whether neither frame `now` nor the one before it asked for this
    /// compound, whose count of frames stands at the last that did.
    fn unasked(&self, now: u64) -> bool {
        self.drawn.saturating_add(1) < now
    }

    /// Let go of the compounds asked for longest ago at frame `now`, past
    /// `most` of them in one draft: each keeps the titles, shapes and
    /// backgrounds drawn in it. Those just asked for stay, and count toward
    /// `most` only with `all`.
    fn drop_passed_nests(&mut self, now: u64, most: usize, all: bool) {
        for nests in [&mut self.nests, &mut self.kept_nests] {
            let mut asked: Vec<u64> = nests
                .values()
                .filter(|nest| nest.unasked(now))
                .map(|nest| nest.drawn)
                .collect();
            let on = if all { nests.len() - asked.len() } else { 0 };
            let room = most.saturating_sub(on);
            if asked.len() > room {
                asked.sort_unstable_by(|a, b| b.cmp(a));
                if let Some(oldest) = asked.get(room).copied() {
                    nests.retain(|_, nest| !nest.unasked(now) || nest.drawn > oldest);
                }
            }
            for nest in nests.values_mut() {
                nest.drop_passed_nests(now, most, all);
            }
        }
    }

    fn is_open(&self, id: &SegmentId) -> bool {
        self.sources.contains_key(id) || self.kept.contains_key(id)
    }

    /// Close every clip last wanted before frame `newest`, and `same` of
    /// those last wanted on it, with the videos that light and cut them.
    fn close_before(&mut self, newest: u64, same: &mut usize) {
        let mut gone: Vec<(u64, SegmentId)> = self
            .wanted
            .iter()
            .filter(|(_, wanted)| wanted.last <= newest)
            .map(|(id, wanted)| (wanted.last, id.clone()))
            .collect();
        gone.sort_unstable();
        for (last, id) in &gone {
            if last == &newest && self.is_open(id) {
                let Some(left) = same.checked_sub(1) else {
                    continue;
                };
                *same = left;
            }
            self.wanted.remove(id);
            self.sources.remove(id);
            self.kept.remove(id);
            self.relights.remove(id);
            self.mattes.remove(id);
            self.kept_made.remove(id);
            // A finder that runs as the clip is drawn holds no file, and
            // carries what it has seen from one frame to the next.
            if matches!(self.subjects.get(id), Some(Some(Subject::Made(_)))) {
                self.subjects.remove(id);
            }
        }
        for nest in self.nests.values_mut().chain(self.kept_nests.values_mut()) {
            nest.close_before(newest, same);
        }
    }

    fn rest_idle(&mut self, now: u64) {
        let cameras = self.cameras;
        for (id, wanted) in &mut self.wanted {
            if !cameras || wanted.resting || !wanted.idle(now) {
                continue;
            }
            wanted.resting = true;
            if let Some(source) = self.sources.get(id).or_else(|| self.kept.get(id)) {
                source.rest();
            }
        }
        for nest in self.nests.values_mut().chain(self.kept_nests.values_mut()) {
            nest.rest_idle(now);
        }
    }

    /// Close the clips and compounds `draft` no longer has.
    pub(super) fn drop_gone(&mut self, draft: &Draft) {
        let clips: HashSet<&SegmentId> = draft
            .tracks
            .iter()
            .flat_map(|row| row.segments.iter().map(|clip| &clip.id))
            .collect();
        self.kept.retain(|id, _| clips.contains(id));
        self.kept_made.retain(|id| clips.contains(id));
        self.wanted.retain(|id, _| clips.contains(id));
        self.kept_nests.retain(|key, _| match key {
            NestKey::Clip(id) => clips.contains(id),
            NestKey::Cameras { row, material, .. } => {
                draft.tracks.iter().any(|track| track.id == *row)
                    && draft.materials.get(material.as_str()).is_some()
            }
        });
    }

    /// Leave out a camera that has just come on and has no decoded picture
    /// yet, instead of waiting for it, and say so by
    /// [`Self::take_missing`]. For a caller that has a picture on screen to
    /// keep until it comes. Only clips that do not wait hold; see
    /// [`Self::set_patient`].
    pub fn set_holding(&mut self, holding: bool) {
        self.holding = holding;
    }

    /// Whether a camera was left out since the last call. The frame drawn
    /// without it must not be shown.
    pub fn take_missing(&mut self) -> bool {
        let mut missing = false;
        for source in self.sources.values() {
            missing |= source.take_missing();
        }
        for nest in self.nests.values_mut() {
            missing |= nest.take_missing();
        }
        missing
    }
}

#[cfg(test)]
mod tests;
