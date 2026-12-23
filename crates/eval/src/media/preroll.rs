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

use super::OpenClips;
use crate::nest::{MAX_WALKED_COMPOUNDS, descend, skips_child};
use crate::transition::{drawn_until, first_drawn, has_transition};

/// Frames a camera goes undrawn before its decoded pictures are dropped.
/// Its file stays open.
const REST_AFTER: u64 = 8;
/// Files left open that nothing has wanted for that long, over all of a
/// project's clips and compounds. A file holds two handles and a thread, and
/// a Mac gives a process 256 handles: without a limit, a long row of short
/// takes, times nine cameras side by side, runs out of them. The ones wanted
/// last stay, so going back over a cut or to a camera opens nothing.
const IDLE_OPEN: usize = 16;
/// Cuts whose inside times are this close play on from one to the next.
const RUNS_ON: u64 = 50_000;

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
}

/// One look ahead, the same all the way down.
struct Look<'a> {
    media: &'a ReaderFactory,
    revision: u64,
    count: u64,
    /// How many more compound clips are gone into.
    left: Cell<u32>,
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
    /// rows it will draw.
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
        };
        let sweep = Sweep {
            from: time.0,
            to: time.0.saturating_add(horizon.0),
            seen: true,
        };
        self.look_ahead(&look, draft, &PlayedRows::plain(), &[], sweep);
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
        let first = self.claimed.1.insert(id.clone());
        let wanted = self.wanted.entry(id.clone()).or_default();
        wanted.last = self.drawn;
        wanted.resting = false;
        // Drawn now, not only held at its first frame by a transition.
        if clip.now && sweep.seen && clip.segment.target.start.0 <= sweep.from {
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
    /// while drop their decoded pictures, and of all the clips nothing has
    /// wanted, only the last [`IDLE_OPEN`] stay open.
    pub(crate) fn begin_frame(&mut self) {
        self.drawn = self.drawn.wrapping_add(1);
        self.rest_idle(self.drawn);
        self.close_idle(self.drawn);
    }

    fn close_idle(&mut self, now: u64) {
        let mut idle = Vec::new();
        self.idle(now, &mut idle);
        if idle.len() <= IDLE_OPEN {
            return;
        }
        idle.sort_unstable_by(|a, b| b.cmp(a));
        // Those last wanted on the same frame go together.
        if let Some(oldest) = idle.get(IDLE_OPEN) {
            self.close_before(*oldest);
        }
    }

    /// When each open clip that is idle at frame `now` was last wanted.
    fn idle(&self, now: u64, found: &mut Vec<u64>) {
        found.extend(
            self.wanted
                .iter()
                .filter(|(id, wanted)| wanted.idle(now) && self.is_open(id))
                .map(|(_, wanted)| wanted.last),
        );
        for nest in self.nests.values().chain(self.kept_nests.values()) {
            nest.idle(now, found);
        }
    }

    fn is_open(&self, id: &SegmentId) -> bool {
        self.sources.contains_key(id) || self.kept.contains_key(id)
    }

    /// Close every clip last wanted at frame `oldest` or before, with the
    /// videos that light and cut it.
    fn close_before(&mut self, oldest: u64) {
        let gone: Vec<SegmentId> = self
            .wanted
            .iter()
            .filter(|(_, wanted)| wanted.last <= oldest)
            .map(|(id, _)| id.clone())
            .collect();
        for id in &gone {
            self.wanted.remove(id);
            self.sources.remove(id);
            self.kept.remove(id);
            self.relights.remove(id);
            self.mattes.remove(id);
            self.subjects.remove(id);
        }
        for nest in self.nests.values_mut().chain(self.kept_nests.values_mut()) {
            nest.close_before(oldest);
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
