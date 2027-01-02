use std::collections::{BTreeMap, BTreeSet};

use cutlass_model::{
    Draft, LinkPair, LinkageSettings, MaterialRef, Micros, Relationship, Segment, SegmentId,
    TimeRange,
};

use super::carry::{self, Before, Waiting};
use super::magnet::packs;
use super::{EditError, ensure_unlocked, locate};

/// Record a pair. The request names the owner. A dependent has one owner.
pub fn link(draft: &mut Draft, owner: &SegmentId, dependent: &SegmentId) -> Result<(), EditError> {
    if owner == dependent {
        return Err(EditError::AlreadyLinked);
    }
    let (owner_track, _) = locate(draft, owner)?;
    let (dependent_track, _) = locate(draft, dependent)?;
    ensure_unlocked(draft.tracks[owner_track].attribute)?;
    ensure_unlocked(draft.tracks[dependent_track].attribute)?;
    let pairs = pairs(draft);
    if pairs.iter().any(|pair| {
        (&pair.dependent == dependent && &pair.owner != owner)
            || &pair.owner == dependent
            || &pair.dependent == owner
    }) {
        return Err(EditError::AlreadyLinked);
    }
    if pairs
        .iter()
        .any(|pair| &pair.owner == owner && &pair.dependent == dependent)
    {
        return Ok(());
    }
    push_pair(
        draft,
        LinkPair {
            owner: owner.clone(),
            dependent: dependent.clone(),
        },
    );
    Ok(())
}

/// Drop every pair `segment_id` is in, as owner or dependent. The clips
/// stay where they are. A segment in no pair is refused.
pub fn unlink(draft: &mut Draft, segment_id: &SegmentId) -> Result<(), EditError> {
    locate(draft, segment_id)?;
    if !pairs(draft)
        .iter()
        .any(|pair| &pair.owner == segment_id || &pair.dependent == segment_id)
    {
        return Err(EditError::NotLinked);
    }
    drop_pairs_where(draft, |pair| {
        &pair.owner == segment_id || &pair.dependent == segment_id
    });
    Ok(())
}

/// Remove one segment. Linkage then removes dependents in the same combo.
pub fn remove(draft: &mut Draft, segment_id: &SegmentId) -> Result<(), EditError> {
    remove_segment(draft, segment_id)
}

/// Every segment of a draft by id: what [`after_request`] compares the
/// edited draft against, in [`Before`]. The segments are all linkage reads,
/// so the rest of the draft (its materials, most of its size) is not copied
/// per request.
pub type Segments = BTreeMap<SegmentId, Segment>;

/// The segments of `draft`, kept before a request runs.
#[must_use]
pub fn segments_of(draft: &Draft) -> Segments {
    index(draft)
}

/// Apply follow, cut, and group movement for the edit that just landed.
/// `before` is the draft before that edit. What rides on the main row waits
/// when the magnet is about to pack it: [`super::magnet::pack`] moves it with
/// the answer, once the main clips are where they stay.
pub fn after_request(
    draft: &mut Draft,
    before: &Before,
    settings: &LinkageSettings,
) -> Result<Waiting, EditError> {
    let before_segments = &before.segments;
    let after_segments = index(draft);
    let mut removed = Vec::new();
    let mut edits = Vec::new();
    for (id, old) in before_segments {
        match after_segments.get(id) {
            None => removed.push(id.clone()),
            // Nothing follows a clip that stayed as long and where it was. The
            // rest are each looked for from the start, so a whole project of
            // them would cost the square of its clips.
            Some(new) if new.target == old.target => {}
            Some(new) => edits.push((old.clone(), new.clone())),
        }
    }
    for id in &removed {
        on_removed(draft, id, settings)?;
    }
    let mut waiting = Waiting::default();
    let row = draft.tracks.iter().find(|track| track.is_main());
    let mut packed: BTreeSet<SegmentId> = BTreeSet::new();
    if let Some(row) = row.filter(|row| packs(draft.config.maintrack_adsorb, row)) {
        packed.extend(before.main.iter().cloned());
        packed.extend(row.segments.iter().map(|segment| segment.id.clone()));
    }
    for (old, new) in edits {
        if segment(draft, &old.id).is_none() {
            continue;
        }
        if let Some((cut, right_owner)) = split_pieces(before_segments, draft, &old, &new) {
            on_split(draft, &old.id, cut, &right_owner, settings)?;
        } else if packed.contains(&old.id) {
            let delta = start_delta(&old, &new)?;
            if delta != 0 && new.target.duration == old.target.duration {
                carry::bring_main_mates(draft, before, &old, delta, settings)?;
            }
            waiting.edits.push((old, new));
        } else {
            on_edit(draft, &old, &new, settings, &mut waiting.moved)?;
        }
    }
    Ok(waiting)
}

fn on_removed(
    draft: &mut Draft,
    removed_id: &SegmentId,
    settings: &LinkageSettings,
) -> Result<(), EditError> {
    if settings.enabled {
        for dependent_id in dependent_ids(draft, removed_id) {
            if follow_allows(draft, &dependent_id, settings) {
                remove_segment(draft, &dependent_id)?;
            }
        }
    }
    // No pair may name a clip that is gone, even with linkage off.
    drop_pairs_where(draft, |pair| {
        &pair.owner == removed_id || &pair.dependent == removed_id
    });
    Ok(())
}

fn on_edit(
    draft: &mut Draft,
    old: &Segment,
    new: &Segment,
    settings: &LinkageSettings,
    moved: &mut BTreeSet<SegmentId>,
) -> Result<(), EditError> {
    let start_delta = start_delta(old, new)?;
    if start_delta != 0 {
        moved.insert(old.id.clone());
    }
    let duration_changed = new.target.duration != old.target.duration;
    if start_delta != 0 && !duration_changed {
        on_move(draft, old, start_delta, settings, moved)?;
    } else if start_delta != 0 {
        on_start_trim(draft, old, new, start_delta, settings, moved)?;
    } else if duration_changed {
        on_duration(draft, old, new, settings)?;
    }
    Ok(())
}

fn on_move(
    draft: &mut Draft,
    old: &Segment,
    delta: i64,
    settings: &LinkageSettings,
    moved: &mut BTreeSet<SegmentId>,
) -> Result<(), EditError> {
    let mut ids = group_mates(draft, old);
    if settings.enabled {
        for dependent_id in dependent_ids(draft, &old.id) {
            if follow_allows(draft, &dependent_id, settings) {
                ids.insert(dependent_id);
            }
        }
    }
    moved.extend(ids.iter().cloned());
    shift_starts(draft, &ids.into_iter().map(|id| (id, delta)).collect())?;
    reap(draft, &old.id, settings)
}

fn on_start_trim(
    draft: &mut Draft,
    old: &Segment,
    new: &Segment,
    offset: i64,
    settings: &LinkageSettings,
    moved: &mut BTreeSet<SegmentId>,
) -> Result<(), EditError> {
    let dependents = following(draft, &old.id, settings);
    moved.extend(dependents.iter().cloned());
    let in_sync = trimmed_sounds(draft, old, new, &dependents);
    let shifts = dependents.iter().map(|id| (id.clone(), offset)).collect();
    // Room is made before it is taken.
    if new.target.duration < old.target.duration {
        scale_durations(draft, old, new, &in_sync, true)?;
        shift_starts(draft, &shifts)?;
    } else {
        shift_starts(draft, &shifts)?;
        scale_durations(draft, old, new, &in_sync, true)?;
    }
    play_parts(draft, in_sync)?;
    reap(draft, &old.id, settings)
}

fn on_duration(
    draft: &mut Draft,
    old: &Segment,
    new: &Segment,
    settings: &LinkageSettings,
) -> Result<(), EditError> {
    let dependents = following(draft, &old.id, settings);
    let in_sync = trimmed_sounds(draft, old, new, &dependents);
    scale_durations(draft, old, new, &in_sync, true)?;
    play_parts(draft, in_sync)?;
    reap(draft, &old.id, settings)
}

/// A follower, with what [`trimmed_sound`] finds for it.
type Follower = (SegmentId, Option<(TimeRange, i64)>);

pub(super) fn trimmed_sounds(
    draft: &Draft,
    old: &Segment,
    new: &Segment,
    dependents: &[SegmentId],
) -> Vec<Follower> {
    dependents
        .iter()
        .map(|id| (id.clone(), trimmed_sound(draft, old, new, id)))
        .collect()
}

pub(super) fn play_parts(draft: &mut Draft, followers: Vec<Follower>) -> Result<(), EditError> {
    for (id, part) in followers {
        play_part(draft, &id, part)?;
    }
    Ok(())
}

/// Scale each follower's length as the clip it follows went from `old` to
/// `new`. One that grows stops at the next clip on its row, as captions laid
/// back to back each grow into the next; a sound in sync with its picture
/// keeps the picture's length or is refused. With `held` off none is held
/// against its row yet, as the caller does that when every clip is in place.
pub(super) fn scale_durations(
    draft: &mut Draft,
    old: &Segment,
    new: &Segment,
    followers: &[Follower],
    held: bool,
) -> Result<(), EditError> {
    for (id, in_sync) in followers {
        let (track_index, segment_index) = locate(draft, id)?;
        let row = &draft.tracks[track_index].segments;
        let target = &row[segment_index].target;
        let mut length = scale_duration(
            target.duration.0,
            old.target.duration.0,
            new.target.duration.0,
        )?;
        if in_sync.is_none() && length > target.duration.0 {
            let room = row
                .iter()
                .filter(|other| &other.id != id && other.target.start >= target.start)
                .map(|other| other.target.start.0.saturating_sub(target.start.0))
                .min()
                .unwrap_or(i64::MAX);
            length = length.min(room.max(target.duration.0));
        }
        set_duration(draft, id, length, held)?;
    }
    Ok(())
}

/// How far the start of a clip went from `old` to `new`.
fn start_delta(old: &Segment, new: &Segment) -> Result<i64, EditError> {
    let delta = new.target.start.0.checked_sub(old.target.start.0);
    delta.ok_or(EditError::Range(cutlass_model::RangeError::EndOverflow))
}

/// The part of its file the sound clip `sound_id` plays once the picture it
/// was taken off is trimmed from `old` to `new`, and how much of the
/// timeline went from its front: its edges move in the file by as much as
/// the picture's did, so the two stay in sync, as they do in a slip. `None`
/// for any other follower, for a sound that no longer sits under the whole
/// picture at its speed, and for one whose file does not reach that far;
/// those keep the part they play.
fn trimmed_sound(
    draft: &Draft,
    old: &Segment,
    new: &Segment,
    sound_id: &SegmentId,
) -> Option<(TimeRange, i64)> {
    if !super::extract::sound_for(draft, sound_id, &new.material_id) {
        return None;
    }
    let sound = segment(draft, sound_id)?;
    let speed = |segment: &Segment| super::speed::timeline_speed(draft, segment);
    if sound.target.start != old.target.start
        || sound.target.duration != old.target.duration
        || speed(sound) != speed(new)
        || old.speed != new.speed
    {
        return None;
    }
    let (was, now) = (old.source_range.as_ref()?, new.source_range.as_ref()?);
    let range = sound.source_range.as_ref()?;
    let start = (range.start.0).checked_add(now.start.0.checked_sub(was.start.0)?)?;
    let duration = (range.duration.0).checked_add(now.duration.0.checked_sub(was.duration.0)?)?;
    let length = match draft.materials.get(sound.material_id.as_str()) {
        Some(MaterialRef::Audio(audio)) => audio.duration.0,
        _ => 0,
    };
    let fits = start >= 0
        && duration > 0
        && (length <= 0 || start.checked_add(duration).is_some_and(|end| end <= length));
    if !fits {
        return None;
    }
    // Which edge moved is read from the footage: a packed row keeps the
    // picture's start where it is whichever edge is trimmed. Played
    // backward, the picture starts on its last source frame.
    let front = if new.plays_backward(&draft.materials) {
        was.end().0.checked_sub(now.end().0)?
    } else {
        now.start.0.checked_sub(was.start.0)?
    };
    // One microsecond is what a speed rounds off at the edge that stayed.
    let cut = if front.abs() <= 1 {
        0
    } else {
        (old.target.duration.0).checked_sub(new.target.duration.0)?
    };
    Some((TimeRange::new(start, duration), cut))
}

/// Play the part `trimmed_sound` found in the clip `segment_id`, when there
/// is one. Its keys stay on the moments of sound they were set on, as in a
/// trim of the clip itself.
fn play_part(
    draft: &mut Draft,
    segment_id: &SegmentId,
    part: Option<(TimeRange, i64)>,
) -> Result<(), EditError> {
    if let Some((source, cut)) = part {
        let (track_index, segment_index) = locate(draft, segment_id)?;
        let segment = &mut draft.tracks[track_index].segments[segment_index];
        segment.source_range = Some(source);
        cutlass_model::shift_keys(segment, cut.saturating_neg());
    }
    Ok(())
}

fn on_split(
    draft: &mut Draft,
    owner_id: &SegmentId,
    cut: Micros,
    right_owner: &SegmentId,
    settings: &LinkageSettings,
) -> Result<(), EditError> {
    if !settings.enabled {
        return Ok(());
    }
    let dependents = dependent_ids(draft, owner_id);
    for dependent_id in dependents {
        let Some(track) = track_of(draft, &dependent_id) else {
            continue;
        };
        let Some(dependent) = segment(draft, &dependent_id).cloned() else {
            continue;
        };
        if time_inside(&dependent.target, cut)? {
            if !settings.cut.allows(&draft.tracks[track]) {
                continue;
            }
            let right_id = SegmentId::new(format!(
                "{}+{}",
                dependent_id.as_str(),
                right_owner.as_str()
            ));
            super::split::split(draft, &dependent_id, cut, &right_id)?;
            link(draft, right_owner, &right_id)?;
        } else if owner_excludes(draft, owner_id, &dependent_id)? {
            // A dependent wholly after the cut belongs to the right piece.
            if owner_excludes(draft, right_owner, &dependent_id)? {
                if settings.follow.allows(&draft.tracks[track]) {
                    remove_segment(draft, &dependent_id)?;
                    drop_pair(draft, owner_id, &dependent_id);
                }
            } else {
                drop_pair(draft, owner_id, &dependent_id);
                push_pair(
                    draft,
                    LinkPair {
                        owner: right_owner.clone(),
                        dependent: dependent_id.clone(),
                    },
                );
            }
        }
    }
    Ok(())
}

/// Link each clip of `owner` that no longer plays under any of it, but does
/// under `other`, to that one.
pub(super) fn hand_over(
    draft: &mut Draft,
    owner: &SegmentId,
    other: &SegmentId,
) -> Result<(), EditError> {
    for dependent in dependent_ids(draft, owner) {
        if &dependent == other
            || !owner_excludes(draft, owner, &dependent)?
            || owner_excludes(draft, other, &dependent)?
        {
            continue;
        }
        drop_pair(draft, owner, &dependent);
        push_pair(
            draft,
            LinkPair {
                owner: other.clone(),
                dependent,
            },
        );
    }
    Ok(())
}

pub(super) fn following(
    draft: &Draft,
    owner: &SegmentId,
    settings: &LinkageSettings,
) -> Vec<SegmentId> {
    if !settings.enabled {
        return Vec::new();
    }
    dependent_ids(draft, owner)
        .into_iter()
        .filter(|dependent_id| follow_allows(draft, dependent_id, settings))
        .collect()
}

/// Whether clip `id` moves along with another: it follows a linked clip,
/// or is grouped with one.
pub(super) fn is_carried(draft: &Draft, id: &SegmentId, settings: &LinkageSettings) -> bool {
    let linked = settings.enabled
        && pairs(draft).iter().any(|pair| &pair.dependent == id)
        && follow_allows(draft, id, settings);
    linked || segment(draft, id).is_some_and(|clip| !group_mates(draft, clip).is_empty())
}

pub(super) fn follow_allows(
    draft: &Draft,
    dependent_id: &SegmentId,
    settings: &LinkageSettings,
) -> bool {
    track_of(draft, dependent_id).is_some_and(|index| settings.follow.allows(&draft.tracks[index]))
}

pub(super) fn group_mates(draft: &Draft, segment: &Segment) -> BTreeSet<SegmentId> {
    let mut ids = BTreeSet::new();
    if segment.group_id.is_empty() {
        return ids;
    }
    for track in &draft.tracks {
        for other in &track.segments {
            if other.id != segment.id && other.group_id == segment.group_id {
                ids.insert(other.id.clone());
            }
        }
    }
    ids
}

fn split_pieces(
    before: &Segments,
    after: &Draft,
    old: &Segment,
    new: &Segment,
) -> Option<(Micros, SegmentId)> {
    if new.target.start != old.target.start || new.target.duration.0 >= old.target.duration.0 {
        return None;
    }
    let cut = new.target.start.0.checked_add(new.target.duration.0)?;
    let old_end = old.target.start.0.checked_add(old.target.duration.0)?;
    for track in &after.tracks {
        for segment in &track.segments {
            if before.contains_key(&segment.id) {
                continue;
            }
            let Some(end) = segment
                .target
                .start
                .0
                .checked_add(segment.target.duration.0)
            else {
                continue;
            };
            if segment.target.start.0 == cut && end == old_end {
                return Some((Micros(cut), segment.id.clone()));
            }
        }
    }
    None
}

fn reap(
    draft: &mut Draft,
    owner_id: &SegmentId,
    settings: &LinkageSettings,
) -> Result<(), EditError> {
    if !settings.enabled {
        return Ok(());
    }
    let dependents = following(draft, owner_id, settings);
    for dependent_id in dependents {
        if owner_excludes(draft, owner_id, &dependent_id)? {
            reap_one(draft, owner_id, &dependent_id)?;
        }
    }
    Ok(())
}

/// Remove a clip that no longer sits over the clip it follows.
pub(super) fn reap_one(
    draft: &mut Draft,
    owner_id: &SegmentId,
    dependent_id: &SegmentId,
) -> Result<(), EditError> {
    remove_segment(draft, dependent_id)?;
    drop_pair(draft, owner_id, dependent_id);
    Ok(())
}

fn owner_excludes(
    draft: &Draft,
    owner_id: &SegmentId,
    dependent_id: &SegmentId,
) -> Result<bool, EditError> {
    let Some(owner) = segment(draft, owner_id) else {
        return Ok(false);
    };
    let Some(dependent) = segment(draft, dependent_id) else {
        return Ok(false);
    };
    entirely_outside(&dependent.target, &owner.target)
}

pub(super) fn entirely_outside(
    dependent: &TimeRange,
    owner: &TimeRange,
) -> Result<bool, EditError> {
    let dependent_end = dependent
        .start
        .0
        .checked_add(dependent.duration.0)
        .ok_or(EditError::Range(cutlass_model::RangeError::EndOverflow))?;
    let owner_end = owner
        .start
        .0
        .checked_add(owner.duration.0)
        .ok_or(EditError::Range(cutlass_model::RangeError::EndOverflow))?;
    Ok(dependent_end <= owner.start.0 || dependent.start.0 >= owner_end)
}

fn time_inside(range: &TimeRange, time: Micros) -> Result<bool, EditError> {
    let end = range
        .start
        .0
        .checked_add(range.duration.0)
        .ok_or(EditError::Range(cutlass_model::RangeError::EndOverflow))?;
    Ok(time.0 > range.start.0 && time.0 < end)
}

fn scale_duration(duration: i64, old_owner: i64, new_owner: i64) -> Result<i64, EditError> {
    if duration <= 0 || old_owner <= 0 || new_owner <= 0 {
        return Err(EditError::Range(
            cutlass_model::RangeError::NonPositiveDuration,
        ));
    }
    let scaled = (duration as i128) * (new_owner as i128);
    let divisor = old_owner as i128;
    let rounded = (scaled + divisor / 2) / divisor;
    if rounded <= 0 || rounded > i64::MAX as i128 {
        return Err(EditError::Range(
            cutlass_model::RangeError::NonPositiveDuration,
        ));
    }
    Ok(rounded as i64)
}

/// Move each clip by its distance. All are lifted before any is put back,
/// so clips that touch and move together are not in each other's way.
fn shift_starts(draft: &mut Draft, shifts: &BTreeMap<SegmentId, i64>) -> Result<(), EditError> {
    let mut lifted = Vec::with_capacity(shifts.len());
    for (id, delta) in shifts {
        if *delta == 0 {
            continue;
        }
        let (track_index, segment_index) = locate(draft, id)?;
        ensure_unlocked(draft.tracks[track_index].attribute)?;
        let mut moved = draft.tracks[track_index].segments.remove(segment_index);
        moved.target.start = moved
            .target
            .start
            .0
            .checked_add(*delta)
            .map(Micros)
            .ok_or(EditError::Range(cutlass_model::RangeError::EndOverflow))?;
        lifted.push((track_index, moved));
    }
    for (track_index, moved) in lifted {
        ensure_clear(draft, track_index, &moved, &moved.id)?;
        let row = &mut draft.tracks[track_index].segments;
        let index = row
            .iter()
            .position(|existing| existing.target.start > moved.target.start)
            .unwrap_or(row.len());
        row.insert(index, moved);
    }
    Ok(())
}

fn set_duration(
    draft: &mut Draft,
    segment_id: &SegmentId,
    duration: i64,
    held: bool,
) -> Result<(), EditError> {
    if duration <= 0 {
        return Err(EditError::Range(
            cutlass_model::RangeError::NonPositiveDuration,
        ));
    }
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let mut next = draft.tracks[track_index].segments[segment_index].clone();
    next.target.duration = Micros(duration);
    if held {
        ensure_clear(draft, track_index, &next, segment_id)?;
    }
    draft.tracks[track_index].segments[segment_index] = next;
    Ok(())
}

fn remove_segment(draft: &mut Draft, segment_id: &SegmentId) -> Result<(), EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let mark_ids = super::mark::time_mark_ids(
        &draft.materials,
        &draft.tracks[track_index].segments[segment_index],
    );
    let beat_ids = super::beat::beat_ids(
        &draft.materials,
        &draft.tracks[track_index].segments[segment_index],
    );
    let removed = draft.tracks[track_index].segments.remove(segment_index);
    // A clip that took this one as its matte draws whole again.
    cutlass_model::drop_mattes_from(draft, &removed.id);
    super::mark::drop_unreferenced_time_marks(draft, &mark_ids);
    super::beat::drop_unreferenced_beats(draft, &beat_ids);
    // Every attachment, and the clip's own material when it is not a
    // library item, go with the last clip that names them: a title's
    // words, an effect, a filter, a shape or a sticker, so its id is free
    // again. Pictures, sounds and compounds stay in the library, as does
    // a material in a pool this model does not know.
    let own = clip_owned(&draft.materials, removed.material_id.as_str());
    let attached = removed.extra_material_refs.iter();
    for id in attached.chain(own.then_some(&removed.material_id)) {
        if super::own::users(draft, id) == 0 {
            draft.materials.remove(id.as_str());
        }
    }
    Ok(())
}

/// Whether material `id` belongs to its clip alone, not to the library.
fn clip_owned(materials: &cutlass_model::Materials, id: &str) -> bool {
    match materials.get(id) {
        Some(
            MaterialRef::Text(_)
            | MaterialRef::Effect(_)
            | MaterialRef::VideoEffect(_)
            | MaterialRef::Plugin(_)
            | MaterialRef::Hsl(_)
            | MaterialRef::Shape(_)
            | MaterialRef::Color(_),
        ) => true,
        Some(MaterialRef::Other(_)) => materials
            .stickers
            .iter()
            .any(|sticker| sticker.id.as_str() == id),
        _ => false,
    }
}

fn ensure_clear(
    draft: &Draft,
    track_index: usize,
    candidate: &Segment,
    ignore: &SegmentId,
) -> Result<(), EditError> {
    if candidate.target.duration.0 <= 0 {
        return Err(EditError::Range(
            cutlass_model::RangeError::NonPositiveDuration,
        ));
    }
    super::ensure_clear(&draft.tracks[track_index], candidate, ignore)
}

fn index(draft: &Draft) -> Segments {
    let mut segments = BTreeMap::new();
    for track in &draft.tracks {
        for segment in &track.segments {
            segments.insert(segment.id.clone(), segment.clone());
        }
    }
    segments
}

fn segment<'a>(draft: &'a Draft, segment_id: &SegmentId) -> Option<&'a Segment> {
    draft.tracks.iter().find_map(|track| {
        track
            .segments
            .iter()
            .find(|segment| &segment.id == segment_id)
    })
}

fn track_of(draft: &Draft, segment_id: &SegmentId) -> Option<usize> {
    draft.tracks.iter().position(|track| {
        track
            .segments
            .iter()
            .any(|segment| &segment.id == segment_id)
    })
}

pub(super) fn pairs(draft: &Draft) -> Vec<LinkPair> {
    draft
        .relationships
        .iter()
        .filter(|relationship| relationship.kind == "linkage")
        .flat_map(|relationship| relationship.id_to_id.clone())
        .collect()
}

fn dependent_ids(draft: &Draft, owner: &SegmentId) -> Vec<SegmentId> {
    pairs(draft)
        .into_iter()
        .filter(|pair| &pair.owner == owner)
        .map(|pair| pair.dependent)
        .collect()
}

pub(super) fn push_pair(draft: &mut Draft, pair: LinkPair) {
    if let Some(index) = draft
        .relationships
        .iter()
        .position(|relationship| relationship.kind == "linkage")
    {
        draft.relationships[index].id_to_id.push(pair);
        return;
    }
    draft.relationships.push(Relationship {
        kind: "linkage".to_owned(),
        id_to_id: vec![pair],
        ..Relationship::default()
    });
}

fn drop_pair(draft: &mut Draft, owner: &SegmentId, dependent: &SegmentId) {
    drop_pairs_where(draft, |pair| {
        &pair.owner == owner && &pair.dependent == dependent
    });
}

pub(super) fn drop_pairs_where(draft: &mut Draft, mut drop_this: impl FnMut(&LinkPair) -> bool) {
    for relationship in &mut draft.relationships {
        if relationship.kind == "linkage" {
            relationship.id_to_id.retain(|pair| !drop_this(pair));
        }
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        Draft, KindSwitches, LinkPair, MaterialDraft, MaterialId, Micros, Segment, TimeRange,
        Track, TrackFlag, TrackId,
    };

    use crate::edit::EditError;
    use crate::request::{Request, TrimEdge};
    use crate::session::Session;

    fn open() -> (Session, TrackId, TrackId) {
        let mut draft = crate::edit::test_draft("D");
        draft.config.maintrack_adsorb = false;
        draft.tracks[0].id = TrackId::new("main");
        let mut overlay = Track::main("over");
        overlay.flag = TrackFlag::SubVideo;
        draft.tracks.push(overlay);
        (
            Session::open(draft),
            TrackId::new("main"),
            TrackId::new("over"),
        )
    }

    fn place(track: &TrackId, id: &str, start: i64, duration: i64) -> Request {
        placed(track, id, start, duration, "")
    }

    fn placed(track: &TrackId, id: &str, start: i64, duration: i64, group: &str) -> Request {
        let mut segment = Segment::new(id, "media", TimeRange::new(start, duration));
        segment.source_range = Some(TimeRange::new(0, duration));
        segment.volume = 0.4;
        segment.group_id = group.to_owned();
        Request::Place {
            track_id: track.clone(),
            segment: Box::new(segment),
        }
    }

    fn pair(owner: &str, dependent: &str) -> LinkPair {
        LinkPair {
            owner: owner.into(),
            dependent: dependent.into(),
        }
    }

    fn link(owner: &str, dependent: &str) -> Request {
        Request::Link {
            owner: owner.into(),
            dependent: dependent.into(),
        }
    }

    fn row(session: &Session, track: &TrackId) -> Vec<(String, i64, i64)> {
        let draft = session.draft();
        let track = draft.tracks.iter().find(|row| &row.id == track).unwrap();
        track
            .segments
            .iter()
            .map(|clip| {
                (
                    clip.id.to_string(),
                    clip.target.start.0,
                    clip.target.duration.0,
                )
            })
            .collect()
    }

    /// Clips `a` and `b` of three seconds on main, each with captions laid
    /// back to back under it.
    fn captioned() -> (Session, TrackId, TrackId) {
        let (mut session, main, over) = open();
        session
            .apply(
                0,
                &[
                    place(&main, "a", 0, 3_000_000),
                    place(&main, "b", 3_000_000, 3_000_000),
                    place(&over, "a1", 0, 1_500_000),
                    place(&over, "a2", 1_500_000, 1_500_000),
                    place(&over, "b1", 3_000_000, 1_000_000),
                    place(&over, "b2", 4_000_000, 1_000_000),
                    link("a", "a1"),
                    link("a", "a2"),
                    link("b", "b1"),
                    link("b", "b2"),
                ],
            )
            .unwrap();
        (session, main, over)
    }

    #[test]
    fn captions_that_touch_move_with_the_clips_a_new_one_pushes_along() {
        let (mut session, main, over) = captioned();
        session
            .apply(1, &[Request::SetMagnet { on: true }])
            .unwrap();
        session
            .apply(2, &[place(&main, "c", 0, 1_000_000)])
            .unwrap();
        let at = |id: &str, start, length| (id.to_owned(), start, length);
        assert_eq!(
            row(&session, &over),
            [
                at("a1", 1_000_000, 1_500_000),
                at("a2", 2_500_000, 1_500_000),
                at("b1", 4_000_000, 1_000_000),
                at("b2", 5_000_000, 1_000_000),
            ]
        );
    }

    #[test]
    fn a_caption_grouped_with_another_main_clip_is_pushed_along_once() {
        let (mut session, main, over) = open();
        session
            .apply(
                0,
                &[
                    place(&main, "a", 0, 1_000_000),
                    placed(&main, "b", 1_000_000, 2_000_000, "g"),
                    placed(&over, "a1", 0, 500_000, "g"),
                    link("a", "a1"),
                    Request::SetMagnet { on: true },
                ],
            )
            .unwrap();
        session
            .apply(1, &[place(&main, "c", 0, 1_000_000)])
            .unwrap();
        assert_eq!(
            row(&session, &over),
            [("a1".to_owned(), 1_000_000, 500_000)]
        );
    }

    #[test]
    fn captions_that_touch_move_and_grow_with_their_clip() {
        let (mut session, main, over) = captioned();
        let at = |id: &str, start, length| (id.to_owned(), start, length);
        session
            .apply(
                1,
                &[Request::Move {
                    segment_id: "b".into(),
                    track_id: main,
                    start: Micros(3_500_000),
                }],
            )
            .unwrap();
        assert_eq!(
            row(&session, &over)[2..],
            [
                at("b1", 3_500_000, 1_000_000),
                at("b2", 4_500_000, 1_000_000)
            ]
        );
        // Twice as long, the first caption grows only up to the second.
        session
            .apply(
                2,
                &[Request::SetConstantSpeed {
                    segment_id: "b".into(),
                    speed: 0.5,
                }],
            )
            .unwrap();
        assert_eq!(
            row(&session, &over)[2..],
            [
                at("b1", 3_500_000, 1_000_000),
                at("b2", 4_500_000, 2_000_000)
            ]
        );
    }

    #[test]
    fn grouped_clips_that_touch_move_together_and_not_onto_another() {
        let (mut session, _, over) = open();
        session
            .apply(
                0,
                &[
                    placed(&over, "x", 0, 1_000_000, "g"),
                    placed(&over, "y", 1_000_000, 1_000_000, "g"),
                    place(&over, "z", 4_000_000, 1_000_000),
                ],
            )
            .unwrap();
        let to = |start| Request::Move {
            segment_id: "x".into(),
            track_id: over.clone(),
            start: Micros(start),
        };
        session.apply(1, &[to(500_000)]).unwrap();
        let at = |id: &str, start| (id.to_owned(), start, 1_000_000);
        let moved = [at("x", 500_000), at("y", 1_500_000), at("z", 4_000_000)];
        assert_eq!(row(&session, &over), moved);
        assert!(matches!(
            session.apply(2, &[to(2_500_000)]),
            Err(EditError::Overlap { .. })
        ));
        assert_eq!(row(&session, &over), moved);
    }

    /// An edit holds every clip against where it lay. Its cost may grow
    /// with the project and not with its square: eight times the clips take
    /// about eight times as long, and with a search for each clip that did
    /// not move, or for each blend, over thirty times. One is held against
    /// the other since a bound in seconds is too tight for a slow computer
    /// or too loose for a quick one.
    #[test]
    fn an_edit_in_a_very_long_project_looks_for_no_clip_that_did_not_move() {
        const SHORT: usize = 5_000;
        const LONG: usize = 40_000;
        let project = |clips: usize| {
            let mut draft = crate::edit::test_draft("D");
            draft.config.maintrack_adsorb = true;
            for index in 0..clips {
                let blend = MaterialId::new(format!("blend{index}"));
                draft
                    .materials
                    .transitions
                    .push(cutlass_model::MaterialTransition {
                        id: blend.clone(),
                        duration: Micros(500_000),
                        ..Default::default()
                    });
                let start = i64::try_from(index).unwrap() * 2_000_000;
                let mut clip = Segment::new(
                    format!("clip{index}"),
                    "media",
                    TimeRange::new(start, 2_000_000),
                );
                clip.extra_material_refs.push(blend);
                draft.tracks[0].segments.push(clip);
            }
            draft
        };
        let settings = cutlass_model::LinkageSettings::default();
        let edit = |draft: &Draft| {
            let clips = draft.tracks[0].segments.len();
            let request = [Request::SetVolume {
                segment_id: format!("clip{}", clips / 2).into(),
                volume: 0.5,
            }];
            let mut draft = draft.clone();
            let started = std::time::Instant::now();
            crate::edit::apply_all(&mut draft, &request, &settings).unwrap();
            let took = started.elapsed();
            assert_eq!(draft.tracks[0].segments[clips / 2].volume, 0.5);
            assert_eq!(draft.materials.transitions.len(), clips);
            took
        };
        let (short, long) = (project(SHORT), project(LONG));
        // By turns, so a computer busy for a while slows both.
        let (mut quick, mut slow) = (std::time::Duration::MAX, std::time::Duration::MAX);
        for _ in 0..3 {
            quick = quick.min(edit(&short));
            slow = slow.min(edit(&long));
        }
        assert!(slow < quick * 20, "{slow:?} against {quick:?}");
    }

    #[test]
    fn unlink_drops_the_pairs_of_an_owner_or_a_dependent_and_refuses_a_lone_clip() {
        let (mut session, main, over) = open();
        session
            .apply(
                0,
                &[
                    place(&main, "a", 0, 1_000_000),
                    place(&over, "b", 0, 500_000),
                    place(&over, "c", 500_000, 500_000),
                ],
            )
            .unwrap();
        let link = |dependent: &str| Request::Link {
            owner: "a".into(),
            dependent: dependent.into(),
        };
        session.apply(1, &[link("b"), link("c")]).unwrap();
        session
            .apply(
                2,
                &[Request::Unlink {
                    segment_id: "c".into(),
                }],
            )
            .unwrap();
        assert_eq!(
            session.draft().relationships[0].id_to_id,
            vec![pair("a", "b")]
        );
        session
            .apply(
                3,
                &[Request::Unlink {
                    segment_id: "a".into(),
                }],
            )
            .unwrap();
        assert!(session.draft().relationships[0].id_to_id.is_empty());
        let error = session
            .apply(
                4,
                &[Request::Unlink {
                    segment_id: "b".into(),
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::NotLinked);
    }

    #[test]
    fn a_link_names_the_owner_and_a_second_owner_leaves_the_draft() {
        let (mut session, main, over) = open();
        session
            .apply(
                0,
                &[
                    place(&main, "a", 0, 1_000_000),
                    place(&over, "b", 0, 500_000),
                    place(&main, "c", 1_000_000, 500_000),
                ],
            )
            .unwrap();
        session
            .apply(
                1,
                &[Request::Link {
                    owner: "a".into(),
                    dependent: "b".into(),
                }],
            )
            .unwrap();
        assert_eq!(
            session.draft().relationships[0].id_to_id,
            vec![pair("a", "b")]
        );
        assert_eq!(session.draft().relationships[0].kind, "linkage");
        let before = session.draft().clone();
        let error = session
            .apply(
                2,
                &[Request::Link {
                    owner: "c".into(),
                    dependent: "b".into(),
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::AlreadyLinked);
        assert_eq!(session.draft(), &before);
        let error = session
            .apply(
                2,
                &[Request::Link {
                    owner: "b".into(),
                    dependent: "c".into(),
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::AlreadyLinked);
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn a_disabled_switch_keeps_the_pair_and_leaves_the_dependent() {
        let (mut session, main, over) = open();
        session
            .apply(
                0,
                &[
                    place(&main, "a", 0, 1_000_000),
                    place(&over, "b", 100_000, 200_000),
                    Request::Link {
                        owner: "a".into(),
                        dependent: "b".into(),
                    },
                ],
            )
            .unwrap();
        let mut settings = session.linkage();
        settings.enabled = false;
        session.set_linkage(settings);
        session
            .apply(
                1,
                &[Request::Move {
                    segment_id: "a".into(),
                    track_id: main,
                    start: Micros(50_000),
                }],
            )
            .unwrap();
        assert_eq!(
            session.draft().tracks[1].segments[0].target,
            TimeRange::new(100_000, 200_000)
        );
        assert_eq!(
            session.draft().relationships[0].id_to_id,
            vec![pair("a", "b")]
        );
    }

    #[test]
    fn followers_one_after_another_make_room_for_each_other() {
        let (mut session, main, over) = open();
        let mut requests = vec![place(&main, "a", 0, 1_000_000)];
        for (id, start) in [("b", 0), ("c", 200_000), ("d", 400_000)] {
            requests.push(place(&over, id, start, 200_000));
            requests.push(Request::Link {
                owner: "a".into(),
                dependent: id.into(),
            });
        }
        session.apply(0, &requests).unwrap();
        for start in [50_000, 0] {
            let revision = session.revision();
            let to = Request::Move {
                segment_id: "a".into(),
                track_id: main.clone(),
                start: Micros(start),
            };
            session.apply(revision, &[to]).unwrap();
            let clips = session.draft().tracks[1].segments.iter();
            let starts: Vec<i64> = clips.map(|clip| clip.target.start.0).collect();
            assert_eq!(starts, [0, 200_000, 400_000].map(|at| at + start));
        }
    }

    #[test]
    fn a_move_shifts_dependents_and_a_shared_group_once() {
        let (mut session, main, over) = open();
        session
            .apply(
                0,
                &[
                    placed(&main, "a", 0, 1_000_000, "g"),
                    placed(&over, "b", 100_000, 200_000, "g"),
                    place(&over, "c", 500_000, 200_000),
                ],
            )
            .unwrap();
        session
            .apply(
                1,
                &[Request::Link {
                    owner: "a".into(),
                    dependent: "b".into(),
                }],
            )
            .unwrap();
        let before = session.draft().clone();
        let error = session
            .apply(
                2,
                &[Request::Move {
                    segment_id: "a".into(),
                    track_id: main.clone(),
                    start: Micros(400_000),
                }],
            )
            .unwrap_err();
        assert_eq!(
            error,
            EditError::Overlap {
                clip: "c".into(),
                by: Micros(200_000),
            }
        );
        assert_eq!(session.draft(), &before);
        session
            .apply(
                2,
                &[Request::Move {
                    segment_id: "a".into(),
                    track_id: main,
                    start: Micros(40_000),
                }],
            )
            .unwrap();
        assert_eq!(
            session.draft().tracks[0].segments[0].target,
            TimeRange::new(40_000, 1_000_000)
        );
        assert_eq!(
            session.draft().tracks[1].segments[0].target,
            TimeRange::new(140_000, 200_000)
        );
        assert_eq!(session.draft().tracks[1].segments[0].volume, 0.4);
        assert_eq!(
            session.draft().tracks[1].segments[0].source_range,
            Some(TimeRange::new(0, 200_000))
        );
    }

    #[test]
    fn a_group_moves_together_while_linkage_is_off() {
        let (mut session, main, _) = open();
        let mut settings = session.linkage();
        settings.enabled = false;
        session.set_linkage(settings);
        session
            .apply(
                0,
                &[
                    placed(&main, "a", 0, 100_000, "g"),
                    placed(&main, "b", 300_000, 100_000, "g"),
                ],
            )
            .unwrap();
        session
            .apply(
                1,
                &[Request::Move {
                    segment_id: "a".into(),
                    track_id: main,
                    start: Micros(50_000),
                }],
            )
            .unwrap();
        assert_eq!(
            session.draft().tracks[0].segments[0].target,
            TimeRange::new(50_000, 100_000)
        );
        assert_eq!(
            session.draft().tracks[0].segments[1].target,
            TimeRange::new(350_000, 100_000)
        );
        assert!(session.draft().relationships.is_empty());
    }

    #[test]
    fn trim_and_duration_scale_the_dependent_and_leave_the_child_draft() {
        let mut draft = crate::edit::test_draft("D");
        draft.config.maintrack_adsorb = false;
        draft.tracks[0].id = TrackId::new("main");
        let mut overlay = Track::main("over");
        overlay.flag = TrackFlag::SubVideo;
        draft.tracks.push(overlay);
        draft.materials.drafts.push(MaterialDraft {
            id: MaterialId::new("nest"),
            draft: Some(Box::new(Draft::empty("child"))),
            ..MaterialDraft::default()
        });
        let mut session = Session::open(draft);
        let main = TrackId::new("main");
        let over = TrackId::new("over");
        let mut dependent = Segment::new("b", "media", TimeRange::new(0, 500_000));
        dependent.source_range = Some(TimeRange::new(0, 500_000));
        dependent.volume = 0.4;
        dependent.extra_material_refs.push(MaterialId::new("nest"));
        session
            .apply(
                0,
                &[
                    place(&main, "a", 0, 1_000_000),
                    Request::Place {
                        track_id: over,
                        segment: Box::new(dependent),
                    },
                ],
            )
            .unwrap();
        session
            .apply(
                1,
                &[Request::Link {
                    owner: "a".into(),
                    dependent: "b".into(),
                }],
            )
            .unwrap();
        let nested = session.draft().materials.drafts.clone();
        session
            .apply(
                2,
                &[Request::Trim {
                    segment_id: "a".into(),
                    edge: TrimEdge::End,
                    time: Micros(500_000),
                }],
            )
            .unwrap();
        let dependent = &session.draft().tracks[1].segments[0];
        assert_eq!(dependent.target, TimeRange::new(0, 250_000));
        assert_eq!(dependent.source_range, Some(TimeRange::new(0, 500_000)));
        assert_eq!(dependent.volume, 0.4);
        assert_eq!(session.draft().materials.drafts, nested);
        session
            .apply(
                3,
                &[Request::Trim {
                    segment_id: "a".into(),
                    edge: TrimEdge::Start,
                    time: Micros(100_000),
                }],
            )
            .unwrap();
        assert_eq!(
            session.draft().tracks[1].segments[0].target,
            TimeRange::new(100_000, 200_000)
        );
        assert_eq!(session.draft().materials.drafts, nested);
    }

    #[test]
    fn removing_the_owner_removes_a_dependent_that_falls_outside() {
        let (mut session, main, over) = open();
        session
            .apply(
                0,
                &[
                    place(&main, "a", 0, 200_000),
                    place(&over, "b", 50_000, 100_000),
                ],
            )
            .unwrap();
        session
            .apply(
                1,
                &[Request::Link {
                    owner: "a".into(),
                    dependent: "b".into(),
                }],
            )
            .unwrap();
        session
            .apply(
                2,
                &[Request::Trim {
                    segment_id: "a".into(),
                    edge: TrimEdge::End,
                    time: Micros(50_000),
                }],
            )
            .unwrap();
        // The dependent's row, now empty, goes with it.
        assert_eq!(session.draft().tracks.len(), 1);
        assert!(session.draft().relationships[0].id_to_id.is_empty());

        let (mut session, main, over) = open();
        session
            .apply(
                0,
                &[
                    place(&main, "a", 0, 1_000_000),
                    place(&over, "b", 0, 200_000),
                    Request::Link {
                        owner: "a".into(),
                        dependent: "b".into(),
                    },
                ],
            )
            .unwrap();
        session
            .apply(
                1,
                &[Request::Remove {
                    segment_id: "a".into(),
                }],
            )
            .unwrap();
        // Main stays empty; the dependent's emptied row goes.
        assert_eq!(session.draft().tracks.len(), 1);
        assert!(session.draft().tracks[0].segments.is_empty());
        assert!(session.draft().relationships[0].id_to_id.is_empty());
    }

    #[test]
    fn a_dependent_after_the_cut_goes_with_the_right_piece() {
        let (mut session, main, over) = open();
        session
            .apply(
                0,
                &[
                    place(&main, "a", 0, 1_000_000),
                    place(&over, "t", 600_000, 300_000),
                    place(&over, "u", 100_000, 200_000),
                    Request::Link {
                        owner: "a".into(),
                        dependent: "t".into(),
                    },
                    Request::Link {
                        owner: "a".into(),
                        dependent: "u".into(),
                    },
                ],
            )
            .unwrap();
        session
            .apply(
                1,
                &[Request::Split {
                    segment_id: "a".into(),
                    at: Micros(400_000),
                    right_id: "a-right".into(),
                }],
            )
            .unwrap();
        let ids: Vec<&str> = session.draft().tracks[1]
            .segments
            .iter()
            .map(|segment| segment.id.as_str())
            .collect();
        assert_eq!(ids, ["u", "t"]);
        assert_eq!(
            session.draft().relationships[0].id_to_id,
            vec![pair("a", "u"), pair("a-right", "t")]
        );
    }

    #[test]
    fn a_removed_clip_takes_its_attachments_and_pairs_but_not_its_media() {
        let (session, main, over) = open();
        let mut draft = session.draft().clone();
        draft.materials.videos.push(cutlass_model::MaterialVideo {
            id: "media".into(),
            ..cutlass_model::MaterialVideo::default()
        });
        let videos = draft.materials.videos.len();
        let mut session = Session::open(draft);
        session
            .apply(
                0,
                &[
                    place(&main, "a", 0, 1_000_000),
                    place(&over, "b", 0, 500_000),
                    Request::Link {
                        owner: "a".into(),
                        dependent: "b".into(),
                    },
                    Request::SetFade {
                        segment_id: "a".into(),
                        fade_id: "fade".into(),
                        fade_in: Micros(100_000),
                        fade_out: Micros(0),
                    },
                ],
            )
            .unwrap();
        let mut settings = session.linkage();
        settings.enabled = false;
        session.set_linkage(settings);
        session
            .apply(
                1,
                &[Request::Remove {
                    segment_id: "a".into(),
                }],
            )
            .unwrap();
        let draft = session.draft();
        assert!(draft.materials.audio_fades.is_empty());
        assert_eq!(draft.materials.videos.len(), videos);
        // With linkage off "b" stays, and no pair names the clip that went.
        assert_eq!(draft.tracks[1].segments.len(), 1);
        assert!(draft.relationships[0].id_to_id.is_empty());
    }

    #[test]
    fn a_removed_effect_or_shape_clip_takes_its_material_and_frees_its_id() {
        let (session, main, _) = open();
        let mut draft = session.draft().clone();
        draft.materials.videos.push(cutlass_model::MaterialVideo {
            id: "media".into(),
            ..cutlass_model::MaterialVideo::default()
        });
        let mut session = Session::open(draft);
        let effect = Request::AddEffect {
            track_id: "fx".into(),
            segment_id: "glow".into(),
            material_id: "glow-m".into(),
            start: Micros(0),
            duration: Micros(1_000_000),
            effect_id: "recipe/blur".to_owned(),
        };
        let shape = Request::AddShape {
            track_id: "shapes".into(),
            segment_id: "disc".into(),
            material_id: "disc-m".into(),
            start: Micros(0),
            duration: Micros(1_000_000),
            kind: cutlass_model::ShapeKind::Circle,
        };
        session
            .apply(
                0,
                &[
                    place(&main, "a", 0, 1_000_000),
                    effect.clone(),
                    shape.clone(),
                ],
            )
            .unwrap();
        assert!(session.draft().materials.get("glow-m").is_some());
        session
            .apply(
                1,
                &[
                    Request::Remove {
                        segment_id: "glow".into(),
                    },
                    Request::Remove {
                        segment_id: "disc".into(),
                    },
                ],
            )
            .unwrap();
        let draft = session.draft();
        assert!(draft.materials.get("glow-m").is_none());
        assert!(draft.materials.get("disc-m").is_none());
        // The picture stays in the library, and the ids can be used again.
        assert!(draft.materials.get("media").is_some());
        session.apply(2, &[effect, shape]).unwrap();
        // Undo takes the new ones off, then brings the removed ones back.
        session.undo().unwrap();
        assert!(session.draft().materials.get("glow-m").is_none());
        session.undo().unwrap();
        assert!(session.draft().materials.get("glow-m").is_some());
    }

    #[test]
    fn the_cut_switch_splits_a_dependent_at_the_owners_time() {
        let (mut session, main, over) = open();
        session
            .apply(
                0,
                &[
                    place(&main, "a", 0, 1_000_000),
                    place(&over, "b", 0, 1_000_000),
                    Request::Link {
                        owner: "a".into(),
                        dependent: "b".into(),
                    },
                ],
            )
            .unwrap();
        session
            .apply(
                1,
                &[Request::Split {
                    segment_id: "a".into(),
                    at: Micros(400_000),
                    right_id: "a-right".into(),
                }],
            )
            .unwrap();
        assert_eq!(
            session.draft().tracks[1].segments[0].target,
            TimeRange::new(0, 400_000)
        );
        assert_eq!(
            session.draft().tracks[1].segments[1].target,
            TimeRange::new(400_000, 600_000)
        );
        assert_eq!(
            session.draft().relationships[0].id_to_id,
            vec![pair("a", "b"), pair("a-right", "b+a-right")]
        );

        let (mut session, main, over) = open();
        session
            .apply(
                0,
                &[
                    place(&main, "a", 0, 1_000_000),
                    place(&over, "b", 0, 1_000_000),
                    Request::Link {
                        owner: "a".into(),
                        dependent: "b".into(),
                    },
                ],
            )
            .unwrap();
        let mut settings = session.linkage();
        settings.cut = KindSwitches {
            overlay: false,
            ..KindSwitches::ALL
        };
        session.set_linkage(settings);
        let before = session.draft().clone();
        session
            .apply(
                1,
                &[Request::Split {
                    segment_id: "a".into(),
                    at: Micros(400_000),
                    right_id: "a-right".into(),
                }],
            )
            .unwrap();
        assert_eq!(session.draft().tracks[1].segments.len(), 1);
        assert_eq!(
            session.draft().tracks[1].segments[0].target,
            before.tracks[1].segments[0].target
        );
        assert_eq!(
            session.draft().relationships[0].id_to_id,
            vec![pair("a", "b")]
        );
    }

    #[test]
    fn a_duration_that_scales_to_zero_leaves_the_draft() {
        let (mut session, main, over) = open();
        let mut owner = Segment::new("a", "media", TimeRange::new(0, 1_000_000));
        owner.source_range = Some(TimeRange::new(0, 1_000_000));
        session
            .apply(
                0,
                &[
                    Request::Place {
                        track_id: main,
                        segment: Box::new(owner),
                    },
                    place(&over, "b", 0, 1),
                    Request::Link {
                        owner: "a".into(),
                        dependent: "b".into(),
                    },
                ],
            )
            .unwrap();
        let before = session.draft().clone();
        let error = session
            .apply(
                1,
                &[Request::SetConstantSpeed {
                    segment_id: "a".into(),
                    speed: 1_000_000.0,
                }],
            )
            .unwrap_err();
        assert_eq!(
            error,
            EditError::Range(cutlass_model::RangeError::NonPositiveDuration)
        );
        assert_eq!(session.draft(), &before);
    }
}
