//! Compound clips: several clips become one clip that plays a draft of
//! their own, and a compound clip can be ungrouped back onto the timeline.
//!
//! The inside draft keeps each clip's row, its gap to the first clip, and
//! the materials the clips use. Ungrouping puts the part the compound clip
//! plays back where it shows, keeping ids that are free and renaming those
//! that are taken.

use std::collections::BTreeSet;

use cutlass_model::{
    Draft, MaterialDraft, MaterialId, MaterialRef, Materials, Micros, Protocol, Segment, SegmentId,
    TimeRange, Track, TrackFlag, TrackId, TrackType,
};

use super::linkage::drop_pairs_where;
use super::locate;
use super::speed::curve_points;
use super::track::lane_fits;
use super::{EditError, ensure_unlocked};

/// What a new compound clip is called.
pub const COMPOUND_NAME: &str = "Compound clip";

/// The most compound clips inside each other. A project file reads back
/// 127 levels of JSON and each compound clip takes four, but reading it
/// also takes stack: 24 deep passed the 512 KB a phone gives a thread.
pub(crate) const MAX_COMPOUND_DEPTH: usize = 16;

/// How many compound clips are inside each other in `draft`, 0 for none.
pub(crate) fn depth(draft: &Draft) -> usize {
    let insides = draft.materials.drafts.iter();
    insides
        .map(|material| 1 + material.draft.as_deref().map_or(0, depth))
        .max()
        .unwrap_or(0)
}

/// The ids of the materials `segments` use.
fn used(segments: &[&Segment]) -> BTreeSet<String> {
    let mut ids = BTreeSet::new();
    for segment in segments {
        ids.insert(segment.material_id.as_str().to_owned());
        for id in &segment.extra_material_refs {
            ids.insert(id.as_str().to_owned());
        }
    }
    ids
}

pub(super) fn end(range: &TimeRange) -> i64 {
    range.start.0.saturating_add(range.duration.0)
}

/// A row a picture clip can sit on: the main row or a video overlay.
pub(super) fn is_picture_row(track: &Track) -> bool {
    matches!(track.kind, TrackType::Video | TrackType::Mixed)
}

/// Clips on one row may touch but not overlap.
pub(super) fn ensure_apart(track: &Track) -> Result<(), EditError> {
    for pair in track.segments.windows(2) {
        if end(&pair[0].target) > pair[1].target.start.0 {
            return Err(super::overlap(&pair[1].target, &pair[0]));
        }
    }
    Ok(())
}

/// A video overlay near row `at` with no clip over `start..finish`, when
/// no row between has one there either: looking down from `at` to `floor`
/// (not included) first, then up from just above `at`.
fn free_overlay_near(
    draft: &Draft,
    at: usize,
    floor: usize,
    start: i64,
    finish: i64,
) -> Option<usize> {
    let busy = |track: &Track| {
        track
            .segments
            .iter()
            .any(|segment| segment.target.start.0 < finish && end(&segment.target) > start)
    };
    let first_free = |rows: &mut dyn Iterator<Item = usize>| {
        for index in rows {
            let track = &draft.tracks[index];
            if busy(track) {
                return None;
            }
            if track.is_sub_video() && ensure_unlocked(track.attribute).is_ok() {
                return Some(index);
            }
        }
        None
    };
    first_free(&mut (at..floor.min(draft.tracks.len()))).or_else(|| first_free(&mut (0..at).rev()))
}

/// `segment_ids` and then every effect clip bound to one of them that is
/// not among them, so an effect bound to a clip goes into the compound with
/// it: left outside it would be bound to a clip the draft no longer has,
/// and would stop drawing.
fn with_bound_effects(draft: &Draft, segment_ids: &[SegmentId]) -> Vec<SegmentId> {
    let mut ids = segment_ids.to_vec();
    for segment in draft.tracks.iter().flat_map(|track| &track.segments) {
        let bound = segment
            .bound_clip()
            .is_some_and(|clip| segment_ids.contains(&clip));
        if bound && !ids.contains(&segment.id) {
            ids.push(segment.id.clone());
        }
    }
    ids
}

/// Where clips lifted off the timeline came from, for the compound clip
/// that plays them.
pub(super) struct Lifted {
    /// Where the first of them started on the timeline.
    start: i64,
    /// From there to where the last of them ended.
    length: i64,
    render_index: i32,
    /// The video rows the clips were on, top first.
    pub picture_rows: Vec<usize>,
    /// The top row the clips were on when all of them are sounds.
    sound_row: Option<usize>,
    /// The picked row nearest the main row that is not a sound row.
    lowest: Option<usize>,
    /// The id of the row made when none has room.
    new_row: TrackId,
}

/// Take the clips `segment_ids`, and the effect clips bound to them, off
/// the timeline for the new compound clip `segment_id` playing the new
/// material `material_id`, or refuse with nothing taken. The draft that
/// comes back has them on the rows they had, the first of them at 0, with
/// the materials they use. [`put_in`] puts the clip in their place.
pub(super) fn lift(
    draft: &mut Draft,
    segment_ids: &[SegmentId],
    segment_id: &SegmentId,
    material_id: &MaterialId,
) -> Result<(Draft, Lifted), EditError> {
    if segment_ids.is_empty() {
        return Err(EditError::MissingSegment);
    }
    let with_bound = with_bound_effects(draft, segment_ids);
    let segment_ids = with_bound.as_slice();
    if segment_id.is_empty() || locate(draft, segment_id).is_ok() {
        return Err(EditError::duplicate_segment(segment_id.as_str()));
    }
    if material_id.is_empty() {
        return Err(EditError::MissingMaterial);
    }
    if draft.materials.get(material_id.as_str()).is_some() {
        return Err(EditError::duplicate_material(material_id.as_str()));
    }
    let (mut pictures, mut sound) = (BTreeSet::new(), None::<usize>);
    let mut lowest: Option<usize> = None;
    let mut all_sound = true;
    for id in segment_ids {
        let (track_index, _) = locate(draft, id)?;
        let track = &draft.tracks[track_index];
        ensure_unlocked(track.attribute)?;
        if is_picture_row(track) {
            pictures.insert(track_index);
        }
        if track.kind == TrackType::Audio {
            sound = Some(sound.map_or(track_index, |row| row.min(track_index)));
        } else {
            all_sound = false;
            lowest = Some(lowest.map_or(track_index, |row| row.max(track_index)));
        }
    }
    let picture_rows: Vec<usize> = pictures.into_iter().collect();
    let sound_row = sound.filter(|_| all_sound);
    let host = picture_rows.first().copied().or(sound_row);
    let new_row = TrackId::new(format!("{segment_id}-video"));
    if host.is_none() && draft.tracks.iter().any(|track| track.id == new_row) {
        return Err(EditError::TrackKind);
    }
    let picked: Vec<&Segment> = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .filter(|segment| segment_ids.contains(&segment.id))
        .collect();
    let start = picked
        .iter()
        .map(|segment| segment.target.start.0)
        .min()
        .ok_or(EditError::MissingSegment)?;
    let finish = picked
        .iter()
        .map(|segment| end(&segment.target))
        .max()
        .ok_or(EditError::MissingSegment)?;
    let render_index = host
        .map_or(picked.clone(), |host| {
            draft.tracks[host]
                .segments
                .iter()
                .filter(|segment| segment_ids.contains(&segment.id))
                .collect()
        })
        .iter()
        .map(|segment| segment.render_index)
        .min()
        .unwrap_or_default();
    let keep = used(&picked);

    let mut inside = draft.clone();
    inside.id = material_id.as_str().into();
    inside.name = COMPOUND_NAME.to_owned();
    inside.relationships.clear();
    // The canvas colour stays the project's: inside the compound it would
    // fill the picture and hide what is under it.
    inside.canvas_config.background = None;
    // The clips keep their gaps inside, even on the main row.
    inside.config.maintrack_adsorb = false;
    inside.duration = Micros(finish - start);
    inside.tracks = draft
        .tracks
        .iter()
        .enumerate()
        .filter(|(_, track)| track.segments.iter().any(|s| segment_ids.contains(&s.id)))
        .map(|(_, track)| {
            let mut row = track.clone();
            row.segments
                .retain(|segment| segment_ids.contains(&segment.id));
            for segment in &mut row.segments {
                segment.target.start = Micros(segment.target.start.0 - start);
            }
            row
        })
        .collect();
    // The rows keep their order inside, so the compound draws as the
    // clips did: a backdrop on the main row stays under the titles and
    // shapes over it. Ungrouping finds the host row by its id.
    inside.materials.retain(|id| keep.contains(id));

    // A matte needs both its clips on one timeline, so one that would reach
    // into the compound or out of it goes, as it does with its source.
    drop_lost_mattes(&mut inside);
    drop_pairs_where(draft, |pair| {
        segment_ids.contains(&pair.owner) || segment_ids.contains(&pair.dependent)
    });
    for track in &mut draft.tracks {
        track
            .segments
            .retain(|segment| !segment_ids.contains(&segment.id));
    }
    drop_lost_mattes(draft);
    let lifted = Lifted {
        start,
        length: finish - start,
        render_index,
        picture_rows,
        sound_row,
        lowest,
        new_row,
    };
    Ok((inside, lifted))
}

/// Put a clip that plays the whole of `material` from `start` for `length`
/// in the place of what was `lifted`: on the row `host`, or when that is
/// `None` on a video overlay near where the clips were. The clip and its
/// row are returned; the caller checks that the row has room.
pub(super) fn put_in(
    draft: &mut Draft,
    lifted: &Lifted,
    host: Option<usize>,
    segment_id: &SegmentId,
    material: MaterialDraft,
    (start, length): (i64, i64),
) -> usize {
    let mut compound = Segment::new(
        segment_id.clone(),
        material.id.clone(),
        TimeRange::new(start, length),
    );
    compound.source_range = Some(TimeRange::new(0, length));
    compound.render_index = lifted.render_index;
    let host = host.unwrap_or_else(|| {
        // In the place of the picked row nearest the main row, which the
        // compound empties; never below the main row or a sound row.
        let floor = draft
            .tracks
            .iter()
            .position(|track| track.is_main() || track.kind == TrackType::Audio)
            .unwrap_or(draft.tracks.len());
        let at = lifted.lowest.map_or(floor, |lowest| lowest.min(floor));
        // A video overlay next to it with room, with nothing drawn between
        // at that time, takes the compound instead: scenes grouped one
        // after another share a row, so a transition can join them.
        if let Some(row) = free_overlay_near(draft, at, floor, start, start + length) {
            return row;
        }
        let mut row = Track::main(lifted.new_row.clone());
        row.flag = TrackFlag::SubVideo;
        draft.tracks.insert(at, row);
        at
    });
    let row = &mut draft.tracks[host];
    row.segments.push(compound);
    row.segments.sort_by_key(|segment| segment.target.start.0);
    draft.materials.drafts.push(material);
    host
}

/// Take the matte off each clip whose matte source `draft` does not hold.
fn drop_lost_mattes(draft: &mut Draft) {
    let lost: Vec<SegmentId> = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .filter_map(|segment| segment.matte.as_ref())
        .filter(|matte| locate(draft, &matte.source).is_err())
        .map(|matte| matte.source.clone())
        .collect();
    for source in &lost {
        cutlass_model::drop_mattes_from(draft, source);
    }
}

/// Make the clips `segment_ids` one compound clip `segment_id`, which
/// plays the draft material `material_id`, from the first one's start to
/// the last one's end. A compound clip is a picture, so it sits on the top
/// video row of the clips; when none of them is on a video row, it goes on
/// the nearest video overlay to their row nearest the main row that is
/// free then, with nothing drawn between, or else on a new video row in
/// the place of that row.
/// Clips that are all sound stay on their top sound row. An effect clip
/// bound to one of the clips goes in with them, and its span counts.
pub fn create_compound(
    draft: &mut Draft,
    segment_ids: &[SegmentId],
    segment_id: &SegmentId,
    material_id: &MaterialId,
) -> Result<(), EditError> {
    let (inside, lifted) = lift(draft, segment_ids, segment_id, material_id)?;
    let material = MaterialDraft::compound(material_id.clone(), COMPOUND_NAME, inside);
    let host = lifted.picture_rows.first().copied().or(lifted.sound_row);
    let span = (lifted.start, lifted.length);
    let row = put_in(draft, &lifted, host, segment_id, material, span);
    ensure_apart(&draft.tracks[row])
}

/// The angles of a compound clip's inside. A plain one has none.
#[derive(Default)]
struct Angles {
    any: bool,
    /// The row of the angle the clip shows.
    shown: Option<usize>,
}

/// The draft a compound clip plays, with the angles a multi-camera clip
/// does not show hidden and those it does not sound muted.
fn inside_of(draft: &Draft, segment: &Segment) -> Option<(Draft, Angles)> {
    let MaterialRef::Draft(material) = draft.materials.get(segment.material_id.as_str())? else {
        return None;
    };
    let inside = material.played(segment)?.into_owned();
    let angles = material
        .multicam
        .as_ref()
        .map_or_else(Angles::default, |multicam| {
            let shown = multicam.shown(&inside, segment.angle.as_deref());
            Angles {
                any: true,
                shown: shown.and_then(|angle| {
                    let row = inside.tracks.iter().position(|row| row.id == angle.track)?;
                    Some(row)
                }),
            }
        });
    Some((inside, angles))
}

/// `child` cut to the window `from..to` of the inside timeline and moved
/// by `shift`. `None` when it is outside the window.
fn cut_to(
    draft: &Draft,
    child: &Segment,
    from: i64,
    to: i64,
    shift: i64,
) -> Result<Option<Segment>, EditError> {
    let (start, finish) = (child.target.start.0, end(&child.target));
    let (left, right) = (start.max(from), finish.min(to));
    if right <= left {
        return Ok(None);
    }
    let mut piece = child.clone();
    if (left, right) != (start, finish) {
        if curve_points(draft, child).is_some() {
            return Err(EditError::Compound);
        }
        if let Some(source) = piece.source_range.as_mut() {
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            let scaled = |micros: i64| (micros as f64 * child.speed).round() as i64;
            // A clip played backward meets its source's end first.
            let before = if child.plays_backward(&draft.materials) {
                finish - right
            } else {
                left - start
            };
            source.start = Micros(source.start.0 + scaled(before));
            source.duration = Micros(scaled(right - left));
        }
    }
    // A key stays on the moment it was set on, as in a trim.
    cutlass_model::shift_keys(&mut piece, start - left);
    piece.target = TimeRange::new(left + shift, right - left);
    Ok(Some(piece))
}

/// The clip plays a project template, which stays one closed piece.
fn is_template(draft: &Draft, segment: &Segment) -> bool {
    matches!(
        draft.materials.get(segment.material_id.as_str()),
        Some(MaterialRef::Draft(material)) if material.template
    )
}

/// Put the clips a compound clip `segment_id` shows back on the timeline
/// in its place. Its inside main row goes on its row; another row goes
/// back on the row of its id when that is still here and has room, and on
/// a new row otherwise: over or under the compound's as it was inside, and
/// always on its kind's side of the main row. A compound clip played at
/// another speed is refused.
/// A multi-camera clip puts the angle it shows on its row and the others on
/// rows of their own over it, hidden and silent, so it looks and sounds as
/// it did.
pub fn ungroup(draft: &mut Draft, segment_id: &SegmentId) -> Result<(), EditError> {
    let (host, index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[host].attribute)?;
    let compound = draft.tracks[host].segments[index].clone();
    let (inside, angles) = inside_of(draft, &compound).ok_or(EditError::Compound)?;
    if is_template(draft, &compound) {
        return Err(EditError::ClosedTemplate);
    }
    if (compound.speed - 1.0).abs() > 1e-9 || curve_points(draft, &compound).is_some() {
        return Err(EditError::Compound);
    }
    let window = compound
        .source_range
        .clone()
        .unwrap_or_else(|| TimeRange::new(0, compound.target.duration.0));
    let (from, to) = (window.start.0, end(&window));
    let shift = compound.target.start.0.saturating_sub(from);

    // As when a clip goes into a compound: what followed it stays, and
    // follows nothing. Its pairs left in, the followers would be deleted.
    drop_pairs_where(draft, |pair| {
        &pair.owner == segment_id || &pair.dependent == segment_id
    });
    draft.tracks[host].segments.remove(index);
    let taken = |draft: &Draft, id: &SegmentId| locate(draft, id).is_ok();
    let mut rows: Vec<(usize, Vec<Segment>)> = Vec::new();
    let mut kept: Vec<Segment> = Vec::new();
    let mut renamed_clips: Vec<(SegmentId, SegmentId)> = Vec::new();
    // The compound's own row takes the marks of no angle, so the angle it
    // shows is silenced there clip by clip when another one is heard.
    let silent = angles
        .shown
        .filter(|&row| inside.tracks[row].attribute.is_muted());
    for (row_index, row) in inside.tracks.iter().enumerate() {
        let mut pieces = Vec::new();
        for child in &row.segments {
            if let Some(mut piece) = cut_to(&inside, child, from, to, shift)? {
                if silent == Some(row_index) {
                    piece.volume = 0.0;
                    piece
                        .common_keyframes
                        .retain(|group| !super::flatten::is_volume(group));
                }
                if taken(draft, &piece.id) {
                    let old = piece.id.clone();
                    piece.id = SegmentId::new(format!("{segment_id}-{}", piece.id));
                    if taken(draft, &piece.id) {
                        return Err(EditError::duplicate_segment(piece.id.as_str()));
                    }
                    renamed_clips.push((old, piece.id.clone()));
                }
                pieces.push(piece);
            }
        }
        kept.extend(pieces.iter().cloned());
        rows.push((row_index, pieces));
    }
    // An effect bound to a clip that came out renamed stays bound to it,
    // and a clip that shows through one still does.
    for piece in rows.iter_mut().flat_map(|(_, pieces)| pieces.iter_mut()) {
        let bound = piece.bound_clip();
        if let Some((_, new)) = renamed_clips
            .iter()
            .find(|(old, _)| bound.as_ref() == Some(old))
        {
            piece.bind_to(Some(new));
        }
        if let Some(matte) = piece.matte.as_mut() {
            if let Some((_, new)) = renamed_clips.iter().find(|(old, _)| old == &matte.source) {
                matte.source = new.clone();
            } else if !kept.iter().any(|other| other.id == matte.source) {
                // Its source is outside the part the compound showed.
                piece.matte = None;
            }
        }
    }

    // Each material the clips use comes along; one whose id is taken here
    // by another material is renamed.
    let keep = used(&kept.iter().collect::<Vec<_>>());
    let mut materials = inside.materials.clone();
    materials.retain(|id| keep.contains(id));
    let mut renamed: Vec<(String, MaterialId)> = Vec::new();
    for id in &keep {
        if draft.materials.get(id).is_none() {
            continue;
        }
        if draft.materials.get(id) == materials.get(id) {
            materials.remove(id);
            continue;
        }
        let new_id = MaterialId::new(format!("{segment_id}-{id}"));
        if draft.materials.get(new_id.as_str()).is_some() || !materials.copy_as(id, &new_id) {
            return Err(EditError::duplicate_material(new_id.as_str()));
        }
        materials.remove(id);
        renamed.push((id.clone(), new_id));
    }
    let rename = |segment: &mut Segment| {
        for (old, new) in &renamed {
            if segment.material_id.as_str() == old {
                segment.material_id = new.clone();
            }
            for id in &mut segment.extra_material_refs {
                if id.as_str() == old {
                    *id = new.clone();
                }
            }
        }
    };
    draft.materials.absorb(materials);

    // The row the compound's clips came from on the host row: the one
    // with its id, or the first row (as compounds were once made, and as
    // other apps make them).
    let host_row = angles.shown.unwrap_or_else(|| {
        inside
            .tracks
            .iter()
            .position(|row| row.id == draft.tracks[host].id && row.kind == draft.tracks[host].kind)
            .unwrap_or(0)
    });
    // The compound's own row, which rows opened over it push down.
    let mut host = host;
    let mut under = host + 1;
    for (row_index, mut pieces) in rows {
        pieces.iter_mut().for_each(rename);
        let row = &inside.tracks[row_index];
        if row_index == host_row && row.kind == draft.tracks[host].kind {
            let target = &mut draft.tracks[host];
            target.segments.extend(pieces);
            target
                .segments
                .sort_by_key(|segment| segment.target.start.0);
            ensure_apart(target)?;
            continue;
        }
        if pieces.is_empty() {
            continue;
        }
        // Back on its own row when that row is still here and has room.
        if let Some(own) = draft
            .tracks
            .iter_mut()
            .find(|track| track.id == row.id && track.kind == row.kind)
        {
            let mut tried = own.segments.clone();
            tried.extend(pieces.iter().cloned());
            tried.sort_by_key(|segment| segment.target.start.0);
            let fits = tried
                .windows(2)
                .all(|pair| end(&pair[0].target) <= pair[1].target.start.0);
            if fits && own.attribute.contains(cutlass_model::TrackAttribute::LOCK) {
                return Err(EditError::LockedTrack);
            }
            if fits {
                own.segments = tried;
                continue;
            }
        }
        let id = TrackId::new(format!("{segment_id}-{}", row.id));
        if draft.tracks.iter().any(|track| track.id == id) {
            return Err(EditError::TrackKind);
        }
        let mut track = Track {
            id,
            segments: pieces,
            ..row.clone()
        };
        // The inside's main row is an overlay beside the one out here.
        if track.is_main() {
            track.flag = TrackFlag::SubVideo;
        }
        track.segments.sort_by_key(|segment| segment.target.start.0);
        ensure_apart(&track)?;
        // A project has one main row, so another opens as an overlay.
        if track.is_main() && draft.tracks.iter().any(Track::is_main) {
            track.flag = TrackFlag::SubVideo;
        }
        // The angles not shown go over the one that is.
        let angle = angles.any && track.kind != TrackType::Audio;
        let over = angle || row_index < host_row;
        let wanted = if over { host } else { under };
        let index = if lane_fits(&draft.tracks, &track.kind, wanted) {
            wanted
        } else if track.kind == TrackType::Audio {
            draft.tracks.len()
        } else {
            // Just over the main row, under the rows already put there.
            draft
                .tracks
                .iter()
                .position(Track::is_main)
                .unwrap_or(draft.tracks.len())
        };
        draft.tracks.insert(index, track);
        if index <= host {
            host += 1;
        }
        if index <= under {
            under += 1;
        }
    }
    // The compound itself may have been a matte's source.
    drop_lost_mattes(draft);
    Ok(())
}

/// Where the last clip of `draft` ends.
pub(super) fn length_of(draft: &Draft) -> i64 {
    draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .map(|segment| end(&segment.target))
        .max()
        .unwrap_or_default()
}

/// Give a draft handed over to play inside `project` the protocol it is
/// saved under, and every draft inside it in turn.
///
/// One that names none is at the project's: this build read it and this
/// build writes it. One that names a protocol newer than this build reads,
/// or something that is not a protocol, is refused, as the store refuses
/// it at open: saved, it would shut the whole project.
pub(crate) fn settle_protocol(inside: &mut Draft, project: &str) -> Result<(), EditError> {
    if inside.new_version.is_empty() {
        inside.new_version = if project.is_empty() {
            Protocol::BUILD.to_string()
        } else {
            project.to_owned()
        };
    }
    match Protocol::parse(&inside.new_version) {
        Ok(protocol) if protocol <= Protocol::BUILD => {}
        _ => return Err(EditError::InsideProtocol),
    }
    let own = inside.new_version.clone();
    for material in &mut inside.materials.drafts {
        if let Some(child) = material.draft.as_mut() {
            settle_protocol(child, &own)?;
        }
    }
    Ok(())
}

/// Store `inside` as the draft the compound material `material_id` plays.
/// A compound clip that showed the whole inside follows its new length
/// where its row has room; one cut shorter keeps its cut, ending no later
/// than the inside does. A clip the new inside does not reach at all, as
/// when the inside is emptied to be built again or now ends before the
/// clip's cut starts, keeps its place and length and plays nothing there:
/// an inside is never refused for being short, since the window stores it
/// on every save and on the way back out, and a refusal there loses the
/// work.
///
/// The rows inside a multi-camera clip are its angles: a clip `inside` has
/// moved off one goes back on it where there is room, and an angle with no
/// clip left goes, with the cuts on it showing the first angle.
pub fn set_inside(
    draft: &mut Draft,
    material_id: &MaterialId,
    inside: &Draft,
) -> Result<(), EditError> {
    let Some(material) = draft
        .materials
        .drafts
        .iter_mut()
        .find(|material| &material.id == material_id)
    else {
        return Err(EditError::Compound);
    };
    let old = material.draft.as_deref().map_or(0, length_of);
    let mut inside = inside.clone();
    settle_protocol(&mut inside, &draft.new_version)?;
    let new = length_of(&inside);
    inside.duration = Micros(new);
    let was = material.draft.replace(Box::new(inside));
    super::multicam::keep_angles(draft, material_id, was.as_deref());
    for track_index in 0..draft.tracks.len() {
        let mut row = draft.tracks[track_index].clone();
        let mut changed = false;
        for segment in &mut row.segments {
            if &segment.material_id != material_id {
                continue;
            }
            let window = segment
                .source_range
                .clone()
                .unwrap_or_else(|| TimeRange::new(0, segment.target.duration.0));
            let whole = window.start.0 == 0 && window.duration.0 == old;
            let length = if whole {
                new
            } else {
                window.duration.0.min(new - window.start.0)
            };
            if length <= 0 || length == window.duration.0 {
                continue;
            }
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            let shown = (length as f64 / segment.speed).round() as i64;
            segment.source_range = Some(TimeRange::new(window.start.0, length));
            segment.target.duration = Micros(shown.max(1));
            changed = true;
        }
        if !changed {
            continue;
        }
        row.segments.sort_by_key(|segment| segment.target.start.0);
        // A magnetic main row packs after the edit, so a clip that grew
        // pushes the ones after it along instead of keeping its length.
        let packs = row.is_main() && draft.config.maintrack_adsorb;
        if packs || ensure_apart(&row).is_ok() {
            draft.tracks[track_index] = row;
        }
    }
    Ok(())
}

/// The material `id` alone, written out, to compare two pools' copies.
pub(super) fn one_material(materials: &Materials, id: &str) -> Option<serde_json::Value> {
    serde_json::to_value(materials.only(id)).ok()
}

/// Whether the materials `a` and `b` are the same but for their ids.
pub(super) fn same_material(materials: &Materials, a: &MaterialId, b: &MaterialId) -> bool {
    let bare = |id: &MaterialId| -> Option<serde_json::Value> {
        let mut value = one_material(materials, id.as_str())?;
        let pools = value.as_object_mut()?.values_mut();
        for item in pools.filter_map(serde_json::Value::as_array_mut).flatten() {
            if let Some(fields) = item.as_object_mut() {
                fields.remove("id");
            }
        }
        Some(value)
    };
    bare(a) == bare(b)
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        Draft, MaterialAudio, MaterialRef, MaterialVideo, Micros, Segment, SegmentId, TimeRange,
        Track, TrackType,
    };

    use super::{MAX_COMPOUND_DEPTH, depth};
    use crate::edit::EditError;
    use crate::request::Request;
    use crate::session::Session;

    fn clip(id: &str, material: &str, start: i64, length: i64) -> Segment {
        let mut segment = Segment::new(id, material, TimeRange::new(start, length));
        segment.source_range = Some(TimeRange::new(1_000_000, length));
        segment
    }

    /// Two clips on the main row, a sound under the second, and a clip
    /// left out.
    fn session() -> Session {
        let mut draft = Draft::empty("D");
        for id in ["v1", "v2"] {
            let mut video = MaterialVideo::new(id);
            video.kind = "video".to_owned();
            video.duration = Micros(20_000_000);
            draft.materials.videos.push(video);
        }
        draft.materials.audios.push(MaterialAudio {
            id: "song".into(),
            kind: "music".to_owned(),
            duration: Micros(20_000_000),
            ..MaterialAudio::default()
        });
        draft.tracks[0].segments = vec![
            clip("a", "v1", 0, 2_000_000),
            clip("b", "v2", 2_000_000, 3_000_000),
            clip("c", "v1", 5_000_000, 1_000_000),
        ];
        let mut sound = Track::main("music");
        sound.kind = TrackType::Audio;
        sound.flag = cutlass_model::TrackFlag::default();
        sound.segments = vec![clip("s", "song", 3_000_000, 1_000_000)];
        draft.tracks.push(sound);
        Session::open(draft)
    }

    fn create() -> Request {
        Request::CreateCompound {
            segment_ids: vec!["a".into(), "b".into(), "s".into()],
            segment_id: "nest".into(),
            material_id: "inside".into(),
        }
    }

    #[test]
    fn the_canvas_colour_stays_the_projects() {
        let mut session = session();
        session
            .apply(
                0,
                &[Request::SetCanvasBackground {
                    color: "#102030".to_owned(),
                }],
            )
            .unwrap();
        session.apply(1, &[create()]).unwrap();
        let draft = session.draft();
        assert_eq!(draft.canvas_config.background.as_deref(), Some("#102030"));
        let inside = draft.materials.drafts[0].draft.as_deref().unwrap();
        assert_eq!(inside.canvas_config.background, None);
        assert_eq!(inside.canvas_config.width, draft.canvas_config.width);
    }

    fn ids(track: &Track) -> Vec<(String, i64, i64)> {
        track
            .segments
            .iter()
            .map(|s| {
                (
                    s.id.as_str().to_owned(),
                    s.target.start.0,
                    s.target.duration.0,
                )
            })
            .collect()
    }

    #[test]
    fn clips_become_one_compound_clip_and_ungroup_puts_them_back() {
        let mut session = session();
        let before = session.draft().clone();
        session.apply(0, &[create()]).unwrap();
        let draft = session.draft();
        assert_eq!(
            ids(&draft.tracks[0]),
            [
                ("nest".into(), 0, 5_000_000),
                ("c".into(), 5_000_000, 1_000_000)
            ]
        );
        // The sound row the compound emptied goes in the same step.
        assert_eq!(draft.tracks.len(), 1);
        let Some(MaterialRef::Draft(material)) = draft.materials.get("inside") else {
            panic!("no compound material");
        };
        let inside = material.draft.as_deref().unwrap();
        assert_eq!(inside.duration, Micros(5_000_000));
        assert_eq!(inside.tracks.len(), 2);
        assert_eq!(
            ids(&inside.tracks[0]),
            [
                ("a".into(), 0, 2_000_000),
                ("b".into(), 2_000_000, 3_000_000)
            ]
        );
        assert_eq!(ids(&inside.tracks[1]), [("s".into(), 3_000_000, 1_000_000)]);
        assert_eq!(inside.materials.videos.len(), 2);
        assert_eq!(inside.materials.audios.len(), 1);
        assert!(inside.materials.drafts.is_empty());
        // One undo takes it back.
        session.undo().unwrap();
        assert_eq!(session.draft(), &before);
        session.redo().unwrap();

        session
            .apply(
                session.revision(),
                &[Request::Ungroup {
                    segment_id: "nest".into(),
                }],
            )
            .unwrap();
        let draft = session.draft();
        assert_eq!(ids(&draft.tracks[0]), ids(&before.tracks[0]));
        assert_eq!(ids(&draft.tracks[1]), ids(&before.tracks[1]));
        assert_eq!(draft.tracks.len(), 2);
        // The same materials come back without copies.
        assert_eq!(draft.materials.videos.len(), 2);
        assert_eq!(draft.materials.audios.len(), 1);
    }

    #[test]
    fn a_reversed_piece_cut_by_its_compound_keeps_what_it_showed() {
        let mut session = session();
        session.apply(0, &[create()]).unwrap();
        // Show 1s to 4s of the inside, whose first clip plays backward.
        let mut draft = session.draft().clone();
        let inside = draft.materials.drafts[0].draft.as_deref_mut().unwrap();
        inside.tracks[0].segments[0].reverse = true;
        let whole = inside.tracks[0].segments[0].source_range.clone().unwrap();
        let nest = &mut draft.tracks[0].segments[0];
        nest.source_range = Some(TimeRange::new(1_000_000, 3_000_000));
        nest.target = TimeRange::new(0, 3_000_000);
        draft.tracks[0].segments[1].target.start = Micros(3_000_000);
        let mut session = Session::open(draft);
        session
            .apply(
                0,
                &[Request::Ungroup {
                    segment_id: "nest".into(),
                }],
            )
            .unwrap();
        // Its first second, the end of its source, is what was cut.
        let a = &session.draft().tracks[0].segments[0];
        assert_eq!(a.target, TimeRange::new(0, 1_000_000));
        assert_eq!(
            a.source_range,
            Some(TimeRange::new(whole.start.0, 1_000_000))
        );
    }

    #[test]
    fn a_trimmed_compound_clip_ungroups_only_the_part_it_shows() {
        let mut session = session();
        session.apply(0, &[create()]).unwrap();
        // Show 1s to 4s of the inside, from 0 on the timeline.
        let mut draft = session.draft().clone();
        let nest = &mut draft.tracks[0].segments[0];
        nest.source_range = Some(TimeRange::new(1_000_000, 3_000_000));
        nest.target = TimeRange::new(0, 3_000_000);
        draft.tracks[0].segments[1].target.start = Micros(3_000_000);
        let mut session = Session::open(draft);
        session
            .apply(
                0,
                &[Request::Ungroup {
                    segment_id: "nest".into(),
                }],
            )
            .unwrap();
        let draft = session.draft();
        assert_eq!(
            ids(&draft.tracks[0]),
            [
                ("a".into(), 0, 1_000_000),
                ("b".into(), 1_000_000, 2_000_000),
                ("c".into(), 3_000_000, 1_000_000)
            ]
        );
        // Each piece starts later in its source by what was cut.
        let a = &draft.tracks[0].segments[0];
        assert_eq!(a.source_range, Some(TimeRange::new(2_000_000, 1_000_000)));
        assert_eq!(ids(&draft.tracks[1]), [("s".into(), 2_000_000, 1_000_000)]);
    }

    #[test]
    fn ids_taken_meanwhile_are_renamed_and_other_rows_get_their_own() {
        let mut session = session();
        session
            .apply(
                0,
                &[Request::CreateCompound {
                    segment_ids: vec!["b".into(), "s".into()],
                    segment_id: "nest".into(),
                    material_id: "inside".into(),
                }],
            )
            .unwrap();
        // A new clip named b goes on another row. The sound row the compound
        // emptied is already gone.
        let mut draft = session.draft().clone();
        assert_eq!(draft.tracks.len(), 1);
        let mut other = Track::main("top");
        other.flag = cutlass_model::TrackFlag::default();
        other.segments = vec![clip("b", "v1", 9_000_000, 1_000_000)];
        draft.tracks.push(other);
        let mut session = Session::open(draft);
        session
            .apply(
                0,
                &[Request::Ungroup {
                    segment_id: "nest".into(),
                }],
            )
            .unwrap();
        let draft = session.draft();
        let names: Vec<String> = draft.tracks[0]
            .segments
            .iter()
            .map(|s| s.id.as_str().to_owned())
            .collect();
        assert_eq!(names, ["a", "nest-b", "c"]);
        assert_eq!(draft.tracks[1].id.as_str(), "nest-music");
        assert_eq!(ids(&draft.tracks[1]), [("s".into(), 3_000_000, 1_000_000)]);
        assert_eq!(draft.tracks[1].kind, TrackType::Audio);
    }

    #[test]
    fn an_edited_inside_is_stored_and_the_whole_clip_follows_its_length() {
        let mut session = session();
        session.apply(0, &[create()]).unwrap();
        let inside = |session: &Session| {
            let Some(MaterialRef::Draft(material)) = session.draft().materials.get("inside") else {
                panic!("no compound material");
            };
            material.draft.as_deref().unwrap().clone()
        };
        let mut shorter = inside(&session);
        shorter.tracks[0].segments.truncate(1);
        shorter.tracks[1].segments.clear();
        session
            .apply(
                1,
                &[Request::SetInside {
                    material_id: "inside".into(),
                    inside: Box::new(shorter.clone()),
                }],
            )
            .unwrap();
        assert_eq!(inside(&session).tracks[0].segments.len(), 1);
        assert_eq!(inside(&session).duration, Micros(2_000_000));
        let nest = &session.draft().tracks[0].segments[0];
        assert_eq!(nest.target.duration, Micros(2_000_000));
        assert_eq!(nest.source_range, Some(TimeRange::new(0, 2_000_000)));
        session.undo().unwrap();
        assert_eq!(
            session.draft().tracks[0].segments[0].target.duration,
            Micros(5_000_000)
        );
        assert_eq!(
            session
                .apply(
                    session.revision(),
                    &[Request::SetInside {
                        material_id: "v1".into(),
                        inside: Box::new(shorter),
                    }],
                )
                .unwrap_err(),
            EditError::Compound
        );
    }

    #[test]
    fn compound_clips_nest_only_as_deep_as_a_saved_project_reads_back() {
        let mut session = session();
        let wrap = |session: &mut Session, clip: &str, level: usize| {
            session.apply(
                session.revision(),
                &[Request::CreateCompound {
                    segment_ids: vec![clip.into()],
                    segment_id: format!("c{level}").into(),
                    material_id: format!("m{level}").into(),
                }],
            )
        };
        wrap(&mut session, "a", 1).unwrap();
        for level in 2..=MAX_COMPOUND_DEPTH {
            wrap(&mut session, &format!("c{}", level - 1), level).unwrap();
        }
        assert_eq!(depth(session.draft()), MAX_COMPOUND_DEPTH);
        let last = format!("c{MAX_COMPOUND_DEPTH}");
        let full = session.draft().clone();
        assert_eq!(
            wrap(&mut session, &last, 99).unwrap_err(),
            EditError::CompoundDepth
        );
        assert_eq!(session.draft(), &full);
        // Nor by the inside of one.
        let deeper = Request::SetInside {
            material_id: format!("m{MAX_COMPOUND_DEPTH}").into(),
            inside: Box::new(full.clone()),
        };
        let revision = session.revision();
        assert_eq!(
            session.apply(revision, &[deeper]).unwrap_err(),
            EditError::CompoundDepth
        );
        // Another clip still groups, and a project saved deeper is still
        // edited.
        wrap(&mut session, "b", 100).unwrap();
        let mut old = full.clone();
        old.id = "old".into();
        let mut outer = full;
        outer.materials.drafts[0].draft = Some(Box::new(old));
        let mut session = Session::open(outer);
        assert_eq!(depth(session.draft()), MAX_COMPOUND_DEPTH + 1);
        session
            .apply(
                0,
                &[Request::SetOpacity {
                    segment_id: last.into(),
                    opacity: 0.5,
                }],
            )
            .unwrap();
    }

    /// The inside of an open compound clip is a session of its own, and
    /// the limit counted that draft alone: sixteen deep, with the outermost
    /// open, took one more inside, and the project was then seventeen deep
    /// and neither saved nor went back.
    #[test]
    fn the_levels_above_an_open_compound_clip_count_toward_how_deep_it_nests() {
        let wrap = |session: &mut Session, clip: &str, name: &str| {
            session.apply(
                session.revision(),
                &[Request::CreateCompound {
                    segment_ids: vec![clip.into()],
                    segment_id: format!("c{name}").into(),
                    material_id: format!("m{name}").into(),
                }],
            )
        };
        let inside_of = |draft: &Draft, material: &str| {
            let Some(MaterialRef::Draft(material)) = draft.materials.get(material) else {
                panic!("no compound material");
            };
            material.draft.as_deref().unwrap().clone()
        };
        let mut project = session();
        wrap(&mut project, "a", "1").unwrap();
        for level in 2..=MAX_COMPOUND_DEPTH {
            wrap(&mut project, &format!("c{}", level - 1), &level.to_string()).unwrap();
        }
        assert_eq!(project.levels_above(), 0);
        // Open the outermost: fifteen deep inside, and one level above.
        let outermost = format!("m{MAX_COMPOUND_DEPTH}");
        let innermost = format!("c{}", MAX_COMPOUND_DEPTH - 1);
        let opened = inside_of(project.draft(), &outermost);
        assert_eq!(depth(&opened), MAX_COMPOUND_DEPTH - 1);
        let mut inside = Session::open(opened.clone()).under(project.levels_above() + 1);
        assert_eq!(inside.levels_above(), 1);
        assert_eq!(
            wrap(&mut inside, &innermost, "more").unwrap_err(),
            EditError::CompoundDepth
        );
        assert_eq!(
            inside.preview(&[Request::CreateCompound {
                segment_ids: vec![innermost.as_str().into()],
                segment_id: "cmore".into(),
                material_id: "mmore".into(),
            }]),
            Err(EditError::CompoundDepth)
        );
        assert_eq!(inside.draft(), &opened, "a refused edit changes nothing");
        // What the inside may still be is stored back and the project is
        // sixteen deep, as before.
        let revision = inside.revision();
        inside
            .apply(
                revision,
                &[Request::SetOpacity {
                    segment_id: innermost.as_str().into(),
                    opacity: 0.25,
                }],
            )
            .unwrap();
        let revision = project.revision();
        project
            .apply(
                revision,
                &[Request::SetInside {
                    material_id: outermost.as_str().into(),
                    inside: Box::new(inside.draft().clone()),
                }],
            )
            .unwrap();
        assert_eq!(depth(project.draft()), MAX_COMPOUND_DEPTH);
        // Two levels open: the second counts both above it.
        let second = inside_of(inside.draft(), &format!("m{}", MAX_COMPOUND_DEPTH - 1));
        let mut inner = Session::open(second).under(inside.levels_above() + 1);
        let last = format!("c{}", MAX_COMPOUND_DEPTH - 2);
        assert_eq!(
            wrap(&mut inner, &last, "more").unwrap_err(),
            EditError::CompoundDepth
        );
        // Told nothing of the levels above, the same edit was let through:
        // the fault this test is for.
        let mut alone = Session::open(opened);
        wrap(&mut alone, &innermost, "more").unwrap();
        assert_eq!(depth(alone.draft()), MAX_COMPOUND_DEPTH);
        // A shallow project opened one level down still nests up to the
        // limit there, and a project saved deeper than the limit is still
        // edited inside.
        let mut shallow = session();
        wrap(&mut shallow, "a", "1").unwrap();
        let mut inside = Session::open(inside_of(shallow.draft(), "m1")).under(1);
        wrap(&mut inside, "a", "1").unwrap();
        for level in 2..MAX_COMPOUND_DEPTH {
            wrap(&mut inside, &format!("c{}", level - 1), &level.to_string()).unwrap();
        }
        assert_eq!(depth(inside.draft()), MAX_COMPOUND_DEPTH - 1);
        let top = format!("c{}", MAX_COMPOUND_DEPTH - 1);
        assert_eq!(
            wrap(&mut inside, &top, "more").unwrap_err(),
            EditError::CompoundDepth
        );
        let mut old = Session::open(project.draft().clone()).under(3);
        let revision = old.revision();
        old.apply(
            revision,
            &[Request::SetOpacity {
                segment_id: format!("c{MAX_COMPOUND_DEPTH}").into(),
                opacity: 0.5,
            }],
        )
        .unwrap();
    }

    /// An inside built by hand or by an assistant names no protocol, as
    /// the set_inside example does not. It was stored that way, and the
    /// saved project then refused to open at all.
    #[test]
    fn an_inside_with_no_protocol_is_stored_at_the_projects_and_one_unreadable_is_refused() {
        let mut session = session();
        session.apply(0, &[create()]).unwrap();
        let stored = |session: &Session| {
            let Some(MaterialRef::Draft(material)) = session.draft().materials.get("inside") else {
                panic!("no compound material");
            };
            material.draft.as_deref().unwrap().clone()
        };
        let set = |inside: &Draft| Request::SetInside {
            material_id: "inside".into(),
            inside: Box::new(inside.clone()),
        };
        // As JSON with no new_version reads: an empty one.
        let example: Draft = serde_json::from_str(
            r#"{"id":"inside","version":360000,"tracks":[{"id":"main","type":"video","segments":[{"id":"a","material_id":"v1","target_timerange":{"start":0,"duration":2000000},"source_timerange":{"start":0,"duration":2000000}}]}],"materials":{"videos":[{"id":"v1","type":"video","path":"/media/a.mp4","duration":10000000}]}}"#,
        )
        .unwrap();
        assert_eq!(example.new_version, "");
        session.apply(session.revision(), &[set(&example)]).unwrap();
        assert_eq!(stored(&session).new_version, session.draft().new_version);
        assert_eq!(stored(&session).new_version, "189.0.0");

        // A draft inside the inside is settled with it, at its parent's.
        let mut older = example.clone();
        older.new_version = "116.0.1".to_owned();
        let mut deepest = Draft::empty("deepest");
        deepest.new_version.clear();
        older
            .materials
            .drafts
            .push(cutlass_model::MaterialDraft::compound(
                "deep".into(),
                "Deep",
                deepest,
            ));
        session.apply(session.revision(), &[set(&older)]).unwrap();
        assert_eq!(stored(&session).new_version, "116.0.1");
        let deep = stored(&session).materials.drafts[0].draft.clone().unwrap();
        assert_eq!(deep.new_version, "116.0.1");

        // What the next open would refuse is refused now, and nothing moves.
        let before = session.draft().clone();
        for unreadable in ["abc", "999.0.0", "189.0.1", "189.0", " 189.0.0"] {
            let mut inside = example.clone();
            inside.new_version = unreadable.to_owned();
            assert_eq!(
                session
                    .apply(session.revision(), &[set(&inside)])
                    .unwrap_err(),
                EditError::InsideProtocol,
                "{unreadable}"
            );
            let mut nested = older.clone();
            nested.materials.drafts[0]
                .draft
                .as_mut()
                .unwrap()
                .new_version = unreadable.to_owned();
            assert_eq!(
                session
                    .apply(session.revision(), &[set(&nested)])
                    .unwrap_err(),
                EditError::InsideProtocol,
                "{unreadable} one draft down"
            );
        }
        assert_eq!(session.draft(), &before);
    }

    /// The window stores the inside on every save and on the way back
    /// out, so one that no longer reaches a clip's cut is stored all the
    /// same: it used to be refused, which failed every save.
    #[test]
    fn an_inside_that_no_longer_reaches_a_clip_is_stored_and_the_clip_keeps_its_place() {
        let stored = |session: &Session| {
            let Some(MaterialRef::Draft(material)) = session.draft().materials.get("inside") else {
                panic!("no compound material");
            };
            material.draft.as_deref().unwrap().clone()
        };
        let set = |inside: &Draft| Request::SetInside {
            material_id: "inside".into(),
            inside: Box::new(inside.clone()),
        };
        // A whole clip whose inside is emptied.
        let mut session = session();
        session.apply(0, &[create()]).unwrap();
        let whole = session.draft().tracks[0].segments[0].clone();
        let mut empty = stored(&session);
        for track in &mut empty.tracks {
            track.segments.clear();
        }
        session.apply(session.revision(), &[set(&empty)]).unwrap();
        assert_eq!(stored(&session).duration, Micros(0));
        assert_eq!(session.draft().tracks[0].segments[0], whole);
        session.undo().unwrap();
        assert_eq!(stored(&session).tracks[0].segments.len(), 2);

        // A clip cut to start 3 s in, and an inside cut to 2 s.
        let mut session = Session::open(session.draft().clone());
        session
            .apply(
                0,
                &[Request::Trim {
                    segment_id: "nest".into(),
                    edge: crate::TrimEdge::Start,
                    time: Micros(3_000_000),
                }],
            )
            .unwrap();
        let cut = session.draft().tracks[0].segments[0].clone();
        assert_eq!(cut.source_range, Some(TimeRange::new(3_000_000, 2_000_000)));
        let mut shorter = stored(&session);
        shorter.tracks[0].segments.truncate(1);
        shorter.tracks[1].segments.clear();
        session.apply(session.revision(), &[set(&shorter)]).unwrap();
        assert_eq!(stored(&session).duration, Micros(2_000_000));
        assert_eq!(session.draft().tracks[0].segments[0], cut);
        // One that still reaches part of the cut ends where the inside does.
        let mut reaching = stored(&session);
        reaching.tracks[0].segments[0].target.duration = Micros(4_000_000);
        session
            .apply(session.revision(), &[set(&reaching)])
            .unwrap();
        let clip = &session.draft().tracks[0].segments[0];
        assert_eq!(
            clip.source_range,
            Some(TimeRange::new(3_000_000, 1_000_000))
        );
    }

    #[test]
    fn a_longer_inside_pushes_the_next_clip_along_a_magnetic_main_row_only() {
        for magnet in [true, false] {
            let mut session = session();
            session
                .apply(0, &[Request::SetMagnet { on: magnet }, create()])
                .unwrap();
            let Some(MaterialRef::Draft(material)) = session.draft().materials.get("inside") else {
                panic!("no compound material");
            };
            let mut longer = material.draft.as_deref().unwrap().clone();
            let last = longer.tracks[0].segments.last().unwrap().clone();
            let mut more = last.clone();
            more.id = "more".into();
            more.target.start = last.target.end();
            longer.tracks[0].segments.push(more);
            session
                .apply(
                    session.revision(),
                    &[Request::SetInside {
                        material_id: "inside".into(),
                        inside: Box::new(longer),
                    }],
                )
                .unwrap();
            let row = &session.draft().tracks[0];
            if magnet {
                assert_eq!(ids(row)[0], ("nest".to_owned(), 0, 8_000_000));
                assert_eq!(ids(row)[1], ("c".to_owned(), 8_000_000, 1_000_000));
            } else {
                // The next clip is in the way: the clip keeps its length.
                assert_eq!(ids(row)[0], ("nest".to_owned(), 0, 5_000_000));
            }
        }
    }

    #[test]
    fn shapes_become_a_compound_clip_on_a_new_video_row_in_place_of_their_row() {
        let mut draft = Draft::empty("D");
        for (id, kind) in [
            ("rect", cutlass_model::ShapeKind::Rectangle),
            ("round", cutlass_model::ShapeKind::Circle),
        ] {
            draft
                .materials
                .shapes
                .push(cutlass_model::MaterialShape::preset(
                    id.into(),
                    kind,
                    200.0,
                    200.0,
                ));
        }
        let mut shapes = Track::main("shapes");
        shapes.kind = TrackType::Sticker;
        shapes.segments = vec![
            Segment::new("r", "rect", TimeRange::new(0, 2_000_000)),
            Segment::new("o", "round", TimeRange::new(2_000_000, 2_000_000)),
        ];
        // File order is the row order, top first.
        draft.tracks.insert(0, shapes);
        let mut session = Session::open(draft);
        let before = session.draft().clone();
        session
            .apply(
                0,
                &[Request::CreateCompound {
                    segment_ids: vec!["r".into(), "o".into()],
                    segment_id: "nest".into(),
                    material_id: "inside".into(),
                }],
            )
            .unwrap();
        let draft = session.draft();
        // The emptied sticker row goes; the compound sits on a video
        // overlay right above the main row, which stays.
        assert_eq!(draft.tracks.len(), 2);
        let row = &draft.tracks[0];
        assert_eq!(row.id.as_str(), "nest-video");
        assert!(row.is_sub_video());
        assert_eq!(ids(row), [("nest".into(), 0, 4_000_000)]);
        assert!(draft.tracks[1].is_main());
        let Some(MaterialRef::Draft(material)) = draft.materials.get("inside") else {
            panic!("no compound material");
        };
        let inside = material.draft.as_deref().unwrap();
        assert_eq!(inside.tracks.len(), 1);
        assert_eq!(inside.tracks[0].kind, TrackType::Sticker);
        assert_eq!(inside.materials.shapes.len(), 2);

        session
            .apply(
                session.revision(),
                &[Request::Ungroup {
                    segment_id: "nest".into(),
                }],
            )
            .unwrap();
        // The shapes go back on a sticker row, never on the video row.
        let draft = session.draft();
        let sticker = draft
            .tracks
            .iter()
            .find(|track| track.kind == TrackType::Sticker)
            .unwrap();
        assert_eq!(ids(sticker), ids(&before.tracks[0]));
        assert!(
            draft
                .tracks
                .iter()
                .filter(|track| track.is_sub_video())
                .all(|track| track.segments.is_empty())
        );
    }

    #[test]
    fn a_scene_keeps_its_rows_in_order_inside_and_ungroups_to_its_rows() {
        let mut draft = Draft::empty("D");
        let mut video = MaterialVideo::new("v1");
        video.kind = "video".to_owned();
        video.duration = Micros(20_000_000);
        draft.materials.videos.push(video);
        draft
            .materials
            .shapes
            .push(cutlass_model::MaterialShape::preset(
                "rect".into(),
                cutlass_model::ShapeKind::Rectangle,
                200.0,
                200.0,
            ));
        draft.tracks[0].segments = vec![clip("back", "v1", 0, 2_000_000)];
        let mut shapes = Track::main("shapes");
        shapes.kind = TrackType::Sticker;
        shapes.segments = vec![Segment::new("r", "rect", TimeRange::new(0, 2_000_000))];
        // Top first: the shapes draw over the backdrop on main.
        draft.tracks.insert(0, shapes);
        let mut session = Session::open(draft);
        let before = session.draft().clone();
        session
            .apply(
                0,
                &[Request::CreateCompound {
                    segment_ids: vec!["back".into(), "r".into()],
                    segment_id: "nest".into(),
                    material_id: "inside".into(),
                }],
            )
            .unwrap();
        let draft = session.draft();
        let Some(MaterialRef::Draft(material)) = draft.materials.get("inside") else {
            panic!("no compound material");
        };
        let inside = material.draft.as_deref().unwrap();
        // Inside, the shapes still sit above the backdrop, so the compound
        // draws as the clips did.
        assert_eq!(inside.tracks.len(), 2);
        assert_eq!(inside.tracks[0].kind, TrackType::Sticker);
        assert_eq!(ids(&inside.tracks[1]), [("back".into(), 0, 2_000_000)]);
        assert_eq!(ids(&draft.tracks[0]), [("nest".into(), 0, 2_000_000)]);

        session
            .apply(
                session.revision(),
                &[Request::Ungroup {
                    segment_id: "nest".into(),
                }],
            )
            .unwrap();
        // The backdrop goes back on main and the shapes on a sticker row.
        let draft = session.draft();
        let main = draft.tracks.iter().find(|track| track.is_main()).unwrap();
        assert_eq!(ids(main), ids(&before.tracks[1]));
        let sticker = draft
            .tracks
            .iter()
            .find(|track| track.kind == TrackType::Sticker)
            .unwrap();
        assert_eq!(ids(sticker), ids(&before.tracks[0]));
        // Over it still, not hidden behind it.
        assert_eq!(draft.tracks[0].kind, TrackType::Sticker);
        assert!(draft.tracks[1].is_main());
    }

    #[test]
    fn scenes_grouped_one_after_another_share_a_video_row() {
        let mut draft = Draft::empty("D");
        draft
            .materials
            .shapes
            .push(cutlass_model::MaterialShape::preset(
                "rect".into(),
                cutlass_model::ShapeKind::Rectangle,
                200.0,
                200.0,
            ));
        let mut shapes = Track::main("shapes");
        shapes.kind = TrackType::Sticker;
        shapes.segments = vec![
            Segment::new("r1", "rect", TimeRange::new(0, 2_000_000)),
            Segment::new("r2", "rect", TimeRange::new(2_000_000, 2_000_000)),
            Segment::new("r3", "rect", TimeRange::new(4_000_000, 2_000_000)),
        ];
        draft.tracks.insert(0, shapes);
        let mut session = Session::open(draft);
        let group = |id: &str, nest: &str| Request::CreateCompound {
            segment_ids: vec![id.into()],
            segment_id: nest.into(),
            material_id: format!("{nest}-inside").into(),
        };
        session.apply(0, &[group("r1", "one")]).unwrap();
        session
            .apply(session.revision(), &[group("r2", "two")])
            .unwrap();
        let draft = session.draft();
        let row = draft
            .tracks
            .iter()
            .find(|track| track.id.as_str() == "one-video")
            .unwrap();
        assert_eq!(
            ids(row),
            [
                ("one".into(), 0, 2_000_000),
                ("two".into(), 2_000_000, 2_000_000)
            ]
        );
        assert!(
            draft
                .tracks
                .iter()
                .all(|track| track.id.as_str() != "two-video")
        );

        // A clip drawn between at that time keeps the next scene on a row
        // of its own, so it is still drawn over that clip.
        let mut draft = draft.clone();
        let mut mid = Track::main("mid");
        mid.flag = cutlass_model::TrackFlag::SubVideo;
        mid.segments = vec![Segment::new(
            "m",
            "rect",
            TimeRange::new(4_000_000, 1_000_000),
        )];
        // Between the scenes' row and the shapes.
        let at = draft
            .tracks
            .iter()
            .position(|track| track.id.as_str() == "shapes")
            .unwrap();
        draft.tracks.insert(at, mid);
        let mut session = Session::open(draft);
        session.apply(0, &[group("r3", "three")]).unwrap();
        let draft = session.draft();
        let order: Vec<&str> = draft.tracks.iter().map(|track| track.id.as_str()).collect();
        assert_eq!(order, ["one-video", "mid", "three-video", "main"]);
    }

    #[test]
    fn the_new_video_row_takes_the_place_of_the_picked_row_nearest_main() {
        let mut draft = Draft::empty("D");
        for id in ["sa", "sb", "sx", "sy"] {
            draft
                .materials
                .shapes
                .push(cutlass_model::MaterialShape::preset(
                    id.into(),
                    cutlass_model::ShapeKind::Rectangle,
                    100.0,
                    100.0,
                ));
        }
        // File order is the row order, top first: rows a, x, b, y, main.
        for (row, clip) in [("a", "sa"), ("x", "sx"), ("b", "sb"), ("y", "sy")]
            .into_iter()
            .rev()
        {
            let mut track = Track::main(row);
            track.kind = TrackType::Sticker;
            track
                .segments
                .push(Segment::new(clip, clip, TimeRange::new(0, 1_000_000)));
            draft.tracks.insert(0, track);
        }
        let mut session = Session::open(draft);
        session
            .apply(
                0,
                &[Request::CreateCompound {
                    segment_ids: vec!["sa".into(), "sb".into()],
                    segment_id: "nest".into(),
                    material_id: "inside".into(),
                }],
            )
            .unwrap();
        // Rows a and b empty and go; the compound is where b was, under x
        // and over y, not next to the main row.
        let rows: Vec<&str> = session
            .draft()
            .tracks
            .iter()
            .map(|track| track.id.as_str())
            .collect();
        assert_eq!(rows, ["x", "nest-video", "y", "main"]);
        assert!(session.draft().tracks[1].is_sub_video());
    }

    #[test]
    fn a_compound_of_sounds_stays_on_its_sound_row() {
        let mut session = session();
        session
            .apply(
                0,
                &[Request::CreateCompound {
                    segment_ids: vec!["s".into()],
                    segment_id: "nest".into(),
                    material_id: "inside".into(),
                }],
            )
            .unwrap();
        let draft = session.draft();
        assert_eq!(draft.tracks.len(), 2);
        assert_eq!(draft.tracks[1].kind, TrackType::Audio);
        assert_eq!(
            ids(&draft.tracks[1]),
            [("nest".into(), 3_000_000, 1_000_000)]
        );
    }

    #[test]
    fn plain_clips_fast_compound_clips_and_missing_clips_are_refused() {
        let mut session = session();
        let ungroup = |id: &str| Request::Ungroup {
            segment_id: SegmentId::new(id),
        };
        assert_eq!(
            session.apply(0, &[ungroup("a")]).unwrap_err(),
            EditError::Compound
        );
        assert_eq!(
            session
                .apply(
                    0,
                    &[Request::CreateCompound {
                        segment_ids: vec!["a".into(), "gone".into()],
                        segment_id: "nest".into(),
                        material_id: "inside".into(),
                    }],
                )
                .unwrap_err(),
            EditError::MissingSegment
        );
        session.apply(0, &[create()]).unwrap();
        session
            .apply(
                1,
                &[Request::SetConstantSpeed {
                    segment_id: "nest".into(),
                    speed: 2.0,
                }],
            )
            .unwrap();
        assert_eq!(
            session.apply(2, &[ungroup("nest")]).unwrap_err(),
            EditError::Compound
        );
        // The id is taken by the compound clip itself.
        assert_eq!(
            session.apply(2, &[create()]).unwrap_err(),
            EditError::duplicate_segment("nest")
        );
    }

    /// The effects on the whole draft, each with what it is bound to.
    fn effects(draft: &Draft) -> Vec<(String, Option<SegmentId>, i64, i64)> {
        draft
            .tracks
            .iter()
            .filter(|track| track.kind == TrackType::Effect)
            .flat_map(|track| &track.segments)
            .map(|s| {
                (
                    s.id.as_str().to_owned(),
                    s.bound_clip(),
                    s.target.start.0,
                    s.target.duration.0,
                )
            })
            .collect()
    }

    fn inside(draft: &Draft, material: &str) -> Draft {
        let Some(MaterialRef::Draft(material)) = draft.materials.get(material) else {
            panic!("no compound material {material}");
        };
        material.draft.as_deref().cloned().unwrap()
    }

    #[test]
    fn an_effect_bound_to_a_grouped_clip_goes_in_with_it_and_comes_back_out() {
        let mut session = session();
        session
            .apply(
                0,
                &[
                    Request::AddEffect {
                        track_id: "fx".into(),
                        segment_id: "blur".into(),
                        material_id: "blur-effect".into(),
                        start: Micros(500_000),
                        duration: Micros(1_000_000),
                        effect_id: "recipe/blur-in".to_owned(),
                    },
                    Request::BindEffect {
                        segment_id: "blur".into(),
                        clip: Some("a".into()),
                    },
                    // Unbound, it stays over the whole picture outside.
                    Request::AddEffect {
                        track_id: "fx-2".into(),
                        segment_id: "shake".into(),
                        material_id: "shake-effect".into(),
                        start: Micros(0),
                        duration: Micros(1_000_000),
                        effect_id: "recipe/shake".to_owned(),
                    },
                ],
            )
            .unwrap();
        let revision = session.revision();
        session
            .apply(
                revision,
                &[Request::CreateCompound {
                    segment_ids: vec!["a".into(), "b".into()],
                    segment_id: "nest".into(),
                    material_id: "inside".into(),
                }],
            )
            .unwrap();
        let draft = session.draft();
        assert_eq!(effects(draft), [("shake".into(), None, 0, 1_000_000)]);
        let nested = inside(draft, "inside");
        assert_eq!(
            effects(&nested),
            [("blur".into(), Some(SegmentId::new("a")), 500_000, 1_000_000)]
        );
        assert!(nested.materials.get("blur-effect").is_some());
        let main = draft.tracks.iter().find(|track| track.is_main()).unwrap();
        assert_eq!(
            ids(main),
            [
                ("nest".into(), 0, 5_000_000),
                ("c".into(), 5_000_000, 1_000_000)
            ]
        );
        let main = main.id.clone();

        // A clip named a meanwhile: the grouped a comes out renamed, and
        // its effect follows it.
        let revision = session.revision();
        session
            .apply(
                revision,
                &[
                    Request::Place {
                        track_id: main,
                        segment: Box::new(clip("a", "v1", 6_000_000, 1_000_000)),
                    },
                    Request::Ungroup {
                        segment_id: "nest".into(),
                    },
                ],
            )
            .unwrap();
        let draft = session.draft();
        let mut back = effects(draft);
        back.sort();
        assert_eq!(
            back,
            [
                (
                    "blur".into(),
                    Some(SegmentId::new("nest-a")),
                    500_000,
                    1_000_000
                ),
                ("shake".into(), None, 0, 1_000_000),
            ]
        );
    }

    #[test]
    fn a_bound_effect_past_its_clips_lengthens_the_compound() {
        let mut session = session();
        session
            .apply(
                0,
                &[
                    Request::AddEffect {
                        track_id: "fx".into(),
                        segment_id: "glow".into(),
                        material_id: "glow-effect".into(),
                        start: Micros(5_000_000),
                        duration: Micros(2_000_000),
                        effect_id: "recipe/blur-in".to_owned(),
                    },
                    Request::BindEffect {
                        segment_id: "glow".into(),
                        clip: Some("c".into()),
                    },
                ],
            )
            .unwrap();
        let revision = session.revision();
        session
            .apply(
                revision,
                &[Request::CreateCompound {
                    segment_ids: vec!["c".into()],
                    segment_id: "nest".into(),
                    material_id: "inside".into(),
                }],
            )
            .unwrap();
        let draft = session.draft();
        let main = draft.tracks.iter().find(|track| track.is_main()).unwrap();
        assert_eq!(
            ids(main).last(),
            Some(&("nest".into(), 5_000_000, 2_000_000))
        );
        assert_eq!(
            effects(&inside(draft, "inside")),
            [("glow".into(), Some(SegmentId::new("c")), 0, 2_000_000)]
        );
    }
}
