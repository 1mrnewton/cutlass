use cutlass_model::{
    Clip, ConstantSpeedError, Draft, MaterialRef, Micros, Segment, SpeedMode, TimeRange, TrackId,
};

use super::{EditError, ensure_unlocked};
use crate::request::Request;

/// `segment` with the part of its media it plays. A clip of a video, a
/// photo, a sound or a compound draws and sounds only what its source range
/// names, so one placed without a range plays its media from the start, for
/// as long as its length takes at its speed. Media too short for that is
/// refused. A range the caller gave, and a clip that plays no media (a
/// title, a shape, an effect), are left as they are.
pub fn with_source(draft: &Draft, mut segment: Segment) -> Result<Segment, EditError> {
    if segment.source_range.is_some() || segment.target.duration.0 <= 0 {
        return Ok(segment);
    }
    let length = match draft.materials.get(segment.material_id.as_str()) {
        Some(MaterialRef::Draft(compound)) => compound.draft.as_ref().map(|inside| inside.duration),
        _ => match super::replace::medium(draft, &segment.material_id) {
            Some((_, length)) => length,
            None => return Ok(segment),
        },
    };
    let speed = speed_of(draft, &segment);
    if !speed.is_finite() || speed <= 0.0 {
        return Err(EditError::Speed(ConstantSpeedError::NonPositiveSpeed));
    }
    let wanted = (segment.target.duration.0 as f64 * speed).round();
    if wanted > (1_i64 << 53) as f64 {
        return Err(EditError::Speed(ConstantSpeedError::Unrepresentable));
    }
    let mut wanted = (wanted as i64).max(1);
    // A length of 0 is one nobody measured, so there is nothing to hold to.
    if let Some(Micros(length)) = length
        && length > 0
        && wanted > length
    {
        // A target worked out from the whole media is rounded to the
        // microsecond, which the speed scales on the way back.
        if (wanted - length) as f64 > speed.ceil() {
            return Err(EditError::SourceBounds);
        }
        wanted = length;
    }
    segment.source_range = Some(TimeRange::new(0, wanted));
    Ok(segment)
}

/// Whether `request` places a clip whose source range may not last its
/// length: it is shorter than the clip at the speed the clip names, or the
/// clip has a speed record that says otherwise. Read before the edit runs,
/// so that only an edit with such a clip is looked at again after it.
pub(crate) fn may_run_short(request: &Request) -> bool {
    let Request::Place { segment, .. } = request else {
        return false;
    };
    segment.source_range.as_ref().is_some_and(|source| {
        !segment.extra_material_refs.is_empty()
            || (source.duration.0 as f64) < segment.target.duration.0 as f64 * segment.speed
    })
}

/// The first of `requests`, and its refusal, that placed a clip with less
/// source than its length plays, on `draft` as those requests left it: past
/// the end of its range the clip draws nothing and is silent. The finished
/// edit is what counts, because a speed set after the clip is placed makes
/// the length follow the range. Under half a frame is a rounding, not a
/// gap, and a speed curve or a freeze never runs out.
pub(crate) fn short_source(draft: &Draft, requests: &[Request]) -> Option<(usize, EditError)> {
    requests.iter().enumerate().find_map(|(at, request)| {
        let Request::Place { segment, .. } = request else {
            return None;
        };
        // A clip placed without a range was given one that fits.
        segment.source_range.as_ref()?;
        let (track, index) = super::locate(draft, &segment.id).ok()?;
        let segment = &draft.tracks[track].segments[index];
        let source = segment.source_range.as_ref()?;
        let frozen = match draft.materials.get(segment.material_id.as_str())? {
            MaterialRef::Video(video) => video.freeze.is_some(),
            MaterialRef::Audio(_) | MaterialRef::Draft(_) => false,
            // Nothing else plays its range.
            _ => return None,
        };
        if frozen || super::speed::curve_points(draft, segment).is_some() {
            return None;
        }
        let speed = speed_of(draft, segment);
        let needs = super::speed::map_timeline_to_source(segment.target.duration.0, speed).ok()?;
        let short = needs.saturating_sub(source.duration.0);
        let frames = short as f64 / speed * draft.fps / 1_000_000.0;
        (short > 0 && frames >= 0.5).then(|| {
            let refusal = EditError::ShortSource {
                clip: segment.id.clone(),
                plays: source.duration,
                needs: Micros(needs),
            };
            (at, refusal)
        })
    })
}

/// The speed `segment` plays at: its speed material's, a curve's mean, or
/// the number on the clip when it has no such material.
fn speed_of(draft: &Draft, segment: &Segment) -> f64 {
    let stored =
        segment
            .extra_material_refs
            .iter()
            .find_map(|id| match draft.materials.get(id.as_str()) {
                Some(MaterialRef::Speed(speed)) => Some(speed),
                _ => None,
            });
    let Some(stored) = stored else {
        return segment.speed;
    };
    match &stored.curve_speed {
        Some(curve) if stored.mode == SpeedMode::Curve => {
            cutlass_model::curve_mean_speed(&curve.speed_points).unwrap_or(stored.speed)
        }
        _ => stored.speed,
    }
}

/// Refuse a place, size, turn, tilt or opacity that is not a number, as
/// [`all_finite`] does.
pub(super) fn finite_look(clip: &Clip, uniform_scale: f64) -> Result<(), EditError> {
    let finite = |numbers: &[f64]| numbers.iter().all(|number| number.is_finite());
    let space = &clip.space;
    if !finite(&[clip.scale.x, clip.scale.y, uniform_scale]) {
        return Err(EditError::Scale);
    }
    if !finite(&[clip.transform.x, clip.transform.y]) {
        return Err(EditError::Position);
    }
    if !finite(&[clip.pivot.x, clip.pivot.y, space.pivot_z]) {
        return Err(EditError::Pivot);
    }
    if !clip.rotation.is_finite() {
        return Err(EditError::Angle);
    }
    if !finite(&[space.z, space.rotation_x, space.rotation_y]) {
        return Err(EditError::Space);
    }
    if !finite(&[
        space.thickness,
        space.bend,
        space.wave,
        space.wave_length,
        space.wave_phase,
    ]) {
        return Err(EditError::Solid);
    }
    if !space.own_lens.is_finite() {
        return Err(EditError::OwnLens);
    }
    if !clip.alpha.is_finite() {
        return Err(EditError::Opacity);
    }
    Ok(())
}

/// Refuse a clip that holds a number JSON cannot: it would be written as
/// null, and the project would not open again.
fn all_finite(segment: &Segment) -> Result<(), EditError> {
    if !segment.speed.is_finite() {
        return Err(EditError::Speed(ConstantSpeedError::NonPositiveSpeed));
    }
    if !segment.volume.is_finite() || !segment.last_nonzero_volume.is_finite() {
        return Err(EditError::Volume);
    }
    finite_look(&segment.clip, segment.uniform_scale.value)?;
    if !segment.move_blur.is_finite() {
        return Err(EditError::MoveBlur);
    }
    super::keyframe::all_finite(&segment.common_keyframes)
}

pub fn place(draft: &mut Draft, track_id: &TrackId, segment: Segment) -> Result<(), EditError> {
    all_finite(&segment)?;
    // A 3D model's clip may start before 0, and a file has nothing there.
    let model = matches!(
        draft.materials.get(segment.material_id.as_str()),
        Some(MaterialRef::Video(video)) if video.is_model()
    );
    if let Some(source) = &segment.source_range
        && ((source.start.0 < 0 && !model) || source.duration.0 < 0)
    {
        return Err(EditError::SourceBounds);
    }
    if segment.target.duration.0 <= 0 {
        return Err(EditError::Range(
            cutlass_model::RangeError::NonPositiveDuration,
        ));
    }
    if draft.tracks.iter().any(|track| {
        track
            .segments
            .iter()
            .any(|existing| existing.id == segment.id)
    }) {
        return Err(EditError::duplicate_segment(segment.id.as_str()));
    }
    let adsorb = draft.config.maintrack_adsorb;
    let index = draft
        .tracks
        .iter()
        .position(|track| &track.id == track_id)
        .ok_or_else(|| EditError::missing_track(track_id))?;
    ensure_unlocked(draft.tracks[index].attribute)?;
    super::lane::check(draft, &draft.tracks[index], &segment, segment.target.start)?;
    let track = &mut draft.tracks[index];
    let packed = super::magnet::packs(adsorb, track);
    if !packed {
        for existing in &track.segments {
            if segment
                .target
                .overlaps(&existing.target)
                .map_err(EditError::Range)?
            {
                return Err(super::overlap(&segment.target, existing));
            }
        }
    }
    let index = super::magnet::insert_at(&track.segments, segment.target.start.0, packed);
    track.segments.insert(index, segment);
    Ok(())
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        CurveSpeed, Draft, MaterialAudio, MaterialDraft, MaterialSpeed, MaterialText,
        MaterialVideo, Micros, Segment, SpeedMode, SpeedPoint, TimeRange, Track, TrackType,
    };

    use crate::edit::{EditError, apply_request};
    use crate::request::Request;
    use crate::session::Session;

    const SECOND: i64 = 1_000_000;

    fn lane(id: &str, kind: TrackType) -> Track {
        Track {
            kind,
            ..Track::main(id)
        }
    }

    fn draft() -> Draft {
        let mut draft = Draft::empty("d");
        draft.tracks = vec![
            lane("v", TrackType::Video),
            lane("a", TrackType::Audio),
            lane("t", TrackType::Text),
        ];
        for (id, kind, seconds) in [
            ("clip", "video", 10),
            ("still", "photo", 3),
            ("raw", "video", 0),
        ] {
            draft.materials.videos.push(MaterialVideo {
                id: id.into(),
                kind: kind.to_owned(),
                path: format!("/{id}"),
                duration: Micros(seconds * SECOND),
                has_audio: true,
                ..MaterialVideo::default()
            });
        }
        draft.materials.audios.push(MaterialAudio {
            id: "song".into(),
            kind: "music".to_owned(),
            path: "/song".to_owned(),
            duration: Micros(10 * SECOND),
            ..MaterialAudio::default()
        });
        draft.materials.texts.push(MaterialText {
            id: "title".into(),
            ..MaterialText::default()
        });
        let mut inside = Draft::empty("in");
        inside.duration = Micros(5 * SECOND);
        draft.materials.drafts.push(MaterialDraft {
            id: "nest".into(),
            draft: Some(Box::new(inside)),
            ..MaterialDraft::default()
        });
        draft
    }

    fn clip(material: &str, length: i64) -> Segment {
        Segment::new("s", material, TimeRange::new(0, length))
    }

    fn put(
        draft: &mut Draft,
        track: &str,
        segment: Segment,
    ) -> Result<Option<TimeRange>, EditError> {
        apply_request(
            draft,
            &Request::Place {
                track_id: track.into(),
                segment: Box::new(segment),
            },
        )?;
        Ok(draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id.as_str() == "s")
            .and_then(|segment| segment.source_range.clone()))
    }

    #[test]
    fn a_clip_placed_without_a_range_plays_its_media_from_the_start() {
        for (track, material, seconds) in [
            ("v", "clip", 3),
            ("v", "clip", 10),
            // A still has no length to run out of.
            ("v", "still", 8),
            // Nobody measured this one.
            ("v", "raw", 8),
            ("v", "nest", 5),
            ("a", "song", 3),
            // A video on a sound lane is its sound.
            ("a", "clip", 3),
        ] {
            let length = seconds * SECOND;
            assert_eq!(
                put(&mut draft(), track, clip(material, length)),
                Ok(Some(TimeRange::new(0, length))),
                "{material} on {track}"
            );
        }
    }

    #[test]
    fn media_too_short_for_the_clip_is_refused_and_nothing_changes() {
        for (track, material, length) in [
            ("v", "clip", 10 * SECOND + 2),
            ("v", "nest", 6 * SECOND),
            ("a", "song", 11 * SECOND),
        ] {
            let mut draft = draft();
            let before = draft.clone();
            assert_eq!(
                put(&mut draft, track, clip(material, length)),
                Err(EditError::SourceBounds),
                "{material}"
            );
            assert_eq!(draft, before);
        }
    }

    #[test]
    fn the_range_follows_the_speed() {
        let mut fast = clip("clip", 4 * SECOND);
        fast.speed = 2.0;
        assert_eq!(
            put(&mut draft(), "v", fast.clone()),
            Ok(Some(TimeRange::new(0, 8 * SECOND)))
        );
        fast.target.duration = Micros(6 * SECOND);
        assert_eq!(
            put(&mut draft(), "v", fast.clone()),
            Err(EditError::SourceBounds)
        );
        // The whole file at 3 times: its length rounds up, and still fits.
        fast.speed = 3.0;
        fast.target.duration = Micros(3_333_334);
        assert_eq!(
            put(&mut draft(), "v", fast.clone()),
            Ok(Some(TimeRange::new(0, 10 * SECOND)))
        );
        for speed in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            fast.speed = speed;
            assert!(matches!(
                put(&mut draft(), "v", fast.clone()),
                Err(EditError::Speed(_))
            ));
        }
        fast.speed = f64::MAX;
        assert!(matches!(
            put(&mut draft(), "v", fast),
            Err(EditError::Speed(_))
        ));
    }

    #[test]
    fn a_speed_material_names_the_speed() {
        for (mode, points, plays) in [
            (SpeedMode::Normal, None, 4),
            (SpeedMode::Curve, Some(vec![(0.0, 1.0), (1.0, 3.0)]), 4),
        ] {
            let mut draft = draft();
            draft.materials.speeds.push(MaterialSpeed {
                id: "sp".into(),
                mode,
                speed: 2.0,
                curve_speed: points.map(|points| CurveSpeed {
                    speed_points: points
                        .into_iter()
                        .map(|(x, y)| SpeedPoint::new(x, y))
                        .collect(),
                    ..CurveSpeed::default()
                }),
                ..MaterialSpeed::default()
            });
            let mut segment = clip("clip", 2 * SECOND);
            segment.extra_material_refs.push("sp".into());
            assert_eq!(
                put(&mut draft, "v", segment),
                Ok(Some(TimeRange::new(0, plays * SECOND)))
            );
        }
    }

    /// The place of `segment` on `track`.
    fn on(track: &str, segment: Segment) -> Request {
        Request::Place {
            track_id: track.into(),
            segment: Box::new(segment),
        }
    }

    #[test]
    fn a_range_too_short_for_its_clip_is_named_once_the_edit_is_done() {
        let ranged = |material: &str, length: i64, plays: i64| {
            let mut segment = clip(material, length);
            segment.source_range = Some(TimeRange::new(SECOND, plays));
            segment
        };
        let session = Session::open(draft());
        let refused = |requests: &[Request]| session.short_source(requests);
        for (track, material) in [("v", "clip"), ("v", "still"), ("v", "nest"), ("a", "song")] {
            assert_eq!(
                refused(&[on(track, ranged(material, SECOND / 2, 40_000))]),
                Some((
                    0,
                    EditError::ShortSource {
                        clip: "s".into(),
                        plays: Micros(40_000),
                        needs: Micros(SECOND / 2),
                    }
                )),
                "{material}"
            );
        }
        // Long enough, longer than needed, and short by a rounding.
        for plays in [SECOND, 2 * SECOND, SECOND - 16_666] {
            assert_eq!(refused(&[on("v", ranged("clip", SECOND, plays))]), None);
        }
        assert!(refused(&[on("v", ranged("clip", SECOND, SECOND - 16_667))]).is_some());
        // At twice the speed a second takes two of the source.
        let mut fast = ranged("clip", SECOND, SECOND);
        fast.speed = 2.0;
        assert!(refused(&[on("v", fast)]).is_some());
        // A speed set in the same edit makes the length fit the range: one
        // second of source slowed to half fills the two-second clip.
        let slowed = [
            on("v", ranged("clip", 2 * SECOND, SECOND)),
            Request::SetConstantSpeed {
                segment_id: "s".into(),
                speed: 0.5,
            },
        ];
        assert!(refused(&slowed[..1]).is_some());
        assert_eq!(refused(&slowed), None);
        // An edit that is refused for another reason says that reason.
        assert_eq!(refused(&[on("nowhere", ranged("clip", SECOND, 1))]), None);
    }

    #[test]
    fn a_given_range_and_a_clip_with_no_media_are_left_alone() {
        let mut given = clip("clip", SECOND);
        given.source_range = Some(TimeRange::new(2 * SECOND, SECOND));
        let range = given.source_range.clone();
        assert_eq!(put(&mut draft(), "v", given), Ok(range));
        assert_eq!(put(&mut draft(), "t", clip("title", SECOND)), Ok(None));
    }
}
