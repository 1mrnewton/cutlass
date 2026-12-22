//! Place a bundled effect on an effect row, bind it to one clip, and set
//! an effect's strength, its controls, and whether it fits its clip.

use cutlass_effects::recipe as find_recipe;
use cutlass_model::{
    Draft, MaterialEffect, MaterialId, MaterialRef, MaterialVideoEffect, Segment, SegmentId,
    TimeRange, TrackId, TrackType,
};

use super::{EditError, ensure_unlocked};

/// Put the bundled effect `effect_id` (such as `recipe/shake`) over
/// `target` on `track_id`, an effect row made when it is missing. The
/// effect runs over every clip drawn below it. When another effect already
/// holds part of that time on `track_id`, the clip goes on the first lane
/// `<track_id>-2`, `-3` and on that has room, opened just above when it is
/// missing, so stacked hits need no lane of their own named first.
pub fn add_effect(
    draft: &mut Draft,
    track_id: &TrackId,
    segment_id: &SegmentId,
    material_id: &MaterialId,
    target: TimeRange,
    effect_id: &str,
) -> Result<(), EditError> {
    let Some(recipe) = find_recipe(effect_id) else {
        return Err(EditError::UnknownEffect);
    };
    if draft.materials.get(material_id.as_str()).is_some() {
        return Err(EditError::duplicate_material(material_id.as_str()));
    }
    if let Some(track) = draft.tracks.iter().find(|track| &track.id == track_id) {
        if !matches!(track.kind, TrackType::Effect) {
            return Err(super::track::wrong_row(&track.kind, &TrackType::Effect));
        }
        ensure_unlocked(track.attribute)?;
    } else {
        super::track::insert_track(draft, track_id, &TrackType::Effect)?;
    }
    let track_id = &lane_with_room(draft, track_id, &target)?;
    let mut segment = Segment::new(segment_id.clone(), material_id.clone(), target);
    segment.render_index = TrackType::Effect.render_floor().unwrap_or(0);
    super::place::place(draft, track_id, segment)?;
    draft.materials.video_effects.push(MaterialVideoEffect {
        id: material_id.clone(),
        kind: "video_effect".to_owned(),
        effect_id: recipe.effect_id(),
        name: recipe.name.clone(),
        value: 1.0,
        ..MaterialVideoEffect::default()
    });
    if let Some(effect) = draft.materials.video_effects.last_mut() {
        cutlass_effects::store_new_controls(effect, recipe);
        cutlass_effects::carry_recipe(effect);
    }
    Ok(())
}

/// The effect lane `add_effect` puts a clip over `target` on: `track_id`
/// when that time is free there, else the first of `<track_id>-2`, `-3`
/// and on that is an effect lane with room, a missing one opened just
/// above the lane before it. A lane of that name of another kind, or
/// locked, is skipped.
fn lane_with_room(
    draft: &mut Draft,
    track_id: &TrackId,
    target: &TimeRange,
) -> Result<TrackId, EditError> {
    let free = |draft: &Draft, id: &TrackId| {
        draft
            .tracks
            .iter()
            .find(|track| &track.id == id)
            .map(|track| {
                matches!(track.kind, TrackType::Effect)
                    && ensure_unlocked(track.attribute).is_ok()
                    && !track
                        .segments
                        .iter()
                        .any(|held| held.target.overlaps(target).unwrap_or(false))
            })
    };
    if free(draft, track_id) != Some(false) {
        return Ok(track_id.clone());
    }
    let mut below = track_id.clone();
    for count in 2.. {
        let id = TrackId::new(format!("{track_id}-{count}"));
        match free(draft, &id) {
            Some(true) => return Ok(id),
            Some(false) => below = id,
            None => {
                let index = draft
                    .tracks
                    .iter()
                    .position(|track| track.id == below)
                    .unwrap_or(0);
                super::track::insert_track_at(draft, &id, &TrackType::Effect, index)?;
                return Ok(id);
            }
        }
    }
    unreachable!("a lane name is always found")
}

/// Run the effect clip `segment_id` over the picture clip `clip` alone, or
/// with `None` over every picture below it. Only a clip on an effect row
/// binds, and only to a clip that is drawn: one on a video, sticker or text
/// row, so a title, a shape or a compound clip of them takes an effect too.
/// Unbound, an effect stops under the titles and stickers, which are drawn
/// above it on any row.
pub fn bind_effect(
    draft: &mut Draft,
    segment_id: &SegmentId,
    clip: Option<&SegmentId>,
) -> Result<(), EditError> {
    let (track_index, segment_index) = super::locate(draft, segment_id)?;
    let track = &draft.tracks[track_index];
    if !matches!(track.kind, TrackType::Effect) {
        return Err(EditError::EffectTarget);
    }
    ensure_unlocked(track.attribute)?;
    if let Some(clip) = clip {
        let (clip_track, _) = super::locate(draft, clip)?;
        if !matches!(
            draft.tracks[clip_track].kind,
            TrackType::Video | TrackType::Sticker | TrackType::Text
        ) {
            return Err(EditError::EffectTarget);
        }
    }
    draft.tracks[track_index].segments[segment_index].bind_to(clip);
    Ok(())
}

/// Run the effect clip `segment_id` over the main row's clips alone. It
/// is no longer bound to a clip, and no longer follows one.
pub fn effect_on_main_video(draft: &mut Draft, segment_id: &SegmentId) -> Result<(), EditError> {
    let (track_index, segment_index) = super::locate(draft, segment_id)?;
    let track = &draft.tracks[track_index];
    if !matches!(track.kind, TrackType::Effect) {
        return Err(EditError::EffectTarget);
    }
    ensure_unlocked(track.attribute)?;
    draft.tracks[track_index].segments[segment_index].bind_to_main_video();
    Ok(())
}

/// Store `value`, from 0 to 1, as the strength of the effect, filter, or
/// adjustment `segment_id` uses. A material other clips also use is copied
/// to `material_id` first, so only this clip changes. A glow is a title's,
/// not a clip of its own, and is refused.
pub fn set_effect_strength(
    draft: &mut Draft,
    segment_id: &SegmentId,
    material_id: &MaterialId,
    value: f64,
) -> Result<(), EditError> {
    if !(0.0..=1.0).contains(&value) {
        return Err(EditError::EffectStrength);
    }
    let (track_index, segment_index) = super::locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let current = draft.tracks[track_index].segments[segment_index]
        .material_id
        .clone();
    let video = match draft.materials.get(current.as_str()) {
        // A recipe draws from its controls and never reads the strength.
        Some(MaterialRef::VideoEffect(effect)) if find_recipe(&effect.effect_id).is_some() => {
            return Err(EditError::RecipeStrength);
        }
        Some(MaterialRef::VideoEffect(_)) => true,
        Some(MaterialRef::Effect(effect)) if effect.kind != MaterialEffect::BLOOM => false,
        _ => return Err(EditError::NotEffect),
    };
    let users = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .filter(|segment| segment.material_id == current)
        .count();
    let target = if users > 1 {
        if material_id.is_empty() {
            return Err(EditError::MissingMaterial);
        }
        if draft.materials.get(material_id.as_str()).is_some() {
            return Err(EditError::duplicate_material(material_id.as_str()));
        }
        if video {
            let mut copy = draft
                .materials
                .video_effects
                .iter()
                .find(|effect| effect.id == current)
                .cloned()
                .ok_or(EditError::MissingMaterial)?;
            copy.id = material_id.clone();
            draft.materials.video_effects.push(copy);
        } else {
            let mut copy = draft
                .materials
                .effects
                .iter()
                .find(|effect| effect.id == current)
                .cloned()
                .ok_or(EditError::MissingMaterial)?;
            copy.id = material_id.clone();
            draft.materials.effects.push(copy);
        }
        draft.tracks[track_index].segments[segment_index].material_id = material_id.clone();
        material_id.clone()
    } else {
        current
    };
    if video {
        if let Some(effect) = draft
            .materials
            .video_effects
            .iter_mut()
            .find(|effect| effect.id == target)
        {
            effect.value = value;
        }
    } else if let Some(effect) = draft
        .materials
        .effects
        .iter_mut()
        .find(|effect| effect.id == target)
    {
        effect.value = Some(value);
    }
    Ok(())
}

/// Set the control `control` of the recipe effect `segment_id` uses to
/// `value`. A material other clips also use is copied to `material_id`
/// first, so only this clip changes.
pub fn set_effect_control(
    draft: &mut Draft,
    segment_id: &SegmentId,
    material_id: &MaterialId,
    control: &str,
    value: f64,
) -> Result<(), EditError> {
    let (track_index, segment_index) = super::locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let current = draft.tracks[track_index].segments[segment_index]
        .material_id
        .clone();
    let Some(MaterialRef::VideoEffect(effect)) = draft.materials.get(current.as_str()) else {
        return Err(EditError::NotEffect);
    };
    let recipe = find_recipe(&effect.effect_id).ok_or(EditError::NotEffect)?;
    let Some(found) = recipe.controls.iter().find(|found| found.id == control) else {
        return Err(EditError::UnknownControl {
            effect: effect.effect_id.clone(),
            control: control.to_owned(),
            controls: control_names(recipe),
        });
    };
    #[allow(clippy::cast_possible_truncation)]
    let narrow = value as f32;
    if !value.is_finite() || narrow < found.min || narrow > found.max {
        return Err(EditError::ControlRange {
            effect: effect.effect_id.clone(),
            control: control.to_owned(),
            range: control_range(found),
        });
    }
    let default = found.default;
    let effect = own_effect(draft, (track_index, segment_index), material_id)?;
    cutlass_effects::store_control(effect, control, narrow, default);
    Ok(())
}

/// The controls `recipe` has, by id and comma-separated, for a refusal
/// that names a control it lacks; "none" when it has none.
pub(super) fn control_names(recipe: &cutlass_effects::Recipe) -> String {
    let names: Vec<&str> = recipe
        .controls
        .iter()
        .map(|found| found.id.as_str())
        .collect();
    if names.is_empty() {
        "none".to_owned()
    } else {
        names.join(", ")
    }
}

/// The range a recipe control takes, in words: "min to max".
pub(super) fn control_range(control: &cutlass_effects::Control) -> String {
    format!("{} to {}", control.min, control.max)
}

/// Run the recipe effect `segment_id` uses over the clip's whole length
/// (`fit`), or on the recipe's own clock. A recipe with no keyed run is
/// refused, as there is nothing to stretch. A material other clips also
/// use is copied to `material_id` first, so only this clip changes.
pub fn set_effect_fit(
    draft: &mut Draft,
    segment_id: &SegmentId,
    material_id: &MaterialId,
    fit: bool,
) -> Result<(), EditError> {
    let (track_index, segment_index) = super::locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let current = &draft.tracks[track_index].segments[segment_index].material_id;
    let Some(MaterialRef::VideoEffect(effect)) = draft.materials.get(current.as_str()) else {
        return Err(EditError::NotEffect);
    };
    let recipe = find_recipe(&effect.effect_id).ok_or(EditError::NotEffect)?;
    if fit && recipe.run().is_none() {
        return Err(EditError::EffectFit);
    }
    own_effect(draft, (track_index, segment_index), material_id)?.cutlass_fit = fit;
    Ok(())
}

/// The video-effect material the clip at `place` uses, its own: when
/// other clips use it too, a copy named `material_id` takes its place on
/// this clip first.
fn own_effect<'a>(
    draft: &'a mut Draft,
    (track_index, segment_index): (usize, usize),
    material_id: &MaterialId,
) -> Result<&'a mut MaterialVideoEffect, EditError> {
    let current = draft.tracks[track_index].segments[segment_index]
        .material_id
        .clone();
    let users = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .filter(|segment| segment.material_id == current)
        .count();
    let target = if users > 1 {
        if material_id.is_empty() {
            return Err(EditError::MissingMaterial);
        }
        if draft.materials.get(material_id.as_str()).is_some() {
            return Err(EditError::duplicate_material(material_id.as_str()));
        }
        let mut copy = draft
            .materials
            .video_effects
            .iter()
            .find(|effect| effect.id == current)
            .cloned()
            .ok_or(EditError::MissingMaterial)?;
        copy.id = material_id.clone();
        draft.materials.video_effects.push(copy);
        draft.tracks[track_index].segments[segment_index].material_id = material_id.clone();
        material_id.clone()
    } else {
        current
    };
    draft
        .materials
        .video_effects
        .iter_mut()
        .find(|effect| effect.id == target)
        .ok_or(EditError::MissingMaterial)
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        Draft, MaterialId, MaterialRef, Micros, SegmentId, TimeRange, TrackAttribute, TrackId,
        TrackType,
    };

    use crate::{EditError, Request, Session};

    fn open() -> Session {
        let mut draft = Draft::empty("draft");
        draft.tracks[0].id = TrackId::new("main");
        draft.tracks[0].segments.push(cutlass_model::Segment::new(
            "a",
            "m",
            TimeRange::new(0, 4_000_000),
        ));
        Session::open(draft)
    }

    fn add(track: &str, segment: &str, start: i64, effect: &str) -> Request {
        Request::AddEffect {
            track_id: TrackId::new(track),
            segment_id: SegmentId::new(segment),
            material_id: MaterialId::new(format!("m-{segment}")),
            start: Micros(start),
            duration: Micros(2_000_000),
            effect_id: effect.to_owned(),
        }
    }

    #[test]
    fn an_effect_over_a_taken_time_opens_a_lane_just_above() {
        let mut session = open();
        // Three 2 s effects all named onto fx: the second and third overlap
        // the first, the third also the second, so each opens a lane.
        session
            .apply(
                0,
                &[
                    add("fx", "one", 0, "recipe/shake"),
                    add("fx", "two", 1_000_000, "recipe/shake"),
                    add("fx", "three", 1_500_000, "recipe/shake"),
                    // Free again on fx from 2 s.
                    add("fx", "four", 2_000_000, "recipe/shake"),
                ],
            )
            .unwrap();
        let draft = session.draft();
        let lane_of = |segment: &str| {
            draft
                .tracks
                .iter()
                .find(|track| {
                    track
                        .segments
                        .iter()
                        .any(|held| held.id.as_str() == segment)
                })
                .map(|track| track.id.as_str().to_owned())
                .unwrap()
        };
        assert_eq!(lane_of("one"), "fx");
        assert_eq!(lane_of("two"), "fx-2");
        assert_eq!(lane_of("three"), "fx-3");
        assert_eq!(lane_of("four"), "fx");
        // Each new lane is just above the one it stacks on.
        let at = |id: &str| {
            draft
                .tracks
                .iter()
                .position(|track| track.id.as_str() == id)
        };
        assert_eq!(at("fx-3").unwrap() + 1, at("fx-2").unwrap());
        assert_eq!(at("fx-2").unwrap() + 1, at("fx").unwrap());
    }

    #[test]
    fn a_users_own_effect_is_added_only_once_known_and_is_carried_in_the_project() {
        let tunnel = cutlass_effects::bundled_recipe("recipe/tunnel").unwrap();
        let mine =
            cutlass_effects::merge_stack("Session Carried", &[(tunnel, tunnel.default_controls())])
                .unwrap();
        let effect_id = mine.effect_id();
        // Not known yet: adding it is refused.
        let mut session = open();
        assert_eq!(
            session.apply(0, &[add("fx", "mine", 0, &effect_id)]),
            Err(EditError::UnknownEffect)
        );
        cutlass_effects::hold_mine(mine.clone()).unwrap();
        session
            .apply(0, &[add("fx", "mine", 0, &effect_id)])
            .unwrap();
        let Some(MaterialRef::VideoEffect(effect)) = session.draft().materials.get("m-mine") else {
            panic!("no effect material");
        };
        assert_eq!(effect.effect_id, effect_id);
        let carried: cutlass_effects::Recipe =
            serde_json::from_value(effect.cutlass_recipe.clone().unwrap()).unwrap();
        assert_eq!(carried.passes, mine.passes);
        // Written and read back, the project still carries it.
        let json = serde_json::to_string(session.draft()).unwrap();
        let read: Draft = serde_json::from_str(&json).unwrap();
        let Some(MaterialRef::VideoEffect(effect)) = read.materials.get("m-mine") else {
            panic!("no effect material");
        };
        assert!(effect.cutlass_recipe.is_some());
    }

    #[test]
    fn a_new_effect_gets_its_row_and_material_in_one_undo_step() {
        let mut session = open();
        session
            .apply(0, &[add("fx", "shake", 500_000, "recipe/shake")])
            .unwrap();
        let draft = session.draft();
        let row = draft
            .tracks
            .iter()
            .find(|track| track.id.as_str() == "fx")
            .unwrap();
        assert_eq!(row.kind, TrackType::Effect);
        assert_eq!(row.segments[0].target, TimeRange::new(500_000, 2_000_000));
        assert_eq!(row.segments[0].render_index, 11_000);
        let Some(MaterialRef::VideoEffect(effect)) = draft.materials.get("m-shake") else {
            panic!("no effect material");
        };
        assert_eq!(effect.effect_id, "recipe/shake");
        assert_eq!(effect.name, "Shake");

        session.undo().unwrap();
        assert!(
            session
                .draft()
                .tracks
                .iter()
                .all(|track| track.id.as_str() != "fx")
        );
        assert!(session.draft().materials.video_effects.is_empty());
    }

    #[test]
    fn an_effect_runs_over_the_main_video_until_aimed_again() {
        let mut session = open();
        let target = |session: &Session| {
            session
                .draft()
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .find(|segment| segment.id.as_str() == "shake")
                .map(cutlass_model::Segment::effect_target)
        };
        let on_main = Request::EffectOnMainVideo {
            segment_id: SegmentId::new("shake"),
        };
        session
            .apply(0, &[add("fx", "shake", 0, "recipe/shake"), on_main])
            .unwrap();
        assert_eq!(
            target(&session),
            Some(cutlass_model::EffectTarget::MainVideo)
        );
        let everything = Request::BindEffect {
            segment_id: SegmentId::new("shake"),
            clip: None,
        };
        session.apply(1, &[everything]).unwrap();
        assert_eq!(
            target(&session),
            Some(cutlass_model::EffectTarget::AllVideos)
        );
        session.undo().unwrap();
        assert_eq!(
            target(&session),
            Some(cutlass_model::EffectTarget::MainVideo)
        );
        let wrong = Request::EffectOnMainVideo {
            segment_id: SegmentId::new("a"),
        };
        let revision = session.revision();
        assert_eq!(
            session.apply(revision, &[wrong]),
            Err(EditError::EffectTarget)
        );
    }

    #[test]
    fn an_effect_binds_to_a_picture_clip_only() {
        let mut session = open();
        let bind = |clip: Option<&str>| Request::BindEffect {
            segment_id: SegmentId::new("shake"),
            clip: clip.map(SegmentId::new),
        };
        session
            .apply(0, &[add("fx", "shake", 0, "recipe/shake"), bind(Some("a"))])
            .unwrap();
        let bound = |session: &Session| {
            session
                .draft()
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .find(|segment| segment.id.as_str() == "shake")
                .and_then(cutlass_model::Segment::bound_clip)
        };
        assert_eq!(bound(&session), Some(SegmentId::new("a")));
        assert_eq!(
            session.apply(1, &[bind(Some("shake"))]),
            Err(EditError::EffectTarget)
        );
        let wrong = Request::BindEffect {
            segment_id: SegmentId::new("a"),
            clip: None,
        };
        assert_eq!(session.apply(1, &[wrong]), Err(EditError::EffectTarget));
        assert_eq!(
            session.apply(1, &[bind(Some("gone"))]),
            Err(EditError::MissingSegment)
        );
        session.apply(1, &[bind(None)]).unwrap();
        assert_eq!(bound(&session), None);
    }

    #[test]
    fn an_effect_binds_to_a_title_or_a_shape_and_not_to_a_sound() {
        let mut draft = Draft::empty("draft");
        draft.tracks[0].id = TrackId::new("main");
        for (row, kind, clip) in [
            ("titles", TrackType::Text, "title"),
            ("shapes", TrackType::Sticker, "shape"),
            ("sounds", TrackType::Audio, "sound"),
        ] {
            let mut track = cutlass_model::Track::main(row);
            track.kind = kind;
            track.segments.push(cutlass_model::Segment::new(
                clip,
                "m",
                TimeRange::new(0, 4_000_000),
            ));
            draft.tracks.push(track);
        }
        let mut session = Session::open(draft);
        session
            .apply(0, &[add("fx", "blur", 0, "recipe/blur")])
            .unwrap();
        let bind = |clip: &str| Request::BindEffect {
            segment_id: SegmentId::new("blur"),
            clip: Some(SegmentId::new(clip)),
        };
        let bound = |session: &Session| {
            session
                .draft()
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .find(|segment| segment.id.as_str() == "blur")
                .and_then(cutlass_model::Segment::bound_clip)
        };
        session.apply(1, &[bind("title")]).unwrap();
        assert_eq!(bound(&session), Some(SegmentId::new("title")));
        session.apply(2, &[bind("shape")]).unwrap();
        assert_eq!(bound(&session), Some(SegmentId::new("shape")));
        let before = session.draft().clone();
        assert_eq!(
            session.apply(3, &[bind("sound")]),
            Err(EditError::EffectTarget)
        );
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn a_bad_effect_changes_nothing() {
        let mut session = open();
        let before = session.draft().clone();
        for (request, expected) in [
            (add("fx", "x", 0, "recipe/none"), EditError::UnknownEffect),
            (add("fx", "x", 0, "shake"), EditError::UnknownEffect),
            (
                add("fx", "x", 0, "../recipe/shake"),
                EditError::UnknownEffect,
            ),
            (
                add("main", "x", 0, "recipe/shake"),
                EditError::RowKind {
                    row: "video",
                    wants: "effect",
                },
            ),
            (
                add("fx", "a", 0, "recipe/shake"),
                EditError::duplicate_segment("a"),
            ),
        ] {
            assert_eq!(session.apply(0, &[request]).unwrap_err(), expected);
            assert_eq!(session.draft(), &before);
        }
        session
            .apply(0, &[add("fx", "x", 0, "recipe/vhs")])
            .unwrap();
        // An overlap is no longer refused: it stacks on a lane above.
        session
            .apply(1, &[add("fx", "y", 1_000_000, "recipe/vhs")])
            .unwrap();
        assert!(
            session
                .draft()
                .tracks
                .iter()
                .any(|track| track.id.as_str() == "fx-2" && track.segments.len() == 1)
        );
    }

    #[test]
    fn a_locked_effect_row_is_refused() {
        let mut session = open();
        session
            .apply(0, &[add("fx", "x", 0, "recipe/vhs")])
            .unwrap();
        let mut draft = session.draft().clone();
        if let Some(row) = draft
            .tracks
            .iter_mut()
            .find(|track| track.id.as_str() == "fx")
        {
            row.attribute = TrackAttribute(TrackAttribute::LOCK);
        }
        let mut session = Session::open(draft);
        assert_eq!(
            session
                .apply(0, &[add("fx", "y", 3_000_000, "recipe/vhs")])
                .unwrap_err(),
            EditError::LockedTrack
        );
    }

    fn control(segment: &str, material: &str, name: &str, value: f64) -> Request {
        Request::SetEffectControl {
            segment_id: SegmentId::new(segment),
            material_id: MaterialId::new(material),
            control: name.to_owned(),
            value,
        }
    }

    #[test]
    fn an_effect_control_is_stored_in_range_and_undoes_in_one_step() {
        let mut session = open();
        session
            .apply(0, &[add("fx", "drop", 0, "recipe/photo-drop")])
            .unwrap();
        session
            .apply(1, &[control("drop", "", "speed", 2.0)])
            .unwrap();
        let stored = |session: &Session| {
            let draft = session.draft();
            let Some(MaterialRef::VideoEffect(effect)) = draft.materials.get("m-drop") else {
                panic!("the effect's material");
            };
            cutlass_effects::stored_controls(effect)
                .get("speed")
                .copied()
        };
        assert_eq!(stored(&session), Some(2.0));
        let range = |control: &str| EditError::ControlRange {
            effect: "recipe/photo-drop".to_owned(),
            control: control.to_owned(),
            range: "0.25 to 3".to_owned(),
        };
        for (request, error) in [
            (control("drop", "", "speed", 9.0), range("speed")),
            (control("drop", "", "speed", f64::NAN), range("speed")),
            (
                control("drop", "", "colour", 1.0),
                EditError::UnknownControl {
                    effect: "recipe/photo-drop".to_owned(),
                    control: "colour".to_owned(),
                    controls: "speed".to_owned(),
                },
            ),
            (control("a", "", "speed", 1.0), EditError::NotEffect),
        ] {
            assert_eq!(session.apply(2, &[request]), Err(error));
        }
        session.undo().unwrap();
        assert_eq!(stored(&session), None);
    }

    fn fit(segment: &str, material: &str, fit: bool) -> Request {
        Request::SetEffectFit {
            segment_id: SegmentId::new(segment),
            material_id: MaterialId::new(material),
            fit,
        }
    }

    fn fitted(session: &Session, material: &str) -> bool {
        match session.draft().materials.get(material) {
            Some(MaterialRef::VideoEffect(effect)) => effect.cutlass_fit,
            _ => panic!("no effect material {material}"),
        }
    }

    #[test]
    fn an_in_effect_fits_its_clip_a_held_one_is_refused_and_it_undoes() {
        let mut session = open();
        session
            .apply(
                0,
                &[
                    add("fx", "in", 0, "recipe/blur-in"),
                    add("fx2", "warm", 0, "recipe/golden-hour"),
                ],
            )
            .unwrap();
        assert!(
            !fitted(&session, "m-in"),
            "an effect starts on its own clock"
        );
        session.apply(1, &[fit("in", "", true)]).unwrap();
        assert!(fitted(&session, "m-in"));
        let held = session.draft().clone();
        for (request, error) in [
            (fit("warm", "", true), EditError::EffectFit),
            (fit("a", "", true), EditError::NotEffect),
            (fit("nowhere", "", true), EditError::MissingSegment),
        ] {
            assert_eq!(session.apply(2, &[request]), Err(error));
            assert_eq!(session.draft(), &held, "a refusal leaves the draft");
        }
        // Off is always taken.
        session.apply(2, &[fit("warm", "", false)]).unwrap();
        session.undo().unwrap();
        session.undo().unwrap();
        assert!(!fitted(&session, "m-in"));
    }

    #[test]
    fn a_shared_effect_fits_on_its_own_copy() {
        let mut session = open();
        session
            .apply(0, &[add("fx", "in", 0, "recipe/blur-in")])
            .unwrap();
        let mut draft = session.draft().clone();
        let mut twin = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id.as_str() == "in")
            .unwrap()
            .clone();
        twin.id = SegmentId::new("twin");
        twin.target = TimeRange::new(3_000_000, 1_000_000);
        let row = draft
            .tracks
            .iter_mut()
            .find(|track| track.id.as_str() == "fx")
            .unwrap();
        row.segments.push(twin);
        let mut session = Session::open(draft);
        // Left out, the copy's id is named by the host.
        session.apply(0, &[fit("twin", "", true)]).unwrap();
        assert!(fitted(&session, "twin-effect"));
        assert!(!fitted(&session, "m-in"), "the other clip keeps its clock");
    }

    fn key(segment: &str, offset: i64, name: &str, value: f64) -> Request {
        Request::KeyValues {
            segment_id: SegmentId::new(segment),
            offset: Micros(offset),
            values: vec![(name.to_owned(), value)],
        }
    }

    #[test]
    fn an_effect_control_takes_keys_inside_its_range_and_speed_takes_none() {
        let mut session = open();
        session
            .apply(
                0,
                &[
                    add("fx", "blur", 0, "recipe/blur"),
                    add("fx2", "in", 0, "recipe/blur-in"),
                ],
            )
            .unwrap();
        session
            .apply(
                1,
                &[
                    key("blur", 0, "KFTypeEffectControl_blur", 0.0),
                    key("blur", 1_000_000, "KFTypeEffectControl_blur", 2.5),
                ],
            )
            .unwrap();
        let held = session.draft().clone();
        let blur = held
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id.as_str() == "blur")
            .unwrap();
        assert_eq!(
            cutlass_model::key_offsets(blur),
            [Micros(0), Micros(1_000_000)]
        );
        let not_keyed = |name: &str| EditError::KeyName {
            name: name.to_owned(),
        };
        for (request, refusal) in [
            // Past the control's range (0 to 3).
            (
                key("blur", 500_000, "KFTypeEffectControl_blur", 3.5),
                Some(EditError::ControlRange {
                    effect: "recipe/blur".to_owned(),
                    control: "blur".to_owned(),
                    range: "0 to 3".to_owned(),
                }),
            ),
            // A control the effect does not have: the refusal lists the
            // ones it has.
            (key("blur", 500_000, "KFTypeEffectControl_size", 1.0), None),
            // A speed control is never keyed.
            (
                key("in", 500_000, "KFTypeEffectControl_speed", 2.0),
                Some(not_keyed("KFTypeEffectControl_speed")),
            ),
            // A clip that is not a recipe effect.
            (
                key("a", 500_000, "KFTypeEffectControl_blur", 1.0),
                Some(not_keyed("KFTypeEffectControl_blur")),
            ),
        ] {
            let error = session.apply(2, &[request]).unwrap_err();
            match refusal {
                Some(refusal) => assert_eq!(error, refusal),
                None => assert!(
                    matches!(
                        &error,
                        EditError::UnknownControl { effect, control, .. }
                            if effect == "recipe/blur" && control == "size"
                    ),
                    "{error:?}"
                ),
            }
            assert_eq!(session.draft(), &held, "a refusal leaves the draft");
        }
    }

    #[test]
    fn an_effect_takes_a_mask_that_limits_where_it_acts() {
        let mut session = open();
        session
            .apply(0, &[add("fx", "drop", 0, "recipe/photo-drop")])
            .unwrap();
        let mask = cutlass_effects::Mask::new(cutlass_effects::MaskShape::Circle);
        session
            .apply(
                1,
                &[Request::SetColorMask {
                    segment_id: SegmentId::new("drop"),
                    material_id: MaterialId::new("drop-mask"),
                    mask: Some(mask),
                }],
            )
            .unwrap();
        let draft = session.draft();
        let segment = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id.as_str() == "drop")
            .unwrap();
        assert_eq!(
            cutlass_effects::segment_color_mask(draft, segment),
            Some(mask)
        );
    }

    /// A recipe draws from its controls, so a strength on it would be
    /// stored and never seen: it is refused, and its intensity is set.
    #[test]
    fn a_recipe_effect_refuses_a_strength_and_takes_its_intensity() {
        let mut session = open();
        session
            .apply(0, &[add("fx", "grain", 0, "recipe/real-grain")])
            .unwrap();
        let before = session.draft().clone();
        let refused = session
            .apply(1, &[strength("grain", "grain-2", 0.12)])
            .unwrap_err();
        assert!(
            format!("{refused:?}").contains("RecipeStrength"),
            "{refused:?}"
        );
        assert_eq!(session.draft(), &before);
        session
            .apply(
                1,
                &[Request::SetEffectControl {
                    segment_id: SegmentId::new("grain"),
                    material_id: MaterialId::new("grain-2"),
                    control: "intensity".to_owned(),
                    value: 0.12,
                }],
            )
            .unwrap();
    }

    fn strength(segment: &str, material: &str, value: f64) -> Request {
        Request::SetEffectStrength {
            segment_id: SegmentId::new(segment),
            material_id: MaterialId::new(material),
            value,
        }
    }

    fn filter_session() -> Session {
        let mut draft = Draft::empty("draft");
        let mut filter = cutlass_model::MaterialEffect::new("warm");
        filter.kind = "filter".to_owned();
        draft.materials.effects.push(filter);
        let mut glow = cutlass_model::MaterialEffect::new("glow");
        glow.kind = cutlass_model::MaterialEffect::BLOOM.to_owned();
        draft.materials.effects.push(glow);
        let mut row = cutlass_model::Track::main("looks");
        row.kind = TrackType::Filter;
        for (id, material, start) in [
            ("left", "warm", 0),
            ("right", "warm", 1_000_000),
            ("bloom", "glow", 2_000_000),
        ] {
            row.segments.push(cutlass_model::Segment::new(
                id,
                material,
                TimeRange::new(start, 1_000_000),
            ));
        }
        draft.tracks.push(row);
        Session::open(draft)
    }

    #[test]
    fn a_strength_is_stored_on_the_clip_effect_in_one_undo_step() {
        // An effect from another editor's file, not a recipe, keeps a
        // strength of its own.
        let mut draft = Draft::empty("draft");
        draft
            .materials
            .video_effects
            .push(cutlass_model::MaterialVideoEffect {
                id: MaterialId::new("m-shake"),
                effect_id: "7012345".to_owned(),
                value: 1.0,
                ..cutlass_model::MaterialVideoEffect::default()
            });
        let mut row = cutlass_model::Track::main("fx");
        row.kind = TrackType::Effect;
        row.segments.push(cutlass_model::Segment::new(
            "shake",
            "m-shake",
            TimeRange::new(0, 1_000_000),
        ));
        draft.tracks.push(row);
        let mut session = Session::open(draft);
        let before = session.draft().clone();
        session
            .apply(0, &[strength("shake", "unused", 0.25)])
            .unwrap();
        let Some(MaterialRef::VideoEffect(effect)) = session.draft().materials.get("m-shake")
        else {
            panic!("no effect material");
        };
        assert_eq!(effect.value, 0.25);
        assert!(session.draft().materials.get("unused").is_none());
        session.undo().unwrap();
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn a_shared_filter_is_copied_so_only_one_half_changes() {
        let mut session = filter_session();
        session
            .apply(0, &[strength("right", "warm-2", 0.8)])
            .unwrap();
        let draft = session.draft();
        let row = draft
            .tracks
            .iter()
            .find(|row| row.id.as_str() == "looks")
            .unwrap();
        assert_eq!(row.segments[0].material_id.as_str(), "warm");
        assert_eq!(row.segments[1].material_id.as_str(), "warm-2");
        let Some(MaterialRef::Effect(left)) = draft.materials.get("warm") else {
            panic!("no left filter");
        };
        let Some(MaterialRef::Effect(right)) = draft.materials.get("warm-2") else {
            panic!("no right filter");
        };
        assert_eq!(left.value, None);
        assert_eq!(right.value, Some(0.8));
        assert_eq!(right.kind, "filter");
        session
            .apply(1, &[strength("right", "warm-3", 0.4)])
            .unwrap();
        assert!(session.draft().materials.get("warm-3").is_none());
        session.undo().unwrap();
        session.undo().unwrap();
        assert!(session.draft().materials.get("warm-2").is_none());
    }

    #[test]
    fn a_bad_strength_changes_nothing() {
        let mut session = filter_session();
        let before = session.draft().clone();
        for (request, expected) in [
            (strength("left", "x", -0.1), EditError::EffectStrength),
            (strength("left", "x", 1.5), EditError::EffectStrength),
            (strength("left", "x", f64::NAN), EditError::EffectStrength),
            (strength("bloom", "x", 0.5), EditError::NotEffect),
            (strength("nowhere", "x", 0.5), EditError::MissingSegment),
            (
                strength("left", "glow", 0.5),
                EditError::duplicate_material("glow"),
            ),
        ] {
            assert_eq!(session.apply(0, &[request]).unwrap_err(), expected);
            assert_eq!(session.draft(), &before);
        }
        let mut draft = before.clone();
        if let Some(row) = draft
            .tracks
            .iter_mut()
            .find(|row| row.id.as_str() == "looks")
        {
            row.attribute = TrackAttribute(TrackAttribute::LOCK);
        }
        let mut session = Session::open(draft);
        assert_eq!(
            session.apply(0, &[strength("left", "x", 0.5)]).unwrap_err(),
            EditError::LockedTrack
        );
    }
}
