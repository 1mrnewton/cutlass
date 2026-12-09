//! A clip's adjust sliders: exposure, contrast, temperature and the rest.
//!
//! Each slider is an effect material the clip lists among its extra
//! materials, with the slider's reference name as its `type` and the setting
//! in `value`. A slider at zero has no material. Retouch's skin sliders
//! are kept the same way.

use cutlass_effects::{ADJUSTMENT, AdjustKey, FILTER, SkinKey, bundled_look};
use cutlass_model::{
    Draft, MaterialEffect, MaterialId, MaterialRef, Segment, SegmentId, TimeRange, TrackId,
    TrackType,
};

use super::{EditError, ensure_unlocked};

/// Put an adjustment layer over `target` on `track_id`, an adjust row made
/// when it is missing. It starts with every slider at zero.
pub fn add_adjustment(
    draft: &mut Draft,
    track_id: &TrackId,
    segment_id: &SegmentId,
    material_id: &MaterialId,
    target: TimeRange,
) -> Result<(), EditError> {
    if material_id.is_empty() || draft.materials.get(material_id.as_str()).is_some() {
        return Err(EditError::duplicate_material(material_id.as_str()));
    }
    if let Some(track) = draft.tracks.iter().find(|track| &track.id == track_id) {
        if !matches!(track.kind, TrackType::Adjust) {
            return Err(super::track::wrong_row(&track.kind, &TrackType::Adjust));
        }
        ensure_unlocked(track.attribute)?;
    } else {
        super::track::insert_track(draft, track_id, &TrackType::Adjust)?;
    }
    let mut segment = Segment::new(segment_id.clone(), material_id.clone(), target);
    segment.render_index = TrackType::Adjust.render_floor().unwrap_or(0);
    super::place::place(draft, track_id, segment)?;
    draft.materials.effects.push(MaterialEffect {
        kind: ADJUSTMENT.to_owned(),
        name: "Adjustment".to_owned(),
        value: Some(1.0),
        ..MaterialEffect::new(material_id.clone())
    });
    Ok(())
}

/// Put the bundled filter `filter_id` (such as `look/warm`) over `target`
/// on `track_id`, a filter row made when it is missing, at full strength.
pub fn add_filter(
    draft: &mut Draft,
    track_id: &TrackId,
    segment_id: &SegmentId,
    material_id: &MaterialId,
    target: TimeRange,
    filter_id: &str,
) -> Result<(), EditError> {
    let look = bundled_look(filter_id).ok_or(EditError::UnknownEffect)?;
    if material_id.is_empty() || draft.materials.get(material_id.as_str()).is_some() {
        return Err(EditError::duplicate_material(material_id.as_str()));
    }
    if let Some(track) = draft.tracks.iter().find(|track| &track.id == track_id) {
        if !matches!(track.kind, TrackType::Filter) {
            return Err(super::track::wrong_row(&track.kind, &TrackType::Filter));
        }
        ensure_unlocked(track.attribute)?;
    } else {
        super::track::insert_track(draft, track_id, &TrackType::Filter)?;
    }
    let mut segment = Segment::new(segment_id.clone(), material_id.clone(), target);
    segment.render_index = TrackType::Filter.render_floor().unwrap_or(0);
    super::place::place(draft, track_id, segment)?;
    draft.materials.effects.push(MaterialEffect {
        kind: FILTER.to_owned(),
        effect_id: look.effect_id(),
        name: look.name.to_owned(),
        value: Some(1.0),
        ..MaterialEffect::new(material_id.clone())
    });
    Ok(())
}

/// Set the slider named `key` (such as `temperature` or `light_sensation`)
/// on `segment_id` to `value`, from -1 to 1 (0 to 1 for fade, sharpen and
/// grain). Zero takes the slider off. A new material is named
/// `material_id`; a material another clip shares is left to that clip.
pub fn set_adjust(
    draft: &mut Draft,
    segment_id: &SegmentId,
    material_id: &MaterialId,
    key: &str,
    value: f64,
) -> Result<(), EditError> {
    let key = AdjustKey::from_kind(key).ok_or(EditError::UnknownEffect)?;
    if !value.is_finite() || value < f64::from(key.min()) || value > 1.0 {
        return Err(EditError::EffectStrength);
    }
    let (track_index, segment_index) = super::locate(draft, segment_id)?;
    let track = &draft.tracks[track_index];
    ensure_unlocked(track.attribute)?;
    if matches!(track.kind, TrackType::Audio | TrackType::Effect) {
        return Err(EditError::EffectTarget);
    }
    store_slider(
        draft,
        (track_index, segment_index),
        material_id,
        (key.kind(), key.label()),
        value,
    )
}

/// Set the Retouch skin slider named `key` (such as `skin_smooth`) on video
/// or photo clip `segment_id` to `value`, from 0 to 1. Zero takes the slider off. A
/// new material is named `material_id`; a material another clip shares is
/// left to that clip. Stored as the adjust sliders are.
pub fn set_skin(
    draft: &mut Draft,
    segment_id: &SegmentId,
    material_id: &MaterialId,
    key: &str,
    value: f64,
) -> Result<(), EditError> {
    let key = SkinKey::from_kind(key).ok_or(EditError::UnknownEffect)?;
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(EditError::EffectStrength);
    }
    let (track_index, segment_index) = super::locate(draft, segment_id)?;
    let track = &draft.tracks[track_index];
    ensure_unlocked(track.attribute)?;
    let segment = &track.segments[segment_index];
    let picture = matches!(
        draft.materials.get(segment.material_id.as_str()),
        Some(MaterialRef::Video(_))
    );
    if !picture || matches!(track.kind, TrackType::Audio | TrackType::Effect) {
        return Err(EditError::EffectTarget);
    }
    store_slider(
        draft,
        (track_index, segment_index),
        material_id,
        (key.kind(), key.label()),
        value,
    )
}

/// Store slider `kind`, named `label`, at `value` on the clip at `at`: its
/// own material changed, or taken off at zero; a shared one left to the
/// other clips and a new one named `material_id` made for this clip.
fn store_slider(
    draft: &mut Draft,
    (track_index, segment_index): (usize, usize),
    material_id: &MaterialId,
    (kind, label): (&str, &str),
    value: f64,
) -> Result<(), EditError> {
    let current = draft.tracks[track_index].segments[segment_index]
        .extra_material_refs
        .iter()
        .find(|id| {
            matches!(
                draft.materials.get(id.as_str()),
                Some(MaterialRef::Effect(effect)) if effect.kind == kind
            )
        })
        .cloned();
    if let Some(id) = current {
        let shared = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .filter(|segment| segment.extra_material_refs.contains(&id))
            .count()
            > 1;
        if !shared {
            if value == 0.0 {
                draft.tracks[track_index].segments[segment_index]
                    .extra_material_refs
                    .retain(|other| other != &id);
                draft.materials.effects.retain(|effect| effect.id != id);
            } else if let Some(effect) = draft
                .materials
                .effects
                .iter_mut()
                .find(|effect| effect.id == id)
            {
                effect.value = Some(value);
            }
            return Ok(());
        }
        draft.tracks[track_index].segments[segment_index]
            .extra_material_refs
            .retain(|other| other != &id);
    }
    if value == 0.0 {
        return Ok(());
    }
    if material_id.is_empty() || draft.materials.get(material_id.as_str()).is_some() {
        return Err(EditError::duplicate_material(material_id.as_str()));
    }
    draft.materials.effects.push(MaterialEffect {
        kind: kind.to_owned(),
        name: label.to_owned(),
        value: Some(value),
        ..MaterialEffect::new(material_id.clone())
    });
    draft.tracks[track_index].segments[segment_index]
        .extra_material_refs
        .push(material_id.clone());
    Ok(())
}

#[cfg(test)]
mod tests {
    use cutlass_effects::{AdjustKey, segment_adjust};
    use cutlass_model::{
        Draft, MaterialId, Segment, SegmentId, TimeRange, Track, TrackAttribute, TrackType,
    };

    use super::{add_adjustment, add_filter, set_adjust, set_skin};
    use crate::edit::EditError;

    fn draft() -> Draft {
        let mut draft = Draft::empty("D");
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "m", TimeRange::new(0, 1_000_000)));
        draft
    }

    fn value(draft: &Draft, key: AdjustKey) -> f32 {
        segment_adjust(draft, &draft.tracks[0].segments[0]).get(key)
    }

    #[test]
    fn a_slider_is_added_changed_and_taken_off() {
        let mut draft = draft();
        let a = SegmentId::new("a");
        set_adjust(&mut draft, &a, &MaterialId::new("t"), "temperature", 0.5).unwrap();
        assert_eq!(value(&draft, AdjustKey::Temperature), 0.5);
        set_adjust(&mut draft, &a, &MaterialId::new("u"), "temperature", -0.25).unwrap();
        assert_eq!(value(&draft, AdjustKey::Temperature), -0.25);
        assert_eq!(draft.materials.effects.len(), 1);
        set_adjust(&mut draft, &a, &MaterialId::new("c"), "contrast", 0.1).unwrap();
        set_adjust(&mut draft, &a, &MaterialId::new("v"), "temperature", 0.0).unwrap();
        assert_eq!(value(&draft, AdjustKey::Temperature), 0.0);
        assert_eq!(draft.materials.effects.len(), 1);
        assert_eq!(draft.tracks[0].segments[0].extra_material_refs.len(), 1);
        set_adjust(&mut draft, &a, &MaterialId::new("w"), "exposure", 0.0).unwrap();
        assert_eq!(draft.materials.effects.len(), 1);
    }

    #[test]
    fn an_adjustment_layer_goes_on_an_adjust_row_and_takes_sliders() {
        let mut draft = draft();
        let row = cutlass_model::TrackId::new("look");
        let layer = SegmentId::new("layer");
        add_adjustment(
            &mut draft,
            &row,
            &layer,
            &MaterialId::new("adj"),
            TimeRange::new(0, 500_000),
        )
        .unwrap();
        let track = draft.tracks.iter().find(|track| track.id == row).unwrap();
        assert_eq!(track.kind, TrackType::Adjust);
        assert_eq!(track.segments[0].render_index, 7_000);
        set_adjust(&mut draft, &layer, &MaterialId::new("e"), "exposure", 0.5).unwrap();
        let track = draft.tracks.iter().find(|track| track.id == row).unwrap();
        let read = segment_adjust(&draft, &track.segments[0]);
        assert_eq!(read.get(AdjustKey::Exposure), 0.5);
        let main = draft
            .tracks
            .iter()
            .find(|track| track.kind == TrackType::Video)
            .unwrap()
            .id
            .clone();
        assert!(matches!(
            add_adjustment(
                &mut draft,
                &main,
                &SegmentId::new("again"),
                &MaterialId::new("adj2"),
                TimeRange::new(0, 1),
            ),
            Err(EditError::RowKind {
                row: "video",
                wants: "adjustment"
            })
        ));
        assert!(matches!(
            add_adjustment(
                &mut draft,
                &row,
                &SegmentId::new("again"),
                &MaterialId::new("adj"),
                TimeRange::new(600_000, 1),
            ),
            Err(EditError::DuplicateMaterial { id }) if id.as_str() == "adj"
        ));
    }

    #[test]
    fn a_filter_goes_on_a_filter_row_and_takes_its_own_temperature() {
        let mut draft = draft();
        let row = cutlass_model::TrackId::new("looks");
        let clip = SegmentId::new("warm");
        assert!(matches!(
            add_filter(
                &mut draft,
                &row,
                &clip,
                &MaterialId::new("f"),
                TimeRange::new(0, 1),
                "look/none",
            ),
            Err(EditError::UnknownEffect)
        ));
        add_filter(
            &mut draft,
            &row,
            &clip,
            &MaterialId::new("f"),
            TimeRange::new(0, 500_000),
            "look/warm",
        )
        .unwrap();
        set_adjust(
            &mut draft,
            &clip,
            &MaterialId::new("t"),
            "temperature",
            -0.35,
        )
        .unwrap();
        let track = draft.tracks.iter().find(|track| track.id == row).unwrap();
        assert_eq!(track.kind, TrackType::Filter);
        assert_eq!(track.segments[0].render_index, 10_000);
        let look = cutlass_effects::segment_look(&draft, &track.segments[0]).unwrap();
        assert!(look.adjust.get(AdjustKey::Temperature).abs() < 1e-6);
        assert!(look.adjust.get(AdjustKey::Saturation) > 0.0);
    }

    #[test]
    fn a_shared_slider_is_copied_for_this_clip() {
        let mut draft = draft();
        let mut b = Segment::new("b", "m", TimeRange::new(1_000_000, 1_000_000));
        b.extra_material_refs.push(MaterialId::new("t"));
        draft.tracks[0].segments.push(b);
        let a = SegmentId::new("a");
        set_adjust(&mut draft, &a, &MaterialId::new("t"), "fade", 0.5).unwrap();
        set_adjust(&mut draft, &a, &MaterialId::new("t2"), "fade", 0.75).unwrap();
        assert_eq!(value(&draft, AdjustKey::Fade), 0.75);
        let other = segment_adjust(&draft, &draft.tracks[0].segments[1]);
        assert_eq!(other.get(AdjustKey::Fade), 0.5);
    }

    #[test]
    fn bad_sliders_values_and_clips_are_refused() {
        let mut draft = draft();
        let a = SegmentId::new("a");
        let id = MaterialId::new("x");
        assert!(matches!(
            set_adjust(&mut draft, &a, &id, "glow", 0.5),
            Err(EditError::UnknownEffect)
        ));
        assert!(matches!(
            set_adjust(&mut draft, &a, &id, "fade", -0.5),
            Err(EditError::EffectStrength)
        ));
        assert!(matches!(
            set_adjust(&mut draft, &a, &id, "hue", f64::NAN),
            Err(EditError::EffectStrength)
        ));
        assert!(matches!(
            set_adjust(&mut draft, &a, &MaterialId::new(""), "hue", 0.5),
            Err(EditError::DuplicateMaterial { id }) if id.is_empty()
        ));
        let mut sound = Track::main("s");
        sound.kind = TrackType::Audio;
        sound
            .segments
            .push(Segment::new("s", "m", TimeRange::new(0, 1)));
        draft.tracks.push(sound);
        assert!(matches!(
            set_adjust(&mut draft, &SegmentId::new("s"), &id, "hue", 0.5),
            Err(EditError::EffectTarget)
        ));
        draft.tracks[0].attribute = TrackAttribute(TrackAttribute::LOCK);
        assert!(set_adjust(&mut draft, &a, &id, "hue", 0.5).is_err());
        assert!(draft.materials.effects.is_empty());
    }

    /// The draft's clip showing a movie, or a photo.
    fn movie(kind: &str) -> Draft {
        let mut draft = draft();
        draft.materials.videos.push(cutlass_model::MaterialVideo {
            kind: kind.to_owned(),
            ..cutlass_model::MaterialVideo::new("m")
        });
        draft
    }

    fn skin(draft: &Draft, key: cutlass_effects::SkinKey) -> f32 {
        cutlass_effects::segment_skin(draft, &draft.tracks[0].segments[0]).get(key)
    }

    #[test]
    fn a_skin_slider_is_added_changed_and_taken_off_beside_the_adjust_sliders() {
        use cutlass_effects::SkinKey;
        let mut draft = movie("video");
        let a = SegmentId::new("a");
        set_adjust(&mut draft, &a, &MaterialId::new("t"), "temperature", 0.5).unwrap();
        set_skin(&mut draft, &a, &MaterialId::new("s"), "skin_smooth", 0.6).unwrap();
        assert_eq!(skin(&draft, SkinKey::Smooth), 0.6);
        set_skin(&mut draft, &a, &MaterialId::new("s2"), "skin_smooth", 0.3).unwrap();
        assert_eq!(skin(&draft, SkinKey::Smooth), 0.3);
        set_skin(
            &mut draft,
            &a,
            &MaterialId::new("d"),
            "skin_dark_circles",
            1.0,
        )
        .unwrap();
        assert_eq!(skin(&draft, SkinKey::DarkCircles), 1.0);
        assert_eq!(draft.materials.effects.len(), 3);
        let smooth = draft
            .materials
            .effects
            .iter()
            .find(|effect| effect.kind == "skin_smooth")
            .unwrap();
        assert_eq!(smooth.name, "Smooth");
        // The adjust sliders do not read a skin slider, nor the other way.
        assert_eq!(value(&draft, AdjustKey::Temperature), 0.5);
        set_skin(&mut draft, &a, &MaterialId::new("z"), "skin_smooth", 0.0).unwrap();
        assert_eq!(skin(&draft, SkinKey::Smooth), 0.0);
        assert_eq!(draft.materials.effects.len(), 2);
        assert_eq!(value(&draft, AdjustKey::Temperature), 0.5);
    }

    #[test]
    fn a_shared_skin_slider_is_copied_for_this_clip() {
        let mut draft = movie("video");
        let mut b = Segment::new("b", "m", TimeRange::new(1_000_000, 1_000_000));
        b.extra_material_refs.push(MaterialId::new("s"));
        draft.tracks[0].segments.push(b);
        let a = SegmentId::new("a");
        set_skin(&mut draft, &a, &MaterialId::new("s"), "skin_even", 0.5).unwrap();
        set_skin(&mut draft, &a, &MaterialId::new("s2"), "skin_even", 0.75).unwrap();
        let other = cutlass_effects::segment_skin(&draft, &draft.tracks[0].segments[1]);
        assert_eq!(other.get(cutlass_effects::SkinKey::Even), 0.5);
        assert_eq!(skin(&draft, cutlass_effects::SkinKey::Even), 0.75);
    }

    #[test]
    fn bad_skin_sliders_values_and_clips_are_refused() {
        let mut draft = movie("video");
        let a = SegmentId::new("a");
        let id = MaterialId::new("x");
        assert!(matches!(
            set_skin(&mut draft, &a, &id, "skin_plump", 0.5),
            Err(EditError::UnknownEffect)
        ));
        assert!(matches!(
            set_skin(&mut draft, &a, &id, "temperature", 0.5),
            Err(EditError::UnknownEffect)
        ));
        for bad in [-0.1, 1.5, f64::NAN] {
            assert!(matches!(
                set_skin(&mut draft, &a, &id, "skin_clear", bad),
                Err(EditError::EffectStrength)
            ));
        }
        // A portrait photo is retouched as a movie is.
        let mut photo = movie("photo");
        set_skin(&mut photo, &a, &id, "skin_clear", 0.5).unwrap();
        assert_eq!(skin(&photo, cutlass_effects::SkinKey::Clear), 0.5);
        let mut colour = self::draft();
        assert!(matches!(
            set_skin(&mut colour, &a, &id, "skin_clear", 0.5),
            Err(EditError::EffectTarget)
        ));
        draft.tracks[0].attribute = TrackAttribute(TrackAttribute::LOCK);
        assert!(set_skin(&mut draft, &a, &id, "skin_clear", 0.5).is_err());
        assert!(draft.materials.effects.is_empty());
    }

    #[test]
    fn a_skin_slider_set_through_the_session_undoes() {
        let mut session = crate::session::Session::open(movie("video"));
        let request = crate::request::Request::SetSkin {
            segment_id: "a".into(),
            material_id: "s".into(),
            key: "skin_whiten".into(),
            value: 0.4,
        };
        let revision = session.revision();
        session.apply(revision, &[request]).unwrap();
        assert_eq!(skin(session.draft(), cutlass_effects::SkinKey::Whiten), 0.4);
        session.undo().unwrap();
        assert_eq!(skin(session.draft(), cutlass_effects::SkinKey::Whiten), 0.0);
        session.redo().unwrap();
        assert_eq!(skin(session.draft(), cutlass_effects::SkinKey::Whiten), 0.4);
    }
}
