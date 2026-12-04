//! A clip's colour correction: sliders measured from its picture, kept on
//! an effect material of type `color_correction` and played at an
//! intensity (see `cutlass_effects::correction`).

use std::collections::BTreeMap;

use cutlass_effects::{AdjustKey, COLOR_CORRECTION};
use cutlass_model::{Draft, MaterialEffect, MaterialId, MaterialRef, SegmentId, TrackType};
use serde_json::{Map, Value};

use super::{EditError, ensure_unlocked};

/// Correct `segment_id`'s colour: `measured` holds the sliders by name, at
/// full intensity, and `None` keeps what the clip measured before. The
/// correction plays at `intensity`, from 0 to 1; 0 takes it off. It is
/// stored again as `material_id`, so one another clip shares stays.
pub fn set_color_correction(
    draft: &mut Draft,
    segment_id: &SegmentId,
    material_id: &MaterialId,
    measured: Option<&BTreeMap<String, f64>>,
    intensity: f64,
) -> Result<(), EditError> {
    if !(0.0..=1.0).contains(&intensity) {
        return Err(EditError::EffectStrength);
    }
    let params = match measured {
        Some(measured) => {
            let mut params = Map::new();
            for (name, value) in measured {
                let key = AdjustKey::from_kind(name).ok_or(EditError::UnknownEffect)?;
                if !value.is_finite() || *value < f64::from(key.min()) || *value > 1.0 {
                    return Err(EditError::EffectStrength);
                }
                params.insert(name.clone(), Value::from(*value));
            }
            Some(Value::Object(params))
        }
        None => None,
    };
    let (track_index, segment_index) = super::locate(draft, segment_id)?;
    let track = &draft.tracks[track_index];
    ensure_unlocked(track.attribute)?;
    if matches!(track.kind, TrackType::Audio | TrackType::Effect) {
        return Err(EditError::EffectTarget);
    }
    let kept = draft.tracks[track_index].segments[segment_index]
        .extra_material_refs
        .iter()
        .find_map(|id| match draft.materials.get(id.as_str()) {
            Some(MaterialRef::Effect(effect)) if effect.kind == COLOR_CORRECTION => {
                Some(effect.clone())
            }
            _ => None,
        });
    let params = match (params, &kept) {
        (Some(params), _) => params,
        (None, Some(kept)) => kept.adjust_params.clone().unwrap_or_default(),
        (None, None) if intensity == 0.0 => return Ok(()),
        (None, None) => return Err(EditError::UnknownEffect),
    };
    if let Some(kept) = &kept {
        let id = kept.id.clone();
        draft.tracks[track_index].segments[segment_index]
            .extra_material_refs
            .retain(|other| other != &id);
        let listed = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .any(|segment| segment.extra_material_refs.contains(&id));
        if !listed {
            draft.materials.effects.retain(|effect| effect.id != id);
        }
    }
    if intensity == 0.0 {
        return Ok(());
    }
    if material_id.is_empty() || draft.materials.get(material_id.as_str()).is_some() {
        return Err(EditError::duplicate_material(material_id.as_str()));
    }
    draft.materials.effects.push(MaterialEffect {
        kind: COLOR_CORRECTION.to_owned(),
        name: "Color correction".to_owned(),
        value: Some(intensity),
        adjust_params: Some(params),
        ..MaterialEffect::new(material_id.clone())
    });
    draft.tracks[track_index].segments[segment_index]
        .extra_material_refs
        .push(material_id.clone());
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use cutlass_effects::{AdjustKey, segment_colour, segment_correction};
    use cutlass_model::{Draft, MaterialId, Segment, SegmentId, TimeRange};

    use super::set_color_correction;
    use crate::edit::EditError;

    #[test]
    fn a_correction_is_measured_turned_down_and_taken_off() {
        let mut draft = Draft::empty("D");
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "m", TimeRange::new(0, 1_000_000)));
        let a = SegmentId::new("a");
        let id = MaterialId::new;
        assert_eq!(
            set_color_correction(&mut draft, &a, &id("c0"), None, 0.5),
            Err(EditError::UnknownEffect)
        );
        let measured = BTreeMap::from([
            ("exposure".to_owned(), 0.4),
            ("temperature".to_owned(), -0.2),
        ]);
        set_color_correction(&mut draft, &a, &id("c1"), Some(&measured), 0.8).unwrap();
        let segment = &draft.tracks[0].segments[0];
        let played = segment_colour(&draft, segment).adjust;
        assert!((played.get(AdjustKey::Exposure) - 0.32).abs() < 1e-6);
        set_color_correction(&mut draft, &a, &id("c2"), None, 0.5).unwrap();
        let segment = &draft.tracks[0].segments[0];
        let correction = segment_correction(&draft, segment).unwrap();
        assert!((correction.intensity - 0.5).abs() < 1e-6);
        assert!((correction.adjust.get(AdjustKey::Temperature) + 0.2).abs() < 1e-6);
        assert_eq!(draft.materials.effects.len(), 1);
        let wrong = BTreeMap::from([("loudness".to_owned(), 0.1)]);
        assert!(set_color_correction(&mut draft, &a, &id("c3"), Some(&wrong), 0.5).is_err());
        assert!(set_color_correction(&mut draft, &a, &id("c3"), None, 1.5).is_err());
        set_color_correction(&mut draft, &a, &id("c3"), None, 0.0).unwrap();
        assert!(draft.materials.effects.is_empty());
        assert!(draft.tracks[0].segments[0].extra_material_refs.is_empty());
    }
}
