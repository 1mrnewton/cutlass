//! An effect clip's own controls, as every screen shows and sets them: the
//! value each holds at a moment, keyed or stored, and the request that sets
//! one. Also the moment "Save as preset" reads them at.

use cutlass_effects::Control;
use cutlass_model::{
    Draft, MaterialId, MaterialRef, MaterialVideoEffect, Micros, Segment, SegmentId,
};
use cutlass_session::Request;

use crate::key_here;

fn segment<'a>(draft: &'a Draft, segment_id: &SegmentId) -> Option<&'a Segment> {
    draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == segment_id)
}

fn recipe_of<'a>(
    draft: &'a Draft,
    segment: &Segment,
) -> Option<(&'static cutlass_effects::Recipe, &'a MaterialVideoEffect)> {
    let MaterialRef::VideoEffect(effect) = draft.materials.get(segment.material_id.as_str())?
    else {
        return None;
    };
    Some((cutlass_effects::recipe(&effect.effect_id)?, effect))
}

/// The recipe effect `segment_id`'s own controls, each with the value it
/// holds at `time`, keyed or stored, else its default. `None` when the
/// clip is not a recipe effect; empty when the recipe has no controls.
#[must_use]
pub fn effect_controls(
    draft: &Draft,
    segment_id: &SegmentId,
    time: Micros,
) -> Option<Vec<(Control, f32)>> {
    let segment = segment(draft, segment_id)?;
    let (recipe, effect) = recipe_of(draft, segment)?;
    let stored = cutlass_effects::keyed_controls(
        recipe,
        cutlass_effects::stored_controls(effect),
        segment,
        &draft.keyframe_graph_list,
        time,
    );
    Some(
        recipe
            .controls
            .iter()
            .map(|control| {
                let value = stored
                    .get(&control.id)
                    .map_or(control.default, |value| control.clamp(*value));
                (control.clone(), value)
            })
            .collect(),
    )
}

/// The key name the effect `segment_id`'s control `id` is keyed under,
/// when it can be keyed.
#[must_use]
pub fn effect_control_key(draft: &Draft, segment_id: &SegmentId, id: &str) -> Option<&'static str> {
    let (recipe, _) = recipe_of(draft, segment(draft, segment_id)?)?;
    recipe
        .controls
        .iter()
        .find(|control| control.id == id && control.keyable())
        .map(|control| control.keyframe.as_str())
}

/// The request that sets the effect `segment_id`'s control `id` to
/// `value` at `time`: a key there when the control is keyed, else the
/// stored value, which a split clip's halves take apart under
/// `material_id`. `None` when the clip is not a recipe effect with that
/// control.
#[must_use]
pub fn effect_control_request(
    draft: &Draft,
    segment_id: &SegmentId,
    time: Micros,
    id: &str,
    value: f64,
    material_id: MaterialId,
) -> Option<Request> {
    let (recipe, _) = recipe_of(draft, segment(draft, segment_id)?)?;
    recipe.controls.iter().find(|control| control.id == id)?;
    if let Some(name) = effect_control_key(draft, segment_id, id)
        && let Some(key) = key_here(draft, segment_id, time, &[name], &[value])
    {
        return Some(key);
    }
    Some(Request::SetEffectControl {
        segment_id: segment_id.clone(),
        material_id,
        control: id.to_owned(),
        value,
    })
}

/// Whether the recipe effect `segment_id` runs over its whole clip (Fit
/// to clip), when its recipe has a keyed run that can fit. `None` when the
/// clip is not a recipe effect, or its recipe only holds, jitters or drifts.
#[must_use]
pub fn effect_fit(draft: &Draft, segment_id: &SegmentId) -> Option<bool> {
    let (recipe, effect) = recipe_of(draft, segment(draft, segment_id)?)?;
    recipe.run().map(|_| effect.cutlass_fit)
}

/// The request that turns Fit to clip on or off for the recipe effect
/// `segment_id`, which a split clip's halves take apart under
/// `material_id`. `None` when the effect has no run to fit.
#[must_use]
pub fn effect_fit_request(
    draft: &Draft,
    segment_id: &SegmentId,
    fit: bool,
    material_id: MaterialId,
) -> Option<Request> {
    effect_fit(draft, segment_id)?;
    Some(Request::SetEffectFit {
        segment_id: segment_id.clone(),
        material_id,
        fit,
    })
}

/// `value` of `control`, in the recipe's own terms, as a slider shows it:
/// a part as a percent, a rate with an x, an angle in degrees, a switch as
/// On or Off.
#[must_use]
pub fn control_label(control: &Control, value: f32) -> String {
    use cutlass_effects::ControlUnit;
    let value = f64::from(value);
    match control.unit {
        ControlUnit::Times => format!("{value:.2}x"),
        ControlUnit::Percent => format!("{:.0}%", value * 100.0),
        ControlUnit::Degrees => format!("{value:.0}°"),
        ControlUnit::Plain => format!("{value:.2}"),
        ControlUnit::Colour => colour_hex(value),
        ControlUnit::Switch => if value > 0.5 { "On" } else { "Off" }.to_owned(),
    }
}

/// A colour control's value, `0xRRGGBB` as a whole number, as `#RRGGBB`.
#[must_use]
pub fn colour_hex(value: f64) -> String {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let packed = value
        .round()
        .clamp(0.0, f64::from(cutlass_effects::PACKED_WHITE)) as u32;
    format!("#{packed:06X}")
}

/// `#RRGGBB` (or `RRGGBB`) as a colour control's value; `None` when it is
/// not six hex digits.
#[must_use]
pub fn colour_value(hex: &str) -> Option<f64> {
    let digits = hex.trim();
    let digits = digits.strip_prefix('#').unwrap_or(digits);
    if digits.len() != 6 {
        return None;
    }
    u32::from_str_radix(digits, 16).ok().map(f64::from)
}

/// The moment "Save as preset" reads clip `segment_id`'s effects at: `time`
/// when the clip covers it, else its start.
#[must_use]
pub fn effect_preset_time(draft: &Draft, segment_id: &SegmentId, time: Micros) -> Option<Micros> {
    let range = &segment(draft, segment_id)?.target;
    Some(if range.start.0 <= time.0 && time.0 < range.end().0 {
        time
    } else {
        range.start
    })
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Draft, MaterialId, Micros, SegmentId, TrackId};
    use cutlass_session::{Request, Session};

    use crate::{
        effect_control_request, effect_controls, effect_fit, effect_fit_request, effect_preset_time,
    };

    #[test]
    fn a_colour_control_reads_as_hex_is_set_whole_and_is_never_keyed() {
        let (session, segment_id) = with_effect("recipe/fireworks");
        let draft = session.draft();
        let controls = effect_controls(draft, &segment_id, Micros(1_500_000)).unwrap();
        let (colour, value) = controls
            .iter()
            .find(|(control, _)| control.id == "from")
            .unwrap();
        assert_eq!(colour.unit, cutlass_effects::ControlUnit::Colour);
        assert_eq!(crate::control_label(colour, *value), "#FFD966");
        assert_eq!(crate::colour_value("#ff8000"), Some(f64::from(0xFF8000)));
        assert_eq!(crate::colour_value("ff8000"), Some(f64::from(0xFF8000)));
        assert_eq!(crate::colour_value("#ff80"), None);
        assert_eq!(crate::colour_value("#gg8000"), None);
        assert_eq!(crate::colour_hex(f64::from(0x00_20_40)), "#002040");
        // Never keyed: setting it stores the value.
        assert!(crate::effect_control_key(draft, &segment_id, "from").is_none());
        let request = effect_control_request(
            draft,
            &segment_id,
            Micros(1_500_000),
            "from",
            f64::from(0x00FF00),
            MaterialId::new("m2"),
        )
        .unwrap();
        assert!(
            matches!(request, Request::SetEffectControl { ref control, value, .. } if control == "from" && value == f64::from(0x00FF00)),
            "{request:?}"
        );
    }

    fn with_effect(effect_id: &str) -> (Session, SegmentId) {
        let mut session = Session::open(Draft::empty("D"));
        let segment_id = SegmentId::new("seg-fx");
        session
            .apply(
                session.revision(),
                &[Request::AddEffect {
                    track_id: TrackId::new("track-fx"),
                    segment_id: segment_id.clone(),
                    material_id: MaterialId::new("mat-fx"),
                    start: Micros(1_000_000),
                    duration: Micros(2_000_000),
                    effect_id: effect_id.to_owned(),
                }],
            )
            .unwrap();
        (session, segment_id)
    }

    #[test]
    fn an_effect_shows_its_controls_and_one_is_set_as_one_request() {
        let recipe = cutlass_effects::bundled()
            .iter()
            .find(|recipe| !recipe.controls.is_empty())
            .unwrap();
        let (mut session, clip) = with_effect(&recipe.effect_id());
        let controls = effect_controls(session.draft(), &clip, Micros(1_500_000)).unwrap();
        assert_eq!(controls.len(), recipe.controls.len());
        let (control, value) = &controls[0];
        assert_eq!(*value, control.default);

        let wanted = f64::from(control.min + (control.max - control.min) / 3.0);
        let request = effect_control_request(
            session.draft(),
            &clip,
            Micros(1_500_000),
            &control.id,
            wanted,
            MaterialId::new("mat-fx-2"),
        )
        .unwrap();
        assert!(matches!(request, Request::SetEffectControl { .. }));
        session.apply(session.revision(), &[request]).unwrap();
        let controls = effect_controls(session.draft(), &clip, Micros(1_500_000)).unwrap();
        assert!((f64::from(controls[0].1) - wanted).abs() < 1e-4);

        assert!(
            effect_control_request(
                session.draft(),
                &clip,
                Micros(0),
                "no_such_control",
                1.0,
                MaterialId::new("mat-fx-3"),
            )
            .is_none()
        );
    }

    #[test]
    fn an_in_effect_offers_fit_to_clip_and_a_held_one_does_not() {
        let (mut session, clip) = with_effect("recipe/blur-in");
        assert_eq!(effect_fit(session.draft(), &clip), Some(false));
        let request =
            effect_fit_request(session.draft(), &clip, true, MaterialId::new("mat-fx-2")).unwrap();
        session.apply(session.revision(), &[request]).unwrap();
        assert_eq!(effect_fit(session.draft(), &clip), Some(true));
        let (held, clip) = with_effect("recipe/golden-hour");
        assert_eq!(effect_fit(held.draft(), &clip), None);
        assert!(effect_fit_request(held.draft(), &clip, true, MaterialId::new("x")).is_none());
    }

    #[test]
    fn a_preset_is_read_at_the_playhead_on_the_clip_else_at_its_start() {
        let recipe = &cutlass_effects::bundled()[0];
        let (session, clip) = with_effect(&recipe.effect_id());
        let draft = session.draft();
        assert_eq!(
            effect_preset_time(draft, &clip, Micros(2_000_000)),
            Some(Micros(2_000_000))
        );
        assert_eq!(
            effect_preset_time(draft, &clip, Micros(5_000_000)),
            Some(Micros(1_000_000))
        );
        assert_eq!(
            effect_preset_time(draft, &SegmentId::new("gone"), Micros(0)),
            None
        );
    }
}
