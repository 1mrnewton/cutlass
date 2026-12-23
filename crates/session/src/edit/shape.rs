//! Shapes: placing one from the library, and its size, fill, stroke,
//! corners and shadow.
//!
//! A shape lives on a sticker row, as in the reference. Its size is the
//! outline's own size, so a resize rewrites the points; the clip's scale is
//! a separate thing that stays. Fill opacity is `global_alpha`, stroke
//! opacity `border_alpha`, and shadow opacity `shadow_alpha`.

use cutlass_model::{
    Draft, MaterialId, MaterialShape, SHAPE_SIZE, Segment, SegmentId, ShapeKind, ShapePoint,
    StrokeCap, StrokeJoin, TimeRange, TrackId, TrackType,
};

use super::{EditError, ensure_unlocked, locate};

/// The widest or tallest a shape can be, in canvas pixels.
const MAX_SIZE: f64 = cutlass_model::MAX_SHAPE_SIZE;
/// The widest a stroke can be, in canvas pixels.
const MAX_STROKE: f64 = cutlass_model::MAX_SHAPE_STROKE;
/// The farthest a shadow can fall, in canvas pixels.
const MAX_SHADOW_DISTANCE: f64 = cutlass_model::MAX_SHAPE_SHADOW_DISTANCE;
/// Solid, dashed and dotted.
const STROKE_STYLES: i32 = 3;

/// The most points a drawn path can have.
const MAX_POINTS: usize = 1_024;

/// Put a new `kind` shape over `target` on `track_id`, a sticker row made
/// when it is missing.
pub fn add_shape(
    draft: &mut Draft,
    track_id: &TrackId,
    segment_id: &SegmentId,
    material_id: &MaterialId,
    target: TimeRange,
    kind: ShapeKind,
) -> Result<(), EditError> {
    let shape = MaterialShape::preset(material_id.clone(), kind, SHAPE_SIZE, SHAPE_SIZE);
    put_shape(draft, track_id, segment_id, target, shape, [0.0, 0.0])
}

/// Put a shape drawn with the pen through `points` over `target` on
/// `track_id`, its clip where the drawing was. `ids` is the new segment's
/// and the new material's.
pub fn draw_shape(
    draft: &mut Draft,
    track_id: &TrackId,
    ids: [&str; 2],
    target: TimeRange,
    points: &[ShapePoint],
    closed: bool,
) -> Result<(), EditError> {
    let finite = |pair: [f64; 2]| pair.iter().all(|value| value.is_finite());
    let fits = |pair: [f64; 2]| pair.iter().all(|value| value.abs() <= MAX_SIZE);
    if points.len() < 2
        || points.len() > MAX_POINTS
        || !points.iter().all(|point| {
            [point.at, point.handle_in, point.handle_out]
                .into_iter()
                .all(|pair| finite(pair) && fits(pair))
                && (0.0..=MAX_SIZE).contains(&point.round)
        })
    {
        return Err(EditError::ShapeStyle);
    }
    let (shape, middle) = MaterialShape::drawn(MaterialId::new(ids[1]), points, closed);
    let (width, height) = shape.size();
    // A path that never leaves one spot draws nothing.
    if width.max(height) < 1.0 || width > MAX_SIZE || height > MAX_SIZE {
        return Err(EditError::ShapeStyle);
    }
    let half = |side: i32| {
        if side > 0 { f64::from(side) / 2.0 } else { 1.0 }
    };
    let at = [
        middle[0] / half(draft.canvas_config.width),
        middle[1] / half(draft.canvas_config.height),
    ];
    put_shape(draft, track_id, &SegmentId::new(ids[0]), target, shape, at)
}

/// Place `shape` on a sticker row, made when it is missing, its clip moved
/// to `at` (fractions of half the canvas, y up).
fn put_shape(
    draft: &mut Draft,
    track_id: &TrackId,
    segment_id: &SegmentId,
    target: TimeRange,
    shape: MaterialShape,
    at: [f64; 2],
) -> Result<(), EditError> {
    if shape.id.is_empty() || draft.materials.get(shape.id.as_str()).is_some() {
        return Err(EditError::duplicate_material(shape.id.as_str()));
    }
    if let Some(track) = draft.tracks.iter().find(|track| &track.id == track_id) {
        if !matches!(track.kind, TrackType::Sticker) {
            return Err(super::track::wrong_row(&track.kind, &TrackType::Sticker));
        }
        ensure_unlocked(track.attribute)?;
    } else {
        super::track::insert_track(draft, track_id, &TrackType::Sticker)?;
    }
    let mut segment = Segment::new(segment_id.clone(), shape.id.clone(), target);
    segment.render_index = TrackType::Sticker.render_floor().unwrap_or(0);
    segment.clip.transform.x = at[0];
    segment.clip.transform.y = at[1];
    super::place::place(draft, track_id, segment)?;
    draft.materials.shapes.push(shape);
    Ok(())
}

/// Make the shape `width` by `height` canvas pixels. A line keeps no
/// height.
pub fn set_shape_size(
    draft: &mut Draft,
    segment_id: &SegmentId,
    width: f64,
    height: f64,
) -> Result<(), EditError> {
    let index = own_shape(draft, segment_id)?;
    let shape = &mut draft.materials.shapes[index];
    let line = shape.is_straight();
    let height = if line { 0.0 } else { height };
    let fits = |value: f64| (1.0..=MAX_SIZE).contains(&value);
    if !fits(width) || !(fits(height) || line) {
        return Err(EditError::ShapeStyle);
    }
    shape.resize(width, height);
    Ok(())
}

/// Fill the shape with `color` at `opacity`; an empty color takes the fill
/// off, with the keys on its color, as they would go on drawing it.
pub fn set_shape_fill(
    draft: &mut Draft,
    segment_id: &SegmentId,
    color: &str,
    opacity: f64,
) -> Result<(), EditError> {
    let index = own_shape(draft, segment_id)?;
    let color = shape_color(color)?;
    if !(0.0..=1.0).contains(&opacity) {
        return Err(EditError::ShapeStyle);
    }
    let shape = &mut draft.materials.shapes[index];
    shape.color = color.to_owned();
    shape.global_alpha = opacity;
    if color.is_empty() {
        super::keyframe::drop_keys(draft, segment_id, &cutlass_model::SHAPE_FILL_COLOR_KEYS)?;
    }
    Ok(())
}

/// Run the fill from its colour to `gradient`'s end, or make it flat with
/// `None`. The end must be a colour and the angle a number.
pub fn set_shape_gradient(
    draft: &mut Draft,
    segment_id: &SegmentId,
    gradient: Option<&cutlass_model::ShapeGradient>,
) -> Result<(), EditError> {
    let index = own_shape(draft, segment_id)?;
    let gradient = match gradient {
        Some(gradient) => {
            let end = shape_color(&gradient.end)?;
            let stops = &gradient.stops;
            let stops_read = stops.iter().all(|stop| {
                (0.0..=1.0).contains(&stop.at)
                    && shape_color(&stop.color).is_ok_and(|color| !color.is_empty())
            });
            let ends_read = if stops.is_empty() {
                !end.is_empty()
            } else {
                (2..=cutlass_model::MAX_GRADIENT_STOPS).contains(&stops.len()) && stops_read
            };
            if !ends_read || !gradient.angle.is_finite() {
                return Err(EditError::ShapeStyle);
            }
            let mut stops = stops.clone();
            for stop in &mut stops {
                stop.color = stop.color.trim().to_owned();
            }
            stops.sort_by(|a, b| a.at.total_cmp(&b.at));
            Some(cutlass_model::ShapeGradient {
                radial: gradient.radial,
                end: end.to_owned(),
                angle: gradient.angle.rem_euclid(360.0),
                stops,
                rest: gradient.rest.clone(),
            })
        }
        None => None,
    };
    draft.materials.shapes[index].fill_gradient = gradient;
    Ok(())
}

/// Stroke the outline: `amount` is the width and the opacity. A width of 0
/// takes the stroke off and keeps the color.
pub fn set_shape_stroke(
    draft: &mut Draft,
    segment_id: &SegmentId,
    color: &str,
    amount: [f64; 2],
    style: i32,
) -> Result<(), EditError> {
    let index = own_shape(draft, segment_id)?;
    let color = shape_color(color)?;
    let [width, opacity] = amount;
    if !(0.0..=MAX_STROKE).contains(&width)
        || !(0.0..=1.0).contains(&opacity)
        || !(0..STROKE_STYLES).contains(&style)
    {
        return Err(EditError::ShapeStyle);
    }
    let shape = &mut draft.materials.shapes[index];
    if !color.is_empty() {
        shape.border_color = color.to_owned();
    }
    shape.border_width = width;
    shape.border_alpha = opacity;
    shape.border_line_style = style;
    Ok(())
}

/// Glow round the outside of the shape in `color`, its outline blurred
/// `radius` canvas pixels, at `opacity`; a radius or an opacity of 0 takes
/// the glow off.
pub fn set_shape_glow(
    draft: &mut Draft,
    segment_id: &SegmentId,
    color: &str,
    radius: f64,
    opacity: f64,
) -> Result<(), EditError> {
    let index = own_shape(draft, segment_id)?;
    let color = shape_color(color)?;
    if !(0.0..=cutlass_model::MAX_SHAPE_SOFTNESS).contains(&radius)
        || !(0.0..=1.0).contains(&opacity)
    {
        return Err(EditError::ShapeStyle);
    }
    let shape = &mut draft.materials.shapes[index];
    if radius == 0.0 || opacity == 0.0 {
        shape.glow = None;
        return Ok(());
    }
    let kept = shape.glow.take().unwrap_or_default();
    let color = if color.is_empty() {
        if kept.color.is_empty() {
            "#ffffff".to_owned()
        } else {
            kept.color.clone()
        }
    } else {
        color.to_owned()
    };
    shape.glow = Some(cutlass_model::ShapeGlow {
        color,
        radius,
        opacity,
        ..kept
    });
    Ok(())
}

/// Draw the stroke with `cap` ends and `join` corners. The flat end and
/// the pointed corner, which a shape has by default, are stored as none.
pub fn set_shape_stroke_ends(
    draft: &mut Draft,
    segment_id: &SegmentId,
    cap: StrokeCap,
    join: StrokeJoin,
) -> Result<(), EditError> {
    let index = own_shape(draft, segment_id)?;
    let shape = &mut draft.materials.shapes[index];
    shape.stroke_cap = (cap != StrokeCap::default()).then_some(cap);
    shape.stroke_join = (join != StrokeJoin::default()).then_some(join);
    Ok(())
}

/// Round the corners by `radius`: one value for all, or one per corner.
pub fn set_shape_corners(
    draft: &mut Draft,
    segment_id: &SegmentId,
    radius: &[f64],
) -> Result<(), EditError> {
    let index = own_shape(draft, segment_id)?;
    let shape = &mut draft.materials.shapes[index];
    let corners = shape.custom_points.len() / 2;
    let (width, height) = shape.size();
    // A corner can round no further than half the shorter side.
    let most = (width.min(height) / 2.0).max(0.0);
    let valid = |value: &f64| value.is_finite() && (0.0..=most.max(MAX_SIZE)).contains(value);
    let radius = match radius {
        [one] if valid(one) => vec![one.min(most); corners],
        many if many.len() == corners && many.iter().all(valid) => {
            many.iter().map(|value| value.min(most)).collect()
        }
        _ => return Err(EditError::ShapeStyle),
    };
    shape.roundness = radius;
    Ok(())
}

/// Cast a shadow: `amount` is the distance, the angle in degrees, and the
/// opacity. An opacity of 0 takes the shadow off.
pub fn set_shape_shadow(
    draft: &mut Draft,
    segment_id: &SegmentId,
    color: &str,
    amount: [f64; 3],
) -> Result<(), EditError> {
    let index = own_shape(draft, segment_id)?;
    let color = shape_color(color)?;
    let [distance, angle, opacity] = amount;
    if !(0.0..=MAX_SHADOW_DISTANCE).contains(&distance)
        || !angle.is_finite()
        || !(0.0..=1.0).contains(&opacity)
    {
        return Err(EditError::ShapeStyle);
    }
    let shape = &mut draft.materials.shapes[index];
    if !color.is_empty() {
        shape.shadow_color = color.to_owned();
    }
    shape.shadow_distance = distance;
    shape.shadow_angle = angle;
    shape.shadow_alpha = opacity;
    Ok(())
}

/// Fade the edge out over `softness` canvas pixels; 0 makes it hard.
pub fn set_shape_softness(
    draft: &mut Draft,
    segment_id: &SegmentId,
    softness: f64,
) -> Result<(), EditError> {
    let index = own_shape(draft, segment_id)?;
    if !(0.0..=cutlass_model::MAX_SHAPE_SOFTNESS).contains(&softness) {
        return Err(EditError::ShapeStyle);
    }
    draft.materials.shapes[index].softness = softness;
    Ok(())
}

/// Blur what is drawn behind the shape, inside its outline: 0 for none, 1
/// as the Frosted effect blurs. A line stores it and has no inside to
/// frost.
pub fn set_shape_frost(
    draft: &mut Draft,
    segment_id: &SegmentId,
    frost: f64,
) -> Result<(), EditError> {
    let index = own_shape(draft, segment_id)?;
    if !(0.0..=cutlass_model::MAX_SHAPE_FROST).contains(&frost) {
        return Err(EditError::ShapeStyle);
    }
    draft.materials.shapes[index].frost = frost;
    Ok(())
}

/// Make the shape a pane of curved glass with `glass`'s amounts, keeping
/// any fields a later version wrote on the glass it had. `bend`, `shine`
/// and `split` all 0 take the glass off; `light` is kept within one turn.
pub fn set_shape_glass(
    draft: &mut Draft,
    segment_id: &SegmentId,
    glass: &cutlass_model::ShapeGlass,
) -> Result<(), EditError> {
    let index = own_shape(draft, segment_id)?;
    let share = 0.0..=1.0;
    if ![glass.edge, glass.bend, glass.shine, glass.split]
        .iter()
        .all(|amount| share.contains(amount))
        || !glass.light.is_finite()
    {
        return Err(EditError::ShapeStyle);
    }
    let shape = &mut draft.materials.shapes[index];
    if glass.bend == 0.0 && glass.shine == 0.0 && glass.split == 0.0 {
        shape.glass = None;
        return Ok(());
    }
    let kept = shape.glass.take().map(|kept| kept.rest).unwrap_or_default();
    shape.glass = Some(cutlass_model::ShapeGlass {
        light: glass.light.rem_euclid(360.0),
        rest: kept,
        ..glass.clone()
    });
    Ok(())
}

/// Draw only the part of the stroke from `start` to `end` of the outline,
/// each 0 to 1, moved along by `offset` outline lengths. A trim that cuts
/// nothing is stored as none.
pub fn set_shape_trim(
    draft: &mut Draft,
    segment_id: &SegmentId,
    start: f64,
    end: f64,
    offset: f64,
) -> Result<(), EditError> {
    let index = own_shape(draft, segment_id)?;
    if !(0.0..=1.0).contains(&start) || !(0.0..=1.0).contains(&end) || !offset.is_finite() {
        return Err(EditError::ShapeStyle);
    }
    let trim = cutlass_model::ShapeTrim { start, end, offset };
    draft.materials.shapes[index].trim = (!trim.is_whole()).then_some(trim);
    Ok(())
}

/// A `#rrggbb` or `#rrggbbaa` color, or nothing.
fn shape_color(color: &str) -> Result<&str, EditError> {
    let color = color.trim();
    let body = color.strip_prefix('#').unwrap_or(color);
    if color.is_empty()
        || ((body.len() == 6 || body.len() == 8) && body.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        Ok(color)
    } else {
        Err(EditError::ShapeStyle)
    }
}

/// The index of the segment's own shape material, copied first when
/// another segment shares it.
fn own_shape(draft: &mut Draft, segment_id: &SegmentId) -> Result<usize, EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let shared = draft.tracks[track_index].segments[segment_index]
        .material_id
        .clone();
    if shared.is_empty() {
        return Err(EditError::MissingMaterial);
    }
    if !draft
        .materials
        .shapes
        .iter()
        .any(|shape| shape.id == shared)
    {
        return Err(if draft.materials.get(shared.as_str()).is_some() {
            EditError::NotShape
        } else {
            EditError::MissingMaterial
        });
    }
    let id = super::own::own(draft, track_index, segment_index, &shared)?;
    draft
        .materials
        .shapes
        .iter()
        .position(|shape| shape.id == id)
        .ok_or(EditError::MissingMaterial)
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        Draft, MaterialId, Micros, SHAPE_FILL, SegmentId, ShapeKind, ShapePoint, TimeRange, TrackId,
    };

    use super::*;

    fn placed(kind: ShapeKind) -> Draft {
        let mut draft = Draft::empty("d");
        add_shape(
            &mut draft,
            &TrackId::new("row"),
            &SegmentId::new("seg"),
            &MaterialId::new("mat"),
            TimeRange::new(0, 3_000_000),
            kind,
        )
        .unwrap();
        draft
    }

    #[test]
    fn a_drawn_path_sits_where_it_was_drawn() {
        let mut draft = Draft::empty("d");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        let corner = |x: f64, y: f64| ShapePoint {
            at: [x, y],
            round: 5.0,
            ..ShapePoint::default()
        };
        let points = [
            corner(480.0, 270.0),
            corner(960.0, 270.0),
            corner(960.0, 0.0),
        ];
        draw_shape(
            &mut draft,
            &TrackId::new("row"),
            ["seg", "mat"],
            TimeRange::new(0, 3_000_000),
            &points,
            true,
        )
        .unwrap();
        let shape = &draft.materials.shapes[0];
        assert_eq!(shape.size(), (480.0, 270.0));
        // Each corner keeps its rounding.
        assert_eq!(shape.roundness, vec![5.0; 3]);
        let segment = &draft.tracks[0].segments[0];
        assert_eq!(draft.tracks[0].kind, TrackType::Sticker);
        assert_eq!(segment.clip.transform.x, 0.75);
        assert_eq!(segment.clip.transform.y, 0.25);

        let one = [corner(10.0, 10.0), corner(10.0, 10.0)];
        let refused = draw_shape(
            &mut draft,
            &TrackId::new("row"),
            ["seg2", "mat2"],
            TimeRange::new(3_000_000, 1_000_000),
            &one,
            false,
        );
        assert_eq!(refused, Err(EditError::ShapeStyle));
        // A rounding that is not a distance is refused, and nothing lands.
        let before = draft.clone();
        for round in [-1.0, f64::NAN, f64::INFINITY] {
            let bad = [
                corner(0.0, 0.0),
                ShapePoint {
                    round,
                    ..corner(50.0, 0.0)
                },
                corner(50.0, 50.0),
            ];
            let refused = draw_shape(
                &mut draft,
                &TrackId::new("row"),
                ["seg3", "mat3"],
                TimeRange::new(3_000_000, 1_000_000),
                &bad,
                false,
            );
            assert_eq!(refused, Err(EditError::ShapeStyle));
        }
        assert_eq!(draft, before);
    }

    #[test]
    fn stroke_ends_and_corners_are_stored_and_the_defaults_leave_none() {
        let mut session = crate::Session::open(placed(ShapeKind::Line));
        let ends = |cap, join| crate::Request::SetShapeStrokeEnds {
            segment_id: "seg".into(),
            cap,
            join,
        };
        session
            .apply(0, &[ends(StrokeCap::Round, StrokeJoin::Bevel)])
            .unwrap();
        let shape = &session.draft().materials.shapes[0];
        assert_eq!(shape.stroke_cap, Some(StrokeCap::Round));
        assert_eq!(shape.stroke_join, Some(StrokeJoin::Bevel));
        session
            .apply(1, &[ends(StrokeCap::Butt, StrokeJoin::Miter)])
            .unwrap();
        let shape = &session.draft().materials.shapes[0];
        assert_eq!((shape.stroke_cap, shape.stroke_join), (None, None));
        // Undone in one step, back to round and bevel.
        session.undo().unwrap();
        assert_eq!(
            session.draft().materials.shapes[0].stroke_cap,
            Some(StrokeCap::Round)
        );
        // A clip that is not a shape is refused and the draft stays.
        let before = session.draft().clone();
        let refused = session.apply(
            session.revision(),
            &[crate::Request::SetShapeStrokeEnds {
                segment_id: "missing".into(),
                cap: StrokeCap::Square,
                join: StrokeJoin::Round,
            }],
        );
        assert!(refused.is_err());
        assert_eq!(session.draft(), &before);
        // From the assistant's JSON.
        let request: crate::Request = serde_json::from_str(
            r#"{"op":"set_shape_stroke_ends","segment_id":"seg","cap":"square","join":"round"}"#,
        )
        .unwrap();
        assert_eq!(request, ends(StrokeCap::Square, StrokeJoin::Round));
    }

    #[test]
    fn a_glow_is_stored_in_range_and_none_takes_it_off() {
        let mut draft = placed(ShapeKind::Circle);
        let seg = SegmentId::new("seg");
        set_shape_glow(&mut draft, &seg, "#ffcc00", 40.0, 0.8).unwrap();
        let glow = draft.materials.shapes[0].glow.clone().unwrap();
        assert_eq!(
            (glow.color.as_str(), glow.radius, glow.opacity),
            ("#ffcc00", 40.0, 0.8)
        );
        // An empty colour keeps the one it has.
        set_shape_glow(&mut draft, &seg, "", 60.0, 1.0).unwrap();
        assert_eq!(
            draft.materials.shapes[0].glow.as_ref().unwrap().color,
            "#ffcc00"
        );
        let before = draft.clone();
        for (color, radius, opacity) in [
            ("#ffcc00", -1.0, 1.0),
            ("#ffcc00", 2_049.0, 1.0),
            ("#ffcc00", f64::NAN, 1.0),
            ("#ffcc00", 10.0, 1.5),
            ("yellow", 10.0, 1.0),
        ] {
            assert_eq!(
                set_shape_glow(&mut draft, &seg, color, radius, opacity),
                Err(EditError::ShapeStyle)
            );
        }
        assert_eq!(draft, before);
        set_shape_glow(&mut draft, &seg, "", 60.0, 0.0).unwrap();
        assert_eq!(draft.materials.shapes[0].glow, None);
    }

    #[test]
    fn a_gradient_is_stored_with_its_angle_in_a_turn_and_none_makes_it_flat() {
        let mut draft = placed(ShapeKind::Rectangle);
        let seg = SegmentId::new("seg");
        let gradient = cutlass_model::ShapeGradient {
            radial: false,
            end: "#FF0000".to_owned(),
            angle: -90.0,
            ..cutlass_model::ShapeGradient::default()
        };
        set_shape_gradient(&mut draft, &seg, Some(&gradient)).unwrap();
        let stored = draft.materials.shapes[0].fill_gradient.clone().unwrap();
        assert!((stored.angle - 270.0).abs() < f64::EPSILON);
        assert!(!stored.end.is_empty());
        for wrong in [
            cutlass_model::ShapeGradient {
                end: String::new(),
                ..gradient.clone()
            },
            cutlass_model::ShapeGradient {
                angle: f64::NAN,
                ..gradient.clone()
            },
        ] {
            assert!(set_shape_gradient(&mut draft, &seg, Some(&wrong)).is_err());
        }
        assert!(draft.materials.shapes[0].fill_gradient.is_some());
        set_shape_gradient(&mut draft, &seg, None).unwrap();
        assert_eq!(draft.materials.shapes[0].fill_gradient, None);
    }

    #[test]
    fn gradient_stops_are_stored_in_order_and_a_bad_stop_leaves_the_fill() {
        let mut draft = placed(ShapeKind::Rectangle);
        let seg = SegmentId::new("seg");
        let stop = |at: f64, color: &str| cutlass_model::GradientStop {
            at,
            color: color.to_owned(),
            ..cutlass_model::GradientStop::default()
        };
        // A vignette: no end colour needed, stops given out of order.
        let vignette = cutlass_model::ShapeGradient {
            radial: true,
            stops: vec![stop(1.0, "#000000cc"), stop(0.0, " #00000000")],
            ..cutlass_model::ShapeGradient::default()
        };
        set_shape_gradient(&mut draft, &seg, Some(&vignette)).unwrap();
        let stored = draft.materials.shapes[0].fill_gradient.clone().unwrap();
        assert_eq!(
            stored.stops,
            vec![stop(0.0, "#00000000"), stop(1.0, "#000000cc")]
        );
        let before = draft.clone();
        let many = vec![stop(0.5, "#ffffff"); cutlass_model::MAX_GRADIENT_STOPS + 1];
        for stops in [
            vec![stop(0.0, "#ffffff")],
            vec![stop(0.0, "#ffffff"), stop(1.5, "#000000")],
            vec![stop(0.0, "#ffffff"), stop(f64::NAN, "#000000")],
            vec![stop(0.0, "#ffffff"), stop(1.0, "")],
            vec![stop(0.0, "#ffffff"), stop(1.0, "black")],
            many,
        ] {
            let wrong = cutlass_model::ShapeGradient {
                stops,
                ..vignette.clone()
            };
            assert_eq!(
                set_shape_gradient(&mut draft, &seg, Some(&wrong)),
                Err(EditError::ShapeStyle)
            );
        }
        assert_eq!(draft, before);
    }

    #[test]
    fn a_trim_is_stored_in_range_and_the_whole_stroke_is_stored_as_none() {
        let mut draft = placed(ShapeKind::Line);
        let seg = SegmentId::new("seg");
        set_shape_trim(&mut draft, &seg, 0.25, 0.75, 1.5).unwrap();
        assert_eq!(
            draft.materials.shapes[0].trim,
            Some(cutlass_model::ShapeTrim {
                start: 0.25,
                end: 0.75,
                offset: 1.5
            })
        );
        for [start, end, offset] in [
            [-0.1, 1.0, 0.0],
            [0.0, 1.1, 0.0],
            [f64::NAN, 1.0, 0.0],
            [0.0, 1.0, f64::INFINITY],
        ] {
            assert_eq!(
                set_shape_trim(&mut draft, &seg, start, end, offset),
                Err(EditError::ShapeStyle)
            );
        }
        assert!(draft.materials.shapes[0].trim.is_some());
        set_shape_trim(&mut draft, &seg, 0.0, 1.0, 0.3).unwrap();
        assert_eq!(draft.materials.shapes[0].trim, None);
    }

    #[test]
    fn glass_is_stored_in_range_keeps_later_fields_and_all_zero_takes_it_off() {
        let mut draft = placed(ShapeKind::Rectangle);
        let seg = SegmentId::new("seg");
        let glass = cutlass_model::ShapeGlass {
            bend: 0.8,
            light: -90.0,
            ..cutlass_model::ShapeGlass::default()
        };
        set_shape_glass(&mut draft, &seg, &glass).unwrap();
        let stored = draft.materials.shapes[0].glass.clone().unwrap();
        assert!((stored.bend - 0.8).abs() < f64::EPSILON);
        assert!((stored.light - 270.0).abs() < f64::EPSILON);
        draft.materials.shapes[0]
            .glass
            .as_mut()
            .unwrap()
            .rest
            .insert("later".to_owned(), serde_json::json!(1));
        set_shape_glass(&mut draft, &seg, &cutlass_model::ShapeGlass::default()).unwrap();
        let stored = draft.materials.shapes[0].glass.clone().unwrap();
        assert_eq!(stored.rest["later"], 1);
        assert!((stored.bend - cutlass_model::SHAPE_GLASS.1).abs() < f64::EPSILON);
        for wrong in [
            cutlass_model::ShapeGlass {
                edge: 1.1,
                ..cutlass_model::ShapeGlass::default()
            },
            cutlass_model::ShapeGlass {
                bend: -0.1,
                ..cutlass_model::ShapeGlass::default()
            },
            cutlass_model::ShapeGlass {
                split: f64::NAN,
                ..cutlass_model::ShapeGlass::default()
            },
            cutlass_model::ShapeGlass {
                light: f64::INFINITY,
                ..cutlass_model::ShapeGlass::default()
            },
        ] {
            assert_eq!(
                set_shape_glass(&mut draft, &seg, &wrong),
                Err(EditError::ShapeStyle)
            );
        }
        assert_eq!(draft.materials.shapes[0].glass.as_ref().unwrap(), &stored);
        let off = cutlass_model::ShapeGlass {
            bend: 0.0,
            shine: 0.0,
            split: 0.0,
            ..cutlass_model::ShapeGlass::default()
        };
        set_shape_glass(&mut draft, &seg, &off).unwrap();
        assert_eq!(draft.materials.shapes[0].glass, None);
        // Only a shape takes glass.
        assert!(set_shape_glass(&mut draft, &SegmentId::new("none"), &glass).is_err());
    }

    #[test]
    fn frost_is_stored_in_range_and_zero_takes_it_off() {
        let mut draft = placed(ShapeKind::Rectangle);
        let seg = SegmentId::new("seg");
        set_shape_frost(&mut draft, &seg, 1.5).unwrap();
        assert!((draft.materials.shapes[0].frost - 1.5).abs() < f64::EPSILON);
        for wrong in [-0.1, 3.1, f64::NAN] {
            assert_eq!(
                set_shape_frost(&mut draft, &seg, wrong),
                Err(EditError::ShapeStyle)
            );
        }
        assert!((draft.materials.shapes[0].frost - 1.5).abs() < f64::EPSILON);
        set_shape_frost(&mut draft, &seg, 0.0).unwrap();
        assert!(draft.materials.shapes[0].frost.abs() < f64::EPSILON);
    }

    #[test]
    fn softness_is_stored_in_range_and_zero_makes_the_edge_hard() {
        let mut draft = placed(ShapeKind::Circle);
        let seg = SegmentId::new("seg");
        set_shape_softness(&mut draft, &seg, 120.0).unwrap();
        assert!((draft.materials.shapes[0].softness - 120.0).abs() < f64::EPSILON);
        // A glow as wide as a large canvas.
        set_shape_softness(&mut draft, &seg, 1_500.0).unwrap();
        assert!((draft.materials.shapes[0].softness - 1_500.0).abs() < f64::EPSILON);
        for wrong in [-1.0, 2_049.0, f64::NAN] {
            assert_eq!(
                set_shape_softness(&mut draft, &seg, wrong),
                Err(EditError::ShapeStyle)
            );
        }
        set_shape_softness(&mut draft, &seg, 0.0).unwrap();
        assert!(draft.materials.shapes[0].softness.abs() < f64::EPSILON);
    }

    #[test]
    fn a_fill_taken_off_takes_its_colour_keys_off_and_no_others() {
        let mut draft = placed(ShapeKind::Rectangle);
        let seg = SegmentId::new("seg");
        let [red, green, blue] = cutlass_model::SHAPE_FILL_COLOR_KEYS;
        let segment = draft
            .tracks
            .iter_mut()
            .flat_map(|track| &mut track.segments)
            .find(|segment| segment.id == seg)
            .unwrap();
        // The last is past the clip's end, as a split leaves one.
        let past = Micros(segment.target.duration.0 + 1_000_000);
        for name in [red, green, blue, "KFTypeShapeFillAlpha"] {
            for at in [Micros(0), past] {
                cutlass_model::put_key(segment, name, at, 0.5);
            }
        }
        let keyed = |draft: &Draft| -> Vec<String> {
            draft
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .flat_map(|segment| &segment.common_keyframes)
                .map(|group| group.property_type.clone())
                .collect()
        };
        set_shape_fill(&mut draft, &seg, "#0000ff", 1.0).unwrap();
        assert_eq!(keyed(&draft).len(), 4, "a new colour leaves the keys");
        set_shape_fill(&mut draft, &seg, "", 1.0).unwrap();
        assert_eq!(keyed(&draft), ["KFTypeShapeFillAlpha"]);
        let segment = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id == seg)
            .unwrap();
        let shown = cutlass_model::shape_style_at(
            &draft.materials.shapes[0],
            segment,
            &draft.keyframe_graph_list,
            segment.target.start,
        )
        .unwrap();
        assert_eq!(shown.color, "", "nothing is filled");
    }

    #[test]
    fn a_shape_goes_on_a_sticker_row_and_takes_its_style() {
        let mut draft = placed(ShapeKind::Rectangle);
        let row = draft
            .tracks
            .iter()
            .find(|track| track.id.as_str() == "row")
            .unwrap();
        assert_eq!(row.kind, TrackType::Sticker);
        assert_eq!(row.segments[0].render_index, 14_000);
        assert_eq!(draft.materials.shapes[0].color, SHAPE_FILL);
        let seg = SegmentId::new("seg");

        set_shape_size(&mut draft, &seg, 640.0, 200.0).unwrap();
        assert_eq!(draft.materials.shapes[0].size(), (640.0, 200.0));
        assert_eq!(draft.materials.shapes[0].points()[1].at, [320.0, 100.0]);
        assert_eq!(
            set_shape_size(&mut draft, &seg, 0.0, 200.0),
            Err(EditError::ShapeStyle)
        );

        set_shape_fill(&mut draft, &seg, "", 0.5).unwrap();
        assert!(draft.materials.shapes[0].color.is_empty());
        set_shape_stroke(&mut draft, &seg, "#ff0000", [6.0, 0.8], 1).unwrap();
        let shape = &draft.materials.shapes[0];
        assert_eq!((shape.border_width, shape.border_line_style), (6.0, 1));
        assert_eq!(
            set_shape_stroke(&mut draft, &seg, "#ff0000", [6.0, 0.8], 7),
            Err(EditError::ShapeStyle)
        );

        set_shape_corners(&mut draft, &seg, &[500.0]).unwrap();
        assert_eq!(draft.materials.shapes[0].roundness, vec![100.0; 4]);
        set_shape_corners(&mut draft, &seg, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(
            draft.materials.shapes[0].roundness,
            vec![1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            set_shape_corners(&mut draft, &seg, &[1.0, 2.0]),
            Err(EditError::ShapeStyle)
        );

        set_shape_shadow(&mut draft, &seg, "#000000", [10.0, 45.0, 0.5]).unwrap();
        assert_eq!(draft.materials.shapes[0].shadow_alpha, 0.5);
        assert_eq!(
            set_shape_shadow(&mut draft, &seg, "blue", [10.0, 45.0, 0.5]),
            Err(EditError::ShapeStyle)
        );
    }

    #[test]
    fn a_line_keeps_no_height_and_a_shared_shape_is_copied_first() {
        let mut draft = placed(ShapeKind::Line);
        let seg = SegmentId::new("seg");
        set_shape_size(&mut draft, &seg, 500.0, 300.0).unwrap();
        assert_eq!(draft.materials.shapes[0].size(), (500.0, 0.0));

        // A second clip on the same material keeps its own look.
        let row = draft
            .tracks
            .iter()
            .position(|track| track.id.as_str() == "row")
            .unwrap();
        let mut twin = draft.tracks[row].segments[0].clone();
        twin.id = SegmentId::new("twin");
        twin.target = TimeRange::new(5_000_000, 1_000_000);
        draft.tracks[row].segments.push(twin);
        set_shape_stroke(&mut draft, &seg, "#00ff00", [12.0, 1.0], 0).unwrap();
        assert_eq!(draft.materials.shapes.len(), 2);
        assert_eq!(draft.materials.shapes[0].border_width, 8.0);
    }

    #[test]
    fn a_shape_goes_only_on_a_sticker_row() {
        let mut draft = Draft::empty("d");
        let main = draft.tracks[0].id.clone();
        assert_eq!(
            add_shape(
                &mut draft,
                &main,
                &SegmentId::new("seg"),
                &MaterialId::new("mat"),
                TimeRange::new(0, 1_000_000),
                ShapeKind::Circle,
            ),
            Err(EditError::RowKind {
                row: "video",
                wants: "sticker"
            })
        );
        // The refusal says where the shape goes.
        let said = EditError::RowKind {
            row: "video",
            wants: "sticker",
        }
        .to_string();
        assert!(said.contains("goes on a sticker row"), "{said}");
    }
}
