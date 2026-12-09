//! A shape material as a vector scene: its shadow, its fill and its stroke,
//! drawn by the Lottie rasterizer on the CPU or its pass on the GPU.
//!
//! The outline is the material's points, each joined to the next by a cubic
//! through their handles; each cubic is flattened within a fifth of a pixel.
//! A sharp corner with rounding is cut back along both sides and joined by a
//! quarter-circle cubic. A line or an arrow is open and drawn by its stroke;
//! an arrow ends in a filled head. A stroke trim draws only part of the
//! stroke, measured along the outline from its first point; an arrow's head
//! then sits where the drawn part ends, so it leads a line that draws on.
//!
//! The picture is `density` pixels per canvas pixel, with the shape at its
//! centre and room around it for the stroke and the shadow, so the clip's
//! position is the shape's centre.

use cutlass_lottie::{
    Bounds, Edge, Fill, FillRule, Gradient, GradientKind, Group, Item, LineCap, LineJoin, Outline,
    Paint, Pen, Scene, Stop, fill_edges, outline_length, outline_point, stroke_edges,
    trim_outlines,
};
use cutlass_model::{MaterialShape, SHAPE_ARROW, SHAPE_LINE, StrokeCap, StrokeJoin};

/// The widest or tallest picture a shape is drawn into. A shape whose
/// picture would be larger is drawn at a lower density and shown at its
/// own size, a little softer. Every GPU the renderers run on takes a
/// texture this large.
pub const MAX_SHAPE_EDGE: f64 = 4_096.0;
/// A quarter circle's handle length as a part of its radius.
const ARC_HANDLE: f64 = 0.552_284_7;
/// A miter reaches at most this many half widths past its corner.
const MITER_LIMIT: f64 = 4.0;

/// `material` drawn `density` picture pixels per canvas pixel, with the
/// density the picture was drawn at; it is less than asked when the
/// picture would pass [`MAX_SHAPE_EDGE`]. `None` when there is nothing to
/// draw.
#[must_use]
pub fn shape_scene(material: &MaterialShape, density: f64) -> Option<(Scene, f64)> {
    scene(material, density, false)
}

/// [`shape_scene`], or with `silhouette` the shape's outline filled and
/// its stroke, both opaque white, with no shadow, in a picture the same
/// size: what its glow spreads from and is kept out of.
fn scene(material: &MaterialShape, density: f64, silhouette: bool) -> Option<(Scene, f64)> {
    let points = material.points();
    if points.len() < 2 {
        return None;
    }
    let open = matches!(material.shape_type, SHAPE_LINE | SHAPE_ARROW);
    let arrow = material.shape_type == SHAPE_ARROW;
    let stroke = (material.border_width > 0.0 && material.border_width.is_finite())
        .then_some(material.border_width);
    let fill = (!open)
        .then(|| rgba(&material.color, material.global_alpha))
        .flatten();
    let stroke_paint = stroke.and_then(|_| rgba(&material.border_color, material.border_alpha));
    if fill.is_none() && stroke_paint.is_none() {
        return None;
    }
    let (fill, stroke_paint) = if silhouette {
        let white = [1.0, 1.0, 1.0, 1.0];
        ((!open).then_some(white), stroke_paint.map(|_| white))
    } else {
        (fill, stroke_paint)
    };
    let width = stroke.unwrap_or(0.0);
    let head = arrow.then(|| arrow_head(width));
    let shadow = (material.shadow_alpha > 0.0)
        .then(|| rgba(&material.shadow_color, 1.0))
        .flatten()
        .filter(|_| material.shadow_distance.is_finite() && material.shadow_angle.is_finite());

    let (half_w, half_h) = picture_half(material, &points, width, head, shadow.is_some());
    let longest = 2.0 * half_w.max(half_h);
    if !(longest.is_finite() && longest > 0.0) {
        return None;
    }
    let density = if density.is_finite() {
        density.max(0.01)
    } else {
        1.0
    };
    let density = density.min(MAX_SHAPE_EDGE / longest);
    let size = |half: f64| (2.0 * half * density).ceil().clamp(1.0, MAX_SHAPE_EDGE);
    let (pw, ph) = (size(half_w), size(half_h));
    // Canvas pixels from the centre, y up, to picture pixels, y down.
    let to_picture = |[x, y]: [f64; 2], shift: [f64; 2]| {
        [
            pw / 2.0 + (x + shift[0]) * density,
            ph / 2.0 - (y + shift[1]) * density,
        ]
    };

    let trim = material.stroke_trim();
    let trimmed = !trim.is_whole();
    // A trimmed arrow is cut from its whole line, so the head can follow.
    let stop_short = if trimmed {
        None
    } else {
        head.map(|(length, _)| length)
    };
    let outline = |shift: [f64; 2]| -> Outline {
        let cubics = cubics(&points, !open, stop_short);
        Outline {
            cubics: cubics
                .iter()
                .map(|cubic| cubic.map(|point| to_picture(point, shift)))
                .collect(),
            closed: !open,
        }
    };
    let pen = Pen {
        width: width * density,
        cap: pen_cap(material),
        join: match material.stroke_join.unwrap_or_default() {
            StrokeJoin::Miter => LineJoin::Miter,
            StrokeJoin::Round => LineJoin::Round,
            StrokeJoin::Bevel => LineJoin::Bevel,
        },
        miter_limit: MITER_LIMIT,
    };
    let dashes: Option<Vec<f64>> = match material.border_line_style {
        1 => Some(vec![3.0 * pen.width, 2.0 * pen.width]),
        // A dot is a zero-length dash with round ends.
        2 => Some(vec![0.0, 2.0 * pen.width]),
        _ => None,
    };
    let head_outline = |shift: [f64; 2]| {
        head.map(|(length, half)| {
            let tip = points[points.len() - 1].at;
            let from = points[points.len() - 2].at;
            triangle(from, tip, length, half)
                .map(|corner| to_picture(corner, shift))
                .to_vec()
        })
    };
    let shape_edges = |shift: [f64; 2]| -> (Vec<Edge>, Vec<Edge>) {
        let line = outline(shift);
        let fill_part = if fill.is_some() {
            fill_edges(std::slice::from_ref(&line))
        } else {
            Vec::new()
        };
        let pattern = dashes.as_deref().map(|pattern| (pattern, 0.0));
        if stroke_paint.is_none() {
            return (fill_part, Vec::new());
        }
        if trimmed {
            let head = head.map(|(length, half)| (length * density, half * density));
            return (fill_part, trimmed_stroke(&line, trim, &pen, pattern, head));
        }
        let mut stroke_part = stroke_edges(std::slice::from_ref(&line), &pen, pattern);
        if let Some(corners) = head_outline(shift) {
            stroke_part.extend(polygon(&corners));
        }
        (fill_part, stroke_part)
    };

    let (pw, ph) = (pw as u32, ph as u32);
    let mut items = Vec::new();
    if let Some(color) = shadow.filter(|_| !silhouette) {
        let radians = material.shadow_angle.to_radians();
        // The angle turns clockwise from the right, so 45 falls down and
        // to the right.
        let shift = [
            radians.cos() * material.shadow_distance,
            -radians.sin() * material.shadow_distance,
        ];
        let (fill_part, stroke_part) = shape_edges(shift);
        let inner: Vec<Item> = [fill_part, stroke_part]
            .into_iter()
            .filter_map(|edges| solid(edges, color, pw, ph))
            .collect();
        if !inner.is_empty() {
            items.push(Item::Group(Group {
                opacity: material.shadow_alpha.clamp(0.0, 1.0) as f32,
                masks: Vec::new(),
                matte: None,
                items: inner,
            }));
        }
    }
    let (fill_part, stroke_part) = shape_edges([0.0, 0.0]);
    if let Some(color) = fill {
        let gradient = material.fill_gradient.as_ref().filter(|_| !silhouette);
        let gradient = gradient.and_then(|gradient| {
            let stops = gradient_stops(gradient, &material.color, material.global_alpha)?;
            let (low, high) = extent(&points);
            let corner = |at: [f64; 2]| {
                let [x, y] = to_picture(at, [0.0, 0.0]);
                [x as f32, y as f32]
            };
            Some(fill_gradient(
                gradient,
                corner([low[0], high[1]]),
                corner([high[0], low[1]]),
                stops,
            ))
        });
        match gradient {
            Some(paint) => items.extend(painted(fill_part, paint, pw, ph)),
            None => items.extend(solid(fill_part, color, pw, ph)),
        }
    }
    if let Some(color) = stroke_paint {
        items.extend(solid(stroke_part, color, pw, ph));
    }
    if items.is_empty() {
        return None;
    }
    Some((
        Scene {
            width: pw,
            height: ph,
            items,
        },
        density,
    ))
}

/// The ends of `material`'s stroke. A dot is a dash of no length, so a
/// dotted stroke's dots are round unless its ends are square; a flat end
/// would draw nothing.
fn pen_cap(material: &MaterialShape) -> LineCap {
    match (
        material.stroke_cap.unwrap_or_default(),
        material.border_line_style,
    ) {
        (StrokeCap::Square, _) => LineCap::Square,
        (StrokeCap::Round, _) | (StrokeCap::Butt, 2) => LineCap::Round,
        (StrokeCap::Butt, _) => LineCap::Butt,
    }
}

/// The outline `material` is filled inside, its corners rounded, as cubics
/// end to end in canvas pixels from the shape's middle with y up. Empty
/// for a line or an arrow, which has no inside, and for fewer than three
/// points.
#[must_use]
pub fn shape_outline(material: &MaterialShape) -> Vec<[[f64; 2]; 4]> {
    let points = material.points();
    if points.len() < 3 || material.is_open() {
        return Vec::new();
    }
    cubics(&points, true, None)
}

/// The edges of the part of `line`'s stroke that `trim` keeps, in picture
/// pixels. With an arrow `head` (its length and half width) the stroke
/// stops short for it and the head points along the line where the kept
/// part ends; a kept part shorter than the head has a head its own length.
fn trimmed_stroke(
    line: &Outline,
    trim: cutlass_model::ShapeTrim,
    pen: &Pen,
    dashes: Option<(&[f64], f64)>,
    head: Option<(f64, f64)>,
) -> Vec<Edge> {
    let (start, end) = (trim.start.clamp(0.0, 1.0), trim.end.clamp(0.0, 1.0));
    let (start, end) = (start.min(end), start.max(end));
    let total = outline_length(line);
    if !(end > start && total > 0.0) {
        return Vec::new();
    }
    let offset = if trim.offset.is_finite() {
        trim.offset
    } else {
        0.0
    };
    let kept = (end - start) * total;
    let head = head.map(|(length, half)| {
        let scale = (kept / length).min(1.0);
        (length * scale, half * scale)
    });
    let back = head.map_or(0.0, |(length, _)| length / total);
    let pieces = trim_outlines(
        std::slice::from_ref(line),
        start,
        (end - back).max(start),
        offset,
    );
    let mut edges = stroke_edges(&pieces, pen, dashes);
    if let Some((length, half)) = head {
        let along = end + offset.rem_euclid(1.0);
        let along = if along > 1.0 { along - 1.0 } else { along };
        if let Some((tip, heading)) = outline_point(line, along) {
            edges.extend(polygon(&triangle(sub(tip, heading), tip, length, half)));
        }
    }
    edges
}

/// `material` drawn `density` picture pixels per canvas pixel as
/// premultiplied RGBA bytes: its width, height, bytes, and the density it
/// was drawn at (see [`shape_scene`]). A soft shape's picture is blurred
/// by its softness, in the room [`shape_picture_half`] leaves for it.
#[must_use]
pub fn shape_picture(material: &MaterialShape, density: f64) -> Option<(u32, u32, Vec<u8>, f64)> {
    let (scene, drawn) = shape_scene(material, density)?;
    let mut bytes = cutlass_lottie::rasterize(&scene);
    let (width, height) = (scene.width as usize, scene.height as usize);
    let radius = softness(material) * drawn;
    if radius >= 0.5 {
        soften(&mut bytes, width, height, radius as f32);
    }
    if let Some((color, spread)) = glow(material)
        && let Some((outline, _)) = self::scene(material, drawn, true)
    {
        let cover = cutlass_lottie::rasterize(&outline);
        glow_under(&mut bytes, &cover, (width, height), color, spread * drawn);
    }
    Some((scene.width, scene.height, bytes, drawn))
}

/// The glow's colour, its alpha the glow's opacity, and how far it
/// spreads in canvas pixels; `None` for a shape with no glow, or one that
/// would not show.
fn glow(material: &MaterialShape) -> Option<([f32; 4], f64)> {
    let glow = material.glow.as_ref()?;
    let spread = glow.radius.min(cutlass_model::MAX_SHAPE_SOFTNESS);
    let color = rgba(&glow.color, glow.opacity)?;
    (spread.is_finite() && spread > 0.0).then_some((color, spread))
}

/// Draw a glow under the premultiplied picture `bytes`: the alpha of
/// `cover`, the shape's filled outline, blurred `radius` picture pixels,
/// kept only outside that outline, in straight `color`.
fn glow_under(
    bytes: &mut [u8],
    cover: &[u8],
    (width, height): (usize, usize),
    color: [f32; 4],
    radius: f64,
) {
    let inside: Vec<f32> = cover
        .iter()
        .skip(3)
        .step_by(4)
        .map(|&alpha| f32::from(alpha) / 255.0)
        .collect();
    let spread = cutlass_picture::blur_mask(&inside, width, height, radius as f32);
    for ((pixel, inside), spread) in bytes
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(&inside)
        .zip(spread)
    {
        let glow = spread * (1.0 - inside) * color[3];
        let under = 1.0 - f32::from(pixel[3]) / 255.0;
        for (channel, value) in pixel.iter_mut().enumerate() {
            let tint = if channel == 3 { 1.0 } else { color[channel] };
            let added = tint * glow * under * 255.0;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let byte = (f32::from(*value) + added).round().clamp(0.0, 255.0) as u8;
            *value = byte;
        }
    }
}

/// The shape's softness in canvas pixels, 0 when it has none.
fn softness(material: &MaterialShape) -> f64 {
    if material.softness.is_finite() {
        material
            .softness
            .clamp(0.0, cutlass_model::MAX_SHAPE_SOFTNESS)
    } else {
        0.0
    }
}

/// Blur each premultiplied channel of `bytes` by `radius` picture pixels,
/// as a title's glow and a mask's feather are blurred.
fn soften(bytes: &mut [u8], width: usize, height: usize, radius: f32) {
    for channel in 0..4 {
        let plane: Vec<f32> = bytes
            .iter()
            .skip(channel)
            .step_by(4)
            .map(|&value| f32::from(value) / 255.0)
            .collect();
        let blurred = cutlass_picture::blur_mask(&plane, width, height, radius);
        for (out, value) in bytes.iter_mut().skip(channel).step_by(4).zip(blurred) {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let byte = (value * 255.0).round().clamp(0.0, 255.0) as u8;
            *out = byte;
        }
    }
}

/// Half the width and half the height, in canvas pixels, of the picture
/// `material` is drawn into at scale 1: its outline with room for the
/// stroke, the arrow head and the shadow. The shape sits at its middle.
/// `None` for a shape with fewer than two points.
#[must_use]
pub fn shape_picture_half(material: &MaterialShape) -> Option<(f64, f64)> {
    let points = material.points();
    if points.len() < 2 {
        return None;
    }
    let width = if material.border_width > 0.0 && material.border_width.is_finite() {
        material.border_width
    } else {
        0.0
    };
    let head = (material.shape_type == SHAPE_ARROW).then(|| arrow_head(width));
    let shadow = material.shadow_alpha > 0.0
        && rgba(&material.shadow_color, 1.0).is_some()
        && material.shadow_distance.is_finite()
        && material.shadow_angle.is_finite();
    Some(picture_half(material, &points, width, head, shadow))
}

/// Half the picture's width and height: the outline's reach from the
/// middle, half the stroke (a miter can reach farther), the arrow head,
/// the shadow's fall, three spreads of the softness's blur, and a pixel
/// for smoothing.
fn picture_half(
    material: &MaterialShape,
    points: &[cutlass_model::ShapePoint],
    width: f64,
    head: Option<(f64, f64)>,
    shadow: bool,
) -> (f64, f64) {
    let reach = width / 2.0 * MITER_LIMIT;
    let reach = reach.max(head.map_or(0.0, |(_, half)| half));
    let fall = if shadow {
        material.shadow_distance.max(0.0)
    } else {
        0.0
    };
    let spread = glow(material).map_or(0.0, |(_, spread)| spread);
    let margin = reach + fall + 1.5 * softness(material).max(spread) + 1.0;
    let (low, high) = extent(points);
    (
        low[0].abs().max(high[0].abs()) + margin,
        low[1].abs().max(high[1].abs()) + margin,
    )
}

/// The lowest and highest x and y of the points and their handles.
fn extent(points: &[cutlass_model::ShapePoint]) -> ([f64; 2], [f64; 2]) {
    let mut low = [0.0_f64, 0.0];
    let mut high = [0.0_f64, 0.0];
    for point in points {
        for at in [
            point.at,
            add(point.at, point.handle_in),
            add(point.at, point.handle_out),
        ] {
            for axis in 0..2 {
                low[axis] = low[axis].min(at[axis]);
                high[axis] = high[axis].max(at[axis]);
            }
        }
    }
    (low, high)
}

/// The outline as cubics, corners rounded. An open line stops `trim` short
/// of its end, where an arrow head takes over.
fn cubics(
    points: &[cutlass_model::ShapePoint],
    closed: bool,
    trim: Option<f64>,
) -> Vec<[[f64; 2]; 4]> {
    let count = points.len();
    // Each point becomes where the outline arrives and where it leaves,
    // with the arc between them for a rounded corner.
    let mut arrive = Vec::with_capacity(count);
    let mut leave = Vec::with_capacity(count);
    let mut arcs = Vec::with_capacity(count);
    for (index, point) in points.iter().enumerate() {
        let sharp = point.handle_in == [0.0, 0.0] && point.handle_out == [0.0, 0.0];
        let has_both = closed || (index > 0 && index + 1 < count);
        let rounded = sharp && has_both && point.round > 0.0 && point.round.is_finite();
        if !rounded {
            arrive.push(point.at);
            leave.push(point.at);
            arcs.push(None);
            continue;
        }
        let before = points[(index + count - 1) % count].at;
        let after = points[(index + 1) % count].at;
        let reach_in = length(sub(before, point.at)) / 2.0;
        let reach_out = length(sub(after, point.at)) / 2.0;
        let cut = point.round.min(reach_in).min(reach_out);
        let a = toward(point.at, before, cut);
        let b = toward(point.at, after, cut);
        arrive.push(a);
        leave.push(b);
        arcs.push(Some([
            a,
            lerp(a, point.at, ARC_HANDLE),
            lerp(b, point.at, ARC_HANDLE),
            b,
        ]));
    }
    let mut out = Vec::new();
    let sides = if closed { count } else { count - 1 };
    for index in 0..sides {
        let next = (index + 1) % count;
        if let Some(arc) = arcs[index] {
            out.push(arc);
        }
        let from = leave[index];
        let mut to = arrive[next];
        let mut handle_in = add(to, points[next].handle_in);
        if !closed
            && next == count - 1
            && let Some(trim) = trim
        {
            let span = length(sub(to, from));
            let back = trim.min(span);
            to = toward(to, from, back);
            handle_in = to;
        }
        let handle_out = add(from, points[index].handle_out);
        out.push([from, handle_out, handle_in, to]);
    }
    if closed && let Some(arc) = arcs[0] {
        // The first corner's arc closes the outline.
        out.push(arc);
        out.remove(0);
    }
    out
}

/// An arrow head's length and half width for a stroke `width` wide.
fn arrow_head(width: f64) -> (f64, f64) {
    let width = width.max(1.0);
    ((width * 4.0).max(12.0), (width * 2.0).max(6.0))
}

/// The head's three corners: its tip at `tip`, its base `length` back
/// toward `from`, `half` wide either side.
fn triangle(from: [f64; 2], tip: [f64; 2], length: f64, half: f64) -> [[f64; 2]; 3] {
    let along = sub(tip, from);
    let span = self::length(along);
    let unit = if span > f64::EPSILON {
        [along[0] / span, along[1] / span]
    } else {
        [1.0, 0.0]
    };
    let base = [tip[0] - unit[0] * length, tip[1] - unit[1] * length];
    let side = [-unit[1] * half, unit[0] * half];
    [tip, add(base, side), sub(base, side)]
}

/// A polygon's edges, closed back to its start, with the same winding the
/// stroke's pieces have.
fn polygon(corners: &[[f64; 2]]) -> Vec<Edge> {
    let mut corners = corners.to_vec();
    let area: f64 = (0..corners.len())
        .map(|i| {
            let [x0, y0] = corners[i];
            let [x1, y1] = corners[(i + 1) % corners.len()];
            x0 * y1 - x1 * y0
        })
        .sum();
    if area < 0.0 {
        corners.reverse();
    }
    let cubics = (0..corners.len())
        .map(|i| {
            let (a, b) = (corners[i], corners[(i + 1) % corners.len()]);
            [a, a, b, b]
        })
        .collect();
    fill_edges(&[Outline {
        cubics,
        closed: true,
    }])
}

fn solid(edges: Vec<Edge>, color: [f32; 4], width: u32, height: u32) -> Option<Item> {
    painted(edges, Paint::Solid(color), width, height)
}

fn painted(edges: Vec<Edge>, paint: Paint, width: u32, height: u32) -> Option<Item> {
    let bounds = Bounds::of(&edges, width, height)?;
    Some(Item::Fill(Fill {
        edges,
        rule: FillRule::NonZero,
        paint,
        bounds,
    }))
}

/// The colours `gradient` runs through, in order, each its alpha times
/// `opacity`: its own stops, or the `fill` colour to its end. A stop whose
/// colour does not read is left out; `None` when fewer than one is left,
/// or a two-colour gradient's end does not read, which draws the fill
/// flat.
fn gradient_stops(
    gradient: &cutlass_model::ShapeGradient,
    fill: &str,
    opacity: f64,
) -> Option<Vec<Stop>> {
    let mut stops: Vec<Stop> = gradient
        .ramp(fill)
        .into_iter()
        .filter(|(at, _)| at.is_finite())
        .filter_map(|(at, hex)| {
            Some(Stop {
                offset: at.clamp(0.0, 1.0) as f32,
                color: stop_rgba(hex, opacity)?,
            })
        })
        .collect();
    let read = if gradient.stops.is_empty() { 2 } else { 1 };
    if stops.len() < read {
        return None;
    }
    stops.sort_by(|a, b| a.offset.total_cmp(&b.offset));
    Some(stops)
}

/// The fill's gradient over the outline's box, `top_left` to
/// `bottom_right` in picture pixels, through `stops`. A linear one crosses
/// the box at its angle, clockwise from left to right, so each end colour
/// just touches the box's farthest corner that way. A radial one grows
/// from the box's middle out to its corners.
fn fill_gradient(
    gradient: &cutlass_model::ShapeGradient,
    top_left: [f32; 2],
    bottom_right: [f32; 2],
    stops: Vec<Stop>,
) -> Paint {
    let middle = [
        (top_left[0] + bottom_right[0]) / 2.0,
        (top_left[1] + bottom_right[1]) / 2.0,
    ];
    let half = [
        ((bottom_right[0] - top_left[0]) / 2.0).abs(),
        ((bottom_right[1] - top_left[1]) / 2.0).abs(),
    ];
    let (kind, from, to, radius) = if gradient.radial {
        let radius = half[0].hypot(half[1]).max(0.5);
        (GradientKind::Radial, middle, middle, radius)
    } else {
        // Picture pixels run y down, so clockwise is a positive angle.
        let radians = gradient.angle.to_radians() as f32;
        let direction = [radians.cos(), radians.sin()];
        let reach = (direction[0].abs() * half[0] + direction[1].abs() * half[1]).max(0.5);
        let from = [
            middle[0] - direction[0] * reach,
            middle[1] - direction[1] * reach,
        ];
        let to = [
            middle[0] + direction[0] * reach,
            middle[1] + direction[1] * reach,
        ];
        (GradientKind::Linear, from, to, 0.0)
    };
    Paint::Gradient(Gradient {
        kind,
        to_gradient: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        start: from,
        end: to,
        focal: from,
        radius,
        stops,
        opacity: 1.0,
    })
}

/// `#rrggbb` or `#rrggbbaa` as a straight color, its alpha times `opacity`.
/// Empty, or not a color, is nothing.
fn rgba(hex: &str, opacity: f64) -> Option<[f32; 4]> {
    stop_rgba(hex, opacity).filter(|color| color[3] > 0.0)
}

/// As [`rgba`], and a color with no alpha left is a clear stop, not
/// nothing.
fn stop_rgba(hex: &str, opacity: f64) -> Option<[f32; 4]> {
    let body = hex.trim().strip_prefix('#').unwrap_or(hex.trim());
    if !(body.len() == 6 || body.len() == 8) {
        return None;
    }
    let channel = |at: usize| {
        u8::from_str_radix(body.get(at..at + 2)?, 16)
            .ok()
            .map(|byte| f32::from(byte) / 255.0)
    };
    let alpha = if body.len() == 8 { channel(6)? } else { 1.0 };
    let opacity = if opacity.is_finite() {
        opacity.clamp(0.0, 1.0) as f32
    } else {
        1.0
    };
    let alpha = alpha * opacity;
    Some([channel(0)?, channel(2)?, channel(4)?, alpha])
}

fn add(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

fn sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn length(v: [f64; 2]) -> f64 {
    v[0].hypot(v[1])
}

fn lerp(a: [f64; 2], b: [f64; 2], t: f64) -> [f64; 2] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

/// The point `distance` from `from` toward `to`.
fn toward(from: [f64; 2], to: [f64; 2], distance: f64) -> [f64; 2] {
    let span = length(sub(to, from));
    if span <= f64::EPSILON {
        return from;
    }
    lerp(from, to, distance / span)
}

#[cfg(test)]
mod tests {
    use cutlass_lottie::rasterize;
    use cutlass_model::{MaterialShape, ShapeKind};

    use super::*;

    fn drawn(shape: &MaterialShape) -> (u32, u32, Vec<u8>) {
        let (scene, _) = shape_scene(shape, 1.0).expect("a scene");
        (scene.width, scene.height, rasterize(&scene))
    }

    /// The whole picture, softness and glow too.
    fn pictured(shape: &MaterialShape) -> (u32, u32, Vec<u8>) {
        let (width, height, bytes, _) = shape_picture(shape, 1.0).expect("a picture");
        (width, height, bytes)
    }

    fn pixel(picture: &(u32, u32, Vec<u8>), x: u32, y: u32) -> [u8; 4] {
        let at = ((y * picture.0 + x) * 4) as usize;
        [
            picture.2[at],
            picture.2[at + 1],
            picture.2[at + 2],
            picture.2[at + 3],
        ]
    }

    #[test]
    fn a_soft_circle_fades_out_past_its_edge_with_room_left_for_it() {
        let mut disc = MaterialShape::preset(
            cutlass_model::MaterialId::new("disc"),
            ShapeKind::Circle,
            200.0,
            200.0,
        );
        disc.color = "#ffffff".to_owned();
        disc.global_alpha = 1.0;
        let hard = drawn(&disc);
        disc.softness = 60.0;
        let (width, height, bytes, density) = shape_picture(&disc, 1.0).expect("a picture");
        let soft = (width, height, bytes);
        assert!((density - 1.0).abs() < f64::EPSILON);
        // Room for three spreads of the blur round the 200 px circle.
        assert!(soft.0 >= hard.0 + 170, "{} vs {}", soft.0, hard.0);
        let middle = |picture: &(u32, u32, Vec<u8>), from_edge: i32| {
            let x = u32::try_from(i32::try_from(picture.0 / 2).unwrap() + 100 + from_edge).unwrap();
            pixel(picture, x, picture.1 / 2)[3]
        };
        // The hard edge is solid to its last pixels; the soft one is about
        // half at the edge,
        // still solid well inside and fading to nothing well outside.
        assert!(middle(&hard, -2) > 250);
        assert!(
            (100..=160).contains(&middle(&soft, 0)),
            "{}",
            middle(&soft, 0)
        );
        assert!(middle(&soft, -80) > 240);
        assert!(middle(&soft, 30) > 10);
        assert!(middle(&soft, 85) < 4);
        // Premultiplied: colour never runs ahead of cover.
        assert!(soft.2.as_chunks::<4>().0.iter().all(|px| px[0] <= px[3]));
        // No softness draws what the scene draws.
        disc.softness = 0.0;
        let (_, _, again, _) = shape_picture(&disc, 1.0).expect("a picture");
        assert_eq!(again, hard.2);
    }

    #[test]
    fn a_softness_past_512_still_widens_the_glow() {
        let mut disc = MaterialShape::preset("disc".into(), ShapeKind::Circle, 400.0, 400.0);
        disc.color = "#ffffff".to_owned();
        let reach = |disc: &MaterialShape| {
            let (width, height, bytes, density) = shape_picture(disc, 1.0).expect("a picture");
            // How far from the middle, in canvas pixels, the glow still
            // shows along the middle row.
            let row = (height / 2) as usize * width as usize * 4;
            let lit = (0..width as usize)
                .filter(|x| bytes[row + x * 4 + 3] > 2)
                .count();
            lit as f64 / density / 2.0
        };
        disc.softness = 500.0;
        let at_500 = reach(&disc);
        disc.softness = 1_500.0;
        let at_1500 = reach(&disc);
        assert!(at_500 > 400.0, "{at_500}");
        assert!(at_1500 > at_500 + 500.0, "{at_500} {at_1500}");
    }

    #[test]
    fn a_dotted_stroke_draws_round_dots_round_the_ring() {
        let mut ring = MaterialShape::preset("ring".into(), ShapeKind::Circle, 200.0, 200.0);
        ring.color = String::new();
        ring.border_width = 10.0;
        ring.border_color = "#ffffff".to_owned();
        ring.border_line_style = 2;
        let picture = drawn(&ring);
        let (w, h) = (picture.0, picture.1);
        // Walk the ring's middle line: dots and gaps between them.
        let samples: Vec<u8> = (0..720)
            .map(|step| {
                let angle = f64::from(step) / 720.0 * std::f64::consts::TAU;
                let x = (f64::from(w) / 2.0 + 100.0 * angle.cos()).round() as u32;
                let y = (f64::from(h) / 2.0 + 100.0 * angle.sin()).round() as u32;
                pixel(&picture, x, y)[3]
            })
            .collect();
        let lit = samples.iter().filter(|alpha| **alpha > 200).count();
        let clear = samples.iter().filter(|alpha| **alpha < 20).count();
        // About a third of the way round is dot: a dot 10 wide every 20.
        assert!((150..=400).contains(&lit), "{lit}");
        assert!(clear > 150, "{clear}");
    }

    #[test]
    fn a_pen_line_rounds_the_corner_its_point_asks_for() {
        // An L: right 200, then down 200, its bend rounded by 100.
        let corner = |x: f64, y: f64, round: f64| cutlass_model::ShapePoint {
            at: [x, y],
            round,
            ..cutlass_model::ShapePoint::default()
        };
        let path = |round: f64| {
            let points = [
                corner(-100.0, 100.0, 0.0),
                corner(100.0, 100.0, round),
                corner(100.0, -100.0, 0.0),
            ];
            let (mut line, _) = MaterialShape::drawn("pen".into(), &points, false);
            line.border_width = 8.0;
            line.border_color = "#ffffff".to_owned();
            drawn(&line)
        };
        let (sharp, round) = (path(0.0), path(100.0));
        // The picture's middle is the L's middle; the bend is at its top
        // right, 100 right and 100 up.
        let at = |picture: &(u32, u32, Vec<u8>), x: f64, y: f64| {
            let px = (f64::from(picture.0) / 2.0 + x).round() as u32;
            let py = (f64::from(picture.1) / 2.0 - y).round() as u32;
            pixel(picture, px, py)[3]
        };
        assert!(at(&sharp, 99.0, 99.0) > 200);
        assert!(at(&round, 99.0, 99.0) < 20);
        // The rounded bend passes inside the corner, along its arc.
        let arc = 100.0 - 100.0 * std::f64::consts::FRAC_1_SQRT_2;
        assert!(at(&round, 100.0 - arc, 100.0 - arc) > 200);
        // Its ends are not rounded: the stroke still reaches both.
        assert!(at(&round, -98.0, 100.0) > 200 && at(&round, 100.0, -98.0) > 200);
    }

    #[test]
    fn a_stroke_takes_round_or_square_ends_and_round_or_bevelled_corners() {
        // A 200 px line 20 px wide: a flat end stops at the end point, a
        // round or square one reaches half the width past it.
        let mut line = MaterialShape::preset("ln".into(), ShapeKind::Line, 200.0, 0.0);
        line.border_width = 20.0;
        line.border_color = "#ffffff".to_owned();
        let past_end = |line: &MaterialShape, up: f64| {
            let picture = drawn(line);
            let x = (f64::from(picture.0) / 2.0 + 105.0).round() as u32;
            let y = (f64::from(picture.1) / 2.0 - up).round() as u32;
            pixel(&picture, x, y)[3]
        };
        assert!(past_end(&line, 0.0) < 10);
        line.stroke_cap = Some(StrokeCap::Round);
        assert!(past_end(&line, 0.0) > 240);
        // Round: the corner of the end's square is clear.
        assert!(past_end(&line, 9.0) < 60);
        line.stroke_cap = Some(StrokeCap::Square);
        assert!(past_end(&line, 0.0) > 240 && past_end(&line, 8.0) > 240);

        // A square's top right corner, stroked 20 wide: a miter fills the
        // corner's point, a bevel cuts it, a round join rounds it.
        let mut square = MaterialShape::preset("sq".into(), ShapeKind::Rectangle, 200.0, 200.0);
        square.color = String::new();
        square.border_width = 20.0;
        square.border_color = "#ffffff".to_owned();
        let tip = |square: &MaterialShape| {
            let picture = drawn(square);
            let x = (f64::from(picture.0) / 2.0 + 108.0).round() as u32;
            let y = (f64::from(picture.1) / 2.0 - 108.0).round() as u32;
            pixel(&picture, x, y)[3]
        };
        assert!(tip(&square) > 240);
        square.stroke_join = Some(StrokeJoin::Bevel);
        assert!(tip(&square) < 10);
        square.stroke_join = Some(StrokeJoin::Round);
        assert!(tip(&square) < 10);
    }

    #[test]
    fn gradient_stops_run_through_their_colours_and_alphas() {
        let stop = |at: f64, color: &str| cutlass_model::GradientStop {
            at,
            color: color.to_owned(),
            ..cutlass_model::GradientStop::default()
        };
        let mut square = MaterialShape::preset("s".into(), ShapeKind::Rectangle, 100.0, 40.0);
        square.color = "#ff0000".to_owned();
        // Red, green, blue left to right, given out of order; the fill's
        // own colour is not used.
        square.fill_gradient = Some(cutlass_model::ShapeGradient {
            stops: vec![
                stop(1.0, "#0000ff"),
                stop(0.0, "#ff0000"),
                stop(0.5, "#00ff00"),
            ],
            ..cutlass_model::ShapeGradient::default()
        });
        let picture = drawn(&square);
        assert!(pixel(&picture, 2, 21)[0] > 230);
        let middle = pixel(&picture, 51, 21);
        assert!(
            middle[1] > 230 && middle[0] < 20 && middle[2] < 20,
            "{middle:?}"
        );
        assert!(pixel(&picture, 99, 21)[2] > 230);

        // A vignette: clear in the middle, dark at the corners, its alpha
        // from the stops times the fill's opacity.
        square.global_alpha = 0.5;
        square.fill_gradient = Some(cutlass_model::ShapeGradient {
            radial: true,
            stops: vec![stop(0.0, "#00000000"), stop(1.0, "#000000ff")],
            ..cutlass_model::ShapeGradient::default()
        });
        let vignette = drawn(&square);
        assert!(pixel(&vignette, 51, 21)[3] <= 3);
        let corner = pixel(&vignette, 1, 1)[3];
        assert!((110..=128).contains(&corner), "{corner}");
        // A stop that does not read is left out; none left is a flat fill.
        square.fill_gradient = Some(cutlass_model::ShapeGradient {
            stops: vec![stop(0.0, "nope")],
            ..cutlass_model::ShapeGradient::default()
        });
        let flat = drawn(&square);
        assert_eq!(pixel(&flat, 2, 21), pixel(&flat, 99, 21));
    }

    #[test]
    fn a_glow_spreads_outside_a_ring_and_leaves_the_ring_sharp_and_its_middle_clear() {
        let mut ring = MaterialShape::preset("ring".into(), ShapeKind::Circle, 200.0, 200.0);
        ring.color = String::new();
        ring.border_width = 6.0;
        ring.border_color = "#ffffff".to_owned();
        let bare = pictured(&ring);
        ring.glow = Some(cutlass_model::ShapeGlow {
            color: "#ff0000".to_owned(),
            radius: 30.0,
            opacity: 1.0,
            ..cutlass_model::ShapeGlow::default()
        });
        let glowing = pictured(&ring);
        // Room for the glow round the ring.
        assert!(glowing.0 >= bare.0 + 80, "{} {}", glowing.0, bare.0);
        let at = |picture: &(u32, u32, Vec<u8>), x: f64| {
            let px = (f64::from(picture.0) / 2.0 + x).round() as u32;
            pixel(picture, px, picture.1 / 2)
        };
        // The ring itself is as sharp and white as it was.
        assert_eq!(at(&glowing, 100.0), at(&bare, 100.0));
        // Red light outside it, fading out.
        let near = at(&glowing, 112.0);
        let far = at(&glowing, 150.0);
        assert!(near[3] > 40 && near[0] > 40 && near[1] < 5, "{near:?}");
        assert!(far[3] < near[3], "{far:?} {near:?}");
        // And none inside, in the ring's middle.
        assert_eq!(at(&glowing, 0.0)[3], 0);
        assert_eq!(at(&glowing, 80.0)[3], 0);
        // No opacity, no glow.
        ring.glow.as_mut().unwrap().opacity = 0.0;
        assert_eq!(pictured(&ring), bare);
    }

    #[test]
    fn a_square_fills_grey_to_its_edge_and_no_further() {
        let square = MaterialShape::preset("s".into(), ShapeKind::Rectangle, 40.0, 40.0);
        let picture = drawn(&square);
        // Room of one pixel round a 40 pixel square.
        assert_eq!((picture.0, picture.1), (42, 42));
        assert_eq!(pixel(&picture, 21, 21), [0xa6, 0xa6, 0xa6, 255]);
        assert_eq!(pixel(&picture, 0, 0)[3], 0);
    }

    #[test]
    fn a_gradient_fill_runs_from_the_fill_colour_to_its_end() {
        let mut square = MaterialShape::preset("s".into(), ShapeKind::Rectangle, 100.0, 40.0);
        square.color = "#ff0000".to_owned();
        square.global_alpha = 1.0;
        square.fill_gradient = Some(cutlass_model::ShapeGradient {
            radial: false,
            end: "#0000ff".to_owned(),
            angle: 0.0,
            ..cutlass_model::ShapeGradient::default()
        });
        let picture = drawn(&square);
        // 100 by 40 with a pixel of room: left red, right blue, purple between.
        let (left, middle, right) = (
            pixel(&picture, 2, 21),
            pixel(&picture, 51, 21),
            pixel(&picture, 99, 21),
        );
        assert!(left[0] > 240 && left[2] < 15, "{left:?}");
        assert!(right[2] > 240 && right[0] < 15, "{right:?}");
        assert!(
            middle[0].abs_diff(middle[2]) < 12 && middle[0] > 100,
            "{middle:?}"
        );
        // Turned a quarter clockwise it runs top to bottom.
        square.fill_gradient.as_mut().unwrap().angle = 90.0;
        let turned = drawn(&square);
        assert!(
            pixel(&turned, 51, 2)[0] > 230,
            "{:?}",
            pixel(&turned, 51, 2)
        );
        assert!(
            pixel(&turned, 51, 39)[2] > 230,
            "{:?}",
            pixel(&turned, 51, 39)
        );
        // A radial one is the fill colour in the middle and the end colour
        // out at the corners.
        square.fill_gradient.as_mut().unwrap().radial = true;
        let round = drawn(&square);
        let centre = pixel(&round, 51, 21);
        let corner = pixel(&round, 1, 1);
        assert!(centre[0] > 240 && centre[2] < 15, "{centre:?}");
        assert!(corner[2] > corner[0], "{corner:?}");
        // Without a gradient the fill is flat.
        square.fill_gradient = None;
        assert_eq!(pixel(&drawn(&square), 2, 21), [255, 0, 0, 255]);
    }

    #[test]
    fn rounded_corners_leave_the_corner_clear() {
        let mut square = MaterialShape::preset("s".into(), ShapeKind::Rectangle, 40.0, 40.0);
        let sharp = drawn(&square);
        assert_eq!(pixel(&sharp, 2, 2)[3], 255);
        square.roundness = vec![15.0; 4];
        let round = drawn(&square);
        assert_eq!(pixel(&round, 2, 2)[3], 0);
        assert_eq!(pixel(&round, 21, 2)[3], 255);
    }

    #[test]
    fn a_stroke_rings_the_fill_and_a_shadow_falls_down_right() {
        let mut square = MaterialShape::preset("s".into(), ShapeKind::Rectangle, 40.0, 40.0);
        square.border_width = 4.0;
        square.border_color = "#ff0000".to_owned();
        let ringed = drawn(&square);
        let centre = ringed.0 / 2;
        // The left side's stroke, then the grey inside.
        let left = centre - 20;
        assert_eq!(pixel(&ringed, left, centre), [255, 0, 0, 255]);
        assert_eq!(pixel(&ringed, centre, centre), [0xa6, 0xa6, 0xa6, 255]);

        let mut shadowed = MaterialShape::preset("s".into(), ShapeKind::Rectangle, 40.0, 40.0);
        shadowed.shadow_alpha = 0.5;
        shadowed.shadow_distance = 10.0;
        shadowed.shadow_angle = 45.0;
        let picture = drawn(&shadowed);
        let centre = picture.0 / 2;
        // Down and right of the square, only the shadow shows.
        let below = pixel(&picture, centre + 24, centre + 24);
        assert!(below[3] > 100 && below[3] < 160, "{below:?}");
        assert_eq!(pixel(&picture, centre - 24, centre - 24)[3], 0);
    }

    #[test]
    fn a_line_is_its_stroke_and_an_arrow_has_a_head() {
        let line = MaterialShape::preset("l".into(), ShapeKind::Line, 100.0, 0.0);
        let picture = drawn(&line);
        let (cx, cy) = (picture.0 / 2, picture.1 / 2);
        assert_eq!(pixel(&picture, cx, cy)[3], 255);
        assert_eq!(pixel(&picture, cx, cy - 8)[3], 0);

        let arrow = MaterialShape::preset("a".into(), ShapeKind::Arrow, 100.0, 0.0);
        let picture = drawn(&arrow);
        let (cx, cy) = (picture.0 / 2, picture.1 / 2);
        // Across the head it is wider than the line.
        assert_eq!(pixel(&picture, cx + 22, cy - 8)[3], 255);
        assert_eq!(pixel(&picture, cx - 30, cy - 8)[3], 0);
    }

    #[test]
    fn a_stroke_trim_draws_the_line_up_to_its_end_in_the_same_picture() {
        let mut line = MaterialShape::preset("l".into(), ShapeKind::Line, 100.0, 0.0);
        let whole = drawn(&line);
        line.trim = Some(cutlass_model::ShapeTrim {
            start: 0.0,
            end: 0.5,
            offset: 0.0,
        });
        let half = drawn(&line);
        // The picture keeps its size, so a keyed trim does not move the line.
        assert_eq!((half.0, half.1), (whole.0, whole.1));
        let (cx, cy) = (half.0 / 2, half.1 / 2);
        assert_eq!(pixel(&half, cx - 25, cy)[3], 255);
        assert_eq!(pixel(&half, cx + 25, cy)[3], 0);
        assert_eq!(pixel(&whole, cx + 25, cy)[3], 255);

        // Moved on by half its length, the other half is the one drawn.
        line.trim = Some(cutlass_model::ShapeTrim {
            start: 0.0,
            end: 0.5,
            offset: 0.5,
        });
        let moved = drawn(&line);
        assert_eq!(pixel(&moved, cx - 25, cy)[3], 0);
        assert_eq!(pixel(&moved, cx + 25, cy)[3], 255);

        // Nothing kept is nothing drawn.
        line.trim = Some(cutlass_model::ShapeTrim {
            start: 0.3,
            end: 0.3,
            offset: 0.0,
        });
        assert!(shape_scene(&line, 1.0).is_none());
    }

    #[test]
    fn a_trimmed_arrow_carries_its_head_to_where_the_line_ends() {
        let mut arrow = MaterialShape::preset("a".into(), ShapeKind::Arrow, 200.0, 0.0);
        arrow.trim = Some(cutlass_model::ShapeTrim {
            start: 0.0,
            end: 0.5,
            offset: 0.0,
        });
        let picture = drawn(&arrow);
        let (cx, cy) = (picture.0 / 2, picture.1 / 2);
        // The head ends at the middle: wide just behind it, clear past it.
        assert_eq!(pixel(&picture, cx - 26, cy - 8)[3], 255);
        assert_eq!(pixel(&picture, cx - 60, cy - 8)[3], 0);
        assert_eq!(pixel(&picture, cx - 60, cy)[3], 255);
        assert_eq!(pixel(&picture, cx + 6, cy)[3], 0);
    }

    #[test]
    fn a_trim_cuts_a_closed_shapes_stroke_and_leaves_its_fill() {
        let mut square = MaterialShape::preset("s".into(), ShapeKind::Rectangle, 40.0, 40.0);
        square.border_width = 8.0;
        square.border_color = "#ff0000".to_owned();
        square.border_alpha = 1.0;
        // The outline starts at the top left and runs along the top first.
        square.trim = Some(cutlass_model::ShapeTrim {
            start: 0.0,
            end: 0.25,
            offset: 0.0,
        });
        let picture = drawn(&square);
        let centre = picture.0 / 2;
        let top = pixel(&picture, centre, centre - 22);
        let bottom = pixel(&picture, centre, centre + 22);
        assert_eq!((top[0], top[3]), (255, 255), "{top:?}");
        assert_eq!(bottom[3], 0, "{bottom:?}");
        // The fill is whole under the missing stroke.
        let inside = pixel(&picture, centre, centre + 14);
        assert_eq!((inside[0], inside[3]), (166, 255), "{inside:?}");
    }

    #[test]
    fn a_closed_shapes_outline_runs_round_it_with_its_corners_rounded() {
        let mut square = MaterialShape::preset("s".into(), ShapeKind::Rectangle, 40.0, 40.0);
        let sides = shape_outline(&square);
        assert_eq!(sides.len(), 4);
        // Each side starts where the one before it ended.
        for (index, side) in sides.iter().enumerate() {
            assert_eq!(side[0], sides[(index + 3) % 4][3]);
        }
        assert_eq!(sides[0][0], [-20.0, 20.0]);
        square.roundness = vec![8.0; 4];
        let rounded = shape_outline(&square);
        assert_eq!(rounded.len(), 8);
        assert!(rounded.iter().all(|cubic| cubic[0] != [-20.0, 20.0]));
        let line = MaterialShape::preset("l".into(), ShapeKind::Line, 100.0, 0.0);
        assert!(shape_outline(&line).is_empty());
    }

    #[test]
    fn nothing_to_draw_is_no_scene() {
        let mut square = MaterialShape::preset("s".into(), ShapeKind::Rectangle, 40.0, 40.0);
        square.color.clear();
        assert!(shape_scene(&square, 1.0).is_none());
    }
}
