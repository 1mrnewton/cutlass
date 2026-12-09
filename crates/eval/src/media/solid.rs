//! Thick, bent and waved cards in 3D.
//!
//! A card with a thickness, a bend or a wave ([`cutlass_model::Space`]) is
//! drawn as faces instead of one plane. Its face is cut into upright strips
//! of whole picture columns, each a flat quad between two columns of the
//! curved surface: the bend rolls the card about its vertical middle line,
//! and the canvas wave pushes each column toward the viewer by the wave at
//! the place across the canvas of the column's middle. A thick card also
//! has a back, each strip set back along its own normal, and sides, quads
//! of the edge colour shaded by a fixed light. The faces the camera sees
//! are drawn farthest first, the same list as layers on the GPU and on one
//! canvas on the CPU, so playback and export draw the same frame.
//!
//! The card's plane alone still places its masks, its stage box, its depth
//! of field and its place among other clips.

use std::f64::consts::TAU;

use cutlass_gpu::{Affine, Placement, Projective};
use cutlass_model::Space;
use cutlass_picture::{CpuBytes, Picture, Sample, rgba_len};

use super::{
    Card, PictureTransform, away, canvas_slot, cross, drawn_bounds, gpu_place, mix_channel,
};
use crate::gpu::{GpuLayer, GpuSource};

/// A thick card's sides when no colour is set: a mid grey.
const EDGE: [u8; 3] = [128, 128, 128];
/// The most strips a bent or waved card is cut into.
const MAX_STRIPS: u32 = 64;
/// The most degrees of bend one strip spans.
const BEND_STEP: f64 = 6.0;
/// The fewest strips across one wave length.
const WAVE_STRIPS: f64 = 16.0;
/// Where the light on a thick card's sides comes from, in the camera's
/// own frame: up, a little right, and in front.
const LIGHT: [f64; 3] = [0.3, 0.5, 0.8];
/// How lit a side turned away from the light is, and how much more one
/// facing it is.
const SHADE: (f64, f64) = (0.45, 0.55);

/// A card's thickness, bend and wave, in canvas pixels and radians.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Solid {
    /// How deep the card is at the clip's scale 1; 0 is a flat card.
    thickness: f64,
    /// The sides' colour.
    edge: [u8; 3],
    /// How far the card curls across its width.
    bend: f64,
    /// How far the canvas wave pushes it toward the viewer.
    wave: f64,
    /// The wave's length, above 0.
    wave_length: f64,
    /// Where the wave starts.
    wave_phase: f64,
}

impl Solid {
    /// The solid of a clip's `space` on a canvas `canvas_w` wide. A value
    /// that is not a finite number reads as 0.
    pub(crate) fn of(space: &Space, canvas_w: u32) -> Self {
        let half = f64::from(canvas_w) / 2.0;
        let finite = |value: f64| if value.is_finite() { value } else { 0.0 };
        Self {
            thickness: finite(space.thickness).max(0.0) * half,
            edge: hex(&space.edge).unwrap_or(EDGE),
            bend: finite(space.bend).to_radians(),
            wave: finite(space.wave) * half,
            wave_length: space.wave_span() * half,
            wave_phase: finite(space.wave_phase).to_radians(),
        }
    }

    /// Whether the card is more than a plane.
    pub(crate) fn is_solid(&self) -> bool {
        self.thickness > 0.0 || self.bend != 0.0 || self.wave != 0.0
    }
}

/// `#rrggbb` as bytes.
fn hex(text: &str) -> Option<[u8; 3]> {
    let digits = text.strip_prefix('#')?;
    if digits.len() != 6 || !digits.is_ascii() {
        return None;
    }
    let channel = |at: usize| u8::from_str_radix(digits.get(at..at + 2)?, 16).ok();
    Some([channel(0)?, channel(2)?, channel(4)?])
}

/// One face of a solid card as the camera sees it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Facet {
    /// Picture columns `from` to `to` (not taken), drawn through `map`,
    /// canvas pixel centre to the whole picture's pixels.
    Picture { from: u32, to: u32, map: Projective },
    /// A side, or a hidden back, of one opaque colour: canvas pixel centre
    /// to its unit square.
    Fill { color: [u8; 4], map: Projective },
}

/// The faces of the card `transform` places, from a picture this size,
/// farthest first; `None` for a flat card, drawn as one plane.
pub(crate) fn facets(
    transform: PictureTransform,
    picture: (u32, u32),
    canvas: (u32, u32),
) -> Option<Vec<Facet>> {
    let depth = transform.space?;
    let solid = depth.solid;
    if !solid.is_solid() {
        return None;
    }
    let Some(card) = Card::of(transform, depth, picture, canvas) else {
        return Some(Vec::new());
    };
    let camera = depth.camera;
    let (pw, ph) = (f64::from(picture.0), f64::from(picture.1));
    let width = card.ku.abs() * pw;
    let middle = card.ku * pw / 2.0 + card.cu;
    let (top, bottom) = (card.cv, card.kv * ph + card.cv);
    let level = f64::midpoint(top, bottom);
    let normal = unit(cross(card.a, card.b));
    let thick = solid.thickness * (transform.scale_x * transform.scale_y).sqrt();
    let columns = columns(solid, picture.0, width * transform.scale_x);
    // The card's x of picture column `u`.
    let x_of = |u: u32| card.ku * f64::from(u) + card.cu;
    // The surface's column `u` at card height 0: the column at height y
    // is that plus y b.
    let column = |u: u32| {
        let s = x_of(u) - middle;
        let (along, toward) = if solid.bend == 0.0 {
            (s, 0.0)
        } else {
            let r = width / solid.bend;
            (r * (s / r).sin(), -r * (1.0 - (s / r).cos()))
        };
        let mut p = add(
            card.t,
            add(
                scaled(card.a, middle + along),
                scaled(normal, toward * transform.scale_x),
            ),
        );
        if solid.wave != 0.0 {
            let across = p[0] + level * card.b[0];
            p[2] += solid.wave * (TAU * across / solid.wave_length + solid.wave_phase).sin();
        }
        p
    };
    let mut seen: Vec<(f64, Facet)> = Vec::new();
    let (first, last) = (columns.first().copied(), columns.last().copied());
    for pair in columns.windows(2) {
        let &[from, to] = pair else {
            continue;
        };
        let (x0, x1) = (x_of(from), x_of(to));
        if x1 == x0 {
            continue;
        }
        // The strip's own x axis and origin: t + x a + y b is on it.
        let a = scaled(sub(column(to), column(from)), 1.0 / (x1 - x0));
        let t = sub(column(from), scaled(a, x0));
        let at = |x: f64, y: f64| add(t, add(scaled(a, x), scaled(card.b, y)));
        let centre = at(f64::midpoint(x0, x1), level);
        let (ac, bc, tc) = (camera.turned(a), camera.turned(card.b), camera.sees(t));
        let front = away(ac, bc, tc);
        let strip = |t: [f64; 3]| {
            card.forward(ac, bc, t)
                .inverse()
                .map(|map| Facet::Picture { from, to, map })
        };
        if thick <= 0.0 {
            if !(depth.hide_back && front >= 0.0) {
                seen.extend(strip(tc).map(|facet| (far(camera.sees(centre)), facet)));
            }
            continue;
        }
        let back = scaled(unit(cross(a, card.b)), -thick);
        if front < 0.0 {
            seen.extend(strip(tc).map(|facet| (far(camera.sees(centre)), facet)));
        } else {
            let behind = add(t, back);
            let distance = far(camera.sees(add(centre, back)));
            if depth.hide_back {
                let o = add(at(x0, top), back);
                let face = [scaled(a, x1 - x0), scaled(card.b, bottom - top)];
                seen.extend(fill(&card, solid.edge, o, face, back).map(|facet| (distance, facet)));
            } else if away(ac, bc, camera.sees(behind)) > 0.0 {
                seen.extend(strip(camera.sees(behind)).map(|facet| (distance, facet)));
            }
        }
        // Its sides: the top and bottom, and the card's ends.
        let mut sides = vec![
            (at(x0, top), scaled(a, x1 - x0)),
            (at(x0, bottom), scaled(a, x1 - x0)),
        ];
        if Some(from) == first {
            sides.push((at(x0, top), scaled(card.b, bottom - top)));
        }
        if Some(to) == last {
            sides.push((at(x1, top), scaled(card.b, bottom - top)));
        }
        for (o, edge) in sides {
            let mid = add(o, add(scaled(edge, 0.5), scaled(back, 0.5)));
            let mut out = cross(edge, back);
            if dot(out, sub(mid, centre)) < 0.0 {
                out = scaled(out, -1.0);
            }
            if dot(camera.turned(out), camera.sees(mid)) >= 0.0 {
                continue;
            }
            seen.extend(
                fill(&card, solid.edge, o, [edge, back], out)
                    .map(|facet| (far(camera.sees(mid)), facet)),
            );
        }
    }
    seen.sort_by(|a, b| b.0.total_cmp(&a.0));
    Some(seen.into_iter().map(|(_, facet)| facet).collect())
}

/// How far a point in the camera's frame is from it, squared.
fn far(p: [f64; 3]) -> f64 {
    dot(p, p)
}

/// The quad `o + s e0 + h e1`, `s` and `h` from 0 to 1, in space, of
/// `edge` lit as a face whose outside is `out`.
fn fill(
    card: &Card,
    edge: [u8; 3],
    o: [f64; 3],
    [e0, e1]: [[f64; 3]; 2],
    out: [f64; 3],
) -> Option<Facet> {
    let camera = card.camera;
    let map = card
        .seen(camera.turned(e0), camera.turned(e1), camera.sees(o))
        .inverse()?;
    let lit = dot(unit(camera.turned(out)), unit(LIGHT)).max(0.0);
    let shade = SHADE.0 + SHADE.1 * lit;
    let [r, g, b] = edge.map(|channel| byte(f64::from(channel) * shade));
    Some(Facet::Fill {
        color: [r, g, b, 255],
        map,
    })
}

/// `value` rounded to a byte, from 0 to 255.
fn byte(value: f64) -> u8 {
    let value = value.clamp(0.0, 255.0).round();
    (0..=u8::MAX)
        .find(|&byte| f64::from(byte) >= value)
        .unwrap_or(u8::MAX)
}

/// The picture columns the strips start and end at: one strip for a card
/// that is neither bent nor waved, else enough that each spans at most
/// [`BEND_STEP`] degrees of bend and a [`WAVE_STRIPS`]th of a wave across
/// the card, `across` canvas pixels wide.
fn columns(solid: Solid, picture_w: u32, across: f64) -> Vec<u32> {
    let mut wanted = 1.0;
    if solid.bend != 0.0 || solid.wave != 0.0 {
        let bend = (solid.bend.abs().to_degrees() / BEND_STEP).ceil();
        let wave = if solid.wave == 0.0 {
            0.0
        } else {
            (across.abs() * WAVE_STRIPS / solid.wave_length).ceil()
        };
        wanted = (bend + wave).max(2.0);
    }
    let strips = (1..=MAX_STRIPS)
        .find(|&count| f64::from(count) >= wanted)
        .unwrap_or(MAX_STRIPS)
        .min(picture_w)
        .max(1);
    let (strips, width) = (u64::from(strips), u64::from(picture_w));
    let mut columns: Vec<u32> = (0..=strips)
        .map(|k| u32::try_from((k * width + strips / 2) / strips).unwrap_or(picture_w))
        .collect();
    columns.dedup();
    columns
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scaled(a: [f64; 3], k: f64) -> [f64; 3] {
    a.map(|part| part * k)
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn unit(a: [f64; 3]) -> [f64; 3] {
    let length = dot(a, a).sqrt();
    if length > 0.0 && length.is_finite() {
        scaled(a, 1.0 / length)
    } else {
        a
    }
}

/// `map` to the picture's pixels counted from column `from`.
fn shifted(map: Projective, from: u32) -> Projective {
    let [a, b, c, d, e, f, g, h, i] = map.0;
    let from = f64::from(from);
    Projective([a - from * g, b - from * h, c - from * i, d, e, f, g, h, i])
}

/// `to_oriented` for pixels counted from picture column `from`.
fn from_column(to_oriented: Affine, from: u32) -> Affine {
    let [a, b, c, d, e, f] = to_oriented.0;
    let from = f64::from(from);
    Affine([a, b, c + a * from, d, e, f + d * from])
}

/// How a picture is placed on the GPU: by its plane, or as a solid's
/// faces.
pub(crate) enum Placing {
    Plane(Projective),
    Solid(Vec<Facet>),
}

impl Placing {
    /// The picture placed by `transform`, this size: `None` when a flat
    /// card cannot be seen.
    pub(crate) fn of(
        transform: PictureTransform,
        picture: (u32, u32),
        canvas: (u32, u32),
    ) -> Option<Self> {
        match facets(transform, picture, canvas) {
            Some(facets) => Some(Self::Solid(facets)),
            None => gpu_place(transform, picture, canvas).map(Self::Plane),
        }
    }

    /// The map a layer for the plane takes; a solid's faces each have
    /// their own.
    pub(crate) fn to_picture(&self) -> Projective {
        match self {
            Self::Plane(map) => *map,
            Self::Solid(_) => Projective::IDENTITY,
        }
    }

    /// `layer`, which draws the picture, as the layers that draw it: itself
    /// for a plane, or one for each face of a solid, the first over the
    /// layer's backdrop.
    pub(crate) fn layers(&self, layer: GpuLayer) -> Vec<GpuLayer> {
        let Self::Solid(facets) = self else {
            return vec![layer];
        };
        let GpuLayer {
            source,
            placement,
            mut backdrop,
        } = layer;
        let mut layers = Vec::with_capacity(facets.len());
        for facet in facets {
            let (source, placement) = match facet {
                Facet::Picture { from, to, map } => (
                    source.clone(),
                    Placement {
                        to_picture: shifted(*map, *from),
                        picture: (to - from, placement.picture.1),
                        to_oriented: from_column(placement.to_oriented, *from),
                        ..placement
                    },
                ),
                Facet::Fill { color, map } => {
                    let Ok(pixel) = CpuBytes::new(1, 1, color.to_vec()) else {
                        continue;
                    };
                    (
                        GpuSource::Rgba(pixel),
                        Placement {
                            to_picture: *map,
                            opacity: placement.opacity,
                            ..Placement::canvas(1, 1)
                        },
                    )
                }
            };
            layers.push(GpuLayer {
                source,
                placement,
                backdrop: backdrop.take(),
            });
        }
        layers
    }
}

/// `picture` drawn as the solid's `facets` on a clear canvas, each over
/// those before it, as the layer shader draws each: [`super::place_with`]
/// for a solid card.
pub(crate) fn sample(
    canvas: (u32, u32),
    picture: &CpuBytes,
    facets: &[Facet],
    opacity: u8,
) -> Sample {
    let (canvas_w, canvas_h) = canvas;
    let Some(len) = rgba_len(canvas_w, canvas_h) else {
        return Sample::Miss;
    };
    let mut out = vec![0_u8; len];
    let (src_w, src_h) = (picture.width(), picture.height());
    let src = picture.rgba();
    let mut wrote = false;
    for facet in facets {
        let (map, size, from) = match facet {
            Facet::Picture { from, to, map } => (
                shifted(*map, *from),
                (f64::from(to - from), f64::from(src_h)),
                f64::from(*from),
            ),
            Facet::Fill { map, .. } => (*map, (1.0, 1.0), 0.0),
        };
        let ([x0, x1], [y0, y1]) =
            drawn_bounds(map, size, canvas).unwrap_or(([0, canvas_w], [0, canvas_h]));
        for y in y0..y1 {
            for x in x0..x1 {
                let (px, py) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
                let Some((u, v)) = map.apply(px, py) else {
                    continue;
                };
                if !((0.0..size.0).contains(&u) && (0.0..size.1).contains(&v)) {
                    continue;
                }
                let pixel = match facet {
                    Facet::Picture { .. } => {
                        let Some((across, down)) = map.slopes(px, py) else {
                            continue;
                        };
                        let step = (across.0.hypot(down.0)).max(across.1.hypot(down.1));
                        crate::sample::footprint(
                            src,
                            src_w,
                            src_h,
                            (u + from, v),
                            across,
                            down,
                            step,
                        )
                    }
                    Facet::Fill { color, .. } => Some(*color),
                };
                let Some(pixel) = pixel else {
                    continue;
                };
                let Some(dest) = canvas_slot(&mut out, canvas_w, x, y) else {
                    continue;
                };
                let pixel = pixel.map(|channel| mix_channel(channel, opacity));
                let keep = u8::MAX - pixel[3];
                for (slot, channel) in dest.iter_mut().zip(pixel) {
                    *slot = channel.saturating_add(mix_channel(*slot, keep));
                }
                wrote = true;
            }
        }
    }
    if !wrote {
        return Sample::Miss;
    }
    match CpuBytes::new(canvas_w, canvas_h, out) {
        Ok(bytes) => Sample::Ready(Picture::Cpu(bytes)),
        Err(_) => Sample::Miss,
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Clip, Point, UniformScale};
    use cutlass_picture::{CpuBytes, Picture, Sample};

    use super::{Facet, Placing, facets, sample};
    use crate::media::{picture_transform, place_with};

    const CANVAS: (u32, u32) = (160, 90);

    fn card(edit: impl FnOnce(&mut Clip)) -> super::PictureTransform {
        let mut clip = Clip::default();
        clip.space.on = true;
        edit(&mut clip);
        let apart = UniformScale {
            on: false,
            ..UniformScale::default()
        };
        picture_transform(&clip, &apart, CANVAS.0, CANVAS.1, None).expect("placed")
    }

    fn white(width: u32, height: u32) -> CpuBytes {
        let len = usize::try_from(width * height * 4).unwrap();
        CpuBytes::new(width, height, vec![255; len]).unwrap()
    }

    fn drawn(sample: Sample) -> CpuBytes {
        match sample {
            Sample::Ready(Picture::Cpu(bytes)) => bytes,
            _ => panic!("nothing drawn"),
        }
    }

    fn alpha(bytes: &CpuBytes, x: u32, y: u32) -> u8 {
        bytes.rgba()[usize::try_from((y * bytes.width() + x) * 4 + 3).unwrap()]
    }

    #[test]
    fn a_flat_card_is_one_plane_and_a_solid_one_its_faces() {
        let picture = (80, 90);
        assert_eq!(facets(card(|_| {}), picture, CANVAS), None);
        assert!(matches!(
            Placing::of(card(|_| {}), picture, CANVAS),
            Some(Placing::Plane(_))
        ));
        // At rest a thick card is still in 3D and shows its face, and the
        // sides the camera sees beside it, off the middle.
        let thick = card(|clip| {
            clip.space.thickness = 0.1;
            clip.transform = Point::new(0.7, 0.0);
        });
        let faces = facets(thick, picture, CANVAS).expect("solid");
        assert!(
            faces
                .iter()
                .any(|face| matches!(face, Facet::Picture { .. }))
        );
        assert!(faces.iter().any(|face| matches!(face, Facet::Fill { .. })));
        // The same every time.
        assert_eq!(facets(thick, picture, CANVAS), Some(faces));
    }

    #[test]
    fn a_thick_card_seen_edge_on_shows_its_side_in_its_edge_colour() {
        let picture = (80, 90);
        let edge_on = card(|clip| {
            clip.space.rotation_y = 90.0;
            clip.space.thickness = 0.2;
            clip.space.edge = "#ff0000".into();
        });
        let faces = facets(edge_on, picture, CANVAS).expect("solid");
        assert!(
            !faces
                .iter()
                .any(|face| matches!(face, Facet::Picture { .. }))
        );
        let side = faces
            .iter()
            .find_map(|face| match face {
                Facet::Fill { color, .. } if color[1] == 0 && color[0] > 100 => Some(*color),
                _ => None,
            })
            .expect("a red side");
        // Flat it would not be drawn at all: a plane seen edge on.
        let mut paper = edge_on;
        paper.space = paper.space.map(|mut depth| {
            depth.solid = super::Solid::default();
            depth
        });
        assert!(matches!(
            place_with(
                160,
                90,
                white(80, 90),
                paper,
                cutlass_engine::DisplayQuarter::Zero
            ),
            Sample::Miss
        ));
        let drawn = drawn(place_with(
            160,
            90,
            white(80, 90),
            edge_on,
            cutlass_engine::DisplayQuarter::Zero,
        ));
        // The side runs from the plane, through the canvas middle, back.
        let at = usize::try_from((45 * 160 + 72) * 4).unwrap();
        assert_eq!(
            drawn.rgba()[at..at + 4],
            side,
            "the side left of the middle"
        );
        // Its back hidden, a card turned away shows its back in the edge
        // colour, not its picture.
        let away = card(|clip| {
            clip.space.rotation_y = 180.0;
            clip.space.thickness = 0.05;
            clip.space.hide_back = true;
        });
        let faces = facets(away, picture, CANVAS).expect("solid");
        assert!(faces.iter().all(|face| matches!(face, Facet::Fill { .. })));
        assert!(!faces.is_empty());
    }

    #[test]
    fn a_bent_card_keeps_its_middle_and_curls_its_sides_away() {
        let picture = (80, 90);
        let flat = drawn(place_with(
            160,
            90,
            white(80, 90),
            card(|clip| clip.scale = Point::new(0.8, 0.8)),
            cutlass_engine::DisplayQuarter::Zero,
        ));
        let bent = card(|clip| {
            clip.scale = Point::new(0.8, 0.8);
            clip.space.bend = 90.0;
        });
        let faces = facets(bent, picture, CANVAS).expect("solid");
        assert!(faces.len() >= 15, "{} strips", faces.len());
        let curled = drawn(sample(CANVAS, &white(80, 90), &faces, 255));
        // The middle column is where it was; the sides, farther away and
        // rolled round, come in.
        assert_eq!(alpha(&curled, 80, 45), 255);
        let reach = |bytes: &CpuBytes| (0..160).filter(|&x| alpha(bytes, x, 45) > 0).count();
        assert!(
            reach(&curled) < reach(&flat),
            "{} {}",
            reach(&curled),
            reach(&flat)
        );
        // Bent the other way the sides come toward the viewer and look
        // taller than the middle.
        let toward = card(|clip| {
            clip.scale = Point::new(0.8, 0.8);
            clip.space.bend = -90.0;
        });
        let toward = drawn(place_with(
            160,
            90,
            white(80, 90),
            toward,
            cutlass_engine::DisplayQuarter::Zero,
        ));
        let tall = |bytes: &CpuBytes, x: u32| (0..90).filter(|&y| alpha(bytes, x, y) > 0).count();
        assert!(
            tall(&toward, 55) > tall(&toward, 80),
            "{:?}",
            (40..120).map(|x| tall(&toward, x)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn two_cards_on_one_wave_meet_as_a_ribbon() {
        // Two pictures side by side, each half the canvas wide, on the
        // same wave: their shared edge is pushed alike, so no row shows a
        // gap between them.
        let waved = |x: f64| {
            card(|clip| {
                clip.transform = Point::new(x, 0.0);
                clip.space.wave = 0.3;
                clip.space.wave_length = 0.7;
                clip.space.wave_phase = 40.0;
            })
        };
        let left = drawn(place_with(
            160,
            90,
            white(80, 90),
            waved(-0.5),
            cutlass_engine::DisplayQuarter::Zero,
        ));
        let right = drawn(place_with(
            160,
            90,
            white(80, 90),
            waved(0.5),
            cutlass_engine::DisplayQuarter::Zero,
        ));
        let mut rows = 0;
        for y in 0..90 {
            let covered = |x: u32| alpha(&left, x, y) > 0 || alpha(&right, x, y) > 0;
            if covered(60) && covered(100) {
                rows += 1;
                assert!((60..100).all(covered), "a gap in row {y}");
            }
        }
        assert!(rows > 40, "{rows} rows");
        // And the wave moves the card: flat, the rows differ.
        let flat = drawn(place_with(
            160,
            90,
            white(80, 90),
            card(|clip| clip.transform = Point::new(-0.5, 0.0)),
            cutlass_engine::DisplayQuarter::Zero,
        ));
        assert_ne!(flat.rgba(), left.rgba());
    }
}
