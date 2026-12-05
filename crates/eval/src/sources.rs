use cutlass_generated::SolidColor;
use cutlass_model::{Draft, MaterialRef, TrackAttribute};

pub(crate) struct SolidLayer {
    pub(crate) paint_layer: i32,
    pub(crate) track_index: usize,
    pub(crate) segment_index: usize,
    pub(crate) solid: SolidColor,
}

/// Solid color clips that cover part of the timeline.
///
/// A hidden track, an invisible segment, a gradient, and a color that is not
/// a packed `0xAARRGGBB` value contribute nothing. The caller sorts them
/// in the paint order ([`cutlass_model::PaintLayers`]). The solid fills
/// the canvas, faded by the clip's opacity at `time` as a picture is. A colour clip in 3D, or in a frameless compound, is a card
/// instead (see [`solid_cards`]).
pub(crate) fn solid_layers(
    draft: &Draft,
    width: u32,
    height: u32,
    time: cutlass_model::Micros,
) -> Vec<SolidLayer> {
    let painted = crate::media::painted(draft, time, (width, height));
    let mut layers = Vec::new();
    for (track_index, track) in draft.tracks.iter().enumerate() {
        if track.attribute.contains(TrackAttribute::HIDE) {
            continue;
        }
        for (segment_index, segment) in track.segments.iter().enumerate() {
            if !segment.visible || carded(draft, segment) {
                continue;
            }
            let Some(packed) =
                solid_color(draft, segment).and_then(|packed| faded(draft, segment, time, packed))
            else {
                continue;
            };
            let Ok(solid) = SolidColor::new(
                width,
                height,
                packed,
                segment.target.start,
                segment.target.duration,
            ) else {
                continue;
            };
            layers.push(SolidLayer {
                paint_layer: painted.at(track_index, segment_index),
                track_index,
                segment_index,
                solid,
            });
        }
    }
    layers
}

/// `packed` faded by `segment`'s opacity at `time`, its alpha keys and
/// animations included, every channel as a clip's picture is faded;
/// `None` when it draws nothing, or its keys or opacity do not read.
fn faded(
    draft: &Draft,
    segment: &cutlass_model::Segment,
    time: cutlass_model::Micros,
    packed: u32,
) -> Option<u32> {
    let (clip, _) = cutlass_model::animated_at(draft, segment, time)?;
    let opacity = crate::media::opacity_byte(clip.alpha)?;
    let faded = packed
        .to_be_bytes()
        .map(|channel| crate::media::mix_channel(channel, opacity));
    (faded[0] > 0).then(|| u32::from_be_bytes(faded))
}

/// Whether a colour clip is a card the camera sees: in 3D, or in a
/// frameless compound, which places its clips through its own pose.
fn carded(draft: &Draft, segment: &cutlass_model::Segment) -> bool {
    segment.clip.space.on || draft.group_pose.is_some()
}

/// The packed colour of a solid colour clip; `None` for anything else, a
/// gradient, or a colour that does not read.
fn solid_color(draft: &Draft, segment: &cutlass_model::Segment) -> Option<u32> {
    let Some(MaterialRef::Color(color)) = draft.materials.get(segment.material_id.as_str()) else {
        return None;
    };
    if !color.is_color_clip || color.is_gradient {
        return None;
    }
    cutlass_generated::parse_packed(&color.solid_color)
}

/// Colour clips in 3D covering `time`: each a card the canvas's size at
/// scale 1, placed by its clip and seen by the camera as any clip in 3D,
/// so it moves, turns, tips and recedes instead of filling the canvas.
/// In a frameless compound every colour clip is a card: a flat one is the
/// compound's canvas, placed as the compound is.
/// The card is a small picture of the canvas's shape drawn large: one
/// colour has nothing to lose, and its edges stay sharp.
pub(crate) fn solid_cards(
    draft: &Draft,
    width: u32,
    height: u32,
    time: cutlass_model::Micros,
) -> Vec<crate::text::TextLayer> {
    let painted = crate::media::painted(draft, time, (width, height));
    let mut layers = Vec::new();
    for (track_index, track) in draft.tracks.iter().enumerate() {
        if track.attribute.contains(TrackAttribute::HIDE) {
            continue;
        }
        for (segment_index, segment) in track.segments.iter().enumerate() {
            if !segment.visible || !carded(draft, segment) {
                continue;
            }
            let (start, duration) = (segment.target.start.0, segment.target.duration.0);
            if time.0 < start || start.checked_add(duration).is_none_or(|end| time.0 >= end) {
                continue;
            }
            let Some(packed) = solid_color(draft, segment) else {
                continue;
            };
            // A flat one in a frameless compound fills the compound's
            // canvas, as it fills the canvas anywhere else.
            let animated = cutlass_model::animated_at(draft, segment, time);
            // A bent or waved card is cut into strips of whole columns.
            let solid = segment.clip.space.on
                && animated
                    .as_ref()
                    .is_some_and(|(clip, _)| clip.space.is_solid());
            let transform = if segment.clip.space.on {
                animated.and_then(|(clip, uniform)| {
                    crate::media::posed_transform(draft, time, &clip, &uniform, width, height)
                })
            } else {
                crate::media::group_fill(draft, time, (width, height))
            };
            let Some(transform) = transform else {
                continue;
            };
            if transform.omitted() {
                continue;
            }
            // The canvas's shape in whole pixels as small as it goes,
            // fitted to the canvas as any picture is.
            let shared = gcd(width, height).max(1);
            let (mut w, mut h) = (width / shared, height / shared);
            // A solid card has columns enough for its strips.
            if solid && w < SOLID_COLUMNS {
                let times = SOLID_COLUMNS.div_ceil(w.max(1));
                (w, h) = (w.saturating_mul(times), h.saturating_mul(times));
            }
            let Ok(raster) = cutlass_generated::fill(w, h, packed) else {
                continue;
            };
            layers.push(crate::text::TextLayer {
                paint_layer: painted.at(track_index, segment_index),
                track_index,
                segment_index,
                placed: crate::text::PlacedText::new(raster, (width, height), transform),
            });
        }
    }
    layers
}

/// The fewest columns a thick, bent or waved colour card is drawn with.
const SOLID_COLUMNS: u32 = 64;

const fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}
