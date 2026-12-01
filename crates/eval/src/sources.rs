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
/// the canvas.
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
            if !segment.visible {
                continue;
            }
            let Some(MaterialRef::Color(color)) = draft.materials.get(segment.material_id.as_str())
            else {
                continue;
            };
            if !color.is_color_clip || color.is_gradient {
                continue;
            }
            let Some(packed) = cutlass_generated::parse_packed(&color.solid_color) else {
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
