//! 3D models: a clip whose picture is a mesh its camera looks at.
//!
//! The model stands in the canvas's space where the clip's card would be,
//! with a depth of its own, and the renderer's mesh pass draws it from
//! there. Only a GPU draws one.

use std::sync::Arc;

use cutlass_glb::{Model, Pose};
use cutlass_gpu::Placement;
use cutlass_model::{Draft, Micros, Segment};

use crate::gpu::{GpuLayer, GpuSource, ModelFrame, ModelLight};
use crate::media::{model_transform, model_view};

/// `segment`, a clip of `draft`, at `time` as `model` in `pose`, on a canvas
/// this size. The model fits the card of a `picture` wide and tall picture,
/// as a photo that size would lie, and moves with the clip's keyframes, its
/// camera and the frameless compound it is in. `None` when nothing of it
/// shows: a clip faded out or scaled to nothing.
#[must_use]
pub fn model_layer(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    canvas: (u32, u32),
    picture: (u32, u32),
    model: Arc<Model>,
    pose: Pose,
) -> Option<GpuLayer> {
    let (clip, uniform) = cutlass_model::animated_at(draft, segment, time)?;
    let transform = model_transform(draft, time, &clip, &uniform, canvas)?;
    if transform.omitted() {
        return None;
    }
    let view = model_view(transform, picture, &model.bounds, canvas)?;
    Some(GpuLayer {
        source: GpuSource::Model(Arc::new(ModelFrame {
            model,
            pose,
            view,
            light: ModelLight::default(),
        })),
        placement: Placement {
            opacity: f64::from(transform.opacity()) / 255.0,
            ..Placement::canvas(canvas.0, canvas.1)
        },
        backdrop: None,
    })
}
