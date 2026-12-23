//! The shape of the clip a mask is measured on.

use cutlass_model::{Crop, Draft, MaterialRef, Micros, Segment, shape_style_at};

/// How many times as wide as it is tall `segment`'s own picture is at
/// timeline `time`: what its masks' frame spans, before the clip is scaled,
/// turned or put in 3D, all of which a mask goes through with its clip. A
/// video or photo is what its crop leaves of it, a shape its own size as
/// keyed, and anything else (a title, a compound, an adjustment layer, an
/// effect) the canvas, whose frame it has. A 3D model has no flat picture, so
/// its masks are on the canvas too.
#[must_use]
pub fn clip_aspect(draft: &Draft, segment: &Segment, time: Micros) -> f32 {
    let sides = match draft.materials.get(segment.material_id.as_str()) {
        Some(MaterialRef::Video(video))
            if video.width > 0 && video.height > 0 && !video.is_model() =>
        {
            Some(cropped(
                video.crop,
                video.crop_scale,
                (f64::from(video.width), f64::from(video.height)),
            ))
        }
        Some(MaterialRef::Shape(stored)) => {
            let keyed = shape_style_at(stored, segment, &draft.keyframe_graph_list, time);
            let (width, height) = keyed.as_ref().unwrap_or(stored).size();
            Some((width.abs(), height.abs()))
        }
        _ => None,
    };
    let canvas = (
        f64::from(draft.canvas_config.width),
        f64::from(draft.canvas_config.height),
    );
    let (width, height) = sides.unwrap_or(canvas);
    let aspect = width / height;
    if aspect.is_finite() && aspect > 0.0 {
        #[allow(clippy::cast_possible_truncation)]
        let aspect = aspect as f32;
        aspect
    } else {
        1.0
    }
}

/// The pixels a crop leaves of a `whole` picture, whole pixels as they are
/// drawn; all of it for no crop or one with no area.
fn cropped(crop: Crop, scale: f64, whole: (f64, f64)) -> (f64, f64) {
    let scale = if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    };
    let edge = |x: f64, y: f64| (x * whole.0).hypot(y * whole.1) / scale;
    let across = edge(
        crop.upper_right_x - crop.upper_left_x,
        crop.upper_right_y - crop.upper_left_y,
    );
    let down = edge(
        crop.lower_left_x - crop.upper_left_x,
        crop.lower_left_y - crop.upper_left_y,
    );
    if across.is_finite() && down.is_finite() && across >= 1.0 && down >= 1.0 {
        (across.round(), down.round())
    } else {
        whole
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::{MaterialVideo, TimeRange};

    use super::*;

    #[test]
    fn a_clips_shape_is_what_its_crop_leaves() {
        let mut draft = Draft::empty("d");
        draft.canvas_config.width = 1080;
        draft.canvas_config.height = 1920;
        let mut video = MaterialVideo::new("v");
        video.width = 1600;
        video.height = 900;
        draft.materials.videos.push(video);
        let segment = Segment::new("s", "v", TimeRange::new(0, 1_000_000));
        let at = |draft: &Draft| clip_aspect(draft, &segment, Micros(0));
        assert!((at(&draft) - 16.0 / 9.0).abs() < 1e-6);
        draft.materials.videos[0].crop = Crop {
            upper_left_x: 0.25,
            upper_left_y: 0.0,
            upper_right_x: 0.75,
            upper_right_y: 0.0,
            lower_left_x: 0.25,
            lower_left_y: 1.0,
            lower_right_x: 0.75,
            lower_right_y: 1.0,
        };
        assert!((at(&draft) - 800.0 / 900.0).abs() < 1e-6);
        // A picture of no known size is measured on the canvas.
        draft.materials.videos[0].width = 0;
        assert!((at(&draft) - 9.0 / 16.0).abs() < 1e-6);
        draft.canvas_config.height = 0;
        assert!((at(&draft) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_3d_models_masks_are_measured_on_the_canvas() {
        let mut draft = Draft::empty("d");
        draft.canvas_config.width = 1080;
        draft.canvas_config.height = 1920;
        let mut video = MaterialVideo::new("v");
        video.path = "robot.glb".to_owned();
        (video.width, video.height) = (1600, 900);
        draft.materials.videos.push(video);
        let segment = Segment::new("s", "v", TimeRange::new(0, 1_000_000));
        let aspect = clip_aspect(&draft, &segment, Micros(0));
        assert!((aspect - 9.0 / 16.0).abs() < 1e-6, "{aspect}");
    }
}
