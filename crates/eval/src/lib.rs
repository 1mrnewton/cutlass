//! One immutable snapshot at one time.
//!
//! `frame` returns the composited picture. It does not write the draft.
//! A video segment opens through the caller’s reader factory. [`OpenClips`]
//! keeps that file for one draft revision and seeks it at a later time.
//! A compound segment is the inlined child draft's picture, placed with the
//! compound clip. `audio_slice` is the engine mix at that time, and a
//! compound segment contributes the child's mix. A text segment is drawn
//! when [`Fonts`] supplies the face named by `font_path`. Word columns on
//! that segment are the caption. An effect package is drawn when the
//! snapshot supplies the package store. A missing package stays off the frame.
//! The project canvas color is drawn under every layer. An absent or
//! unreadable color leaves the clear frame. A segment canvas is drawn
//! behind that segment's picture. A transition package fades the two
//! pictures that meet at its cut. A missing package stays a hard cut.

#![forbid(unsafe_code)]

mod audio;
mod canvas;
mod clean_voice;
mod edge;
mod effect;
mod enhance;
mod frame;
mod freeze;
mod glass;
mod gpu;
mod heard;
mod lottie;
mod mask_art;
mod matte;
mod media;
mod media_files;
mod model3d;
mod model_rig;
mod model_store;
mod nest;
mod nest_sound;
mod nested;
mod reframe;
mod relight;
mod removal;
mod retouch;
mod sample;
mod scenes;
mod silent;
mod sources;
mod stable;
mod steady;
mod subject;
mod text;
mod track;
mod transition;
mod worked;

pub use audio::{AudioError, MixWindow, audio_slice, audio_slice_kept};
pub use clean_voice::{
    VOICE_MODEL, VoiceAsk, VoiceAskError, VoiceClean, isolate_ask, missing_voices, voice_ask,
};
pub use cutlass_compositor::{Device, Frame};
pub use cutlass_engine::{
    ClipPcm, ClockKind, MixResult, ReaderFactory, SceneError, scene_cuts, timeline_for_source,
};
pub use cutlass_gpu::{ToneCurve, YuvMatrix, YuvTone};
pub use cutlass_model::{MatteMode, Micros};
pub use cutlass_motion::Guide;
pub use edge::EdgeField;
pub use effect::{body_bound, effect_stack, recipe_effect_clips};
pub use enhance::{
    Blend, CopyLevels, DEFLICKER_MODEL, DENOISE_MODEL, ENHANCE_MODEL, EnhanceAsk, EnhanceError,
    EnhanceFrames, INTERPOLATE_MODEL, MOTION_BLUR_MODEL, clip_copy_ask, copy_ask, enhance_ask,
    enhanced_copy, missing_copies,
};
pub use frame::{
    EvalError, Fonts, NoFonts, Snapshot, frame, frame_in, layers_in, wait_export_frame,
};
pub use freeze::{
    FREEZE_DURATION, FREEZE_EDGE, FreezeMiss, FreezePoint, FrozenImage, freeze_image, freeze_point,
    media_poster,
};
pub use glass::{GlassField, GlassPass, MAX_FIELD_EDGE, glass_field};
pub use gpu::{
    DefocusField, FrameLayers, GpuBackdrop, GpuLayer, GpuSource, IRIS_ONE, Iris, MOVE_BLUR_STEPS,
    MOVE_BLUR_TAPS, ModelFrame, ModelView, MoveBlurField, SelectionCut, YuvSamples,
};
pub use heard::{ClipAsk, Heard};
pub use mask_art::text_mask_art;
pub use matte::{
    MATTE_AUTO_MODEL, MATTE_FOLLOW_MODEL, MATTE_PEOPLE_MODEL, MATTE_PORTRAIT_MODEL, MatteAsk,
    MissingMatte, made_matte, matte_ask, matte_ask_with, missing_mattes, subject_ask,
    subject_matting,
};
pub use media::{FailedOpen, OpenClips};
pub use media_files::{MediaFile, drawn_files, heard_files, media_files};
pub use model_rig::{ModelPanel, ModelRig, ModelRoom};
pub use model_store::{
    ModelGate, has_model, held_model, lend_model, model_motions, model_problem, model_reading,
    read_model, read_model_motions, recall_models,
};
pub use model3d::{
    ModelClip, ModelMotion, model_clips, model_fills, model_layer, model_name, model_path,
    shows_model,
};
pub use nest_sound::Nests;
pub use nested::{Missing, NestedClip, nested_clips};
pub use reframe::{
    CutDraft, REFRAME_MODEL, REFRAME_RATE, ReframeAsk, missing_subjects, reframe_ask,
};
pub use relight::{RELIGHT_MODEL, RelightAsk, missing_depths, relight_ask};
pub use removal::{
    REMOVE_METHOD, REMOVE_STILL_METHOD, RemoveAsk, missing_removed, removal_ask, removal_ask_with,
};
pub use retouch::{
    FACES_LONG, FACES_MODEL, FACES_RATE, FACES_RATE_LONG, FACES_RATES, FacesAsk, FacesFound,
    faces_ask, faces_found, faces_rate, kept_faces, missing_faces, wants_faces,
};
pub use scenes::{blend_blocks, kept_cuts, scene_split_times};
pub use silent::sounds_same;
pub use stable::{
    StableAsk, StableError, camera_measured, measure_camera, missing_cameras, stable_ask,
    stable_key, steady_clip,
};
pub use subject::{SUBJECT_READ_SIDE, SubjectFinder, set_subject_finder};
pub use text::{text_ink_at, text_size, text_size_at};
pub use track::{
    BoxFinder, COLOUR_SIDE, Finders, RgbFrame, TrackAsk, TrackError, TrackSpan, path_in_clip,
    track_clip,
};

/// The source timestamp Freeze stores for the frame the clip shows at
/// `time`: where that frame sits in the clip's forward file, which the
/// still is read from.
///
/// Speed and a curve follow the playback map, and a reversed clip's time is
/// flipped inside its source range, so a still of a reversed clip holds the
/// frame under the playhead. `None` when `time` is outside the clip or the
/// clip has no source range.
#[must_use]
pub fn freeze_timestamp(
    draft: &cutlass_model::Draft,
    segment: &cutlass_model::Segment,
    time: Micros,
) -> Option<Micros> {
    let mut map = cutlass_engine::placement_of(draft, segment).ok()?;
    map.freeze = None;
    // A reversed file of its own still names the forward file's frame.
    map.reverse = segment.reverse;
    cutlass_engine::map_timeline(&map, time).ok()
}

/// Timeline time that shows `source` on `segment`.
///
/// Speed, a curve, and reverse follow the playback map. `None` when the
/// segment has no source range, or no frame in the clip is that source time.
#[must_use]
pub fn source_on_timeline(
    draft: &cutlass_model::Draft,
    segment: &cutlass_model::Segment,
    source: Micros,
) -> Option<Micros> {
    let map = cutlass_engine::placement_of(draft, segment).ok()?;
    timeline_for_source(&map, source)
}

/// The point of `segment`'s own picture under canvas pixel `x`, `y` at
/// `time`, on a `canvas` sized canvas: -1 to 1 across the picture, y up, as
/// masks and selections read it. `None` when the clip is not drawn at
/// `time`. A point off the picture lies outside -1 to 1.
#[must_use]
pub fn clip_point(
    draft: &cutlass_model::Draft,
    segment: &cutlass_model::Segment,
    time: Micros,
    canvas: (u32, u32),
    x: f64,
    y: f64,
) -> Option<(f64, f64)> {
    media::clip_frame(draft, segment, time, canvas)?.apply(x, y)
}

/// A point in `segment`'s own picture (-1 to 1 over what shows of it, y up)
/// on its media's whole frame, where a selection is made: they differ when
/// the clip is filled or cropped.
#[must_use]
pub fn whole_frame_point(
    draft: &cutlass_model::Draft,
    segment: &cutlass_model::Segment,
    (u, v): (f64, f64),
) -> (f64, f64) {
    let [a, b, c, d, e, f] = media::crop_to_whole(draft, segment);
    (a * u + b * v + c, d * u + e * v + f)
}

/// The reverse of [`whole_frame_point`]: a point on the media's whole frame
/// in `segment`'s own picture, past -1 or 1 where a fill or crop cuts it
/// off. `None` when the crop shows nothing.
#[must_use]
pub fn own_picture_point(
    draft: &cutlass_model::Draft,
    segment: &cutlass_model::Segment,
    (u, v): (f64, f64),
) -> Option<(f64, f64)> {
    let [a, b, c, d, e, f] = media::crop_to_whole(draft, segment);
    let det = a * e - b * d;
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let (u, v) = (u - c, v - f);
    Some(((e * u - b * v) / det, (a * v - d * u) / det))
}

/// The map from a canvas pixel to `segment`'s own picture (-1 to 1 each
/// way, y up) at `time`, as `((a·x + b·y + c) / w, (d·x + e·y + f) / w)`
/// with `w = g·x + h·y + i`, positive in front of the camera: the frame a
/// mask is measured in, flat or seen in 3D. `None` when the clip is not
/// drawn then.
#[must_use]
pub fn clip_frame(
    draft: &cutlass_model::Draft,
    segment: &cutlass_model::Segment,
    time: Micros,
    canvas: (u32, u32),
) -> Option<[f64; 9]> {
    Some(media::clip_frame(draft, segment, time, canvas)?.0)
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Draft, Micros, Segment, TimeRange};

    use super::{clip_point, freeze_timestamp};

    #[test]
    fn a_freeze_timestamp_follows_speed_and_reverse() {
        let draft = Draft::empty("D");
        let mut segment = Segment::new("a", "media", TimeRange::new(0, 2_000_000));
        segment.source_range = Some(TimeRange::new(0, 2_000_000));
        assert_eq!(
            freeze_timestamp(&draft, &segment, Micros(500_000)),
            Some(Micros(500_000))
        );
        assert_eq!(freeze_timestamp(&draft, &segment, Micros(2_000_000)), None);
        segment.speed = 2.0;
        segment.target.duration = Micros(1_000_000);
        assert_eq!(
            freeze_timestamp(&draft, &segment, Micros(400_000)),
            Some(Micros(800_000))
        );
        segment.reverse = true;
        segment.speed = 1.0;
        segment.target.duration = Micros(1_000);
        segment.source_range = Some(TimeRange::new(0, 1_000));
        assert_eq!(
            freeze_timestamp(&draft, &segment, Micros(250)),
            Some(Micros(749))
        );
    }

    #[test]
    fn a_canvas_point_maps_into_the_clip_and_follows_its_move() {
        let mut draft = Draft::empty("D");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        let mut video = cutlass_model::MaterialVideo::new("v");
        video.width = 1920;
        video.height = 1080;
        draft.materials.videos.push(video);
        let mut segment = Segment::new("a", "v", TimeRange::new(0, 1_000_000));
        let at = |segment: &Segment, x: f64, y: f64| {
            let (u, v) = clip_point(&draft, segment, Micros(0), (1920, 1080), x, y).unwrap();
            ((u * 1000.0).round() / 1000.0, (v * 1000.0).round() / 1000.0)
        };
        assert_eq!(at(&segment, 960.0, 540.0), (0.0, 0.0));
        assert_eq!(at(&segment, 0.0, 0.0), (-1.0, 1.0));
        assert_eq!(at(&segment, 1920.0, 1080.0), (1.0, -1.0));
        // Moved right by half the canvas, the clip's centre is under 1440.
        segment.clip.transform.x = 0.5;
        assert_eq!(at(&segment, 1440.0, 540.0), (0.0, 0.0));
        assert!(at(&segment, 100.0, 540.0).0 < -1.0);
    }

    #[test]
    fn a_filled_clip_measures_its_masks_over_what_shows() {
        // A wide photo filling a tall canvas: its sides are cut away, so
        // the canvas edges are the edges of what is drawn and a mask of
        // height 2 covers the whole frame, not a strip of it.
        let mut draft = Draft::empty("D");
        draft.canvas_config.width = 720;
        draft.canvas_config.height = 1280;
        let mut video = cutlass_model::MaterialVideo::new("v");
        video.width = 640;
        video.height = 429;
        video.crop = cutlass_model::Crop::window((720.0, 1280.0), (640.0, 429.0), (0.5, 0.5))
            .expect("window");
        draft.materials.videos.push(video);
        let segment = Segment::new("a", "v", TimeRange::new(0, 1_000_000));
        let at = |x: f64, y: f64| {
            // The cropped picture is whole pixels (241.3 wide becomes 241),
            // so the frame is true to a hundredth.
            let (u, v) = clip_point(&draft, &segment, Micros(0), (720, 1280), x, y).unwrap();
            ((u * 100.0).round() / 100.0, (v * 100.0).round() / 100.0)
        };
        assert_eq!(at(360.0, 640.0), (0.0, 0.0));
        assert_eq!(at(0.0, 0.0), (-1.0, 1.0));
        assert_eq!(at(720.0, 1280.0), (1.0, -1.0));
    }

    #[test]
    fn a_filled_clip_shows_the_middle_of_its_whole_frame() {
        let mut draft = Draft::empty("D");
        draft.canvas_config.width = 100;
        draft.canvas_config.height = 100;
        draft.materials.videos.push(cutlass_model::MaterialVideo {
            id: "wide".into(),
            width: 200,
            height: 100,
            ..cutlass_model::MaterialVideo::default()
        });
        draft.tracks[0].id = "main".into();
        draft.tracks[0]
            .segments
            .push(Segment::new("s", "wide", TimeRange::new(0, 1_000_000)));
        let near =
            |(a, b): (f64, f64), (c, d): (f64, f64)| (a - c).abs() < 1e-9 && (b - d).abs() < 1e-9;
        let segment = draft.tracks[0].segments[0].clone();
        assert!(near(
            super::whole_frame_point(&draft, &segment, (1.0, 0.5)),
            (1.0, 0.5)
        ));
        let mut session = cutlass_session::Session::open(draft);
        session
            .apply(
                0,
                &[cutlass_session::Request::SetFit {
                    segment_id: "s".into(),
                    fit: cutlass_session::CanvasFit::Fill,
                    focus: None,
                }],
            )
            .unwrap();
        let draft = session.draft();
        let segment = &draft.tracks[0].segments[0];
        // The canvas shows the middle half of the frame's width.
        let right = super::whole_frame_point(draft, segment, (1.0, 0.0));
        let corner = super::whole_frame_point(draft, segment, (-1.0, 1.0));
        assert!(near(right, (0.5, 0.0)), "{right:?}");
        assert!(near(corner, (-0.5, 1.0)), "{corner:?}");
        // And back, past the edge for what the crop hides.
        let own = |point| super::own_picture_point(draft, segment, point).unwrap();
        assert!(near(own(corner), (-1.0, 1.0)));
        assert!(near(own((1.0, 0.0)), (2.0, 0.0)));
    }
}
