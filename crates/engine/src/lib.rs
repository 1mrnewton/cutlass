//! The media graph under the draft.
//!
//! The shell registers container and decoder implementations. This crate
//! opens them, maps timeline time, caches pictures, and mixes audio.
//! Timeline thumbnails and waveforms are read on their own threads, and a
//! lookup never decodes. Nested playback is not in this crate.

#![forbid(unsafe_code)]

mod ahead;
mod cache;
mod clock;
mod error;
mod kept;
mod map;
mod mix;
mod reader;
mod scene;
mod source;
mod thumbs;
mod waves;

pub use ahead::{BEHIND, size_behind_for};
pub use cache::{FrameWindow, MAX_WINDOW};
pub use clock::{ClockKind, MediaClock};
pub use cutlass_container::DisplayQuarter;
pub use error::EngineError;
pub use map::{
    MapError, MapSpeed, TimelineMap, contributes_sound, is_graphic, map_timeline, mean_speed,
    media_path, micros_to_ticks, original_sound_is_separate, placement_of, speed_at,
    ticks_to_micros, timeline_for_source,
};
pub use mix::{
    AudioSample, ClipPart, ClipPcm, ClipRole, Mix, MixClip, MixResult, MixSpan, clip_part,
    clip_volume, mix_inputs, render, track_is_muted, volume_at,
};
pub use reader::{
    DecodedFrame, HeldFrame, Media, MediaInfo, PcmReady, ReaderFactory, Recorded, RecordedTimecode,
    Steer, StreamReport,
};
pub use scene::{SCENE_CELLS, SCENE_SCORE, SceneError, cut_times, scene_cuts};
pub use source::{
    SegmentPlan, VideoSource, decoded_picture, media_in_project, open_plan, open_segment,
    open_segment_from, open_segment_in, segment_plan_from, segment_plan_in,
};
pub use thumbs::{
    MAX_FRAME_ROWS, MAX_FRAMES, MAX_THUMB_BYTES, MAX_THUMBS, THUMB_HEIGHT, Thumb, ThumbCache,
    ThumbDrawer, ThumbKey, Thumbnails, frames_of,
};
pub use waves::{BUCKETS_PER_SECOND, Peaks, Waveforms};

#[cfg(test)]
mod tests;
