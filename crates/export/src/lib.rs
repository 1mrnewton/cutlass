//! Export a timeline range.
//!
//! The picture is `eval::frame`. The samples are `eval::audio_slice` on the
//! export clock. Packets are encoded through the encode factory and written
//! through the container mux trait. This crate does not decode, mix, or
//! composite on its own.
//!
//! Styled caption motion is not written to a sidecar. ASS is refused. Eval
//! does not draw text yet, so a burned caption glyph is not in the frame.

#![forbid(unsafe_code)]

mod card;
mod clip_loudness;
mod config;
mod cover;
mod format;
mod mastering;
mod movie;
mod pictures;
mod place;
mod prerender;
mod proxy;
mod run;
mod scale;
mod sidecars;
mod sound;
mod still;
mod tags;

pub use card::{
    CARD_ROWS, card_file, card_is_stale, on_black, shrink, template_preview, write_card,
};
pub use clip_loudness::{
    ClipLoudnessError, ClipsLoudness, clip_loudness, clips_loudness, normalize_gain,
};
pub use config::{
    AudioExport, DEFAULT_CEILING, ExportError, ExportRequest, GIF_SHORT_SIDES, LOSSY_HEADROOM_DB,
    MAX_EDGE, MAX_FRAMES, MAX_LOUDNESS, MAX_LOUDNESS_GAIN, MIN_LOUDNESS, ProresProfile,
    SidecarKind, SidecarRequest, VIDEO_SHORT_SIDES, canvas_short_side, coded_size, output_size,
    validate,
};
pub use cover::{COVER_ROWS, cover_image, picture_jpeg, write_cover};
pub use cutlass_audio::{Levels, MAX_CEILING_DB, MIN_CEILING_DB};
pub use format::{MovieFormat, codec_name};
pub use mastering::{
    GainMeasure, LIMITER_CEILINGS, LOUDNESS_TARGETS, PlayGain, mastered_sound, measure_mix,
    mix_request,
};
pub use movie::{
    MOVIE_SOUND, MovieLayout, MovieSources, part_path, video_bitrate, write_animation, write_movie,
    write_movie_with, write_sound,
};
pub use pictures::{PictureMovie, write_pictures, write_pictures_at};
pub use place::keep_finished;
pub use prerender::{
    PREVIEW_SIDE, read_render_name, render_key, render_name, render_request, render_side, stand_in,
};
pub use proxy::{
    DEFAULT_PROXY_SIDE, PROXY_SIDES, proxy_bitrate, proxy_draft, proxy_name, proxy_request,
    proxy_side, wants_proxy,
};
pub use run::{
    ExportResult, ExportRun, ExportedFrame, SoundMeasure, export, export_sound, frame_indexes,
    measure_sound, same_software_pixels,
};
pub use sidecars::{sidecar_text, write_sidecar};
pub use sound::file_audio;
pub use still::{
    LOOK_LONG_SIDE, LOOK_SHORT_SIDE, StillFormat, look_picture, still_picture, write_still,
};
