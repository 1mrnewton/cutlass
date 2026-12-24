//! The preview session.
//!
//! The editor sends a playhead time. Seeking and scrubbing call
//! [`cutlass_eval::frame`] for that time and keep the CPU readback. Playback
//! does not register a container. [`Player`] holds the reader factory `frame`
//! opens and keeps those files open across seeks. The engine maps time and
//! caches decoded pictures.
//!
//! Linux has no output device. Playback stays silent until one exists. That
//! silence is not a missing build, and it is not a failed open. Pictures
//! still present. A missing device is [`AudioGap`], not a panic.
//!
//! Apple plays through Core Audio. Windows plays through WASAPI. Android
//! plays through AAudio.

#![forbid(unsafe_code)]

mod angle_frames;
mod apple;
mod faces;
mod film;
mod film_cache;
mod master;
mod media_paths;
mod meter;
mod mixer;
mod own_fonts;
mod playhead;
mod present;
mod preview;
mod same_sound;
mod transport;
mod wave;

pub use angle_frames::{
    AngleFrames, WALL_READ_AHEAD, WallAsk, WallPace, WallPicture, WallScene, inside_at,
};
pub use apple::{
    AudioGap, AudioHost, AudioOutput, AudioSink, CopyOutcome, RATE as PREVIEW_RATE, StreamClock,
};
pub use cutlass_engine::{Thumb, ThumbKey, Thumbnails, Waveforms};
pub use faces::{
    AxisError, FaceTable, FontAxis, Han, MAX_FACE_BYTES, MAX_FACES, PREFERRED_FACES, SharedFace,
    face_label, matching_faces,
};
pub use film::{FilmCell, film_cells, media_file};
pub use film_cache::{FILM_CACHE_BYTES, FilmCache};
pub use master::PlayMastering;
pub use media_paths::{FindMedia, KnownMedia, MediaPaths};
pub use meter::{
    ChannelReading, FALL_DB_PER_SECOND, HOLD as METER_HOLD, LevelMeter, METER_FLOOR_DB, level_db,
    meter_fraction, window_peak,
};
pub use mixer::{LEAD as MIX_LEAD, MixJob, Mixer, WINDOW as MIX_WINDOW, mastered_mix};
pub use own_fonts::{FontFile, FontFileError, missing_fonts, missing_fonts_note};
pub use playhead::{Player, PlayheadError, Readback, Tick};
pub use present::{FrameCache, PresentError, Presentation};
pub use preview::{PLAY_FRAMES, PreviewMix, preview_frames, queue_mix};
pub use transport::{Program, Ticked, Transport};
pub use wave::{ClipWave, WaveFile, clip_wave, clip_wave_from};

/// The longest edge, in pixels, preview makes a photo's picture at.
///
/// Preview shows a picture no larger than its window, and a 12 megapixel
/// photo is 46 MB at full size: eight of them, decoded once each, came near
/// an iPhone's memory limit. At 2048 a photo is about 12 MB and stays sharp
/// in a full-screen preview of a 1440p display or a zoom to twice the fit on
/// a phone. Export opens its own clips and draws every photo at full size.
pub const PREVIEW_STILL_EDGE: u32 = 2048;

/// Open clips for preview: photos at [`PREVIEW_STILL_EDGE`].
pub(crate) fn preview_clips() -> cutlass_eval::OpenClips {
    let mut clips = cutlass_eval::OpenClips::new();
    clips.set_still_edge(PREVIEW_STILL_EDGE);
    clips
}

#[cfg(test)]
pub(crate) fn color_session(duration_us: i64, segment_us: i64) -> cutlass_session::Session {
    use cutlass_model::{Draft, MaterialColorConfig, Micros, Segment, TimeRange};

    let mut draft = Draft::empty("draft");
    draft.canvas_config.width = 2;
    draft.canvas_config.height = 1;
    draft.duration = Micros(duration_us);
    draft.materials.material_colors.push(MaterialColorConfig {
        id: "color".into(),
        is_color_clip: true,
        solid_color: "0xFF336699".to_owned(),
        ..MaterialColorConfig::default()
    });
    draft.tracks[0].segments.push(Segment::new(
        "segment",
        "color",
        TimeRange::new(0, segment_us),
    ));
    cutlass_session::Session::open(draft)
}

/// `name` at the top of the disk: a full path on this system, which `/name`
/// is not on Windows.
#[cfg(test)]
pub(crate) fn rooted(name: &str) -> String {
    if cfg!(windows) {
        format!("C:\\{name}")
    } else {
        format!("/{name}")
    }
}
