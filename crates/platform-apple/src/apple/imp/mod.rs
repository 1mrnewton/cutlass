//! VideoToolbox, AudioToolbox, and ImageIO.

mod audio;
#[cfg(target_os = "macos")]
mod awake;
mod cf;
mod coreml;
mod image;
mod layer;
#[cfg(target_os = "macos")]
mod menu;
mod metal;
#[cfg(target_os = "macos")]
mod open;
mod queue;
mod room;
mod surface;
mod sys;
mod thread;
mod video;
#[cfg(target_os = "macos")]
mod window;

use cutlass_decode::{CodecId, DecodeFactory};
use cutlass_encode::EncodeFactory;

#[cfg(target_os = "macos")]
pub use awake::Awake;
pub use coreml::{ComputeUnits, CoreMlError, CoreMlModel, os_version};
pub use image::{decode_file, encode_file};
pub use layer::MetalLayer;
#[cfg(target_os = "macos")]
pub use menu::menu_keys_shown_only;
pub use metal::import_surface;
#[cfg(target_os = "macos")]
pub use open::{listen_for_opened_files, take_opened_files, wake_on_opened_files};
pub use queue::{OutputQueue, QueueError, StreamSink};
pub use room::free_room;
pub use thread::run_at_interface_priority;
pub use video::{release_buffer, to_cpu, with_pixel_buffer};
#[cfg(target_os = "macos")]
pub use window::window_buttons_at_right;

pub fn register_decoders(factory: &mut DecodeFactory) {
    register_decoders_with(factory, true);
}

/// `video` false leaves the picture decoders out, so the factory asks the
/// next opener for those ids. Audio and still decoders are registered either way.
pub fn register_decoders_with(factory: &mut DecodeFactory, video: bool) {
    if video {
        for id in VIDEO {
            factory.register(id, video::open_decoder);
        }
    }
    for id in AUDIO {
        factory.register(id, audio::open_decoder);
    }
    for id in STILL_DECODE {
        factory.register(id, image::open_decoder);
    }
}

/// As [`register_decoders_with`], but a 4:2:0 picture stays in its
/// IOSurface as a [`cutlass_decode::Surface`], for a renderer that imports
/// it with [`import_surface`].
pub fn register_surface_decoders_with(factory: &mut DecodeFactory, video: bool) {
    if video {
        for id in VIDEO {
            factory.register(id, video::open_surface_decoder);
        }
    }
    register_decoders_with(factory, false);
}

pub fn register_encoders(factory: &mut EncodeFactory) {
    register_encoders_with(factory, true);
}

/// `video` false leaves the picture encoders out, so the factory asks the
/// next opener for those ids. Audio and still encoders are registered either way.
pub fn register_encoders_with(factory: &mut EncodeFactory, video: bool) {
    if video {
        for id in VIDEO {
            factory.register(id, video::open_encoder);
        }
    }
    for id in AUDIO {
        factory.register(id, audio::open_encoder);
    }
    for id in STILL {
        factory.register(id, image::open_encoder);
    }
}

const VIDEO: [CodecId; 9] = [
    CodecId::H264,
    CodecId::Hevc,
    CodecId::Av1,
    CodecId::Vp8,
    CodecId::Vp9,
    CodecId::Mpeg4,
    CodecId::Mpeg2,
    CodecId::Mjpeg,
    CodecId::Prores,
];

const AUDIO: [CodecId; 9] = [
    CodecId::Aac,
    CodecId::Opus,
    CodecId::Mp3,
    CodecId::Flac,
    CodecId::Pcm,
    CodecId::Vorbis,
    CodecId::Alac,
    CodecId::Ac3,
    CodecId::Eac3,
];

const STILL: [CodecId; 4] = [CodecId::Jpeg, CodecId::Png, CodecId::Webp, CodecId::Gif];

/// The stills ImageIO decodes. A GIF is left to `cutlass-gif`, which keeps
/// the screen from frame to frame so an animated one plays; ImageIO gives
/// only the picture inside each packet.
const STILL_DECODE: [CodecId; 3] = [CodecId::Jpeg, CodecId::Png, CodecId::Webp];
