//! Switching the camera a multi-camera clip shows, while it is on screen.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use cutlass_codec::CodecId;
use cutlass_decode::{CodecError, CodecParams, Decoder, Output, Packet, StillOutput};
use cutlass_model::{Angle, Draft, MaterialDraft, MaterialVideo, Micros, Multicam};
use cutlass_model::{Segment, TimeRange, Track};
use cutlass_png::PngDecoder;
use cutlass_session::Request;
use cutlass_store::Folder;

use super::tests::{Temp, shell};
use super::{AudioHost, Shell};

const LENGTH: i64 = 4_000_000;
/// The photo this wide decodes only once [`LET_THROUGH`] is set.
const SLOW: u32 = 6;
static LET_THROUGH: AtomicBool = AtomicBool::new(false);

struct SlowPng(PngDecoder);

impl Decoder for SlowPng {
    fn codec(&self) -> CodecId {
        CodecId::Png
    }

    fn push(&mut self, packet: &Packet) -> Result<Vec<Output>, CodecError> {
        self.0.push(packet)
    }

    fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
        self.0.drain()
    }

    fn reset(&mut self) {
        self.0.reset();
    }

    fn decode_picture(&mut self, packet: &Packet) -> Result<Vec<StillOutput>, CodecError> {
        // The width is in a PNG's first chunk, 16 bytes in.
        let slow = packet.data.get(16..20) == Some(&SLOW.to_be_bytes()[..]);
        while slow && !LET_THROUGH.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }
        self.0.decode_picture(packet)
    }
}

fn open_slow(params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
    Ok(Box::new(SlowPng(PngDecoder::open(params)?)))
}

/// Two cameras, a red photo and a blue one that is slow to decode, in one
/// clip that shows the red.
fn cameras(folder: &Path) -> Draft {
    let mut inside = Draft::empty("inside");
    inside.canvas_config.width = 64;
    inside.canvas_config.height = 64;
    inside.duration = Micros(LENGTH);
    inside.tracks.clear();
    let mut angles = Vec::new();
    for (name, size, colour) in [
        ("red", 8, [255, 0, 0, 255]),
        ("blue", SLOW, [0, 0, 255, 255]),
    ] {
        let path = folder.join(format!("{name}.png"));
        image::RgbaImage::from_pixel(size, size, image::Rgba(colour))
            .save(&path)
            .unwrap();
        let mut video = MaterialVideo::new(format!("{name}-file"));
        video.kind = "photo".to_owned();
        video.path = path.display().to_string();
        video.duration = Micros(LENGTH);
        inside.materials.videos.push(video);
        let mut row = Track::main(name);
        row.segments
            .push(clip(name, &format!("{name}-file"), LENGTH));
        inside.tracks.push(row);
        angles.push(Angle {
            id: name.to_owned(),
            track: name.into(),
            ..Angle::default()
        });
    }
    let mut material = MaterialDraft::compound("cams".into(), "Cameras", inside);
    material.multicam = Some(Multicam {
        angles,
        ..Multicam::default()
    });
    let mut draft = Draft::empty("outer");
    draft.canvas_config.width = 64;
    draft.canvas_config.height = 64;
    draft.duration = Micros(LENGTH);
    draft.materials.drafts.push(material);
    let mut cut = clip("cut", "cams", LENGTH);
    cut.angle = Some("red".to_owned());
    draft.tracks[0].segments.push(cut);
    draft
}

fn clip(id: &str, material: &str, length: i64) -> Segment {
    let mut clip = Segment::new(id, material, TimeRange::new(0, length));
    clip.source_range = Some(TimeRange::new(0, length));
    clip
}

/// The colour in the middle of the canvas.
fn middle(desktop: &Shell) -> [u8; 4] {
    let gpu = desktop.gpu.as_ref().unwrap();
    let [width, height] = gpu.current().unwrap().1;
    let at = ((height / 2 * width + width / 2) * 4) as usize;
    gpu.read().unwrap()[at..at + 4].try_into().unwrap()
}

#[test]
fn a_switch_to_a_camera_not_decoded_yet_keeps_the_picture_before_it() {
    let instance =
        eframe::wgpu::Instance::new(eframe::wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(state) = pollster::block_on(eframe::egui_wgpu::RenderState::create(
        &eframe::egui_wgpu::WgpuConfiguration::default(),
        &instance,
        None,
        eframe::egui_wgpu::RendererOptions::default(),
    )) else {
        eprintln!("skipped: no GPU");
        return;
    };
    let temp = Temp::new();
    Folder::new(cameras(&temp.path)).save(&temp.path).unwrap();
    let mut desktop = shell();
    let mut decoders = cutlass_decode::DecodeFactory::new();
    decoders.register(CodecId::Png, open_slow);
    desktop.set_readers(crate::readers::readers_with(decoders));
    desktop.open_folder(&temp.path).unwrap();
    desktop.attach_gpu(&state);
    desktop.preview_texture().unwrap().expect("first frame");
    assert!(
        !desktop.preview_pending(),
        "the first picture is waited for"
    );
    assert_eq!(middle(&desktop), [255, 0, 0, 255]);

    desktop.play();
    desktop.advance(500_000);
    let at = desktop.playhead;
    desktop
        .apply(Request::SwitchAngle {
            segment_id: "cut".into(),
            at,
            angle: "blue".to_owned(),
            right_id: "after".into(),
        })
        .unwrap();
    for _ in 0..5 {
        desktop.advance(16_000);
        let started = Instant::now();
        desktop.preview_texture().unwrap().expect("held frame");
        assert!(started.elapsed() < Duration::from_secs(2), "it waited");
        assert!(desktop.preview_pending(), "it asks again");
        assert_eq!(middle(&desktop), [255, 0, 0, 255], "never black");
    }
    LET_THROUGH.store(true, Ordering::Release);
    let mut paints = 0;
    while desktop.preview_pending() {
        std::thread::sleep(Duration::from_millis(2));
        desktop.preview_texture().unwrap().expect("frame");
        paints += 1;
        assert!(paints < 5_000, "the camera never came");
    }
    assert_eq!(middle(&desktop), [0, 0, 255, 255]);
}

#[test]
fn a_switch_and_a_change_of_volume_run_the_sound_on() {
    let temp = Temp::new();
    Folder::new(cameras(&temp.path)).save(&temp.path).unwrap();
    let mut desktop = shell();
    desktop.open_folder(&temp.path).unwrap();
    desktop.open_preview_audio(AudioHost::current());
    if desktop.transport.output().clock().is_none() {
        eprintln!("skipped: no audio device");
        return;
    }
    desktop.play();
    assert!(desktop.transport.is_streaming());
    let mut last = Instant::now();
    let mut step = |desktop: &mut Shell| {
        std::thread::sleep(Duration::from_micros(16_667));
        let now = Instant::now();
        let elapsed = i64::try_from(now.duration_since(last).as_micros()).unwrap();
        last = now;
        desktop.advance(elapsed);
    };
    let started = Instant::now();
    while desktop
        .transport
        .heard_frames()
        .is_none_or(|frames| frames < 9_600)
    {
        assert!(started.elapsed() < Duration::from_secs(30), "no sound");
        step(&mut desktop);
    }
    let revision = |desktop: &Shell| desktop.session.as_ref().unwrap().revision();
    // The switch, then its undo: neither starts the sound over.
    let at = desktop.playhead;
    let request = Request::SwitchAngle {
        segment_id: "cut".into(),
        at,
        angle: "blue".to_owned(),
        right_id: "after".into(),
    };
    let mut heard = desktop.transport.heard_frames();
    desktop.apply(request).unwrap();
    step(&mut desktop);
    assert_eq!(desktop.transport.mix_revision(), Some(revision(&desktop)));
    assert!(desktop.transport.heard_frames() >= heard, "it ran on");
    heard = desktop.transport.heard_frames();
    desktop.undo().unwrap();
    step(&mut desktop);
    assert_eq!(desktop.transport.mix_revision(), Some(revision(&desktop)));
    assert!(desktop.transport.heard_frames() >= heard, "it ran on");
    // A change that is heard goes on in the same stream too.
    heard = desktop.transport.heard_frames();
    desktop
        .apply(Request::SetVolume {
            segment_id: "cut".into(),
            volume: 0.5,
        })
        .unwrap();
    step(&mut desktop);
    assert_eq!(desktop.transport.mix_revision(), Some(revision(&desktop)));
    assert!(desktop.transport.heard_frames() >= heard, "it ran on");
    desktop.pause();
}
