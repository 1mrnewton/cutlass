//! A still photo draws the same frame on the GPU path as on the CPU, and
//! takes the GPU path: placed as RGBA, not read again for every canvas
//! pixel on the CPU each frame.

#![cfg(test)]

use std::fs::File;
use std::path::{Path, PathBuf};

use cutlass_codec::CodecId;
use cutlass_container::{Demux, Input, OpenError, Probe, ProbeResult};
use cutlass_decode::{CodecError, CodecParams, Decoder};
use cutlass_eval::{GpuSource, Micros, OpenClips, ReaderFactory, Snapshot};
use cutlass_model::{Draft, MaterialVideo, Segment, TimeRange};
use cutlass_png::PngDecoder;
use cutlass_render::Renderer;
use cutlass_renderer_software::SoftwareDevice;
use cutlass_still::{StillDemux, StillProbe, still_limits};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 40;

fn renderer() -> Option<Renderer> {
    let renderer = Renderer::for_test().expect("a GPU is required");
    if renderer.is_none() {
        eprintln!("skipped: no GPU");
    }
    renderer
}

fn probe_still(header: &[u8]) -> ProbeResult {
    StillProbe.probe(header)
}

fn open_still(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let file = File::open(path).map_err(|error| OpenError::Source {
        message: error.to_string(),
    })?;
    let len = file
        .metadata()
        .map_err(|error| OpenError::Source {
            message: error.to_string(),
        })?
        .len();
    Ok(Box::new(StillDemux::open(Input::random(
        file,
        len,
        still_limits(),
    ))?))
}

fn open_png(params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
    Ok(Box::new(PngDecoder::open(params)?))
}

fn stills() -> ReaderFactory {
    let mut factory = ReaderFactory::new();
    factory.register_container(probe_still, open_still);
    factory.decoders_mut().register(CodecId::Png, open_png);
    factory
}

/// An 8-bit grey PNG of `grey`, `width` pixels a row, stored uncompressed.
fn grey_png(width: u32, height: u32, grey: &[u8]) -> Vec<u8> {
    fn crc(bytes: &[u8]) -> u32 {
        let mut crc = 0xffff_ffff_u32;
        for byte in bytes {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                crc = if crc & 1 == 1 {
                    (crc >> 1) ^ 0xedb8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }
    fn chunk(out: &mut Vec<u8>, kind: &[u8], data: &[u8]) {
        out.extend_from_slice(&u32::try_from(data.len()).unwrap().to_be_bytes());
        let mut body = kind.to_vec();
        body.extend_from_slice(data);
        out.extend_from_slice(&body);
        out.extend_from_slice(&crc(&body).to_be_bytes());
    }
    let mut raw = Vec::new();
    for row in grey.chunks(width as usize) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let (mut a, mut b) = (1_u32, 0_u32);
    for byte in &raw {
        a = (a + u32::from(*byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    let mut zlib = vec![0x78, 0x01, 1];
    let len = u16::try_from(raw.len()).unwrap();
    zlib.extend_from_slice(&len.to_le_bytes());
    zlib.extend_from_slice(&(!len).to_le_bytes());
    zlib.extend_from_slice(&raw);
    zlib.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut header = Vec::new();
    header.extend_from_slice(&width.to_be_bytes());
    header.extend_from_slice(&height.to_be_bytes());
    header.extend_from_slice(&[8, 0, 0, 0, 0]);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    chunk(&mut out, b"IHDR", &header);
    chunk(&mut out, b"IDAT", &zlib);
    chunk(&mut out, b"IEND", &[]);
    out
}

/// A photo `width` by `height` of fine stripes over a slope, written to
/// a folder of its own.
fn photo(label: &str, width: u32, height: u32) -> PathBuf {
    let folder =
        std::env::temp_dir().join(format!("cutlass-stills-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).expect("folder");
    let grey: Vec<u8> = (0..height)
        .flat_map(|y| {
            (0..width).map(move |x| {
                let stripe = if (x / 2 + y / 3) % 2 == 0 { 70 } else { 0 };
                (x * 150 / width + stripe) as u8
            })
        })
        .collect();
    let path = folder.join("photo.png");
    std::fs::write(&path, grey_png(width, height, &grey)).expect("photo");
    path
}

/// The photo at `path`, shrunk, turned and moved off the middle of a dark
/// canvas, as a drag on the preview leaves it.
fn placed(path: &Path) -> Draft {
    let mut draft = Draft::empty("draft");
    draft.canvas_config.width = WIDTH as i32;
    draft.canvas_config.height = HEIGHT as i32;
    draft.canvas_config.background = Some("#202020".to_owned());
    let mut video = MaterialVideo::new("photo");
    video.path = path.display().to_string();
    draft.materials.videos.push(video);
    let mut segment = Segment::new("photo", "photo", TimeRange::new(0, 1_000_000));
    segment.source_range = Some(TimeRange::new(0, 1_000_000));
    segment.clip.scale = cutlass_model::Point::new(0.7, 0.7);
    segment.clip.transform = cutlass_model::Point::new(0.15, -0.1);
    segment.clip.rotation = 9.0;
    draft.tracks[0].segments.push(segment);
    draft
}

/// The frame on both paths, and the GPU layers' sources.
fn both(renderer: &Renderer, draft: &Draft) -> (Vec<u8>, Vec<u8>, Vec<GpuSource>) {
    let media = stills();
    let snapshot = Snapshot::new(draft);
    let mut device = SoftwareDevice::new();
    let mut clips = OpenClips::new();
    let (width, height) = (
        draft.canvas_config.width.cast_unsigned(),
        draft.canvas_config.height.cast_unsigned(),
    );
    let cpu = cutlass_eval::frame(&snapshot, Micros(0), &mut device, &media, &mut clips, 0)
        .expect("cpu frame");
    let layers = cutlass_eval::layers_in(
        &snapshot,
        Micros(0),
        &mut device,
        &media,
        &mut clips,
        0,
        None,
    )
    .expect("layers");
    let canvas = renderer.canvas(width, height).expect("canvas");
    renderer.draw_frame(&canvas, &layers).expect("draw");
    let sources = layers
        .layers
        .iter()
        .map(|layer| layer.source.clone())
        .collect();
    (renderer.read(&canvas).expect("read"), cpu.rgba, sources)
}

/// Every byte within two of the CPU's and nearly all within one.
fn agree(label: &str, gpu: &[u8], cpu: &[u8]) {
    assert_eq!(gpu.len(), cpu.len(), "{label}");
    let mut near = 0;
    for (index, (a, b)) in gpu.iter().zip(cpu).enumerate() {
        let off = a.abs_diff(*b);
        assert!(
            off <= 2,
            "{label}: byte {index} (pixel {}, {}) is {a} on the GPU and {b} on the CPU",
            (index / 4) as u32 % WIDTH,
            (index / 4) as u32 / WIDTH,
        );
        near += usize::from(off <= 1);
    }
    assert!(
        near * 100 >= gpu.len() * 98,
        "{label}: {near} bytes within one"
    );
}

#[test]
fn a_placed_photo_matches_on_the_gpu_at_any_size() {
    let Some(renderer) = renderer() else { return };
    // Larger than the canvas, read many times a drawn pixel; about its
    // size; and smaller, stretched.
    for (label, width, height) in [("large", 240, 150), ("even", 64, 40), ("small", 23, 17)] {
        let path = photo(label, width, height);
        let (gpu, cpu, sources) = both(&renderer, &placed(&path));
        // Over the canvas fill, the photo is one RGBA layer of its own
        // size, not a canvas-sized picture drawn on the CPU.
        let sizes: Vec<_> = sources
            .iter()
            .map(|source| match source {
                GpuSource::Rgba(picture) => Some((picture.width(), picture.height())),
                _ => None,
            })
            .collect();
        assert_eq!(sizes, [Some((1, 1)), Some((width, height))], "{label}");
        agree(label, &gpu, &cpu);
        let _ = std::fs::remove_dir_all(path.parent().expect("folder"));
    }
}

/// A photo filled over a white canvas leaves none of it showing down an
/// edge, though its crop rounds to a size a hair narrower than the
/// canvas's shape: 263 rows of a 3 to 4 crop are 197.25 columns.
#[test]
fn a_filled_photo_leaves_no_line_of_the_canvas_at_an_edge() {
    let Some(renderer) = renderer() else { return };
    let (width, height) = (198_u32, 263_u32);
    let path = photo("edge", width, height);
    let mut draft = placed(&path);
    draft.canvas_config.width = 300;
    draft.canvas_config.height = 400;
    draft.canvas_config.background = Some("#ffffff".to_owned());
    draft.materials.videos[0].width = 198;
    draft.materials.videos[0].height = 263;
    draft.tracks[0].segments[0].clip = cutlass_model::Clip::default();
    let mut session = cutlass_session::Session::open(draft);
    session
        .apply(
            0,
            &[cutlass_session::Request::SetFit {
                segment_id: "photo".into(),
                fit: cutlass_session::CanvasFit::Fill,
            }],
        )
        .expect("filled");
    let (gpu, cpu, _) = both(&renderer, session.draft());
    // The photo is at most 220, the canvas 255.
    for (way, frame) in [("GPU", &gpu), ("CPU", &cpu)] {
        for (index, pixel) in frame.as_chunks::<4>().0.iter().enumerate() {
            assert!(
                pixel[0] < 230,
                "{way}: canvas at {}, {}",
                index % 300,
                index / 300
            );
        }
    }
    let _ = std::fs::remove_dir_all(path.parent().expect("folder"));
}
