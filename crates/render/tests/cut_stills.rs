//! A photo with Remove BG draws the same frame on the GPU path as on the
//! CPU however it is placed, and its cut is made once: a frame that moves
//! it, lights its subject or draws it in a compound cuts nothing again.

#![cfg(test)]

use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Duration;

use cutlass_codec::CodecId;
use cutlass_container::{Demux, Input, OpenError, Probe, ProbeResult};
use cutlass_decode::{CodecError, CodecParams, Decoder};
use cutlass_effects::{MATTING, Matting, Stroke, StrokeStyle};
use cutlass_eval::{FrameLayers, GpuSource, Micros, OpenClips, ReaderFactory, Snapshot};
use cutlass_model::{
    Crop, Draft, MaterialDraft, MaterialVideo, MaterialVideoEffect, Matte, MatteMode, Point,
    RawMaterial, Segment, TimeRange, Track, TrackType,
};
use cutlass_picture::CpuBytes;
use cutlass_png::PngDecoder;
use cutlass_render::Renderer;
use cutlass_renderer_software::SoftwareDevice;
use cutlass_still::{StillDemux, StillProbe, still_limits};
use cutlass_store::matte_file;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 40;
const SECOND: i64 = 1_000_000;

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
    let source = |error: std::io::Error| OpenError::Source {
        message: error.to_string(),
    };
    let file = File::open(path).map_err(source)?;
    let len = file.metadata().map_err(source)?.len();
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

/// An 8-bit PNG of `pixels`, stored uncompressed: grey, or RGB when there
/// are three bytes a pixel.
fn png(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    fn chunk(out: &mut Vec<u8>, kind: &[u8], data: &[u8]) {
        out.extend_from_slice(&u32::try_from(data.len()).unwrap().to_be_bytes());
        let body = [kind, data].concat();
        let mut crc = 0xffff_ffff_u32;
        for byte in &body {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ if crc & 1 == 1 { 0xedb8_8320 } else { 0 };
            }
        }
        out.extend_from_slice(&body);
        out.extend_from_slice(&(!crc).to_be_bytes());
    }
    let stride = pixels.len() / height as usize;
    let rgb = stride == width as usize * 3;
    let raw: Vec<u8> = pixels
        .chunks(stride)
        .flat_map(|row| std::iter::once(0).chain(row.iter().copied()))
        .collect();
    let (mut a, mut b) = (1_u32, 0_u32);
    for byte in &raw {
        a = (a + u32::from(*byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    let mut zlib = vec![0x78, 0x01];
    let blocks = raw.chunks(60_000).count();
    for (index, block) in raw.chunks(60_000).enumerate() {
        zlib.push(u8::from(index + 1 == blocks));
        let len = u16::try_from(block.len()).unwrap();
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(block);
    }
    zlib.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut header = [width.to_be_bytes(), height.to_be_bytes()].concat();
    header.extend_from_slice(&[8, if rgb { 2 } else { 0 }, 0, 0, 0]);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    chunk(&mut out, b"IHDR", &header);
    chunk(&mut out, b"IDAT", &zlib);
    chunk(&mut out, b"IEND", &[]);
    out
}

/// A project folder with a striped photo `size` pixels wide and tall in it.
struct Project {
    root: PathBuf,
    size: (u32, u32),
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

impl Project {
    fn new(label: &str, size: (u32, u32)) -> Self {
        let root =
            std::env::temp_dir().join(format!("cutlass-cut-stills-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("folder");
        let (width, height) = size;
        let rgb: Vec<u8> = (0..width * height)
            .flat_map(|at| {
                let (x, y) = (at % width, at / width);
                let stripe = if (x / 2 + y / 3) % 2 == 0 { 70 } else { 0 };
                [
                    (x * 150 / width + stripe) as u8,
                    (y * 180 / height) as u8,
                    (200 - x * 150 / width) as u8,
                ]
            })
            .collect();
        std::fs::write(root.join("photo.png"), png(width, height, &rgb)).expect("photo");
        Self { root, size }
    }

    /// The photo cut out by `matting` on a dark canvas for a second,
    /// placed by `place`, with the matte a job would have made for it: a
    /// disc with a soft edge.
    fn draft(&self, matting: &Matting, place: impl Fn(&mut Segment)) -> Draft {
        let mut draft = canvas("draft");
        draft.materials.videos.push(MaterialVideo {
            id: "photo".into(),
            kind: "photo".into(),
            path: "photo.png".into(),
            width: self.size.0 as i32,
            height: self.size.1 as i32,
            ..MaterialVideo::default()
        });
        draft.materials.common_mask.push(RawMaterial {
            id: "cut".into(),
            kind: MATTING.into(),
            fields: matting.to_fields(),
        });
        let mut segment = Segment::new("photo", "photo", TimeRange::new(0, SECOND));
        segment.source_range = Some(TimeRange::new(0, SECOND));
        segment.extra_material_refs.push("cut".into());
        place(&mut segment);
        draft.tracks[0].segments.push(segment);
        self.write_matte(&draft, 13.0);
        draft
    }

    /// The matte of `draft`'s photo, a disc `radius` of its 40 by 30
    /// pixels.
    fn write_matte(&self, draft: &Draft, radius: f64) {
        let ask = cutlass_eval::matte_ask(draft, Some(&self.root), &"photo".into()).expect("ask");
        let file = matte_file(&self.root, &ask.key(), &ask.range).expect("matte path");
        let grey: Vec<u8> = (0..40 * 30)
            .map(|at| {
                let away = f64::from(at % 40 - 20).hypot(f64::from(at / 40 - 15));
                ((radius - away) * 60.0 + 128.0).clamp(0.0, 255.0) as u8
            })
            .collect();
        let before = std::fs::metadata(&file).and_then(|meta| meta.modified());
        std::fs::write(&file, png(40, 30, &grey)).expect("matte");
        // A matte made again is as long as the last and may be written in
        // the same tick of Windows' clock, 15 ms, which hides the change.
        // A job takes longer than that.
        if let Ok(before) = before {
            File::options()
                .write(true)
                .open(&file)
                .and_then(|file| file.set_modified(before + Duration::from_secs(1)))
                .expect("a later time");
        }
    }

    fn cpu(&self, draft: &Draft, clips: &mut OpenClips) -> Vec<u8> {
        cutlass_eval::frame_in(
            &Snapshot::new(draft),
            Micros(0),
            &mut SoftwareDevice::new(),
            &stills(),
            clips,
            0,
            Some(&self.root),
        )
        .expect("cpu frame")
        .rgba
    }

    fn layers(
        &self,
        draft: &Draft,
        time: i64,
        clips: &mut OpenClips,
        revision: u64,
    ) -> FrameLayers {
        cutlass_eval::layers_in(
            &Snapshot::new(draft),
            Micros(time),
            &mut SoftwareDevice::new(),
            &stills(),
            clips,
            revision,
            Some(&self.root),
        )
        .expect("layers")
    }

    /// `draft`'s first frame is the same on both paths, and every picture
    /// the GPU is given of the photo is at the photo's own size: nothing
    /// was placed on the CPU.
    fn check(&self, renderer: &Renderer, label: &str, draft: &Draft) {
        let cpu = self.cpu(draft, &mut OpenClips::new());
        let layers = self.layers(draft, 0, &mut OpenClips::new(), 0);
        let photos = pictures(&layers);
        assert!(!photos.is_empty(), "{label}: the photo is drawn");
        for photo in &photos {
            assert_eq!((photo.width(), photo.height()), self.size, "{label}");
        }
        let canvas = renderer.canvas(WIDTH, HEIGHT).expect("canvas");
        renderer.draw_frame(&canvas, &layers).expect("draw");
        // The CPU rounds a faded photo's bytes once more, so one is a step
        // off more often, and two on an adapter that samples coarsely.
        let faded = draft.tracks[0].segments[0].clip.alpha < 1.0;
        let near = if faded { 95 } else { 98 };
        agree(label, &renderer.read(&canvas).expect("read"), &cpu, near);
    }
}

fn canvas(id: &str) -> Draft {
    let mut draft = Draft::empty(id);
    draft.canvas_config.width = WIDTH as i32;
    draft.canvas_config.height = HEIGHT as i32;
    draft.canvas_config.background = Some("#202020".to_owned());
    draft
}

/// Every RGBA picture in `frame`, all the way down, but its fills.
fn pictures(frame: &FrameLayers) -> Vec<CpuBytes> {
    let mut out = Vec::new();
    for layer in &frame.layers {
        match &layer.source {
            GpuSource::Rgba(picture) if (picture.width(), picture.height()) != (1, 1) => {
                out.push(picture.clone());
            }
            GpuSource::Nested(child)
            | GpuSource::Erase(child)
            | GpuSource::Matte { layers: child, .. }
            | GpuSource::Blend { layers: child, .. }
            | GpuSource::BodyEffect { subject: child, .. } => out.extend(pictures(child)),
            _ => {}
        }
    }
    out
}

/// Every byte within two of the CPU's, and at least `share` percent of
/// them within one.
fn agree(label: &str, gpu: &[u8], cpu: &[u8], share: usize) {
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
        near * 100 >= gpu.len() * share,
        "{label}: {near} bytes within one"
    );
    let first = &cpu[..4];
    assert!(
        cpu.chunks(4).any(|pixel| pixel != first),
        "{label}: something is drawn"
    );
}

/// `child` in a compound on a dark canvas, turned and shrunk.
fn compound(child: Draft) -> Draft {
    let mut draft = canvas("parent");
    draft
        .materials
        .drafts
        .push(MaterialDraft::compound("nest".into(), "nest", child));
    let mut segment = Segment::new("nest", "nest", TimeRange::new(0, SECOND));
    segment.source_range = Some(TimeRange::new(0, SECOND));
    segment.clip.scale = Point::new(0.8, 0.8);
    segment.clip.rotation = 6.0;
    draft.tracks[0].segments.push(segment);
    draft
}

/// `draft` with an outline lit round the photo's subject.
fn lit(mut draft: Draft) -> Draft {
    draft.materials.video_effects.push(MaterialVideoEffect {
        id: "fx".into(),
        effect_id: "recipe/neon-outline".into(),
        ..MaterialVideoEffect::default()
    });
    let mut row = Track::main("effects");
    row.kind = TrackType::Effect;
    let mut mark = Segment::new("fx", "fx", TimeRange::new(0, SECOND));
    mark.bind_to(Some(&"photo".into()));
    row.segments.push(mark);
    draft.tracks.push(row);
    draft
}

fn turned(segment: &mut Segment) {
    segment.clip.scale = Point::new(0.7, 0.7);
    segment.clip.transform = Point::new(0.15, -0.1);
    segment.clip.rotation = 9.0;
}

#[test]
fn a_cut_out_photo_matches_on_the_gpu_however_it_is_placed() {
    let Some(renderer) = renderer() else { return };
    let auto = Matting::auto();
    let edged = Matting {
        clean_up: 0.3,
        feather: 0.4,
        ..Matting::auto()
    };
    let outlined = Matting {
        stroke: Some(Stroke {
            size: 1.0,
            ..Stroke::new(StrokeStyle::Solid)
        }),
        ..Matting::auto()
    };
    // Larger than the canvas, about its size, and smaller.
    for (label, size) in [
        ("large", (240, 150)),
        ("even", (64, 40)),
        ("small", (23, 17)),
    ] {
        let project = Project::new(label, size);
        let check = |name: &str, draft: &Draft| {
            project.check(&renderer, &format!("{label} {name}"), draft);
        };
        check("whole", &project.draft(&auto, |_| {}));
        check("turned", &project.draft(&auto, turned));
        check("edged", &project.draft(&edged, turned));
        check("outlined", &project.draft(&outlined, turned));
        check(
            "larger",
            &project.draft(&auto, |segment| {
                segment.clip.scale = Point::new(1.7, 1.7);
                segment.clip.transform.x = -0.3;
            }),
        );
        check(
            "faded and flipped",
            &project.draft(&auto, |segment| {
                turned(segment);
                segment.clip.alpha = 0.45;
                segment.clip.flip.horizontal = true;
            }),
        );
        check("in a compound", &compound(project.draft(&edged, turned)));
    }
}

#[test]
fn a_cropped_cut_out_photo_matches_as_a_whole_one_does() {
    let Some(renderer) = renderer() else { return };
    let project = Project::new("cropped", (80, 60));
    let mut draft = project.draft(&Matting::auto(), |_| {});
    let (left, right, top, bottom) = (0.1, 0.9, 0.1, 0.9);
    draft.materials.videos[0].crop = Crop {
        upper_left_x: left,
        upper_left_y: top,
        upper_right_x: right,
        upper_right_y: top,
        lower_left_x: left,
        lower_left_y: bottom,
        lower_right_x: right,
        lower_right_y: bottom,
    };
    project.check(&renderer, "cropped", &draft);
}

#[test]
fn a_cut_out_photo_as_a_track_matte_matches() {
    let Some(renderer) = renderer() else { return };
    for (label, mode, invert) in [
        ("alpha", MatteMode::Alpha, false),
        ("luma", MatteMode::Luma, true),
    ] {
        let project = Project::new(label, (120, 90));
        let mut draft = project.draft(&Matting::auto(), turned);
        draft
            .materials
            .material_colors
            .push(cutlass_model::MaterialColorConfig {
                id: "orange".into(),
                is_color_clip: true,
                solid_color: "0xFFE08A2C".to_owned(),
                ..cutlass_model::MaterialColorConfig::default()
            });
        let mut card = Segment::new("card", "orange", TimeRange::new(0, SECOND));
        card.matte = Some(Matte::new("photo", mode, invert));
        let mut row = Track::main("cards");
        row.segments.push(card);
        draft.tracks.push(row);
        project.check(&renderer, label, &draft);
    }
}

/// The invariant that keeps a cut-out photo cheap: the photo's cut picture
/// is the very same bytes at every later frame, where it moves, where an
/// effect reads its subject, in a compound, and after an edit elsewhere.
#[test]
fn a_later_frame_neither_cuts_nor_places_the_photo_again() {
    let project = Project::new("kept", (120, 90));
    let photo = |matting: &Matting| {
        project.draft(matting, |segment| {
            for name in ["KFTypePositionX", "KFTypeScale", "KFTypeRotation"] {
                cutlass_model::put_key(segment, name, Micros(0), 0.4);
                cutlass_model::put_key(segment, name, Micros(900_000), 1.3);
            }
        })
    };
    let own = lit(photo(&Matting::auto()));
    for (label, draft) in [("alone", own.clone()), ("compound", compound(own.clone()))] {
        let mut clips = OpenClips::new();
        let first = project.layers(&draft, 0, &mut clips, 0);
        let cut = pictures(&first)[0].clone();
        assert_eq!((cut.width(), cut.height()), project.size, "{label}");
        assert_eq!(cut.rgba()[3], 0, "{label}: its corner is cut away");
        // Time passes, then an edit leaves the photo and its matte as they
        // are, which opens the matte again.
        for (time, revision) in [(300_000, 0), (600_000, 0), (600_000, 1), (0, 2)] {
            let later = project.layers(&draft, time, &mut clips, revision);
            assert_ne!(later == first, time != 0, "{label}: it moved");
            let photos = pictures(&later);
            // The clip, its subject, and the faint whole photo that marks
            // the subject's frame.
            assert_eq!(photos.len(), 3, "{label}");
            let same = photos.iter().filter(|photo| photo.shares(&cut)).count();
            assert_eq!(same, 2, "{label} at {time}, revision {revision}");
            assert!(
                photos
                    .iter()
                    .all(|p| (p.width(), p.height()) == project.size)
            );
        }
    }

    // Another edge, or another matte in the same file, is another cut.
    let mut clips = OpenClips::new();
    let plain = photo(&Matting::auto());
    let cut = |draft: &Draft, clips: &mut OpenClips, revision| {
        pictures(&project.layers(draft, 0, clips, revision))[0].clone()
    };
    let first = cut(&plain, &mut clips, 0);
    let feathered = photo(&Matting {
        feather: 0.6,
        ..Matting::auto()
    });
    let soft = cut(&feathered, &mut clips, 1);
    assert_ne!(soft, first);
    project.write_matte(&feathered, 6.0);
    assert_ne!(cut(&feathered, &mut clips, 2), soft);
}
