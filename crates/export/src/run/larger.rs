//! A project exported at more pixels than its canvas has.

use std::path::PathBuf;

use cutlass_codec::{CodecId, ContainerId};
use cutlass_container::{IndexPlace, Input, Limits, MuxDraft, MuxMode, Probe, ProbeResult};
use cutlass_eval::{ClipPcm, Fonts, ReaderFactory};
use cutlass_model::{
    Draft, FrameRate, MaterialDraft, MaterialText, MaterialTransition, MaterialVideo,
    MaterialVideoEffect, Micros, Segment, TimeRange, Track, TrackType,
};
use cutlass_render::Renderer;
use cutlass_renderer_software::SoftwareDevice;
use cutlass_still::{StillDemux, StillProbe, still_limits};

use super::{ExportRun, export};
use crate::config::ExportRequest;
use crate::scale::scale_rgba;

/// The canvas, and the size it is exported at.
const CANVAS: (u32, u32) = (640, 320);
const LARGE: (u32, u32) = (1280, 640);
const SPAN: i64 = 100_000;

struct Face;

impl Fonts for Face {
    fn face(&self, path: &str) -> Option<&[u8]> {
        (path == "sample.ttf").then_some(include_bytes!("../../../font/fixtures/sample.ttf"))
    }
}

fn gpu() -> Option<Renderer> {
    let renderer = Renderer::for_test().expect("a GPU is required");
    if renderer.is_none() {
        eprintln!("skipped: no GPU");
    }
    renderer
}

fn probe_still(header: &[u8]) -> ProbeResult {
    StillProbe.probe(header)
}

fn readers() -> ReaderFactory {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_still, |path| {
        let bytes = std::fs::read(path).expect("photo");
        let len = bytes.len() as u64;
        let input = Input::random(std::io::Cursor::new(bytes), len, still_limits());
        Ok(Box::new(StillDemux::open(input)?))
    });
    cutlass_png::register_decoders(readers.decoders_mut());
    readers
}

/// Upright lines `wide` pixels wide at the large size, light and dark by
/// turns, greener to the right. The canvas has no pixels for ones of 1.
fn lines(wide: u32) -> Vec<u8> {
    (0..LARGE.0 * LARGE.1)
        .flat_map(|at| {
            let x = at % LARGE.0;
            let light = if (x / wide).is_multiple_of(2) {
                220
            } else {
                30
            };
            [light, u8::try_from(x / 8).expect("green"), light, 255]
        })
        .collect()
}

/// A file in a folder of its own, gone when it is dropped.
struct Photo(PathBuf);

impl Photo {
    fn new(name: &str, wide: u32) -> Self {
        let path =
            std::env::temp_dir().join(format!("cutlass-larger-{name}-{}.png", std::process::id()));
        image::save_buffer(
            &path,
            &lines(wide),
            LARGE.0,
            LARGE.1,
            image::ColorType::Rgba8,
        )
        .expect("write the photo");
        Self(path)
    }
}

impl Drop for Photo {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn canvas(id: &str) -> Draft {
    let mut draft = Draft::empty(id);
    draft.canvas_config.width = i32::try_from(CANVAS.0).expect("width");
    draft.canvas_config.height = i32::try_from(CANVAS.1).expect("height");
    draft.duration = Micros(SPAN);
    draft
}

/// The photo, which fills the canvas.
fn photo(photo: &Photo) -> Draft {
    let mut draft = canvas("photo");
    let mut video = MaterialVideo::new("photo");
    video.path = photo.0.display().to_string();
    draft.materials.videos.push(video);
    let mut segment = Segment::new("clip", "photo", TimeRange::new(0, SPAN));
    segment.source_range = Some(TimeRange::new(0, SPAN));
    draft.tracks[0].segments.push(segment);
    draft
}

fn title() -> Draft {
    let mut draft = canvas("title");
    let mut text = MaterialText::new("words");
    text.content = "A".to_owned();
    text.font_size = 200.0;
    text.font_path = "sample.ttf".to_owned();
    text.text_color = "#FFFFFF".to_owned();
    draft.materials.texts.push(text);
    draft.tracks[0]
        .segments
        .push(Segment::new("title", "words", TimeRange::new(0, SPAN)));
    draft
}

/// `child` as one compound clip on a canvas the same size.
fn compound(child: Draft) -> Draft {
    let mut draft = canvas("outer");
    draft
        .materials
        .drafts
        .push(MaterialDraft::compound("nest".into(), "Nest", child));
    let mut segment = Segment::new("nest", "nest", TimeRange::new(0, SPAN));
    segment.source_range = Some(TimeRange::new(0, SPAN));
    draft.tracks[0].segments.push(segment);
    draft
}

/// `draft` under the blur effect.
fn blurred(mut draft: Draft) -> Draft {
    draft.materials.video_effects.push(MaterialVideoEffect {
        id: "fx".into(),
        effect_id: "recipe/blur".to_owned(),
        ..MaterialVideoEffect::default()
    });
    let mut row = Track::main("effects");
    row.kind = TrackType::Effect;
    row.segments
        .push(Segment::new("fx", "fx", TimeRange::new(0, SPAN)));
    draft.tracks.insert(0, row);
    draft
}

/// The first picture of `draft` exported `short_side` pixels high.
fn picture(draft: &Draft, short_side: u32, renderer: Option<&Renderer>) -> Vec<u8> {
    let factory = super::tests::factory();
    let mut mux = MuxDraft::new(
        ContainerId::Isobmff,
        MuxMode::Progressive,
        IndexPlace::End,
        Limits::standard(),
    );
    // The test encoder passes the pixels through as packets.
    let result = export(
        ExportRun {
            draft,
            device: &mut SoftwareDevice::new(),
            request: &ExportRequest {
                range: TimeRange::new(0, 33_334),
                short_side,
                codec: CodecId::Gif,
                bitrate: 2_000_000,
                frame_rate: FrameRate::FPS_30,
                container: ContainerId::Isobmff,
                audio: None,
                sidecar: None,
                late_by: 0,
                constant_rate: false,
                prores: crate::ProresProfile::Standard,
            },
            factory: &factory,
            readers: &readers(),
            mux: &mut mux,
            destination: None,
            root: None,
            fonts: &Face,
            renderer,
            progress: None,
        },
        |_, _, _, _| Ok(ClipPcm::Missing),
    )
    .expect("export");
    assert_eq!(result.output_height, short_side);
    assert_eq!((result.frames[0].width, result.frames[0].height), CANVAS);
    result.finished.packets()[0].bytes().to_vec()
}

fn furthest(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0)
}

/// Whether every two by two block is one colour, as repeated pixels are.
fn repeated(rgba: &[u8]) -> bool {
    let pixels = rgba.as_chunks::<4>().0;
    let wide = LARGE.0 as usize;
    pixels
        .iter()
        .enumerate()
        .all(|(at, pixel)| *pixel == pixels[at / wide / 2 * 2 * wide + at % wide / 2 * 2])
}

#[test]
fn a_larger_export_shows_the_detail_the_canvas_has_no_pixels_for() {
    let Some(renderer) = gpu() else { return };
    let file = Photo::new("detail", 1);
    let clip = photo(&file);
    let large = picture(&clip, LARGE.1, Some(&renderer));
    let off = furthest(&large, &lines(1));
    assert!(off <= 2, "{off} from the photo");
    // And so does one inside a compound clip.
    let nested = picture(&compound(clip), LARGE.1, Some(&renderer));
    let off = furthest(&nested, &lines(1));
    assert!(off <= 2, "{off} from the photo in a compound");
}

#[test]
fn a_larger_export_draws_a_title_with_its_own_pixels() {
    let Some(renderer) = gpu() else { return };
    let words = title();
    let small = picture(&words, CANVAS.1, Some(&renderer));
    assert!(small.iter().any(|byte| *byte == 255), "it is drawn");
    // Edge pixels are part covered: a title drawn at the canvas's size and
    // stretched has a band of them all along its outline.
    let edges = |rgba: &[u8]| {
        rgba.as_chunks::<4>()
            .0
            .iter()
            .filter(|pixel| (40..216).contains(&pixel[0].max(pixel[3])))
            .count()
    };
    let few = edges(&small);
    for (name, draft) in [("title", words.clone()), ("compound", compound(words))] {
        let large = picture(&draft, LARGE.1, Some(&renderer));
        assert!(!repeated(&large), "{name}");
        let many = edges(&large);
        assert!(many < few * 3, "{name}: {few} edge pixels became {many}");
    }
}

/// The clips on both sides of a transition are drawn as finely as alone:
/// a mix of the photo with itself is the photo.
#[test]
fn a_transition_is_as_sharp_as_the_clips_it_joins() {
    let Some(renderer) = gpu() else { return };
    let file = Photo::new("join", 1);
    let mut draft = photo(&file);
    draft.materials.transitions.push(MaterialTransition {
        id: "join".into(),
        effect_id: "cutlass-dissolve".to_owned(),
        duration: Micros(80_000),
        is_overlap: true,
        ..MaterialTransition::default()
    });
    let mut second = draft.tracks[0].segments[0].clone();
    second.id = "second".into();
    // The cut is a hundredth of a second in, so the first picture is a mix.
    draft.tracks[0].segments[0].target.duration = Micros(10_000);
    second.target = TimeRange::new(10_000, SPAN - 10_000);
    draft.tracks[0].segments[0]
        .extra_material_refs
        .push("join".into());
    draft.tracks[0].segments.push(second);
    let large = picture(&draft, LARGE.1, Some(&renderer));
    let off = furthest(&large, &lines(1));
    assert!(off <= 3, "{off} from the photo");
}

#[test]
fn an_effect_is_as_strong_in_a_larger_export() {
    let Some(renderer) = gpu() else { return };
    let file = Photo::new("effect", 64);
    let draft = blurred(photo(&file));
    let small = picture(&draft, CANVAS.1, Some(&renderer));
    let large = picture(&draft, LARGE.1, Some(&renderer));
    let shrunk = scale_rgba(LARGE.0, LARGE.1, &large, CANVAS.0, CANVAS.1).expect("shrunk");
    let off = furthest(&shrunk, &small);
    assert!(off <= 12, "{off} apart");
}

#[test]
fn without_a_gpu_a_larger_export_repeats_the_canvas() {
    let file = Photo::new("software", 1);
    let draft = photo(&file);
    let small = picture(&draft, CANVAS.1, None);
    let large = picture(&draft, LARGE.1, None);
    assert_eq!(
        large,
        scale_rgba(CANVAS.0, CANVAS.1, &small, LARGE.0, LARGE.1).expect("grown")
    );
    assert!(repeated(&large));
}
