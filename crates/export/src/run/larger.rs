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

/// The first picture of `draft` exported `short_side` pixels high.
fn picture(draft: &Draft, short_side: u32, renderer: Option<&Renderer>) -> Vec<u8> {
    picture_at(draft, short_side, renderer, CANVAS)
}

/// [`picture`] of a draft whose canvas is `canvas`.
fn picture_at(
    draft: &Draft,
    short_side: u32,
    renderer: Option<&Renderer>,
    canvas: (u32, u32),
) -> Vec<u8> {
    let mut frames = exported(draft, short_side, renderer, 1, canvas, 0);
    frames.remove(0)
}

/// The first `count` pictures of `draft` exported `short_side` pixels high.
fn pictures(
    draft: &Draft,
    short_side: u32,
    renderer: Option<&Renderer>,
    count: usize,
) -> Vec<Vec<u8>> {
    exported(draft, short_side, renderer, count, CANVAS, 0)
}

fn exported(
    draft: &Draft,
    short_side: u32,
    renderer: Option<&Renderer>,
    count: usize,
    canvas: (u32, u32),
    start: i64,
) -> Vec<Vec<u8>> {
    let factory = super::tests::factory();
    let mut mux = MuxDraft::new(
        ContainerId::Isobmff,
        MuxMode::Progressive,
        IndexPlace::End,
        Limits::standard(),
    );
    let frames = i64::try_from(count).expect("count");
    // The test encoder passes the pixels through as packets.
    let result = export(
        ExportRun {
            draft,
            device: &mut SoftwareDevice::new(),
            request: &ExportRequest {
                range: TimeRange::new(start, 33_334 * frames - (frames - 1)),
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
    assert_eq!((result.frames[0].width, result.frames[0].height), canvas);
    assert_eq!(result.frames.len(), count);
    result
        .finished
        .packets()
        .iter()
        .map(|packet| packet.bytes().to_vec())
        .collect()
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
    assert!(small.contains(&255), "it is drawn");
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

/// `draft` with the Adjust slider `key` at `value` on its clip.
fn adjusted(draft: Draft, key: &str, value: f64) -> Draft {
    let mut session = cutlass_session::Session::open(draft);
    session
        .apply(
            0,
            &[cutlass_session::Request::SetAdjust {
                segment_id: "clip".into(),
                material_id: format!("clip-{key}").as_str().into(),
                key: key.to_owned(),
                value,
            }],
        )
        .expect("set the slider");
    session.draft().clone()
}

/// `draft` under the recipe effect `name`.
fn under(mut draft: Draft, name: &str) -> Draft {
    draft.materials.video_effects.push(MaterialVideoEffect {
        id: "fx".into(),
        effect_id: format!("recipe/{name}"),
        ..MaterialVideoEffect::default()
    });
    let mut row = Track::main("effects");
    row.kind = TrackType::Effect;
    row.segments
        .push(Segment::new("fx", "fx", TimeRange::new(0, SPAN)));
    draft.tracks.insert(0, row);
    draft
}

/// Work counted in pixels looks one way at the canvas's size and another
/// with more pixels: a grain half the size and half as strong, a
/// sharpening a quarter as strong, an outline half as thick. A frame with
/// any is the canvas's own picture with its pixels repeated, so the larger
/// file shows what the preview and a canvas sized export show. Of the
/// recipe blocks only the grain, the outlines and the reveal grain by
/// grain are such work.
#[test]
fn work_counted_in_pixels_looks_the_same_in_a_larger_export() {
    let Some(renderer) = gpu() else { return };
    let file = Photo::new("pixels", 3);
    let plain = photo(&file);
    let cases = [
        ("sharpen", adjusted(plain.clone(), "sharpen", 1.0)),
        ("grain", adjusted(plain.clone(), "particle", 1.0)),
        ("film grain", under(plain.clone(), "film-grain")),
        ("static", under(plain.clone(), "static")),
        ("sketch", under(plain.clone(), "sketch")),
        (
            "in a compound",
            compound(adjusted(plain.clone(), "sharpen", 1.0)),
        ),
    ];
    for (name, draft) in cases {
        let small = picture(&draft, CANVAS.1, Some(&renderer));
        assert_ne!(
            small,
            picture(&plain, CANVAS.1, Some(&renderer)),
            "{name} changes the picture"
        );
        let large = picture(&draft, LARGE.1, Some(&renderer));
        assert_eq!(
            large,
            scale_rgba(CANVAS.0, CANVAS.1, &small, LARGE.0, LARGE.1).expect("grown"),
            "{name}"
        );
    }
}

/// Colour work done a pixel at a time, and a softening by a share of the
/// picture, are the same at any size: such a frame keeps its detail.
#[test]
fn colour_work_a_pixel_at_a_time_keeps_a_larger_exports_detail() {
    let Some(renderer) = gpu() else { return };
    let file = Photo::new("toned", 1);
    let plain = photo(&file);
    for key in ["brightness", "clear", "vignetting"] {
        let draft = adjusted(plain.clone(), key, 0.5);
        let large = picture(&draft, LARGE.1, Some(&renderer));
        assert_ne!(
            large,
            picture(&plain, LARGE.1, Some(&renderer)),
            "{key} changes the picture"
        );
        assert!(!repeated(&large), "{key}");
    }
}

/// Where such work starts and stops within one export, each frame is drawn
/// its own way: the frames around it keep their detail. Only a frame
/// under a grain, a sharpening or outlines pays this.
#[test]
fn only_the_frames_with_work_counted_in_pixels_repeat_theirs() {
    let Some(renderer) = gpu() else { return };
    let file = Photo::new("part", 1);
    let mut draft = under(photo(&file), "film-grain");
    // The effect covers the second of three frames only.
    draft.tracks[0].segments[0].target = TimeRange::new(33_334, 33_333);
    let frames = pictures(&draft, LARGE.1, Some(&renderer), 3);
    assert_eq!(frames.len(), 3);
    assert!(!repeated(&frames[0]), "before the effect");
    assert!(repeated(&frames[1]), "under the effect");
    assert!(!repeated(&frames[2]), "after the effect");
    assert_eq!(frames[0], frames[2]);
}

/// A picture read back from the GPU has no edge past 8192, so a file wider
/// than that is the canvas's picture with its pixels repeated, as it was
/// before larger pictures were drawn at their own size. It failed on its
/// first frame.
#[test]
fn an_output_edge_past_what_is_read_back_repeats_the_canvas() {
    let Some(renderer) = gpu() else { return };
    let file = Photo::new("wide", 1);
    let mut draft = photo(&file);
    // A canvas 6300 by 240 is 8400 wide at 320 high.
    draft.canvas_config.width = 6300;
    draft.canvas_config.height = 240;
    let size = crate::output_size(6300, 240, 320).expect("a size");
    assert_eq!(size, (8400, 320));
    assert!(size.0 > cutlass_gpu::MAX_EDGE);
    let small = picture_at(&draft, 240, Some(&renderer), (6300, 240));
    let large = picture_at(&draft, 320, Some(&renderer), (6300, 240));
    assert_eq!(large.len(), 8400 * 320 * 4);
    assert_eq!(
        large,
        scale_rgba(6300, 240, &small, 8400, 320).expect("grown")
    );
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

/// The photo for `micros` from `start`, as the clip `id`.
fn shown(draft: &mut Draft, file: &Photo, id: &str, start: i64, micros: i64) {
    let mut video = MaterialVideo::new(id);
    video.path = file.0.display().to_string();
    draft.materials.videos.push(video);
    let mut segment = Segment::new(id, id, TimeRange::new(start, micros));
    segment.source_range = Some(TimeRange::new(0, micros));
    draft.tracks[0].segments.push(segment);
}

/// The furthest two pictures at the large size are apart, the two pixels
/// along each edge left out: a card's edge is a pixel soft.
fn furthest_inside(a: &[u8], b: &[u8]) -> u8 {
    let (wide, tall) = (LARGE.0 as usize, LARGE.1 as usize);
    let mut most = 0;
    for y in 2..tall - 2 {
        let row = (y * wide + 2) * 4..((y + 1) * wide - 2) * 4;
        most = most.max(furthest(&a[row.clone()], &b[row]));
    }
    most
}

/// A recipe transition whose steps are sized in shares of the frame joins
/// its clips as sharp as they are alone: Photo Slide only places each
/// picture as a card. Every frame of it has the detail the canvas has no
/// pixels for, and it starts and ends on the clips as they are.
#[test]
fn a_recipe_transition_that_places_its_pictures_keeps_their_detail() {
    let Some(renderer) = gpu() else { return };
    let file = Photo::new("slide", 1);
    let mut draft = canvas("slide");
    draft.duration = Micros(1_000_000);
    shown(&mut draft, &file, "first", 0, 500_000);
    shown(&mut draft, &file, "second", 500_000, 500_000);
    draft.materials.transitions.push(MaterialTransition {
        id: "join".into(),
        effect_id: "cutlass-photo-slide".to_owned(),
        duration: Micros(400_000),
        is_overlap: true,
        ..MaterialTransition::default()
    });
    draft.tracks[0].segments[0]
        .extra_material_refs
        .push("join".into());
    let frames = pictures(&draft, LARGE.1, Some(&renderer), 30);
    let photo = lines(1);
    let mut moved = 0;
    for (at, frame) in frames.iter().enumerate() {
        assert!(
            !repeated(frame),
            "frame {at} is the canvas's pixels repeated"
        );
        moved += usize::from(furthest_inside(frame, &photo) > 40);
    }
    assert!(moved >= 6, "the transition shows on {moved} frames");
    for at in [0, 29] {
        let off = furthest(&frames[at], &photo);
        assert!(off <= 3, "frame {at} is {off} from the photo");
    }
    // Around the frames it moves on there is no step in sharpness: each
    // frame beside one is the photo itself, or moves too.
    let first = frames
        .iter()
        .position(|frame| furthest_inside(frame, &photo) > 40)
        .expect("a moving frame");
    let off = furthest_inside(&frames[first - 1], &photo);
    assert!(
        off <= 3,
        "the frame before the move is {off} from the photo"
    );
}

/// A recipe effect that colours a pixel at a time, moves the picture or
/// softens it by a share of the frame keeps a larger export's detail, on
/// every frame and where it starts and stops.
#[test]
fn an_effect_sized_in_shares_of_the_frame_keeps_a_larger_exports_detail() {
    let Some(renderer) = gpu() else { return };
    let file = Photo::new("shares", 1);
    let plain = photo(&file);
    let bare = picture(&plain, LARGE.1, Some(&renderer));
    for name in ["invert", "color-cycle", "dutch-angle", "blur", "vignette"] {
        let large = picture(&under(plain.clone(), name), LARGE.1, Some(&renderer));
        assert_ne!(large, bare, "{name} changes the picture");
        assert!(!repeated(&large), "{name}");
    }
    // Inverted, every line of the photo is still there, a pixel wide.
    let inverted: Vec<u8> = lines(1)
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|pixel| [255 - pixel[0], 255 - pixel[1], 255 - pixel[2], 255])
        .collect();
    let large = picture(&under(plain.clone(), "invert"), LARGE.1, Some(&renderer));
    let off = furthest(&large, &inverted);
    assert!(off <= 3, "{off} from the photo inverted");
    // Over the second of three frames only: no frame steps down in
    // sharpness.
    let mut draft = under(plain, "invert");
    draft.tracks[0].segments[0].target = TimeRange::new(33_334, 33_333);
    let frames = pictures(&draft, LARGE.1, Some(&renderer), 3);
    assert!(furthest(&frames[0], &lines(1)) <= 3, "before the effect");
    assert!(furthest(&frames[1], &inverted) <= 3, "under the effect");
    assert!(furthest(&frames[2], &lines(1)) <= 3, "after the effect");
}
