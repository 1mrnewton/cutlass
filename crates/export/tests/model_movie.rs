//! A 3D model beside a real movie: a transition from either to the other,
//! drawn as the preview draws it and written to a file by the export.

#![cfg(test)]

use std::path::Path;

use cutlass_codec::{CodecId, ContainerId};
use cutlass_container::{Demux, OpenError, ProbeResult};
use cutlass_encode::EncodeFactory;
use cutlass_eval::{NoFonts, OpenClips, ReaderFactory, Snapshot};
use cutlass_export::{ExportRequest, MovieSources, ProresProfile, write_movie};
use cutlass_glb::testing::cube;
use cutlass_model::{
    Draft, FrameRate, MaterialColorConfig, MaterialVideo, Micros, Segment, TimeRange, Track,
};
use cutlass_render::Renderer;
use cutlass_renderer_software::SoftwareDevice;
use cutlass_session::{Request, Session};

const SECOND: i64 = 1_000_000;
const WIDTH: u32 = 854;
const HEIGHT: u32 = 480;

fn probe_movie(header: &[u8]) -> ProbeResult {
    if cutlass_isobmff::probe(header) {
        ProbeResult::Accept {
            family: ContainerId::Isobmff,
            examined: 8,
        }
    } else {
        ProbeResult::Refuse { examined: 8 }
    }
}

fn open_movie(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let file = std::fs::File::open(path).map_err(|error| OpenError::Source {
        message: error.to_string(),
    })?;
    Ok(Box::new(cutlass_isobmff::IsoBmffFile::open(file)?))
}

fn readers() -> ReaderFactory {
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_movie, open_movie);
    cutlass_mpeg4::register_engine_decoders(readers.decoders_mut());
    readers
}

fn empty() -> Draft {
    let mut draft = Draft::empty("draft");
    draft.canvas_config.width = WIDTH as i32;
    draft.canvas_config.height = HEIGHT as i32;
    draft
}

/// Writes the `range` of `draft` to `path`, as the app exports it.
fn export(draft: &Draft, renderer: Option<&Renderer>, range: TimeRange, path: &Path) {
    let mut encoders = EncodeFactory::new();
    cutlass_mpeg4::register_engine_encoders(&mut encoders);
    let sources = MovieSources {
        draft,
        root: None,
        readers: &readers(),
        fonts: &NoFonts,
        renderer,
        encoders: &encoders,
    };
    let request = ExportRequest {
        range,
        short_side: 480,
        codec: CodecId::Mpeg4,
        bitrate: 4_000_000,
        frame_rate: FrameRate::FPS_30,
        container: ContainerId::Isobmff,
        audio: None,
        sidecar: None,
        late_by: 0,
        constant_rate: false,
        prores: ProresProfile::Standard,
    };
    write_movie(&sources, &request, path, &mut |_, _| true).unwrap();
}

/// A movie three seconds long, green and then blue from its middle on.
fn green_then_blue(path: &Path) {
    let mut draft = empty();
    draft.duration = Micros(3 * SECOND);
    let half = 3 * SECOND / 2;
    for (id, color, start) in [("green", "0xFF10A020", 0), ("blue", "0xFF1030E0", half)] {
        draft.materials.material_colors.push(MaterialColorConfig {
            id: id.into(),
            is_color_clip: true,
            solid_color: color.to_owned(),
            ..MaterialColorConfig::default()
        });
        let clip = Segment::new(id, id, TimeRange::new(start, half));
        draft.tracks[0].segments.push(clip);
    }
    export(&draft, None, TimeRange::new(0, 3 * SECOND), path);
}

/// The share of the canvas that is the model's white, and the movie's green
/// and blue, at `time`.
fn seen(renderer: &Renderer, draft: &Draft, time: i64) -> [f64; 3] {
    let mut clips = OpenClips::new();
    clips.set_patient(true);
    let layers = cutlass_eval::layers_in(
        &Snapshot::new(draft),
        Micros(time),
        &mut SoftwareDevice::new(),
        &readers(),
        &mut clips,
        0,
        None,
    )
    .unwrap();
    let canvas = renderer.canvas(WIDTH, HEIGHT).unwrap();
    renderer.draw_frame(&canvas, &layers).unwrap();
    let bytes = renderer.read(&canvas).unwrap();
    let mut counts = [0.0; 3];
    for pixel in bytes.as_chunks::<4>().0 {
        let [r, g, b, _] = pixel.map(i32::from);
        if r > 90 && (r - g).abs() < 25 && (g - b).abs() < 25 {
            counts[0] += 1.0;
        } else if g > 60 && g > 2 * r && g > 2 * b {
            counts[1] += 1.0;
        } else if b > 80 && b > 2 * r && b > 2 * g {
            counts[2] += 1.0;
        }
    }
    counts.map(|count| count / f64::from(WIDTH * HEIGHT))
}

#[test]
fn a_transition_between_a_model_and_a_movie_shows_both_and_exports() {
    let Some(renderer) = Renderer::for_test().expect("a GPU is required") else {
        eprintln!("skipped: no GPU");
        return;
    };
    let folder = std::env::temp_dir().join(format!("cutlass-model-movie-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let white = serde_json::json!({"pbrMetallicRoughness": {"metallicFactor": 0.0}});
    std::fs::write(folder.join("model.glb"), cube(white).bytes()).unwrap();
    green_then_blue(&folder.join("movie.mp4"));

    for clips in [["model", "movie"], ["movie", "model"]] {
        let mut draft = empty();
        draft.duration = Micros(4 * SECOND);
        for (id, kind, file, size) in [
            ("model", MaterialVideo::MODEL, "model.glb", (480, 480)),
            ("movie", "video", "movie.mp4", (WIDTH as i32, HEIGHT as i32)),
        ] {
            draft.materials.videos.push(MaterialVideo {
                id: id.into(),
                kind: kind.to_owned(),
                path: folder.join(file).to_string_lossy().into_owned(),
                width: size.0,
                height: size.1,
                duration: Micros(3 * SECOND),
                ..MaterialVideo::default()
            });
        }
        let mut track = Track::main("clips");
        for (place, id) in (0..).zip(clips) {
            let mut clip = Segment::new(id, id, TimeRange::new(place * 2 * SECOND, 2 * SECOND));
            clip.source_range = Some(TimeRange::new(SECOND / 2, 2 * SECOND));
            clip.clip.space.on = id == "model";
            track.segments.push(clip);
        }
        draft.tracks = vec![track];
        let request: Request = serde_json::from_value(serde_json::json!({
            "op": "set_transition", "segment_id": clips[0],
            "transition": {
                "id": "join", "type": "transition", "name": "Wipe",
                "effect_id": "cutlass-wipe-left", "duration": SECOND, "is_overlap": true,
            },
        }))
        .unwrap();
        let mut session = Session::open(draft.clone());
        session.apply(session.revision(), &[request]).unwrap();
        let joined = session.draft().clone();

        // By the cut the movie is at its start (green), or at its end (blue).
        let movie = if clips[0] == "movie" { 2 } else { 1 };
        let near = [2 * SECOND - 60_000, 2 * SECOND + 60_000];
        for (side, time) in near.into_iter().enumerate() {
            let hard = seen(&renderer, &draft, time);
            let own = if clips[side] == "model" { 0 } else { movie };
            let other = movie - own;
            assert!(
                hard[own] > 0.1 && hard[other] < 0.001,
                "{clips:?}: {hard:?}"
            );
            let both = seen(&renderer, &joined, time);
            assert!(
                both[0] > 0.03 && both[movie] > 0.2,
                "{clips:?} at {time}: {both:?}"
            );
        }

        // The file the export writes has the same pictures.
        let out = folder.join(format!("{}.mp4", clips.join("-")));
        let from = 3 * SECOND / 2;
        export(&joined, Some(&renderer), TimeRange::new(from, SECOND), &out);
        // The file keeps the project's own times.
        let mut played = empty();
        played.duration = Micros(from + SECOND);
        played.materials.videos.push(MaterialVideo {
            id: "out".into(),
            kind: "video".to_owned(),
            path: out.to_string_lossy().into_owned(),
            width: WIDTH as i32,
            height: HEIGHT as i32,
            duration: Micros(from + SECOND),
            ..MaterialVideo::default()
        });
        let mut clip = Segment::new("out", "out", TimeRange::new(0, from + SECOND));
        clip.source_range = Some(TimeRange::new(0, from + SECOND));
        played.tracks[0].segments.push(clip);
        // Before the transition, by the cut on each side of it, and after.
        for frame in [0, 13, 17, 29] {
            let time = from + frame * SECOND / 30;
            let (preview, file) = (
                seen(&renderer, &joined, time),
                seen(&renderer, &played, time + 1000),
            );
            for (a, b) in preview.into_iter().zip(file) {
                assert!(
                    (a - b).abs() < 0.02,
                    "{clips:?}, frame {frame}: {preview:?} and {file:?}"
                );
            }
        }
    }
    std::fs::remove_dir_all(&folder).unwrap();
}
