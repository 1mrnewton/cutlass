//! A film of 3D models: every picture the export hands to its encoder is the
//! one the preview draws at that moment, to the byte.

#![cfg(test)]

use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, PoisonError};

use cutlass_codec::{CodecId, ContainerId};
use cutlass_decode::{CodecError, CodecParams, Packet};
use cutlass_encode::{AudioInput, EncodeFactory, Encoder, FrameInput};
use cutlass_eval::{NoFonts, OpenClips, ReaderFactory, Snapshot};
use cutlass_export::{ExportRequest, MovieSources, ProresProfile, write_movie};
use cutlass_glb::testing::cube;
use cutlass_model::{Draft, FrameRate, Micros, TimeRange, TrackId};
use cutlass_render::Renderer;
use cutlass_renderer_software::SoftwareDevice;
use cutlass_session::{Request, Session};
use serde_json::json;

const SECOND: i64 = 1_000_000;
const WIDTH: u32 = 848;
const HEIGHT: u32 = 480;

/// The pictures given to the encoder, in order. An encoder is opened by a
/// plain function, so what it saw has nowhere else to go.
static GIVEN: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An MPEG-4 encoder that notes each picture before it encodes it.
struct Noting(Box<dyn Encoder>);

fn noting(params: &CodecParams) -> Result<Box<dyn Encoder>, CodecError> {
    let mut plain = EncodeFactory::new();
    cutlass_mpeg4::register_engine_encoders(&mut plain);
    Ok(Box::new(Noting(plain.open(params)?)))
}

impl Encoder for Noting {
    fn codec(&self) -> CodecId {
        self.0.codec()
    }

    fn push(&mut self, input: &AudioInput) -> Result<Vec<Packet>, CodecError> {
        self.0.push(input)
    }

    fn push_frame(&mut self, input: &FrameInput) -> Result<Vec<Packet>, CodecError> {
        let FrameInput::Cpu(frame) = input else {
            panic!("a picture that is not in memory");
        };
        assert_eq!((frame.width(), frame.height()), (WIDTH, HEIGHT));
        GIVEN
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(frame.bytes().to_vec());
        self.0.push_frame(input)
    }

    fn drain(&mut self) -> Result<Vec<Packet>, CodecError> {
        self.0.drain()
    }

    fn reset(&mut self) {
        self.0.reset();
    }

    fn cancel_flag(&self) -> Arc<AtomicBool> {
        self.0.cancel_flag()
    }
}

/// Two models in turn over a colour: the first slides by its own animation,
/// the second goes round on a turntable, both on a ground shadow, with a
/// transition between them, a camera that moves in and an effect at the end.
fn film(folder: &Path) -> Draft {
    let mut slides = cube(json!({"pbrMetallicRoughness":
        {"baseColorFactor": [0.8, 0.1, 0.05, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.4}}));
    let times = slides.floats(&[[0.0], [0.7], [1.0]]);
    let places = slides.floats(&[[-0.5, 0.0, 0.0], [0.5, 0.4, 0.0], [-0.5, 0.0, 0.0]]);
    slides.push(
        "animations",
        json!({
            "samplers": [{"input": times, "output": places}],
            "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
        }),
    );
    let shines = cube(json!({"pbrMetallicRoughness":
        {"baseColorFactor": [0.9, 0.8, 0.5, 1.0], "metallicFactor": 1.0, "roughnessFactor": 0.2}}));
    let mut requests = vec![
        json!({"op": "add_color", "track_id": "main", "segment_id": "wall", "material_id": "wall-c",
        "color": "#c8d4dc", "start": 0, "duration": 2 * SECOND}),
        json!({"op": "insert_track", "track_id": "models", "kind": "video"}),
    ];
    for (at, (id, glb)) in (0..).zip([("slides", slides), ("shines", shines)]) {
        let path = folder.join(format!("{id}.glb"));
        std::fs::write(&path, glb.bytes()).unwrap();
        let file = format!("m-{id}");
        requests.extend([
            json!({"op": "import", "medium": {"video": {"id": file, "type": "model", "path": path,
                "width": 1000, "height": 1000, "duration": 3 * SECOND, "has_audio": false}}}),
            json!({"op": "place", "track_id": "models", "segment": {"id": id, "material_id": file,
                "target_timerange": {"start": at * SECOND, "duration": SECOND}}}),
            json!({"op": "set_model", "segment_id": id, "light": "studio", "shadow": true}),
            json!({"op": "set_space", "segment_id": id, "on": true, "z": 0.0,
                "rotation_x": -18.0, "rotation_y": 25.0}),
        ]);
    }
    requests.extend([
        json!({"op": "set_animation", "segment_id": "shines", "kind": "loop",
            "animation": "cutlass-anim-loop-turntable", "duration": 4 * SECOND}),
        json!({"op": "set_transition", "segment_id": "slides", "transition": {
            "id": "join", "type": "transition", "name": "Dissolve",
            "effect_id": "cutlass-dissolve", "duration": SECOND / 2, "is_overlap": true}}),
        json!({"op": "add_camera", "track_id": "camera", "segment_id": "cam",
            "material_id": "cam-1", "start": 0, "duration": 2 * SECOND, "lens": 50.0,
            "preset": "cutlass-camera-push-in"}),
        json!({"op": "add_effect", "track_id": "fx", "segment_id": "fx", "material_id": "fx-1",
            "start": 3 * SECOND / 2, "duration": SECOND / 2, "effect_id": "recipe/vignette"}),
    ]);
    let mut draft = Draft::empty("film");
    draft.tracks[0].id = TrackId::new("main");
    draft.canvas_config.width = WIDTH as i32;
    draft.canvas_config.height = HEIGHT as i32;
    let mut session = Session::open(draft);
    for request in requests {
        let request: Request = serde_json::from_value(request).unwrap();
        session
            .apply(session.revision(), std::slice::from_ref(&request))
            .unwrap_or_else(|error| panic!("{error}"));
    }
    session.draft().clone()
}

/// What the preview shows of `draft` at `time`, opened just for that.
fn previewed(renderer: &Renderer, draft: &Draft, time: Micros) -> Vec<u8> {
    let mut clips = OpenClips::new();
    clips.set_patient(true);
    let layers = cutlass_eval::layers_in(
        &Snapshot::new(draft),
        time,
        &mut SoftwareDevice::new(),
        &ReaderFactory::new(),
        &mut clips,
        0,
        None,
    )
    .unwrap();
    let canvas = renderer.canvas(WIDTH, HEIGHT).unwrap();
    renderer.draw_frame(&canvas, &layers).unwrap();
    renderer.read(&canvas).unwrap()
}

#[test]
fn every_picture_exported_is_the_one_previewed() {
    let Some(renderer) = Renderer::for_test().expect("a GPU is required") else {
        eprintln!("skipped: no GPU");
        return;
    };
    let folder = std::env::temp_dir().join(format!("cutlass-model-frames-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let draft = film(&folder);
    let mut encoders = EncodeFactory::new();
    encoders.register(CodecId::Mpeg4, noting);
    let sources = MovieSources {
        draft: &draft,
        root: None,
        readers: &ReaderFactory::new(),
        fonts: &NoFonts,
        renderer: Some(&renderer),
        encoders: &encoders,
    };
    let request = ExportRequest {
        range: TimeRange::new(0, 2 * SECOND),
        short_side: HEIGHT,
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
    let out = folder.join("film.mp4");
    write_movie(&sources, &request, &out, &mut |_, _| true).unwrap();
    let given = std::mem::take(&mut *GIVEN.lock().unwrap());
    assert_eq!(given.len(), 60);

    // The preview is another renderer, and jumps about where the export runs
    // through.
    let other = Renderer::for_test().unwrap().unwrap();
    for step in 0..60 {
        let frame = step * 37 % 60;
        let time = Micros((frame as i64 * SECOND + 29) / 30);
        let shown = previewed(&other, &draft, time);
        let off = shown.iter().zip(&given[frame]).filter(|(a, b)| a != b);
        assert_eq!(off.count(), 0, "bytes that differ in frame {frame}");
    }
    // And they are pictures of something that moves, turns, joins and dims.
    for pair in [(0, 10), (20, 27), (33, 36), (44, 46), (50, 58)] {
        let (a, b) = (&given[pair.0], &given[pair.1]);
        let changed = a.iter().zip(b).filter(|(a, b)| a.abs_diff(**b) > 4).count();
        assert!(changed > 2_000, "{pair:?}: {changed}");
    }
    if let Some(keep) = std::env::var_os("CUTLASS_KEEP_PICTURES") {
        for frame in [0, 15, 28, 32, 40, 58] {
            let file = Path::new(&keep).join(format!("model-frame-{frame}.rgba"));
            std::fs::write(file, &given[frame]).unwrap();
        }
    }
    std::fs::remove_dir_all(&folder).unwrap();
}
