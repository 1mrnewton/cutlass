use std::path::Path;

use cutlass_glb::testing::{Glb, triangle};
use cutlass_model::{
    CameraAt, MaterialCamera, MaterialDraft, MaterialSpeed, MaterialTransition, SpeedMode, Track,
    TrackType,
};
use serde_json::json;

use super::*;
use crate::model_store::tests::{Folder, busy, reads};
use crate::{EvalError, FrameLayers, Snapshot, frame_in, layers_in};

const CANVAS: (i32, i32) = (320, 180);

/// A triangle that slides along x by its own animation: by as many units
/// as seconds have passed, up to 2. A second animation slides it the other
/// way.
fn slider() -> Vec<u8> {
    let mut glb: Glb = triangle();
    let times = glb.floats(&[[0.0], [2.0]]);
    for way in [1.0_f32, -1.0] {
        let moves = glb.floats(&[[0.0, 0.0, 0.0], [2.0 * way, 0.0, 0.0]]);
        glb.push(
            "animations",
            json!({
                "samplers": [{"input": times, "output": moves}],
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
            }),
        );
    }
    glb.bytes()
}

/// A draft showing `path` from 1 s in for `seconds`.
fn showing(path: &Path, seconds: i64) -> Draft {
    let mut draft = Draft::empty("D");
    (draft.canvas_config.width, draft.canvas_config.height) = CANVAS;
    draft.duration = Micros((seconds + 1) * 1_000_000);
    draft.materials.videos.push(model_material("model", path));
    draft.tracks[0]
        .segments
        .push(clip("clip", "model", 1, seconds));
    draft
}

fn model_material(id: &str, path: &Path) -> MaterialVideo {
    MaterialVideo {
        id: id.into(),
        kind: MaterialVideo::MODEL.into(),
        path: path.to_string_lossy().into_owned(),
        width: 100,
        height: 100,
        duration: Micros(4_000_000),
        ..MaterialVideo::default()
    }
}

fn clip(id: &str, material: &str, start: i64, seconds: i64) -> Segment {
    let mut segment = Segment::new(
        id,
        material,
        TimeRange::new(start * 1_000_000, seconds * 1_000_000),
    );
    segment.source_range = Some(TimeRange::new(0, seconds * 1_000_000));
    segment.clip.space.on = true;
    segment
}

fn drawn_with(clips: &mut OpenClips, draft: &Draft, time: i64, revision: u64) -> FrameLayers {
    let mut device = cutlass_renderer_software::SoftwareDevice::new();
    let media = cutlass_engine::ReaderFactory::default();
    layers_in(
        &Snapshot::new(draft),
        Micros(time),
        &mut device,
        &media,
        clips,
        revision,
        None,
    )
    .expect("a frame")
}

fn drawn(draft: &Draft, time: i64) -> FrameLayers {
    drawn_with(&mut OpenClips::new(), draft, time, 0)
}

/// The models in `frame`, bottom first, nested canvases and transitions
/// gone into.
fn models(frame: &FrameLayers) -> Vec<Arc<ModelFrame>> {
    let mut found = Vec::new();
    for layer in &frame.layers {
        match &layer.source {
            GpuSource::Model(model) => found.push(Arc::clone(model)),
            GpuSource::Nested(inner) => found.extend(models(inner)),
            GpuSource::Transition {
                outgoing, incoming, ..
            } => {
                found.extend(models(outgoing));
                found.extend(models(incoming));
            }
            _ => {}
        }
    }
    found
}

/// How far the slider has slid at `time`, which is how many seconds of its
/// animation have played.
fn slid(draft: &Draft, time: i64) -> f32 {
    let models = models(&drawn(draft, time));
    let [model] = models.as_slice() else {
        panic!("{} models at {time}", models.len());
    };
    model.pose.nodes[0][12]
}

fn close(got: f32, wanted: f32) {
    assert!((got - wanted).abs() < 1e-3, "{got}, not {wanted}");
}

#[test]
fn the_clips_own_time_plays_the_animation() {
    let folder = Folder::new();
    let path = folder.file("a.glb", &slider());
    let mut draft = showing(&path, 7);
    // From the clip's start, round and round.
    for (time, wanted) in [
        (1.0, 0.0),
        (1.5, 0.5),
        (2.75, 1.75),
        (3.5, 0.5),
        (7.25, 0.25),
    ] {
        close(slid(&draft, (time * 1e6) as i64), wanted);
    }
    // Past the end with the loop off it holds its last pose.
    draft.tracks[0].segments[0].model = Some(ModelLook {
        repeats: false,
        ..ModelLook::default()
    });
    close(slid(&draft, 1_500_000), 0.5);
    close(slid(&draft, 3_500_000), 2.0);
    close(slid(&draft, 7_900_000), 2.0);
    // Another animation, one the file lacks, and none.
    for (animation, wanted) in [
        (ModelAnimation::Number(1), -0.5),
        (ModelAnimation::Number(9), 0.5),
        (ModelAnimation::Still, 0.0),
    ] {
        draft.tracks[0].segments[0].model = Some(ModelLook {
            animation,
            ..ModelLook::default()
        });
        close(slid(&draft, 1_500_000), wanted);
    }
}

#[test]
fn speed_curves_reverse_and_a_trimmed_start_apply() {
    let folder = Folder::new();
    let path = folder.file("a.glb", &slider());
    let mut draft = showing(&path, 2);
    // Twice as fast.
    draft.tracks[0].segments[0].speed = 2.0;
    draft.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 4_000_000));
    close(slid(&draft, 1_500_000), 1.0);
    close(slid(&draft, 2_250_000), 0.5);
    // A curve that starts slow and ends fast.
    let mut curved = showing(&path, 1);
    curved.materials.speeds.push(MaterialSpeed {
        id: "curve".into(),
        mode: SpeedMode::Curve,
        curve_speed: serde_json::from_value(json!({
            "speed_points": [{"x": 0.0, "y": 0.5}, {"x": 1.0, "y": 1.5}],
        }))
        .unwrap(),
        ..MaterialSpeed::default()
    });
    curved.tracks[0].segments[0]
        .extra_material_refs
        .push("curve".into());
    let half = slid(&curved, 1_500_000);
    close(half, 0.375);
    // Backwards from its last moment.
    let mut back = showing(&path, 1);
    back.tracks[0].segments[0].reverse = true;
    close(slid(&back, 1_250_000), 0.75);
    // Started later in the animation.
    let mut late = showing(&path, 1);
    late.tracks[0].segments[0].source_range = Some(TimeRange::new(750_000, 1_000_000));
    close(slid(&late, 1_500_000), 1.25);
}

#[test]
fn a_clip_that_starts_before_its_animation_repeats_or_waits() {
    let folder = Folder::new();
    let mut draft = showing(&folder.file("a.glb", &slider()), 4);
    let range = |start: i64| Some(TimeRange::new(start, 4_000_000));
    draft.tracks[0].segments[0].source_range = range(-500_000);
    // A round is 2 s, so half a second before one starts is 1.5 s into it.
    for (time, seconds) in [(1_000_000, 1.5), (1_250_000, 1.75), (2_000_000, 0.5)] {
        assert_eq!(slid(&draft, time), seconds);
    }
    draft.tracks[0].segments[0].reverse = true;
    draft.tracks[0].segments[0].source_range = range(-3_000_000);
    // Backward from 1 s, past the start and on into the round before.
    assert!((slid(&draft, 1_500_000) - 0.5).abs() < 1e-4);
    assert!((slid(&draft, 2_500_000) - 1.5).abs() < 1e-4);
    draft.tracks[0].segments[0].reverse = false;
    draft.tracks[0].segments[0].source_range = range(-500_000);
    draft.tracks[0].segments[0].model = Some(ModelLook {
        repeats: false,
        ..ModelLook::default()
    });
    for (time, seconds) in [(1_000_000, 0.0), (1_250_000, 0.0), (2_000_000, 0.5)] {
        assert_eq!(slid(&draft, time), seconds);
    }
}

#[test]
fn a_frozen_model_holds_its_moment_and_still_answers_the_camera() {
    let folder = Folder::new();
    let path = folder.file("a.glb", &slider());
    let mut draft = showing(&path, 3);
    draft.materials.videos[0].freeze =
        serde_json::from_value(json!({"timestamp": 1_250_000})).expect("a freeze");
    let (early, late) = (drawn(&draft, 1_000_000), drawn(&draft, 3_900_000));
    assert_eq!(models(&early)[0], models(&late)[0]);
    close(slid(&draft, 2_000_000), 1.25);
    // The camera goes round it, so it is seen another way.
    let mut camera = Segment::new("camera", "cam", TimeRange::new(0, 9_000_000));
    camera.clip.space.on = true;
    camera.clip.space.rotation_y = 20.0;
    let mut row = Track::main("camera");
    row.kind = TrackType::Camera;
    row.segments.push(camera);
    draft.tracks.push(row);
    draft.materials.cameras.push(MaterialCamera {
        id: "cam".into(),
        ..MaterialCamera::default()
    });
    assert_ne!(
        cutlass_model::camera_at(&draft, Micros(2_000_000)),
        None::<CameraAt>
    );
    let turned = models(&drawn(&draft, 2_000_000))[0].clone();
    assert_ne!(turned.view, models(&early)[0].view);
    assert_eq!(turned.pose, models(&early)[0].pose);
}

#[test]
fn the_draft_need_not_say_a_model_is_in_3d_and_a_card_s_shape_is_ignored() {
    let folder = Folder::new();
    let path = folder.file("a.glb", &triangle().bytes());
    let plain = showing(&path, 1);
    let mut said = plain.clone();
    let segment = &mut said.tracks[0].segments[0];
    segment.clip.space.thickness = 0.4;
    segment.clip.space.bend = 90.0;
    segment.clip.space.hide_back = true;
    segment.clip.space.on = false;
    segment.edge = Some(cutlass_model::ClipEdge {
        corners: 0.5,
        ..cutlass_model::ClipEdge::default()
    });
    let (plain, said) = (drawn(&plain, 1_500_000), drawn(&said, 1_500_000));
    assert_eq!(models(&plain)[0].view, models(&said)[0].view);
    assert_eq!(plain.layers.len(), said.layers.len(), "no edge pass");
}

#[test]
fn a_look_lights_the_model_by_name_angle_and_height() {
    let studio = light_of(&ModelLook::default());
    assert_eq!(studio.room.id, "studio");
    let look = |light: &str, light_angle: f64, light_height: f64| {
        light_of(&ModelLook {
            light: light.into(),
            light_angle,
            light_height,
            ..ModelLook::default()
        })
    };
    assert_eq!(look("neon", 0.0, 0.0), studio);
    assert_eq!(look("studio", f64::NAN, f64::INFINITY), studio);
    for known in cutlass_model::MODEL_LIGHTS {
        assert_eq!(look(known.id, 0.0, 0.0).room.id, known.id);
    }
    // Turned to the right it comes from farther right, raised from higher.
    assert!(look("studio", 70.0, 0.0).toward()[0] > 0.3);
    let round = look("studio", 180.0, 0.0).toward();
    assert!(round[2] < 0.0 && round[1] > 0.3, "{round:?}");
    assert!(look("studio", 0.0, 90.0).toward()[1] > 0.999);
    assert!(look("studio", 0.0, -90.0).toward()[1] < 0.0);
}

/// What `draft` draws at 1.5 s, bottom first.
fn order(draft: &Draft) -> Vec<&'static str> {
    drawn(draft, 1_500_000)
        .layers
        .iter()
        .map(|layer| match &layer.source {
            GpuSource::Model(_) => "model",
            _ => "card",
        })
        .collect()
}

#[test]
fn a_model_takes_its_place_in_the_depth_of_the_scene() {
    let folder = Folder::new();
    let path = folder.file("a.glb", &triangle().bytes());
    let mut draft = showing(&path, 1);
    // Two colour cards above the model's row, one before it and one behind.
    for (id, z) in [("near", 0.5), ("far", -0.5)] {
        draft
            .materials
            .material_colors
            .push(cutlass_model::MaterialColorConfig {
                id: id.into(),
                is_color_clip: true,
                solid_color: "0xFFFF0000".into(),
                ..cutlass_model::MaterialColorConfig::default()
            });
        let mut card = Segment::new(id, id, TimeRange::new(0, 4_000_000));
        card.clip.space.on = true;
        card.clip.space.z = z;
        let mut row = Track::main(id);
        row.segments.push(card);
        draft.tracks.insert(0, row);
    }
    assert_eq!(order(&draft), ["card", "model", "card"]);
    draft.tracks[2].segments[0].clip.space.z = 0.9;
    assert_eq!(order(&draft), ["card", "card", "model"]);
    draft.tracks[2].segments[0].clip.space.z = -0.9;
    assert_eq!(order(&draft), ["model", "card", "card"]);
}

#[test]
fn an_edit_elsewhere_does_not_read_the_file_again() {
    let folder = Folder::new();
    let path = folder.file("a.glb", &triangle().bytes());
    let mut draft = showing(&path, 1);
    // The same model stands in a compound the playhead is not on.
    let mut outer = Draft::empty("outer");
    outer.canvas_config = draft.canvas_config.clone();
    outer.materials.drafts.push(MaterialDraft {
        id: "inside".into(),
        draft: Some(Box::new(draft.clone())),
        ..MaterialDraft::default()
    });
    outer.tracks[0].segments.push(clip("group", "inside", 0, 2));
    let mut clips = OpenClips::new();
    assert_eq!(
        models(&drawn_with(&mut clips, &outer, 1_500_000, 0)).len(),
        1
    );
    for revision in 1..6 {
        outer.name = format!("edit {revision}");
        assert!(models(&drawn_with(&mut clips, &outer, 9_000_000, revision)).is_empty());
    }
    drawn_with(&mut clips, &outer, 1_500_000, 6);
    let mut own = OpenClips::new();
    for revision in 0..4 {
        draft.name = format!("edit {revision}");
        assert_eq!(
            models(&drawn_with(&mut own, &draft, 1_500_000, revision)).len(),
            1
        );
    }
    assert_eq!(reads(&path), 1);
}

#[test]
fn a_film_of_many_models_holds_few_of_them_at_a_time() {
    let folder = Folder::new();
    let mut draft = Draft::empty("D");
    (draft.canvas_config.width, draft.canvas_config.height) = CANVAS;
    draft.duration = Micros(8_000_000);
    for at in 0..8 {
        let path = folder.file(&format!("{at}.glb"), &slider());
        let id = format!("m{at}");
        draft.materials.videos.push(model_material(&id, &path));
        draft.tracks[0].segments.push(clip(&id, &id, at, 1));
    }
    let one = crate::read_model(&folder.0.join("0.glb")).unwrap().bytes();
    let mut whole = crate::nested::grouped(draft.clone(), "outer");
    whole.tracks[0].segments[0].target = TimeRange::new(0, 8_000_000);
    whole.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 8_000_000));
    // On the timeline and in a compound clip alike.
    for draft in [draft, whole] {
        let mut clips = OpenClips::new();
        clips.models().hold_at_most(one * 2);
        for quarter in 0..32 {
            let frame = drawn_with(&mut clips, &draft, quarter * 250_000, 0);
            assert_eq!(models(&frame).len(), 1, "at {quarter}");
            let held = clips.models().holding().len();
            assert!(held <= 3, "{held} at {quarter}");
        }
    }
}

#[test]
fn a_preview_draws_the_rest_while_a_large_file_is_read_and_an_export_waits() {
    let folder = Folder::new();
    let path = folder.file("large.glb", &triangle().bytes());
    let draft = showing(&path, 1);
    let mut preview = OpenClips::new();
    preview.set_patient(false);
    let held = busy();
    assert!(models(&drawn_with(&mut preview, &draft, 1_500_000, 0)).is_empty());
    assert!(preview.take_stale(), "it is drawn again");
    drop(held);
    assert_eq!(models(&drawn(&draft, 1_500_000)).len(), 1, "the export's");
    while {
        drawn_with(&mut preview, &draft, 1_500_000, 0);
        preview.take_stale()
    } {
        std::thread::yield_now();
    }
    assert_eq!(
        models(&drawn_with(&mut preview, &draft, 1_500_000, 0)).len(),
        1
    );
    assert_eq!(reads(&path), 1);
}

#[test]
fn a_preview_whose_gpu_is_not_ready_draws_the_rest_until_it_is() {
    let folder = Folder::new();
    let draft = showing(&folder.file("a.glb", &slider()), 2);
    let outer = crate::nested::grouped(draft.clone(), "outer");
    for draft in [draft, outer] {
        let mut clips = OpenClips::new();
        clips.hold_models(true);
        // An export waits for nothing but the file.
        assert_eq!(
            models(&drawn_with(&mut clips, &draft, 2_500_000, 0)).len(),
            1
        );
        assert!(!clips.take_stale());
        clips.set_patient(false);
        assert!(models(&drawn_with(&mut clips, &draft, 2_500_000, 0)).is_empty());
        assert!(clips.take_stale(), "it is asked for again");
        // Where no model is, there is nothing to wait for.
        assert!(models(&drawn_with(&mut clips, &draft, 500_000, 0)).is_empty());
        assert!(!clips.take_stale());
        clips.hold_models(false);
        assert_eq!(
            models(&drawn_with(&mut clips, &draft, 2_500_000, 0)).len(),
            1
        );
        assert!(!clips.take_stale());
    }
    // One that will never show is not waited for.
    let broken = showing(&folder.file("b.glb", b"glTFjunk"), 2);
    let mut clips = OpenClips::new();
    drawn_with(&mut clips, &broken, 2_500_000, 0);
    clips.set_patient(false);
    clips.hold_models(true);
    drawn_with(&mut clips, &broken, 2_500_000, 0);
    assert!(!clips.take_stale());
}

#[test]
fn a_model_the_gpu_has_not_got_yet_is_left_out_and_asked_for_ahead_of_time() {
    use std::sync::Mutex;
    let folder = Folder::new();
    let path = folder.file("a.glb", &slider());
    let model = crate::read_model(&path).unwrap();
    let draft = showing(&path, 2);
    let outer = crate::nested::grouped(draft.clone(), "outer");
    for draft in [draft, outer] {
        let mut clips = OpenClips::new();
        clips.set_patient(false);
        let (asked, open) = (Arc::new(Mutex::new(0)), Arc::new(Mutex::new(false)));
        clips.set_model_gate(Some(Arc::new({
            let (asked, open, id) = (Arc::clone(&asked), Arc::clone(&open), model.id());
            move |model| {
                assert_eq!(model.id(), id);
                *asked.lock().unwrap() += 1;
                *open.lock().unwrap()
            }
        })));
        // Before the clip plays the gate sees it, and nothing is missing.
        let media = cutlass_engine::ReaderFactory::default();
        clips.preroll(&media, &draft, 0, Micros(500_000), Micros(2_000_000));
        assert_eq!(*asked.lock().unwrap(), 1);
        assert!(!clips.take_stale());
        assert!(models(&drawn_with(&mut clips, &draft, 2_500_000, 0)).is_empty());
        assert!(clips.take_stale(), "it is asked for again");
        *open.lock().unwrap() = true;
        assert_eq!(
            models(&drawn_with(&mut clips, &draft, 2_500_000, 0)).len(),
            1
        );
        assert!(!clips.take_stale());
        // An export has it whatever a preview's gate says.
        *open.lock().unwrap() = false;
        clips.set_patient(true);
        assert_eq!(
            models(&drawn_with(&mut clips, &draft, 2_500_000, 0)).len(),
            1
        );
    }
}

#[test]
fn a_missing_or_broken_file_leaves_the_clip_off_the_frame() {
    let folder = Folder::new();
    let mut whole = slider();
    let broken = folder.file("broken.glb", b"glTF but not really");
    whole.truncate(whole.len() / 2);
    let cut = folder.file("cut.glb", &whole);
    for path in &[folder.0.join("gone.glb"), broken, cut] {
        let draft = showing(path, 1);
        assert!(models(&drawn(&draft, 1_500_000)).is_empty());
        assert!(crate::model_problem(path).is_some(), "{path:?}");
        let mut clips = OpenClips::new();
        clips.set_patient(false);
        drawn_with(&mut clips, &draft, 1_500_000, 0);
        assert!(!clips.take_stale(), "nothing is on its way");
    }
}

fn composed(draft: &Draft, time: i64) -> Result<cutlass_compositor::Frame, String> {
    let mut device = cutlass_renderer_software::SoftwareDevice::new();
    let media = cutlass_engine::ReaderFactory::default();
    let mut clips = OpenClips::new();
    let snapshot = Snapshot::new(draft);
    frame_in(
        &snapshot,
        Micros(time),
        &mut device,
        &media,
        &mut clips,
        0,
        None,
    )
    .map_err(|error| {
        assert!(matches!(error, EvalError::Model(_)));
        error.to_string()
    })
}

#[test]
fn the_cpu_refuses_a_frame_with_a_model_and_names_the_clip() {
    let folder = Folder::new();
    let path = folder.file("a.glb", &triangle().bytes());
    let mut draft = showing(&path, 1);
    assert_eq!(
        composed(&draft, 1_500_000).unwrap_err(),
        "clip clip is a 3D model, which only a graphics processor (GPU) can draw"
    );
    // Before and after it, and with it hidden or faded out, nothing is
    // missing from the frame.
    assert!(composed(&draft, 500_000).is_ok());
    assert!(composed(&draft, 2_500_000).is_ok());
    draft.tracks[0].segments[0].clip.alpha = 0.0;
    assert!(composed(&draft, 1_500_000).is_ok());
    draft.tracks[0].segments[0].clip.alpha = 1.0;
    let outer = crate::nested::grouped(draft.clone(), "outer");
    assert!(composed(&outer, 2_000_000).is_ok());
    draft.tracks[0].segments[0].visible = false;
    assert!(composed(&draft, 1_500_000).is_ok());
    assert_eq!(reads(&path), 0, "it is refused without reading the file");
}

#[test]
fn the_models_of_a_range_are_named_compounds_and_transitions_too() {
    let path = Path::new("/nowhere/a.glb");
    let mut draft = showing(path, 1);
    let named = |draft: &Draft, start: i64, length: i64| {
        model_clips(draft, &TimeRange::new(start, length))
            .iter()
            .map(|clip| clip.id.to_string())
            .collect::<Vec<_>>()
    };
    assert_eq!(named(&draft, 0, 1_000_000), [""; 0]);
    assert_eq!(named(&draft, 0, 1_000_001), ["clip"]);
    assert_eq!(named(&draft, 2_000_000, 1_000_000), [""; 0]);
    // Inside a compound, whichever part of it plays.
    let outer = crate::nested::grouped(draft.clone(), "outer");
    assert_eq!(named(&outer, 2_000_000, 100_000), ["clip"]);
    assert_eq!(named(&outer, 0, 1_000_000), [""; 0]);
    // A transition over the cut shows it before it starts.
    let mut before = clip("before", "colour", 0, 1);
    before.extra_material_refs.push("mix".into());
    draft.tracks[0].segments.insert(0, before);
    draft.materials.transitions.push(MaterialTransition {
        id: "mix".into(),
        duration: Micros(600_000),
        is_overlap: true,
        ..MaterialTransition::default()
    });
    assert_eq!(named(&draft, 0, 700_000), [""; 0]);
    assert_eq!(named(&draft, 0, 800_000), ["clip"]);
    // Hidden, it is shown nowhere.
    draft.tracks[0].attribute = TrackAttribute(TrackAttribute::HIDE);
    assert_eq!(named(&draft, 0, 9_000_000), [""; 0]);
}

/// `count` clips of a second end to end, each of its own material with a
/// transition into the next.
fn long_row(count: i64) -> Draft {
    let mut draft = Draft::empty("D");
    draft.tracks[0].segments.clear();
    for at in 0..count {
        let id = format!("film{at}");
        draft.materials.videos.push(MaterialVideo::new(id.clone()));
        let mut film = clip(&id, &id, at, 1);
        let mix = format!("mix{at}");
        film.extra_material_refs.push(mix.as_str().into());
        draft.tracks[0].segments.push(film);
        draft.materials.transitions.push(MaterialTransition {
            id: mix.as_str().into(),
            duration: Micros(600_000),
            is_overlap: true,
            ..MaterialTransition::default()
        });
    }
    draft
}

/// The window asks at every repaint. Looking up each clip's transitions
/// made one ask take over half a second here, in a debug build.
#[test]
fn asking_which_models_show_stays_quick_in_a_long_project() {
    const CLIPS: i64 = 4_000;
    let plain = long_row(CLIPS);
    let mut one = plain.clone();
    let film = MaterialVideo::new("film2000");
    let model = model_material("film2000", Path::new("/nowhere/a.glb"));
    let at = one.materials.videos.iter().position(|it| it.id == film.id);
    one.materials.videos[at.unwrap()] = model;
    let time = |draft: &Draft, second: i64, wanted: usize| {
        (0..5)
            .map(|_| {
                let started = std::time::Instant::now();
                let clips = model_clips(draft, &TimeRange::new(second * 1_000_000 + 900_000, 1));
                for clip in &clips {
                    assert_eq!(model_path(draft, &clip.id).as_ref(), Some(&clip.path));
                }
                assert_eq!(clips.len(), wanted, "{second}");
                started.elapsed()
            })
            .min()
            .unwrap()
    };
    let slowest = [
        time(&plain, 2_000, 0),
        time(&one, 10, 0),
        // Over the cut before it, in it, and in the clip after.
        time(&one, 1_999, 1),
        time(&one, 2_000, 1),
        time(&one, 2_002, 0),
    ]
    .into_iter()
    .max()
    .unwrap();
    assert!(slowest.as_millis() < 100, "{slowest:?}");
}

#[test]
fn two_compounds_with_one_clip_id_name_both_their_files() {
    let mut draft = Draft::empty("D");
    draft.tracks[0].segments.clear();
    for (at, name) in ["a", "b"].into_iter().enumerate() {
        let mut inner = showing(Path::new(&format!("/nowhere/{name}.glb")), 1);
        inner.id = name.into();
        let material = format!("nest-{name}");
        draft.materials.drafts.push(MaterialDraft {
            id: material.as_str().into(),
            draft: Some(Box::new(inner)),
            ..MaterialDraft::default()
        });
        let outer = clip(&format!("outer-{name}"), &material, at as i64, 1);
        draft.tracks[0].segments.push(outer);
    }
    let clips = model_clips(&draft, &TimeRange::new(0, 2_000_000));
    let names: Vec<_> = clips.iter().map(ModelClip::name).collect();
    assert_eq!(names, ["a.glb", "b.glb"]);
}

#[test]
fn no_tool_reads_a_model_as_footage() {
    let folder = Folder::new();
    let path = folder.file("car.glb", &slider());
    let mut draft = showing(&path, 2);
    let id = SegmentId::new("clip");
    let refused = [
        crate::stable_ask(&draft, None, &id)
            .unwrap_err()
            .to_string(),
        crate::faces_ask(&draft, None, &id).unwrap_err().to_string(),
        crate::relight_ask(&draft, None, &id)
            .unwrap_err()
            .to_string(),
        crate::reframe_ask(&draft, None, &id)
            .unwrap_err()
            .to_string(),
        crate::isolate_ask(&draft, None, &id, crate::VoiceClean::Rest)
            .unwrap_err()
            .to_string(),
    ];
    for why in &refused[..4] {
        assert!(why.contains("only a video clip"), "{why}");
    }
    assert!(refused[4].contains("no sound"), "{}", refused[4]);
    let segment = &draft.tracks[0].segments[0];
    assert!(!cutlass_engine::contributes_sound(&draft, segment));
    // Freeze is told the moment of the animation, reversed or not.
    let point = crate::freeze_point(&draft, &id, Micros(1_500_000)).unwrap();
    assert_eq!(point.freeze.timestamp, Micros(500_000));
    draft.tracks[0].segments[0].reverse = true;
    let point = crate::freeze_point(&draft, &id, Micros(1_500_000)).unwrap();
    assert!((point.freeze.timestamp.0 - 1_500_000).abs() <= 1);
}

/// The model stays as large and stands where it was as its animation moves
/// it, and is as near as that takes it.
#[test]
fn an_animation_changes_how_near_a_model_is_and_not_its_size() {
    let folder = Folder::new();
    let mut glb = triangle();
    let times = glb.floats(&[[0.0], [1.0]]);
    let nearer = glb.floats(&[[0.0; 3], [0.0, 0.0, 1.0]]);
    let larger = glb.floats(&[[1.0; 3], [3.0; 3]]);
    glb.push(
        "animations",
        json!({
            "samplers": [
                {"input": times, "output": nearer},
                {"input": times, "output": larger},
            ],
            "channels": [
                {"sampler": 0, "target": {"node": 0, "path": "translation"}},
                {"sampler": 1, "target": {"node": 0, "path": "scale"}},
            ],
        }),
    );
    let path = folder.file("a.glb", &glb.bytes());
    let mut draft = showing(&path, 2);
    draft.tracks[0].segments[0].model = Some(ModelLook {
        repeats: false,
        ..ModelLook::default()
    });
    let mut clips = OpenClips::new();
    clips.set_patient(true);
    let placed = |time: i64| {
        let segment = &draft.tracks[0].segments[0];
        placed_model(&draft, segment, Micros(time), (320, 180), &clips).expect("a model")
    };
    let (rest, moved) = (placed(1_000_000), placed(2_000_000));
    let view = |placed: &PlacedModel| {
        let GpuSource::Model(frame) = &placed.layer.source else {
            panic!("a model");
        };
        frame.view
    };
    assert_eq!(view(&rest), view(&moved), "the fit is the one at rest");
    // A unit nearer: 0.8 of the canvas's height is the triangle's one unit.
    let unit = 0.8 * 180.0;
    assert!((rest.far - moved.far - unit).abs() < 1e-3);
    assert!(moved.depth_row()[2] > rest.depth_row()[2]);
}

/// Says what a model fills of its card, as an app with the file read does.
struct Read<'a>(&'a Draft, &'a Path);

impl cutlass_editor::TextSizes for Read<'_> {
    fn text_size(&self, _: &Segment, _: Micros) -> Option<(f64, f64)> {
        None
    }

    fn model_body(&self, segment: &Segment, time: Micros) -> Option<cutlass_editor::ModelBody> {
        let [low, high] = model_fills(self.0, segment, time, self.1)?;
        Some(cutlass_editor::ModelBody { low, high })
    }
}

/// The box the editor puts round a model is the one round the corners the
/// renderer draws, however the clip is placed and wherever its animation is.
#[test]
fn the_editors_box_is_round_the_model_the_renderer_draws() {
    let folder = Folder::new();
    let path = folder.file("a.glb", &slider());
    let plain = showing(&path, 4);
    type Edit = fn(&mut Draft);
    let edits: [Edit; 6] = [
        |_| {},
        |draft| draft.tracks[0].segments[0].clip.space.rotation_y = 70.0,
        |draft| {
            let clip = &mut draft.tracks[0].segments[0].clip;
            (clip.transform.x, clip.transform.y) = (0.3, -0.2);
            (clip.space.z, clip.space.rotation_x) = (-0.8, 25.0);
            clip.space.rotation_y = 200.0;
            clip.space.pivot_z = -0.2;
            clip.flip.horizontal = true;
        },
        |draft| {
            let segment = &mut draft.tracks[0].segments[0];
            segment.uniform_scale.on = false;
            (segment.clip.scale.x, segment.clip.scale.y) = (0.5, 0.9);
            segment.clip.rotation = 35.0;
            segment.clip.space.rotation_y = -40.0;
            (segment.clip.pivot.x, segment.clip.pivot.y) = (0.4, -0.3);
            segment.clip.flip.vertical = true;
        },
        |draft| {
            let clip = &mut draft.tracks[0].segments[0].clip;
            clip.space.own_lens = 24.0;
            (clip.transform.x, clip.space.rotation_y) = (0.4, 50.0);
        },
        |draft| {
            draft.materials.cameras.push(MaterialCamera {
                id: "cam".into(),
                ..MaterialCamera::default()
            });
            let mut camera = Segment::new("eye", "cam", TimeRange::new(0, 9_000_000));
            camera.clip.space.on = true;
            (camera.clip.transform.x, camera.clip.space.rotation_y) = (0.4, -12.0);
            let mut row = Track::main("camera");
            row.kind = TrackType::Camera;
            row.segments.push(camera);
            draft.tracks.insert(0, row);
        },
    ];
    for (at, edit) in edits.into_iter().enumerate() {
        let mut draft = plain.clone();
        edit(&mut draft);
        for time in [1_000_000, 2_500_000] {
            // Held while the box is asked for, as an open window holds it.
            let mut clips = OpenClips::new();
            let frame = drawn_with(&mut clips, &draft, time, 0);
            let models = models(&frame);
            let model = models.first().expect("a model");
            let bounds = model.pose.bounds;
            let corners = (0..8).map(|corner| {
                let point = [0, 1, 2].map(|axis| {
                    let ends = [bounds.min[axis], bounds.max[axis]];
                    f64::from(ends[corner >> axis & 1])
                });
                model.view.project(point).expect("ahead")
            });
            let sizes = Read(&draft, &path);
            let stage =
                cutlass_editor::stage_box(&draft, &"clip".into(), Micros(time), &sizes).unwrap();
            let shown = stage.shown_corners().expect("ahead");
            // Along the box's own top and side.
            let lean = (shown[1].1 - shown[0].1).atan2(shown[1].0 - shown[0].0);
            let (sin, cos) = lean.sin_cos();
            let along = |(x, y): (f64, f64)| [x * cos + y * sin, y * cos - x * sin];
            let far = f64::INFINITY;
            let [low, high] = corners.map(along).fold([[far; 2], [-far; 2]], |[l, h], p| {
                [
                    [l[0].min(p[0]), l[1].min(p[1])],
                    [h[0].max(p[0]), h[1].max(p[1])],
                ]
            });
            for (ours, theirs) in [(along(shown[0]), low), (along(shown[2]), high)] {
                for axis in 0..2 {
                    let off = (ours[axis] - theirs[axis]).abs();
                    assert!(off < 1e-3, "edit {at} at {time}: {ours:?} {theirs:?}");
                }
            }
        }
    }
    // With nobody holding it, asking does not read the file.
    let before = reads(&path);
    let segment = &plain.tracks[0].segments[0];
    assert!(model_fills(&plain, segment, Micros(1_000_000), &path).is_none());
    assert_eq!(reads(&path), before);
}
