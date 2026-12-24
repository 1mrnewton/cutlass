//! The 3D model's panel, stage box and map, in a window drawn offscreen.

use cutlass_model::{
    Draft, MaterialVideo, Micros, ModelAnimation, ModelLook, Segment, SegmentId, TimeRange, Track,
};
use cutlass_settings::Settings;
use egui::{Pos2, Rect, Vec2, accesskit};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT as _, Queryable as _};
use serde_json::json;

use super::super::{Shelf, ViewState, screen_point, show};
use super::*;

type Window = Harness<'static, (Shell, ViewState)>;

/// A red cube that turns in the file's animations `names`.
fn cube(names: &[&str]) -> Vec<u8> {
    let red = json!({"pbrMetallicRoughness": {
        "baseColorFactor": [0.8, 0.02, 0.02, 1.0], "metallicFactor": 0.0}});
    let mut glb = cutlass_glb::testing::cube(red);
    for name in names {
        let input = glb.floats(&[[0.0], [1.0]]);
        let output = glb.floats(&[[0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]]);
        glb.push(
            "animations",
            json!({
                "name": name,
                "samplers": [{"input": input, "output": output}],
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "rotation"}}],
            }),
        );
    }
    glb.bytes()
}

/// A project folder gone when dropped.
struct Project(std::path::PathBuf);

impl Drop for Project {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A project with a filmed clip, and over it on a row of its own the model
/// `robot.glb` with the animations `names`.
fn project(name: &str, names: &[&str], locked: bool) -> Project {
    let folder =
        Project(std::env::temp_dir().join(format!("cutlass-panel-{name}-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&folder.0);
    let mut draft = Draft::empty("draft");
    let length = Micros(4_000_000);
    draft.materials.videos.push(MaterialVideo {
        path: "film.mp4".to_owned(),
        width: 1920,
        height: 1080,
        duration: length,
        ..MaterialVideo::new("film")
    });
    draft.materials.videos.push(MaterialVideo {
        kind: MaterialVideo::MODEL.to_owned(),
        path: "robot.glb".to_owned(),
        width: 1080,
        height: 1080,
        duration: length,
        ..MaterialVideo::new("robot")
    });
    let clip = |id: &str| {
        let mut clip = Segment::new(id, id, TimeRange::new(0, length.0));
        clip.source_range = Some(TimeRange::new(0, length.0));
        clip
    };
    draft.tracks[0].segments.push(clip("film"));
    let mut row = Track::main("models");
    row.flag = cutlass_model::TrackFlag::SubVideo;
    let mut robot = clip("robot");
    robot.clip.space.on = true;
    row.segments.push(robot);
    if locked {
        row.attribute = cutlass_model::TrackAttribute(cutlass_model::TrackAttribute::LOCK);
    }
    draft.tracks.push(row);
    cutlass_store::Folder::new(draft).save(&folder.0).unwrap();
    std::fs::write(folder.0.join("robot.glb"), cube(names)).unwrap();
    folder
}

fn open(folder: &Project) -> Shell {
    let (decoders, encoders) = crate::register_codecs();
    let mut shell = Shell::new(decoders, encoders, Settings::default());
    shell.open_folder(&folder.0).unwrap();
    // Read here, so no test waits for a thread.
    cutlass_eval::read_model_motions(&folder.0.join("robot.glb")).unwrap();
    shell
}

fn window(mut shell: Shell, clip: &str, size: Vec2) -> Window {
    shell.select(Some(SegmentId::new(clip)));
    let mut view = ViewState::new();
    // The empty media shelf's line has a glyph the test fonts lack.
    view.library_shelf = Shelf::Filters;
    let mut harness = Harness::builder()
        .with_size(size)
        .wgpu()
        .allow_missing_glyphs()
        .build_ui_state(
            |ui, (shell, view): &mut (Shell, ViewState)| show(shell, ui, view, None),
            (shell, view),
        );
    harness.run_steps(3);
    harness
}

const TALL: Vec2 = Vec2::new(1280.0, 1300.0);

fn look(harness: &Window) -> ModelLook {
    harness.state().0.model_look().unwrap()
}

/// Every name in the window, and every word painted on it: tabs and row
/// names are painted.
fn labels(harness: &Window) -> Vec<String> {
    fn words(shape: &egui::Shape, into: &mut Vec<String>) {
        match shape {
            egui::Shape::Text(text) => into.push(text.galley.text().to_owned()),
            egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| words(shape, into)),
            _ => {}
        }
    }
    let mut found: Vec<String> = harness
        .root()
        .children_recursive()
        .filter_map(|node| node.accesskit_node().label())
        .collect();
    for clipped in &harness.output().shapes {
        words(&clipped.shape, &mut found);
    }
    found
}

fn has(labels: &[String], name: &str) -> bool {
    labels.iter().any(|label| label == name)
}

/// One undo puts the look back as it was, and there is nothing before it.
fn undoes_in_one(harness: &mut Window) {
    let shell = &mut harness.state_mut().0;
    shell.undo().unwrap();
    assert_eq!(shell.model_look(), Some(ModelLook::default()));
    assert!(!shell.can_undo());
}

fn click(harness: &mut Window, name: &str) {
    harness.get_by_label(name).click();
    harness.run_steps(3);
}

/// Open the animation picker, which shows `now`, and pick `next`.
fn pick(harness: &mut Window, now: &str, next: &str) {
    let picker = harness.get_by_role_and_label(accesskit::Role::ComboBox, "Animation");
    assert_eq!(picker.value().as_deref(), Some(now));
    picker.click();
    harness.run_steps(3);
    click(harness, next);
}

#[test]
fn each_control_is_one_change_that_one_undo_takes_back() {
    let folder = project("controls", &["Walk", "Run"], false);
    let mut harness = window(open(&folder), "robot", TALL);
    let plain = ModelLook::default();
    click(&mut harness, "Hard light");
    let hard = ModelLook {
        light: "hard".to_owned(),
        ..plain.clone()
    };
    assert_eq!(look(&harness), hard);
    // The one it has already is no change.
    click(&mut harness, "Hard light");
    undoes_in_one(&mut harness);

    for (name, next) in [
        (
            "Ground shadow",
            ModelLook {
                shadow: !plain.shadow,
                ..plain.clone()
            },
        ),
        (
            "Loop",
            ModelLook {
                repeats: !plain.repeats,
                ..plain.clone()
            },
        ),
    ] {
        harness.run_steps(2);
        click(&mut harness, name);
        assert_eq!(look(&harness), next, "{name}");
        undoes_in_one(&mut harness);
    }

    harness.run_steps(2);
    pick(&mut harness, "Walk", "Run (1.0s)");
    assert_eq!(look(&harness).animation, ModelAnimation::Number(1));
    undoes_in_one(&mut harness);
    harness.run_steps(2);
    pick(&mut harness, "Walk", "None");
    assert_eq!(look(&harness).animation, ModelAnimation::Still);
    // Nothing plays, so there is nothing to start over.
    assert!(!has(&labels(&harness), "Loop"));
    undoes_in_one(&mut harness);
}

#[test]
fn a_dial_lights_the_model_as_it_turns_and_a_whole_drag_is_one_undo_step() {
    let folder = project("dials", &[], false);
    let mut harness = window(open(&folder), "robot", TALL);
    for (name, expected) in [
        ("Light angle", [48.0, 81.0, 137.0, 153.0]),
        ("Light height", [-90.0, -83.0, -27.0, -11.0]),
    ] {
        let value = |harness: &Window| {
            let look = look(harness);
            if name == "Light angle" {
                assert_eq!(look.light_height, 0.0);
                look.light_angle
            } else {
                assert_eq!(look.light_angle, 0.0);
                look.light_height
            }
        };
        let dial = harness.get_by_label(name).rect();
        // Round to the viewer's right, or up from the foot.
        let steps = [(4.0, 20.0), (12.0, 12.0), (20.0, -4.0), (20.0, -10.0)];
        harness.hover_at(dial.center() + steps[0].into());
        harness.run_steps(1);
        harness.drag_at(dial.center() + steps[0].into());
        harness.run_steps(1);
        for (step, expected) in steps.into_iter().zip(expected) {
            harness.hover_at(dial.center() + step.into());
            harness.run_steps(2);
            let value = value(&harness);
            assert!(
                (value - expected).abs() <= 1.0,
                "{name} is {value} while held at {step:?}"
            );
        }
        harness.drop_at(dial.center() + steps[3].into());
        harness.run_steps(3);
        assert!((value(&harness) - expected[3]).abs() <= 1.0);
        let look = look(&harness);
        // Its own button puts it back, as a step of its own.
        click(&mut harness, &format!("Reset {}", name.to_lowercase()));
        assert_eq!(self::look(&harness), ModelLook::default());
        harness.state_mut().0.undo().unwrap();
        assert_eq!(self::look(&harness), look);
        undoes_in_one(&mut harness);
        harness.run_steps(2);
    }
}

#[test]
fn a_dials_number_lights_the_model_as_it_is_scrubbed_and_is_one_undo_step() {
    let folder = project("scrub", &[], false);
    let mut harness = window(open(&folder), "robot", TALL);
    // The unit is drawn before the number, and is what is dragged.
    let number = number_field(&harness, "Light angle in degrees").rect();
    let unit = number.left_center() - Vec2::new(8.0, 0.0);
    harness.hover_at(unit);
    harness.run_steps(1);
    harness.drag_at(unit);
    harness.run_steps(1);
    let mut seen = Vec::new();
    for by in [10.0, 20.0, 30.0] {
        harness.hover_at(unit + Vec2::new(by, 0.0));
        harness.run_steps(2);
        seen.push(look(&harness).light_angle);
    }
    harness.drop_at(unit + Vec2::new(30.0, 0.0));
    harness.run_steps(3);
    assert!(
        seen[0] > 0.0 && seen[0] < seen[1] && seen[1] < seen[2],
        "{seen:?}"
    );
    assert_eq!(look(&harness).light_angle, seen[2]);
    undoes_in_one(&mut harness);
}

fn number_field<'a>(harness: &'a Window, name: &'a str) -> egui_kittest::Node<'a> {
    harness.get_by_role_and_label(accesskit::Role::TextInput, name)
}

/// Type `text` into the box called `name`.
fn type_in(harness: &mut Window, name: &str, text: &str) {
    number_field(harness, name).click();
    harness.run_steps(2);
    harness.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    harness.run_steps(1);
    number_field(harness, name).type_text(text);
    harness.run_steps(1);
    harness.key_press(egui::Key::Enter);
    harness.run_steps(3);
}

/// egui tells a field twice that it lost focus. The second time the box
/// shows the number from before again, which must not be sent.
#[test]
fn a_typed_number_stays_and_an_escaped_one_is_left_out() {
    let folder = project("typed", &[], false);
    let mut harness = window(open(&folder), "robot", TALL);
    type_in(&mut harness, "Light angle in degrees", "30");
    assert_eq!(look(&harness).light_angle, 30.0);
    undoes_in_one(&mut harness);

    number_field(&harness, "Light angle in degrees").click();
    harness.run_steps(2);
    number_field(&harness, "Light angle in degrees").type_text("45");
    harness.run_steps(1);
    harness.key_press(egui::Key::Escape);
    harness.run_steps(3);
    assert_eq!(look(&harness), ModelLook::default());
}

#[test]
fn a_lights_height_stops_where_the_light_is_straight_above() {
    let folder = project("height", &[], false);
    for (light, above) in [("studio", 52.0), ("soft", 32.0), ("hard", 52.0)] {
        let mut shell = open(&folder);
        shell.select(Some(SegmentId::new("robot")));
        shell
            .set_model_look(&ModelLook {
                light: light.to_owned(),
                light_angle: 10.0,
                ..ModelLook::default()
            })
            .unwrap();
        let mut harness = window(shell, "robot", TALL);
        type_in(&mut harness, "Light height in degrees", "80");
        assert_eq!(look(&harness).light_height, above, "{light}, typed");
        // A press sets the keyboard on the dial, and the arrows go no farther.
        let dial = harness.get_by_label("Light height").rect();
        let top = dial.center() - Vec2::new(0.0, 20.0);
        harness.hover_at(top);
        harness.run_steps(1);
        harness.drag_at(top);
        harness.run_steps(1);
        harness.drop_at(top);
        harness.run_steps(2);
        harness.key_press(egui::Key::ArrowUp);
        harness.run_steps(2);
        assert_eq!(look(&harness).light_height, above, "{light}, by arrow");
        harness.key_press(egui::Key::ArrowDown);
        harness.run_steps(2);
        assert_eq!(look(&harness).light_height, above - 1.0, "{light}, down");
        type_in(&mut harness, "Light height in degrees", "-200");
        assert_eq!(look(&harness).light_height, -90.0, "{light}, below");
    }

    // One stored past it, as another light left it, shows where it is and
    // is not changed by being looked at.
    let mut shell = open(&folder);
    shell.select(Some(SegmentId::new("robot")));
    let high = ModelLook {
        light: "soft".to_owned(),
        light_height: 52.0,
        ..ModelLook::default()
    };
    shell.set_model_look(&high).unwrap();
    let harness = window(shell, "robot", TALL);
    assert_eq!(look(&harness), high);
    let number = number_field(&harness, "Light height in degrees");
    assert_eq!(number.value().as_deref(), Some("32"));
}

#[test]
fn a_light_that_is_the_same_all_round_says_so_in_place_of_its_dials() {
    let folder = project("even", &[], false);
    let mut shell = open(&folder);
    shell.select(Some(SegmentId::new("robot")));
    let turned = ModelLook {
        light_angle: 40.0,
        light_height: -20.0,
        ..ModelLook::default()
    };
    shell.set_model_look(&turned).unwrap();
    let mut harness = window(shell, "robot", TALL);
    for light in MODEL_LIGHTS {
        if light.id != look(&harness).light {
            click(&mut harness, &format!("{} light", light.name));
        }
        let labels = labels(&harness);
        let even = light.id == "flat";
        assert_eq!(has(&labels, t!("model-light-even")), even, "{}", light.name);
        for dial in ["Light angle", "Light height"] {
            assert_eq!(has(&labels, dial), !even, "{dial} under {}", light.name);
        }
        // What the dials were at is kept for the next light.
        let expected = ModelLook {
            light: light.id.to_owned(),
            ..turned.clone()
        };
        assert_eq!(look(&harness), expected);
        if even && let Some(folder) = std::env::var_os("CUTLASS_RENDER_DIR") {
            let picture = harness.render().unwrap();
            picture
                .save(std::path::Path::new(&folder).join("model-even-light.png"))
                .unwrap();
        }
    }
}

/// The assistant is told where each light is straight above.
#[test]
fn the_assistant_knows_how_high_each_light_goes() {
    let words = include_str!("../../../../../crates/agent/src/ops.txt");
    let above = |light: &str| {
        let rest = f64::from(ModelRoom::named(light).key.up);
        DialFace::Rise.reach(rest).1
    };
    assert_eq!(above("studio"), above("hard"));
    let said = format!(
        "at {} for studio and hard, {} for soft and {} for flat",
        above("studio"),
        above("soft"),
        above("flat")
    );
    assert!(words.contains(&said), "{said}");
}

#[test]
fn the_speed_tab_says_why_speed_does_nothing_to_a_model_that_plays_nothing() {
    let shown = |folder: &Project, change: &dyn Fn(&mut Shell)| {
        let mut shell = open(folder);
        shell.select(Some(SegmentId::new("robot")));
        change(&mut shell);
        while shell.model_motions().is_none() {
            std::thread::yield_now();
        }
        let reversible = shell.reverse_enabled();
        let clip = shell.selected().unwrap().as_str().to_owned();
        let mut harness = window(shell, &clip, TALL);
        harness.state_mut().1.inspector.tab = 1;
        harness.run_steps(3);
        if let Some(folder) = std::env::var_os("CUTLASS_RENDER_DIR") {
            let name = format!("model-speed-{clip}-{reversible}.png");
            let picture = harness.render().unwrap();
            picture
                .save(std::path::Path::new(&folder).join(name))
                .unwrap();
        }
        (labels(&harness), reversible)
    };
    let says = |labels: &[String], part: &str| labels.iter().any(|label| label.contains(part));
    let still = project("speed-still", &[], false);
    let moving = project("speed-moving", &["Walk"], false);
    let none = |shell: &mut Shell| {
        let look = ModelLook {
            animation: ModelAnimation::Still,
            ..ModelLook::default()
        };
        shell.set_model_look(&look).unwrap();
    };
    let frozen = |shell: &mut Shell| {
        shell.seek(Micros(1_500_000));
        shell.freeze_frame().unwrap();
    };
    let (labels, reversible) = shown(&moving, &|_| {});
    assert!(has(&labels, "Speed") && has(&labels, "Curve") && reversible);
    type Change<'a> = &'a dyn Fn(&mut Shell);
    let silent: [(&Project, Change<'_>, &str); 3] = [
        (&still, &|_| {}, "has no animation"),
        (&moving, &none, "animation is set to None"),
        (&moving, &frozen, "holds one moment"),
    ];
    for (folder, change, why) in silent {
        let (labels, reversible) = shown(folder, change);
        assert!(says(&labels, why), "{why}: {labels:?}");
        assert!(!has(&labels, "Curve"), "{why}: {labels:?}");
        assert!(!reversible, "{why}");
    }
    // One that plays backward already can be put back.
    let (_, reversible) = shown(&moving, &|shell| {
        shell.toggle_reverse().unwrap();
        none(shell);
    });
    assert!(reversible);
    // And the Model section says a file has none, where the picker would be.
    let harness = window(open(&still), "robot", TALL);
    assert!(says(&self::labels(&harness), "has no animation"));
}

#[test]
fn the_sections_own_reset_puts_everything_back_in_one_step() {
    let folder = project("reset", &["Walk"], false);
    let mut harness = window(open(&folder), "robot", TALL);
    let changed = ModelLook {
        light: "soft".to_owned(),
        light_angle: 30.0,
        light_height: -10.0,
        animation: ModelAnimation::Still,
        repeats: false,
        shadow: true,
        ..ModelLook::default()
    };
    harness.state_mut().0.set_model_look(&changed).unwrap();
    harness.run_steps(2);
    click(&mut harness, "Reset Model");
    assert_eq!(look(&harness), ModelLook::default());
    harness.state_mut().0.undo().unwrap();
    assert_eq!(look(&harness), changed);
    undoes_in_one(&mut harness);
}

#[test]
fn a_locked_row_lets_nothing_change() {
    let folder = project("locked", &["Walk", "Run"], true);
    let mut harness = window(open(&folder), "robot", TALL);
    assert!(has(&labels(&harness), "Hard light"));
    for name in ["Hard light", "Ground shadow", "Loop", "Reset Model"] {
        click(&mut harness, name);
    }
    let dial = harness.get_by_label("Light angle").rect();
    harness.drag_at(dial.right_center() - Vec2::new(4.0, 0.0));
    harness.run_steps(1);
    harness.drop_at(dial.right_center() - Vec2::new(4.0, 0.0));
    harness.run_steps(2);
    let shell = &mut harness.state_mut().0;
    assert_eq!(shell.model_look(), Some(ModelLook::default()));
    // Nor when it is asked for some other way.
    let asked = ModelLook {
        shadow: true,
        ..ModelLook::default()
    };
    assert!(shell.set_model_look(&asked).is_err());
    assert!(!shell.can_undo());
}

#[test]
fn a_file_with_no_animation_has_no_picker() {
    let folder = project("still", &[], false);
    let harness = window(open(&folder), "robot", TALL);
    let labels = labels(&harness);
    assert!(has(&labels, "Ground shadow") && !has(&labels, "Loop"));
    let pickers = harness
        .root()
        .children_recursive()
        .filter(|node| node.accesskit_node().role() == accesskit::Role::ComboBox)
        .count();
    let folder = project("moving", &["Walk"], false);
    let harness = window(open(&folder), "robot", TALL);
    let with = harness
        .root()
        .children_recursive()
        .filter(|node| node.accesskit_node().role() == accesskit::Role::ComboBox)
        .count();
    assert_eq!(with, pickers + 1);
}

#[test]
fn a_model_shows_no_tool_it_has_nothing_for_and_a_film_keeps_them_all() {
    /// What a filmed clip's panel and toolbar have and a model's do not.
    const FILMED: [&str; 14] = [
        "Remove BG",
        "Retouch",
        "Hide back",
        "Thickness",
        "Bend",
        "Wave",
        "Corners",
        "Stabilize",
        "Enhance quality",
        "Relight",
        "Auto reframe",
        "Motion blur",
        "Crop",
        "Split scenes",
    ];
    let folder = project("tools", &["Walk"], false);
    let shown = |clip: &str| {
        let mut harness = window(open(&folder), clip, Vec2::new(1280.0, 4000.0));
        harness
            .state_mut()
            .1
            .inspector
            .open
            .insert("space".to_owned());
        harness.run_steps(3);
        labels(&harness)
    };
    let (film, model) = (shown("film"), shown("robot"));
    for name in FILMED {
        assert!(has(&film, name), "the film lost {name}: {film:?}");
        assert!(!has(&model, name), "the model has {name}");
    }
    for name in ["Depth", "Tilt", "Turn", "Pivot depth", "Own camera", "Mask"] {
        assert!(has(&film, name) && has(&model, name), "{name}");
    }
    for name in ["Studio light", "Light angle", "Ground shadow"] {
        assert!(has(&model, name) && !has(&film, name), "{name}");
    }
    let shell = &mut open(&folder);
    shell.select(Some(SegmentId::new("robot")));
    assert!(!shell.crop_enabled() && !shell.split_scenes_enabled() && !shell.fade_enabled());
    // It is in 3D, whatever is done to its place.
    shell.set_clip_turn(30.0).unwrap();
    assert!(shell.clip_space().unwrap().on);
}

/// A loop plays on after 3D is off, so it must still be there to take off.
#[test]
fn a_loop_given_in_3d_can_be_taken_off_the_flat_clip() {
    for (id, name) in [
        ("cutlass-anim-loop-swing", "Swing"),
        ("cutlass-anim-loop-turntable", "Turntable"),
    ] {
        let folder = project(&format!("loop-{name}"), &[], false);
        let mut shell = open(&folder);
        shell.select(Some(SegmentId::new("film")));
        shell.set_clip_in_3d(true).unwrap();
        let length = Micros(1_000_000);
        shell
            .set_animation(cutlass_model::AnimType::Loop, Some(id.to_owned()), length)
            .unwrap();
        shell.set_clip_in_3d(false).unwrap();
        let mut harness = window(shell, "film", TALL);
        harness.state_mut().1.inspector.tab = 3;
        harness.state_mut().1.inspector.page = 2;
        harness.run_steps(3);
        let shown = labels(&harness);
        assert!(has(&shown, "Loop") && has(&shown, name) && !has(&shown, "Combo"));
        assert!(has(&shown, "Speed"), "{shown:?}");
        if let Some(folder) = std::env::var_os("CUTLASS_RENDER_DIR") {
            let picture = harness.render().unwrap();
            picture
                .save(std::path::Path::new(&folder).join(format!("flat-loop-{name}.png")))
                .unwrap();
        }
        click(&mut harness, "None");
        assert!(harness.state().0.animations().unwrap().looped.is_none());
        harness.run_steps(2);
        assert!(has(&labels(&harness), "Combo"));
    }
}

#[test]
fn a_model_being_read_is_said_to_load() {
    let folder = project("loading", &[], false);
    let (decoders, encoders) = crate::register_codecs();
    let mut shell = Shell::new(decoders, encoders, Settings::default());
    shell.open_folder(&folder.0).unwrap();
    // Large enough that reading it takes far longer than asking does.
    let file = folder.0.join("robot.glb");
    std::fs::File::create(&file)
        .and_then(|file| file.set_len(128 << 20))
        .unwrap();
    assert_eq!(shell.model_loading(), None);
    shell.select(Some(SegmentId::new("robot")));
    assert!(shell.model_motions().is_none());
    assert_eq!(
        shell.model_loading().as_deref(),
        Some("Loading robot.glb\u{2026}")
    );
    // It is no GLB, which reading it finds out.
    let until = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while shell.model_loading().is_some() {
        assert!(std::time::Instant::now() < until);
        std::thread::yield_now();
    }
    assert!(shell.model_problem().is_some());
}

/// The red pixels of `picture` inside `frame`, as their bounds.
fn red(picture: &image::RgbaImage, frame: Rect) -> Rect {
    let mut bounds = Rect::NOTHING;
    for (x, y, pixel) in picture.enumerate_pixels() {
        let at = Pos2::new(x as f32 + 0.5, y as f32 + 0.5);
        let [r, g, b, _] = pixel.0;
        if frame.contains(at) && r > 60 && g < r / 3 && b < r / 3 {
            bounds.extend_with(at);
        }
    }
    bounds
}

#[test]
fn the_box_the_map_and_the_panel_fit_the_model_the_preview_draws() {
    if cutlass_render::Renderer::for_test()
        .expect("a GPU is required")
        .is_none()
    {
        eprintln!("skipped: no GPU");
        return;
    }
    let folder = project("stage", &["Walk", "Run"], false);
    let keep = std::env::var_os("CUTLASS_RENDER_DIR").map(std::path::PathBuf::from);
    for (name, size) in [
        ("wide", Vec2::new(1600.0, 1000.0)),
        (
            "narrow",
            Vec2::new(tokens::MIN_WINDOW_WIDTH, tokens::MIN_WINDOW_HEIGHT),
        ),
    ] {
        let state = egui_kittest::wgpu::create_render_state(
            egui_kittest::wgpu::default_wgpu_setup(),
            eframe::egui_wgpu::RendererOptions::PREDICTABLE,
        );
        let mut shell = open(&folder);
        shell.attach_gpu(&state);
        let (sender, thumbnails) = std::sync::mpsc::channel();
        shell.start_thumbnails_drawing(None, cutlass_render::Renderer::headless, move || {
            let _ = sender.send(());
        });
        shell.select(Some(SegmentId::new("robot")));
        shell.set_clip_turn(35.0).unwrap();
        shell.set_scale(0.8).unwrap();
        let mut view = ViewState::new();
        view.library_shelf = Shelf::Media;
        let mut harness = Harness::builder()
            .with_size(size)
            .allow_missing_glyphs()
            .renderer(egui_kittest::wgpu::WgpuTestRenderer::from_render_state(
                state,
            ))
            .build_ui_state(
                |ui, (shell, view): &mut (Shell, ViewState)| show(shell, ui, view, None),
                (shell, view),
            );
        harness.run_steps(3);
        let _ = thumbnails.recv_timeout(std::time::Duration::from_secs(60));
        harness.run_steps(3);
        // The scene map is small in a narrow window until it is opened.
        harness.get_by_label("Top view").click();
        harness.run_steps(4);
        let picture = super::super::tests::window_image(&mut harness);
        if let Some(folder) = &keep {
            picture
                .save(folder.join(format!("panel-{name}.png")))
                .unwrap();
            // The panel's own sections, with the first one folded away.
            let state = &mut harness.state_mut().1.inspector;
            state.open.remove("position");
            state.open.insert("space".to_owned());
            harness.run_steps(4);
            super::super::tests::window_image(&mut harness)
                .save(folder.join(format!("section-{name}.png")))
                .unwrap();
        }
        let (shell, view) = harness.state();
        let canvas = &shell.draft().unwrap().canvas_config;
        let size = Vec2::new(canvas.width as f32, canvas.height as f32);
        let placed = view.preview_canvas.unwrap();
        let stage = shell.stage_box(&SegmentId::new("robot")).unwrap();
        let mut boxed = Rect::NOTHING;
        for corner in stage.outline() {
            boxed.extend_with(screen_point(placed, size, corner));
        }
        let drawn = red(&picture, view.preview_frame);
        assert!(drawn.width() > 40.0, "{name}: no model, {drawn:?}");
        // Round it, and not by much: the map may hide a part of it.
        assert!(
            boxed.expand(2.0).contains_rect(drawn),
            "{name}: {drawn:?} is outside {boxed:?}"
        );
        assert!(
            boxed.width() < drawn.width() * 1.15 + 4.0,
            "{name}: {boxed:?} is too large for {drawn:?}"
        );
        let map = shell.scene_map(cutlass_editor::MapView::Top).unwrap();
        let card = map
            .cards
            .iter()
            .find(|card| card.segment_id.as_str() == "robot")
            .unwrap();
        assert!(card.body.as_ref().unwrap().outline.len() >= 4);
    }
}
