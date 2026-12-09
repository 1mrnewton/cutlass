//! A pipeline group whose build killed the process twice in a row is
//! turned off, and frames still draw, without what it adds. Its own test
//! binary: the guard folder is set once per process.

#![cfg(test)]

use cutlass_eval::{FrameLayers, Micros, OpenClips, ReaderFactory, Snapshot};
use cutlass_model::{Draft, ShapeKind};
use cutlass_render::Renderer;
use cutlass_renderer_software::SoftwareDevice;
use cutlass_session::{Request, Session};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 40;

fn renderer() -> Option<Renderer> {
    let renderer = Renderer::for_test().expect("a GPU is required");
    if renderer.is_none() {
        eprintln!("skipped: no GPU");
    }
    renderer
}

/// A dark canvas with a mid grey disc `size` pixels across in the middle,
/// see-through round it, and `effect` on an effect row over it, bound to
/// the disc when `bound`.
fn scene(effect: &str, size: f64, bound: bool) -> Draft {
    let mut draft = Draft::empty("draft");
    draft.canvas_config.width = WIDTH as i32;
    draft.canvas_config.height = HEIGHT as i32;
    draft.canvas_config.background = Some("#202020".to_owned());
    let mut session = Session::open(draft);
    let mut requests = vec![
        Request::AddShape {
            track_id: "shapes".into(),
            segment_id: "disc".into(),
            material_id: "disc-m".into(),
            start: Micros(0),
            duration: Micros(2_000_000),
            kind: ShapeKind::Circle,
        },
        Request::SetShapeSize {
            segment_id: "disc".into(),
            width: size,
            height: size,
        },
        Request::SetShapeFill {
            segment_id: "disc".into(),
            color: "#808080".to_owned(),
            opacity: 1.0,
        },
        Request::AddEffect {
            track_id: "fx".into(),
            segment_id: "fx".into(),
            material_id: "fx-m".into(),
            start: Micros(0),
            duration: Micros(2_000_000),
            effect_id: effect.to_owned(),
        },
    ];
    if bound {
        requests.push(Request::BindEffect {
            segment_id: "fx".into(),
            clip: Some("disc".into()),
        });
    }
    session.apply(0, &requests).expect("scene");
    session.draft().clone()
}

fn layers(draft: &Draft, time: i64) -> FrameLayers {
    cutlass_eval::layers_in(
        &Snapshot::new(draft),
        Micros(time),
        &mut SoftwareDevice::new(),
        &ReaderFactory::new(),
        &mut OpenClips::new(),
        0,
        None,
    )
    .expect("layers")
}

fn draw(renderer: &Renderer, draft: &Draft, time: i64) -> Vec<u8> {
    let canvas = renderer.canvas(WIDTH, HEIGHT).expect("canvas");
    renderer
        .draw_frame(&canvas, &layers(draft, time))
        .expect("draw");
    renderer.read(&canvas).expect("read")
}

fn at(bytes: &[u8], x: u32, y: u32) -> [u8; 4] {
    let i = ((y * WIDTH + x) * 4) as usize;
    [bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]
}

#[test]
fn a_frame_draws_without_an_effect_whose_pipelines_are_turned_off() {
    let folder = std::env::temp_dir().join(format!("cutlass-turned-off-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).expect("folder");
    // The effects build was found cut short at one launch already: this
    // one finds it cut short again, so the group is off.
    std::fs::write(
        folder.join("effects.building"),
        format!("{}\n1\n", env!("CARGO_PKG_VERSION")),
    )
    .expect("mark");
    cutlass_render::guard_pipelines(&folder);
    let Some(renderer) = renderer() else { return };
    let frame = draw(
        &renderer,
        &scene("recipe/golden-hour", 16.0, false),
        500_000,
    );
    assert_eq!(cutlass_render::pipelines_turned_off(), vec!["effects"]);
    // Unbound, the recipe would warm the canvas too; turned off, it is
    // left out and the canvas keeps its own grey.
    let corner = at(&frame, 2, 2);
    for channel in 0..3 {
        assert!(
            corner[channel].abs_diff(0x20) <= 1,
            "plain canvas, not {corner:?}"
        );
    }
    let middle = at(&frame, WIDTH / 2, HEIGHT / 2);
    assert!(
        middle[0].abs_diff(middle[2]) <= 2,
        "the disc stays grey: {middle:?}"
    );
    // It stays off: the mark is kept.
    assert!(folder.join("effects.building").exists());
}
