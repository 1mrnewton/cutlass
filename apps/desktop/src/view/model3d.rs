//! A 3D model's own part of the window: the Model section of its panel, for
//! its light, its animation and its shadow, and the line on the preview
//! that says why one at the playhead does not show.
//!
//! A light dial is sent as it turns, so the model is lit as it will be; the
//! shell joins a held drag into one undo step.

use egui::{Align2, Color32, FontId, Rect, Sense, Ui, Vec2};

use cutlass_eval::{ModelRig, ModelRoom};
use cutlass_i18n::t;
use cutlass_model::{MODEL_LIGHTS, ModelAnimation, ModelLook};

use crate::shell::Shell;
use crate::ui::{Dial, DialFace};
use crate::{tokens, ui};

use super::inspector::{
    CATALOG_GAP, CATALOG_TILE, InspectorState, ROW_GAP, body, icon_toggle, label_row, note,
    number_box, section, send, switch_row, tile_frame,
};

/// The pixels each side of a light's tile is drawn with.
const TILE_PIXELS: usize = 128;
/// How often a model being read is looked at again.
const READING: std::time::Duration = std::time::Duration::from_millis(100);

/// The Model section: the light's preset, how far it is turned round the
/// model and raised, the animation the file plays, and the ground shadow.
pub(super) fn model_section(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let Some(look) = shell.model_look() else {
        return;
    };
    let header = section(ui, state, "model", t!("model-section"), None, true);
    if header.reset {
        send(shell, |shell| shell.set_model_look(&ModelLook::default()));
        return;
    }
    if !header.open {
        return;
    }
    let mut wanted = look.clone();
    body(ui, |ui| {
        light_tiles(ui, state, &mut wanted);
        let room = ModelRoom::named(&look.light);
        let key = room.key;
        // They keep their values for the other lights.
        if room.is_even() {
            // In place of the light's dials, for a light they do nothing to.
            note(ui, t!("model-light-even"));
        } else {
            for (names, face, rest, stored, value) in [
                (
                    [
                        t!("model-light-angle"),
                        t!("model-light-angle-degrees"),
                        t!("model-light-angle-reset"),
                    ],
                    DialFace::Round,
                    f64::from(key.round),
                    look.light_angle,
                    &mut wanted.light_angle,
                ),
                (
                    [
                        t!("model-light-height"),
                        t!("model-light-height-degrees"),
                        t!("model-light-height-reset"),
                    ],
                    DialFace::Rise,
                    f64::from(key.up),
                    look.light_height,
                    &mut wanted.light_height,
                ),
            ] {
                if let Some(next) = dial_row(ui, state, (names, face, rest), stored) {
                    *value = next;
                }
            }
        }
        animation_rows(shell, ui, &look, &mut wanted);
        if switch_row(ui, t!("model-shadow"), look.shadow, true)
            .on_hover_text(t!("model-shadow-tip"))
            .clicked()
        {
            wanted.shadow = !look.shadow;
        }
    });
    if wanted != look {
        send(shell, |shell| shell.set_model_look(&wanted));
    }
}

/// The light presets, each on a ball as it comes.
fn light_tiles(ui: &mut Ui, state: &mut InspectorState, wanted: &mut ModelLook) {
    // A light this build does not know lights the model as the first does.
    let shown = ModelRoom::named(&wanted.light).id;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::splat(CATALOG_GAP);
        for light in MODEL_LIGHTS {
            let on = light.id == shown;
            if light_tile(ui, state, light.id, light.name, on).clicked() && !on {
                light.id.clone_into(&mut wanted.light);
            }
        }
    });
    ui.add_space(ROW_GAP);
}

fn light_tile(
    ui: &mut Ui,
    state: &mut InspectorState,
    id: &str,
    name: &str,
    on: bool,
) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(CATALOG_TILE), Sense::click());
    let response = response.on_hover_text(t!("model-light-tip", name = name));
    response.widget_info(|| {
        egui::WidgetInfo::selected(
            egui::Role::Button,
            true,
            on,
            t!("model-light-tip", name = name),
        )
    });
    tile_frame(ui, rect, &response, on);
    if !ui.is_rect_visible(rect) {
        return response;
    }
    let inner = rect.shrink(2.0);
    let texture = state
        .tiles
        // i18n: not shown: what the ball's picture is kept under.
        .entry(format!("model-light {id}"))
        .or_insert_with(|| {
            let ball = lit_ball(ModelRoom::named(id));
            ui.ctx()
                .load_texture("model-light", ball, egui::TextureOptions::LINEAR)
        });
    let painter = ui.painter().with_clip_rect(inner);
    painter.image(
        texture.id(),
        inner.translate(Vec2::new(0.0, -5.0)),
        Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0)),
        Color32::WHITE,
    );
    painter.text(
        egui::pos2(inner.center().x, inner.bottom() - 7.0),
        Align2::CENTER_CENTER,
        name,
        FontId::proportional(10.0),
        tokens::TEXT,
    );
    response
}

/// A grey ball in `room`, on nothing: what the preset does to a shape. The
/// preview draws the real thing; this only has to tell them apart.
fn lit_ball(room: &'static ModelRoom) -> egui::ColorImage {
    let toward = ModelRig::turned(room, 0.0, 0.0).toward();
    let grey = |light: [f32; 3]| f64::from((light[0] + light[1] + light[2]) / 3.0);
    let (sky, horizon, floor) = (grey(room.sky), grey(room.horizon), grey(room.floor));
    // The share of the light from all round that the main light gives: its
    // brightness by the patch of sky it covers, less what fades out of it.
    let [wide, tall] = room.key.half.map(|half| f64::from(half).to_radians());
    let patch = 4.0 * wide * tall * (1.0 - 0.5 * f64::from(room.key.fade));
    let key = grey(room.key.light) * patch / std::f64::consts::PI;
    // A small lamp leaves a hard line between lit and shaded, a large one a
    // soft one.
    let soft = wide.max(tall).sin();
    let side = TILE_PIXELS as f64;
    let radius = side * 0.3;
    let pixel = |at: usize| {
        let (x, y) = ((at % TILE_PIXELS) as f64, (at / TILE_PIXELS) as f64);
        let nx = (x + 0.5 - side / 2.0) / radius;
        let ny = (side / 2.0 - y - 0.5) / radius;
        let out = nx.hypot(ny);
        let cover = ((1.0 - out) * radius + 0.5).clamp(0.0, 1.0);
        if cover <= 0.0 {
            return Color32::TRANSPARENT;
        }
        let nz = (1.0 - out * out).max(0.0).sqrt();
        let round = if ny > 0.0 {
            horizon + (sky - horizon) * ny
        } else {
            horizon + (floor - horizon) * -ny
        };
        let facing = nx * toward[0] + ny * toward[1] + nz * toward[2];
        let lit = ((facing + soft) / (1.0 + soft)).max(0.0);
        // Where the viewer sees the light in the ball.
        let mirrored = 2.0 * nz * facing - toward[2];
        let shine = f64::from(room.shine) * mirrored.max(0.0).powf(4.0 + 36.0 * (1.0 - soft));
        let light = 0.45 * (round + key * lit) + 0.35 * key.min(1.0) * shine;
        let level = (light.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
        Color32::from_rgba_unmultiplied(level, level, level, (cover * 255.0).round() as u8)
    };
    egui::ColorImage::new(
        [TILE_PIXELS, TILE_PIXELS],
        (0..TILE_PIXELS * TILE_PIXELS).map(pixel).collect(),
    )
}

/// A light's dial with its number, to type or drag too, and a button that
/// puts it back at 0. `names` are the row's, its number's and its
/// button's. The value to send, when it changes.
fn dial_row(
    ui: &mut Ui,
    state: &mut InspectorState,
    (names, face, rest): ([&str; 3], DialFace, f64),
    stored: f64,
) -> Option<f64> {
    let (least, most) = face.reach(rest);
    let [name, number, tip] = names;
    // One that another light left past this one's reach shows where it is.
    let mut value = stored.clamp(least, most);
    let mut next = None;
    ui.horizontal(|ui| {
        ui.set_min_height(Dial::SIZE);
        super::inspector::row_label(ui, name);
        if ui
            .add(Dial::new(&mut value, face).rest(rest).name(name))
            .changed()
        {
            next = Some(value);
        }
        ui.add_space(6.0);
        if let Some(typed) = number_box(ui, state, number, ("°", value), 72.0) {
            next = Some(typed.clamp(least, most));
        }
        let moved = stored != 0.0;
        let reset = ui
            .add_enabled_ui(moved, |ui| icon_toggle(ui, "reset", tip, false))
            .inner;
        if reset.clicked() {
            next = Some(0.0);
        }
    });
    ui.add_space(ROW_GAP);
    next.filter(|next| *next != stored)
}

/// Which of the file's animations plays, and whether it starts over: only
/// for a file that has one.
fn animation_rows(shell: &Shell, ui: &mut Ui, look: &ModelLook, wanted: &mut ModelLook) {
    if let Some(problem) = shell.model_problem() {
        note(ui, &t!("model-file-problem", problem = problem));
        return;
    }
    let Some(motions) = shell.model_motions() else {
        note(ui, t!("model-reading"));
        ui.ctx().request_repaint_after(READING);
        return;
    };
    let Some(first) = motions.first() else {
        note(ui, t!("model-no-animation"));
        return;
    };
    // A number the file lacks plays the first.
    let playing = match look.animation {
        ModelAnimation::Still => None,
        ModelAnimation::First => Some(first),
        ModelAnimation::Number(number) => motions
            .iter()
            .find(|motion| motion.index == number)
            .or(Some(first)),
    };
    label_row(ui, t!("model-animation"), |ui| {
        let shown = playing.map_or(t!("model-animation-none"), |motion| motion.name.as_str());
        let picker = egui::ComboBox::from_id_salt("model-animation")
            .width(ui.available_width().min(200.0))
            .truncate()
            .selected_text(shown)
            .show_ui(ui, |ui| {
                if ui
                    .add(ui::Choice::new(playing.is_none(), t!("model-animation-none")).wide())
                    .clicked()
                {
                    wanted.animation = ModelAnimation::Still;
                }
                for motion in motions.iter() {
                    let on = playing.is_some_and(|playing| playing.index == motion.index);
                    let name = format!("{} ({:.1}s)", motion.name, motion.seconds);
                    if ui.add(ui::Choice::new(on, name).wide()).clicked() && !on {
                        wanted.animation = ModelAnimation::Number(motion.index);
                    }
                }
            });
        picker.response.widget_info(|| {
            let mut info =
                egui::WidgetInfo::labeled(egui::Role::ComboBox, true, t!("model-animation"));
            info.current_text_value = Some(shown.to_owned());
            info
        });
    });
    if playing.is_some()
        && switch_row(ui, t!("model-loop"), look.repeats, true)
            .on_hover_text(t!("model-loop-tip"))
            .clicked()
    {
        wanted.repeats = !look.repeats;
    }
}

/// The room kept clear at each side of the notice.
const MARGIN: f32 = 16.0;

/// Say along the top of the preview, clear of the scene map, why a model at the playhead is not in
/// the picture, or that it is still being read. Nothing when every model
/// there is drawn.
pub(super) fn notice(shell: &Shell, ui: &Ui, frame: Rect) {
    let loading = shell.model_loading();
    if loading.is_some() {
        ui.ctx().request_repaint_after(READING);
    }
    let Some(text) = shell.model_notice().or(loading) else {
        return;
    };
    let painter = ui.painter().with_clip_rect(frame.intersect(ui.clip_rect()));
    let width = (frame.width() - 2.0 * MARGIN).max(1.0);
    let galley = painter.layout(
        text,
        FontId::proportional(tokens::TYPE_SIZE),
        Color32::WHITE,
        width,
    );
    let size = galley.size() + Vec2::new(16.0, 8.0);
    let chip = Rect::from_min_size(
        egui::pos2(frame.center().x - size.x / 2.0, frame.top() + MARGIN),
        size,
    );
    painter.rect_filled(chip, 6.0, Color32::from_black_alpha(170));
    painter.galley(chip.min + Vec2::new(8.0, 4.0), galley, Color32::WHITE);
}

#[cfg(test)]
mod panel_tests;

#[cfg(test)]
mod tests {
    use cutlass_model::{Draft, MaterialVideo, Micros, Segment, TimeRange};
    use cutlass_settings::Settings;
    use egui::Vec2;

    use super::super::{Shelf, ViewState, show};
    use crate::shell::Shell;

    /// How many near white pixels the top of the preview has.
    fn words(picture: &image::RgbaImage, frame: egui::Rect) -> usize {
        let below = frame.top() + 60.0;
        picture
            .enumerate_pixels()
            .filter(|(x, y, pixel)| {
                let at = egui::pos2(*x as f32, *y as f32);
                frame.contains(at) && at.y < below && pixel.0[..3].iter().all(|part| *part > 200)
            })
            .count()
    }

    #[test]
    fn a_window_with_no_gpu_says_so_under_the_model_and_nowhere_else() {
        let temp =
            std::env::temp_dir().join(format!("cutlass-model-notice-{}", std::process::id()));
        let mut draft = Draft::empty("draft");
        draft.materials.videos.push(MaterialVideo {
            kind: MaterialVideo::MODEL.to_owned(),
            path: "robot.glb".to_owned(),
            width: 16,
            height: 16,
            ..MaterialVideo::new("robot")
        });
        let mut clip = Segment::new("robot", "robot", TimeRange::new(1_000_000, 1_000_000));
        clip.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(clip);
        cutlass_store::Folder::new(draft).save(&temp).unwrap();
        let (decoders, encoders) = crate::register_codecs();
        let mut shell = Shell::new(decoders, encoders, Settings::default());
        shell.open_folder(&temp).unwrap();
        let mut view = ViewState::new();
        // The empty media shelf's line has a glyph the test fonts lack.
        view.library_shelf = Shelf::Filters;
        let mut harness = egui_kittest::Harness::builder()
            .with_size(Vec2::new(1280.0, 800.0))
            .wgpu()
            .build_ui_state(
                |ui, (shell, view): &mut (Shell, ViewState)| show(shell, ui, view, None),
                (shell, view),
            );
        let keep = std::env::var_os("CUTLASS_RENDER_DIR").map(std::path::PathBuf::from);
        let mut said = Vec::new();
        for (time, name) in [(0, "before-model.png"), (1_500_000, "model-no-gpu.png")] {
            harness.state_mut().0.seek(Micros(time));
            harness.run_steps(4);
            let picture = super::super::tests::window_image(&mut harness);
            if let Some(folder) = &keep {
                picture.save(folder.join(name)).unwrap();
            }
            said.push(words(&picture, harness.state().1.preview_frame));
        }
        let _ = std::fs::remove_dir_all(&temp);
        assert_eq!(said[0], 0);
        assert!(said[1] > 100, "{said:?}");
    }

    /// The window with a red cube picked in the import dialog and placed,
    /// its thumbnail drawn on what `open` opens.
    fn imported(name: &str, open: crate::shell::OpenRenderer) -> image::RgbaImage {
        let temp = std::env::temp_dir().join(format!("cutlass-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp);
        let project = temp.join("project");
        cutlass_store::Folder::new(Draft::empty("draft"))
            .save(&project)
            .unwrap();
        let red = serde_json::json!({"pbrMetallicRoughness": {
            "baseColorFactor": [0.8, 0.02, 0.02, 1.0], "metallicFactor": 0.0}});
        let file = temp.join("robot.glb");
        std::fs::write(&file, cutlass_glb::testing::cube(red).bytes()).unwrap();
        let (decoders, encoders) = crate::register_codecs();
        let mut shell = Shell::new(decoders, encoders, Settings::default());
        shell.open_folder(&project).unwrap();
        let (sender, done) = std::sync::mpsc::channel();
        shell.start_thumbnails_drawing(None, open, move || {
            let _ = sender.send(());
        });
        let mut view = ViewState::new();
        view.library_shelf = Shelf::Filters;
        view.dialogs
            .finish_for_test(crate::dialogs::Picker::Import, Some(file));
        let mut harness = egui_kittest::Harness::builder()
            .with_size(Vec2::new(1280.0, 800.0))
            .wgpu()
            .build_ui_state(
                |ui, (shell, view): &mut (Shell, ViewState)| show(shell, ui, view, None),
                (shell, view),
            );
        let until = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while harness
            .state()
            .0
            .draft()
            .unwrap()
            .materials
            .videos
            .is_empty()
        {
            assert!(std::time::Instant::now() < until, "nothing was imported");
            harness.run_steps(1);
        }
        assert!(harness.state().1.library_shelf == Shelf::Media);
        let id = {
            let draft = harness.state().0.draft().unwrap();
            draft.materials.videos[0].id.as_str().to_owned()
        };
        harness.state_mut().0.add_media(&[id]).unwrap();
        harness.run_steps(2);
        done.recv_timeout(std::time::Duration::from_secs(120))
            .unwrap();
        harness.run_steps(4);
        let picture = super::super::tests::window_image(&mut harness);
        if let Some(folder) = std::env::var_os("CUTLASS_RENDER_DIR") {
            let path = std::path::PathBuf::from(folder).join(format!("{name}.png"));
            picture.save(path).unwrap();
        }
        drop(harness);
        let _ = std::fs::remove_dir_all(&temp);
        picture
    }

    #[test]
    fn a_model_from_the_import_dialog_shows_on_its_card_and_its_clip() {
        if cutlass_render::Renderer::for_test()
            .expect("a GPU is required")
            .is_none()
        {
            eprintln!("skipped: no GPU");
            return;
        }
        // The preview has no device here, so every red pixel is a thumbnail:
        // the card's is in the upper half and the clip's in the lower.
        let red = |picture: &image::RgbaImage| {
            let mut halves = [0, 0];
            for (_, y, pixel) in picture.enumerate_pixels() {
                let [r, g, b, _] = pixel.0;
                if r > 90 && g < r / 3 && b < r / 3 {
                    halves[usize::from(y > 400)] += 1;
                }
            }
            halves
        };
        let [card, clip] = red(&imported("model-card", cutlass_render::Renderer::headless));
        assert!(card > 500 && clip > 500, "{card} {clip}");
        let plain = imported("model-card-no-gpu", crate::shell::absent);
        let [card, clip] = red(&plain);
        assert!(card < 100 && clip < 100, "{card} {clip}");
    }

    #[test]
    fn a_model_with_no_picture_has_a_plain_tile_with_a_cube_on_it() {
        use super::super::{BinCard, CardLook, paint_card_face};
        let shapes = |look: CardLook| {
            let ctx = egui::Context::default();
            let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
                let card = BinCard {
                    id: "robot".to_owned(),
                    name: "robot.glb".to_owned(),
                    meta: String::new(),
                    on_timeline: false,
                    look: look.clone(),
                };
                let tile = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), Vec2::new(120.0, 80.0));
                paint_card_face(ui.painter(), tile, &card);
            });
            output.textures_delta.clear();
            output.shapes.len()
        };
        assert!(shapes(CardLook::Model) > shapes(CardLook::Picture(None)));
    }
}
