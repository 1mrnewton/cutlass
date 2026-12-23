//! 3D models on the preview: why one at the playhead does not show.

use egui::{Color32, FontId, Rect, Ui, Vec2};

use crate::shell::Shell;
use crate::tokens;

/// The room kept clear at each side of the notice.
const MARGIN: f32 = 16.0;

/// Say along the foot of the preview why a model at the playhead is not in
/// the picture. Nothing when every model there is drawn.
pub(super) fn notice(shell: &Shell, ui: &Ui, frame: Rect) {
    let Some(text) = shell.model_notice() else {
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
        egui::pos2(
            frame.center().x - size.x / 2.0,
            frame.bottom() - MARGIN - size.y,
        ),
        size,
    );
    painter.rect_filled(chip, 6.0, Color32::from_black_alpha(170));
    painter.galley(chip.min + Vec2::new(8.0, 4.0), galley, Color32::WHITE);
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Draft, MaterialVideo, Micros, Segment, TimeRange};
    use cutlass_settings::Settings;
    use egui::Vec2;

    use super::super::{Shelf, ViewState, show};
    use crate::shell::Shell;

    /// How many near white pixels the foot of the preview has.
    fn words(picture: &image::RgbaImage, frame: egui::Rect) -> usize {
        let foot = frame.bottom() - 60.0;
        picture
            .enumerate_pixels()
            .filter(|(x, y, pixel)| {
                let at = egui::pos2(*x as f32, *y as f32);
                frame.contains(at) && at.y > foot && pixel.0[..3].iter().all(|part| *part > 200)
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
