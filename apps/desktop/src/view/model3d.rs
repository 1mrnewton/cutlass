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
}
