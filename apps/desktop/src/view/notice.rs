//! The notice: a toast over everything that says what an edit did, or why
//! it did nothing. A long one wraps, stays as long as it takes to read, and
//! goes when it is clicked.

use std::time::Duration;

use egui::{
    self, Color32, CornerRadius, CursorIcon, FontId, Pos2, Rect, Sense, Ui, UiBuilder, Vec2,
};

use crate::shell::{NOTICE_FADE, NOTICE_SHOWN, Shell};

/// The widest the words run before they wrap.
const WIDEST: f32 = 460.0;
/// The room between the toast and the window's edges, and between its
/// edges and its words.
const MARGIN: f32 = 12.0;

/// The notice as a toast that fades in, holds, then fades out and goes.
pub(super) fn paint_notice(shell: &mut Shell, ui: &Ui, center_x: f32, top: f32) {
    shell.expire_notice();
    if shell.notice().is_empty() {
        return;
    }
    let (age, shown) = (shell.notice_age(), shell.notice_shown());
    let alpha = notice_alpha(age, shown);
    if alpha < 1.0 {
        ui.ctx().request_repaint();
    } else {
        let left = shown.saturating_sub(age);
        ui.ctx()
            .request_repaint_after(left.saturating_sub(NOTICE_FADE));
    }
    let ink = Color32::from_rgb(0x14, 0x14, 0x14).gamma_multiply(alpha);
    let window = ui.ctx().content_rect().shrink(MARGIN);
    let widest = (window.width() - 2.0 * MARGIN).clamp(1.0, WIDEST);
    let galley = ui.ctx().fonts_mut(|fonts| {
        fonts.layout(
            shell.notice().to_owned(),
            FontId::proportional(12.0),
            ink,
            widest,
        )
    });
    let size = galley.size() + Vec2::new(2.0 * MARGIN, 12.0);
    let within = |at: f32, from: f32, to: f32| at.min(to).max(from);
    let corner = Pos2::new(
        within(
            center_x - size.x / 2.0,
            window.left(),
            window.right() - size.x,
        ),
        within(top, window.top(), window.bottom() - size.y),
    );
    let rect = Rect::from_min_size(corner, size);
    let layer = notice_layer();
    ui.ctx().move_to_top(layer);
    // One that stays takes the clicks on it, and goes; a short one is gone
    // soon enough to leave them to what it covers.
    if shown > NOTICE_SHOWN {
        let id = egui::Id::unique("notice-toast-click");
        let over = Ui::new(
            ui.ctx().clone(),
            id,
            UiBuilder::new().layer_id(layer).max_rect(rect),
        );
        let clicked = over
            .interact(rect, id.with("button"), Sense::click())
            .on_hover_cursor(CursorIcon::PointingHand)
            .clicked();
        if clicked {
            shell.dismiss_notice();
            return;
        }
    }
    // The whole window is its clip, so no panel cuts it off.
    let painter = ui
        .ctx()
        .layer_painter(layer)
        .with_clip_rect(ui.ctx().content_rect());
    let round = if galley.rows.len() > 1 { 12 } else { 99 };
    painter.rect_filled(
        rect,
        CornerRadius::same(round),
        Color32::WHITE.gamma_multiply(alpha),
    );
    painter.galley(rect.min + Vec2::new(MARGIN, 6.0), galley, ink);
}

/// The toast's own layer, above every panel, ruler, menu and drag: the
/// tooltip order, moved to the top of it each frame.
pub(super) fn notice_layer() -> egui::LayerId {
    egui::LayerId::new(egui::Order::Tooltip, egui::Id::unique("notice-toast"))
}

/// How opaque a notice that shows for `shown` is `age` after it was set: a
/// quick fade in, a hold, and [`NOTICE_FADE`] out at the end.
pub(super) fn notice_alpha(age: Duration, shown: Duration) -> f32 {
    const FADE_IN: f32 = 0.04;
    let age = age.as_secs_f32();
    let rising = if age < FADE_IN { age / FADE_IN } else { 1.0 };
    let falling = ((shown.as_secs_f32() - age) / NOTICE_FADE.as_secs_f32()).clamp(0.0, 1.0);
    rising.min(falling)
}

#[cfg(test)]
mod tests {
    use cutlass_settings::Settings;

    use super::*;

    const LONG: &str = "Synced 3 clips to wide.mp4 and muted the video's own sound; trimmed the \
                        first 3.0 s of rec.wav, recorded before the timeline starts; close.mp4 \
                        stayed: nothing in its sound matches";

    fn shell(notice: &str) -> Shell {
        let (decoders, encoders) = crate::register_codecs();
        let mut shell = Shell::new(decoders, encoders, Settings::default());
        shell.set_notice(notice);
        shell
    }

    /// One frame of a window `width` wide with `events`: the box the toast
    /// fills and the words in it.
    fn frame(
        ctx: &egui::Context,
        shell: &mut Shell,
        width: f32,
        events: Vec<egui::Event>,
    ) -> Option<(Rect, String, Rect)> {
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 300.0))),
            events,
            ..egui::RawInput::default()
        };
        let mut output = ctx.run_ui(input, |ui| paint_notice(shell, ui, width / 2.0, 40.0));
        output.textures_delta.clear();
        let mut filled = None;
        let mut words = None;
        for clipped in &output.shapes {
            match &clipped.shape {
                egui::Shape::Rect(shape) => filled = Some(shape.rect),
                egui::Shape::Text(text) => {
                    let area = text.galley.rect.translate(text.pos.to_vec2());
                    words = Some((text.galley.text().to_owned(), area));
                }
                _ => {}
            }
        }
        let (text, area) = words?;
        Some((filled?, text, area))
    }

    #[test]
    fn a_long_notice_wraps_inside_the_window() {
        for width in [320.0, 1_200.0] {
            let mut shell = shell(LONG);
            let ctx = egui::Context::default();
            let (toast, text, words) = frame(&ctx, &mut shell, width, Vec::new()).unwrap();
            let window = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 300.0));
            assert_eq!(text, LONG);
            assert!(window.contains_rect(toast), "{toast:?} in {width}");
            assert!(toast.contains_rect(words), "{words:?} in {toast:?}");
            assert!(words.height() > 24.0, "one line: {words:?}");
        }
        let mut shell = shell("The clip has its sound again");
        let ctx = egui::Context::default();
        let (toast, ..) = frame(&ctx, &mut shell, 1_200.0, Vec::new()).unwrap();
        assert!(toast.height() < 32.0, "{toast:?}");
        assert!((toast.center().x - 600.0).abs() < 1.0);
    }

    #[test]
    fn a_notice_stays_as_long_as_it_takes_to_read() {
        assert_eq!(shell("no project is open").notice_shown(), NOTICE_SHOWN);
        let words = u32::try_from(LONG.split_whitespace().count()).unwrap();
        // Three to four words a second is an easy pace.
        let long = shell(LONG).notice_shown();
        assert!(long >= Duration::from_millis(250) * words, "{long:?}");
        assert_eq!(notice_alpha(NOTICE_SHOWN, long), 1.0);
        assert_eq!(notice_alpha(long, long), 0.0);
        let endless = shell(&"word ".repeat(1_000)).notice_shown();
        assert!(endless <= Duration::from_secs(30), "{endless:?}");
    }

    #[test]
    fn a_click_takes_a_long_notice_away_and_leaves_a_short_one() {
        for (words, gone) in [(LONG, true), ("no project is open", false)] {
            let mut shell = shell(words);
            let ctx = egui::Context::default();
            let (toast, ..) = frame(&ctx, &mut shell, 800.0, Vec::new()).unwrap();
            let pos = toast.center();
            let button = |pressed| egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::default(),
            };
            frame(
                &ctx,
                &mut shell,
                800.0,
                vec![egui::Event::PointerMoved(pos), button(true)],
            );
            frame(&ctx, &mut shell, 800.0, vec![button(false)]);
            assert_eq!(shell.notice().is_empty(), gone, "{words}");
        }
    }
}
