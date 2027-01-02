//! Click the transport clock to seek precisely.

use cutlass_i18n::t;
use cutlass_model::{FrameRate, Micros};
use egui::{Align2, FontId, Pos2, Rect, Sense, Ui, vec2};

use super::{PLAY_RADIUS, TRANSPORT_EDGE, TRANSPORT_GAP, duration_label};
use crate::shell::Shell;
use crate::{direction, tokens, widgets};

/// Bare numbers are zero-based frames. A sign steps from the current frame.
/// Convert the nominal clock to a frame index before converting to microseconds.
fn parse(value: &str, rate: FrameRate, drop: bool, current: i64) -> Option<Micros> {
    let value = value.trim();
    if !value.contains([':', ';']) {
        let count = value
            .strip_suffix(['f', 'F'])
            .unwrap_or(value)
            .trim_end()
            .parse::<i64>()
            .ok()?;
        let frame = if value.starts_with(['+', '-']) {
            current.checked_add(count)?.max(0)
        } else {
            count
        };
        return rate.frame_start(frame);
    }
    let skip = if drop { rate.dropped_per_minute() } else { 0 };
    if let Some((head, tail)) = value.split_once(';')
        && (skip == 0 || head.matches(':').count() != 2 || tail.contains([':', ';']))
    {
        return None;
    }
    let mut fields = [0_i64; 4];
    let mut len = 0;
    for part in value.split([':', ';']) {
        if !part.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        *fields.get_mut(len)? = part.parse().ok()?;
        len += 1;
    }
    let [hours, minutes, seconds, frames] = match len {
        2 => [0, fields[0], fields[1], 0],
        3 | 4 => fields,
        _ => return None,
    };
    let nominal = i64::from(rate.nominal()?);
    if minutes >= 60 || seconds >= 60 || frames >= nominal {
        return None;
    }
    let mins = hours.checked_mul(60)?.checked_add(minutes)?;
    if skip > 0 && mins % 10 != 0 && seconds == 0 && frames < skip {
        return None;
    }
    let seconds = mins.checked_mul(60)?.checked_add(seconds)?;
    let counted = seconds.checked_mul(nominal)?.checked_add(frames)?;
    rate.frame_start(counted.checked_sub((mins - mins / 10).checked_mul(skip)?)?)
}

pub(super) fn show(shell: &mut Shell, ui: &mut Ui, edit: &mut Option<String>, rect: Rect) {
    let live = shell.draft().is_some();
    let ink = if live { tokens::TEXT } else { tokens::MUTED };
    let font = FontId::monospace(tokens::TIMECODE_SIZE);
    let start = Pos2::new(rect.left() + TRANSPORT_EDGE, rect.center().y);
    let available = rect.center().x - PLAY_RADIUS - TRANSPORT_GAP - start.x;
    let time = shell.timecode();
    let suffix = format!("  /  {}", duration_label(shell));
    let full = ui
        .painter()
        .layout_no_wrap(format!("{time}{suffix}"), font.clone(), ink);
    let fits = full.size().x <= available;
    let width = ui
        .painter()
        .layout_no_wrap(time.clone(), font.clone(), ink)
        .size()
        .x;
    let hit = Rect::from_center_size(start + vec2(width / 2.0, 0.0), vec2(width + 4.0, 24.0));
    if !live {
        *edit = None;
    }
    let focus = edit.is_none();
    if focus {
        if live {
            let response = ui
                .interact(hit, ui.scope_id().with("seek-clock"), Sense::click())
                .on_hover_cursor(egui::CursorIcon::Text);
            widgets::named(&response, t!("viewer-seek-time"));
            if response.clicked() {
                shell.pause();
                *edit = Some(time.clone());
            }
            response.on_hover_text(t!("viewer-seek-time-tip"));
        }
        if edit.is_none() {
            if fits {
                ui.painter()
                    .galley(start - vec2(0.0, full.size().y / 2.0), full, ink);
            } else {
                ui.painter()
                    .text(start, Align2::LEFT_CENTER, time, font, ink);
            }
            return;
        }
    }
    // Only the current time is editable. Keep the separator and duration
    // in place even when the user replaces the time with a short frame number.
    if fits {
        ui.painter().text(
            start + vec2(width, 0.0),
            Align2::LEFT_CENTER,
            suffix,
            font.clone(),
            ink,
        );
    }
    let Some(value) = edit.as_mut() else { return };
    let letters = direction::Letters {
        font,
        ..direction::Letters::body(ui, ink)
    };
    let mut content = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(Rect::from_min_size(
                start - vec2(0.0, 12.0),
                vec2(width + 2.0, 24.0),
            ))
            .layout(egui::Layout::left_to_right(egui::Align::Center)),
    );
    // Match the single painted line, including its baseline.
    content.spacing_mut().extra_text_line_spacing = 0.0;
    let id = ui.scope_id().with("transport-position");
    let response = direction::edit(&mut content, value, &letters, |text| {
        egui::TextEdit::singleline(text)
            .id(id)
            .font(letters.font.clone())
            .text_color(ink)
            .frame(egui::Frame::NONE)
            .margin(egui::Margin::ZERO)
            .align(Align2::LEFT_CENTER)
            .min_size(vec2(width + 2.0, hit.height()))
            .desired_width(width + 2.0)
            .char_limit(24)
    });
    widgets::named_text(&response, t!("viewer-seek-time"), value);
    if focus {
        let mut state = egui::TextEdit::load_state(ui.ctx(), id).unwrap_or_default();
        state
            .cursor
            .set_char_range(Some(egui::text::CCursorRange::two(
                egui::text::CCursor::new(0),
                egui::text::CCursor::new(value.chars().count()),
            )));
        state.store(ui.ctx(), id);
        response.request_focus();
        ui.ctx().request_repaint();
    } else if response.lost_focus() {
        if !ui.input(|input| input.key_pressed(egui::Key::Escape)) {
            let rate = shell
                .draft()
                .and_then(|d| d.frame_rate())
                .unwrap_or(FrameRate::FPS_30);
            let index = rate.frame_index(shell.playhead()).unwrap_or(0);
            if let Some(time) = parse(value, rate, shell.drop_frame_enabled(), index) {
                shell.seek(Micros(time.0.min(shell.cut_duration().0.max(0))));
            } else {
                shell.notice_error(&t!("viewer-seek-invalid"));
            }
        }
        *edit = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_labels_round_trip_at_fractional_and_high_rates() {
        for rate in [
            FrameRate::FPS_23_976,
            FrameRate::FPS_29_97,
            FrameRate::FPS_59_94,
            FrameRate::FPS_120,
        ] {
            for drop in [true, false] {
                for n in [0, 1, 119, 1799, 1800, 3599, 3600, 17982, 35964, 128003] {
                    let start = rate.frame_start(n).unwrap();
                    let t = rate.label(start, drop).unwrap();
                    let sep = if t.drop_frame { ';' } else { ':' };
                    let label = format!("{}:{}:{}{sep}{}", t.hours, t.minutes, t.seconds, t.frames);
                    assert_eq!(parse(&label, rate, drop, 0), Some(start), "{label}");
                }
            }
        }
    }

    #[test]
    fn the_clock_rejects_skipped_numbers_and_overflow() {
        let read = |value| parse(value, FrameRate::FPS_29_97, true, 10);
        for bad in [
            "",
            "0:60:00",
            "00:00:00;30",
            "00:01:00;01",
            "00:00:00:00:00",
            "9223372036854775807:00:00:00",
            "1;2",
            "12.5",
        ] {
            assert_eq!(read(bad), None, "{bad}");
        }
        assert_eq!(read("00:01:00;02"), FrameRate::FPS_29_97.frame_start(1800));
        assert_eq!(read(" 12f "), read("+2"));
        assert_eq!(read("-11"), Some(Micros(0)));
        assert_eq!(
            parse("01:02", FrameRate::FPS_30, false, 0),
            Some(Micros(62_000_000))
        );
    }
}
