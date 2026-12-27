//! Shared controls. A panel uses these instead of picking a color or drawing an icon.

use cutlass_i18n::t;
use egui::{Align2, CornerRadius, FontId, Rect, RichText, Sense, TextEdit, Ui, Vec2};

use crate::tokens;
use crate::ui;

pub struct HeaderFlags {
    pub mute: bool,
    pub hide: bool,
    pub lock: bool,
    pub solo: bool,
}

pub struct HeaderPress {
    pub mute: bool,
    pub hide: bool,
    pub lock: bool,
    pub solo: bool,
}

pub fn icon_button(ui: &mut Ui, name: &str, tip: &str) -> egui::Response {
    ui.add(
        ui::Button::icon(name)
            .kind(ui::ButtonKind::Secondary)
            .min_size(Vec2::splat(tokens::ICON_BUTTON_SIZE))
            .icon_size(18.0)
            .tip(tip),
    )
}

pub fn toolbar_button(ui: &mut Ui, label: &str) -> egui::Response {
    ui.add(ui::Button::new(label).tip(label))
}

pub fn export_button(ui: &mut Ui) -> egui::Response {
    ui.add(
        ui::Button::primary(t!("common-export"))
            .min_size(Vec2::new(72.0, 26.0))
            .tip(t!("common-export")),
    )
}

pub fn field(ui: &mut Ui, text: &mut String) -> egui::Response {
    ui::Field::new(text).width(160.0).show(ui).response
}

pub fn lane_header(ui: &mut Ui, flags: HeaderFlags) -> HeaderPress {
    ui.horizontal(|ui| HeaderPress {
        mute: mark(ui, t!("common-mute"), flags.mute),
        hide: mark(ui, t!("common-hide"), flags.hide),
        lock: mark(ui, t!("common-lock"), flags.lock),
        solo: mark(ui, t!("common-solo"), flags.solo),
    })
    .inner
}

fn mark(ui: &mut Ui, label: &str, on: bool) -> bool {
    ui.add(ui::Button::new(label).on(on).tip(label)).clicked()
}

/// The place in the code that shows a dialog. It names the dialog's state,
/// such as how far it is scrolled: the title will not do, since it is in the
/// language of the window and may hold a number.
type Site = &'static std::panic::Location<'static>;

/// Where the frame that last drew a dialog is kept.
// i18n: not shown: the key the frame is kept under.
const DIALOG_DRAWN: &str = "dialog drawn";

/// Whether a dialog or sheet has been drawn so far in this frame. The scrim
/// takes the pointer only: whoever reads keys for what lies under it asks
/// this first, and it stays true in the frame a key closes the dialog.
pub fn dialog_drawn(ctx: &egui::Context) -> bool {
    let drawn: Option<u64> = ctx.data(|data| data.get_temp(egui::Id::unique(DIALOG_DRAWN)));
    drawn == Some(ctx.cumulative_frame_nr())
}

/// Where the top of the job strips, and the frame that drew them, is kept.
// i18n: not shown: the key the place is kept under.
const STRIP_TOP: &str = "job strip top";
/// The space kept between a sheet's foot and the job strips under it.
const STRIP_GAP: f32 = 8.0;

/// Tell the sheets where the job strips at the window's foot are this
/// frame. The strips are drawn over everything, a sheet's foot does not
/// scroll, and both stand in the window's middle, so a sheet ends above
/// them: its Cancel is not under a strip's Close or a running job's Cancel.
pub fn keep_clear_of_strip(ctx: &egui::Context, strip: Rect) {
    let id = egui::Id::unique(STRIP_TOP);
    let frame = ctx.cumulative_frame_nr();
    let last: Option<(u64, f32)> = ctx.data(|data| data.get_temp(id));
    ctx.data_mut(|data| data.insert_temp(id, (frame, strip.top())));
    // A sheet drawn earlier in this frame laid itself out by the old place.
    if last.is_none_or(|(_, top)| (top - strip.top()).abs() > 0.5) {
        ctx.request_repaint();
    }
}

/// The top of the job strips, when they were drawn in the last frame or
/// in this one.
fn strip_top(ctx: &egui::Context) -> Option<f32> {
    let (frame, top): (u64, f32) = ctx.data(|data| data.get_temp(egui::Id::unique(STRIP_TOP)))?;
    (frame + 1 >= ctx.cumulative_frame_nr()).then_some(top)
}

/// Dim the window and take the pointer, so nothing under a dialog reacts.
fn scrim(ui: &mut Ui, site: Site) {
    let screen = ui.max_rect();
    ui::Surface::scrim().paint(ui.painter(), screen);
    crate::direction::cover(ui, screen);
    let frame = ui.ctx().cumulative_frame_nr();
    ui.data_mut(|data| data.insert_temp(egui::Id::unique(DIALOG_DRAWN), frame));
    let _ = ui.interact(
        screen,
        egui::Id::unique(("scrim", site)),
        Sense::CLICK | Sense::DRAG,
    );
    ui::focus::move_into_dialog(ui.ctx());
}

/// In a dialog of a set height, the space between the head and the body,
/// and between the body and the dialog's foot.
const SIZED_GAP: f32 = 14.0;

#[track_caller]
pub fn dialog<R>(ui: &mut Ui, title: &str, add: impl FnOnce(&mut Ui) -> R) -> (R, bool) {
    dialog_sized(ui, title, "", 420.0, None, add)
}

/// A dialog `width` wide. With no `height` it starts a little above the
/// window's middle and grows with what it holds, to the window's foot.
/// With one it is that tall whatever it holds, or as tall as the window
/// has room for, and sits in the window's middle: a dialog with pages
/// keeps its size from one page to the next. Either way the body scrolls
/// past its height, and each `page` keeps its own place: a page opened
/// from another that was scrolled down starts at its top.
#[track_caller]
pub fn dialog_sized<R>(
    ui: &mut Ui,
    title: &str,
    page: &str,
    width: f32,
    height: Option<f32>,
    add: impl FnOnce(&mut Ui) -> R,
) -> (R, bool) {
    let site = std::panic::Location::caller();
    scrim(ui, site);
    let screen = ui.max_rect();
    let top = match height {
        Some(height) => (screen.center().y - height * 0.5).max(screen.top() + 16.0),
        None => (screen.center().y - 180.0).max(screen.top() + 16.0),
    };
    let origin = egui::pos2(screen.center().x - width * 0.5, top);
    let to_foot = (screen.bottom() - 16.0 - top).max(160.0);
    let room = height.map_or(to_foot, |height| height.min(to_foot));
    let body = ui.painter().add(egui::Shape::Noop);
    let mut closed = false;
    let inner = ui
        .scope_builder(
            egui::UiBuilder::new()
                .ui_stack_info(ui::names_of(egui::Id::unique(("dialog", site, page))))
                .max_rect(Rect::from_min_size(origin, Vec2::new(width, room))),
            |ui| {
                let rect = ui.max_rect();
                let head = Rect::from_min_size(rect.min, Vec2::new(rect.width(), 40.0));
                ui.painter().rect_filled(
                    head,
                    CornerRadius::same(tokens::DIALOG_RADIUS),
                    tokens::DIALOG_HEAD,
                );
                ui.painter().text(
                    head.left_center() + Vec2::new(16.0, 0.0),
                    Align2::LEFT_CENTER,
                    title,
                    FontId::proportional(tokens::TYPE_SIZE),
                    tokens::TEXT,
                );
                let close = Rect::from_center_size(
                    head.right_center() - Vec2::new(20.0, 0.0),
                    Vec2::splat(tokens::WINDOW_BUTTON),
                );
                ui.painter()
                    .circle_filled(close.center(), 6.0, tokens::CLOSE);
                let close_response = ui.allocate_rect(close, Sense::click());
                named(&close_response, t!("common-close"));
                closed = close_response.clicked();
                let body_height = if height.is_some() {
                    // The pages start close under the head, and stop the
                    // same space above the dialog's foot.
                    let from_top = ui.cursor().top() - rect.top();
                    ui.add_space((40.0 + SIZED_GAP - from_top).max(0.0));
                    room - (ui.cursor().top() - rect.top()) - SIZED_GAP
                } else {
                    ui.add_space(48.0);
                    room - 64.0
                };
                let inner = ui::Scroll::vertical(("dialog", site, page))
                    .max_height(body_height)
                    .auto_shrink([false, true])
                    .show(ui, add);
                ui.add_space(16.0);
                let height = match height {
                    Some(_) => room,
                    None => ui.min_rect().height().clamp(360.0_f32.min(room), room),
                };
                ui.painter().set(
                    body,
                    ui::Surface::dialog()
                        .shape(Rect::from_min_size(rect.min, Vec2::new(width, height))),
                );
                inner
            },
        )
        .inner;
    (inner, closed)
}

/// How a sheet ended this frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SheetEnd {
    Open,
    Cancel,
    Confirm,
}

const SHEET_HEAD: f32 = 52.0;
const SHEET_FOOT: f32 = 64.0;
const SHEET_PAD: f32 = 32.0;
/// The space over the question in a sheet's foot.
const SHEET_QUESTION_TOP: f32 = 14.0;

/// A settings sheet: a centered title with the close dot on its left, a
/// scrolling body, and a foot with Cancel and `confirm`. Escape cancels.
#[track_caller]
pub fn sheet<R>(
    ui: &mut Ui,
    title: &str,
    width: f32,
    confirm: &str,
    add: impl FnOnce(&mut Ui) -> R,
) -> (R, SheetEnd) {
    let foot = SheetFoot {
        confirm,
        ready: true,
        question: None,
    };
    sheet_with_foot(ui, title, width, foot, add)
}

/// The foot of a sheet, which stays in view however long the body is.
pub struct SheetFoot<'a> {
    /// The confirm button's words.
    pub confirm: &'a str,
    /// Whether confirm can be pressed now.
    pub ready: bool,
    /// What confirm would do that needs saying first, over the buttons.
    pub question: Option<&'a str>,
}

/// A [`sheet`] whose foot says more than its confirm button's words.
#[track_caller]
pub fn sheet_with_foot<R>(
    ui: &mut Ui,
    title: &str,
    width: f32,
    foot: SheetFoot<'_>,
    add: impl FnOnce(&mut Ui) -> R,
) -> (R, SheetEnd) {
    let site = std::panic::Location::caller();
    let window = ui.max_rect();
    scrim(ui, site);
    // The sheet has the window down to the job strips, when any are up.
    let screen = match strip_top(ui.ctx()) {
        Some(top) => window.with_max_y(window.bottom().min(top - STRIP_GAP + 16.0)),
        None => window,
    };
    // The height the sheet took last frame centers it; the first frame
    // guesses.
    let id = egui::Id::unique(("sheet", site));
    let last: f32 = ui.data(|data| data.get_temp(id)).unwrap_or(480.0);
    let width = width.min(screen.width() - 32.0);
    let question = foot.question.map(|question| {
        ui.painter().layout(
            question.to_owned(),
            FontId::proportional(tokens::TYPE_SIZE),
            tokens::TEXT,
            width - 2.0 * SHEET_PAD,
        )
    });
    let asked = question
        .as_ref()
        .map_or(0.0, |question| question.size().y + SHEET_QUESTION_TOP);
    let foot_height = SHEET_FOOT + asked;
    let room = (screen.height() - 32.0).max(SHEET_HEAD + foot_height + 80.0);
    let height = last.min(room);
    let origin = egui::pos2(
        screen.center().x - width * 0.5,
        // In the window's middle, and higher only as far as the strips ask.
        (window.center().y - height * 0.5)
            .min(screen.bottom() - 16.0 - height)
            .max(screen.top() + 16.0),
    );
    let radius = tokens::DIALOG_RADIUS;
    let body = ui.painter().add(egui::Shape::Noop);
    let mut end = SheetEnd::Open;
    let (inner, used) = ui
        .scope_builder(
            egui::UiBuilder::new()
                .ui_stack_info(ui::names_of(egui::Id::unique(("sheet", site))))
                .max_rect(Rect::from_min_size(origin, Vec2::new(width, room))),
            |ui| {
                let rect = ui.max_rect();
                let head = Rect::from_min_size(rect.min, Vec2::new(width, SHEET_HEAD));
                ui.painter().rect_filled(
                    head,
                    CornerRadius {
                        nw: radius,
                        ne: radius,
                        sw: 0,
                        se: 0,
                    },
                    tokens::DIALOG_HEAD,
                );
                ui.painter().text(
                    head.center(),
                    Align2::CENTER_CENTER,
                    title,
                    FontId::proportional(15.0),
                    tokens::TEXT,
                );
                let close = Rect::from_center_size(
                    head.left_center() + Vec2::new(24.0, 0.0),
                    Vec2::splat(18.0),
                );
                let close_response = ui
                    .allocate_rect(close, Sense::click())
                    .on_hover_text(t!("common-close"));
                named(&close_response, t!("common-close"));
                ui.painter()
                    .circle_filled(close.center(), 7.0, tokens::CLOSE);
                if close_response.hovered() {
                    let stroke = egui::Stroke::new(1.3, tokens::BUTTON_INK);
                    let c = close.center();
                    ui.painter()
                        .line_segment([c + Vec2::splat(-2.5), c + Vec2::splat(2.5)], stroke);
                    ui.painter()
                        .line_segment([c + Vec2::new(-2.5, 2.5), c + Vec2::new(2.5, -2.5)], stroke);
                }
                if close_response.clicked() {
                    end = SheetEnd::Cancel;
                }
                let scroll_room = room - SHEET_HEAD - foot_height;
                let body_top = head.bottom();
                let mut inner = None;
                ui.scope_builder(
                    egui::UiBuilder::new().max_rect(Rect::from_min_size(
                        egui::pos2(rect.left(), body_top),
                        Vec2::new(width, scroll_room),
                    )),
                    |ui| {
                        inner = Some(
                            ui::Scroll::vertical(("sheet", site))
                                .max_height(scroll_room)
                                .auto_shrink([false, true])
                                .show(ui, |ui| {
                                    egui::Frame::new()
                                        .inner_margin(egui::Margin {
                                            left: SHEET_PAD as i8,
                                            right: SHEET_PAD as i8,
                                            top: 20,
                                            bottom: 16,
                                        })
                                        .show(ui, |ui| {
                                            ui.set_width(width - SHEET_PAD * 2.0);
                                            add(ui)
                                        })
                                        .inner
                                }),
                        );
                    },
                );
                let body_bottom = ui.min_rect().bottom().min(body_top + scroll_room);
                let under = Rect::from_min_size(
                    egui::pos2(rect.left(), body_bottom),
                    Vec2::new(width, foot_height),
                );
                ui.painter().rect_filled(
                    under,
                    CornerRadius {
                        nw: 0,
                        ne: 0,
                        sw: radius,
                        se: radius,
                    },
                    tokens::DIALOG_HEAD,
                );
                if let Some(question) = question {
                    let at = under.left_top() + Vec2::new(SHEET_PAD, SHEET_QUESTION_TOP);
                    ui.painter().galley(at, question, tokens::TEXT);
                }
                let buttons = under.with_min_y(under.top() + asked);
                let save = Rect::from_min_size(
                    buttons.right_center() + Vec2::new(-24.0 - 88.0, -17.0),
                    Vec2::new(88.0, 34.0),
                );
                if accent_button(ui, save, foot.confirm, foot.ready).clicked() {
                    end = SheetEnd::Confirm;
                }
                let cancel = Rect::from_min_size(
                    save.left_top() - Vec2::new(88.0, 0.0),
                    Vec2::new(80.0, 34.0),
                );
                if quiet_button(ui, cancel, t!("common-cancel")).clicked() {
                    end = SheetEnd::Cancel;
                }
                let used = under.bottom() - rect.top();
                ui.painter().set(
                    body,
                    egui::Shape::rect_filled(
                        Rect::from_min_size(rect.min, Vec2::new(width, used)),
                        CornerRadius::same(radius),
                        tokens::PROJECT_BAR,
                    ),
                );
                (inner, used)
            },
        )
        .inner;
    if (used - last).abs() > 0.5 {
        ui.data_mut(|data| data.insert_temp(id, used));
        ui.ctx().request_repaint();
    }
    if end == SheetEnd::Open && ui.input(|input| input.key_pressed(egui::Key::Escape)) {
        end = SheetEnd::Cancel;
    }
    let Some(inner) = inner else {
        unreachable!("the sheet body always runs");
    };
    (inner, end)
}

/// Name a control the app paints itself, so a screen reader reads it and a
/// test finds it. Every control that takes a click and the keyboard has a
/// name; a place only the pointer works senses [`Sense::CLICK`] and needs
/// none.
pub fn named(response: &egui::Response, label: &str) {
    named_when(response, label, true);
}

fn named_when(response: &egui::Response, label: &str, enabled: bool) {
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, enabled, label));
}

/// Name a menu that shows its picked choice by the row it sits in.
pub fn named_pick(response: &egui::Response, label: &str, shown: &str) {
    response.widget_info(|| {
        let mut info = egui::WidgetInfo::labeled(egui::Role::ComboBox, response.enabled(), label);
        info.current_text_value = Some(shown.to_owned());
        info
    });
}

/// Name a text box that has no name of its own.
pub fn named_text(response: &egui::Response, label: &str, text: &str) {
    response.widget_info(|| {
        let mut info = egui::WidgetInfo::text_edit(response.enabled(), text, text, "");
        info.label = Some(label.to_owned());
        info
    });
}

/// The same for one of several choices, told apart by which is `on`.
pub fn named_choice(response: &egui::Response, label: &str, on: bool) {
    response.widget_info(|| {
        egui::WidgetInfo::selected(egui::Role::RadioButton, response.enabled(), on, label)
    });
}

/// The filled accent button, the sheet's confirm. Not `ready`, it is faint
/// and takes no click.
fn accent_button(ui: &mut Ui, rect: Rect, label: &str, ready: bool) -> egui::Response {
    let sense = if ready {
        Sense::click()
    } else {
        Sense::hover()
    };
    let response = ui.allocate_rect(rect, sense);
    named_when(&response, label, ready);
    let (fill, ink) = if !ready {
        (tokens::RAISED, tokens::FAINT)
    } else if response.hovered() {
        (tokens::BUTTON.gamma_multiply(0.88), tokens::BUTTON_INK)
    } else {
        (tokens::BUTTON, tokens::BUTTON_INK)
    };
    ui.painter()
        .rect_filled(rect, CornerRadius::same(tokens::EXPORT_RADIUS), fill);
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(14.0),
        ink,
    );
    response
}

/// A text-only button.
fn quiet_button(ui: &mut Ui, rect: Rect, label: &str) -> egui::Response {
    let response = ui.allocate_rect(rect, Sense::click());
    named(&response, label);
    let color = if response.hovered() {
        tokens::TEXT
    } else {
        tokens::MUTED
    };
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(14.0),
        color,
    );
    response
}

const FORM_LABEL: f32 = 150.0;
const FORM_FIELD: f32 = 36.0;

/// A small capital heading over a group of rows.
pub fn form_section(ui: &mut Ui, title: &str) {
    ui.add_space(8.0);
    ui.label(
        RichText::new(title.to_uppercase())
            .size(11.0)
            .extra_letter_spacing(1.5)
            .color(tokens::MUTED),
    );
    ui.add_space(10.0);
}

/// A label on the left and its control filling the rest of the row.
pub fn form_row<R>(ui: &mut Ui, label: &str, add: impl FnOnce(&mut Ui) -> R) -> R {
    let inner = ui
        .horizontal(|ui| {
            let (rect, _) =
                ui.allocate_exact_size(Vec2::new(FORM_LABEL, FORM_FIELD), Sense::hover());
            ui.painter().text(
                rect.left_center(),
                Align2::LEFT_CENTER,
                label,
                FontId::proportional(tokens::TYPE_SIZE + 1.0),
                tokens::MUTED,
            );
            ui.vertical(|ui| {
                ui.set_min_height(FORM_FIELD);
                add(ui)
            })
            .inner
        })
        .inner;
    ui.add_space(10.0);
    inner
}

/// A line of small text under a row's control.
pub fn form_hint(ui: &mut Ui, text: &str) {
    ui.horizontal(|ui| {
        ui.add_space(FORM_LABEL + ui.spacing().item_spacing.x);
        ui.add(egui::Label::new(RichText::new(text).size(12.0).color(tokens::MUTED)).wrap());
    });
    ui.add_space(10.0);
}

/// A full-width filled text box.
pub fn text_box(ui: &mut Ui, name: &str, text: &mut String) -> egui::Response {
    let response = egui::Frame::new()
        .fill(tokens::FIELD)
        .corner_radius(CornerRadius::same(tokens::EXPORT_RADIUS))
        .inner_margin(egui::Margin::symmetric(12, 9))
        .show(ui, |ui| {
            let letters = crate::direction::Letters {
                font: FontId::proportional(tokens::TYPE_SIZE + 1.0),
                ..crate::direction::Letters::body(ui, tokens::TEXT)
            };
            crate::direction::edit(ui, text, &letters, |text| {
                TextEdit::singleline(text)
                    .frame(egui::Frame::NONE)
                    .text_color(tokens::TEXT)
                    .font(letters.font.clone())
                    .desired_width(f32::INFINITY)
            })
        })
        .inner;
    // Named for screen readers by the row it sits in.
    let value = text.clone();
    response.widget_info(|| {
        let mut info = egui::WidgetInfo::text_edit(true, &value, &value, "");
        info.label = Some(name.to_owned());
        info
    });
    response
}

/// A full-width picker showing `current`, opening `options` below it. The
/// row it sits in names it. Returns the index picked this frame.
pub fn select(ui: &mut Ui, id: &str, name: &str, current: &str, options: &[&str]) -> Option<usize> {
    let (rect, response) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), FORM_FIELD), Sense::click());
    named_pick(&response, name, current);
    let fill = if response.hovered() {
        tokens::MENU
    } else {
        tokens::FIELD
    };
    ui.painter()
        .rect_filled(rect, CornerRadius::same(tokens::EXPORT_RADIUS), fill);
    ui.painter().text(
        rect.left_center() + Vec2::new(12.0, 0.0),
        Align2::LEFT_CENTER,
        current,
        FontId::proportional(tokens::TYPE_SIZE + 1.0),
        tokens::TEXT,
    );
    let mark = rect.right_center() - Vec2::new(18.0, 0.0);
    let stroke = egui::Stroke::new(1.5, tokens::MENU_CHEVRON);
    ui.painter().line_segment(
        [mark + Vec2::new(-4.5, -2.0), mark + Vec2::new(0.0, 2.5)],
        stroke,
    );
    ui.painter().line_segment(
        [mark + Vec2::new(0.0, 2.5), mark + Vec2::new(4.5, -2.0)],
        stroke,
    );
    let mut picked = None;
    egui::Popup::menu(&response)
        .id(egui::Id::unique(("select", id)))
        .width(rect.width())
        .gap(4.0)
        .frame(
            egui::Frame::new()
                .fill(tokens::MENU)
                .corner_radius(CornerRadius::same(tokens::EXPORT_RADIUS))
                .inner_margin(egui::Margin::same(4)),
        )
        .show(|ui| {
            ui.set_width(rect.width() - 8.0);
            for (index, option) in options.iter().enumerate() {
                let (row, row_response) =
                    ui.allocate_exact_size(Vec2::new(ui.available_width(), 30.0), Sense::click());
                if row_response.hovered() {
                    ui.painter()
                        .rect_filled(row, CornerRadius::same(6), tokens::MENU_HOVER);
                }
                let chosen = *option == current;
                named_choice(&row_response, option, chosen);
                ui.painter().text(
                    row.left_center() + Vec2::new(10.0, 0.0),
                    Align2::LEFT_CENTER,
                    *option,
                    FontId::proportional(tokens::TYPE_SIZE + 1.0),
                    if chosen { tokens::ACCENT } else { tokens::TEXT },
                );
                if row_response.clicked() {
                    picked = Some(index);
                    ui.close();
                }
            }
        });
    picked
}

/// An on/off switch at the right of the row that names it. Off and not
/// `enabled`, it cannot be clicked.
pub fn switch(ui: &mut Ui, name: &str, on: &mut bool, enabled: bool) -> egui::Response {
    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
        ui.set_min_height(FORM_FIELD);
        let sense = if enabled {
            Sense::click()
        } else {
            Sense::hover()
        };
        let (rect, mut response) = ui.allocate_exact_size(Vec2::new(44.0, 24.0), sense);
        if response.clicked() {
            *on = !*on;
            response.mark_changed();
        }
        response
            .widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, enabled, *on, name));
        let shown = ui.ctx().animate_bool(response.id, *on);
        let track = if *on {
            tokens::ACCENT
        } else {
            tokens::SWITCH_OFF
        };
        let alpha = if enabled { 1.0 } else { 0.4 };
        ui.painter()
            .rect_filled(rect, CornerRadius::same(12), track.gamma_multiply(alpha));
        let x = egui::lerp(rect.left() + 12.0..=rect.right() - 12.0, shown);
        ui.painter().circle_filled(
            egui::pos2(x, rect.center().y),
            9.0,
            if *on {
                tokens::ACCENT_INK
            } else {
                egui::Color32::WHITE
            }
            .gamma_multiply(if enabled { 1.0 } else { 0.5 }),
        );
        response
    })
    .inner
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Color32, Rect, Ui};

    #[test]
    fn a_sheets_and_a_dialogs_own_buttons_have_names_a_screen_reader_reads() {
        use egui_kittest::kittest::Queryable as _;
        let mut harness = egui_kittest::Harness::builder()
            .with_size(egui::vec2(800.0, 600.0))
            .build_ui_state(
                |ui, ended: &mut SheetEnd| {
                    let ((), end) = sheet(ui, "A sheet", 420.0, "Keep", |_| {});
                    if end != SheetEnd::Open {
                        *ended = end;
                    }
                },
                SheetEnd::Open,
            );
        harness.run_steps(2);
        let _ = harness.get_by_label("Close");
        let _ = harness.get_by_label("Cancel");
        harness.get_by_label("Keep").click();
        harness.run_steps(2);
        assert_eq!(*harness.state(), SheetEnd::Confirm);

        let mut harness = egui_kittest::Harness::builder()
            .with_size(egui::vec2(800.0, 600.0))
            .build_ui_state(
                |ui, closed: &mut bool| *closed |= dialog(ui, "A dialog", |_| {}).1,
                false,
            );
        harness.run_steps(2);
        harness.get_by_label("Close").click();
        harness.run_steps(2);
        assert!(*harness.state());
    }

    #[test]
    fn a_dialog_or_sheet_is_known_in_the_frame_it_is_drawn_and_not_after() {
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0));
        let frame = |draw: u8| {
            let mut seen = (false, false);
            let input = egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| {
                seen.0 = dialog_drawn(ui.ctx());
                match draw {
                    1 => drop(dialog(ui, "A dialog", |_| {})),
                    2 => drop(sheet(ui, "A sheet", 420.0, "Save", |_| {})),
                    _ => {}
                }
                seen.1 = dialog_drawn(ui.ctx());
            });
            output.textures_delta.clear();
            seen
        };
        assert_eq!(frame(0), (false, false));
        assert_eq!(frame(1), (false, true));
        assert_eq!(frame(2), (false, true));
        assert_eq!(frame(0), (false, false));
    }

    fn paint(mut add: impl FnMut(&mut Ui)) -> egui::FullOutput {
        let ctx = egui::Context::default();
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(800.0, 600.0),
                )),
                ..Default::default()
            },
            |ui| add(ui),
        );
        output.textures_delta.clear();
        output
    }

    fn has_color(output: &egui::FullOutput, color: Color32) -> bool {
        output
            .shapes
            .iter()
            .any(|clipped| shape_has(&clipped.shape, color))
    }

    fn shape_has(shape: &egui::Shape, color: Color32) -> bool {
        match shape {
            egui::Shape::Rect(rect) => rect.fill == color || rect.stroke.color == color,
            egui::Shape::Path(path) => {
                path.fill == color
                    || matches!(path.stroke.color, egui::epaint::ColorMode::Solid(solid) if solid == color)
            }
            egui::Shape::Text(text) => text.fallback_color == color,
            egui::Shape::Circle(circle) => circle.fill == color || circle.stroke.color == color,
            egui::Shape::Vec(shapes) => shapes.iter().any(|shape| shape_has(shape, color)),
            _ => false,
        }
    }

    #[test]
    fn shared_widgets_use_the_token_colors() {
        let output = paint(|ui| {
            assert!(export_button(ui).on_hover_text("Export").rect.width() > 0.0);
            icon_button(ui, "play", "Play");
            icon_button(ui, "missing-icon", "Missing");
            let mut value = "field".to_owned();
            field(ui, &mut value);
            lane_header(
                ui,
                HeaderFlags {
                    mute: true,
                    hide: false,
                    lock: false,
                    solo: false,
                },
            );
        });
        assert!(has_color(&output, tokens::BUTTON));
        assert!(has_color(&output, tokens::ICON_BUTTON));
    }

    /// A dialog's title is in the language of the window, and one that is
    /// open while that changes stays where it was scrolled to.
    #[test]
    fn a_dialog_keeps_its_place_when_its_title_changes() {
        let ctx = egui::Context::default();
        let first = std::cell::Cell::new(0.0);
        let frame = |title: &str, page: &str, events: Vec<egui::Event>| {
            let mut output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(
                        egui::Pos2::ZERO,
                        Vec2::new(800.0, 600.0),
                    )),
                    events,
                    ..Default::default()
                },
                |ui| {
                    let _ = dialog_sized(ui, title, page, 420.0, Some(300.0), |ui| {
                        first.set(ui.label("first").rect.top());
                        for row in 0..60 {
                            ui.label(format!("row {row}"));
                        }
                    });
                },
            );
            output.textures_delta.clear();
            first.get()
        };
        let top = frame("Settings", "general", vec![]);
        frame(
            "Settings",
            "general",
            vec![
                egui::Event::PointerMoved(egui::pos2(400.0, 300.0)),
                egui::Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: Vec2::new(0.0, -200.0),
                    phase: egui::TouchPhase::Move,
                    modifiers: egui::Modifiers::default(),
                    source: egui::MouseWheelSource::Wheel,
                },
            ],
        );
        let mut scrolled = top;
        for _ in 0..60 {
            scrolled = frame("Settings", "general", vec![]);
        }
        assert!(scrolled < top - 100.0, "{scrolled} from {top}");
        assert_eq!(frame("Einstellungen", "general", vec![]), scrolled);
        // Another page has a place of its own.
        assert_eq!(frame("Einstellungen", "assistant", vec![]), top);
    }

    #[test]
    fn a_dialog_uses_the_shared_chrome() {
        let output = paint(|ui| {
            let _ = dialog(ui, "Export", |ui| {
                ui.label("Short side");
            });
        });
        assert!(has_color(&output, tokens::PROJECT_BAR) || has_color(&output, tokens::DIALOG_HEAD));
    }
}
