//! Project templates in the window: the Template sections in the
//! inspector, Save as template, the Templates tab at home, the strip of
//! slots that sits over a template clip, and the template clip's panel.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Ui, Vec2};

use cutlass_i18n::{decimal, t};
use cutlass_model::{SlotFit, SlotTakes, TemplateMark};
use cutlass_store::ListedTemplate;

use crate::shell::{
    Inspection, SILENT_DB, Shell, SlotView, TemplateAsk, TemplateClip, gain_of_db, volume_db,
};
use crate::widgets::{self, SheetEnd};
use crate::{icons, tokens, ui};

use super::inspector::{InspectorState, body, label_row, note, section, send, slider};

/// Which kind of clip the inspector shows a Template section for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MarkKind {
    /// A photo or video: it can be a slot.
    Picture,
    /// A sticker: it can be a slot for stickers.
    Sticker,
    /// A title: its words can be editable.
    Text,
    /// A sound: it can be the music.
    Sound,
}

/// How many groups the Fill together menu offers.
const GROUPS: u32 = 6;

/// The Template section: whether the clip is part of the template, and
/// for a slot, what it takes, which slots it is filled with, how new
/// media sits in it, whether that media plays its sound, and its cover.
pub(super) fn template_section(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    kind: MarkKind,
) {
    // A compound clip plays as one piece: it is not a slot.
    if kind == MarkKind::Picture && shell.compound_selected() {
        return;
    }
    let mark = shell.template_mark();
    let (label, on_mark) = match kind {
        MarkKind::Picture => (t!("template-slot"), TemplateMark::slot(SlotTakes::Either)),
        MarkKind::Sticker => (t!("template-slot"), TemplateMark::slot(SlotTakes::Sticker)),
        MarkKind::Text => (t!("template-editable"), TemplateMark::Text),
        MarkKind::Sound => (t!("template-music-mark"), TemplateMark::Music),
    };
    let on = mark.is_some();
    let header = section(ui, state, "template", label, Some((on, true)), false);
    if header.toggled {
        let next = (!on).then_some(on_mark);
        send(shell, |shell| shell.set_template_mark(next));
    }
    if !header.open {
        return;
    }
    body(ui, |ui| match (kind, mark) {
        (
            MarkKind::Picture | MarkKind::Sticker,
            Some(
                mark @ TemplateMark::Slot {
                    takes,
                    group,
                    fit,
                    muted,
                    cover,
                    ..
                },
            ),
        ) => {
            let mut next = None;
            if kind == MarkKind::Picture {
                label_row(ui, t!("template-takes"), |ui| {
                    let pick = egui::ComboBox::from_id_salt("template-takes")
                        .selected_text(takes_label(takes))
                        .show_ui(ui, |ui| {
                            for choice in [SlotTakes::Either, SlotTakes::Video, SlotTakes::Photo] {
                                if ui
                                    .add(
                                        ui::Choice::new(choice == takes, takes_label(choice))
                                            .wide(),
                                    )
                                    .clicked()
                                {
                                    next = Some(slot_with(mark, |slot| slot.takes = choice));
                                }
                            }
                        });
                    widgets::named_pick(&pick.response, t!("template-takes"), takes_label(takes));
                });
            }
            label_row(ui, t!("template-together"), |ui| {
                let pick = egui::ComboBox::from_id_salt("template-group")
                    .selected_text(group_label(group))
                    .show_ui(ui, |ui| {
                        for choice in 0..=GROUPS {
                            if ui
                                .add(ui::Choice::new(choice == group, group_label(choice)).wide())
                                .clicked()
                            {
                                next = Some(slot_with(mark, |slot| slot.group = choice));
                            }
                        }
                    });
                widgets::named_pick(&pick.response, t!("template-together"), &group_label(group));
            });
            label_row(ui, t!("template-new-media"), |ui| {
                ui::Segmented::show(ui, |ui| {
                    for (choice, name) in [
                        (SlotFit::Fill, t!("template-fill")),
                        (SlotFit::Fit, t!("template-fit")),
                    ] {
                        if ui.add(ui::Choice::new(fit == choice, name)).clicked() && fit != choice {
                            next = Some(slot_with(mark, |slot| slot.fit = choice));
                        }
                    }
                });
            });
            if kind == MarkKind::Picture && takes != SlotTakes::Photo {
                let response =
                    super::inspector::switch_row(ui, t!("template-plays-sound"), !muted, true);
                if response.clicked() {
                    next = Some(slot_with(mark, |slot| slot.muted = !muted));
                }
            }
            label_row(ui, t!("template-cover"), |ui| {
                let at = cover.map_or_else(
                    || t!("template-first-frame").to_owned(),
                    |at| length_label(at.0),
                );
                ui.label(
                    RichText::new(at)
                        .size(tokens::TYPE_SIZE)
                        .color(tokens::TEXT),
                );
                if ui
                    .add(ui::Button::new(t!("template-use-playhead")).text_size(12.0))
                    .on_hover_text(t!("template-use-playhead-tip"))
                    .clicked()
                {
                    send(shell, Shell::set_slot_cover_here);
                }
                if cover.is_some()
                    && ui
                        .add(ui::Button::ghost(t!("template-reset")).text_size(12.0))
                        .clicked()
                {
                    next = Some(slot_with(mark, |slot| slot.cover = None));
                }
            });
            if let Some(next) = next.filter(|next| *next != mark) {
                send(shell, move |shell| shell.set_template_mark(Some(next)));
            }
            note(
                ui,
                if kind == MarkKind::Sticker {
                    t!("template-slot-sticker-note")
                } else {
                    t!("template-slot-note")
                },
            );
        }
        (MarkKind::Picture | MarkKind::Sticker, _) => {
            note(ui, t!("template-mark-note"));
        }
        (MarkKind::Text, _) => {
            note(ui, t!("template-editable-note"));
        }
        (MarkKind::Sound, _) => {
            note(ui, t!("template-music-note"));
        }
    });
}

/// A slot mark's fields, to change one at a time.
struct SlotFields {
    takes: SlotTakes,
    group: u32,
    fit: SlotFit,
    muted: bool,
    cover: Option<cutlass_model::Micros>,
}

/// `mark` with `change` made to its slot fields; any other mark as it is.
fn slot_with(mark: TemplateMark, change: impl FnOnce(&mut SlotFields)) -> TemplateMark {
    let TemplateMark::Slot {
        takes,
        filled,
        group,
        fit,
        muted,
        cover,
        shape,
    } = mark
    else {
        return mark;
    };
    let mut fields = SlotFields {
        takes,
        group,
        fit,
        muted,
        cover,
    };
    change(&mut fields);
    TemplateMark::Slot {
        takes: fields.takes,
        filled,
        group: fields.group,
        fit: fields.fit,
        muted: fields.muted,
        cover: fields.cover,
        shape,
    }
}

fn takes_label(takes: SlotTakes) -> &'static str {
    match takes {
        SlotTakes::Either => t!("template-takes-either"),
        SlotTakes::Video => t!("template-takes-video"),
        SlotTakes::Photo => t!("template-takes-photo"),
        SlotTakes::Sticker => t!("template-takes-sticker"),
    }
}

fn group_label(group: u32) -> String {
    if group == 0 {
        t!("template-alone").to_owned()
    } else {
        t!("template-group", number = group)
    }
}

/// The home screen's tabs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum HomeTab {
    #[default]
    Projects,
    Templates,
    /// Deleted projects.
    Trash,
}

/// What the window keeps for templates between frames.
#[derive(Default)]
pub(crate) struct TemplateView {
    pub(super) tab: HomeTab,
    /// The Save as template sheet, while it is up.
    pub(super) save: Option<SaveSheet>,
    /// The file picker that is up: which template clip, and which slot of
    /// it, or its music, the picked file is for.
    pub(super) pending: Option<TemplateAsk>,
    listed: Vec<ListedTemplate>,
    listed_at: Option<Instant>,
    /// What the folder held when `listed` was read.
    listed_stamp: Option<String>,
    /// The template whose package file the save picker is asking for.
    pub(super) exporting: Option<PathBuf>,
    /// A file picker the Templates tab asked for this frame.
    asks: Option<FileAsk>,
}

/// A file picker the Templates tab wants opened.
#[derive(Clone, Debug, PartialEq, Eq)]
enum FileAsk {
    /// Where to write this template's package, named for it.
    Export { template: PathBuf, name: String },
    /// A package file to add.
    Install,
}

pub(super) struct SaveSheet {
    name: String,
    category: String,
    rules: cutlass_model::TemplateRules,
    /// Whether every slot's new media plays its sound: `None` keeps each
    /// slot as it is marked.
    sound: Option<bool>,
    /// The playhead when the sheet came up, and whether the card shows the
    /// frame there instead of the first.
    playhead: cutlass_model::Micros,
    cover_here: bool,
}

impl TemplateView {
    /// The user's templates under `projects`' sibling folder, read again
    /// only when a look, once a second, finds one added, removed or saved.
    pub(super) fn listed(&mut self, projects: &Path) -> &[ListedTemplate] {
        if self
            .listed_at
            .is_none_or(|at| at.elapsed() >= TEMPLATES_CHECK)
        {
            let root = templates_root(projects);
            let stamp = Some(folder_stamp(&root));
            if self.listed_stamp != stamp {
                self.listed = Shell::list_templates(&root);
                self.listed_stamp = stamp;
            }
            self.listed_at = Some(Instant::now());
        }
        &self.listed
    }

    /// Read the folder again on the next frame.
    pub(super) fn refresh(&mut self) {
        self.listed_at = None;
        self.listed_stamp = None;
    }

    pub(super) fn open_save(&mut self, shell: &Shell) {
        self.save = Some(SaveSheet {
            name: shell
                .draft()
                .map(|draft| draft.name.clone())
                .unwrap_or_default(),
            category: String::new(),
            rules: cutlass_model::TemplateRules::default(),
            sound: None,
            playhead: shell.playhead(),
            cover_here: shell.playhead().0 > 0,
        });
    }
}

/// Each template under `root` with when its draft and its template file
/// were saved, to notice a change without reading them.
fn folder_stamp(root: &Path) -> String {
    let stamp = |time: Option<std::time::SystemTime>| {
        time.and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |since| since.as_nanos())
    };
    let mut lines: Vec<String> = std::fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| {
            let path = entry.path();
            let draft = stamp(cutlass_store::saved_at(&path));
            let info = std::fs::metadata(path.join(cutlass_store::TEMPLATE_FILE));
            let info = stamp(info.and_then(|info| info.modified()).ok());
            format!("{}:{draft}:{info}", path.display())
        })
        .collect();
    lines.sort();
    format!("{}\n{}", root.display(), lines.join("\n"))
}

/// Where the user's templates live: beside the projects folder.
pub(super) fn templates_root(projects: &Path) -> PathBuf {
    // i18n: not shown: the folder's name on the disk.
    projects.with_file_name("Templates")
}

/// How often the Templates tab looks at the folder again.
const TEMPLATES_CHECK: Duration = Duration::from_secs(1);

/// The tabs over the home screen's body.
pub(super) fn home_tabs(ui: &mut Ui, view: &mut TemplateView) {
    ui::Segmented::show(ui, |ui| {
        for (tab, name) in [
            (HomeTab::Projects, t!("home-tab-projects")),
            (HomeTab::Templates, t!("home-tab-templates")),
            (HomeTab::Trash, t!("home-tab-trash")),
        ] {
            if ui.add(ui::Choice::new(view.tab == tab, name)).clicked() {
                view.tab = tab;
                view.listed_at = None;
            }
        }
    });
    ui.add_space(20.0);
}

/// The Templates tab: the user's templates as cards. A click starts a new
/// project that holds the template as one clip, and opens it.
pub(super) fn templates_page(
    shell: &mut Shell,
    ui: &mut Ui,
    view: &mut TemplateView,
    projects: &Path,
) -> bool {
    view.listed(projects);
    if ui.add(ui::Button::new(t!("template-add-file"))).clicked() {
        view.asks = Some(FileAsk::Install);
    }
    ui.add_space(16.0);
    if view.listed.is_empty() {
        ui.label(
            RichText::new(t!("template-none"))
                .size(tokens::TYPE_SIZE)
                .color(tokens::MUTED),
        );
        return false;
    }
    let mut chosen = None;
    let mut asks = None;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(16.0, 16.0);
        for template in &view.listed {
            let meta = template_meta(template);
            let moving = Shell::template_preview(&template.path);
            let card = super::card(ui, shell, &template.path, &template.name, &meta, &moving);
            if card.clicked() {
                chosen = Some(template.path.clone());
            }
            card.context_menu(|ui| {
                if ui.button(t!("menu-export")).clicked() {
                    asks = Some(FileAsk::Export {
                        template: template.path.clone(),
                        name: template.name.clone(),
                    });
                    ui.close();
                }
            });
        }
    });
    if asks.is_some() {
        view.asks = asks;
    }
    let Some(template) = chosen else {
        return false;
    };
    match shell.use_template(&template, projects) {
        Ok(()) => true,
        Err(error) => {
            shell.notice_error(&error);
            false
        }
    }
}

/// Open the picker the Templates tab asked for, if any.
pub(super) fn ask_template_files(
    view: &mut TemplateView,
    dialogs: &mut crate::dialogs::Dialogs,
    parent: Option<&eframe::Frame>,
) {
    match view.asks.take() {
        Some(FileAsk::Export { template, name }) => {
            view.exporting = Some(template);
            dialogs.export_template(parent, &name);
        }
        Some(FileAsk::Install) => dialogs.install_template(parent),
        None => {}
    }
}

/// "9:16 · 15.0 s · 3 clips · video, text".
pub(super) fn template_meta(template: &ListedTemplate) -> String {
    let shape = shape_label(template.width, template.height);
    let seconds = decimal(seconds_of(template.duration.0), 1);
    let kinds = kinds_label(&template.summary);
    if kinds.is_empty() {
        t!(
            "template-meta",
            shape = shape,
            seconds = seconds,
            count = template.slots
        )
    } else {
        t!(
            "template-meta-kinds",
            shape = shape,
            seconds = seconds,
            count = template.slots,
            kinds = kinds
        )
    }
}

/// "video, text": the kinds a template asks for, in the app's language.
fn kinds_label(summary: &cutlass_store::TemplateSummary) -> String {
    [
        (summary.videos > 0, t!("template-kind-video")),
        (summary.photos > 0, t!("template-kind-photo")),
        (summary.stickers > 0, t!("template-kind-sticker")),
        (summary.texts > 0, t!("template-kind-text")),
        (summary.music, t!("template-kind-music")),
    ]
    .into_iter()
    .filter_map(|(on, word)| on.then_some(word))
    .collect::<Vec<_>>()
    .join(", ")
}

/// "Asks for 3 clips · video, text. The rest stays as you made it."
fn asks_line(places: usize, summary: &cutlass_store::TemplateSummary) -> String {
    let kinds = kinds_label(summary);
    if kinds.is_empty() {
        t!("template-asks", count = places)
    } else {
        t!("template-asks-kinds", count = places, kinds = kinds)
    }
}

fn shape_label(width: i32, height: i32) -> String {
    if width <= 0 || height <= 0 {
        return "?".to_owned();
    }
    let gcd = |mut a: i32, mut b: i32| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let common = gcd(width, height);
    format!("{}:{}", width / common, height / common)
}

/// The Save as template sheet.
pub(super) fn save_sheet(shell: &mut Shell, ui: &mut Ui, view: &mut TemplateView, projects: &Path) {
    let Some(sheet) = view.save.as_mut() else {
        return;
    };
    if shell.draft().is_none() {
        view.save = None;
        return;
    }
    let slots = shell.template_slots().len();
    let summary = shell.template_summary();
    let places = cutlass_model::template_places(&shell.template_slots()).len();
    let title = t!("template-save-title");
    let ((), end) = widgets::sheet(ui, title, 480.0, t!("template-save"), |ui| {
        widgets::form_section(ui, t!("template-heading"));
        widgets::form_row(ui, t!("template-name"), |ui| {
            widgets::text_box(ui, t!("template-name"), &mut sheet.name);
        });
        widgets::form_row(ui, t!("template-category"), |ui| {
            widgets::text_box(ui, t!("template-category"), &mut sheet.category);
        });
        ui.add_space(8.0);
        let line = match slots {
            0 => t!("template-save-none").to_owned(),
            _ => asks_line(places, &summary),
        };
        ui.label(
            RichText::new(line)
                .size(tokens::TYPE_SIZE)
                .color(tokens::MUTED),
        );
        if sheet.playhead.0 > 0 {
            ui.add_space(8.0);
            ui::switch_row(
                ui,
                &t!(
                    "template-card-playhead",
                    seconds = decimal(seconds_of(sheet.playhead.0), 1)
                ),
                &mut sheet.cover_here,
            );
        }
        widgets::form_section(ui, t!("template-people"));
        let rules = &mut sheet.rules;
        ui::switch_row(ui, t!("template-flexible"), &mut rules.flexible);
        let mut sound = sheet.sound.unwrap_or(true);
        if ui::switch_row(ui, t!("template-own-sound"), &mut sound).changed() {
            sheet.sound = Some(sound);
        }
        ui::switch_row(ui, t!("template-freezes-follow"), &mut rules.freezes_follow);
        ui::switch_row(ui, t!("template-tracks-follow"), &mut rules.tracks_follow);
    });
    match end {
        SheetEnd::Open => {}
        SheetEnd::Cancel => view.save = None,
        SheetEnd::Confirm => {
            let name = sheet.name.clone();
            let save = cutlass_store::TemplateSave {
                name: name.clone(),
                category: sheet.category.clone(),
                rules: sheet.rules,
                sound: sheet.sound,
                cover: if sheet.cover_here {
                    sheet.playhead
                } else {
                    cutlass_model::Micros(0)
                },
            };
            match shell.save_as_template_with(&templates_root(projects), &save) {
                Ok(_) => {
                    shell.set_notice(t!("template-saved", name = name.trim()));
                    view.save = None;
                    view.listed_at = None;
                }
                Err(error) => shell.notice_error(&error),
            }
        }
    }
}

/// The picked file for a template clip: fill the slot, or swap the music.
pub(super) fn picked(shell: &mut Shell, view: &mut TemplateView, path: &Path) {
    let Some(ask) = view.pending.take() else {
        return;
    };
    let done = match &ask.slot {
        Some(slot) => shell.fill_template_slot(&ask.clip, slot, path),
        None => shell.set_template_music(&ask.clip, path),
    };
    if let Err(error) = done {
        shell.notice_error(&error);
    }
}

/// A slot's tile in the strip.
const TILE: f32 = 52.0;
const STRIP_PAD: f32 = 6.0;
const STRIP_GAP: f32 = 4.0;

/// "3.0s".
fn length_label(micros: i64) -> String {
    t!("template-length", seconds = decimal(seconds_of(micros), 1))
}

/// A time in seconds, for a message to show with one decimal.
#[allow(clippy::cast_precision_loss)]
fn seconds_of(micros: i64) -> f64 {
    micros as f64 / 1_000_000.0
}

/// The strip of a template clip's slots, sitting over the clip like a
/// popup: one tile per slot with its picture and length, and a replace
/// mark on the ones still holding their sample. A click on a tile asks
/// for a file to put there; Hide puts the strip away.
pub(super) fn slot_strip(shell: &mut Shell, ui: &Ui, template: &TemplateClip, clip: Rect) {
    if template.slots.is_empty() {
        return;
    }
    let screen = ui.ctx().content_rect();
    // Over the clip, growing upward; under it when there is no room above.
    let above = clip.top() - (TILE + STRIP_PAD * 2.0) - 6.0 >= screen.top();
    let (pivot, y) = if above {
        (Align2::LEFT_BOTTOM, clip.top() - 6.0)
    } else {
        (Align2::LEFT_TOP, clip.bottom() + 6.0)
    };
    let left = clip.left().max(screen.left() + 8.0);
    let room = (screen.right() - left - 16.0).max(TILE * 3.0);
    let mut hide = false;
    let mut ask = None;
    egui::Area::new(egui::Id::unique((
        "template strip",
        template.segment_id.as_str(),
    )))
    .order(egui::Order::Foreground)
    .pivot(pivot)
    .fixed_pos(Pos2::new(left, y))
    .show(ui.ctx(), |ui| {
        egui::Frame::new()
            .fill(tokens::MENU)
            .corner_radius(CornerRadius::same(8))
            .inner_margin(egui::Margin::same(STRIP_PAD as i8))
            .shadow(egui::Shadow {
                offset: [0, 4],
                blur: 16,
                spread: 0,
                color: Color32::from_black_alpha(110),
            })
            .show(ui, |ui| {
                ui.set_max_width(room);
                // Many slots wrap onto more rows.
                // The slots stand in the order they play in.
                let slots = |ui: &mut Ui| {
                    ui.spacing_mut().item_spacing = Vec2::splat(STRIP_GAP);
                    if ui
                        .add(
                            ui::Button::ghost(t!("template-strip-hide"))
                                .text_size(11.0)
                                .min_size(Vec2::new(0.0, TILE)),
                        )
                        .clicked()
                    {
                        hide = true;
                    }
                    for (index, slot) in template.slots.iter().enumerate() {
                        if slot_tile(shell, ui, index, slot) {
                            ask = Some(slot.slot.segment_id.clone());
                        }
                    }
                };
                crate::direction::island_here(ui, |ui| ui.horizontal_wrapped(slots));
            });
    });
    if hide {
        shell.hide_template_strip(&template.segment_id);
    }
    if let Some(slot) = ask {
        shell.ask_template_file(TemplateAsk {
            clip: template.segment_id.clone(),
            slot: Some(slot),
        });
    }
}

/// One slot's tile; true when it was clicked.
fn slot_tile(shell: &mut Shell, ui: &mut Ui, index: usize, slot: &SlotView) -> bool {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(TILE), Sense::click());
    widgets::named(&response, &t!("template-tile-name", number = index + 1));
    let painter = ui.painter().with_clip_rect(rect);
    let round = CornerRadius::same(5);
    painter.rect_filled(rect, round, tokens::FIELD);
    let poster = slot
        .file
        .as_deref()
        .and_then(|file| shell.file_frame(file, slot.poster_at))
        .and_then(|(key, thumb)| Some((key, thumb?)));
    if let Some((key, thumb)) = poster {
        let texture = super::with_film_textures(ui.ctx(), |textures| {
            super::film_texture(ui.ctx(), textures, key, &thumb)
        });
        // The middle of the picture, covering the square.
        #[allow(clippy::cast_precision_loss)]
        let (width, height) = (thumb.width.max(1) as f32, thumb.height.max(1) as f32);
        let (u, v) = if width > height {
            ((1.0 - height / width) / 2.0, 0.0)
        } else {
            (0.0, (1.0 - width / height) / 2.0)
        };
        let uv = Rect::from_min_max(Pos2::new(u, v), Pos2::new(1.0 - u, 1.0 - v));
        painter.add(
            egui::epaint::RectShape::filled(rect, round, Color32::WHITE).with_texture(texture, uv),
        );
    }
    if !slot.slot.filled {
        // Still the sample: dimmed, with the replace mark over it.
        painter.rect_filled(rect, round, Color32::from_black_alpha(120));
        let mark = Rect::from_center_size(rect.center(), Vec2::splat(18.0));
        let _ = icons::paint(&painter, mark, "replace", Color32::WHITE);
    }
    let plate = Rect::from_min_max(Pos2::new(rect.left(), rect.bottom() - 15.0), rect.max);
    painter.rect_filled(plate, CornerRadius::ZERO, Color32::from_black_alpha(140));
    painter.text(
        plate.left_center() + Vec2::new(4.0, 0.0),
        Align2::LEFT_CENTER,
        length_label(slot.slot.length.0),
        FontId::proportional(10.0),
        Color32::WHITE,
    );
    if slot.slots > 1 {
        // A group: how many clips this one pick fills.
        painter.text(
            plate.right_center() - Vec2::new(4.0, 0.0),
            Align2::RIGHT_CENTER,
            format!("×{}", slot.slots),
            FontId::proportional(10.0),
            Color32::WHITE,
        );
    }
    if response.hovered() {
        painter.rect_stroke(
            rect,
            round,
            egui::Stroke::new(1.5, tokens::SELECTED),
            egui::StrokeKind::Inside,
        );
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    response.on_hover_text(tile_tip(index + 1, slot)).clicked()
}

/// A tile's tip: which clip it is, what it takes, and for a group how
/// many clips the one pick fills.
fn tile_tip(number: usize, slot: &SlotView) -> String {
    let seconds = decimal(seconds_of(slot.slot.needs.0), 1);
    let count = slot.slots;
    match (slot.slot.takes, count > 1) {
        (SlotTakes::Video, false) => {
            t!("template-tile-video", number = number, seconds = seconds)
        }
        (SlotTakes::Video, true) => t!(
            "template-tile-video-group",
            number = number,
            seconds = seconds,
            count = count
        ),
        (SlotTakes::Photo, false) => t!("template-tile-photo", number = number),
        (SlotTakes::Photo, true) => {
            t!("template-tile-photo-group", number = number, count = count)
        }
        (SlotTakes::Either, false) => {
            t!("template-tile-either", number = number, seconds = seconds)
        }
        (SlotTakes::Either, true) => t!(
            "template-tile-either-group",
            number = number,
            seconds = seconds,
            count = count
        ),
        (SlotTakes::Sticker, false) => t!("template-tile-sticker", number = number),
        (SlotTakes::Sticker, true) => {
            t!(
                "template-tile-sticker-group",
                number = number,
                count = count
            )
        }
    }
}

/// What a slot takes, as the tip of its Replace button says it.
fn replace_tip(slot: &cutlass_model::TemplateSlot) -> String {
    let seconds = decimal(seconds_of(slot.needs.0), 1);
    match slot.takes {
        SlotTakes::Video => t!("template-replace-video", seconds = seconds),
        SlotTakes::Photo => t!("template-replace-photo").to_owned(),
        SlotTakes::Either => t!("template-replace-either", seconds = seconds),
        SlotTakes::Sticker => t!("template-replace-sticker").to_owned(),
    }
}

/// The template clip's panel: its clips to replace, each with its
/// framing and sound once filled, how loud it and its music play, and a
/// box for each text the author left editable.
pub(super) fn template_panel(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
    template: &TemplateClip,
) {
    let heading = t!("template-heading");
    if section(ui, state, "template-clips", heading, None, false).open {
        body(ui, |ui| {
            label_row(ui, t!("inspector-name"), |ui| {
                ui.label(
                    RichText::new(&template.name)
                        .size(tokens::TYPE_SIZE)
                        .color(tokens::TEXT),
                );
            });
            let left = match (template.slots.len(), template.unfilled) {
                (0, _) => t!("template-no-slots").to_owned(),
                (_, 0) => t!("template-all-replaced").to_owned(),
                (_, left) => t!("template-left", count = left),
            };
            note(ui, &left);
            if !template.slots.is_empty()
                && !shell.template_strip_shown(&template.segment_id)
                && ui
                    .add(ui::Button::new(t!("template-strip-show")).text_size(12.0))
                    .clicked()
            {
                shell.show_template_strip();
            }
            // Drawn ahead, the preview plays one file for the clip.
            if shell.precompiled_selected() {
                note(ui, t!("template-preprocessed"));
            } else if ui
                .add(ui::Button::new(t!("template-preprocess")).text_size(12.0))
                .on_hover_text(t!("template-preprocess-tip"))
                .clicked()
            {
                send(shell, Shell::precompile_selected);
            }
        });
    }
    if !template.slots.is_empty()
        && section(
            ui,
            state,
            "template-places",
            t!("template-places"),
            None,
            false,
        )
        .open
    {
        body(ui, |ui| {
            for (index, place) in template.slots.iter().enumerate() {
                place_rows(shell, ui, state, template, index, place);
            }
        });
    }
    let volume = t!("template-volume");
    if section(ui, state, "template-volume", volume, None, false).open {
        body(ui, |ui| {
            let shown = |value: f64| format!("{value:.1}dB");
            let db = (volume_db(inspection.volume) * 10.0).round() / 10.0;
            let whole = t!("template-volume-whole");
            if let Some(value) = slider(ui, state, "volume", whole, db, SILENT_DB..=12.0, shown) {
                send(shell, |shell| shell.set_volume_db(value));
            }
            if let Some((_, volume)) = template.music {
                let db = (volume_db(volume) * 10.0).round() / 10.0;
                let moved = slider(
                    ui,
                    state,
                    "template-music",
                    t!("template-volume-music"),
                    db,
                    SILENT_DB..=12.0,
                    shown,
                );
                // The music is inside the template, so each change stores
                // the inside again: sent once, when the pointer lets go.
                if let Some(value) = moved {
                    state
                        .fields
                        .insert(MUSIC_HELD.to_owned(), value.to_string());
                }
                let held = ui.input(|input| input.pointer.any_down());
                if !held
                    && let Some(value) = state
                        .fields
                        .remove(MUSIC_HELD)
                        .and_then(|value| value.parse::<f64>().ok())
                {
                    let clip = template.segment_id.clone();
                    send(shell, move |shell| {
                        shell.set_template_music_volume(&clip, gain_of_db(value))
                    });
                }
                if ui
                    .add(ui::Button::new(t!("template-replace-music")).text_size(12.0))
                    .clicked()
                {
                    shell.ask_template_file(TemplateAsk {
                        clip: template.segment_id.clone(),
                        slot: None,
                    });
                }
            }
        });
    }
    if template.texts.is_empty() {
        return;
    }
    if section(ui, state, "template-text", t!("template-text"), None, false).open {
        body(ui, |ui| {
            for (index, text) in template.texts.iter().enumerate() {
                let name = t!("template-text-number", number = index + 1);
                ui.label(
                    RichText::new(&name)
                        .size(tokens::TYPE_SIZE - 1.0)
                        .color(tokens::MUTED),
                );
                // i18n: not shown: what the typed text is kept under.
                let key = format!("template-text {}", text.segment_id.as_str());
                let typed = state.fields.entry(key).or_default();
                let response = ui::Field::multiline(typed, 2)
                    .id_salt(("template-text", text.segment_id.as_str()))
                    .name(name)
                    .show(ui)
                    .response;
                if super::commits(ui, &response) && *typed != text.words {
                    let (clip, id, words) = (
                        template.segment_id.clone(),
                        text.segment_id.clone(),
                        typed.clone(),
                    );
                    send(shell, move |shell| {
                        shell.set_template_text(&clip, &id, &words)
                    });
                } else if !response.has_focus() {
                    text.words.clone_into(typed);
                }
                ui.add_space(6.0);
            }
        });
    }
}

/// One place's rows in the Clips section: its name and what it takes, a
/// button to replace it (a sticker slot also offers the shelf), its sound
/// switch, and sliders that move what its box shows.
fn place_rows(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    template: &TemplateClip,
    index: usize,
    place: &SlotView,
) {
    let clip = template.segment_id.clone();
    let slot = place.slot.segment_id.clone();
    let (number, count) = (index + 1, place.slots);
    let title = match (count > 1, place.slot.filled) {
        (false, true) => t!("template-place", number = number),
        (false, false) => t!("template-place-sample", number = number),
        (true, true) => t!("template-place-group", number = number, count = count),
        (true, false) => t!(
            "template-place-group-sample",
            number = number,
            count = count
        ),
    };
    ui.label(
        RichText::new(title)
            .size(tokens::TYPE_SIZE - 1.0)
            .color(tokens::MUTED),
    );
    ui.horizontal(|ui| {
        if ui
            .add(ui::Button::new(t!("template-replace")).text_size(12.0))
            .on_hover_text(replace_tip(&place.slot))
            .clicked()
        {
            shell.ask_template_file(TemplateAsk {
                clip: clip.clone(),
                slot: Some(slot.clone()),
            });
        }
        if place.slot.takes == SlotTakes::Sticker {
            sticker_menu(shell, ui, &clip, &slot);
        }
        if template.flexible {
            if ui
                .add(ui::Button::new(t!("template-add-after")).text_size(12.0))
                .on_hover_text(t!("template-add-after-tip"))
                .clicked()
            {
                let (clip, slot) = (clip.clone(), slot.clone());
                send(shell, move |shell| shell.add_template_place(&clip, &slot));
            }
            if template.slots.len() > 1
                && ui
                    .add(ui::Button::new(t!("template-remove")).text_size(12.0))
                    .on_hover_text(t!("template-remove-tip"))
                    .clicked()
            {
                let (clip, slot) = (clip.clone(), slot.clone());
                send(shell, move |shell| {
                    shell.remove_template_place(&clip, &slot)
                });
            }
        }
    });
    if let Some(on) = place.sound {
        let response = super::inspector::switch_row(ui, t!("template-sound"), on, true);
        if response.clicked() {
            let (clip, slot) = (clip.clone(), slot.clone());
            send(shell, move |shell| shell.set_slot_sound(&clip, &slot, !on));
        }
    }
    if let Some(framing) = place.framing {
        for (axis, name, room, value) in [
            (0, t!("template-across"), framing.room.0, framing.at.0),
            (1, t!("template-down"), framing.room.1, framing.at.1),
        ] {
            if !room {
                continue;
            }
            // i18n: not shown: what the dragged value is kept under.
            let key = format!("template-frame {} {axis}", slot.as_str());
            let shown = |value: f64| format!("{:.0}%", value * 100.0);
            let moved = slider(ui, state, &key, name, value * 100.0, 0.0..=100.0, shown);
            if let Some(value) = moved {
                let at = if axis == 0 {
                    (value / 100.0, framing.at.1)
                } else {
                    (framing.at.0, value / 100.0)
                };
                let (clip, slot) = (clip.clone(), slot.clone());
                send(shell, move |shell| shell.set_slot_framing(&clip, &slot, at));
            }
        }
    }
    ui.add_space(6.0);
}

/// The shelf's stickers in a menu: a pick fills the sticker slot.
fn sticker_menu(
    shell: &mut Shell,
    ui: &mut Ui,
    clip: &cutlass_model::SegmentId,
    slot: &cutlass_model::SegmentId,
) {
    let mut picked = None;
    ui.menu_button(RichText::new(t!("template-sticker")).size(12.0), |ui| {
        ui.set_max_height(320.0);
        egui::ScrollArea::vertical().show(ui, |ui| {
            for sticker in cutlass_stickers::stickers() {
                if ui
                    .add(ui::Choice::new(false, sticker.name).wide())
                    .clicked()
                {
                    picked = Some(sticker.id);
                    ui.close();
                }
            }
        });
    });
    if let Some(id) = picked {
        let (clip, slot) = (clip.clone(), slot.clone());
        send(shell, move |shell| {
            shell.fill_template_slot_sticker(&clip, &slot, id)
        });
    }
}

/// Where the music slider's value waits while the pointer holds it.
// i18n: not shown: what the dragged value is kept under.
const MUSIC_HELD: &str = "template-music held";

#[cfg(test)]
mod tests {
    use std::path::Path;

    use cutlass_model::{
        Draft, MaterialVideo, MetaType, Micros, Segment, SlotTakes, TemplateMark, TimeRange,
    };
    use cutlass_settings::Settings;
    use egui::{Pos2, Rect, Vec2};

    use super::{HomeTab, shape_label, templates_root};
    use crate::dialogs::Picker;
    use crate::shell::Shell;
    use crate::shell::TemplateAsk;
    use crate::view::{ViewState, run_menu, show};

    /// A project with one photo slot under `root/Projects`, open in a shell.
    fn slotted(root: &Path) -> Shell {
        let project = root.join("Projects").join("Trip");
        let mut draft = Draft::empty("trip");
        draft.name = "Trip".to_owned();
        draft.duration = Micros(1_000_000);
        let mut photo = MaterialVideo::new("p");
        photo.kind = MetaType::Photo.as_str().to_owned();
        draft.materials.videos.push(photo);
        let mut segment = Segment::new("a", "p", TimeRange::new(0, 1_000_000));
        segment.template_mark = Some(TemplateMark::slot(SlotTakes::Either));
        draft.tracks[0].segments.push(segment);
        cutlass_store::Folder::new(draft).save(&project).unwrap();
        let (decoders, encoders) = crate::register_codecs();
        let mut shell = Shell::new(decoders, encoders, Settings::default());
        shell.open_folder(&project).unwrap();
        shell
    }

    struct Temp {
        path: std::path::PathBuf,
    }

    impl Temp {
        fn new() -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "cutlass-desktop-template-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn frame(ctx: &egui::Context, shell: &mut Shell, view: &mut ViewState) {
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0))),
                ..Default::default()
            },
            |ui| show(shell, ui, view, None),
        );
        output.textures_delta.clear();
    }

    #[test]
    fn save_as_template_opens_its_sheet_named_after_the_project() {
        let temp = Temp::new();
        let mut shell = slotted(&temp.path);
        let mut view = ViewState::new();
        view.projects_root = Some(temp.path.join("Projects"));
        run_menu(&mut shell, &mut view, None, crate::menubar::SAVE_TEMPLATE);
        assert_eq!(
            view.template.save.as_ref().map(|sheet| sheet.name.as_str()),
            Some("Trip")
        );
        let ctx = egui::Context::default();
        frame(&ctx, &mut shell, &mut view);
        assert!(
            view.template.save.is_some(),
            "the sheet stays up until answered"
        );
    }

    #[test]
    fn a_saved_template_shows_on_the_tab_and_a_picked_file_fills_its_clip() {
        let temp = Temp::new();
        let mut shell = slotted(&temp.path);
        let projects = temp.path.join("Projects");
        shell
            .save_as_template(&templates_root(&projects), "Beach", "")
            .unwrap();
        shell.close_project().unwrap();
        let mut view = ViewState::new();
        view.projects_root = Some(projects);
        view.template.tab = HomeTab::Templates;
        let ctx = egui::Context::default();
        frame(&ctx, &mut shell, &mut view);
        assert_eq!(view.template.listed.len(), 1);
        assert_eq!(view.template.listed[0].name, "Beach");

        // A look a second later reads nothing again until one is saved.
        view.template.listed[0].name = "Kept".to_owned();
        view.template.listed_at = None;
        frame(&ctx, &mut shell, &mut view);
        assert_eq!(view.template.listed[0].name, "Kept");
        let info = view.template.listed[0]
            .path
            .join(cutlass_store::TEMPLATE_FILE);
        let later = std::time::SystemTime::now() + super::Duration::from_secs(5);
        let info = std::fs::File::options().write(true).open(info).unwrap();
        info.set_modified(later).unwrap();
        view.template.listed_at = None;
        frame(&ctx, &mut shell, &mut view);
        assert_eq!(view.template.listed[0].name, "Beach");

        // Using it opens a project that holds the template as one clip,
        // picked, with its strip and its panel drawn.
        let template = view.template.listed[0].path.clone();
        shell
            .use_template(&template, view.projects_root.as_ref().unwrap())
            .unwrap();
        let clip = shell.selected().cloned().unwrap();
        frame(&ctx, &mut shell, &mut view);
        frame(&ctx, &mut shell, &mut view);
        assert!(shell.template_strip_shown(&clip));
        let shown = shell.template_clip(&clip).unwrap();
        assert_eq!(shown.unfilled, 1);

        // A tile asks for a file; the picked one goes in that slot.
        view.template.pending = Some(TemplateAsk {
            clip: clip.clone(),
            slot: Some(shown.slots[0].slot.segment_id.clone()),
        });
        let picture = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        view.dialogs
            .finish_for_test(Picker::TemplateMedia(Some(0)), Some(picture));
        frame(&ctx, &mut shell, &mut view);
        frame(&ctx, &mut shell, &mut view);
        assert!(view.template.pending.is_none());
        let shown = shell.template_clip(&clip).unwrap();
        assert_eq!(shown.unfilled, 0);
        assert_eq!(
            shell.template_badge(&clip).as_deref(),
            Some("All clips replaced")
        );
    }

    #[test]
    fn the_templates_shelf_lists_saved_templates_as_cards() {
        let temp = Temp::new();
        let mut shell = slotted(&temp.path);
        let projects = temp.path.join("Projects");
        let template = shell
            .save_as_template(&templates_root(&projects), "Beach", "")
            .unwrap();
        let mut view = ViewState::new();
        view.projects_root = Some(projects.clone());
        let listed = view.template.listed(&projects).to_vec();
        assert_eq!(listed.len(), 1);
        assert_eq!(
            super::template_meta(&listed[0]),
            "16:9 · 1.0 s · 1 clip · photo"
        );
        let card = crate::shell::template_card_id(&template);
        assert!(card.starts_with(cutlass_editor::TEMPLATE_CARD_PREFIX));
        shell.add_template(&card).unwrap();
        let clip = shell.selected().cloned().unwrap();
        assert!(shell.template_clip(&clip).is_some());
    }

    #[test]
    fn a_canvas_shape_reads_as_its_ratio() {
        assert_eq!(shape_label(1080, 1920), "9:16");
        assert_eq!(shape_label(1920, 1080), "16:9");
        assert_eq!(shape_label(1000, 1000), "1:1");
        assert_eq!(shape_label(0, 1080), "?");
    }

    #[test]
    fn templates_live_beside_the_projects() {
        assert_eq!(
            templates_root(Path::new("/data/Cutlass/Projects")),
            Path::new("/data/Cutlass/Templates")
        );
    }

    /// The template clip as the real renderer draws it: the badge on the
    /// clip, the strip of slots over it and the template's panel. Run by
    /// hand with `--ignored`; with `CUTLASS_RENDER_DIR` set the window
    /// pictures are kept there.
    /// Draw `shell` and `view` with the real renderer, and keep the picture
    /// as `name` under `CUTLASS_RENDER_DIR` when it is set.
    fn drawn(
        shell: Shell,
        view: ViewState,
        name: &str,
    ) -> egui_kittest::Harness<'static, (Shell, ViewState)> {
        let mut harness = egui_kittest::Harness::builder()
            .with_size(Vec2::new(1600.0, 1000.0))
            .wgpu()
            .build_ui_state(
                |ui, (shell, view): &mut (Shell, ViewState)| show(shell, ui, view, None),
                (shell, view),
            );
        for _ in 0..30 {
            harness.run_steps(4);
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let image = loop {
            match harness.render() {
                Ok(image) => break image,
                Err(error)
                    if error.contains("timed out") && std::time::Instant::now() < deadline => {}
                Err(error) => panic!("the renderer draws the window: {error:?}"),
            }
        };
        if let Some(dir) = std::env::var_os("CUTLASS_RENDER_DIR").map(std::path::PathBuf::from) {
            std::fs::create_dir_all(&dir).unwrap();
            image.save(dir.join(name)).unwrap();
        }
        harness
    }

    #[test]
    #[ignore = "draws the window with the real renderer"]
    fn a_flexible_template_its_save_sheet_and_its_card_draw() {
        use egui_kittest::kittest::Queryable;
        let temp = Temp::new();
        let projects = temp.path.join("Projects");
        let project = projects.join("Trip");
        let pattern = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        std::fs::create_dir_all(project.join("Resources")).unwrap();
        std::fs::copy(&pattern, project.join("Resources/pattern.png")).unwrap();
        let mut draft = Draft::empty("trip");
        draft.name = "Trip".to_owned();
        let mut photo = MaterialVideo::new("p");
        photo.kind = MetaType::Photo.as_str().to_owned();
        photo.path = "Resources/pattern.png".to_owned();
        photo.width = 64;
        photo.height = 64;
        draft.materials.videos.push(photo);
        for (index, start) in [0, 1_500_000].into_iter().enumerate() {
            let mut segment =
                Segment::new(format!("s{index}"), "p", TimeRange::new(start, 1_500_000));
            segment.source_range = Some(TimeRange::new(0, 1_500_000));
            segment.template_mark = Some(TemplateMark::slot(SlotTakes::Either));
            draft.tracks[0].segments.push(segment);
        }
        cutlass_store::Folder::new(draft).save(&project).unwrap();
        let (decoders, encoders) = crate::register_codecs();
        let mut shell = Shell::new(decoders, encoders, Settings::default());
        shell.open_folder(&project).unwrap();

        // The Save sheet with its switches.
        let mut view = ViewState::new();
        view.projects_root = Some(projects.clone());
        view.template.open_save(&shell);
        let harness = drawn(shell, view, "template-save-sheet.png");
        for label in [
            "Can add or remove clips",
            "New clips play their own sound",
            "Freeze frames follow new media",
            "Tracked stickers and text follow new media",
        ] {
            assert!(
                harness.query_all_by_label(label).next().is_some(),
                "{label}"
            );
        }
        let (mut shell, _) = harness.into_state();

        // A flexible template in use: each clip offers Add after and Remove,
        // and the panel offers Pre-process.
        let template = shell
            .save_as_template_with(
                &templates_root(&projects),
                &cutlass_store::TemplateSave {
                    name: "Two shots".to_owned(),
                    rules: cutlass_model::TemplateRules {
                        flexible: true,
                        ..cutlass_model::TemplateRules::default()
                    },
                    ..cutlass_store::TemplateSave::default()
                },
            )
            .unwrap();
        shell.use_template(&template, &projects).unwrap();
        let clip = shell.selected().cloned().unwrap();
        let first = shell.template_clip(&clip).unwrap().slots[0]
            .slot
            .segment_id
            .clone();
        shell.add_template_place(&clip, &first).unwrap();
        shell.start_thumbnails(|| {});
        let mut view = ViewState::new();
        view.projects_root = Some(projects.clone());
        let harness = drawn(shell, view, "template-flexible.png");
        assert!(harness.query_all_by_label("Pre-process").next().is_some());
        // Unfolded, the Clips section lists each clip with its buttons.
        let (shell, mut view) = harness.into_state();
        view.inspector.open.insert("template-places".to_owned());
        let harness = drawn(shell, view, "template-flexible-clips.png");
        assert_eq!(harness.query_all_by_label("Add after").count(), 3);
        assert_eq!(harness.query_all_by_label("Remove").count(), 3);

        // The gallery: the card with what it asks for, and Add from file.
        let (decoders, encoders) = crate::register_codecs();
        let home = Shell::new(decoders, encoders, Settings::default());
        let mut view = ViewState::new();
        view.projects_root = Some(projects);
        view.template.tab = HomeTab::Templates;
        let harness = drawn(home, view, "template-gallery.png");
        assert!(
            harness
                .query_all_by_label("Add from file…")
                .next()
                .is_some()
        );
        // The card's words are painted; what it says is the listing's.
        let listed = Shell::list_templates(&templates_root(&temp.path.join("Projects")));
        assert_eq!(
            super::template_meta(&listed[0]),
            "16:9 · 3.0 s · 2 clips · photo"
        );
    }

    #[test]
    #[ignore = "draws the window with the real renderer"]
    fn a_template_clip_draws_its_badge_strip_and_panel() {
        use egui_kittest::kittest::Queryable;
        let temp = Temp::new();
        let project = temp.path.join("Projects").join("Trip");
        let pattern = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/engine/fixtures/pattern.png");
        std::fs::create_dir_all(project.join("Resources")).unwrap();
        std::fs::copy(&pattern, project.join("Resources/pattern.png")).unwrap();
        let mut draft = Draft::empty("trip");
        draft.name = "Trip".to_owned();
        let mut photo = MaterialVideo::new("p");
        photo.kind = MetaType::Photo.as_str().to_owned();
        photo.path = "Resources/pattern.png".to_owned();
        photo.width = 64;
        photo.height = 64;
        draft.materials.videos.push(photo);
        draft
            .materials
            .texts
            .push(cutlass_model::MaterialText::new("words"));
        for (index, length) in [3_000_000, 800_000, 1_500_000, 2_000_000]
            .into_iter()
            .enumerate()
        {
            let start = [0, 3_000_000, 3_800_000, 5_300_000][index];
            let mut segment = Segment::new(format!("s{index}"), "p", TimeRange::new(start, length));
            segment.source_range = Some(TimeRange::new(0, length));
            segment.template_mark = Some(TemplateMark::slot(SlotTakes::Either));
            draft.tracks[0].segments.push(segment);
        }
        let mut title = Segment::new("t", "words", TimeRange::new(0, 2_000_000));
        title.template_mark = Some(TemplateMark::Text);
        let mut row = cutlass_model::Track::main("text");
        row.kind = cutlass_model::TrackType::Text;
        row.flag = cutlass_model::TrackFlag::None;
        row.segments.push(title);
        draft.tracks.push(row);
        cutlass_store::Folder::new(draft).save(&project).unwrap();
        let (decoders, encoders) = crate::register_codecs();
        let mut shell = Shell::new(decoders, encoders, Settings::default());
        shell.open_folder(&project).unwrap();
        let projects = temp.path.join("Projects");
        let template = shell
            .save_as_template(&templates_root(&projects), "Beach day", "")
            .unwrap();
        shell.use_template(&template, &projects).unwrap();
        let clip = shell.selected().cloned().unwrap();
        let slot = shell.template_clip(&clip).unwrap().slots[1]
            .slot
            .segment_id
            .clone();
        shell.fill_template_slot(&clip, &slot, &pattern).unwrap();
        let text = shell.template_clip(&clip).unwrap().texts[0]
            .segment_id
            .clone();
        shell.set_template_text(&clip, &text, "Our trip").unwrap();
        shell.start_thumbnails(|| {});
        let mut view = ViewState::new();
        view.projects_root = Some(projects);
        let mut harness = egui_kittest::Harness::builder()
            .with_size(Vec2::new(1600.0, 1000.0))
            .wgpu()
            .build_ui_state(
                |ui, (shell, view): &mut (Shell, ViewState)| show(shell, ui, view, None),
                (shell, view),
            );
        // The tiles' pictures are read off the window's thread.
        for _ in 0..20 {
            harness.run_steps(4);
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let image = loop {
            match harness.render() {
                Ok(image) => break image,
                Err(error)
                    if error.contains("timed out") && std::time::Instant::now() < deadline => {}
                Err(error) => panic!("the renderer draws the window: {error:?}"),
            }
        };
        if let Some(dir) = std::env::var_os("CUTLASS_RENDER_DIR").map(std::path::PathBuf::from) {
            std::fs::create_dir_all(&dir).unwrap();
            image.save(dir.join("template-clip.png")).unwrap();
        }
        assert!(
            harness.query_all_by_label("Hide").next().is_some(),
            "the strip is up"
        );
        assert!(
            harness.query_all_by_label("Text 1").next().is_some(),
            "the panel is up"
        );
    }
}
