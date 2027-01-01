//! The inspector's clip panels, laid out as the desktop prototype lays them
//! out: tabs, then a page switch, then sections that fold open, each with an
//! on switch. The selected clip's kind picks the panel.
//!
//! Every control that has an edit sends one request through the shell, so
//! each change is one undo step; a slider sends when the pointer lets go. A
//! control the prototype shows with no edit in Rust yet is drawn dimmed and
//! marked "Later". A clip on a locked row shows its values without edits.

use std::collections::{HashMap, HashSet};

use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Layout, Rect, RichText, Sense, Stroke, Ui, Vec2,
};

use crate::shell::{
    Inspection, KeyedSetting, LetterCase, Panel, SILENT_DB, Shell, ShellError, TextLook, volume_db,
};
use crate::{icons, tokens, ui, widgets};
use cutlass_i18n::{decimal, t};
use cutlass_model::{AnimType, Micros, SegmentId};

use super::ViewState;

/// The active tab color, and an on switch.
pub(super) const ACCENT: Color32 = tokens::ACCENT;
const PAGES: Color32 = tokens::INSET;
const PAGE_ON: Color32 = Color32::from_rgb(0x3a, 0x3a, 0x3a);
pub(super) const BOX: Color32 = tokens::RAISED;
const LABEL_WIDTH: f32 = 92.0;
pub(super) const VALUE_WIDTH: f32 = 60.0;
const PAIR_BOX: f32 = 84.0;
/// The height of a control row, and the gap under it.
pub(super) const ROW_HEIGHT: f32 = 28.0;
pub(super) const ROW_GAP: f32 = 6.0;
/// The widest and narrowest gap between the inspector's tabs.
const TAB_GAP: f32 = 18.0;
const TAB_GAP_MIN: f32 = 8.0;
use cutlass_model::TextStyleKey as Style;

/// Over a control with no edit yet.
pub(super) fn later() -> &'static str {
    t!("inspector-later")
}

/// The Captions list's search, among the fields.
// i18n: not shown: what the typed text is kept under.
const CAPTION_SEARCH: &str = "caption search";

/// The name an effect is kept by, among the fields.
// i18n: not shown: what the typed text is kept under.
const EFFECT_PRESET_NAME: &str = "effect preset name";

/// Which tab, page, and sections are open. They reset when another clip
/// is picked, as the prototype's panels do.
#[derive(Default)]
pub(super) struct InspectorState {
    clip: String,
    pub(super) tab: usize,
    pub(super) page: usize,
    pub(super) open: HashSet<String>,
    /// Typed text in a number or word field while it has focus.
    pub(super) fields: HashMap<String, String>,
    /// The words in the Captions list's fields, by caption, for the rows
    /// drawn last.
    pub(super) caption_words: HashMap<SegmentId, String>,
    /// The Captions list's rows that hold the keyboard or typing not sent
    /// yet: they are drawn wherever the list is scrolled to.
    caption_held: Vec<SegmentId>,
    /// A slider or color being dragged; it is sent when the pointer lets go.
    pub(super) live: HashMap<String, f64>,
    /// A color picked in a color row, by row key; sent when the pointer
    /// lets go.
    pub(super) colors: HashMap<String, Color32>,
    /// A tab, page, and section a menu row asked for, opened on the next
    /// frame the panel draws.
    pending: Option<Focus>,
    /// The HSL colour shown, 0 red to 7 magenta.
    pub(super) hsl_color: usize,
    /// The curve shown: RGB, red, green, blue.
    pub(super) curve_channel: usize,
    /// A curve point being dragged, and the points as they are now.
    pub(super) curve_drag: Option<(usize, Vec<(f32, f32)>)>,
    /// A speed curve point being dragged, and the points as they are now.
    pub(super) speed_drag: Option<(usize, Vec<(f64, f64)>)>,
    /// The chip picked in each row of chips on a page, by row.
    pub(super) chips: HashMap<&'static str, usize>,
    /// The LUT file picker was asked for; the view opens it.
    pub(super) wants_lut: bool,
    /// Ask for a font file to add.
    pub(super) wants_font: bool,
    /// The pictures drawn for the Presets, Bubble and Effects tiles, by
    /// item id. They outlast a pick of another clip.
    pub(super) tiles: HashMap<String, egui::TextureHandle>,
    /// The pose part the Graphs row eases.
    ease_part: Option<KeyedSetting>,
    pub(super) curves: super::curves::Editor,
    /// The letters selected in a title's text box, as a first character
    /// and the one after the last, while the box has the keyboard and
    /// through a click on the Pattern row, which then styles them alone.
    pub(super) text_selection: Option<(usize, usize)>,
    /// The text box, to give the keyboard and the selection back to.
    words_box: Option<egui::Id>,
    /// Where the Pattern row was drawn last.
    pattern_rect: Option<Rect>,
    /// Where the Color row was drawn last while letters were selected; a
    /// click on it keeps them selected, as one on the Pattern row does.
    color_rect: Option<Rect>,
}

/// Where a clip menu row sends the inspector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Focus {
    pub(super) tab: usize,
    pub(super) page: usize,
    pub(super) section: Option<&'static str>,
}

impl InspectorState {
    pub(super) fn cancel_curves(&mut self, shell: &mut Shell) {
        self.speed_drag = None;
        self.curves.cancel(shell);
    }

    /// Open `focus` the next time the panel draws, after any reset for a
    /// newly picked clip.
    pub(super) fn focus(&mut self, focus: Focus) {
        self.pending = Some(focus);
    }
}

/// The tabs each kind of clip has, across the inspector's header.
pub(super) fn tab_labels(panel: Panel) -> Vec<&'static str> {
    let speed = t!("inspector-tab-speed");
    let animation = t!("inspector-tab-animation");
    let adjust = t!("inspector-tab-adjust");
    let tracking = t!("inspector-tab-tracking");
    let text = t!("inspector-tab-text");
    let speech = t!("inspector-tab-speech");
    match panel {
        // AI stylize, a generative tab, waits for the next version.
        Panel::Main { .. } => vec![
            t!("inspector-tab-video"),
            t!("inspector-tab-audio"),
            speed,
            animation,
            adjust,
        ],
        // A picture over the main row can follow what moves under it.
        Panel::Overlay { .. } => vec![
            t!("inspector-tab-video"),
            t!("inspector-tab-audio"),
            speed,
            animation,
            adjust,
            tracking,
        ],
        // A 3D model has no sound, and no frames to work on.
        Panel::Model { main: true } => {
            vec![t!("inspector-tab-model"), speed, animation, adjust]
        }
        Panel::Model { main: false } => {
            vec![
                t!("inspector-tab-model"),
                speed,
                animation,
                adjust,
                tracking,
            ]
        }
        // A caption's tabs lead with its list. AI avatars, generative,
        // waits for the next version.
        Panel::Caption => vec![
            t!("inspector-tab-captions"),
            text,
            animation,
            tracking,
            speech,
        ],
        Panel::Text => vec![text, animation, tracking, speech],
        Panel::Audio => vec![t!("inspector-basic"), t!("inspector-tab-voice"), speed],
        Panel::Sticker => vec![t!("inspector-tab-sticker"), animation, tracking],
        Panel::Shape => vec![t!("inspector-tab-shape"), animation, tracking],
        Panel::Effect => vec![t!("inspector-tab-effect")],
        Panel::Filter => vec![t!("inspector-tab-filter")],
        Panel::Adjust => vec![adjust],
        Panel::Camera => vec![t!("inspector-tab-camera")],
        Panel::Other => vec![t!("inspector-tab-clip")],
    }
}

/// A tab ahead of a clip's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Leading {
    /// The angles of a multi-camera clip.
    Angles,
    /// The words of the titles in a compound clip.
    Text,
}

impl Leading {
    fn label(self) -> &'static str {
        match self {
            Self::Angles => t!("inspector-tab-angles"),
            Self::Text => t!("inspector-tab-text"),
        }
    }
}

/// The tabs before a clip's own: the angles of a multi-camera clip, then
/// the words of a compound clip's titles.
fn leading_tabs(shell: &Shell, panel: Panel) -> Vec<Leading> {
    if !matches!(panel, Panel::Main { .. } | Panel::Overlay { .. }) {
        return Vec::new();
    }
    let mut tabs = Vec::new();
    if shell.multicam().is_some() {
        tabs.push(Leading::Angles);
    }
    if !shell.compound_texts().is_empty() {
        tabs.push(Leading::Text);
    }
    tabs
}

/// The picked clip's tabs, in the inspector's header, which stays put
/// while the body scrolls. A newly picked clip starts its tabs, pages and
/// sections afresh, and a tab a menu row asked for opens here; picking
/// another tab starts it on its first page.
pub(super) fn clip_tabs(
    shell: &mut Shell,
    ui: &mut Ui,
    view: &mut ViewState,
    inspection: &Inspection,
) {
    let panel = shell.panel().unwrap_or(Panel::Other);
    let mut labels: Vec<&str> = leading_tabs(shell, panel)
        .into_iter()
        .map(Leading::label)
        .collect();
    let leading = labels.len();
    let state = &mut view.inspector;
    let pending = state.pending.take();
    if state.clip != inspection.segment_id.as_str() {
        *state = InspectorState {
            clip: inspection.segment_id.as_str().to_owned(),
            open: [
                "position",
                "sound",
                "custom-removal",
                "chroma",
                "auto-adjust",
                "color-match",
                "lut",
                "adjust",
                "retouch-skin",
                "template-clips",
                "template-volume",
                "template-text",
                "model",
            ]
            .into_iter()
            .chain(matches!(panel, Panel::Text | Panel::Caption).then_some("blend"))
            .chain(
                super::camera::SECTIONS
                    .into_iter()
                    .filter(|_| panel == Panel::Camera),
            )
            .map(str::to_owned)
            .collect(),
            tiles: std::mem::take(&mut state.tiles),
            ..InspectorState::default()
        };
    }
    if let Some(focus) = pending {
        // A caption's Captions tab comes before the text tabs a menu names.
        // So do a compound clip's Angles and Text before the video tabs.
        state.tab = focus.tab + usize::from(panel == Panel::Caption) + leading;
        state.page = focus.page;
        if let Some(section) = focus.section {
            state.open.insert(section.to_owned());
        }
    }
    if shell.curve_editor_open() {
        super::curves::header(shell, ui, state, inspection, panel);
        return;
    }
    let tab = state.tab;
    // A template is one closed clip with a panel of its own.
    if shell.selected_template().is_some() {
        state.tab = 0;
        labels = vec![t!("inspector-tab-template")];
    } else {
        labels.extend(tab_labels(panel));
    }
    ui.add_enabled_ui(!inspection.locked, |ui| {
        tabs(ui, &labels, &mut state.tab);
    });
    if tab != state.tab {
        state.page = 0;
    }
}

/// The picked clip's body: the tab [`clip_tabs`] shows.
pub(super) fn clip_panel(
    shell: &mut Shell,
    ui: &mut Ui,
    view: &mut ViewState,
    inspection: &Inspection,
) {
    let panel = shell.panel().unwrap_or(Panel::Other);
    let state = &mut view.inspector;
    if shell.curve_editor_open() && !inspection.locked {
        super::curves::panel(shell, ui, state, inspection);
        return;
    }
    if inspection.locked {
        note(ui, t!("inspector-locked"));
    }
    if let Some(template) = shell.selected_template() {
        ui.add_enabled_ui(!inspection.locked, |ui| {
            super::template::template_panel(shell, ui, state, inspection, &template);
        });
        return;
    }
    let leading = leading_tabs(shell, panel);
    ui.add_enabled_ui(!inspection.locked, |ui| match panel {
        Panel::Main { still } | Panel::Overlay { still } => {
            match leading.get(state.tab).copied() {
                Some(Leading::Angles) => return super::multicam::angles_tab(shell, ui, state),
                Some(Leading::Text) => return compound_text_tab(shell, ui, state, inspection),
                None => {}
            }
            // The video tabs count from after the leading ones.
            let shift = leading.len();
            state.tab -= shift;
            video_panel(shell, ui, state, inspection, still);
            state.tab += shift;
        }
        Panel::Model { .. } => model_panel(shell, ui, state, inspection),
        Panel::Text | Panel::Caption => {
            text_panel(shell, ui, state, inspection, panel == Panel::Caption);
        }
        Panel::Audio => audio_panel(shell, ui, state, inspection),
        Panel::Sticker => sticker_panel(shell, ui, state, inspection),
        Panel::Shape => super::shape::shape_panel(shell, ui, state, inspection),
        Panel::Effect => effect_panel(shell, ui, state, inspection, false),
        Panel::Filter => effect_panel(shell, ui, state, inspection, true),
        Panel::Adjust => adjust_panel(shell, ui, state, inspection),
        Panel::Camera => super::camera::camera_panel(shell, ui, state),
        Panel::Other => note(ui, &inspection.material),
    });
}

/// The picked transition: its name, how long it lasts between its
/// limits, Reset back to the shelf's length, and Apply to all.
pub(super) fn transition_panel(
    shell: &mut Shell,
    ui: &mut Ui,
    view: &mut ViewState,
    bar: &cutlass_editor::TransitionBar,
) {
    let state = &mut view.inspector;
    let id = bar.segment_id.clone();
    ui.horizontal(|ui| {
        row_label(ui, t!("inspector-name"));
        ui.label(RichText::new(&bar.name).size(12.0).color(tokens::TEXT));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if icon_toggle(ui, "reset", t!("inspector-transition-reset"), false).clicked() {
                send(shell, |shell| shell.reset_transition_length(&id));
            }
        });
    });
    ui.add_space(ROW_GAP);
    let seconds = |time: Micros| (time.0 as f64 / 100_000.0).round() / 10.0;
    if let Some((shortest, longest)) = shell.transition_limits(&id) {
        // i18n: not shown: what the dragged value is kept under.
        let key = format!("transition {}", id.as_str());
        let moved = slider(
            ui,
            state,
            &key,
            t!("inspector-duration"),
            seconds(bar.duration),
            seconds(shortest)..=seconds(longest),
            |v| format!("{v:.1}s"),
        );
        if let Some(moved) = moved {
            let duration = Micros((moved * 1_000_000.0).round() as i64);
            send(shell, |shell| shell.set_transition_length(&id, duration));
        }
    }
    ui.add_space(12.0);
    if ui
        .add(
            ui::Button::new(t!("inspector-apply-all"))
                .text_size(12.0)
                .tip(t!("inspector-transition-all")),
        )
        .clicked()
    {
        send(shell, |shell| shell.apply_transition_to_all(&id));
    }
}

// Panels.

fn video_panel(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
    still: bool,
) {
    match state.tab {
        0 => {
            pages(
                ui,
                &[
                    t!("inspector-basic"),
                    t!("inspector-page-background"),
                    t!("inspector-page-mask"),
                    t!("inspector-page-retouch"),
                ],
                &mut state.page,
            );
            if state.page != 3 {
                shell.leave_retouch();
            }
            if state.page == 1 {
                super::remove_bg::remove_bg_page(shell, ui, state, inspection);
                return;
            }
            if state.page == 2 {
                super::mask::mask_page(shell, ui, state, false);
                return;
            }
            if state.page == 3 {
                shell.open_retouch();
                super::retouch::retouch_page(shell, ui, state);
                return;
            }
            position_size(shell, ui, state, inspection, Turn::Rotate);
            blend(shell, ui, state, inspection, true);
            super::track_matte::track_matte(shell, ui, state);
            super::frameless::frameless(shell, ui, state);
            stabilize(shell, ui, state);
            enhance_quality(shell, ui, state);
            reduce_noise(shell, ui, state);
            remove_flicker(shell, ui, state);
            optical_flow(shell, ui, state);
            super::relight::relight(shell, ui, state);
            super::reframe::auto_reframe(shell, ui, state);
            super::motion_blur::motion_blur(shell, ui, state);
            if !still {
                super::ai_remove::ai_remove(shell, ui, state);
            }
            // The other generative AI rows (AI expand, AI remix, Lip sync,
            // AI movement) wait for the next version.
            if !still {
                super::follow::camera_tracking(shell, ui, state);
            }
            canvas(shell, ui, state, inspection);
            super::template::template_section(shell, ui, state, super::template::MarkKind::Picture);
        }
        1 => {
            pages(
                ui,
                &[t!("inspector-basic"), t!("inspector-tab-voice")],
                &mut state.page,
            );
            if still {
                note(ui, t!("inspector-photo-no-sound"));
                return;
            }
            if state.page == 1 {
                super::clip_sound::voice_tab(shell, ui, state);
                return;
            }
            sound_section(shell, ui, state, inspection);
            super::clip_sound::normalize_section(shell, ui, state);
            super::clean_voice::enhance_voice(shell, ui, state);
            super::clean_voice::reduce_noise(shell, ui, state);
            super::clean_voice::isolate_voice(shell, ui, state, false);
            super::clip_sound::fill_channel_section(shell, ui, state);
        }
        2 if still => note(ui, t!("inspector-photo-no-speed")),
        2 => super::speed::speed_tab(shell, ui, state, inspection),
        3 => {
            // A clip in 3D takes loops, which play now; Combo is to come.
            let loops = shell.animations().is_some_and(|clip| clip.has_loop_side());
            animation_tab(shell, ui, state, loops, Motions::Video);
        }
        5 => super::follow::follow_tab(shell, ui, state),
        _ => adjust_tab(shell, ui, state, inspection),
    }
}

/// A 3D model's tabs: a picture's, without what needs filmed frames, sound
/// or the edges of a flat card.
fn model_panel(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
) {
    match state.tab {
        0 => {
            pages(
                ui,
                &[t!("inspector-basic"), t!("inspector-page-mask")],
                &mut state.page,
            );
            if state.page == 1 {
                super::mask::mask_page(shell, ui, state, false);
                return;
            }
            flat_placement(
                shell,
                ui,
                state,
                inspection,
                t!("inspector-position-size"),
                Some(Turn::Rotate),
                false,
            );
            super::model3d::model_section(shell, ui, state);
            super::space::space_section(shell, ui, state);
            blend(shell, ui, state, inspection, true);
            super::track_matte::track_matte(shell, ui, state);
        }
        1 => match shell.model_stands_still() {
            Some(why) => note(ui, why),
            None => super::speed::speed_tab(shell, ui, state, inspection),
        },
        2 => animation_tab(shell, ui, state, true, Motions::Video),
        4 => super::follow::follow_tab(shell, ui, state),
        _ => adjust_tab(shell, ui, state, inspection),
    }
}

/// A compound clip's Text tab: the words of each title inside it, in the
/// order they play, each changed in place as one undo step.
fn compound_text_tab(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
) {
    for (index, text) in shell.compound_texts().into_iter().enumerate() {
        let name = t!("inspector-compound-text", number = index + 1);
        ui.label(
            RichText::new(&name)
                .size(tokens::TYPE_SIZE - 1.0)
                .color(tokens::MUTED),
        );
        // i18n: not shown: what the typed text is kept under.
        let key = format!("compound-text {}", text.segment_id.as_str());
        let typed = state.fields.entry(key).or_default();
        let response = ui::Field::multiline(typed, 2)
            .id_salt(("compound-text", text.segment_id.as_str()))
            .name(name)
            .show(ui)
            .response;
        if super::commits(ui, &response) && *typed != text.words {
            let (clip, id, words) = (
                inspection.segment_id.clone(),
                text.segment_id.clone(),
                typed.clone(),
            );
            send(shell, move |shell| {
                shell.set_compound_text(&clip, &id, &words)
            });
        } else if !response.has_focus() {
            text.words.clone_into(typed);
        }
        ui.add_space(6.0);
    }
}

fn text_panel(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
    caption: bool,
) {
    // The tabs of [`tab_labels`]: a caption's list comes before the tabs a
    // title has too.
    match state.tab + usize::from(!caption) {
        0 => caption_list(shell, ui, state),
        1 => {
            // A caption has its presets before its bubble.
            let (basic, bubble) = (t!("inspector-basic"), t!("inspector-page-bubble"));
            let effects = t!("inspector-page-effects");
            let names = if caption {
                [basic, t!("inspector-page-presets"), bubble, effects]
            } else {
                [basic, bubble, effects, t!("inspector-page-mask")]
            };
            pages(ui, &names, &mut state.page);
            // "Apply to all main captions" has its own row under the pages,
            // the same on each: a change on any page can style every
            // caption.
            if caption {
                all_captions_box(shell, ui);
            }
            match (state.page, caption) {
                (0, _) => {
                    text_basic(shell, ui, state, inspection, caption);
                    ui.add_space(8.0);
                    if ui
                        .add(ui::Button::new(t!("inspector-save-preset")).text_size(12.0))
                        .on_hover_text(t!("inspector-text-save"))
                        .clicked()
                    {
                        send(shell, Shell::save_text_preset);
                    }
                }
                (1, true) => {
                    caption_presets(shell, ui, state);
                    if !inspection.words.text.is_empty() {
                        ui.add_space(12.0);
                        ui.label(
                            RichText::new(t!("inspector-word-styles"))
                                .size(12.0)
                                .color(tokens::MUTED),
                        );
                        caption_styles(shell, ui, inspection);
                    }
                }
                (1, false) | (2, true) => bubble_page(shell, ui, state),
                (3, false) => super::mask::mask_page(shell, ui, state, false),
                _ => effect_page(shell, ui, state),
            }
        }
        2 => animation_tab(shell, ui, state, true, Motions::Text),
        4 => speech_tab(shell, ui, state, caption),
        _ => super::follow::follow_tab(shell, ui, state),
    }
}

/// The Text to speech tab: a voice with a short preview, a speed, and
/// Generate, which says the clip's words (every caption on a caption's
/// list) as a job and places the sound under them in one undo step.
fn speech_tab(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState, caption: bool) {
    let lines = shell.speech_lines();
    if lines.is_empty() {
        note(ui, t!("inspector-speech-none"));
        return;
    }
    note(
        ui,
        if caption {
            t!("inspector-speech-captions")
        } else {
            t!("inspector-speech-title")
        },
    );
    let voice = shell.speech_voice();
    let shown = |entry: &cutlass_voice::catalog::VoiceEntry| {
        use cutlass_voice::Accent;
        // Kokoro's own list says "Female" or "Male".
        match (entry.accent, entry.kind == "Male") {
            (Accent::American, false) => t!("inspector-voice-american-female", name = entry.name),
            (Accent::American, true) => t!("inspector-voice-american-male", name = entry.name),
            (Accent::British, false) => t!("inspector-voice-british-female", name = entry.name),
            (Accent::British, true) => t!("inspector-voice-british-male", name = entry.name),
        }
    };
    let mut picked = None;
    let mut preview = false;
    label_row(ui, t!("inspector-voice"), |ui| {
        let pick = egui::ComboBox::from_id_salt("speech-voice")
            .selected_text(shown(voice))
            .show_ui(ui, |ui| {
                for entry in cutlass_voice::catalog::VOICES {
                    if ui
                        .add(ui::Choice::new(entry.id == voice.id, shown(entry)).wide())
                        .clicked()
                    {
                        picked = Some(entry.id);
                    }
                }
            });
        widgets::named_pick(&pick.response, t!("inspector-voice"), &shown(voice));
        preview = ui
            .add(ui::Button::new(t!("inspector-voice-preview")).text_size(12.0))
            .on_hover_text(t!("inspector-voice-preview-tip"))
            .clicked();
    });
    if let Some(id) = picked {
        shell.set_speech_voice(id);
    }
    let speed = f64::from(shell.speech_speed());
    let range = f64::from(crate::shell::SPEECH_SLOWEST)..=f64::from(crate::shell::SPEECH_FASTEST);
    let moved = slider(
        ui,
        state,
        // i18n: not shown: what the dragged value is kept under.
        "speech speed",
        t!("inspector-speed"),
        speed,
        range,
        |value| format!("{value:.1}x"),
    );
    // The settings file is written when the slider is let go, not for
    // every value a drag passes.
    let held = ui.input(|input| input.pointer.any_down());
    match moved {
        Some(value) if held => shell.hold_speech_speed(value as f32),
        Some(value) => shell.set_speech_speed(value as f32),
        None if !held => shell.keep_speech_speed(),
        None => {}
    }
    if preview {
        let id = shell.speech_voice().id;
        send(shell, |shell| shell.preview_voice(id));
    }
    ui.add_space(8.0);
    let label = t!("inspector-speech-generate", count = lines.len());
    if ui
        .add_enabled(shell.job().is_none(), ui::Button::primary(&label))
        .on_hover_text(t!("inspector-speech-generate-tip"))
        .clicked()
    {
        send(shell, Shell::speak_selected);
    }
    if !shell.voice_model_present() {
        note(ui, t!("inspector-speech-download"));
    }
}

/// The Captions list's rows drawn past each edge of the view, so Tab has a
/// next row to go to.
const CAPTION_MARGIN: usize = 2;

/// The Captions tab: every caption on the lane, numbered in timeline order,
/// the one under the playhead in the accent color. A line is typed over in
/// place, and its words keep their times; + adds a caption after it, and
/// the bin takes it off. The rows are all as tall as the first, and one far
/// out of view is room left in the list, as a long talk has thousands.
fn caption_list(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let rows = shell.caption_rows();
    let current = cutlass_editor::row_at(&rows, shell.playhead());
    ui.add_space(8.0);
    let mut rerun = false;
    ui.horizontal(|ui| {
        // The tools sit at the right; the search takes what is left.
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.add(ui::Button::new("?").text_size(12.0))
                .on_hover_text(t!("inspector-captions-help"));
            let open = state.open.contains(REPLACE_ROW);
            let toggle = ui::Button::new(t!("common-replace"))
                .text_size(12.0)
                .on(open);
            if ui
                .add(toggle)
                .on_hover_text(t!("inspector-captions-replace-tip"))
                .clicked()
                && !state.open.remove(REPLACE_ROW)
            {
                state.open.insert(REPLACE_ROW.to_owned());
            }
            rerun = ui
                .add_enabled(
                    shell.rerun_caption_enabled(),
                    ui::Button::new(t!("inspector-captions-rerun")).text_size(12.0),
                )
                .on_hover_text(t!("inspector-captions-rerun-tip"))
                .on_disabled_hover_text(t!("inspector-captions-rerun-none"))
                .clicked();
            let translating = state.open.contains(TRANSLATE_ROW);
            if ui
                .add(
                    ui::Button::new(t!("inspector-captions-translate"))
                        .text_size(12.0)
                        .on(translating),
                )
                .on_hover_text(t!("inspector-captions-translate-tip"))
                .clicked()
                && !state.open.remove(TRANSLATE_ROW)
            {
                state.open.insert(TRANSLATE_ROW.to_owned());
            }
            let query = state.fields.entry(CAPTION_SEARCH.to_owned()).or_default();
            ui::Field::new(query)
                .hint(t!("inspector-captions-search"))
                .icon("search")
                .show(ui);
        });
    });
    if rerun {
        send(shell, Shell::rerun_caption);
    }
    if state.open.contains(REPLACE_ROW) {
        replace_row(shell, ui, state);
    }
    if state.open.contains(TRANSLATE_ROW) && !rows.is_empty() {
        translate_row(shell, ui, state);
    }
    let query = state
        .fields
        .get(CAPTION_SEARCH)
        .cloned()
        .unwrap_or_default();
    let shown = cutlass_editor::rows_matching(&rows, &query);
    if rows.is_empty() {
        note(ui, t!("inspector-captions-off-row"));
        return;
    }
    if shown.is_empty() {
        note(ui, t!("inspector-captions-none"));
        return;
    }
    let mut edit = None;
    let mut add = None;
    let mut remove = None;
    let clip = ui.clip_rect();
    let top = ui.cursor().top();
    // The first row is drawn wherever the list is: it says how tall one is.
    let mut tall = 0.0;
    let held = std::mem::take(&mut state.caption_held);
    let held: Vec<usize> = shown
        .iter()
        .enumerate()
        .filter(|(_, index)| held.contains(&rows[**index].segment_id))
        .map(|(at, _)| at)
        .collect();
    let mut before = std::mem::take(&mut state.caption_words);
    let mut skipped = 0_usize;
    for (at, &index) in shown.iter().enumerate() {
        let from = top + at as f32 * tall;
        let margin = CAPTION_MARGIN as f32 * tall;
        let drawn = at == 0
            || at + 1 == shown.len()
            || (from + tall + margin >= clip.top() && from - margin <= clip.bottom())
            || held.iter().any(|held| held.abs_diff(at) <= 1);
        if !drawn {
            skipped += 1;
            continue;
        }
        if skipped > 0 {
            ui.add_space(skipped as f32 * tall);
            skipped = 0;
        }
        let row = &rows[index];
        let mut text = before
            .remove(&row.segment_id)
            .unwrap_or_else(|| row.text.clone());
        // Named by its caption, so the keyboard stays on it when the rows
        // above come into view or leave it.
        let id = egui::Id::unique(("caption row", row.segment_id.as_str()));
        let builder = egui::UiBuilder::new().scope_id(id);
        let asked = ui.scope_builder(builder, |ui| {
            caption_row(ui, index, row, current == Some(index), &mut text)
        });
        let (asked, focused) = asked.inner;
        match asked {
            Some(RowAsk::Say) => edit = Some((row.segment_id.clone(), text.clone())),
            Some(RowAsk::Add) => add = Some(row.segment_id.clone()),
            Some(RowAsk::Remove) => remove = Some(row.segment_id.clone()),
            None => {}
        }
        if focused || text != row.text {
            state.caption_held.push(row.segment_id.clone());
        }
        state.caption_words.insert(row.segment_id.clone(), text);
        if at == 0 {
            tall = ui.cursor().top() - top;
        }
    }
    ui.separator();
    if let Some((segment_id, text)) = edit {
        send(shell, |shell| shell.set_caption_line(&segment_id, &text));
    } else if let Some(segment_id) = add {
        send(shell, |shell| shell.add_caption_after(&segment_id));
    } else if let Some(segment_id) = remove {
        send(shell, |shell| shell.remove_caption(&segment_id));
    }
}

/// What was asked of a row of the Captions list.
enum RowAsk {
    /// To say what is typed in it.
    Say,
    Add,
    Remove,
}

/// Caption `row`, number `index` from 0, with `text` in its field: what was
/// asked of it, and whether it has the keyboard.
fn caption_row(
    ui: &mut Ui,
    index: usize,
    row: &cutlass_editor::CaptionRow,
    on: bool,
    text: &mut String,
) -> (Option<RowAsk>, bool) {
    let mut asked = None;
    let mut focused = false;
    ui.separator();
    ui.horizontal(|ui| {
        ui.add_sized(
            [28.0, 24.0],
            egui::Label::new(
                RichText::new(format!("{}", index + 1))
                    .size(12.0)
                    .color(if on { ACCENT } else { tokens::MUTED }),
            ),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let remove = ui
                .add(ui::Button::icon("delete"))
                .on_hover_text(t!("inspector-caption-delete"));
            let add = ui
                .add(ui::Button::new("+").text_size(12.0))
                .on_hover_text(t!("inspector-caption-add"));
            let color = if on { ACCENT } else { tokens::TEXT };
            let letters = crate::direction::Letters::body(ui, color);
            let field = crate::direction::edit(ui, text, &letters, |text| {
                egui::TextEdit::singleline(text)
                    .frame(egui::Frame::NONE)
                    .text_color(color)
                    .desired_width(f32::INFINITY)
            });
            widgets::named_text(&field, &t!("inspector-caption", number = index + 1), text);
            focused = remove.has_focus() || add.has_focus() || field.has_focus();
            if super::commits(ui, &field) && *text != row.text {
                asked = Some(RowAsk::Say);
            } else if !field.has_focus() {
                row.text.clone_into(text);
            }
            if add.clicked() {
                asked = Some(RowAsk::Add);
            } else if remove.clicked() {
                asked = Some(RowAsk::Remove);
            }
        });
    });
    (asked, focused)
}

/// The Captions list's replace row opens under the search. What it puts in
/// is kept among the fields by the same name.
// i18n: not shown: the row's own key.
const REPLACE_ROW: &str = "caption replace";

/// The Captions list's translate row opens under the search.
// i18n: not shown: the row's own key.
const TRANSLATE_ROW: &str = "caption translate";

/// The language Translate is set to, by name, among the fields.
// i18n: not shown: what the choice is kept under.
const TRANSLATE_LANGUAGE: &str = "caption translate language";

/// Where Translate's language search is typed, among the fields.
// i18n: not shown: what the typed text is kept under.
const TRANSLATE_SEARCH: &str = "caption translate search";

/// Which captions Translate sends, among the chips: 0 the lane's, 1 the
/// selected ones.
// i18n: not shown: what the choice is kept under.
const TRANSLATE_SCOPE: &str = "caption translate scope";

/// Translate's choice: which model translates and where the words go (or
/// how to set a model up), the language, searchable, and the captions,
/// all of the lane or the selected ones. The button starts the job, which
/// shows its progress and its stop with the window's other jobs.
fn translate_row(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    ui.add_space(4.0);
    let note = crate::assistant::translator_note(shell.settings());
    let (text, color) = match &note {
        Ok(text) => (text.as_str(), tokens::MUTED),
        Err(help) => (help.as_str(), tokens::TEXT),
    };
    ui.add(egui::Label::new(RichText::new(text).size(11.0).color(color)).wrap());
    if note.is_err() {
        return;
    }
    ui.add_space(4.0);
    let search = state.fields.entry(TRANSLATE_SEARCH.to_owned()).or_default();
    ui::Field::new(search)
        .hint(t!("timeline-speech-search"))
        .icon("search")
        .show(ui);
    let query = search.trim().to_lowercase();
    let chosen = state
        .fields
        .get(TRANSLATE_LANGUAGE)
        .cloned()
        .unwrap_or_default();
    let mut pick = None;
    egui::ScrollArea::vertical()
        .id_salt("caption translate languages")
        .max_height(120.0)
        .auto_shrink([false, true])
        .show(ui, |ui| {
            for (code, name) in crate::shell::translation_languages() {
                if !query.is_empty() && !name.to_lowercase().contains(&query) && code != query {
                    continue;
                }
                let on = chosen == name;
                let label =
                    RichText::new(name)
                        .size(12.0)
                        .color(if on { ACCENT } else { tokens::TEXT });
                if ui.selectable_label(on, label).clicked() {
                    pick = Some(name);
                }
            }
        });
    if let Some(name) = pick {
        state
            .fields
            .insert(TRANSLATE_LANGUAGE.to_owned(), name.to_owned());
    }
    let all = shell.captions_to_translate(false).len();
    let selected = shell.captions_to_translate(true).len();
    let scope = state.chips.entry(TRANSLATE_SCOPE).or_insert(0);
    if selected == 0 {
        *scope = 0;
    }
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        if ui
            .add(
                ui::Button::new(t!("inspector-translate-all", count = all))
                    .text_size(12.0)
                    .on(*scope == 0),
            )
            .clicked()
        {
            *scope = 0;
        }
        let picked = ui
            .add_enabled(
                selected > 0,
                ui::Button::new(t!("inspector-translate-selected", count = selected))
                    .text_size(12.0)
                    .on(*scope == 1),
            )
            .on_disabled_hover_text(t!("inspector-translate-selected-tip"))
            .clicked();
        if picked {
            *scope = 1;
        }
    });
    let only_selected = *scope == 1;
    let language = state
        .fields
        .get(TRANSLATE_LANGUAGE)
        .cloned()
        .unwrap_or_default();
    let busy = shell.job().is_some();
    ui.add_space(4.0);
    let label = if language.is_empty() {
        t!("inspector-translate-choose").to_owned()
    } else {
        t!("inspector-translate-into", language = language.as_str())
    };
    let go = ui
        .add_enabled(
            !language.is_empty() && !busy,
            ui::Button::new(label).text_size(12.0),
        )
        .on_disabled_hover_text(if busy {
            t!("inspector-translate-busy")
        } else {
            t!("inspector-translate-above")
        })
        .clicked();
    if go {
        match shell.translate_captions(&language, only_selected) {
            Ok(()) => {
                state.open.remove(TRANSLATE_ROW);
            }
            Err(error) => shell.notice_error(&error),
        }
    }
}

/// Replace what the search finds, in every caption on the lane, as one
/// undo step. The list below shows the captions it will reach.
fn replace_row(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let mut replace = false;
    ui.horizontal(|ui| {
        let with = state.fields.entry(REPLACE_ROW.to_owned()).or_default();
        let response = ui::Field::new(with)
            .hint(t!("inspector-replace-with"))
            .width(ui.available_width() - 90.0)
            .show(ui)
            .response;
        replace = response.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter));
        replace |= ui
            .add(ui::Button::new(t!("inspector-replace-all")).text_size(12.0))
            .clicked();
    });
    if !replace {
        return;
    }
    let find = state
        .fields
        .get(CAPTION_SEARCH)
        .cloned()
        .unwrap_or_default();
    let with = state.fields.get(REPLACE_ROW).cloned().unwrap_or_default();
    match shell.replace_in_captions(&find, &with) {
        Ok(count) => {
            shell.set_notice(t!("inspector-replaced", count = count));
            // The list shows every caption again, the new words in it.
            state.fields.remove(CAPTION_SEARCH);
        }
        Err(error) => shell.notice_error(&error),
    }
}

fn audio_panel(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
) {
    super::audio::audio_panel(shell, ui, state, inspection);
}

fn sticker_panel(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
) {
    if state.tab == 2 {
        super::follow::follow_tab(shell, ui, state);
        return;
    }
    if state.tab == 1 {
        animation_tab(shell, ui, state, true, Motions::Sticker);
        return;
    }
    position_size(shell, ui, state, inspection, Turn::Rotate);
    body(ui, |ui| opacity_slider(shell, ui, state, inspection));
    super::track_matte::track_matte(shell, ui, state);
    super::template::template_section(shell, ui, state, super::template::MarkKind::Sticker);
}

fn effect_panel(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
    filter: bool,
) {
    if !filter && let Some(controls) = shell.effect_controls() {
        recipe_pages(shell, ui, state, &controls);
        return;
    }
    note(ui, &shell.effect_name().unwrap_or_default());
    body(ui, |ui| {
        if let Some(stored) = shell.effect_strength() {
            let amount = (stored * 100.0).round();
            // Only a filter's Amount is played, so only it keys.
            let keyed = filter && shell.is_filter();
            let changed = setting_row(shell, ui, KeyedSetting::FilterStrength, keyed, |ui| {
                slider(
                    ui,
                    state,
                    "amount",
                    t!("inspector-amount"),
                    amount,
                    0.0..=100.0,
                    |v| format!("{v:.0}"),
                )
            });
            if let Some(value) = changed {
                send(shell, |shell| shell.set_effect_strength(value / 100.0));
            }
        } else {
            later_slider(ui, t!("inspector-amount"), 0.0, "0");
        }
        if filter {
            adjust_row(
                shell,
                ui,
                state,
                inspection,
                cutlass_effects::AdjustKey::Temperature,
                t!("inspector-temperature"),
            );
        }
    });
}

/// What a recipe control's value is kept under while it is dragged.
fn effect_control_key(control: &cutlass_effects::Control) -> String {
    // i18n: not shown: the control's own key.
    format!("control {}", control.id)
}

/// A recipe effect's pages: Basic holds the recipe's own controls, Mask
/// keeps the effect inside a shape, as an adjustment layer's does.
fn recipe_pages(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    controls: &[(cutlass_effects::Control, f32)],
) {
    pages(
        ui,
        &[t!("inspector-basic"), t!("inspector-page-mask")],
        &mut state.page,
    );
    if state.page != 0 {
        super::mask::mask_page(shell, ui, state, true);
        return;
    }
    note(ui, &shell.effect_name().unwrap_or_default());
    body(ui, |ui| {
        if controls.is_empty() {
            ui.label(
                RichText::new(t!("inspector-effect-plain"))
                    .size(12.0)
                    .color(tokens::MUTED),
            );
        }
        for (control, value) in controls {
            // A colour is a swatch, set once the picker lets go, and not
            // keyed.
            if control.unit == cutlass_effects::ControlUnit::Colour {
                let key = effect_control_key(control);
                let stored = cutlass_editor::colour_hex(f64::from(*value));
                if let Some(next) = color_row(ui, state, &key, &control.name, &stored)
                    .and_then(|hex| cutlass_editor::colour_value(&hex))
                {
                    let id = control.id.clone();
                    send(shell, move |shell| shell.set_effect_control(&id, next));
                }
                continue;
            }
            if control.unit == cutlass_effects::ControlUnit::Switch {
                let on = *value > 0.5;
                if switch_row(ui, &control.name, on, true).clicked() {
                    let id = control.id.clone();
                    let next = if on { 0.0 } else { 1.0 };
                    send(shell, move |shell| shell.set_effect_control(&id, next));
                }
                continue;
            }
            // A speed control is not keyed; it has no buttons.
            let setting = shell.effect_control_setting(&control.id);
            let moved = match setting {
                Some(setting) => setting_row(shell, ui, setting, true, |ui| {
                    control_slider(ui, state, control, *value)
                }),
                None => control_slider(ui, state, control, *value),
            };
            if let Some(next) = moved {
                let id = control.id.clone();
                send(shell, move |shell| shell.set_effect_control(&id, next));
            }
        }
        // An in, out or reveal can run over its whole clip instead of on
        // its own clock.
        if let Some(fit) = shell.effect_fit()
            && switch_row(ui, t!("inspector-effect-fit"), fit, true).clicked()
        {
            send(shell, move |shell| shell.set_effect_fit(!fit));
        }
    });
    effect_preset_row(shell, ui, state);
}

/// A name and "Save as preset": the effect, with the effects it runs
/// with on its clip and the values set now, kept as one effect of your
/// own on the effects shelf.
fn effect_preset_row(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let together = shell.effect_preset_size();
    if together == 0 {
        return;
    }
    ui.add_space(8.0);
    let default = shell.effect_name().unwrap_or_default();
    let name = state
        .fields
        .entry(EFFECT_PRESET_NAME.to_owned())
        .or_insert_with(|| default.clone());
    let mut save = false;
    ui.horizontal(|ui| {
        let letters = crate::direction::Letters::body(ui, tokens::TEXT);
        let field = crate::direction::edit(ui, name, &letters, |name| {
            egui::TextEdit::singleline(name)
                .hint_text(t!("inspector-effect-name"))
                .desired_width(140.0)
        });
        widgets::named_text(&field, t!("inspector-effect-name"), name);
        if field.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter)) {
            save = true;
        }
        let tip = if together > 1 {
            t!("inspector-effect-save-many", count = together)
        } else {
            t!("inspector-effect-save").to_owned()
        };
        if ui
            .add(
                ui::Button::new(t!("inspector-save-preset"))
                    .text_size(12.0)
                    .tip(&tip),
            )
            .clicked()
        {
            save = true;
        }
    });
    if save {
        let name = name.trim().to_owned();
        let name = if name.is_empty() { default } else { name };
        state.fields.remove(EFFECT_PRESET_NAME);
        send(shell, move |shell| shell.save_effect_preset(&name));
    }
}

/// One recipe control as a slider, shown in its unit. Returns the value to
/// store, in the recipe's own terms.
fn control_slider(
    ui: &mut Ui,
    state: &mut InspectorState,
    control: &cutlass_effects::Control,
    value: f32,
) -> Option<f64> {
    use cutlass_effects::ControlUnit;
    let scale = if control.unit == ControlUnit::Percent {
        100.0
    } else {
        1.0
    };
    let range = f64::from(control.min) * scale..=f64::from(control.max) * scale;
    let key = effect_control_key(control);
    let shown = (f64::from(value) * scale * 100.0).round() / 100.0;
    let moved = slider(ui, state, &key, &control.name, shown, range, |v| {
        cutlass_editor::control_label(control, (v / scale) as f32)
    })?;
    Some((moved / scale * 100.0).round() / 100.0)
}

fn adjust_panel(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
) {
    pages(
        ui,
        &[
            t!("inspector-basic"),
            t!("inspector-page-hsl"),
            t!("inspector-page-curves"),
            t!("inspector-page-wheels"),
            t!("inspector-page-mask"),
        ],
        &mut state.page,
    );
    if colour_page(shell, ui, state, inspection) {
        return;
    }
    state.open.insert("adjust".to_owned());
    adjust_sliders(shell, ui, state, inspection);
}

// Sections shared by panels.

/// A clip's rotation row, and the buttons that come with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Turn {
    /// A picture's, with the buttons that align it on the canvas.
    Rotate,
    /// A title's, beside its turns in 3D, with a flip upside down.
    Plane,
}

impl Turn {
    fn label(self) -> &'static str {
        match self {
            Self::Rotate => t!("inspector-rotate"),
            Self::Plane => t!("inspector-plane-rotation"),
        }
    }
}

fn position_size(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
    turn: Turn,
) {
    placement(
        shell,
        ui,
        state,
        inspection,
        t!("inspector-position-size"),
        Some(turn),
        false,
    );
}

/// A caption's Transform: scale, uniform scale and position, each with its
/// keyframe controls, as the video panel keys them.
fn transform(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState, inspection: &Inspection) {
    placement(
        shell,
        ui,
        state,
        inspection,
        t!("inspector-transform"),
        None,
        false,
    );
}

/// The clip's place on the canvas, then its 3D section. With `size`, a
/// shape's own size comes first, in canvas pixels.
pub(super) fn placement(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
    title: &str,
    turn: Option<Turn>,
    size: bool,
) {
    flat_placement(shell, ui, state, inspection, title, turn, size);
    super::space::space_section(shell, ui, state);
}

fn flat_placement(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
    title: &str,
    turn: Option<Turn>,
    size: bool,
) {
    let header = section(ui, state, "position", title, None, true);
    if header.reset {
        send(shell, Shell::reset_placement);
    }
    if !header.open {
        return;
    }
    let canvas = shell.draft().map_or((0, 0), |draft| {
        (draft.canvas_config.width, draft.canvas_config.height)
    });
    let keys = shell.keys();
    let scale_keys = pose_keys(shell, KeyedSetting::Scale);
    let place_keys = pose_keys(shell, KeyedSetting::Position);
    let turn_keys = pose_keys(shell, KeyedSetting::Rotation);
    let playhead = shell.playhead();
    let (mut scale_step, mut place_step, mut turn_step) = (None, None, None);
    let shape = if size { shell.shape() } else { None };
    body(ui, |ui| {
        if let Some(shape) = &shape {
            super::shape::size_row(shell, ui, state, shape);
        }
        let percent = |v: f64| format!("{v:.0}%");
        if inspection.uniform_scale {
            let scale = (inspection.scale_x * 100.0).round();
            let scaled = keyed_row(ui, scale_keys.as_ref(), playhead, &mut scale_step, |ui| {
                slider(
                    ui,
                    state,
                    "scale",
                    t!("inspector-scale"),
                    scale,
                    1.0..=500.0,
                    percent,
                )
            });
            if let Some(value) = scaled {
                send(shell, |shell| shell.set_scale(value / 100.0));
            }
        } else {
            // Off, the width and the height scale apart; a flip keeps its
            // sign.
            let (x, y) = (inspection.scale_x, inspection.scale_y);
            let wide = (x.abs() * 100.0).round();
            let tall = (y.abs() * 100.0).round();
            let width = keyed_row(ui, scale_keys.as_ref(), playhead, &mut scale_step, |ui| {
                slider(
                    ui,
                    state,
                    "scale-x",
                    t!("inspector-scale-x"),
                    wide,
                    1.0..=500.0,
                    percent,
                )
            });
            let height = keyed_row(ui, scale_keys.as_ref(), playhead, &mut scale_step, |ui| {
                slider(
                    ui,
                    state,
                    "scale-y",
                    t!("inspector-scale-y"),
                    tall,
                    1.0..=500.0,
                    percent,
                )
            });
            if width.is_some() || height.is_some() {
                let sign = |axis: f64| if axis < 0.0 { -1.0 } else { 1.0 };
                let new_x = width.map_or(x, |v| sign(x) * v / 100.0);
                let new_y = height.map_or(y, |v| sign(y) * v / 100.0);
                send(shell, |shell| shell.set_scale_axes(new_x, new_y));
            }
        }
        if switch_row(
            ui,
            t!("inspector-uniform-scale"),
            inspection.uniform_scale,
            true,
        )
        .clicked()
        {
            let on = !inspection.uniform_scale;
            send(shell, |shell| shell.set_uniform_scale(on));
        }
        // The prototype counts canvas pixels from the middle, with Y down.
        let (x, y) =
            cutlass_editor::canvas_pixels((inspection.transform_x, inspection.transform_y), canvas);
        let (new_x, new_y) = keyed_row(ui, place_keys.as_ref(), playhead, &mut place_step, |ui| {
            pair_row(ui, state, t!("inspector-position"), ("X", x), ("Y", y))
        });
        if new_x.is_some() || new_y.is_some() {
            let (stored_x, stored_y) =
                cutlass_editor::stored_position((new_x.unwrap_or(x), new_y.unwrap_or(y)), canvas);
            let stored_x = if new_x.is_some() {
                stored_x
            } else {
                inspection.transform_x
            };
            let stored_y = if new_y.is_some() {
                stored_y
            } else {
                inspection.transform_y
            };
            send(shell, |shell| shell.set_position(stored_x, stored_y));
        }
        let rotation = inspection.rotation;
        let turned = turn.map_or((None, None), |turn| {
            keyed_row(ui, turn_keys.as_ref(), playhead, &mut turn_step, |ui| {
                pair_row(ui, state, turn.label(), ("°", rotation), ("", f64::NAN))
            })
        });
        setting_step(shell, KeyedSetting::Scale, scale_step);
        setting_step(shell, KeyedSetting::Position, place_step);
        setting_step(shell, KeyedSetting::Rotation, turn_step);
        if let (Some(value), _) = turned {
            send(shell, |shell| shell.set_rotation(value));
        }
        if keys.is_some() {
            ease_rows(shell, ui, state, &eased_parts());
        }
        // How much of its own travel smears the clip: 100% is a frame's.
        let blur = (inspection.move_blur * 100.0).round();
        let most = cutlass_model::MAX_MOVE_BLUR * 100.0;
        if let Some(value) = slider(
            ui,
            state,
            "move-blur",
            t!("inspector-move-blur"),
            blur,
            0.0..=most,
            percent,
        ) {
            send(shell, |shell| shell.set_move_blur(value / 100.0));
        }
        super::clip_edge::edge_rows(shell, ui, state);
        if turn == Some(Turn::Rotate) {
            use cutlass_editor::StageAlign;
            let aims = [
                (
                    "alignLeft",
                    t!("inspector-align-left"),
                    Some(StageAlign::Left),
                ),
                (
                    "alignCenter",
                    t!("inspector-align-center"),
                    Some(StageAlign::Center),
                ),
                (
                    "alignRight",
                    t!("inspector-align-right"),
                    Some(StageAlign::Right),
                ),
                ("alignTop", t!("inspector-align-top"), Some(StageAlign::Top)),
                (
                    "alignMiddle",
                    t!("inspector-align-middle"),
                    Some(StageAlign::Middle),
                ),
                (
                    "alignBottom",
                    t!("inspector-align-bottom"),
                    Some(StageAlign::Bottom),
                ),
            ];
            if let Some(align) = icon_bar(ui, &aims) {
                send(shell, |shell| shell.align_selected(align));
            }
        }
        // Mirror, side to side, is on the timeline toolbar. A video or
        // photo clip has no upside-down flip here, as in the reference.
        if turn != Some(Turn::Rotate) && shell.mirror_enabled() {
            let flipped = shell.flipped();
            if switch_row(ui, t!("inspector-flip"), flipped, true).clicked() {
                send(shell, Shell::toggle_vertical_flip);
            }
        }
    });
}

fn blend(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
    mode: bool,
) {
    let on = inspection.blend_on;
    let header = section(
        ui,
        state,
        "blend",
        t!("inspector-blend"),
        Some((on, true)),
        false,
    );
    if header.toggled {
        send(shell, |shell| shell.set_blend_on(!on));
    }
    if !header.open {
        return;
    }
    // Off, the opacity and mode are kept, dimmed, for when it is on again.
    body(ui, |ui| {
        ui.add_enabled_ui(on, |ui| blend_rows(shell, ui, state, inspection, mode));
    });
}

fn blend_rows(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
    mode: bool,
) {
    {
        if mode {
            let mut picked = None;
            label_row(ui, t!("inspector-blend-mode"), |ui| {
                let pick = egui::ComboBox::from_id_salt("blend-mode")
                    .selected_text(inspection.blend.label())
                    .show_ui(ui, |ui| {
                        for choice in cutlass_effects::BlendMode::ALL {
                            if ui
                                .add(
                                    ui::Choice::new(inspection.blend == choice, choice.label())
                                        .wide(),
                                )
                                .clicked()
                            {
                                picked = Some(choice);
                            }
                        }
                    });
                widgets::named_pick(
                    &pick.response,
                    t!("inspector-blend-mode"),
                    inspection.blend.label(),
                );
            });
            if let Some(choice) = picked.filter(|choice| *choice != inspection.blend) {
                send(shell, |shell| shell.set_blend(choice));
            }
        }
        opacity_slider(shell, ui, state, inspection);
    }
}

/// The steadying levels, as the stored level and the name shown.
fn stable_levels() -> [(i64, &'static str); 3] {
    use cutlass_model::VideoStable;
    [
        (VideoStable::RECOMMENDED, t!("inspector-stable-recommended")),
        (VideoStable::MINIMUM_CUT, t!("inspector-stable-minimum")),
        (VideoStable::MOST_STABLE, t!("inspector-stable-most")),
    ]
}

/// How far the work on the clip is, `done` from 0 to 1.
fn processing(ui: &mut Ui, done: f32) {
    let percent = decimal(f64::from(done) * 100.0, 1);
    note(ui, &t!("inspector-processing", percent = percent));
}

/// Stabilize: on, it steadies the clip at a level, measuring the movie
/// first if the project has not; the measuring shows its progress here.
fn stabilize(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let level = shell.stable_level();
    let header = section(
        ui,
        state,
        "stabilize",
        t!("inspector-stabilize"),
        Some((level > 0, true)),
        false,
    );
    if header.toggled {
        let next = if level > 0 {
            0
        } else {
            cutlass_model::VideoStable::RECOMMENDED
        };
        send(shell, move |shell| shell.set_stable(next));
    }
    if !header.open || level <= 0 {
        return;
    }
    let progress = shell.stable_progress();
    body(ui, |ui| {
        if let Some(done) = progress {
            processing(ui, done);
        }
        let shown = stable_levels()
            .into_iter()
            .find(|(value, _)| *value == level)
            .map_or(t!("inspector-stable-recommended"), |(_, name)| name);
        let mut picked = None;
        label_row(ui, t!("inspector-level"), |ui| {
            let pick = egui::ComboBox::from_id_salt("stable-level")
                .selected_text(shown)
                .show_ui(ui, |ui| {
                    for (value, name) in stable_levels() {
                        if ui
                            .add(ui::Choice::new(value == level, name).wide())
                            .clicked()
                        {
                            picked = Some(value);
                        }
                    }
                });
            widgets::named_pick(&pick.response, t!("inspector-level"), shown);
        });
        if let Some(value) = picked.filter(|value| *value != level) {
            send(shell, move |shell| shell.set_stable(value));
        }
    });
}

/// The Enhance quality levels, as the stored level and the name shown.
const ENHANCE_LEVELS: [(i64, &str); 2] = [
    (cutlass_model::Algorithm::HD, "HD"),
    // i18n: not shown: the size's own sign, the same in every language.
    (cutlass_model::Algorithm::UHD, "UHD"),
];

/// Enhance quality: on, it makes the clip's enhanced copy at a level as a
/// job, unless the project has one; the job shows its progress here.
fn enhance_quality(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let level = shell.enhance_level();
    let header = section(
        ui,
        state,
        "enhance",
        t!("inspector-enhance"),
        Some((level > 0, true)),
        false,
    );
    if header.toggled {
        let next = if level > 0 {
            0
        } else {
            cutlass_model::Algorithm::HD
        };
        send(shell, move |shell| shell.set_enhance(next));
    }
    if !header.open || level <= 0 {
        return;
    }
    let progress = shell.enhance_progress();
    body(ui, |ui| {
        if let Some(done) = progress {
            processing(ui, done);
        }
        let shown = ENHANCE_LEVELS
            .iter()
            .find(|(value, _)| *value == level)
            .map_or("HD", |(_, name)| name);
        let mut picked = None;
        label_row(ui, t!("inspector-level"), |ui| {
            let pick = egui::ComboBox::from_id_salt("enhance-level")
                .selected_text(shown)
                .show_ui(ui, |ui| {
                    for (value, name) in ENHANCE_LEVELS {
                        if ui
                            .add(ui::Choice::new(value == level, name).wide())
                            .clicked()
                        {
                            picked = Some(value);
                        }
                    }
                });
            widgets::named_pick(&pick.response, t!("inspector-level"), shown);
        });
        if let Some(value) = picked.filter(|value| *value != level) {
            send(shell, move |shell| shell.set_enhance(value));
        }
    });
}

/// The Reduce image noise levels, as the stored level and the name shown.
fn denoise_levels() -> [(i64, &'static str); 2] {
    use cutlass_model::Algorithm;
    [
        (Algorithm::WEAK, t!("inspector-denoise-weak")),
        (Algorithm::STRONG, t!("inspector-denoise-strong")),
    ]
}

/// Reduce image noise: on, it makes the clip's denoised copy at a level as
/// a job, unless the project has one. With Enhance quality on as well, the
/// one copy is made under Enhance quality and shows its progress there.
fn reduce_noise(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let level = shell.denoise_level();
    let header = section(
        ui,
        state,
        "denoise",
        t!("inspector-denoise"),
        Some((level > 0, true)),
        false,
    );
    if header.toggled {
        let next = if level > 0 {
            0
        } else {
            cutlass_model::Algorithm::WEAK
        };
        send(shell, move |shell| shell.set_denoise(next));
    }
    if !header.open || level <= 0 {
        return;
    }
    let progress = shell.denoise_progress();
    body(ui, |ui| {
        if let Some(done) = progress {
            processing(ui, done);
        }
        let shown = denoise_levels()
            .into_iter()
            .find(|(value, _)| *value == level)
            .map_or(t!("inspector-denoise-weak"), |(_, name)| name);
        let mut picked = None;
        label_row(ui, t!("inspector-level"), |ui| {
            let pick = egui::ComboBox::from_id_salt("denoise-level")
                .selected_text(shown)
                .show_ui(ui, |ui| {
                    for (value, name) in denoise_levels() {
                        if ui
                            .add(ui::Choice::new(value == level, name).wide())
                            .clicked()
                        {
                            picked = Some(value);
                        }
                    }
                });
            widgets::named_pick(&pick.response, t!("inspector-level"), shown);
        });
        if let Some(value) = picked.filter(|value| *value != level) {
            send(shell, move |shell| shell.set_denoise(value));
        }
    });
}

/// Remove flicker: on, it makes the clip's copy with its brightness evened
/// out from frame to frame as a job, unless the project has one. It needs
/// no model. With another copy level on as well, the one copy is made
/// under that section and shows its progress there.
fn remove_flicker(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let level = shell.deflicker_level();
    let header = section(
        ui,
        state,
        "deflicker",
        t!("inspector-deflicker"),
        Some((level > 0, true)),
        false,
    );
    if header.toggled {
        let next = if level > 0 {
            0
        } else {
            cutlass_model::Algorithm::DEFLICKER_ON
        };
        send(shell, move |shell| shell.set_deflicker(next));
    }
    if !header.open || level <= 0 {
        return;
    }
    let progress = shell.deflicker_progress();
    body(ui, |ui| {
        if let Some(done) = progress {
            processing(ui, done);
        }
        note(ui, t!("inspector-deflicker-note"));
    });
}

/// Optical flow: on, it makes the clip's copy filled with frames made
/// between its own to a frame rate as a job, unless the project has one.
/// Apply to all gives every movie clip this clip's rate. With Enhance
/// quality or Reduce image noise on as well, the one copy is made under
/// that section and shows its progress there.
fn optical_flow(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let fps = shell.interpolate_level();
    let header = section(
        ui,
        state,
        "interpolate",
        t!("inspector-optical-flow"),
        Some((fps > 0, true)),
        false,
    );
    if header.toggled {
        let next = if fps > 0 {
            0
        } else {
            cutlass_model::Algorithm::FRAME_RATES[0]
        };
        send(shell, move |shell| shell.set_interpolate(next));
    }
    if !header.open || fps <= 0 {
        return;
    }
    let progress = shell.interpolate_progress();
    body(ui, |ui| {
        if let Some(done) = progress {
            processing(ui, done);
        }
        let mut picked = None;
        label_row(ui, t!("project-frame-rate"), |ui| {
            let pick = egui::ComboBox::from_id_salt("interpolate-rate")
                .selected_text(t!("inspector-fps", rate = fps))
                .show_ui(ui, |ui| {
                    for value in cutlass_model::Algorithm::FRAME_RATES {
                        if ui
                            .add(
                                ui::Choice::new(value == fps, t!("inspector-fps", rate = value))
                                    .wide(),
                            )
                            .clicked()
                        {
                            picked = Some(value);
                        }
                    }
                });
            widgets::named_pick(
                &pick.response,
                t!("project-frame-rate"),
                &t!("inspector-fps", rate = fps),
            );
        });
        if let Some(value) = picked.filter(|value| *value != fps) {
            send(shell, move |shell| shell.set_interpolate(value));
        }
        ui.add_space(6.0);
        if ui
            .add(ui::Button::new(t!("inspector-apply-all")).text_size(12.0))
            .on_hover_text(t!("inspector-optical-flow-all"))
            .clicked()
        {
            send(shell, move |shell| shell.set_interpolate_all(fps));
        }
    });
}

pub(super) fn opacity_slider(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
) {
    let opacity = (inspection.opacity * 100.0).round();
    let keys = pose_keys(shell, KeyedSetting::Opacity);
    let mut step = None;
    let changed = keyed_row(ui, keys.as_ref(), shell.playhead(), &mut step, |ui| {
        slider(
            ui,
            state,
            "opacity",
            t!("inspector-opacity"),
            opacity,
            0.0..=100.0,
            |v| format!("{v:.0}%"),
        )
    });
    if let Some(value) = changed {
        send(shell, |shell| shell.set_opacity(value / 100.0));
    }
    setting_step(shell, KeyedSetting::Opacity, step);
}

/// The selected clip's keys on the pose part `setting`, when it is a
/// picture or title, which has a pose to key.
fn pose_keys(shell: &Shell, setting: KeyedSetting) -> Option<cutlass_editor::ClipKeys> {
    shell.keys()?;
    shell.setting_keys(setting)
}

fn canvas(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState, inspection: &Inspection) {
    if !shell.crop_enabled() {
        later_row(ui, t!("inspector-canvas"));
        return;
    }
    let design = shell
        .letterbox_pattern()
        .map(|pattern| pattern.name.clone());
    let on = design.is_some() || !inspection.letterbox.is_empty();
    let header = section(
        ui,
        state,
        "canvas",
        t!("inspector-canvas"),
        Some((on, true)),
        false,
    );
    if header.toggled {
        let color = if on { "" } else { "#000000" };
        send(shell, |shell| shell.set_letterbox(color));
    }
    if header.open {
        body(ui, |ui| {
            if super::backgrounds::designs_shown(ui, state, design.is_some()) {
                super::backgrounds::designs(shell, ui, state, design.as_deref());
            } else {
                // A color kept under a design is not the one on screen.
                let color = if design.is_some() {
                    ""
                } else {
                    &inspection.letterbox
                };
                let keyed = on && design.is_none();
                let picked = setting_row(shell, ui, KeyedSetting::CanvasColor, keyed, |ui| {
                    color_row(ui, state, "canvas-color", t!("inspector-color"), color)
                });
                if let Some(color) = picked {
                    send(shell, |shell| shell.set_letterbox(&color));
                }
            }
            ui.add_space(6.0);
            let button = ui::Button::new(t!("inspector-apply-all"))
                .text_size(12.0)
                .tip(t!("inspector-canvas-all"));
            if ui.add(button).clicked() {
                send(shell, Shell::apply_letterbox_to_all);
            }
        });
    }
}

pub(super) fn sound_section(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
) {
    let header = section(
        ui,
        state,
        "sound",
        t!("inspector-basic"),
        Some((true, false)),
        true,
    );
    if header.reset {
        send(shell, Shell::reset_sound);
    }
    if header.open {
        body(ui, |ui| sound_sliders(shell, ui, state, inspection));
    }
}

fn sound_sliders(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
) {
    let db = (volume_db(inspection.volume) * 10.0).round() / 10.0;
    let keys = shell.setting_keys(KeyedSetting::Volume);
    let playhead = shell.playhead();
    let mut step = None;
    let changed = keyed_row(ui, keys.as_ref(), playhead, &mut step, |ui| {
        slider(
            ui,
            state,
            "volume",
            t!("inspector-volume"),
            db,
            SILENT_DB..=12.0,
            |v| format!("{v:.1}dB"),
        )
    });
    if let Some(value) = changed {
        send(shell, |shell| shell.set_volume_db(value));
    }
    setting_step(shell, KeyedSetting::Volume, step);
    if !shell.fade_enabled() {
        return;
    }
    let seconds = |micros: i64| (micros as f64 / 100_000.0).round() / 10.0;
    let fade_in = seconds(inspection.fade_in);
    if let Some(value) = slider(
        ui,
        state,
        "fade-in",
        t!("inspector-fade-in"),
        fade_in,
        0.0..=10.0,
        |v| format!("{v:.1}s"),
    ) {
        send(shell, |shell| shell.set_fade_in(value));
    }
    let fade_out = seconds(inspection.fade_out);
    if let Some(value) = slider(
        ui,
        state,
        "fade-out",
        t!("inspector-fade-out"),
        fade_out,
        0.0..=10.0,
        |v| format!("{v:.1}s"),
    ) {
        send(shell, |shell| shell.set_fade_out(value));
    }
}

/// Whose animations a tab offers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Motions {
    Video,
    Text,
    /// A sticker's, and a drawn shape's.
    Sticker,
}

impl Motions {
    /// The names shown on `page` (0 in, 1 out, 2 the third) of a clip whose
    /// animations are still to come.
    fn names(self, page: usize) -> Vec<&'static str> {
        match (self, page) {
            (Self::Video, 0) => vec![
                t!("inspector-motion-fade-in"),
                t!("inspector-motion-slide-up"),
                t!("inspector-motion-slide-down"),
                t!("inspector-motion-slide-left"),
                t!("inspector-motion-slide-right"),
                t!("inspector-motion-zoom-in"),
                t!("inspector-motion-pop"),
                t!("inspector-motion-spin"),
                t!("inspector-motion-wipe"),
                t!("inspector-motion-blur-in"),
                t!("inspector-motion-rise"),
                t!("inspector-motion-flip"),
            ],
            (Self::Video, 1) => vec![
                t!("inspector-motion-fade-out"),
                t!("inspector-motion-slide-up"),
                t!("inspector-motion-slide-down"),
                t!("inspector-motion-slide-left"),
                t!("inspector-motion-slide-right"),
                t!("inspector-motion-zoom-out"),
                t!("inspector-motion-shrink"),
                t!("inspector-motion-spin"),
                t!("inspector-motion-wipe"),
                t!("inspector-motion-blur-out"),
                t!("inspector-motion-fall"),
                t!("inspector-motion-flip"),
            ],
            (Self::Video, 2) => vec![
                t!("inspector-motion-shake"),
                t!("inspector-motion-pulse"),
                t!("inspector-motion-float"),
                t!("inspector-motion-bounce"),
                t!("inspector-motion-drift"),
                t!("inspector-motion-flicker"),
                t!("inspector-motion-swing"),
                t!("inspector-motion-breathe"),
            ],
            (Self::Text, 0) => vec![
                t!("inspector-motion-fade"),
                t!("inspector-motion-rise"),
                t!("inspector-motion-drop"),
                t!("inspector-motion-slide"),
                t!("inspector-motion-pop"),
                t!("inspector-motion-type-on"),
                t!("inspector-motion-blur"),
                t!("inspector-motion-spin"),
                t!("inspector-motion-bounce"),
                t!("inspector-motion-unfold"),
            ],
            (Self::Text, 1) => vec![
                t!("inspector-motion-fade"),
                t!("inspector-motion-rise"),
                t!("inspector-motion-drop"),
                t!("inspector-motion-slide"),
                t!("inspector-motion-shrink"),
                t!("inspector-motion-type-off"),
                t!("inspector-motion-blur"),
                t!("inspector-motion-spin"),
            ],
            (Self::Text, 2) => vec![
                t!("inspector-motion-pulse"),
                t!("inspector-motion-flicker"),
                t!("inspector-motion-float"),
                t!("inspector-motion-shake"),
                t!("inspector-motion-swing"),
                t!("inspector-motion-breathe"),
            ],
            (Self::Sticker, 0..=2) => vec![
                t!("inspector-motion-pop"),
                t!("inspector-motion-spin"),
                t!("inspector-motion-fade"),
            ],
            _ => Vec::new(),
        }
    }
}

/// The In, Out, and Combo or Loop slots, each a grid of animations that
/// starts with None. In, Out and Loop store the shared presets on a
/// picture or title, with a length (a loop's is one round); Combo is still
/// to come. `loops` says that the third slot is Loop.
pub(super) fn animation_tab(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    loops: bool,
    motions: Motions,
) {
    let third = if loops {
        t!("inspector-page-loop")
    } else {
        t!("inspector-page-combo")
    };
    let slots = [t!("inspector-page-in"), t!("inspector-page-out"), third];
    pages(ui, &slots, &mut state.page);
    let kind = match state.page {
        0 => Some(AnimType::In),
        1 => Some(AnimType::Out),
        2 if loops => Some(AnimType::Loop),
        _ => None,
    };
    if let Some(kind) = kind
        && let Some(animations) = shell.animations()
    {
        let letters = motions == Motions::Text;
        animation_side(shell, ui, state, &animations, kind, letters);
        return;
    }
    note(ui, t!("inspector-animations-later"));
    ui.add_enabled_ui(false, |ui| {
        let mut query = String::new();
        ui::Field::new(&mut query)
            .hint(t!("inspector-animations-search"))
            .icon("search")
            .width(ui.available_width() - 28.0)
            .show(ui);
    });
    let mut names = vec![t!("inspector-animation-none")];
    names.extend(motions.names(state.page));
    later_tiles(ui, &names);
    later_slider(ui, t!("inspector-duration"), 2.0, "2.0s");
}

/// `row` with `setting`'s own keyframe buttons at its end when `keyed`,
/// acting on a press of them. The row's own result.
pub(super) fn setting_row<R>(
    shell: &mut Shell,
    ui: &mut Ui,
    setting: KeyedSetting,
    keyed: bool,
    row: impl FnOnce(&mut Ui) -> R,
) -> R {
    let keys = if keyed {
        shell.setting_keys(setting)
    } else {
        None
    };
    let mut step = None;
    let inner = keyed_row(ui, keys.as_ref(), shell.playhead(), &mut step, row);
    setting_step(shell, setting, step);
    inner
}

/// Act on a press of `setting`'s keyframe buttons.
pub(super) fn setting_step(shell: &mut Shell, setting: KeyedSetting, step: Option<KeyStep>) {
    match step {
        Some(KeyStep::Back) => shell.step_setting_key(setting, false),
        Some(KeyStep::Toggle) => send(shell, |shell| shell.toggle_setting_key(setting)),
        Some(KeyStep::Forward) => shell.step_setting_key(setting, true),
        None => {}
    }
}

/// A press on a row's keyframe buttons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum KeyStep {
    Back,
    Toggle,
    Forward,
}

/// One ◀ ◆ ▶ button, and the gap between two.
const KEY_BUTTON: f32 = 20.0;
const KEY_GAP: f32 = 2.0;
/// The room the ◀ ◆ ▶ buttons take at a row's end.
const KEYS_WIDTH: f32 = 3.0 * KEY_BUTTON + 2.0 * KEY_GAP;

/// `row` with the keyframe buttons for its own setting at its end, when the
/// clip takes keys. Each row steps through and toggles only its setting's
/// keys.
pub(super) fn keyed_row<R>(
    ui: &mut Ui,
    keys: Option<&cutlass_editor::ClipKeys>,
    playhead: Micros,
    step: &mut Option<KeyStep>,
    row: impl FnOnce(&mut Ui) -> R,
) -> R {
    let Some(keys) = keys else {
        return row(ui);
    };
    ui.horizontal(|ui| {
        // The buttons follow the row after one item gap.
        let width = (ui.available_width() - KEYS_WIDTH - ui.spacing().item_spacing.x).max(80.0);
        let inner = ui
            .allocate_ui(Vec2::new(width, 30.0), |ui| {
                // A short row still takes its width, so the buttons line up
                // at the end of every row.
                ui.set_min_width(width);
                ui.vertical(row).inner
            })
            .inner;
        let pressed = crate::direction::island_here(ui, |ui| key_buttons(ui, keys, playhead));
        if let Some(pressed) = pressed {
            *step = Some(pressed);
        }
        inner
    })
    .inner
}

/// `row` as wide as a keyed row's, so a setting that takes no keys lines
/// up with those that do.
pub(super) fn unkeyed_row<R>(ui: &mut Ui, row: impl FnOnce(&mut Ui) -> R) -> R {
    ui.horizontal(|ui| {
        let width = (ui.available_width() - KEYS_WIDTH - ui.spacing().item_spacing.x).max(80.0);
        ui.allocate_ui(Vec2::new(width, 30.0), |ui| {
            ui.set_min_width(width);
            ui.vertical(row).inner
        })
        .inner
    })
    .inner
}

/// ◀ to the key before the playhead, ◆ to key here or unkey, ▶ to the key
/// after. The diamond is filled on a key; an arrow is faint with no key
/// that way.
fn key_buttons(ui: &mut Ui, keys: &cutlass_editor::ClipKeys, playhead: Micros) -> Option<KeyStep> {
    let mut pressed = None;
    let on = keys.here.is_some();
    let buttons = [
        (
            KeyStep::Back,
            keys.before(playhead).is_some(),
            t!("inspector-key-previous"),
        ),
        (
            KeyStep::Toggle,
            true,
            if on {
                t!("inspector-key-remove")
            } else {
                t!("inspector-key-add")
            },
        ),
        (
            KeyStep::Forward,
            keys.after(playhead).is_some(),
            t!("inspector-key-next"),
        ),
    ];
    ui.spacing_mut().item_spacing.x = KEY_GAP;
    for (which, live, tip) in buttons {
        if key_button(ui, which, on, live, tip) {
            pressed = Some(which);
        }
    }
    pressed
}

pub(super) fn key_button(ui: &mut Ui, which: KeyStep, on: bool, live: bool, tip: &str) -> bool {
    let sense = if live { Sense::click() } else { Sense::hover() };
    let (rect, response) = ui.allocate_exact_size(Vec2::new(KEY_BUTTON, 24.0), sense);
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, live, tip));
    let color = if !live {
        tokens::FAINT
    } else if response.hovered() {
        tokens::TEXT
    } else {
        tokens::MUTED
    };
    let c = rect.center();
    let painter = ui.painter();
    match which {
        KeyStep::Back | KeyStep::Forward => {
            let toward = if which == KeyStep::Back { -1.0 } else { 1.0 };
            let points = vec![
                c + Vec2::new(4.0 * toward, 0.0),
                c + Vec2::new(-3.0 * toward, -4.5),
                c + Vec2::new(-3.0 * toward, 4.5),
            ];
            painter.add(egui::Shape::convex_polygon(points, color, Stroke::NONE));
        }
        KeyStep::Toggle => {
            let points = vec![
                c + Vec2::new(0.0, -6.0),
                c + Vec2::new(6.0, 0.0),
                c + Vec2::new(0.0, 6.0),
                c + Vec2::new(-6.0, 0.0),
            ];
            let (fill, edge) = if on {
                (tokens::ACCENT, tokens::ACCENT)
            } else {
                (Color32::TRANSPARENT, color)
            };
            painter.add(egui::Shape::convex_polygon(
                points,
                fill,
                Stroke::new(1.2, edge),
            ));
        }
    }
    response.on_hover_text(tip).clicked()
}

/// The Graphs row for the span of keys the playhead is in: None, then
/// each curve drawn in its tile, the one easing the span outlined. A
/// press answers the curve to ease along, or `None` inside for none.
/// The pose parts the Graphs row can ease, and their names on its chips.
fn eased_parts() -> [(KeyedSetting, &'static str); 4] {
    [
        (KeyedSetting::Position, t!("inspector-position")),
        (KeyedSetting::Scale, t!("inspector-scale")),
        (KeyedSetting::Rotation, t!("inspector-rotate")),
        (KeyedSetting::Opacity, t!("inspector-opacity")),
    ]
}

/// A chip for each of `eased` (a setting and its chip's name) with keys
/// on both sides of the playhead, and the Graphs row for the one picked: a
/// curve eases that setting's keys only.
pub(super) fn ease_rows(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    eased: &[(KeyedSetting, &'static str)],
) {
    let parts: Vec<(KeyedSetting, &str, cutlass_editor::ClipKeys)> = eased
        .iter()
        .copied()
        .filter_map(|(part, name)| {
            let keys = shell.setting_keys(part)?;
            keys.span.is_some().then_some((part, name, keys))
        })
        .collect();
    let Some(first) = parts.first().map(|(part, _, _)| *part) else {
        return;
    };
    let picked = state
        .ease_part
        .filter(|part| parts.iter().any(|(each, _, _)| each == part))
        .unwrap_or(first);
    if parts.len() > 1 {
        ui.add_space(ROW_GAP);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            for (part, name, _) in &parts {
                let chip = ui::Button::new(*name)
                    .on(*part == picked)
                    .text_size(12.0)
                    .radius(12);
                if ui
                    .add(chip)
                    .on_hover_text(t!("inspector-ease", setting = *name))
                    .clicked()
                {
                    state.ease_part = Some(*part);
                }
            }
        });
    }
    let Some((_, _, keys)) = parts.iter().find(|(part, _, _)| *part == picked) else {
        return;
    };
    if ui
        .add(ui::Choice::new(
            // i18n: not shown: the graph resource name stored in the project.
            keys.graph.as_deref() == Some("Custom"),
            t!("inspector-custom-curve"),
        ))
        .clicked()
    {
        state.curves.pick(picked.names().first().copied());
        send(shell, Shell::toggle_curve_editor);
    }
    if let Some(graph) = graph_row(ui, keys, false) {
        send(shell, |shell| shell.ease_setting_keys(picked, graph));
    }
}

pub(super) fn graph_row(
    ui: &mut Ui,
    keys: &cutlass_editor::ClipKeys,
    editing: bool,
) -> Option<Option<String>> {
    let mut picked = None;
    ui.add_space(ROW_GAP);
    row_label(
        ui,
        if editing {
            t!("inspector-page-presets")
        } else {
            t!("inspector-graphs")
        },
    );
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::splat(6.0);
        let straight = cutlass_editor::KeyGraph {
            name: String::new(),
            points: vec![(0.0, 0.0), (1.0, 1.0)],
        };
        let curves = std::iter::once((None, straight)).chain(
            cutlass_editor::key_graphs()
                .into_iter()
                .map(|graph| (Some(graph.name.clone()), graph)),
        );
        for (name, graph) in curves {
            // In the editor Reset already removes the graph. Avoid showing
            // identical tiles for a straight line and the Linear preset.
            if editing && name.is_none() {
                continue;
            }
            let on = name == keys.graph
                || (editing
                    && keys.graph.is_none()
                    && graph.name == cutlass_model::GRAPH_PRESETS[0].name);
            let (rect, response) = ui.allocate_exact_size(Vec2::new(48.0, 40.0), Sense::click());
            let painter = ui.painter();
            painter.rect_filled(rect, CornerRadius::same(6), BOX);
            if on {
                painter.rect_stroke(
                    rect,
                    CornerRadius::same(6),
                    Stroke::new(tokens::SELECTED_EDGE * 2.0, tokens::ACCENT),
                    egui::StrokeKind::Inside,
                );
            }
            let inner = rect.shrink(9.0);
            let line: Vec<egui::Pos2> = graph
                .points
                .iter()
                .map(|&(x, y)| {
                    egui::pos2(
                        inner.left() + inner.width() * x as f32,
                        inner.bottom() - inner.height() * y as f32,
                    )
                })
                .collect();
            crate::direction::upright(painter, inner, |painter| {
                painter.line(line, Stroke::new(1.5, tokens::TEXT));
            });
            let tip = name.as_deref().unwrap_or(t!("inspector-graph-none"));
            widgets::named_choice(&response, tip, on);
            if response.on_hover_text(tip).clicked() && !on {
                picked = Some(name);
            }
        }
    });
    ui.add_space(ROW_GAP);
    picked
}

/// One side's grid: None, then each preset of that side (a title's letter
/// animations only with `letters`), the chosen one outlined; then the chosen one's length, which previews as it drags.
fn animation_side(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    animations: &cutlass_editor::ClipAnimations,
    kind: AnimType,
    letters: bool,
) {
    let chosen = match kind {
        AnimType::In => &animations.enter,
        AnimType::Out => &animations.leave,
        _ => &animations.looped,
    };
    let chosen_id = chosen.as_ref().map(|side| side.resource_id.as_str());
    let mut picked = None;
    ui.add_space(8.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::splat(6.0);
        let presets = animations.choices(kind, letters).into_iter();
        let tiles = std::iter::once((t!("inspector-animation-none"), None)).chain(
            presets.map(|preset| (preset.name, Some((preset.resource_id, preset.duration)))),
        );
        for (name, preset) in tiles {
            let on = preset.map(|(id, _)| id) == chosen_id;
            let stroke = if on {
                Stroke::new(tokens::SELECTED_EDGE * 2.0, tokens::ACCENT)
            } else {
                Stroke::NONE
            };
            let tile = egui::Button::new(RichText::new(name).size(11.0))
                .fill(BOX)
                .stroke(stroke);
            if ui.add_sized([64.0, 48.0], tile).clicked() && !on {
                picked = Some(preset);
            }
        }
    });
    if let Some(preset) = picked {
        let (id, duration) = preset.map_or((None, Micros(0)), |(id, duration)| {
            (Some(id.to_owned()), duration)
        });
        send(shell, |shell| shell.set_animation(kind, id, duration));
        return;
    }
    let Some(side) = chosen else {
        return;
    };
    ui.add_space(8.0);
    let seconds = side.duration.0 as f64 / 1e6;
    let longest = animations
        .choices(kind, letters)
        .into_iter()
        .find(|preset| preset.resource_id == side.resource_id)
        .map_or(animations.length, |preset| {
            preset.longest(animations.length)
        });
    let longest = (longest.0 as f64 / 1e6).max(0.1);
    let (key, label) = match kind {
        AnimType::In => ("anim-in", t!("inspector-duration")),
        AnimType::Out => ("anim-out", t!("inspector-duration")),
        _ => ("anim-loop", t!("inspector-speed")),
    };
    if let Some(value) = slider(ui, state, key, label, seconds, 0.1..=longest, |v| {
        format!("{v:.1}s")
    }) {
        let id = side.resource_id.clone();
        let duration = Micros((value * 1e6).round() as i64);
        send(shell, |shell| shell.set_animation(kind, Some(id), duration));
    }
}

/// The Adjust tab of a picture: the color rows, each to come.
fn adjust_tab(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState, inspection: &Inspection) {
    pages(
        ui,
        &[
            t!("inspector-basic"),
            t!("inspector-page-hsl"),
            t!("inspector-page-curves"),
            t!("inspector-page-wheels"),
            t!("inspector-page-mask"),
        ],
        &mut state.page,
    );
    if colour_page(shell, ui, state, inspection) {
        return;
    }
    // These measure the clip's own frames, and a 3D model has none.
    if shell.model_look().is_none() {
        auto_adjust(shell, ui, state);
        color_match(shell, ui, state);
        color_correction(shell, ui, state, inspection);
    }
    lut_section(shell, ui, state, inspection);
    adjust_sliders(shell, ui, state, inspection);
    ui.add_space(8.0);
    ui.horizontal(|ui| {
        let button = ui::Button::new(t!("inspector-apply-all"))
            .text_size(12.0)
            .tip(t!("inspector-grade-all"));
        if ui.add(button).clicked() {
            send(shell, Shell::apply_grade_to_all);
        }
        let keep = ui::Button::new(t!("inspector-save-preset"))
            .text_size(12.0)
            .tip(t!("inspector-grade-save"));
        if ui.add_enabled(shell.can_save_grade(), keep).clicked() {
            send(shell, Shell::save_grade_preset);
        }
    });
    grade_presets(shell, ui);
}

/// The colour presets kept with "Save as preset": a click gives the clip
/// one, and a right click forgets it.
fn grade_presets(shell: &mut Shell, ui: &mut Ui) {
    if shell.saved_grades().is_empty() {
        return;
    }
    ui.add_space(8.0);
    ui.label(
        RichText::new(t!("inspector-grade-saved"))
            .size(12.0)
            .color(tokens::MUTED),
    );
    ui.add_space(4.0);
    let names: Vec<String> = shell
        .saved_grades()
        .iter()
        .map(|grade| grade.name.clone())
        .collect();
    let mut picked = None;
    let mut forget = None;
    ui.horizontal_wrapped(|ui| {
        for (index, name) in names.iter().enumerate() {
            let response = ui.add(
                ui::Button::new(name)
                    .text_size(12.0)
                    .tip(t!("inspector-grade-saved-tip")),
            );
            if response.clicked() {
                picked = Some(index);
            }
            response.context_menu(|ui| {
                if ui.button(t!("action-delete")).clicked() {
                    forget = Some(index);
                    ui.close();
                }
            });
        }
    });
    if let Some(index) = picked {
        send(shell, |shell| shell.set_grade_preset(index));
    }
    if let Some(index) = forget {
        send(shell, |shell| shell.delete_grade_preset(index));
    }
}

/// Color correction: the switch measures the picture's colour cast and
/// exposure and corrects them, leaving the sliders; Intensity says how
/// much of the correction plays.
fn color_correction(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
) {
    let on = inspection.correction.is_some();
    let header = section(
        ui,
        state,
        "color-correction",
        t!("inspector-correction"),
        Some((on, true)),
        false,
    );
    if header.toggled {
        send(shell, Shell::toggle_color_correction);
    }
    if !header.open {
        return;
    }
    body(ui, |ui| {
        ui.label(
            RichText::new(t!("inspector-correction-note"))
                .size(12.0)
                .color(tokens::MUTED),
        );
        ui.add_space(ROW_GAP);
        let shown = f64::from(inspection.correction.unwrap_or(0.8)) * 100.0;
        let moved = ui
            .add_enabled_ui(on, |ui| {
                slider(
                    ui,
                    state,
                    "correction-intensity",
                    t!("inspector-intensity"),
                    shown.round(),
                    1.0..=100.0,
                    |v| format!("{v:.0}%"),
                )
            })
            .inner;
        if let Some(value) = moved {
            send(shell, |shell| shell.set_correction_intensity(value / 100.0));
        }
    });
}

/// Auto adjust: Apply evens out the clip's exposure, contrast and colour
/// cast in one step. How strongly comes later.
fn auto_adjust(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let header = section(
        ui,
        state,
        "auto-adjust",
        t!("inspector-auto-adjust"),
        None,
        false,
    );
    if !header.open {
        return;
    }
    body(ui, |ui| {
        ui.horizontal(|ui| {
            row_label(ui, "");
            if ui
                .add(ui::Button::new(t!("inspector-apply")).text_size(12.0))
                .on_hover_text(t!("inspector-auto-adjust-tip"))
                .clicked()
            {
                send(shell, Shell::auto_adjust);
            }
        });
        ui.add_space(ROW_GAP);
        super::audio::later_value(ui, t!("inspector-intensity"), 80.0);
    });
}

/// Color match: pick another clip and this one takes its colours. A still
/// picked from the clip or an imported image, and how strongly, come later.
fn color_match(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let header = section(ui, state, "color-match", t!("inspector-match"), None, false);
    if !header.open {
        return;
    }
    let choices = shell.match_choices();
    let mut matched = None;
    body(ui, |ui| {
        ui.label(
            RichText::new(t!("inspector-match-note"))
                .size(12.0)
                .color(tokens::MUTED),
        );
        ui.add_space(ROW_GAP);
        label_row(ui, t!("inspector-tab-clip"), |ui| {
            ui.add_enabled_ui(!choices.is_empty(), |ui| {
                let pick = egui::ComboBox::from_id_salt("color-match")
                    .selected_text(RichText::new(t!("inspector-match-pick")).size(12.0))
                    .show_ui(ui, |ui| {
                        for (id, name) in &choices {
                            if ui.add(ui::Choice::new(false, name).wide()).clicked() {
                                matched = Some(id.clone());
                            }
                        }
                    });
                widgets::named_pick(
                    &pick.response,
                    t!("inspector-tab-clip"),
                    t!("inspector-match-pick"),
                );
                pick.response
                    .on_disabled_hover_text(t!("inspector-match-none"));
            });
        });
        ui.add_space(ROW_GAP);
        ui.add_enabled_ui(false, |ui| {
            ui.horizontal(|ui| {
                let (rect, response) =
                    ui.allocate_exact_size(Vec2::splat(CATALOG_TILE), Sense::click());
                response.widget_info(|| {
                    egui::WidgetInfo::labeled(
                        egui::Role::Button,
                        false,
                        t!("inspector-match-import"),
                    )
                });
                tile_frame(ui, rect, &response, false);
                let (centre, arm) = (rect.center(), 12.0);
                let stroke = Stroke::new(2.0, tokens::MUTED);
                ui.painter().line_segment(
                    [centre - Vec2::new(arm, 0.0), centre + Vec2::new(arm, 0.0)],
                    stroke,
                );
                ui.painter().line_segment(
                    [centre - Vec2::new(0.0, arm), centre + Vec2::new(0.0, arm)],
                    stroke,
                );
                later_badge(ui);
            });
        })
        .response
        .on_disabled_hover_text(later());
        ui.add_space(ROW_GAP);
        super::audio::later_value(ui, t!("inspector-intensity"), 80.0);
    });
    if let Some(reference) = matched {
        send(shell, |shell| shell.match_colour(&reference));
    }
}

fn colour_page(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
) -> bool {
    match state.page {
        0 => return false,
        1 => super::grade::hsl_page(shell, ui, state, inspection),
        2 => super::grade::curves_page(shell, ui, state, inspection),
        3 => super::grade::wheels_page(shell, ui, state, inspection),
        _ => super::mask::mask_page(shell, ui, state, true),
    }
    true
}

/// The Cutout page: chroma key, with the cutouts that need a model marked
/// for later.
/// The LUT section: the switch takes the LUT off or asks for a file; the
/// body names the table, picks another, and sets its strength.
fn lut_section(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
) {
    let on = inspection.lut.is_some();
    let header = section(
        ui,
        state,
        "lut",
        t!("inspector-lut"),
        Some((on, true)),
        false,
    );
    if header.toggled {
        if on {
            send(shell, Shell::remove_lut);
        } else {
            state.wants_lut = true;
            state.open.insert("lut".to_owned());
        }
    }
    if !header.open && !state.open.contains("lut") {
        return;
    }
    body(ui, |ui| {
        ui.horizontal(|ui| {
            row_label(ui, t!("inspector-name"));
            let name = inspection
                .lut
                .as_ref()
                .map_or(t!("inspector-lut-none"), |(name, _)| name.as_str());
            ui.label(RichText::new(name).size(12.0).color(Color32::WHITE));
            if ui
                .add(ui::Button::new(t!("inspector-lut-choose")).text_size(12.0))
                .clicked()
            {
                state.wants_lut = true;
            }
        });
        ui.add_space(ROW_GAP);
        if let Some((_, strength)) = &inspection.lut {
            let stored = (f64::from(*strength) * 100.0).round();
            let changed = setting_row(shell, ui, KeyedSetting::LutStrength, true, |ui| {
                slider(
                    ui,
                    state,
                    "lut-strength",
                    t!("inspector-intensity"),
                    stored,
                    0.0..=100.0,
                    |v| format!("{v:.0}"),
                )
            });
            if let Some(value) = changed {
                send(shell, |shell| shell.set_lut_strength(value / 100.0));
            }
        }
        let has_lut = inspection.lut.is_some();
        let protect = inspection.lut_skin;
        let clicked = ui
            .add_enabled_ui(has_lut, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(RichText::new(t!("inspector-lut-skin")).size(12.0));
                        ui.label(
                            RichText::new(t!("inspector-lut-skin-note"))
                                .size(11.0)
                                .color(tokens::MUTED),
                        );
                    });
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        check_box(ui, protect, t!("inspector-lut-skin")).clicked()
                    })
                    .inner
                })
                .inner
            })
            .inner;
        if clicked {
            send(shell, |shell| shell.set_lut_skin(!protect));
        }
    });
}

/// The Adjust section: a switch that resets every slider, and the sliders.
fn adjust_sliders(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
) {
    let on = !inspection.adjust.is_identity();
    let header = section(
        ui,
        state,
        "adjust",
        t!("inspector-tab-adjust"),
        Some((on, true)),
        false,
    );
    if header.toggled {
        if on {
            send(shell, Shell::reset_adjust);
        } else {
            state.open.insert("adjust".to_owned());
        }
    }
    if !header.open && !state.open.contains("adjust") {
        return;
    }
    use cutlass_effects::AdjustKey as Key;
    // Grouped as the reference groups them; Brightness and Hue, which it
    // does not show, sit with their kind.
    let groups: [(&str, &[Key]); 3] = [
        (
            t!("inspector-adjust-color"),
            &[Key::Temperature, Key::Tint, Key::Saturation, Key::Hue],
        ),
        (
            t!("inspector-adjust-lightness"),
            &[
                Key::Exposure,
                Key::Brightness,
                Key::Contrast,
                Key::Highlights,
                Key::Shadows,
                Key::Whites,
                Key::Blacks,
                Key::Brilliance,
            ],
        ),
        (
            t!("inspector-adjust-effects"),
            &[
                Key::Sharpen,
                Key::Clarity,
                Key::Grain,
                Key::Fade,
                Key::Vignette,
            ],
        ),
    ];
    body(ui, |ui| {
        for (title, keys) in groups {
            ui.add_space(4.0);
            ui.label(RichText::new(title).size(12.0).color(tokens::MUTED));
            divider(ui);
            for key in keys {
                adjust_row(shell, ui, state, inspection, *key, key.label());
            }
        }
    });
}

/// One Adjust slider named `label`, with its own keyframe buttons.
fn adjust_row(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
    key: cutlass_effects::AdjustKey,
    label: &str,
) {
    let setting = KeyedSetting::Adjust(key);
    let keys = shell.setting_keys(setting);
    let mut step = None;
    let stored = (f64::from(inspection.adjust.get(key)) * 100.0).round();
    let low = f64::from(key.min()) * 100.0;
    let id = format!("adjust-{}", key.kind());
    let changed = keyed_row(ui, keys.as_ref(), shell.playhead(), &mut step, |ui| {
        slider(ui, state, &id, label, stored, low..=100.0, |v| {
            format!("{v:.0}")
        })
    });
    if let Some(value) = changed {
        send(shell, |shell| shell.set_adjust(key, value / 100.0));
    }
    setting_step(shell, setting, step);
}

// The text panel's Basic page.

fn text_basic(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
    caption: bool,
) {
    body(ui, |ui| {
        if caption && !inspection.words.text.is_empty() {
            caption_paragraphs(shell, ui, state);
            egui::CollapsingHeader::new(RichText::new(t!("inspector-words")).size(12.0))
                .id_salt("caption words")
                .show(ui, |ui| caption_words(shell, ui, state, inspection));
            #[allow(clippy::cast_precision_loss)]
            let stored = inspection.caption_stagger_ms as f64;
            #[allow(clippy::cast_precision_loss)]
            let most = cutlass_session::MAX_CAPTION_STAGGER_MS as f64;
            if let Some(value) = slider(
                ui,
                state,
                // i18n: not shown: what the dragged value is kept under.
                "caption stagger",
                t!("inspector-stagger"),
                stored,
                0.0..=most,
                |value| format!("{value:.0} ms"),
            ) {
                #[allow(clippy::cast_possible_truncation)]
                let millis = value.round() as i64;
                send(shell, |shell| shell.set_caption_stagger(millis));
            }
            // Only a style that marks words in a colour has one to choose.
            if !inspection.caption_style_accent.is_empty() {
                let shown = if inspection.caption_accent.is_empty() {
                    &inspection.caption_style_accent
                } else {
                    &inspection.caption_accent
                };
                let chosen = !inspection.caption_accent.is_empty();
                let mut reset = false;
                let picked = color_row_with(
                    ui,
                    state,
                    "caption-accent",
                    t!("inspector-accent"),
                    shown,
                    |ui| {
                        reset = chosen
                            && icon_toggle(ui, "reset", t!("inspector-accent-reset"), false)
                                .clicked();
                    },
                );
                if reset {
                    send(shell, |shell| shell.set_caption_accent(""));
                } else if let Some(color) = picked {
                    send(shell, |shell| shell.set_caption_accent(&color));
                }
            }
        } else {
            words_box(shell, ui, state);
        }
        font_row(shell, ui, state, inspection);
        font_axis_rows(shell, ui, state);
        font_feature_rows(shell, ui, state);
        let size = inspection.text_size.round();
        let changed = setting_row(
            shell,
            ui,
            KeyedSetting::TextStyle(Style::Size),
            true,
            |ui| {
                slider(
                    ui,
                    state,
                    "font-size",
                    t!("inspector-size"),
                    size,
                    1.0..=cutlass_model::MAX_TEXT_SIZE,
                    |v| format!("{v:.0}"),
                )
            },
        );
        if let Some(value) = changed {
            send(shell, |shell| shell.set_text_size(value));
        }
        pattern_row(shell, ui, state, inspection);
        slant_row(shell, ui, state);
        label_row(ui, t!("inspector-case"), |ui| {
            for (label, tip, case) in [
                ("TT", t!("inspector-case-upper"), LetterCase::Upper),
                ("tt", t!("inspector-case-lower"), LetterCase::Lower),
                ("Tt", t!("inspector-case-title"), LetterCase::Title),
            ] {
                if ui
                    .add(ui::Button::new(label).text_size(12.0))
                    .on_hover_text(tip)
                    .clicked()
                {
                    send(shell, |shell| shell.set_text_case(case));
                }
            }
        });
        // With letters selected in the text box the row shows and paints
        // theirs; else the whole text's, which can be keyed.
        if let Some((start, end)) = state.text_selection.filter(|_| !caption) {
            let stored = shell
                .text_range_color(start, end)
                .unwrap_or_else(|| inspection.text_color.clone());
            let row = ui.scope(|ui| {
                color_row(
                    ui,
                    state,
                    "text-range-color",
                    t!("inspector-color"),
                    &stored,
                )
            });
            state.color_rect = Some(row.response.rect);
            if let Some(color) = row.inner {
                send(shell, |shell| {
                    shell.set_text_range_color(start, end, &color)
                });
                reselect(ui, state, start, end);
            }
        } else {
            let keys = shell.setting_keys(KeyedSetting::TextColor);
            let playhead = shell.playhead();
            let mut step = None;
            let picked = keyed_row(ui, keys.as_ref(), playhead, &mut step, |ui| {
                color_row(
                    ui,
                    state,
                    "text-color",
                    t!("inspector-color"),
                    &inspection.text_color,
                )
            });
            if let Some(color) = picked {
                send(shell, |shell| shell.set_text_color(&color));
            }
            setting_step(shell, KeyedSetting::TextColor, step);
        }
        if !caption {
            gradient_rows(shell, ui, state, inspection);
        }
        spacing_row(shell, ui, state, inspection);
        let (width, _) = setting_row(
            shell,
            ui,
            KeyedSetting::TextStyle(Style::LineWidth),
            true,
            |ui| {
                pair_row(
                    ui,
                    state,
                    t!("inspector-line-width"),
                    ("px", inspection.line_width.round()),
                    ("", f64::NAN),
                )
            },
        );
        if let Some(value) = width {
            send(shell, |shell| shell.set_line_width(value.max(0.0)));
        }
        alignment_row(shell, ui, inspection);
        preset_styles(shell, ui);
    });
    if caption {
        transform(shell, ui, state, inspection);
    } else {
        position_size(shell, ui, state, inspection, Turn::Plane);
    }
    blend(shell, ui, state, inspection, false);
    super::track_matte::track_matte(shell, ui, state);
    if let Some(look) = shell.text_look() {
        text_parts(shell, ui, state, &look);
    }
    if !caption {
        typing_section(shell, ui, state, inspection);
        super::template::template_section(shell, ui, state, super::template::MarkKind::Text);
    }
}

fn words_box(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let stored = shell.text_words().unwrap_or_default();
    let text = state.fields.entry("words".to_owned()).or_default();
    let response = ui::Field::multiline(text, 3)
        .name(t!("inspector-words-field"))
        .show(ui)
        .response;
    let focused = response.has_focus();
    let typed = text.clone();
    if super::commits(ui, &response) && *text != stored {
        let content = text.clone();
        send(shell, |shell| shell.set_text(content));
    } else if !focused {
        stored.clone_into(text);
    }
    state.words_box = Some(response.id);
    if focused {
        // The letters selected, to style on their own.
        state.text_selection = egui::TextEdit::load_state(ui.ctx(), response.id)
            .and_then(|edit| edit.cursor.char_range())
            .map(|range| range.as_sorted_char_range())
            .filter(|range| !range.is_empty())
            .map(|range| (range.start.0, range.end.0));
        // Bold, italic and underline from the keyboard, as in any editor.
        let pressed = |ui: &mut Ui, key: egui::Key| {
            ui.input_mut(|input| input.consume_key(egui::Modifiers::COMMAND, key))
        };
        let part = if pressed(ui, egui::Key::B) {
            Some(PatternPart::Bold)
        } else if pressed(ui, egui::Key::I) {
            Some(PatternPart::Italic)
        } else if pressed(ui, egui::Key::U) {
            Some(PatternPart::Underline)
        } else {
            None
        };
        if let Some(part) = part {
            // What was typed is kept first, so the letters are counted in
            // the words as they now are.
            if typed != stored {
                send(shell, |shell| shell.set_text(typed));
            }
            toggle_pattern(shell, state.text_selection, part);
        }
    } else if response.lost_focus() {
        // A click on the Pattern row keeps the selection, for the row to
        // style; a click anywhere else lets it go.
        let at = ui.input(|input| input.pointer.interact_pos());
        let on_pattern = [state.pattern_rect, state.color_rect]
            .into_iter()
            .flatten()
            .any(|row| at.is_some_and(|at| row.contains(at)));
        if !on_pattern {
            state.text_selection = None;
        }
    }
    ui.add_space(6.0);
}

/// One of the three parts of a text's pattern.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PatternPart {
    Bold,
    Italic,
    Underline,
}

/// Turn `part` on or off: for the `selected` letters of the picked title
/// when there are some, else for the whole text.
fn toggle_pattern(shell: &mut Shell, selected: Option<(usize, usize)>, part: PatternPart) {
    let Some(inspection) = shell.inspection() else {
        return;
    };
    let whole = inspection.text_pattern;
    let now = selected
        .and_then(|(start, end)| shell.text_range_pattern(start, end))
        .unwrap_or(whole);
    let on = match part {
        PatternPart::Bold => !now.bold,
        PatternPart::Italic => !now.italic,
        PatternPart::Underline => !now.underline,
    };
    match selected {
        Some((start, end)) => {
            let mut change = cutlass_model::PatternChange::default();
            match part {
                PatternPart::Bold => change.bold = Some(on),
                PatternPart::Italic => change.italic = Some(on),
                PatternPart::Underline => change.underline = Some(on),
            }
            send(shell, |shell| {
                shell.set_text_range_pattern(start, end, change)
            });
        }
        None => {
            let mut pattern = whole;
            match part {
                PatternPart::Bold => pattern.bold = on,
                PatternPart::Italic => pattern.italic = on,
                PatternPart::Underline => pattern.underline = on,
            }
            send(shell, |shell| shell.set_text_pattern(pattern));
        }
    }
}

/// One field per paragraph, "The N paragraph", each a page or line of the
/// caption as it shows. Typing over one rematches only its words.
fn caption_paragraphs(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let paragraphs = shell.caption_paragraphs();
    let mut edited = None;
    for (index, paragraph) in paragraphs.iter().enumerate() {
        ui.add_space(6.0);
        ui.label(
            RichText::new(t!("inspector-paragraph", number = index + 1))
                .size(12.0)
                .strong()
                .color(tokens::TEXT),
        );
        let text = state
            .fields
            // i18n: not shown: what the typed text is kept under.
            .entry(format!("paragraph {index}"))
            .or_default();
        let response = ui::Field::new(text)
            .name(t!("inspector-paragraph-field", number = index + 1))
            .show(ui)
            .response;
        if super::commits(ui, &response) && *text != paragraph.text {
            edited = Some((index, text.clone()));
        } else if !response.has_focus() {
            paragraph.text.clone_into(text);
        }
    }
    ui.add_space(6.0);
    if let Some((index, text)) = edited {
        send(shell, |shell| shell.set_caption_paragraph(index, &text));
    }
}

/// One row per recognized word: its time and its letters. A word keeps
/// its time when its letters change.
fn caption_words(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
) {
    let columns = &inspection.words;
    let count = columns.text.len();
    for (index, word) in columns.text.iter().enumerate() {
        // A line break shows as a rule between the lines' words.
        if word == cutlass_editor::LINE_BREAK {
            ui.separator();
            continue;
        }
        let start = columns.start_time.get(index).copied().unwrap_or_default();
        // i18n: not shown: what the typed text is kept under.
        let text = state.fields.entry(format!("word {index}")).or_default();
        let mut edited = None;
        let mut join = false;
        let mut line = false;
        let mut mark = None;
        label_row(ui, &format!("{:.2} s", start as f64 / 1000.0), |ui| {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let marked = inspection.caption_keywords.contains(&index);
                if ui
                    .add(ui::Button::icon("star").icon_size(12.0).on(marked))
                    .on_hover_text(if marked {
                        t!("inspector-word-keyword-off")
                    } else {
                        t!("inspector-word-keyword-on")
                    })
                    .clicked()
                {
                    mark = Some(!marked);
                }
                let next_is_word = columns
                    .text
                    .get(index + 1)
                    .is_some_and(|next| next != cutlass_editor::LINE_BREAK);
                join = ui
                    .add_enabled(
                        index + 1 < count && next_is_word,
                        ui::Button::new("+").text_size(11.0),
                    )
                    .on_hover_text(t!("inspector-word-join"))
                    .clicked();
                let broken = cutlass_editor::breaks_before(columns, index);
                line = ui
                    // A pilcrow: the fonts have no return arrow to write.
                    .add_enabled(index > 0, ui::Button::new("¶").text_size(11.0).on(broken))
                    .on_hover_text(if broken {
                        t!("inspector-line-join")
                    } else {
                        t!("inspector-line-new")
                    })
                    .clicked();
                #[allow(clippy::cast_precision_loss)]
                let seconds = decimal(start as f64 / 1000.0, 2);
                let response = ui::Field::new(text)
                    .name(t!("inspector-word-at", seconds = seconds))
                    .show(ui)
                    .response;
                if super::commits(ui, &response) && text != word {
                    edited = Some(text.clone());
                }
                if !response.has_focus() {
                    word.clone_into(text);
                }
            });
        });
        if let Some(on) = mark {
            send(shell, |shell| shell.set_caption_keyword(index, on));
        } else if let Some(value) = edited {
            send(shell, |shell| shell.set_caption_word(index, &value));
        } else if join {
            send(shell, |shell| shell.join_caption_words(index));
        } else if line {
            send(shell, |shell| shell.toggle_caption_break(index));
        }
    }
    ui.add_space(6.0);
}

/// Bold, underline and italic, each a switch over the whole text.
fn pattern_row(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
) {
    // With letters selected in the text box the row shows and changes
    // theirs; else the whole text's.
    let selected = state.text_selection;
    let stored = selected
        .and_then(|(start, end)| shell.text_range_pattern(start, end))
        .unwrap_or(inspection.text_pattern);
    let mut picked = None;
    let row = ui
        .scope(|ui| {
            label_row(ui, t!("inspector-pattern"), |ui| {
                let (bold, underline, italic) = if selected.is_some() {
                    (
                        t!("inspector-bold-selected"),
                        t!("inspector-underline-selected"),
                        t!("inspector-italic-selected"),
                    )
                } else {
                    (
                        t!("inspector-bold"),
                        t!("inspector-underline"),
                        t!("inspector-italic"),
                    )
                };
                if icon_toggle(ui, "bold", bold, stored.bold).clicked() {
                    picked = Some(PatternPart::Bold);
                }
                if icon_toggle(ui, "underline", underline, stored.underline).clicked() {
                    picked = Some(PatternPart::Underline);
                }
                if icon_toggle(ui, "italic", italic, stored.italic).clicked() {
                    picked = Some(PatternPart::Italic);
                }
            });
        })
        .response
        .rect;
    state.pattern_rect = Some(row);
    let Some(part) = picked else {
        return;
    };
    toggle_pattern(shell, selected, part);
    if let Some((start, end)) = selected {
        reselect(ui, state, start, end);
    }
}

/// How far the letters lean, on top of italic: a slider in whole degrees
/// that can be keyed.
fn slant_row(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let Some(look) = shell.text_look() else {
        return;
    };
    let most = cutlass_model::MAX_SLANT;
    let degrees = look.slant.round();
    let setting = KeyedSetting::TextStyle(Style::Slant);
    let changed = setting_row(shell, ui, setting, true, |ui| {
        slider(
            ui,
            state,
            "slant",
            t!("inspector-slant"),
            degrees,
            -most..=most,
            |v| format!("{v:.0}°"),
        )
    });
    if let Some(value) = changed {
        send(shell, |shell| {
            shell.set_text_slant(value.round().clamp(-most, most))
        });
    }
}

/// Give the text box the keyboard back with the letters from `start` up
/// to `end` still selected, so more can be set on them.
fn reselect(ui: &Ui, state: &InspectorState, start: usize, end: usize) {
    let Some(id) = state.words_box else {
        return;
    };
    let mut edit = egui::TextEdit::load_state(ui.ctx(), id).unwrap_or_default();
    edit.cursor
        .set_char_range(Some(egui::text::CCursorRange::two(
            egui::text::CCursor::new(start),
            egui::text::CCursor::new(end),
        )));
    edit.store(ui.ctx(), id);
    ui.ctx().memory_mut(|memory| memory.request_focus(id));
}

/// Where the font menu's search keeps what was typed.
// i18n: not shown: what the typed text is kept under.
const FONT_SEARCH: &str = "font search";

/// A slider for each axis the title's face varies along: weight, width
/// and whatever else its maker gave it. A face that does not vary has
/// none. The track moves the title's own setting; the styles its maker
/// named are in the font menu.
fn font_axis_rows(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    for axis in shell.text_font_axes() {
        let tag = String::from_utf8_lossy(&axis.tag).into_owned();
        // An axis a few units long is set to a hundredth, a longer one
        // to a whole unit.
        let fine = axis.max - axis.min <= 20.0;
        let (low, high) = (f64::from(axis.min), f64::from(axis.max));
        let stored = f64::from(axis.value);
        let moved = slider(
            ui,
            state,
            &format!("font-axis-{tag}"),
            &axis.name,
            stored,
            low..=high,
            |value| {
                if fine {
                    format!("{value:.2}")
                } else {
                    format!("{value:.0}")
                }
            },
        );
        if let Some(value) = moved {
            let value = if fine { value } else { value.round() };
            send(shell, |shell| shell.set_text_font_axis(axis.tag, value));
        }
    }
}

/// Where a first gradient ends: the letters darken into it.
const GRADIENT_END: &str = "#000000";

/// A gradient over the letters in place of their color: on or off, its
/// start and end colors, its angle, and whether it grows from the middle.
fn gradient_rows(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
) {
    let gradient = shell.text_gradient();
    if switch_row(ui, t!("inspector-gradient"), gradient.is_some(), true).clicked() {
        let stops = if gradient.is_some() {
            Vec::new()
        } else {
            let start = if inspection.text_color.is_empty() {
                "#FFFFFF"
            } else {
                inspection.text_color.as_str()
            };
            vec![
                cutlass_model::GradientStop::new(start, 0.0),
                cutlass_model::GradientStop::new(GRADIENT_END, 1.0),
            ]
        };
        send(shell, |shell| shell.set_text_gradient(stops, 0.0, false));
        return;
    }
    let Some(gradient) = gradient else {
        return;
    };
    let ends = gradient.stops.first().zip(gradient.stops.last());
    let Some((first, last)) = ends.map(|(first, last)| (first.color.clone(), last.color.clone()))
    else {
        return;
    };
    let mut changed: Option<cutlass_model::TextGradient> = None;
    if let Some(color) = color_row(
        ui,
        state,
        "gradient-start",
        t!("inspector-gradient-start"),
        &first,
    ) {
        let mut next = gradient.clone();
        if let Some(stop) = next.stops.first_mut() {
            stop.color = color;
        }
        changed = Some(next);
    }
    if let Some(color) = color_row(
        ui,
        state,
        "gradient-end",
        t!("inspector-gradient-end"),
        &last,
    ) {
        let mut next = changed.clone().unwrap_or_else(|| gradient.clone());
        if let Some(stop) = next.stops.last_mut() {
            stop.color = color;
        }
        changed = Some(next);
    }
    if switch_row(ui, t!("inspector-gradient-radial"), gradient.radial, true).clicked() {
        let mut next = changed.clone().unwrap_or_else(|| gradient.clone());
        next.radial = !next.radial;
        changed = Some(next);
    }
    if !gradient.radial
        && let Some(angle) = slider(
            ui,
            state,
            // i18n: not shown: what the dragged value is kept under.
            "gradient angle",
            t!("inspector-angle"),
            gradient.angle.round(),
            0.0..=359.0,
            |v| format!("{v:.0}°"),
        )
    {
        let mut next = changed.clone().unwrap_or_else(|| gradient.clone());
        next.angle = angle.round();
        changed = Some(next);
    }
    if let Some(next) = changed {
        send(shell, |shell| {
            shell.set_text_gradient(next.stops, next.angle, next.radial)
        });
    }
}

/// Even-width digits, so a counter does not shift as it counts, and the
/// OpenType features the title turns on or off, written as `tnum=1,liga=0`.
fn font_feature_rows(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let stored = shell.text_font_features();
    let even = cutlass_model::read_font_features(&stored).contains(&(*b"tnum", true));
    if switch_row(ui, t!("inspector-even-digits"), even, true).clicked() {
        send(shell, |shell| shell.set_text_even_digits(!even));
    }
    label_row(ui, t!("inspector-features"), |ui| {
        // i18n: not shown: what the typed text is kept under.
        let text = state.fields.entry("font features".to_owned()).or_default();
        let response = ui::Field::new(text)
            .hint("tnum=1,liga=0")
            .name(t!("inspector-features"))
            .show(ui)
            .response
            .on_hover_text(t!("inspector-features-tip"));
        if super::commits(ui, &response) && *text != stored {
            let features = text.clone();
            send(shell, |shell| shell.set_text_font_features(&features));
        } else if !response.has_focus() {
            stored.clone_into(text);
        }
    });
}

fn font_row(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState, inspection: &Inspection) {
    let faces = shell.text_face_labels();
    let current = if inspection.font.is_empty() {
        t!("inspector-font-system").to_owned()
    } else {
        faces
            .iter()
            .find(|(name, _)| *name == inspection.font)
            .map_or_else(
                || {
                    t!(
                        "inspector-font-missing",
                        font = face_label(&inspection.font)
                    )
                },
                |(_, label)| label.clone(),
            )
    };
    let query = state.fields.entry(FONT_SEARCH.to_owned()).or_default();
    let mut picked = None;
    let mut add = false;
    label_row(ui, t!("inspector-font"), |ui| {
        let shown = current.clone();
        let menu = egui::ComboBox::from_id_salt("text-font")
            .selected_text(current)
            .width(ui.available_width())
            // A click in the search field keeps the menu open; a pick
            // closes it.
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .show_ui(ui, |ui| {
                // A machine has hundreds of faces: typing a part of a
                // name leaves the ones that have it.
                let field = ui::Field::new(query)
                    .hint(t!("inspector-font-search"))
                    .name(t!("inspector-font-search"))
                    .icon("search")
                    .focus()
                    .show(ui);
                if ui
                    .add(ui::Choice::new(false, t!("inspector-font-add")).wide())
                    .clicked()
                {
                    add = true;
                    ui.close();
                }
                let matching = cutlass_playback::matching_faces(&faces, query);
                // Enter takes the first face left.
                let entered = field.response.lost_focus()
                    && ui.input(|input| input.key_pressed(egui::Key::Enter));
                if entered && let Some((face, _)) = matching.first() {
                    picked = Some(face.clone());
                }
                if matching.is_empty() {
                    ui.label(
                        RichText::new(t!("inspector-font-unfound"))
                            .size(12.0)
                            .color(tokens::MUTED),
                    );
                }
                for (face, label) in matching {
                    if ui
                        .add(ui::Choice::new(*face == inspection.font, label.as_str()).wide())
                        .clicked()
                    {
                        picked = Some(face.clone());
                    }
                }
                if picked.is_some() {
                    ui.close();
                }
            });
        // The search starts empty each time the menu opens.
        if menu.inner.is_none() {
            query.clear();
        }
        widgets::named_pick(&menu.response, t!("inspector-font"), &shown);
    });
    if add {
        state.wants_font = true;
    }
    if let Some(face) = picked {
        if let Some(query) = state.fields.get_mut(FONT_SEARCH) {
            query.clear();
        }
        send(shell, |shell| shell.set_text_face(&face));
    }
}

fn face_label(face: &str) -> String {
    let name = face.rsplit(['/', '\\']).next().unwrap_or(face);
    name.rsplit_once('.')
        .map_or(name, |(stem, _)| stem)
        .to_owned()
}

fn spacing_row(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
) {
    // Each spacing keys on its own, so each has its own row.
    let (letters, _) = setting_row(
        shell,
        ui,
        KeyedSetting::TextStyle(Style::LetterSpacing),
        true,
        |ui| {
            pair_row(
                ui,
                state,
                t!("inspector-letter-spacing"),
                ("", inspection.letter_spacing),
                ("", f64::NAN),
            )
        },
    );
    if let Some(value) = letters {
        send(shell, |shell| shell.set_letter_spacing(value));
    }
    let (lines, _) = setting_row(
        shell,
        ui,
        KeyedSetting::TextStyle(Style::LineSpacing),
        true,
        |ui| {
            pair_row(
                ui,
                state,
                t!("inspector-line-spacing"),
                ("", inspection.line_spacing),
                ("", f64::NAN),
            )
        },
    );
    if let Some(value) = lines {
        send(shell, |shell| shell.set_line_spacing(value));
    }
}

fn alignment_row(shell: &mut Shell, ui: &mut Ui, inspection: &Inspection) {
    let mut picked = None;
    label_row(ui, t!("inspector-alignment"), |ui| {
        for (index, (icon, tip)) in [
            ("textLeft", t!("inspector-align-left")),
            ("textCenter", t!("inspector-align-center")),
            ("textRight", t!("inspector-align-right")),
            ("alignTop", t!("inspector-vertical-top")),
            ("alignMiddle", t!("inspector-vertical-middle")),
            ("alignBottom", t!("inspector-vertical-bottom")),
        ]
        .into_iter()
        .enumerate()
        {
            let alignment = i32::try_from(index).unwrap_or_default();
            if icon_toggle(ui, icon, tip, inspection.text_align == alignment).clicked() {
                picked = Some(alignment);
            }
        }
    });
    if let Some(alignment) = picked.filter(|alignment| *alignment != inspection.text_align) {
        send(shell, |shell| shell.set_text_align(alignment));
    }
}

/// The preset tiles, each drawn in its whole look: letters, outline, box
/// and shadow. Picking one gives the text that look in one step.
use cutlass_editor::TEXT_PRESETS as PRESETS;

/// A press on a preset tile: a built-in look, a saved one, or deleting a
/// saved one.
#[derive(Clone, Copy)]
enum Pick {
    Built(usize),
    Saved(usize),
    Delete(usize),
}

fn preset_styles(shell: &mut Shell, ui: &mut Ui) {
    ui.add_space(6.0);
    ui.label(
        RichText::new(t!("inspector-preset-style"))
            .size(12.0)
            .color(tokens::MUTED),
    );
    let mut picked = None;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::splat(6.0);
        for (index, preset) in PRESETS.iter().enumerate() {
            let (rect, response) = ui.allocate_exact_size(Vec2::splat(36.0), Sense::click());
            ui.painter().rect_filled(rect, CornerRadius::same(6), BOX);
            if index == 0 {
                paint_icon(ui, rect, "unavailable", tokens::MUTED);
            } else {
                preset_tile(
                    ui,
                    rect,
                    [preset.color, preset.outline, preset.plate, preset.shadow],
                );
            }
            widgets::named(&response, preset.name);
            if response.on_hover_text(preset.name).clicked() {
                picked = Some(Pick::Built(index));
            }
        }
        for (index, look) in shell.saved_looks().iter().enumerate() {
            let (rect, response) = ui.allocate_exact_size(Vec2::splat(36.0), Sense::click());
            ui.painter().rect_filled(rect, CornerRadius::same(6), BOX);
            preset_tile(
                ui,
                rect,
                [
                    &look.color,
                    &look.outline_color,
                    &look.background_color,
                    &look.shadow_color,
                ],
            );
            widgets::named(&response, &look.name);
            let response = response.on_hover_text(&look.name);
            if response.clicked() {
                picked = Some(Pick::Saved(index));
            }
            response.context_menu(|ui| {
                if ui.button(t!("menu-delete-preset")).clicked() {
                    picked = Some(Pick::Delete(index));
                    ui.close();
                }
            });
        }
    });
    match picked {
        Some(Pick::Built(index)) => send(shell, |shell| shell.set_text_preset(index)),
        Some(Pick::Saved(index)) => send(shell, |shell| shell.set_saved_preset(index)),
        Some(Pick::Delete(index)) => send(shell, |shell| shell.delete_text_preset(index)),
        None => {}
    }
    ui.add_space(6.0);
}

/// "Aa" in one preset's look, in a tile: its letters', outline, box and
/// shadow colors, each left off when empty.
fn preset_tile(ui: &Ui, rect: Rect, [color, outline, plate, shadow]: [&str; 4]) {
    let painter = ui.painter();
    let font = FontId::proportional(14.0);
    let center = rect.center();
    if let Some(plate) = parse_hex(plate) {
        let back = Rect::from_center_size(center, Vec2::new(28.0, 20.0));
        painter.rect_filled(back, CornerRadius::same(4), plate);
    }
    let letters = |at: egui::Pos2, color: Color32| {
        painter.text(at, Align2::CENTER_CENTER, "Aa", font.clone(), color);
    };
    if let Some(shadow) = parse_hex(shadow) {
        letters(center + Vec2::new(1.5, 1.5), shadow);
    }
    if let Some(outline) = parse_hex(outline) {
        for (x, y) in [
            (-1.0, 0.0),
            (1.0, 0.0),
            (0.0, -1.0),
            (0.0, 1.0),
            (-1.0, -1.0),
            (1.0, 1.0),
            (-1.0, 1.0),
            (1.0, -1.0),
        ] {
            letters(center + Vec2::new(x, y), outline);
        }
    }
    letters(center, parse_hex(color).unwrap_or(Color32::WHITE));
}

/// Stroke, Background, Glow, and Shadow. A part's switch turns it on in
/// the prototype's first color, or off.
fn text_parts(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState, look: &TextLook) {
    let percent = |v: f64| format!("{v:.0}");

    let on = !look.outline_color.is_empty();
    let header = section(
        ui,
        state,
        "stroke",
        t!("inspector-stroke"),
        Some((on, true)),
        false,
    );
    if header.toggled {
        let color = if on { "" } else { "#FFFFFF" };
        send(shell, |shell| {
            shell.set_text_outline(color, look.outline_width)
        });
    }
    if header.open {
        body(ui, |ui| {
            if let Some(color) = color_row(
                ui,
                state,
                "stroke-color",
                t!("inspector-color"),
                &look.outline_color,
            ) {
                send(shell, |shell| {
                    shell.set_text_outline(&color, look.outline_width)
                });
            }
            // Thickness 100 is the widest outline a title takes.
            let thickness = (look.outline_width / 0.25 * 100.0).round();
            let changed = setting_row(
                shell,
                ui,
                KeyedSetting::TextStyle(Style::StrokeWidth),
                true,
                |ui| {
                    slider(
                        ui,
                        state,
                        "thickness",
                        t!("inspector-thickness"),
                        thickness,
                        0.0..=100.0,
                        percent,
                    )
                },
            );
            if let Some(value) = changed {
                send(shell, |shell| {
                    shell.set_text_outline(&look.outline_color, value / 100.0 * 0.25)
                });
            }
        });
    }

    let on = !look.background_color.is_empty();
    let header = section(
        ui,
        state,
        "background",
        t!("inspector-background"),
        Some((on, true)),
        false,
    );
    if header.toggled {
        let color = if on { "" } else { "#000000" };
        send(shell, |shell| {
            shell.set_text_background(color, look.background_alpha, look.background_round)
        });
    }
    if header.open {
        body(ui, |ui| background_rows(shell, ui, state, look));
    }

    let on = !look.glow_color.is_empty();
    let header = section(
        ui,
        state,
        "glow",
        t!("inspector-glow"),
        Some((on, true)),
        false,
    );
    if header.toggled {
        let color = if on { "" } else { "#FFFFFF" };
        send(shell, |shell| {
            shell.set_text_glow(color, look.glow_strength, look.glow_range)
        });
    }
    if header.open {
        body(ui, |ui| {
            // Rays first, then soft, as the reference has them.
            let picked = style_tiles(
                ui,
                &[t!("inspector-glow-rays"), t!("inspector-glow-soft")],
                usize::from(!look.glow_rays),
                paint_glow_tile,
            );
            if let Some(index) = picked {
                send(shell, |shell| shell.set_text_glow_rays(index == 0));
            }
            if let Some(color) = color_row(
                ui,
                state,
                "glow-color",
                t!("inspector-color"),
                &look.glow_color,
            ) {
                send(shell, |shell| {
                    shell.set_text_glow(&color, look.glow_strength, look.glow_range)
                });
            }
            let strength = (look.glow_strength * 100.0).round();
            let changed = setting_row(shell, ui, KeyedSetting::GlowStrength, on, |ui| {
                slider(
                    ui,
                    state,
                    "intensity",
                    t!("inspector-intensity"),
                    strength,
                    0.0..=100.0,
                    percent,
                )
            });
            if let Some(value) = changed {
                send(shell, |shell| {
                    shell.set_text_glow(&look.glow_color, value / 100.0, look.glow_range)
                });
            }
            let range = (look.glow_range * 100.0).round();
            let changed = setting_row(shell, ui, KeyedSetting::GlowRange, on, |ui| {
                let most = cutlass_model::MAX_GLOW_RANGE * 100.0;
                slider(
                    ui,
                    state,
                    "range",
                    t!("inspector-glow-range"),
                    range,
                    0.0..=most,
                    percent,
                )
            });
            if let Some(value) = changed {
                send(shell, |shell| {
                    shell.set_text_glow(&look.glow_color, look.glow_strength, value / 100.0)
                });
            }
            if on && switch_row(ui, t!("inspector-glow-even"), look.glow_even, true).clicked() {
                send(shell, |shell| shell.set_text_glow_even(!look.glow_even));
            }
            if look.glow_rays {
                let lean = [look.glow_lean_x, look.glow_lean_y];
                let most = cutlass_model::MAX_GLOW_LEAN;
                for (axis, key, label) in [
                    (1, "glow-y", t!("inspector-offset-y")),
                    (0, "glow-x", t!("inspector-offset-x")),
                ] {
                    let changed = unkeyed_row(ui, |ui| {
                        slider(
                            ui,
                            state,
                            key,
                            label,
                            lean[axis].round(),
                            -most..=most,
                            |v| format!("{v:.0}°"),
                        )
                    });
                    if let Some(value) = changed {
                        let mut lean = lean;
                        lean[axis] = value.round().clamp(-most, most);
                        send(shell, |shell| shell.set_text_glow_lean(lean[0], lean[1]));
                    }
                }
            }
        });
    }

    let on = !look.shadow_color.is_empty();
    let header = section(
        ui,
        state,
        "shadow",
        t!("inspector-shadow"),
        Some((on, true)),
        false,
    );
    if header.toggled {
        let color = if on { "" } else { "#000000" };
        send(shell, |shell| {
            shell.set_text_shadow(
                color,
                look.shadow_distance,
                look.shadow_angle,
                look.shadow_blur,
            )
        });
    }
    if header.open {
        body(ui, |ui| {
            if let Some(color) = color_row(
                ui,
                state,
                "shadow-color",
                t!("inspector-color"),
                &look.shadow_color,
            ) {
                send(shell, |shell| {
                    shell.set_text_shadow(
                        &color,
                        look.shadow_distance,
                        look.shadow_angle,
                        look.shadow_blur,
                    )
                });
            }
            let opacity = (look.shadow_alpha * 100.0).round();
            let changed = setting_row(
                shell,
                ui,
                KeyedSetting::TextStyle(Style::ShadowAlpha),
                true,
                |ui| {
                    slider(
                        ui,
                        state,
                        "shadow-opacity",
                        t!("inspector-opacity"),
                        opacity,
                        0.0..=100.0,
                        |v| format!("{v:.0}%"),
                    )
                },
            );
            if let Some(value) = changed {
                send(shell, |shell| shell.set_text_shadow_opacity(value / 100.0));
            }
            let blur = (look.shadow_blur * 100.0).round();
            let changed = setting_row(
                shell,
                ui,
                KeyedSetting::TextStyle(Style::ShadowBlur),
                true,
                |ui| {
                    slider(
                        ui,
                        state,
                        "blur",
                        t!("inspector-shadow-blur"),
                        blur,
                        0.0..=100.0,
                        |v| format!("{v:.0}%"),
                    )
                },
            );
            if let Some(value) = changed {
                send(shell, |shell| {
                    shell.set_text_shadow(
                        &look.shadow_color,
                        look.shadow_distance,
                        look.shadow_angle,
                        value / 100.0,
                    )
                });
            }
            let distance = look.shadow_distance.round();
            let changed = setting_row(
                shell,
                ui,
                KeyedSetting::TextStyle(Style::ShadowDistance),
                true,
                |ui| {
                    slider(
                        ui,
                        state,
                        "distance",
                        t!("inspector-shadow-distance"),
                        distance,
                        0.0..=100.0,
                        percent,
                    )
                },
            );
            if let Some(value) = changed {
                send(shell, |shell| {
                    shell.set_text_shadow(
                        &look.shadow_color,
                        value,
                        look.shadow_angle,
                        look.shadow_blur,
                    )
                });
            }
            let angle = look.shadow_angle.round();
            let changed = setting_row(
                shell,
                ui,
                KeyedSetting::TextStyle(Style::ShadowAngle),
                true,
                |ui| {
                    slider(
                        ui,
                        state,
                        "angle",
                        t!("inspector-angle"),
                        angle,
                        -180.0..=180.0,
                        |v| format!("{v:.0}°"),
                    )
                },
            );
            if let Some(value) = changed {
                send(shell, |shell| {
                    shell.set_text_shadow(
                        &look.shadow_color,
                        look.shadow_distance,
                        value,
                        look.shadow_blur,
                    )
                });
            }
        });
    }

    let on = look.curve_on;
    let header = section(
        ui,
        state,
        "curve",
        t!("inspector-curve"),
        Some((on, true)),
        false,
    );
    if header.toggled {
        // A first curve arches gently; a curve turned back on keeps its own.
        let degrees = if look.curve == 0.0 {
            cutlass_editor::CURVE_START
        } else {
            look.curve
        };
        send(shell, |shell| shell.set_text_curve(!on, degrees));
    }
    if header.open {
        body(ui, |ui| {
            let _ = style_tiles(ui, &[t!("inspector-curve-arc")], 0, paint_curve_tile);
            let most = cutlass_model::MAX_CURVE;
            let degrees = look.curve.round();
            let changed = setting_row(shell, ui, KeyedSetting::TextStyle(Style::Curve), on, |ui| {
                slider(
                    ui,
                    state,
                    "curve",
                    t!("inspector-curve-strength"),
                    degrees,
                    -most..=most,
                    |v| format!("{v:.0}°"),
                )
            });
            // Moving the strength bends the lines, on or not.
            if let Some(value) = changed {
                send(shell, |shell| {
                    shell.set_text_curve(true, value.round().clamp(-most, most))
                });
            }
            // A whole ring, its letters spread evenly round it.
            let fit = look.curve_fit;
            if switch_row(ui, t!("inspector-curve-circle"), fit, true).clicked() {
                let radius = look.curve_radius;
                send(shell, |shell| shell.set_text_curve_fit(!fit, radius));
            }
            if fit {
                let most = cutlass_model::MAX_CURVE_RADIUS;
                let moved = slider(
                    ui,
                    state,
                    // i18n: not shown: what the dragged value is kept under.
                    "curve radius",
                    t!("inspector-curve-radius"),
                    look.curve_radius,
                    0.0..=most.min(20.0),
                    |v| {
                        if v <= 0.0 {
                            t!("inspector-curve-own").to_owned()
                        } else {
                            format!("{v:.1} em")
                        }
                    },
                );
                if let Some(value) = moved {
                    let radius = ((value * 10.0).round() / 10.0).clamp(0.0, most);
                    send(shell, |shell| shell.set_text_curve_fit(true, radius));
                }
            }
        });
    }
}

/// How fast a title is first typed, characters a second.
const TYPING_RATE: f64 = 12.0;

/// How often a first caret blinks while idle, a second.
const TYPING_BLINK: f64 = 2.0;

/// The Typing section: a title typed in evenly, character by character, at
/// its speed after its delay, with a caret that blinks while idle.
fn typing_section(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    inspection: &Inspection,
) {
    let typing = shell.text_typing();
    let header = section(
        ui,
        state,
        "typing",
        t!("inspector-typing"),
        Some((typing.is_some(), true)),
        false,
    );
    if header.toggled {
        let first = cutlass_model::TextTyping::new(
            TYPING_RATE,
            0,
            0,
            Some(cutlass_model::TextCaret::new(
                "",
                cutlass_model::CARET_WIDTH,
                TYPING_BLINK,
            )),
        );
        let next = typing.is_none().then_some(first);
        send(shell, |shell| shell.set_text_typing(next.as_ref()));
        return;
    }
    let Some(typing) = typing else {
        return;
    };
    if !header.open {
        return;
    }
    body(ui, |ui| {
        let mut changed: Option<cutlass_model::TextTyping> = None;
        // A speed of 0 types over the whole clip.
        let rate = slider(
            ui,
            state,
            // i18n: not shown: what the dragged value is kept under.
            "typing rate",
            t!("inspector-speed"),
            typing.rate.round(),
            0.0..=60.0,
            |v| {
                if v <= 0.0 {
                    t!("inspector-typing-clip").to_owned()
                } else {
                    format!("{v:.0}/s")
                }
            },
        );
        if let Some(rate) = rate {
            let mut next = typing.clone();
            next.rate = rate.round().clamp(0.0, cutlass_model::MAX_TYPING_RATE);
            changed = Some(next);
        }
        let delay = slider(
            ui,
            state,
            // i18n: not shown: what the dragged value is kept under.
            "typing delay",
            t!("inspector-typing-delay"),
            (typing.delay.max(0) as f64 / 100_000.0).round() / 10.0,
            0.0..=5.0,
            |v| format!("{v:.1} s"),
        );
        if let Some(delay) = delay {
            let mut next = changed.clone().unwrap_or_else(|| typing.clone());
            next.delay = ((delay * 10.0).round().clamp(0.0, 50.0) as i64) * 100_000;
            changed = Some(next);
        }
        let caret = typing.caret.clone();
        if switch_row(ui, t!("inspector-caret"), caret.is_some(), true).clicked() {
            let mut next = changed.clone().unwrap_or_else(|| typing.clone());
            next.caret = caret.is_none().then(|| {
                cutlass_model::TextCaret::new("", cutlass_model::CARET_WIDTH, TYPING_BLINK)
            });
            changed = Some(next);
        }
        if let Some(caret) = caret {
            let shown = if caret.color.is_empty() {
                inspection.text_color.as_str()
            } else {
                caret.color.as_str()
            };
            if let Some(color) =
                color_row(ui, state, "caret-color", t!("inspector-caret-color"), shown)
            {
                let mut next = changed.clone().unwrap_or_else(|| typing.clone());
                if let Some(bar) = next.caret.as_mut() {
                    bar.color = color;
                }
                changed = Some(next);
            }
            let blink = slider(
                ui,
                state,
                // i18n: not shown: what the dragged value is kept under.
                "caret blink",
                t!("inspector-caret-blink"),
                caret.blink,
                0.0..=cutlass_model::MAX_CARET_BLINK,
                |v| {
                    if v <= 0.0 {
                        t!("inspector-caret-steady").to_owned()
                    } else {
                        format!("{v:.1}/s")
                    }
                },
            );
            if let Some(blink) = blink {
                let mut next = changed.clone().unwrap_or_else(|| typing.clone());
                if let Some(bar) = next.caret.as_mut() {
                    bar.blink =
                        ((blink * 10.0).round() / 10.0).clamp(0.0, cutlass_model::MAX_CARET_BLINK);
                }
                changed = Some(next);
            }
        }
        if let Some(next) = changed {
            send(shell, |shell| shell.set_text_typing(Some(&next)));
        }
    });
}

/// The Background section's body: its two shapes, color, opacity, round
/// corners, room around the letters, and how far it sits from them. Room
/// shows in hundredths of an em; an offset shows 50% where it sits on the
/// letters, from 0% an em left or down to 100% an em right or up.
fn background_rows(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState, look: &TextLook) {
    let percent = |v: f64| format!("{v:.0}%");
    let layout = |lines: bool, pad: [f64; 2], offset: [f64; 2]| {
        move |shell: &mut Shell| {
            shell.set_text_background_box(lines, pad[0], pad[1], offset[0], offset[1])
        }
    };
    let pad = [look.background_width, look.background_height];
    let offset = [look.background_offset_x, look.background_offset_y];
    let lines = look.background_lines;
    let picked = style_tiles(
        ui,
        &[t!("inspector-box-one"), t!("inspector-box-lines")],
        usize::from(lines),
        paint_background_tile,
    );
    if let Some(index) = picked {
        send(shell, layout(index == 1, pad, offset));
    }
    if let Some(color) = color_row(
        ui,
        state,
        "background-color",
        t!("inspector-color"),
        &look.background_color,
    ) {
        send(shell, |shell| {
            shell.set_text_background(&color, look.background_alpha, look.background_round)
        });
    }
    let alpha = (look.background_alpha * 100.0).round();
    let changed = setting_row(
        shell,
        ui,
        KeyedSetting::TextStyle(Style::BackgroundAlpha),
        true,
        |ui| {
            slider(
                ui,
                state,
                "box-opacity",
                t!("inspector-opacity"),
                alpha,
                0.0..=100.0,
                percent,
            )
        },
    );
    if let Some(value) = changed {
        send(shell, |shell| {
            shell.set_text_background(&look.background_color, value / 100.0, look.background_round)
        });
    }
    let round = (look.background_round * 100.0).round();
    let changed = setting_row(
        shell,
        ui,
        KeyedSetting::TextStyle(Style::BackgroundRound),
        true,
        |ui| {
            slider(
                ui,
                state,
                "box-round",
                t!("inspector-round"),
                round,
                0.0..=100.0,
                percent,
            )
        },
    );
    if let Some(value) = changed {
        send(shell, |shell| {
            shell.set_text_background(&look.background_color, look.background_alpha, value / 100.0)
        });
    }
    // Height, then width, as the reference lists them.
    for (axis, key, label, setting) in [
        (
            1,
            "box-height",
            t!("inspector-height"),
            Style::BackgroundHeight,
        ),
        (
            0,
            "box-width",
            t!("inspector-width"),
            Style::BackgroundWidth,
        ),
    ] {
        let shown = (pad[axis] * 100.0).round();
        let changed = setting_row(shell, ui, KeyedSetting::TextStyle(setting), true, |ui| {
            slider(ui, state, key, label, shown, 0.0..=100.0, percent)
        });
        if let Some(value) = changed {
            let mut pad = pad;
            pad[axis] = value / 100.0;
            send(shell, layout(lines, pad, offset));
        }
    }
    for (axis, key, label, setting) in [
        (
            1,
            "box-y",
            t!("inspector-offset-y"),
            Style::BackgroundOffsetY,
        ),
        (
            0,
            "box-x",
            t!("inspector-offset-x"),
            Style::BackgroundOffsetX,
        ),
    ] {
        let shown = ((offset[axis] + 1.0) * 50.0).round();
        let changed = setting_row(shell, ui, KeyedSetting::TextStyle(setting), true, |ui| {
            slider(ui, state, key, label, shown, 0.0..=100.0, percent)
        });
        if let Some(value) = changed {
            let mut offset = offset;
            offset[axis] = (value / 50.0 - 1.0).clamp(-1.0, 1.0);
            send(shell, layout(lines, pad, offset));
        }
    }
}

/// The side of a style tile.
const STYLE_TILE: f32 = 56.0;

/// A row of style tiles, each painted by `paint` with its index and named
/// by `names` for its tooltip and a screen reader; `picked` is outlined.
/// The tile clicked, when it is not the one picked.
fn style_tiles(
    ui: &mut Ui,
    names: &[&str],
    picked: usize,
    paint: impl Fn(&egui::Painter, Rect, usize),
) -> Option<usize> {
    let mut clicked = None;
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        for (index, name) in names.iter().enumerate() {
            let (rect, response) = ui.allocate_exact_size(Vec2::splat(STYLE_TILE), Sense::click());
            let on = index == picked;
            response.widget_info(|| {
                egui::WidgetInfo::selected(egui::Role::Button, ui.is_enabled(), on, *name)
            });
            let fill = if response.hovered() {
                PAGE_ON
            } else {
                Color32::from_rgb(0x30, 0x30, 0x30)
            };
            ui.painter().rect_filled(rect, CornerRadius::same(10), fill);
            crate::direction::upright(ui.painter(), rect, |painter| paint(painter, rect, index));
            if on {
                ui.painter().rect_stroke(
                    rect.shrink(0.75),
                    CornerRadius::same(10),
                    Stroke::new(1.5, ACCENT),
                    egui::StrokeKind::Inside,
                );
            }
            if response.on_hover_text(*name).clicked() && !on {
                clicked = Some(index);
            }
        }
    });
    ui.add_space(8.0);
    clicked
}

/// "ABC" over "AB" on a box: one box around both lines, or one for each.
fn paint_background_tile(painter: &egui::Painter, rect: Rect, index: usize) {
    let font = FontId::proportional(12.0);
    // i18n: not shown: letters drawn as a picture of a box, the same everywhere.
    let top = painter.layout_no_wrap("ABC".to_owned(), font.clone(), Color32::WHITE);
    let low = painter.layout_no_wrap("AB".to_owned(), font, Color32::WHITE);
    let left = rect.center().x - top.size().x / 2.0;
    let first = egui::pos2(left, rect.center().y - top.size().y);
    let second = egui::pos2(left, rect.center().y);
    let plate = Color32::from_rgb(0x58, 0x58, 0x58);
    let room = Vec2::new(3.0, 1.0);
    let around = |at: egui::Pos2, size: Vec2| Rect::from_min_size(at, size).expand2(room);
    if index == 0 {
        let whole = around(first, top.size()).union(around(second, top.size()));
        painter.rect_filled(whole, CornerRadius::same(3), plate);
    } else {
        painter.rect_filled(around(first, top.size()), CornerRadius::same(3), plate);
        painter.rect_filled(around(second, low.size()), CornerRadius::same(3), plate);
    }
    painter.galley(first, top, Color32::WHITE);
    painter.galley(second, low, Color32::WHITE);
}

/// "ABCDE" standing on an arch, each letter turned to follow it.
fn paint_curve_tile(painter: &egui::Painter, rect: Rect, _: usize) {
    let font = FontId::proportional(12.0);
    let letters = ['A', 'B', 'C', 'D', 'E'];
    let radius = 20.0_f32;
    // The arch's middle sits a little below the tile's, its letters above.
    let centre = rect.center() + Vec2::new(0.0, radius - 4.0);
    for (at, letter) in letters.iter().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let turn = (at as f32 - 2.0) * 0.38;
        let foot = centre + Vec2::new(turn.sin(), -turn.cos()) * radius;
        let galley = painter.layout_no_wrap(letter.to_string(), font.clone(), Color32::WHITE);
        let size = galley.size();
        // The letter turns about its foot's middle, where it meets the arch.
        let corner = Vec2::new(-size.x / 2.0, -size.y);
        let (sin, cos) = turn.sin_cos();
        let turned = Vec2::new(
            corner.x * cos - corner.y * sin,
            corner.x * sin + corner.y * cos,
        );
        painter.add(
            egui::epaint::TextShape::new(foot + turned, galley, Color32::WHITE).with_angle(turn),
        );
    }
}

/// "Aa" with rays of light streaming out of it, or a soft glow around it.
fn paint_glow_tile(painter: &egui::Painter, rect: Rect, index: usize) {
    let middle = rect.center();
    let font = FontId::proportional(17.0);
    let letters = painter.layout_no_wrap("Aa".to_owned(), font, Color32::WHITE);
    let at = middle - letters.size() / 2.0;
    if index == 0 {
        // Rays of a few lengths, fading as they leave the letters.
        for ray in 0..28_u16 {
            let turn = f32::from(ray) / 28.0 * std::f32::consts::TAU;
            let (sin, cos) = turn.sin_cos();
            let long = 12.0 + f32::from(ray * 7 % 5) * 2.5;
            let pieces = 5_u16;
            for piece in 0..pieces {
                let from = 7.0 + long * f32::from(piece) / f32::from(pieces);
                let to = 7.0 + long * f32::from(piece + 1) / f32::from(pieces);
                let fade = 1.0 - f32::from(piece) / f32::from(pieces);
                let ink = Color32::from_white_alpha((70.0 * fade) as u8);
                painter.line_segment(
                    [
                        middle + Vec2::new(cos * from * 1.3, sin * from),
                        middle + Vec2::new(cos * to * 1.3, sin * to),
                    ],
                    Stroke::new(1.5, ink),
                );
            }
        }
    } else {
        // A ring of faint copies stands in for the blur.
        for (reach, alpha) in [(4.0_f32, 10_u8), (2.5, 18), (1.2, 30)] {
            for step in 0..16_u8 {
                let turn = f32::from(step) / 16.0 * std::f32::consts::TAU;
                let shift = Vec2::new(turn.cos(), turn.sin()) * reach;
                painter.galley_with_override_text_color(
                    at + shift,
                    letters.clone(),
                    Color32::from_white_alpha(alpha),
                );
            }
        }
    }
    painter.galley(at, letters, Color32::WHITE);
}

// Controls.

/// Send one edit and show its refusal.
pub(super) fn send(shell: &mut Shell, edit: impl FnOnce(&mut Shell) -> Result<(), ShellError>) {
    if let Err(error) = edit(shell) {
        shell.notice_error(&error);
    }
}

/// The text tabs across the inspector's header. The active one is cyan.
/// Tabs that do not fit scroll sideways, as the prototype's do. The header
/// draws the line under them.
pub(super) fn tabs(ui: &mut Ui, labels: &[&str], current: &mut usize) {
    ui.add_space(ROW_GAP);
    // The gap shrinks first, then the names down to 11 points, before the
    // row has to scroll, so a narrow inspector still shows every tab.
    let measure = |size: f32| -> f32 {
        let font = FontId::proportional(size);
        labels
            .iter()
            .map(|label| {
                ui.painter()
                    .layout_no_wrap((*label).to_owned(), font.clone(), Color32::WHITE)
                    .size()
                    .x
            })
            .sum()
    };
    let gaps = labels.len().saturating_sub(1).max(1) as f32;
    let room = ui.available_width() - 1.0;
    let full = measure(13.0);
    let size = if full + gaps * TAB_GAP_MIN <= room {
        13.0
    } else {
        (13.0 * (room - gaps * TAB_GAP_MIN) / full).clamp(11.0, 13.0)
    };
    let text = measure(size);
    let gap = ((room - text) / gaps).clamp(TAB_GAP_MIN, TAB_GAP);
    ui::Scroll::horizontal(("inspector-tabs", labels.len()))
        .without_bar()
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.set_min_height(ROW_HEIGHT);
                ui.spacing_mut().item_spacing.x = gap;
                for (index, label) in labels.iter().enumerate() {
                    let color = if index == *current {
                        ACCENT
                    } else {
                        tokens::MUTED
                    };
                    let response = ui.add(
                        egui::Label::new(RichText::new(*label).size(size).color(color))
                            .selectable(false)
                            .sense(Sense::click()),
                    );
                    widgets::named_choice(&response, label, index == *current);
                    if response.clicked() {
                        *current = index;
                    }
                }
            });
        });
    ui.add_space(6.0);
}

/// The line under the inspector's header.
pub(super) const TAB_LINE: Color32 = Color32::from_rgba_premultiplied(20, 20, 20, 20);

/// The rounded page switch under the tabs.
pub(super) fn pages(ui: &mut Ui, labels: &[&str], current: &mut usize) {
    ui.add_space(12.0);
    let width = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 30.0), Sense::hover());
    ui.painter()
        .rect_filled(rect, CornerRadius::same(10), PAGES);
    let count = labels.len().max(1) as f32;
    let font = FontId::proportional(12.0);
    let widths: Vec<f32> = labels
        .iter()
        .map(|label| {
            ui.painter()
                .layout_no_wrap((*label).to_owned(), font.clone(), Color32::WHITE)
                .size()
                .x
        })
        .collect();
    let spare = ((rect.width() - 6.0 - widths.iter().sum::<f32>()) / count).max(0.0);
    let mut left = rect.min.x + 3.0;
    for (index, label) in labels.iter().enumerate() {
        let cell = Rect::from_min_size(
            egui::pos2(left, rect.min.y + 3.0),
            Vec2::new(widths[index] + spare, 24.0),
        );
        left += cell.width();
        let response = ui.interact(
            cell,
            ui.make_persistent_id(("page", label, index)),
            Sense::click(),
        );
        if response.clicked() {
            *current = index;
        }
        let on = index == *current;
        widgets::named_choice(&response, label, on);
        if on {
            ui.painter()
                .rect_filled(cell, CornerRadius::same(8), PAGE_ON);
        }
        ui.painter().text(
            cell.center(),
            Align2::CENTER_CENTER,
            *label,
            font.clone(),
            if on { Color32::WHITE } else { tokens::MUTED },
        );
    }
    ui.add_space(ROW_GAP);
}

pub(super) struct Header {
    pub(super) open: bool,
    pub(super) toggled: bool,
    pub(super) reset: bool,
}

/// A section header: an optional on switch (`(on, editable)`), the name
/// with a chevron that folds the section, and, with `reset`, a reset
/// button. Keyframe buttons sit on each keyed row, not on the header, so a
/// key on one setting never keys the section's others.
pub(super) fn section(
    ui: &mut Ui,
    state: &mut InspectorState,
    key: &str,
    label: &str,
    check: Option<(bool, bool)>,
    reset: bool,
) -> Header {
    let mut header = Header {
        open: state.open.contains(key),
        toggled: false,
        reset: false,
    };
    ui.horizontal(|ui| {
        ui.set_min_height(40.0);
        if let Some((on, editable)) = check {
            let response = ui
                .add_enabled_ui(editable, |ui| check_box(ui, on, label))
                .inner;
            header.toggled = response.clicked();
        }
        ui.spacing_mut().item_spacing.x = 6.0;
        let name = if check.is_some() {
            let name = section_name(ui, label);
            name.union(chevron(ui, header.open, label))
        } else {
            let fold = chevron(ui, header.open, label);
            section_name(ui, label).union(fold)
        };
        if name.clicked() {
            header.open = !header.open;
            if header.open {
                state.open.insert(key.to_owned());
            } else {
                state.open.remove(key);
            }
        }
        if reset {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                header.reset =
                    icon_toggle(ui, "reset", &t!("inspector-reset", section = label), false)
                        .clicked();
            });
        }
    });
    if header.toggled && !header.open {
        header.open = true;
        state.open.insert(key.to_owned());
    }
    divider(ui);
    header
}

fn section_name(ui: &mut Ui, label: &str) -> egui::Response {
    let response = ui.add(
        egui::Label::new(RichText::new(label).size(13.0).color(Color32::WHITE))
            .selectable(false)
            .sense(Sense::click()),
    );
    widgets::named(&response, label);
    response
}

/// A painted fold mark: down when open, right when shut. `section` is what
/// it folds.
pub(super) fn chevron(ui: &mut Ui, open: bool, section: &str) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(12.0), Sense::click());
    response.widget_info(|| {
        let does = if open {
            t!("inspector-hide", section = section)
        } else {
            t!("inspector-show", section = section)
        };
        egui::WidgetInfo::labeled(egui::Role::Button, true, does)
    });
    let c = rect.center();
    let points = if open {
        vec![
            c + Vec2::new(-3.5, -1.5),
            c + Vec2::new(0.0, 2.0),
            c + Vec2::new(3.5, -1.5),
        ]
    } else {
        vec![
            c + Vec2::new(-1.5, -3.5),
            c + Vec2::new(2.0, 0.0),
            c + Vec2::new(-1.5, 3.5),
        ]
    };
    ui.painter()
        .add(egui::Shape::line(points, Stroke::new(1.5, tokens::MUTED)));
    response
}

/// The faint line under a section header or a feature row.
pub(super) fn divider(ui: &mut Ui) {
    let line = ui.cursor().min.y;
    let span = ui.max_rect().x_range();
    ui.painter()
        .hline(span, line, Stroke::new(1.0, Color32::from_white_alpha(14)));
}

/// A feature the prototype lists that Cutlass cannot do yet: a dimmed row
/// with a "Later" mark.
fn later_row(ui: &mut Ui, label: &str) {
    ui.horizontal(|ui| {
        ui.set_min_height(40.0);
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.add_enabled_ui(false, |ui| check_box(ui, false, label));
        ui.label(RichText::new(label).size(13.0).color(tokens::FAINT));
        chevron(ui, false, label);
        later_badge(ui);
    })
    .response
    .on_hover_text(later());
    divider(ui);
}

/// A small "Later" mark, painted at text height so it never stretches a row.
pub(super) fn later_badge(ui: &mut Ui) {
    let galley = ui.painter().layout_no_wrap(
        t!("menu-later").to_owned(),
        FontId::proportional(10.0),
        ACCENT,
    );
    let size = galley.size() + Vec2::new(10.0, 4.0);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::same(6), BOX);
    ui.painter()
        .galley(rect.center() - galley.size() / 2.0, galley, ACCENT);
}

pub(super) fn note(ui: &mut Ui, text: &str) {
    ui.add_space(8.0);
    ui.label(RichText::new(text).size(12.0).color(tokens::MUTED));
    ui.add_space(ROW_GAP);
}

/// "Apply to all main captions", on a caption of the main row.
fn all_captions_box(shell: &mut Shell, ui: &mut Ui) {
    if !shell.on_main_captions() {
        return;
    }
    ui.add_space(8.0);
    let mut all = shell.all_captions();
    if ui
        .add(ui::Check::new(&mut all, t!("inspector-captions-all")))
        .on_hover_text(t!("inspector-captions-all-tip"))
        .changed()
    {
        shell.set_all_captions(all);
    }
    ui.separator();
}

/// The caption styles: Plain, then each style, the caption's own
/// outlined. A pick is one undo step.
fn caption_styles(shell: &mut Shell, ui: &mut Ui, inspection: &Inspection) {
    let mut picked = None;
    ui.add_space(8.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::splat(6.0);
        let tiles = std::iter::once((t!("inspector-word-plain"), "")).chain(
            cutlass_captions::CAPTION_STYLES
                .iter()
                .map(|style| (style.name, style.key)),
        );
        for (name, key) in tiles {
            let on = inspection.caption_style == key;
            let stroke = if on {
                Stroke::new(tokens::SELECTED_EDGE * 2.0, tokens::ACCENT)
            } else {
                Stroke::NONE
            };
            let tile = egui::Button::new(RichText::new(name).size(11.0))
                .fill(BOX)
                .stroke(stroke);
            if ui.add_sized([64.0, 40.0], tile).clicked() && !on {
                picked = Some(key);
            }
        }
    });
    if let Some(key) = picked {
        send(shell, |shell| shell.set_caption_style(key));
    }
}

/// One item a catalog page offers.
struct CatalogItem {
    id: &'static str,
    name: &'static str,
    categories: &'static [&'static str],
    tile: cutlass_editor::CatalogTile<'static>,
}

/// A catalog page's name, the search box's hint when it has one, and its
/// categories.
struct CatalogPage {
    name: &'static str,
    search: Option<&'static str>,
    categories: &'static [&'static str],
}

/// The side of a catalog tile, and the gap between two.
pub(super) const CATALOG_TILE: f32 = 60.0;
pub(super) const CATALOG_GAP: f32 = 6.0;
/// Tile pictures drawn in one frame; the rest follow in the next.
const TILES_PER_FRAME: usize = 4;

/// A catalog page: a search box when `search` names what it finds, the
/// category chips, then None and each item the search and chip let
/// through, as pictures. `worn` is the item the text wears, if any.
/// Returns the id picked, `""` for None.
fn catalog_page(
    shell: &Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    page: &CatalogPage,
    items: &[CatalogItem],
    worn: Option<&str>,
) -> Option<&'static str> {
    // i18n: not shown: what the typed text is kept under.
    let query_key = format!("catalog {} search", page.name);
    // i18n: not shown: what the choice is kept under.
    let category_key = format!("catalog {} category", page.name);
    ui.add_space(8.0);
    if let Some(hint) = page.search {
        let query = state.fields.entry(query_key.clone()).or_default();
        ui::Field::new(query)
            .name(hint)
            .hint(hint)
            .icon("search")
            .width(ui.available_width())
            .show(ui);
        ui.add_space(8.0);
    }
    let query = state.fields.get(&query_key).cloned().unwrap_or_default();
    let mut category = state.fields.get(&category_key).cloned().unwrap_or_default();
    // i18n: not shown: the row's own key.
    ui::Scroll::horizontal(("catalog chips", page.name))
        .without_bar()
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let all = std::iter::once(("", t!("inspector-look-all")));
                let kinds = page.categories.iter().map(|name| (*name, *name));
                for (value, name) in all.chain(kinds) {
                    let chip = ui::Button::new(name)
                        .on(category == value)
                        .text_size(12.0)
                        .radius(12);
                    if ui.add(chip).clicked() {
                        value.clone_into(&mut category);
                    }
                }
            });
        });
    state.fields.insert(category_key, category.clone());
    ui.add_space(8.0);
    let heading = if category.is_empty() {
        t!("inspector-look-all")
    } else {
        &category
    };
    ui.label(RichText::new(heading).size(12.0).color(tokens::MUTED));
    ui.add_space(4.0);
    let shown: Vec<&CatalogItem> = items
        .iter()
        .filter(|item| cutlass_editor::catalog_shows(item.name, item.categories, &query, &category))
        .collect();
    let mut picked = None;
    let mut budget = TILES_PER_FRAME;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::splat(CATALOG_GAP);
        if none_tile(ui, worn.is_none_or(str::is_empty)).clicked()
            && worn.is_some_and(|id| !id.is_empty())
        {
            picked = Some("");
        }
        for item in &shown {
            let on = worn == Some(item.id);
            if catalog_tile(shell, ui, state, item, on, &mut budget).clicked() && !on {
                picked = Some(item.id);
            }
        }
    });
    if shown.is_empty() {
        ui.add_space(8.0);
        ui.label(
            RichText::new(t!("inspector-look-none"))
                .size(12.0)
                .color(tokens::MUTED),
        );
    }
    if budget == 0 {
        ui.ctx().request_repaint();
    }
    picked
}

/// The None tile: a ring with a slash.
pub(super) fn none_tile(ui: &mut Ui, on: bool) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(CATALOG_TILE), Sense::click());
    let response = response.on_hover_text(t!("inspector-none-tile"));
    response.widget_info(|| {
        egui::WidgetInfo::labeled(egui::Role::Button, true, t!("inspector-none-tile"))
    });
    tile_frame(ui, rect, &response, on);
    let painter = ui.painter();
    let stroke = Stroke::new(1.5, tokens::MUTED);
    painter.circle_stroke(rect.center(), 11.0, stroke);
    let reach = Vec2::splat(11.0 * std::f32::consts::FRAC_1_SQRT_2);
    painter.line_segment([rect.center() - reach, rect.center() + reach], stroke);
    response
}

/// A tile's box: raised, lighter on hover, outlined when worn.
pub(super) fn tile_frame(ui: &Ui, rect: Rect, response: &egui::Response, on: bool) {
    let painter = ui.painter();
    let fill = if response.hovered() {
        tokens::RAISED.gamma_multiply(1.3)
    } else {
        BOX
    };
    painter.rect_filled(rect, CornerRadius::same(6), fill);
    if on {
        painter.rect_stroke(
            rect,
            CornerRadius::same(6),
            Stroke::new(tokens::SELECTED_EDGE * 2.0, tokens::ACCENT),
            egui::StrokeKind::Inside,
        );
    }
}

/// An item's tile: its picture once drawn, its name until then. At most
/// `budget` pictures are drawn this frame.
fn catalog_tile(
    shell: &Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    item: &CatalogItem,
    on: bool,
    budget: &mut usize,
) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(CATALOG_TILE), Sense::click());
    let response = response.on_hover_text(item.name);
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, item.name));
    if !state.tiles.contains_key(item.id) && *budget > 0 && ui.is_rect_visible(rect) {
        *budget -= 1;
        if let Some(picture) = shell.tile_picture(item.tile) {
            let size = [picture.width as usize, picture.height as usize];
            let image = egui::ColorImage::from_rgba_unmultiplied(size, &picture.rgba);
            let texture = ui.ctx().load_texture(
                // i18n: not shown: the picture's own key.
                format!("catalog tile {}", item.id),
                image,
                egui::TextureOptions::LINEAR,
            );
            state.tiles.insert(item.id.to_owned(), texture);
        }
    }
    tile_frame(ui, rect, &response, on);
    let inner = rect.shrink(2.0);
    if let Some(texture) = state.tiles.get(item.id) {
        ui.painter().with_clip_rect(inner).image(
            texture.id(),
            inner,
            Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            Color32::WHITE,
        );
    } else {
        if !state.tiles.contains_key(item.id) {
            *budget = 0;
        }
        ui.painter().with_clip_rect(inner).text(
            rect.center(),
            Align2::CENTER_CENTER,
            item.name,
            FontId::proportional(10.0),
            tokens::MUTED,
        );
    }
    response
}

/// The Presets page: each caption preset, the caption's own outlined.
/// A pick styles every main caption while "Apply to all main captions" is
/// on, as one undo step.
fn caption_presets(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let items: Vec<CatalogItem> = cutlass_editor::CAPTION_PRESETS
        .iter()
        .map(|preset| CatalogItem {
            id: preset.id,
            name: preset.name,
            categories: preset.categories,
            tile: cutlass_editor::CatalogTile::Preset(preset),
        })
        .collect();
    let worn = shell.caption_preset();
    let picked = catalog_page(
        shell,
        ui,
        state,
        &CatalogPage {
            name: "presets",
            search: Some(t!("inspector-look-search-captions")),
            categories: cutlass_editor::PRESET_CATEGORIES,
        },
        &items,
        Some(worn.as_deref().unwrap_or_default()),
    );
    match picked {
        Some("") => send(shell, Shell::clear_caption_preset),
        Some(id) => send(shell, |shell| shell.set_caption_preset(id)),
        None => {}
    }
}

/// The Bubble page: None, then each bubble, the title's own outlined. A
/// pick shapes its background and colors it and the letters; None takes
/// the bubble and its background off.
fn bubble_page(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let Some(look) = shell.text_look() else {
        return;
    };
    let items: Vec<CatalogItem> = cutlass_editor::BUBBLE_LOOKS
        .iter()
        .map(|bubble| CatalogItem {
            id: bubble.id,
            name: bubble.name,
            categories: bubble.categories,
            tile: cutlass_editor::CatalogTile::Bubble(bubble),
        })
        .collect();
    // A bubble of another color still is not None.
    let worn = cutlass_editor::bubble_look_of(&look)
        .map(|bubble| bubble.id)
        .or(look.bubble.is_empty().then_some(""));
    let picked = catalog_page(
        shell,
        ui,
        state,
        &CatalogPage {
            name: "bubbles",
            search: None,
            categories: cutlass_editor::BUBBLE_CATEGORIES,
        },
        &items,
        worn,
    );
    match picked {
        Some("") => send(shell, |shell| shell.set_text_bubble("")),
        Some(id) => send(shell, |shell| shell.set_bubble_look(id)),
        None => {}
    }
}

/// The Effects page: None, then each look, the title's own outlined. A
/// pick sets its outline, shadow and glow, and for some its letters' color.
fn effect_page(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let Some(look) = shell.text_look() else {
        return;
    };
    let items: Vec<CatalogItem> = cutlass_editor::TEXT_EFFECTS
        .iter()
        .map(|effect| CatalogItem {
            id: effect.id,
            name: effect.name,
            categories: effect.categories,
            tile: cutlass_editor::CatalogTile::Effect(effect),
        })
        .collect();
    let worn = cutlass_editor::text_effect_of(&look).map(|effect| {
        if effect.id == cutlass_editor::NO_TEXT_EFFECT.id {
            ""
        } else {
            effect.id
        }
    });
    let picked = catalog_page(
        shell,
        ui,
        state,
        &CatalogPage {
            name: "effects",
            search: Some(t!("inspector-look-search-text")),
            categories: cutlass_editor::EFFECT_CATEGORIES,
        },
        &items,
        worn,
    );
    match picked {
        Some("") => send(shell, |shell| {
            shell.set_text_effect(cutlass_editor::NO_TEXT_EFFECT.id)
        }),
        Some(id) => send(shell, |shell| shell.set_text_effect(id)),
        None => {}
    }
}

fn later_tiles(ui: &mut Ui, names: &[&str]) {
    ui.add_space(8.0);
    ui.add_enabled_ui(false, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::splat(6.0);
            for name in names {
                ui.add_sized([64.0, 48.0], ui::Button::new(*name).text_size(11.0));
            }
        });
    })
    .response
    .on_disabled_hover_text(later());
}

/// The indented body under a section.
pub(super) fn body(ui: &mut Ui, add: impl FnOnce(&mut Ui)) {
    ui.add_space(ROW_GAP);
    ui.vertical(add);
    ui.add_space(ROW_GAP);
}

pub(super) fn row_label(ui: &mut Ui, label: &str) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(LABEL_WIDTH, ROW_HEIGHT), Sense::hover());
    let color = if ui.is_enabled() {
        tokens::TEXT
    } else {
        tokens::FAINT
    };
    ui.painter().with_clip_rect(rect).text(
        rect.left_center(),
        Align2::LEFT_CENTER,
        label,
        FontId::proportional(12.0),
        color,
    );
}

pub(super) fn label_row(ui: &mut Ui, label: &str, add: impl FnOnce(&mut Ui)) {
    ui.horizontal(|ui| {
        row_label(ui, label);
        add(ui);
    });
    ui.add_space(ROW_GAP);
}

/// A slider row: name, track, value box. Each new value is sent as the
/// track moves, so the preview follows; the shell joins a held drag into
/// one undo step.
pub(super) fn slider(
    ui: &mut Ui,
    state: &mut InspectorState,
    key: &str,
    label: &str,
    stored: f64,
    range: std::ops::RangeInclusive<f64>,
    show: impl Fn(f64) -> String,
) -> Option<f64> {
    let mut value = state.live.get(key).copied().unwrap_or(stored);
    let mut moved = None;
    // The box takes typing only where it shows the value itself, give or
    // take its suffix; a box that shows a converted value stays read-only.
    let (low, high) = (*range.start(), *range.end());
    let near = |at: f64| {
        leading_number(&show(at))
            .is_some_and(|shown| (shown - at).abs() <= (high - low).abs() * 0.01)
    };
    let typable = near(low) && near(high);
    ui.horizontal(|ui| {
        row_label(ui, label);
        let track = (ui.available_width() - VALUE_WIDTH - 8.0).max(40.0);
        let response = ui.add(ui::Slider::new(&mut value, range).name(label).width(track));
        if response.changed() {
            state.live.insert(key.to_owned(), value);
            moved = Some(value).filter(|value| *value != stored);
        }
        if typable {
            // i18n: not shown: what the typed text is kept under.
            let text = state.fields.entry(format!("{key} value")).or_default();
            let salt = ("slider-value", key);
            // Show the value before the box draws, unless it is being typed in.
            let id = ui.make_persistent_id(egui::IdSalt::new(salt));
            if !ui.memory(|memory| memory.has_focus(id)) {
                *text = show(value);
            }
            let field = ui::Field::new(text)
                .id_salt(salt)
                .name(label)
                .width(VALUE_WIDTH)
                .text_size(12.0)
                .show(ui);
            if super::commits(ui, &field.response)
                && let Some(typed) = leading_number(text)
            {
                let typed = typed.clamp(low, high);
                moved = Some(typed).filter(|typed| *typed != stored);
            }
        } else {
            value_box(ui, &show(value));
        }
    });
    ui.add_space(ROW_GAP);
    // The value shown follows the track while held, then the stored one.
    if !ui.input(|input| input.pointer.any_down()) {
        state.live.remove(key);
    }
    moved
}

/// The number a value box's text starts with, such as 90 in `90%`.
fn leading_number(text: &str) -> Option<f64> {
    let text = text.trim();
    let end = text
        .char_indices()
        .find(|&(index, c)| {
            !(c.is_ascii_digit() || c == '.' || (index == 0 && matches!(c, '-' | '+' | '−')))
        })
        .map_or(text.len(), |(index, _)| index);
    text[..end]
        .replace('−', "-")
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
}

fn later_slider(ui: &mut Ui, label: &str, value: f64, shown: &str) {
    ui.add_enabled_ui(false, |ui| {
        ui.horizontal(|ui| {
            row_label(ui, label);
            let track = (ui.available_width() - VALUE_WIDTH - 8.0).max(40.0);
            let mut value = value;
            ui.add(
                ui::Slider::new(&mut value, -1000.0..=1000.0)
                    .name(label)
                    .width(track),
            );
            value_box(ui, shown);
        });
    })
    .response
    .on_disabled_hover_text(later());
    ui.add_space(ROW_GAP);
}

pub(super) fn value_box(ui: &mut Ui, text: &str) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(VALUE_WIDTH, ROW_HEIGHT), Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::same(8), BOX);
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        text,
        FontId::proportional(12.0),
        tokens::TEXT,
    );
}

/// A name and two number boxes at the right. A box whose stored value is
/// NaN is left out. `Some` is a new finite number typed into that box.
pub(super) fn pair_row(
    ui: &mut Ui,
    state: &mut InspectorState,
    label: &str,
    first: (&str, f64),
    second: (&str, f64),
) -> (Option<f64>, Option<f64>) {
    let mut out = (None, None);
    ui.horizontal(|ui| {
        row_label(ui, label);
        // A lone box is as wide as the first of a pair, so the boxes line
        // up down the column.
        let width =
            ((ui.available_width() - ui.spacing().item_spacing.x) / 2.0).max(PAIR_BOX - 24.0);
        out.0 = number_box(ui, state, &format!("{label} {}", first.0), first, width);
        if !second.1.is_nan() {
            out.1 = number_box(ui, state, &format!("{label} {}", second.0), second, width);
        }
    });
    ui.add_space(ROW_GAP);
    out
}

pub(super) fn number_box(
    ui: &mut Ui,
    state: &mut InspectorState,
    key: &str,
    (unit, stored): (&str, f64),
    width: f32,
) -> Option<f64> {
    // Never show a minus sign on zero.
    let stored = stored + 0.0;
    let text = state.fields.entry(key.to_owned()).or_default();
    let mut edited = None;
    let field = ui::Field::new(text)
        .name(key)
        .width(width)
        .height(ROW_HEIGHT)
        .ink(Color32::WHITE);
    let field = if unit == "°" {
        field.icon("rotate")
    } else {
        field.unit(unit)
    };
    let shown = field.scrub().show(ui);
    let response = shown.response;
    // A drag on the unit counts from the value at the press, one step a
    // point. The shell joins a held drag into one undo step.
    // i18n: not shown: what the value at the press is kept under.
    let start_key = format!("{key} scrub start");
    // i18n: not shown: what the drag's step is kept under.
    let step_key = format!("{key} scrub step");
    if let Some(moved) = shown.scrub {
        let start = *state.live.entry(start_key).or_insert(stored);
        let step = *state
            .live
            .entry(step_key)
            .or_insert(if stored.fract() == 0.0 { 1.0 } else { 0.1 });
        // Shift already makes `moved` a tenth; land on a tenth of a step
        // then too.
        let grain = if ui.input(|input| input.modifiers.shift) {
            step * 0.1
        } else {
            step
        };
        let value = start + f64::from(moved) * step;
        edited = Some((value / grain).round() * grain);
    } else {
        state.live.remove(&start_key);
        state.live.remove(&step_key);
    }
    if super::commits(ui, &response) {
        edited = text
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|value| value.is_finite());
    }
    if !response.has_focus() {
        let shown = if stored.fract() == 0.0 {
            format!("{stored:.0}")
        } else {
            format!("{stored:.2}")
        };
        *text = shown;
    }
    edited.filter(|value| *value != stored)
}

/// A name and a swatch that opens a color picker. The color is sent once,
/// when the pointer lets go. An empty stored color shows white.
pub(super) fn color_row(
    ui: &mut Ui,
    state: &mut InspectorState,
    key: &str,
    label: &str,
    stored: &str,
) -> Option<String> {
    color_row_with(ui, state, key, label, stored, |_| {})
}

/// A colour row with something more at its right end, ahead of the swatch.
fn color_row_with(
    ui: &mut Ui,
    state: &mut InspectorState,
    key: &str,
    label: &str,
    stored: &str,
    end: impl FnOnce(&mut Ui),
) -> Option<String> {
    let stored_color = parse_hex(stored).unwrap_or(Color32::WHITE);
    let mut color = state.colors.get(key).copied().unwrap_or(stored_color);
    label_row(ui, label, |ui| {
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            end(ui);
            let response = egui::color_picker::color_edit_button_srgba(
                ui,
                &mut color,
                egui::color_picker::Alpha::Opaque,
            );
            widgets::named(&response, label);
            if response.changed() {
                state.colors.insert(key.to_owned(), color);
            }
        });
    });
    if ui.input(|input| input.pointer.any_down()) {
        return None;
    }
    let picked = state.colors.remove(key)?;
    let hex = format!("#{:02X}{:02X}{:02X}", picked.r(), picked.g(), picked.b());
    (picked != stored_color || stored.is_empty()).then_some(hex)
}

/// `#RRGGBB`, `RRGGBB`, or `0xAARRGGBB`.
fn parse_hex(text: &str) -> Option<Color32> {
    let text = text.trim();
    let digits = text
        .strip_prefix('#')
        .or_else(|| {
            text.strip_prefix("0x")
                .map(|rest| rest.get(2..).unwrap_or(rest))
        })
        .unwrap_or(text);
    if digits.len() != 6 {
        return None;
    }
    let value = u32::from_str_radix(digits, 16).ok()?;
    let [_, r, g, b] = value.to_be_bytes();
    Some(Color32::from_rgb(r, g, b))
}

pub(super) fn switch_row(ui: &mut Ui, label: &str, on: bool, editable: bool) -> egui::Response {
    // The caller flips the stored value on a click; this copy only draws.
    let mut shown = on;
    let response = ui
        .horizontal(|ui| {
            ui.set_min_height(ROW_HEIGHT);
            ui.add_enabled_ui(editable, |ui| ui::switch_row(ui, label, &mut shown))
                .inner
        })
        .inner;
    ui.add_space(ROW_GAP);
    response
}

pub(super) fn check_box(ui: &mut Ui, on: bool, name: &str) -> egui::Response {
    // The caller flips the stored value on a click; this copy only draws.
    let mut shown = on;
    ui.add(ui::Check::new(&mut shown, "").name(name))
}

pub(super) fn icon_toggle(ui: &mut Ui, name: &str, tip: &str, on: bool) -> egui::Response {
    ui.add(
        ui::Button::icon(name)
            .on(on)
            .min_size(Vec2::splat(24.0))
            .tip(tip),
    )
}

/// A row of icon buttons on a dark bar. Returns the value of the one clicked.
fn icon_bar<T: Copy>(ui: &mut Ui, items: &[(&str, &str, Option<T>)]) -> Option<T> {
    let mut picked = None;
    ui::Surface::inset().show(ui, |ui| {
        ui.horizontal(|ui| {
            let gap = ((ui.available_width() - 24.0 * items.len() as f32)
                / (items.len().max(2) - 1) as f32)
                .max(2.0);
            ui.spacing_mut().item_spacing.x = gap;
            for (icon, tip, value) in items {
                if icon_toggle(ui, icon, tip, false).clicked() {
                    picked = *value;
                }
            }
        });
    });
    ui.add_space(ROW_GAP);
    picked
}

fn paint_icon(ui: &Ui, rect: Rect, name: &str, color: Color32) {
    let mark = Rect::from_center_size(rect.center(), Vec2::splat(16.0));
    if icons::paint(ui.painter(), mark, name, color).is_err() {
        ui.painter().text(
            rect.center(),
            Align2::CENTER_CENTER,
            "?",
            FontId::proportional(11.0),
            color,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::leading_number;

    #[test]
    fn a_value_box_reads_the_number_before_its_suffix() {
        assert_eq!(leading_number("90%"), Some(90.0));
        assert_eq!(leading_number(" -12.5 dB"), Some(-12.5));
        assert_eq!(leading_number("−3"), Some(-3.0));
        assert_eq!(leading_number("1.0x"), Some(1.0));
        assert_eq!(leading_number("-inf dB"), None);
        assert_eq!(leading_number("%"), None);
    }
}
