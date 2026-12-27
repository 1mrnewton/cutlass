//! A multi-camera clip in the inspector: the angle its cut shows, the list
//! of angles and how each was lined up, a slide by hand, the sound that is
//! kept, and Flatten. And its rows in the clip menu.

use cutlass_i18n::t;
use cutlass_model::Micros;
use egui::{RichText, Ui, Vec2};

use crate::menu::Entry;
use crate::shell::{AngleView, MulticamView, Shell, ShellError};
use crate::{tokens, ui};

use super::inspector::{InspectorState, ROW_GAP, ROW_HEIGHT, label_row, note, send};

/// The clip menu row of an angle: this and its place in the list.
pub(super) const ANGLE_ROW: &str = "angle:";
/// The longest slide in one go, a day, in microseconds.
const FARTHEST: f64 = 86_400.0e6;
const PICKED: &str = "angle-slide";
const UNIT: &str = "angle-slide-unit";
// i18n: not shown: the key the typed amount is kept under.
const AMOUNT: &str = "angle-slide amount";

/// The ids and labels of the Angle submenu's rows.
pub(super) fn menu_rows(view: Option<&MulticamView>) -> Vec<(String, String)> {
    let Some(view) = view else {
        return Vec::new();
    };
    view.pictures()
        .enumerate()
        .map(|(place, angle)| {
            let label = match (angle.id == view.shown, angle.trouble, &angle.missing) {
                (true, _, _) => t!("multicam-angle-showing", name = angle.name.as_str()),
                (false, Some(trouble), _) => t!(
                    "multicam-angle-trouble",
                    name = angle.name.as_str(),
                    trouble = trouble.short().to_lowercase()
                ),
                (false, None, Some(missing)) => t!(
                    "multicam-angle-no-picture",
                    name = angle.name.as_str(),
                    when = missing.short()
                ),
                (false, None, None) => angle.name.clone(),
            };
            (format!("{ANGLE_ROW}{place}"), label)
        })
        .collect()
}

/// [`menu_rows`] as entries.
pub(super) fn menu_entries(rows: &[(String, String)]) -> Vec<Entry<'_>> {
    rows.iter()
        .map(|(id, label)| crate::menu::named(id, label))
        .collect()
}

/// The angle a row of the Angle submenu stands for.
pub(super) fn row_angle<'a>(view: Option<&'a MulticamView>, row: &str) -> Option<&'a AngleView> {
    let place = row.strip_prefix(ANGLE_ROW)?.parse().ok()?;
    view?.pictures().nth(place)
}

/// What the edge two touching clips share does when dragged, for its hint.
pub(super) fn edge_hint(cameras: bool) -> String {
    let hold = if cfg!(target_os = "macos") {
        // i18n: not shown: a key's name, the same in every language.
        "Option"
    } else {
        // i18n: not shown: a key's name, the same in every language.
        "Alt"
    };
    if cameras {
        t!("multicam-edge-cut", hold = hold)
    } else {
        t!("multicam-edge-trim", hold = hold)
    }
}

fn heading(ui: &mut Ui, text: &str) {
    ui.add_space(ROW_GAP);
    ui.label(RichText::new(text).size(12.0).color(tokens::MUTED));
    ui.add_space(ROW_GAP);
}

/// A line saying what an angle does not have.
fn missing_line(ui: &mut Ui, text: &str) {
    ui.add(
        egui::Label::new(RichText::new(text).size(11.0).color(tokens::METER_LOUD))
            .wrap()
            .selectable(false),
    );
    ui.add_space(ROW_GAP);
}

/// What an angle has none of while it was not recording.
#[derive(Clone, Copy)]
enum Lacks {
    Picture,
    Sound,
}

/// A dropdown of `angles` with `current` in it; the id of another one
/// picked. `lacks` is what an angle has none of while it was not recording,
/// said beside its name when this cut plays such a moment.
fn angle_box(
    ui: &mut Ui,
    salt: &str,
    angles: &[&AngleView],
    current: Option<&str>,
    lacks: Option<Lacks>,
) -> Option<String> {
    let named = angles
        .iter()
        .find(|angle| Some(angle.id.as_str()) == current)
        .map_or(t!("multicam-angle-none"), |angle| angle.name.as_str());
    let mut picked = None;
    let width = ui.available_width();
    egui::ComboBox::from_id_salt(salt)
        .width(width)
        .truncate()
        .selected_text(named)
        .show_ui(ui, |ui| {
            for angle in angles {
                let on = Some(angle.id.as_str()) == current;
                let name = match (lacks, angle.trouble, &angle.missing) {
                    (Some(_), Some(trouble), _) => t!(
                        "multicam-angle-trouble",
                        name = angle.name.as_str(),
                        trouble = trouble.short().to_lowercase()
                    ),
                    (Some(Lacks::Picture), None, Some(missing)) => t!(
                        "multicam-angle-no-picture",
                        name = angle.name.as_str(),
                        when = missing.short()
                    ),
                    (Some(Lacks::Sound), None, Some(missing)) => t!(
                        "multicam-angle-no-sound",
                        name = angle.name.as_str(),
                        when = missing.short()
                    ),
                    _ => angle.name.clone(),
                };
                if ui.add(ui::Choice::new(on, name.as_str()).wide()).clicked() && !on {
                    picked = Some(angle.id.clone());
                }
            }
        });
    picked
}

/// The Angles tab. Nothing in it folds away, so what is heard is always in
/// sight.
pub(super) fn angles_tab(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let Some(view) = shell.multicam() else {
        note(ui, t!("multicam-pick-one"));
        return;
    };
    if shell.angle_files_pending() {
        ui.ctx().request_repaint();
    }
    ui.add_space(ROW_GAP);
    let open = shell.angle_viewer_showing();
    if ui
        .add(
            ui::Button::new(if open {
                t!("multicam-viewer-close")
            } else {
                t!("multicam-viewer-open")
            })
            .text_size(12.0)
            .full_width()
            .tip(t!("multicam-viewer-tip")),
        )
        .clicked()
    {
        send(shell, Shell::toggle_angle_viewer);
    }
    ui.add_space(ROW_GAP);
    let pictures: Vec<&AngleView> = view.pictures().collect();
    let mut picked = None;
    label_row(ui, t!("multicam-shows"), |ui| {
        picked = angle_box(
            ui,
            "angle-shown",
            &pictures,
            Some(&view.shown),
            Some(Lacks::Picture),
        );
    });
    if let Some(angle) = picked {
        send(shell, |shell| shell.set_angle(&angle));
    }
    let shown = pictures.iter().find(|angle| angle.id == view.shown);
    if let Some(missing) = shown.and_then(|angle| angle.missing.as_ref()) {
        missing_line(ui, &t!("multicam-no-picture", when = missing.when()));
    }
    remove_cuts(shell, ui);
    sound(shell, ui, &view);
    heading(ui, t!("multicam-angles"));
    for (place, angle) in view.angles.iter().enumerate() {
        angle_row(shell, ui, state, place, angle);
    }
    // How another camera gets in: a row added inside the clip is not an angle,
    // and would play under every cut.
    note(ui, t!("multicam-angles-fixed"));
    slide(shell, ui, state, &view);
    ui.add_space(ROW_GAP);
    if ui
        .add(
            ui::Button::new(t!("multicam-flatten"))
                .text_size(12.0)
                .full_width()
                .tip(t!("multicam-flatten-tip")),
        )
        .clicked()
    {
        send(shell, Shell::flatten_multicam);
    }
    note(ui, t!("multicam-no-preprocess"));
}

/// The way back from a cut: this one, or all of them.
fn remove_cuts(shell: &mut Shell, ui: &mut Ui) {
    type Remove = fn(&mut Shell) -> Result<(), ShellError>;
    let buttons: [(&str, &str, Remove); 2] = [
        (
            t!("multicam-remove-cut"),
            t!("multicam-remove-cut-tip"),
            Shell::remove_cut,
        ),
        (
            t!("multicam-remove-cuts"),
            t!("multicam-remove-cuts-tip"),
            Shell::remove_cuts,
        ),
    ];
    let mut picked = None;
    ui.horizontal_wrapped(|ui| {
        for (name, tip, remove) in buttons {
            if ui
                .add(ui::Button::new(name).text_size(12.0).tip(tip))
                .clicked()
            {
                picked = Some(remove);
            }
        }
    });
    if let Some(remove) = picked {
        send(shell, remove);
    }
}

fn sound(shell: &mut Shell, ui: &mut Ui, view: &MulticamView) {
    let sounding: Vec<&AngleView> = view.angles.iter().filter(|angle| angle.sounds).collect();
    heading(ui, t!("multicam-sound"));
    if sounding.is_empty() {
        ui.label(
            RichText::new(t!("multicam-sound-none"))
                .size(12.0)
                .color(tokens::TEXT),
        );
        return;
    }
    let mut follow = None;
    ui::Segmented::show(ui, |ui| {
        for (choice, name, tip) in [
            (
                false,
                t!("multicam-sound-one"),
                t!("multicam-sound-one-tip"),
            ),
            (
                true,
                t!("multicam-sound-follow"),
                t!("multicam-sound-follow-tip"),
            ),
        ] {
            if ui
                .add(ui::Choice::new(view.follow == choice, name).tip(tip))
                .clicked()
                && view.follow != choice
            {
                follow = Some(choice);
            }
        }
    });
    ui.add_space(ROW_GAP);
    if let Some(follow) = follow {
        send(shell, |shell| shell.set_multicam_sound(None, follow));
    }
    if view.follow {
        turned_down(shell, ui, view);
        return;
    }
    let mut picked = None;
    label_row(ui, t!("multicam-hear"), |ui| {
        picked = angle_box(
            ui,
            "angle-heard",
            &sounding,
            view.sound.as_deref(),
            Some(Lacks::Sound),
        );
    });
    if let Some(angle) = picked {
        send(shell, |shell| shell.set_multicam_sound(Some(&angle), false));
    }
    turned_down(shell, ui, view);
    let heard = sounding
        .iter()
        .find(|angle| Some(&angle.id) == view.sound.as_ref());
    if let Some(missing) = heard.and_then(|angle| angle.missing.as_ref()) {
        missing_line(ui, &t!("multicam-silent", when = missing.when()));
    }
}

/// Which of the angles chosen to be heard are at volume 0, and the way to
/// hear them.
fn turned_down(shell: &mut Shell, ui: &mut Ui, view: &MulticamView) {
    let quiet = view.heard_at_nothing();
    let (Some(first), more) = (quiet.first(), quiet.len().saturating_sub(1)) else {
        return;
    };
    let line = match more {
        0 => t!("multicam-quiet", name = *first),
        more => t!("multicam-quiet-more", name = *first, count = more),
    };
    missing_line(ui, &line);
    let button = ui::Button::new(t!("multicam-turn-up"))
        .text_size(12.0)
        .tip(t!("multicam-turn-up-tip"));
    if ui.add(button).clicked() {
        send(shell, |shell| shell.set_multicam_sound(None, view.follow));
    }
    ui.add_space(ROW_GAP);
}

/// One angle: its name to type over, its file, and how it was lined up.
fn angle_row(
    shell: &mut Shell,
    ui: &mut Ui,
    state: &mut InspectorState,
    place: usize,
    angle: &AngleView,
) {
    let typed = state
        .fields
        // i18n: not shown: the key the typed name is kept under.
        .entry(format!("angle-name {}", angle.id))
        .or_default();
    let width = ui.available_width();
    let response = ui::Field::new(typed)
        .id_salt(("angle-name", angle.id.as_str()))
        .name(t!("multicam-angle-name", number = place + 1))
        .hint(t!("multicam-angle-name-hint"))
        .width(width)
        .text_size(12.0)
        .char_limit(cutlass_session::MAX_ANGLE_NAME)
        .show(ui)
        .response;
    if super::commits(ui, &response) && *typed != angle.name {
        let name = typed.clone();
        send(shell, |shell| shell.rename_angle(&angle.id, &name));
        // A refused name, or a blank one, goes back to what is kept. A frame
        // can be laid out twice, so the box must not be left empty here.
        let kept = shell.multicam().and_then(|view| {
            let mut angles = view.angles.into_iter();
            angles.find(|known| known.id == angle.id)
        });
        *typed = kept.map(|known| known.name).unwrap_or_default();
    } else if !response.has_focus() {
        angle.name.clone_into(typed);
    }
    let file = t!(
        "multicam-angle-file",
        file = angle.file.as_str(),
        start = shell.timecode_at(angle.starts),
        end = shell.timecode_at(angle.ends)
    );
    ui.add(
        egui::Label::new(RichText::new(&file).size(11.0).color(tokens::MUTED))
            .truncate()
            .selectable(false),
    );
    if let Some(trouble) = angle.trouble {
        missing_line(ui, &trouble.help(&angle.name));
    }
    if !angle.how.is_empty() {
        let color = if angle.guess {
            tokens::METER_LOUD
        } else {
            tokens::MUTED
        };
        ui.add(
            egui::Label::new(RichText::new(&angle.how).size(11.0).color(color))
                .wrap()
                .selectable(false),
        );
    }
    ui.add_space(8.0);
}

/// The typed amount in microseconds, or why it is not one.
fn amount(shell: &Shell, typed: &str, frames: bool) -> Result<Micros, ShellError> {
    let wrong = |what: &str| Err(ShellError::Unavailable(what.to_owned()));
    let Ok(number) = typed.trim().parse::<f64>() else {
        return wrong(t!("refusal-slide-typed"));
    };
    if !number.is_finite() || number <= 0.0 {
        return wrong(t!("refusal-slide-above-zero"));
    }
    #[allow(clippy::cast_possible_truncation)]
    let by = if frames {
        if number.fract() != 0.0 {
            return wrong(t!("refusal-slide-whole-frames"));
        }
        if number > FARTHEST {
            return wrong(t!("refusal-slide-too-far"));
        }
        shell.frames_long(number as i64)
    } else {
        // Out of range stays out of range once rounded.
        Micros((number * 1_000.0).round() as i64)
    };
    #[allow(clippy::cast_precision_loss)]
    if by.0 as f64 > FARTHEST {
        return wrong(t!("refusal-slide-too-far"));
    }
    if by.0 == 0 {
        return wrong(t!("refusal-slide-above-zero"));
    }
    Ok(by)
}

/// Slide one angle beside the others by hand.
fn slide(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState, view: &MulticamView) {
    heading(ui, t!("multicam-slide"));
    // The one this cut shows, until another is picked.
    let shown = view
        .angles
        .iter()
        .position(|angle| angle.id == view.shown)
        .unwrap_or_default();
    let at = state
        .chips
        .get(PICKED)
        .copied()
        .filter(|at| *at < view.angles.len())
        .unwrap_or(shown);
    let Some(angle) = view.angles.get(at) else {
        return;
    };
    let every: Vec<&AngleView> = view.angles.iter().collect();
    let mut picked = None;
    label_row(ui, t!("multicam-slide-angle"), |ui| {
        picked = angle_box(ui, "angle-slid", &every, Some(&angle.id), None);
    });
    if let Some(next) = picked.and_then(|id| view.angles.iter().position(|angle| angle.id == id)) {
        state.chips.insert(PICKED, next);
    }
    let frames = state.chips.get(UNIT).copied().unwrap_or_default() == 0;
    label_row(ui, t!("multicam-slide-by"), |ui| {
        let typed = state
            .fields
            .entry(AMOUNT.to_owned())
            .or_insert_with(|| "1".to_owned());
        ui::Field::new(typed)
            .id_salt(AMOUNT)
            .name(t!("multicam-slide-by-field"))
            .width(48.0)
            .text_size(12.0)
            .char_limit(12)
            .show(ui);
        ui::Segmented::show(ui, |ui| {
            let units = [t!("multicam-slide-frames"), t!("multicam-slide-ms")];
            for (unit, name) in units.into_iter().enumerate() {
                if ui
                    .add(ui::Choice::new(frames == (unit == 0), name))
                    .clicked()
                {
                    state.chips.insert(UNIT, unit);
                }
            }
        });
    });
    let mut later = None;
    ui.horizontal(|ui| {
        let size = Vec2::new(
            (ui.available_width() - ui.spacing().item_spacing.x) / 2.0,
            ROW_HEIGHT,
        );
        for (is_later, name, tip) in [
            (
                false,
                t!("multicam-slide-earlier"),
                t!("multicam-slide-earlier-tip"),
            ),
            (
                true,
                t!("multicam-slide-later"),
                t!("multicam-slide-later-tip"),
            ),
        ] {
            if ui
                .add(
                    ui::Button::new(name)
                        .text_size(12.0)
                        .min_size(size)
                        .tip(tip),
                )
                .clicked()
            {
                later = Some(is_later);
            }
        }
    });
    if let Some(later) = later {
        let typed = state.fields.get(AMOUNT).cloned().unwrap_or_default();
        send(shell, |shell| {
            let by = amount(shell, &typed, frames)?;
            shell.slide_angle(&angle.id, Micros(if later { by.0 } else { -by.0 }))
        });
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::SegmentId;
    use egui::{Pos2, accesskit::Role};
    use egui_kittest::Harness;
    use egui_kittest::kittest::Queryable;

    use super::*;
    use crate::shell::multicam::tests::{cameras, cut_at, made, opened};
    use crate::shell::tests::{Temp, land_job};
    use crate::view::tests::text_pos;
    use crate::view::{Shelf, ViewState, show};

    type Window<'a> = Harness<'a, (Shell, ViewState)>;

    /// The window around `shell`. With `CUTLASS_RENDER_DIR` set it is
    /// painted by the real renderer, for [`keep`].
    fn window<'a>(shell: Shell, size: Vec2) -> Window<'a> {
        let mut view = ViewState::new();
        // The empty media shelf's line has a glyph the test fonts lack.
        view.library_shelf = Shelf::Filters;
        let mut builder = Harness::builder().with_size(size);
        if std::env::var_os("CUTLASS_RENDER_DIR").is_some() {
            builder = builder.allow_missing_glyphs().wgpu();
        }
        let mut harness = builder.build_ui_state(
            |ui, (shell, view): &mut (Shell, ViewState)| show(shell, ui, view, None),
            (shell, view),
        );
        harness.run_steps(3);
        harness
    }

    fn keep(harness: &mut Window<'_>, name: &str) {
        if let Some(dir) = std::env::var_os("CUTLASS_RENDER_DIR").map(std::path::PathBuf::from) {
            std::fs::create_dir_all(&dir).unwrap();
            let picture = harness.render().unwrap();
            picture.save(dir.join(format!("{name}.png"))).unwrap();
        }
    }

    fn angles(harness: &Window<'_>) -> MulticamView {
        harness.state().0.multicam().unwrap()
    }

    fn click(harness: &mut Window<'_>, at: Pos2) {
        harness.hover_at(at);
        harness.run_steps(2);
        for pressed in [true, false] {
            harness.event(egui::Event::PointerButton {
                pos: at,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::default(),
            });
            harness.run_steps(1);
        }
        harness.run_steps(2);
    }

    /// Where the menu row `text` is: the menu is painted over the rest, so
    /// it is the last of the words like it.
    fn row_at(harness: &Window<'_>, text: &str) -> Pos2 {
        fn last(shape: &egui::Shape, wanted: &str) -> Option<Pos2> {
            match shape {
                egui::Shape::Text(shape) if shape.galley.text() == wanted => Some(shape.pos),
                egui::Shape::Vec(shapes) => {
                    shapes.iter().rev().find_map(|shape| last(shape, wanted))
                }
                _ => None,
            }
        }
        let mut shapes = harness.output().shapes.iter().rev();
        let found = shapes.find_map(|clipped| last(&clipped.shape, text));
        assert!(found.is_some(), "no row {text}");
        found.unwrap() + Vec2::new(4.0, 2.0)
    }

    /// Click the menu row `text`.
    fn row(harness: &mut Window<'_>, text: &str) {
        let at = row_at(harness, text);
        click(harness, at);
    }

    fn menu(harness: &mut Window<'_>) {
        harness.state_mut().0.open_clip_menu(500.0, 20.0);
        harness.run_steps(3);
    }

    #[test]
    fn the_menu_makes_a_clip_shows_another_angle_and_flattens() {
        let temp = Temp::new();
        cameras(&temp.path);
        let mut harness = window(
            opened(&temp, &["wide", "close", "mic"]),
            Vec2::new(1280.0, 900.0),
        );
        menu(&mut harness);
        row(&mut harness, "Create multi-camera clip");
        assert!(harness.state().0.clip_menu().is_none());
        if harness.state().0.job().is_some() {
            land_job(&mut harness.state_mut().0);
        }
        harness.run_steps(3);
        assert_eq!(angles(&harness).angles.len(), 3);

        menu(&mut harness);
        // Off, with why.
        assert!(
            text_pos(
                harness.output(),
                "Pre-process (off: each cut has its own angle)"
            )
            .is_some()
        );
        let angle = row_at(&harness, "Angle");
        harness.hover_at(angle);
        harness.run_steps(4);
        keep(&mut harness, "multicam-menu");
        assert!(text_pos(harness.output(), "Camera 1 (showing)").is_some());
        // A recorder has no picture to show.
        // The second camera ran for 8 of the clip's 24 seconds.
        row(&mut harness, "Camera 2 (no picture for 16.0 s)");
        assert_eq!(angles(&harness).shown, "angle-2");
        let shell = &mut harness.state_mut().0;
        shell.undo().unwrap();
        cut_at(shell, 9);
        harness.run_steps(2);
        menu(&mut harness);
        row(&mut harness, "Flatten multi-camera clip");
        let shell = &harness.state().0;
        assert!(shell.multicam().is_none());
    }

    #[test]
    fn picks_that_cannot_be_synced_or_be_angles_are_told_why() {
        let temp = Temp::new();
        cameras(&temp.path);
        let mut harness = window(opened(&temp, &["wide"]), Vec2::new(1280.0, 900.0));
        let said = |harness: &mut Window<'_>, name: &str| {
            harness.state_mut().0.set_notice("");
            menu(harness);
            row(harness, name);
            let shell = &harness.state().0;
            assert!(shell.job().is_none() && shell.clip_menu().is_none());
            shell.notice().to_owned()
        };
        let (create, sync) = ("Create multi-camera clip", "Sync video and audio");
        let few = "pick two or more clips of the same moment, at normal speed and played forwards";
        let alone = "pick a video clip and the sound that goes with it, at normal speed and played forwards";
        assert_eq!(said(&mut harness, create), few);
        assert_eq!(said(&mut harness, sync), alone);
        // Two of them, one played backwards.
        let shell = &mut harness.state_mut().0;
        shell
            .apply(cutlass_session::Request::SetReverse {
                segment_id: "wide".into(),
                reverse: true,
                path: String::new(),
            })
            .unwrap();
        shell.toggle_selected(SegmentId::new("close"));
        assert_eq!(said(&mut harness, create), few);
        assert_eq!(said(&mut harness, sync), alone);
        // One that has its angles already.
        let temp = Temp::new();
        let mut desktop = made(&temp);
        desktop.toggle_selected(SegmentId::new("other"));
        let mut harness = window(desktop, Vec2::new(1280.0, 900.0));
        assert_eq!(
            said(&mut harness, create),
            "a multi-camera clip takes no more cameras; pick all the recordings themselves and make another"
        );
    }

    #[test]
    fn the_panel_names_slides_and_picks_the_sound() {
        let temp = Temp::new();
        let mut desktop = made(&temp);
        cut_at(&mut desktop, 10);
        desktop.select(Some(SegmentId::new("second-cut")));
        desktop.set_notice("");
        let mut harness = window(desktop, Vec2::new(1280.0, 1200.0));
        keep(&mut harness, "multicam-panel");
        assert_eq!(angles(&harness).shown, "angle-2");
        // The cut runs on after the second camera and the recorder stopped.
        for line in [
            "No picture for the last 9.8 s of this cut",
            "Silent for the last 2.0 s of this cut",
        ] {
            assert!(text_pos(harness.output(), line).is_some(), "{line}");
        }

        let field = |harness: &Window<'_>| {
            let node = harness.get_by_role_and_label(Role::TextInput, "Name of angle 2");
            node.rect().center()
        };
        let at = field(&harness);
        click(&mut harness, at);
        harness.key_press(egui::Key::End);
        harness.event(egui::Event::Text(" left".to_owned()));
        harness.run_steps(2);
        harness.key_press(egui::Key::Enter);
        harness.run_steps(3);
        assert_eq!(harness.state().0.notice(), "");
        assert_eq!(angles(&harness).angles[1].name, "Camera 2 left");
        // The clips on the timeline go by it.
        assert!(text_pos(harness.output(), "Camera 2 left").is_some());

        let was = angles(&harness).angles[1].starts.0;
        harness.get_by_label("Later").click();
        harness.run_steps(3);
        let frame = harness.state().0.frames_long(1).0;
        assert_eq!(angles(&harness).angles[1].starts.0, was + frame);
        harness.get_by_label("ms").click();
        harness.run_steps(3);
        harness.get_by_label("Earlier").click();
        harness.run_steps(3);
        assert_eq!(angles(&harness).angles[1].starts.0, was + frame - 1_000);

        assert!(!angles(&harness).follow);
        harness.get_by_label("Follow the angle").click();
        harness.run_steps(3);
        assert!(angles(&harness).follow);
        harness.get_by_label("One angle").click();
        harness.run_steps(3);
        assert!(!angles(&harness).follow);

        harness
            .get_by_role_and_label(Role::Button, "Flatten")
            .scroll_to_me();
        harness.run_steps(4);
        harness
            .get_by_role_and_label(Role::Button, "Flatten")
            .click();
        harness.run_steps(3);
        assert!(harness.state().0.multicam().is_none());
        keep(&mut harness, "multicam-flat");
    }

    #[test]
    fn the_panel_says_the_angle_heard_is_at_volume_0_and_turns_it_up() {
        let temp = Temp::new();
        cameras(&temp.path);
        let mut desktop = opened(&temp, &["wide", "close"]);
        for id in ["wide", "close"] {
            desktop
                .apply(cutlass_session::Request::SetVolume {
                    segment_id: id.into(),
                    volume: 0.0,
                })
                .unwrap();
        }
        desktop.start_multicam().unwrap();
        land_job(&mut desktop);
        desktop.set_notice("");
        let mut harness = window(desktop, Vec2::new(1280.0, 1200.0));
        keep(&mut harness, "multicam-turned-down");
        let line = "Camera 1 is at volume 0, so it is not heard";
        assert!(text_pos(harness.output(), line).is_some());
        harness.get_by_label("Turn up").click();
        harness.run_steps(3);
        assert!(text_pos(harness.output(), line).is_none());
        assert!(angles(&harness).heard_at_nothing().is_empty());
    }

    #[test]
    fn the_menu_of_several_cuts_captions_them() {
        let temp = Temp::new();
        let mut desktop = made(&temp);
        let (first, second) = cut_at(&mut desktop, 10);
        desktop.select(Some(first));
        desktop.set_notice("");
        let mut harness = window(desktop, Vec2::new(1280.0, 900.0));
        harness.state_mut().0.toggle_selected(second);
        menu(&mut harness);
        keep(&mut harness, "multicam-cuts-menu");
        // Panics when the row is not there.
        let _ = row_at(&harness, "Transcript");
        // With another clip in place of a cut there is nothing to join.
        let shell = &mut harness.state_mut().0;
        shell.close_clip_menu();
        shell.select(Some(SegmentId::new("second-cut")));
        shell.toggle_selected(SegmentId::new("other"));
        assert_eq!(shell.selection().len(), 2);
        assert_eq!(shell.picked_cuts().len(), 1);
    }

    #[test]
    fn replace_clip_on_a_multi_camera_clip_says_what_to_do_and_asks_for_no_file() {
        let temp = Temp::new();
        let mut harness = window(made(&temp), Vec2::new(1280.0, 900.0));
        menu(&mut harness);
        row(&mut harness, "Replace clip");
        let (shell, view) = harness.state();
        assert_eq!(
            shell.notice(),
            "a multi-camera clip has no file of its own; open it, right-click a camera's clip and choose Replace clip"
        );
        assert!(!view.wants_replace, "a dialog opens");
        keep(&mut harness, "multicam-replace");
    }

    #[test]
    fn a_cut_is_taken_out_from_the_menu_and_the_panel() {
        let temp = Temp::new();
        let mut desktop = made(&temp);
        let (_, right) = cut_at(&mut desktop, 10);
        desktop.select(Some(right));
        let mut harness = window(desktop, Vec2::new(1280.0, 900.0));
        let pieces = |harness: &Window<'_>| {
            let draft = harness.state().0.draft().unwrap();
            let clips = draft.tracks.iter().flat_map(|row| &row.segments);
            clips.filter(|clip| clip.angle.is_some()).count()
        };
        keep(&mut harness, "multicam-remove-cut");
        assert_eq!(pieces(&harness), 2);
        menu(&mut harness);
        row(&mut harness, "Remove the cut before");
        assert_eq!(pieces(&harness), 1);
        assert_eq!(angles(&harness).shown, "angle-1", "the one before plays on");
        // There is none before the clip.
        menu(&mut harness);
        row(&mut harness, "Remove the cut before");
        assert_eq!(
            harness.state().0.notice(),
            "no cut of the same clip ends where this one starts"
        );
        menu(&mut harness);
        row(&mut harness, "Remove all cuts");
        assert_eq!(
            harness.state().0.notice(),
            "this clip has no cuts to take out"
        );

        let shell = &mut harness.state_mut().0;
        shell.undo().unwrap();
        shell.select(Some(SegmentId::new("second-cut")));
        harness.run_steps(3);
        harness.get_by_label("Remove all cuts").click();
        harness.run_steps(3);
        assert_eq!(
            (pieces(&harness), angles(&harness).shown),
            (1, "angle-2".into())
        );
        assert_eq!(harness.state().0.notice(), "Took out 1 cut");
        harness.state_mut().0.undo().unwrap();
        assert_eq!(pieces(&harness), 2, "one step");
    }

    #[test]
    fn the_shared_edge_rolls_under_the_pointer_and_option_trims() {
        let temp = Temp::new();
        let mut desktop = made(&temp);
        let (left, right) = cut_at(&mut desktop, 10);
        let mut harness = window(desktop, Vec2::new(1280.0, 900.0));
        let ends = |harness: &Window<'_>| {
            let lanes = harness.state().0.lanes();
            let mut clips = lanes.iter().flat_map(|lane| &lane.clips);
            let [a, b] = [&left, &right].map(|id| clips.find(|clip| &clip.id == id).unwrap());
            (a.start.0 + a.duration.0, b.start.0)
        };
        // The name chip sits just inside the second cut's left edge.
        // The panel, which says the name too, is above the timeline.
        let shapes = &harness.output().shapes;
        let mut named = shapes.iter().filter_map(|clipped| match &clipped.shape {
            egui::Shape::Text(text) if text.galley.text() == "Camera 2" => Some(text.pos),
            _ => None,
        });
        let chip = named.find(|pos| pos.y > 500.0).unwrap();
        let at = chip + Vec2::new(-4.0, 20.0);
        let drag = |harness: &mut Window<'_>, alt: bool| {
            let modifiers = egui::Modifiers {
                alt,
                ..egui::Modifiers::default()
            };
            harness.hover_at(at);
            harness.run_steps(2);
            let button = |pos: Pos2, pressed| egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers,
            };
            harness.event_modifiers(button(at, true), modifiers);
            harness.run_steps(1);
            for step in 1..=4 {
                let to = at + Vec2::new(10.0 * step as f32, 0.0);
                harness.event_modifiers(egui::Event::PointerMoved(to), modifiers);
                harness.run_steps(1);
            }
            let to = at + Vec2::new(40.0, 0.0);
            harness.event_modifiers(button(to, false), modifiers);
            harness.run_steps(2);
        };
        assert_eq!(ends(&harness), (10_000_000, 10_000_000));
        drag(&mut harness, false);
        let (end, start) = ends(&harness);
        assert_eq!(end, start, "the cuts came apart");
        assert!(start > 11_000_000, "{start}");
        harness.state_mut().0.undo().unwrap();
        harness.run_steps(2);
        drag(&mut harness, true);
        let (end, start) = ends(&harness);
        assert_eq!(end, 10_000_000, "Option moved the other clip");
        assert!(start > 11_000_000, "{start}");
    }

    #[test]
    fn the_panel_fits_the_smallest_window() {
        let temp = Temp::new();
        let mut desktop = made(&temp);
        cut_at(&mut desktop, 10);
        desktop
            .rename_angle(
                "angle-1",
                "The long name of a camera at the back of the hall",
            )
            .unwrap();
        let size = Vec2::new(tokens::MIN_WINDOW_WIDTH, tokens::MIN_WINDOW_HEIGHT);
        desktop.drag_inspector(2_000.0, size.x);
        let left = size.x - desktop.inspector_width();
        let mut harness = window(desktop, size);
        keep(&mut harness, "multicam-narrow");
        for label in ["One angle", "Follow the angle", "Name of angle 1"] {
            let rect = harness.get_by_label(label).rect();
            assert!(
                rect.left() >= left - 1.0 && rect.right() <= size.x,
                "{label} {rect:?}"
            );
        }
        // Scrolled, the rest is there and in bounds too.
        harness.get_by_label("ms").scroll_to_me();
        harness.run_steps(4);
        keep(&mut harness, "multicam-narrow-below");
        let rect = harness.get_by_label("ms").rect();
        assert!(rect.right() <= size.x, "{rect:?}");
    }

    #[test]
    fn a_typed_slide_is_checked() {
        let temp = Temp::new();
        let desktop = made(&temp);
        let by = |typed: &str, frames: bool| {
            amount(&desktop, typed, frames).map_err(|error| error.to_string())
        };
        assert_eq!(by(" 2 ", true), Ok(desktop.frames_long(2)));
        assert_eq!(by("12.5", false), Ok(Micros(12_500)));
        assert_eq!(by("0", true), Err("type a number above 0".to_owned()));
        assert_eq!(by("-3", false), Err("type a number above 0".to_owned()));
        assert_eq!(by("NaN", false), Err("type a number above 0".to_owned()));
        assert_eq!(
            by("1.5", true),
            Err("type a whole number of frames".to_owned())
        );
        for (far, frames) in [("1e300", false), ("1e300", true), ("99999999", true)] {
            assert_eq!(
                by(far, frames),
                Err("an angle slides up to a day at a time".to_owned())
            );
        }
        assert_eq!(
            by("a bit", false),
            Err("type how far to slide the angle, as a number".to_owned())
        );
    }

    #[test]
    fn a_row_stands_for_the_angle_it_names() {
        let temp = Temp::new();
        let desktop = made(&temp);
        let view = desktop.multicam();
        let rows = menu_rows(view.as_ref());
        assert_eq!(rows.len(), 2);
        assert_eq!(row_angle(view.as_ref(), &rows[1].0).unwrap().id, "angle-2");
        for wrong in ["angle:2", "angle:-1", "angle:", "copy"] {
            assert!(row_angle(view.as_ref(), wrong).is_none());
        }
        assert!(menu_rows(None).is_empty() && row_angle(None, "angle:0").is_none());
    }
}
