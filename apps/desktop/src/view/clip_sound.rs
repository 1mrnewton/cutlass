//! The Audio panel's Normalize loudness and Fill channel rows, and the
//! Voice changer page, for an audio clip and a video clip's sound alike.
//!
//! Each edit goes to the selected clips as one undo step. Normalize
//! measures the clips as a job and shows it running here.

use egui::{RichText, Ui, Vec2};

use cutlass_audio::{VOICE_CHARACTERS, VOICE_FILTERS, VoicePreset, voice_preset};
use cutlass_i18n::{decimal, t};
use cutlass_model::{FillChannel, Normalize, VoiceChange};

use crate::shell::Shell;
use crate::{tokens, ui};

use super::audio::name_tile;
use super::inspector::{
    InspectorState, ROW_GAP, body, check_box, note, pages, section, send, slider,
};

/// The loudness targets offered, with what each is for.
fn targets() -> [(f64, &'static str); 3] {
    [
        (-14.0, t!("inspector-sound-target-online")),
        (-16.0, t!("inspector-sound-target-podcast")),
        (-23.0, t!("inspector-sound-target-broadcast")),
    ]
}

/// How many decimals a loudness target shows: none where it is whole.
fn target_places(target: f64) -> usize {
    usize::from(target.fract() != 0.0)
}

/// The target a Normalize turned on now takes: the one picked last, or
/// the default.
fn picked_target(state: &InspectorState) -> f64 {
    state
        .chips
        // i18n: not shown: the key of the picked chip in the inspector's state.
        .get("normalize target")
        .and_then(|index| targets().get(*index).copied())
        .map_or(Normalize::DEFAULT_TARGET, |(target, _)| target)
}

/// Normalize loudness: bring the clip, or every selected clip, to one
/// loudness.
pub(super) fn normalize_section(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let sound = shell.clip_sound();
    let stored = sound.as_ref().and_then(|sound| sound.normalize.clone());
    let measuring = shell.normalizing();
    let header = section(
        ui,
        state,
        "normalize",
        t!("inspector-sound-normalize"),
        Some((stored.is_some(), sound.is_some() && !measuring)),
        false,
    );
    if header.toggled {
        if stored.is_some() {
            send(shell, Shell::clear_normalize);
        } else {
            let target = picked_target(state);
            send(shell, move |shell| shell.normalize_selected(target));
        }
    }
    if !header.open {
        return;
    }
    body(ui, |ui| {
        note(ui, t!("inspector-sound-normalize-note"));
        let shown = stored
            .as_ref()
            .map_or_else(|| picked_target(state), |normalize| normalize.target);
        let mut picked = None;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            for (index, (target, name)) in targets().into_iter().enumerate() {
                let chip = ui::Button::new(name)
                    .on((target - shown).abs() < 0.05)
                    .text_size(12.0)
                    .radius(12)
                    .tip(t!(
                        "inspector-sound-lufs",
                        target = decimal(target, target_places(target))
                    ));
                if ui.add_enabled(!measuring, chip).clicked() {
                    picked = Some((index, target));
                }
            }
        });
        if let Some((index, target)) = picked {
            // i18n: not shown: the key of the picked chip in the inspector's state.
            state.chips.insert("normalize target", index);
            // A clip already normalized is measured again for the new
            // target; one that is not waits for its switch.
            if stored.is_some() {
                send(shell, move |shell| shell.normalize_selected(target));
            }
        }
        if measuring {
            note(ui, t!("inspector-sound-measuring"));
        } else if let Some(normalize) = &stored {
            // The sign goes in with the number, or the two would change
            // places in a sentence read from the right.
            let gain = format!("{:+.1}", normalize.gain_db).replace('.', t!("language-decimal"));
            note(
                ui,
                &t!(
                    "inspector-sound-measured",
                    gain = gain,
                    target = decimal(normalize.target, target_places(normalize.target))
                ),
            );
        }
    });
}

/// Fill channel: play a sound heard in one ear in both.
pub(super) fn fill_channel_section(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let sound = shell.clip_sound();
    let fill = sound.as_ref().and_then(|sound| sound.fill);
    let header = section(
        ui,
        state,
        "fill-channel",
        t!("inspector-sound-fill"),
        Some((fill.is_some(), sound.is_some())),
        false,
    );
    if header.toggled {
        let side = if fill.is_some() {
            None
        } else {
            Some(FillChannel::Left)
        };
        send(shell, move |shell| shell.set_fill_channel(side));
    }
    if !header.open {
        return;
    }
    body(ui, |ui| {
        note(ui, t!("inspector-sound-fill-note"));
        let mut picked = None;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            for (side, name) in [
                (FillChannel::Left, t!("inspector-sound-fill-left")),
                (FillChannel::Right, t!("inspector-sound-fill-right")),
            ] {
                let chip = ui::Button::new(name)
                    .on(fill == Some(side))
                    .text_size(12.0)
                    .radius(12);
                if ui.add_enabled(sound.is_some(), chip).clicked() && fill != Some(side) {
                    picked = Some(side);
                }
            }
        });
        if let Some(side) = picked {
            send(shell, move |shell| shell.set_fill_channel(Some(side)));
        }
    });
}

/// The voices of one page whose names hold `search`, any case.
fn shown_voices(page: usize, search: &str) -> Vec<VoicePreset> {
    let list: &[VoicePreset] = if page == 0 {
        &VOICE_FILTERS
    } else {
        &VOICE_CHARACTERS
    };
    let search = search.trim().to_lowercase();
    list.iter()
        .filter(|preset| search.is_empty() || preset.name.to_lowercase().contains(&search))
        .copied()
        .collect()
}

/// The page a voice is on: 1 for a character, else 0.
fn page_of(id: &str) -> usize {
    usize::from(VOICE_CHARACTERS.iter().any(|preset| preset.id == id))
}

/// The Voice changer: voice filters and voice characters, one on a clip,
/// with how strong it is. Speech to song, a generative voice, waits for
/// the next version.
pub(super) fn voice_tab(shell: &mut Shell, ui: &mut Ui, state: &mut InspectorState) {
    let sound = shell.clip_sound();
    let worn = sound.as_ref().and_then(|sound| sound.voice.clone());
    let mut page = *state
        .chips
        // i18n: not shown: the key of the open page in the inspector's state.
        .entry("voice page")
        .or_insert_with(|| worn.as_ref().map_or(0, |voice| page_of(&voice.id)));
    pages(
        ui,
        &[
            t!("inspector-sound-voice-filters"),
            t!("inspector-sound-voice-characters"),
        ],
        &mut page,
    );
    // i18n: not shown: the key of the open page in the inspector's state.
    state.chips.insert("voice page", page);
    let Some(sound) = sound else {
        note(ui, t!("inspector-sound-voice-pick"));
        return;
    };
    if !sound.takes_voice {
        note(ui, t!("inspector-sound-voice-compound"));
        return;
    }
    // i18n: not shown: the key of the ticked box in the inspector's state.
    let everywhere = state.open.contains("voice everywhere");
    ui.horizontal(|ui| {
        if check_box(ui, everywhere, t!("inspector-sound-voice-all")).clicked() {
            if everywhere {
                // i18n: not shown: the key of the ticked box in the inspector's state.
                state.open.remove("voice everywhere");
            } else {
                // i18n: not shown: the key of the ticked box in the inspector's state.
                state.open.insert("voice everywhere".to_owned());
            }
        }
        ui.label(RichText::new(t!("inspector-sound-voice-all")).size(12.0))
            .on_hover_text(t!("inspector-sound-voice-all-tip"));
    });
    ui.add_space(ROW_GAP);
    // i18n: not shown: the key of the search field in the inspector's state.
    let search = state.fields.entry("voice search".to_owned()).or_default();
    ui::Field::new(search)
        .hint(t!("inspector-sound-voice-search"))
        // i18n: not shown: the field's widget id.
        .id_salt("voice search")
        .name(t!("inspector-sound-voice-search"))
        .text_size(12.0)
        .show(ui);
    ui.add_space(ROW_GAP * 2.0);
    let search = state
        .fields
        // i18n: not shown: the key of the search field in the inspector's state.
        .get("voice search")
        .cloned()
        .unwrap_or_default();
    let amount = worn.as_ref().map_or(1.0, |voice| voice.amount);
    let mut picked: Option<Option<&'static str>> = None;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::splat(8.0);
        if name_tile(ui, t!("inspector-sound-voice-original"), worn.is_none()).clicked()
            && worn.is_some()
        {
            picked = Some(None);
        }
        for preset in shown_voices(page, &search) {
            let on = worn.as_ref().is_some_and(|voice| voice.id == preset.id);
            if name_tile(ui, preset.name, on).clicked() && !on {
                picked = Some(Some(preset.id));
            }
        }
    });
    ui.add_space(ROW_GAP);
    if let Some(id) = picked {
        let voice = id.map(|id| VoiceChange::new(id, amount));
        send(shell, move |shell| shell.set_voice(voice, everywhere));
        return;
    }
    let Some(voice) = worn else {
        return;
    };
    if voice_preset(&voice.id).is_none() {
        note(ui, t!("inspector-sound-voice-unknown"));
        return;
    }
    let changed = slider(
        ui,
        state,
        "voice amount", // i18n: not shown: the slider's key in the inspector's state.
        t!("inspector-sound-voice-strength"),
        (voice.amount * 100.0).round(),
        0.0..=100.0,
        |value| format!("{value:.0}%"),
    );
    if let Some(value) = changed {
        let id = voice.id.clone();
        send(shell, move |shell| {
            shell.set_voice(Some(VoiceChange::new(id, value / 100.0)), everywhere)
        });
    }
    ui.label(
        RichText::new(t!("inspector-sound-voice-note"))
            .size(11.0)
            .color(tokens::MUTED),
    );
}

#[cfg(test)]
mod tests {
    use super::{page_of, shown_voices, targets};

    #[test]
    fn search_finds_voices_by_name_on_their_own_page() {
        assert_eq!(shown_voices(0, "").len(), 21);
        assert_eq!(shown_voices(1, "").len(), 14);
        let found: Vec<&str> = shown_voices(0, " ROB").iter().map(|p| p.id).collect();
        assert_eq!(found, ["robot"]);
        let found: Vec<&str> = shown_voices(1, "rob").iter().map(|p| p.id).collect();
        assert_eq!(found, ["robot_character"]);
        assert!(shown_voices(0, "chipmunk").is_empty());
        assert_eq!(page_of("chipmunk"), 1);
        assert_eq!(page_of("robot"), 0);
        assert_eq!(page_of("unknown"), 0);
    }

    #[test]
    fn the_targets_are_the_ones_a_clip_stores() {
        let (low, high) = cutlass_model::Normalize::TARGET_RANGE;
        for (target, _) in targets() {
            assert!((low..=high).contains(&target));
            assert!(cutlass_model::Normalize::TARGETS.contains(&target));
        }
    }
}
