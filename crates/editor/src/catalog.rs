//! The bundled catalog the agent's `catalog.search` reads: effects,
//! filters, transitions, animations and fonts, each as one line with the
//! id a request takes.

use cutlass_model::{ANIMATION_PRESETS, AnimType, Search};

use crate::effect_shelf::effect_cards;
use crate::other_names::{Shelved, shelf_rank};
use crate::transition_shelf::transition_offers;

/// One bundled item: its line, and what a search finds it by.
struct Entry {
    line: String,
    shelf: Shelved,
    name: String,
    category: String,
    /// The line's first word, the id, and what else it goes by, such as an
    /// effect's controls.
    also: Vec<String>,
}

/// One line per bundled item: its kind, the id a request takes, then its
/// name; a recipe effect then its controls and run.
/// `effect recipe/shake Shake (controls: ...; runs without end)`,
/// `transition cutlass-dissolve Dissolve`.
/// An animation's kind says its side, `animation-in`, `animation-out` or
/// `animation-loop`, and one that moves a title's letters ends
/// `(text only)`, as it is refused on any other clip; one that turns a clip
/// in space ends `(3D only)`, as a flat clip does not show it. A font's id is its
/// file name, which a title takes as its face.
#[must_use]
pub fn catalog_entries() -> Vec<String> {
    entries().into_iter().map(|entry| entry.line).collect()
}

fn entries() -> Vec<Entry> {
    let mut entries = Vec::new();
    for card in effect_cards() {
        let recipe = cutlass_effects::recipe(&card.effect_id);
        let about = recipe.map_or_else(String::new, recipe_about);
        let mut also = vec!["effect".to_owned(), card.effect_id.clone()];
        also.extend(
            recipe
                .iter()
                .flat_map(|recipe| &recipe.controls)
                .flat_map(|control| [control.id.clone(), control.name.clone()]),
        );
        entries.push(Entry {
            line: format!("effect {} {}{about}", card.effect_id, card.name),
            shelf: Shelved::Effect,
            name: card.name,
            category: card.category,
            also,
        });
    }
    for look in cutlass_effects::looks() {
        let id = look.effect_id();
        entries.push(Entry {
            line: format!("filter {id} {}", look.name),
            shelf: Shelved::Filter,
            name: look.name.clone(),
            category: look.category.clone(),
            also: vec!["filter".to_owned(), id],
        });
    }
    for offer in transition_offers() {
        let id = offer.kind.effect_id();
        entries.push(Entry {
            line: format!("transition {id} {}", offer.name),
            shelf: Shelved::Transition,
            name: offer.name.to_owned(),
            category: offer.category.to_owned(),
            also: vec!["transition".to_owned(), id.to_string()],
        });
    }
    for preset in ANIMATION_PRESETS {
        let kind = match preset.kind {
            AnimType::In => "in",
            AnimType::Out => "out",
            AnimType::Loop => "loop",
            AnimType::Caption => "caption",
            AnimType::Group => "group",
            AnimType::None => "none",
        };
        let kind = format!("animation-{kind}");
        let only_for = if preset.motion.is_for_text() {
            " (text only)"
        } else if preset.motion.is_for_space() {
            " (3D only)"
        } else {
            ""
        };
        entries.push(Entry {
            line: format!("{kind} {} {}{only_for}", preset.resource_id, preset.name),
            shelf: Shelved::Animation,
            name: preset.name.to_owned(),
            category: String::new(),
            also: vec![
                kind,
                preset.resource_id.to_owned(),
                only_for.to_owned(),
                if preset.motion.is_for_space() {
                    "3d model object rotate orbit showcase".to_owned()
                } else {
                    String::new()
                },
            ],
        });
    }
    for family in cutlass_fonts::FAMILIES {
        for (file, _) in family.files {
            let slanted = if file.contains("Italic") {
                "slanted oblique"
            } else {
                ""
            };
            entries.push(Entry {
                line: format!("font {file} {}", family.name),
                shelf: Shelved::Font,
                name: family.name.to_owned(),
                category: String::new(),
                also: vec!["font".to_owned(), (*file).to_owned(), slanted.to_owned()],
            });
        }
    }
    entries
}

/// What a recipe effect's entry adds after its name: its controls for
/// set_effect_control, each with its range and default and the name its
/// keys go by in key_values when it takes keys, and how long it runs on
/// its own clock, or that it runs without end.
/// ` (controls: speed 0.25 to 3 default 1, blur 0 to 3 default 1 keys: KFTypeEffectControl_blur; runs 3 s, fits)`.
fn recipe_about(recipe: &cutlass_effects::Recipe) -> String {
    let controls: Vec<String> = recipe
        .controls
        .iter()
        .map(|control| {
            let keys = if control.keyable() {
                format!(" keys: {}", control.keyframe)
            } else {
                String::new()
            };
            format!(
                "{} {} to {} default {}{keys}",
                control.id, control.min, control.max, control.default
            )
        })
        .collect();
    let controls = if controls.is_empty() {
        "controls: none".to_owned()
    } else {
        format!("controls: {}", controls.join(", "))
    };
    let run = recipe.run().map_or_else(
        || "runs without end".to_owned(),
        |seconds| format!("runs {seconds} s, fits"),
    );
    format!(" ({controls}; {run})")
}

/// Whether `id` names an item Cutlass ships. Every package is bundled in
/// the first release, so this is the whole answer to `package.ensure`.
#[must_use]
pub fn is_bundled(id: &str) -> bool {
    catalog_entries()
        .iter()
        .any(|entry| entry.split(' ').nth(1) == Some(id))
}

/// The entries every word of `query` finds, the closest first: by name,
/// other names, category, kind, id or an effect's controls, as
/// [`Search`] matches words. A blank query lists them all.
#[must_use]
pub fn catalog_search(query: &str) -> Vec<String> {
    let search = Search::new(query);
    let rank = |search: &Search, entry: &Entry| {
        let also: Vec<&str> = entry.also.iter().map(String::as_str).collect();
        shelf_rank(search, entry.shelf, &entry.name, &entry.category, &also)
    };
    search
        .pick(entries(), rank)
        .into_iter()
        .map(|entry| entry.line)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recipe_lists_its_controls_and_its_run() {
        assert_eq!(
            catalog_search("recipe/light-leak"),
            [
                "effect recipe/light-leak Light Leak (controls: speed 0.25 to 3 default 1, \
              intensity 0 to 2 default 1 keys: KFTypeEffectControl_intensity, \
              spare 0 to 1 default 0 keys: KFTypeEffectControl_spare; runs 3 s, fits)"
            ]
        );
        let shake = catalog_search("recipe/shake ");
        assert!(shake[0].ends_with("; runs without end)"), "{shake:?}");
        // A filter has no controls line.
        assert!(
            catalog_search("filter")
                .iter()
                .all(|entry| !entry.contains("controls:"))
        );
    }

    #[test]
    fn every_kind_is_listed_and_words_narrow_it() {
        let all = catalog_entries();
        for kind in ["effect ", "filter ", "transition ", "animation-in "] {
            assert!(all.iter().any(|entry| entry.starts_with(kind)), "no {kind}");
        }
        assert_eq!(catalog_search("").len(), all.len());
        let dissolve = catalog_search("Transition DISSOLVE");
        assert!(
            dissolve.contains(&"transition cutlass-dissolve Dissolve".to_owned()),
            "{dissolve:?}"
        );
        assert!(
            dissolve
                .iter()
                .all(|entry| entry.starts_with("transition cutlass-")),
            "{dissolve:?}"
        );
        let fades = catalog_search("animation fade");
        assert!(fades.iter().any(|entry| entry.contains("Fade In")));
        // A letter animation says it is a title's; the others do not.
        let typewriter = catalog_search("cutlass-anim-in-typewriter");
        assert_eq!(typewriter.len(), 1, "{typewriter:?}");
        assert!(typewriter[0].starts_with("animation-in cutlass-anim-in-typewriter "));
        assert!(typewriter[0].ends_with(" (text only)"), "{typewriter:?}");
        let text_only = catalog_search("(text only)");
        assert!(text_only.len() >= 4, "{text_only:?}");
        assert!(
            text_only
                .iter()
                .all(|entry| entry.starts_with("animation-"))
        );
        // Pop is one of them, though its name does not say so.
        assert_eq!(
            catalog_search("cutlass-anim-in-pop"),
            ["animation-in cutlass-anim-in-pop Pop (text only)"]
        );
        assert_eq!(
            catalog_search("cutlass-anim-in-zoom-in").len(),
            1,
            "an animation any clip takes"
        );
        assert!(!catalog_search("cutlass-anim-in-zoom-in")[0].contains("text only"));
        assert_eq!(
            catalog_search("(3D only)"),
            ["animation-loop cutlass-anim-loop-turntable Turntable (3D only)"]
        );
        assert!(catalog_search("no such thing at all").is_empty());
    }

    /// The names of what `query` finds, without kinds, ids and controls.
    fn found(query: &str) -> Vec<String> {
        catalog_search(query)
            .iter()
            .map(|entry| {
                let name = entry.splitn(3, ' ').nth(2).unwrap_or_default();
                name.split(" (").next().unwrap_or_default().to_owned()
            })
            .collect()
    }

    /// What people typed while remaking videos and got nothing for.
    #[test]
    fn everyday_words_find_what_they_mean() {
        for (query, wanted) in [
            ("effect negative", "Invert"),
            ("transition negative", "Invert Flash"),
            ("transition whip", "Motion Blur Left"),
            ("effect edge blur", "Tilt Shift"),
            ("font wide", "Montserrat"),
            ("effect frame", "Super 8"),
            ("gate", "Projector"),
            ("8mm", "Super 8"),
            ("sprocket", "Super 8"),
            ("overexpose", "Exposure Flash"),
            ("effect mono", "Black & White"),
            ("filter black", "Noir"),
            ("transition exposure", "Overexpose"),
            ("transition double", "Dissolve"),
            ("slant", "Dutch Angle"),
            ("skew", "Dutch Angle"),
            ("italic", "Playfair Display"),
            ("wheel", "Spin"),
            ("ticks", "Clock Wipe"),
            ("dial", "Clock Wipe"),
            ("3d model", "Turntable"),
            ("rotate", "Turntable"),
        ] {
            let found = found(query);
            assert!(
                found.iter().any(|name| name == wanted),
                "{query}: {found:?}"
            );
        }
        assert!(!found("dial").contains(&"Radial Blur".to_owned()));
    }

    #[test]
    fn the_name_typed_comes_first() {
        for name in [
            "Blur", "Glitch", "Zoom In", "Spin", "Noir", "Flash", "Shake",
        ] {
            assert_eq!(found(name)[0], name);
            assert_eq!(found(&name.to_lowercase())[0], name);
        }
        assert_eq!(found("effect blur")[0], "Blur");
        // A thing called that comes before one only also known as that.
        let negative = found("negative");
        let place = |name: &str| negative.iter().position(|found| found == name);
        assert!(place("Colour Negative") < place("Invert"), "{negative:?}");
    }

    #[test]
    fn a_control_says_the_name_its_keys_go_by_unless_it_takes_none() {
        let mut keyed = 0;
        for recipe in cutlass_effects::bundled() {
            let about = recipe_about(recipe);
            for control in &recipe.controls {
                let key = cutlass_model::effect_control_key(&control.id);
                let said = about.split([',', ';']).any(|part| {
                    part.contains(&format!("{} {} to", control.id, control.min))
                        && part.ends_with(&format!(" keys: {key}"))
                });
                assert_eq!(said, control.keyable(), "{} {about}", recipe.id);
                keyed += usize::from(said);
            }
        }
        assert!(keyed > 200, "{keyed}");
    }

    #[test]
    fn every_bundled_font_file_is_listed() {
        let fonts = catalog_search("font");
        let files = cutlass_fonts::files().count();
        assert_eq!(
            fonts
                .iter()
                .filter(|line| line.starts_with("font "))
                .count(),
            files
        );
        assert!(fonts.contains(&"font Anton-Regular.ttf Anton".to_owned()));
        assert!(is_bundled("Anton-Regular.ttf"));
        let slanted = catalog_search("font slant");
        assert!(slanted.len() >= 5, "{slanted:?}");
        assert!(slanted.iter().all(|line| line.contains("Italic")));
    }

    #[test]
    fn a_listed_id_is_bundled_and_a_name_or_kind_is_not() {
        for entry in catalog_entries() {
            let id = entry.split(' ').nth(1).unwrap_or_default();
            assert!(is_bundled(id), "{entry}");
        }
        assert!(is_bundled("cutlass-dissolve"));
        assert!(!is_bundled("Dissolve"));
        assert!(!is_bundled("transition"));
        assert!(!is_bundled("recipe/not-a-package"));
    }
}
