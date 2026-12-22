//! The bundled catalog the agent's `catalog.search` reads: effects,
//! filters, transitions and animations, each as one line with the id a
//! request takes.

use cutlass_model::{ANIMATION_PRESETS, AnimType, Motion};

use crate::effect_shelf::{effect_cards, filter_cards};
use crate::transition_shelf::transition_offers;

/// One line per bundled item: its kind, the id a request takes, then its
/// name; a recipe effect then its controls and run.
/// `effect recipe/shake Shake (controls: ...; runs without end)`,
/// `transition cutlass-dissolve Dissolve`.
/// An animation's kind says its side, `animation-in`, `animation-out` or
/// `animation-loop`, and one that moves a title's letters ends
/// `(text only)`, as it is refused on any other clip.
#[must_use]
pub fn catalog_entries() -> Vec<String> {
    let mut entries = Vec::new();
    for card in effect_cards() {
        let about = cutlass_effects::recipe(&card.effect_id).map_or_else(String::new, recipe_about);
        entries.push(format!("effect {} {}{about}", card.effect_id, card.name));
    }
    for (card, name) in filter_cards() {
        let id = card
            .strip_prefix(crate::effect_shelf::FILTER_CARD_PREFIX)
            .unwrap_or(&card);
        entries.push(format!("filter {id} {name}"));
    }
    for offer in transition_offers() {
        entries.push(format!(
            "transition {} {}",
            offer.kind.effect_id(),
            offer.name
        ));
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
        let text_only = if matches!(preset.motion, Motion::Letters(_)) {
            " (text only)"
        } else {
            ""
        };
        entries.push(format!(
            "animation-{kind} {} {}{text_only}",
            preset.resource_id, preset.name
        ));
    }
    entries
}

/// What a recipe effect's entry adds after its name: its controls for
/// set_effect_control, each with its range and default, and how long it
/// runs on its own clock, or that it runs without end.
/// ` (controls: speed 0.25 to 3 default 1, intensity 0 to 2 default 1; runs 3 s, fits)`.
fn recipe_about(recipe: &cutlass_effects::Recipe) -> String {
    let controls: Vec<String> = recipe
        .controls
        .iter()
        .map(|control| {
            format!(
                "{} {} to {} default {}",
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

/// The entries every word of `query` is in, ignoring case. A blank query
/// lists them all.
#[must_use]
pub fn catalog_search(query: &str) -> Vec<String> {
    let words: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
    catalog_entries()
        .into_iter()
        .filter(|entry| {
            let entry = entry.to_lowercase();
            words.iter().all(|word| entry.contains(word.as_str()))
        })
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
              intensity 0 to 2 default 1, spare 0 to 1 default 0; runs 3 s, fits)"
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
        assert!(catalog_search("no such thing at all").is_empty());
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
