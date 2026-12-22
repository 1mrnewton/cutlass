//! What a recipe's controls promise: a switch, a recipe played backwards,
//! a colour that paints several passes, and a control added later that
//! leaves old projects as they were.

use std::collections::BTreeMap;

use cutlass_model::{MaterialVideoEffect, Micros};

use crate::recipe::{Recipe, RecipeError, SWITCH_VERSION, Step, bundled, bundled_recipe};
use crate::{merge_stack, store_new_controls, stored_controls};

fn get(id: &str) -> &'static Recipe {
    bundled_recipe(&format!("recipe/{id}")).expect("bundled")
}

fn set(values: &[(&str, f32)]) -> BTreeMap<String, f32> {
    values
        .iter()
        .map(|(id, value)| ((*id).to_owned(), *value))
        .collect()
}

fn micros(seconds: f32) -> Micros {
    #[allow(clippy::cast_possible_truncation)]
    Micros((f64::from(seconds) * 1e6).round() as i64)
}

fn same(a: &[Step], b: &[Step], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (a, b) in a.iter().zip(b) {
        assert_eq!(a.block, b.block, "{what}");
        for (x, y) in a.values.iter().zip(&b.values) {
            assert!((x - y).abs() < 1e-3, "{what}: {a:?} against {b:?}");
        }
    }
}

fn read(controls: &str, passes: &str) -> Result<Recipe, RecipeError> {
    let version = SWITCH_VERSION;
    Recipe::read(
        format!(
            r#"{{"version":{version},"id":"a","name":"A","controls":[{controls}],"passes":[{passes}]}}"#
        )
        .as_bytes(),
    )
}

#[test]
fn every_reveal_plays_backwards_with_reverse() {
    let reveals: Vec<&Recipe> = bundled()
        .iter()
        .filter(|recipe| recipe.category == "Reveal")
        .collect();
    assert!(reveals.len() >= 26);
    let on = set(&[("reverse", 1.0)]);
    for recipe in reveals {
        let run = recipe.run().expect("a reveal has a run");
        for part in [0.0, 0.25, 0.5, 0.8, 1.0] {
            let there = recipe.steps_at(micros(run * (1.0 - part)));
            let back = recipe.steps_with(micros(run * part), &on);
            for ((there, back), pass) in there.iter().zip(&back).zip(&recipe.passes) {
                for (index, param) in pass.block.params().iter().enumerate() {
                    if matches!(
                        pass.params.get(param.name),
                        Some(crate::Curve::Keys { .. }) | None
                    ) {
                        assert!(
                            (there.values[index] - back.values[index]).abs() < 1e-3,
                            "{} {} at {part}",
                            recipe.id,
                            param.name
                        );
                    }
                }
            }
        }
        // Past its run it stays where it began, and Fit to clip turns the
        // same run round.
        let length = Micros(400_000);
        let keyed = |steps: Vec<Step>| steps[0].values[0];
        assert!(
            (keyed(recipe.steps_with(micros(run + 5.0), &on)) - keyed(recipe.steps_at(Micros(0))))
                .abs()
                < 1e-5,
            "{}",
            recipe.id
        );
        assert!(
            (keyed(recipe.steps_fitted(Micros(100_000), length, &on))
                - keyed(recipe.steps_fitted(Micros(300_000), length, &BTreeMap::new())))
            .abs()
                < 1e-3,
            "{}",
            recipe.id
        );
    }
}

#[test]
fn a_clock_and_a_jitter_run_forwards_while_the_keys_run_back() {
    let glitch = get("glitch-reveal");
    let on = set(&[("reverse", 1.0)]);
    // The slices' seed, a jitter, is as it is without reverse.
    let at = Micros(100_000);
    assert_eq!(
        glitch.steps_with(at, &on)[1].values[2],
        glitch.steps_at(at)[1].values[2]
    );
    let smoke = get("smoke-reveal");
    assert_eq!(
        smoke.steps_with(at, &on)[0].values[5],
        smoke.steps_at(at)[0].values[5]
    );
}

#[test]
fn a_reversed_effect_saved_as_a_preset_still_runs_backwards() {
    for id in ["iris-in", "glitch-reveal", "burn-out"] {
        let recipe = get(id);
        let values = set(&[("reverse", 1.0), ("speed", 2.0)]);
        let saved = merge_stack("Out", &[(recipe, values.clone())]).expect("merged");
        assert!(saved.controls.iter().all(|control| !control.reverse));
        for tenth in 0..12 {
            let at = Micros(tenth * 100_000);
            same(&saved.steps_at(at), &recipe.steps_with(at, &values), id);
        }
    }
    // Its eases turn round with its keys.
    let eased = read(
        r#"{"id":"back","name":"Back","default":0,"min":0,"max":1,"unit":"switch","reverse":true}"#,
        r#"{"block":"transform","params":{"scale":{"keys":[[0.1,2],[0.5,1],[1,3]],"ease":["in","out"]}}}"#,
    )
    .expect("reads");
    let values = set(&[("back", 1.0)]);
    let saved = merge_stack("Out", &[(&eased, values.clone())]).expect("merged");
    for tenth in 0..12 {
        let at = Micros(tenth * 100_000);
        same(&saved.steps_at(at), &eased.steps_with(at, &values), "eased");
    }
}

#[test]
fn a_switch_is_off_or_on_and_is_not_keyed() {
    let switch = get("iris-in")
        .controls
        .iter()
        .find(|control| control.id == "reverse")
        .expect("reverse");
    assert_eq!((switch.clamp(0.4), switch.clamp(0.6)), (0.0, 1.0));
    assert_eq!(switch.clamp(9.0), 1.0);
    assert!(!switch.keyable());
}

#[test]
fn broken_switches_and_reverses_are_refused() {
    let keyed = r#"{"block":"flash","params":{"amount":{"keys":[[0,0],[1,1]]}}}"#;
    let switch = |rest: &str| {
        format!(r#"{{"id":"s","name":"S","default":0,"min":0,"max":1,"unit":"switch"{rest}}}"#)
    };
    assert!(read(&switch(r#","reverse":true"#), keyed).is_ok());
    for (control, pass) in [
        // Not 0 to 1, or a default between.
        (
            r#"{"id":"s","name":"S","default":0,"min":0,"max":2,"unit":"switch"}"#.to_owned(),
            keyed,
        ),
        (
            r#"{"id":"s","name":"S","default":0.5,"min":0,"max":1,"unit":"switch"}"#.to_owned(),
            keyed,
        ),
        // Backwards is a switch that does only that.
        (
            r#"{"id":"s","name":"S","default":0,"min":0,"max":1,"reverse":true}"#.to_owned(),
            keyed,
        ),
        (switch(r#","reverse":true,"set":[[0,"red"]]"#), keyed),
        // Nothing keyed, a loop, and an ease with no mirror image.
        (switch(r#","reverse":true"#), r#"{"block":"flash"}"#),
        (
            switch(r#","reverse":true"#),
            r#"{"block":"flash","params":{"amount":{"keys":[[0,0],[1,1]],"repeat":1}}}"#,
        ),
        (
            switch(r#","reverse":true"#),
            r#"{"block":"flash","params":{"amount":{"keys":[[0,0],[1,0.5]],"ease":["hold"]}}}"#,
        ),
        // An old project's value outside the control's range.
        (switch(r#","unset":3,"set":[[0,"amount"]]"#), keyed),
    ] {
        assert!(
            matches!(read(&control, pass), Err(RecipeError::Control(_))),
            "{control} over {pass}"
        );
    }
    // An app from before reads it as one for a newer app.
    let old = format!(
        r#"{{"version":6,"id":"a","name":"A","controls":[{}],"passes":[{keyed}]}}"#,
        switch(r#","reverse":true"#)
    );
    assert!(matches!(
        Recipe::read(old.as_bytes()),
        Err(RecipeError::Shape(_))
    ));
}

#[test]
fn a_colour_paints_each_channel_and_at_its_default_leaves_each_pass_its_shade() {
    let colour = r#"{"id":"colour","name":"Colour","default":16744448,"min":0,"max":16777215,"unit":"colour","set":[[0,"red"],[0,"green"],[0,"blue"],[1,"red"],[1,"green"],[1,"blue"]]}"#;
    let passes = r#"{"block":"flash","params":{"red":1,"green":0.5,"blue":0}},{"block":"flash","params":{"red":0.9,"green":0.4,"blue":0.1}}"#;
    let recipe = read(colour, passes).expect("reads");
    let shades = |values: &BTreeMap<String, f32>| {
        recipe
            .steps_with(Micros(0), values)
            .iter()
            .map(|step| [step.values[1], step.values[2], step.values[3]])
            .collect::<Vec<_>>()
    };
    let written = vec![[1.0, 0.5, 0.0], [0.9, 0.4, 0.1]];
    assert_eq!(shades(&BTreeMap::new()), written);
    assert_eq!(shades(&recipe.default_controls()), written);
    #[allow(clippy::cast_precision_loss)]
    let purple = set(&[("colour", 0x80_00_FF as f32)]);
    assert_eq!(shades(&purple), vec![[128.0 / 255.0, 0.0, 1.0]; 2]);
    // Saved as a preset, the colour picked is the one it keeps.
    let saved = merge_stack("Purple", &[(&recipe, purple.clone())]).expect("merged");
    same(
        &saved.steps_at(Micros(0)),
        &recipe.steps_with(Micros(0), &purple),
        "saved",
    );
    assert_eq!(recipe.least_version(), SWITCH_VERSION);
}

#[test]
fn a_control_added_later_leaves_an_old_material_as_it_was() {
    for recipe in bundled() {
        let later: Vec<_> = recipe
            .controls
            .iter()
            .filter(|control| control.unset.is_some())
            .collect();
        let mut effect = MaterialVideoEffect {
            effect_id: recipe.effect_id(),
            ..MaterialVideoEffect::default()
        };
        let old = stored_controls(&effect);
        assert_eq!(old.len(), later.len(), "{}", recipe.id);
        store_new_controls(&mut effect, recipe);
        let new = stored_controls(&effect);
        for control in later {
            assert_eq!(old.get(&control.id).copied(), control.unset);
            assert_eq!(new.get(&control.id), Some(&control.default));
        }
        // Nothing is stored for an effect with no such control.
        assert_eq!(effect.adjust_params.is_none(), old.is_empty());
    }
}

/// A control added to an effect that had shipped changes nothing in a
/// project from before it: its value there plays as if it were not there.
#[test]
fn an_added_control_changes_nothing_an_old_project_shows() {
    const ADDED: [(&str, &[&str]); 15] = [
        ("neon-outline", &["colour"]),
        ("electric-edge", &["colour"]),
        ("blue-flame", &["colour"]),
        ("body-fire", &["colour"]),
        (
            "scratched-film",
            &[
                "count",
                "hold",
                "specks",
                "hairs",
                "scratches",
                "lines",
                "clumps",
                "size",
            ],
        ),
        ("motion-blur", &["angle"]),
        ("zoom-blur", &["clear"]),
        ("film-burn", &["size", "flash", "spare"]),
        ("light-leak", &["spare"]),
        ("rose-leak", &["spare"]),
        ("amber-leak", &["spare"]),
        ("blue-leak", &["spare"]),
        ("dual-leak", &["spare"]),
        ("film-leak", &["spare"]),
        ("leak-wash", &["spare"]),
    ];
    let reveals = bundled()
        .iter()
        .filter(|recipe| recipe.category == "Reveal")
        .map(|recipe| (recipe, &["reverse"][..]));
    let added = ADDED.iter().map(|(id, added)| (get(id), *added));
    for (recipe, added) in added.chain(reveals) {
        let mut before = recipe.clone();
        before
            .controls
            .retain(|control| !added.contains(&control.id.as_str()));
        assert_eq!(
            before.controls.len() + added.len(),
            recipe.controls.len(),
            "{}",
            recipe.id
        );
        let old = stored_controls(&MaterialVideoEffect {
            effect_id: recipe.effect_id(),
            ..MaterialVideoEffect::default()
        });
        for tenth in 0..15 {
            let at = Micros(tenth * 130_000);
            let what = format!("{} at {at:?}", recipe.id);
            assert_eq!(recipe.steps_with(at, &old), before.steps_at(at), "{what}");
        }
    }
}
