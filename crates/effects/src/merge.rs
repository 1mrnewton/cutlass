//! One recipe from the effects stacked on a clip: what "Save as preset"
//! keeps, so a look built from several effects drops in as one.
//!
//! The effects run bottom first, as [`crate::join_effects`] runs them. Each
//! one's passes follow the last one's; its kept pictures get names of their
//! own; a pass reading [`LEFT`] reads what the effect below leaves; and an
//! effect above the first that lays its own start back on (a blend over
//! [`ORIGINAL`]) reads the picture the effect below made instead.
//!
//! The values the user set come along. A control the merged recipe keeps
//! shows the value it had as its default, so the preset looks the same when
//! dropped and can still be turned. A control that does not fit, or that
//! moves a value another kept control moves, is baked into the values it
//! moves. Each effect's speed is baked into its own timing, and one Speed
//! control plays the whole preset faster or slower; an effect played
//! backwards has its keys turned round. Keys on a control are
//! not kept: the value at the moment saved is.

use std::collections::BTreeMap;
use std::fmt;

use crate::recipe::{
    Block, Control, ControlUnit, Curve, LEFT, MAX_JITTER_RATE, MAX_PASSES, MAX_SAVED, ORIGINAL,
    Param, Pass, RECIPE_VERSION, Recipe, RecipeError, Target, backwards, check_curve, keyed_run,
};

/// The most controls a preset made from a clip's effects shows; the rest
/// are baked in at the values set. Fewer than a recipe may have
/// ([`crate::MAX_CONTROLS`]), so a stack of effects keeps a short panel.
pub const MERGED_CONTROLS: usize = 6;

/// The shelf category of the user's own effects.
pub const MINE_CATEGORY: &str = "Yours";

/// Why a stack cannot be one recipe.
#[derive(Clone, Debug, PartialEq)]
pub enum MergeError {
    /// Nothing to merge.
    Empty,
    /// More passes than a recipe may hold, all effects together.
    Passes(usize),
    /// More kept pictures than a recipe may name.
    Pictures,
    /// The name is blank or too long.
    Name,
    /// The merged recipe did not check.
    Recipe(RecipeError),
}

impl fmt::Display for MergeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("there is no effect to save"),
            Self::Passes(passes) => write!(
                f,
                "these effects take {passes} passes together, and a preset holds {MAX_PASSES}"
            ),
            Self::Pictures => write!(
                f,
                "these effects keep more than {MAX_SAVED} pictures together"
            ),
            Self::Name => f.write_str("a preset needs a name of 1 to 64 characters"),
            Self::Recipe(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for MergeError {}

impl From<RecipeError> for MergeError {
    fn from(error: RecipeError) -> Self {
        Self::Recipe(error)
    }
}

/// The id of a preset named `name` holding `recipe`'s passes: `my-`, the
/// name in lowercase letters, digits and dashes, and six hex digits of what
/// it holds, so two different presets of one name do not take each other's
/// place in a project.
#[must_use]
pub fn mine_id(name: &str, recipe: &Recipe) -> String {
    let mut slug = String::new();
    for char in name.chars() {
        if char.is_ascii_alphanumeric() {
            slug.push(char.to_ascii_lowercase());
        } else if !slug.is_empty() && !slug.ends_with('-') {
            slug.push('-');
        }
    }
    let mut slug: String = slug.trim_end_matches('-').chars().take(40).collect();
    while slug.ends_with('-') {
        slug.pop();
    }
    let body = serde_json::to_string(&(&recipe.passes, &recipe.controls, &recipe.leaves))
        .unwrap_or_default();
    let hash = body.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    let hash = hash & 0x00ff_ffff;
    if slug.is_empty() {
        format!("my-{hash:06x}")
    } else {
        format!("my-{slug}-{hash:06x}")
    }
}

/// `parts`, bottom first, each a recipe and its controls' values by id, as
/// one recipe named `name` in the [`MINE_CATEGORY`].
pub fn merge_stack(
    name: &str,
    parts: &[(&Recipe, BTreeMap<String, f32>)],
) -> Result<Recipe, MergeError> {
    let name = name.trim();
    if name.is_empty() || name.chars().count() > 64 {
        return Err(MergeError::Name);
    }
    let Some((first, _)) = parts.first() else {
        return Err(MergeError::Empty);
    };
    let passes: usize = parts.iter().map(|(recipe, _)| recipe.passes.len()).sum();
    if passes > MAX_PASSES {
        return Err(MergeError::Passes(passes));
    }
    let any_speed = parts
        .iter()
        .any(|(recipe, _)| recipe.controls.iter().any(|control| control.speed));
    let mut room = MERGED_CONTROLS - usize::from(any_speed);
    let mut merged: Vec<Pass> = Vec::new();
    let mut controls: Vec<Control> = Vec::new();
    if any_speed {
        controls.push(Control {
            id: "speed".to_owned(),
            name: "Speed".to_owned(),
            default: 1.0,
            min: 0.25,
            max: 3.0,
            unit: ControlUnit::Times,
            speed: true,
            reverse: false,
            unset: None,
            scale: Vec::new(),
            set: Vec::new(),
            keyframe: String::new(),
        });
    }
    let mut names = Names::default();
    // What the effect below leaves, and the name its last picture is kept
    // under once some effect above lays its own start back on.
    let mut left: Option<String> = None;
    for (place, (recipe, values)) in parts.iter().enumerate() {
        let value_of = |control: &Control| {
            control.clamp(values.get(&control.id).copied().unwrap_or(control.default))
        };
        let offset = merged.len();
        let speed: f32 = recipe
            .controls
            .iter()
            .filter(|control| control.speed)
            .map(value_of)
            .product();
        let mut passes = recipe.passes.clone();
        if (speed - 1.0).abs() > f32::EPSILON {
            for pass in &mut passes {
                for curve in pass.params.values_mut() {
                    *curve = timed(curve, speed);
                }
            }
        }
        let turned = recipe
            .controls
            .iter()
            .any(|control| control.reverse && value_of(control) > 0.5);
        if let Some(run) = keyed_run(&passes).filter(|_| turned) {
            for pass in &mut passes {
                for curve in pass.params.values_mut() {
                    *curve = backwards(curve, run);
                }
            }
        }

        // Which of its controls stay controls, and which are baked in.
        let own: Vec<&Control> = recipe
            .controls
            .iter()
            .filter(|control| !control.speed && !control.reverse)
            .collect();
        let mut kept = vec![false; own.len()];
        for keep in kept.iter_mut().take(room) {
            *keep = true;
        }
        loop {
            let mut moved = false;
            for a in 0..own.len() {
                if kept[a] {
                    continue;
                }
                for b in 0..own.len() {
                    if kept[b] && shares_target(own[a], own[b]) {
                        kept[b] = false;
                        moved = true;
                    }
                }
            }
            if !moved {
                break;
            }
        }
        room -= kept.iter().filter(|keep| **keep).count();
        for (control, keep) in own.iter().zip(&kept) {
            let value = value_of(control);
            if *keep {
                // At its default a colour leaves each pass its own shade, so
                // the shades it gives now are written in first.
                if control.unit == ControlUnit::Colour {
                    bake(&mut passes, control, value);
                }
                let mut carried = (*control).clone();
                carried.default = value;
                carried.unset = None;
                carried.keyframe = String::new();
                for Target(pass, _) in carried.scale.iter_mut().chain(&mut carried.set) {
                    *pass += offset;
                }
                let base_id = carried.id.clone();
                let mut n = 2;
                while controls.iter().any(|other| other.id == carried.id) {
                    carried.id = format!("{}_{n}", base_id.chars().take(29).collect::<String>());
                    n += 1;
                }
                if controls.iter().any(|other| other.name == carried.name) {
                    carried.name = format!("{} {}", recipe.name, control.name)
                        .chars()
                        .take(32)
                        .collect();
                }
                controls.push(carried);
            } else {
                bake(&mut passes, control, value);
            }
        }

        // Its pictures under names of its own.
        let mut renamed: BTreeMap<String, String> = BTreeMap::new();
        for pass in &passes {
            if let Some(saved) = pass.save.as_deref()
                && !renamed.contains_key(saved)
            {
                renamed.insert(saved.to_owned(), names.fresh(saved)?);
            }
        }
        let reads_start = place > 0
            && passes.iter().any(|pass| match pass.with.as_deref() {
                None => pass.block == Block::Blend,
                Some(with) => with == ORIGINAL,
            });
        let start = if reads_start {
            let below = merged.last_mut().ok_or(MergeError::Empty)?;
            match below.save.clone() {
                Some(saved) => Some(saved),
                None => {
                    let saved = names.fresh("start")?;
                    below.save = Some(saved.clone());
                    Some(saved)
                }
            }
        } else {
            None
        };
        for pass in &mut passes {
            if let Some(saved) = &pass.save {
                pass.save = renamed.get(saved).cloned();
            }
            pass.with = match pass.with.as_deref() {
                Some(LEFT) => left.clone(),
                Some(ORIGINAL) => start.clone().or_else(|| Some(ORIGINAL.to_owned())),
                Some(with) => renamed.get(with).cloned(),
                None if pass.block == Block::Blend => start.clone(),
                None => None,
            };
        }
        left = recipe
            .leaves
            .as_deref()
            .and_then(|leaves| renamed.get(leaves).cloned());
        merged.extend(passes);
    }

    let mut recipe = Recipe {
        version: RECIPE_VERSION,
        id: "my".to_owned(),
        name: name.to_owned(),
        category: MINE_CATEGORY.to_owned(),
        preview: first.preview.clone(),
        poster: first.poster,
        controls,
        passes: merged,
        leaves: left,
    };
    recipe.id = mine_id(name, &recipe);
    recipe.version = recipe.least_version();
    Ok(recipe.checked()?)
}

/// The kept picture names already taken in a merged recipe.
#[derive(Default)]
struct Names {
    taken: Vec<String>,
}

impl Names {
    /// `name`, or `name` with a number when that is taken, now taken.
    fn fresh(&mut self, name: &str) -> Result<String, MergeError> {
        if self.taken.len() == MAX_SAVED {
            return Err(MergeError::Pictures);
        }
        let mut fresh = name.to_owned();
        let mut n = 2;
        while self.taken.contains(&fresh) {
            fresh = format!("{}{n}", name.chars().take(14).collect::<String>());
            n += 1;
        }
        self.taken.push(fresh.clone());
        Ok(fresh)
    }
}

fn shares_target(a: &Control, b: &Control) -> bool {
    let targets = |control: &Control| {
        control
            .scale
            .iter()
            .chain(&control.set)
            .cloned()
            .collect::<Vec<Target>>()
    };
    let b = targets(b);
    targets(a).iter().any(|target| b.contains(target))
}

/// `curve` played `speed` times as fast.
fn timed(curve: &Curve, speed: f32) -> Curve {
    match curve {
        Curve::Constant(_) => curve.clone(),
        Curve::Keys { keys, repeat, ease } => Curve::Keys {
            keys: keys
                .iter()
                .map(|[time, value]| [time / speed, *value])
                .collect(),
            repeat: repeat.map(|repeat| repeat / speed),
            ease: ease.clone(),
        },
        Curve::Wave { wave } => {
            let mut wave = wave.clone();
            wave.period /= speed;
            Curve::Wave { wave }
        }
        Curve::Jitter { jitter } => {
            let mut jitter = jitter.clone();
            jitter.rate = (jitter.rate * speed).min(MAX_JITTER_RATE);
            Curve::Jitter { jitter }
        }
        Curve::Clock { clock } => {
            let mut clock = clock.clone();
            clock.rate *= speed;
            Curve::Clock { clock }
        }
    }
}

/// Move the values `control` acts on to where `value` puts them, then keep
/// each in its parameter's range.
fn bake(passes: &mut [Pass], control: &Control, value: f32) {
    for (Target(place, name), set) in control
        .scale
        .iter()
        .map(|target| (target, false))
        .chain(control.set.iter().map(|target| (target, true)))
    {
        let Some(pass) = passes.get_mut(*place) else {
            continue;
        };
        let Some(param) = pass.block.params().iter().find(|param| param.name == name) else {
            continue;
        };
        let curve = if set {
            let Some(value) = control.sets(name, value) else {
                continue;
            };
            Curve::Constant(value)
        } else {
            let curve = pass
                .params
                .get(name)
                .cloned()
                .unwrap_or(Curve::Constant(param.default));
            scaled(&curve, value)
        };
        let curve = within(pass.block, param, curve);
        pass.params.insert(name.clone(), curve);
    }
}

/// `curve` with every value it reaches multiplied by `by`.
fn scaled(curve: &Curve, by: f32) -> Curve {
    match curve {
        Curve::Constant(value) => Curve::Constant(value * by),
        Curve::Keys { keys, repeat, ease } => Curve::Keys {
            keys: keys
                .iter()
                .map(|[time, value]| [*time, value * by])
                .collect(),
            repeat: *repeat,
            ease: ease.clone(),
        },
        Curve::Wave { wave } => {
            let mut wave = wave.clone();
            wave.from *= by;
            wave.to *= by;
            Curve::Wave { wave }
        }
        Curve::Jitter { jitter } => {
            let mut jitter = jitter.clone();
            jitter.from *= by;
            jitter.to *= by;
            Curve::Jitter { jitter }
        }
        Curve::Clock { clock } if by == 0.0 => Curve::Constant(clock.from * by),
        Curve::Clock { clock } => {
            let mut clock = clock.clone();
            clock.from *= by;
            clock.rate *= by;
            Curve::Clock { clock }
        }
    }
}

/// `curve` kept inside `param`'s range as the format checks it: values
/// held to the range, and an ease that would overshoot it made straight.
fn within(block: Block, param: &Param, curve: Curve) -> Curve {
    let hold = |value: f32| {
        if value.is_finite() {
            value.clamp(param.min, param.max)
        } else {
            param.default
        }
    };
    let curve = match curve {
        Curve::Constant(value) => Curve::Constant(hold(value)),
        Curve::Keys { keys, repeat, ease } => Curve::Keys {
            keys: keys
                .iter()
                .map(|[time, value]| [*time, hold(*value)])
                .collect(),
            repeat,
            ease,
        },
        Curve::Wave { mut wave } => {
            wave.from = hold(wave.from);
            wave.to = hold(wave.to);
            Curve::Wave { wave }
        }
        Curve::Jitter { mut jitter } => {
            jitter.from = hold(jitter.from);
            jitter.to = hold(jitter.to);
            Curve::Jitter { jitter }
        }
        Curve::Clock { mut clock } => {
            clock.from = hold(clock.from);
            Curve::Clock { clock }
        }
    };
    match curve {
        Curve::Keys { keys, repeat, ease } if !ease.is_empty() => {
            let eased = Curve::Keys {
                keys: keys.clone(),
                repeat,
                ease,
            };
            if check_curve(block, param, &eased).is_ok() {
                eased
            } else {
                Curve::Keys {
                    keys,
                    repeat,
                    ease: Vec::new(),
                }
            }
        }
        curve => curve,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use cutlass_model::Micros;

    use super::{MINE_CATEGORY, MergeError, merge_stack};
    use crate::chain::{StackedEffect, join_effects};
    use crate::recipe::{Recipe, bundled_recipe};

    fn get(id: &str) -> &'static Recipe {
        bundled_recipe(&format!("recipe/{id}")).expect("bundled")
    }

    /// The steps `parts` run at `time` as a chain on one clip.
    fn joined(parts: &[(&Recipe, BTreeMap<String, f32>)], time: Micros) -> Vec<crate::Step> {
        join_effects(
            parts
                .iter()
                .map(|(recipe, values)| StackedEffect::of(recipe, recipe.steps_with(time, values)))
                .collect(),
        )
    }

    fn same_steps(a: &[crate::Step], b: &[crate::Step]) {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            assert_eq!(a.block, b.block);
            assert_eq!(a.with.is_some(), b.with.is_some(), "{:?}", a.block);
            for (x, y) in a.values.iter().zip(&b.values) {
                assert!((x - y).abs() < 1e-4, "{:?}: {x} vs {y}", a.block);
            }
        }
    }

    #[test]
    fn a_merged_stack_runs_as_the_stack_did_with_the_values_the_user_set() {
        let clouds = get("fractal-clouds");
        let flow = get("flow-warp");
        let mut values = flow.default_controls();
        for value in values.values_mut() {
            *value *= 0.5;
        }
        let parts = [(clouds, clouds.default_controls()), (flow, values)];
        let merged = merge_stack("Cloud Flow", &parts).expect("merges");
        assert_eq!(merged.category, MINE_CATEGORY);
        assert!(merged.id.starts_with("my-cloud-flow-"), "{}", merged.id);
        Recipe::read(merged.to_json().expect("writes").as_bytes()).expect("reads back");
        for seconds in [0.0, 0.7, 2.3] {
            let time = Micros((seconds * 1_000_000.0) as i64);
            same_steps(&merged.steps_at(time), &joined(&parts, time));
        }
        // The warp reads the clouds' map, under the clouds' own name.
        let warp = merged.passes.last().expect("warp");
        assert_eq!(warp.with, clouds.leaves);
    }

    #[test]
    fn each_effects_speed_is_baked_and_one_speed_plays_the_whole_preset() {
        let recipe = bundled_recipe("recipe/shake")
            .or_else(|| {
                crate::bundled()
                    .iter()
                    .find(|recipe| recipe.controls.iter().any(|control| control.speed))
            })
            .expect("a recipe with a speed");
        let mut values = recipe.default_controls();
        let speed = recipe
            .controls
            .iter()
            .find(|control| control.speed)
            .expect("speed");
        values.insert(speed.id.clone(), 2.0);
        let parts = [(recipe, values)];
        let merged = merge_stack("Fast", &parts).expect("merges");
        let speeds: Vec<_> = merged.controls.iter().filter(|c| c.speed).collect();
        assert_eq!(speeds.len(), 1);
        assert!((speeds[0].default - 1.0).abs() < 1e-6);
        for seconds in [0.1, 0.45, 1.3] {
            let time = Micros((seconds * 1_000_000.0) as i64);
            same_steps(&merged.steps_at(time), &joined(&parts, time));
        }
    }

    #[test]
    fn an_upper_effect_that_lays_its_start_back_reads_the_picture_below() {
        // Any bundled recipe whose blend reads its own start.
        let blending = crate::bundled()
            .iter()
            .find(|recipe| {
                recipe.passes.len() <= 4
                    && recipe.leaves.is_none()
                    && recipe.passes.iter().any(|pass| {
                        pass.block == crate::Block::Blend
                            && pass.with.as_deref().is_none_or(|with| with == "original")
                    })
            })
            .expect("a blend over the original");
        let below = get("tunnel");
        let parts = [
            (below, below.default_controls()),
            (blending, blending.default_controls()),
        ];
        let merged = merge_stack("Two", &parts).expect("merges");
        let start = merged.passes[below.passes.len() - 1]
            .save
            .clone()
            .expect("the picture below is kept");
        assert!(merged.passes[below.passes.len()..].iter().any(|pass| {
            pass.block == crate::Block::Blend && pass.with.as_deref() == Some(start.as_str())
        }));
        let time = Micros(400_000);
        same_steps(&merged.steps_at(time), &joined(&parts, time));
    }

    #[test]
    fn too_much_is_refused_with_why() {
        let big = crate::bundled()
            .iter()
            .find(|recipe| recipe.passes.len() >= 5)
            .expect("a long recipe");
        let parts = [(big, big.default_controls()), (big, big.default_controls())];
        assert!(matches!(
            merge_stack("Big", &parts),
            Err(MergeError::Passes(_))
        ));
        assert_eq!(merge_stack("  ", &parts[..1]), Err(MergeError::Name));
        assert_eq!(merge_stack("x", &[]), Err(MergeError::Empty));
    }

    #[test]
    fn controls_past_the_limit_are_baked_and_the_look_is_kept() {
        // Stack effects until their controls outnumber a recipe's room.
        let mut parts: Vec<(&Recipe, BTreeMap<String, f32>)> = Vec::new();
        for recipe in crate::bundled()
            .iter()
            .filter(|recipe| {
                recipe.passes.len() == 1
                    && recipe.leaves.is_none()
                    && !recipe.reads_subject()
                    && recipe.passes[0].with.is_none()
                    && recipe.passes[0].block != crate::Block::Blend
                    && recipe.controls.iter().filter(|c| !c.speed).count() >= 2
            })
            .take(5)
        {
            let mut values = recipe.default_controls();
            for (id, value) in &mut values {
                let control = recipe.controls.iter().find(|c| &c.id == id).expect("c");
                if !control.speed {
                    *value = control.min + (control.max - control.min) * 0.3;
                }
            }
            parts.push((recipe, values));
        }
        assert!(
            parts
                .iter()
                .map(|(r, _)| r.controls.iter().filter(|c| !c.speed).count())
                .sum::<usize>()
                > super::MERGED_CONTROLS
        );
        let merged = merge_stack("Many", &parts).expect("merges");
        assert!(merged.controls.len() <= super::MERGED_CONTROLS);
        let ids: std::collections::BTreeSet<_> = merged.controls.iter().map(|c| &c.id).collect();
        assert_eq!(ids.len(), merged.controls.len(), "ids stay apart");
        for seconds in [0.2, 1.1] {
            let time = Micros((seconds * 1_000_000.0) as i64);
            same_steps(&merged.steps_at(time), &joined(&parts, time));
        }
    }
}
