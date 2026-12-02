//! Effects stacked on one clip, joined into one chain of steps, so a map
//! one effect leaves ([`crate::Recipe::leaves`]) can be read by the next
//! as [`crate::LEFT`].
//!
//! Each effect keeps its own pictures: their slots are moved past the ones
//! the effects before it use, and the picture as it entered each effect is
//! kept for it as its own `original`. Joined, the steps draw what the
//! effects drew one after another; only a pass that reads [`crate::LEFT`]
//! sees more.

use crate::Step;

/// One effect of a stack: its steps at one moment, the slot of the map
/// it leaves, and the places of its passes that read the map left before
/// it.
#[derive(Clone, Debug, PartialEq)]
pub struct StackedEffect {
    pub steps: Vec<Step>,
    pub leaves: Option<u8>,
    pub reads_left: Vec<usize>,
}

impl StackedEffect {
    /// `recipe`'s part of a stack, with `steps` worked out from it.
    #[must_use]
    pub fn of(recipe: &crate::Recipe, steps: Vec<Step>) -> Self {
        Self {
            steps,
            leaves: recipe.leaves_slot(),
            reads_left: recipe.reads_left(),
        }
    }
}

/// The most effects joined into one chain: the slots of one chain's kept
/// pictures are counted in a byte.
pub const MAX_JOINED: usize = 32;

/// `effects`, bottom first, as one chain. Past [`MAX_JOINED`] the rest are
/// joined on as they are written, reading no map.
#[must_use]
pub fn join_effects(effects: Vec<StackedEffect>) -> Vec<Step> {
    let mut out: Vec<Step> = Vec::new();
    // The first slot no effect has used yet.
    let mut free: u16 = 1;
    let mut left: Option<u8> = None;
    for (index, effect) in effects.into_iter().enumerate() {
        if index >= MAX_JOINED {
            out.extend(effect.steps);
            continue;
        }
        // Where the picture as it entered this effect is kept: the input
        // for the first, or what the step before it keeps or now saves,
        // only when this effect reads it.
        let reads_original = effect.steps.iter().any(|step| step.with == Some(0));
        let original = match out.last_mut() {
            None => 0,
            Some(_) if !reads_original => 0,
            Some(last) => match last.save {
                Some(slot) => slot,
                None => {
                    let slot = u8::try_from(free).unwrap_or(u8::MAX);
                    free += 1;
                    last.save = Some(slot);
                    slot
                }
            },
        };
        let base = free;
        let used = effect
            .steps
            .iter()
            .flat_map(|step| [step.save, step.with])
            .flatten()
            .max()
            .unwrap_or(0);
        free += u16::from(used);
        let moved = |slot: u8| {
            if slot == 0 {
                original
            } else {
                u8::try_from(base + u16::from(slot) - 1).unwrap_or(u8::MAX)
            }
        };
        for (place, mut step) in effect.steps.into_iter().enumerate() {
            step.save = step.save.map(moved);
            step.with = step.with.map(moved);
            if let Some(map) = left.filter(|_| effect.reads_left.contains(&place)) {
                step.with = Some(map);
            }
            out.push(step);
        }
        left = effect.leaves.map(moved);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{StackedEffect, join_effects};
    use crate::{Block, MAX_VALUES, Step};

    fn step(block: Block, save: Option<u8>, with: Option<u8>) -> Step {
        let mut step = Step::new(block, [0.0; MAX_VALUES]);
        step.save = save;
        step.with = with;
        step
    }

    fn effect(steps: Vec<Step>, leaves: Option<u8>, reads_left: Vec<usize>) -> StackedEffect {
        StackedEffect {
            steps,
            leaves,
            reads_left,
        }
    }

    fn slots(steps: &[Step]) -> Vec<(Option<u8>, Option<u8>)> {
        steps.iter().map(|step| (step.save, step.with)).collect()
    }

    #[test]
    fn one_effect_is_joined_as_it_is() {
        let steps = vec![
            step(Block::Fractal, Some(1), None),
            step(Block::Blend, None, Some(0)),
            step(Block::Displace, None, Some(1)),
        ];
        let joined = join_effects(vec![effect(steps.clone(), Some(1), vec![])]);
        assert_eq!(joined, steps);
        assert!(join_effects(Vec::new()).is_empty());
    }

    #[test]
    fn the_next_effect_reads_the_map_left_and_its_own_original() {
        // A noise map left; then a displace that reads it, and a blend
        // that lays its own original back.
        let noise = effect(
            vec![
                step(Block::Fractal, Some(1), None),
                step(Block::Blend, None, Some(0)),
            ],
            Some(1),
            vec![],
        );
        let push = effect(
            vec![
                step(Block::Displace, None, None),
                step(Block::Blend, None, Some(0)),
            ],
            None,
            vec![0],
        );
        let joined = join_effects(vec![noise, push]);
        assert_eq!(
            slots(&joined),
            [
                (Some(1), None),
                // The first effect's end is kept as the second's original.
                (Some(2), Some(0)),
                (None, Some(1)),
                (None, Some(2)),
            ]
        );
    }

    #[test]
    fn each_effect_keeps_its_own_pictures_apart() {
        let both = || {
            effect(
                vec![
                    step(Block::Blur, Some(1), None),
                    step(Block::Glow, Some(2), None),
                    step(Block::Blend, None, Some(1)),
                ],
                None,
                vec![],
            )
        };
        let joined = join_effects(vec![both(), both()]);
        assert_eq!(
            slots(&joined),
            [
                (Some(1), None),
                (Some(2), None),
                // Neither reads its own original, so nothing more is kept.
                (None, Some(1)),
                (Some(3), None),
                (Some(4), None),
                (None, Some(3)),
            ]
        );
    }

    #[test]
    fn with_no_map_left_a_pass_reads_as_if_it_named_none() {
        let push = || effect(vec![step(Block::Displace, None, None)], None, vec![0]);
        let joined = join_effects(vec![push(), push()]);
        assert_eq!(slots(&joined), [(None, None), (None, None)]);
        // A map left two effects down is not read past the effect between.
        let noise = effect(vec![step(Block::Fractal, Some(1), None)], Some(1), vec![]);
        let plain = effect(vec![step(Block::Blur, None, None)], None, vec![]);
        let joined = join_effects(vec![noise, plain, push()]);
        assert_eq!(joined[2].with, None);
    }

    #[test]
    fn past_the_most_joined_effects_are_left_as_written() {
        let noise = || effect(vec![step(Block::Fractal, Some(1), None)], Some(1), vec![]);
        let effects: Vec<StackedEffect> = (0..super::MAX_JOINED + 3).map(|_| noise()).collect();
        let joined = join_effects(effects);
        assert_eq!(joined.len(), super::MAX_JOINED + 3);
        assert!(joined.iter().all(|step| step.save.is_some()));
        assert_eq!(joined.last().and_then(|step| step.save), Some(1));
    }
}
