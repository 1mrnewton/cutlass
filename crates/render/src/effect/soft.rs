//! Plans of the blocks that read a soft copy of the picture beside the
//! picture itself: the copy is drawn small first, so a wide blur costs a
//! few samples a pixel in the block's own draw.

use cutlass_effects::Step;

use super::{Draw, GAUSS, HALVE, MAX_SHRINK, Picture, Plan, kernel};

/// The fewest texels of the small copy a blur's sigma spans. At most twice
/// this, three sigmas stay inside the Gaussian's 24 texels.
const SOFT_TEXELS: f32 = 4.0;

/// The spectral zoom's samples along its ray, as its shader takes them.
const RAY_SAMPLES: f32 = 32.0;

/// `step` in one draw that reads the picture, and `other` beside it.
fn alone(step: &Step, other: Option<Picture>) -> Draw {
    Draw {
        kernel: step.block.code(),
        arg: 0,
        read: Picture::Current,
        other,
        write: Picture::Current,
        values: step.values,
    }
}

fn one(step: &Step) -> Plan {
    Plan {
        work: Vec::new(),
        draws: vec![alone(step, None)],
    }
}

/// The picture halved until it is `shrink` times smaller, into working
/// pictures of `plan`; the last one, or the picture itself at 1.
fn halved(plan: &mut Plan, shrink: u32) -> Picture {
    let mut read = Picture::Current;
    let mut level = 1;
    while level < shrink {
        level *= 2;
        plan.work.push(level);
        let write = Picture::Work(plan.work.len() - 1);
        plan.draws.push(kernel(HALVE, 0, read, write, &[]));
        read = write;
    }
    read
}

/// `step` drawn with `other` a copy of the picture blurred by a Gaussian
/// of `across` and `down` pixels. A copy too sharp to need drawing is the
/// picture.
fn softened(step: &Step, across: f32, down: f32) -> Plan {
    let widest = across.max(down);
    if !widest.is_finite() || widest < 0.5 {
        return one(step);
    }
    let mut shrink = 2;
    while shrink < MAX_SHRINK && widest / (shrink * 2) as f32 >= SOFT_TEXELS {
        shrink *= 2;
    }
    let mut plan = Plan::default();
    let mut read = halved(&mut plan, shrink);
    if let Picture::Work(small) = read {
        plan.work.push(shrink);
        let spare = Picture::Work(small + 1);
        // Across into the spare, then down back into the copy; a blur one
        // way only reads the spare.
        plan.draws
            .push(kernel(GAUSS, 0, read, spare, &[across / shrink as f32]));
        if down > 0.0 {
            plan.draws
                .push(kernel(GAUSS, 1, spare, read, &[down / shrink as f32]));
        } else {
            read = spare;
        }
    }
    plan.draws.push(alone(step, Some(read)));
    plan
}

fn short(size: (u32, u32)) -> f32 {
    size.0.min(size.1) as f32
}

/// A zoom whose samples sit more than a pixel or two apart also reads the
/// picture halved until they do not, its `shrink` handed to the draw.
pub(super) fn spectral_plan(step: &Step, size: (u32, u32)) -> Plan {
    let reach = step.values[0] * size.0.max(size.1) as f32 * 0.6;
    let apart = reach / RAY_SAMPLES;
    if !apart.is_finite() || apart <= 2.0 {
        return one(step);
    }
    let mut shrink = 2;
    while shrink < MAX_SHRINK && apart / shrink as f32 > 1.5 {
        shrink *= 2;
    }
    let mut plan = Plan::default();
    let small = halved(&mut plan, shrink);
    let mut draw = alone(step, Some(small));
    draw.values[5] = shrink as f32;
    plan.draws.push(draw);
    plan
}

pub(super) fn panels_plan(step: &Step, size: (u32, u32)) -> Plan {
    if step.values[0] <= 0.0 || step.values[3] < 0.5 {
        return one(step);
    }
    let sigma = step.values[7] * short(size);
    softened(step, sigma, sigma)
}

pub(super) fn strips_plan(step: &Step, size: (u32, u32)) -> Plan {
    if step.values[0] <= 0.0 || step.values[0] >= 1.0 {
        return one(step);
    }
    let sigma = step.values[2] * short(size);
    softened(step, sigma, sigma)
}

/// The smear grows over the first third of the tear.
pub(super) fn streaks_plan(step: &Step, size: (u32, u32)) -> Plan {
    let grown = (step.values[1] / 0.35).clamp(0.0, 1.0);
    if step.values[0] <= 0.0 || grown <= 0.0 {
        return one(step);
    }
    softened(step, 0.06 * step.values[4] * grown * short(size), 0.0)
}
