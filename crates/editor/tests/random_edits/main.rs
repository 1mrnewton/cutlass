//! Long random runs of edits, to find what only a long run breaks.
//!
//! Every app edits through [`cutlass_session::Session`]. A run starts from
//! an empty project, takes many random edits of every kind with undo, redo,
//! drags and a save and reopen between them, some with values no control
//! sends, and after each checks what the session promises (`check.rs`). A
//! run is its seed: the same seed takes the same steps.
//!
//! A short run is part of the tests. The long one is asked for:
//!
//! ```sh
//! RANDOM_EDITS_SEED=1 RANDOM_EDITS_RUNS=200 RANDOM_EDITS_STEPS=400 \
//!   cargo test -p cutlass-editor --test random_edits -- --ignored --nocapture
//! ```
//!
//! `RANDOM_EDITS_SECONDS` stops it sooner. Each kind of failure is told
//! once, with the fewest steps that still show it, and with
//! `RANDOM_EDITS_WHOLE` set, every step of the run before them.

#![cfg(test)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stderr,
    clippy::cast_precision_loss
)]

mod check;
mod cuts;
mod looks;
mod rest;
mod rng;
mod run;
mod suit;
mod world;

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use run::{Tally, hear_panics, kind, random, shrink};

/// A number from the environment, or `other`.
fn asked(name: &str, other: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(other)
}

/// `runs` seeds from `seed`, `length` steps each, until `limit`. Answers
/// with each kind of failure told once.
fn campaign(seed: u64, runs: u64, length: usize, limit: Duration) -> (Vec<String>, Tally, u64) {
    let began = Instant::now();
    let mut kinds: BTreeMap<String, u64> = BTreeMap::new();
    let mut told = Vec::new();
    let mut whole = Tally::default();
    let mut ran = 0;
    for seed in seed..seed.saturating_add(runs) {
        if began.elapsed() > limit {
            break;
        }
        let outcome = random(seed, length);
        ran += 1;
        whole.steps += outcome.tally.steps;
        whole.refused += outcome.tally.refused;
        whole.undone += outcome.tally.undone;
        whole.reopened += outcome.tally.reopened;
        if outcome.tally.slowest > whole.slowest {
            whole.slowest = outcome.tally.slowest;
            whole.slow_step = outcome.tally.slow_step;
        }
        whole.most_clips = whole.most_clips.max(outcome.tally.most_clips);
        for (op, (taken, refused)) in outcome.tally.taken {
            let counts = whole.taken.entry(op).or_default();
            counts.0 += taken;
            counts.1 += refused;
        }
        let Some(why) = outcome.broke else {
            continue;
        };
        let count = kinds.entry(kind(&why)).or_default();
        *count += 1;
        if *count == 1 {
            let fewest = shrink(&outcome.steps, &why);
            let mut said = format!("seed {seed}, step {}: {why}\n", outcome.steps.len());
            if std::env::var_os("RANDOM_EDITS_WHOLE").is_some() {
                for step in &outcome.steps {
                    said.push_str(&format!("  as run: {}\n", run::told(step)));
                }
            }
            for step in &fewest {
                said.push_str(&format!("  {}\n", run::told(step)));
            }
            eprintln!("{said}");
            told.push(said);
        }
    }
    for (kind, count) in kinds {
        eprintln!("{count} runs: {kind}");
    }
    (told, whole, ran)
}

#[test]
fn a_short_random_run_keeps_every_promise() {
    hear_panics();
    let (told, _, _) = campaign(1, 12, 80, Duration::from_secs(40));
    let _ = std::panic::take_hook();
    assert!(told.is_empty(), "{}", told.join("\n"));
}

#[test]
#[ignore = "a long run, asked for with RANDOM_EDITS_SEED, _RUNS, _STEPS and _SECONDS"]
fn a_long_random_run_keeps_every_promise() {
    hear_panics();
    let began = Instant::now();
    let (told, tally, ran) = campaign(
        asked("RANDOM_EDITS_SEED", 1),
        asked("RANDOM_EDITS_RUNS", 100),
        usize::try_from(asked("RANDOM_EDITS_STEPS", 400)).unwrap(),
        Duration::from_secs(asked("RANDOM_EDITS_SECONDS", 540)),
    );
    let _ = std::panic::take_hook();
    for (op, (taken, refused)) in &tally.taken {
        eprintln!("{op}: {taken} taken, {refused} refused");
    }
    eprintln!(
        "{ran} runs, {} steps ({} refused, {} undone, {} reopened), at most {} clips, \
         slowest step {:?}, in {:?}",
        tally.steps,
        tally.refused,
        tally.undone,
        tally.reopened,
        tally.most_clips,
        tally.slowest,
        began.elapsed()
    );
    let slow: String = tally.slow_step.chars().take(500).collect();
    eprintln!("the slowest: {slow}");
    assert!(told.is_empty(), "{} kinds of failure", told.len());
}
