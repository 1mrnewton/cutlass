//! Where the phone's time goes: preview stages and editor calls.
//!
//! A stage records how long it took. Every few seconds, while records come
//! in, the log gets one line per stage: how many, the median, the 95th
//! percentile, the longest and the total. Nothing is written while nothing
//! is recorded, so an idle phone writes no lines.
//!
//! A record is a lock and a push, cheap enough for every frame. A stage
//! keeps at most [`KEPT`] durations between reports; past that it counts
//! them and keeps the longest.

use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Time between two reports.
pub const EVERY: Duration = Duration::from_secs(5);

/// Durations a stage keeps between reports for its percentiles.
pub const KEPT: usize = 4096;

/// A stage: what kind of work, and which one (`("call", "Editor::trim")`).
pub type Stage = (&'static str, &'static str);

#[derive(Default)]
struct Kept {
    count: u64,
    total: Duration,
    longest: Duration,
    micros: Vec<u32>,
}

/// Stages recorded since the last report.
pub struct Table {
    since: Option<Instant>,
    stages: BTreeMap<Stage, Kept>,
}

/// One stage's line in a report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Line {
    pub stage: Stage,
    pub count: u64,
    pub median: Duration,
    pub p95: Duration,
    pub longest: Duration,
    pub total: Duration,
}

impl std::fmt::Display for Line {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        write!(
            f,
            "{} {}: {} times, median {:.2} ms, p95 {:.2} ms, longest {:.2} ms, total {:.0} ms",
            self.stage.0,
            self.stage.1,
            self.count,
            ms(self.median),
            ms(self.p95),
            ms(self.longest),
            ms(self.total),
        )
    }
}

impl Table {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            since: None,
            stages: BTreeMap::new(),
        }
    }

    /// Add one duration to `stage`.
    pub fn record(&mut self, stage: Stage, took: Duration, now: Instant) {
        self.since.get_or_insert(now);
        let kept = self.stages.entry(stage).or_default();
        kept.count += 1;
        kept.total += took;
        kept.longest = kept.longest.max(took);
        if kept.micros.len() < KEPT {
            kept.micros
                .push(u32::try_from(took.as_micros()).unwrap_or(u32::MAX));
        }
    }

    /// The lines for everything recorded, once [`EVERY`] has passed since
    /// the first record, and an empty table after. `None` before then.
    pub fn report(&mut self, now: Instant) -> Option<Vec<Line>> {
        let since = self.since?;
        if now.saturating_duration_since(since) < EVERY {
            return None;
        }
        self.since = None;
        let stages = std::mem::take(&mut self.stages);
        Some(
            stages
                .into_iter()
                .map(|(stage, mut kept)| {
                    kept.micros.sort_unstable();
                    let at = |fraction: f64| {
                        let last = kept.micros.len().saturating_sub(1);
                        #[allow(
                            clippy::cast_possible_truncation,
                            clippy::cast_sign_loss,
                            clippy::cast_precision_loss
                        )]
                        let index = ((last as f64) * fraction).round() as usize;
                        kept.micros
                            .get(index)
                            .map_or(Duration::ZERO, |&m| Duration::from_micros(u64::from(m)))
                    };
                    Line {
                        stage,
                        count: kept.count,
                        median: at(0.5),
                        p95: at(0.95),
                        longest: kept.longest,
                        total: kept.total,
                    }
                })
                .collect(),
        )
    }
}

impl Default for Table {
    fn default() -> Self {
        Self::new()
    }
}

static TABLE: Mutex<Table> = Mutex::new(Table::new());

/// Record `took` for `stage`, and write the report when one is due.
pub fn record(stage: Stage, took: Duration) {
    let now = Instant::now();
    let lines = {
        let mut table = TABLE.lock().unwrap_or_else(PoisonError::into_inner);
        table.record(stage, took, now);
        table.report(now)
    };
    for line in lines.into_iter().flatten() {
        cutlass_logger::info!("timing {line}");
    }
}

/// Times a stage from now until it is dropped.
pub struct Timer {
    stage: Stage,
    started: Instant,
}

impl Timer {
    #[must_use]
    pub fn start(stage: Stage) -> Self {
        Self {
            stage,
            started: Instant::now(),
        }
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        record(self.stage, self.started.elapsed());
    }
}

/// `full` without its crate path and closure suffix:
/// `cutlass_ffi_bindings::Editor::trim::{{closure}}` is `Editor::trim`.
#[must_use]
pub fn short_name(full: &'static str) -> &'static str {
    let mut name = full;
    while let Some(rest) = name.strip_suffix("::{{closure}}") {
        name = rest;
    }
    // Keep the last two path parts: the type and the method.
    let mut parts = name.rmatch_indices("::");
    match (parts.next(), parts.next()) {
        (Some(_), Some((at, _))) => &name[at + 2..],
        _ => name,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DRAW: Stage = ("preview", "draw");

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[test]
    fn no_report_before_the_interval() {
        let start = Instant::now();
        let mut table = Table::new();
        table.record(DRAW, ms(3), start);
        assert!(table.report(start + ms(4999)).is_none());
    }

    #[test]
    fn an_empty_table_never_reports() {
        let mut table = Table::new();
        assert!(table.report(Instant::now() + EVERY * 10).is_none());
    }

    #[test]
    fn a_report_gives_counts_percentiles_and_empties_the_table() {
        let start = Instant::now();
        let mut table = Table::new();
        for n in 1..=100 {
            table.record(DRAW, ms(n), start);
        }
        table.record(("call", "Editor::trim"), ms(7), start);
        let lines = table.report(start + EVERY).unwrap();
        assert_eq!(lines.len(), 2);
        let draw = lines.iter().find(|l| l.stage == DRAW).unwrap();
        assert_eq!(draw.count, 100);
        assert_eq!(draw.longest, ms(100));
        assert_eq!(draw.total, ms(5050));
        assert!(draw.median >= ms(50) && draw.median <= ms(51));
        assert!(draw.p95 >= ms(94) && draw.p95 <= ms(96));
        assert!(table.report(start + EVERY * 3).is_none());
    }

    #[test]
    fn a_stage_keeps_a_bounded_number_of_durations() {
        let start = Instant::now();
        let mut table = Table::new();
        for _ in 0..(KEPT + 500) {
            table.record(DRAW, ms(1), start);
        }
        table.record(DRAW, ms(900), start);
        assert_eq!(table.stages[&DRAW].micros.len(), KEPT);
        let lines = table.report(start + EVERY).unwrap();
        assert_eq!(lines[0].count, (KEPT + 501) as u64);
        assert_eq!(lines[0].longest, ms(900));
    }

    #[test]
    fn a_line_reads_in_milliseconds() {
        let line = Line {
            stage: DRAW,
            count: 2,
            median: Duration::from_micros(1500),
            p95: ms(3),
            longest: ms(4),
            total: ms(10),
        };
        assert_eq!(
            line.to_string(),
            "preview draw: 2 times, median 1.50 ms, p95 3.00 ms, longest 4.00 ms, total 10 ms"
        );
    }

    #[test]
    fn short_names_keep_the_type_and_method() {
        assert_eq!(
            short_name("cutlass_ffi_bindings::Editor::trim::{{closure}}"),
            "Editor::trim"
        );
        assert_eq!(
            short_name("cutlass_ffi_bindings::Editor::play_step::{{closure}}::{{closure}}"),
            "Editor::play_step"
        );
        assert_eq!(short_name("trim"), "trim");
    }
}
