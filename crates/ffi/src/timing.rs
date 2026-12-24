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
//!
//! The thread that records never writes the report: a log line is written
//! and flushed before its call returns, and a console that reads slowly
//! holds its writer. The record that finds a report due is most often the
//! editor thread's, and play waited behind it: eighty lines to a console
//! took 540 ms, and a play tapped then stood still that long. A thread of
//! its own writes the lines instead: see [`Reports`].
//!
//! So a record no longer means its report is in the log when it comes
//! back. A reader of the lines, as a benchmark that sums them from the log
//! file, asks [`written`] first, on a thread that may wait.

use std::collections::BTreeMap;
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

/// Time between two reports.
pub const EVERY: Duration = Duration::from_secs(5);

/// Durations a stage keeps between reports for its percentiles.
pub const KEPT: usize = 4096;

/// Reports that may wait for the writer. One more is dropped.
pub const WAITING: usize = 4;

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

/// The thread that writes reports, so the one that records does not wait
/// for the log.
///
/// At most [`WAITING`] reports wait for it. While its sink is held, as by
/// a console nobody reads, the next report is dropped rather than kept
/// without end or waited for: the numbers are a help, not a record.
pub struct Reports {
    send: SyncSender<Vec<Line>>,
    state: Arc<State>,
}

/// How far the writer is, for a reader that waits for it.
#[derive(Default)]
struct State {
    counts: Mutex<Counts>,
    changed: Condvar,
}

#[derive(Default)]
struct Counts {
    /// Reports the writer took.
    handed: u64,
    /// Reports it has written, every line.
    written: u64,
    /// A report was dropped since the last [`Reports::wait`].
    dropped: bool,
}

impl State {
    fn counts(&self) -> std::sync::MutexGuard<'_, Counts> {
        self.counts.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Reports {
    /// Start the thread. `write` gets each line of each report, in the
    /// order handed. `None` when the system gives no thread.
    pub fn start(mut write: impl FnMut(&Line) + Send + 'static) -> Option<Self> {
        let (send, reports) = mpsc::sync_channel::<Vec<Line>>(WAITING);
        let state = Arc::new(State::default());
        let wrote = Arc::clone(&state);
        std::thread::Builder::new()
            .name("cutlass-timing".to_owned())
            .spawn(move || {
                // Ends when the last `Reports` is dropped.
                while let Ok(lines) = reports.recv() {
                    lines.iter().for_each(&mut write);
                    wrote.counts().written += 1;
                    wrote.changed.notify_all();
                }
            })
            .ok()?;
        Some(Self { send, state })
    }

    /// Give `lines` to the thread without waiting for it. False when they
    /// were dropped: [`WAITING`] reports wait already, or the thread ended.
    pub fn hand(&self, lines: Vec<Line>) -> bool {
        // Counted under the lock, so a wait that starts after this call
        // waits for these lines. Nothing here waits for the writer.
        let mut counts = self.state.counts();
        match self.send.try_send(lines) {
            Ok(()) => {
                counts.handed += 1;
                true
            }
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                counts.dropped = true;
                false
            }
        }
    }

    /// Wait until every report handed before this call is written, every
    /// line, `at_most` at most. False when the time ran out first, or when
    /// a report was dropped since the last wait: the lines a reader then
    /// finds are not all there were.
    ///
    /// Not for the editor thread or the main thread: a log that is held
    /// holds this call for all of `at_most`.
    pub fn wait(&self, at_most: Duration) -> bool {
        let mut counts = self.state.counts();
        let whole = !std::mem::take(&mut counts.dropped);
        let handed = counts.handed;
        let (_counts, timed) = self
            .state
            .changed
            .wait_timeout_while(counts, at_most, |counts| counts.written < handed)
            .unwrap_or_else(PoisonError::into_inner);
        whole && !timed.timed_out()
    }
}

static TABLE: Mutex<Table> = Mutex::new(Table::new());

/// The log's writer, started by the first report.
static REPORTS: OnceLock<Option<Reports>> = OnceLock::new();

fn log(line: &Line) {
    cutlass_logger::info!("timing {line}");
}

/// Record `took` for `stage`. A report that is due goes to the log, written
/// by the thread of [`Reports`], not by the caller.
pub fn record(stage: Stage, took: Duration) {
    let reports = || REPORTS.get_or_init(|| Reports::start(log)).as_ref();
    if let Some(lines) = record_in(&TABLE, stage, took, Instant::now(), reports) {
        // No thread to write them: this once the caller does.
        lines.iter().for_each(log);
    }
}

/// Wait until the reports that records have handed to the log so far are
/// written, `at_most` at most: see [`Reports::wait`]. A record that found
/// a report due and came back has handed it, so after a true answer its
/// lines are in the log. True with no writer, as the caller wrote them.
#[must_use]
pub fn written(at_most: Duration) -> bool {
    match REPORTS.get() {
        Some(Some(reports)) => reports.wait(at_most),
        _ => true,
    }
}

/// Add `took` to `stage` in `table`, and hand a report that is due at `now`
/// to `reports`. The lines come back only when there is no writer.
fn record_in<'a>(
    table: &Mutex<Table>,
    stage: Stage,
    took: Duration,
    now: Instant,
    reports: impl FnOnce() -> Option<&'a Reports>,
) -> Option<Vec<Line>> {
    let lines = {
        let mut table = table.lock().unwrap_or_else(PoisonError::into_inner);
        table.record(stage, took, now);
        table.report(now)
    }?;
    match reports() {
        Some(reports) => {
            reports.hand(lines);
            None
        }
        None => Some(lines),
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

    fn line(count: u64) -> Line {
        Line {
            stage: DRAW,
            count,
            median: ms(1),
            p95: ms(1),
            longest: ms(1),
            total: ms(1),
        }
    }

    /// A writer whose sink is held, as a console nobody reads holds the
    /// log. It says on `holding` that it has a line, waits for `release`,
    /// ten seconds at most, and then the line goes to `written`.
    struct Held {
        reports: Reports,
        holding: mpsc::Receiver<()>,
        release: mpsc::Sender<()>,
        written: mpsc::Receiver<Line>,
    }

    fn held_writer() -> Held {
        let (has, holding) = mpsc::channel();
        let (release, held) = mpsc::channel::<()>();
        let (send, written) = mpsc::channel();
        let reports = Reports::start(move |line| {
            let _ = has.send(());
            let _ = held.recv_timeout(Duration::from_secs(10));
            let _ = send.send(line.clone());
        })
        .unwrap();
        Held {
            reports,
            holding,
            release,
            written,
        }
    }

    #[test]
    fn a_record_does_not_wait_for_the_report_to_be_written() {
        let log = held_writer();
        let table = Mutex::new(Table::new());
        let start = Instant::now();
        let reports = || Some(&log.reports);
        assert!(record_in(&table, DRAW, ms(3), start, reports).is_none());
        // This record finds the report due, and the log is held.
        assert!(record_in(&table, DRAW, ms(5), start + EVERY, reports).is_none());
        assert!(
            log.written.try_recv().is_err(),
            "the record came back only after its report was written"
        );
        // The table is empty again, and records go on meanwhile.
        assert!(record_in(&table, DRAW, ms(7), start + EVERY, reports).is_none());
        log.release.send(()).unwrap();
        let line = log.written.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!((line.stage, line.count, line.longest), (DRAW, 2, ms(5)));
    }

    #[test]
    fn a_report_is_written_by_another_thread_in_the_order_handed() {
        let (send, written) = mpsc::channel();
        let reports = Reports::start(move |line| {
            let _ = send.send((std::thread::current().id(), line.count));
        })
        .unwrap();
        assert!(reports.hand(vec![line(1), line(2)]));
        assert!(reports.hand(vec![line(3)]));
        for count in 1..=3 {
            let (thread, got) = written.recv_timeout(Duration::from_secs(10)).unwrap();
            assert_ne!(thread, std::thread::current().id());
            assert_eq!(got, count);
        }
    }

    #[test]
    fn a_held_log_drops_reports_past_those_that_may_wait() {
        let log = held_writer();
        // The writer has the first and is held on it.
        assert!(log.reports.hand(vec![line(0)]));
        log.holding.recv_timeout(Duration::from_secs(10)).unwrap();
        for count in 1..=WAITING as u64 {
            assert!(log.reports.hand(vec![line(count)]), "report {count}");
        }
        assert!(!log.reports.hand(vec![line(99)]), "no end of room");
        assert!(!log.reports.hand(vec![line(98)]));
        for _ in 0..=WAITING {
            log.release.send(()).unwrap();
        }
        let got: Vec<u64> = (0..=WAITING)
            .map(|_| {
                let line = log.written.recv_timeout(Duration::from_secs(10));
                line.unwrap().count
            })
            .collect();
        assert_eq!(got, (0..=WAITING as u64).collect::<Vec<_>>());
        // With room again a report is taken.
        assert!(log.reports.hand(vec![line(7)]));
    }

    #[test]
    fn a_wait_comes_back_once_the_handed_report_is_written() {
        let log = held_writer();
        let table = Mutex::new(Table::new());
        let start = Instant::now();
        let reports = || Some(&log.reports);
        // Nothing handed: nothing to wait for.
        assert!(log.reports.wait(Duration::ZERO));
        assert!(record_in(&table, DRAW, ms(3), start, reports).is_none());
        assert!(record_in(&table, ("call", "a"), ms(5), start + EVERY, reports).is_none());
        // The record is back and its two lines are not in the log.
        assert!(!log.reports.wait(ms(50)), "said written while held");
        assert!(log.written.try_recv().is_err());
        log.release.send(()).unwrap();
        // One line of two is not the report.
        assert!(!log.reports.wait(ms(50)), "said written at one line");
        log.release.send(()).unwrap();
        assert!(log.reports.wait(Duration::from_secs(10)));
        // Both were written before the wait came back, not after.
        assert!(log.written.try_recv().is_ok());
        assert!(log.written.try_recv().is_ok());
        assert!(log.reports.wait(Duration::ZERO));
    }

    #[test]
    fn a_wait_says_when_a_report_was_dropped() {
        let log = held_writer();
        assert!(log.reports.hand(vec![line(0)]));
        log.holding.recv_timeout(Duration::from_secs(10)).unwrap();
        for count in 1..=WAITING as u64 {
            assert!(log.reports.hand(vec![line(count)]));
        }
        assert!(!log.reports.hand(vec![line(99)]));
        for _ in 0..=WAITING {
            log.release.send(()).unwrap();
        }
        // All that was taken gets written, and one report is still missing.
        assert!(!log.reports.wait(Duration::from_secs(10)));
        assert_eq!(log.written.try_iter().count(), WAITING + 1);
        // Said once: the next wait is about the reports since.
        assert!(log.reports.wait(Duration::ZERO));
    }

    #[test]
    fn without_a_writer_the_lines_come_back_to_the_caller() {
        let table = Mutex::new(Table::new());
        let start = Instant::now();
        assert!(record_in(&table, DRAW, ms(3), start, || None).is_none());
        let lines = record_in(&table, DRAW, ms(5), start + EVERY, || None).unwrap();
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].count, 2);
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
