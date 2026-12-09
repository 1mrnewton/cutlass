//! One case, run as the desktop runs a turn: the same loop, the same tool
//! registry and skills, the same view note after the ask, and a helper the
//! model can hand look-ups to.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use cutlass_agent::{
    Completion, CompletionRequest, Delegating, DraftTools, LocalSandbox, McpClient, Message, Model,
    ModelError, Registry, SandboxError, SandboxExecutor, SandboxPolicy, SettingsTool, ToolCall,
    ToolOutcome, ToolSink, ask_with_view, definitions_with_delegate, run_after, view_note,
};
use cutlass_model::{Micros, SegmentId};
use cutlass_settings::Settings;

use crate::cases::Case;
use crate::host::{Asked, Host};
use crate::look::Look;

/// What a turn left, for a case to check.
#[derive(Clone, Debug)]
pub struct Outcome {
    pub before: Look,
    pub after: Look,
    /// The user's settings after the turn.
    pub settings: Settings,
    pub asked: Asked,
    /// The model's last words.
    pub answer: String,
}

/// How a turn went.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// Requests to the model, the helper's included.
    pub rounds: u32,
    /// Each tool called, in order, the helper's included.
    pub calls: Vec<String>,
    /// How many of those failed.
    pub errors: u32,
    /// Wall time of the turn.
    pub seconds: f64,
    /// Why the turn ended without an answer, if it did.
    pub stopped: Option<String>,
}

/// A run of one case.
#[derive(Clone, Debug)]
pub struct Ran {
    pub outcome: Outcome,
    pub stats: Stats,
    /// The turn as the model saw it: the ask, each reply and each result.
    pub messages: Vec<Message>,
    /// The case's verdict on the draft, settings and answer.
    pub verdict: Result<(), String>,
}

impl Ran {
    /// Whether the turn finished and did what was asked.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.stats.stopped.is_none() && self.verdict.is_ok()
    }

    /// Why it did not pass, in one line.
    #[must_use]
    pub fn reason(&self) -> String {
        match (&self.stats.stopped, &self.verdict) {
            (Some(stopped), Ok(())) => format!("right edit, but the turn stopped: {stopped}"),
            (Some(stopped), Err(why)) => format!("stopped: {stopped}; {why}"),
            (None, Err(why)) => why.clone(),
            (None, Ok(())) => String::new(),
        }
    }
}

/// The sandbox's own script runner in this process, behind the same path
/// screen the desktop's child process has.
struct InProcess;

impl SandboxExecutor for InProcess {
    fn execute(&mut self, source: &str, input_json: &str) -> Result<String, SandboxError> {
        cutlass_agent::run_script(source, input_json)
    }
}

type BenchRegistry =
    Registry<Host, Host, Host, Host, Host, Host, LocalSandbox<InProcess>, Host, Host, Host>;

/// The registry as the turn's sink, counting what the model called.
struct Counting<'a> {
    registry: &'a mut BenchRegistry,
    calls: Vec<String>,
    errors: u32,
    heard: Vec<Message>,
}

impl ToolSink for Counting<'_> {
    fn run_tool(&mut self, call: &ToolCall) -> ToolOutcome {
        let outcome = self.registry.run_tool(call);
        self.calls.push(call.name.clone());
        if outcome.is_error {
            self.errors += 1;
        }
        outcome
    }

    fn helper_started(&mut self, call: &ToolCall) {
        self.calls.push(call.name.clone());
    }

    fn helper_finished(&mut self, _call: &ToolCall, outcome: &ToolOutcome) {
        if outcome.is_error {
            self.errors += 1;
        }
    }

    fn heard(&mut self, message: &Message) {
        self.heard.push(message.clone());
    }
}

/// A model whose requests are counted.
struct Counted<'a, M> {
    inner: M,
    rounds: &'a AtomicU64,
}

impl<M: Model> Model for Counted<'_, M> {
    fn complete(&mut self, request: &CompletionRequest) -> Result<Completion, ModelError> {
        self.rounds.fetch_add(1, Ordering::Relaxed);
        self.inner.complete(request)
    }
}

/// A folder of its own for one run's settings file, removed after.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Result<Self, String> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("assistant-bench-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).map_err(|error| format!("{}: {error}", dir.display()))?;
        Ok(Self(dir))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Run `case` on `model`, with `helper` making the model a hand-off runs
/// on, at most `cap` rounds as the step cap allows.
pub fn run_case<M, C, F>(case: &Case, model: M, helper: F, cap: u32) -> Result<Ran, String>
where
    M: Model,
    C: Model,
    F: FnMut() -> Result<C, String>,
{
    let scratch = Scratch::new()?;
    let session = case.project.session();
    let host = case.project.host();
    let before = Look::new(session.draft());
    let selected: Vec<SegmentId> = case.selected.iter().map(|id| SegmentId::new(*id)).collect();
    let note = view_note(session.draft(), Micros(case.playhead), &selected);
    let ask = ask_with_view(case.ask, &note);
    let settings =
        SettingsTool::open(scratch.0.join("settings.json")).map_err(|error| error.to_string())?;
    let sandbox = LocalSandbox::new(
        SandboxPolicy {
            project_path: String::new(),
            home_path: std::env::home_dir()
                .map(|home| home.to_string_lossy().into_owned())
                .unwrap_or_default(),
        },
        InProcess,
    );
    let mut registry: BenchRegistry = Registry::new(
        DraftTools::new(session),
        settings,
        host.clone(),
        host.clone(),
        host.clone(),
        host.clone(),
        (
            host.clone(),
            host.clone(),
            sandbox,
            host.clone(),
            McpClient::new(host.clone()),
            host.clone(),
        ),
    );
    let rounds = AtomicU64::new(0);
    let mut helper = helper;
    let started = Instant::now();
    let (turn, calls, errors, heard) = {
        let counting = Counting {
            registry: &mut registry,
            calls: Vec::new(),
            errors: 0,
            heard: Vec::new(),
        };
        let made = || {
            helper().map(|inner| Counted {
                inner,
                rounds: &rounds,
            })
        };
        let mut sink = Delegating::new(counting, made, cap);
        let mut counted = Counted {
            inner: model,
            rounds: &rounds,
        };
        let turn = run_after(
            &mut counted,
            &mut sink,
            cap,
            Vec::new(),
            &ask,
            &definitions_with_delegate(),
        );
        let counting = sink.inner_mut();
        (
            turn,
            std::mem::take(&mut counting.calls),
            counting.errors,
            std::mem::take(&mut counting.heard),
        )
    };
    let seconds = started.elapsed().as_secs_f64();
    let (answer, stopped) = match turn {
        Ok(turn) => (turn.completion.text, None),
        Err(error) => (String::new(), Some(error.to_string())),
    };
    let outcome = Outcome {
        before,
        after: Look::new(registry.draft.session().draft()),
        settings: registry.settings.settings().clone(),
        asked: host.asked(),
        answer,
    };
    let verdict = judge(case, &outcome);
    Ok(Ran {
        outcome,
        stats: Stats {
            rounds: u32::try_from(rounds.load(Ordering::Relaxed)).unwrap_or(u32::MAX),
            calls,
            errors,
            seconds,
            stopped,
        },
        messages: heard,
        verdict,
    })
}

/// The fields of a clip a user would see changed.
const SEEN: &[&str] = &[
    "material_id",
    "target_timerange",
    "source_timerange",
    "speed",
    "volume",
    "clip",
    "extra_material_refs",
    "common_keyframes",
    "visible",
];

/// The case's check, after the clips it keeps are found as they were.
pub fn judge(case: &Case, outcome: &Outcome) -> Result<(), String> {
    for id in case.keep {
        let (Some(was), Some(now)) = (outcome.before.clip(id), outcome.after.clip(id)) else {
            return Err(format!("{id} was not to change, and it is gone"));
        };
        if let Some(field) = SEEN
            .iter()
            .find(|field| was.segment[**field] != now.segment[**field])
        {
            return Err(format!("{id} was not to change, and its {field} did"));
        }
    }
    (case.check)(outcome)
}
