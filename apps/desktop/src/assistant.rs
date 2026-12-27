//! The assistant's conversation: what was said, each tool call as a step,
//! and the turn running now.
//!
//! The model loop runs on its own thread, off the frame path. Each tool
//! call comes back to the window's thread, which runs it on the open
//! project between frames and sends the result back. A call that waits on
//! another program, an MCP server or a script, runs on a thread of its own
//! meanwhile. Stop lets the turn go at once: the thread finds out at its
//! next call and ends.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};

use cutlass_agent::{
    ApprovalAction, ChatModel, CloudModel, Completion, CompletionRequest, Delegating, LoopbackHttp,
    Message, Model, ModelError, ToolCall, ToolOutcome, ToolSink, definitions_with_delegate,
    run_after, tool_definitions,
};
use cutlass_settings::Settings;

use crate::shell::Shell;

/// One line of the conversation as the panel shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Entry {
    /// What the user asked.
    Asked(String),
    /// What the model said.
    Said(String),
    /// A tool the model ran, what it was given, and what came back.
    Step {
        tool: String,
        input: String,
        result: Option<String>,
        failed: bool,
    },
    /// The turn stopped or failed, and why.
    Notice(String),
    /// A call waits for the user's allow: the question, then the answer
    /// once given.
    Ask {
        question: String,
        allowed: Option<bool>,
    },
}

/// A tool call waiting for the user's allow.
struct Pending {
    call: ToolCall,
    /// What the user is asked now.
    action: ApprovalAction,
    /// What they already allowed for this call; a call may need more than
    /// one allow, and asks for each in turn.
    allowed: Vec<ApprovalAction>,
    refused: ToolOutcome,
    answer: Sender<ToolOutcome>,
}

/// What the model is told of a call that Stop found running: its request
/// had gone out, and giving up the wait does not undo what it asked for.
const STOPPED_RUNNING: &str = "stopped while it was running: the request had already been sent, \
    so it may have taken effect. Find out whether it did before doing it again.";

/// What the model is told of a hand-off that Stop found with its helper
/// at work: it did start, and a helper cannot have changed the project.
const STOPPED_HELPING: &str = "stopped while its helper was working: the helper gave no answer. \
    A helper only reads, so nothing in the project was changed by it.";

/// A tool call running on a thread of its own.
struct Away {
    /// The call, to answer in the kept conversation when it is given up.
    call_id: String,
    name: String,
    outcome: Receiver<ToolOutcome>,
    /// Set to give the call up.
    halt: Arc<AtomicBool>,
    answer: Sender<ToolOutcome>,
}

/// From the model's thread to the window's.
enum Event {
    Said(String),
    /// A message joined the turn's transcript.
    Heard(Message),
    Tool {
        call: ToolCall,
        answer: Sender<ToolOutcome>,
    },
    /// A helper took a look-up, then gave its answer.
    Helper {
        call: ToolCall,
        outcome: Option<ToolOutcome>,
    },
    Finished(Result<(String, Vec<Message>), String>),
}

struct Running {
    events: Receiver<Event>,
    stop: Arc<AtomicBool>,
    /// The folder of the project the turn was asked in (none, with no
    /// project open), once the turn has met the window. The turn's calls
    /// run on that project and on no other.
    project: Option<Option<PathBuf>>,
    /// Where in the conversation what the turn's model was sent begins:
    /// the turns before it are kept and were left out to fit.
    sent_from: usize,
}

/// What a turn did to the project, kept so the user can take the whole
/// turn back at once.
struct TurnEdits {
    /// The project's folder, so another project is not taken for it.
    project: Option<PathBuf>,
    /// The draft as the turn found it, and its revision then.
    before: cutlass_model::Draft,
    start: u64,
    /// The revision after the turn's last tool call.
    end: u64,
    /// The draft the turn left, once the turn is over.
    after: Option<cutlass_model::Draft>,
    /// Someone else edited the project while the turn ran: the user in
    /// the window, or another host. Putting the draft back to `before`
    /// would take that edit with the turn's, so the turn is not offered
    /// to be taken back.
    mixed: bool,
}

/// The conversation and the turn running now.
#[derive(Default)]
pub struct Assistant {
    /// The lines shown.
    pub entries: Vec<Entry>,
    /// The words in the box, not sent yet.
    pub draft: String,
    /// The panel is showing.
    pub open: bool,
    history: Vec<Message>,
    /// The messages of the turn running now, as the loop adds them, so a
    /// turn that fails or is stopped is still remembered.
    turn: Vec<Message>,
    running: Option<Running>,
    pending: Option<Pending>,
    /// The turn's call that runs away from the window now.
    away: Option<Away>,
    /// The id of the hand-off whose helper is at work now. A helper's own
    /// calls are no part of the turn: only the hand-off is answered in it.
    helping: Option<String>,
    /// Where this conversation is kept; `None` keeps it nowhere.
    chat_file: Option<PathBuf>,
    /// What the project this conversation is about calls itself, kept
    /// with the conversation; empty when the host names none.
    chat_project: String,
    /// The file this conversation would be kept in, had it read: one that
    /// did not, and could not be set aside, is asked for on every frame
    /// and looked at once.
    unkept: Option<PathBuf>,
    /// The edits of the turn running now, or of the last one.
    turn_edits: Option<TurnEdits>,
    /// A turn started and has not met the project yet.
    fresh: bool,
    /// The user took the last turn back; the next ask tells the model.
    undone: bool,
}

impl Assistant {
    /// A turn is running.
    #[must_use]
    pub fn busy(&self) -> bool {
        self.running.is_some()
    }

    /// A call waits for the user to allow it or not.
    #[must_use]
    pub fn asking(&self) -> bool {
        self.pending.is_some()
    }

    /// The last turn changed the project, and the project is still as that
    /// turn left it, so the turn can be taken back.
    #[must_use]
    pub fn can_undo_turn(&self, shell: &Shell) -> bool {
        !self.busy()
            && self.turn_edits.as_ref().is_some_and(|edits| {
                edits.after.is_some()
                    && shell.project_folder() == edits.project.as_deref()
                    && shell
                        .session()
                        .is_some_and(|session| session.revision() == edits.end)
            })
    }

    /// Put the project back to how the last turn found it, as one undo
    /// step, so an undo brings the turn's edits back. Nothing is changed
    /// when the project is no longer as the turn left it. Settings the
    /// turn changed and files it exported stay.
    pub fn undo_turn(&mut self, shell: &mut Shell) {
        if self.busy() {
            return;
        }
        let Some(edits) = self.turn_edits.take() else {
            return;
        };
        let unchanged = shell.project_folder() == edits.project.as_deref()
            && edits.after.is_some()
            && shell.draft() == edits.after.as_ref();
        if !unchanged {
            self.entries.push(Entry::Notice(
                "The project changed after that turn, so it was not taken back. Undo steps back through the edits."
                    .to_owned(),
            ));
            return;
        }
        match shell.restore(edits.end, edits.before) {
            Ok(()) => {
                self.undone = true;
                self.entries.push(Entry::Notice(
                    "Took back the turn's edits. Undo brings them back.".to_owned(),
                ));
            }
            Err(error) => self.entries.push(Entry::Notice(format!(
                "The turn was not taken back: {error}"
            ))),
        }
    }

    /// Note the project as a turn that just started finds it.
    fn meet(&mut self, shell: &Shell) {
        self.fresh = false;
        if let Some(running) = self.running.as_mut() {
            running.project = Some(shell.project_folder().map(std::path::Path::to_path_buf));
        }
        self.turn_edits = shell.session().map(|session| TurnEdits {
            project: shell.project_folder().map(std::path::Path::to_path_buf),
            before: session.draft().clone(),
            start: session.revision(),
            end: session.revision(),
            after: None,
            mixed: false,
        });
    }

    /// Before a call of the turn runs: note an edit that is not the
    /// turn's, made since its last call left the project.
    fn note_others(&mut self, shell: &Shell) {
        if let (Some(edits), Some(session)) = (self.turn_edits.as_mut(), shell.session())
            && session.revision() != edits.end
        {
            edits.mixed = true;
        }
    }

    /// Note where a tool call of the turn left the project.
    fn edited(&mut self, shell: &Shell) {
        if let (Some(edits), Some(session)) = (self.turn_edits.as_mut(), shell.session()) {
            edits.end = session.revision();
        }
    }

    /// The turn is over: keep the draft it left, or forget the turn when
    /// it changed nothing or the project has moved on since its last call.
    fn settle(&mut self, shell: &Shell) {
        let Some(edits) = self.turn_edits.as_mut() else {
            return;
        };
        if edits.after.is_some() {
            return;
        }
        let left = shell
            .session()
            .filter(|session| {
                shell.project_folder() == edits.project.as_deref()
                    && session.revision() == edits.end
                    && edits.end != edits.start
                    && !edits.mixed
                    && *session.draft() != edits.before
            })
            .map(|session| session.draft().clone());
        match left {
            Some(draft) => edits.after = Some(draft),
            None => self.turn_edits = None,
        }
    }

    /// Answer the call waiting for an allow. Allowed, it runs; refused, the
    /// model hears that the user said no.
    pub fn decide(&mut self, shell: &mut Shell, allow: bool) {
        let Some(pending) = self.pending.take() else {
            return;
        };
        if let Some(Entry::Ask { allowed, .. }) = self
            .entries
            .iter_mut()
            .rev()
            .find(|entry| matches!(entry, Entry::Ask { allowed: None, .. }))
        {
            *allowed = Some(allow);
        }
        let outcome = if allow {
            let mut allowed = pending.allowed;
            allowed.push(pending.action);
            self.note_others(shell);
            let run = shell.run_agent_tool(&pending.call, &allowed);
            self.edited(shell);
            if let Some(action) = run.wants {
                // The call needs another allow: ask for that one too.
                self.entries.push(Entry::Ask {
                    question: action.prompt(),
                    allowed: None,
                });
                self.pending = Some(Pending {
                    call: pending.call,
                    action,
                    allowed,
                    refused: run.outcome,
                    answer: pending.answer,
                });
                return;
            }
            run.outcome
        } else {
            ToolOutcome {
                content: format!("the user said no: {}", pending.refused.content),
                is_error: true,
                picture: None,
            }
        };
        self.entries.push(Entry::Step {
            tool: pending.call.name.clone(),
            input: pending.call.arguments.clone(),
            result: Some(outcome.content.clone()),
            failed: outcome.is_error,
        });
        let _ = pending.answer.send(outcome);
    }

    /// Send the words in the box with the model `settings` choose, telling
    /// it the user's `notes` while Memory is on. `seen` is what the user
    /// is looking at, [`Shell::assistant_view`]: the model gets it after
    /// the words, and the panel shows the words alone.
    pub fn send(&mut self, settings: &Settings, notes: &str, seen: &str) {
        let ask = self.draft.trim().to_owned();
        if ask.is_empty() || self.busy() {
            return;
        }
        self.draft.clear();
        self.entries.push(Entry::Asked(ask.clone()));
        let model = match build_model(settings, notes) {
            Ok(model) => model,
            Err(notice) => {
                self.entries.push(Entry::Notice(notice));
                return;
            }
        };
        // A helper the model hands a look-up to runs on a model of its own,
        // the same kind, made when it is asked for.
        let cap = settings.step_cap;
        let budget = history_budget(settings);
        let (settings, notes) = (settings.clone(), notes.to_owned());
        let child = move || build_model(&settings, &notes);
        // The model's own account of its last turn no longer holds.
        let mut seen = if std::mem::take(&mut self.undone) {
            format!("{seen}; the user took back the edits of your last turn")
        } else {
            seen.to_owned()
        };
        // The model is told when it no longer has the start of the talk.
        cutlass_agent::shorten_results(&mut self.history, OLD_RESULT_LIMIT);
        if cutlass_agent::first_sent(&self.history, budget) > 0 {
            seen.push_str(LEFT_OUT);
        }
        self.launch(
            model,
            Some(child),
            cap,
            budget,
            &cutlass_agent::ask_with_view(&ask, &seen),
        );
    }

    /// Run `ask` on `model` on its own thread, with no helper to hand
    /// look-ups to.
    pub fn start<M: Model + Send + 'static>(&mut self, model: M, cap: u32, ask: &str) {
        self.launch(
            model,
            None::<fn() -> Result<M, String>>,
            cap,
            usize::MAX,
            ask,
        );
    }

    /// Run `ask` on `model` on its own thread. With `child`, the model may
    /// hand a look-up to a helper on a model `child` makes. The model is
    /// sent the newest earlier turns that fit `budget` characters; the
    /// conversation itself is kept whole.
    pub fn launch<M, C, F>(
        &mut self,
        model: M,
        child: Option<F>,
        cap: u32,
        budget: usize,
        ask: &str,
    ) where
        M: Model + Send + 'static,
        C: Model + 'static,
        F: FnMut() -> Result<C, String> + Send + 'static,
    {
        let (events, received) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        self.turn.clear();
        self.helping = None;
        // Old listings and transcripts are not sent again in full.
        cutlass_agent::shorten_results(&mut self.history, OLD_RESULT_LIMIT);
        let sent_from = cutlass_agent::first_sent(&self.history, budget);
        let history = self.history[sent_from..].to_vec();
        let ask = ask.to_owned();
        let watched = Watched {
            inner: model,
            stop: Arc::clone(&stop),
            events: events.clone(),
        };
        let relay = Relay {
            stop: Arc::clone(&stop),
            events: events.clone(),
        };
        let halt = Arc::clone(&stop);
        let spawned = std::thread::Builder::new()
            .name("assistant".to_owned())
            .spawn(move || {
                let mut watched = watched;
                let result = match child {
                    Some(mut child) => {
                        // A helper stops with the turn, as the parent does.
                        let made = move || {
                            child().map(|inner| Halting {
                                inner,
                                stop: Arc::clone(&halt),
                            })
                        };
                        let mut sink = Delegating::new(relay, made, cap);
                        run_after(
                            &mut watched,
                            &mut sink,
                            cap,
                            history,
                            &ask,
                            &definitions_with_delegate(),
                        )
                    }
                    None => {
                        let mut relay = relay;
                        run_after(
                            &mut watched,
                            &mut relay,
                            cap,
                            history,
                            &ask,
                            &tool_definitions(),
                        )
                    }
                }
                .map(|turn| (turn.completion.text, turn.messages))
                .map_err(|error| error.to_string());
                let _ = events.send(Event::Finished(result));
            });
        match spawned {
            Ok(_) => {
                self.running = Some(Running {
                    events: received,
                    stop,
                    project: None,
                    sent_from,
                });
                // The last turn can no longer be taken back on its own.
                self.turn_edits = None;
                self.fresh = true;
            }
            Err(error) => self.entries.push(Entry::Notice(format!(
                "the assistant did not start: {error}"
            ))),
        }
    }

    /// Stop the turn running now. What it already changed stays, each
    /// change its own undo step.
    pub fn stop(&mut self) {
        self.halt("Stopped.");
    }

    /// The project open now is not the one the running turn was asked in:
    /// it was closed, or another was opened.
    fn left_its_project(&self, shell: &Shell) -> bool {
        self.running
            .as_ref()
            .and_then(|running| running.project.as_ref())
            .is_some_and(|project| project.as_deref() != shell.project_folder())
    }

    /// [`Self::stop`], saying `notice` in the panel.
    fn halt(&mut self, notice: &str) {
        // The loop is told before anything it waits on is let go, and the
        // senders it waits on are held until the turn is kept: let go
        // first, they woke its thread with "the user stopped the turn",
        // which could land in the kept turn in place of the call's real
        // answer, or let a helper end and answer its hand-off.
        if let Some(running) = &self.running {
            running.stop.store(true, Ordering::Relaxed);
        }
        let pending = self.pending.take();
        let away = self.away.take();
        // A call that runs away from the window was sent: it is answered
        // with what it gave, if that came, and never as one that did not
        // run, or the next turn would do it a second time.
        let given_up = away.as_ref().map(|away| {
            away.halt.store(true, Ordering::Relaxed);
            let outcome = away.outcome.try_recv().unwrap_or_else(|_| ToolOutcome {
                content: STOPPED_RUNNING.to_owned(),
                is_error: true,
                picture: None,
            });
            (away.call_id.clone(), away.name.clone(), outcome)
        });
        for entry in &mut self.entries {
            if let Entry::Ask {
                allowed: allowed @ None,
                ..
            } = entry
            {
                *allowed = Some(false);
            }
        }
        if let Some(running) = self.running.take() {
            #[cfg(test)]
            tests::wait_before_stop_reads();
            // What the loop already sent is part of the turn.
            for event in running.events.try_iter() {
                match event {
                    Event::Heard(message) => self.turn.push(message),
                    Event::Helper { call, outcome } => {
                        self.helping = outcome.is_none().then_some(call.id);
                    }
                    _ => {}
                }
            }
            if let Some((call_id, name, outcome)) = given_up {
                // Nothing joins the conversation while the call runs, so
                // its step is the last.
                if let Some(Entry::Step {
                    result: result @ None,
                    failed,
                    ..
                }) = self.entries.last_mut()
                {
                    *result = Some(outcome.content.clone());
                    *failed = outcome.is_error;
                }
                // A helper's call was made in the helper's own
                // conversation: an answer to it here would answer a call
                // this one never made, and no model takes that back.
                if open_call(&self.turn, &call_id) {
                    self.turn.push(Message::Tool {
                        call_id,
                        name,
                        content: outcome.content,
                        is_error: outcome.is_error,
                        picture: outcome.picture,
                    });
                }
            }
            self.keep_turn();
            for entry in &mut self.entries {
                if let Entry::Step {
                    result: result @ None,
                    failed,
                    ..
                } = entry
                {
                    *result = Some("stopped".to_owned());
                    *failed = true;
                }
            }
            self.entries.push(Entry::Notice(notice.to_owned()));
        }
        // Now the loop's thread may wake: nothing reads what it sends.
        drop((pending, away));
    }

    /// Start over: nothing said, and the model forgets the earlier turns.
    /// The kept conversation is forgotten too.
    pub fn clear(&mut self) {
        self.stop();
        self.entries.clear();
        self.history.clear();
        self.turn.clear();
        self.turn_edits = None;
        self.fresh = false;
        self.undone = false;
        self.keep();
    }

    /// Remember the turn that ended without an answer, failed or stopped:
    /// what was asked, what the model said and each tool it ran, so the
    /// next turn knows what was already changed. A call that never ran is
    /// answered as stopped, since a transcript may not leave one open. A
    /// turn with only its ask did nothing and is not kept.
    fn keep_turn(&mut self) {
        let mut turn = std::mem::take(&mut self.turn);
        let helping = self.helping.take();
        if turn.len() <= 1 {
            return;
        }
        let last_reply = turn
            .iter()
            .rposition(|message| matches!(message, Message::Assistant { .. }));
        if let Some(at) = last_reply
            && let Message::Assistant { calls, .. } = &turn[at]
        {
            let unanswered: Vec<ToolCall> = calls
                .iter()
                .filter(|call| {
                    !turn[at + 1..].iter().any(|message| {
                        matches!(message, Message::Tool { call_id, .. } if *call_id == call.id)
                    })
                })
                .cloned()
                .collect();
            for call in unanswered {
                // A hand-off whose helper was at work did start.
                let content = if helping.as_deref() == Some(call.id.as_str()) {
                    STOPPED_HELPING
                } else {
                    "stopped before it ran"
                };
                turn.push(Message::Tool {
                    call_id: call.id,
                    name: call.name,
                    content: content.to_owned(),
                    is_error: true,
                    picture: None,
                });
            }
        }
        cutlass_agent::forget_pictures(&mut turn);
        self.history.append(&mut turn);
        self.keep();
    }

    /// Keep the conversation in `file` from now on, the open project's,
    /// picking up what was said there before. `None` keeps it nowhere and
    /// leaves what is on screen. A turn running holds on to the file it
    /// started with.
    pub fn follow(&mut self, file: Option<PathBuf>) {
        self.follow_for(file, "");
    }

    /// [`Self::follow`], for the project that calls itself `project`. The
    /// file is named by where the project is, and a new project made
    /// where a deleted one was is at the same place: a conversation kept
    /// there for another project is set aside, not shown, and not sent to
    /// this one's model.
    pub fn follow_for(&mut self, file: Option<PathBuf>, project: &str) {
        let same = file == self.chat_file && (file.is_none() || project == self.chat_project);
        if self.busy() || same || (file.is_some() && file == self.unkept) {
            return;
        }
        self.unkept = None;
        if file.is_none() {
            self.chat_file = None;
            return;
        }
        self.pending = None;
        let Some(file) = file else {
            return;
        };
        project.clone_into(&mut self.chat_project);
        match cutlass_agent::load_chat_of(&file, project) {
            Ok(history) => {
                self.history = history;
                self.entries = shown(&self.history);
                self.chat_file = Some(file);
            }
            // The conversation of a project that was here before this
            // one. It says nothing of this project, so it is moved out of
            // the way without a word, and this one starts empty.
            Err(cutlass_agent::ChatMiss::Another) => {
                self.history.clear();
                self.entries.clear();
                let aside = file.with_extension(EARLIER_ENDING);
                match std::fs::rename(&file, &aside) {
                    Ok(()) => {
                        cutlass_logger::info!(
                            "assistant chat: an earlier project's conversation is kept as {}",
                            aside.display()
                        );
                        self.chat_file = Some(file);
                    }
                    Err(error) => {
                        cutlass_logger::warn!("assistant chat: {}: {error}", file.display());
                        self.chat_file = None;
                        self.unkept = Some(file);
                    }
                }
            }
            // The file is there and does not read: a newer build wrote it,
            // or it is damaged. The next turn would write a new
            // conversation over it, so it is first moved out of the way,
            // where it can still be looked at.
            Err(error) => {
                cutlass_logger::warn!("assistant chat: {error}");
                self.history.clear();
                self.entries.clear();
                let aside = file.with_extension(UNREAD_ENDING);
                match std::fs::rename(&file, &aside) {
                    Ok(()) => {
                        cutlass_logger::warn!(
                            "assistant chat: kept the unread file as {}",
                            aside.display()
                        );
                        self.entries.push(Entry::Notice(UNREAD_KEPT.to_owned()));
                        self.chat_file = Some(file);
                    }
                    // It could not be moved, so nothing is written there:
                    // this conversation is kept nowhere.
                    Err(error) => {
                        cutlass_logger::warn!("assistant chat: {}: {error}", file.display());
                        self.entries.push(Entry::Notice(UNREAD_LEFT.to_owned()));
                        self.chat_file = None;
                        self.unkept = Some(file);
                    }
                }
            }
        }
    }

    /// Write the conversation to its file; an empty one removes the file.
    fn keep(&self) {
        let Some(file) = &self.chat_file else {
            return;
        };
        if let Err(error) = cutlass_agent::save_chat_of(file, &self.chat_project, &self.history) {
            cutlass_logger::warn!("assistant chat: {error}");
        }
    }

    /// Take the answer of the call that runs away from the window, if one
    /// does. True while it still runs.
    fn wait_away(&mut self) -> bool {
        let Some(away) = &self.away else {
            return false;
        };
        let outcome = match away.outcome.try_recv() {
            Ok(outcome) => outcome,
            Err(mpsc::TryRecvError::Empty) => return true,
            Err(mpsc::TryRecvError::Disconnected) => ToolOutcome {
                content: "the call ended without an answer".to_owned(),
                is_error: true,
                picture: None,
            },
        };
        // Nothing joins the conversation while the call runs, so its step
        // is the last.
        if let Some(Entry::Step { result, failed, .. }) = self.entries.last_mut() {
            *result = Some(outcome.content.clone());
            *failed = outcome.is_error;
        }
        if let Some(away) = self.away.take() {
            let _ = away.answer.send(outcome);
        }
        false
    }

    /// Take what the model's thread sent: run its tool calls on `shell`
    /// and show what it said. True while a turn is still running.
    pub fn poll(&mut self, shell: &mut Shell) -> bool {
        if self.running.is_none() {
            // A turn that was stopped ends here.
            self.fresh = false;
            self.settle(shell);
            return false;
        }
        if self.fresh {
            self.meet(shell);
        }
        // A turn edits the project it was asked in. Once that one is
        // closed or another is opened, its next call would read and write
        // a project the user never asked about, so the turn ends here.
        if self.left_its_project(shell) {
            self.halt(LEFT_PROJECT);
            self.settle(shell);
            return false;
        }
        loop {
            if self.wait_away() {
                return true;
            }
            let Some(running) = self.running.as_ref() else {
                return false;
            };
            if self.pending.is_some() {
                return true;
            }
            let event = match running.events.try_recv() {
                Ok(event) => event,
                Err(mpsc::TryRecvError::Empty) => return true,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.running = None;
                    self.entries.push(Entry::Notice(
                        "the assistant ended without an answer".to_owned(),
                    ));
                    self.settle(shell);
                    return false;
                }
            };
            match event {
                Event::Said(text) => self.entries.push(Entry::Said(text)),
                Event::Heard(message) => self.turn.push(message),
                Event::Helper {
                    call,
                    outcome: None,
                } => {
                    self.helping = Some(call.id);
                    self.entries.push(Entry::Step {
                        tool: call.name,
                        input: call.arguments,
                        result: None,
                        failed: false,
                    });
                }
                Event::Helper {
                    call,
                    outcome: Some(outcome),
                } => {
                    self.helping = None;
                    if let Some(Entry::Step { result, failed, .. }) =
                        self.entries.iter_mut().rev().find(|entry| {
                            matches!(entry, Entry::Step { tool, result: None, .. } if *tool == call.name)
                        })
                    {
                        *result = Some(outcome.content);
                        *failed = outcome.is_error;
                    }
                }
                Event::Tool { call, answer } => {
                    self.note_others(shell);
                    if shell.runs_outside(&call) {
                        // The call edits nothing, so an edit the user makes
                        // while it runs is seen as theirs at the next call.
                        self.edited(shell);
                        self.entries.push(Entry::Step {
                            tool: call.name.clone(),
                            input: call.arguments.clone(),
                            result: None,
                            failed: false,
                        });
                        let (done, outcome) = mpsc::channel();
                        let halt = Arc::new(AtomicBool::new(false));
                        let (call_id, name) = (call.id.clone(), call.name.clone());
                        shell.run_outside_tool(call, Arc::clone(&halt), move |outcome| {
                            let _ = done.send(outcome);
                        });
                        self.away = Some(Away {
                            call_id,
                            name,
                            outcome,
                            halt,
                            answer,
                        });
                        return true;
                    }
                    let run = shell.run_agent_tool(&call, &[]);
                    self.edited(shell);
                    if let Some(action) = run.wants {
                        self.entries.push(Entry::Ask {
                            question: action.prompt(),
                            allowed: None,
                        });
                        self.pending = Some(Pending {
                            call,
                            action,
                            allowed: Vec::new(),
                            refused: run.outcome,
                            answer,
                        });
                        return true;
                    }
                    let outcome = run.outcome;
                    self.entries.push(Entry::Step {
                        tool: call.name.clone(),
                        input: call.arguments.clone(),
                        result: Some(outcome.content.clone()),
                        failed: outcome.is_error,
                    });
                    let _ = answer.send(outcome);
                }
                Event::Finished(result) => {
                    let sent_from = self.running.take().map_or(0, |running| running.sent_from);
                    match result {
                        Ok((text, messages)) => {
                            if text.is_empty() {
                                // A model that ends on nothing leaves the
                                // user looking at a turn that just stopped.
                                self.entries.push(Entry::Notice(
                                    "The assistant finished without saying anything. Ask again, or try another model."
                                        .to_owned(),
                                ));
                            } else {
                                self.entries.push(Entry::Said(text));
                            }
                            self.turn.clear();
                            // The turn hands back what it was sent and
                            // what it added; the turns left out to fit
                            // stay ahead of them.
                            self.history.truncate(sent_from);
                            self.history.extend(messages);
                            // The model looked during the turn; the frames
                            // are not kept, or sent with the next one.
                            cutlass_agent::forget_pictures(&mut self.history);
                            self.keep();
                        }
                        Err(error) => {
                            self.entries.push(Entry::Notice(explain(error)));
                            self.keep_turn();
                        }
                    }
                    self.settle(shell);
                    return false;
                }
            }
        }
    }
}

/// Whether the last reply in `turn` made a call with the id `call_id` that
/// nothing after it answers yet.
fn open_call(turn: &[Message], call_id: &str) -> bool {
    let Some(at) = turn
        .iter()
        .rposition(|message| matches!(message, Message::Assistant { .. }))
    else {
        return false;
    };
    let Message::Assistant { calls, .. } = &turn[at] else {
        return false;
    };
    calls.iter().any(|call| call.id == call_id)
        && !turn[at + 1..]
            .iter()
            .any(|message| matches!(message, Message::Tool { call_id: id, .. } if id == call_id))
}

/// The panel's lines for a conversation read back.
fn shown(history: &[Message]) -> Vec<Entry> {
    let mut entries = Vec::new();
    for message in history {
        match message {
            // The model was also told what the user was looking at.
            Message::User { text } => {
                entries.push(Entry::Asked(cutlass_agent::typed(text).to_owned()));
            }
            Message::Assistant { text, calls } => {
                if !text.is_empty() {
                    entries.push(Entry::Said(text.clone()));
                }
                for call in calls {
                    entries.push(Entry::Step {
                        tool: call.name.clone(),
                        input: call.arguments.clone(),
                        result: None,
                        failed: false,
                    });
                }
            }
            Message::Tool {
                name,
                content,
                is_error,
                ..
            } => {
                if let Some(Entry::Step { result, failed, .. }) = entries.iter_mut().rev().find(
                    |entry| matches!(entry, Entry::Step { tool, result: None, .. } if tool == name),
                ) {
                    *result = Some(content.clone());
                    *failed = *is_error;
                }
            }
        }
    }
    entries
}

/// A turn's error, with what to do when the server lacks the model.
fn explain(error: String) -> String {
    let lower = error.to_ascii_lowercase();
    if lower.contains("not found") && lower.contains("model") {
        return format!(
            "{error}. Pick a model the server has with Find models in Settings › Assistant."
        );
    }
    error
}

/// Which model a turn runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chosen {
    /// The cloud model: the conversation leaves this computer.
    Cloud,
    /// The model served on this machine.
    Local,
    /// Both are off.
    Neither,
}

/// The model `settings` choose for a turn: the cloud one while it is on,
/// whether or not the local one is, then the local one. The turn is built
/// from this and the panel says it, so the two cannot disagree.
#[must_use]
pub fn chosen_model(settings: &Settings) -> Chosen {
    if settings.model.cloud {
        Chosen::Cloud
    } else if settings.model.local {
        Chosen::Local
    } else {
        Chosen::Neither
    }
}

/// What the panel says of the model the next turn runs on, and where the
/// conversation goes.
#[must_use]
pub fn model_source(settings: &Settings) -> String {
    let model = &settings.model;
    match chosen_model(settings) {
        Chosen::Cloud => {
            let name = model.cloud_name.trim();
            let name = if name.is_empty() {
                "The cloud model"
            } else {
                name
            };
            format!("{name} in the cloud: what you ask leaves this computer")
        }
        Chosen::Local => format!("{} on this machine", model.local_name),
        Chosen::Neither => "Both models are off".to_owned(),
    }
}

/// The local or the cloud model, whichever `settings` choose, told the
/// user's `notes` while Memory is on.
fn build_model(settings: &Settings, notes: &str) -> Result<AnyModel, String> {
    let context = cutlass_agent::prompt_context(settings, notes);
    match chosen_model(settings) {
        Chosen::Cloud => {
            let key =
                crate::cloud::key(&crate::cloud::keys_file(), &settings.model.cloud_provider);
            let model = crate::cloud::model(settings, &key, &context)?;
            Ok(AnyModel::Cloud(CloudModel::from_settings(settings, model)))
        }
        Chosen::Neither => Err(
            "Both models are off. Turn on the local model, or the cloud model with your own key, in Settings › Assistant."
                .to_owned(),
        ),
        Chosen::Local => {
            let transport =
                LoopbackHttp::new(&settings.model.local_url).map_err(|error| error.to_string())?;
            Ok(AnyModel::Local(
                ChatModel::new(transport, &settings.model.local_name).with_context(&context),
            ))
        }
    }
}

/// How long a local model may take over one batch of captions before the
/// translation gives up on it.
const TRANSLATE_WITHIN: std::time::Duration = std::time::Duration::from_secs(180);

/// How long the local runner has to list its models before a translation.
const REACH_WITHIN: std::time::Duration = std::time::Duration::from_secs(3);

/// What Translate says of the model it will use, read from `settings` alone
/// with no request: where the captions go, or, when no model is set up,
/// how to set one up.
pub fn translator_note(settings: &Settings) -> Result<String, String> {
    note_with_key(settings, &cloud_key(settings))
}

/// The cloud model's key while the cloud model is on; empty otherwise, so
/// the keys file is read only when it is needed.
fn cloud_key(settings: &Settings) -> String {
    if chosen_model(settings) != Chosen::Cloud {
        return String::new();
    }
    crate::cloud::key(&crate::cloud::keys_file(), &settings.model.cloud_provider)
}

/// [`translator_note`] with the cloud model's `key`.
fn note_with_key(settings: &Settings, key: &str) -> Result<String, String> {
    let model = &settings.model;
    match chosen_model(settings) {
        Chosen::Neither => Err(
            "Translate uses the assistant's model, and both are off. Turn on the local model (such as Ollama) or the cloud model with your own key in Settings › Assistant."
                .to_owned(),
        ),
        Chosen::Local if model.local_name.trim().is_empty() => Err(
            "Name the local model in Settings › Assistant first: Translate uses the assistant's model."
                .to_owned(),
        ),
        Chosen::Local => Ok(format!(
            "Translated by {} on this machine. The captions stay on this computer.",
            model.local_name.trim()
        )),
        Chosen::Cloud => {
            if key.trim().is_empty() {
                return Err(
                    "The cloud model has no key yet. Paste yours in Settings › Assistant, or turn the cloud model off to translate on this machine."
                        .to_owned(),
                );
            }
            if model.cloud_name.trim().is_empty() {
                return Err("Name the cloud model in Settings › Assistant first.".to_owned());
            }
            Ok(format!(
                "Translated by {} in the cloud: the captions' words are sent to {} with your key and leave this computer.",
                model.cloud_name.trim(),
                cloud_host(settings)
            ))
        }
    }
}

/// Who the cloud model's requests go to, for the user to read.
fn cloud_host(settings: &Settings) -> String {
    let model = &settings.model;
    if model.cloud_provider != cutlass_settings::ModelChoice::OPENAI {
        return "Anthropic".to_owned();
    }
    let url = model.cloud_url.trim();
    if url.is_empty() {
        return "OpenAI".to_owned();
    }
    url.strip_prefix("https://")
        .and_then(|rest| rest.split('/').next())
        .unwrap_or(url)
        .to_owned()
}

/// The assistant's model as `settings` choose it, told to translate
/// captions and given no tools. A local runner is asked first whether it
/// is there and has the model, so a missing one says how to fix it at once.
/// The caller runs this off the window's thread.
pub fn caption_translator(settings: &Settings) -> Result<Box<dyn Model + Send>, String> {
    let key = cloud_key(settings);
    note_with_key(settings, &key)?;
    let prompt = cutlass_agent::TRANSLATE_PROMPT;
    match chosen_model(settings) {
        Chosen::Cloud => {
            let model = crate::cloud::model(settings, &key, "")?.with_system(prompt);
            Ok(Box::new(CloudModel::from_settings(settings, model)))
        }
        Chosen::Local => {
            let transport =
                LoopbackHttp::new(&settings.model.local_url).map_err(|error| error.to_string())?;
            let name = settings.model.local_name.trim();
            let listed = transport
                .clone()
                .with_timeout(REACH_WITHIN)
                .models()
                .map_err(|error| error.to_string())?;
            if !has_model(&listed, name) {
                return Err(format!(
                    "The local model runner has no {name}. Download it there (for Ollama, ollama pull {name}), or pick one it has with Find models in Settings › Assistant."
                ));
            }
            Ok(Box::new(
                ChatModel::new(transport.with_timeout(TRANSLATE_WITHIN), name).with_system(prompt),
            ))
        }
        Chosen::Neither => Err("Both models are off.".to_owned()),
    }
}

/// The runner lists `name`, or `name` is a model it lists under its
/// latest tag. A runner that lists nothing is taken at its word later.
fn has_model(listed: &[String], name: &str) -> bool {
    listed.is_empty()
        || listed
            .iter()
            .any(|model| model == name || *model == format!("{name}:latest"))
}

/// The model a turn runs on.
enum AnyModel {
    Local(ChatModel<LoopbackHttp>),
    Cloud(CloudModel<crate::cloud::Cloud>),
}

impl Model for AnyModel {
    fn complete(&mut self, request: &CompletionRequest) -> Result<Completion, ModelError> {
        match self {
            Self::Local(model) => model.complete(request),
            Self::Cloud(model) => model.complete(request),
        }
    }
}

/// A helper's model, stopped with the turn.
struct Halting<M> {
    inner: M,
    stop: Arc<AtomicBool>,
}

impl<M: Model> Model for Halting<M> {
    fn complete(&mut self, request: &CompletionRequest) -> Result<Completion, ModelError> {
        if self.stop.load(Ordering::Relaxed) {
            return Err(ModelError::Inner("stopped".to_owned()));
        }
        self.inner.complete(request)
    }
}

/// The model, stopped when the user stops the turn; its words between tool
/// calls are shown as they come.
struct Watched<M> {
    inner: M,
    stop: Arc<AtomicBool>,
    events: Sender<Event>,
}

impl<M: Model> Model for Watched<M> {
    fn complete(&mut self, request: &CompletionRequest) -> Result<Completion, ModelError> {
        if self.stop.load(Ordering::Relaxed) {
            return Err(ModelError::Inner("stopped".to_owned()));
        }
        let completion = self.inner.complete(request)?;
        if !completion.calls.is_empty() && !completion.text.is_empty() {
            let _ = self.events.send(Event::Said(completion.text.clone()));
        }
        Ok(completion)
    }
}

/// How long the model's thread waits after a poll answered pending.
const PENDING_WAIT: std::time::Duration = std::time::Duration::from_secs(3);

/// The longest tool result an earlier turn keeps; the rest of a longer one
/// was used when it was read.
const OLD_RESULT_LIMIT: usize = 2000;

/// The ending the conversation of an earlier project at the same place is
/// kept under.
const EARLIER_ENDING: &str = "earlier";

/// The ending a conversation file that does not read is kept under.
const UNREAD_ENDING: &str = "unread";

/// What the panel says when a kept conversation did not read and was moved
/// out of the way.
const UNREAD_KEPT: &str = "The conversation kept for this project could not be read. It was set \
     aside, and a new one starts here.";

/// What the panel says when a kept conversation did not read and could not
/// be moved.
const UNREAD_LEFT: &str = "The conversation kept for this project could not be read. It is left \
     as it is, and what is said now is not kept.";

/// What a model is told, after what the user looks at, when the start of
/// the conversation is no longer sent to it.
const LEFT_OUT: &str = "; the earlier turns of this conversation are no longer sent to you, so \
     read the project rather than rely on them";

/// The most of the earlier conversation, in characters, a turn sends a
/// model on this machine. This host does not know a model's context, so
/// it is a budget and not that limit: local runners commonly serve eight
/// to thirty-two thousand tokens, a token is about four characters, and
/// the prompt and the tool list come out of the same room.
const LOCAL_HISTORY: usize = 40_000;

/// [`LOCAL_HISTORY`] for a cloud model, whose context is far larger.
const CLOUD_HISTORY: usize = 300_000;

// A cloud model is never sent less than a local one.
const _: () = assert!(CLOUD_HISTORY > LOCAL_HISTORY);

/// How much of the earlier conversation a turn on the model `settings`
/// choose is sent.
fn history_budget(settings: &Settings) -> usize {
    match chosen_model(settings) {
        Chosen::Cloud => CLOUD_HISTORY,
        Chosen::Local | Chosen::Neither => LOCAL_HISTORY,
    }
}

/// What the panel says when a turn ends because its project is gone.
const LEFT_PROJECT: &str = "The project changed, so the assistant stopped. What it had already \
     changed stays in the project it was asked in.";

/// Whether `call` polled a job that is still running.
pub(crate) fn still_pending(call: &ToolCall, outcome: &ToolOutcome) -> bool {
    !outcome.is_error && call.name.ends_with(".poll") && outcome.content == "pending"
}

/// Tool calls, sent to the window's thread to run.
struct Relay {
    stop: Arc<AtomicBool>,
    events: Sender<Event>,
}

impl ToolSink for Relay {
    fn run_tool(&mut self, call: &ToolCall) -> ToolOutcome {
        let stopped = || ToolOutcome {
            content: "the user stopped the turn".to_owned(),
            is_error: true,
            picture: None,
        };
        if self.stop.load(Ordering::Relaxed) {
            return stopped();
        }
        let (answer, answered) = mpsc::channel();
        if self
            .events
            .send(Event::Tool {
                call: call.clone(),
                answer,
            })
            .is_err()
        {
            return stopped();
        }
        let outcome = answered.recv().unwrap_or_else(|_| stopped());
        // A job still running: wait here, on the model's thread, before
        // the model hears "pending", so its polls do not use up the
        // turn's rounds in a few seconds.
        if still_pending(call, &outcome) {
            let until = std::time::Instant::now() + PENDING_WAIT;
            while std::time::Instant::now() < until && !self.stop.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
        }
        outcome
    }

    fn heard(&mut self, message: &Message) {
        let _ = self.events.send(Event::Heard(message.clone()));
    }

    fn helper_started(&mut self, call: &ToolCall) {
        let _ = self.events.send(Event::Helper {
            call: call.clone(),
            outcome: None,
        });
    }

    fn helper_finished(&mut self, call: &ToolCall, outcome: &ToolOutcome) {
        let _ = self.events.send(Event::Helper {
            call: call.clone(),
            outcome: Some(outcome.clone()),
        });
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use cutlass_agent::{Completion, LocalModel, Message, ToolCall};
    use cutlass_model::{Draft, Micros, Segment, TimeRange};
    use cutlass_store::Folder;

    use super::{Assistant, Entry};
    use crate::shell::Shell;

    /// Stop waits here in every test, before it reads what the model's
    /// thread sent: long enough for that thread to wake and send, were
    /// anything it waits on let go too early. That order came by chance
    /// in about one run in fifty and put "the user stopped the turn", or
    /// a helper's late answer, in the kept turn.
    pub(super) fn wait_before_stop_reads() {
        std::thread::sleep(Duration::from_millis(30));
    }

    #[test]
    fn translate_says_where_the_captions_go_or_how_to_set_a_model_up() {
        use cutlass_settings::{ModelChoice, Settings};
        let mut settings = Settings::default();
        let local = super::note_with_key(&settings, "").unwrap();
        assert!(local.contains(&settings.model.local_name), "{local}");
        assert!(local.contains("stay on this computer"), "{local}");
        settings.model.local_name = " ".to_owned();
        assert!(
            super::note_with_key(&settings, "")
                .unwrap_err()
                .contains("Name the local model")
        );
        settings.model.local = false;
        let off = super::note_with_key(&settings, "").unwrap_err();
        assert!(
            off.contains("both are off") && off.contains("Settings › Assistant"),
            "{off}"
        );
        // The cloud model: the user is told the words leave, and to whom.
        settings.model.cloud = true;
        let keyless = super::note_with_key(&settings, " ").unwrap_err();
        assert!(keyless.contains("no key"), "{keyless}");
        let claude = super::note_with_key(&settings, "sk-test").unwrap();
        assert!(
            claude.contains("sent to Anthropic") && claude.contains("leave this computer"),
            "{claude}"
        );
        settings.model.cloud_provider = ModelChoice::OPENAI.to_owned();
        assert!(
            super::note_with_key(&settings, "k")
                .unwrap()
                .contains("sent to OpenAI")
        );
        settings.model.cloud_url = "https://router.example.com/v1/chat/completions".to_owned();
        let routed = super::note_with_key(&settings, "k").unwrap();
        assert!(routed.contains("sent to router.example.com"), "{routed}");
        settings.model.cloud_name.clear();
        assert!(
            super::note_with_key(&settings, "k")
                .unwrap_err()
                .contains("Name the cloud model")
        );
    }

    #[test]
    fn a_local_runner_must_list_the_model_unless_it_lists_none() {
        let listed = ["qwen2.5:7b".to_owned(), "llama3:latest".to_owned()];
        assert!(super::has_model(&listed, "qwen2.5:7b"));
        assert!(super::has_model(&listed, "llama3"));
        assert!(!super::has_model(&listed, "qwen2.5"));
        assert!(super::has_model(&[], "anything"));
    }

    #[test]
    fn a_local_runner_that_is_not_there_is_named_before_any_caption_is_sent() {
        // A port nothing listens on.
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut settings = cutlass_settings::Settings::default();
        settings.model.local_url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        let error = super::caption_translator(&settings).err().unwrap();
        assert!(error.contains("no local model answered"), "{error}");
        assert!(error.contains("Ollama"), "{error}");
        // A runner on another machine is refused: this path stays local.
        settings.model.local_url = "http://example.com/v1/chat/completions".to_owned();
        let error = super::caption_translator(&settings).err().unwrap();
        assert!(error.contains("this machine"), "{error}");
    }

    fn shell_with_project(name: &str) -> (Shell, std::path::PathBuf) {
        let path =
            std::env::temp_dir().join(format!("cutlass-assistant-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        let mut draft = Draft::empty("draft");
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "missing", TimeRange::new(0, 3_000_000)));
        Folder::new(draft).save(&path).unwrap();
        let (decoders, encoders) = crate::register_codecs();
        let mut shell = Shell::new(decoders, encoders, cutlass_settings::Settings::default());
        shell.open_folder(&path).unwrap();
        (shell, path)
    }

    fn finish(assistant: &mut Assistant, shell: &mut Shell) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while assistant.poll(shell) {
            assert!(Instant::now() < deadline, "the turn did not finish");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    fn completion(text: &str, calls: Vec<ToolCall>) -> Completion {
        Completion {
            text: text.to_owned(),
            calls,
            proposed: Vec::new(),
        }
    }

    #[test]
    fn a_turn_runs_its_tools_on_the_window_and_remembers_what_was_said() {
        let (mut shell, path) = shell_with_project("turn");
        let mut assistant = Assistant::default();
        let model = LocalModel::scripted(vec![
            completion(
                "Moving to two seconds.",
                vec![ToolCall {
                    id: "1".to_owned(),
                    name: "player.seek".to_owned(),
                    arguments: "2000000".to_owned(),
                }],
            ),
            completion("Done.", Vec::new()),
        ]);
        assistant.start(model, 8, "go to 2s");
        assert!(assistant.busy());
        finish(&mut assistant, &mut shell);
        assert!(!assistant.busy());
        assert_eq!(shell.playhead(), Micros(2_000_000));
        assert_eq!(
            assistant.entries,
            vec![
                Entry::Said("Moving to two seconds.".to_owned()),
                Entry::Step {
                    tool: "player.seek".to_owned(),
                    input: "2000000".to_owned(),
                    result: Some("ok".to_owned()),
                    failed: false,
                },
                Entry::Said("Done.".to_owned()),
            ]
        );
        // The next turn hands the model what came before.
        let model = LocalModel::scripted(vec![completion("Still here.", Vec::new())]);
        assistant.start(model, 8, "and now?");
        finish(&mut assistant, &mut shell);
        assert_eq!(assistant.history.len(), 6);
        assert_eq!(
            assistant.entries.last(),
            Some(&Entry::Said("Still here.".to_owned()))
        );
        let _ = std::fs::remove_dir_all(&path);
    }

    #[cfg(unix)]
    #[test]
    fn a_slow_server_leaves_the_window_free_and_stop_ends_the_call() {
        use crate::shell::outside_tests::{mcp, window};

        let path =
            std::env::temp_dir().join(format!("cutlass-assistant-slow-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        let mut shell = window(&path);
        let mut assistant = Assistant::default();
        let model = LocalModel::scripted(vec![
            completion("", vec![mcp("echo")]),
            completion("", vec![mcp("slow")]),
            completion("Done.", Vec::new()),
        ]);
        assistant.start(model, 8, "ask the server");
        let began = Instant::now();
        let mut longest = Duration::ZERO;
        let waits = |entry: &Entry| matches!(entry, Entry::Step { input, result: None, .. } if input.contains("slow"));
        while !assistant.entries.last().is_some_and(waits) {
            let frame = Instant::now();
            assert!(assistant.poll(&mut shell));
            longest = longest.max(frame.elapsed());
            assert!(began.elapsed() < Duration::from_secs(20));
            std::thread::sleep(Duration::from_millis(2));
        }
        // The first call came back to the model and to its step.
        assert!(assistant.entries.iter().any(|entry| matches!(
            entry,
            Entry::Step { result: Some(said), failed: false, .. } if said == "echo: ok"
        )));
        for _ in 0..20 {
            let frame = Instant::now();
            assert!(assistant.poll(&mut shell), "the call still runs");
            longest = longest.max(frame.elapsed());
        }
        assert!(longest < Duration::from_secs(5), "a frame took {longest:?}");
        assistant.stop();
        assert!(!assistant.busy());
        // The request had gone to the server, so neither the panel nor the
        // model is told that it did not run.
        assert!(assistant.entries.iter().any(|entry| matches!(
            entry,
            Entry::Step { input, result: Some(said), failed: true, .. }
                if input.contains("slow") && said == super::STOPPED_RUNNING
        )));
        let answers = |assistant: &Assistant| -> Vec<(String, bool)> {
            assistant
                .history
                .iter()
                .filter_map(|message| match message {
                    Message::Tool {
                        content, is_error, ..
                    } => Some((content.clone(), *is_error)),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(
            answers(&assistant),
            [
                ("echo: ok".to_owned(), false),
                (super::STOPPED_RUNNING.to_owned(), true)
            ]
        );
        assert!(super::STOPPED_RUNNING.contains("may have taken effect"));
        // The server is free again for the next turn.
        let model = LocalModel::scripted(vec![
            completion("", vec![mcp("echo")]),
            completion("Done.", Vec::new()),
        ]);
        assistant.start(model, 8, "again");
        finish(&mut assistant, &mut shell);
        assert_eq!(
            assistant.entries.last(),
            Some(&Entry::Said("Done.".to_owned()))
        );
        drop(shell);
        let _ = std::fs::remove_dir_all(&path);
    }

    #[cfg(unix)]
    #[test]
    fn stop_keeps_the_answer_of_a_call_that_was_done_and_not_yet_taken() {
        use crate::shell::outside_tests::{mcp, window};

        let path =
            std::env::temp_dir().join(format!("cutlass-assistant-done-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        let mut shell = window(&path);
        let mut assistant = Assistant::default();
        let model = LocalModel::scripted(vec![
            completion("", vec![mcp("echo")]),
            completion("Done.", Vec::new()),
        ]);
        assistant.start(model, 8, "ask the server");
        let began = Instant::now();
        while assistant.away.is_none() {
            assert!(assistant.poll(&mut shell));
            assert!(began.elapsed() < Duration::from_secs(20));
            std::thread::sleep(Duration::from_millis(2));
        }
        // The server answers between two frames, and Stop comes first.
        let outcome = loop {
            let away = assistant.away.as_mut().unwrap();
            match away.outcome.try_recv() {
                Ok(outcome) => break outcome,
                Err(_) => std::thread::sleep(Duration::from_millis(2)),
            }
            assert!(began.elapsed() < Duration::from_secs(20));
        };
        assert_eq!(outcome.content, "echo: ok");
        let (again, taken) = std::sync::mpsc::channel();
        again.send(outcome).unwrap();
        assistant.away.as_mut().unwrap().outcome = taken;
        assistant.stop();
        let kept: Vec<&Message> = assistant
            .history
            .iter()
            .filter(|message| matches!(message, Message::Tool { .. }))
            .collect();
        assert!(
            matches!(kept[..], [Message::Tool { content, is_error: false, .. }] if content == "echo: ok"),
            "{kept:?}"
        );
        assert!(assistant.entries.iter().any(|entry| matches!(
            entry,
            Entry::Step { result: Some(said), failed: false, .. } if said == "echo: ok"
        )));
        drop(shell);
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn stop_during_a_helpers_script_keeps_a_conversation_a_model_takes() {
        let (mut shell, path) = shell_with_project("helper-stop");
        let mut assistant = Assistant::default();
        let call = |id: &str, name: &str, arguments: &str| {
            vec![ToolCall {
                id: id.to_owned(),
                name: name.to_owned(),
                arguments: arguments.to_owned(),
            }]
        };
        let parent = LocalModel::scripted(vec![
            completion("", call("parent-1", "agent.delegate", "Work it out.")),
            completion("Done.", Vec::new()),
        ]);
        let mut helper = Some(LocalModel::scripted(vec![
            completion("", call("helper-1", "sandbox.run", "1 + 1")),
            completion("Two.", Vec::new()),
        ]));
        let child = move || helper.take().ok_or_else(|| "one helper only".to_owned());
        assistant.launch(parent, Some(child), 8, usize::MAX, "work it out");
        let began = Instant::now();
        while assistant.away.is_none() {
            assert!(assistant.poll(&mut shell));
            assert!(began.elapsed() < Duration::from_secs(20));
            std::thread::sleep(Duration::from_millis(2));
        }
        // Stop comes while the helper's script is away on its thread.
        assert_eq!(assistant.away.as_ref().unwrap().call_id, "helper-1");
        assistant.stop();
        assert!(!assistant.busy());
        // Every kept answer is to a call the reply before it made, once.
        let mut open: Vec<String> = Vec::new();
        for message in &assistant.history {
            match message {
                Message::Assistant { calls, .. } => {
                    assert!(open.is_empty(), "left unanswered: {open:?}");
                    open = calls.iter().map(|call| call.id.clone()).collect();
                }
                Message::Tool { call_id, .. } => {
                    let at = open.iter().position(|id| id == call_id);
                    assert!(
                        at.is_some(),
                        "result for {call_id}, which no call in the history made: {open:?}"
                    );
                    open.remove(at.unwrap());
                }
                _ => {}
            }
        }
        assert!(open.is_empty(), "left unanswered: {open:?}");
        // The hand-off had started, and is not said to have never run.
        let kept: Vec<&Message> = assistant
            .history
            .iter()
            .filter(|message| matches!(message, Message::Tool { .. }))
            .collect();
        assert!(
            matches!(
                kept[..],
                [Message::Tool { call_id, name, content, is_error: true, .. }]
                    if call_id == "parent-1"
                        && name == "agent.delegate"
                        && content == super::STOPPED_HELPING
            ),
            "{kept:?}"
        );
        // The helper's step is ended in the panel, and so is the hand-off's.
        assert!(
            assistant
                .entries
                .iter()
                .all(|entry| !matches!(entry, Entry::Step { result: None, .. }))
        );
        assert!(assistant.entries.iter().any(|entry| matches!(
            entry,
            Entry::Step { tool, result: Some(_), .. } if tool == "sandbox.run"
        )));
        // The next turn is sent the kept conversation and goes through.
        let model = LocalModel::scripted(vec![completion("Still here.", Vec::new())]);
        assistant.start(model, 8, "and now?");
        finish(&mut assistant, &mut shell);
        assert_eq!(
            assistant.entries.last(),
            Some(&Entry::Said("Still here.".to_owned()))
        );
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn a_conversation_is_kept_per_file_and_read_back_with_its_steps() {
        let (mut shell, path) = shell_with_project("kept");
        let first = path.join("chats").join("a.json");
        let second = path.join("chats").join("b.json");
        let mut assistant = Assistant::default();
        assistant.follow(Some(first.clone()));
        let model = LocalModel::scripted(vec![
            completion(
                "Seeking.",
                vec![ToolCall {
                    id: "1".to_owned(),
                    name: "player.seek".to_owned(),
                    arguments: "1000000".to_owned(),
                }],
            ),
            completion("Done.", Vec::new()),
        ]);
        assistant.start(model, 8, "go to 1s");
        finish(&mut assistant, &mut shell);
        let live = assistant.entries.clone();
        assert!(first.exists());
        // Another project starts empty; coming back reads it all again.
        assistant.follow(Some(second.clone()));
        assert!(assistant.entries.is_empty() && assistant.history.is_empty());
        assistant.follow(Some(first.clone()));
        let mut expected = vec![Entry::Asked("go to 1s".to_owned())];
        expected.extend(live);
        assert_eq!(assistant.entries, expected);
        assert_eq!(assistant.history.len(), 4);
        // Memory off keeps what is shown and writes nothing more.
        assistant.follow(None);
        assert_eq!(assistant.entries.len(), expected.len());
        // Clear forgets the kept file.
        assistant.follow(Some(first.clone()));
        assistant.clear();
        assert!(!first.exists());
        assert!(!second.exists());
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn a_project_made_where_another_was_does_not_get_its_conversation() {
        let (mut shell, path) = shell_with_project("earlier");
        let file = path.join("chats").join("a.json");
        let aside = path.join("chats").join("a.earlier");
        let hello = |assistant: &mut Assistant, shell: &mut Shell, words: &str| {
            assistant.start(
                LocalModel::scripted(vec![completion("Hello.", Vec::new())]),
                8,
                words,
            );
            finish(assistant, shell);
        };
        // The first project's conversation is kept under its name.
        let mut assistant = Assistant::default();
        assistant.follow_for(Some(file.clone()), "project-2@1700");
        hello(&mut assistant, &mut shell, "about the first project");
        assert_eq!(assistant.history.len(), 2);
        // It is read back for that project, as before.
        let mut again = Assistant::default();
        again.follow_for(Some(file.clone()), "project-2@1700");
        assert_eq!(again.history.len(), 2);
        // A project made later in the same folder starts with nothing
        // shown and nothing to send, and the first one's words are put
        // aside, whole.
        let mut later = Assistant::default();
        later.follow_for(Some(file.clone()), "project-2@1900");
        assert!(later.history.is_empty() && later.entries.is_empty());
        assert!(!file.exists());
        assert_eq!(cutlass_agent::load_chat(&aside).unwrap(), assistant.history);
        // What it says is kept as its own.
        hello(&mut later, &mut shell, "about the second project");
        assert_eq!(
            cutlass_agent::load_chat_of(&file, "project-2@1900")
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            cutlass_agent::load_chat_of(&file, "project-2@1700"),
            Err(cutlass_agent::ChatMiss::Another)
        );
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn a_kept_conversation_that_does_not_read_is_set_aside_and_not_written_over() {
        let (mut shell, path) = shell_with_project("unread");
        let file = path.join("chats").join("a.json");
        let aside = path.join("chats").join("a.unread");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        // What a newer build might write: a message this one does not know.
        let newer = r#"{"version":2,"messages":[{"role":"narrator","text":"kept"}]}"#;
        std::fs::write(&file, newer).unwrap();
        let mut assistant = Assistant::default();
        assistant.follow(Some(file.clone()));
        assert!(assistant.history.is_empty());
        assert_eq!(
            assistant.entries,
            [Entry::Notice(super::UNREAD_KEPT.to_owned())]
        );
        // The file is out of the way, whole.
        assert!(!file.exists());
        assert_eq!(std::fs::read_to_string(&aside).unwrap(), newer);
        // A turn keeps a new conversation in the file's place, and what
        // was set aside is untouched.
        assistant.start(
            LocalModel::scripted(vec![completion("Hello.", Vec::new())]),
            8,
            "hello",
        );
        finish(&mut assistant, &mut shell);
        assert_eq!(cutlass_agent::load_chat(&file).unwrap().len(), 2);
        assert_eq!(std::fs::read_to_string(&aside).unwrap(), newer);
        // A file that is not there is simply an empty conversation.
        let none = path.join("chats").join("none.json");
        assistant.follow(Some(none.clone()));
        assert!(assistant.entries.is_empty() && assistant.history.is_empty());
        assert!(!none.with_extension(super::UNREAD_ENDING).exists());

        // One that cannot be moved out of the way is left alone: nothing
        // is kept in its place, and it is looked at once, not each frame.
        let stuck = path.join("chats").join("stuck.json");
        std::fs::write(&stuck, newer).unwrap();
        let taken = stuck.with_extension(super::UNREAD_ENDING);
        std::fs::create_dir_all(taken.join("in the way")).unwrap();
        assistant.follow(Some(stuck.clone()));
        assert_eq!(
            assistant.entries,
            [Entry::Notice(super::UNREAD_LEFT.to_owned())]
        );
        assistant.start(
            LocalModel::scripted(vec![completion("Hello.", Vec::new())]),
            8,
            "hello",
        );
        finish(&mut assistant, &mut shell);
        let said = assistant.entries.len();
        assert!(said > 1);
        assistant.follow(Some(stuck.clone()));
        assert_eq!(
            assistant.entries.len(),
            said,
            "the talk is not started over"
        );
        assert_eq!(std::fs::read_to_string(&stuck).unwrap(), newer);
        let _ = std::fs::remove_dir_all(&path);
    }

    fn split(revision: u64, clip: &str, at: i64, right: &str) -> Vec<ToolCall> {
        vec![ToolCall {
            id: format!("split-{right}"),
            name: "draft.apply".to_owned(),
            arguments: serde_json::json!({
                "expected_revision": revision,
                "requests": [{ "op": "split", "segment_id": clip, "at": at, "right_id": right }],
            })
            .to_string(),
        }]
    }

    /// The revision the open project is at. Each open starts at a number
    /// of its own, so a test reads it and does not assume 0.
    fn at(shell: &Shell) -> u64 {
        shell.session().unwrap().revision()
    }

    fn clips(shell: &Shell) -> usize {
        shell.draft().unwrap().tracks[0].segments.len()
    }

    #[test]
    fn a_whole_turn_is_taken_back_at_once_and_one_undo_brings_it_back() {
        let (mut shell, path) = shell_with_project("undo-turn");
        let mut assistant = Assistant::default();
        // Nothing to take back before any turn.
        assert!(!assistant.can_undo_turn(&shell));
        let model = LocalModel::scripted(vec![
            completion("", split(at(&shell), "a", 1_000_000, "b")),
            completion("", split(at(&shell) + 1, "b", 2_000_000, "c")),
            completion("Cut in three.", Vec::new()),
        ]);
        assistant.start(model, 8, "cut it in three");
        assert!(!assistant.can_undo_turn(&shell), "not while it runs");
        finish(&mut assistant, &mut shell);
        assert_eq!(clips(&shell), 3);
        assert!(assistant.can_undo_turn(&shell));

        assistant.undo_turn(&mut shell);
        assert_eq!(clips(&shell), 1);
        assert_eq!(
            assistant.entries.last(),
            Some(&Entry::Notice(
                "Took back the turn's edits. Undo brings them back.".to_owned()
            ))
        );
        // Once taken back it is not offered again.
        assert!(!assistant.can_undo_turn(&shell));
        // One undo brings the turn's edits back, and the steps of the
        // turn are still under it.
        shell.undo().unwrap();
        assert_eq!(clips(&shell), 3);
        shell.undo().unwrap();
        assert_eq!(clips(&shell), 2);
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn a_turn_is_not_taken_back_once_the_project_has_moved_on() {
        let (mut shell, path) = shell_with_project("undo-moved");
        let mut assistant = Assistant::default();
        let model = LocalModel::scripted(vec![
            completion("", split(at(&shell), "a", 1_000_000, "b")),
            completion("Split.", Vec::new()),
        ]);
        assistant.start(model, 8, "split it");
        finish(&mut assistant, &mut shell);
        assert!(assistant.can_undo_turn(&shell));
        // The user's own edit after the turn: taking the turn back would
        // take that with it, so it is no longer offered or done.
        shell.undo().unwrap();
        assert!(!assistant.can_undo_turn(&shell));
        assistant.undo_turn(&mut shell);
        assert_eq!(clips(&shell), 1);
        assert!(
            matches!(assistant.entries.last(), Some(Entry::Notice(text)) if text.contains("changed after that turn"))
        );
        shell.redo().unwrap();
        assert_eq!(clips(&shell), 2, "the user's redo still works");

        // A turn that only moves the playhead leaves nothing to take back.
        let model = LocalModel::scripted(vec![
            completion(
                "",
                vec![ToolCall {
                    id: "1".to_owned(),
                    name: "player.seek".to_owned(),
                    arguments: "1000000".to_owned(),
                }],
            ),
            completion("There.", Vec::new()),
        ]);
        assistant.start(model, 8, "go to 1s");
        finish(&mut assistant, &mut shell);
        assert!(!assistant.can_undo_turn(&shell));

        // A turn stopped partway is taken back as far as it got.
        let revision = shell.session().unwrap().revision();
        let model = LocalModel::scripted(vec![
            completion("", split(revision, "a", 500_000, "d")),
            completion("", split(revision + 1, "missing", 1, "e")),
        ]);
        assistant.start(model, 1, "split again");
        finish(&mut assistant, &mut shell);
        assert_eq!(clips(&shell), 3);
        assert!(assistant.can_undo_turn(&shell), "{:?}", assistant.entries);
        // A new chat forgets the turn.
        assistant.clear();
        assert!(!assistant.can_undo_turn(&shell));
        assert_eq!(clips(&shell), 3);
        let _ = std::fs::remove_dir_all(&path);
    }

    /// A model that answers each ask in a word and notes how many messages
    /// it was sent.
    struct Counting(std::sync::Arc<std::sync::Mutex<Vec<usize>>>);

    impl cutlass_agent::Model for Counting {
        fn complete(
            &mut self,
            request: &cutlass_agent::CompletionRequest,
        ) -> Result<Completion, cutlass_agent::ModelError> {
            self.0.lock().unwrap().push(request.messages.len());
            Ok(completion("Done.", Vec::new()))
        }
    }

    #[test]
    fn a_long_conversation_is_kept_whole_and_sent_only_as_far_back_as_fits() {
        let (mut shell, path) = shell_with_project("fits");
        let mut assistant = Assistant::default();
        let sent = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut ask = |assistant: &mut Assistant, budget: usize, words: &str| {
            assistant.launch(
                Counting(std::sync::Arc::clone(&sent)),
                None::<fn() -> Result<LocalModel, String>>,
                8,
                budget,
                words,
            );
            finish(assistant, &mut shell);
        };
        // With room for it all, each turn is sent every turn before it.
        ask(&mut assistant, usize::MAX, "first");
        ask(&mut assistant, usize::MAX, "second");
        assert_eq!(*sent.lock().unwrap(), [1, 3]);
        assert_eq!(assistant.history.len(), 4);
        // With room for one earlier turn, the first is left out, and with
        // none, both are: the model gets the ask alone.
        ask(&mut assistant, 12, "third");
        ask(&mut assistant, 0, "fourth");
        assert_eq!(*sent.lock().unwrap(), [1, 3, 3, 1]);
        // Nothing was dropped from the conversation itself, in order.
        let asks: Vec<&str> = assistant
            .history
            .iter()
            .filter_map(|message| match message {
                Message::User { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(asks, ["first", "second", "third", "fourth"]);
        assert_eq!(assistant.history.len(), 8);
        // And a turn with room again is sent all of it.
        ask(&mut assistant, usize::MAX, "fifth");
        assert_eq!(sent.lock().unwrap().last(), Some(&9));
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn the_budget_for_earlier_turns_follows_the_model() {
        let mut settings = cutlass_settings::Settings::default();
        settings.model.local = true;
        settings.model.cloud = false;
        assert_eq!(super::history_budget(&settings), super::LOCAL_HISTORY);
        settings.model.cloud = true;
        assert_eq!(super::history_budget(&settings), super::CLOUD_HISTORY);
    }

    #[test]
    fn the_panel_names_the_model_a_turn_runs_on() {
        use super::{Chosen, chosen_model, model_source};
        let mut settings = cutlass_settings::Settings::default();
        settings.model.local_name = "qwen".to_owned();
        settings.model.cloud_name = "claude-opus-5-5".to_owned();
        // The local model alone.
        settings.model.local = true;
        settings.model.cloud = false;
        assert_eq!(chosen_model(&settings), Chosen::Local);
        assert_eq!(model_source(&settings), "qwen on this machine");
        // Both on: the turn goes to the cloud, and the panel does not say
        // it stays on this machine.
        settings.model.cloud = true;
        assert_eq!(chosen_model(&settings), Chosen::Cloud);
        let source = model_source(&settings);
        assert!(source.contains("claude-opus-5-5"), "{source}");
        assert!(source.contains("leaves this computer"), "{source}");
        assert!(!source.contains("on this machine"), "{source}");
        // The cloud model alone, with no name typed yet.
        settings.model.local = false;
        settings.model.cloud_name = " ".to_owned();
        assert_eq!(chosen_model(&settings), Chosen::Cloud);
        assert!(model_source(&settings).starts_with("The cloud model in the cloud"));
        // Neither: the turn says so too.
        settings.model.cloud = false;
        assert_eq!(chosen_model(&settings), Chosen::Neither);
        assert_eq!(model_source(&settings), "Both models are off");
        assert!(matches!(
            super::build_model(&settings, ""),
            Err(error) if error.starts_with("Both models are off")
        ));
    }

    #[test]
    fn a_turn_stops_when_its_project_is_closed_or_another_is_opened() {
        let (mut shell, path) = shell_with_project("switch-from");
        let (other, other_path) = shell_with_project("switch-to");
        // Let go of the second project, so the window can open it.
        drop(other);
        // The second call is written for the project opened meanwhile, at
        // the revision it will be at: the worst case, where it would land.
        let there = 9_000;
        // The model is held before its second answer until the project
        // has changed, as a model that thinks for a while is.
        let (go, held) = std::sync::mpsc::channel();
        let model = Held {
            steps: vec![
                completion(
                    "",
                    vec![ToolCall {
                        id: "read".to_owned(),
                        name: "draft.query".to_owned(),
                        arguments: "project".to_owned(),
                    }],
                ),
                completion("", split(there, "a", 1_000_000, "b")),
                completion("Split.", Vec::new()),
            ]
            .into(),
            answered: 0,
            hold_before: 1,
            held,
        };
        let mut assistant = Assistant::default();
        assistant.start(model, 8, "split it");
        // The turn's first call runs on the project it was asked in.
        let deadline = Instant::now() + Duration::from_secs(10);
        while !assistant.entries.iter().any(|entry| {
            matches!(entry, Entry::Step { tool, result: Some(_), .. } if tool == "draft.query")
        }) {
            assert!(assistant.poll(&mut shell), "the turn ended early");
            assert!(Instant::now() < deadline, "the first call did not run");
            std::thread::sleep(Duration::from_millis(2));
        }
        // The user opens another project while the model thinks.
        shell.open_folder(&other_path).unwrap();
        let pinned = shell.session().unwrap().clone().starting_at(there);
        shell.adopt_session(pinned).unwrap();
        go.send(()).unwrap();
        finish(&mut assistant, &mut shell);
        assert!(!assistant.busy());
        // Nothing of the turn reached the project that is open now.
        assert_eq!(clips(&shell), 1);
        assert_eq!(at(&shell), there);
        assert_eq!(
            assistant.entries.last(),
            Some(&Entry::Notice(super::LEFT_PROJECT.to_owned()))
        );
        assert!(!assistant.can_undo_turn(&shell));
        // What the turn did before is remembered: the ask, the reply that
        // called the read, and the read's result.
        assert!(assistant.history.len() >= 3, "{:?}", assistant.history);

        // Closing the project ends a turn the same way.
        let (go, held) = std::sync::mpsc::channel();
        let model = Held {
            steps: vec![
                completion(
                    "",
                    vec![ToolCall {
                        id: "read-2".to_owned(),
                        name: "draft.query".to_owned(),
                        arguments: "project".to_owned(),
                    }],
                ),
                completion("", split(there, "a", 1_000_000, "b")),
            ]
            .into(),
            answered: 0,
            hold_before: 1,
            held,
        };
        let steps = assistant.entries.len();
        assistant.start(model, 8, "split it");
        let deadline = Instant::now() + Duration::from_secs(10);
        while !assistant.entries[steps..].iter().any(|entry| {
            matches!(
                entry,
                Entry::Step {
                    result: Some(_),
                    ..
                }
            )
        }) {
            assert!(assistant.poll(&mut shell), "the turn ended early");
            assert!(Instant::now() < deadline, "the first call did not run");
            std::thread::sleep(Duration::from_millis(2));
        }
        shell.close_project().unwrap();
        go.send(()).unwrap();
        finish(&mut assistant, &mut shell);
        assert_eq!(
            assistant.entries.last(),
            Some(&Entry::Notice(super::LEFT_PROJECT.to_owned()))
        );
        let _ = std::fs::remove_dir_all(&path);
        let _ = std::fs::remove_dir_all(&other_path);
    }

    /// A scripted model that waits to be told to go on before one of its
    /// answers, so a test can act while it "thinks".
    struct Held {
        steps: std::collections::VecDeque<Completion>,
        answered: usize,
        /// The answer, counted from 0, it waits before.
        hold_before: usize,
        held: std::sync::mpsc::Receiver<()>,
    }

    impl cutlass_agent::Model for Held {
        fn complete(
            &mut self,
            _request: &cutlass_agent::CompletionRequest,
        ) -> Result<Completion, cutlass_agent::ModelError> {
            if self.answered == self.hold_before {
                let _ = self.held.recv();
            }
            self.answered += 1;
            self.steps
                .pop_front()
                .ok_or(cutlass_agent::ModelError::NoMoreSteps)
        }
    }

    #[test]
    fn a_turn_is_not_taken_back_with_an_edit_the_user_made_while_it_ran() {
        let (mut shell, path) = shell_with_project("undo-mixed");
        let mut assistant = Assistant::default();
        let read = |id: &str| ToolCall {
            id: id.to_owned(),
            name: "draft.query".to_owned(),
            arguments: "project".to_owned(),
        };
        // The turn splits, and after the user's edit only reads. The model
        // is held before its second answer until the user has edited, as
        // a model that thinks for a while is.
        let (go, held) = std::sync::mpsc::channel();
        let model = Held {
            steps: vec![
                completion("", split(at(&shell), "a", 1_000_000, "b")),
                completion("", vec![read("look")]),
                completion("Split.", Vec::new()),
            ]
            .into(),
            answered: 0,
            hold_before: 1,
            held,
        };
        assistant.start(model, 8, "split it");
        let deadline = Instant::now() + Duration::from_secs(10);
        while clips(&shell) == 1 {
            assert!(assistant.poll(&mut shell), "the turn ended early");
            assert!(Instant::now() < deadline, "the split did not run");
            std::thread::sleep(Duration::from_millis(2));
        }
        // The user renames the project while the model thinks.
        shell.set_project_name("named by the user").unwrap();
        go.send(()).unwrap();
        finish(&mut assistant, &mut shell);
        assert_eq!(clips(&shell), 2);
        // Taking the turn back would undo the rename with the split, so
        // it is not offered, and asking for it changes nothing.
        assert!(!assistant.can_undo_turn(&shell));
        assistant.undo_turn(&mut shell);
        assert_eq!(shell.draft().unwrap().name, "named by the user");
        assert_eq!(clips(&shell), 2);
        // The user steps back with undo, an edit at a time.
        shell.undo().unwrap();
        assert_eq!(clips(&shell), 2);
        assert_ne!(shell.draft().unwrap().name, "named by the user");
        shell.undo().unwrap();
        assert_eq!(clips(&shell), 1);
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn a_turn_is_not_taken_back_in_another_project() {
        let (mut shell, path) = shell_with_project("undo-here");
        let (mut other, other_path) = shell_with_project("undo-there");
        let mut assistant = Assistant::default();
        let model = LocalModel::scripted(vec![
            completion("", split(at(&shell), "a", 1_000_000, "b")),
            completion("Split.", Vec::new()),
        ]);
        assistant.start(model, 8, "split it");
        finish(&mut assistant, &mut shell);
        // The other project is at the same revision after one edit of its
        // own, and is not the one the turn edited. Two opens never share
        // their revisions, so it is put at the first one's.
        let same = other.session().unwrap().clone().starting_at(at(&shell) - 1);
        other.adopt_session(same).unwrap();
        let moved = other.run_agent_tool(&split(at(&other), "a", 2_000_000, "z")[0], &[]);
        assert!(!moved.outcome.is_error, "{}", moved.outcome.content);
        assert_eq!(
            other.session().unwrap().revision(),
            shell.session().unwrap().revision()
        );
        assert!(!assistant.can_undo_turn(&other));
        assistant.undo_turn(&mut other);
        assert_eq!(clips(&other), 2);
        let _ = std::fs::remove_dir_all(&path);
        let _ = std::fs::remove_dir_all(&other_path);
    }

    #[test]
    fn the_model_is_told_once_that_its_last_turn_was_taken_back() {
        let (mut shell, path) = shell_with_project("undo-told");
        let (url, server) = answers(vec![
            serde_json::json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "s1",
                    "type": "function",
                    "function": {
                        "name": "draft_apply",
                        "arguments": serde_json::json!({
                            "expected_revision": at(&shell),
                            "requests": [{ "op": "split", "segment_id": "a",
                                           "at": 1_000_000, "right_id": "b" }],
                        }).to_string(),
                    },
                }],
            }),
            serde_json::json!({ "role": "assistant", "content": "Split." }),
            serde_json::json!({ "role": "assistant", "content": "I see." }),
            serde_json::json!({ "role": "assistant", "content": "Still here." }),
        ]);
        let mut settings = cutlass_settings::Settings::default();
        settings.model.local_url = url;
        let mut assistant = Assistant::default();
        let say = |assistant: &mut Assistant, shell: &mut Shell, words: &str| {
            assistant.draft = words.to_owned();
            let seen = shell.assistant_view();
            assistant.send(&settings, "", &seen);
            finish(assistant, shell);
        };
        say(&mut assistant, &mut shell, "split it");
        assert_eq!(clips(&shell), 2);
        assistant.undo_turn(&mut shell);
        assert_eq!(clips(&shell), 1);
        say(&mut assistant, &mut shell, "what happened?");
        say(&mut assistant, &mut shell, "and now?");
        let bodies = server.join().unwrap();
        let last_ask = |body: &serde_json::Value| {
            body["messages"].as_array().unwrap().last().unwrap()["content"]
                .as_str()
                .unwrap()
                .to_owned()
        };
        let told = "; the user took back the edits of your last turn]";
        assert!(!last_ask(&bodies[0]).contains("took back"));
        assert!(
            last_ask(&bodies[2]).ends_with(told),
            "{}",
            last_ask(&bodies[2])
        );
        assert!(!last_ask(&bodies[3]).contains("took back"));
        // The panel shows the words alone.
        assert!(
            assistant
                .entries
                .contains(&Entry::Asked("what happened?".to_owned()))
        );
        let _ = std::fs::remove_dir_all(&path);
    }

    /// A local model server that answers each request in turn with the
    /// next of `messages`, and gives back the bodies it was sent.
    fn answers(
        messages: Vec<serde_json::Value>,
    ) -> (String, std::thread::JoinHandle<Vec<serde_json::Value>>) {
        use std::io::{BufRead, BufReader, Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let mut bodies = Vec::new();
            for message in messages {
                let (stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut length = 0;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line.trim().is_empty() {
                        break;
                    }
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = value.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                bodies.push(serde_json::from_slice(&body).unwrap());
                let answer = serde_json::json!({ "choices": [{ "index": 0, "message": message }] })
                    .to_string();
                let mut stream = stream;
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{answer}",
                    answer.len()
                )
                .unwrap();
            }
            bodies
        });
        (
            format!("http://127.0.0.1:{port}/v1/chat/completions"),
            server,
        )
    }

    #[test]
    fn a_look_shows_the_model_the_frame_and_the_picture_is_not_kept() {
        let (mut shell, path) = shell_with_project("look");
        let (url, server) = answers(vec![
            serde_json::json!({
                "role": "assistant",
                "content": "Looking.",
                "tool_calls": [{
                    "id": "l1",
                    "type": "function",
                    "function": { "name": "player_look", "arguments": "{\"input\":\"1000000\"}" },
                }],
            }),
            serde_json::json!({ "role": "assistant", "content": "It is black." }),
        ]);
        let mut settings = cutlass_settings::Settings::default();
        settings.model.local_url = url;
        let chat = path.join("chats").join("look.json");
        let mut assistant = Assistant::default();
        assistant.follow(Some(chat.clone()));
        assistant.draft = "what does it look like at 1s?".to_owned();
        assistant.send(&settings, "", "");
        finish(&mut assistant, &mut shell);

        // The model is offered the look, and its second round has the
        // frame: the result's text, then the picture in a user message.
        let bodies = server.join().unwrap();
        assert!(
            bodies[0]["tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|tool| tool["function"]["name"] == "player_look")
        );
        let messages = bodies[1]["messages"].as_array().unwrap();
        let result = &messages[messages.len() - 2];
        assert_eq!(result["role"], "tool");
        assert_eq!(
            result["content"],
            "frame at 1000000, 853x480: the picture is with this result"
        );
        let shown = &messages[messages.len() - 1];
        assert_eq!(shown["role"], "user");
        let address = shown["content"][1]["image_url"]["url"].as_str().unwrap();
        assert!(
            address.starts_with("data:image/jpeg;base64,/9j/"),
            "{}",
            &address[..40]
        );

        // The panel shows the step's words; the playhead did not move.
        assert_eq!(
            assistant.entries,
            vec![
                Entry::Asked("what does it look like at 1s?".to_owned()),
                Entry::Said("Looking.".to_owned()),
                Entry::Step {
                    tool: "player.look".to_owned(),
                    input: "1000000".to_owned(),
                    result: Some(
                        "frame at 1000000, 853x480: the picture is with this result".to_owned()
                    ),
                    failed: false,
                },
                Entry::Said("It is black.".to_owned()),
            ]
        );
        assert_eq!(shell.playhead(), Micros(0));

        // Once the turn is over the picture is gone from what the next
        // turn sends and from the kept file, with a note in its place.
        let kept = assistant
            .history
            .iter()
            .find_map(|message| match message {
                Message::Tool {
                    content, picture, ..
                } => Some((content.clone(), picture.clone())),
                _ => None,
            })
            .unwrap();
        assert_eq!(kept.1, None);
        assert!(
            kept.0.ends_with("look again if it is needed)"),
            "{}",
            kept.0
        );
        let file = std::fs::read_to_string(&chat).unwrap();
        assert!(!file.contains("\"picture\""));
        assert!(!file.contains("/9j/"));
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn the_model_is_told_what_the_user_looks_at_and_the_panel_shows_the_words() {
        let (mut shell, path) = shell_with_project("seen");
        let track = shell.draft().unwrap().tracks[0].id.clone();
        let track = if track.as_str().is_empty() {
            "\"\""
        } else {
            track.as_str()
        };
        // Nothing picked, and the playhead on clip `a`.
        assert_eq!(
            shell.assistant_view(),
            format!("playhead=0; selected: nothing; at the playhead: a@0+3000000:{track}")
        );
        // The clip picked, and the playhead past its end.
        shell.select(Some(cutlass_model::SegmentId::new("a")));
        shell.seek(Micros(3_000_000));
        let seen = shell.assistant_view();
        assert_eq!(
            seen,
            format!("playhead=3000000; selected: a@0+3000000:{track}; at the playhead: nothing")
        );

        let (url, server) = answers(vec![
            serde_json::json!({ "role": "assistant", "content": "Done." }),
        ]);
        let mut settings = cutlass_settings::Settings::default();
        settings.model.local_url = url;
        let chat = path.join("chats").join("seen.json");
        let mut assistant = Assistant::default();
        assistant.follow(Some(chat.clone()));
        assistant.draft = "make this bigger".to_owned();
        assistant.send(&settings, "", &seen);
        finish(&mut assistant, &mut shell);
        // The model got the words, then the note.
        let bodies = server.join().unwrap();
        let messages = bodies[0]["messages"].as_array().unwrap();
        let asked = messages.last().unwrap();
        assert_eq!(asked["role"], "user");
        assert_eq!(
            asked["content"],
            format!("make this bigger\n\n[Editor now: {seen}]")
        );
        // The panel shows the words alone, now and when read back.
        let expected = vec![
            Entry::Asked("make this bigger".to_owned()),
            Entry::Said("Done.".to_owned()),
        ];
        assert_eq!(assistant.entries, expected);
        assistant.follow(Some(path.join("chats").join("other.json")));
        assistant.follow(Some(chat));
        assert_eq!(assistant.entries, expected);
        // The kept conversation still holds the note, for the next turn.
        assert!(
            matches!(&assistant.history[0], Message::User { text } if text.ends_with(&format!("[Editor now: {seen}]")))
        );

        // No project: nothing to see, and the ask is the words alone.
        let (decoders, encoders) = crate::register_codecs();
        let empty = Shell::new(decoders, encoders, cutlass_settings::Settings::default());
        assert_eq!(empty.assistant_view(), "");
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn a_helper_reads_on_the_window_cannot_write_and_answers_the_parent() {
        let (mut shell, path) = shell_with_project("helper");
        let mut assistant = Assistant::default();
        let call = |name: &str, arguments: &str| {
            vec![ToolCall {
                id: name.to_owned(),
                name: name.to_owned(),
                arguments: arguments.to_owned(),
            }]
        };
        let parent = LocalModel::scripted(vec![
            completion("", call("agent.delegate", "How long is the draft?")),
            completion("The helper says it is short.", Vec::new()),
        ]);
        let mut helper = Some(LocalModel::scripted(vec![
            completion("", call("draft.query", "project")),
            completion("", call("player.seek", "2000000")),
            completion("It is short.", Vec::new()),
        ]));
        let child = move || helper.take().ok_or_else(|| "one helper only".to_owned());
        assistant.launch(parent, Some(child), 8, usize::MAX, "how long?");
        finish(&mut assistant, &mut shell);
        // The helper's read ran on the window; its seek never did.
        assert_eq!(shell.playhead(), Micros(0));
        let steps: Vec<(&str, bool)> = assistant
            .entries
            .iter()
            .filter_map(|entry| match entry {
                Entry::Step { tool, failed, .. } => Some((tool.as_str(), *failed)),
                _ => None,
            })
            .collect();
        // The hand-off shows first, then the helper's read.
        assert_eq!(steps, [("agent.delegate", false), ("draft.query", false)]);
        assert!(assistant.entries.iter().any(|entry| matches!(
            entry,
            Entry::Step { tool, result: Some(answer), .. }
                if tool == "agent.delegate" && answer == "It is short."
        )));
        assert_eq!(
            assistant.entries.last(),
            Some(&Entry::Said("The helper says it is short.".to_owned()))
        );
        assert!(assistant.history.iter().any(|message| matches!(
            message,
            Message::Tool { name, content, .. }
                if name == "agent.delegate" && content == "It is short."
        )));
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn a_call_that_needs_an_allow_waits_for_the_users_answer() {
        let (mut shell, path) = shell_with_project("ask");
        let taken = path.join("taken.png");
        std::fs::write(&taken, b"old").unwrap();
        let replace = || {
            completion(
                "",
                vec![ToolCall {
                    id: "1".to_owned(),
                    name: "export.start".to_owned(),
                    arguments: format!("replace {}", taken.display()),
                }],
            )
        };
        let mut assistant = Assistant::default();
        let model = LocalModel::scripted(vec![replace(), completion("Left it.", Vec::new())]);
        assistant.start(model, 8, "export over it");
        let deadline = Instant::now() + Duration::from_secs(10);
        while !assistant.asking() {
            assert!(assistant.poll(&mut shell), "the turn ended without asking");
            assert!(Instant::now() < deadline, "no question came");
            std::thread::sleep(Duration::from_millis(2));
        }
        // While it waits, nothing more runs.
        assert!(assistant.poll(&mut shell));
        assert!(matches!(
            assistant.entries.last(),
            Some(Entry::Ask { question, allowed: None }) if question.contains("Replace")
        ));
        assistant.decide(&mut shell, false);
        finish(&mut assistant, &mut shell);
        assert_eq!(std::fs::read(&taken).unwrap(), b"old");
        assert!(assistant.entries.iter().any(|entry| matches!(
            entry,
            Entry::Step { failed: true, result: Some(text), .. } if text.contains("the user said no")
        )));
        assert_eq!(
            assistant.entries.last(),
            Some(&Entry::Said("Left it.".to_owned()))
        );

        // Allowed, it runs.
        let model = LocalModel::scripted(vec![replace(), completion("Replaced.", Vec::new())]);
        assistant.start(model, 8, "now do");
        while !assistant.asking() {
            assert!(assistant.poll(&mut shell), "the turn ended without asking");
            std::thread::sleep(Duration::from_millis(2));
        }
        assistant.decide(&mut shell, true);
        finish(&mut assistant, &mut shell);
        assert_ne!(std::fs::read(&taken).unwrap(), b"old");
        assert!(assistant.entries.iter().any(|entry| matches!(
            entry,
            Entry::Ask {
                allowed: Some(true),
                ..
            }
        )));
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn a_model_error_and_a_stop_are_shown() {
        let (mut shell, path) = shell_with_project("stop");
        let mut assistant = Assistant::default();
        assistant.start(LocalModel::scripted(Vec::new()), 8, "hello");
        finish(&mut assistant, &mut shell);
        assert!(
            matches!(assistant.entries.last(), Some(Entry::Notice(text)) if text.contains("no more steps")),
            "{:?}",
            assistant.entries
        );
        assert!(assistant.history.is_empty());

        // A stopped turn changes nothing more, and says so.
        let model = LocalModel::scripted(vec![completion(
            "",
            vec![ToolCall {
                id: "1".to_owned(),
                name: "player.seek".to_owned(),
                arguments: "1000000".to_owned(),
            }],
        )]);
        assistant.start(model, 8, "seek");
        assistant.stop();
        assert!(!assistant.busy());
        assert!(!assistant.poll(&mut shell));
        assert_eq!(
            assistant.entries.last(),
            Some(&Entry::Notice("Stopped.".to_owned()))
        );
        assert_eq!(shell.playhead(), Micros(0));

        // The model off, or an address off this machine, says why.
        let mut settings = cutlass_settings::Settings::default();
        settings.model.local = false;
        assistant.draft = "hi".to_owned();
        assistant.send(&settings, "", "");
        assert!(
            matches!(assistant.entries.last(), Some(Entry::Notice(text)) if text.contains("Both models are off"))
        );
        // The cloud model with no name never posts; it says what to fill in.
        settings.model.cloud = true;
        settings.model.cloud_name.clear();
        assistant.draft = "hi".to_owned();
        assistant.send(&settings, "", "");
        assert!(
            matches!(assistant.entries.last(), Some(Entry::Notice(text)) if text.contains("Settings › Assistant"))
        );
        assert!(!assistant.busy());
        settings.model.cloud = false;
        settings.model.local = true;
        settings.model.local_url = "http://example.com/v1/chat/completions".to_owned();
        assistant.draft = "hi".to_owned();
        assistant.send(&settings, "", "");
        assert!(
            matches!(assistant.entries.last(), Some(Entry::Notice(text)) if text.contains("this machine"))
        );
        assert!(!assistant.busy());
        assistant.clear();
        assert!(assistant.entries.is_empty());
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn a_turn_that_hits_the_step_cap_or_is_stopped_is_remembered() {
        let (mut shell, path) = shell_with_project("remember");
        let mut assistant = Assistant::default();
        let seek = |id: &str, time: &str| {
            completion(
                "",
                vec![ToolCall {
                    id: id.to_owned(),
                    name: "player.seek".to_owned(),
                    arguments: time.to_owned(),
                }],
            )
        };
        // Two rounds allowed, and the model wants a third.
        let model = LocalModel::scripted(vec![
            seek("1", "1000000"),
            seek("2", "2000000"),
            completion("never said", Vec::new()),
        ]);
        assistant.start(model, 2, "move along");
        finish(&mut assistant, &mut shell);
        assert!(
            matches!(assistant.entries.last(), Some(Entry::Notice(text)) if text.contains("step cap")),
            "{:?}",
            assistant.entries
        );
        assert_eq!(shell.playhead(), Micros(2_000_000));
        // The ask, both replies and both results are kept for the next turn.
        assert_eq!(assistant.history.len(), 5, "{:?}", assistant.history);
        assert!(matches!(&assistant.history[0], Message::User { text } if text == "move along"));
        assert!(matches!(
            &assistant.history[4],
            Message::Tool { call_id, is_error: false, .. } if call_id == "2"
        ));
        // The next turn's model is sent them.
        let next = LocalModel::scripted(vec![completion("Carrying on.", Vec::new())]);
        assistant.start(next, 8, "and now?");
        finish(&mut assistant, &mut shell);
        assert_eq!(assistant.history.len(), 7);

        // A turn stopped while a call waits for an allow keeps the call,
        // answered as stopped, so the transcript has no call left open.
        let taken = path.join("taken.png");
        std::fs::write(&taken, b"old").unwrap();
        let model = LocalModel::scripted(vec![completion(
            "Replacing it.",
            vec![ToolCall {
                id: "r".to_owned(),
                name: "export.start".to_owned(),
                arguments: format!("replace {}", taken.display()),
            }],
        )]);
        assistant.start(model, 8, "export over it");
        let deadline = Instant::now() + Duration::from_secs(10);
        while !assistant.asking() {
            assert!(assistant.poll(&mut shell), "the turn ended without asking");
            assert!(Instant::now() < deadline, "no question came");
            std::thread::sleep(Duration::from_millis(2));
        }
        assistant.stop();
        assert_eq!(assistant.history.len(), 10, "{:?}", assistant.history);
        assert!(matches!(
            assistant.history.last(),
            Some(Message::Tool { call_id, content, is_error: true, .. })
                if call_id == "r" && content.contains("stopped")
        ));
        assert_eq!(std::fs::read(&taken).unwrap(), b"old");
        let _ = std::fs::remove_dir_all(&path);
    }

    #[test]
    fn an_empty_answer_is_said_and_a_call_asks_for_each_allow_it_needs() {
        let (mut shell, path) = shell_with_project("allows");
        let mut assistant = Assistant::default();
        assistant.start(
            LocalModel::scripted(vec![completion("", Vec::new())]),
            8,
            "hello",
        );
        finish(&mut assistant, &mut shell);
        assert!(
            matches!(assistant.entries.last(), Some(Entry::Notice(text)) if text.contains("without saying anything")),
            "{:?}",
            assistant.entries
        );

        // One settings change that needs two allows asks twice, then lands.
        let file = path.join("settings-home").join("settings.json");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        shell.keep_settings_file(file.clone(), 0);
        let model = LocalModel::scripted(vec![
            completion(
                "",
                vec![ToolCall {
                    id: "s".to_owned(),
                    name: "settings.set".to_owned(),
                    arguments: r#"{"expected_generation":0,"changes":{"model":{"cloud":true},"sandbox":{"online":true}}}"#.to_owned(),
                }],
            ),
            completion("Both on.", Vec::new()),
        ]);
        assistant.start(model, 8, "turn both on");
        let mut asked = 0;
        let deadline = Instant::now() + Duration::from_secs(10);
        while assistant.poll(&mut shell) {
            assert!(Instant::now() < deadline, "the turn did not finish");
            if assistant.asking() {
                asked += 1;
                assert!(!shell.settings().model.cloud, "written before every allow");
                assistant.decide(&mut shell, true);
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(asked, 2);
        assert!(shell.settings().model.cloud && shell.settings().sandbox.online);
        assert_eq!(
            assistant.entries.last(),
            Some(&Entry::Said("Both on.".to_owned()))
        );
        let _ = std::fs::remove_dir_all(&path);
    }

    /// A real model on this machine that takes pictures, named by
    /// `CUTLASS_LOCAL_MODEL`, looks at a red frame and says its color. Run
    /// by hand with Ollama up:
    /// `CUTLASS_LOCAL_MODEL=gemma4 cargo test -p cutlass real_local_model_looks -- --ignored`.
    #[test]
    #[ignore = "needs a model that takes pictures running on this machine"]
    fn a_real_local_model_looks_at_a_frame_and_says_what_it_sees() {
        let (mut shell, path) = shell_with_project("real-look");
        let red = serde_json::json!({
            "expected_revision": at(&shell),
            "requests": [{ "op": "set_canvas_background", "color": "#ff0000" }],
        });
        let set = shell.run_agent_tool(
            &ToolCall {
                id: "bg".to_owned(),
                name: "draft.apply".to_owned(),
                arguments: red.to_string(),
            },
            &[],
        );
        assert!(!set.outcome.is_error, "{}", set.outcome.content);
        let mut settings = cutlass_settings::Settings::default();
        if let Ok(name) = std::env::var("CUTLASS_LOCAL_MODEL") {
            settings.model.local_name = name;
        }
        let mut assistant = Assistant {
            draft: "Look at the frame at the playhead with player_look. Do not read the \
                    project. Which one color fills the frame? Answer with the color's name."
                .to_owned(),
            ..Assistant::default()
        };
        let seen = shell.assistant_view();
        assistant.send(&settings, "", &seen);
        let deadline = Instant::now() + Duration::from_secs(600);
        while assistant.poll(&mut shell) {
            assert!(Instant::now() < deadline, "the model did not answer");
            std::thread::sleep(Duration::from_millis(20));
        }
        eprintln!("{:#?}", assistant.entries);
        assert!(
            assistant.entries.iter().any(|entry| matches!(
                entry,
                Entry::Step { tool, failed: false, .. } if tool == "player.look"
            )),
            "{:?}",
            assistant.entries
        );
        // It can only know the color from the picture.
        assert!(
            matches!(assistant.entries.last(), Some(Entry::Said(text)) if text.to_lowercase().contains("red")),
            "{:?}",
            assistant.entries
        );
        let _ = std::fs::remove_dir_all(&path);
    }

    /// A real model on this machine, named by `CUTLASS_LOCAL_MODEL`, reads
    /// the project and answers. Run by hand with Ollama up:
    /// `CUTLASS_LOCAL_MODEL=gemma4 cargo test -p cutlass real_local -- --ignored`.
    #[test]
    #[ignore = "needs a model running on this machine"]
    fn a_real_local_model_reads_the_project_and_answers() {
        let (mut shell, path) = shell_with_project("real");
        let mut settings = cutlass_settings::Settings::default();
        if let Ok(name) = std::env::var("CUTLASS_LOCAL_MODEL") {
            settings.model.local_name = name;
        }
        let mut assistant = Assistant {
            draft: "How many clips are on the main track? Read the project first.".to_owned(),
            ..Assistant::default()
        };
        assistant.send(&settings, "", "");
        let deadline = Instant::now() + Duration::from_secs(600);
        while assistant.poll(&mut shell) {
            assert!(Instant::now() < deadline, "the model did not answer");
            std::thread::sleep(Duration::from_millis(20));
        }
        eprintln!("{:#?}", assistant.entries);
        assert!(
            assistant
                .entries
                .iter()
                .any(|entry| matches!(entry, Entry::Step { tool, failed: false, .. } if tool == "draft.query")),
            "{:?}",
            assistant.entries
        );
        assert!(
            matches!(assistant.entries.last(), Some(Entry::Said(_))),
            "{:?}",
            assistant.entries
        );

        // And an edit: one split, one undo step in the window.
        assistant.entries.clear();
        assistant.draft = "Split clip a at 1 second.".to_owned();
        assistant.send(&settings, "", "");
        let deadline = Instant::now() + Duration::from_secs(600);
        while assistant.poll(&mut shell) {
            assert!(Instant::now() < deadline, "the model did not answer");
            std::thread::sleep(Duration::from_millis(20));
        }
        eprintln!("{:#?}", assistant.entries);
        let clips = shell.draft().unwrap().tracks[0].segments.len();
        assert_eq!(clips, 2, "{:?}", assistant.entries);
        shell.undo().unwrap();
        assert_eq!(shell.draft().unwrap().tracks[0].segments.len(), 1);

        // And a skill: it looks the bundled ones up before answering.
        assistant.entries.clear();
        assistant.draft = "Which skills can you load? Look them up.".to_owned();
        assistant.send(&settings, "", "");
        let deadline = Instant::now() + Duration::from_secs(600);
        while assistant.poll(&mut shell) {
            assert!(Instant::now() < deadline, "the model did not answer");
            std::thread::sleep(Duration::from_millis(20));
        }
        eprintln!("{:#?}", assistant.entries);
        assert!(
            assistant.entries.iter().any(|entry| matches!(
                entry,
                Entry::Step { tool, failed: false, .. } if tool == "skill.load"
            )),
            "{:?}",
            assistant.entries
        );

        // And a helper: the look-up is handed off and its answer comes back.
        assistant.entries.clear();
        assistant.draft =
            "Use a helper (agent.delegate) to find how long the main track is, then tell me."
                .to_owned();
        assistant.send(&settings, "", "");
        let deadline = Instant::now() + Duration::from_secs(600);
        while assistant.poll(&mut shell) {
            assert!(Instant::now() < deadline, "the model did not answer");
            std::thread::sleep(Duration::from_millis(20));
        }
        eprintln!("{:#?}", assistant.entries);
        assert!(
            assistant.history.iter().any(|message| matches!(
                message,
                Message::Tool { name, is_error: false, .. } if name == "agent.delegate"
            )),
            "{:?}",
            assistant.entries
        );
        let _ = std::fs::remove_dir_all(&path);
    }
}
