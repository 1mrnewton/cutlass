//! `cutlass mcp /path/to/project`: the agent tools on stdio, with no window.
//!
//! `cutlass mcp` alone serves the projects Cutlass keeps, where the window
//! keeps them: no project is open until the client lists them and opens
//! one, or makes one (`project_list`, `project_open`, `project_new`), and
//! the client may open another later. A folder named on the command line
//! stays the one project served.
//!
//! The project opens and stays held while the client is connected. Each
//! change the client makes is saved at once, so a crash loses nothing, and
//! the lock is let go when stdin closes or the process is told to stop: a
//! client that quits signals the server it started, and does not always
//! close stdin first. The model loop stays in the client. Approvals need
//! a person, so this host refuses them, and the client sees the refusal as
//! a tool error.
//!
//! A project another app holds is not opened: the calls go to that app
//! instead. This host listens too, so a second `cutlass mcp` on the same
//! project attaches to it, and when the Cutlass window opens the project
//! this host saves, lets it go and sends its later calls to the window. A
//! holder that goes away is found again on the next call: the project's
//! new holder, or this host itself.
//!
//! With no window there is no screen to play on: seek moves the playhead a
//! `.png` export draws, and an export or a track runs to the end before it
//! answers. An export draws on a GPU device opened with no window, as the
//! window draws on its own, so an effect clip is in the file. On a machine
//! that gives none the file is written without its effect clips, and the
//! answer names them.

use std::cell::RefCell;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::time::{Duration, Instant};

use cutlass_agent::{
    ApprovalAction, Approver, Catalog, DraftTools, Export, Forward, KeptModel, LocalSandbox,
    McpClient, McpServer, Media, MediaInfo, PROJECT_TOOLS, Packages, Player, ProcessExecutor,
    Registry, SettingsTool, SkillLibrary, Speech, Switched, ToolCall, ToolOutcome, ToolSink,
    TrackAsk, Tracking, Wake,
};

use crate::mcp_servers::McpServers;

pub(crate) mod preset;
mod titles;

use crate::shell::{Shell, ShellError};

/// Serve the project at `path` on stdin and stdout until stdin closes or
/// the process is told to stop.
pub fn run(path: Option<&Path>) -> Result<(), String> {
    let stdout = std::io::stdout();
    serve_with(
        path,
        &Shell::projects_directory(),
        &Shell::settings_path(),
        std::io::BufReader::new(std::io::stdin()),
        stdout.lock(),
        stop_on_signal,
    )
}

/// The project folder as a path from the root, for one typed from the
/// folder `cutlass mcp` was started in. The sandbox refuses a script that
/// names the project folder, by its text: given `.` as that folder it
/// refused every script with a dot in it, and given `film` any that said
/// film, while the folder's real path went unchecked.
fn project_root(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Ends the serving loop from outside it, as a closed stdin ends it from
/// inside: the project is closed and its lock let go.
struct Stop(Sender<Event>);

impl Stop {
    fn stop(&self) {
        let _ = self.0.send(Event::Stopped);
    }
}

/// End the loop when the process is told to stop: SIGINT, SIGTERM or
/// SIGHUP, and on Windows Ctrl-C, Ctrl-Break or a closed console. Left to
/// end the process themselves, they would leave the project marked as not
/// closed, and its next open would say Cutlass did not close.
fn stop_on_signal(stop: Stop) {
    if let Err(error) = ctrlc::set_handler(move || stop.stop()) {
        cutlass_logger::warn!("mcp: a signal will not close the project: {error}");
    }
}

/// What the serving loop waits for.
enum Event {
    /// A line from the client.
    Line(String),
    /// Bytes from the client that are not text.
    Garbled,
    /// The client closed its end.
    Closed,
    /// The process was told to stop.
    Stopped,
    /// Another host sent a call to the project socket.
    Socket,
}

/// Serve `path`, or with none the projects Cutlass keeps, reading messages
/// from `input` and writing answers to `output`, a line each.
pub fn serve(
    path: Option<&Path>,
    input: impl BufRead + Send + 'static,
    output: impl Write,
) -> Result<(), String> {
    serve_with(
        path,
        &Shell::projects_directory(),
        &Shell::settings_path(),
        input,
        output,
        |_| {},
    )
}

/// [`serve`], with Cutlass's projects kept in `projects` and the user's
/// settings read from and written to `settings`. `stopper` is handed what
/// ends the loop from outside, before the project opens, so a signal that
/// comes while it opens closes it too.
fn serve_with(
    path: Option<&Path>,
    projects: &Path,
    settings: &Path,
    input: impl BufRead + Send + 'static,
    mut output: impl Write,
    stopper: impl FnOnce(Stop),
) -> Result<(), String> {
    let (events, waiting) = channel();
    stopper(Stop(events.clone()));
    let socket = events.clone();
    let wake: Wake = Arc::new(move || {
        let _ = socket.send(Event::Socket);
    });
    let mut host = Host {
        path: path.map(project_root),
        projects: path.is_none().then(|| projects.to_path_buf()),
        made: Vec::new(),
        settings: settings.to_path_buf(),
        place: Place::Unset,
        let_go: None,
        wake,
    };
    let mut server = if host.path.is_some() {
        host.attach()?;
        McpServer::new(Logged(host), "cutlass", env!("CARGO_PKG_VERSION"))
    } else {
        cutlass_logger::info!("mcp: serving the projects in {}", projects.display());
        McpServer::new(Logged(host), "cutlass", env!("CARGO_PKG_VERSION")).with_projects()
    };
    titles::register(&mut server);
    std::thread::Builder::new()
        .name("mcp client".to_owned())
        .spawn(move || read_lines(input, &events))
        .map_err(|error| error.to_string())?;
    while let Some(event) = next_event(&waiting, || server.sink_mut().0.rest_idle()) {
        let answer = match event {
            Event::Line(line) if line.is_empty() => None,
            Event::Line(line) => server.handle(&line),
            // The answer `handle` gives a line that is not JSON.
            Event::Garbled => server.handle("\u{fffd}"),
            Event::Socket => {
                server.sink_mut().0.serve_socket();
                None
            }
            Event::Closed => {
                cutlass_logger::info!("mcp: the client closed stdin");
                break;
            }
            Event::Stopped => {
                cutlass_logger::info!("mcp: told to stop; closing the project");
                break;
            }
        };
        if let Some(answer) = answer {
            output
                .write_all(answer.as_bytes())
                .and_then(|()| output.write_all(b"\n"))
                .and_then(|()| output.flush())
                .map_err(|error| error.to_string())?;
        }
    }
    Ok(())
}

/// The next event, or `None` when nothing can send one any more. While it
/// waits, `rest` is called each time the wait it returned has passed, to let
/// go of what has gone unused.
fn next_event(
    waiting: &Receiver<Event>,
    mut rest: impl FnMut() -> Option<Duration>,
) -> Option<Event> {
    loop {
        let Some(wait) = rest() else {
            return waiting.recv().ok();
        };
        match waiting.recv_timeout(wait) {
            Ok(event) => return Some(event),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return None,
        }
    }
}

/// Send each line of `input` to the serving loop, then that it closed. A
/// line that is not text is told apart, so one bad byte does not end the
/// session.
fn read_lines(mut input: impl BufRead, events: &Sender<Event>) {
    let mut bytes = Vec::new();
    loop {
        bytes.clear();
        let event = match input.read_until(b'\n', &mut bytes) {
            Ok(0) | Err(_) => Event::Closed,
            Ok(_) => match std::str::from_utf8(&bytes) {
                Ok(line) => Event::Line(line.trim().to_owned()),
                Err(_) => Event::Garbled,
            },
        };
        let closed = matches!(event, Event::Closed);
        if events.send(event).is_err() || closed {
            return;
        }
    }
}

/// The registry on a project this host holds.
type OwnRegistry = Registry<
    Headless,
    Probe,
    Headless,
    Bundled,
    Bundled,
    Headless,
    Switched<LocalSandbox<ProcessExecutor>>,
    Refuse,
    McpServers,
    Headless,
>;

/// A project this host holds, and its tools.
struct Own {
    shell: Rc<RefCell<Shell>>,
    registry: OwnRegistry,
    /// The draft revision the folder was last saved at.
    saved: u64,
    /// The settings generation the servers, sandbox and skills were set up
    /// from.
    settings: u64,
    path: PathBuf,
}

/// Why this host did not take the project.
enum OpenError {
    /// Another app holds it.
    Held,
    Other(String),
}

impl Own {
    fn open(path: &Path, settings_path: &Path, wake: &Wake) -> Result<Self, OpenError> {
        let loaded = crate::load_settings_file(settings_path);
        let (decoders, encoders) = crate::register_codecs_with(&loaded.settings.hardware);
        let mut shell = Shell::new(decoders, encoders, loaded.settings);
        // The sticker sets downloaded in the app; no index is asked for.
        shell.keep_content_folder(Shell::home().content());
        match shell.open_folder(path) {
            Ok(()) => {}
            Err(ShellError::Store(cutlass_store::StoreError::Held { .. })) => {
                return Err(OpenError::Held);
            }
            Err(other) => return Err(OpenError::Other(other.to_string())),
        }
        // Other hosts on this project send their calls here.
        shell.listen(Arc::clone(wake));
        // No window gives this host a GPU device, so its first export opens one.
        shell.draw_exports_offscreen(cutlass_render::Renderer::headless);
        let session = shell
            .session()
            .cloned()
            .ok_or_else(|| OpenError::Other("the project did not open".to_owned()))?;
        let saved = session.revision();
        let settings = SettingsTool::open(settings_path)
            .map_err(|error| OpenError::Other(error.to_string()))?;
        let generation = settings.generation();
        let mut servers = McpServers::default();
        servers.configure(&settings.settings().mcp_servers);
        let sandbox = Switched::from_settings(
            settings.settings(),
            crate::sandbox::local_sandbox(crate::sandbox::this_program(), Some(path)),
        );
        let follow_up = crate::shell::camera_follow_up(shell.faces());
        let measure = crate::shell::text_measure(shell.faces());
        let find_font = crate::shell::find_font(shell.faces());
        let shell = Rc::new(RefCell::new(shell));
        let registry = Registry::new(
            DraftTools::new(session)
                .with_follow_up(follow_up)
                .with_measure(measure)
                .with_fonts(find_font),
            settings,
            Headless(Rc::clone(&shell)),
            Probe::of(Some(path)),
            Headless(Rc::clone(&shell)),
            Bundled,
            (
                Bundled,
                Headless(Rc::clone(&shell)),
                sandbox,
                Refuse,
                McpClient::new(servers),
                Headless(Rc::clone(&shell)),
            ),
        );
        Ok(Self {
            shell,
            registry,
            saved,
            settings: generation,
            path: path.to_path_buf(),
        })
    }

    /// Run `call` on the settings as they are now, then save what it
    /// changed and take up a settings change it made.
    fn run(&mut self, call: &ToolCall) -> ToolOutcome {
        self.read_settings_again();
        let outcome = preset::run(
            &mut self.registry.draft,
            self.registry.settings.path(),
            call,
        )
        .unwrap_or_else(|| self.registry.run_tool(call));
        match self.settle() {
            Ok(()) => outcome,
            Err(error) => failed(error),
        }
    }

    /// Take up the settings file when it was written since this host read
    /// it: the user changed something in the Cutlass window, or another
    /// host did. A host that kept the settings it started with went on
    /// calling a server, or running code, the user had since turned off,
    /// and its own `settings.set` was refused from then on, as the
    /// generation it held was no longer the file's. A file that is gone or
    /// does not read leaves the settings held as they are.
    fn read_settings_again(&mut self) {
        let path = self.registry.settings.path().to_path_buf();
        let Ok(loaded) = cutlass_settings::load(&path) else {
            return;
        };
        if loaded.generation == self.registry.settings.generation() {
            return;
        }
        cutlass_logger::info!(
            "mcp: the settings changed outside this host; now at generation {}",
            loaded.generation
        );
        self.registry.settings = SettingsTool::held(path, loaded.generation, loaded.settings);
        self.set_up();
    }

    /// Set the servers, sandbox and skills up again when the settings held
    /// are not the ones they were set up from.
    fn set_up(&mut self) {
        let generation = self.registry.settings.generation();
        if generation == self.settings {
            return;
        }
        self.settings = generation;
        let settings = self.registry.settings.settings().clone();
        self.registry
            .mcp
            .transport_mut()
            .configure(&settings.mcp_servers);
        self.registry.sandbox = Switched::from_settings(
            &settings,
            crate::sandbox::local_sandbox(crate::sandbox::this_program(), Some(&self.path)),
        );
        self.registry.skills = SkillLibrary::bundled().with_folders(&settings.skill_folders);
    }

    /// Save the folder when the draft moved, and set the servers, sandbox
    /// and skills up again when the settings did, so a change made through
    /// `settings.set` holds from the next call on.
    fn settle(&mut self) -> Result<(), String> {
        self.set_up();
        let session = self.registry.draft.session();
        if session.revision() != self.saved {
            let mut shell = self.shell.borrow_mut();
            shell
                .adopt_session(session.clone())
                .and_then(|()| shell.save())
                .map_err(|error| {
                    format!("the change was made but the project was not saved: {error}")
                })?;
            self.saved = session.revision();
        }
        Ok(())
    }
}

/// Where this host's calls run.
enum Place {
    /// On the project it holds.
    Own(Box<Own>),
    /// In the app that holds the project.
    Forward(Forward),
    /// Nowhere yet: the next call finds the project's holder.
    Unset,
}

/// The tools of one project, wherever it is held now.
struct Host {
    /// The project served; none until the client opens one, when this host
    /// serves Cutlass's projects.
    path: Option<PathBuf>,
    /// Where Cutlass keeps its projects, when this host serves them rather
    /// than one folder named on the command line.
    projects: Option<PathBuf>,
    /// The projects this host made, each with when: the only ones it
    /// deletes.
    made: Vec<(PathBuf, i64)>,
    /// The user's settings file.
    settings: PathBuf,
    place: Place,
    /// When this host let the project go to a window that asked for it.
    let_go: Option<Instant>,
    wake: Wake,
}

/// How long, after letting the project go, this host waits for the window
/// to take it before it would take it back itself.
const HANDOVER_WAIT: Duration = Duration::from_secs(5);

impl Host {
    /// Find where the project is: held by another app, whose address is in
    /// its lock file, or free for this host to open.
    fn attach(&mut self) -> Result<(), String> {
        // Just let go: the window that asked is about to hold it.
        if let Some(since) = self.let_go.take() {
            while since.elapsed() < HANDOVER_WAIT {
                if self.forward().is_ok() {
                    return Ok(());
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        let Some(path) = self.path.clone() else {
            return Err(NO_PROJECT.to_owned());
        };
        match Own::open(&path, &self.settings, &self.wake) {
            Ok(own) => {
                cutlass_logger::info!("mcp: serving {}", path.display());
                self.place = Place::Own(Box::new(own));
                Ok(())
            }
            Err(OpenError::Held) => self.forward(),
            Err(OpenError::Other(error)) => Err(error),
        }
    }

    /// Send the calls to the app that holds the project.
    fn forward(&mut self) -> Result<(), String> {
        let Some(path) = self.path.clone() else {
            return Err(NO_PROJECT.to_owned());
        };
        let Some((address, token)) = cutlass_store::held_address(&path) else {
            return Err(format!(
                "{} is open in another Cutlass that does not take calls: it is held by {}; \
                 close it there first",
                path.display(),
                cutlass_store::holder(&path)
            ));
        };
        let forward = Forward::connect(&address, &token)?;
        cutlass_logger::info!("mcp: forwarding {} to {address}", path.display());
        self.place = Place::Forward(forward);
        Ok(())
    }

    /// Let go of what the project this host holds has not used for a while,
    /// and return how long until there is more to let go.
    fn rest_idle(&mut self) -> Option<Duration> {
        match &self.place {
            Place::Own(own) => own.shell.borrow_mut().rest_idle(),
            Place::Forward(_) | Place::Unset => None,
        }
    }

    /// Run the calls other hosts sent to the project this host holds. A
    /// window's ask to let the project go is answered by saving it and
    /// letting go; this host's next call then goes to that window.
    fn serve_socket(&mut self) {
        let Place::Own(own) = &self.place else {
            return;
        };
        let mut waiting = own.shell.borrow_mut().take_forwarded().into_iter();
        while let Some(forwarded) = waiting.next() {
            let Place::Own(own) = &mut self.place else {
                return;
            };
            // Its caller gave up while the calls ahead of it ran, a long
            // export among them, and takes it not to have run. A window
            // that stopped waiting for the project is not handed it.
            if forwarded.caller_left() {
                cutlass_logger::info!(
                    "mcp: dropped {} from a caller that stopped waiting",
                    forwarded.call.name
                );
                continue;
            }
            if forwarded.call.name != cutlass_agent::YIELD {
                let started = Instant::now();
                let outcome = own.run(&forwarded.call);
                crate::shell::log_tool_call("mcp", &forwarded.call, &outcome, started.elapsed());
                forwarded.answer(outcome);
                continue;
            }
            if let Err(error) = own.settle() {
                forwarded.answer(failed(error));
                continue;
            }
            // Dropping the project lets its lock go and closes its socket.
            self.place = Place::Unset;
            self.let_go = Some(Instant::now());
            cutlass_logger::info!(
                "mcp: let {} go to the Cutlass window that asked for it",
                self.path.as_deref().unwrap_or(Path::new("")).display()
            );
            forwarded.answer(ToolOutcome {
                content: "let go".to_owned(),
                is_error: false,
                picture: None,
            });
            for late in waiting {
                late.answer(failed(
                    "this host let the project go to the Cutlass window; call again".to_owned(),
                ));
            }
            return;
        }
    }
}

impl ToolSink for Host {
    fn run_tool(&mut self, call: &ToolCall) -> ToolOutcome {
        if let Some(root) = self.projects.clone()
            && PROJECT_TOOLS.contains(&call.name.as_str())
        {
            return match self.project_tool(&root, call) {
                Ok(content) => ToolOutcome {
                    content,
                    is_error: false,
                    picture: None,
                },
                Err(error) => failed(error),
            };
        }
        // The catalog is what Cutlass ships, the same for every project,
        // so it answers before one is open.
        if call.name == "catalog.search"
            && matches!(self.place, Place::Unset)
            && self.path.is_none()
        {
            return ToolOutcome {
                content: cutlass_agent::catalog_answer(&cutlass_editor::catalog_search(
                    &call.arguments,
                )),
                is_error: false,
                picture: None,
            };
        }
        if matches!(self.place, Place::Unset)
            && let Err(error) = self.attach()
        {
            return failed(error);
        }
        match &mut self.place {
            Place::Own(own) => own.run(call),
            Place::Forward(forward) => match forward.try_call(call) {
                Ok(outcome) => outcome,
                Err(error) => {
                    // The holder is gone. The next call finds the project
                    // where it is now; this one is not sent twice, as the
                    // holder may have run it before it went.
                    cutlass_logger::warn!("mcp: the project's holder stopped answering: {error}");
                    self.place = Place::Unset;
                    failed(format!(
                        "the app that held the project stopped answering ({error}), so this \
                         call did not come back. Call again: the project is found where it is \
                         now. Read it first, as its revision starts again."
                    ))
                }
            },
            Place::Unset => failed("the project is not open".to_owned()),
        }
    }
}

/// What a call that needs a project hears before one is open.
const NO_PROJECT: &str = "no project is open yet: project_list names Cutlass's projects, \
    project_open opens one and project_new makes one";

impl Host {
    /// Run one of [`PROJECT_TOOLS`] on the projects kept in `root`.
    fn project_tool(&mut self, root: &Path, call: &ToolCall) -> Result<String, String> {
        let input = call.arguments.trim();
        match call.name.as_str() {
            "project.list" => Ok(self.list(root, input)),
            "project.new" => {
                // A second project of a name already used would make the
                // name ambiguous; the one there is opened instead.
                if let Some(taken) = Shell::list_projects(root)
                    .iter()
                    .find(|project| project.name.to_lowercase() == input.to_lowercase())
                    .filter(|_| !input.is_empty())
                {
                    return Err(format!(
                        "a project is already called \"{}\" ({}); project_open opens it, or give \
                         project_new another name",
                        taken.name,
                        project_id(&taken.path)
                    ));
                }
                let path = Shell::create_project(root).map_err(|error| error.to_string())?;
                if let Some(at) = made_at(&path) {
                    self.made.push((path.clone(), at));
                }
                if !input.is_empty() {
                    cutlass_store::rename_project(&path, input)
                        .map_err(|error| error.to_string())?;
                }
                self.open(&path)
            }
            "project.delete" => self.delete(root, input),
            _ => {
                let path = find_project(root, input)?;
                self.open(&path)
            }
        }
    }

    /// The projects in `root` whose names hold every word of `words`, a
    /// line each, newest first.
    fn list(&self, root: &Path, words: &str) -> String {
        let words: Vec<String> = words.split_whitespace().map(str::to_lowercase).collect();
        let lines: Vec<String> = Shell::list_projects(root)
            .into_iter()
            .filter(|project| {
                let name = project.name.to_lowercase();
                words.iter().all(|word| name.contains(word))
            })
            .map(|project| {
                let id = project_id(&project.path);
                let seconds = project.duration.0 as f64 / 1_000_000.0;
                let mut line = format!(
                    "{id}: \"{}\", {seconds:.1} s, saved {}",
                    project.name,
                    ago(project.modified)
                );
                if self.path.as_deref() == Some(project.path.as_path()) {
                    line.push_str(", open here");
                } else if cutlass_store::held_address(&project.path).is_some() {
                    line.push_str(&format!(", open in {}", holder_words(&project.path)));
                }
                line
            })
            .collect();
        if lines.is_empty() {
            if words.is_empty() {
                return "no projects yet; project_new makes one".to_owned();
            }
            return "no project's name holds those words".to_owned();
        }
        lines.join("\n")
    }

    /// Delete the project in `root` that `asked` names, when this host made
    /// it, unless it is open here or another Cutlass holds it. Any other
    /// project may be the user's work: a deleted one does not come back,
    /// no one is here to allow it, and the ask may come from words in some
    /// project the client read. A name no project has is no failure: there
    /// is nothing to delete, and the answer says so.
    fn delete(&mut self, root: &Path, asked: &str) -> Result<String, String> {
        let Some(path) = lookup_project(root, asked)? else {
            return Ok(format!(
                "nothing deleted: no project is called \"{asked}\"; project_list names them"
            ));
        };
        let id = project_id(&path);
        if self.path.as_deref() == Some(path.as_path()) {
            return Err(format!(
                "{id} is the project open here; open another one first, then delete it"
            ));
        }
        let name = cutlass_store::listed_project(&path)
            .map(|project| project.name)
            .unwrap_or_default();
        // A folder's name is used again once it is free, so the time the
        // project was made is checked with it.
        let ours = made_at(&path).map(|at| (path.clone(), at));
        if !ours.is_some_and(|project| self.made.contains(&project)) {
            return Err(format!(
                "\"{name}\" ({id}) was not deleted: project_delete only deletes projects this \
                 connection made with project_new. If the user wants it gone, they can remove \
                 its folder: {}",
                path.display()
            ));
        }
        // Taking the hold proves no other Cutlass has it open; it is let go
        // before the folder goes.
        drop(cutlass_store::hold(&path).map_err(|error| match error {
            cutlass_store::StoreError::Held { holder, .. } => format!(
                "\"{name}\" ({id}) is open in another Cutlass, so it was not deleted: it is held \
                 by {holder}. Open another project in that process (project_open) or close it, \
                 then delete this one"
            ),
            other => format!("\"{name}\" ({id}) was not deleted: {other}"),
        })?);
        cutlass_store::delete_project(&path).map_err(|error| error.to_string())?;
        self.made.retain(|(made, _)| *made != path);
        Ok(format!("deleted \"{name}\" ({id})"))
    }

    /// Save and let go the project open here, then open `path` in its
    /// place.
    fn open(&mut self, path: &Path) -> Result<String, String> {
        if let Place::Own(own) = &mut self.place {
            own.settle()?;
        }
        self.place = Place::Unset;
        self.let_go = None;
        self.path = Some(path.to_path_buf());
        if let Err(error) = self.attach() {
            self.path = None;
            return Err(error);
        }
        let name = cutlass_store::listed_project(path)
            .map(|project| project.name)
            .unwrap_or_default();
        let id = project_id(path);
        Ok(match self.place {
            Place::Forward(_) => format!(
                "opened \"{name}\" ({id}); the Cutlass window has it open, so calls go to the \
                 window. Read it with draft_query."
            ),
            _ => {
                let notes = match &self.place {
                    Place::Own(own) => {
                        let shell = own.shell.borrow();
                        [shell.damaged_note(), shell.missing_fonts_note()]
                    }
                    _ => [None, None],
                };
                let notes: String = notes
                    .into_iter()
                    .flatten()
                    .map(|note| format!(" {note}"))
                    .collect();
                format!("opened \"{name}\" ({id}). Read it with draft_query.{notes}")
            }
        })
    }
}

/// When the project at `path` was made, which editing and renaming it leave
/// alone.
fn made_at(path: &Path) -> Option<i64> {
    let folder = cutlass_store::Folder::read(path).ok()?;
    Some(folder.draft.create_time)
}

/// A project's id: its folder's name under the projects folder.
fn project_id(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// What holds the project at `path`, in words: "cutlass mcp (process
/// 412)", or "the Cutlass window" for a holder that names nothing.
fn holder_words(path: &Path) -> String {
    let holder = cutlass_store::holder(path);
    match (holder.name, holder.pid) {
        (Some(name), Some(pid)) => format!("{name} (process {pid})"),
        (Some(name), None) => name,
        (None, Some(pid)) => format!("another Cutlass (process {pid})"),
        (None, None) => "the Cutlass window".to_owned(),
    }
}

/// The project in `root` that `asked` names: by its id, else by its exact
/// name, else by its name in any case. A name two projects share is
/// refused with their ids.
fn find_project(root: &Path, asked: &str) -> Result<PathBuf, String> {
    lookup_project(root, asked)?
        .ok_or_else(|| format!("no project is called \"{asked}\"; project_list names them"))
}

/// [`find_project`], with `None` for a name no project has.
fn lookup_project(root: &Path, asked: &str) -> Result<Option<PathBuf>, String> {
    if asked.is_empty() {
        return Err("name the project: its id or its name, from project_list".to_owned());
    }
    let projects = Shell::list_projects(root);
    if let Some(project) = projects.iter().find(|p| project_id(&p.path) == asked) {
        return Ok(Some(project.path.clone()));
    }
    let exact: Vec<_> = projects.iter().filter(|p| p.name == asked).collect();
    let named = if exact.is_empty() {
        projects
            .iter()
            .filter(|p| p.name.to_lowercase() == asked.to_lowercase())
            .collect()
    } else {
        exact
    };
    match named.as_slice() {
        [one] => Ok(Some(one.path.clone())),
        [] => Ok(None),
        several => Err(format!(
            "{} projects are called \"{asked}\"; open one by its id: {}",
            several.len(),
            several
                .iter()
                .map(|p| project_id(&p.path))
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

/// How long ago `time` was, in words.
fn ago(time: std::time::SystemTime) -> String {
    let Ok(since) = time.elapsed() else {
        return "just now".to_owned();
    };
    let minutes = since.as_secs() / 60;
    match minutes {
        0 => "just now".to_owned(),
        1..60 => format!("{minutes} min ago"),
        60..1440 => format!("{} h ago", minutes / 60),
        _ => format!("{} days ago", minutes / 1440),
    }
}

fn failed(content: String) -> ToolOutcome {
    ToolOutcome {
        content,
        is_error: true,
        picture: None,
    }
}

/// A tool sink that logs each call it runs, by name and outcome.
struct Logged<S>(S);

impl<S: ToolSink> ToolSink for Logged<S> {
    fn run_tool(&mut self, call: &ToolCall) -> ToolOutcome {
        let started = Instant::now();
        let mut outcome = self.0.run_tool(call);
        // A job still running is asked again for a few seconds before the
        // client hears "pending", so it does not poll in a tight loop.
        while crate::assistant::still_pending(call, &outcome) && started.elapsed() < PENDING_WAIT {
            std::thread::sleep(Duration::from_millis(200));
            outcome = self.0.run_tool(call);
        }
        crate::shell::log_tool_call("mcp", call, &outcome, started.elapsed());
        outcome
    }
}

/// How long a poll of a running job waits before it answers pending.
const PENDING_WAIT: Duration = Duration::from_secs(5);

/// The player and export on the project this host holds.
struct Headless(Rc<RefCell<Shell>>);

impl Player for Headless {
    fn seek(&mut self, time_us: i64) -> Result<(), String> {
        if time_us < 0 {
            return Err("the time is before the start".to_owned());
        }
        self.0.borrow_mut().seek(cutlass_model::Micros(time_us));
        Ok(())
    }

    fn play(&mut self) -> Result<(), String> {
        Err(NO_SCREEN.to_owned())
    }

    fn pause(&mut self) -> Result<(), String> {
        Err(NO_SCREEN.to_owned())
    }

    /// No screen is needed to draw one frame: it is drawn as a still
    /// export is, on the device opened with no window.
    fn look(
        &mut self,
        time_us: Option<i64>,
        short_side: Option<u32>,
    ) -> Result<cutlass_agent::Frame, String> {
        let mut shell = self.0.borrow_mut();
        settle(&mut shell);
        shell
            .look(time_us, short_side)
            .map_err(|error| error.to_string())
    }
}

/// Run every job the project is waiting on to its end, as the window would
/// over its frames: a clip with Remove BG is cut only once its matte is
/// made, so a frame or a file drawn before would show it uncut. A job that
/// lands may leave another clip's to start, so this ends only when a look
/// for one starts none.
fn settle(shell: &mut Shell) {
    loop {
        let mut ran = false;
        while shell.poll_job() {
            ran = true;
            std::thread::sleep(Duration::from_millis(10));
        }
        if !ran {
            return;
        }
    }
}

const NO_SCREEN: &str = "cutlass mcp has no screen to play on; seek moves the playhead that a .png export draws, and the Cutlass window plays";

impl Speech for Headless {
    fn start(&mut self, ask: &cutlass_agent::HearAsk) -> Result<String, String> {
        self.0
            .borrow_mut()
            .start_hearing(ask.start_us, ask.duration_us, &ask.model, &ask.language)
            .map_err(|error| error.to_string())
    }

    fn poll(&mut self, job_id: &str) -> Result<Option<String>, String> {
        self.0
            .borrow_mut()
            .hearing(job_id)
            .map_err(|error| error.to_string())
    }

    /// Says the words before it answers, as a track or an export runs, so
    /// the next `voice.poll` has the file.
    fn say(&mut self, ask: &cutlass_agent::SayAsk) -> Result<String, String> {
        let mut shell = self.0.borrow_mut();
        let id = shell
            .start_saying(&ask.text, &ask.voice, ask.speed)
            .map_err(|error| error.to_string())?;
        settle(&mut shell);
        Ok(id)
    }

    fn said(&mut self, job_id: &str) -> Result<Option<String>, String> {
        self.0
            .borrow_mut()
            .saying(job_id)
            .map_err(|error| error.to_string())
    }

    /// Hears the clip before it answers, as a track or an export runs.
    fn beats(&mut self, segment_id: &cutlass_model::SegmentId) -> Result<Vec<i64>, String> {
        self.0
            .borrow()
            .find_clip_beats(segment_id)
            .map_err(|error| error.to_string())
    }

    /// Measures the clip before it answers, as Normalize loudness does.
    fn loudness(&mut self, segment_id: &cutlass_model::SegmentId) -> Result<f64, String> {
        self.0
            .borrow()
            .clip_loudness_now(segment_id)
            .map_err(|error| error.to_string())
    }

    fn line_up(&mut self, ask: &cutlass_agent::SyncAsk) -> Result<String, String> {
        self.0
            .borrow_mut()
            .start_lining_up(ask)
            .map_err(|error| error.to_string())
    }

    fn lined_up(&mut self, job_id: &str) -> Result<Option<cutlass_agent::Synced>, String> {
        let mut shell = self.0.borrow_mut();
        shell.poll_job();
        shell.lined_up(job_id).map_err(|error| error.to_string())
    }
}

impl Tracking for Headless {
    /// Tracks to the end before it answers, as an export does, so the
    /// next `track.poll` has the path.
    fn start(&mut self, ask: &TrackAsk) -> Result<String, String> {
        let mut shell = self.0.borrow_mut();
        let id = shell.agent_tracks_next_id();
        shell
            .start_agent_track(id.clone(), ask)
            .map_err(|error| error.to_string())?;
        while shell.poll_job() {
            std::thread::sleep(Duration::from_millis(10));
        }
        Ok(id)
    }

    fn poll(&mut self, job_id: &str) -> Result<Option<cutlass_model::TrackPath>, String> {
        self.0
            .borrow_mut()
            .agent_track(job_id)
            .map_err(|error| error.to_string())
    }

    fn clip_path(
        &self,
        draft: &cutlass_model::Draft,
        clip: &cutlass_model::SegmentId,
        path: &cutlass_model::TrackPath,
    ) -> Option<cutlass_model::TrackPath> {
        crate::shell::clip_path(draft, clip, path)
    }

    /// Reads the clip through before it answers, as a track runs.
    fn cuts(&mut self, clip: &cutlass_model::SegmentId) -> Result<cutlass_agent::Cuts, String> {
        self.0
            .borrow()
            .find_clip_cuts(clip)
            .map_err(|error| error.to_string())
    }

    /// Looks at a few frames with the face model, when it is here.
    fn faces(
        &mut self,
        draft: &cutlass_model::Draft,
        clip: &cutlass_model::SegmentId,
        until: Instant,
    ) -> Result<Option<(f64, f64)>, String> {
        self.0
            .borrow()
            .find_clip_faces(draft, clip, until)
            .map_err(|error| error.to_string())
    }

    /// Runs MobileSAM on the clip's frame before it answers, downloading
    /// it first when it is not on this machine.
    fn select(
        &mut self,
        ask: &cutlass_agent::SelectAsk,
    ) -> Result<cutlass_agent::Selected, String> {
        let clicks: Vec<cutlass_picks::select::ClipClick> = ask
            .taps
            .iter()
            .map(|&(clip, keep)| cutlass_picks::select::ClipClick { clip, keep })
            .collect();
        self.0
            .borrow_mut()
            .select_object_now(
                &ask.segment_id,
                ask.at_us.map(cutlass_model::Micros),
                &clicks,
                ask.area,
                ask.snap,
            )
            .map_err(|error| error.to_string())
    }
}

impl Export for Headless {
    /// Writes the file before it answers: a `.png` is the frame at the
    /// playhead, anything else the whole project as H.264, at the size
    /// asked or the canvas's own. An existing file is not replaced, as no
    /// one is here to allow it. Effect clips the file was written without,
    /// for want of a GPU, are named.
    fn start(&mut self, ask: &cutlass_agent::ExportAsk) -> Result<String, String> {
        if ask.path.trim().is_empty() {
            return Err("name the file to export to".to_owned());
        }
        let path = PathBuf::from(&ask.path);
        let mut shell = self.0.borrow_mut();
        settle(&mut shell);
        let request = shell
            .agent_export(ask, false)
            .map_err(|error| error.to_string())?;
        let codec = request.codec;
        shell.export(request).map_err(|error| error.to_string())?;
        while shell.poll_job() {
            std::thread::sleep(Duration::from_millis(10));
        }
        if codec != cutlass_codec::CodecId::Png && shell.exported() != Some(path.as_path()) {
            return Err(shell.notice().to_owned());
        }
        if !path.is_file() {
            return Err(format!("{} was not written", path.display()));
        }
        let id = shell.agent_export_next();
        let wrote = shell.export_wrote(&path);
        shell.agent_export_began(id.clone(), path, Some(Ok(wrote)));
        Ok(id)
    }

    fn poll(&mut self, job_id: &str) -> Result<Option<String>, String> {
        match self.0.borrow_mut().agent_export_now() {
            Some((id, state)) if id == job_id => state,
            _ => Err(format!("no export {job_id}; export.start names its job")),
        }
    }

    /// Measures the whole project's mix before it answers.
    fn measure(&mut self, sound: &cutlass_agent::SoundAsk) -> Result<String, String> {
        let mut shell = self.0.borrow_mut();
        settle(&mut shell);
        shell
            .loudness_reading(sound)
            .map_err(|error| error.to_string())
    }
}

/// Reads a file's header for its length, size and streams, and brings a 3D
/// model of several files into the project as one.
#[derive(Default)]
pub(crate) struct Probe {
    /// The open project's folder.
    project: Option<PathBuf>,
}

impl Probe {
    pub(crate) fn of(project: Option<&Path>) -> Self {
        Self {
            project: project.map(Path::to_path_buf),
        }
    }

    /// The file `path` names. A project stores one of its own by where it is
    /// in its folder.
    fn file(&self, path: &str) -> PathBuf {
        self.project
            .as_ref()
            .map_or_else(|| PathBuf::from(path), |project| project.join(path))
    }
}

impl Media for Probe {
    fn has_sound(&mut self, stored: &str) -> Option<bool> {
        let file = if Path::new(stored).is_absolute() {
            PathBuf::from(stored)
        } else {
            cutlass_engine::media_in_project(self.project.as_deref()?, stored)?
        };
        match cutlass_probe::probe(&file).ok()? {
            cutlass_probe::Probed::Video { has_audio, .. } => Some(has_audio),
            cutlass_probe::Probed::Audio { .. } => Some(true),
            cutlass_probe::Probed::Model { .. } => Some(false),
        }
    }

    fn probe(&mut self, path: &str) -> Result<MediaInfo, String> {
        if path.starts_with('~') {
            return Err(format!(
                "{path}: give the file's full path, from the root, not one starting with ~"
            ));
        }
        match cutlass_probe::probe(&self.file(path)).map_err(|error| error.to_string())? {
            cutlass_probe::Probed::Video {
                meta,
                width,
                height,
                duration,
                has_audio,
            } => {
                let mut streams = vec!["video".to_owned()];
                if has_audio {
                    streams.push("audio".to_owned());
                }
                Ok(MediaInfo {
                    kind: meta.as_str().to_owned(),
                    duration_us: duration,
                    width,
                    height,
                    streams,
                    animations: Vec::new(),
                })
            }
            cutlass_probe::Probed::Model {
                width,
                height,
                duration,
                animations,
            } => Ok(MediaInfo {
                kind: cutlass_model::MaterialVideo::MODEL.to_owned(),
                duration_us: duration,
                width,
                height,
                streams: Vec::new(),
                animations: animations
                    .into_iter()
                    .map(|animation| (animation.name, animation.duration))
                    .collect(),
            }),
            cutlass_probe::Probed::Audio { duration } => Ok(MediaInfo {
                kind: cutlass_model::MetaType::Music.as_str().to_owned(),
                duration_us: duration,
                width: 0,
                height: 0,
                streams: vec!["audio".to_owned()],
                animations: Vec::new(),
            }),
        }
    }

    fn keep_model(&mut self, path: &str, dry_run: bool) -> Result<KeptModel, String> {
        let project = self.project.as_deref().ok_or("no project is open")?;
        crate::shell::keep_model(project, Path::new(path), dry_run)
            .map_err(|error| error.to_string())
    }

    /// From the list kept of each model read, so that a file the preview has
    /// is not read again on the thread that draws the window.
    fn animations(&mut self, path: &str) -> Result<Vec<(String, i64)>, String> {
        let motions = cutlass_eval::read_model_motions(&self.file(path))?;
        let listed = |motion: &cutlass_eval::ModelMotion| {
            let length = (motion.seconds * 1_000_000.0).round() as i64;
            (motion.name.clone(), length)
        };
        Ok(motions.iter().map(listed).collect())
    }

    fn let_go(&mut self, stored: &str) {
        if let Some(project) = &self.project {
            let _ = std::fs::remove_file(project.join(stored));
        }
    }
}

/// The effects, filters, transitions and animations Cutlass ships.
pub(crate) struct Bundled;

impl Catalog for Bundled {
    fn search(&mut self, query: &str) -> Result<Vec<String>, String> {
        Ok(cutlass_editor::catalog_search(query))
    }
}

/// Every package ships in the app, so one is ready when Cutlass has it,
/// and there is nothing to fetch when it does not.
impl Packages for Bundled {
    fn ensure(&mut self, package_id: &str) -> Result<(), String> {
        if cutlass_editor::is_bundled(package_id) {
            Ok(())
        } else {
            Err(format!(
                "Cutlass has no package `{package_id}`; every package ships in the app, \
                 and catalog.search lists their ids"
            ))
        }
    }
}

/// No one is here to allow anything.
struct Refuse;

impl Approver for Refuse {
    fn decide(&mut self, action: &ApprovalAction) -> bool {
        cutlass_logger::info!(
            "mcp: refused {}, as no one can allow it here",
            action.name()
        );
        false
    }
}

#[cfg(test)]
mod model_tests;

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::serve;

    struct Project(std::path::PathBuf);

    impl Project {
        fn new(name: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("cutlass-mcp-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            let mut draft = cutlass_model::Draft::empty("draft");
            draft.tracks[0].id = cutlass_model::TrackId::new("main");
            cutlass_store::Folder::new(draft).save(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Project {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn lines(messages: &[Value]) -> String {
        messages
            .iter()
            .map(|message| format!("{message}\n"))
            .collect()
    }

    #[test]
    fn a_quiet_client_does_not_keep_what_is_unused_in_memory() {
        use std::time::Duration;

        use super::{Event, next_event};

        let (send, waiting) = std::sync::mpsc::channel();
        // Two waits pass with no call from the client; at the second what
        // was held is let go, and then the loop waits for as long as it takes.
        let mut looks = 0;
        let mut late = Some(send);
        let event = next_event(&waiting, || {
            looks += 1;
            if looks < 3 {
                return Some(Duration::from_millis(5));
            }
            if let Some(send) = late.take() {
                let _ = send.send(Event::Stopped);
            }
            None
        });
        assert!(matches!(event, Some(Event::Stopped)));
        assert_eq!(looks, 3);
        assert!(next_event(&waiting, || None).is_none(), "no one is left");
        assert!(next_event(&waiting, || Some(Duration::from_secs(60))).is_none());
    }

    #[test]
    fn mcp_title_presets_retime_the_keys_and_change_only_the_new_words() {
        let project = Project::new("saved-titles");
        let (lines, heard, host) = typed_host_with(&project.0, &project.0.join("settings.json"));
        let mut next = 0;
        let mut ask = |name: &str, args: Value, error: bool| {
            next += 1;
            lines.send(call_line(next, name, args)).unwrap();
            let answer = heard.answer(next, || {});
            assert_eq!(answer["result"]["isError"], error, "{answer}");
            said(&answer)
        };
        let opened = revision_of(&ask("draft_query", json!({"input":"project"}), false));
        let rev = revision_of(&ask(
            "draft_apply",
            json!({
                "expected_revision":opened,"requests":[
                    {"op":"add_text","track_id":"words","segment_id":"intro","material_id":"txt",
                     "start":0,"duration":2000000,"content":"Motion","face":"Arial.ttf"},
                    {"op":"key_values","segment_id":"intro","offset":0,"values":[["KFTypePositionX",0],["KFTypePositionY",0]]},
                    {"op":"key_values","segment_id":"intro","offset":1000000,"values":[["KFTypePositionX",0.1],["KFTypePositionY",0.2]]},
                    {"op":"set_keyframe_graph","segment_id":"intro","offset":1000000,"graph":"Ease In"}
                ]
            }),
            false,
        ));
        let before = ask("draft_query", json!({"input":"segment intro"}), false);
        let mut save = json!({"action":"save","folder":"Openers","name":"Slide","segment_id":"intro","expected_revision":opened});
        ask("title_preset", save.clone(), true);
        save["expected_revision"] = json!(rev);
        ask("title_preset", save.clone(), false);
        ask("title_preset", save.clone(), true);
        save["folder"] = json!("..");
        ask("title_preset", save, true);
        let files = ask("title_preset", json!({"action":"list"}), false);
        assert_eq!(
            serde_json::from_str::<Value>(&files).unwrap(),
            json!([{"folder":"Openers","name":"Slide"}])
        );
        let mut change = json!({"action":"insert","expected_revision":rev,"folder":"Openers","name":"Slide","start":3000000,"duration":1000000,"content":"New words","dry_run":true});
        ask("title_preset", change.clone(), false);
        assert_eq!(
            revision_of(&ask("draft_query", json!({"input":"project"}), false)),
            rev
        );
        change["dry_run"] = json!(false);
        let committed = ask("title_preset", change, false);
        assert_eq!(revision_of(&committed), rev + 1);
        let id = committed
            .split_once("segment_id=")
            .unwrap()
            .1
            .split_whitespace()
            .next()
            .unwrap();
        let copy = ask(
            "draft_query",
            json!({"input":format!("segment {id}")}),
            false,
        );
        assert!(copy.contains("start=3000000 duration=1000000"), "{copy}");
        assert!(copy.contains(r#""time_offset":500000"#), "{copy}");
        let material = copy
            .split_once("material=")
            .unwrap()
            .1
            .split_whitespace()
            .next()
            .unwrap();
        let words = ask(
            "draft_query",
            json!({"input":format!("material {material}")}),
            false,
        );
        assert!(words.contains("New words"), "{words}");
        ask("draft_undo", json!({"input":(rev+1).to_string()}), false);
        let after = ask("draft_query", json!({"input":"segment intro"}), false);
        assert_eq!(
            after.split_once(' ').unwrap().1,
            before.split_once(' ').unwrap().1
        );
        let full = ask("draft_query", json!({"input":"full"}), false);
        assert_eq!(full.matches("segment=").count(), 1);
        drop(lines);
        host.join().unwrap().unwrap();
    }

    #[test]
    fn a_camera_over_mcp_keeps_the_backdrop_filling_the_frame() {
        let project = Project::new("camera-cover");
        // A backdrop filling the frame, a card over it.
        let mut draft = cutlass_model::Draft::empty("draft");
        draft.tracks[0].id = cutlass_model::TrackId::new("main");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        let mut video = cutlass_model::MaterialVideo::new("wide");
        video.path = "clip.mp4".to_owned();
        (video.width, video.height) = (1920, 1080);
        draft.materials.videos.push(video);
        let clip = |id: &str| {
            let mut segment = cutlass_model::Segment::new(
                id,
                "wide",
                cutlass_model::TimeRange::new(0, 4_000_000),
            );
            segment.source_range = Some(cutlass_model::TimeRange::new(0, 4_000_000));
            segment
        };
        draft.tracks[0].segments.push(clip("back"));
        let mut over = cutlass_model::Track::main("over");
        over.flag = cutlass_model::TrackFlag::SubVideo;
        let mut card = clip("card");
        card.uniform_scale.value = 0.4;
        card.clip.scale.x = 0.4;
        card.clip.scale.y = 0.4;
        over.segments.push(card);
        draft.tracks.insert(0, over);
        cutlass_store::Folder::new(draft).save(&project.0).unwrap();
        // Push In spreads the scene; Orbit Right, picked in the same
        // combo, would show the backdrop's edges.
        let (client, heard, host) = typed_host(&project.0);
        client
            .send(
                format!(
                    "{}\n",
                    json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})
                )
                .into_bytes(),
            )
            .unwrap();
        heard.answer(1, || {});
        let opened_at = read_revision(&client, &heard, 2, || {});
        // Push In spreads the scene; Orbit Right, picked in the same
        // combo, would show the backdrop's edges.
        let combo = json!({
            "expected_revision": opened_at,
            "requests": [{
                "op": "add_camera",
                "track_id": "cam",
                "segment_id": "camera",
                "material_id": "camera-1",
                "start": 0,
                "duration": 4_000_000,
                "lens": 50.0,
                "preset": "cutlass-camera-push-in",
            }, {
                "op": "set_camera_preset",
                "segment_id": "camera",
                "preset": "cutlass-camera-orbit-right",
            }],
        });
        client.send(call_line(3, "draft_apply", combo)).unwrap();
        // The growth rides in the combo's own undo step.
        let answer = heard.answer(3, || {});
        assert_eq!(
            said(&answer),
            format!("revision={} committed=true", opened_at + 2),
            "{answer}"
        );
        drop(client);
        host.join().unwrap().unwrap();
        let opened = cutlass_store::open(&project.0).unwrap();
        let back = opened
            .folder
            .draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id.as_str() == "back")
            .unwrap()
            .uniform_scale
            .value;
        // Spread alone makes it this much larger; the orbit needs more.
        let spread = 1.0 + 0.4 / cutlass_model::CAMERA_REACH;
        assert!(back > spread * 1.01, "{spread} {back}");
    }

    #[test]
    fn a_client_looks_at_a_frame_with_no_window() {
        let project = Project::new("look");
        let input = lines(&[
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call",
                "params":{"name":"player_look","arguments":{}}}),
            json!({"jsonrpc":"2.0","id":3,"method":"tools/call",
                "params":{"name":"player_look","arguments":{"input":"1"}}}),
            json!({"jsonrpc":"2.0","id":4,"method":"tools/call",
                "params":{"name":"player_look","arguments":{"input":"size=720"}}}),
            json!({"jsonrpc":"2.0","id":5,"method":"tools/call",
                "params":{"name":"player_look","arguments":{"input":"0 size=canvas"}}}),
        ]);
        let mut output = Vec::new();
        serve(
            Some(&project.0),
            std::io::Cursor::new(input.into_bytes()),
            &mut output,
        )
        .unwrap();
        let answers: Vec<Value> = String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        // The frame at the playhead: its words, then the picture.
        let looked = &answers[1]["result"];
        assert_eq!(looked["isError"], false, "{looked}");
        assert_eq!(
            looked["content"][0]["text"],
            "frame at 0, 853x480: the picture is with this result"
        );
        assert_eq!(looked["content"][1]["type"], "image");
        assert_eq!(looked["content"][1]["mimeType"], "image/jpeg");
        assert!(
            looked["content"][1]["data"]
                .as_str()
                .unwrap()
                .starts_with("/9j/")
        );
        // The project is empty, so a time past its end is refused.
        let late = &answers[2]["result"];
        assert_eq!(late["isError"], true);
        assert_eq!(late["content"].as_array().unwrap().len(), 1);
        // A size asks for a larger picture, up to the 1920x1080 canvas.
        for (index, said) in [
            (3, "frame at 0, 1280x720: the picture is with this result"),
            (4, "frame at 0, 1920x1080: the picture is with this result"),
        ] {
            let result = &answers[index]["result"];
            assert_eq!(result["isError"], false, "{result}");
            assert_eq!(result["content"][0]["text"], said);
            assert_eq!(result["content"][1]["mimeType"], "image/jpeg");
        }
    }

    #[test]
    fn a_client_reads_edits_and_the_edit_is_saved() {
        let project = Project::new("edit");
        let (client, heard, host) = typed_host(&project.0);
        let line = |message: Value| format!("{message}\n").into_bytes();
        client
            .send(line(
                json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
            ))
            .unwrap();
        client
            .send(line(
                json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
            ))
            .unwrap();
        client
            .send(line(json!({"jsonrpc":"2.0","id":2,"method":"tools/list"})))
            .unwrap();
        assert_eq!(
            heard.answer(1, || {})["result"]["serverInfo"]["name"],
            "cutlass"
        );
        assert!(
            heard.answer(2, || {})["result"]["tools"]
                .as_array()
                .unwrap()
                .len()
                > 10
        );
        // The client reads the revision, then sends it with its write.
        let opened_at = read_revision(&client, &heard, 3, || {});
        let place = json!({
            "expected_revision": opened_at,
            "requests": [{
                "op": "import",
                "medium": {"video": {"id": "media", "type": "video", "duration": 1_000_000}},
            }, {
                "op": "place",
                "track_id": "main",
                "segment": serde_json::to_value(cutlass_model::Segment::new(
                    "a",
                    "media",
                    cutlass_model::TimeRange::new(0, 1_000_000),
                ))
                .unwrap(),
            }],
        });
        client.send(call_line(4, "draft_apply", place)).unwrap();
        assert_eq!(
            said(&heard.answer(4, || {})),
            format!("revision={} committed=true", opened_at + 1)
        );
        client.send(call_line(5, "player_play", json!({}))).unwrap();
        assert_eq!(heard.answer(5, || {})["result"]["isError"], true);
        // A notification is not answered: five messages got an answer.
        let answered = String::from_utf8(heard.0.lock().unwrap().clone())
            .unwrap()
            .lines()
            .count();
        assert_eq!(answered, 5);
        drop(client);
        host.join().unwrap().unwrap();
        let opened = cutlass_store::open(&project.0).unwrap();
        assert_eq!(opened.folder.draft.tracks[0].segments.len(), 1);
        // The lock was let go when stdin closed.
        assert!(cutlass_store::hold(&project.0).is_ok());
    }

    #[test]
    fn an_edit_is_undone_after_the_project_is_opened_again() {
        let project = Project::new("undo-reopen");
        let (client, heard, host) = typed_host(&project.0);
        let opened_at = read_revision(&client, &heard, 1, || {});
        let red = json!({
            "expected_revision": opened_at,
            "requests": [{
                "op": "add_color", "track_id": "tint", "segment_id": "red",
                "material_id": "red-colour", "start": 0, "duration": 1_000_000,
                "color": "#FF0000",
            }],
        });
        client.send(call_line(2, "draft_apply", red)).unwrap();
        assert_eq!(
            said(&heard.answer(2, || {})),
            format!("revision={} committed=true", opened_at + 1)
        );
        drop(client);
        host.join().unwrap().unwrap();
        let clips = || {
            cutlass_store::open(&project.0)
                .unwrap()
                .folder
                .draft
                .tracks
                .iter()
                .map(|track| track.segments.len())
                .sum::<usize>()
        };
        assert_eq!(clips(), 1);

        // Another client opens the project and takes the edit back.
        let (client, heard, host) = typed_host(&project.0);
        let reopened_at = read_revision(&client, &heard, 1, || {});
        client
            .send(call_line(
                2,
                "draft_undo",
                json!({"input": reopened_at.to_string()}),
            ))
            .unwrap();
        let undone = heard.answer(2, || {});
        assert_eq!(undone["result"]["isError"], false, "{undone}");
        drop(client);
        host.join().unwrap().unwrap();
        assert_eq!(clips(), 0);

        // And a third puts it back.
        let (client, heard, host) = typed_host(&project.0);
        let again = read_revision(&client, &heard, 1, || {});
        client
            .send(call_line(
                2,
                "draft_redo",
                json!({"input": again.to_string()}),
            ))
            .unwrap();
        let redone = heard.answer(2, || {});
        assert_eq!(redone["result"]["isError"], false, "{redone}");
        drop(client);
        host.join().unwrap().unwrap();
        assert_eq!(clips(), 1);
    }

    #[test]
    fn the_probe_finds_the_sound_of_a_file_the_project_keeps() {
        use cutlass_agent::Media;
        let fixtures = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/containers/mpegts/tests/fixtures");
        let mut probe = super::Probe {
            project: Some(fixtures.clone()),
        };
        assert_eq!(probe.has_sound("h264_aac.ts"), Some(true));
        let whole = fixtures.join("h264_aac.ts");
        assert_eq!(probe.has_sound(whole.to_str().unwrap()), Some(true));
        assert_eq!(probe.has_sound("gone.ts"), None);
        assert_eq!(probe.has_sound("../fixtures/h264_aac.ts"), None);
        assert_eq!(super::Probe::default().has_sound("h264_aac.ts"), None);
    }

    #[test]
    fn the_probe_names_the_import_type_and_a_movies_sound() {
        use cutlass_agent::Media;
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../crates");
        let movie = root.join("containers/mpegts/tests/fixtures/h264_aac.ts");
        let info = super::Probe::default()
            .probe(movie.to_str().unwrap())
            .unwrap();
        assert_eq!(info.kind, "video");
        assert_eq!(info.streams, ["video", "audio"]);
        let still = root.join("engine/fixtures/pattern.png");
        let info = super::Probe::default()
            .probe(still.to_str().unwrap())
            .unwrap();
        assert_eq!(info.kind, "image");
        assert_eq!(info.streams, ["video"]);
        let photo = root.join("engine/fixtures/pattern.jpg");
        assert_eq!(
            super::Probe::default()
                .probe(photo.to_str().unwrap())
                .unwrap()
                .kind,
            "photo"
        );
        assert!(super::Probe::default().probe("/no/such/file.mp4").is_err());
        let home = super::Probe::default().probe("~/Movies/a.mp4").unwrap_err();
        assert!(home.contains("full path"), "{home}");
    }

    fn answers(output: Vec<u8>) -> Vec<Value> {
        String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    /// `voice_start` says the words into a WAV in the project before it
    /// answers, and `voice_poll` names its full path and length, ready
    /// for an import. Skipped without the voice model beside the checkout.
    #[test]
    fn with_no_window_voice_start_writes_speech_into_the_project() {
        use cutlass_agent::Media;
        let model = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files")
            .join(cutlass_voice::catalog::FOLDER);
        if !cutlass_voice::catalog::present(&model) {
            return;
        }
        let project = Project::new("voice");
        let call = |id: i64, name: &str, arguments: Value| {
            json!({"jsonrpc":"2.0","id":id,"method":"tools/call",
                "params":{"name":name,"arguments":arguments}})
        };
        let input = lines(&[
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
            call(
                2,
                "voice_start",
                json!({"input": "voice=bm_george Hello from Cutlass."}),
            ),
            call(3, "voice_poll", json!({"input": "voice-1"})),
            call(4, "voice_start", json!({"input": "voice=nobody Hi."})),
        ]);
        let mut output = Vec::new();
        serve(
            Some(&project.0),
            std::io::Cursor::new(input.into_bytes()),
            &mut output,
        )
        .unwrap();
        let answers = answers(output);
        let text = |at: usize| {
            answers[at]["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .to_owned()
        };
        assert_eq!(text(1), "job=voice-1");
        let made = text(2);
        let path = made
            .strip_prefix("path=")
            .and_then(|rest| rest.split(" duration_us=").next())
            .unwrap();
        assert!(
            path.ends_with(".wav") && path.contains("Resources"),
            "{made}"
        );
        let info = super::Probe::default().probe(path).unwrap();
        assert_eq!(info.kind, "music");
        assert!(
            made.ends_with(&format!("duration_us={}", info.duration_us)),
            "{made}"
        );
        assert!((500_000..4_000_000).contains(&info.duration_us), "{made}");
        assert_eq!(answers[3]["result"]["isError"], true);
        assert!(text(3).contains("bm_george"), "{}", text(3));
    }

    #[test]
    fn with_no_window_seek_and_export_write_files() {
        let project = Project::new("export");
        // A fifth of a second of blue, 64 by 32.
        let mut draft = cutlass_model::Draft::empty("draft");
        draft.canvas_config.width = 64;
        draft.canvas_config.height = 32;
        draft
            .materials
            .material_colors
            .push(cutlass_model::MaterialColorConfig {
                id: "color".into(),
                is_color_clip: true,
                solid_color: "0xFF336699".to_owned(),
                ..cutlass_model::MaterialColorConfig::default()
            });
        draft.tracks[0].segments.push(cutlass_model::Segment::new(
            "blue",
            "color",
            cutlass_model::TimeRange::new(0, 200_000),
        ));
        draft.duration = cutlass_model::Micros(200_000);
        cutlass_store::Folder::new(draft).save(&project.0).unwrap();
        let still = project.0.join("still.png");
        let movie = project.0.join("cut.mp4");
        let call = |id: i64, name: &str, arguments: Value| {
            json!({"jsonrpc":"2.0","id":id,"method":"tools/call",
                "params":{"name":name,"arguments":arguments}})
        };
        let input = lines(&[
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
            call(2, "player_seek", json!({"input": "100000"})),
            call(
                3,
                "export_start",
                json!({"input": format!("new {}", still.display())}),
            ),
            call(
                4,
                "export_start",
                json!({"input": format!("new {}", movie.display())}),
            ),
            call(
                5,
                "export_start",
                json!({"input": format!("new {}", movie.display())}),
            ),
            call(6, "player_play", json!({})),
            call(7, "catalog_search", json!({"input": "dissolve"})),
            call(8, "speech_start", json!({"input": "0 100000"})),
            call(9, "export_poll", json!({"input": "export-2"})),
            call(
                10,
                "export_start",
                json!({"input": format!("new {}", project.0.join("frame.jpg").display())}),
            ),
        ]);
        let mut output = Vec::new();
        serve(
            Some(&project.0),
            std::io::Cursor::new(input.into_bytes()),
            &mut output,
        )
        .unwrap();
        let answers = answers(output);
        let text = |at: usize| {
            answers[at]["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .to_owned()
        };
        assert_eq!(answers.len(), 10);
        // The export answered when it was written, and a poll says so again.
        assert!(
            text(2).starts_with("job=export-1 finished: wrote "),
            "{}",
            text(2)
        );
        assert!(text(8).starts_with("finished: wrote "), "{}", text(8));
        assert!(text(8).contains("cut.mp4"), "{}", text(8));
        // A .jpg would be a movie under a photo's name: refused.
        assert_eq!(answers[9]["result"]["isError"], true, "{}", text(9));
        assert!(!project.0.join("frame.jpg").exists());
        // A color clip has no sound to hear.
        assert!(text(7).contains("nothing with sound"), "{}", text(7));
        assert!(text(6).contains("transition cutlass-"), "{}", text(6));
        assert_eq!(answers[1]["result"]["isError"], false, "{}", text(1));
        assert!(text(2).contains("still.png"), "{}", text(2));
        assert_eq!(&std::fs::read(&still).unwrap()[1..4], b"PNG");
        assert!(text(3).contains("cut.mp4"), "{}", text(3));
        assert_eq!(&std::fs::read(&movie).unwrap()[4..8], b"ftyp");
        // An existing file needs an allow no one can give here.
        assert_eq!(answers[4]["result"]["isError"], true, "{}", text(4));
        assert_eq!(answers[5]["result"]["isError"], true);
        assert!(text(5).contains("no screen"), "{}", text(5));
    }

    /// The width and height a movie or PNG file holds.
    fn file_size(path: &std::path::Path) -> (i32, i32) {
        let bytes = std::fs::read(path).unwrap();
        if bytes[1..4] == *b"PNG" {
            let edge = |at: usize| {
                i32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
            };
            return (edge(16), edge(20));
        }
        match cutlass_probe::probe(path).unwrap() {
            cutlass_probe::Probed::Video { width, height, .. } => (width, height),
            other => panic!("not a movie: {other:?}"),
        }
    }

    /// v14 and v16 of the film remakes: a 1272 by 720 canvas came out
    /// 1908 by 1080. Left to itself an export keeps the canvas's size, and
    /// a size asked for is the short side.
    #[test]
    fn an_mcp_export_keeps_the_canvas_size_unless_another_is_asked() {
        let project = Project::new("export-size");
        let mut draft = cutlass_model::Draft::empty("draft");
        draft.canvas_config.width = 1272;
        draft.canvas_config.height = 720;
        draft
            .materials
            .material_colors
            .push(cutlass_model::MaterialColorConfig {
                id: "color".into(),
                is_color_clip: true,
                solid_color: "0xFF336699".to_owned(),
                ..cutlass_model::MaterialColorConfig::default()
            });
        draft.tracks[0].segments.push(cutlass_model::Segment::new(
            "blue",
            "color",
            cutlass_model::TimeRange::new(0, 66_000),
        ));
        draft.duration = cutlass_model::Micros(66_000);
        cutlass_store::Folder::new(draft).save(&project.0).unwrap();
        let files = [
            ("canvas.mp4", ""),
            ("small.mp4", " size=480"),
            ("canvas.png", ""),
            ("small.png", " size=480"),
            ("refused.mp4", " size=1000"),
        ];
        let mut calls = vec![json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})];
        for (at, (name, size)) in files.iter().enumerate() {
            calls.push(json!({"jsonrpc":"2.0","id":at + 2,"method":"tools/call",
                "params":{"name":"export_start","arguments":{
                    "input": format!("new {}{size}", project.0.join(name).display())}}}));
        }
        let mut output = Vec::new();
        serve(
            Some(&project.0),
            std::io::Cursor::new(lines(&calls).into_bytes()),
            &mut output,
        )
        .unwrap();
        let answers = answers(output);
        for (at, (name, _)) in files.iter().enumerate().take(4) {
            assert_eq!(answers[at + 1]["result"]["isError"], false, "{name}");
        }
        assert_eq!(file_size(&project.0.join("canvas.mp4")), (1272, 720));
        assert_eq!(file_size(&project.0.join("small.mp4")), (848, 480));
        assert_eq!(file_size(&project.0.join("canvas.png")), (1272, 720));
        assert_eq!(file_size(&project.0.join("small.png")), (848, 480));
        // A size that is not a step is refused before anything is written.
        assert_eq!(answers[5]["result"]["isError"], true);
        assert!(!project.0.join("refused.mp4").exists());
    }

    /// With no window there is no preview to say it on: the picture and the
    /// film were empty and the answers said all was well.
    #[test]
    fn a_picture_and_a_film_without_their_3d_model_say_so_and_why() {
        if cutlass_render::Renderer::for_test()
            .expect("a GPU is required")
            .is_none()
        {
            eprintln!("skipped: no GPU");
            return;
        }
        let whole = cutlass_glb::testing::triangle().bytes();
        for (name, file, why) in [
            ("gone", None, Some("the file is missing")),
            ("junk", Some(&b"glTFjunk"[..]), Some("glTF 2.0")),
            ("whole", Some(&whole[..]), None),
        ] {
            let project = Project::new(&format!("model-{name}"));
            let mut draft = cutlass_model::Draft::empty("draft");
            draft.canvas_config.width = 64;
            draft.canvas_config.height = 64;
            draft.materials.videos.push(cutlass_model::MaterialVideo {
                kind: cutlass_model::MaterialVideo::MODEL.to_owned(),
                path: "car.glb".to_owned(),
                width: 64,
                height: 64,
                ..cutlass_model::MaterialVideo::new("car")
            });
            let range = cutlass_model::TimeRange::new(0, 66_000);
            let mut clip = cutlass_model::Segment::new("robot", "car", range.clone());
            clip.source_range = Some(range);
            draft.tracks[0].segments.push(clip);
            draft.duration = cutlass_model::Micros(66_000);
            cutlass_store::Folder::new(draft).save(&project.0).unwrap();
            if let Some(bytes) = file {
                std::fs::write(project.0.join("car.glb"), bytes).unwrap();
            }
            let film = |name: &str| format!("new {}", project.0.join(name).display());
            let asks = [
                ("player_look", "0".to_owned()),
                ("export_start", film("still.png")),
                ("export_start", film("film.mp4")),
            ];
            let mut calls = vec![json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})];
            for (at, (tool, input)) in asks.iter().enumerate() {
                calls.push(json!({"jsonrpc":"2.0","id":at + 2,"method":"tools/call",
                    "params":{"name":tool,"arguments":{"input": input}}}));
            }
            let mut output = Vec::new();
            serve(
                Some(&project.0),
                std::io::Cursor::new(lines(&calls).into_bytes()),
                &mut output,
            )
            .unwrap();
            for (answer, (tool, input)) in answers(output)[1..].iter().zip(&asks) {
                assert_eq!(answer["result"]["isError"], false, "{tool} {input}");
                let said = answer["result"]["content"].to_string();
                let named = said.contains("car.glb is not shown in robot (");
                assert_eq!(named, why.is_some(), "{name}, {tool} {input}: {said}");
                assert!(why.is_none_or(|why| said.contains(why)), "{name}: {said}");
            }
        }
    }

    /// 16:9 at 480 is 853 across, an odd edge H.264 cannot code: the
    /// export writes 852 rather than being refused.
    #[test]
    fn a_wide_project_exports_at_480() {
        let project = Project::new("export-480");
        let mut draft = cutlass_model::Draft::empty("draft");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        let color = cutlass_model::MaterialColorConfig {
            id: "color".into(),
            is_color_clip: true,
            solid_color: "0xFF336699".to_owned(),
            ..cutlass_model::MaterialColorConfig::default()
        };
        draft.materials.material_colors.push(color);
        let range = cutlass_model::TimeRange::new(0, 66_000);
        draft.tracks[0]
            .segments
            .push(cutlass_model::Segment::new("blue", "color", range));
        draft.duration = cutlass_model::Micros(66_000);
        cutlass_store::Folder::new(draft).save(&project.0).unwrap();
        let movie = project.0.join("small.mp4");
        let input = lines(&[
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call",
                "params":{"name":"export_start","arguments":{
                    "input": format!("new {} size=480", movie.display())}}}),
        ]);
        let mut output = Vec::new();
        serve(
            Some(&project.0),
            std::io::Cursor::new(input.into_bytes()),
            &mut output,
        )
        .unwrap();
        let answers = answers(output);
        assert_eq!(answers[1]["result"]["isError"], false, "{}", answers[1]);
        assert_eq!(file_size(&movie), (852, 480));
    }

    /// A one-second 1 kHz sine at full scale, 48 kHz mono 16-bit.
    fn write_sine(path: &std::path::Path) {
        let rate = 48_000_u32;
        let mut payload = Vec::new();
        for frame in 0..rate {
            let phase = std::f64::consts::TAU * 1_000.0 * f64::from(frame) / f64::from(rate);
            let sample = (phase.sin() * 32_767.0).round() as i16;
            payload.extend_from_slice(&sample.to_le_bytes());
        }
        let data = u32::try_from(payload.len()).unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&rate.to_le_bytes());
        bytes.extend_from_slice(&(rate * 2).to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data.to_le_bytes());
        bytes.extend_from_slice(&payload);
        std::fs::write(path, bytes).unwrap();
    }

    /// The first number after `after` that is followed by `unit`.
    fn reading(text: &str, after: &str, unit: &str) -> f64 {
        let rest = &text[text.find(after).unwrap() + after.len()..];
        let end = rest.find(unit).unwrap();
        let number = rest[..end].trim_end().rsplit(' ').next().unwrap();
        number.parse().unwrap()
    }

    /// v24 and ten more of the film remakes: a hot mix came out of a movie
    /// export clipped. The loudness reading names the mix as it sums and
    /// as the export masters it: under the -1 dBTP ceiling by default, at
    /// a loudness target when one is asked, and as it sums with both off.
    #[test]
    fn the_loudness_reading_names_the_mix_raw_and_mastered() {
        let project = Project::new("export-loudness");
        write_sine(&project.0.join("hot.wav"));
        let mut draft = cutlass_model::Draft::empty("draft");
        draft.duration = cutlass_model::Micros(1_000_000);
        draft.materials.audios.push(cutlass_model::MaterialAudio {
            id: cutlass_model::MaterialId::new("hot"),
            path: "hot.wav".to_owned(),
            duration: cutlass_model::Micros(1_000_000),
            ..cutlass_model::MaterialAudio::default()
        });
        let mut track = cutlass_model::Track::main("audio");
        track.kind = cutlass_model::TrackType::Audio;
        let mut segment =
            cutlass_model::Segment::new("clip", "hot", cutlass_model::TimeRange::new(0, 1_000_000));
        // Twice full scale: 6 dB over.
        segment.volume = 2.0;
        segment.source_range = Some(cutlass_model::TimeRange::new(0, 1_000_000));
        track.segments.push(segment);
        draft.tracks.push(track);
        cutlass_store::Folder::new(draft).save(&project.0).unwrap();
        let asks = [
            "loudness",
            "loudness lufs=-14",
            "loudness lufs=-6 ceiling=off",
            "loudness ceiling=off",
            "loudness lufs=-2",
        ];
        let mut calls = vec![json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})];
        for (at, input) in asks.iter().enumerate() {
            calls.push(json!({"jsonrpc":"2.0","id":at + 2,"method":"tools/call",
                "params":{"name":"export_start","arguments":{"input": input}}}));
        }
        let mut output = Vec::new();
        serve(
            Some(&project.0),
            std::io::Cursor::new(lines(&calls).into_bytes()),
            &mut output,
        )
        .unwrap();
        let answers = answers(output);
        let text = |at: usize| {
            assert_eq!(answers[at + 1]["result"]["isError"], false, "{}", asks[at]);
            answers[at + 1]["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .to_owned()
        };
        // By default: the mix sums about 6 dB over, and the export holds
        // it under -1 dBTP.
        let default = text(0);
        let raw_peak = reading(&default, "As it sums:", "dBTP");
        assert!(raw_peak > 5.5, "{default}");
        assert!(
            default.contains("limiter at -1.0 dBTP, set 1.5 dB under it"),
            "{default}"
        );
        let mastered = &default[default.find("As the export masters it").unwrap()..];
        assert!(reading(mastered, "true peak", "dBTP") <= -1.0, "{default}");
        assert!(mastered.contains("no samples past full scale"), "{default}");
        // A target: one gain to -14 LUFS, within a few tenths.
        let target = text(1);
        let mastered = &target[target.find("As the export masters it").unwrap()..];
        let integrated = reading(mastered, "integrated", "LUFS");
        assert!((integrated + 14.0).abs() <= 0.3, "{target}");
        assert!(mastered.contains("to -14.0 LUFS"), "{target}");
        assert!(reading(mastered, "true peak", "dBTP") <= -1.0, "{target}");
        // A target with the limiter off: the gain alone, peaks and all.
        let off = text(2);
        assert!(off.contains("then the limiter off"), "{off}");
        let mastered = &off[off.find("As the export masters it").unwrap()..];
        let gain = reading(mastered, "(", "dB to");
        assert!(
            (reading(mastered, "integrated", "LUFS") + 6.0).abs() <= 0.3,
            "{off}"
        );
        let peak = reading(mastered, "true peak", "dBTP");
        assert!((peak - (raw_peak + gain)).abs() <= 0.15, "{off}");
        // With both off the export carries the mix as it sums: one reading.
        let bare = text(3);
        assert!(bare.contains("the limiter off carries it"), "{bare}");
        assert!(!bare.contains("As the export masters it"), "{bare}");
        // A target out of range is refused.
        assert_eq!(answers[5]["result"]["isError"], true);
    }

    /// A grey frame with a vignette clip over it, exported by a host with
    /// no window: with a GPU the corners of the still and of the movie are
    /// darker than the middle, and without one the answers name the clip.
    #[test]
    fn with_no_window_an_export_shows_an_effect_clip_or_names_it() {
        let gpu = cutlass_render::Renderer::for_test()
            .expect("a GPU is required")
            .is_some();
        let project = Project::new("effect");
        cutlass_store::Folder::new(crate::shell::vignette_draft())
            .save(&project.0)
            .unwrap();
        let still = project.0.join("still.png");
        let movie = project.0.join("cut.mp4");
        let call = |id: i64, path: &std::path::Path| {
            json!({"jsonrpc":"2.0","id":id,"method":"tools/call",
                "params":{"name":"export_start",
                    "arguments":{"input": format!("new {}", path.display())}}})
        };
        let input = lines(&[
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
            call(2, &still),
            call(3, &movie),
        ]);
        let mut output = Vec::new();
        serve(
            Some(&project.0),
            std::io::Cursor::new(input.into_bytes()),
            &mut output,
        )
        .unwrap();
        let answers = answers(output);
        let text = |at: usize| {
            answers[at]["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .to_owned()
        };
        assert_eq!(answers.len(), 3);
        assert!(still.is_file(), "{}", text(1));
        assert!(movie.is_file(), "{}", text(2));
        if !gpu {
            eprintln!("no GPU: the answers name the clip");
            for (at, path) in [(1, &still), (2, &movie)] {
                let named = format!(
                    "wrote {}, but 1 effect clip is not in the picture (fx): no GPU device",
                    path.display()
                );
                assert!(text(at).contains(&named), "{}", text(at));
            }
            return;
        }
        assert_eq!(
            text(1),
            format!("job=export-1 finished: wrote {}", still.display())
        );
        assert_eq!(
            text(2),
            format!("job=export-2 finished: wrote {}", movie.display())
        );
        let (middle, corner) = crate::shell::still_middle_and_corner(&still);
        assert!(corner + 40 < middle, "corner {corner}, middle {middle}");
        let (middle, corner) = crate::shell::movie_middle_and_corner(&movie);
        assert!(corner + 40 < middle, "corner {corner}, middle {middle}");
    }

    #[test]
    fn with_no_gpu_the_export_answer_names_the_effect_clips_left_out() {
        use cutlass_agent::Export;
        let project = Project::new("no-gpu");
        cutlass_store::Folder::new(crate::shell::vignette_draft())
            .save(&project.0)
            .unwrap();
        let (decoders, encoders) = crate::register_codecs();
        let mut shell =
            crate::shell::Shell::new(decoders, encoders, cutlass_settings::Settings::default());
        shell.open_folder(&project.0).unwrap();
        shell.draw_exports_offscreen(crate::shell::absent);
        let mut host = super::Headless(std::rc::Rc::new(std::cell::RefCell::new(shell)));
        let ask = |path: &std::path::Path| cutlass_agent::ExportAsk {
            path: path.to_str().unwrap().to_owned(),
            ..cutlass_agent::ExportAsk::default()
        };
        for name in ["still.png", "cut.mp4"] {
            let path = project.0.join(name);
            let id = Export::start(&mut host, &ask(&path)).unwrap();
            assert!(path.is_file());
            // The answer when it was written, and each poll after, say so.
            assert_eq!(
                Export::poll(&mut host, &id).unwrap().unwrap(),
                format!(
                    "wrote {}, but 1 effect clip is not in the picture (fx): no GPU device: \
                     none here. Effects are drawn on a GPU, and none could be opened on this \
                     machine.",
                    path.display()
                )
            );
        }
        // Past the effect clip the still is whole, and the answer is plain.
        host.0.borrow_mut().seek(cutlass_model::Micros(150_000));
        let late = project.0.join("late.png");
        let id = Export::start(&mut host, &ask(&late)).unwrap();
        assert_eq!(
            Export::poll(&mut host, &id).unwrap().unwrap(),
            format!("wrote {}", late.display())
        );
    }

    #[test]
    fn a_held_project_is_refused() {
        let project = Project::new("held");
        let _hold = cutlass_store::hold(&project.0).unwrap();
        let error = serve(Some(&project.0), std::io::empty(), Vec::new()).unwrap_err();
        assert!(error.contains("does not take calls"), "{error}");
    }

    /// The answers to `messages` from a host with no folder named, on the
    /// projects kept in `home`.
    fn served_projects(home: &std::path::Path, messages: &[Value]) -> Vec<Value> {
        served_from(home, std::io::Cursor::new(lines(messages).into_bytes()))
    }

    /// [`served_projects`], with the messages read from `input`.
    fn served_from(
        home: &std::path::Path,
        input: impl std::io::BufRead + Send + 'static,
    ) -> Vec<Value> {
        let mut output = Vec::new();
        super::serve_with(
            None,
            &home.join("Projects"),
            &home.join("settings.json"),
            input,
            &mut output,
            |_| {},
        )
        .unwrap();
        String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn call(id: u64, name: &str, input: &str) -> Value {
        json!({"jsonrpc":"2.0","id":id,"method":"tools/call",
            "params":{"name":name,"arguments":{"input":input}}})
    }

    fn text(answer: &Value) -> &str {
        answer["result"]["content"][0]["text"].as_str().unwrap()
    }

    /// Messages a client sends once `ready` says it may.
    struct Later<F>(Option<F>, std::io::Cursor<Vec<u8>>);

    impl<F: FnOnce() -> Vec<u8>> std::io::Read for Later<F> {
        fn read(&mut self, into: &mut [u8]) -> std::io::Result<usize> {
            if let Some(ready) = self.0.take() {
                self.1 = std::io::Cursor::new(ready());
            }
            self.1.read(into)
        }
    }

    #[test]
    fn a_project_is_deleted_unless_it_is_open_here_or_held_elsewhere() {
        use std::io::Read;

        let home = Project::new("delete-home");
        let _ = std::fs::remove_dir_all(&home.0);
        let projects = home.0.join("Projects");
        let made = lines(&[
            call(8, "project_new", "Gone"),
            call(9, "project_new", "Held"),
            call(1, "project_new", "Here"),
        ]);
        let deletes = lines(&[
            call(2, "project_delete", "Here"),
            call(3, "project_delete", "Held"),
            call(4, "project_delete", "gone"),
            call(5, "project_list", ""),
            call(6, "project_delete", "Gone"),
        ]);
        let held_id = "Project 2";
        let (hand, taken) = std::sync::mpsc::channel();
        let (held, here) = (projects.join(held_id), projects.join("Project 3"));
        // Another Cutlass opens "Held" once this host has gone on to "Here".
        let later = Later(
            Some(move || {
                let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
                while cutlass_store::held_address(&here).is_none() {
                    assert!(std::time::Instant::now() < until, "Here never opened");
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                hand.send(cutlass_store::hold(&held).unwrap()).unwrap();
                deletes.into_bytes()
            }),
            std::io::Cursor::default(),
        );
        let input = std::io::Cursor::new(made.into_bytes()).chain(later);
        let answers = served_from(&home.0, std::io::BufReader::new(input)).split_off(2);
        let _other = taken.recv().unwrap();
        assert_eq!(answers[1]["result"]["isError"], true);
        assert!(text(&answers[1]).contains("open here"), "{}", answers[1]);
        assert_eq!(answers[2]["result"]["isError"], true);
        // The refusal says which process holds it, and its lock file, so a
        // build can tell the user what to close.
        let held = text(&answers[2]);
        assert!(held.contains("open in another Cutlass"), "{held}");
        assert!(
            held.contains(&format!("process {}", std::process::id())),
            "{held}"
        );
        assert!(held.contains(".locked"), "{held}");
        assert!(projects.join(held_id).is_dir());
        assert_eq!(answers[3]["result"]["isError"], false, "{}", answers[3]);
        assert!(
            text(&answers[3]).starts_with("deleted \"Gone\""),
            "{}",
            answers[3]
        );
        let listed = text(&answers[4]);
        assert_eq!(listed.lines().count(), 2, "{listed}");
        assert!(!listed.contains("\"Gone\""), "{listed}");
        // A name no project has is nothing to delete, not a failure.
        assert_eq!(answers[5]["result"]["isError"], false, "{}", answers[5]);
        assert_eq!(
            text(&answers[5]),
            "nothing deleted: no project is called \"Gone\"; project_list names them"
        );
    }

    #[test]
    fn a_project_this_host_did_not_make_is_not_deleted() {
        let home = Project::new("delete-others");
        let _ = std::fs::remove_dir_all(&home.0);
        let projects = home.0.join("Projects");
        // The user's own film, made in the window, and one an earlier
        // connection made.
        let film = cutlass_store::create_project(&projects).unwrap();
        cutlass_store::rename_project(&film, "Wedding film").unwrap();
        served_projects(&home.0, &[call(1, "project_new", "Earlier")]);
        let answers = served_projects(
            &home.0,
            &[
                call(1, "project_new", "Probe"),
                call(2, "project_open", "Wedding film"),
                call(3, "project_delete", "Earlier"),
                call(4, "project_delete", "Probe"),
                call(5, "project_open", "Earlier"),
                call(6, "project_delete", "Wedding film"),
                call(7, "project_delete", "Project"),
                call(8, "project_list", ""),
            ],
        );
        for refused in [2, 5, 6] {
            let answer = &answers[refused];
            assert_eq!(answer["result"]["isError"], true, "{answer}");
            assert!(text(answer).contains("was not deleted"), "{answer}");
        }
        assert!(text(&answers[5]).contains(film.to_str().unwrap()));
        assert_eq!(answers[3]["result"]["isError"], false, "{}", answers[3]);
        assert!(film.join("draft_info.json").is_file());
        let listed = text(&answers[7]);
        assert_eq!(listed.lines().count(), 2, "{listed}");
    }

    #[test]
    fn a_project_made_where_a_deleted_one_was_is_not_this_hosts() {
        let home = Project::new("delete-reused");
        let _ = std::fs::remove_dir_all(&home.0);
        let projects = home.0.join("Projects");
        let mut host = super::Host {
            path: None,
            projects: Some(projects.clone()),
            made: Vec::new(),
            settings: home.0.join("settings.json"),
            place: super::Place::Unset,
            let_go: None,
            wake: std::sync::Arc::new(|| {}),
        };
        let mut ask = |name: &str, input: &str| {
            host.project_tool(
                &projects,
                &cutlass_agent::ToolCall {
                    id: "1".to_owned(),
                    name: name.to_owned(),
                    arguments: input.to_owned(),
                },
            )
        };
        ask("project.new", "").unwrap();
        ask("project.new", "").unwrap();
        // The user throws the first away and makes one of their own, which
        // takes the folder's name.
        let first = projects.join("Project");
        cutlass_store::delete_project(&first).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert_eq!(cutlass_store::create_project(&projects).unwrap(), first);
        assert!(ask("project.delete", "Project").is_err());
        assert!(first.is_dir());
    }

    #[test]
    fn the_catalog_answers_before_a_project_is_open() {
        let home = Project::new("catalog-home");
        let _ = std::fs::remove_dir_all(&home.0);
        let answers = served_projects(
            &home.0,
            &[
                call(1, "catalog_search", "dissolve"),
                call(2, "draft_query", "project"),
            ],
        );
        assert_eq!(answers[0]["result"]["isError"], false, "{}", answers[0]);
        assert!(
            text(&answers[0]).contains("transition cutlass-dissolve Dissolve"),
            "{}",
            answers[0]
        );
        // Calls that read a project still need one.
        assert_eq!(answers[1]["result"]["isError"], true);
    }

    #[test]
    fn with_no_folder_the_client_makes_lists_and_opens_cutlass_projects() {
        let home = Project::new("home");
        let _ = std::fs::remove_dir_all(&home.0);
        let answers = served_projects(
            &home.0,
            &[
                json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
                call(2, "draft_query", "project"),
                call(3, "project_list", ""),
                call(4, "project_new", "Intro"),
                call(5, "project_new", "Outro"),
                call(6, "draft_query", "project"),
                call(7, "project_list", ""),
                call(8, "project_open", "intro"),
                call(9, "project_list", "out"),
                call(10, "project_open", "Nowhere"),
                call(11, "project_new", "outro"),
            ],
        );
        let names: Vec<&str> = answers[0]["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|tool| tool["name"].as_str().unwrap())
            .collect();
        for tool in ["project_list", "project_new", "project_open", "draft_query"] {
            assert!(names.contains(&tool), "{names:?}");
        }
        // Nothing is open until the client opens something.
        assert_eq!(answers[1]["result"]["isError"], true);
        assert!(
            text(&answers[1]).contains("no project is open"),
            "{}",
            answers[1]
        );
        assert_eq!(text(&answers[2]), "no projects yet; project_new makes one");
        // Each new project is made where Cutlass keeps them, and opened.
        assert!(
            text(&answers[3]).starts_with("opened \"Intro\""),
            "{}",
            answers[3]
        );
        assert!(
            text(&answers[4]).starts_with("opened \"Outro\""),
            "{}",
            answers[4]
        );
        assert_eq!(answers[5]["result"]["isError"], false, "{}", answers[5]);
        let listed = text(&answers[6]);
        assert_eq!(listed.lines().count(), 2, "{listed}");
        assert!(
            listed
                .lines()
                .any(|line| line.contains("\"Outro\"") && line.ends_with("open here")),
            "{listed}"
        );
        // A name in another case opens it; the one before is let go.
        assert!(
            text(&answers[7]).starts_with("opened \"Intro\""),
            "{}",
            answers[7]
        );
        let outro = text(&answers[8]);
        assert_eq!(outro.lines().count(), 1, "{outro}");
        assert!(!outro.contains("open here"), "{outro}");
        assert_eq!(answers[9]["result"]["isError"], true);
        assert!(
            text(&answers[9]).contains("no project is called"),
            "{}",
            answers[9]
        );
        // A name already used, in any case, makes nothing and names the one
        // there.
        assert_eq!(answers[10]["result"]["isError"], true);
        assert!(
            text(&answers[10]).starts_with("a project is already called \"Outro\" (Project"),
            "{}",
            answers[10]
        );
        let made = std::fs::read_dir(home.0.join("Projects")).unwrap().count();
        assert_eq!(made, 2);
    }

    #[test]
    fn a_folder_named_on_the_command_line_has_no_project_tools() {
        let project = Project::new("named");
        let mut output = Vec::new();
        serve(
            Some(&project.0),
            std::io::Cursor::new(
                lines(&[json!({"jsonrpc":"2.0","id":1,"method":"tools/list"})]).into_bytes(),
            ),
            &mut output,
        )
        .unwrap();
        let answer: Value = serde_json::from_slice(&output).unwrap();
        let tools = answer["result"]["tools"].as_array().unwrap();
        assert!(
            tools
                .iter()
                .all(|tool| !tool["name"].as_str().unwrap().starts_with("project_"))
        );
    }

    #[test]
    fn a_project_open_in_the_window_is_served_through_it() {
        let project = Project::new("forward");
        let (decoders, encoders) = crate::register_codecs();
        let mut desktop =
            crate::shell::Shell::new(decoders, encoders, cutlass_settings::Settings::default());
        desktop.open_folder(&project.0).unwrap();
        desktop.listen(std::sync::Arc::new(|| {}));
        let opened_at = desktop.revision().unwrap();
        let place = json!({
            "expected_revision": opened_at,
            "requests": [{
                "op": "import",
                "medium": {"video": {"id": "media", "type": "video", "duration": 1_000_000}},
            }, {
                "op": "place",
                "track_id": "main",
                "segment": serde_json::to_value(cutlass_model::Segment::new(
                    "a",
                    "media",
                    cutlass_model::TimeRange::new(0, 1_000_000),
                ))
                .unwrap(),
            }],
        });
        let input = lines(&[
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call",
                "params":{"name":"draft_apply","arguments":place}}),
        ]);
        let path = project.0.clone();
        let client = std::thread::spawn(move || {
            let mut output = Vec::new();
            serve(
                Some(&path),
                std::io::Cursor::new(input.into_bytes()),
                &mut output,
            )
            .map(|()| output)
        });
        let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while !client.is_finished() && std::time::Instant::now() < until {
            desktop.serve_forwarded();
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let output = client.join().unwrap().unwrap();
        let answers: Vec<Value> = String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(answers.len(), 2);
        assert_eq!(
            answers[1]["result"]["content"][0]["text"],
            format!("revision={} committed=true", opened_at + 1)
        );
        // The window holds the edit, as one undo step.
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 1);
        desktop.undo().unwrap();
        assert!(desktop.draft().unwrap().tracks[0].segments.is_empty());
    }

    /// A client this test writes to line by line: `cutlass mcp` reads it as
    /// its stdin until the sender is dropped.
    struct Typed(std::sync::mpsc::Receiver<Vec<u8>>, Vec<u8>);

    impl std::io::Read for Typed {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            if self.1.is_empty() {
                match self.0.recv() {
                    Ok(bytes) => self.1 = bytes,
                    Err(_) => return Ok(0),
                }
            }
            let count = out.len().min(self.1.len());
            out[..count].copy_from_slice(&self.1[..count]);
            self.1.drain(..count);
            Ok(count)
        }
    }

    /// What a client wrote to: the answers so far, read from another thread.
    #[derive(Clone, Default)]
    struct Heard(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for Heard {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Heard {
        /// The answer to the message with `id`, waiting for it; `tick` runs
        /// between looks, for a window that must serve the call meanwhile.
        fn answer(&self, id: i64, mut tick: impl FnMut()) -> Value {
            let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
            loop {
                let text = String::from_utf8(self.0.lock().unwrap().clone()).unwrap();
                let found = text
                    .lines()
                    .filter_map(|line| serde_json::from_str::<Value>(line).ok())
                    .find(|answer| answer["id"] == id);
                if let Some(found) = found {
                    return found;
                }
                assert!(
                    std::time::Instant::now() < until,
                    "no answer to {id}: {text}"
                );
                tick();
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
    }

    /// A `cutlass mcp` on `path` that the test types to; dropping the
    /// sender closes its stdin.
    fn typed_host(
        path: &std::path::Path,
    ) -> (
        std::sync::mpsc::Sender<Vec<u8>>,
        Heard,
        std::thread::JoinHandle<Result<(), String>>,
    ) {
        typed_host_with(path, &crate::shell::Shell::settings_path())
    }

    /// [`typed_host`], with its settings kept in `settings`.
    fn typed_host_with(
        path: &std::path::Path,
        settings: &std::path::Path,
    ) -> (
        std::sync::mpsc::Sender<Vec<u8>>,
        Heard,
        std::thread::JoinHandle<Result<(), String>>,
    ) {
        let (lines, typed) = std::sync::mpsc::channel();
        let heard = Heard::default();
        let (path, settings, output) = (path.to_path_buf(), settings.to_path_buf(), heard.clone());
        let host = std::thread::spawn(move || {
            super::serve_with(
                Some(&path),
                &crate::shell::Shell::projects_directory(),
                &settings,
                std::io::BufReader::new(Typed(typed, Vec::new())),
                output,
                |_| {},
            )
        });
        (lines, heard, host)
    }

    fn call_line(id: i64, name: &str, arguments: Value) -> Vec<u8> {
        format!(
            "{}\n",
            json!({"jsonrpc":"2.0","id":id,"method":"tools/call",
                "params":{"name":name,"arguments":arguments}})
        )
        .into_bytes()
    }

    fn said(answer: &Value) -> String {
        answer["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    }

    /// The revision an answer that starts `revision=N` names.
    fn revision_of(text: &str) -> u64 {
        text.strip_prefix("revision=")
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|number| number.parse().ok())
            .unwrap_or_else(|| panic!("no revision in {text}"))
    }

    /// The project's revision, read as message `id` from the host `lines`
    /// types to. A project opens at a number of its own each time, so a
    /// client reads it and does not assume 0.
    fn read_revision(
        lines: &std::sync::mpsc::Sender<Vec<u8>>,
        heard: &Heard,
        id: i64,
        tick: impl FnMut(),
    ) -> u64 {
        lines
            .send(call_line(id, "draft_query", json!({"input": "project"})))
            .unwrap();
        revision_of(&said(&heard.answer(id, tick)))
    }

    fn rename(revision: u64, name: &str) -> Value {
        json!({"expected_revision": revision,
            "requests": [{"op": "set_project_name", "name": name}]})
    }

    #[test]
    fn told_to_stop_with_stdin_still_open_the_host_closes_the_project() {
        let project = Project::new("stopped");
        let (lines, typed) = std::sync::mpsc::channel();
        let (stops, stop) = std::sync::mpsc::channel();
        let heard = Heard::default();
        let (path, output) = (project.0.clone(), heard.clone());
        let host = std::thread::spawn(move || {
            super::serve_with(
                Some(&path),
                &crate::shell::Shell::projects_directory(),
                &crate::shell::Shell::settings_path(),
                std::io::BufReader::new(Typed(typed, Vec::new())),
                output,
                move |stop| stops.send(stop).unwrap(),
            )
        });
        let opened_at = read_revision(&lines, &heard, 1, || {});
        lines
            .send(call_line(2, "draft_apply", rename(opened_at, "kept")))
            .unwrap();
        assert_eq!(
            said(&heard.answer(2, || {})),
            format!("revision={} committed=true", opened_at + 1)
        );
        // What a signal does. The client still holds stdin open: `lines`
        // is alive until the test ends.
        stop.recv().unwrap().stop();
        let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while !host.is_finished() {
            assert!(
                std::time::Instant::now() < until,
                "the host kept serving after it was told to stop"
            );
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        host.join().unwrap().unwrap();
        let hold = cutlass_store::hold(&project.0).expect("the lock was let go");
        assert!(!hold.unclean(), "the project was closed, not left");
        drop(hold);
        let opened = cutlass_store::open(&project.0).unwrap();
        assert_eq!(opened.folder.draft.name, "kept");
        drop(lines);
    }

    #[test]
    fn a_second_client_attaches_to_the_host_that_holds_the_project() {
        let project = Project::new("second");
        let (first, heard, host) = typed_host(&project.0);
        let opened_at = read_revision(&first, &heard, 1, || {});
        // The second finds the project held, and its edit lands on the
        // first's session: one writer, one undo stack.
        let input = lines(&[
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call",
                "params":{"name":"draft_apply","arguments":rename(opened_at, "from the second")}}),
        ]);
        let mut output = Vec::new();
        serve(
            Some(&project.0),
            std::io::Cursor::new(input.into_bytes()),
            &mut output,
        )
        .unwrap();
        let second = answers(output);
        let edited_at = opened_at + 1;
        assert_eq!(
            said(&second[1]),
            format!("revision={edited_at} committed=true")
        );
        first
            .send(call_line(2, "draft_query", json!({"input": "project"})))
            .unwrap();
        let read = said(&heard.answer(2, || {}));
        assert!(
            read.contains(&format!("revision={edited_at} name=from the second")),
            "{read}"
        );
        first
            .send(call_line(
                3,
                "draft_undo",
                json!({"input": edited_at.to_string()}),
            ))
            .unwrap();
        assert_eq!(heard.answer(3, || {})["result"]["isError"], false);
        drop(first);
        host.join().unwrap().unwrap();
        assert!(
            cutlass_store::hold(&project.0).is_ok(),
            "the lock was let go"
        );
    }

    #[test]
    fn the_window_takes_the_project_from_a_host_with_no_window_which_then_forwards() {
        let project = Project::new("handover");
        let (client, heard, host) = typed_host(&project.0);
        let opened_at = read_revision(&client, &heard, 10, || {});
        client
            .send(call_line(
                1,
                "draft_apply",
                rename(opened_at, "edited with no window"),
            ))
            .unwrap();
        let held = opened_at + 1;
        assert_eq!(
            said(&heard.answer(1, || {})),
            format!("revision={held} committed=true")
        );
        // The window opens the same project: the host saves, lets go, and
        // the window reads what it saved.
        let (decoders, encoders) = crate::register_codecs();
        let mut desktop =
            crate::shell::Shell::new(decoders, encoders, cutlass_settings::Settings::default());
        desktop.listen(std::sync::Arc::new(|| {}));
        desktop.open_folder(&project.0).unwrap();
        assert_eq!(desktop.draft().unwrap().name, "edited with no window");
        // The client's next calls run in the window, on its undo stack.
        client
            .send(call_line(2, "draft_query", json!({"input": "project"})))
            .unwrap();
        let read = said(&heard.answer(2, || {
            desktop.serve_forwarded();
        }));
        assert!(read.contains("name=edited with no window"), "{read}");
        let in_window = revision_of(&read);
        assert_eq!(Some(in_window), desktop.revision());
        // The window made one edit of its own, as the client had. The
        // revision the client holds from the host is not the window's, so
        // its write on it is refused and the window's draft stays.
        desktop.set_project_name("named in the window").unwrap();
        assert_ne!(desktop.revision(), Some(held));
        client
            .send(call_line(
                11,
                "draft_apply",
                rename(held, "written on a revision it never read"),
            ))
            .unwrap();
        let stale = heard.answer(11, || {
            desktop.serve_forwarded();
        });
        assert_eq!(stale["result"]["isError"], true, "{stale}");
        assert!(said(&stale).contains("does not match"), "{stale}");
        assert_eq!(desktop.draft().unwrap().name, "named in the window");
        desktop.undo().unwrap();
        client
            .send(call_line(
                3,
                "draft_apply",
                rename(desktop.revision().unwrap(), "edited in the window"),
            ))
            .unwrap();
        heard.answer(3, || {
            desktop.serve_forwarded();
        });
        assert_eq!(desktop.draft().unwrap().name, "edited in the window");
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().name, "edited with no window");
        // A second window does not take it from the first.
        let asked = std::thread::scope(|scope| {
            let asking = scope.spawn(|| {
                let (decoders, encoders) = crate::register_codecs();
                let mut other = crate::shell::Shell::new(
                    decoders,
                    encoders,
                    cutlass_settings::Settings::default(),
                );
                other.listen(std::sync::Arc::new(|| {}));
                other.open_folder(&project.0).is_err()
            });
            while !asking.is_finished() {
                desktop.serve_forwarded();
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            asking.join().unwrap()
        });
        assert!(asked, "a window kept its project");
        drop(client);
        host.join().unwrap().unwrap();
    }

    #[test]
    fn a_forwarder_whose_window_closed_finds_the_project_again() {
        let project = Project::new("gone");
        let (decoders, encoders) = crate::register_codecs();
        let mut desktop =
            crate::shell::Shell::new(decoders, encoders, cutlass_settings::Settings::default());
        desktop.open_folder(&project.0).unwrap();
        desktop.listen(std::sync::Arc::new(|| {}));
        let (client, heard, host) = typed_host(&project.0);
        let in_window = desktop.revision().unwrap();
        client
            .send(call_line(
                1,
                "draft_apply",
                rename(in_window, "in the window"),
            ))
            .unwrap();
        heard.answer(1, || {
            desktop.serve_forwarded();
        });
        desktop.save().unwrap();
        // The window closes. The call in flight says so; the next one opens
        // the project here and reads what the window saved.
        drop(desktop);
        client
            .send(call_line(2, "draft_query", json!({"input": "project"})))
            .unwrap();
        let lost = heard.answer(2, || {});
        assert_eq!(lost["result"]["isError"], true);
        assert!(said(&lost).contains("Call again"), "{}", said(&lost));
        client
            .send(call_line(3, "draft_query", json!({"input": "project"})))
            .unwrap();
        let read = said(&heard.answer(3, || {}));
        assert!(read.contains("name=in the window"), "{read}");
        // The project is opened anew here, at a revision of its own.
        assert_ne!(revision_of(&read), in_window + 1);
        drop(client);
        host.join().unwrap().unwrap();
        assert!(cutlass_store::hold(&project.0).is_ok());
    }

    #[test]
    fn a_settings_change_holds_from_the_next_call_and_bad_bytes_do_not_end_the_session() {
        let project = Project::new("settle");
        // The settings are a file of this test's own, not the user's.
        let file = project.0.join("settings-home").join("settings.json");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        let (client, heard, host) = typed_host_with(&project.0, &file);
        client.send(b"\xff\xfe not text\n".to_vec()).unwrap();
        client
            .send(call_line(1, "settings_get", json!({})))
            .unwrap();
        let settings: Value = serde_json::from_str(&said(&heard.answer(1, || {}))).unwrap();
        let generation = settings["generation"].as_u64().unwrap();
        assert_eq!(settings["settings"]["sandbox"]["local"], true);
        // The bad line got a parse error, and the session went on.
        let text = String::from_utf8(heard.0.lock().unwrap().clone()).unwrap();
        assert!(text.contains("-32700"), "{text}");
        let set = |on: bool, generation: u64| json!({"expected_generation": generation, "changes": {"sandbox": {"local": on}}});
        client
            .send(call_line(2, "settings_set", set(false, generation)))
            .unwrap();
        assert_eq!(heard.answer(2, || {})["result"]["isError"], false);
        client
            .send(call_line(3, "sandbox_run", json!({"source": "1 + 1"})))
            .unwrap();
        let off = heard.answer(3, || {});
        assert_eq!(off["result"]["isError"], true, "{}", said(&off));
        assert!(said(&off).contains("running code is off"), "{}", said(&off));
        // Turning it back on is the user's to allow, and no one is here to.
        client
            .send(call_line(4, "settings_set", set(true, generation + 1)))
            .unwrap();
        let refused = heard.answer(4, || {});
        assert_eq!(refused["result"]["isError"], true, "{}", said(&refused));
        // The user turns it on in the Cutlass window.
        let mut loaded = cutlass_settings::load(&file).unwrap();
        assert!(!loaded.settings.sandbox.local);
        loaded.settings.sandbox.local = true;
        cutlass_settings::save(&file, loaded.generation, &loaded.settings).unwrap();
        client
            .send(call_line(5, "sandbox_run", json!({"source": "1 + 1"})))
            .unwrap();
        // On again, the call reaches the runner (which, under test, is this
        // test program and not `cutlass`, so it has no answer).
        let on = said(&heard.answer(5, || {}));
        assert!(!on.contains("running code is off"), "{on}");
        drop(client);
        host.join().unwrap().unwrap();
    }

    #[test]
    fn a_project_named_from_the_folder_it_is_in_is_served_by_its_full_path() {
        use cutlass_agent::{Sandbox, SandboxError};
        let here = std::env::current_dir().unwrap();
        assert_eq!(super::project_root(std::path::Path::new(".")), here);
        assert_eq!(
            super::project_root(std::path::Path::new("film")),
            here.join("film")
        );
        let full = here.join("already").join("full");
        assert_eq!(super::project_root(&full), full);
        // The runner here is a program that is not there, so a script that
        // gets past the checks fails to start, and one that does not is
        // refused for the folder it names.
        let runner = || std::path::PathBuf::from("/no/such/cutlass");
        let script = "let half = 1.5; half * 2.0";
        // As typed, `.` is the project folder and every dot names it.
        let typed = crate::sandbox::local_sandbox(runner(), Some(std::path::Path::new(".")))
            .run(script, "{}");
        assert_eq!(typed, Err(SandboxError::ProjectPath));
        // By its full path the script is let through to the runner, and a
        // script that does name the folder is still refused.
        let root = super::project_root(std::path::Path::new("."));
        let mut sandbox = crate::sandbox::local_sandbox(runner(), Some(&root));
        assert!(
            matches!(sandbox.run(script, "{}"), Err(SandboxError::Executor(_))),
            "the script reached the runner"
        );
        let naming = format!("let folder = \"{}\"; folder", root.display());
        assert_eq!(sandbox.run(&naming, "{}"), Err(SandboxError::ProjectPath));
    }

    #[test]
    fn a_setting_changed_in_the_window_holds_here_from_the_next_call() {
        let project = Project::new("settings-outside");
        // The settings are a file of this test's own, not the user's.
        let settings = project.0.join("settings-home").join("settings.json");
        std::fs::create_dir_all(settings.parent().unwrap()).unwrap();
        let (client, heard, host) = typed_host_with(&project.0, &settings);
        client
            .send(call_line(1, "settings_get", json!({})))
            .unwrap();
        let read: Value = serde_json::from_str(&said(&heard.answer(1, || {}))).unwrap();
        let generation = read["generation"].as_u64().unwrap();
        assert_eq!(read["settings"]["sandbox"]["local"], true);
        // The user turns running code off in the Cutlass window, which
        // writes the file this host read when it started.
        let mut changed = cutlass_settings::Settings::default();
        changed.sandbox.local = false;
        let written = cutlass_settings::save(&settings, generation, &changed).unwrap();
        assert_ne!(written, generation);
        // The very next call is refused: no script runs on what was read
        // at the start.
        client
            .send(call_line(2, "sandbox_run", json!({"source": "1 + 1"})))
            .unwrap();
        let off = heard.answer(2, || {});
        assert_eq!(off["result"]["isError"], true, "{}", said(&off));
        assert!(said(&off).contains("running code is off"), "{}", said(&off));
        // It reads the file's generation now, so its own change is taken
        // and not refused for ever as written on an old one.
        client
            .send(call_line(3, "settings_get", json!({})))
            .unwrap();
        let read: Value = serde_json::from_str(&said(&heard.answer(3, || {}))).unwrap();
        assert_eq!(read["generation"].as_u64(), Some(written));
        assert_eq!(read["settings"]["sandbox"]["local"], false);
        client
            .send(call_line(
                4,
                "settings_set",
                json!({"expected_generation": written, "changes": {"step_cap": 16}}),
            ))
            .unwrap();
        let set = heard.answer(4, || {});
        assert_eq!(set["result"]["isError"], false, "{}", said(&set));
        let kept = cutlass_settings::load(&settings).unwrap().settings;
        assert_eq!(kept.step_cap, 16);
        assert!(!kept.sandbox.local, "the window's change is kept");
        drop(client);
        host.join().unwrap().unwrap();
    }

    #[test]
    fn a_damaged_settings_file_does_not_keep_the_server_from_starting() {
        let project = Project::new("settings-damaged");
        let settings = project.0.join("settings-home").join("settings.json");
        std::fs::create_dir_all(settings.parent().unwrap()).unwrap();
        std::fs::write(&settings, br#"{"generation":7,"step_c"#).unwrap();
        let (client, heard, host) = typed_host_with(&project.0, &settings);
        // Nothing of the file read, so the defaults were written in its
        // place, one generation on from none.
        client
            .send(call_line(
                1,
                "settings_set",
                json!({"expected_generation": 1, "changes": {"step_cap": 16}}),
            ))
            .unwrap();
        let set = heard.answer(1, || {});
        assert_eq!(set["result"]["isError"], false, "{}", said(&set));
        let kept = cutlass_settings::load(&settings).unwrap().settings;
        assert_eq!(kept.step_cap, 16);
        assert!(settings.with_file_name("settings.json.damaged").is_file());
        drop(client);
        host.join().unwrap().unwrap();
    }

    #[test]
    fn a_settings_file_damaged_in_one_part_keeps_the_rest_for_the_server_and_the_next_start() {
        let project = Project::new("settings-part-damaged");
        let settings = project.0.join("settings-home").join("settings.json");
        std::fs::create_dir_all(settings.parent().unwrap()).unwrap();
        let raw = br#"{"generation":2,"shortcuts":"split","step_cap":9,"sandbox":{"local":false}}"#;
        std::fs::write(&settings, raw).unwrap();
        let aside = settings.with_file_name("settings.json.damaged");
        let (client, heard, host) = typed_host_with(&project.0, &settings);
        // The server answers with what still read, not with the defaults,
        // and is set up from it: running code stays off.
        client
            .send(call_line(1, "settings_get", json!({})))
            .unwrap();
        let read: Value = serde_json::from_str(&said(&heard.answer(1, || {}))).unwrap();
        assert_eq!(read["generation"], 3, "{read}");
        assert_eq!(read["settings"]["step_cap"], 9, "{read}");
        assert_eq!(read["settings"]["sandbox"]["local"], false, "{read}");
        // Where the old file went is the user's to hear, not the model's.
        assert!(read["settings"].get("set_aside").is_none(), "{read}");
        client
            .send(call_line(2, "sandbox_run", json!({"source": "1 + 1"})))
            .unwrap();
        let off = heard.answer(2, || {});
        assert!(said(&off).contains("running code is off"), "{}", said(&off));
        drop(client);
        host.join().unwrap().unwrap();
        // The server changed no setting, and the file it leaves reads: the
        // next start, a window's too, has the kept parts and where the old
        // file is.
        assert_eq!(std::fs::read(&aside).unwrap(), raw);
        let next = cutlass_settings::open(&settings).unwrap();
        assert_eq!(next.set_aside, None);
        assert_eq!(next.loaded.generation, 3);
        assert_eq!(next.loaded.settings.step_cap, 9);
        assert!(!next.loaded.settings.sandbox.local);
        assert_eq!(next.loaded.settings.set_aside, Some(aside));
    }

    #[test]
    #[ignore = "decodes seconds of a real movie; slow in a debug build"]
    fn with_no_window_a_track_runs_to_the_end_and_is_saved() {
        let movie = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/16929689_1920_1080_30fps.mp4");
        if !movie.is_file() {
            eprintln!("skipped: the movie is missing");
            return;
        }
        let project = Project::new("track");
        let mut draft = crate::open_movie::movie_draft(&movie, 1920, 1080, false).unwrap();
        draft.tracks[0].segments[0].target = cutlass_model::TimeRange::new(0, 4_000_000);
        draft.tracks[0].segments[0].source_range =
            Some(cutlass_model::TimeRange::new(0, 4_000_000));
        draft.materials.videos[0].duration = cutlass_model::Micros(4_000_000);
        draft.duration = cutlass_model::Micros(4_000_000);
        let target = draft.tracks[0].segments[0].id.clone();
        let material = draft.tracks[0].segments[0].material_id.clone();
        let mut sticker = cutlass_model::Segment::new(
            "follower",
            material.as_str(),
            cutlass_model::TimeRange::new(0, 4_000_000),
        );
        sticker.clip.transform.y = 0.3;
        sticker.uniform_scale.value = 0.25;
        let mut lane = cutlass_model::Track::main("stickers");
        lane.kind = cutlass_model::TrackType::Sticker;
        lane.segments.push(sticker);
        draft.tracks.push(lane);
        let _ = std::fs::remove_dir_all(&project.0);
        cutlass_store::Folder::new(draft).save(&project.0).unwrap();
        // The shirt at one second, in canvas units.
        let unit = |x: f64, y: f64| (2.0 * x / 1920.0 - 1.0, 1.0 - 2.0 * y / 1080.0);
        let (a, b) = (unit(915.0, 435.0), unit(1080.0, 600.0));
        let input = lines(&[
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call",
                "params":{"name":"track_start","arguments":{
                    "target": target.as_str(), "at_us": 1_000_000,
                    "box": [a.0, a.1, b.0, b.1], "followers": ["follower"],
                    "masks": [target.as_str()]}}}),
            json!({"jsonrpc":"2.0","id":3,"method":"tools/call",
                "params":{"name":"track_poll","arguments":{"input":"track-1"}}}),
        ]);
        let mut output = Vec::new();
        serve(
            Some(&project.0),
            std::io::Cursor::new(input.into_bytes()),
            &mut output,
        )
        .unwrap();
        let answers = answers(output);
        let started = answers[1]["result"]["content"][0]["text"].as_str().unwrap();
        // The job is started on the revision the project opened at, and
        // its path lands as the next one.
        let opened_at = started
            .strip_prefix("job=track-1 ")
            .map(revision_of)
            .unwrap_or_else(|| panic!("{started}"));
        let polled = answers[2]["result"]["content"][0]["text"].as_str().unwrap();
        eprintln!("{polled}");
        assert!(
            polled.starts_with(&format!("revision={} frames=", opened_at + 1)),
            "{polled}"
        );
        let opened = cutlass_store::open(&project.0).unwrap();
        let draft = &opened.folder.draft;
        assert_eq!(draft.materials.video_trackings.len(), 1);
        let follower = &draft.tracks[1].segments[0];
        assert!(cutlass_model::key_offsets(follower).len() > 2);
        // The movie's own mask is a box on the shirt that shrinks with it.
        let movie = &draft.tracks[0].segments[0];
        let mask = cutlass_effects::segment_mask(draft, movie).unwrap();
        let size = |t: i64| {
            mask.at(movie, &draft.keyframe_graph_list, cutlass_model::Micros(t))
                .width
        };
        assert!(size(3_500_000) < size(1_000_000) * 0.9);
    }

    #[test]
    fn a_probed_model_is_named_one_and_has_no_streams() {
        use cutlass_agent::Media;
        let path = std::env::temp_dir().join(format!("cutlass-probe-{}.glb", std::process::id()));
        std::fs::write(&path, cutlass_glb::testing::triangle().bytes()).unwrap();
        let info = super::Probe::default().probe(&path.to_string_lossy());
        std::fs::remove_file(&path).unwrap();
        let info = info.unwrap();
        assert_eq!(info.kind, "model");
        assert_eq!((info.width, info.height), (1000, 1000));
        assert_eq!(info.duration_us, 3_000_000);
        assert!(info.streams.is_empty());
        assert!(info.animations.is_empty());
    }
}
