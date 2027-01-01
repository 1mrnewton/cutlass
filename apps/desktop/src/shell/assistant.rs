//! The assistant's tools on the open project. Each call runs on the
//! window's thread against the session the window holds, so an edit the
//! assistant makes is one undo step like any other, and the player moves
//! the window's playhead.

use std::cell::RefCell;

use cutlass_agent::{
    ApprovalAction, Approver, DraftTools, Export, ExportAsk, Frame, McpClient, Picture, Player,
    Registry, SettingsTool, SoundAsk, Speech, ToolCall, ToolOutcome, ToolSink, TrackAsk, Tracking,
};
use cutlass_codec::CodecId;
use cutlass_model::{Micros, TimeRange};

use super::{ExportRequest, Shell};
use crate::mcp::{Bundled, Probe};

/// The window during one call, shared by the hosts that draw and hear on
/// it. The registry calls one host at a time, so they never hold it at
/// once.
type Window<'a> = RefCell<&'a mut Shell>;

/// Player moves, made on the window once the call is done, and looks,
/// drawn on it at once.
struct Moves<'a> {
    window: &'a Window<'a>,
    seek: Option<i64>,
    play: Option<bool>,
}

impl Player for Moves<'_> {
    fn seek(&mut self, time_us: i64) -> Result<(), String> {
        if time_us < 0 {
            return Err("the time is before the start".to_owned());
        }
        self.seek = Some(time_us);
        Ok(())
    }

    fn play(&mut self) -> Result<(), String> {
        self.play = Some(true);
        Ok(())
    }

    fn pause(&mut self) -> Result<(), String> {
        self.play = Some(false);
        Ok(())
    }

    fn look(&mut self, time_us: Option<i64>, short_side: Option<u32>) -> Result<Frame, String> {
        self.window
            .borrow_mut()
            .look(time_us, short_side)
            .map_err(|error| error.to_string())
    }
}

/// Allows what the user already allowed for this call; anything else is
/// kept, so the window can ask, and refused for now.
struct Asked<'a> {
    allowed: &'a [ApprovalAction],
    wanted: Option<ApprovalAction>,
}

impl Approver for Asked<'_> {
    fn decide(&mut self, action: &ApprovalAction) -> bool {
        if self.allowed.contains(action) {
            return true;
        }
        self.wanted.get_or_insert_with(|| action.clone());
        false
    }
}

/// Transcription as a window job; an earlier call's job is polled here.
struct Hearing<'a> {
    window: &'a Window<'a>,
}

impl Speech for Hearing<'_> {
    fn start(&mut self, ask: &cutlass_agent::HearAsk) -> Result<String, String> {
        self.window
            .borrow_mut()
            .start_hearing(ask.start_us, ask.duration_us, &ask.model, &ask.language)
            .map_err(|error| error.to_string())
    }

    fn poll(&mut self, job_id: &str) -> Result<Option<String>, String> {
        self.window
            .borrow_mut()
            .hearing(job_id)
            .map_err(|error| error.to_string())
    }

    fn say(&mut self, ask: &cutlass_agent::SayAsk) -> Result<String, String> {
        self.window
            .borrow_mut()
            .start_saying(&ask.text, &ask.voice, ask.speed)
            .map_err(|error| error.to_string())
    }

    fn said(&mut self, job_id: &str) -> Result<Option<String>, String> {
        self.window
            .borrow_mut()
            .saying(job_id)
            .map_err(|error| error.to_string())
    }

    fn line_up(&mut self, ask: &cutlass_agent::SyncAsk) -> Result<String, String> {
        self.window
            .borrow_mut()
            .start_lining_up(ask)
            .map_err(|error| error.to_string())
    }

    fn lined_up(&mut self, job_id: &str) -> Result<Option<cutlass_agent::Synced>, String> {
        self.window
            .borrow()
            .lined_up(job_id)
            .map_err(|error| error.to_string())
    }
}

/// Tracking: a job the window starts once the call is done, and the
/// paths of jobs as they stood when the call began.
struct Tracks {
    now: super::follow::AgentTracks,
    started: Option<(String, TrackAsk)>,
}

impl Tracking for Tracks {
    fn start(&mut self, ask: &TrackAsk) -> Result<String, String> {
        if self.started.is_some() {
            return Err("one tracking job at a time".to_owned());
        }
        let id = self.now.next_id();
        self.started = Some((id.clone(), ask.clone()));
        Ok(id)
    }

    fn poll(&mut self, job_id: &str) -> Result<Option<cutlass_model::TrackPath>, String> {
        self.now.path(job_id)
    }

    fn clip_path(
        &self,
        draft: &cutlass_model::Draft,
        clip: &cutlass_model::SegmentId,
        path: &cutlass_model::TrackPath,
    ) -> Option<cutlass_model::TrackPath> {
        super::clip_path(draft, clip, path)
    }
}

/// An export the assistant asked for: its job id, the file, and what
/// became of it once that is known.
pub(super) struct AgentExport {
    id: String,
    path: std::path::PathBuf,
    /// `None` while it is still writing.
    done: Option<Result<String, String>>,
}

/// An export the window starts once the call is done, and the last one's
/// state as it stood when the call began. A loudness reading is taken on
/// the spot.
struct Exports<'a> {
    /// The id the next export gets.
    next: String,
    /// The export asked for, started once the call is done.
    ask: Option<ExportAsk>,
    /// The last export's id and what a poll of it answers.
    now: Option<(String, Result<Option<String>, String>)>,
    window: &'a Window<'a>,
}

impl Export for Exports<'_> {
    fn start(&mut self, ask: &ExportAsk) -> Result<String, String> {
        if ask.path.trim().is_empty() {
            return Err("name the file to export to".to_owned());
        }
        self.ask = Some(ask.clone());
        Ok(self.next.clone())
    }

    fn poll(&mut self, job_id: &str) -> Result<Option<String>, String> {
        match &self.now {
            Some((id, state)) if id == job_id => state.clone(),
            // The one this call asked for starts when the call is done.
            _ if self.ask.is_some() && job_id == self.next => Ok(None),
            _ => Err(format!("no export {job_id}; export.start names its job")),
        }
    }

    fn measure(&mut self, sound: &SoundAsk) -> Result<String, String> {
        self.window
            .borrow_mut()
            .loudness_reading(sound)
            .map_err(|error| error.to_string())
    }
}

/// A mix's levels in words, as it sums and as the export masters it as
/// `sound` asks: loudness in LUFS, peaks in dB under full scale.
pub(crate) fn loudness_text(
    raw: &cutlass_export::Levels,
    mastered: &cutlass_export::SoundMeasure,
    (ceiling, loudness): (Option<f32>, Option<f32>),
) -> String {
    let as_it_sums = levels_text(raw);
    let over = |count: u64, then: &str| match count {
        0 => "no samples past full scale".to_owned(),
        count => format!("{count} samples past full scale, {then}"),
    };
    let mastering = match (loudness, ceiling) {
        (None, None) => {
            return format!(
                "loudness of the whole mix ({:.1} s, as an export with no loudness target and \
                 the limiter off carries it): {as_it_sums}; {}",
                raw.seconds,
                over(
                    raw.over,
                    "which the file clips: turn the loudest clips down"
                )
            );
        }
        (target, ceiling) => {
            let gain = match target {
                Some(target) if mastered.gain_db == 0.0 && raw.integrated.is_none() => {
                    format!("no gain to {target:.1} LUFS (the mix is too short or quiet to read)")
                }
                Some(target) => format!("{:+.1} dB to {target:.1} LUFS", mastered.gain_db),
                None => "no loudness target".to_owned(),
            };
            let limiter = match ceiling {
                // The reading is of the movie's AAC sound, which is
                // limited the lossy headroom under the ceiling asked.
                Some(ceiling) => format!(
                    "limiter at {ceiling:.1} dBTP, set {:.1} dB under it so the coded AAC stays \
                     there",
                    cutlass_export::LOSSY_HEADROOM_DB
                ),
                None => "limiter off".to_owned(),
            };
            format!("{gain}, then the {limiter}")
        }
    };
    let held = if ceiling.is_some() {
        "which the export's limiter holds under its ceiling"
    } else {
        "which the file would clip: turn the loudest clips down or keep the limiter on"
    };
    format!(
        "loudness of the whole mix ({:.1} s). As it sums: {as_it_sums}; {}. As the export \
         masters it ({mastering}): {}; {}",
        raw.seconds,
        over(raw.over, held),
        levels_text(&mastered.levels),
        over(
            mastered.levels.over,
            "which the file clips: turn the loudest clips down"
        ),
    )
}

/// One reading's loudness and peaks in words.
fn levels_text(levels: &cutlass_export::Levels) -> String {
    let lufs = |value: Option<f64>| match value {
        Some(value) if value.is_finite() => format!("{value:.1} LUFS"),
        Some(_) => "silent".to_owned(),
        None => "too short to read".to_owned(),
    };
    let db = |peak: f64| {
        if peak > 0.0 {
            format!("{:+.1}", 20.0 * peak.log10())
        } else {
            "-inf".to_owned()
        }
    };
    let integrated = match levels.integrated {
        Some(value) => format!("integrated {value:.1} LUFS"),
        None if levels.seconds < 0.4 => "integrated: too short to read (it takes 0.4 s)".to_owned(),
        None => "integrated: silent (nothing above -70 LUFS)".to_owned(),
    };
    let range = match levels.range {
        Some(range) => format!("{range:.1} LU"),
        None if levels.seconds < 3.0 => "too short to read (it takes 3 s)".to_owned(),
        None => "silent".to_owned(),
    };
    format!(
        "{integrated}, range {range}, momentary max {}, short-term max {}; true peak {} dBTP, \
         sample peak {} dBFS",
        lufs(levels.momentary_max),
        lufs(levels.short_term_max),
        db(levels.true_peak),
        db(levels.sample_peak),
    )
}

/// What one assistant tool call did, and the approval it waits for when
/// it needs one the user has not given.
pub struct AgentRun {
    pub outcome: ToolOutcome,
    pub wants: Option<ApprovalAction>,
}

/// Error text kept in the log for a failed tool call. The rest may be a
/// script's output.
const TOOL_ERROR_LOGGED: usize = 300;

/// Log one finished tool call from `source`: its name and id, how long it
/// took, and the start of its error. The arguments stay out, as
/// `settings.set` can carry a key and `draft.apply` the user's words.
pub(crate) fn log_tool_call(
    source: &str,
    call: &ToolCall,
    outcome: &ToolOutcome,
    took: std::time::Duration,
) {
    if outcome.is_error {
        let mut error = outcome.content.as_str();
        if error.len() > TOOL_ERROR_LOGGED {
            let mut end = TOOL_ERROR_LOGGED;
            while !error.is_char_boundary(end) {
                end -= 1;
            }
            error = &error[..end];
        }
        cutlass_logger::warn!(
            "{source} tool {}{} failed after {took:.1?}: {error}",
            call.name,
            call_id(call)
        );
    } else {
        cutlass_logger::info!(
            "{source} tool {}{} ran in {took:.1?}",
            call.name,
            call_id(call)
        );
    }
}

/// ` (id)`, or nothing for a call that came without one.
fn call_id(call: &ToolCall) -> String {
    if call.id.is_empty() {
        String::new()
    } else {
        format!(" ({})", call.id)
    }
}

impl Shell {
    /// The id the assistant's next export gets.
    pub(crate) fn agent_export_next(&self) -> String {
        format!("export-{}", self.agent_exports.saturating_add(1))
    }

    /// Note that the assistant's export to `path` began, as job `id`.
    /// `done` is its result when it was written before this returned.
    pub(crate) fn agent_export_began(
        &mut self,
        id: String,
        path: std::path::PathBuf,
        done: Option<Result<String, String>>,
    ) {
        self.agent_exports = self.agent_exports.saturating_add(1);
        self.agent_export = Some(AgentExport { id, path, done });
    }

    /// An export job landed for `path`: written, or why not. When it is
    /// the one the assistant asked for and still waits on, this is what a
    /// poll of it answers from now on.
    pub(super) fn agent_export_landed(
        &mut self,
        path: &std::path::Path,
        written: Result<&(), &super::ShellError>,
        left_out: Option<&crate::shell::LeftOut>,
        unmade: &super::Unmade,
    ) {
        let Some(export) = self.agent_export.as_mut() else {
            return;
        };
        if export.done.is_some() || export.path != path {
            return;
        }
        export.done = Some(match written {
            Ok(()) => Ok(super::offscreen::wrote(&export.path, left_out, unmade)),
            Err(error) => Err(error.to_string()),
        });
    }

    /// The assistant's last export and what a poll of it answers: `None`
    /// while it writes, the file once written, or why it failed.
    pub(crate) fn agent_export_now(&mut self) -> Option<(String, Result<Option<String>, String>)> {
        self.poll_job();
        let writing = self.job().is_some_and(|job| job.label == super::EXPORT_JOB);
        let export = self.agent_export.as_mut()?;
        // A job that landed has answered already. One that is neither
        // writing nor landed was stopped, or its project closed under it.
        // What the window says now is about some other export, and is not
        // this one's answer.
        if export.done.is_none() && !writing {
            export.done = Some(Err("the export stopped before it finished".to_owned()));
        }
        let state = match &export.done {
            None => Ok(None),
            Some(Ok(wrote)) => Ok(Some(wrote.clone())),
            Some(Err(why)) => Err(why.clone()),
        };
        Some((export.id.clone(), state))
    }

    /// The export `export.start` asked for, as the export dialog would send
    /// it: a PNG of the frame at the playhead for a `.png`, else the whole
    /// project as H.264, at the short side asked or, with none, the
    /// canvas's own step ([`cutlass_export::canvas_short_side`]).
    pub(crate) fn agent_export(
        &self,
        ask: &ExportAsk,
        replace: bool,
    ) -> Result<ExportRequest, super::ShellError> {
        let path = std::path::PathBuf::from(&ask.path);
        let still = path
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("png"));
        let (ceiling, loudness) = ask.sound.over(&self.session_draft()?.mastering);
        let audio = super::SoundFormat {
            ceiling,
            loudness,
            ..super::SoundFormat::default()
        };
        let short_side = match ask.short_side {
            Some(side) => side,
            None => {
                let canvas = &self.session_draft()?.canvas_config;
                cutlass_export::canvas_short_side(canvas.width, canvas.height)
            }
        };
        Ok(ExportRequest {
            path,
            codec: if still { CodecId::Png } else { CodecId::H264 },
            replace,
            short_side: i32::try_from(short_side).unwrap_or(1080),
            audio,
            ..ExportRequest::default()
        })
    }

    /// What `export.start loudness` answers: the whole mix's loudness and
    /// peaks as it sums and as an export mastered as `sound` asks (the
    /// project's mastering where it names none) carries it.
    pub(crate) fn loudness_reading(
        &mut self,
        sound: &SoundAsk,
    ) -> Result<String, super::ShellError> {
        let asked = sound.over(&self.session_draft()?.mastering);
        let (raw, mastered) = self.measure_mix(asked.0, asked.1)?;
        Ok(loudness_text(&raw, &mastered, asked))
    }

    /// The frame at `time_us`, or at the playhead, drawn small for the
    /// assistant or an MCP client to look at, or with its short side at
    /// most `short_side` pixels when asked (never past the canvas). It is
    /// the picture a still export writes at that time, so what it lacks on
    /// a machine with no GPU is said with it. The playhead stays where it is.
    pub(crate) fn look(
        &mut self,
        time_us: Option<i64>,
        short_side: Option<u32>,
    ) -> Result<Frame, super::ShellError> {
        let time = time_us.map_or(self.playhead, Micros);
        self.open_offscreen();
        let draft = self.session_draft()?;
        let at = TimeRange::new(time.0, 1);
        self.refuse_undrawn_models(draft, &[&at])?;
        let mut missing = self
            .left_out(draft, &[&at])
            .map(|left_out| {
                format!(
                    "{left_out}. Effects are drawn on a GPU, and none could be opened on this \
                     machine."
                )
            })
            .unwrap_or_default();
        // A clip still waiting for a job is drawn as its file is: say so,
        // or that looks meant.
        let (waiting, mut unmade) = self.wanted(draft, &[&at], &[]);
        for lacked in &waiting {
            unmade.add(lacked, "it is still being made; look again in a while");
        }
        let (width, height, bytes) = cutlass_export::look_picture(
            &cutlass_export::MovieSources {
                draft,
                root: self.path.as_deref(),
                readers: &self.readers,
                fonts: &*self.face,
                renderer: self.export_renderer(),
                encoders: &self.encoders,
            },
            time,
            short_side,
        )
        .map_err(super::export_failure)?;
        // Known once the picture has asked for their files.
        self.name_undrawn_models(draft, &[&at], &mut unmade);
        if !unmade.is_empty() {
            if !missing.is_empty() {
                missing.push(' ');
            }
            missing.push_str(&format!("In it {unmade}."));
        }
        Ok(Frame {
            time_us: time.0,
            width,
            height,
            picture: Picture::jpeg(&bytes),
            missing,
        })
    }

    /// Run one tool call from the assistant on the open project. `allowed`
    /// is what the user allowed for this call; a call that needs anything
    /// else does nothing and says what it wants.
    pub fn run_agent_tool(&mut self, call: &ToolCall, allowed: &[ApprovalAction]) -> AgentRun {
        let started = std::time::Instant::now();
        let run = self.run_agent_tool_in(call, allowed);
        match &run.wants {
            Some(action) => cutlass_logger::info!(
                "assistant tool {}{} waits for the user's allow: {}",
                call.name,
                call_id(call),
                action.name()
            ),
            None => log_tool_call("assistant", call, &run.outcome, started.elapsed()),
        }
        run
    }

    fn run_agent_tool_in(&mut self, call: &ToolCall, allowed: &[ApprovalAction]) -> AgentRun {
        let no_project = || AgentRun {
            outcome: ToolOutcome {
                content: "no project is open".to_owned(),
                is_error: true,
                picture: None,
            },
            wants: None,
        };
        if self.session.is_none() {
            return no_project();
        }
        // Reading how the jobs stand lands one that has finished, and a
        // landing may edit the project. The call takes its copy of the
        // session after that: a copy taken before would be written back
        // over the landed edit.
        let tracks_now = self.agent_tracks_now();
        let export_now = self.agent_export_now();
        let Some(session) = self.session.clone() else {
            return no_project();
        };
        let before = session.revision();
        let (path, generation) = self
            .settings_file
            .clone()
            .unwrap_or_else(|| (Shell::settings_path(), 0));
        let settings = SettingsTool::held(path.clone(), generation, self.settings.clone());
        let jobs = std::mem::take(&mut self.agent_speech_jobs);
        let track_jobs = std::mem::take(&mut self.agent_track_jobs);
        let sync_jobs = std::mem::take(&mut self.agent_sync_jobs);
        let tracks = Tracks {
            now: tracks_now,
            started: None,
        };
        let mut servers = std::mem::take(&mut self.mcp_servers);
        servers.configure(&self.settings.mcp_servers);
        let sandbox = cutlass_agent::Switched::from_settings(
            &self.settings,
            crate::sandbox::local_sandbox(crate::sandbox::this_program(), self.project_folder()),
        );
        let mut draft = DraftTools::new(session)
            .with_follow_up(super::camera_follow_up(self.faces()))
            .with_measure(super::text_measure(self.faces()))
            .with_fonts(super::find_font(self.faces()));
        draft.set_remembered(std::mem::take(&mut self.agent_request_ids));
        let next_export = self.agent_export_next();
        let project = self.project_folder().map(std::path::Path::to_path_buf);
        let window = RefCell::new(&mut *self);
        let exports = Exports {
            next: next_export,
            ask: None,
            now: export_now,
            window: &window,
        };
        let mut registry = Registry::new(
            draft,
            settings,
            Moves {
                window: &window,
                seek: None,
                play: None,
            },
            Probe::of(project.as_deref()),
            Hearing { window: &window },
            Bundled,
            (
                Bundled,
                exports,
                sandbox,
                Asked {
                    allowed,
                    wanted: None,
                },
                McpClient::new(servers),
                tracks,
            ),
        );
        registry.set_speech_jobs(jobs);
        registry.set_track_jobs(track_jobs);
        registry.set_sync_jobs(sync_jobs);
        let mut outcome = crate::mcp::preset::run(&mut registry.draft, &path, call)
            .unwrap_or_else(|| registry.run_tool(call));
        let wants = registry.approver.wanted.take();
        let settings_now = registry.settings.get();
        let servers = std::mem::take(registry.mcp.transport_mut());
        let session = registry.draft.session().clone();
        let request_ids = registry.draft.take_remembered();
        let (seek, play) = (registry.player.seek, registry.player.play);
        let exported = registry.export.ask.take();
        let jobs = registry.take_speech_jobs();
        let mut track_jobs = registry.take_track_jobs();
        let sync_jobs = registry.take_sync_jobs();
        let tracks = std::mem::replace(
            &mut registry.tracking,
            Tracks {
                now: super::follow::AgentTracks::default(),
                started: None,
            },
        );
        drop(registry);
        self.mcp_servers = servers;
        self.agent_request_ids = request_ids;
        if settings_now.generation != generation {
            // The settings tool already wrote the file at this generation.
            cutlass_logger::info!(
                "settings changed by the assistant: {}",
                super::changed_settings(&self.settings, &settings_now.settings).join(", ")
            );
            self.settings = settings_now.settings;
            self.settings_file = Some((path, settings_now.generation));
            self.mcp_servers.configure(&self.settings.mcp_servers);
        }
        self.agent_speech_jobs = jobs;
        self.agent_sync_jobs = sync_jobs;
        self.keep_track_ids(&tracks.now);
        if let Some((id, ask)) = tracks.started
            && let Err(error) = self.start_agent_track(id.clone(), &ask)
        {
            track_jobs.remove(&id);
            outcome = ToolOutcome {
                content: error.to_string(),
                is_error: true,
                picture: None,
            };
        }
        self.agent_track_jobs = track_jobs;
        self.follow_faces();
        if session.revision() != before {
            self.session = Some(session);
            self.lanes_cache.replace(None);
            self.bars_cache.replace(None);
        }
        // The project's history is the outermost level's while a compound
        // clip is open: the user allowed clearing all of it.
        if call.name == "draft.clear_history"
            && !outcome.is_error
            && let Err(error) = self.clear_outer_histories()
        {
            cutlass_logger::warn!("the levels above the compound clip kept their undo: {error}");
        }
        if let Some(time) = seek {
            self.seek(Micros(time));
        }
        match play {
            Some(true) => self.play(),
            Some(false) => self.pause(),
            None => {}
        }
        if let Some(ask) = exported {
            let replace = call.arguments.trim_start().starts_with("replace");
            let id = self.agent_export_next();
            let file = std::path::PathBuf::from(&ask.path);
            let path = ask.path.clone();
            let request = self.agent_export(&ask, replace);
            let still = request
                .as_ref()
                .is_ok_and(|request| request.codec == CodecId::Png);
            let started = request.and_then(|request| self.export(request));
            match started {
                Err(error) => {
                    outcome = ToolOutcome {
                        content: error.to_string(),
                        is_error: true,
                        picture: None,
                    };
                }
                // A still is written by the time `export` returns.
                Ok(()) if still => {
                    let wrote = format!("wrote {path}");
                    outcome.content = format!("job={id} finished: {wrote}");
                    self.agent_export_began(id, file, Some(Ok(wrote)));
                }
                // A movie is a job: `export.poll` says when it lands.
                Ok(()) => self.agent_export_began(id, file, None),
            }
        }
        AgentRun { outcome, wants }
    }
}

#[cfg(test)]
mod tests {
    use cutlass_agent::{ExportAsk, SoundAsk, ToolCall};
    use cutlass_codec::CodecId;
    use cutlass_model::{Draft, Micros, Segment, TimeRange, TrackId};
    use cutlass_store::Folder;
    use serde_json::json;

    use crate::shell::tests::{Temp, shell};

    fn call(name: &str, arguments: &str) -> ToolCall {
        ToolCall {
            id: "1".to_owned(),
            name: name.to_owned(),
            arguments: arguments.to_owned(),
        }
    }

    /// export.start's sound reaches the export as asked, and as the
    /// project's mastering where it names nothing: by default the limiter
    /// at the export crate's default ceiling and no loudness target.
    #[test]
    fn an_agent_export_carries_the_asked_ceiling_and_loudness() {
        assert_eq!(
            cutlass_model::Mastering::default().ceiling,
            Some(cutlass_export::DEFAULT_CEILING)
        );
        let temp = Temp::new();
        crate::shell::tests::movie_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let path = temp.path.join("out.mp4").display().to_string();
        let sound = |desktop: &crate::shell::Shell, sound: SoundAsk| {
            let ask = ExportAsk {
                path: path.clone(),
                sound,
                ..ExportAsk::default()
            };
            let audio = desktop.agent_export(&ask, false).unwrap().audio;
            (audio.ceiling, audio.loudness)
        };
        assert_eq!(
            sound(&desktop, SoundAsk::default()),
            (Some(cutlass_export::DEFAULT_CEILING), None)
        );
        let named = SoundAsk {
            loudness: Some(Some(-14.0)),
            ceiling: Some(Some(-2.0)),
        };
        assert_eq!(sound(&desktop, named), (Some(-2.0), Some(-14.0)));
        let off = SoundAsk {
            loudness: Some(None),
            ceiling: Some(None),
        };
        assert_eq!(sound(&desktop, off), (None, None));
        // The project's own mastering is what an export names nothing of.
        desktop.set_mastering(Some(-3.0), Some(-16.0)).unwrap();
        assert_eq!(
            sound(&desktop, SoundAsk::default()),
            (Some(-3.0), Some(-16.0))
        );
        assert_eq!(sound(&desktop, off), (None, None));
        // The dialog's own default masters the same way.
        assert_eq!(
            super::super::SoundFormat::default().ceiling,
            Some(cutlass_export::DEFAULT_CEILING)
        );
    }

    #[test]
    fn the_assistant_clears_the_undo_history_once_the_user_allows_it() {
        let temp = Temp::new();
        Folder::new(Draft::empty("draft")).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let named = json!({
            "expected_revision": desktop.session().unwrap().revision(),
            "requests": [{"op": "set_project_name", "name": "Named"}],
        });
        let applied = desktop
            .run_agent_tool(&call("draft.apply", &named.to_string()), &[])
            .outcome;
        assert!(!applied.is_error, "{}", applied.content);
        let revision = desktop.session().unwrap().revision().to_string();
        let clear = call("draft.clear_history", &revision);
        let asked = desktop.run_agent_tool(&clear, &[]);
        assert!(asked.outcome.is_error);
        let wanted = cutlass_agent::ApprovalAction::ClearUndoHistory;
        assert_eq!(asked.wants, Some(wanted.clone()));
        assert!(desktop.can_undo());
        let allowed = desktop.run_agent_tool(&clear, &[wanted]);
        assert!(!allowed.outcome.is_error, "{}", allowed.outcome.content);
        assert!(!desktop.can_undo());
        assert_eq!(desktop.draft().unwrap().name, "Named");
    }

    #[test]
    fn a_tool_call_is_logged_by_name_and_outcome_without_its_arguments() {
        crate::test_log::path();
        let ok = ToolCall {
            id: "log-call-ok".to_owned(),
            name: "draft.query".to_owned(),
            arguments: "args-stay-out".to_owned(),
        };
        let done = cutlass_agent::ToolOutcome {
            content: "the project".to_owned(),
            is_error: false,
            picture: None,
        };
        super::log_tool_call("assistant", &ok, &done, std::time::Duration::from_millis(3));
        let failed = ToolCall {
            id: "log-call-failed".to_owned(),
            ..ok.clone()
        };
        let long = cutlass_agent::ToolOutcome {
            content: format!("bad-start{}", "é".repeat(400)),
            is_error: true,
            picture: None,
        };
        super::log_tool_call("mcp", &failed, &long, std::time::Duration::from_millis(3));
        let log = crate::test_log::text();
        let line = |id: &str| {
            log.lines()
                .find(|line| line.contains(id))
                .unwrap_or_default()
                .to_owned()
        };
        let ran = line("log-call-ok");
        assert!(ran.contains(" INFO "), "{log}");
        assert!(
            ran.contains("assistant tool draft.query (log-call-ok) ran in"),
            "{log}"
        );
        let refused = line("log-call-failed");
        assert!(refused.contains(" WARN "), "{log}");
        assert!(
            refused.contains("mcp tool draft.query (log-call-failed) failed"),
            "{log}"
        );
        assert!(refused.contains("bad-start"), "{log}");
        assert!(refused.len() < 600, "the error is cut: {refused}");
        assert!(!log.contains("args-stay-out"), "{log}");
        let mut desktop = shell();
        let none = desktop.run_agent_tool(
            &ToolCall {
                id: "log-call-no-project".to_owned(),
                ..ok
            },
            &[],
        );
        assert!(none.outcome.is_error);
        let log = crate::test_log::text();
        assert!(
            log.contains("assistant tool draft.query (log-call-no-project) failed"),
            "{log}"
        );
    }

    /// The bytes of standard base64 text, as a picture holds its file.
    fn from_base64(text: &str) -> Vec<u8> {
        let value = |letter: u8| -> u32 {
            match letter {
                b'A'..=b'Z' => u32::from(letter - b'A'),
                b'a'..=b'z' => u32::from(letter - b'a') + 26,
                b'0'..=b'9' => u32::from(letter - b'0') + 52,
                b'+' => 62,
                b'/' => 63,
                _ => panic!("not base64: {letter}"),
            }
        };
        let mut bytes = Vec::new();
        for group in text.as_bytes().chunks(4) {
            let letters: Vec<u8> = group.iter().copied().filter(|&l| l != b'=').collect();
            let mut bits = 0;
            for &letter in &letters {
                bits = bits << 6 | value(letter);
            }
            bits <<= 6 * (4 - letters.len());
            let whole = [(bits >> 16) as u8, (bits >> 8) as u8, bits as u8];
            bytes.extend_from_slice(&whole[..letters.len() - 1]);
        }
        bytes
    }

    #[test]
    fn the_assistant_looks_at_a_frame_without_moving_the_playhead() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.tracks[0].id = TrackId::new("main");
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "missing", TimeRange::new(0, 2_000_000)));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        // No project: there is nothing to draw, and no picture.
        let none = desktop
            .run_agent_tool(&call("player.look", ""), &[])
            .outcome;
        assert!(none.is_error);
        assert_eq!(none.picture, None);
        desktop.open_folder(&temp.path).unwrap();
        desktop.seek(Micros(500_000));
        let revision = desktop.session().unwrap().revision();

        // At the playhead: the 1920 by 1080 canvas, 480 on its short side.
        let here = desktop
            .run_agent_tool(&call("player.look", ""), &[])
            .outcome;
        assert!(!here.is_error, "{}", here.content);
        assert_eq!(
            here.content,
            "frame at 500000, 853x480: the picture is with this result"
        );
        let picture = here.picture.unwrap();
        assert_eq!(picture.media_type, "image/jpeg");
        let file = from_base64(&picture.data);
        let info = cutlass_jpeg::read_jpeg_info(&file).unwrap();
        assert_eq!((info.width, info.height), (853, 480));
        // A frame for a look is small to send.
        assert!(file.len() < 200_000, "{} bytes", file.len());

        // At a time: that time is named, and nothing moved or changed.
        let there = desktop
            .run_agent_tool(&call("player.look", "1500000"), &[])
            .outcome;
        assert!(
            there.content.starts_with("frame at 1500000, 853x480"),
            "{}",
            there.content
        );
        assert!(there.picture.is_some());
        assert_eq!(desktop.playhead(), Micros(500_000));
        assert_eq!(desktop.session().unwrap().revision(), revision);
        assert!(!desktop.can_undo());

        // Past the last clip is refused, with no picture.
        let late = desktop
            .run_agent_tool(&call("player.look", "2000001"), &[])
            .outcome;
        assert!(late.is_error);
        assert_eq!(late.picture, None);

        // The look shows the project as it is now: a red, tall canvas is
        // 480 wide and red.
        let tall = json!({
            "expected_revision": revision,
            "requests": [
                { "op": "set_canvas_background", "color": "#ff0000" },
                { "op": "set_canvas_size", "width": 1080, "height": 1920, "ratio": "9:16" },
            ],
        });
        let set = desktop
            .run_agent_tool(&call("draft.apply", &tall.to_string()), &[])
            .outcome;
        assert!(!set.is_error, "{}", set.content);
        let looked = desktop
            .run_agent_tool(&call("player.look", "0"), &[])
            .outcome;
        assert_eq!(
            looked.content,
            "frame at 0, 480x853: the picture is with this result"
        );
        let file = from_base64(&looked.picture.unwrap().data);
        let mut decoder = cutlass_jpeg::JpegDecoder::open(&cutlass_decode::CodecParams::video(
            CodecId::Jpeg,
            1,
            1,
        ))
        .unwrap();
        let packet = cutlass_decode::Packet::video(file, 0, 1, 30, true);
        let pictures = cutlass_decode::Decoder::decode_picture(&mut decoder, &packet).unwrap();
        let image = &pictures[0].image;
        assert_eq!((image.width, image.height), (480, 853));
        let middle = (853 / 2 * 480 + 240) * 3;
        let pixel = &image.samples[middle..middle + 3];
        assert!(
            pixel[0] > 200 && pixel[1] < 60 && pixel[2] < 60,
            "the middle of the frame is {pixel:?}"
        );
    }

    #[test]
    fn a_job_that_lands_as_a_call_begins_keeps_its_edit() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.tracks[0].id = TrackId::new("main");
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "missing", TimeRange::new(0, 2_000_000)));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let read = desktop.revision().unwrap();
        // A job of the user's has finished and waits to land: its landing
        // edits the project.
        let (done, finished) = std::sync::mpsc::channel();
        desktop
            .start_job("Rename", move |_| {
                let _ = done.send(());
                Box::new(|shell: &mut crate::shell::Shell| shell.set_project_name("landed"))
            })
            .unwrap();
        finished.recv().unwrap();
        // Its thread hands the landing over right after it says so.
        std::thread::sleep(std::time::Duration::from_millis(200));
        // The assistant writes on the revision it read before the landing.
        let split = |revision: u64| {
            json!({
                "expected_revision": revision,
                "requests": [{
                    "op": "split", "segment_id": "a", "at": 1_000_000, "right_id": "b",
                }],
            })
            .to_string()
        };
        let stale = desktop
            .run_agent_tool(&call("draft.apply", &split(read)), &[])
            .outcome;
        // The landing came first, so the write is on a revision that has
        // moved: it is refused, and the landed edit is still there.
        assert!(desktop.job().is_none(), "the job landed in the call");
        assert!(stale.is_error, "{}", stale.content);
        assert!(
            stale.content.contains("does not match"),
            "{}",
            stale.content
        );
        assert_eq!(desktop.draft().unwrap().name, "landed");
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 1);
        // Read again, and both edits hold, each its own undo step.
        let landed = desktop.revision().unwrap();
        assert_eq!(landed, read + 1);
        let fresh = desktop
            .run_agent_tool(&call("draft.apply", &split(landed)), &[])
            .outcome;
        assert!(!fresh.is_error, "{}", fresh.content);
        assert_eq!(desktop.draft().unwrap().name, "landed");
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 2);
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().name, "landed");
        assert_eq!(desktop.draft().unwrap().tracks[0].segments.len(), 1);
    }

    #[test]
    fn the_assistant_reads_edits_and_moves_the_playhead_in_the_window() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.tracks[0].id = TrackId::new("main");
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "missing", TimeRange::new(0, 2_000_000)));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        let none = desktop
            .run_agent_tool(&call("draft.query", "project"), &[])
            .outcome;
        assert!(none.is_error);
        desktop.open_folder(&temp.path).unwrap();

        let read = desktop
            .run_agent_tool(&call("draft.query", "project"), &[])
            .outcome;
        assert!(!read.is_error, "{}", read.content);
        let revision: u64 = read
            .content
            .split_whitespace()
            .find_map(|word| word.strip_prefix("revision="))
            .and_then(|value| value.parse().ok())
            .unwrap();

        let split = json!({
            "expected_revision": revision,
            "requests": [{
                "op": "split",
                "segment_id": "a",
                "at": 500_000,
                "right_id": "b",
            }],
        });
        let applied = desktop
            .run_agent_tool(&call("draft.apply", &split.to_string()), &[])
            .outcome;
        assert!(!applied.is_error, "{}", applied.content);
        let count =
            |desktop: &crate::shell::Shell| desktop.draft().unwrap().tracks[0].segments.len();
        assert_eq!(count(&desktop), 2);
        // The window undoes the assistant's edit like its own.
        desktop.undo().unwrap();
        assert_eq!(count(&desktop), 1);

        let stale = desktop
            .run_agent_tool(&call("draft.apply", &split.to_string()), &[])
            .outcome;
        assert!(stale.is_error, "a stale revision is refused");
        // A combo sent again with its request id is answered as the first
        // time, and runs once.
        let named = json!({
            "expected_revision": desktop.session().unwrap().revision(),
            "request_id": "once",
            "requests": [{"op": "set_project_name", "name": "named once"}],
        });
        let first = desktop
            .run_agent_tool(&call("draft.apply", &named.to_string()), &[])
            .outcome;
        assert!(!first.is_error, "{}", first.content);
        let revision = desktop.session().unwrap().revision();
        let again = desktop
            .run_agent_tool(&call("draft.apply", &named.to_string()), &[])
            .outcome;
        assert_eq!(again, first);
        assert_eq!(desktop.session().unwrap().revision(), revision);

        let seek = desktop
            .run_agent_tool(&call("player.seek", "1000000"), &[])
            .outcome;
        assert!(!seek.is_error, "{}", seek.content);
        assert_eq!(desktop.playhead(), Micros(1_000_000));

        // Replacing a file waits for the user's allow, and touches nothing
        // before it.
        let taken = temp.path.join("taken.png");
        std::fs::write(&taken, b"old").unwrap();
        let replace = call("export.start", &format!("replace {}", taken.display()));
        let asked = desktop.run_agent_tool(&replace, &[]);
        assert!(asked.outcome.is_error);
        let wanted = cutlass_agent::ApprovalAction::ExportReplace {
            path: taken.display().to_string(),
        };
        assert_eq!(asked.wants, Some(wanted.clone()));
        assert_eq!(std::fs::read(&taken).unwrap(), b"old");
        let allowed = desktop.run_agent_tool(&replace, &[wanted]);
        assert!(allowed.wants.is_none());
        assert!(!allowed.outcome.is_error, "{}", allowed.outcome.content);
        assert_ne!(
            std::fs::read(&taken).unwrap(),
            b"old",
            "the still was written"
        );
        // A new file that is taken is refused without asking.
        let new = desktop.run_agent_tool(
            &call("export.start", &format!("new {}", taken.display())),
            &[],
        );
        assert!(new.wants.is_none());
        assert!(new.outcome.is_error);
        let settings = desktop
            .run_agent_tool(&call("settings.get", ""), &[])
            .outcome;
        assert!(!settings.is_error, "{}", settings.content);

        // A settings change lands in the window's settings and its file.
        let file = temp.path.join("settings-home").join("settings.json");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        desktop.keep_settings_file(file.clone(), 0);
        let set = desktop
            .run_agent_tool(
                &call(
                    "settings.set",
                    r#"{"expected_generation":0,"changes":{"step_cap":16}}"#,
                ),
                &[],
            )
            .outcome;
        assert!(!set.is_error, "{}", set.content);
        assert_eq!(desktop.settings().step_cap, 16);
        assert_eq!(cutlass_settings::load(&file).unwrap().settings.step_cap, 16);
        // Turning on the cloud model waits for the user's allow.
        let cloud = desktop.run_agent_tool(
            &call(
                "settings.set",
                r#"{"expected_generation":1,"changes":{"model":{"cloud":true}}}"#,
            ),
            &[],
        );
        assert_eq!(
            cloud.wants,
            Some(cutlass_agent::ApprovalAction::EnableCloudModel)
        );
        assert!(!desktop.settings().model.cloud);
    }

    #[test]
    fn the_assistant_follows_a_movie_export_to_its_end() {
        let temp = Temp::new();
        // A fifth of a second of blue, 64 by 32.
        let mut draft = Draft::empty("draft");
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
        draft.tracks[0]
            .segments
            .push(Segment::new("blue", "color", TimeRange::new(0, 200_000)));
        draft.duration = Micros(200_000);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        // A still is written at once, and the start says so.
        let still = temp.path.join("frame.png");
        let frame = desktop
            .run_agent_tool(
                &call("export.start", &format!("new {}", still.display())),
                &[],
            )
            .outcome;
        assert_eq!(
            frame.content,
            format!("job=export-1 finished: wrote {}", still.display())
        );
        // A movie is a job: the start names it and a poll follows it.
        let movie = temp.path.join("cut.mp4");
        let started = desktop
            .run_agent_tool(
                &call("export.start", &format!("new {}", movie.display())),
                &[],
            )
            .outcome;
        assert_eq!(started.content, "job=export-2", "{}", started.content);
        let until = std::time::Instant::now() + std::time::Duration::from_secs(120);
        let polled = loop {
            let polled = desktop
                .run_agent_tool(&call("export.poll", "export-2"), &[])
                .outcome;
            if polled.content != "pending" || std::time::Instant::now() > until {
                break polled;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        assert!(!polled.is_error, "{}", polled.content);
        assert_eq!(
            polled.content,
            format!("finished: wrote {}", movie.display())
        );
        assert_eq!(&std::fs::read(&movie).unwrap()[4..8], b"ftyp");
        // An older job is not this one, and an ending that is neither a
        // still nor a movie is refused before anything is written.
        let old = desktop
            .run_agent_tool(&call("export.poll", "export-1"), &[])
            .outcome;
        assert!(old.is_error, "{}", old.content);
        let photo = temp.path.join("frame.jpg");
        let refused = desktop
            .run_agent_tool(
                &call("export.start", &format!("new {}", photo.display())),
                &[],
            )
            .outcome;
        assert!(refused.is_error && refused.content.contains(".png"));
        assert!(!photo.exists());

        // The assistant starts another movie and does not ask after it.
        // It finishes, and then the user exports a file of their own: a
        // poll still answers for the assistant's file, where it answered
        // with whatever the window said of the last export.
        let second = temp.path.join("second.mp4");
        let started = desktop
            .run_agent_tool(
                &call("export.start", &format!("new {}", second.display())),
                &[],
            )
            .outcome;
        assert_eq!(started.content, "job=export-3", "{}", started.content);
        crate::shell::tests::land_job(&mut desktop);
        assert_eq!(&std::fs::read(&second).unwrap()[4..8], b"ftyp");
        let own = temp.path.join("the users own.mp4");
        desktop
            .export(crate::shell::ExportRequest {
                path: own.clone(),
                codec: CodecId::H264,
                ..crate::shell::ExportRequest::default()
            })
            .unwrap();
        crate::shell::tests::land_job(&mut desktop);
        assert_eq!(desktop.exported(), Some(own.as_path()));
        let polled = desktop
            .run_agent_tool(&call("export.poll", "export-3"), &[])
            .outcome;
        assert!(!polled.is_error, "{}", polled.content);
        assert_eq!(
            polled.content,
            format!("finished: wrote {}", second.display())
        );
        // An export that was stopped says so, in its own words.
        let third = temp.path.join("third.mp4");
        let started = desktop
            .run_agent_tool(
                &call("export.start", &format!("new {}", third.display())),
                &[],
            )
            .outcome;
        assert_eq!(started.content, "job=export-4", "{}", started.content);
        desktop.cancel_job();
        crate::shell::tests::land_job(&mut desktop);
        let stopped = desktop
            .run_agent_tool(&call("export.poll", "export-4"), &[])
            .outcome;
        assert!(stopped.is_error, "{}", stopped.content);
        assert_eq!(stopped.content, "the export stopped before it finished");
    }

    #[test]
    fn the_assistant_tracks_as_a_window_job_and_hears_its_errors() {
        let temp = Temp::new();
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        draft.materials.videos.push(cutlass_model::MaterialVideo {
            id: "m".into(),
            width: 1920,
            height: 1080,
            path: "missing.mp4".into(),
            ..cutlass_model::MaterialVideo::default()
        });
        draft.tracks[0]
            .segments
            .push(Segment::new("v", "m", TimeRange::new(0, 2_000_000)));
        let mut lane = cutlass_model::Track::main("stickers");
        lane.kind = cutlass_model::TrackType::Sticker;
        lane.segments
            .push(Segment::new("s", "m", TimeRange::new(0, 2_000_000)));
        draft.tracks.push(lane);
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let ask = |target: &str| {
            json!({
                "target": target,
                "at_us": 500_000,
                "box": [-0.2, 0.2, 0.2, -0.2],
                "followers": ["s"],
            })
            .to_string()
        };
        let refused = desktop
            .run_agent_tool(&call("track.start", &ask("s")), &[])
            .outcome;
        assert!(refused.is_error, "a sticker is not tracked");
        assert!(
            refused.content.contains("video clip"),
            "{}",
            refused.content
        );

        let started = desktop
            .run_agent_tool(&call("track.start", &ask("v")), &[])
            .outcome;
        assert!(!started.is_error, "{}", started.content);
        let job = started
            .content
            .strip_prefix("job=")
            .and_then(|rest| rest.split_whitespace().next())
            .unwrap()
            .to_owned();
        // The file is missing, so the job ends with that, and the poll says so.
        let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let polled = loop {
            let polled = desktop
                .run_agent_tool(&call("track.poll", &job), &[])
                .outcome;
            if polled.content != "pending" || std::time::Instant::now() > until {
                break polled;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        assert!(polled.is_error, "{}", polled.content);
        assert!(
            polled.content.contains("could not be opened"),
            "{}",
            polled.content
        );
        let again = desktop
            .run_agent_tool(&call("track.poll", &job), &[])
            .outcome;
        assert!(again.is_error && again.content.contains("unknown tracking job"));
        assert!(
            desktop
                .draft()
                .unwrap()
                .materials
                .video_trackings
                .is_empty()
        );
    }
}
