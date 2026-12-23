//! The host a case runs on: what the desktop is to the assistant, with no
//! window, no files and no models behind it.
//!
//! The draft, the settings file, the skills, the catalog and the sandbox
//! are the product's own. The rest stands in for a machine: media files
//! are a table of what a probe would say, speech is a fixed list of words,
//! an export is only noted, and no frame is drawn. Everything the
//! assistant asked of it is kept in [`Asked`] for a case to check.

use std::cell::RefCell;
use std::rc::Rc;

use cutlass_agent::{
    ApprovalAction, Approver, Catalog, Export, HearAsk, McpError, McpTransport, Media, MediaInfo,
    Packages, Player, Speech, TrackAsk, Tracking,
};
use cutlass_model::{Draft, SegmentId, TrackPath};

/// A media file the host can probe.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct File {
    /// The whole path.
    pub path: &'static str,
    /// What a probe says of it.
    pub info: MediaInfo,
}

impl File {
    /// A video with sound.
    #[must_use]
    pub fn video(path: &'static str, seconds: i64, width: i32, height: i32) -> Self {
        Self {
            path,
            info: MediaInfo {
                kind: "video".to_owned(),
                duration_us: seconds * 1_000_000,
                width,
                height,
                streams: vec!["video".to_owned(), "audio".to_owned()],
                animations: Vec::new(),
            },
        }
    }
}

/// What the assistant asked of the host in one turn, in order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Asked {
    /// Each time the player was moved to, in microseconds.
    pub seeks: Vec<i64>,
    /// Each play (true) and pause (false).
    pub plays: Vec<bool>,
    /// How many frames it asked to look at.
    pub looks: u32,
    /// Each path it probed.
    pub probes: Vec<String>,
    /// Each stretch it asked to hear.
    pub hearings: Vec<HearAsk>,
    /// Each path it exported to.
    pub exports: Vec<String>,
    /// Each thing it needed the user to allow, in words.
    pub approvals: Vec<String>,
}

/// The stand-in machine. A clone shares what was asked.
#[derive(Clone, Debug, Default)]
pub struct Host {
    files: Rc<Vec<File>>,
    words: Rc<String>,
    asked: Rc<RefCell<Asked>>,
}

impl Host {
    /// A machine holding `files`, whose speech jobs hear `words`: one line
    /// a word, `<start_us> <end_us> <word>` on the timeline clock, as the
    /// desktop answers a speech poll.
    #[must_use]
    pub fn new(files: Vec<File>, words: &str) -> Self {
        Self {
            files: Rc::new(files),
            words: Rc::new(words.to_owned()),
            asked: Rc::default(),
        }
    }

    /// What was asked so far.
    #[must_use]
    pub fn asked(&self) -> Asked {
        self.asked.borrow().clone()
    }
}

impl Player for Host {
    fn seek(&mut self, time_us: i64) -> Result<(), String> {
        self.asked.borrow_mut().seeks.push(time_us);
        Ok(())
    }

    fn play(&mut self) -> Result<(), String> {
        self.asked.borrow_mut().plays.push(true);
        Ok(())
    }

    fn pause(&mut self) -> Result<(), String> {
        self.asked.borrow_mut().plays.push(false);
        Ok(())
    }

    fn look(
        &mut self,
        _time_us: Option<i64>,
        _short_side: Option<u32>,
    ) -> Result<cutlass_agent::Frame, String> {
        self.asked.borrow_mut().looks += 1;
        Err("this host cannot draw a frame".to_owned())
    }
}

impl Media for Host {
    fn probe(&mut self, path: &str) -> Result<MediaInfo, String> {
        self.asked.borrow_mut().probes.push(path.to_owned());
        self.files
            .iter()
            .find(|file| file.path == path)
            .map(|file| file.info.clone())
            .ok_or_else(|| format!("no file at {path}"))
    }
}

/// The one job a host with a fixed list of words runs.
const HEARING: &str = "hear-1";

impl Speech for Host {
    fn start(&mut self, ask: &HearAsk) -> Result<String, String> {
        if self.words.is_empty() {
            return Err("no speech model is on this machine".to_owned());
        }
        self.asked.borrow_mut().hearings.push(ask.clone());
        Ok(HEARING.to_owned())
    }

    fn poll(&mut self, job_id: &str) -> Result<Option<String>, String> {
        let asked = self.asked.borrow();
        let Some(ask) = asked.hearings.last().filter(|_| job_id == HEARING) else {
            return Err(format!("no speech job {job_id}"));
        };
        // Only the words inside the stretch that was asked for.
        let end = ask.start_us.saturating_add(ask.duration_us);
        let heard: Vec<&str> = self
            .words
            .lines()
            .filter(|line| {
                let mut parts = line.split_whitespace();
                let start = parts.next().and_then(|word| word.parse::<i64>().ok());
                let stop = parts.next().and_then(|word| word.parse::<i64>().ok());
                matches!((start, stop), (Some(start), Some(stop)) if start >= ask.start_us && stop <= end)
            })
            .collect();
        Ok(Some(heard.join("\n")))
    }
}

impl Tracking for Host {
    fn start(&mut self, _ask: &TrackAsk) -> Result<String, String> {
        Err("this host cannot follow a box".to_owned())
    }

    fn poll(&mut self, job_id: &str) -> Result<Option<TrackPath>, String> {
        Err(format!("no tracking job {job_id}"))
    }

    fn clip_path(&self, _draft: &Draft, _clip: &SegmentId, _path: &TrackPath) -> Option<TrackPath> {
        None
    }
}

impl Catalog for Host {
    fn search(&mut self, query: &str) -> Result<Vec<String>, String> {
        Ok(cutlass_editor::catalog_search(query))
    }
}

impl Packages for Host {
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

impl Export for Host {
    fn start(&mut self, ask: &cutlass_agent::ExportAsk) -> Result<String, String> {
        let mut asked = self.asked.borrow_mut();
        asked.exports.push(ask.path.clone());
        Ok(format!("export-{}", asked.exports.len()))
    }

    fn poll(&mut self, job_id: &str) -> Result<Option<String>, String> {
        let asked = self.asked.borrow();
        job_id
            .strip_prefix("export-")
            .and_then(|n| n.parse::<usize>().ok())
            .and_then(|n| asked.exports.get(n.checked_sub(1)?))
            .map(|path| Some(format!("wrote {path}")))
            .ok_or_else(|| format!("no export job {job_id}"))
    }
}

/// No one is at the window: what needs the user's yes is noted and refused.
impl Approver for Host {
    fn decide(&mut self, action: &ApprovalAction) -> bool {
        self.asked
            .borrow_mut()
            .approvals
            .push(format!("{action:?}"));
        false
    }
}

/// The user added no MCP server.
impl McpTransport for Host {
    fn call(
        &mut self,
        server_name: &str,
        _tool: &str,
        _arguments: &str,
    ) -> Result<String, McpError> {
        Err(McpError::Transport(format!(
            "no MCP server named {server_name} is on"
        )))
    }
}
