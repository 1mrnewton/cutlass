//! `sync.start` and `sync.poll`: put clips of one moment on one clock.
//!
//! The host listens to the clips and says where each starts; this side
//! reads the ask, checks its clips and writes the answer. Neither tool
//! changes the draft: the answer holds the `angles` of a
//! `create_multicam` request and the requests that move the clips instead.

use std::collections::{BTreeMap, HashSet};

use cutlass_session::{Draft, NewAngle, Request, SegmentId};

use crate::tools::{Invocation, Speech, ToolError};

/// The most clips one sync takes, as in the window.
pub const MOST_SYNC_CLIPS: usize = 64;

/// The answer of a host that cannot listen to clips.
pub(crate) const NO_SYNC: &str = "this Cutlass cannot line clips up here; in the window, select \
     the clips, right-click one and choose Sync by sound or New multi-camera clip";

/// Clips to put on one clock: two or more, each once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SyncAsk {
    pub clips: Vec<SegmentId>,
}

/// A sync this registry started, and the revision it read the clips at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SyncJob {
    pub id: String,
    pub revision: u64,
}

/// Where one clip starts on the clock all the clips share, and why.
#[derive(Clone, Debug, PartialEq)]
pub struct SyncedClip {
    pub segment_id: SegmentId,
    /// In microseconds; the earliest clip starts at 0.
    pub start_us: i64,
    /// What placed it: `sound`, `timecode`, `created` or `start`, as an
    /// angle's `sync` says it.
    pub method: String,
    /// From 0 to 1; `None` for the clip the others were matched to.
    pub confidence: Option<f64>,
    /// How much faster its clock runs than the reference's, in parts per
    /// million, when it could be measured.
    pub drift_ppm: Option<f64>,
    /// Sound or timecode ties it to the others. Otherwise its place is a
    /// guess.
    pub sure: bool,
    /// The reason in plain words.
    pub reason: String,
}

/// What a finished sync found.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Synced {
    /// The clip the others were matched to.
    pub reference: SegmentId,
    pub clips: Vec<SyncedClip>,
    /// Asked for, but not lined up, each with why.
    pub left_out: Vec<(SegmentId, String)>,
    /// The angles of a multi-camera clip of these clips. Empty when there
    /// is none to make.
    pub angles: Vec<NewAngle>,
    /// The angle to hear all through.
    pub sound: Option<String>,
    /// The requests that move the clips into step instead, for one
    /// `draft.apply`.
    pub moves: Vec<Request>,
    /// Lined up, but not in `moves`, each with why.
    pub not_moved: Vec<(SegmentId, String)>,
    /// How much of its beginning `moves` cuts off a clip that started
    /// before the timeline does, in microseconds.
    pub trimmed: Vec<(SegmentId, i64)>,
}

/// Reads `{"clips":["<id>", ...]}`. A clip named twice counts once.
pub(crate) fn parse(arguments: &str) -> Result<Invocation, ToolError> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Sync {
        clips: Vec<String>,
    }
    let sync: Sync = serde_json::from_str(arguments)
        .map_err(|error| ToolError::BadArguments(format!("sync.start needs JSON: {error}")))?;
    let mut seen = HashSet::new();
    let clips: Vec<SegmentId> = sync
        .clips
        .into_iter()
        .filter(|id| seen.insert(id.clone()))
        .map(SegmentId::new)
        .collect();
    if clips.len() < 2 {
        return Err(ToolError::BadArguments(
            "sync.start needs the ids of two or more clips of the same moment".to_owned(),
        ));
    }
    if clips.len() > MOST_SYNC_CLIPS {
        return Err(ToolError::BadArguments(format!(
            "sync.start takes up to {MOST_SYNC_CLIPS} clips at a time, and {} were given",
            clips.len()
        )));
    }
    Ok(Invocation::SyncStart(SyncAsk { clips }))
}

/// Starts the job once every clip is on the timeline.
pub(crate) fn start(
    draft: &Draft,
    revision: u64,
    host: &mut impl Speech,
    jobs: &mut BTreeMap<String, SyncJob>,
    ask: &SyncAsk,
) -> Result<String, ToolError> {
    let known: HashSet<&SegmentId> = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .map(|segment| &segment.id)
        .collect();
    if let Some(id) = ask.clips.iter().find(|id| !known.contains(id)) {
        return Err(ToolError::BadArguments(format!(
            "sync.start: no clip has the id {id}"
        )));
    }
    let id = host.line_up(ask).map_err(ToolError::Host)?;
    let answer = format!("job={id} revision={revision}");
    jobs.insert(id.clone(), SyncJob { id, revision });
    Ok(answer)
}

/// What the job `job_id` found. A finished one can be read again until the
/// draft moves.
pub(crate) fn poll(
    revision: u64,
    host: &mut impl Speech,
    jobs: &mut BTreeMap<String, SyncJob>,
    job_id: &str,
) -> Result<String, ToolError> {
    let Some(job) = jobs.get(job_id) else {
        return Err(ToolError::SyncUnknown {
            job_id: job_id.to_owned(),
        });
    };
    let started = job.revision;
    let polled = host.lined_up(job_id);
    if revision != started {
        jobs.remove(job_id);
        return Ok("stale".to_owned());
    }
    match polled {
        Ok(Some(synced)) => answer(revision, &synced),
        Ok(None) => Ok("pending".to_owned()),
        Err(error) => {
            jobs.remove(job_id);
            Err(ToolError::Host(error))
        }
    }
}

/// One line a clip, then the JSON to pass on.
fn answer(revision: u64, synced: &Synced) -> Result<String, ToolError> {
    let mut lines = vec![format!(
        "revision={revision} reference={}",
        synced.reference
    )];
    for clip in &synced.clips {
        let mut line = format!(
            "clip={} start={} method={}",
            clip.segment_id, clip.start_us, clip.method
        );
        if let Some(confidence) = clip.confidence {
            line.push_str(&format!(" confidence={confidence:.2}"));
        }
        if let Some(drift) = clip.drift_ppm {
            line.push_str(&format!(" drift_ppm={drift:.1}"));
        }
        let sure = if clip.sure { "yes" } else { "guess" };
        line.push_str(&format!(" sure={sure} reason={}", clip.reason));
        lines.push(line);
    }
    for (id, why) in &synced.left_out {
        lines.push(format!("left_out={id} reason={why}"));
    }
    if !synced.angles.is_empty() {
        lines.push(format!("angles={}", json(&synced.angles)?));
        if let Some(sound) = &synced.sound {
            lines.push(format!("sound={sound}"));
        }
    }
    lines.push(format!("moves={}", json(&synced.moves)?));
    for (id, early) in &synced.trimmed {
        lines.push(format!(
            "trimmed={id} by={early} reason=it began that long before the timeline starts, so \
             moves cuts that much off its beginning"
        ));
    }
    for (id, why) in &synced.not_moved {
        lines.push(format!("not_moved={id} reason={why}"));
    }
    Ok(lines.join("\n"))
}

fn json<T: serde::Serialize>(value: &T) -> Result<String, ToolError> {
    serde_json::to_string(value)
        .map_err(|error| ToolError::Host(format!("the sync could not be written: {error}")))
}
