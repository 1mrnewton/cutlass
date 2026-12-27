//! The assistant's and `cutlass mcp`'s sync: put clips of one moment on one
//! clock, as a job, and answer where each starts and what to do with that.
//! Nothing here changes the project.

use std::collections::HashMap;
use std::path::PathBuf;

use cutlass_agent::{SyncAsk, Synced, SyncedClip};
use cutlass_editor::{
    MulticamPlan, SyncMoves, line_up_plan, multicam_angles, staying_clip, sync_requests,
};
use cutlass_model::{
    Draft, LinkageSettings, MaterialRef, SegmentId, SpeedMode, TrackId, TrackType,
};
use cutlass_speech::{LineUp, LineUpMiss, LineUpStage, Method, Take};

use super::{Shell, ShellError, locate};

/// The job's name while it runs.
const LABEL: &str = "Line up clips";
/// The finished syncs kept to be read again.
const KEPT: usize = 16;

/// The assistant's syncs, the newest last.
#[derive(Default)]
pub(super) struct AgentSyncs {
    started: u64,
    jobs: Vec<AgentSync>,
}

struct AgentSync {
    id: String,
    /// The project its clips are in.
    project: Option<PathBuf>,
    /// `None` while it runs.
    found: Option<Result<Synced, String>>,
}

/// Why the clip `id` cannot be lined up. `None` when nothing about it
/// itself says so.
pub(super) fn why_not(draft: &Draft, id: &SegmentId) -> Option<&'static str> {
    let found = draft
        .tracks
        .iter()
        .flat_map(|track| track.segments.iter().map(move |segment| (track, segment)))
        .find(|(_, segment)| segment.id == *id);
    let Some((track, segment)) = found else {
        return Some("it is not on the timeline");
    };
    let picture = matches!(track.kind, TrackType::Video | TrackType::Mixed);
    let no_file = match draft.materials.get(segment.material_id.as_str()) {
        Some(MaterialRef::Video(video)) if picture => {
            if video.is_still() {
                return Some("a photo has no moment it was filmed over");
            }
            video.path.is_empty()
        }
        Some(MaterialRef::Draft(compound)) if picture => {
            if compound.multicam.is_some() {
                return Some("it is a multi-camera clip already");
            }
            if compound.template {
                return Some("a template cannot be lined up");
            }
            compound.draft.is_none()
        }
        Some(MaterialRef::Audio(audio)) if track.kind == TrackType::Audio => audio.path.is_empty(),
        _ => return Some("only videos, compound clips and sounds can be lined up"),
    };
    let curve = segment.extra_material_refs.iter().any(|id| {
        let mut speeds = draft.materials.speeds.iter();
        speeds.any(|speed| speed.id == *id && speed.mode == SpeedMode::Curve)
    });
    if no_file {
        Some("it has no file")
    } else if segment.reverse {
        Some("it plays in reverse; turn that off first")
    } else if curve || (segment.speed - 1.0).abs() > 1.0e-9 {
        Some("it does not play at normal speed; set that back first")
    } else {
        None
    }
}

/// Every clip asked for that is not in `plan`, with why.
fn left_out(draft: &Draft, asked: &[SegmentId], plan: &MulticamPlan) -> Vec<(SegmentId, String)> {
    asked
        .iter()
        .filter(|id| !plan.takes.iter().any(|take| take.id == **id))
        .map(|id| {
            let why = why_not(draft, id)
                .unwrap_or("it is the sound taken off one of these cameras, and goes with it");
            (id.clone(), why.to_owned())
        })
        .collect()
}

/// Why fewer than two of the clips `asked` for can be lined up.
fn too_few(draft: &Draft, asked: &[SegmentId]) -> ShellError {
    let why: Vec<String> = asked
        .iter()
        .filter_map(|id| Some(format!("{id}: {}", why_not(draft, id)?)))
        .collect();
    ShellError::Unavailable(if why.is_empty() {
        "a camera and the sound taken off it are one clip, so there is nothing to line up"
            .to_owned()
    } else {
        format!(
            "fewer than two of the clips can be lined up ({})",
            why.join("; ")
        )
    })
}

/// Everything a finished line-up `up` of `plan` says, for `draft` as it was
/// when the job started. `lanes` are ids no track has.
fn synced(
    draft: &Draft,
    linkage: LinkageSettings,
    plan: &MulticamPlan,
    left_out: Vec<(SegmentId, String)>,
    up: &LineUp,
    mut lanes: Vec<TrackId>,
) -> Synced {
    let name = |at: usize| {
        plan.takes
            .get(at)
            .map_or("", |take| take.id.as_str())
            .to_owned()
    };
    let mut placed = super::multicam::placed(up);
    let first = placed.iter().map(|take| take.start).min().unwrap_or(0);
    for take in &mut placed {
        take.start = take.start.saturating_sub(first);
    }
    let mut clips = Vec::with_capacity(plan.takes.len());
    for (at, ((take, spot), found)) in plan.takes.iter().zip(&placed).zip(&up.clips).enumerate() {
        let against = found.against.map(name).unwrap_or_default();
        let mut reason = if take.path.is_empty() {
            "a compound clip has no file of its own to line up by; placed at the start, to be \
             moved by hand"
                .to_owned()
        } else if found.method == Method::Reference {
            "the others were matched to it".to_owned()
        } else if let Some(why) = found.reason() {
            why
        } else if spot.sure {
            format!("its sound matches that of {against}")
        } else {
            format!("its sound matches that of {against}, whose own place is a guess")
        };
        if let Some(drift) = found.drift.filter(cutlass_speech::Drift::worth_saying) {
            reason.push_str(&format!(
                "; its clock and that of {against} part by {} ms at the ends",
                (drift.apart + 500) / 1_000
            ));
        }
        clips.push(SyncedClip {
            segment_id: take.id.clone(),
            start_us: spot.start,
            method: match found.method {
                Method::Reference => "reference",
                Method::Sound => "sound",
                Method::Timecode => "timecode",
                Method::Created => "created",
                Method::Start => "start",
            }
            .to_owned(),
            confidence: spot.confidence,
            drift_ppm: spot.drift_ppm,
            sure: spot.sure || at == up.reference,
            reason,
        });
    }
    let made = plan
        .has_picture()
        .then(|| multicam_angles(plan, &placed))
        .flatten();
    let (moves, not_moved) = moves(draft, linkage, plan, up, || {
        lanes.pop().unwrap_or_else(|| TrackId::new("track-sync"))
    });
    Synced {
        reference: SegmentId::new(name(up.reference)),
        clips,
        left_out,
        sound: made.as_ref().and_then(|made| made.sound.clone()),
        angles: made.map(|made| made.angles).unwrap_or_default(),
        moves: moves.requests,
        not_moved,
        trimmed: moves.trimmed,
    }
}

/// The requests that line the clips up on their own tracks, moving only
/// those surely in step with the one that stays, and why the rest stay.
fn moves(
    draft: &Draft,
    linkage: LinkageSettings,
    plan: &MulticamPlan,
    up: &LineUp,
    fresh: impl FnMut() -> TrackId,
) -> (SyncMoves, Vec<(SegmentId, String)>) {
    // The most clips tied together; the reference's own when as many are.
    let mut sizes: HashMap<usize, usize> = HashMap::new();
    for clip in &up.clips {
        *sizes.entry(clip.group).or_default() += 1;
    }
    let own = up.clips.get(up.reference).map(|clip| clip.group);
    let group = sizes
        .iter()
        .max_by_key(|(group, size)| (**size, Some(**group) == own, std::cmp::Reverse(**group)))
        .map(|(group, _)| *group);
    let ids = |tied: bool| -> Vec<SegmentId> {
        plan.takes
            .iter()
            .zip(&up.clips)
            .filter(|(_, clip)| (Some(clip.group) == group) == tied)
            .map(|(take, _)| take.id.clone())
            .collect()
    };
    let tied = ids(true);
    let guess = "how it sits beside the others is a guess".to_owned();
    let mut stay: Vec<(SegmentId, String)> = ids(false)
        .into_iter()
        .map(|id| (id, guess.clone()))
        .collect();
    let anchor = staying_clip(draft, &tied);
    let place = |id: &SegmentId| plan.takes.iter().position(|take| take.id == *id);
    let Some((anchor, at)) = anchor.and_then(|id| place(&id).map(|at| (id, at))) else {
        return (SyncMoves::default(), stay);
    };
    let mut shifts = Vec::new();
    for id in tied.iter().filter(|id| **id != anchor) {
        let Some(shift) = place(id).and_then(|other| up.surely_after(at, other)) else {
            stay.push((id.clone(), guess.clone()));
            continue;
        };
        if locate(draft, id).is_some_and(|(_, locked)| locked) {
            stay.push((id.clone(), "its track is locked".to_owned()));
        } else {
            shifts.push((id.clone(), shift));
        }
    }
    let moves = sync_requests(draft, linkage, &anchor, &shifts, fresh);
    stay.extend(moves.left.iter().map(|id| {
        let why = "all of it was recorded before the timeline starts".to_owned();
        (id.clone(), why)
    }));
    (moves, stay)
}

impl Shell {
    /// Start finding where the clips of `ask` start on one clock, as a job.
    /// Returns its id for [`Self::lined_up`].
    pub fn start_lining_up(&mut self, ask: &SyncAsk) -> Result<String, ShellError> {
        let draft = self.session_draft()?.clone();
        let plan = line_up_plan(&draft, &ask.clips).map_err(|_| too_few(&draft, &ask.clips))?;
        let mut takes = Vec::with_capacity(plan.takes.len());
        for take in &plan.takes {
            let path = if take.path.is_empty() {
                PathBuf::new()
            } else {
                self.sound_file(&take.path)?
            };
            // A clip whose file is gone would be placed by a guess.
            if !take.path.is_empty() && !path.is_file() {
                return Err(ShellError::Unavailable(format!(
                    "the file of {} is missing: {}",
                    take.id,
                    path.display()
                )));
            }
            takes.push(Take {
                path,
                range: take.range.clone(),
            });
        }
        let left_out = left_out(&draft, &ask.clips, &plan);
        let linkage = self.links_follow();
        self.refuse_busy()?;
        let lanes: Vec<TrackId> = (0..takes.len())
            .map(|_| TrackId::new(self.fresh("track")))
            .collect();
        let id = format!("sync-{}", self.agent_syncs.started + 1);
        let landed = id.clone();
        let readers = self.readers.clone();
        self.start_job(LABEL, move |progress| {
            let mut stage = None;
            let up = cutlass_speech::line_up(
                &readers,
                &takes,
                &mut |now, done| {
                    if stage != Some(now) {
                        stage = Some(now);
                        progress.stage(match now {
                            LineUpStage::Listening => "Listening to the clips",
                            LineUpStage::Matching => "Matching the sound",
                        });
                    }
                    progress.fraction(done);
                },
                &|| progress.cancelled(),
            );
            let found = match up {
                Ok(up) => Some(Ok(synced(&draft, linkage, &plan, left_out, &up, lanes))),
                Err(LineUpMiss::Cancelled) => None,
                Err(miss) => Some(Err(miss.to_string())),
            };
            Box::new(move |shell: &mut Shell| {
                let jobs = &mut shell.agent_syncs.jobs;
                if let Some(job) = jobs.iter_mut().find(|job| job.id == landed) {
                    job.found = found;
                }
                Ok(())
            })
        })?;
        let syncs = &mut self.agent_syncs;
        syncs.started += 1;
        if syncs.jobs.len() >= KEPT {
            syncs.jobs.remove(0);
        }
        syncs.jobs.push(AgentSync {
            id: id.clone(),
            project: self.path.clone(),
            found: None,
        });
        Ok(id)
    }

    /// What the sync `id` found: `None` while it still listens. It lands no
    /// job, as a landing may edit the project under a tool call.
    pub fn lined_up(&self, id: &str) -> Result<Option<Synced>, ShellError> {
        let miss = |words: String| Err(ShellError::Unavailable(words));
        let mut jobs = self.agent_syncs.jobs.iter();
        let Some(job) = jobs.find(|job| job.id == id && job.project == self.path) else {
            return miss(format!("no sync job {id} in this project"));
        };
        match &job.found {
            Some(Ok(found)) => Ok(Some(found.clone())),
            Some(Err(error)) => miss(error.clone()),
            None => match self.job() {
                Some(job)
                    if job.label == LABEL && job.stage != cutlass_i18n::t!("job-stopping") =>
                {
                    Ok(None)
                }
                _ => miss("the sync was stopped".to_owned()),
            },
        }
    }
}

#[cfg(test)]
mod tests;
