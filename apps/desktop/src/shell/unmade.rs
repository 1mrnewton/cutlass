//! What the clips play from that a job makes and the project still lacks:
//! Remove BG's mattes, AI remove's filled videos, the enhanced copies,
//! Relight's depth, Retouch's faces, Stabilize's camera paths, Auto
//! reframe's subjects and the voice tools' sounds.
//!
//! Each is made in the background once an edit asks for it. An export does
//! not wait for that: it makes what its range lacks on its own job, before
//! it draws, and names the clips it had to write without, so no clip goes
//! out short of what was asked for unsaid.

use std::path::{Path, PathBuf};

use cutlass_ai::clean_voice::fits;
use cutlass_encode::EncodeFactory;
use cutlass_eval::{
    EnhanceAsk, FacesAsk, MediaFile, MissingMatte, ModelClip, ReaderFactory, ReframeAsk,
    RelightAsk, RemoveAsk, StableAsk, VoiceAsk, camera_measured, drawn_files, heard_files,
    kept_faces, made_matte, missing_cameras, missing_copies, missing_depths, missing_faces,
    missing_mattes, missing_removed, missing_subjects, missing_voices,
};
use cutlass_model::{Draft, SegmentId, TimeRange};
use cutlass_store::{find_enhanced, find_relight, find_removed, load_subject_path};
use cutlass_vision::Part;

use super::matting::NotMade;
use super::{
    Shell, clean_voice, enhance, matting, reframe, relight, removal, retouch, select, stable,
};
use crate::jobs::Progress;

/// Why a clip lacks something nothing says more about.
const NOT_MADE: &str = "it could not be made";

/// What is wrong with a clip whose file is not there, to read before the
/// clip's name: it draws nothing and is silent.
const NOTHING_PLAYS: &str = "nothing plays in";
/// And with one whose file went or changed while it was read.
const MAY_BE_BROKEN: &str = "the picture or the sound may be broken in";

/// A file's size and when it was last written, to tell whether it changed.
type Stamp = (u64, Option<std::time::SystemTime>);

/// `path`'s stamp, or `None` when no file is there.
fn stamp(path: &Path) -> Option<Stamp> {
    let meta = std::fs::metadata(path)
        .ok()
        .filter(std::fs::Metadata::is_file)?;
    Some((meta.len(), meta.modified().ok()))
}

/// The files `draft` draws in the pictures of `pictures` and plays in the
/// sound of `sounds`, each clip once. What is only heard is no part of a
/// picture, and what is only seen no part of the sound.
fn played_files(
    draft: &Draft,
    root: Option<&Path>,
    pictures: &[&TimeRange],
    sounds: &[&TimeRange],
) -> Vec<MediaFile> {
    let drawn = pictures
        .iter()
        .flat_map(|range| drawn_files(draft, root, Some(range)));
    let heard = sounds
        .iter()
        .flat_map(|range| heard_files(draft, root, Some(range)));
    let mut files: Vec<MediaFile> = Vec::new();
    for file in drawn.chain(heard) {
        if !files.contains(&file) {
            files.push(file);
        }
    }
    files
}

/// How many files an answer names before it counts the rest: a project
/// moved without its footage lacks every one.
const FILES_NAMED: usize = 4;

/// One thing a clip lacks, by the clip's id.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Lacked {
    pub(super) segment_id: SegmentId,
    pub(super) ask: Ask,
}

/// What making it reads.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Ask {
    Matte(MissingMatte),
    Removed(RemoveAsk),
    Copy(EnhanceAsk),
    Depth(RelightAsk),
    Faces(FacesAsk),
    Camera(StableAsk),
    Subject(ReframeAsk),
    Voice(VoiceAsk),
}

impl Ask {
    /// The tool that asks for it, as the inspector names it.
    fn tool(&self) -> &'static str {
        match self {
            Self::Matte(missing) if missing.body => matting::SUBJECT_JOB,
            Self::Matte(_) => matting::MATTE_JOB,
            Self::Removed(_) => removal::REMOVE_JOB,
            Self::Copy(ask) => enhance::copy_job(ask),
            Self::Depth(_) => relight::RELIGHT_JOB,
            Self::Faces(_) => "Retouch",
            Self::Camera(_) => stable::STABILIZE_JOB,
            Self::Subject(_) => reframe::REFRAME_JOB,
            Self::Voice(_) => clean_voice::VOICE_JOB,
        }
    }

    /// What is wrong with a clip played without it, to read before the
    /// clip's name.
    fn without(&self) -> String {
        match self {
            Self::Matte(missing) if missing.body => "a body effect found no one in".to_owned(),
            Self::Matte(_) => "the background is still in".to_owned(),
            Self::Voice(_) => "the voice is not cleaned in".to_owned(),
            _ => format!("{} is missing from", self.tool()),
        }
    }

    /// The key it is remembered by once it could not be made.
    pub(super) fn failure_key(&self) -> String {
        match self {
            Self::Matte(missing) => matting::failure_key(&missing.ask),
            Self::Removed(ask) => removal::failure_key(ask),
            Self::Copy(ask) => enhance::failure_key(ask),
            Self::Depth(ask) => relight::failure_key(ask),
            Self::Faces(ask) => retouch::failure_key(ask),
            Self::Camera(ask) => stable::failure_key(ask),
            Self::Subject(ask) => reframe::failure_key(ask),
            Self::Voice(ask) => cutlass_ai::clean_voice::failure_key(ask),
        }
    }

    /// Whether the project at `root` has it by now.
    fn made(&self, root: &Path) -> bool {
        match self {
            Self::Matte(missing) => made_matte(root, &missing.ask).is_some(),
            Self::Removed(ask) => find_removed(root, &ask.key(), &ask.range).is_some(),
            Self::Copy(ask) => find_enhanced(root, &ask.key(), &ask.range).is_some(),
            Self::Depth(ask) => find_relight(root, &ask.key(), &ask.range).is_some(),
            Self::Faces(ask) => kept_faces(root, ask).is_some(),
            Self::Camera(ask) => camera_measured(root, ask),
            Self::Subject(ask) => load_subject_path(root, &ask.key()).is_some(),
            Self::Voice(ask) => ask.made(root),
        }
    }
}

impl Lacked {
    /// What an export that cannot wait says it is waiting for.
    pub(super) fn waiting(&self) -> String {
        let clip = &self.segment_id;
        match &self.ask {
            Ask::Matte(missing) if !missing.body => {
                format!("the background of {clip} is still being removed")
            }
            ask => format!("{} is still being made for {clip}", ask.tool()),
        }
    }
}

/// What `draft` lacks in the pictures of `pictures` and the sound of
/// `sounds`, each thing a clip lacks once.
fn lacked(
    draft: &Draft,
    root: &Path,
    pictures: &[&TimeRange],
    sounds: &[&TimeRange],
) -> Vec<Lacked> {
    let mut found: Vec<Lacked> = Vec::new();
    let mut add = |segment_id: SegmentId, ask: Ask| {
        let lacked = Lacked { segment_id, ask };
        if !found.contains(&lacked) {
            found.push(lacked);
        }
    };
    for range in pictures {
        let range = Some(*range);
        for missing in missing_mattes(draft, root, range) {
            add(missing.segment_id.clone(), Ask::Matte(missing));
        }
        for missing in missing_removed(draft, root, range) {
            add(missing.segment_id, Ask::Removed(missing.ask));
        }
        for missing in missing_copies(draft, root, range) {
            add(missing.segment_id, Ask::Copy(missing.ask));
        }
        for missing in missing_depths(draft, root, range) {
            add(missing.segment_id, Ask::Depth(missing.ask));
        }
        for missing in missing_faces(draft, root, range) {
            add(missing.segment_id, Ask::Faces(missing.ask));
        }
        for missing in missing_cameras(draft, root, range) {
            add(missing.segment_id, Ask::Camera(missing.ask));
        }
        for missing in missing_subjects(draft, root, range) {
            add(missing.segment_id, Ask::Subject(missing.ask));
        }
    }
    for range in sounds {
        for missing in missing_voices(draft, root, Some(range)) {
            add(missing.segment_id, Ask::Voice(missing.ask));
        }
    }
    found
}

impl Shell {
    /// What the pictures of `draft` in `pictures` and its sound in `sounds`
    /// play from that the project lacks: what a job can make, and the clips
    /// played without because none can.
    pub(super) fn wanted(
        &self,
        draft: &Draft,
        pictures: &[&TimeRange],
        sounds: &[&TimeRange],
    ) -> (Vec<Lacked>, Unmade) {
        let (mut wanted, mut unmade) = (Vec::new(), Unmade::default());
        for file in played_files(draft, self.path.as_deref(), pictures, sounds) {
            if file.is_missing() {
                unmade.add_file(&file, NOTHING_PLAYS, "its file is missing");
            }
        }
        let Some(root) = self.path.as_deref() else {
            return (wanted, unmade);
        };
        for lacked in lacked(draft, root, pictures, sounds) {
            match self.cannot_make(&lacked.ask) {
                None => wanted.push(lacked),
                Some(None) => {}
                Some(Some(reason)) => unmade.add(&lacked, &reason),
            }
        }
        (wanted, unmade)
    }

    /// Why no job can make `ask`; `None` when one can. `Some(None)` is a
    /// subject found as each frame is drawn, which needs none.
    fn cannot_make(&self, ask: &Ask) -> Option<Option<String>> {
        let no_model =
            |here: bool, name: &str| (!here).then(|| format!("{name} not on this machine"));
        let refused = match ask {
            Ask::Matte(missing) => {
                return self.why_not_made(missing).map(|why| match why {
                    NotMade::Live => None,
                    NotMade::NoModel => {
                        Some("the Remove BG model is not on this machine".to_owned())
                    }
                    NotMade::Failed => Some("its matte could not be made".to_owned()),
                });
            }
            Ask::Removed(_) => no_model(removal::remove_models_here(), "the AI remove models are"),
            Ask::Copy(ask) => enhance::copies_refused(std::slice::from_ref(ask)),
            Ask::Depth(_) => no_model(relight::depth_model_here(), "the Relight model is"),
            Ask::Faces(_) => no_model(retouch::face_detector_here(), "the face detector is"),
            Ask::Camera(_) => None,
            Ask::Subject(_) => no_model(relight::depth_model_here(), "the Auto reframe model is"),
            Ask::Voice(ask) => no_model(clean_voice::voice_model_here(), "the voice model is")
                .or_else(|| fits(ask).err().map(str::to_owned)),
        };
        refused
            .or_else(|| {
                self.matte_failed
                    .contains(&ask.failure_key())
                    .then(|| NOT_MADE.to_owned())
            })
            .map(Some)
    }

    /// What makes any of them from a job's own thread.
    pub(super) fn maker(&self, root: PathBuf) -> Maker {
        Maker {
            readers: self.readers.clone(),
            encoders: self.encoders.clone(),
            root,
        }
    }

    /// What an export of `draft` makes before it writes `pictures` and
    /// `sounds`.
    pub(super) fn export_makes(
        &self,
        draft: &Draft,
        pictures: &[&TimeRange],
        sounds: &[&TimeRange],
    ) -> ExportMakes {
        let (wanted, unmade) = self.wanted(draft, pictures, sounds);
        // An answer names the first few; the log has every one.
        for fault in &unmade.files {
            cutlass_logger::warn!("export: {fault}");
        }
        let watched = played_files(draft, self.path.as_deref(), pictures, sounds)
            .into_iter()
            .filter_map(|file| Some((stamp(&file.path)?, file)))
            .collect();
        ExportMakes {
            maker: self.path.clone().map(|root| self.maker(root)),
            wanted,
            unmade,
            watched,
            made: false,
            failed: Vec::new(),
            draft: cutlass_eval::has_model(draft).then(|| draft.clone()),
            pictures: pictures.iter().map(|range| (*range).clone()).collect(),
        }
    }
}

/// Makes what a clip lacks on a job's thread: that tool's own job, or an
/// export's that found it missing.
pub(super) struct Maker {
    pub(super) readers: ReaderFactory,
    pub(super) encoders: EncodeFactory,
    pub(super) root: PathBuf,
}

impl Maker {
    /// Make what `ask` names into the project, telling `progress` how it
    /// goes.
    ///
    /// # Errors
    ///
    /// Why it could not be made, or `None` when the job was stopped.
    fn make(&self, ask: &Ask, progress: &Progress) -> Result<(), Option<String>> {
        // Two clips may ask for the same thing.
        if ask.made(&self.root) {
            return Ok(());
        }
        match ask {
            Ask::Matte(missing) => self.matte(&missing.ask, progress),
            Ask::Removed(ask) => self.removed(ask, progress),
            Ask::Copy(ask) => self.copies(std::slice::from_ref(ask), progress),
            Ask::Depth(ask) => self.depth(ask, progress),
            Ask::Faces(ask) => {
                progress.stage(retouch::LOADING_DETECTOR);
                let detector =
                    select::load_detector(Part::Face).map_err(|error| Some(error.to_string()))?;
                self.faces(&detector, ask, progress)
            }
            Ask::Camera(ask) => self.camera(ask, progress),
            Ask::Subject(ask) => self.subject(ask, progress),
            Ask::Voice(ask) => self.voices(
                std::slice::from_ref(ask),
                &clean_voice::voice_models_root(),
                progress,
            ),
        }
    }
}

/// A job's error as [`Maker`] tells it.
pub(super) fn stopped_or_why(error: cutlass_ai::JobError) -> Option<String> {
    match error {
        cutlass_ai::JobError::Stopped => None,
        cutlass_ai::JobError::Failed(reason) => Some(reason),
    }
}

/// What an export lacks, made on its job before it draws.
pub(super) struct ExportMakes {
    maker: Option<Maker>,
    pub(super) wanted: Vec<Lacked>,
    pub(super) unmade: Unmade,
    /// The files the export plays that were there when it started, each as
    /// it was then.
    watched: Vec<(Stamp, MediaFile)>,
    made: bool,
    failed: Vec<String>,
    /// What is drawn, when it has a 3D model: only drawing it tells whether
    /// each one's file can be read.
    draft: Option<Draft>,
    pictures: Vec<TimeRange>,
}

impl ExportMakes {
    /// Make each one. One that cannot be made is named by [`Self::land`]
    /// and the export goes on; a stop ends the export.
    pub(super) fn make(
        mut self,
        progress: &Progress,
    ) -> (Self, Result<(), cutlass_export::ExportError>) {
        for lacked in std::mem::take(&mut self.wanted) {
            let Some(maker) = &self.maker else { break };
            match maker.make(&lacked.ask, progress) {
                Ok(()) => self.made = true,
                Err(None) => return (self, Err(cutlass_export::ExportError::Cancelled)),
                Err(Some(reason)) => {
                    cutlass_logger::error!("export: {}: {reason}", lacked.ask.tool());
                    self.unmade.add(&lacked, &reason);
                    self.failed.push(lacked.ask.failure_key());
                }
            }
        }
        (self, Ok(()))
    }

    /// Keep what the export found: what failed is not tried again, and the
    /// preview draws with what was made. The clips it was written without.
    pub(super) fn land(mut self, shell: &mut Shell) -> Unmade {
        if let Some(draft) = &self.draft {
            let pictures: Vec<&TimeRange> = self.pictures.iter().collect();
            shell.name_undrawn_models(draft, &pictures, &mut self.unmade);
        }
        shell.matte_failed.extend(self.failed);
        if self.made {
            shell.redraw_preview();
        }
        // A file that went or changed while the export read it: what was
        // written from it cannot be trusted, and nothing else says so.
        for (before, file) in &self.watched {
            let reason = match stamp(&file.path) {
                None => "its file was moved or deleted during the export",
                Some(after) if after != *before => "its file changed during the export",
                Some(_) => continue,
            };
            if let Some(fault) = self.unmade.add_file(file, MAY_BE_BROKEN, reason) {
                cutlass_logger::warn!("export: {fault}");
            }
        }
        self.unmade
    }
}

/// The clips a picture or a file was made without something they ask for:
/// their background still in, not relit, their voice not cleaned, their 3D
/// model not there.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Unmade {
    parts: Vec<Without>,
    /// The files that are gone or changed, each with the clips that play
    /// it, read after the rest.
    files: Vec<FileFault>,
}

/// One file that is gone or changed, and the clips that play it. Each file
/// is its own entry: two clips with two lost files are two faults, and a
/// file that went is not said to have changed.
#[derive(Clone, Debug, PartialEq, Eq)]
struct FileFault {
    /// What is wrong with the clips, to read before their names.
    what: &'static str,
    clips: Vec<SegmentId>,
    /// What happened to the file.
    reason: &'static str,
    path: PathBuf,
}

impl std::fmt::Display for FileFault {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let clips = super::offscreen::named(&self.clips);
        let (what, reason) = (self.what, self.reason);
        write!(
            formatter,
            "{what} {clips} ({reason}: {})",
            self.path.display()
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Without {
    /// What is wrong with them, to read before their names.
    what: String,
    clips: Vec<SegmentId>,
    /// Why the first of them lacks it.
    reason: String,
}

impl Unmade {
    /// Name `lacked`'s clip, played without it because of `reason`.
    pub(super) fn add(&mut self, lacked: &Lacked, reason: &str) {
        name(
            &mut self.parts,
            lacked.ask.without(),
            &lacked.segment_id,
            reason,
        );
    }

    /// Name `clip`, whose 3D model is not in the picture because of
    /// `reason`.
    pub(super) fn add_model(&mut self, clip: &ModelClip, reason: &str) {
        // Said once: a model with no file is not named for the file too.
        for fault in &mut self.files {
            if fault.what == NOTHING_PLAYS {
                fault.clips.retain(|named| *named != clip.id);
            }
        }
        self.files.retain(|fault| !fault.clips.is_empty());
        let what = format!("{} is not shown in", clip.name());
        name(&mut self.parts, what, &clip.id, reason);
    }

    /// Name the clip that plays `file`: `what` is wrong with it, because of
    /// `reason`, which the file's place follows. The fault it is now part
    /// of, or `None` when the clip was already named for it.
    fn add_file(
        &mut self,
        file: &MediaFile,
        what: &'static str,
        reason: &'static str,
    ) -> Option<&FileFault> {
        let same = |fault: &FileFault| {
            fault.what == what && fault.reason == reason && fault.path == file.path
        };
        let at = match self.files.iter().position(same) {
            Some(at) if self.files[at].clips.contains(&file.segment_id) => return None,
            Some(at) => {
                self.files[at].clips.push(file.segment_id.clone());
                at
            }
            None => {
                self.files.push(FileFault {
                    what,
                    clips: vec![file.segment_id.clone()],
                    reason,
                    path: file.path.clone(),
                });
                self.files.len() - 1
            }
        };
        self.files.get(at)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.parts.is_empty() && self.files.is_empty()
    }
}

/// Put `clip` with the others of `parts` that have `without` wrong with
/// them, or start that part with `reason`.
fn name(parts: &mut Vec<Without>, without: String, clip: &SegmentId, reason: &str) {
    match parts.iter_mut().find(|part| part.what == without) {
        Some(part) if part.clips.contains(clip) => {}
        Some(part) => part.clips.push(clip.clone()),
        None => parts.push(Without {
            what: without,
            clips: vec![clip.clone()],
            reason: reason.to_owned(),
        }),
    }
}

impl std::fmt::Display for Unmade {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut parts: Vec<String> = self
            .parts
            .iter()
            .map(|part| {
                let clips = super::offscreen::named(&part.clips);
                format!("{} {clips} ({})", part.what, part.reason)
            })
            .collect();
        parts.extend(self.files.iter().take(FILES_NAMED).map(ToString::to_string));
        match self.files.len().saturating_sub(FILES_NAMED) {
            0 => {}
            1 => parts.push("1 more file is gone or changed".to_owned()),
            more => parts.push(format!("{more} more files are gone or changed")),
        }
        formatter.write_str(&parts.join(" and "))
    }
}

#[cfg(test)]
mod media_tests;
#[cfg(test)]
mod tests;
