//! Multi-camera clips in the window: make one from the picked clips, and
//! change the picked one's angles and sound.
//!
//! Making one reads the clips' sound as a job, puts them on one clock, and
//! lands as one undo step. Every other edit here is one request.

use std::collections::HashSet;

use cutlass_editor::{AngleTake, PlacedTake};
use cutlass_model::{
    Angle, Draft, MaterialDraft, MaterialId, MaterialRef, Micros, Multicam, Segment, SegmentId,
    TimeRange, TrackId,
};
use cutlass_session::{AngleCut, EditError, FlattenError, MulticamError, Request, RollError};
use cutlass_speech::{LineUp, LineUpMiss, LineUpStage, Method, Take};

use super::angle_files::FileTrouble;
use super::{Shell, ShellError, locate};

mod captions;
pub(super) mod inside_words;

/// The angles a notice names before it counts the rest.
const NAMED: usize = 3;
/// A match this sure or less is called a guess.
const UNSURE: f64 = 0.5;
/// Clocks that part by more than this from end to end are worth saying.
const DRIFT_SAID: f64 = 10.0;

/// The picked multi-camera clip, as the inspector and the clip menu show it.
#[derive(Clone, Debug, PartialEq)]
pub struct MulticamView {
    pub segment_id: SegmentId,
    /// The angle this cut shows, by id.
    pub shown: String,
    pub angles: Vec<AngleView>,
    /// The angle heard all through, by id. `None` when none has sound.
    pub sound: Option<String>,
    /// Each cut plays the sound of the angle it shows.
    pub follow: bool,
}

/// One angle of the picked multi-camera clip.
#[derive(Clone, Debug, PartialEq)]
pub struct AngleView {
    pub id: String,
    pub name: String,
    /// The file it plays, and how many more when it has several.
    pub file: String,
    /// It can be shown.
    pub picture: bool,
    /// It can be heard.
    pub sounds: bool,
    /// It has sound, all of it at volume 0.
    pub turned_down: bool,
    /// How it was lined up, in words.
    pub how: String,
    /// Its place is a guess, to be checked.
    pub guess: bool,
    /// How long after the clip's first moment it starts.
    pub starts: Micros,
    /// How long after the clip's first moment the last of it ends.
    pub ends: Micros,
    /// What the picked cut plays while the angle was not recording. `None`
    /// when it was all through.
    pub missing: Option<Missing>,
    /// What keeps the first of its files that does not play from playing.
    pub trouble: Option<FileTrouble>,
}

/// The parts of a cut an angle was not recording in, as long as they are on
/// the timeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Missing {
    /// It was not recording at any moment of the cut.
    Whole,
    /// The speed changes along the cut, so how long is not said.
    Part,
    /// At the start, at the end and in between.
    Times {
        first: Micros,
        last: Micros,
        between: Micros,
    },
}

#[allow(clippy::cast_precision_loss)]
fn seconds(time: Micros) -> String {
    format!("{:.1} s", time.0 as f64 / 1.0e6)
}

impl Missing {
    /// Shorter than this is what lining up is out by, not something to see.
    const LEAST: i64 = 100_000;

    /// What of `segment` the angle `id` plays nothing in.
    fn of(draft: &Draft, segment: &Segment, id: &str) -> Option<Self> {
        let (_, multicam, inside) = cameras(draft, segment)?;
        let plays = segment
            .source_range
            .clone()
            .filter(|range| range.duration.0 > 0)
            .unwrap_or_else(|| TimeRange::new(0, segment.target.duration.0));
        let gaps = multicam.gaps(inside, id, &plays);
        if let [gap] = gaps.as_slice()
            && *gap == plays
        {
            return Some(Self::Whole);
        }
        let shown = |gap: &TimeRange| {
            let long = i128::from(gap.duration.0) * i128::from(segment.target.duration.0)
                / i128::from(plays.duration.0.max(1));
            i64::try_from(long).unwrap_or(i64::MAX)
        };
        let (mut first, mut last, mut between) = (0_i64, 0_i64, 0_i64);
        for gap in &gaps {
            let long = shown(gap);
            if long < Self::LEAST {
                continue;
            }
            if gap.start == plays.start {
                first = long;
            } else if gap.end() == plays.end() {
                last = long;
            } else {
                between = between.saturating_add(long);
            }
        }
        if (first, last, between) == (0, 0, 0) {
            return None;
        }
        if cutlass_model::segment_speed_curve(&draft.materials.speeds, segment).is_some() {
            return Some(Self::Part);
        }
        if segment.reverse {
            std::mem::swap(&mut first, &mut last);
        }
        Some(Self::Times {
            first: Micros(first),
            last: Micros(last),
            between: Micros(between),
        })
    }

    /// When it is, to follow "no picture": "for the first 2.0 s and the last
    /// 1.5 s", "for part" or "for all".
    #[must_use]
    pub fn when(&self) -> String {
        let Self::Times {
            first,
            last,
            between,
        } = self
        else {
            return match self {
                Self::Whole => "for all".to_owned(),
                _ => "for part".to_owned(),
            };
        };
        let mut parts = Vec::new();
        if first.0 > 0 {
            parts.push(format!("the first {}", seconds(*first)));
        }
        if between.0 > 0 {
            parts.push(format!("{} in between", seconds(*between)));
        }
        if last.0 > 0 {
            parts.push(format!("the last {}", seconds(*last)));
        }
        let parts: Vec<&str> = parts.iter().map(String::as_str).collect();
        format!("for {}", list(&parts))
    }

    /// The same in a few words, for a list of angles: "for 3.5 s", or
    /// "here".
    #[must_use]
    pub fn short(&self) -> String {
        match self {
            Self::Whole => "here".to_owned(),
            Self::Part => "for part".to_owned(),
            Self::Times {
                first,
                last,
                between,
            } => format!("for {}", seconds(Micros(first.0 + last.0 + between.0))),
        }
    }
}

impl MulticamView {
    /// The angles with a picture, which a cut can show.
    pub fn pictures(&self) -> impl Iterator<Item = &AngleView> {
        self.angles.iter().filter(|angle| angle.picture)
    }

    /// The angles that are chosen to be heard and are at volume 0, by name.
    #[must_use]
    pub fn heard_at_nothing(&self) -> Vec<&str> {
        self.angles
            .iter()
            .filter(|angle| angle.turned_down)
            .filter(|angle| {
                if self.follow {
                    angle.picture
                } else {
                    self.sound.as_ref() == Some(&angle.id)
                }
            })
            .map(|angle| angle.name.as_str())
            .collect()
    }
}

/// The multi-camera material and inside `segment` plays.
pub(super) fn cameras<'a>(
    draft: &'a Draft,
    segment: &Segment,
) -> Option<(&'a MaterialDraft, &'a Multicam, &'a Draft)> {
    match draft.materials.get(segment.material_id.as_str())? {
        MaterialRef::Draft(material) => Some((
            material,
            material.multicam.as_ref()?,
            material.draft.as_deref()?,
        )),
        _ => None,
    }
}

/// Whether `segment` is a cut of a multi-camera clip.
pub(super) fn is_cut(draft: &Draft, segment: &Segment) -> bool {
    cameras(draft, segment).is_some()
}

/// The name of the angle a cut of a multi-camera clip shows, which is what
/// the cut goes by on the timeline. `None` for any other clip.
pub(super) fn cut_name(draft: &Draft, segment: &Segment) -> Option<String> {
    let (_, multicam, inside) = cameras(draft, segment)?;
    let angle = multicam.shown(inside, segment.angle.as_deref())?;
    (!angle.name.is_empty()).then(|| angle.name.clone())
}

/// How an angle was placed, in words, and whether that is a guess.
fn how_of(angle: &Angle, plays: i64) -> (String, bool) {
    let sure = |by: &str| match angle.confidence {
        Some(sure) => (
            format!(
                "{by}, {:.0}% sure",
                (sure * 100.0).floor().clamp(0.0, 100.0)
            ),
            sure <= UNSURE,
        ),
        None => (format!("{by}; the others were matched to it"), false),
    };
    let (mut words, guess) = match angle.sync.as_str() {
        Angle::BY_SOUND => sure("By sound"),
        Angle::BY_TIMECODE => sure("By timecode"),
        Angle::BY_CREATED => ("A guess from when the file was made".to_owned(), true),
        Angle::AT_START => (
            "Not lined up, so it starts with the others".to_owned(),
            true,
        ),
        Angle::BY_HAND => ("By hand".to_owned(), false),
        _ => (String::new(), false),
    };
    // Lined up at the middle, two clocks are furthest apart at the ends.
    #[allow(clippy::cast_precision_loss)]
    let apart = angle.drift_ppm.unwrap_or_default().abs() * plays as f64 / 2.0e9;
    if apart * 2.0 > DRIFT_SAID && apart.is_finite() {
        words.push_str(&format!("; its clock drifts {apart:.0} ms by the ends"));
    }
    (words, guess)
}

fn angle_view(
    draft: &Draft,
    cut: &Segment,
    multicam: &Multicam,
    inside: &Draft,
    angle: &Angle,
) -> AngleView {
    let row = inside.tracks.iter().find(|row| row.id == angle.track);
    let clips = row.map(|row| row.segments.as_slice()).unwrap_or_default();
    let first = clips.iter().min_by_key(|clip| clip.target.start);
    let mut file = first
        .map(|clip| super::clip_name(inside, clip))
        .unwrap_or_default();
    if clips.len() > 1 {
        file.push_str(&format!(" and {} more", clips.len() - 1));
    }
    let plays = clips.iter().map(|clip| clip.target.duration.0).sum();
    let (how, guess) = how_of(angle, plays);
    AngleView {
        id: angle.id.clone(),
        name: angle.name.clone(),
        file,
        picture: multicam.has_picture(inside, &angle.id),
        sounds: multicam.has_sound(inside, &angle.id),
        turned_down: multicam.turned_down(inside, &angle.id),
        how,
        guess,
        starts: first.map_or(Micros(0), |clip| clip.target.start),
        ends: clips
            .iter()
            .map(|clip| clip.target.end())
            .max()
            .unwrap_or_default(),
        missing: Missing::of(draft, cut, &angle.id),
        trouble: None,
    }
}

/// A multi-camera refusal in a few plain words. The session's own name ids
/// and requests, for the assistant and the log.
pub(super) fn multicam_words(error: &MulticamError) -> &'static str {
    match error {
        MulticamError::NotMulticam { .. } => "pick a multi-camera clip",
        MulticamError::AngleCount { .. } => "a multi-camera clip has 2 to 64 angles",
        MulticamError::NotFootage { .. } => "only videos, compound clips and sounds can be angles",
        MulticamError::ClipSpeed { .. } => {
            "each clip must play forwards at normal speed to stay in step"
        }
        MulticamError::SoundApart { .. } => {
            "a clip's extracted sound was cut or changed on its own; recover its audio first, or pick the sound too"
        }
        MulticamError::SoundFaded { .. } => {
            "a clip's extracted sound has a fade its picture does not; take that fade off first"
        }
        MulticamError::NoPicture => "one of the clips must be a video",
        MulticamError::NoAngle { .. } => "that angle is no longer in the clip",
        MulticamError::SoundOnly { .. } => "that angle has no picture to show",
        MulticamError::Silent { .. } => "that angle has no sound",
        MulticamError::CutTime { .. } => "the cut is outside the clip",
        MulticamError::CutTransition { .. } => "the cut falls inside a transition",
        MulticamError::Unjoined { .. } => {
            "the two cuts differ in speed, volume or look; make them the same first"
        }
        MulticamError::AngleId { .. }
        | MulticamError::NoClips { .. }
        | MulticamError::ClipTwice { .. }
        | MulticamError::MixedAngle { .. }
        | MulticamError::AngleSync { .. }
        | MulticamError::CutCount { .. }
        | MulticamError::CutOrder { .. } => "the angles could not be put together",
    }
}

/// Why a cut did not roll, in a few plain words.
pub(super) fn roll_words(error: &RollError) -> &'static str {
    match error {
        RollError::Apart { .. } => "the two clips do not touch",
        RollError::Time { .. } => "nothing would be left of one of the clips",
        RollError::Transition { .. } => "a transition needs more of the clip than that",
        RollError::Sound { .. } => "nothing would be left of the linked sound",
    }
}

/// Why a multi-camera clip was not flattened, and what to do about it.
pub(super) fn flatten_words(error: &FlattenError) -> &'static str {
    match error {
        FlattenError::Curve { .. } => "give the clip a steady speed first, then flatten it",
        FlattenError::Backward { .. } => "the clip plays backwards; turn Reverse off first",
        FlattenError::Pitch { .. } => {
            "the clip and an angle change the pitch in two ways; make them the same first"
        }
        FlattenError::TwoLooks { .. } => {
            "the clip and an angle inside it both have a look of their own; clear one of them first"
        }
        FlattenError::TwoVolumes { .. } => {
            "the clip and an angle inside it both change the volume or fade; clear one of them first"
        }
        FlattenError::ExtraRow { .. } => {
            "the clip has something inside that is not an angle; open it and take that out first"
        }
        FlattenError::Canvas { .. } => {
            "an angle does not fill the clip's frame, so it would change size"
        }
        FlattenError::Shape { .. } => {
            "the clip's crop, mask or effect does not fit an angle's shape; clear it first"
        }
        FlattenError::Whole { .. } => {
            "an animation, effect or matte runs over the whole clip; take it off first"
        }
        FlattenError::Fade { .. } => "a fade would be cut through; take it off first",
        FlattenError::Gap { .. } => {
            "an angle shows nothing for a moment; trim that part or show another angle there, or turn the main track magnet off"
        }
        FlattenError::Transition { .. } => {
            "a transition would not play the same; take it off first"
        }
        FlattenError::Nothing => "none of the cuts shows any footage",
        FlattenError::CompoundSound { .. } => {
            "the sound comes from a compound clip; keep another angle's sound first"
        }
        FlattenError::NoSoundRow | FlattenError::Muted { .. } => {
            "the sound has no track to go on that plays it the same"
        }
    }
}

/// `one`, `one and two`, or `one, two, three and 4 more`.
fn list(names: &[&str]) -> String {
    let mut shown: Vec<String> = names
        .iter()
        .take(NAMED)
        .map(|name| (*name).to_owned())
        .collect();
    if names.len() > NAMED {
        shown.push(format!("{} more", names.len() - NAMED));
    }
    let last = shown.pop().unwrap_or_default();
    if shown.is_empty() {
        last
    } else {
        format!("{} and {last}", shown.join(", "))
    }
}

/// A picked clip as it was when the job started.
struct Picked {
    segment: Segment,
    take: AngleTake,
    /// The file to read. An empty path for a compound clip, which has none
    /// to line up by.
    source: Take,
}

/// What the line-up found of each clip, in the words a draft keeps.
pub(super) fn placed(up: &LineUp) -> Vec<PlacedTake> {
    let word = |method: Method| match method {
        Method::Sound => Angle::BY_SOUND,
        Method::Timecode => Angle::BY_TIMECODE,
        Method::Created => Angle::BY_CREATED,
        Method::Reference | Method::Start => Angle::AT_START,
    };
    // The clip the others were matched to is as well placed as the best
    // match to it.
    let methods = || up.clips.iter().map(|clip| clip.method);
    let reference = [Method::Sound, Method::Timecode, Method::Created]
        .into_iter()
        .find(|method| methods().any(|other| other == *method))
        .map_or(Angle::AT_START, word);
    let guessed = |clip: &cutlass_speech::LinedUp| {
        clip.method == Method::Created || clip.method == Method::Start
    };
    up.clips
        .iter()
        .enumerate()
        .map(|(index, clip)| {
            let first = clip.method == Method::Reference;
            let sure = up.surely_after(up.reference, index).is_some();
            // A clip matched to one that is itself a guess is a guess too:
            // what is said of it is what placed that one.
            let by = up
                .clips
                .iter()
                .filter(|_| !sure && !guessed(clip))
                .find(|other| other.group == clip.group && guessed(other))
                .unwrap_or(clip);
            PlacedTake {
                start: clip.start,
                sync: if first { reference } else { word(by.method) },
                confidence: (!first).then(|| f64::from(by.confidence).clamp(0.0, 1.0)),
                drift_ppm: clip
                    .drift
                    .map(|drift| f64::from(drift.ppm))
                    .filter(|ppm| ppm.is_finite()),
                sure,
                loudness: clip.loudness,
                clips: clip.clips,
            }
        })
        .collect()
}

impl Shell {
    /// Whether the picked clips can become a multi-camera clip: two or more
    /// that can be angles, one of them with a picture.
    #[must_use]
    pub fn multicam_enabled(&self) -> bool {
        self.draft()
            .is_some_and(|draft| cutlass_editor::multicam_plan(draft, self.selection()).is_ok())
    }

    /// Make one multi-camera clip of the picked clips, as a job: their
    /// sound, then their files' clocks, say how they sit beside each other.
    /// A clip that nothing places is a guess, and is named when it lands.
    pub fn start_multicam(&mut self) -> Result<(), ShellError> {
        let draft = self.session_draft()?;
        let plan = cutlass_editor::multicam_plan(draft, self.selection())
            .map_err(|miss| ShellError::Unavailable(miss.to_string()))?;
        let mut picked = Vec::with_capacity(plan.takes.len());
        for take in &plan.takes {
            self.refuse_locked(&take.id)?;
            let (segment, _) = locate(draft, &take.id).ok_or_else(changed)?;
            let source = Take {
                path: if take.path.is_empty() {
                    std::path::PathBuf::new()
                } else {
                    self.sound_file(&take.path)?
                },
                range: take.range.clone(),
            };
            picked.push(Picked {
                segment: segment.clone(),
                take: take.clone(),
                source,
            });
        }
        self.ensure_files(&picked)?;
        let left_out = super::sync::left_out_words(draft, &plan.left_out, "it cannot be lined up");
        let readers = self.readers.clone();
        self.start_job("Multi-camera", move |progress| {
            let takes: Vec<Take> = picked.iter().map(|clip| clip.source.clone()).collect();
            let mut stage = None;
            let up = cutlass_speech::line_up(
                &readers,
                &takes,
                &mut |now, done| {
                    if stage != Some(now) {
                        stage = Some(now);
                        progress.stage(match now {
                            LineUpStage::Listening => "Listening to the clips",
                            LineUpStage::Matching => "Lining up the angles",
                        });
                    }
                    progress.fraction(done);
                },
                &|| progress.cancelled(),
            );
            Box::new(move |shell: &mut Shell| match up {
                Err(LineUpMiss::Cancelled) => Ok(()),
                Err(miss) => Err(ShellError::Unavailable(miss.to_string())),
                Ok(up) => shell.land_multicam(&picked, left_out.as_deref(), &up),
            })
        })
    }

    /// Refuse when a file to line up is not there: its clip would be placed
    /// by a guess, and the angle would show nothing.
    fn ensure_files(&self, picked: &[Picked]) -> Result<(), ShellError> {
        let draft = self.session_draft()?;
        let gone = picked
            .iter()
            .find(|clip| !clip.source.path.as_os_str().is_empty() && !clip.source.path.is_file());
        match gone {
            Some(clip) => Err(ShellError::Unavailable(format!(
                "the file of {} is missing",
                super::clip_name(draft, &clip.segment)
            ))),
            None => Ok(()),
        }
    }

    /// Put the clips together as the line-up `up` says, in one undo step,
    /// pick the new clip and say how each angle was placed.
    fn land_multicam(
        &mut self,
        picked: &[Picked],
        left_out: Option<&str>,
        up: &LineUp,
    ) -> Result<(), ShellError> {
        let draft = self.session_draft()?;
        // The clips may have been edited while their files were read. Rows
        // may come and go beside them.
        let ids: Vec<SegmentId> = picked.iter().map(|clip| clip.take.id.clone()).collect();
        let plan = cutlass_editor::multicam_plan(draft, &ids).map_err(|_| changed())?;
        let same = plan.takes.len() == picked.len()
            && picked.iter().zip(&plan.takes).all(|(clip, now)| {
                let was = &clip.take;
                (&was.id, &was.path, was.picture) == (&now.id, &now.path, now.picture)
                    && locate(draft, &was.id).is_some_and(|(now, _)| *now == clip.segment)
            });
        if !same {
            return Err(changed());
        }
        self.ensure_files(picked)?;
        for clip in picked {
            self.refuse_locked(&clip.take.id)?;
        }
        self.note_silent_cameras(picked);
        let placed = placed(up);
        let made = cutlass_editor::multicam_angles(&plan, &placed).ok_or_else(changed)?;
        let rows: Vec<Option<TrackId>> = ids.iter().map(|id| self.track_of(id).ok()).collect();
        let segment_id = SegmentId::new(self.fresh("multicam"));
        let material_id = MaterialId::new(self.fresh("inside"));
        self.apply(Request::CreateMulticam {
            segment_id: segment_id.clone(),
            material_id,
            angles: made.angles.clone(),
            angle: None,
            sound: made.sound.clone(),
            follow: false,
        })
        .map_err(|error| match error {
            ShellError::Edit(EditError::Overlap { .. }) => ShellError::Unavailable(
                "there is no room on the row for the whole multi-camera clip; move what is in its way"
                    .to_owned(),
            ),
            error => error,
        })?;
        let row = self.track_of(&segment_id).ok();
        self.select(Some(segment_id));
        let mut said = self.lined_up_words(&made, &placed, up, left_out);
        // The first of the clips on the row the new one is on.
        let first = picked
            .iter()
            .zip(&rows)
            .filter(|(_, on)| **on == row)
            .map(|(clip, _)| &clip.segment)
            .min_by_key(|clip| clip.target.start);
        if let Some(words) = first.and_then(|clip| self.later_words(clip)) {
            said.push_str(&words);
        }
        self.set_notice(said);
        Ok(())
    }

    /// Tell the project which of the `picked` movies have no sound track. One
    /// it took in before it kept that could be chosen as the camera heard.
    fn note_silent_cameras(&mut self, picked: &[Picked]) {
        let Some(draft) = self.draft() else {
            return;
        };
        let silent: HashSet<String> = picked
            .iter()
            .filter_map(
                |clip| match draft.materials.get(clip.segment.material_id.as_str())? {
                    MaterialRef::Video(video) => Some(video),
                    _ => None,
                },
            )
            .filter(|video| video.kind == "video" && !video.no_sound)
            .filter(|video| self.video_has_sound(video) == Some(false))
            .map(|video| video.path.clone())
            .collect();
        if let Some(session) = self.session.as_mut().filter(|_| !silent.is_empty()) {
            session.note_silent(|video| silent.contains(&video.path));
        }
    }

    /// That the footage of `was`, a clip now inside the picked multi-camera
    /// clip, plays later than it did, because another angle began before it.
    /// `None` when it does not, or nothing else is there to be out of step.
    fn later_words(&self, was: &Segment) -> Option<String> {
        let draft = self.draft()?;
        let (clip, _) = locate(draft, self.selected()?)?;
        let (_, multicam, inside) = cameras(draft, clip)?;
        let row = inside
            .tracks
            .iter()
            .find(|row| row.segments.iter().any(|inner| inner.id == was.id))?;
        let inner = row.segments.iter().find(|inner| inner.id == was.id)?;
        let later = clip.target.start.0 + inner.target.start.0 - was.target.start.0;
        let alone = draft.tracks.iter().flat_map(|row| &row.segments).count() < 2;
        if later < Missing::LEAST || alone {
            return None;
        }
        let angle = multicam.angles.iter().find(|angle| angle.track == row.id)?;
        Some(format!(
            "; {} plays {} later than it did, so check titles and music that are not linked to it",
            angle.name,
            seconds(Micros(later))
        ))
    }

    /// How each angle of the clip just made was placed.
    fn lined_up_words(
        &self,
        made: &cutlass_editor::PlannedAngles,
        placed: &[PlacedTake],
        up: &LineUp,
        left_out: Option<&str>,
    ) -> String {
        let view = self.multicam();
        let names: Vec<String> = view
            .iter()
            .flat_map(|view| &view.angles)
            .map(|angle| angle.name.clone())
            .collect();
        let named = |wanted: &dyn Fn(usize) -> bool| -> Vec<&str> {
            (0..names.len().min(made.angles.len()))
                .filter(|&angle| wanted(angle))
                .map(|angle| names[angle].as_str())
                .collect()
        };
        let sure = |angle: usize| made.members[angle].iter().all(|&take| placed[take].sure);
        let reference = |angle: usize| made.members[angle].contains(&up.reference);
        let by = |angle: usize, word: &str| made.angles[angle].sync == word;
        let mut said = format!("Made a multi-camera clip with {} angles", made.angles.len());
        for (word, how) in [
            (Angle::BY_SOUND, "by sound"),
            (Angle::BY_TIMECODE, "by timecode"),
        ] {
            let angles = named(&|angle| sure(angle) && !reference(angle) && by(angle, word));
            if !angles.is_empty() {
                said.push_str(&format!("; {} lined up {how}", list(&angles)));
            }
        }
        let dated =
            named(&|angle| !sure(angle) && !reference(angle) && !by(angle, Angle::AT_START));
        if !dated.is_empty() {
            said.push_str(&format!(
                "; {} placed by a guess from the file dates, so check by eye",
                list(&dated)
            ));
        }
        let unplaced =
            named(&|angle| !sure(angle) && !reference(angle) && by(angle, Angle::AT_START));
        if !unplaced.is_empty() {
            said.push_str(&format!(
                "; {} could not be lined up, so slide by hand",
                list(&unplaced)
            ));
        }
        for (angle, name) in names.iter().enumerate().take(made.angles.len()) {
            let apart = made.members[angle]
                .iter()
                .filter_map(|&take| up.clips.get(take)?.drift)
                .filter(cutlass_speech::Drift::worth_saying)
                .map(|drift| drift.apart)
                .max();
            if let Some(apart) = apart {
                said.push_str(&format!(
                    "; the clock of {name} drifts {} ms by the ends",
                    (apart + 500) / 1_000
                ));
            }
        }
        if let Some(view) = &view
            && let quiet = view.heard_at_nothing()
            && !quiet.is_empty()
        {
            said.push_str(&format!(
                "; {} is the one heard, and its volume is 0, so nothing is",
                list(&quiet)
            ));
        }
        let heard = view.as_ref().and_then(|view| {
            let mut angles = view.angles.iter();
            angles.find(|angle| Some(&angle.id) == view.sound.as_ref())
        });
        if let Some(angle) = heard
            && let Some(missing) = &angle.missing
        {
            said.push_str(&format!(
                "; {} is the one heard, and it is silent {}",
                angle.name,
                missing.when()
            ));
        }
        if let Some(words) = view.as_ref().and_then(|view| self.no_picture_words(view)) {
            said.push_str(&words);
        }
        if let Some(left_out) = left_out {
            said.push_str("; ");
            said.push_str(left_out);
        }
        said
    }

    /// When the angle the clip `view` shows has no picture in it, and which
    /// other angles have one then. `None` when it has one all through.
    fn no_picture_words(&self, view: &MulticamView) -> Option<String> {
        let shown = view.pictures().find(|angle| angle.id == view.shown)?;
        let missing = shown.missing.as_ref()?;
        let draft = self.draft()?;
        let (segment, _) = locate(draft, &view.segment_id)?;
        let (_, multicam, inside) = cameras(draft, segment)?;
        let all = TimeRange::new(0, segment.target.duration.0);
        let plays = segment.source_range.as_ref().unwrap_or(&all);
        let gaps = multicam.gaps(inside, &shown.id, plays);
        let films = |id: &str, gap: &TimeRange| {
            let dark = multicam.gaps(inside, id, gap);
            let dark: i64 = dark.iter().map(|range| range.duration.0).sum();
            gap.duration.0 - dark >= Missing::LEAST
        };
        let others: Vec<&str> = view
            .pictures()
            .filter(|angle| gaps.iter().any(|gap| films(&angle.id, gap)))
            .map(|angle| angle.name.as_str())
            .collect();
        let mut words = format!(
            "; {} is shown all through, and it has no picture {}",
            shown.name,
            missing.when()
        );
        if !others.is_empty() {
            words.push_str(&format!(", so cut to {} there", list(&others)));
        }
        Some(words)
    }

    /// The picked multi-camera clip, or `None` when one other clip or any
    /// other number of clips is picked.
    #[must_use]
    pub fn multicam(&self) -> Option<MulticamView> {
        let [id] = self.selection() else {
            return None;
        };
        let draft = self.draft()?;
        let (segment, _) = locate(draft, id)?;
        let (_, multicam, inside) = cameras(draft, segment)?;
        Some(MulticamView {
            segment_id: id.clone(),
            shown: multicam
                .shown(inside, segment.angle.as_deref())
                .map(|angle| angle.id.clone())
                .unwrap_or_default(),
            angles: multicam
                .angles
                .iter()
                .map(|angle| AngleView {
                    trouble: self.row_trouble(inside, &angle.track),
                    ..angle_view(draft, segment, multicam, inside, angle)
                })
                .collect(),
            sound: multicam.kept_sound(inside).map(|angle| angle.id.clone()),
            follow: multicam.follow,
        })
    }

    /// What keeps the first of the files on the row `track` of `inside` that
    /// does not play from playing.
    fn row_trouble(&self, inside: &Draft, track: &TrackId) -> Option<FileTrouble> {
        let row = inside.tracks.iter().find(|row| &row.id == track)?;
        row.segments
            .iter()
            .find_map(|clip| self.clip_trouble(inside, clip))
    }

    /// Refuse to hear the angle `angle` of the clip `segment_id` when none
    /// of its files has a sound track. A project says so of the files it
    /// took in since it began to; the others are read.
    pub(super) fn ensure_heard(
        &self,
        segment_id: &SegmentId,
        angle: &str,
    ) -> Result<(), ShellError> {
        let row = self.draft().and_then(|draft| {
            let (clip, _) = locate(draft, segment_id)?;
            let (_, multicam, inside) = cameras(draft, clip)?;
            let track = &multicam.angle(angle)?.track;
            let row = inside.tracks.iter().find(|row| &row.id == track)?;
            Some((inside, row))
        });
        let silent = row.is_some_and(|(inside, row)| {
            !row.segments.is_empty()
                && row.segments.iter().all(|clip| {
                    match inside.materials.get(clip.material_id.as_str()) {
                        Some(MaterialRef::Video(video)) => {
                            !video.has_audio && self.video_has_sound(video) == Some(false)
                        }
                        _ => false,
                    }
                })
        });
        if silent {
            return Err(ShellError::Unavailable(
                multicam_words(&MulticamError::Silent {
                    angle: String::new(),
                })
                .to_owned(),
            ));
        }
        Ok(())
    }

    fn picked_multicam(&self) -> Result<MulticamView, ShellError> {
        let view = self
            .multicam()
            .ok_or_else(|| ShellError::Unavailable("pick a multi-camera clip".to_owned()))?;
        self.refuse_locked(&view.segment_id)?;
        Ok(view)
    }

    /// Show `angle` in the picked cut. One undo step.
    pub fn set_angle(&mut self, angle: &str) -> Result<(), ShellError> {
        let view = self.picked_multicam()?;
        if view.shown == angle {
            return Ok(());
        }
        self.apply(Request::SetAngle {
            segment_id: view.segment_id,
            angle: angle.to_owned(),
        })?;
        let shown = view.angles.iter().find(|known| known.id == angle);
        if let Some(shown) = shown
            && let Some(trouble) = shown.trouble
        {
            self.set_notice(trouble.help(&shown.name));
        } else if let Some(shown) = shown
            && let Some(missing) = &shown.missing
        {
            self.set_notice(format!(
                "{} has no picture {} of this cut",
                shown.name,
                missing.when()
            ));
        }
        Ok(())
    }

    /// Take out the cut the picked cut starts at: the cut before it plays
    /// on to its end, and is picked. One undo step.
    pub fn remove_cut(&mut self) -> Result<(), ShellError> {
        let view = self.picked_multicam()?;
        let draft = self.session_draft()?;
        let row = draft.tracks.iter().map(|track| &track.segments);
        let row = row
            .into_iter()
            .find(|row| row.iter().any(|clip| clip.id == view.segment_id));
        let before = row.and_then(|row| {
            let cut = row.iter().find(|clip| clip.id == view.segment_id)?;
            row.iter().find(|clip| {
                clip.target.end() == cut.target.start && clip.material_id == cut.material_id
            })
        });
        let Some(left_id) = before.map(|clip| clip.id.clone()) else {
            return Err(ShellError::Unavailable(
                "no cut of the same clip ends where this one starts".to_owned(),
            ));
        };
        self.apply(Request::JoinCuts {
            left_id: left_id.clone(),
            right_id: view.segment_id,
        })?;
        self.select(Some(left_id));
        Ok(())
    }

    /// Take out every cut that was made in the picked cut's clip, which
    /// shows the picked cut's angle all through. One undo step. All of them
    /// or none: one that was changed since is named by its time.
    pub fn remove_cuts(&mut self) -> Result<(), ShellError> {
        let view = self.picked_multicam()?;
        let draft = self.session_draft()?;
        let changed = cutlass_session::changed_cut(draft, &view.segment_id);
        if let Some((cut, _)) = changed.and_then(|id| locate(draft, &id)) {
            return Err(ShellError::Unavailable(format!(
                "the clips on the two sides of the cut at {} differ in speed, volume or look; make them the same first",
                seconds(cut.target.start)
            )));
        }
        let run = cutlass_session::cut_run(draft, &view.segment_id);
        let first = run.first().filter(|_| run.len() > 1);
        let Some((first, _)) = first.and_then(|id| locate(draft, id)) else {
            return Err(ShellError::Unavailable(
                "this clip has no cuts to take out".to_owned(),
            ));
        };
        let cuts = vec![AngleCut {
            at: first.target.start,
            angle: view.shown,
            segment_id: SegmentId::default(),
        }];
        self.apply(Request::CutAngles {
            segment_id: view.segment_id,
            cuts,
            replace: true,
        })?;
        self.set_notice(match run.len() - 1 {
            1 => "Took out 1 cut".to_owned(),
            count => format!("Took out {count} cuts"),
        });
        Ok(())
    }

    /// Name an angle of the picked multi-camera clip, in all of its cuts.
    /// A blank name goes back to the one it had when it was made.
    pub fn rename_angle(&mut self, angle: &str, name: &str) -> Result<(), ShellError> {
        let view = self.picked_multicam()?;
        if view
            .angles
            .iter()
            .any(|known| known.id == angle && known.name == name)
        {
            return Ok(());
        }
        self.apply(Request::RenameAngle {
            segment_id: view.segment_id,
            angle: angle.to_owned(),
            name: name.to_owned(),
        })
    }

    /// Play `angle` later beside the others, or earlier below 0. The other
    /// angles and every cut stay. One undo step.
    pub fn slide_angle(&mut self, angle: &str, by: Micros) -> Result<(), ShellError> {
        let view = self.picked_multicam()?;
        if by.0 == 0 {
            return Ok(());
        }
        self.apply(Request::SlideAngle {
            segment_id: view.segment_id,
            angle: angle.to_owned(),
            by,
        })
    }

    /// `count` frames of the project, in microseconds.
    #[must_use]
    pub fn frames_long(&self, count: i64) -> Micros {
        let Some(draft) = self.draft() else {
            return Micros(0);
        };
        let rate = draft
            .frame_rate()
            .unwrap_or(cutlass_model::FrameRate::FPS_30);
        let long = rate
            .frame_start(count.saturating_abs())
            .map_or(i64::MAX, |time| time.0);
        Micros(if count < 0 { -long } else { long })
    }

    /// Hear `angle` under every cut of the picked clip, or with `follow`
    /// the angle each cut shows. `None` keeps the angle there is. A camera
    /// that was muted, as Sync can do, is turned back up, and that is said.
    pub fn set_multicam_sound(
        &mut self,
        angle: Option<&str>,
        follow: bool,
    ) -> Result<(), ShellError> {
        let view = self.picked_multicam()?;
        if view.follow == follow
            && angle.is_none_or(|angle| view.sound.as_deref() == Some(angle))
            && view.heard_at_nothing().is_empty()
        {
            return Ok(());
        }
        if let Some(angle) = angle {
            self.ensure_heard(&view.segment_id, angle)?;
        }
        self.apply(Request::SetMulticamSound {
            segment_id: view.segment_id.clone(),
            angle: angle.map(str::to_owned),
            follow,
        })?;
        let now = self.multicam();
        let up: Vec<&str> = view
            .angles
            .iter()
            .zip(now.iter().flat_map(|now| &now.angles))
            .filter(|(was, now)| was.turned_down && !now.turned_down)
            .map(|(was, _)| was.name.as_str())
            .collect();
        if !up.is_empty() {
            self.set_notice(format!(
                "Turned {} back up, as {} muted",
                list(&up),
                if up.len() == 1 { "it was" } else { "they were" }
            ));
        }
        Ok(())
    }

    /// Make the picked multi-camera clip, with every cut it touches, plain
    /// clips of the angles they show, with the kept sound on a row of its
    /// own. One undo step.
    pub fn flatten_multicam(&mut self) -> Result<(), ShellError> {
        let view = self.picked_multicam()?;
        let draft = self.session_draft()?;
        let row = self.track_of(&view.segment_id)?;
        let at = locate(draft, &view.segment_id)
            .map(|(segment, _)| segment.target.start)
            .unwrap_or_default();
        let sound_track_id = if view.follow {
            TrackId::default()
        } else {
            TrackId::new(self.fresh("track"))
        };
        let prefix = self.fresh("flat");
        self.apply(Request::FlattenMulticam {
            segment_id: view.segment_id,
            sound_track_id,
            prefix,
        })?;
        // The plain clip that plays where the picked cut started.
        let piece = self.draft().and_then(|draft| {
            draft
                .tracks
                .iter()
                .find(|track| track.id == row)?
                .segments
                .iter()
                .find(|segment| segment.target.end() > at)
                .map(|segment| segment.id.clone())
        });
        self.select(piece);
        self.set_notice("Flattened into plain clips".to_owned());
        Ok(())
    }
}

fn changed() -> ShellError {
    ShellError::Unavailable(
        "the clips changed while they were read; make the multi-camera clip again".to_owned(),
    )
}

#[cfg(test)]
pub(crate) mod tests;
