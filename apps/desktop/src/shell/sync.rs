//! Sync video and audio: line the picked clips up by their sound.
//!
//! One picture clip stays where it is; every other picked clip moves so the
//! same sound plays at the same time in both, or, when its sound does not
//! say, so their files' timecodes agree. The files are read as a job, and
//! the clips move in one undo step when it lands.

use std::path::PathBuf;

use cutlass_audio::NoMatch;
use cutlass_model::{Draft, SegmentId, TrackId};
use cutlass_speech::{LineUp, LineUpMiss, LineUpStage, LinedUp, Method, SoundMiss, Take};

use super::{Shell, ShellError};

/// The clips a notice names before it counts the rest.
const NAMED: usize = 3;
/// The longest name a notice gives whole.
const NAME_LENGTH: usize = 36;

/// A clip whose sound a sync heard, with the file and range it heard.
struct SyncClip {
    id: SegmentId,
    path: String,
    take: Take,
}

/// A clip that stayed where it was, and why.
struct Stayed {
    name: String,
    why: String,
}

impl Shell {
    /// Whether the picked clips can be synced: a video clip and at least
    /// one more clip with sound, each playing forwards at its own speed.
    #[must_use]
    pub fn sync_enabled(&self) -> bool {
        self.draft()
            .is_some_and(|draft| cutlass_editor::sync_plan(draft, self.selection()).is_ok())
    }

    /// Whether there is a separate sound recording among the picked clips,
    /// so a sync can mute the video's own sound for it.
    #[must_use]
    pub fn sync_can_mute(&self) -> bool {
        self.draft().is_some_and(|draft| {
            cutlass_editor::sync_plan(draft, self.selection())
                .is_ok_and(|plan| plan.has_recorder(draft))
        })
    }

    /// Line the picked clips up by their sound, as a job. The video clip on
    /// the main track, else the earliest video clip, stays; the others move
    /// to where their sound or their timecode puts them. A clip neither
    /// says anything of stays where it is and is named when the job lands.
    /// With `mute_camera`, the videos in sync with a sound clip are muted
    /// in the same undo step.
    pub fn start_sync(&mut self, mute_camera: bool) -> Result<(), ShellError> {
        let draft = self.session_draft()?;
        let plan = cutlass_editor::sync_plan(draft, self.selection())
            .map_err(|miss| ShellError::Unavailable(miss.to_string()))?;
        for id in &plan.others {
            self.refuse_locked(id)?;
        }
        if mute_camera {
            self.refuse_locked(&plan.reference)?;
            let mut clips = plan.others.clone();
            clips.push(plan.reference.clone());
            for sound in cutlass_editor::camera_sounds(draft, &clips) {
                self.refuse_locked(&sound.id)?;
            }
        }
        let draft = self.session_draft()?;
        let clip = |id: &SegmentId| -> Result<SyncClip, ShellError> {
            let heard = cutlass_transcription::heard_clip(draft, id)
                .map_err(|_| ShellError::Unavailable("the clip has no sound".to_owned()))?;
            let path: PathBuf = self.sound_file(&heard.path)?;
            Ok(SyncClip {
                id: id.clone(),
                path: heard.path,
                take: Take {
                    path,
                    range: heard.range,
                },
            })
        };
        let mut clips = vec![clip(&plan.reference)?];
        clips.extend(plan.others.iter().filter_map(|id| clip(id).ok()));
        let unused: Vec<SegmentId> = self
            .selection()
            .iter()
            .filter(|id| clips.iter().all(|clip| clip.id != **id))
            .cloned()
            .collect();
        let left_out = left_out_words(draft, &unused, "it has no file of its own to match");
        if clips.len() < 2 {
            return Err(ShellError::Unavailable(
                cutlass_editor::SyncMiss::TooFew.to_string(),
            ));
        }
        let readers = self.readers.clone();
        self.start_job("Sync", move |progress| {
            let takes: Vec<Take> = clips.iter().map(|clip| clip.take.clone()).collect();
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
            Box::new(move |shell: &mut Shell| match up {
                Err(LineUpMiss::Cancelled) => Ok(()),
                Err(miss) => Err(ShellError::Unavailable(miss.to_string())),
                Ok(up) => shell.land_sync(&clips, left_out.as_deref(), &up, mute_camera),
            })
        })
    }

    /// Move the clips to where a sync found they belong, as one undo step,
    /// and say what happened. The first of `clips` is the one that stays, and
    /// `left_out` says which of the picked clips are not among them.
    fn land_sync(
        &mut self,
        clips: &[SyncClip],
        left_out: Option<&str>,
        up: &LineUp,
        mute_camera: bool,
    ) -> Result<(), ShellError> {
        let draft = self.session_draft()?;
        // The clips may have been edited while their files were read.
        let same = |clip: &SyncClip| {
            cutlass_transcription::heard_clip(draft, &clip.id)
                .is_ok_and(|now| now.path == clip.path && now.range == clip.take.range)
        };
        let Some(anchor) = clips.first().filter(|_| clips.iter().all(same)) else {
            return Err(ShellError::Unavailable(
                "the clips changed while their sound was read; sync them again".to_owned(),
            ));
        };
        let mut shifts: Vec<(SegmentId, i64)> = Vec::new();
        let mut stayed: Vec<Stayed> = Vec::new();
        let mut apart = 0_i64;
        let mut by_timecode = 0_usize;
        for (index, clip) in clips.iter().enumerate().skip(1) {
            let Some(shift) = up.surely_after(0, index) else {
                stayed.push(Stayed {
                    name: name_of(draft, &clip.id),
                    why: miss_of(up, index)
                        .map_or_else(|| NoMatch::Unmatched.to_string(), |miss| miss.to_string()),
                });
                continue;
            };
            shifts.push((clip.id.clone(), shift));
        }
        if shifts.is_empty() {
            return Err(ShellError::Unavailable(why_none(up).to_owned()));
        }
        // The lane names are taken before the draft is borrowed; one that
        // is not needed is simply not used.
        let mut lanes: Vec<TrackId> = (0..shifts.len())
            .map(|_| TrackId::new(self.fresh("track")))
            .collect();
        let linkage = self.links_follow();
        let draft = self.session_draft()?;
        let cutlass_editor::SyncMoves {
            mut requests,
            left,
            trimmed,
            moved,
        } = cutlass_editor::sync_requests(draft, linkage, &anchor.id, &shifts, || {
            lanes.pop().unwrap_or_else(|| TrackId::new("track-sync"))
        });
        stayed.extend(left.iter().map(|id| Stayed {
            name: name_of(draft, id),
            why: "all of it was recorded before the timeline starts".to_owned(),
        }));
        let mut synced = vec![anchor.id.clone()];
        for (index, clip) in clips.iter().enumerate().skip(1) {
            if left.contains(&clip.id) || up.surely_after(0, index).is_none() {
                continue;
            }
            synced.push(clip.id.clone());
            let between = up.between(0, index);
            by_timecode += usize::from(between.iter().any(by_its_timecode));
            // One place lines two clocks up; name how far they part from it.
            apart = between
                .iter()
                .filter_map(|link| link.drift.filter(cutlass_speech::Drift::worth_saying))
                .map(|drift| drift.apart)
                .fold(apart, i64::max);
        }
        if synced.len() < 2 {
            return Err(ShellError::Unavailable(stayed_words(&stayed)));
        }
        let mute = if mute_camera {
            cutlass_editor::mute_camera_requests(draft, &synced)
        } else {
            Vec::new()
        };
        let has_recorder = cutlass_editor::has_recorder(draft, &synced);
        let mut said = match moved.len() {
            0 => "The clips were already in sync".to_owned(),
            1 => "Synced 1 clip to the video".to_owned(),
            moved => format!("Synced {moved} clips to the video"),
        };
        match (moved.len(), by_timecode) {
            (0, _) | (_, 0) => {}
            _ if by_timecode + 1 == synced.len() => said.push_str(" by timecode"),
            _ => said.push_str(&format!(", {by_timecode} by timecode")),
        }
        if mute_camera {
            said.push_str(match (has_recorder, mute.is_empty()) {
                (true, false) if moved.is_empty() => "; muted the video's own sound",
                (true, false) => " and muted the video's own sound",
                (true, true) => "; the video was already muted",
                (false, _) => "; the video keeps its sound, as no recording matched it",
            });
        }
        if let Some(words) = trimmed_words(draft, &trimmed) {
            said.push_str("; ");
            said.push_str(&words);
        }
        if !stayed.is_empty() {
            said.push_str("; ");
            said.push_str(&stayed_words(&stayed));
        }
        if apart > 0 {
            said.push_str(&format!(
                "; the recorders' clocks differ, by {} ms at the clip's ends",
                (apart + 500) / 1_000
            ));
        }
        if let Some(left_out) = left_out {
            said.push_str("; ");
            said.push_str(left_out);
        }
        // A clip cut at the timeline's start goes by another id after it.
        requests.splice(0..0, mute);
        if !requests.is_empty() {
            self.apply_requests(&requests)?;
        }
        self.set_notice(said);
        Ok(())
    }
}

impl Shell {
    /// How linked clips follow in the open project.
    pub(super) fn links_follow(&self) -> cutlass_model::LinkageSettings {
        self.session
            .as_ref()
            .map(cutlass_session::Session::linkage)
            .unwrap_or_default()
    }
}

fn by_its_timecode(link: &&LinedUp) -> bool {
    link.method == Method::Timecode
}

/// A clip's name for a notice, cut when it is long.
pub(super) fn name_of(draft: &Draft, id: &SegmentId) -> String {
    let name = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| segment.id == *id)
        .map(|segment| super::clip_name(draft, segment))
        .unwrap_or_default();
    if name.chars().count() <= NAME_LENGTH {
        return name;
    }
    let mut cut: String = name.chars().take(NAME_LENGTH - 1).collect();
    cut.push('\u{2026}');
    cut
}

/// The picked clips `ids` that a job does not use, each with why:
/// "left out b.mp4 (it plays in reverse; turn that off first)". `otherwise`
/// is why when nothing about the clip itself says so. `None` for none.
pub(super) fn left_out_words(draft: &Draft, ids: &[SegmentId], otherwise: &str) -> Option<String> {
    let clips = ids.iter().map(|id| {
        let why = super::agent_sync::why_not(draft, id).unwrap_or(otherwise);
        format!("{} ({why})", name_of(draft, id))
    });
    (!ids.is_empty()).then(|| format!("left out {}", list(clips)))
}

/// What was cut off clips that began before the timeline, each with how
/// much. `None` when nothing was.
fn trimmed_words(draft: &Draft, trimmed: &[(SegmentId, i64)]) -> Option<String> {
    let clips = trimmed.iter().map(|(id, early)| {
        #[allow(clippy::cast_precision_loss)]
        let seconds = *early as f64 / 1.0e6;
        format!("the first {seconds:.1} s of {}", name_of(draft, id))
    });
    (!trimmed.is_empty()).then(|| {
        format!(
            "trimmed {}, recorded before the timeline starts",
            list(clips)
        )
    })
}

/// `one`, `one and two`, or `one, two, three and 4 more`.
fn list(all: impl ExactSizeIterator<Item = String>) -> String {
    let count = all.len();
    let mut names: Vec<String> = all.take(NAMED).collect();
    if count > NAMED {
        names.push(format!("{} more", count - NAMED));
    }
    let last = names.pop().unwrap_or_default();
    if names.is_empty() {
        last
    } else {
        format!("{} and {last}", names.join(", "))
    }
}

/// "a.wav, b.wav and 2 more stayed", with why when all share the reason.
fn stayed_words(stayed: &[Stayed]) -> String {
    let names = list(stayed.iter().map(|clip| clip.name.clone()));
    match stayed.first() {
        Some(first) if stayed.iter().all(|clip| clip.why == first.why) => {
            format!("{names} stayed: {}", first.why)
        }
        _ => format!("{names} stayed"),
    }
}

/// Why the sound does not tie clip `index` to the video, the first clip.
/// The longest clip was not matched to the others but they to it, so what
/// was found of it is said of the video.
fn miss_of(up: &LineUp, index: usize) -> Option<SoundMiss> {
    let miss = |index: usize| up.clips.get(index).and_then(|clip| clip.missed);
    miss(index).or_else(|| miss(0))
}

/// Why no clip was lined up, when all of them say the same.
fn why_none(up: &LineUp) -> &'static str {
    match up.clips.first().and_then(|video| video.missed) {
        Some(SoundMiss::Unreadable) => return "the video's sound could not be read",
        Some(SoundMiss::Match(NoMatch::NoSound)) => {
            return "the video has no sound to match, and no timecode the others share";
        }
        _ => {}
    }
    let all = |why: SoundMiss| (1..up.clips.len()).all(|index| miss_of(up, index) == Some(why));
    if all(SoundMiss::Unreadable) {
        "the clips' sound could not be read"
    } else if all(SoundMiss::Match(NoMatch::NotSure)) {
        "the clips' sound repeats, so it fits the video's in more than one place"
    } else if all(SoundMiss::Match(NoMatch::NoSound)) {
        "there is no sound to match"
    } else if all(SoundMiss::Match(NoMatch::TooShort)) {
        "there is too little sound to match"
    } else if all(SoundMiss::Match(NoMatch::TooLong)) {
        "recordings over 12 hours long cannot be matched"
    } else {
        "the clips' sound does not match the video's"
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::path::Path;

    use cutlass_model::{
        Draft, MaterialAudio, MaterialId, MaterialVideo, Micros, Segment, SegmentId, TimeRange,
        Track, TrackType,
    };
    use cutlass_store::Folder;

    use cutlass_audio::NoMatch;
    use cutlass_speech::{Drift, LineUp, LinedUp, Method, SoundMiss};

    use cutlass_session::Request;

    use super::{SyncClip, Take, stayed_words};
    use crate::shell::Shell;
    use crate::shell::tests::{Temp, land_job, shell};

    pub(crate) const RATE: u32 = 8_000;

    /// A repeatable noise source.
    struct Noise(u64);

    impl Noise {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1_u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    /// `seconds` of a room: bursts of sound at times `seed` places.
    pub(crate) fn room(seed: u64, seconds: u32) -> Vec<f32> {
        let mut noise = Noise(seed);
        let mut events = Noise(seed.wrapping_mul(31).wrapping_add(7));
        let total = (seconds * RATE) as usize;
        let mut sound = vec![0.0_f32; total];
        let mut at = 0_usize;
        while at < total {
            let length = ((events.next().abs() * 0.4 + 0.1) * RATE as f32) as usize;
            let loud = events.next().abs() * 0.6 + 0.2;
            for sample in sound.iter_mut().skip(at).take(length) {
                *sample = noise.next() * loud;
            }
            at += length + ((events.next().abs() * 0.6 + 0.05) * RATE as f32) as usize;
        }
        sound
    }

    pub(crate) fn write_wav(path: &Path, samples: &[f32]) {
        write_wav_at(path, samples, None);
    }

    /// `seconds` is the time of day the recorder's clock said at the start.
    pub(crate) fn write_wav_at(path: &Path, samples: &[f32], seconds: Option<f64>) {
        let data = (samples.len() * 2) as u32;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&RATE.to_le_bytes());
        bytes.extend_from_slice(&(RATE * 2).to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data.to_le_bytes());
        for sample in samples {
            bytes.extend_from_slice(&((sample.clamp(-1.0, 1.0) * 30_000.0) as i16).to_le_bytes());
        }
        if let Some(seconds) = seconds {
            bytes.extend_from_slice(b"bext");
            bytes.extend_from_slice(&602_u32.to_le_bytes());
            bytes.extend_from_slice(&[0; 338]);
            let reference = (seconds * f64::from(RATE)) as u64;
            bytes.extend_from_slice(&reference.to_le_bytes());
            bytes.extend_from_slice(&[0; 256]);
            let size = (bytes.len() - 8) as u32;
            bytes[4..8].copy_from_slice(&size.to_le_bytes());
        }
        std::fs::write(path, bytes).unwrap();
    }

    /// A camera clip on the main track from one second, and on a sound
    /// lane a recorder's take of the same room, started 6.2 seconds into
    /// the camera's, and a take of another room.
    pub(crate) fn project(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        write_sounds(dir);
        Folder::new(project_draft()).save(dir).unwrap();
    }

    fn write_sounds(dir: &Path) {
        let camera = room(11, 24);
        write_wav(&dir.join("camera.wav"), &camera);
        let from = (6.2 * RATE as f32) as usize;
        let take: Vec<f32> = camera[from..from + 8 * RATE as usize]
            .iter()
            .map(|sample| sample * 0.4)
            .collect();
        write_wav(&dir.join("take.wav"), &take);
        write_wav(&dir.join("elsewhere.wav"), &room(5, 8));
    }

    fn project_draft() -> Draft {
        let mut draft = Draft::empty("draft");
        draft.config.maintrack_adsorb = false;
        draft.canvas_config.width = 2;
        draft.canvas_config.height = 1;
        draft.materials.videos.push(MaterialVideo {
            id: MaterialId::new("camera"),
            path: "camera.wav".to_owned(),
            duration: Micros(24_000_000),
            ..MaterialVideo::default()
        });
        for id in ["take", "elsewhere"] {
            draft.materials.audios.push(MaterialAudio {
                id: MaterialId::new(id),
                path: format!("{id}.wav"),
                duration: Micros(8_000_000),
                ..MaterialAudio::default()
            });
        }
        let whole = |id: &str, material: &str, start: i64, length: i64| {
            let mut segment = Segment::new(id, material, TimeRange::new(start, length));
            segment.source_range = Some(TimeRange::new(0, length));
            segment
        };
        draft.tracks[0]
            .segments
            .push(whole("video", "camera", 1_000_000, 24_000_000));
        let mut sound = Track::main("sound");
        sound.kind = TrackType::Audio;
        sound.segments.push(whole("take", "take", 0, 8_000_000));
        sound
            .segments
            .push(whole("elsewhere", "elsewhere", 30_000_000, 8_000_000));
        draft.tracks.push(sound);
        draft
    }

    fn segment<'a>(desktop: &'a Shell, id: &str) -> &'a Segment {
        let tracks = &desktop.draft().unwrap().tracks;
        tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id.as_str() == id)
            .unwrap()
    }

    fn start_of(desktop: &Shell, id: &str) -> i64 {
        segment(desktop, id).target.start.0
    }

    pub(crate) fn volume_of(desktop: &Shell, id: &str) -> f64 {
        segment(desktop, id).volume
    }

    /// The project of [`project`] open, with `picked` picked.
    fn opened(temp: &Temp, picked: &[&str]) -> Shell {
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        for id in picked {
            desktop.toggle_selected(SegmentId::new(*id));
        }
        desktop
    }

    fn sync(desktop: &mut Shell, mute: bool) {
        desktop.start_sync(mute).unwrap();
        land_job(desktop);
    }

    #[test]
    fn a_take_moves_to_where_its_sound_is_in_the_video_and_a_stranger_stays() {
        let temp = Temp::new();
        project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();

        // One clip, or two with no video among them, cannot be synced.
        desktop.select(Some(SegmentId::new("video")));
        assert!(!desktop.sync_enabled());
        assert_eq!(
            desktop.start_sync(false).unwrap_err().to_string(),
            "pick a video clip and the sound that goes with it, at normal speed and played forwards"
        );
        desktop.select(Some(SegmentId::new("take")));
        desktop.toggle_selected(SegmentId::new("elsewhere"));
        assert!(!desktop.sync_enabled());
        assert!(desktop.start_sync(false).is_err());

        desktop.toggle_selected(SegmentId::new("video"));
        assert!(desktop.sync_enabled());
        desktop.start_sync(false).unwrap();
        assert_eq!(desktop.job().map(|job| job.label), Some("Sync".to_owned()));
        land_job(&mut desktop);
        // The video starts at one second and the take belongs 6.2 seconds
        // into it. The step is five milliseconds.
        let landed = start_of(&desktop, "take");
        assert!((landed - 7_200_000).abs() <= 10_000, "{landed}");
        assert_eq!(start_of(&desktop, "video"), 1_000_000);
        assert_eq!(start_of(&desktop, "elsewhere"), 30_000_000);
        assert_eq!(
            desktop.notice(),
            "Synced 1 clip to the video; elsewhere.wav stayed: the sound does not match"
        );

        // Again, it is already in place; one undo puts the take back.
        desktop.start_sync(false).unwrap();
        land_job(&mut desktop);
        assert_eq!(start_of(&desktop, "take"), landed);
        assert_eq!(
            desktop.notice(),
            "The clips were already in sync; elsewhere.wav stayed: the sound does not match"
        );
        desktop.undo().unwrap();
        assert_eq!(start_of(&desktop, "take"), 0);
    }

    #[test]
    fn a_picked_clip_a_sync_cannot_use_is_named_with_why() {
        let temp = Temp::new();
        project(&temp.path);
        let mut desktop = opened(&temp, &["video", "take", "elsewhere"]);
        desktop
            .apply(Request::SetReverse {
                segment_id: "elsewhere".into(),
                reverse: true,
                path: String::new(),
            })
            .unwrap();
        sync(&mut desktop, false);
        assert_eq!(
            desktop.notice(),
            "Synced 1 clip to the video; left out elsewhere.wav (it plays in reverse; turn that off first)"
        );
    }

    #[test]
    fn sound_that_matches_nowhere_or_cannot_be_read_moves_nothing() {
        let temp = Temp::new();
        project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let before = desktop.draft().unwrap().clone();
        desktop.select(Some(SegmentId::new("video")));
        desktop.toggle_selected(SegmentId::new("elsewhere"));
        desktop.start_sync(false).unwrap();
        land_job(&mut desktop);
        assert_eq!(
            desktop.notice(),
            "the clips' sound does not match the video's"
        );
        assert_eq!(desktop.draft().unwrap(), &before);

        // The video's file is gone: nothing can be matched to it.
        std::fs::remove_file(temp.path.join("camera.wav")).unwrap();
        desktop.toggle_selected(SegmentId::new("take"));
        desktop.start_sync(false).unwrap();
        land_job(&mut desktop);
        assert_eq!(desktop.notice(), "the video's sound could not be read");
        assert_eq!(desktop.draft().unwrap(), &before);

        // A cancelled sync moves nothing and says nothing new.
        std::fs::write(temp.path.join("camera.wav"), b"not sound").unwrap();
        desktop.start_sync(false).unwrap();
        desktop.cancel_job();
        land_job(&mut desktop);
        assert_eq!(desktop.draft().unwrap(), &before);
    }

    #[test]
    fn a_loop_is_not_guessed_at_and_moves_nothing() {
        let temp = Temp::new();
        project(&temp.path);
        let bar = room(3, 4);
        write_wav(&temp.path.join("camera.wav"), &bar.repeat(6));
        write_wav(&temp.path.join("take.wav"), &bar.repeat(2));
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        let before = desktop.draft().unwrap().clone();
        desktop.select(Some(SegmentId::new("video")));
        desktop.toggle_selected(SegmentId::new("take"));
        desktop.start_sync(false).unwrap();
        land_job(&mut desktop);
        assert_eq!(
            desktop.notice(),
            "the clips' sound repeats, so it fits the video's in more than one place"
        );
        assert_eq!(desktop.draft().unwrap(), &before);
    }

    fn lined(start: i64, method: Method, group: usize) -> LinedUp {
        LinedUp {
            start,
            method,
            against: (method != Method::Reference).then_some(0),
            group,
            confidence: 1.0,
            drift: None,
            missed: None,
            loudness: None,
            clips: false,
        }
    }

    /// The clips `ids` as the job would have heard them.
    fn heard(desktop: &Shell, ids: &[&str]) -> Vec<SyncClip> {
        ids.iter()
            .map(|id| {
                let id = SegmentId::new(*id);
                let clip = cutlass_transcription::heard_clip(desktop.draft().unwrap(), &id);
                let clip = clip.unwrap();
                SyncClip {
                    id,
                    take: Take {
                        path: clip.path.clone().into(),
                        range: clip.range,
                    },
                    path: clip.path,
                }
            })
            .collect()
    }

    #[test]
    fn a_recorder_started_before_the_camera_is_synced_and_the_camera_muted() {
        let temp = Temp::new();
        std::fs::create_dir_all(&temp.path).unwrap();
        write_sounds(&temp.path);
        // The recorder ran 3 s before the camera, and the camera starts the
        // timeline, where the magnet holds it.
        let recorder = room(11, 24);
        write_wav(&temp.path.join("take.wav"), &recorder);
        write_wav(
            &temp.path.join("camera.wav"),
            &recorder[3 * RATE as usize..],
        );
        let mut draft = project_draft();
        draft.config.maintrack_adsorb = true;
        draft.materials.videos[0].duration = Micros(21_000_000);
        draft.materials.audios[0].duration = Micros(24_000_000);
        draft.tracks[0].segments[0].target = TimeRange::new(0, 21_000_000);
        draft.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 21_000_000));
        draft.tracks[1].segments[0].target.duration = Micros(24_000_000);
        draft.tracks[1].segments[0].source_range = Some(TimeRange::new(0, 24_000_000));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = opened(&temp, &["video", "take"]);
        let before = desktop.draft().unwrap().clone();
        sync(&mut desktop, true);
        assert_eq!(
            desktop.notice(),
            "Synced 1 clip to the video and muted the video's own sound; \
             trimmed the first 3.0 s of take.wav, recorded before the timeline starts"
        );
        assert_eq!(start_of(&desktop, "video"), 0);
        assert_eq!(volume_of(&desktop, "video"), 0.0);
        let take = segment(&desktop, "take");
        assert_eq!(take.target.start, Micros(0));
        let source = take.source_range.as_ref().unwrap();
        assert!((source.start.0 - 3_000_000).abs() <= 10_000, "{source:?}");
        assert_eq!(source.end(), Micros(24_000_000));
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().tracks, before.tracks);
    }

    #[test]
    fn clocks_that_part_are_named() {
        let temp = Temp::new();
        project(&temp.path);
        let mut desktop = opened(&temp, &["video", "take"]);
        let clips = heard(&desktop, &["video", "take"]);
        let up = |ppm: f32, apart: i64| LineUp {
            reference: 0,
            clips: vec![
                lined(0, Method::Reference, 0),
                LinedUp {
                    drift: Some(Drift { ppm, apart }),
                    ..lined(2_000_000, Method::Sound, 0)
                },
            ],
        };
        desktop
            .land_sync(&clips, None, &up(-90.0, 45_000), false)
            .unwrap();
        assert_eq!(start_of(&desktop, "take"), 3_000_000);
        assert_eq!(
            desktop.notice(),
            "Synced 1 clip to the video; the recorders' clocks differ, by 45 ms at the clip's ends"
        );
        // Ten milliseconds from end to end is not worth saying.
        desktop
            .land_sync(&clips, None, &up(20.0, 5_000), false)
            .unwrap();
        assert_eq!(desktop.notice(), "The clips were already in sync");
    }

    #[test]
    fn a_place_by_creation_time_never_moves_a_clip() {
        let temp = Temp::new();
        project(&temp.path);
        let mut desktop = opened(&temp, &["video", "take", "elsewhere"]);
        let before = desktop.draft().unwrap().clone();
        let guess = |start: i64, method: Method, group: usize| LinedUp {
            missed: Some(SoundMiss::Match(NoMatch::NoSound)),
            ..lined(start, method, group)
        };
        let mut up = LineUp {
            reference: 0,
            clips: vec![
                lined(0, Method::Reference, 0),
                guess(3_000_000, Method::Created, 1),
                // Tied to the second alone, so where it is against the video
                // is as much of a guess.
                lined(4_000_000, Method::Sound, 1),
            ],
        };
        up.clips[2].against = Some(1);
        let clips = heard(&desktop, &["video", "take", "elsewhere"]);
        assert!(desktop.land_sync(&clips, None, &up, true).is_err());
        assert_eq!(desktop.draft().unwrap(), &before);

        // The same in whole files: two silent movies made 3 seconds apart.
        for (name, second) in [("camera.wav", 0), ("take.wav", 3)] {
            let made = std::process::Command::new("ffmpeg")
                .args(["-y", "-loglevel", "error", "-f", "lavfi", "-i"])
                .args(["color=duration=24:size=32x32:rate=5", "-c:v", "mpeg4"])
                .arg("-metadata")
                .arg(format!("creation_time=2026-12-23T10:00:0{second}Z"))
                .args(["-f", "mp4"])
                .arg(temp.path.join(name))
                .status();
            if !made.is_ok_and(|status| status.success()) {
                eprintln!("not available: ffmpeg");
                return;
            }
        }
        desktop.toggle_selected(SegmentId::new("elsewhere"));
        sync(&mut desktop, false);
        assert_eq!(
            desktop.notice(),
            "the video has no sound to match, and no timecode the others share"
        );
        assert_eq!(desktop.draft().unwrap(), &before);
    }

    #[test]
    fn muting_the_camera_is_one_undo_step_with_the_move() {
        let temp = Temp::new();
        project(&temp.path);
        let mut desktop = opened(&temp, &["video", "take", "elsewhere"]);
        assert!(desktop.sync_can_mute());
        let before = desktop.draft().unwrap().clone();
        sync(&mut desktop, true);
        assert!((start_of(&desktop, "take") - 7_200_000).abs() <= 10_000);
        assert_eq!(volume_of(&desktop, "video"), 0.0);
        assert_eq!(volume_of(&desktop, "take"), 1.0);
        assert_eq!(volume_of(&desktop, "elsewhere"), 1.0);
        assert_eq!(
            desktop.notice(),
            "Synced 1 clip to the video and muted the video's own sound; \
             elsewhere.wav stayed: the sound does not match"
        );
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap().tracks, before.tracks);

        // Clips already in sync are still muted for.
        desktop.redo().unwrap();
        desktop.undo().unwrap();
        sync(&mut desktop, false);
        assert_eq!(volume_of(&desktop, "video"), 1.0);
        sync(&mut desktop, true);
        assert_eq!(volume_of(&desktop, "video"), 0.0);
        assert!(
            desktop
                .notice()
                .starts_with("The clips were already in sync; muted the video's own sound")
        );
    }

    #[test]
    fn muting_the_camera_mutes_the_sound_taken_off_it() {
        let temp = Temp::new();
        project(&temp.path);
        let mut desktop = opened(&temp, &["video", "take"]);
        desktop
            .apply(Request::ExtractAudio {
                source_id: "video".into(),
                track_id: "own".into(),
                segment_id: "own-sound".into(),
                material_id: "m-own-sound".into(),
            })
            .unwrap();
        // Its row is locked, so it cannot be muted: nothing happens.
        let row = desktop.track_of(&"own-sound".into()).unwrap();
        let lock = cutlass_model::TrackAttribute::LOCK;
        desktop.toggle_attribute(row.clone(), lock).unwrap();
        assert_eq!(
            desktop.start_sync(true).unwrap_err().to_string(),
            "the track is locked"
        );
        desktop.toggle_attribute(row, lock).unwrap();
        sync(&mut desktop, true);
        assert_eq!(
            desktop.notice(),
            "Synced 1 clip to the video and muted the video's own sound"
        );
        assert_eq!(volume_of(&desktop, "own-sound"), 0.0);
        assert_eq!(volume_of(&desktop, "take"), 1.0);
    }

    #[test]
    fn a_video_whose_recording_did_not_match_keeps_its_sound() {
        let temp = Temp::new();
        project(&temp.path);
        let mut desktop = opened(&temp, &["video", "elsewhere"]);
        let before = desktop.draft().unwrap().clone();
        sync(&mut desktop, true);
        assert_eq!(desktop.draft().unwrap(), &before);
    }

    #[test]
    fn timecode_places_what_sound_does_not() {
        let temp = Temp::new();
        project(&temp.path);
        let dir = &temp.path;
        write_wav_at(&dir.join("camera.wav"), &room(11, 24), Some(36_000.0));
        write_wav_at(&dir.join("take.wav"), &room(5, 8), Some(36_006.5));
        write_wav_at(&dir.join("elsewhere.wav"), &room(7, 8), Some(50_000.0));
        let mut desktop = opened(&temp, &["video", "take", "elsewhere"]);
        sync(&mut desktop, false);
        assert_eq!(start_of(&desktop, "take"), 7_500_000);
        assert_eq!(start_of(&desktop, "elsewhere"), 30_000_000);
        assert_eq!(
            desktop.notice(),
            "Synced 1 clip to the video by timecode; \
             elsewhere.wav stayed: the sound does not match"
        );
    }

    #[test]
    fn a_notice_names_a_few_clips_and_counts_the_rest() {
        let stayed = |names: &[(&str, &str)]| {
            let clips: Vec<super::Stayed> = names
                .iter()
                .map(|(name, why)| super::Stayed {
                    name: (*name).to_owned(),
                    why: (*why).to_owned(),
                })
                .collect();
            stayed_words(&clips)
        };
        assert_eq!(stayed(&[("a", "x")]), "a stayed: x");
        assert_eq!(stayed(&[("a", "x"), ("b", "y")]), "a and b stayed");
        assert_eq!(
            stayed(&[("a", "x"), ("b", "x"), ("c", "x"), ("d", "x"), ("e", "x")]),
            "a, b, c and 2 more stayed: x"
        );
    }

    /// A real film and its own sound, recorded badly: half a minute of it
    /// from 21.337 s in, thin, quiet, noisy and packed small. The film is
    /// read only.
    #[test]
    fn a_real_film_and_its_spoiled_sound_sync_within_five_milliseconds() {
        const FILM: &str = "Expo - You Don't Need a Mac to Build iOS Apps Anymore.mp4";
        let film = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files")
            .join(FILM);
        if !film.is_file() {
            eprintln!("not available: {}", film.display());
            return;
        }
        let temp = Temp::new();
        std::fs::create_dir_all(&temp.path).unwrap();
        let made = std::process::Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-i"])
            .arg(&film)
            .args([
                "-f",
                "lavfi",
                "-i",
                "anoisesrc=color=pink:amplitude=0.02:seed=7",
            ])
            .arg("-filter_complex")
            .arg(
                "[0:a]atrim=21.337:51.337,asetpts=PTS-STARTPTS,\
                 aformat=sample_rates=16000:channel_layouts=mono,\
                 highpass=f=300,lowpass=f=3400,volume=0.25[a];\
                 [1:a]aformat=sample_rates=16000:channel_layouts=mono[n];\
                 [a][n]amix=duration=first:normalize=0,\
                 acompressor=threshold=0.05:ratio=6[out]",
            )
            .args(["-map", "[out]", "-c:a", "pcm_s16le"])
            .arg(temp.path.join("take.wav"))
            .status();
        if !made.is_ok_and(|status| status.success()) {
            eprintln!("not available: ffmpeg");
            return;
        }
        std::fs::copy(&film, temp.path.join("camera.mp4")).unwrap();
        let mut draft = project_draft();
        draft.materials.videos[0].path = "camera.mp4".to_owned();
        draft.materials.videos[0].duration = Micros(60_000_000);
        let video = &mut draft.tracks[0].segments[0];
        video.target.duration = Micros(60_000_000);
        video.source_range = Some(TimeRange::new(0, 60_000_000));
        draft.materials.audios[0].duration = Micros(30_000_000);
        let take = &mut draft.tracks[1].segments[0];
        take.target.duration = Micros(30_000_000);
        take.source_range = Some(TimeRange::new(0, 30_000_000));
        Folder::new(draft).save(&temp.path).unwrap();
        let mut desktop = opened(&temp, &["video", "take"]);
        sync(&mut desktop, true);
        let off = start_of(&desktop, "take") - 22_337_000;
        eprintln!("off by {off} us: {}", desktop.notice());
        assert!(off.abs() <= 5_000, "{off}: {}", desktop.notice());
        assert_eq!(volume_of(&desktop, "video"), 0.0);
    }
}
