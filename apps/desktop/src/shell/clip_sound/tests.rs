use std::path::Path;

use cutlass_model::{
    Draft, FillChannel, MaterialAudio, MaterialDraft, MaterialId, Micros, Segment, SegmentId,
    TimeRange, Track, TrackAttribute, TrackType, VoiceChange,
};
use cutlass_store::Folder;

use crate::shell::tests::{Temp, land_job, shell};
use crate::shell::{Shell, ShellError};

const RATE: u32 = 48_000;

/// Two seconds of a 440 Hz tone at `level` of full scale, mono 16-bit.
fn write_tone(path: &Path, level: f32) {
    let frames = 2 * RATE;
    let data = frames * 2;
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
    for n in 0..frames {
        let value = level * (std::f32::consts::TAU * 440.0 * n as f32 / RATE as f32).sin();
        bytes.extend_from_slice(&((value * 32_767.0) as i16).to_le_bytes());
    }
    std::fs::write(path, bytes).unwrap();
}

/// On a sound lane, `loud` and `quiet`, the same tone 20 dB apart; on a
/// title lane, `words`; and `group`, a compound clip, on a third lane.
fn project(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    write_tone(&dir.join("loud.wav"), 0.5);
    write_tone(&dir.join("quiet.wav"), 0.05);
    let mut draft = Draft::empty("draft");
    draft.config.maintrack_adsorb = false;
    let mut sound = Track::main("sound");
    sound.kind = TrackType::Audio;
    for (index, name) in ["loud", "quiet"].into_iter().enumerate() {
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new(name),
            path: format!("{name}.wav"),
            duration: Micros(2_000_000),
            ..MaterialAudio::default()
        });
        let at = index as i64 * 2_000_000;
        let mut segment = Segment::new(name, name, TimeRange::new(at, 2_000_000));
        segment.source_range = Some(TimeRange::new(0, 2_000_000));
        sound.segments.push(segment);
    }
    draft.tracks.push(sound);
    let mut titles = Track::main("titles");
    titles.kind = TrackType::Text;
    titles
        .segments
        .push(Segment::new("words", "words", TimeRange::new(0, 1_000_000)));
    draft.tracks.push(titles);
    draft.materials.drafts.push(MaterialDraft {
        id: MaterialId::new("inside"),
        ..MaterialDraft::default()
    });
    let mut groups = Track::main("groups");
    groups.kind = TrackType::Video;
    groups.segments.push(Segment::new(
        "group",
        "inside",
        TimeRange::new(0, 1_000_000),
    ));
    draft.tracks.push(groups);
    Folder::new(draft).save(dir).unwrap();
}

fn opened(temp: &Temp) -> Shell {
    project(&temp.path);
    let mut desktop = shell();
    desktop.open_folder(&temp.path).unwrap();
    desktop
}

fn segment<'a>(desktop: &'a Shell, id: &str) -> &'a Segment {
    desktop
        .draft()
        .unwrap()
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| segment.id.as_str() == id)
        .unwrap()
}

fn select(desktop: &mut Shell, ids: &[&str]) {
    desktop.select_box(ids.iter().map(|id| SegmentId::new(*id)), false);
}

#[test]
fn normalize_brings_every_selected_clip_to_one_loudness_in_one_undo_step() {
    let temp = Temp::new();
    let mut desktop = opened(&temp);
    let loud = desktop.clip_loudness_now(&SegmentId::new("loud")).unwrap();
    let quiet = desktop.clip_loudness_now(&SegmentId::new("quiet")).unwrap();
    assert!((loud - quiet - 20.0).abs() < 0.1, "{loud} {quiet}");

    select(&mut desktop, &["loud", "quiet", "words"]);
    desktop.normalize_selected(-16.0).unwrap();
    assert!(desktop.normalizing());
    land_job(&mut desktop);
    assert!(!desktop.normalizing());
    for (id, measured) in [("loud", loud), ("quiet", quiet)] {
        let normalize = segment(&desktop, id).normalize.clone().unwrap();
        assert_eq!(normalize.target, -16.0);
        assert!((normalize.gain_db - (-16.0 - measured)).abs() < 1e-9);
        // Heard with its gain, the clip reads the target.
        let heard = measured + normalize.gain_db;
        assert!((heard + 16.0).abs() < 1e-9);
    }
    assert!(segment(&desktop, "words").normalize.is_none());
    desktop.undo().unwrap();
    assert!(segment(&desktop, "loud").normalize.is_none());
    assert!(segment(&desktop, "quiet").normalize.is_none());
    desktop.redo().unwrap();

    select(&mut desktop, &["quiet"]);
    assert_eq!(
        desktop.clip_sound().unwrap().normalize.map(|n| n.target),
        Some(-16.0)
    );
    desktop.clear_normalize().unwrap();
    assert!(segment(&desktop, "quiet").normalize.is_none());
    assert!(segment(&desktop, "loud").normalize.is_some());
}

#[test]
fn normalize_refuses_a_target_out_of_range_and_a_selection_with_no_sound() {
    let temp = Temp::new();
    let mut desktop = opened(&temp);
    select(&mut desktop, &["loud"]);
    assert!(desktop.normalize_selected(0.0).is_err());
    select(&mut desktop, &["words"]);
    assert!(desktop.clip_sound().is_none());
    assert!(matches!(
        desktop.normalize_selected(-14.0),
        Err(ShellError::Unavailable(_))
    ));
    assert!(desktop.job().is_none());
    // A compound with nothing inside measures no loudness: the job says so
    // and stores nothing.
    select(&mut desktop, &["group"]);
    desktop.normalize_selected(-14.0).unwrap();
    land_job(&mut desktop);
    assert!(segment(&desktop, "group").normalize.is_none());
    assert!(
        desktop.notice().contains("too short or too quiet"),
        "{}",
        desktop.notice()
    );
}

#[test]
fn a_locked_lane_is_left_out_and_alone_it_is_refused() {
    let temp = Temp::new();
    project(&temp.path);
    let mut folder = Folder::read(&temp.path).unwrap();
    folder.draft.tracks[1].attribute = TrackAttribute(TrackAttribute::LOCK);
    folder.save(&temp.path).unwrap();
    let mut desktop = shell();
    desktop.open_folder(&temp.path).unwrap();
    select(&mut desktop, &["loud"]);
    assert!(desktop.set_fill_channel(Some(FillChannel::Left)).is_err());
    assert!(segment(&desktop, "loud").fill_channel.is_none());
}

#[test]
fn fill_channel_and_the_voice_go_on_the_selection_and_undo_together() {
    let temp = Temp::new();
    let mut desktop = opened(&temp);
    select(&mut desktop, &["loud", "quiet"]);
    desktop.set_fill_channel(Some(FillChannel::Right)).unwrap();
    assert_eq!(
        segment(&desktop, "loud").fill_channel,
        Some(FillChannel::Right)
    );
    assert_eq!(
        segment(&desktop, "quiet").fill_channel,
        Some(FillChannel::Right)
    );
    desktop.undo().unwrap();
    assert_eq!(segment(&desktop, "loud").fill_channel, None);
    assert_eq!(segment(&desktop, "quiet").fill_channel, None);

    select(&mut desktop, &["quiet"]);
    let voice = VoiceChange::new("chipmunk", 0.5);
    desktop.set_voice(Some(voice.clone()), false).unwrap();
    assert_eq!(segment(&desktop, "quiet").voice, Some(voice.clone()));
    assert!(segment(&desktop, "loud").voice.is_none());
    assert_eq!(desktop.clip_sound().unwrap().voice, Some(voice));
    desktop.set_voice(None, false).unwrap();
    assert!(segment(&desktop, "quiet").voice.is_none());
}

#[test]
fn apply_to_all_changes_every_clip_with_its_own_sound_and_skips_a_compound() {
    let temp = Temp::new();
    let mut desktop = opened(&temp);
    select(&mut desktop, &["group"]);
    assert!(!desktop.clip_sound().unwrap().takes_voice);
    assert!(
        desktop
            .set_voice(Some(VoiceChange::new("deep", 1.0)), false)
            .is_err()
    );
    desktop
        .set_voice(Some(VoiceChange::new("hall", 1.0)), true)
        .unwrap();
    for id in ["loud", "quiet"] {
        assert_eq!(
            segment(&desktop, id).voice.as_ref().map(|v| v.id.as_str()),
            Some("hall")
        );
    }
    assert!(segment(&desktop, "group").voice.is_none());
    assert!(segment(&desktop, "words").voice.is_none());
    desktop.undo().unwrap();
    assert!(segment(&desktop, "loud").voice.is_none());
}

#[test]
fn every_voice_the_panel_offers_is_named_to_the_assistant() {
    let about = cutlass_agent::ops()
        .into_iter()
        .find(|op| op.name == "set_voice")
        .unwrap()
        .about;
    for preset in cutlass_audio::VOICE_FILTERS
        .iter()
        .chain(cutlass_audio::VOICE_CHARACTERS.iter())
    {
        assert!(
            about.contains(&format!(" {},", preset.id))
                || about.contains(&format!(" {}.", preset.id)),
            "{} is not in set_voice",
            preset.id
        );
    }
}
