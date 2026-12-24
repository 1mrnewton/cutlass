//! An export that plays a clip whose file is gone, or went or changed while
//! it was read, says so: the file is still written, and never unsaid.

use cutlass_model::{
    Draft, MaterialAudio, MaterialVideo, Micros, Segment, TimeRange, Track, TrackAttribute,
    TrackType,
};

use super::*;
use crate::shell::matting::tests::open_grouped_with;
use crate::shell::tests::land_job;
use crate::shell::{ExportRequest, ExportSpan, GifExport};

fn whole() -> TimeRange {
    TimeRange::new(0, 300_000)
}

/// A GIF of the whole project, written by the Rust encoder on any machine.
fn gif(root: &Path, name: &str) -> ExportRequest {
    ExportRequest {
        path: root.join(name),
        short_side: 480,
        picture: false,
        sound: false,
        gif: Some(GifExport::default()),
        span: ExportSpan::Whole,
        ..ExportRequest::default()
    }
}

#[test]
fn an_export_with_every_file_there_names_nothing() {
    let (mut shell, temp) = open_grouped_with("media-there", |_| {});
    let request = gif(&temp, "out.gif");
    shell.export(request.clone()).unwrap();
    land_job(&mut shell);
    assert_eq!(shell.notice(), "Exported out.gif");
    assert!(shell.export_unmade().is_empty());
    assert_eq!(
        shell.export_wrote(&request.path),
        format!("wrote {}", request.path.display())
    );
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn an_export_of_a_clip_whose_file_is_gone_is_written_and_names_the_clip_and_the_file() {
    let (mut shell, temp) = open_grouped_with("media-gone", |_| {});
    // Moved away while the project is open, as a renamed file or an
    // unplugged drive is.
    std::fs::rename(temp.join("pattern.png"), temp.join("moved.png")).unwrap();
    let request = gif(&temp, "out.gif");
    shell.export(request.clone()).unwrap();
    land_job(&mut shell);
    assert!(request.path.is_file(), "the file is still written");
    let notice = shell.notice().to_owned();
    assert!(
        notice.starts_with("Exported out.gif, but nothing plays in p (its file is missing: "),
        "{notice}"
    );
    assert!(notice.contains("pattern.png"), "{notice}");
    // The assistant's answer says it too, and so does a look at a frame.
    let wrote = shell.export_wrote(&request.path);
    assert!(
        wrote.contains("In it nothing plays in p (its file is missing: "),
        "{wrote}"
    );
    let looked = shell.look(None, None).unwrap().missing;
    assert!(looked.contains("nothing plays in p"), "{looked}");
    // Put back, the next export names nothing.
    std::fs::rename(temp.join("moved.png"), temp.join("pattern.png")).unwrap();
    shell.export(gif(&temp, "again.gif")).unwrap();
    land_job(&mut shell);
    assert_eq!(shell.notice(), "Exported again.gif");
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn a_still_of_a_clip_whose_file_is_gone_names_it() {
    let (shell, temp) = open_grouped_with("media-still", |_| {});
    std::fs::remove_file(temp.join("pattern.png")).unwrap();
    let (_, unmade) = shell.wanted(shell.draft().unwrap(), &[&TimeRange::new(0, 1)], &[]);
    assert!(
        unmade.to_string().starts_with("nothing plays in p ("),
        "{unmade}"
    );
    // Outside what is written, it is not named.
    let after = TimeRange::new(5_000_000, 1);
    let (_, unmade) = shell.wanted(shell.draft().unwrap(), &[&after], &[]);
    assert!(unmade.is_empty(), "{unmade}");
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn a_file_that_goes_or_changes_while_the_export_reads_it_is_named() {
    let (mut shell, temp) = open_grouped_with("media-during", |_| {});
    let file = temp.join("pattern.png");
    let draft = shell.draft().unwrap().clone();
    // Untouched: nothing to say.
    let makes = shell.export_makes(&draft, &[&whole()], &[]);
    assert!(makes.land(&mut shell).is_empty());
    // Cut short while the export runs.
    let makes = shell.export_makes(&draft, &[&whole()], &[]);
    let bytes = std::fs::read(&file).unwrap();
    std::fs::write(&file, &bytes[..bytes.len() / 2]).unwrap();
    let unmade = makes.land(&mut shell).to_string();
    assert!(
        unmade.starts_with(
            "the picture or the sound may be broken in p (its file changed during the export: "
        ),
        "{unmade}"
    );
    assert!(unmade.ends_with("pattern.png)"), "{unmade}");
    // Gone while the export runs.
    std::fs::write(&file, &bytes).unwrap();
    let makes = shell.export_makes(&draft, &[&whole()], &[]);
    std::fs::remove_file(&file).unwrap();
    let unmade = makes.land(&mut shell).to_string();
    assert!(
        unmade.contains("may be broken in p (its file was moved or deleted during the export: "),
        "{unmade}"
    );
    // Gone before it starts, it is named once, as missing.
    let makes = shell.export_makes(&draft, &[&whole()], &[]);
    let unmade = makes.land(&mut shell).to_string();
    assert!(unmade.starts_with("nothing plays in p ("), "{unmade}");
    assert!(!unmade.contains("may be broken"), "{unmade}");
    let _ = std::fs::remove_dir_all(&temp);
}

/// A second photo `q` beside `p` in the compound, playing `other.png`.
fn second_photo(inner: &mut Draft) {
    inner.materials.videos.push(MaterialVideo {
        id: "other".into(),
        kind: "photo".into(),
        width: 16,
        height: 16,
        duration: Micros(300_000),
        path: "other.png".into(),
        ..MaterialVideo::default()
    });
    let mut row = Track::main("over");
    let mut photo = Segment::new("q", "other", whole());
    photo.source_range = Some(whole());
    row.segments.push(photo);
    inner.tracks.push(row);
}

#[test]
fn two_clips_with_two_lost_files_are_each_named_with_their_own_file() {
    let (mut shell, temp) = open_grouped_with("media-two", second_photo);
    // Neither file is there: `other.png` never was.
    std::fs::remove_file(temp.join("pattern.png")).unwrap();
    let request = gif(&temp, "out.gif");
    shell.export(request.clone()).unwrap();
    land_job(&mut shell);
    let wrote = shell.export_wrote(&request.path);
    let p = wrote.find("nothing plays in p (its file is missing: ");
    let q = wrote.find("nothing plays in q (its file is missing: ");
    assert!(p.is_some() && q.is_some(), "{wrote}");
    // Each path follows its own clip.
    let (p, q) = (p.unwrap(), q.unwrap());
    let (of_p, of_q) = if p < q {
        (&wrote[p..q], &wrote[q..])
    } else {
        (&wrote[p..], &wrote[q..p])
    };
    assert!(
        of_p.contains("pattern.png") && !of_p.contains("other.png"),
        "{wrote}"
    );
    assert!(
        of_q.contains("other.png") && !of_q.contains("pattern.png"),
        "{wrote}"
    );
    assert_eq!(
        shell.notice(),
        format!("Exported out.gif, but {}", shell.export_unmade())
    );
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn a_file_deleted_and_another_changed_during_an_export_are_each_told_as_they_are() {
    let (mut shell, temp) = open_grouped_with("media-both", second_photo);
    let (first, second) = (temp.join("pattern.png"), temp.join("other.png"));
    let bytes = std::fs::read(&first).unwrap();
    std::fs::write(&second, &bytes).unwrap();
    let draft = shell.draft().unwrap().clone();
    let makes = shell.export_makes(&draft, &[&whole()], &[]);
    std::fs::remove_file(&first).unwrap();
    std::fs::write(&second, &bytes[..bytes.len() / 2]).unwrap();
    let unmade = makes.land(&mut shell).to_string();
    let deleted = "may be broken in p (its file was moved or deleted during the export: ";
    let changed = "may be broken in q (its file changed during the export: ";
    assert!(
        unmade.contains(deleted) && unmade.contains(changed),
        "{unmade}"
    );
    let q = unmade.find(changed).unwrap();
    assert!(unmade[q..].contains("other.png"), "{unmade}");
    assert!(!unmade[q..].contains("pattern.png"), "{unmade}");
    // Two clips that play one lost file are told together, once.
    std::fs::write(&first, &bytes).unwrap();
    let mut draft = draft;
    let inner = draft.materials.drafts[0].draft.as_deref_mut().unwrap();
    inner.materials.videos[1].path = "pattern.png".into();
    let makes = shell.export_makes(&draft, &[&whole()], &[]);
    std::fs::remove_file(&first).unwrap();
    let unmade = makes.land(&mut shell).to_string();
    assert!(
        unmade.starts_with(
            "the picture or the sound may be broken in p, q (its file was moved or deleted"
        ),
        "{unmade}"
    );
    assert_eq!(unmade.matches("pattern.png").count(), 1, "{unmade}");
    let _ = std::fs::remove_dir_all(&temp);
}

/// A song `song` under the photo, playing `song.wav`, which is not there.
fn lost_song(inner: &mut Draft) {
    let mut row = Track::main("music");
    row.kind = TrackType::Audio;
    inner.materials.audios.push(MaterialAudio {
        id: "music".into(),
        path: "song.wav".into(),
        duration: Micros(300_000),
        ..MaterialAudio::default()
    });
    let mut song = Segment::new("song", "music", whole());
    song.source_range = Some(whole());
    row.segments.push(song);
    inner.tracks.push(row);
}

#[test]
fn a_picture_written_without_sound_says_nothing_of_a_lost_song() {
    let (mut shell, temp) = open_grouped_with("media-song", lost_song);
    // A GIF holds no sound, and neither does a look at a frame.
    let request = gif(&temp, "out.gif");
    shell.export(request.clone()).unwrap();
    land_job(&mut shell);
    assert_eq!(shell.notice(), "Exported out.gif");
    assert!(shell.export_unmade().is_empty());
    assert_eq!(shell.look(None, None).unwrap().missing, "");
    // What is written with its sound names the song, and only the song.
    let draft = shell.draft().unwrap();
    let (_, unmade) = shell.wanted(draft, &[&whole()], &[&whole()]);
    let unmade = unmade.to_string();
    assert!(
        unmade.starts_with("nothing plays in song (its file is missing: "),
        "{unmade}"
    );
    assert!(unmade.ends_with("song.wav)"), "{unmade}");
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn a_sound_written_alone_says_nothing_of_a_lost_video_on_a_muted_row() {
    let (shell, temp) = open_grouped_with("media-muted", |inner| {
        inner.materials.videos.push(MaterialVideo {
            id: "film".into(),
            kind: "video".into(),
            width: 16,
            height: 16,
            duration: Micros(300_000),
            path: "film.mp4".into(),
            ..MaterialVideo::default()
        });
        let mut row = Track::main("quiet");
        row.attribute = TrackAttribute(TrackAttribute::MUTE);
        let mut film = Segment::new("v", "film", whole());
        film.source_range = Some(whole());
        row.segments.push(film);
        inner.tracks.push(row);
    });
    let draft = shell.draft().unwrap();
    // The sound alone: the film is not in it, and the photo has none.
    let (_, unmade) = shell.wanted(draft, &[], &[&whole()]);
    assert!(unmade.is_empty(), "{unmade}");
    // Its picture is.
    let (_, unmade) = shell.wanted(draft, &[&whole()], &[]);
    let unmade = unmade.to_string();
    assert!(
        unmade.starts_with("nothing plays in v (its file is missing: "),
        "{unmade}"
    );
    assert!(unmade.ends_with("film.mp4)"), "{unmade}");
    // Heard again, the sound names it.
    let mut draft = draft.clone();
    let inner = draft.materials.drafts[0].draft.as_deref_mut().unwrap();
    inner.tracks[1].attribute = TrackAttribute(0);
    let (_, unmade) = shell.wanted(&draft, &[], &[&whole()]);
    assert!(
        unmade.to_string().starts_with("nothing plays in v ("),
        "{unmade}"
    );
    let _ = std::fs::remove_dir_all(&temp);
}

#[test]
fn many_lost_files_name_the_first_few_and_count_the_rest() {
    let (shell, temp) = open_grouped_with("media-many", |inner| {
        for index in 0..6 {
            inner.materials.videos.push(MaterialVideo {
                id: format!("m{index}").into(),
                kind: "photo".into(),
                path: format!("lost{index}.png"),
                ..MaterialVideo::default()
            });
            let mut row = Track::main(format!("row{index}"));
            let id = format!("c{index}");
            let mut photo = Segment::new(id, format!("m{index}"), whole());
            photo.source_range = Some(whole());
            row.segments.push(photo);
            inner.tracks.push(row);
        }
    });
    let (_, unmade) = shell.wanted(shell.draft().unwrap(), &[&whole()], &[]);
    let unmade = unmade.to_string();
    for index in 0..4 {
        assert!(unmade.contains(&format!("lost{index}.png")), "{unmade}");
    }
    assert!(!unmade.contains("lost4.png"), "{unmade}");
    assert!(
        unmade.ends_with(" and 2 more files are gone or changed"),
        "{unmade}"
    );
    let _ = std::fs::remove_dir_all(&temp);
}

/// A WAV of the whole project's sound.
fn wav(root: &Path, name: &str) -> ExportRequest {
    ExportRequest {
        path: root.join(name),
        picture: false,
        sound: true,
        audio: crate::shell::SoundFormat {
            codec: cutlass_codec::CodecId::Pcm,
            ..crate::shell::SoundFormat::default()
        },
        span: ExportSpan::Whole,
        ..ExportRequest::default()
    }
}

/// A third of a second of a 16-bit mono wave at 48 kHz, every sample 8000.
fn write_song(path: &Path) {
    let payload: Vec<u8> = std::iter::repeat_n(8_000_i16.to_le_bytes(), 14_400)
        .flatten()
        .collect();
    let data = u32::try_from(payload.len()).unwrap();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&48_000_u32.to_le_bytes());
    bytes.extend_from_slice(&96_000_u32.to_le_bytes());
    bytes.extend_from_slice(&2_u16.to_le_bytes());
    bytes.extend_from_slice(&16_u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data.to_le_bytes());
    bytes.extend_from_slice(&payload);
    std::fs::write(path, bytes).unwrap();
}

/// A song whose file is there and is no sound, or may not be opened, was
/// written as silence and the export said "Exported": the file being
/// there, nothing named it. The export fails now and says which clip and
/// which file, and writes no file.
#[test]
fn a_sound_export_of_a_song_that_cannot_be_read_fails_and_names_it() {
    // The song's file is written once the project is open.
    let (mut shell, temp) = open_grouped_with("media-unread", lost_song);
    write_song(&temp.join("song.wav"));
    let request = wav(&temp, "good.wav");
    shell.export(request.clone()).unwrap();
    land_job(&mut shell);
    assert_eq!(shell.notice(), "Exported good.wav");
    assert!(request.path.is_file());

    std::fs::write(temp.join("song.wav"), [0x5a_u8; 1_000]).unwrap();
    let request = wav(&temp, "junk.wav");
    shell.export(request.clone()).unwrap();
    land_job(&mut shell);
    let notice = shell.notice().to_owned();
    assert!(
        notice.contains("song could not read the sound of"),
        "{notice}"
    );
    assert!(notice.contains("song.wav"), "{notice}");
    assert!(!request.path.exists(), "no silent file is left");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        write_song(&temp.join("song.wav"));
        let locked = std::fs::Permissions::from_mode(0o000);
        std::fs::set_permissions(temp.join("song.wav"), locked).unwrap();
        // Whoever may read any file, as root may, has nothing locked.
        if std::fs::File::open(temp.join("song.wav")).is_err() {
            let request = wav(&temp, "locked.wav");
            shell.export(request.clone()).unwrap();
            land_job(&mut shell);
            let notice = shell.notice().to_owned();
            assert!(
                notice.contains("song could not read the sound of"),
                "{notice}"
            );
            assert!(!request.path.exists(), "no silent file is left");
        }
        let open = std::fs::Permissions::from_mode(0o600);
        let _ = std::fs::set_permissions(temp.join("song.wav"), open);
    }
    let _ = std::fs::remove_dir_all(&temp);
}
