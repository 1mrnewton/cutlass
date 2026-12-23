use cutlass_effects::{MATTING, Matting, Pick, PickClick, REMOVAL, Removal};
use cutlass_model::{
    Algorithm, CleanVoice, MaterialAudio, MaterialEffect, Micros, RawMaterial, Segment, Track,
    TrackType, VideoAlgorithm,
};
use cutlass_store::enhanced_file;

use super::*;
use crate::shell::matting::tests::open_grouped_with;
use crate::shell::tests::land_job;
use crate::shell::{ExportRequest, ExportSpan};

fn whole() -> TimeRange {
    TimeRange::new(0, 300_000)
}

/// Put raw material `kind` on the clip.
fn mask(inner: &mut Draft, kind: &str, fields: serde_json::Map<String, serde_json::Value>) {
    inner.materials.common_mask.push(RawMaterial {
        id: "r".into(),
        kind: kind.into(),
        fields,
    });
    inner.tracks[0].segments[0]
        .extra_material_refs
        .push("r".into());
}

/// Make the clip a movie with `algorithm` on.
fn movie(inner: &mut Draft, algorithm: Algorithm) {
    let video = &mut inner.materials.videos[0];
    video.kind = "video".into();
    video.video_algorithm = Some(VideoAlgorithm {
        algorithms: vec![algorithm],
        ..VideoAlgorithm::default()
    });
}

fn deflicker(inner: &mut Draft) {
    movie(
        inner,
        Algorithm {
            kind: Algorithm::DEFLICKER.into(),
            level: Algorithm::DEFLICKER_ON,
            ..Algorithm::default()
        },
    );
}

fn voice(inner: &mut Draft) {
    inner.materials.audios.push(MaterialAudio {
        id: "talk".into(),
        path: "pattern.png".into(),
        duration: Micros(300_000),
        ..MaterialAudio::default()
    });
    let mut sound = Segment::new("p", "talk", whole());
    sound.source_range = Some(whole());
    sound.clean_voice = Some(CleanVoice {
        reduce_noise: true,
        ..CleanVoice::default()
    });
    let mut row = Track::main("sound");
    row.kind = TrackType::Audio;
    row.segments.push(sound);
    inner.tracks = vec![row];
}

type Edit = fn(&mut Draft);

/// Each tool, how a clip inside a compound asks for it, and what a file
/// written without it is said to lack.
const TOOLS: [(&str, Edit, &str); 8] = [
    (
        "matte",
        |inner| mask(inner, MATTING, Matting::auto().to_fields()),
        "the background is still in p (",
    ),
    (
        "removed",
        |inner| {
            let removal = Removal {
                picks: vec![Pick {
                    frame: Micros(0),
                    clicks: vec![PickClick {
                        x: 0.5,
                        y: 0.5,
                        keep: true,
                    }],
                    brushes: Vec::new(),
                }],
                ..Removal::default()
            };
            mask(inner, REMOVAL, removal.to_fields());
        },
        "AI remove is missing from p (",
    ),
    ("copy", deflicker, "Remove flicker is missing from p ("),
    (
        "depth",
        |inner| {
            movie(
                inner,
                Algorithm {
                    kind: Algorithm::RELIGHT.into(),
                    level: 1,
                    preset: "warm_key".into(),
                    strength: Some(1.0),
                    ..Algorithm::default()
                },
            );
        },
        "Relight is missing from p (",
    ),
    (
        "faces",
        |inner| {
            inner.materials.effects.push(MaterialEffect {
                kind: cutlass_effects::SkinKey::Smooth.kind().to_owned(),
                value: Some(0.5),
                ..MaterialEffect::new("skin")
            });
            inner.tracks[0].segments[0]
                .extra_material_refs
                .push("skin".into());
        },
        "Retouch is missing from p (",
    ),
    (
        "camera",
        |inner| {
            let video = &mut inner.materials.videos[0];
            video.kind = "video".into();
            video.stable = Some(cutlass_model::VideoStable {
                level: 2,
                ..Default::default()
            });
        },
        "Stabilize is missing from p (",
    ),
    (
        "subject",
        |inner| {
            movie(
                inner,
                Algorithm {
                    kind: Algorithm::AUTO_REFRAME.into(),
                    level: 1,
                    ratio: "9:16".into(),
                    ..Algorithm::default()
                },
            );
        },
        "Auto reframe is missing from p (",
    ),
    ("voice", voice, "the voice is not cleaned in p ("),
];

/// What the project's one grouped clip lacks, whether or not this machine
/// can make it.
fn only(shell: &Shell, root: &Path) -> Lacked {
    let mut found = lacked(shell.draft().unwrap(), root, &[&whole()], &[&whole()]);
    assert_eq!(found.len(), 1);
    found.remove(0)
}

#[test]
fn a_clip_only_inside_a_group_is_made_for_or_named_for_every_tool() {
    for (name, edit, without) in TOOLS {
        let (mut shell, temp) = open_grouped_with(&format!("every-{name}"), edit);
        let lacked = only(&shell, &temp);
        // A job makes it, or an export says why none can.
        let (wanted, unmade) = shell.wanted(shell.draft().unwrap(), &[&whole()], &[&whole()]);
        assert_eq!(wanted.len(), usize::from(unmade.is_empty()), "{name}");
        // Once it could not be made, whatever is written or looked at
        // names the clip.
        shell.matte_failed.insert(lacked.ask.failure_key());
        let is_sound = matches!(lacked.ask, Ask::Voice(_));
        let request = ExportRequest {
            path: temp.join(if is_sound { "out.wav" } else { "out.gif" }),
            short_side: 480,
            picture: false,
            sound: is_sound,
            audio: crate::shell::SoundFormat {
                codec: cutlass_decode::CodecId::Pcm,
                ..crate::shell::SoundFormat::default()
            },
            gif: (!is_sound).then(crate::shell::GifExport::default),
            span: ExportSpan::Whole,
            ..ExportRequest::default()
        };
        shell.export(request).unwrap();
        land_job(&mut shell);
        let notice = shell.notice().to_owned();
        assert!(notice.contains(without), "{name}: {notice}");
        let looked = shell.look(None, None).unwrap().missing;
        assert_eq!(looked.contains(without), !is_sound, "{name}: {looked}");
        // And the sweep leaves it alone.
        assert!(!shell.poll_job(), "{name}");
        let _ = std::fs::remove_dir_all(&temp);
    }
}

#[test]
fn an_export_goes_on_without_what_it_cannot_make_and_does_not_try_it_again() {
    for (name, edit, without) in TOOLS {
        let (mut shell, temp) = open_grouped_with(&format!("first-{name}"), edit);
        let wanted = only(&shell, &temp);
        // Its file goes before the job reads it, so it cannot be made
        // whether or not the model is here.
        std::fs::remove_file(temp.join("pattern.png")).unwrap();
        let mut makes = shell.export_makes(shell.draft().unwrap(), &[&whole()], &[&whole()]);
        makes.wanted = vec![wanted.clone()];
        let (makes, ready) = makes.make(&Progress::default());
        assert!(ready.is_ok(), "{name}: the export goes on");
        let unmade = makes.land(&mut shell).to_string();
        assert!(unmade.starts_with(without), "{name}: {unmade}");
        assert!(shell.matte_failed.contains(&wanted.ask.failure_key()));
        let _ = std::fs::remove_dir_all(&temp);
    }
}

#[test]
fn an_export_makes_a_grouped_clips_copy_before_it_draws() {
    // A second of one color as a real movie. Remove flicker needs no model,
    // so its copy is made on any machine.
    let (mut shell, source) = open_grouped_with("copy-source", |_| {});
    let export = |shell: &mut Shell, path: PathBuf| {
        shell
            .export(ExportRequest {
                path,
                short_side: 480,
                sound: false,
                ..ExportRequest::default()
            })
            .unwrap();
        land_job(shell);
    };
    export(&mut shell, source.join("walk.mp4"));
    let (mut shell, temp) = open_grouped_with("copy-made", |inner| {
        deflicker(inner);
        inner.materials.videos[0].path = "walk.mp4".into();
    });
    std::fs::copy(source.join("walk.mp4"), temp.join("walk.mp4")).unwrap();
    let Ask::Copy(ask) = only(&shell, &temp).ask else {
        panic!("not a copy");
    };
    let copy = enhanced_file(&temp, &ask.key(), &ask.range).unwrap();
    assert!(!copy.is_file());
    export(&mut shell, temp.join("out.mp4"));
    assert!(copy.is_file(), "{}", shell.notice());
    assert_eq!(shell.notice(), "Exported out.mp4");
    assert!(shell.export_unmade().is_empty());
    for folder in [source, temp] {
        let _ = std::fs::remove_dir_all(folder);
    }
}
