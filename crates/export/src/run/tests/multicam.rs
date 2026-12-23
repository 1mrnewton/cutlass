//! A multi-camera clip looks and sounds the same in the preview and in the
//! file: each cut its own angle, over the sound its material keeps.

use cutlass_model::{Angle, MaterialAudio, MaterialDraft, Multicam};
use cutlass_playback::{MixJob, PlayMastering, mastered_mix};

use super::*;

const SECOND: i64 = 1_000_000;
const RATE: usize = 48_000;

/// Three seconds of a sine at `hertz`, a quarter of full scale.
fn write_tone(path: &std::path::Path, hertz: f64) {
    let samples: Vec<u8> = (0..144_000_u32)
        .flat_map(|index| {
            let phase = 2.0 * std::f64::consts::PI * hertz * f64::from(index) / 48_000.0;
            ((phase.sin() * 8_192.0).round() as i16).to_le_bytes()
        })
        .collect();
    let data = u32::try_from(samples.len()).expect("size");
    let mut bytes = b"RIFF".to_vec();
    bytes.extend_from_slice(&(36 + data).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&[1, 0, 1, 0]);
    bytes.extend_from_slice(&48_000_u32.to_le_bytes());
    bytes.extend_from_slice(&96_000_u32.to_le_bytes());
    bytes.extend_from_slice(&[2, 0, 16, 0]);
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data.to_le_bytes());
    bytes.extend_from_slice(&samples);
    std::fs::write(path, bytes).expect("wav");
}

/// Red at 200 Hz, green at 400 Hz and a recorder at 800 Hz, cut red, green,
/// red at each second.
fn cameras(root: &std::path::Path) -> Draft {
    let span = TimeRange::new(0, 3 * SECOND);
    let mut inside = Draft::empty("inside");
    inside.canvas_config.width = 426;
    inside.canvas_config.height = 240;
    inside.duration = Micros(3 * SECOND);
    inside.tracks.clear();
    let mut angles = Vec::new();
    for (name, color, hertz) in [
        ("red", Some("0xFFFF0000"), 200.0),
        ("green", Some("0xFF00FF00"), 400.0),
        ("tape", None, 800.0),
    ] {
        write_tone(&root.join(format!("{name}.wav")), hertz);
        inside.materials.audios.push(MaterialAudio {
            id: MaterialId::new(format!("{name}-sound")),
            path: format!("{name}.wav"),
            duration: Micros(3 * SECOND),
            ..MaterialAudio::default()
        });
        let mut row = Track::main(name);
        if let Some(color) = color {
            inside.materials.material_colors.push(MaterialColorConfig {
                id: name.into(),
                is_color_clip: true,
                solid_color: color.to_owned(),
                ..MaterialColorConfig::default()
            });
            row.segments
                .push(Segment::new(format!("{name}-colour"), name, span.clone()));
        } else {
            row.kind = TrackType::Audio;
        }
        let mut sound = Segment::new(
            format!("{name}-clip"),
            format!("{name}-sound"),
            span.clone(),
        );
        sound.source_range = Some(span.clone());
        row.segments.push(sound);
        inside.tracks.push(row);
        angles.push(Angle {
            id: format!("a-{name}"),
            track: name.into(),
            ..Angle::default()
        });
    }
    let mut draft = Draft::empty("outer");
    draft.canvas_config.width = 426;
    draft.canvas_config.height = 240;
    draft.duration = Micros(3 * SECOND);
    let mut material = MaterialDraft::compound("cams".into(), "Interview", inside);
    material.multicam = Some(Multicam {
        angles,
        ..Multicam::default()
    });
    draft.materials.drafts.push(material);
    for (index, shows) in ["a-red", "a-green", "a-red"].iter().enumerate() {
        let start = i64::try_from(index).expect("index") * SECOND;
        let mut cut = Segment::new(
            format!("cut-{index}"),
            "cams",
            TimeRange::new(start, SECOND),
        );
        cut.source_range = Some(TimeRange::new(start, SECOND));
        cut.angle = Some((*shows).to_owned());
        draft.tracks[0].segments.push(cut);
    }
    draft
}

fn choice(draft: &mut Draft) -> &mut Multicam {
    draft.materials.drafts[0].multicam.as_mut().expect("angles")
}

/// The first channel of the exported sound, after checking that playback
/// streams the same samples.
fn exported_sound(draft: &Draft, root: &std::path::Path) -> Vec<f32> {
    let readers = wav_readers();
    let mut request = gif_request(TimeRange::new(0, 3 * SECOND));
    request.audio = Some(AudioExport {
        sample_rate: 48_000,
        channels: 2,
        ..audio_settings()
    });
    let mut mux = MuxDraft::new(
        ContainerId::Isobmff,
        MuxMode::Progressive,
        IndexPlace::End,
        Limits::standard(),
    );
    let exported: Vec<f32> = export_sound(
        draft,
        &request,
        &factory(),
        &mut mux,
        crate::file_audio(&readers, draft, Some(root)),
        None,
    )
    .expect("exported")
    .packets()
    .iter()
    .flat_map(samples_of)
    .collect();
    let job = MixJob {
        draft: draft.clone(),
        revision: 0,
        root: Some(root.to_owned()),
        start: Micros(0),
        end: Micros(3 * SECOND),
        mastering: PlayMastering::of(draft, 0.0),
    };
    let played = mastered_mix(&job, &readers, 3 * RATE);
    assert_eq!(played.len(), exported.len());
    assert!(
        played
            .iter()
            .zip(&exported)
            .all(|(played, exported)| (played - exported).abs() < 1e-5),
        "playback and the file differ"
    );
    exported.chunks(2).map(|frame| frame[0]).collect()
}

/// The tone in the middle of each second, in hertz.
fn tones(samples: &[f32]) -> Vec<usize> {
    samples
        .chunks(RATE)
        .map(|second| {
            let middle = &second[RATE / 4..RATE * 3 / 4];
            let up = middle
                .windows(2)
                .filter(|pair| pair[0] < 0.0 && pair[1] >= 0.0)
                .count();
            // To the nearest ten: the window may cut a wave in two.
            (up * 2 + 5) / 10 * 10
        })
        .collect()
}

struct Root(std::path::PathBuf);

impl Root {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "cutlass-export-multicam-{name}-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("root");
        Self(path)
    }
}

impl Drop for Root {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn every_cut_is_its_own_angle_in_the_preview_and_the_file() {
    let root = Root::new("picture");
    let draft = cameras(&root.0);
    let request = gif_request(TimeRange::new(0, 3 * SECOND));
    let mut mux = MuxDraft::new(
        ContainerId::Isobmff,
        MuxMode::Progressive,
        IndexPlace::End,
        Limits::standard(),
    );
    let mut device = SoftwareDevice::new();
    let factory = factory();
    let result = export(
        ExportRun {
            draft: &draft,
            device: &mut device,
            request: &request,
            factory: &factory,
            readers: readers(),
            mux: &mut mux,
            destination: None,
            root: None,
            fonts: &cutlass_eval::NoFonts,
            renderer: None,
            progress: None,
        },
        |_, _, _, _| Ok(ClipPcm::Missing),
    )
    .expect("export");
    let packets = result.finished.packets();
    assert_eq!(packets.len(), 90);
    for (index, packet) in packets.iter().enumerate() {
        let want: [u8; 4] = if (30..60).contains(&index) {
            [0, 255, 0, 255]
        } else {
            [255, 0, 0, 255]
        };
        assert!(
            packet.bytes().chunks(4).all(|pixel| pixel == want),
            "frame {index}"
        );
        if [0, 29, 30, 59, 60, 89].contains(&index) {
            let time = FrameRate::FPS_30
                .frame_start(i64::try_from(index).expect("index"))
                .expect("time");
            assert_eq!(played_rgba(&draft, time, &mut device), packet.bytes());
        }
    }
}

#[test]
fn the_kept_sound_runs_through_the_cuts_and_follow_changes_it_at_each() {
    let root = Root::new("sound");
    let mut draft = cameras(&root.0);
    assert_eq!(tones(&exported_sound(&draft, &root.0)), [200, 200, 200]);

    // A camera heard over the other's picture, then the recorder.
    choice(&mut draft).sound = Some("a-green".to_owned());
    assert_eq!(tones(&exported_sound(&draft, &root.0)), [400, 400, 400]);
    choice(&mut draft).sound = Some("a-tape".to_owned());
    let cut = exported_sound(&draft, &root.0);
    assert_eq!(tones(&cut), [800, 800, 800]);

    // The same samples as the clip before it was cut.
    let mut whole = draft.clone();
    whole.tracks[0].segments.truncate(1);
    whole.tracks[0].segments[0].target = TimeRange::new(0, 3 * SECOND);
    whole.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 3 * SECOND));
    let whole = exported_sound(&whole, &root.0);
    assert_eq!(whole.len(), cut.len());
    for (index, (whole, cut)) in whole.iter().zip(&cut).enumerate() {
        assert!((whole - cut).abs() < 1e-5, "{index}: {whole} and {cut}");
    }

    choice(&mut draft).follow = true;
    assert_eq!(tones(&exported_sound(&draft, &root.0)), [200, 400, 200]);
}

#[test]
fn a_render_goes_stale_when_only_an_angle_or_the_sound_changes() {
    let root = Root::new("key");
    let draft = cameras(&root.0);
    let mut keys = vec![crate::render_key(&draft)];
    let changes: [fn(&mut Draft); 4] = [
        |draft| draft.tracks[0].segments[1].angle = Some("a-red".to_owned()),
        |draft| draft.tracks[0].segments[1].angle = None,
        |draft| choice(draft).sound = Some("a-tape".to_owned()),
        |draft| choice(draft).follow = true,
    ];
    for change in changes {
        let mut changed = draft.clone();
        change(&mut changed);
        keys.push(crate::render_key(&changed));
    }
    assert_eq!(keys[0], crate::render_key(&draft.clone()));
    let count = keys.len();
    keys.sort_unstable();
    keys.dedup();
    assert_eq!(keys.len(), count, "two of them share a file");
}
