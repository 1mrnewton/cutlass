//! The mixed slice queued at one playhead.
//!
//! The bytes are interleaved stereo `f32` at 48 kHz. A mono mix is duplicated.
//! A missing file is silence. The draft is not written.

use std::path::Path;

use cutlass_eval::{
    ClipAsk, ClockKind, Heard, MixWindow, ReaderFactory, Snapshot, audio_slice_kept,
};
use cutlass_model::{Draft, Micros};

use crate::apple::{AudioOutput, FRAME_BYTES, MAX_SLICE_BYTES, RATE};
use crate::master::{Mastered, PlayMastering};

/// Frames queued when play starts, before the next clock step arrives.
pub const PLAY_FRAMES: u32 = 1_024;

/// How many preview frames `elapsed_us` covers, capped at one queue slice.
#[must_use]
pub fn preview_frames(elapsed_us: i64) -> u32 {
    if elapsed_us <= 0 {
        return 0;
    }
    let count = i128::from(elapsed_us).saturating_mul(i128::from(RATE)) / 1_000_000;
    let count = u32::try_from(count).unwrap_or(max_frames());
    count.min(max_frames())
}

/// One mix to queue. `heard` keeps the open files for `revision`.
pub struct PreviewMix<'a> {
    pub draft: &'a Draft,
    pub revision: u64,
    pub time: Micros,
    pub frames: u32,
    pub readers: &'a ReaderFactory,
    pub heard: &'a mut Heard,
    pub root: Option<&'a Path>,
    /// How the slice is mastered before the device gets it.
    pub mastering: PlayMastering,
}

/// Queue the mix at `mix.time`. A silent host is left alone. Zero frames
/// leaves the current slice in place. A failed mix queues silence so the
/// picture can still be shown.
pub fn queue_mix(output: &mut AudioOutput, mix: PreviewMix<'_>) {
    let _ = queue_mix_peak(output, mix);
}

/// [`queue_mix`], and the left and right peaks of what was queued, or `None`
/// when nothing was.
pub(crate) fn queue_mix_peak(output: &mut AudioOutput, mix: PreviewMix<'_>) -> Option<[f32; 2]> {
    if output.gap().is_some() {
        return None;
    }
    let frames = mix.frames.min(max_frames());
    if frames == 0 {
        return None;
    }
    let mastering = mix.mastering;
    let mixed = mixed_bytes(mix, frames);
    // The meter reads the mix as summed; the device gets it mastered, as
    // the movie export carries it, a slice on its own.
    let peak = crate::meter::window_peak(&mixed);
    let mut bytes = Mastered::slice(mastering, &mixed);
    clip_to_full_scale(&mut bytes);
    output.queue(&bytes);
    Some(peak)
}

/// Hold every sample of little-endian f32 `bytes` inside full scale.
///
/// Loud clips sum past full scale. With the limiter off, export clips its
/// mix there, so the preview does too and the two sound alike at any
/// device volume. Take the meter's peak first: it reads how far over the
/// mix went.
pub(crate) fn clip_to_full_scale(bytes: &mut [u8]) {
    for sample in bytes.as_chunks_mut::<4>().0 {
        let value = f32::from_le_bytes(*sample);
        if !(-1.0..=1.0).contains(&value) && !value.is_nan() {
            *sample = value.clamp(-1.0, 1.0).to_le_bytes();
        }
    }
}

/// `frames` of mixed stereo at `mix.time`. A failed mix is silence of the
/// same length.
pub(crate) fn window_bytes(mix: PreviewMix<'_>, frames: u32) -> Vec<u8> {
    let mut bytes = mixed_bytes(mix, frames);
    let want = usize::try_from(frames).unwrap_or(0) * FRAME_BYTES;
    bytes.resize(want, 0);
    bytes
}

fn max_frames() -> u32 {
    u32::try_from(MAX_SLICE_BYTES / FRAME_BYTES).unwrap_or(0)
}

fn mixed_bytes(mix: PreviewMix<'_>, frames: u32) -> Vec<u8> {
    // A compound clip at another speed runs on from the window before, by
    // what the reader keeps of it for this revision.
    let mut nests = mix.heard.take_nests(mix.revision);
    let mixed = audio_slice_kept(
        &Snapshot::new(mix.draft),
        mix.time,
        MixWindow {
            rate: RATE,
            limiter: 0,
            frames,
        },
        ClockKind::Playback,
        &mut nests,
        |segment, time, count, rate| {
            mix.heard.clip(ClipAsk {
                readers: mix.readers,
                draft: mix.draft,
                revision: mix.revision,
                segment,
                time,
                frames: count,
                rate,
                root: mix.root,
            })
        },
    );
    mix.heard.keep_nests(nests);
    match mixed {
        Ok(mixed) => stereo_bytes(&mixed),
        Err(_) => Vec::new(),
    }
}

fn stereo_bytes(mixed: &cutlass_eval::MixResult) -> Vec<u8> {
    let pcm = &mixed.pcm;
    let Some(samples) = pcm.as_f32() else {
        return Vec::new();
    };
    let channels = pcm.layout.len();
    if channels == 0 {
        return Vec::new();
    }
    let frames = samples.len() / channels;
    let mut out = Vec::new();
    for frame in 0..frames {
        if out.len() + FRAME_BYTES > MAX_SLICE_BYTES {
            break;
        }
        let base = frame.saturating_mul(channels);
        let left = samples.get(base).copied().unwrap_or(0.0);
        let right = if channels == 1 {
            left
        } else {
            samples.get(base.saturating_add(1)).copied().unwrap_or(0.0)
        };
        out.extend_from_slice(&left.to_le_bytes());
        out.extend_from_slice(&right.to_le_bytes());
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use std::fs::File;
    use std::path::Path;

    use cutlass_container::{Demux, OpenError};
    use cutlass_model::{
        Draft, MaterialAudio, MaterialId, Micros, Segment, TimeRange, Track, TrackType,
    };
    use cutlass_session::{Request, Session};

    use super::{
        PLAY_FRAMES, PreviewMix, clip_to_full_scale, preview_frames, queue_mix, queue_mix_peak,
        window_bytes,
    };
    use crate::apple::{AudioHost, AudioOutput};
    use crate::playhead::Player;

    fn open_wav(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
        let file = File::open(path).map_err(|error| OpenError::Source {
            message: error.to_string(),
        })?;
        let length = file
            .metadata()
            .map_err(|error| OpenError::Source {
                message: error.to_string(),
            })?
            .len();
        Ok(Box::new(cutlass_riff::WavDemux::open(file, length)?))
    }

    pub(crate) fn readers() -> cutlass_eval::ReaderFactory {
        let mut readers = cutlass_eval::ReaderFactory::new();
        readers.register_container(cutlass_riff::probe, open_wav);
        cutlass_pcm::register_decoders(readers.decoders_mut());
        readers
    }

    fn write_tone(path: &Path) {
        write_tone_of(path, 4);
    }

    /// `frames` of full-scale mono 16-bit tone at 48 kHz.
    pub(crate) fn write_tone_of(path: &Path, frames: usize) {
        let payload = [0xFF_u8, 0x7F].repeat(frames);
        let data_bytes = u32::try_from(payload.len()).expect("wav size");
        let rate = 48_000_u32;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&rate.to_le_bytes());
        bytes.extend_from_slice(&(rate * 2).to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_bytes.to_le_bytes());
        bytes.extend_from_slice(&payload);
        std::fs::write(path, bytes).expect("wav");
    }

    pub(crate) fn draft(path: &Path) -> Draft {
        let mut draft = Draft::empty("draft");
        draft.duration = Micros(1_000_000);
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("tone"),
            path: path.display().to_string(),
            duration: Micros(1_000_000),
            ..MaterialAudio::default()
        });
        let mut track = Track::main("audio");
        track.kind = TrackType::Audio;
        let mut segment = Segment::new("clip", "tone", TimeRange::new(0, 1_000_000));
        segment.volume = 0.5;
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        track.segments.push(segment);
        draft.tracks = vec![track];
        draft
    }

    fn samples(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect()
    }

    #[test]
    fn play_queues_the_mixed_slice_and_a_silent_host_does_not() {
        let path = std::env::temp_dir().join(format!("cutlass-preview-{}", std::process::id()));
        write_tone(&path);
        let draft = draft(&path);
        let before = draft.clone();
        let session = Session::open(draft);
        let readers = readers();
        let mut heard = cutlass_eval::Heard::new();
        let mut output = AudioOutput::open(AudioHost::Software);
        queue_mix(
            &mut output,
            PreviewMix {
                draft: session.draft(),
                revision: session.revision(),
                time: Micros(0),
                frames: 4,
                readers: &readers,
                heard: &mut heard,
                root: None,
                mastering: crate::PlayMastering::NONE,
            },
        );
        assert_eq!(samples(output.queued()), vec![0.5; 8]);
        assert_eq!(session.draft(), &before);

        let mut silent = AudioOutput::open(AudioHost::Unnamed);
        queue_mix(
            &mut silent,
            PreviewMix {
                draft: session.draft(),
                revision: session.revision(),
                time: Micros(0),
                frames: 4,
                readers: &readers,
                heard: &mut heard,
                root: None,
                mastering: crate::PlayMastering::NONE,
            },
        );
        assert!(silent.queued().is_empty());
        assert!(silent.gap().is_some());

        let mut player = Player::new();
        player.set_readers(readers);
        player.play(&session).expect("play");
        // The file ends after four frames; the rest of the asked window is
        // silence, so the device stays on time.
        let played = samples(player.output().queued());
        assert_eq!(played.len(), PLAY_FRAMES as usize * 2);
        assert_eq!(played[..8], [0.5; 8]);
        assert!(played[8..].iter().all(|sample| *sample == 0.0));
        assert_eq!(preview_frames(1_000_000), 8_192);
        assert_eq!(preview_frames(0), 0);
        let _ = std::fs::remove_file(&path);
    }

    /// A compound clip at 1.5x with its pitch kept was stretched anew in
    /// every 20 ms buffer the preview queues. The reader now keeps what
    /// the mix follows of it from one buffer to the next, for as long as
    /// the draft stays as it is.
    #[test]
    fn a_compound_clip_at_another_speed_plays_without_a_jump_at_each_buffer() {
        let path =
            std::env::temp_dir().join(format!("cutlass-preview-group-{}", std::process::id()));
        // Two seconds of a 1 kHz sine in place of the flat tone.
        write_tone_of(&path, 96_000);
        let mut bytes = std::fs::read(&path).expect("wav");
        for (index, sample) in bytes[44..].as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let turn = std::f64::consts::TAU * 1_000.0 * index as f64 / 48_000.0;
            *sample = ((turn.sin() * 16_000.0) as i16).to_le_bytes();
        }
        std::fs::write(&path, bytes).expect("wav");
        let mut inner = draft(&path);
        inner.id = "inner".into();
        inner.duration = Micros(2_000_000);
        inner.materials.audios[0].duration = Micros(2_000_000);
        inner.tracks[0].segments[0].volume = 1.0;
        inner.tracks[0].segments[0].target = TimeRange::new(0, 2_000_000);
        inner.tracks[0].segments[0].source_range = Some(TimeRange::new(0, 2_000_000));
        let mut outer = Draft::empty("outer");
        outer.duration = Micros(1_000_000);
        outer.materials.drafts.push(cutlass_model::MaterialDraft {
            id: MaterialId::new("inside"),
            draft: Some(Box::new(inner)),
            ..cutlass_model::MaterialDraft::default()
        });
        let mut track = Track::main("groups");
        track.kind = TrackType::Audio;
        let mut group = Segment::new("group", "inside", TimeRange::new(0, 1_000_000));
        group.source_range = Some(TimeRange::new(0, 1_500_000));
        group.speed = 1.5;
        track.segments.push(group);
        outer.tracks = vec![track];
        let readers = readers();
        let played = {
            let mut heard = cutlass_eval::Heard::new();
            let mut left = Vec::new();
            // Buffers of a thousand frames, which the tone's turns do not
            // fit a whole number of times: a stretch started again at a
            // buffer would not fall back in step with the one before.
            for buffer in 0..48 {
                let bytes = window_bytes(
                    PreviewMix {
                        draft: &outer,
                        revision: 1,
                        time: Micros(buffer * 1_000 * 1_000_000 / 48_000),
                        frames: 1_000,
                        readers: &readers,
                        heard: &mut heard,
                        root: None,
                        mastering: crate::PlayMastering::NONE,
                    },
                    1_000,
                );
                left.extend(samples(&bytes).chunks(2).map(|frame| frame[0]));
            }
            assert_eq!(left.len(), 48_000);
            off_the_tone(&left[4_800..43_200])
        };
        assert!(played < -60.0, "{played:.1} dB off the tone");
        let _ = std::fs::remove_file(&path);
    }

    /// How far `samples` are from the best 1 kHz sine laid over them, in dB
    /// under that sine.
    fn off_the_tone(samples: &[f32]) -> f64 {
        let (mut ss, mut sc, mut cc, mut ys, mut yc) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let turn = |n: usize| std::f64::consts::TAU * 1_000.0 * n as f64 / 48_000.0;
        for (n, y) in samples.iter().enumerate() {
            let (s, c) = turn(n).sin_cos();
            ss += s * s;
            sc += s * c;
            cc += c * c;
            ys += f64::from(*y) * s;
            yc += f64::from(*y) * c;
        }
        let det = ss * cc - sc * sc;
        let (a, b) = ((ys * cc - yc * sc) / det, (yc * ss - ys * sc) / det);
        let (mut signal, mut error) = (0.0, 0.0);
        for (n, y) in samples.iter().enumerate() {
            let (s, c) = turn(n).sin_cos();
            let fit = a * s + b * c;
            signal += fit * fit;
            error += (f64::from(*y) - fit).powi(2);
        }
        10.0 * (error.max(1.0e-30) / signal).log10()
    }

    #[test]
    fn a_mix_past_full_scale_is_clipped_for_the_device_and_metered_whole() {
        let path =
            std::env::temp_dir().join(format!("cutlass-preview-loud-{}", std::process::id()));
        write_tone(&path);
        let mut draft = draft(&path);
        // A full-scale tone at three times its level.
        draft.tracks[0].segments[0].volume = 3.0;
        let session = Session::open(draft);
        let readers = readers();
        let mut heard = cutlass_eval::Heard::new();
        let mut output = AudioOutput::open(AudioHost::Software);
        let peak = queue_mix_peak(
            &mut output,
            PreviewMix {
                draft: session.draft(),
                revision: session.revision(),
                time: Micros(0),
                frames: 4,
                readers: &readers,
                heard: &mut heard,
                root: None,
                mastering: crate::PlayMastering::NONE,
            },
        )
        .expect("queued");
        assert_eq!(samples(output.queued()), vec![1.0; 8]);
        assert!(peak[0] > 2.9 && peak[1] > 2.9, "{peak:?}");
        let _ = std::fs::remove_file(&path);

        let mut bytes: Vec<u8> = [2.0_f32, -3.0, 0.5, -1.0, f32::NAN]
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect();
        // An odd tail is left alone.
        bytes.push(7);
        clip_to_full_scale(&mut bytes);
        let clipped = samples(&bytes);
        assert_eq!(clipped[..4], [1.0, -1.0, 0.5, -1.0]);
        assert!(clipped[4].is_nan());
        assert_eq!(bytes.last(), Some(&7));
    }

    #[test]
    fn a_faded_clip_plays_at_full_level_between_its_two_ramps() {
        let path =
            std::env::temp_dir().join(format!("cutlass-preview-fade-{}", std::process::id()));
        // Half a second, so 20 ms windows fall on whole microseconds.
        write_tone_of(&path, 24_000);
        let mut draft = draft(&path);
        draft.duration = Micros(500_000);
        let segment = &mut draft.tracks[0].segments[0];
        segment.volume = 1.0;
        segment.target = TimeRange::new(0, 500_000);
        segment.source_range = Some(TimeRange::new(0, 500_000));
        let plain = Session::open(draft.clone());
        let mut faded = Session::open(draft);
        faded
            .apply(
                0,
                &[Request::SetFade {
                    segment_id: "clip".into(),
                    fade_id: MaterialId::new("fade"),
                    fade_in: Micros(20_000),
                    fade_out: Micros(60_000),
                }],
            )
            .expect("fade");
        let readers = readers();
        // The left side of 20 ms of the mix at `time`.
        let left = |session: &Session, time: i64| -> Vec<f32> {
            let mut heard = cutlass_eval::Heard::new();
            let bytes = window_bytes(
                PreviewMix {
                    draft: session.draft(),
                    revision: session.revision(),
                    time: Micros(time),
                    frames: 960,
                    readers: &readers,
                    heard: &mut heard,
                    root: None,
                    mastering: crate::PlayMastering::NONE,
                },
                960,
            );
            samples(&bytes).chunks(2).map(|pair| pair[0]).collect()
        };
        let full = left(&plain, 240_000);
        assert_eq!(full.len(), 960);
        assert!(full.iter().all(|sample| *sample > 0.99), "{}", full[0]);

        // The first 20 ms are the fade in, from silence up.
        let first = left(&faded, 0);
        assert_eq!(first[0], 0.0);
        assert!(
            (first[480] - full[480] / 2.0).abs() < 1.0e-4,
            "{}",
            first[480]
        );
        assert!(first.windows(2).all(|pair| pair[1] > pair[0]));
        // Between the ramps the clip is what it is without a fade.
        for time in [20_000, 240_000, 420_000] {
            assert_eq!(left(&faded, time), left(&plain, time), "at {time}");
        }
        // The last 20 ms are the end of the 60 ms fade out, down to silence.
        let last = left(&faded, 480_000);
        assert!(
            (last[0] - full[0] * 959.0 / 2_880.0).abs() < 1.0e-4,
            "{}",
            last[0]
        );
        assert!(last.windows(2).all(|pair| pair[1] < pair[0]));
        assert_eq!(last[959], 0.0);
        let _ = std::fs::remove_file(&path);
    }
}
