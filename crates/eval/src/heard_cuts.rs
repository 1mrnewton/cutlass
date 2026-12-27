//! A sound that is not at the mix's rate, or is played at a speed its pitch
//! follows, cut into pieces: the pieces are the uncut sound, sample for
//! sample.
//!
//! Such a sound was resampled a clip at a time, each piece from its own
//! first whole frame, counting its samples from its own first window, and
//! with nothing of the file either side of it. At a cut the two pieces did
//! not meet, and one cut in 22 of a 44.1 kHz recording ticked.

use std::path::{Path, PathBuf};

use cutlass_engine::ClipPcm;
use cutlass_model::{
    Draft, MaterialAudioFade, MaterialId, Micros, Segment, SegmentId, TimeRange, Track, TrackType,
};

use super::tests::{ask_at, audio_draft, mixed_in_windows, temp, write_tone_at};

/// Frame `n` of a sound with tones from 310 Hz to 9.3 kHz, at `rate`.
fn sound(n: i64, rate: u32) -> i16 {
    let at = std::f64::consts::TAU * n as f64 / f64::from(rate);
    let sound = 0.3 * (at * 310.0).sin()
        + 0.25 * (at * 1_370.0 + 1.0).sin()
        + 0.2 * (at * 4_100.0 + 2.0).sin()
        + 0.15 * (at * 9_300.0 + 3.0).sin();
    (sound * 30_000.0) as i16
}

/// The frames of `micros` of [`sound`] and a tenth of a second more.
fn frames_of(rate: u32, micros: i64) -> Vec<i16> {
    let frames = micros * i64::from(rate) / 1_000_000 + i64::from(rate) / 10;
    (0..frames).map(|n| sound(n, rate)).collect()
}

/// A draft that plays the first `micros` of the file at `path`.
fn playing(path: &Path, micros: i64) -> Draft {
    let mut draft = audio_draft(&path.display().to_string(), 1.0, false);
    draft.duration = Micros(micros);
    draft.materials.audios[0].duration = Micros(micros);
    let segment = &mut draft.tracks[0].segments[0];
    segment.target = TimeRange::new(0, micros);
    segment.source_range = Some(TimeRange::new(0, micros));
    draft
}

/// A file of [`frames_of`] at `rate`, and a draft that plays `micros` of it.
fn rich_sound(name: &str, rate: u32, micros: i64) -> (PathBuf, Draft) {
    let path = temp(name);
    write_tone_at(&path, &frames_of(rate, micros), rate);
    let draft = playing(&path, micros);
    (path, draft)
}

/// 22 cuts in 2.2 s: on a sample of both rates, on one of the mix's only,
/// on frame times of 30 and 29.97 fps, between samples of both, and two a
/// millisecond apart.
const CUTS: [i64; 22] = [
    100_000, 200_000, 233_333, 266_667, 300_300, 333_334, 433_767, 500_000, 625_125, 700_000,
    812_345, 900_011, 1_000_000, 1_033_333, 1_234_567, 1_300_000, 1_401_414, 1_500_000, 1_600_000,
    1_601_000, 1_800_001, 2_000_000,
];

const LENGTH: i64 = 2_200_000;

/// A 30 fps export's frames, a 29.97 fps one's, and the preview's 20 ms
/// windows.
const WINDOWS: [i64; 3] = [33_333, 33_367, 20_000];

/// `draft`'s one clip split at each of `cuts`, by the request Split makes.
fn split_at(draft: &Draft, cuts: &[i64]) -> Draft {
    let mut session = cutlass_session::Session::open(draft.clone());
    for (place, cut) in cuts.iter().enumerate() {
        let last = session.draft().tracks[0].segments.last().expect("clip");
        let request = cutlass_session::Request::Split {
            segment_id: last.id.clone(),
            at: Micros(*cut),
            right_id: SegmentId::new(format!("piece{place}")),
        };
        let revision = session.revision();
        session.apply(revision, &[request]).expect("split");
    }
    let split = session.draft().clone();
    assert_eq!(split.tracks[0].segments.len(), cuts.len() + 1);
    split
}

/// The sample where `left` and `right` are furthest apart, and by how much.
fn furthest(left: &[f32], right: &[f32]) -> (usize, f32) {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(left, right)| (left - right).abs())
        .enumerate()
        .fold(
            (0, 0.0),
            |worst, now| if now.1 > worst.1 { now } else { worst },
        )
}

/// `pieces` are `whole`, bit for bit.
fn assert_same(whole: &[f32], pieces: &[f32], what: &str) {
    let (sample, off) = furthest(whole, pieces);
    assert!(
        whole == pieces,
        "{what}: sample {sample} ({} us) is {off} off",
        sample as i64 * 1_000 / 48,
    );
}

/// The item's test: before the fix the furthest sample was 0.54 off, at
/// the cut at 233,333 us.
#[test]
fn a_sound_at_another_rate_split_at_22_places_is_the_uncut_sound() {
    for rate in [44_100, 96_000, 32_000] {
        let (path, uncut) = rich_sound("cut-22", rate, LENGTH);
        assert!(matches!(ask_at(&uncut, 0, 480), ClipPcm::Timed(_)));
        let split = split_at(&uncut, &CUTS);
        let preview = mixed_in_windows(&uncut, 0, LENGTH, 20_000);
        assert!(preview.iter().any(|sample| sample.abs() > 0.5));
        for edges in WINDOWS {
            let what = format!("{rate} Hz in windows of {edges}");
            let whole = mixed_in_windows(&uncut, 0, LENGTH, edges);
            let pieces = mixed_in_windows(&split, 0, LENGTH, edges);
            assert_same(&whole, &pieces, &format!("{what}, split"));
            // An export's frames and the preview's windows are one sound.
            assert_same(&preview, &whole, &format!("{what}, against the preview"));
        }
        let _ = std::fs::remove_file(&path);
    }
}

/// A player started in the middle of a piece, between two samples or on
/// one, plays what it would have reached from the start.
#[test]
fn a_split_sound_played_from_the_middle_is_the_uncut_sound_from_there() {
    let (path, uncut) = rich_sound("cut-seek", 44_100, LENGTH);
    let split = split_at(&uncut, &CUTS);
    let all = mixed_in_windows(&uncut, 0, LENGTH, 20_000);
    for from in [700_011, 1_250_000, 1_600_500, 1_999_990] {
        let whole = mixed_in_windows(&uncut, from, LENGTH, 20_000);
        let pieces = mixed_in_windows(&split, from, LENGTH, 20_000);
        assert_same(&whole, &pieces, &format!("from {from}"));
    }
    // 1.25 s is sample 60,000: the run from there is the rest of the run
    // from the start.
    let rest = mixed_in_windows(&split, 1_250_000, LENGTH, 33_367);
    assert_same(&all[60_000..], &rest, "the rest of the whole run");
    let _ = std::fs::remove_file(&path);
}

/// A reversed clip's pieces meet as well, and it plays what a file holding
/// the frames last first plays forward.
#[test]
fn a_reversed_sound_at_another_rate_split_is_the_uncut_one_and_the_file_backward() {
    let rate = 44_100;
    let frames = frames_of(rate, LENGTH);
    let path = temp("cut-reverse");
    write_tone_at(&path, &frames, rate);
    let mut uncut = playing(&path, LENGTH);
    uncut.tracks[0].segments[0].reverse = true;
    let split = split_at(&uncut, &CUTS);
    let preview = mixed_in_windows(&uncut, 0, LENGTH, 20_000);
    for edges in WINDOWS {
        let whole = mixed_in_windows(&uncut, 0, LENGTH, edges);
        let pieces = mixed_in_windows(&split, 0, LENGTH, edges);
        assert_same(&whole, &pieces, &format!("backward in windows of {edges}"));
        assert_same(
            &preview,
            &whole,
            &format!("backward, {edges} against 20000"),
        );
    }
    let from = mixed_in_windows(&split, 900_011, LENGTH, 20_000);
    let from_uncut = mixed_in_windows(&uncut, 900_011, LENGTH, 20_000);
    assert_same(&from_uncut, &from, "backward from the middle");

    // The same frames last first, played forward: the clip's frames follow
    // the tenth of a second that was past its end.
    let turned: Vec<i16> = frames.iter().rev().copied().collect();
    let turned_path = temp("cut-reverse-turned");
    write_tone_at(&turned_path, &turned, rate);
    let mut forward = playing(&turned_path, LENGTH);
    forward.materials.audios[0].duration = Micros(LENGTH + 100_000);
    forward.tracks[0].segments[0].source_range = Some(TimeRange::new(100_000, LENGTH));
    let forward = mixed_in_windows(&forward, 0, LENGTH, 20_000);
    let (sample, off) = furthest(&forward, &preview);
    assert!(off < 2.0e-6, "sample {sample} is {off} off the turned file");

    // A file that ends where the clip does has nothing past its last
    // frame for the first samples heard: the pieces still meet.
    let short: Vec<i16> = frames[..frames.len() - rate as usize / 10].to_vec();
    let short_path = temp("cut-reverse-short");
    write_tone_at(&short_path, &short, rate);
    let mut uncut = playing(&short_path, LENGTH);
    uncut.tracks[0].segments[0].reverse = true;
    let split = split_at(&uncut, &CUTS);
    let whole = mixed_in_windows(&uncut, 0, LENGTH, 33_367);
    let pieces = mixed_in_windows(&split, 0, LENGTH, 33_367);
    assert_same(&whole, &pieces, "backward to the file's end");
    assert!(whole.iter().all(|sample| sample.is_finite()));
    // Away from the first samples it is the longer file's sound.
    assert_same(&preview[200..], &whole[200..], "the shorter file");
    for path in [path, turned_path, short_path] {
        let _ = std::fs::remove_file(&path);
    }
}

/// A speed the pitch follows is one resample too, and its pieces meet.
/// Not bit for bit: where a sample reads on a whole frame, a rounding in
/// the sum of steps decides whether the filter's last tap is in, which
/// moves the sample by up to 0.00001. The uncut clip differs as much from
/// one length of window to another, and did before.
///
/// At 0.75x and 1.3x a piece's place in the file is not a whole
/// microsecond, and a split rounds it: the piece goes on from where the
/// one before stopped, not from its own rounded place. Before, the pieces
/// were 0.28 off the uncut sound and more at every one of these speeds.
#[test]
fn a_split_sound_at_a_speed_its_pitch_follows_is_the_uncut_sound() {
    let speeds = [(2.0, 1_100_000), (0.75, 2_200_000), (1.3, 1_600_000)];
    assert_cuts_at_speeds("cut-speed", 44_100, &speeds);
}

/// A sound at the mix's rate is resampled too when its speed is not 1 and
/// its pitch follows: its pieces were 0.54 off the uncut sound.
#[test]
fn a_split_sound_at_the_mix_rate_and_a_speed_its_pitch_follows_is_the_uncut_sound() {
    let speeds = [(2.0, 1_100_000), (0.75, 2_200_000), (1.3, 1_600_000)];
    assert_cuts_at_speeds("cut-speed-mix", 48_000, &speeds);
}

/// A sound at `rate` played at each speed for each length on the timeline,
/// its pitch following, forward and backward: split at [`CUTS`] it is the
/// uncut sound.
fn assert_cuts_at_speeds(name: &str, rate: u32, speeds: &[(f64, i64)]) {
    for (speed, target) in speeds.iter().copied() {
        let source = (target as f64 * speed) as i64;
        let (path, mut uncut) = rich_sound(name, rate, source);
        uncut.duration = Micros(target);
        {
            let segment = &mut uncut.tracks[0].segments[0];
            segment.target = TimeRange::new(0, target);
            segment.speed = speed;
            segment.is_tone_modify = true;
        }
        let cuts: Vec<i64> = CUTS.iter().copied().filter(|cut| *cut < target).collect();
        for reverse in [false, true] {
            uncut.tracks[0].segments[0].reverse = reverse;
            let split = split_at(&uncut, &cuts);
            for edges in WINDOWS {
                let whole = mixed_in_windows(&uncut, 0, target, edges);
                let pieces = mixed_in_windows(&split, 0, target, edges);
                let (sample, off) = furthest(&whole, &pieces);
                assert!(
                    off < 2.0e-5,
                    "{rate} Hz at {speed}x, backward {reverse}, windows of {edges}: sample {sample} is {off} off",
                );
            }
        }
        let _ = std::fs::remove_file(&path);
    }
}

/// A clip slow enough that one of the mix's samples is under half a frame
/// of its file was not there to mix where a window held a single sample of
/// it, as a piece cut beside a window's edge does: a hole one sample long,
/// in the preview and in an export. A kept pitch, stretched a piece at a
/// time, had the same hole.
#[test]
fn a_split_slow_sound_has_every_sample() {
    let speeds = [(0.5, 2_200_000), (0.4, 2_200_000)];
    assert_cuts_at_speeds("cut-slow", 44_100, &speeds);
    assert_cuts_at_speeds("cut-slow-mix", 48_000, &speeds);
    for rate in [44_100, 48_000] {
        let (path, mut kept) = rich_sound("cut-slow-kept", rate, 880_000);
        kept.duration = Micros(LENGTH);
        kept.tracks[0].segments[0].target = TimeRange::new(0, LENGTH);
        kept.tracks[0].segments[0].speed = 0.4;
        let split = split_at(&kept, &CUTS);
        for edges in WINDOWS {
            // This mix refuses a window whose clip is not there, where an
            // export plays silence for it.
            let mixed = mixed_in_windows(&split, 0, LENGTH, edges);
            assert!(mixed.iter().any(|sample| sample.abs() > 0.2));
        }
        let _ = std::fs::remove_file(&path);
    }
}

/// Fades are laid over the resampled sound: each piece's fade is the gain
/// it gives a steady level, on the samples the unfaded pieces have.
#[test]
fn a_fade_on_each_piece_is_its_gain_on_the_uncut_sound() {
    let (path, uncut) = rich_sound("cut-fade", 44_100, LENGTH);
    let level_path = temp("cut-fade-level");
    write_tone_at(&level_path, &vec![16_000; 48_000 * 23 / 10], 48_000);
    let faded = |draft: &Draft| {
        let mut draft = split_at(draft, &CUTS);
        for segment in &mut draft.tracks[0].segments {
            segment.extra_material_refs.push(MaterialId::new("fade"));
        }
        draft.materials.audio_fades.push(MaterialAudioFade {
            id: MaterialId::new("fade"),
            fade_type: 2,
            fade_in_duration: Micros(30_000),
            fade_out_duration: Micros(50_000),
            ..MaterialAudioFade::default()
        });
        draft
    };
    for edges in WINDOWS {
        let plain = mixed_in_windows(&uncut, 0, LENGTH, edges);
        let heard = mixed_in_windows(&faded(&uncut), 0, LENGTH, edges);
        let level = mixed_in_windows(&faded(&playing(&level_path, LENGTH)), 0, LENGTH, edges);
        assert!(level.contains(&0.0));
        let full = 16_000.0 / 32_767.0;
        let mut worst = 0.0_f32;
        for ((heard, plain), level) in heard.iter().zip(&plain).zip(&level) {
            worst = worst.max((heard - plain * (level / full)).abs());
        }
        assert!(
            worst < 1.0e-6,
            "windows of {edges}: {worst} off the faded sound"
        );
    }
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(&level_path);
}

/// The file's own first and last frames have nothing before or after
/// them, and a clip that asks for more than the file holds is silent
/// once the filter has left the file's last frames, 40 samples on.
#[test]
fn a_split_sound_that_fills_its_file_and_one_that_runs_past_it() {
    let rate = 44_100_u32;
    let all = frames_of(rate, 1_000_000);
    let path = temp("cut-ends");
    write_tone_at(&path, &all[..rate as usize], rate);
    let uncut = playing(&path, 1_000_000);
    let split = split_at(&uncut, &[1_000, 333_334, 999_000]);
    for edges in WINDOWS {
        let whole = mixed_in_windows(&uncut, 0, 1_000_000, edges);
        let pieces = mixed_in_windows(&split, 0, 1_000_000, edges);
        assert_same(&whole, &pieces, &format!("the whole file, {edges}"));
        assert!(whole.iter().all(|sample| sample.is_finite()));
        // The file's first frame is its first sample, as it is.
        assert_eq!(whole[0], f32::from(all[0]) / 32_767.0);
        assert!(whole[47_990..].iter().any(|sample| sample.abs() > 0.01));
    }
    // A clip of two seconds on that one second of sound plays the sound,
    // and where the file has ended it is silent or not there to mix.
    let long = playing(&path, 2_000_000);
    let whole = mixed_in_windows(&uncut, 0, 1_000_000, 20_000);
    let pieces = split_at(&long, &[500_000, 1_500_000]);
    let mixed = mixed_in_windows(&pieces, 0, 1_100_000, 20_000);
    assert_same(&whole[..47_960], &mixed[..47_960], "up to the file's end");
    assert!(mixed[48_040..].iter().all(|sample| *sample == 0.0));
    let ClipPcm::Timed(across) = ask_at(&long, 990_000, 960) else {
        panic!("the window across the file's end is not resampled");
    };
    let across = across.as_f32().expect("f32");
    assert_eq!(across.len(), 960);
    // A player started here plays what the run from the start does.
    assert_eq!(across[..], mixed[47_520..48_480]);
    for time in [1_000_000, 1_500_000, 1_999_000] {
        match ask_at(&long, time, 480) {
            ClipPcm::Timed(pcm) | ClipPcm::Ready(pcm) => {
                let samples = pcm.as_f32().expect("f32");
                assert!(samples[40..].iter().all(|sample| *sample == 0.0));
            }
            ClipPcm::Missing => {}
        }
    }
    let _ = std::fs::remove_file(&path);
}

/// A clip that asks for more than its file holds plays the file and then
/// silence: what it plays from a file with that silence written in it.
///
/// Past the file's last frame the filter had no frames to read, and made
/// up for them from the frames before: the last level held for 34 samples
/// and then dropped. A window whose read began on the file's end found
/// nothing, and the clip was not there to mix from then on.
#[test]
fn a_clip_that_runs_past_its_file_plays_silence_after_it() {
    // The rate, the speed, played backward, and the pitch follows.
    for (rate, speed, reverse, follows) in [
        (44_100_u32, 1.0, false, true),
        (44_100, 1.0, true, true),
        (44_100, 2.0, false, true),
        (48_000, 2.0, false, true),
        (48_000, 0.75, true, true),
        (44_100, 1.5, false, false),
        (48_000, 0.8, false, false),
    ] {
        // One second of sound, which stops in the middle of a wave, and
        // the same with 0.3 s of silence after it.
        let sound = frames_of(rate, 900_000);
        let mut with_silence = sound.clone();
        with_silence.resize(sound.len() + rate as usize * 3 / 10, 0);
        let (short, long) = (temp("cut-past-short"), temp("cut-past-long"));
        write_tone_at(&short, &sound, rate);
        write_tone_at(&long, &with_silence, rate);
        let target = (1_200_000.0 / speed) as i64;
        let clip = |path: &Path| {
            let mut draft = playing(path, 1_200_000);
            draft.duration = Micros(target);
            let segment = &mut draft.tracks[0].segments[0];
            segment.target = TimeRange::new(0, target);
            segment.speed = speed;
            segment.is_tone_modify = follows;
            segment.reverse = reverse;
            draft
        };
        let what = format!("{rate} Hz at {speed}x, backward {reverse}, follows {follows}");
        // Backward the clip starts past the file's end, where it is not
        // there to mix, as a player started past the end finds it: these
        // runs start in the window that comes to the file's last frame.
        let from = if reverse {
            (200_000.0 / speed) as i64 - 10_000
        } else {
            0
        };
        for edges in WINDOWS {
            let expected = mixed_in_windows(&clip(&long), from, target, edges);
            let heard = mixed_in_windows(&clip(&short), from, target, edges);
            assert_same(&expected, &heard, &format!("{what}, windows of {edges}"));
            assert!(expected.iter().any(|sample| sample.abs() > 0.5));
            // A kept pitch is stretched a piece at a time.
            if !follows {
                continue;
            }
            // Split on either side of the file's end, it is the same.
            let cuts = [target / 4, target * 4 / 5];
            let pieces = mixed_in_windows(&split_at(&clip(&short), &cuts), from, target, edges);
            let (sample, off) = furthest(&expected, &pieces);
            assert!(off < 2.0e-5, "{what}, split: sample {sample} is {off} off");
        }
        let _ = std::fs::remove_file(&short);
        let _ = std::fs::remove_file(&long);
    }
}

fn write_stereo(path: &Path, frames: &[[i16; 2]], rate: u32) {
    let payload: Vec<u8> = frames
        .iter()
        .flatten()
        .flat_map(|sample| sample.to_le_bytes())
        .collect();
    let data_bytes = u32::try_from(payload.len()).expect("size");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&2_u16.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * 4).to_le_bytes());
    bytes.extend_from_slice(&4_u16.to_le_bytes());
    bytes.extend_from_slice(&16_u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_bytes.to_le_bytes());
    bytes.extend_from_slice(&payload);
    std::fs::write(path, bytes).expect("wav");
}

/// Both sides of a stereo sound meet at each cut, each side its own.
#[test]
fn a_split_stereo_sound_at_another_rate_is_the_uncut_sound() {
    let rate = 44_100;
    let path = temp("cut-stereo");
    let frames: Vec<[i16; 2]> = frames_of(rate, LENGTH)
        .iter()
        .enumerate()
        .map(|(n, left)| [*left, sound(n as i64 * 3, rate) / 2])
        .collect();
    write_stereo(&path, &frames, rate);
    let uncut = playing(&path, LENGTH);
    let split = split_at(&uncut, &CUTS);
    for edges in [33_367, 20_000] {
        let whole = mixed_in_windows(&uncut, 0, LENGTH, edges);
        assert_eq!(whole.len(), 2 * 105_600);
        assert!(whole.chunks(2).any(|pair| (pair[0] - pair[1]).abs() > 0.2));
        let pieces = mixed_in_windows(&split, 0, LENGTH, edges);
        assert_same(&whole, &pieces, &format!("stereo in windows of {edges}"));
    }
    let _ = std::fs::remove_file(&path);
}

/// A second clip of the same file, laid under the first and lined up with
/// it, starts on the last sample of a preview window: each plays its own
/// samples, and neither takes the other's place in the file.
#[test]
fn two_clips_of_one_file_that_overlap_each_play_their_own_samples() {
    let (path, mut draft) = rich_sound("cut-layered", 44_100, LENGTH);
    let whole = mixed_in_windows(&draft, 0, LENGTH, 20_000);
    // Sample 59,519 is the last of the window from 1.22 s, at 1,239,979.17 us.
    let start = 1_239_979;
    let mut under = Segment::new("under", "tone", TimeRange::new(start, LENGTH - start));
    under.source_range = Some(TimeRange::new(start, LENGTH - start));
    let mut lane = Track::main("under");
    lane.kind = TrackType::Audio;
    lane.segments.push(under);
    draft.tracks.push(lane);
    for edges in [20_000, 10_000] {
        let both = mixed_in_windows(&draft, 0, LENGTH, edges);
        let expected: Vec<f32> = whole
            .iter()
            .enumerate()
            .map(|(n, sample)| {
                if n >= 59_519 {
                    sample + sample
                } else {
                    *sample
                }
            })
            .collect();
        assert_same(
            &expected,
            &both,
            &format!("two clips in windows of {edges}"),
        );
    }
    let _ = std::fs::remove_file(&path);
}

/// Pieces that only touch on the timeline, from other places in the file,
/// are not joined: each plays its own stretch. The moved piece counts its
/// samples from another place in the file, so its sums round their own
/// way. It starts a run of its own, from its window's time, which is good
/// to a sample: between the frames of a 29.97 fps export it is laid one
/// sample along, as a piece of a 48 kHz file is.
#[test]
fn pieces_from_other_places_in_the_file_each_play_their_own_stretch() {
    let (path, uncut) = rich_sound("cut-moved", 44_100, LENGTH);
    let whole = mixed_in_windows(&uncut, 0, LENGTH, 20_000);
    let mut moved = split_at(&uncut, &[1_000_000]);
    // The second piece plays from 0.5 s of the file instead of 1 s.
    moved.tracks[0].segments[1].source_range = Some(TimeRange::new(500_000, 1_200_000));
    for edges in WINDOWS {
        let mixed = mixed_in_windows(&moved, 0, LENGTH, edges);
        assert_same(&whole[..48_000], &mixed[..48_000], "the first piece");
        let along = usize::from(edges == 33_367);
        let heard = &mixed[48_010..105_000];
        let (sample, off) = furthest(&whole[24_010 + along..81_000 + along], heard);
        assert!(
            off < 1.0e-6,
            "the moved piece: sample {sample} is {off} off"
        );
    }
    let _ = std::fs::remove_file(&path);
}
