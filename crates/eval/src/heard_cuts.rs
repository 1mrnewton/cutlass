//! A sound that is not at the mix's rate, cut into pieces: the pieces are
//! the uncut sound, sample for sample.
//!
//! Such a sound was resampled a clip at a time, each piece from its own
//! first whole frame, counting its samples from its own first window, and
//! with nothing of the file either side of it. At a cut the two pieces did
//! not meet, and one cut in 22 of a 44.1 kHz recording ticked.

use std::path::{Path, PathBuf};

use cutlass_engine::ClipPcm;
use cutlass_model::{Draft, Micros, SegmentId, TimeRange};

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
