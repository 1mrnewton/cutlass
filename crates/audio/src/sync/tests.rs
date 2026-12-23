use std::sync::atomic::{AtomicUsize, Ordering};

use super::screen::STANDS_OUT;
use super::*;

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

/// The rate the rooms below are made at.
const ROOM: u32 = 8_000;

/// `seconds` of a room: bursts of noise and of tones at times and pitches of
/// their own, as `seed` places them, with pauses between.
fn room(seed: u64, seconds: usize) -> Vec<f32> {
    let mut noise = Noise(seed);
    let mut events = Noise(seed.wrapping_mul(31).wrapping_add(7));
    let rate = ROOM as f32;
    let mut sound = vec![0.0_f32; seconds * ROOM as usize];
    let mut at = 0_usize;
    while at < sound.len() {
        let length = ((events.next().abs() * 0.4 + 0.1) * rate) as usize;
        let loud = events.next().abs() * 0.5 + 0.1;
        let pitch = events.next().abs() * 900.0 + 120.0;
        for (n, sample) in sound.iter_mut().skip(at).take(length).enumerate() {
            let voice = (std::f32::consts::TAU * pitch * n as f32 / rate).sin();
            *sample = (voice * 0.6 + noise.next() * 0.4) * loud;
        }
        at += length + ((events.next().abs() * 0.6 + 0.05) * rate) as usize;
    }
    sound
}

fn seconds(sound: &[f32], from: f32, length: f32) -> Vec<f32> {
    let from = (from * ROOM as f32) as usize;
    sound[from..from + (length * ROOM as f32) as usize].to_vec()
}

fn with_noise(sound: &[f32], level: f32, seed: u64) -> Vec<f32> {
    let mut noise = Noise(seed);
    sound.iter().map(|s| s + noise.next() * level).collect()
}

/// A room heard through a cheap microphone: a one-pole high-pass and
/// low-pass, which also bend every phase.
fn thin(sound: &[f32]) -> Vec<f32> {
    let (mut low, mut rumble) = (0.0_f32, 0.0_f32);
    sound
        .iter()
        .map(|sample| {
            low += (sample - low) * 0.6;
            rumble += (low - rumble) * 0.3;
            low - rumble
        })
        .collect()
}

fn echo(sound: &[f32]) -> Vec<f32> {
    (0..sound.len())
        .map(|n| {
            let late = |by: usize| n.checked_sub(by).map_or(0.0, |n| sound[n]);
            sound[n] + 0.5 * late(ROOM as usize / 50) + 0.35 * late(ROOM as usize / 21)
        })
        .collect()
}

/// `sound` as a recorder whose clock runs `ppm` fast writes it, at `rate`.
fn recorded(sound: &[f32], rate: u32, ppm: f64) -> Vec<f32> {
    let step = f64::from(ROOM) / (f64::from(rate) * (1.0 + ppm * 1.0e-6));
    let length = (sound.len() as f64 / step) as usize;
    (0..length)
        .map(|n| {
            let at = n as f64 * step;
            let whole = at as i64;
            (whole - 15..=whole + 16)
                .filter_map(|index| {
                    let sample = *sound.get(usize::try_from(index).ok()?)?;
                    let x = at - index as f64;
                    let window = (std::f64::consts::PI * x / 34.0).cos().powi(2);
                    let sinc = if x.abs() < 1.0e-9 {
                        1.0
                    } else {
                        (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
                    };
                    Some(f64::from(sample) * sinc * window)
                })
                .sum::<f64>() as f32
        })
        .collect()
}

fn hear_at(sound: &[f32], rate: u32) -> Recording {
    let mut listener = Listener::new(rate).unwrap();
    // In uneven pieces, as a file is read.
    for piece in sound.chunks(1_777) {
        listener.push(piece);
    }
    listener.finish()
}

fn hear(sound: &[f32]) -> Recording {
    hear_at(sound, ROOM)
}

fn go(reference: &Recording, other: &Recording) -> Result<SoundMatch, NoMatch> {
    match_sound(reference, other, &|| false)
}

/// `found` starts `want` seconds in, within half a millisecond.
#[track_caller]
fn lands(found: Result<SoundMatch, NoMatch>, want: f64) -> SoundMatch {
    let found = found.unwrap();
    let off = found.lag as f64 - want * 1.0e6;
    assert!(off.abs() <= 500.0, "{off} us off: {found:?}");
    assert!((0.0..=1.0).contains(&found.confidence), "{found:?}");
    found
}

#[test]
fn a_piece_is_found_through_level_noise_filter_echo_and_rate_in_either_order() {
    let whole = room(11, 90);
    let camera = hear(&whole);
    let piece = seconds(&whole, 23.4, 40.0);
    let quiet: Vec<f32> = piece.iter().map(|sample| sample * 0.01).collect();
    let flipped: Vec<f32> = piece.iter().map(|sample| -sample).collect();
    let worst: Vec<f32> = with_noise(&echo(&thin(&piece)), 0.15, 5)
        .iter()
        .map(|sample| sample * 0.05)
        .collect();
    let cases = [
        ("same", hear(&piece)),
        ("quiet", hear(&quiet)),
        ("wired the other way", hear(&flipped)),
        ("noise", hear(&with_noise(&piece, 0.3, 3))),
        ("44.1 kHz", hear_at(&recorded(&piece, 44_100, 0.0), 44_100)),
        ("48 kHz", hear_at(&recorded(&piece, 48_000, 0.0), 48_000)),
        ("echo", hear(&echo(&piece))),
    ];
    for (name, other) in &cases {
        let found = lands(go(&camera, other), 23.4);
        assert!(found.confidence > 0.7, "{name}: {found:?}");
        assert!(found.drift_ppm.abs() < 3.0, "{name}: {found:?}");
        assert!((found.overlap - 40_000_000).abs() < 10_000, "{found:?}");
        lands(go(other, &camera), -23.4);
    }
    // A filter delays what it lets through by a little of its own, so the
    // bar is the 5 ms a match must keep to.
    for (name, sound) in [("filter", thin(&piece)), ("everything", worst)] {
        let other = hear(&sound);
        for (found, want) in [
            (go(&camera, &other), 23_400_000),
            (go(&other, &camera), -23_400_000),
        ] {
            let found = found.unwrap();
            assert!((found.lag - want).abs() < 2_000, "{name}: {found:?}");
        }
    }
}

#[test]
fn recordings_that_only_partly_overlap_and_start_late_are_lined_up() {
    let whole = room(5, 400);
    // The second starts 170 s in and runs 130 s past the end of the first.
    let first = hear(&seconds(&whole, 0.0, 240.0));
    let second = hear(&seconds(&whole, 170.0, 200.0));
    let found = lands(go(&first, &second), 170.0);
    assert!((found.overlap - 70_000_000).abs() < 10_000, "{found:?}");
    lands(go(&second, &first), -170.0);

    // The same length, and a recorder that ran silent before the sound.
    let mut late = Listener::new(ROOM).unwrap();
    late.skip(u64::from(ROOM) * 100);
    late.push(&seconds(&whole, 20.0, 100.0));
    lands(go(&hear(&whole), &late.finish()), -80.0);
}

#[test]
fn short_recordings_are_lined_up_and_too_short_ones_are_refused() {
    let whole = room(8, 60);
    let camera = hear(&whole);
    for length in [2.0, 3.0, 5.0, 8.0, 20.0] {
        lands(go(&camera, &hear(&seconds(&whole, 31.7, length))), 31.7);
    }
    let short = hear(&seconds(&whole, 31.7, 1.9));
    assert_eq!(go(&camera, &short), Err(NoMatch::TooShort));
    assert_eq!(go(&short, &camera), Err(NoMatch::TooShort));
    let nothing = Listener::new(ROOM).unwrap().finish();
    assert_eq!(go(&nothing, &nothing), Err(NoMatch::TooShort));
}

#[test]
fn short_takes_that_share_only_an_end_are_lined_up() {
    // Two cameras running for 35 to 45 s, of which 12 to 20 are the same.
    for (seed, shared) in [(11, 20.0), (12, 20.0), (13, 15.0), (14, 12.0)] {
        let whole = room(seed, 90);
        let one = hear(&with_noise(&seconds(&whole, 0.0, 35.0), 0.05, 3));
        let two = hear(&with_noise(&seconds(&whole, 35.0 - shared, 45.0), 0.05, 4));
        let want = f64::from(35.0 - shared);
        let found = lands(go(&one, &two), want);
        assert!((found.overlap as f32 / 1.0e6 - shared).abs() < 0.1);
        lands(go(&two, &one), -want);
        // Nothing shared is still no match, however often it is looked for.
        let other = hear(&room(seed + 40, 35));
        assert_eq!(go(&two, &other), Err(NoMatch::Unmatched));
    }
}

/// `sound` in a room that rings for half a second, heard from a place of its
/// own: the straight sound, then the walls. The straight sound is `direct` times as loud as they are.
fn ringing(sound: &[f32], seed: u64, direct: f32) -> Vec<f32> {
    let mut noise = Noise(seed.wrapping_mul(0x9E37_79B9).wrapping_add(1));
    let mut walls: Vec<f32> = (0..ROOM as usize / 2)
        .map(|n| {
            let normal: f32 = (0..12).map(|_| noise.next()).sum::<f32>() / 2.0;
            let late = n as f32 / (ROOM as f32 / 2.0);
            if n < 32 {
                0.0
            } else {
                normal * (-6.9 * late).exp()
            }
        })
        .collect();
    let energy = walls.iter().map(|wall| wall * wall).sum::<f32>().sqrt();
    walls.iter_mut().for_each(|wall| *wall /= energy);
    walls[0] = direct;
    let size = (sound.len() + walls.len()).next_power_of_two();
    let mut planner = FftPlanner::new();
    let ahead = planner.plan_fft_forward(size);
    let spectrum = |samples: &[f32]| {
        let mut buffer = vec![Complex32::default(); size];
        for (slot, sample) in buffer.iter_mut().zip(samples) {
            slot.re = *sample;
        }
        ahead.process(&mut buffer);
        buffer
    };
    let mut both: Vec<Complex32> = spectrum(sound)
        .iter()
        .zip(spectrum(&walls))
        .map(|(a, b)| a * b / size as f32)
        .collect();
    planner.plan_fft_inverse(size).process(&mut both);
    both.iter().take(sound.len()).map(|c| c.re).collect()
}

#[test]
fn two_places_in_a_room_that_rings_are_lined_up() {
    let whole = room(61, 100);
    let piece = seconds(&whole, 20.0, 70.0);
    let pair = |seed: u64, camera: f32, other: f32| {
        let camera = ringing(&whole, seed * 2 + 1, camera);
        let other = ringing(&piece, seed * 2 + 2, other);
        go(
            &hear(&with_noise(&camera, 0.02, 7)),
            &hear(&with_noise(&other, 0.02, 8)),
        )
    };
    for seed in 0..4 {
        // Walls as loud as the voice in both, then a microphone on the
        // voice against a camera across the room.
        lands(pair(seed, 1.0, 1.0), 20.0);
        lands(pair(seed, 0.5, 3.0), 20.0);
        // Both across the room: two walls may line up better than the
        // straight sound, which is a frame or so off, never lost.
        let far = pair(seed, 0.5, 0.5).unwrap();
        assert!((far.lag - 20_000_000).abs() < 40_000, "{far:?}");
        assert!(far.drift_ppm.abs() < 20.0, "{far:?}");
    }
}

#[test]
fn a_clock_that_runs_fast_is_measured_and_the_lag_is_right_in_the_middle() {
    let whole = room(21, 230);
    let camera = hear(&whole);
    let piece = seconds(&whole, 15.0, 200.0);
    for (ppm, rate) in [
        (50.0, 44_100),
        (100.0, 48_000),
        (-120.0, 11_025),
        (200.0, 8_000),
    ] {
        let other = hear_at(&recorded(&piece, rate, ppm), rate);
        let found = go(&camera, &other).unwrap();
        assert!(
            (f64::from(found.drift_ppm) - ppm).abs() <= 10.0,
            "{ppm}: {found:?}"
        );
        // 100 s in, a fast clock has counted that much more.
        let want = 15.0e6 - 100.0 * ppm;
        assert!((found.lag as f64 - want).abs() <= 1_000.0, "{found:?}");
        let apart = 100.0 * ppm.abs();
        assert!((found.apart_at_ends() as f64 - apart).abs() <= 1_100.0);
        let back = go(&other, &camera).unwrap();
        assert!(
            (f64::from(back.drift_ppm) + ppm).abs() <= 10.0,
            "{ppm}: {back:?}"
        );
        assert!((back.lag + found.lag).abs() <= 1_000, "{back:?}");
    }
}

#[test]
fn different_rooms_and_steady_sounds_do_not_match() {
    let rooms: Vec<Recording> = (1..=8)
        .map(|seed| hear(&room(seed, 20 + seed as usize * 12)))
        .collect();
    for (index, one) in rooms.iter().enumerate() {
        for two in &rooms[index + 1..] {
            assert_eq!(go(one, two), Err(NoMatch::Unmatched));
        }
    }
    let hiss = hear(&with_noise(&vec![0.0; 400_000], 0.1, 77));
    let other = hear(&with_noise(&vec![0.0; 300_000], 0.1, 78));
    assert_eq!(go(&hiss, &other), Err(NoMatch::Unmatched));
    assert_eq!(go(&rooms[0], &hiss), Err(NoMatch::Unmatched));
}

#[test]
fn sound_that_repeats_exactly_is_not_guessed_at() {
    // A ten second loop, twelve times over, and a piece of it.
    let loops = room(3, 10).repeat(12);
    let whole = hear(&loops);
    let piece = hear(&with_noise(&seconds(&loops, 33.0, 50.0), 0.02, 9));
    assert_eq!(go(&whole, &piece), Err(NoMatch::NotSure));
    assert_eq!(go(&piece, &whole), Err(NoMatch::NotSure));
    // The same loop with a voice over it that never repeats has one place.
    let voice = room(4, 120);
    let sung: Vec<f32> = loops.iter().zip(&voice).map(|(a, b)| a * 0.2 + b).collect();
    lands(go(&hear(&sung), &hear(&seconds(&sung, 33.0, 50.0))), 33.0);
}

#[test]
fn silence_has_nothing_to_match() {
    let sound = hear(&room(1, 30));
    let silence = hear(&vec![0.0; 30 * ROOM as usize]);
    let broken = hear(&vec![f32::NAN; 30 * ROOM as usize]);
    let mut skipped = Listener::new(ROOM).unwrap();
    skipped.skip(u64::from(ROOM) * 30);
    let skipped = skipped.finish();
    for silent in [&silence, &broken, &skipped] {
        assert!(!silent.has_sound());
        assert_eq!(silent.micros(), 30_000_000);
        assert_eq!(go(&sound, silent), Err(NoMatch::NoSound));
        assert_eq!(go(silent, &sound), Err(NoMatch::NoSound));
        assert_eq!(go(silent, silent), Err(NoMatch::NoSound));
    }
    assert!(sound.has_sound());
}

#[test]
fn bad_samples_and_stretches_that_could_not_be_read_do_not_move_the_match() {
    let whole = room(14, 80);
    let mut broken = seconds(&whole, 12.5, 60.0);
    for n in (0..broken.len()).step_by(503) {
        broken[n] = f32::NAN;
    }
    let lost = 9 * ROOM as usize;
    let mut listener = Listener::new(ROOM).unwrap();
    listener.push(&broken[..2 * lost]);
    listener.skip(lost as u64);
    listener.push(&broken[3 * lost..]);
    lands(go(&hear(&whole), &listener.finish()), 12.5);

    // A length no recording has is refused, without taking memory for it.
    let mut endless = Listener::new(ROOM).unwrap();
    endless.push(&whole);
    endless.skip(u64::MAX);
    endless.push(&whole);
    let endless = endless.finish();
    assert_eq!(go(&hear(&whole), &endless), Err(NoMatch::TooLong));
    assert_eq!(go(&endless, &hear(&whole)), Err(NoMatch::TooLong));
}

#[test]
fn a_cancel_stops_the_search_at_the_next_block() {
    // An hour of sound: 146 blocks for the first probes alone.
    let mut hour = Listener::new(ROOM).unwrap();
    let minute = room(2, 60);
    for _ in 0..60 {
        hour.push(&minute);
    }
    let hour = hour.finish();
    let other = hear(&room(6, 60));
    assert_eq!(
        match_sound(&hour, &other, &|| true),
        Err(NoMatch::Cancelled)
    );
    let asked = AtomicUsize::new(0);
    let stopped = match_sound(&hour, &other, &|| {
        asked.fetch_add(1, Ordering::Relaxed) >= 3
    });
    assert_eq!(stopped, Err(NoMatch::Cancelled));
}

#[test]
fn probes_that_agree_early_save_the_rest_of_the_search() {
    // The blocks asked about are the work done.
    let whole = room(40, 1_200);
    let blocks = |other: &Recording| {
        let asked = AtomicUsize::new(0);
        let found = match_sound(&hear(&whole), other, &|| {
            asked.fetch_add(1, Ordering::Relaxed);
            false
        });
        (found, asked.into_inner())
    };
    let (found, short) = blocks(&hear(&seconds(&whole, 500.0, 300.0)));
    lands(found, 500.0);
    let (missed, full) = blocks(&hear(&room(41, 300)));
    assert_eq!(missed, Err(NoMatch::Unmatched));
    // One pass over the recording and three looks at each probe, against
    // two passes.
    assert_eq!(short, full / 2 + 3 * PROBES);
}

/// How far one of two recordings stands out in the other at a quick look.
fn stands_out(one: &Recording, two: &Recording) -> f32 {
    let screen = SoundScreen::default();
    let (long, short) = if one.length < two.length {
        (two, one)
    } else {
        (one, two)
    };
    let sketch = screen.sketch(short);
    let most = screen
        .stands_out(long, short, &sketch, f32::MAX, &|| false)
        .unwrap();
    let its = screen.sketch(long);
    let may = screen.may_match((long, &its), (short, &sketch), &|| false);
    // Silence stands out nowhere, and is left to the search.
    assert_eq!(may, Ok(most >= STANDS_OUT || most == 0.0));
    most
}

#[test]
fn a_quick_look_rules_out_other_rooms_and_nothing_that_matches() {
    for seed in 0..12 {
        let (one, two) = (hear(&room(50 + seed, 45)), hear(&room(500 + seed, 30)));
        assert_eq!(go(&one, &two), Err(NoMatch::Unmatched));
        let most = stands_out(&one, &two);
        assert!(most < 6.5, "{seed}: {most}");
    }
    let whole = room(11, 150);
    let camera = hear(&whole);
    for (from, length) in [(0.0, 4.0), (23.4, 12.0), (61.0, 40.0), (20.0, 125.0)] {
        let piece = seconds(&whole, from, length);
        for (name, heard) in [
            ("same", piece.clone()),
            ("thin", thin(&piece)),
            ("in a hall", echo(&piece)),
            ("bad", with_noise(&echo(&thin(&piece)), 0.15, 5)),
            ("fast", recorded(&piece, ROOM, 300.0)),
        ] {
            let heard = hear(&heard);
            if go(&camera, &heard).is_ok() {
                let most = stands_out(&camera, &heard);
                assert!(most >= 6.5, "{length} s {name}: {most}");
            }
        }
    }
    // Two that share only an end.
    let (one, two) = (
        hear(&seconds(&whole, 0.0, 35.0)),
        hear(&seconds(&whole, 20.0, 45.0)),
    );
    assert!(go(&one, &two).is_ok() && stands_out(&one, &two) >= 6.5);
}

#[test]
fn a_quick_look_leaves_what_it_cannot_tell_to_the_search() {
    let screen = SoundScreen::default();
    let may = |a: &[f32], b: &[f32], cancelled: bool| {
        let (a, b) = (hear(a), hear(b));
        let (its, others) = (screen.sketch(&a), screen.sketch(&b));
        screen.may_match((&a, &its), (&b, &others), &|| cancelled)
    };
    let long = room(3, 20);
    assert_eq!(may(&long, &room(4, 1), false), Ok(true), "too short");
    assert_eq!(may(&long, &[0.0; 80_000], false), Ok(true), "silent");
    assert_eq!(may(&[], &[], false), Ok(true));
    assert_eq!(may(&long, &room(4, 20), false), Ok(false));
    assert_eq!(may(&long, &room(4, 20), true), Err(NoMatch::Cancelled));
}

/// By hand: `CUTLASS_SOUNDS` is a folder of raw 16-bit mono sound at 8 kHz.
/// Files whose names are the same up to the first `-` are of one moment.
/// Prints how far each pair stands out, and whether the search matches it.
#[test]
#[ignore = "needs a folder of sounds"]
fn measure_the_quick_look_on_real_sounds() {
    let folder = std::env::var("CUTLASS_SOUNDS").unwrap();
    let mut heard: Vec<(String, Recording)> = std::fs::read_dir(folder)
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            let bytes = std::fs::read(&path).unwrap();
            let sound: Vec<f32> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| f32::from(i16::from_le_bytes(*pair)) / 32_768.0)
                .collect();
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            (name, hear(&sound))
        })
        .collect();
    heard.sort_by(|a, b| a.0.cmp(&b.0));
    for (index, (name, one)) in heard.iter().enumerate() {
        for (other, two) in &heard[index + 1..] {
            let same = name.split('-').next() == other.split('-').next();
            let found = go(one, two).map(|found| (found.lag, found.confidence));
            let most = stands_out(one, two);
            println!("same={same} out={most:.1} {name} {other} {found:?}");
        }
    }
}
