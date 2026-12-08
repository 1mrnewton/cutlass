use cutlass_codec::access::{ChannelLayout, Pcm};

use super::{VOICE_CHARACTERS, VOICE_FILTERS, Voice, voice_preset};

const RATE: u32 = 48_000;

fn every_id() -> impl Iterator<Item = &'static str> {
    VOICE_FILTERS
        .iter()
        .chain(VOICE_CHARACTERS.iter())
        .map(|preset| preset.id)
}

/// A voice-like test sound: a 140 Hz buzz with overtones, swelling and
/// falling like syllables, and a little noise.
fn speech(frames: usize, channels: usize) -> Pcm {
    let mut samples = Vec::with_capacity(frames * channels);
    let mut seed = 12_345_u32;
    for n in 0..frames {
        let t = n as f64 / f64::from(RATE);
        let syllable = (std::f64::consts::PI * t * 4.0).sin().abs();
        let mut value = 0.0;
        for harmonic in 1..8 {
            let h = f64::from(harmonic);
            value += (std::f64::consts::TAU * 140.0 * h * t).sin() / h;
        }
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let hiss = f64::from(seed >> 8) / f64::from(1_u32 << 24) - 0.5;
        let value = (value * 0.25 + hiss * 0.02) * syllable;
        for channel in 0..channels {
            samples.push((value * if channel == 0 { 1.0 } else { 0.8 }) as f32);
        }
    }
    let layout = if channels == 1 {
        ChannelLayout::mono()
    } else {
        ChannelLayout::stereo()
    };
    Pcm::from_f32(RATE, layout, samples).expect("pcm")
}

fn sine(hz: f64, frames: usize) -> Pcm {
    let samples = (0..frames)
        .map(|n| (0.5 * (std::f64::consts::TAU * hz * n as f64 / f64::from(RATE)).sin()) as f32)
        .collect();
    Pcm::from_f32(RATE, ChannelLayout::mono(), samples).expect("pcm")
}

fn cut(pcm: &Pcm, from: usize, to: usize) -> Pcm {
    let channels = pcm.layout.len();
    let samples = pcm.as_f32().expect("f32")[from * channels..to * channels].to_vec();
    Pcm::from_f32(pcm.rate, pcm.layout.clone(), samples).expect("pcm")
}

fn run_in_windows(voice: &mut Voice, pcm: &Pcm, sizes: &[usize]) -> Vec<f32> {
    let mut out = Vec::new();
    let mut at = 0;
    let frames = pcm.samples as usize;
    let mut sizes = sizes.iter().cycle();
    while at < frames {
        let size = (*sizes.next().expect("size")).min(frames - at);
        let piece = voice.run(&cut(pcm, at, at + size)).expect("run");
        out.extend_from_slice(piece.as_f32().expect("f32"));
        at += size;
    }
    out
}

#[test]
fn every_listed_voice_is_built_and_the_ids_are_unique() {
    let mut seen = std::collections::HashSet::new();
    for id in every_id() {
        assert!(seen.insert(id), "{id} twice");
        assert_eq!(voice_preset(id).map(|preset| preset.id), Some(id));
        for channels in [1, 2] {
            for rate in [RATE, 44_100, 16_000] {
                assert!(Voice::new(id, 1.0, rate, channels).is_some(), "{id}");
            }
        }
    }
    assert_eq!(seen.len(), 35);
}

#[test]
fn an_unknown_voice_no_amount_or_a_bad_width_leaves_the_sound_alone() {
    assert!(Voice::new("speech_to_song", 1.0, RATE, 1).is_none());
    assert!(Voice::new("", 1.0, RATE, 1).is_none());
    assert!(Voice::new("deep", 0.0, RATE, 1).is_none());
    assert!(Voice::new("deep", -1.0, RATE, 1).is_none());
    assert!(Voice::new("deep", f64::NAN, RATE, 1).is_none());
    assert!(Voice::new("deep", 1.0, 0, 1).is_none());
    assert!(Voice::new("deep", 1.0, RATE, 0).is_none());
    assert!(Voice::new("deep", 1.0, RATE, 6).is_none());
    let mut voice = Voice::new("deep", 1.0, RATE, 1).expect("voice");
    let stereo = speech(64, 2);
    assert_eq!(voice.run(&stereo), Err(crate::Error::Layout));
    let other = Pcm::from_f32(44_100, ChannelLayout::mono(), vec![0.0; 4]).expect("pcm");
    assert_eq!(voice.run(&other), Err(crate::Error::Rate));
    assert_eq!(voice.next(), 0);
}

#[test]
fn every_voice_sounds_the_same_cut_into_any_windows() {
    let pcm = speech(RATE as usize / 2, 2);
    for id in every_id() {
        let mut whole = Voice::new(id, 0.8, RATE, 2).expect("voice");
        let one = run_in_windows(&mut whole, &pcm, &[usize::MAX]);
        let mut pieces = Voice::new(id, 0.8, RATE, 2).expect("voice");
        let many = run_in_windows(&mut pieces, &pcm, &[1, 960, 7, 1_600, 333]);
        assert_eq!(one.len(), many.len(), "{id}");
        assert!(one == many, "{id} changed with the windows");
        assert_eq!(whole.next(), pcm.samples.into());
    }
}

#[test]
fn a_run_started_at_the_same_frame_gives_the_same_samples() {
    let pcm = speech(9_600, 1);
    for id in every_id() {
        let mut voice = Voice::new(id, 1.0, RATE, 1).expect("voice");
        voice.start(48_000);
        let first = voice.run(&pcm).expect("run");
        voice.start(48_000);
        let again = voice.run(&pcm).expect("run");
        assert_eq!(first, again, "{id}");
        assert_eq!(voice.next(), 48_000 + 9_600);
    }
}

#[test]
fn every_voice_stays_finite_and_bounded_on_a_loud_sound() {
    let loud: Vec<f32> = speech(RATE as usize, 1)
        .as_f32()
        .expect("f32")
        .iter()
        .map(|value| (value * 3.0).clamp(-1.0, 1.0))
        .collect();
    let pcm = Pcm::from_f32(RATE, ChannelLayout::mono(), loud).expect("pcm");
    for id in every_id() {
        let mut voice = Voice::new(id, 1.0, RATE, 1).expect("voice");
        let out = voice.run(&pcm).expect("run");
        let peak = out
            .as_f32()
            .expect("f32")
            .iter()
            .fold(0.0_f32, |peak, value| peak.max(value.abs()));
        assert!(peak.is_finite() && peak < 4.0, "{id} peaked at {peak}");
        let energy: f32 = out.as_f32().expect("f32").iter().map(|v| v * v).sum();
        assert!(energy > 1.0, "{id} went silent");
    }
}

/// The frequency of a sine, by counting rising zero crossings over the
/// second half of `samples`.
fn frequency(samples: &[f32]) -> f64 {
    let half = &samples[samples.len() / 2..];
    let rising = half
        .windows(2)
        .filter(|pair| pair[0] < 0.0 && pair[1] >= 0.0)
        .count();
    rising as f64 * f64::from(RATE) / half.len() as f64
}

#[test]
fn deep_and_high_move_the_pitch_and_keep_the_length() {
    let tone = sine(440.0, RATE as usize);
    for (id, semitones) in [("deep", -4.0), ("high", 4.0), ("chipmunk", 8.0)] {
        let mut voice = Voice::new(id, 1.0, RATE, 1).expect("voice");
        let out = voice.run(&tone).expect("run");
        assert_eq!(out.samples, tone.samples);
        let heard = frequency(out.as_f32().expect("f32"));
        let wanted = 440.0 * 2_f64.powf(semitones / 12.0);
        assert!(
            (heard - wanted).abs() < wanted * 0.03,
            "{id}: {heard} not {wanted}"
        );
    }
    // Half the amount is half the shift.
    let mut half = Voice::new("high", 0.5, RATE, 1).expect("voice");
    let heard = frequency(half.run(&tone).expect("run").as_f32().expect("f32"));
    let wanted = 440.0 * 2_f64.powf(2.0 / 12.0);
    assert!((heard - wanted).abs() < wanted * 0.03, "{heard}");
}

fn rms(samples: &[f32]) -> f64 {
    let sum: f64 = samples.iter().map(|v| f64::from(*v).powi(2)).sum();
    (sum / samples.len().max(1) as f64).sqrt()
}

#[test]
fn an_ear_filter_sends_the_sound_to_one_side() {
    let mono = speech(4_800, 1);
    let mut left = Voice::new("left_ear", 1.0, RATE, 1).expect("voice");
    let out = left.run(&mono).expect("run");
    assert_eq!(out.layout, ChannelLayout::stereo());
    let samples = out.as_f32().expect("f32");
    let (l, r): (Vec<f32>, Vec<f32>) = samples.chunks(2).map(|pair| (pair[0], pair[1])).unzip();
    assert_eq!(l, mono.as_f32().expect("f32"));
    assert!(r.iter().all(|value| *value == 0.0));
    let mut right = Voice::new("right_ear", 1.0, RATE, 2).expect("voice");
    let out = right.run(&speech(4_800, 2)).expect("run");
    let samples = out.as_f32().expect("f32");
    assert!(samples.chunks(2).all(|pair| pair[0] == 0.0));
    assert!(rms(samples) > 0.01);
}

#[test]
fn no_bass_takes_out_a_hum_and_keeps_the_voice_band() {
    let mut voice = Voice::new("no_bass", 1.0, RATE, 1).expect("voice");
    let hum = voice.run(&sine(60.0, RATE as usize)).expect("run");
    assert!(rms(&hum.as_f32().expect("f32")[24_000..]) < 0.02);
    let mut voice = Voice::new("no_bass", 1.0, RATE, 1).expect("voice");
    let tone = voice.run(&sine(2_000.0, RATE as usize)).expect("run");
    assert!(rms(&tone.as_f32().expect("f32")[24_000..]) > 0.3);
}

#[test]
fn echo_repeats_a_click_and_a_church_rings_on_after_it() {
    let mut click = vec![0.0_f32; RATE as usize * 2];
    click[0] = 1.0;
    let pcm = Pcm::from_f32(RATE, ChannelLayout::mono(), click).expect("pcm");
    let mut echo = Voice::new("echo", 1.0, RATE, 1).expect("voice");
    let out = echo.run(&pcm).expect("run");
    let samples = out.as_f32().expect("f32");
    let at = (0.3 * f64::from(RATE)) as usize;
    assert!(samples[at].abs() > 0.2, "{}", samples[at]);
    assert!(samples[at / 2].abs() < 1.0e-6);

    let mut church = Voice::new("church", 1.0, RATE, 1).expect("voice");
    let out = church.run(&pcm).expect("run");
    let samples = out.as_f32().expect("f32");
    let early = rms(&samples[4_800..24_000]);
    let late = rms(&samples[48_000..72_000]);
    assert!(early > 1.0e-3, "{early}");
    assert!(late > 1.0e-5 && late < early, "{late} after {early}");
    let mut hall = Voice::new("hall", 1.0, RATE, 1).expect("voice");
    let hall_late = rms(&hall.run(&pcm).expect("run").as_f32().expect("f32")[48_000..72_000]);
    assert!(hall_late < late, "a hall rings shorter than a church");
}

#[test]
fn a_voice_runs_well_ahead_of_real_time() {
    // The heaviest voices: twelve noise bands and a long room on stereo.
    let pcm = speech(RATE as usize * 2, 2);
    for id in ["ghost", "whisper", "church", "studio"] {
        let mut voice = Voice::new(id, 1.0, RATE, 2).expect("voice");
        let started = std::time::Instant::now();
        voice.run(&pcm).expect("run");
        let took = started.elapsed();
        // Two seconds of sound; a voice that took one would leave playback
        // no room for decoding and the rest of the mix.
        assert!(took.as_secs_f64() < 1.0, "{id} took {took:?}");
    }
}

#[test]
fn a_voice_hears_as_far_back_as_its_longest_tail() {
    let lead = |id: &str| Voice::new(id, 1.0, RATE, 1).expect("voice").lead_frames();
    assert_eq!(lead("left_ear"), 0);
    assert!(lead("deep") > 0 && lead("deep") < u64::from(RATE / 10));
    assert!(lead("church") > lead("hall"));
    assert!(lead("echo") > u64::from(RATE));
    assert!(lead("church") <= (super::VOICE_LEAD_SECONDS * f64::from(RATE)) as u64);
}

#[test]
fn a_run_given_its_lead_sounds_as_one_from_the_start() {
    // A run that starts two seconds before a window, as a seek does, comes
    // out as a run from the clip's start would, under the room's noise.
    let pcm = speech(RATE as usize * 6, 1);
    let at = RATE as usize * 5;
    let frames = 4_800;
    for id in every_id() {
        let mut whole = Voice::new(id, 1.0, RATE, 1).expect("voice");
        let all = whole.run(&pcm).expect("run");
        let channels = all.layout.len();
        let expected = &all.as_f32().expect("f32")[at * channels..(at + frames) * channels];
        let mut seek = Voice::new(id, 1.0, RATE, 1).expect("voice");
        let lead = seek.lead_frames() as usize;
        seek.start((at - lead) as u64);
        seek.run(&cut(&pcm, at - lead, at)).expect("lead");
        let heard = seek.run(&cut(&pcm, at, at + frames)).expect("run");
        let off = heard
            .as_f32()
            .expect("f32")
            .iter()
            .zip(expected)
            .fold(0.0_f32, |off, (a, b)| off.max((a - b).abs()));
        assert!(off < 2.0e-3, "{id} is {off} off after a seek");
    }
}
