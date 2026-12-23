use std::sync::atomic::{AtomicUsize, Ordering};

use cutlass_transcription::{Pcm, PcmSource, PrepareError};

use super::*;

const RATE: u32 = 8_000;
const SECOND: i64 = 1_000_000;
const DAY: i64 = 86_400 * SECOND;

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
fn room(seed: u64, seconds: u32) -> Vec<f32> {
    let mut noise = Noise(seed);
    let mut events = Noise(seed.wrapping_mul(31).wrapping_add(7));
    let mut sound = vec![0.0_f32; (seconds * RATE) as usize];
    let mut at = 0_usize;
    while at < sound.len() {
        let length = ((events.next().abs() * 0.4 + 0.1) * RATE as f32) as usize;
        let loud = events.next().abs() * 0.5 + 0.2;
        for sample in sound.iter_mut().skip(at).take(length) {
            *sample = noise.next() * loud;
        }
        at += length + ((events.next().abs() * 0.6 + 0.05) * RATE as f32) as usize;
    }
    sound
}

fn part(sound: &[f32], from: u32, seconds: u32) -> Vec<f32> {
    sound[(from * RATE) as usize..((from + seconds) * RATE) as usize].to_vec()
}

/// A clip made up for a test.
#[derive(Clone, Default)]
struct Made {
    sound: Option<Vec<f32>>,
    seconds: i64,
    clocks: Clocks,
    unreadable: bool,
}

impl Made {
    fn sound(sound: Vec<f32>) -> Self {
        Self {
            seconds: (sound.len() / RATE as usize) as i64,
            sound: Some(sound),
            ..Self::default()
        }
    }

    fn silent(seconds: i64) -> Self {
        Self {
            seconds,
            ..Self::default()
        }
    }

    /// Started at `seconds` of the day by its timecode.
    fn at(mut self, seconds: i64) -> Self {
        self.clocks.timecode = Some((seconds * SECOND, DAY));
        self
    }

    fn created(mut self, seconds: i64) -> Self {
        self.clocks.created = Some(seconds * SECOND);
        self
    }
}

impl PcmSource for Made {
    fn read(&mut self, range: &TimeRange) -> Result<Pcm, PrepareError> {
        if self.unreadable {
            return Err(PrepareError::Decode);
        }
        let sound = self.sound.as_ref().ok_or(PrepareError::NoAudio)?;
        let sample = |at: i64| ((at * i64::from(RATE) / SECOND) as usize).min(sound.len());
        Ok(Pcm {
            sample_rate: RATE,
            samples: sound[sample(range.start.0)..sample(range.start.0 + range.duration.0)]
                .to_vec(),
        })
    }
}

struct Room {
    clips: Vec<Made>,
    /// The clips whose clocks were asked for.
    asked: Vec<usize>,
}

impl Clips for Room {
    fn hear(
        &mut self,
        clip: usize,
        cancelled: &dyn Fn() -> bool,
        done: &mut dyn FnMut(i64),
    ) -> Result<Heard, SoundMiss> {
        let range = TimeRange::new(0, self.clips[clip].seconds * SECOND);
        hear(&mut self.clips[clip], &range, cancelled, done)
    }

    fn clocks(&mut self, clip: usize) -> Clocks {
        self.asked.push(clip);
        self.clips[clip].clocks
    }
}

fn lined(clips: &[Made]) -> LineUp {
    let mut room = Room {
        clips: clips.to_vec(),
        asked: Vec::new(),
    };
    let lengths: Vec<i64> = clips.iter().map(|clip| clip.seconds * SECOND).collect();
    let mut last = (LineUpStage::Listening, 0.0);
    let up = place(
        &lengths,
        &mut room,
        &mut |stage, done| {
            assert!((0.0..=1.0).contains(&done), "{done}");
            assert!(stage != last.0 || done >= last.1, "{done} after {last:?}");
            last = (stage, done);
        },
        &|| false,
    )
    .unwrap();
    assert_eq!(last, (LineUpStage::Matching, 1.0));
    assert_eq!(up.clips.len(), clips.len());
    up
}

fn near(start: i64, seconds: i64) -> bool {
    (start - seconds * SECOND).abs() < 1_000
}

#[test]
fn a_camera_that_only_shares_its_end_with_the_next_is_found_through_it() {
    let stage = room(11, 90);
    let clips = [
        Made::sound(part(&stage, 50, 30)),
        Made::sound(part(&stage, 10, 35)),
        Made::sound(part(&stage, 25, 45)),
        Made::sound(part(&stage, 70, 14)),
    ];
    // The third is the longest. The first shares 20 s with it. The last
    // shares nothing with it, only with the first.
    let up = lined(&clips);
    assert_eq!(up.reference, 2);
    let start: Vec<i64> = up.clips.iter().map(|clip| clip.start).collect();
    assert!(near(start[0], 25) && near(start[1], -15), "{start:?}");
    assert_eq!(start[2], 0);
    assert!(near(start[3], 45), "{start:?}");
    assert_eq!(up.clips[2].method, Method::Reference);
    assert_eq!(up.clips[2].against, None);
    for index in [0, 1, 3] {
        let clip = &up.clips[index];
        assert_eq!(clip.method, Method::Sound);
        assert_eq!((clip.group, clip.missed), (2, None));
        assert_eq!(clip.reason(), None);
        assert!(clip.confidence > 0.3, "{clip:?}");
        assert!(!clip.drift.unwrap().worth_saying(), "{clip:?}");
    }
    assert_eq!(up.clips[0].against, Some(2));
    assert_eq!(up.clips[3].against, Some(0));
    assert!(up.clips[3].confidence <= up.clips[0].confidence);
    assert!(near(up.surely_after(1, 3).unwrap(), 60));
    // The second and the last hang together by three matches, the first
    // and the last by one.
    let starts = |first, other| -> Vec<i64> {
        let between = up.between(first, other);
        between.iter().map(|clip| clip.start).collect()
    };
    assert_eq!(starts(1, 3), [start[1], start[3], start[0]]);
    assert_eq!(starts(0, 3), [start[3]]);
    assert_eq!(starts(3, 0), [start[3]]);
    assert!(starts(2, 2).is_empty() && starts(9, 9).is_empty());
}

#[test]
fn a_clip_with_no_matching_sound_goes_by_timecode_then_creation_then_the_start() {
    let stage = room(3, 40);
    let lead = Made::sound(stage.clone()).at(36_000).created(5_000);
    let stranger = Made::sound(room(8, 20));
    let clips = [
        lead,
        stranger.clone().at(36_007).created(5_001),
        stranger.clone().created(5_009),
        stranger,
        Made::silent(10).at(35_995),
        Made {
            unreadable: true,
            ..Made::silent(10)
        },
    ];
    let up = lined(&clips);
    let clip = |index: usize| &up.clips[index];
    assert_eq!(up.reference, 0);

    assert_eq!(
        (clip(1).method, clip(1).start),
        (Method::Timecode, 7 * SECOND)
    );
    assert_eq!((clip(1).group, clip(1).confidence), (0, TIMECODE));
    assert_eq!(up.surely_after(0, 1), Some(7 * SECOND));
    assert_eq!(
        clip(1).reason().unwrap(),
        "the sound does not match; placed by the files' timecode"
    );
    assert_eq!(
        (clip(4).method, clip(4).start),
        (Method::Timecode, -5 * SECOND)
    );
    assert_eq!(
        clip(4).reason().unwrap(),
        "there is no sound to match; placed by the files' timecode"
    );

    // The strangers are the same take, so once one of them is placed the
    // others follow it by sound.
    assert_eq!((clip(2).method, clip(2).against), (Method::Sound, Some(1)));
    assert!(near(clip(2).start, 7) && near(clip(3).start, 7));
    assert_eq!(clip(2).confidence, TIMECODE.min(clip(2).confidence));

    assert_eq!((clip(5).method, clip(5).start), (Method::Start, 0));
    assert_eq!((clip(5).group, clip(5).confidence), (5, 0.0));
    assert_eq!(up.surely_after(0, 5), None);
    assert_eq!(
        clip(5).reason().unwrap(),
        "its sound could not be read; placed at the start, to be moved by hand"
    );
    assert_eq!((clip(5).loudness, clip(5).clips), (None, false));
}

#[test]
fn a_creation_time_is_always_a_guess_and_so_is_what_hangs_on_it() {
    let clips = [
        Made::sound(room(3, 40)).created(5_000),
        Made::sound(room(8, 20)).created(5_009),
        Made::sound(part(&room(8, 20), 4, 12)),
    ];
    let up = lined(&clips);
    let guess = &up.clips[1];
    assert_eq!((guess.method, guess.start), (Method::Created, 9 * SECOND));
    assert_eq!((guess.group, guess.confidence), (1, CREATED));
    assert!(guess.reason().unwrap().ends_with("which is a guess"));
    // The third is tied to the second by its sound, and to the first by
    // nothing better than the second is.
    let tied = &up.clips[2];
    assert_eq!((tied.method, tied.group), (Method::Sound, 1));
    assert!(near(tied.start, 13) && tied.confidence <= CREATED);
    assert_eq!(up.surely_after(0, 1), None);
    assert_eq!(up.surely_after(0, 2), None);
    assert!(near(up.surely_after(1, 2).unwrap(), 4));
}

#[test]
fn a_timecode_crosses_midnight_and_a_break_and_one_far_off_is_not_believed() {
    let with = |start: i64| {
        lined(&[
            Made::silent(100).at(86_390),
            Made::silent(50).at(start).created(1),
        ])
        .clips
        .remove(1)
    };
    assert_eq!(with(20).start, 30 * SECOND);
    assert_eq!(with(20).group, 0);
    assert_eq!(with(86_380).start, -10 * SECOND);
    // It starts ten minutes after the first has stopped: that is where the
    // clocks put it, but nothing else says so.
    let later = with(690);
    assert_eq!(
        (later.method, later.start),
        (Method::Timecode, 700 * SECOND)
    );
    assert_eq!((later.group, later.confidence), (1, CREATED));
    // As it does when they only touch.
    assert_eq!(with(90).group, 1);
    let far = with(43_000);
    assert_eq!((far.method, far.start), (Method::Start, 0));

    // A creation time has to put the two together.
    let made = |by: i64| {
        lined(&[
            Made::silent(100).created(1_000),
            Made::silent(50).created(1_000 + by),
        ])
        .clips
        .remove(1)
        .method
    };
    assert_eq!(made(99), Method::Created);
    assert_eq!(made(-49), Method::Created);
    assert_eq!(made(100), Method::Start);
    assert_eq!(made(-3_000), Method::Start);
}

#[test]
fn clips_with_no_sound_at_all_take_the_longest_for_the_reference() {
    let up = lined(&[
        Made::silent(10),
        Made::silent(30),
        Made::sound(vec![0.0; 20 * RATE as usize]),
    ]);
    assert_eq!(up.reference, 1);
    let no_sound = Some(SoundMiss::Match(NoMatch::NoSound));
    assert!(up.clips.iter().all(|clip| clip.missed == no_sound));
    assert!(up.clips.iter().all(|clip| clip.start == 0));
    assert_eq!(up.clips[1].reason().unwrap(), "there is no sound to match");
    // One with sound is the reference however short.
    let up = lined(&[Made::silent(30), Made::sound(room(1, 5))]);
    assert_eq!(up.reference, 1);
    assert_eq!(up.clips[1].reason(), None);
}

#[test]
fn a_loop_is_not_guessed_at_and_says_so() {
    let bar = room(3, 4);
    let up = lined(&[Made::sound(bar.repeat(6)), Made::sound(bar.repeat(2)).at(5)]);
    assert_eq!(up.clips[1].method, Method::Start);
    assert_eq!(up.clips[1].missed, Some(SoundMiss::Match(NoMatch::NotSure)));
}

#[test]
fn one_clip_and_too_many_are_refused() {
    let run = |count: usize| {
        let mut room = Room {
            clips: vec![Made::silent(1); count],
            asked: Vec::new(),
        };
        let lengths = vec![SECOND; count];
        place(&lengths, &mut room, &mut |_, _| {}, &|| false)
    };
    assert_eq!(run(0), Err(LineUpMiss::TooFew));
    assert_eq!(run(1), Err(LineUpMiss::TooFew));
    assert_eq!(run(65), Err(LineUpMiss::TooMany));
    assert_eq!(run(64).unwrap().clips.len(), 64);
    assert_eq!(
        LineUpMiss::TooMany.to_string(),
        "at most 64 clips can be lined up at once"
    );
}

#[test]
fn a_cancel_stops_it_at_every_stage() {
    let stage = room(11, 70);
    let clips = [
        Made::sound(stage.clone()),
        Made::sound(part(&stage, 10, 40)),
    ];
    let lengths = [70 * SECOND, 40 * SECOND];
    let asked = AtomicUsize::new(0);
    let stop_after = |count: usize| {
        asked.store(0, Ordering::Relaxed);
        let mut room = Room {
            clips: clips.to_vec(),
            asked: Vec::new(),
        };
        place(&lengths, &mut room, &mut |_, _| {}, &|| {
            asked.fetch_add(1, Ordering::Relaxed) >= count
        })
    };
    assert!(stop_after(usize::MAX).is_ok());
    let whole = asked.load(Ordering::Relaxed);
    // Three pieces of the first, one check after it, and two of the second
    // are heard before the search starts to ask.
    assert!(whole > 8, "{whole}");
    for count in 0..whole.min(9) {
        assert_eq!(stop_after(count), Err(LineUpMiss::Cancelled), "{count}");
    }
}

#[test]
fn the_files_are_only_asked_for_their_clocks_when_sound_is_not_enough() {
    let stage = room(11, 30);
    let mut room = Room {
        clips: vec![
            Made::sound(stage.clone()).at(10),
            Made::sound(part(&stage, 5, 20)).at(900),
        ],
        asked: Vec::new(),
    };
    let up = place(
        &[30 * SECOND, 20 * SECOND],
        &mut room,
        &mut |_, _| {},
        &|| false,
    )
    .unwrap();
    assert!(near(up.clips[1].start, 5));
    assert!(room.asked.is_empty());
}

#[test]
fn drift_is_told_when_it_moves_the_picture_more_than_ten_milliseconds() {
    let drift = |ppm: f32, apart: i64| Drift { ppm, apart };
    assert!(!drift(20.0, 5_000).worth_saying());
    assert!(drift(20.0, 5_001).worth_saying());

    // Four minutes on a clock 200 ppm fast part by 48 ms from end to end.
    let stage = room(11, 240);
    let step = 1.0 / (1.0 + 200.0e-6);
    let fast: Vec<f32> = (0..(stage.len() as f64 / step) as usize - 1)
        .map(|n| {
            let at = n as f64 * step;
            let (whole, part) = (at as usize, at.fract() as f32);
            stage[whole] * (1.0 - part) + stage[whole + 1] * part
        })
        .collect();
    let up = lined(&[Made::sound(stage), Made::sound(fast)]);
    // The longer one, by its own clock, is the reference.
    let index = 1 - up.reference;
    let drift = up.clips[index].drift.unwrap();
    assert!((drift.ppm.abs() - 200.0).abs() < 10.0, "{drift:?}");
    assert!((drift.apart - 24_000).abs() < 1_500, "{drift:?}");
    assert!(drift.worth_saying());
}

#[test]
fn a_recording_says_how_loud_it_is_and_whether_it_clips() {
    let stage = room(11, 20);
    let quiet: Vec<f32> = stage.iter().map(|sample| sample * 0.1).collect();
    let mut paused = quiet.clone();
    paused.extend(vec![0.0; 20 * RATE as usize]);
    let cut: Vec<f32> = stage
        .iter()
        .map(|sample| (sample * 8.0).clamp(-1.0, 1.0))
        .collect();
    let up = lined(&[
        Made::sound(stage),
        Made::sound(quiet),
        Made::sound(paused),
        Made::sound(cut),
    ]);
    let loud = |index: usize| up.clips[index].loudness.unwrap();
    assert!((loud(0) - loud(1) - 20.0).abs() < 0.1);
    assert!((loud(1) - loud(2)).abs() < 0.1);
    assert!(loud(3) > loud(0) + 6.0 && loud(3) <= 0.0);
    let clips: Vec<bool> = up.clips.iter().map(|clip| clip.clips).collect();
    assert_eq!(clips, [false, false, false, true]);
}

/// Clips lined up, with each step of the matching reported and how often it
/// asked whether to stop, which is once for each stretch searched.
fn counted(clips: &[Made]) -> (LineUp, Vec<f32>, usize) {
    let mut room = Room {
        clips: clips.to_vec(),
        asked: Vec::new(),
    };
    let lengths: Vec<i64> = clips.iter().map(|clip| clip.seconds * SECOND).collect();
    let (searched, mut steps) = (AtomicUsize::new(0), Vec::new());
    let mut heard = 0;
    let up = place(
        &lengths,
        &mut room,
        &mut |stage, done| match stage {
            LineUpStage::Listening => heard = searched.load(Ordering::Relaxed),
            LineUpStage::Matching => steps.push(done),
        },
        &|| {
            searched.fetch_add(1, Ordering::Relaxed);
            false
        },
    )
    .unwrap();
    (up, steps, searched.into_inner() - heard)
}

#[test]
fn clips_that_match_nothing_are_ruled_out_quickly_and_the_bar_moves() {
    let count = 20;
    let clips: Vec<Made> = (0..count)
        .map(|n| Made::sound(room(100 + n * 17, 20)))
        .collect();
    let (up, steps, searched) = counted(&clips);
    let unmatched = Some(SoundMiss::Match(NoMatch::Unmatched));
    for (index, clip) in up.clips.iter().enumerate() {
        if index == up.reference {
            continue;
        }
        assert_eq!((clip.method, clip.start), (Method::Start, 0));
        assert_eq!(clip.missed, unmatched);
    }
    // 190 pairs, 19 of them with the reference and searched in full, which
    // takes eight stretches. A quick look at another takes one.
    assert!(searched < 19 * 10 + 171 * 2, "{searched} stretches");
    // It moves within the first pass, and never far at once.
    assert!(steps.is_sorted(), "{steps:?}");
    assert_eq!(steps.last(), Some(&1.0));
    let most = steps.windows(2).map(|pair| pair[1] - pair[0]);
    assert!(most.fold(0.0, f32::max) < 0.1, "{steps:?}");
}

/// By hand, in release under `/usr/bin/time -l`: `CUTLASS_CLIPS` minutes of
/// unrelated noise, a clip each.
#[test]
#[ignore = "a measurement"]
fn measure_clips_that_match_nothing() {
    let count: u64 = std::env::var("CUTLASS_CLIPS").unwrap().parse().unwrap();
    let clips: Vec<Made> = (0..count)
        .map(|n| Made::sound(room(100 + n * 17, 60)))
        .collect();
    let started = std::time::Instant::now();
    let (up, steps, searched) = counted(&clips);
    let by_start = up.clips.iter().filter(|clip| clip.method == Method::Start);
    println!(
        "{count} clips, {} at the start, {searched} stretches, {} steps, {:.1} s",
        by_start.count(),
        steps.len(),
        started.elapsed().as_secs_f64()
    );
}

#[test]
fn many_clips_of_two_moments_find_each_other_past_the_quick_look() {
    // The first is the reference and of neither. The others were heard by
    // microphones of different kinds, at their own levels, with noise.
    let (one, two) = (room(11, 60), room(23, 60));
    let mut clips = vec![Made::sound(room(5, 50))];
    for n in 0..5_u32 {
        for (which, stage) in [&one, &two].into_iter().enumerate() {
            let mut noise = Noise(900 + u64::from(n) * 2 + which as u64);
            let (mut low, level) = (0.0_f32, 0.4 / (n + 1) as f32);
            let heard = part(stage, n * 6, 30)
                .iter()
                .map(|sample| {
                    low += (sample + noise.next() * 0.15 - low) * (1.0 - n as f32 * 0.12);
                    low * level
                })
                .collect();
            clips.push(Made::sound(heard));
        }
    }
    let (up, ..) = counted(&clips);
    assert_eq!(up.reference, 0);
    for n in 0..5 {
        for which in 0..2 {
            let clip = 1 + n * 2 + which;
            let after = up.surely_after(1 + which, clip);
            assert!(near(after.unwrap(), n as i64 * 6), "{clip}: {after:?}");
        }
    }
    assert_eq!(up.surely_after(1, 2), None);
}

fn open_wav(
    path: &std::path::Path,
) -> Result<Box<dyn cutlass_container::Demux>, cutlass_container::OpenError> {
    let bytes = std::fs::read(path).unwrap_or_default();
    let length = bytes.len() as u64;
    let demux = cutlass_riff::WavDemux::open(std::io::Cursor::new(bytes), length)?;
    Ok(Box::new(demux))
}

/// A mono WAV of 16-bit samples whose recorder's clock said `seconds`.
fn wav(samples: &[f32], seconds: u64) -> Vec<u8> {
    let mut bext = vec![0; 338];
    bext.extend((seconds * u64::from(RATE)).to_le_bytes());
    bext.resize(602, 0);
    let mut fmt = vec![1, 0, 1, 0];
    fmt.extend(RATE.to_le_bytes());
    fmt.extend((RATE * 2).to_le_bytes());
    fmt.extend([2, 0, 16, 0]);
    let data: Vec<u8> = samples
        .iter()
        .flat_map(|sample| ((sample * 30_000.0) as i16).to_le_bytes())
        .collect();
    let mut body = b"WAVE".to_vec();
    for (name, chunk) in [(b"fmt ", fmt), (b"bext", bext), (b"data", data)] {
        body.extend(name);
        body.extend(u32::try_from(chunk.len()).unwrap().to_le_bytes());
        body.extend(chunk);
    }
    let mut file = b"RIFF".to_vec();
    file.extend(u32::try_from(body.len()).unwrap().to_le_bytes());
    file.extend(body);
    file
}

#[test]
fn files_are_lined_up_from_the_part_each_clip_plays() {
    let dir = std::env::temp_dir().join(format!("cutlass-line-up-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let stage = room(11, 40);
    let write = |name: &str, bytes: Vec<u8>| {
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    };
    let take = |path: PathBuf, start: i64, length: i64| Take {
        path,
        range: TimeRange::new(start * SECOND, length * SECOND),
    };
    let takes = [
        take(write("a.wav", wav(&stage, 100)), 5, 35),
        take(write("b.wav", wav(&part(&stage, 10, 25), 500)), 3, 20),
        take(write("c.wav", wav(&room(5, 20), 120)), 2, 10),
        take(write("d.wav", b"RIFF".to_vec()), 0, 10),
        take(dir.join("missing.wav"), 0, 10),
    ];
    let mut readers = ReaderFactory::new();
    readers.register_container(cutlass_riff::probe, open_wav);
    cutlass_pcm::register_decoders(readers.decoders_mut());
    let up = line_up(&readers, &takes, &mut |_, _| {}, &|| false).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    // The first starts 5 s into the stage. The second plays from 13 s, so
    // 8 s later, whatever its clock says.
    assert_eq!(up.reference, 0);
    assert_eq!(up.clips[1].method, Method::Sound);
    assert!(near(up.clips[1].start, 8), "{:?}", up.clips[1]);
    // The third is another room at 122 s by its clock, 17 s after 105 s.
    assert_eq!(up.clips[2].method, Method::Timecode);
    assert_eq!(up.clips[2].start, 17 * SECOND);
    for lost in &up.clips[3..] {
        assert_eq!(lost.missed, Some(SoundMiss::Unreadable));
        assert_eq!(lost.method, Method::Start);
    }
}
