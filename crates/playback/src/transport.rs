//! Play with sound: the playhead follows the heard audio.
//!
//! A host with a device stream mixes on the [`Mixer`] thread, and the
//! playhead leans toward the frames the device has played, so the picture
//! stays with the sound. A host with no stream clock queues one mixed slice
//! per tick and the playhead follows the wall clock. Every shell plays
//! through this, so the desktop and the phones hear the same thing.

use std::path::Path;

use cutlass_eval::{Heard, ReaderFactory};
use cutlass_model::{Draft, Micros};

use crate::apple::{AudioGap, AudioHost, AudioOutput, RATE, StreamClock};
use crate::master::PlayMastering;
use crate::mixer::{MixJob, Mixer};
use crate::preview::{PLAY_FRAMES, PreviewMix, preview_frames, queue_mix_peak};

/// How far the picture may drift from the heard audio before it jumps to it.
const AUDIO_SNAP: i64 = 60_000;
/// The share of the drift corrected each tick. Small enough that the device's
/// buffer-sized clock steps do not reach the picture.
const AUDIO_PULL: i64 = 16;
/// How long the playhead waits for the device to play the first frame before
/// it gives up on the audio clock and follows the wall, and how long a device
/// that played may leave queued sound untaken before it counts as stopped.
const DEAF_GRACE: i64 = 300_000;
/// The most one tick adds to that wait, so one late tick, as after the app
/// was suspended, does not take a running device for a stopped one.
const DEAF_STEP: i64 = 50_000;

/// What is playing: the draft at one revision, the folder its media paths
/// resolve against, and the readers that open them.
#[derive(Clone, Copy)]
pub struct Program<'a> {
    pub draft: &'a Draft,
    pub revision: u64,
    pub root: Option<&'a Path>,
    pub readers: &'a ReaderFactory,
    /// The gain, in dB, that brings the whole mix to the project's
    /// loudness target, measured by the shell; 0 with none or until known.
    pub gain_db: f64,
}

impl Program<'_> {
    /// How this program is mastered.
    #[must_use]
    pub fn mastering(&self) -> PlayMastering {
        PlayMastering::of(self.draft, self.gain_db)
    }
}

/// The playhead after one tick, and whether play is still running.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ticked {
    pub playhead: Micros,
    pub playing: bool,
}

/// The audio stream playback follows.
#[derive(Clone, Copy, Debug)]
struct Stream {
    /// Timeline time of the first streamed frame.
    start: Micros,
    /// The device's played count when this stream started.
    played: u64,
    /// The device has played this stream's first frame.
    heard: bool,
    /// Wall time spent waiting for the first frame.
    waited: i64,
    /// The device never played in time, so the wall moves the playhead.
    deaf: bool,
    /// The device's played count at the last tick, and how long it has
    /// stood there with sound queued.
    taken: (u64, i64),
    /// The device played and then stopped, as when a call takes the sound:
    /// the wall moves the playhead until it takes sound again.
    stopped: bool,
}

impl Stream {
    /// A stream from `start` on a device that has played `played` frames.
    fn new(start: Micros, played: u64) -> Self {
        Self {
            start,
            played,
            heard: false,
            waited: 0,
            deaf: false,
            taken: (played, 0),
            stopped: false,
        }
    }

    fn time_at(self, frames: u64) -> Micros {
        let micros = i128::from(frames) * 1_000_000 / i128::from(RATE);
        Micros(
            self.start
                .0
                .saturating_add(i64::try_from(micros).unwrap_or(i64::MAX)),
        )
    }
}

/// The audio side of play, pause, seek, and tick.
pub struct Transport {
    output: AudioOutput,
    /// The host the output was opened for, to open it again.
    host: AudioHost,
    heard: Heard,
    stream: Option<Stream>,
    mixer: Option<Mixer>,
    /// The peaks of the last slice queued without a stream.
    queued_peak: Option<[f32; 2]>,
    /// The output was let sleep and wakes before the next sound.
    resting: bool,
}

impl Default for Transport {
    fn default() -> Self {
        Self::new()
    }
}

impl Transport {
    /// The software buffer: no device, nothing heard.
    #[must_use]
    pub fn new() -> Self {
        Self {
            output: AudioOutput::software(),
            host: AudioHost::Software,
            heard: Heard::new(),
            stream: None,
            mixer: None,
            queued_peak: None,
            resting: false,
        }
    }

    /// Replace the output with the one for `host`.
    pub fn open(&mut self, host: AudioHost) {
        self.stream = None;
        self.mixer = None;
        self.host = host;
        self.output = AudioOutput::open(host);
        self.rest();
    }

    #[must_use]
    pub fn output(&self) -> &AudioOutput {
        &self.output
    }

    /// Silence the host names, or `None` when it has an output.
    #[must_use]
    pub fn gap(&self) -> Option<AudioGap> {
        self.output.gap()
    }

    /// Close the files opened for the scrub slice, as for another project.
    pub fn forget_files(&mut self) {
        self.heard.clear();
    }

    /// Start a new mixer with other readers on the next play.
    pub fn forget_mixer(&mut self) {
        self.stream = None;
        self.mixer = None;
    }

    /// Stop every sound: the stream and the scrub slice.
    pub fn silence(&mut self) {
        self.stream = None;
        self.queued_peak = None;
        if let Some(mixer) = &self.mixer {
            mixer.stop();
        }
        self.output.clear_stream();
        self.output.queue(&[]);
        self.rest();
    }

    /// Let the device sleep until the next sound.
    fn rest(&mut self) {
        self.output.rest();
        self.resting = true;
    }

    /// Wake a resting device before a sound. A device that will not start
    /// again is opened anew, and the mixer on the old one goes.
    fn wake(&mut self) {
        self.resting = false;
        if self.output.wake(self.host) {
            self.stream = None;
            self.mixer = None;
        }
    }

    /// Stream `program` from `at` to `end` on the mixer thread. A host with
    /// no stream clock queues one slice instead, and then one per tick.
    pub fn start(&mut self, program: Program<'_>, at: Micros, end: Micros) {
        self.wake();
        self.output.clear_stream();
        let Some(clock) = self.output.clock() else {
            self.stream = None;
            self.queue(program, at, PLAY_FRAMES);
            return;
        };
        if self.mixer.is_none() {
            self.mixer = Mixer::start(&self.output, program.readers.clone());
        }
        let Some(mixer) = &self.mixer else {
            self.stream = None;
            self.queue(program, at, PLAY_FRAMES);
            return;
        };
        mixer.play(MixJob {
            draft: program.draft.clone(),
            revision: program.revision,
            root: program.root.map(Path::to_path_buf),
            start: at,
            end,
            mastering: program.mastering(),
        });
        self.stream = Some(Stream::new(at, clock.played));
    }

    /// Queue `frames` of the mix at `at`, for a scrub or a host with no
    /// stream.
    pub fn queue(&mut self, program: Program<'_>, at: Micros, frames: u32) {
        if self.resting || self.output.lost() {
            self.wake();
        }
        self.queued_peak = queue_mix_peak(
            &mut self.output,
            PreviewMix {
                draft: program.draft,
                revision: program.revision,
                time: at,
                frames,
                readers: program.readers,
                heard: &mut self.heard,
                root: program.root,
                mastering: program.mastering(),
            },
        );
    }

    /// Move a running playhead by `elapsed` microseconds.
    ///
    /// With a stream the playhead holds until the device plays the first
    /// frame, lands on the heard time, and then leans toward it. Past `end`
    /// play stops there, or wraps to the start when `looping`. An empty
    /// timeline stops at zero. A draft changed while playing restarts the
    /// stream at the playhead, so the edit is heard, and so does a device
    /// that closed its stream, on the output the sound moved to. A device
    /// that stops leaves the playhead to the wall, and gets the stream anew
    /// from the playhead once it plays again, so sound and picture meet.
    pub fn tick(
        &mut self,
        program: Program<'_>,
        playhead: Micros,
        elapsed: i64,
        end: Micros,
        looping: bool,
    ) -> Ticked {
        if end.0 <= 0 {
            self.silence();
            return Ticked {
                playhead: Micros(0),
                playing: false,
            };
        }
        if elapsed <= 0 {
            return Ticked {
                playhead,
                playing: true,
            };
        }
        // A closed stream plays nothing more: its count of heard frames stands
        // still, and would hold the playhead there for good.
        if self.stream.is_some() && self.output.lost() {
            self.start(program, playhead, end);
        }
        let wall = playhead.0.saturating_add(elapsed);
        let mut next = match self.streamed_playhead(wall, elapsed) {
            Some(streamed) => streamed.max(playhead.0),
            None => wall,
        };
        let mut playing = true;
        let mut wrapped = false;
        if next >= end.0 {
            if looping {
                next %= end.0;
                wrapped = true;
            } else {
                next = end.0;
                playing = false;
            }
        }
        let playhead = Micros(next);
        if !playing {
            self.silence();
        } else if wrapped && self.stream.is_some() {
            self.start(program, playhead, end);
        } else if self.stream.is_some() {
            let mastering = self.mixer.as_ref().and_then(Mixer::mastering);
            if self.mix_revision() != Some(program.revision)
                || mastering != Some(program.mastering())
                || self.plays_again()
            {
                self.start(program, playhead, end);
            }
        } else {
            self.queue(program, playhead, preview_frames(elapsed));
        }
        Ticked { playhead, playing }
    }

    /// The stream is running on a device clock.
    #[must_use]
    pub fn is_streaming(&self) -> bool {
        self.stream.is_some()
    }

    /// The draft revision the mixer is playing, if any.
    #[must_use]
    pub fn mix_revision(&self) -> Option<u64> {
        self.mixer.as_ref().and_then(Mixer::revision)
    }

    /// Frames of the stream the device has played.
    #[must_use]
    pub fn heard_frames(&self) -> Option<u64> {
        let stream = self.stream?;
        let clock = self.output.clock()?;
        let mixed = self.mixer.as_ref()?.mixed();
        Some(clock.heard().saturating_sub(stream.played).min(mixed))
    }

    /// Where the stream's heard frames reach, or `None` without a stream.
    #[must_use]
    pub fn heard_time(&self) -> Option<Micros> {
        Some(self.stream?.time_at(self.heard_frames()?))
    }

    /// The left and right peaks of what is heard now: the streamed window
    /// the device is playing, or the last slice queued without a stream.
    /// `None` while nothing plays.
    #[must_use]
    pub fn heard_peak(&self) -> Option<[f32; 2]> {
        if self.stream.is_some() {
            let frames = self.heard_frames()?;
            return self.mixer.as_ref()?.peak_at(frames);
        }
        self.queued_peak
    }

    /// The playhead the heard audio gives, or `None` to follow the wall.
    fn streamed_playhead(&mut self, wall: i64, elapsed: i64) -> Option<i64> {
        let heard_frames = self.heard_frames()?;
        let clock = self.output.clock()?;
        let stream = self.stream.as_mut()?;
        stream.watch(clock, elapsed);
        stream.playhead(heard_frames, wall, elapsed)
    }

    /// Whether a device that stopped mid-stream takes sound again.
    fn plays_again(&self) -> bool {
        let (Some(stream), Some(clock)) = (self.stream, self.output.clock()) else {
            return false;
        };
        stream.plays_again(clock)
    }
}

impl Stream {
    /// Notice a device that played and then stopped asking for sound: its
    /// count stands still though sound is queued. A count that stands still
    /// with nothing queued is the mixer being late, and the playhead waits
    /// for it as before.
    fn watch(&mut self, clock: StreamClock, elapsed: i64) {
        if self.stopped {
            return;
        }
        if !self.heard || clock.played != self.taken.0 || clock.buffered == 0 {
            self.taken = (clock.played, 0);
            return;
        }
        self.taken.1 = self.taken.1.saturating_add(elapsed.min(DEAF_STEP));
        self.stopped = self.taken.1 > DEAF_GRACE;
    }

    /// Whether the device stopped and has taken sound since.
    fn plays_again(self, clock: StreamClock) -> bool {
        self.stopped && clock.played != self.taken.0
    }

    /// The playhead once the device has played `heard_frames`: held at the
    /// start until the first frame is heard, on it then, and leaning toward
    /// it after. `None` once the device has played nothing for
    /// [`DEAF_GRACE`], as when another app holds the audio, or has stopped
    /// after playing, so the wall moves the playhead instead of a frozen
    /// picture.
    fn playhead(&mut self, heard_frames: u64, wall: i64, elapsed: i64) -> Option<i64> {
        if self.deaf || self.stopped {
            return None;
        }
        let heard = self.time_at(heard_frames).0;
        if heard_frames == 0 {
            self.waited = self.waited.saturating_add(elapsed);
            if self.waited > DEAF_GRACE {
                self.deaf = true;
                return None;
            }
            return Some(self.start.0);
        }
        if !self.heard {
            self.heard = true;
            return Some(heard);
        }
        Some(follow_audio(wall, heard))
    }
}

/// The playhead after one tick: moved by the frame's elapsed time, then
/// pulled a little toward the heard audio, or onto it when far off.
fn follow_audio(wall: i64, heard: i64) -> i64 {
    let drift = heard.saturating_sub(wall);
    if drift.abs() > AUDIO_SNAP {
        heard
    } else {
        wall.saturating_add(drift / AUDIO_PULL)
    }
}

#[cfg(test)]
mod tests {
    use cutlass_eval::ReaderFactory;
    use cutlass_model::Micros;

    use super::{Program, Stream, Ticked, Transport, follow_audio};
    use crate::apple::{AudioHost, StreamClock};
    use crate::color_session;

    #[test]
    fn the_playhead_moves_by_elapsed_time_and_leans_toward_the_audio() {
        assert_eq!(follow_audio(1_000_000, 1_000_000), 1_000_000);
        assert_eq!(follow_audio(1_000_000, 1_016_000), 1_001_000);
        assert_eq!(follow_audio(1_000_000, 984_000), 999_000);
        assert_eq!(follow_audio(1_000_000, 1_100_000), 1_100_000);
        let stream = Stream::new(Micros(2_000_000), 0);
        assert_eq!(
            stream.time_at(u64::from(crate::MIX_WINDOW)),
            Micros(2_020_000)
        );
    }

    #[test]
    fn a_device_that_never_plays_hands_the_playhead_to_the_wall() {
        let mut stream = Stream::new(Micros(1_000_000), 0);
        // Held at the start while the device warms up.
        assert_eq!(stream.playhead(0, 1_016_000, 16_000), Some(1_000_000));
        let mut wall = 1_016_000;
        let mut last = Some(1_000_000);
        while last.is_some() {
            wall += 16_000;
            last = stream.playhead(0, wall, 16_000);
            assert!(wall < 1_400_000, "still held at {wall}");
        }
        assert!(stream.deaf);
        // Sound arriving late does not pull the picture back.
        assert_eq!(stream.playhead(4_800, wall, 16_000), None);
    }

    #[test]
    fn the_first_heard_frame_lands_the_playhead_on_it() {
        let mut stream = Stream::new(Micros(0), 0);
        assert_eq!(stream.playhead(0, 16_000, 16_000), Some(0));
        assert_eq!(stream.playhead(480, 32_000, 16_000), Some(10_000));
        assert!(stream.heard && !stream.deaf);
        assert_eq!(stream.playhead(960, 26_000, 16_000), Some(25_625));
    }

    /// One screen frame.
    const FRAME: i64 = 16_667;

    fn clock(played: u64, buffered: usize) -> StreamClock {
        StreamClock {
            played,
            since: None,
            buffer: 512,
            buffered,
            latency: 0,
        }
    }

    /// Tick `stream` once and move `playhead` as the transport does.
    fn step(stream: &mut Stream, clock: StreamClock, playhead: &mut i64) {
        let wall = *playhead + FRAME;
        stream.watch(clock, FRAME);
        *playhead = stream
            .playhead(clock.heard(), wall, FRAME)
            .map_or(wall, |next| next.max(*playhead));
    }

    /// A call took the sound two seconds in: the playhead stood at the last
    /// heard frame for ever, with play still on.
    #[test]
    fn a_device_that_stops_hands_the_playhead_to_the_wall_until_it_plays_again() {
        let mut stream = Stream::new(Micros(0), 0);
        let mut playhead = 0;
        // Two seconds of sound, 800 frames taken each tick.
        for tick in 1..=120 {
            step(&mut stream, clock(tick * 800, 6_144), &mut playhead);
        }
        assert!((playhead - 2_000_000).abs() < 20_000, "{playhead}");
        // The device stops with sound queued. The playhead waits a moment,
        // then goes on at the wall's pace.
        let stood = clock(96_000, 6_144);
        for _ in 0..60 {
            step(&mut stream, stood, &mut playhead);
        }
        assert!(playhead > 2_600_000, "stuck at {playhead}");
        assert!(!stream.plays_again(stood));
        let before = playhead;
        step(&mut stream, stood, &mut playhead);
        assert_eq!(playhead, before + FRAME);
        // It takes sound again: the transport starts a stream from here.
        assert!(stream.plays_again(clock(96_512, 5_632)));
    }

    #[test]
    fn a_late_mixer_or_one_late_tick_is_not_a_stopped_device() {
        let mut stream = Stream::new(Micros(0), 0);
        let mut playhead = 0;
        for tick in 1..=60 {
            step(&mut stream, clock(tick * 800, 6_144), &mut playhead);
        }
        // Nothing queued: the picture waits for the sound, however long.
        for _ in 0..60 {
            step(&mut stream, clock(48_000, 0), &mut playhead);
        }
        assert!(!stream.stopped);
        assert!(playhead < 1_100_000, "ran ahead to {playhead}");
        // The mixer is back, and a tick comes ten seconds late.
        step(&mut stream, clock(48_000, 6_144), &mut playhead);
        stream.watch(clock(48_000, 6_144), 10_000_000);
        assert!(!stream.stopped);
        step(&mut stream, clock(48_800, 5_344), &mut playhead);
        assert!(!stream.stopped && !stream.plays_again(clock(49_600, 6_144)));
    }

    fn program<'a>(
        session: &'a cutlass_session::Session,
        readers: &'a ReaderFactory,
    ) -> Program<'a> {
        Program {
            draft: session.draft(),
            revision: session.revision(),
            root: None,
            readers,
            gain_db: 0.0,
        }
    }

    #[test]
    fn without_a_stream_the_playhead_follows_the_wall() {
        let session = color_session(1_000_000, 1_000_000);
        let readers = ReaderFactory::default();
        let mut transport = Transport::new();
        transport.start(program(&session, &readers), Micros(0), Micros(1_000_000));
        assert!(!transport.is_streaming());
        assert_eq!(transport.heard_time(), None);
        let ticked = transport.tick(
            program(&session, &readers),
            Micros(0),
            20_000,
            Micros(1_000_000),
            false,
        );
        assert_eq!(
            ticked,
            Ticked {
                playhead: Micros(20_000),
                playing: true
            }
        );
        // A draft with no sound mixes to silence, and the meter hears it.
        assert!(transport.output().queued().iter().all(|byte| *byte == 0));
        assert_eq!(transport.heard_peak(), Some([0.0, 0.0]));
        transport.silence();
        assert_eq!(transport.heard_peak(), None);
    }

    #[test]
    fn the_output_rests_between_sounds_and_wakes_for_the_next() {
        let session = color_session(1_000_000, 1_000_000);
        let readers = ReaderFactory::default();
        let mut transport = Transport::new();
        transport.open(AudioHost::Software);
        assert!(transport.resting, "a fresh output waits for a sound");
        transport.queue(program(&session, &readers), Micros(0), 480);
        assert!(!transport.resting);
        transport.silence();
        assert!(transport.resting);
        transport.start(program(&session, &readers), Micros(0), Micros(1_000_000));
        assert!(!transport.resting);
        transport.tick(
            program(&session, &readers),
            Micros(0),
            2_000_000,
            Micros(1_000_000),
            false,
        );
        assert!(transport.resting, "play that ends lets the output rest");
    }

    #[test]
    fn a_lost_output_is_opened_again_for_the_next_sound() {
        let session = color_session(1_000_000, 1_000_000);
        let readers = ReaderFactory::default();
        let mut transport = Transport::new();
        transport.queue(program(&session, &readers), Micros(0), 480);
        transport.output.lose();
        transport.queue(program(&session, &readers), Micros(0), 480);
        assert!(!transport.output().lost(), "a scrub stays silent");
        transport.output.lose();
        transport.start(program(&session, &readers), Micros(0), Micros(1_000_000));
        assert!(!transport.output().lost(), "play stays silent");
    }

    /// Tick at the screen's pace from `playhead`, `times` times.
    fn run(transport: &mut Transport, program: Program<'_>, playhead: Micros, times: u32) -> i64 {
        let mut playhead = playhead;
        let mut last = std::time::Instant::now();
        for _ in 0..times {
            std::thread::sleep(std::time::Duration::from_micros(16_667));
            let now = std::time::Instant::now();
            let elapsed = i64::try_from(now.duration_since(last).as_micros()).unwrap_or(0);
            last = now;
            playhead = transport
                .tick(program, playhead, elapsed, Micros(9_000_000), false)
                .playhead;
        }
        playhead.0
    }

    #[test]
    #[ignore = "needs an audio output device"]
    fn a_device_lost_while_playing_is_opened_again_and_play_goes_on() {
        let session = color_session(9_000_000, 9_000_000);
        let readers = ReaderFactory::default();
        let program = program(&session, &readers);
        let mut transport = Transport::new();
        transport.open(AudioHost::current());
        if transport.output().clock().is_none() {
            return;
        }
        transport.start(program, Micros(0), Micros(9_000_000));
        let before = run(&mut transport, program, Micros(0), 60);
        assert!(before > 300_000, "playback moved to {before}");
        transport.output.lose();
        let after = run(&mut transport, program, Micros(before), 60);
        assert!(after > before + 300_000, "play stood still at {after}");
        assert!(transport.is_streaming(), "the sound came back");
    }

    #[test]
    fn play_stops_at_the_end_or_wraps_when_looping() {
        let session = color_session(1_000_000, 1_000_000);
        let readers = ReaderFactory::default();
        let mut transport = Transport::new();
        let end = Micros(1_000_000);
        let stopped = transport.tick(
            program(&session, &readers),
            Micros(990_000),
            20_000,
            end,
            false,
        );
        assert_eq!(
            stopped,
            Ticked {
                playhead: end,
                playing: false
            }
        );
        assert!(transport.output().queued().is_empty(), "silent at the end");
        let wrapped = transport.tick(
            program(&session, &readers),
            Micros(990_000),
            20_000,
            end,
            true,
        );
        assert_eq!(
            wrapped,
            Ticked {
                playhead: Micros(10_000),
                playing: true
            }
        );
    }

    #[test]
    fn an_empty_timeline_stops_at_zero_and_no_time_holds_the_playhead() {
        let session = color_session(1_000_000, 1_000_000);
        let readers = ReaderFactory::default();
        let mut transport = Transport::new();
        let empty = transport.tick(
            program(&session, &readers),
            Micros(500),
            20_000,
            Micros(0),
            false,
        );
        assert_eq!(
            empty,
            Ticked {
                playhead: Micros(0),
                playing: false
            }
        );
        let held = transport.tick(
            program(&session, &readers),
            Micros(500),
            0,
            Micros(1_000_000),
            false,
        );
        assert_eq!(
            held,
            Ticked {
                playhead: Micros(500),
                playing: true
            }
        );
    }

    #[test]
    fn a_silent_host_names_its_gap_and_never_streams() {
        let session = color_session(1_000_000, 1_000_000);
        let readers = ReaderFactory::default();
        let mut transport = Transport::new();
        transport.open(AudioHost::Unnamed);
        assert!(transport.gap().is_some());
        transport.start(program(&session, &readers), Micros(0), Micros(1_000_000));
        assert!(!transport.is_streaming());
        assert!(transport.output().queued().is_empty());
    }

    /// An open project fed the device silence for as long as it was open.
    #[cfg(target_os = "ios")]
    #[test]
    #[ignore = "needs an audio output device"]
    fn an_iphones_device_runs_only_while_something_plays() {
        let taken = |transport: &Transport| {
            let sink = transport.output().sink().expect("sink");
            sink.append(&[0_u8; 48_000]);
            let before = transport.output().clock().expect("clock").played;
            std::thread::sleep(std::time::Duration::from_millis(300));
            transport.output().clock().expect("clock").played - before
        };
        let session = color_session(2_000_000, 2_000_000);
        let readers = ReaderFactory::default();
        let mut transport = Transport::new();
        transport.open(AudioHost::current());
        assert_eq!(taken(&transport), 0, "opened, nothing played yet");
        for _ in 0..2 {
            transport.start(program(&session, &readers), Micros(0), Micros(2_000_000));
            assert!(transport.is_streaming());
            assert!(taken(&transport) > 0, "playing");
            transport.silence();
            assert_eq!(taken(&transport), 0, "paused");
        }
    }

    #[test]
    #[ignore = "needs an audio output device"]
    fn a_device_stream_moves_the_playhead_with_the_heard_audio() {
        let session = color_session(2_000_000, 2_000_000);
        let readers = ReaderFactory::default();
        let mut transport = Transport::new();
        transport.open(AudioHost::current());
        if transport.output().clock().is_none() {
            return;
        }
        let end = Micros(2_000_000);
        transport.start(program(&session, &readers), Micros(0), end);
        assert!(transport.is_streaming());
        let mut playhead = Micros(0);
        let mut last = std::time::Instant::now();
        for _ in 0..60 {
            std::thread::sleep(std::time::Duration::from_micros(16_667));
            let now = std::time::Instant::now();
            let elapsed = i64::try_from(now.duration_since(last).as_micros()).unwrap_or(0);
            last = now;
            playhead = transport
                .tick(program(&session, &readers), playhead, elapsed, end, false)
                .playhead;
        }
        let heard = transport.heard_time().unwrap_or(Micros(0));
        assert!(playhead.0 > 500_000, "playback moved to {}", playhead.0);
        assert!((playhead.0 - heard.0).abs() < 10_000);
    }
}
