//! Play with sound: the playhead follows the heard audio.
//!
//! A host with a device stream mixes on the [`Mixer`] thread, and the
//! playhead leans toward the frames the device has played, so the picture
//! stays with the sound. A host with no stream clock queues one mixed slice
//! per tick and the playhead follows the wall clock. Every shell plays
//! through this, so the desktop and the phones hear the same thing.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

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
/// How long a desktop output runs on after the last sound. Starting it again
/// takes a frame or two, so a pause and play or a scrub finds it running.
const LINGER: Duration = Duration::from_secs(3);
/// How long after its last tick a stream still has a playhead following it.
/// A stream nobody ticks, as a voice sample's, is ended here once heard.
const UNTENDED: Duration = Duration::from_secs(1);
/// How long past its length a stream nobody ticks may run before it is
/// ended unheard: a device that starts late, or never plays at all.
const OVERRUN: Duration = Duration::from_secs(2);
/// How soon the window looks again at a stream nobody ticks, at the least
/// and at the most.
const LOOK: (Duration, Duration) = (Duration::from_millis(50), Duration::from_secs(1));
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
    /// Timeline time the stream plays to.
    end: Micros,
    /// When the stream started.
    began: Instant,
    /// When a playhead last followed it, if one ever did.
    ticked: Option<Instant>,
    /// The device's played count at the last tick, and how long it has
    /// stood there with sound queued.
    taken: (u64, i64),
    /// The device played and then stopped, as when a call takes the sound:
    /// the wall moves the playhead until it takes sound again.
    stopped: bool,
}

impl Stream {
    /// A stream from `start` to `end` on a device that has played `played`
    /// frames.
    fn new(start: Micros, end: Micros, played: u64) -> Self {
        Self {
            start,
            played,
            heard: false,
            waited: 0,
            deaf: false,
            end,
            began: Instant::now(),
            ticked: None,
            taken: (played, 0),
            stopped: false,
        }
    }

    /// How much longer a playhead counts as following this stream, to stop
    /// it at its end; `None` when none does.
    fn tended_for(self, now: Instant) -> Option<Duration> {
        let since = now.saturating_duration_since(self.ticked?);
        (since < UNTENDED).then(|| UNTENDED.saturating_sub(since))
    }

    /// How long the stream has left to play by the wall, and `None` once it
    /// is [`OVERRUN`] past its length.
    fn left(self, now: Instant) -> Option<Duration> {
        let micros = u64::try_from(self.end.0.saturating_sub(self.start.0)).unwrap_or(0);
        let length = Duration::from_micros(micros);
        let ran = now.saturating_duration_since(self.began);
        (ran < length.saturating_add(OVERRUN)).then(|| length.saturating_sub(ran))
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
    /// When the last sound was given or stopped, while the device may still
    /// run with nothing to play.
    quiet: Option<Instant>,
    /// The device has a clock and still no mixer started on it, so play
    /// goes slice by slice and a tick does not ask for a stream again.
    unstreamed: bool,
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
            quiet: None,
            unstreamed: false,
        }
    }

    /// Replace the output with the one for `host`.
    pub fn open(&mut self, host: AudioHost) {
        self.stream = None;
        self.mixer = None;
        self.unstreamed = false;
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
        self.quiet = Some(Instant::now());
    }

    /// Let a desktop's device go once nothing has sounded for [`LINGER`]: a
    /// device that runs keeps a Mac awake, silent or not. Returns how long
    /// until the window should ask again, or `None` when there is nothing to
    /// wait for: the device has been let go.
    ///
    /// A stream no playhead follows has no tick to stop it at its end: a
    /// voice sample played with the timeline paused, or timeline play in a
    /// window that was covered or minimised and so stopped ticking. It is
    /// stopped here once it has been heard to its end, so it does not hold
    /// the device for good. While a playhead does follow the stream, the
    /// window is asked to look again when it would have stopped following,
    /// as a covered window has nothing else to wake it. Play that is still
    /// on when the window ticks again gets a new stream from [`Self::tick`].
    pub fn settle(&mut self) -> Option<Duration> {
        self.settle_at(Instant::now())
    }

    fn settle_at(&mut self, now: Instant) -> Option<Duration> {
        if let Some(stream) = self.stream {
            if let Some(tended) = stream.tended_for(now) {
                return Some(tended.max(LOOK.0));
            }
            match stream.left(now) {
                Some(left) if !self.heard_out() => {
                    return Some(left.clamp(LOOK.0, LOOK.1));
                }
                _ => {
                    self.silence();
                    self.quiet = Some(now);
                }
            }
        }
        let left = LINGER.saturating_sub(now.saturating_duration_since(self.quiet?));
        if !left.is_zero() {
            return Some(left);
        }
        self.output.sleep();
        self.resting = true;
        self.quiet = None;
        None
    }

    /// All of the stream is mixed and the device has played it.
    fn heard_out(&self) -> bool {
        let (Some(stream), Some(mixer)) = (self.stream, &self.mixer) else {
            return false;
        };
        // Read before the count, so a window mixed between the two is seen.
        if !mixer.ended() {
            return false;
        }
        let mixed = mixer.mixed();
        let Some(clock) = self.output.clock() else {
            return false;
        };
        if clock.heard().saturating_sub(stream.played) >= mixed {
            return true;
        }
        // A device that counts only the frames it took from the stream
        // stops counting at the last: then it is heard once the frames the
        // device held have had their time to sound.
        let held = clock.latency.saturating_add(clock.buffer);
        let sounded = Duration::from_micros(held.saturating_mul(1_000_000) / u64::from(RATE));
        clock.buffered == 0
            && clock.played.saturating_sub(stream.played) >= mixed
            && (mixed == 0 || clock.since.is_some_and(|since| since >= sounded))
    }

    /// Wake a resting device before a sound. A device that will not start
    /// again is opened anew, and the mixer on the old one goes.
    fn wake(&mut self) {
        self.resting = false;
        if self.output.wake(self.host) {
            self.stream = None;
            self.mixer = None;
            self.unstreamed = false;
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
            self.unstreamed = true;
            self.queue(program, at, PLAY_FRAMES);
            return;
        };
        self.unstreamed = false;
        mixer.play(MixJob {
            draft: program.draft.clone(),
            revision: program.revision,
            root: program.root.map(Path::to_path_buf),
            start: at,
            end,
            mastering: program.mastering(),
        });
        self.stream = Some(Stream::new(at, end, clock.played));
    }

    /// Take on an edit of the draft playing that cannot be heard: the mix
    /// goes on as it was, and is not taken up again from the edited draft at
    /// the next [`Self::tick`], which may leave a seam. The caller says so, as with
    /// [`cutlass_eval::sounds_same`] over [`Self::playing`]. `false`,
    /// changing nothing, when `from` is not the revision playing.
    pub fn adopt(&mut self, from: u64, draft: &Draft, revision: u64) -> bool {
        self.stream.is_some()
            && self
                .mixer
                .as_ref()
                .is_some_and(|mixer| mixer.adopt(from, draft, revision))
    }

    /// What the stream is playing: the draft as it was last taken on.
    #[must_use]
    pub fn playing(&self) -> Option<Arc<MixJob>> {
        self.stream?;
        self.mixer.as_ref()?.job()
    }

    /// Queue `frames` of the mix at `at`, for a scrub or a host with no
    /// stream.
    pub fn queue(&mut self, program: Program<'_>, at: Micros, frames: u32) {
        if self.resting || self.output.lost() {
            self.wake();
        }
        self.quiet = Some(Instant::now());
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
    /// timeline stops at zero. A draft changed while playing goes on in the
    /// same stream, so a drag that makes an edit a frame neither stops the
    /// sound nor holds the playhead; see [`Mixer::follow`]. An edit that
    /// [`Self::adopt`] took on leaves the mix as it is. A device that closed
    /// its stream gets a new one, on the output the sound moved to. A device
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
        if let Some(stream) = &mut self.stream {
            stream.ticked = Some(Instant::now());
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
        if playing && self.stream.is_none() && self.resting {
            // Let go while nothing ticked: its clock is asked once awake.
            self.wake();
        }
        let streams = !self.unstreamed && self.output.clock().is_some();
        match sound_for(playing, wrapped, self.stream.is_some(), streams) {
            Sound::Stop => self.silence(),
            Sound::Start => self.start(program, playhead, end),
            Sound::Follow => {
                // A device that never played gets another start with an edit.
                let deaf = self.stream.is_some_and(|stream| stream.deaf)
                    && self.mix_revision() != Some(program.revision);
                let follows = |mixer: &Mixer| mixer.follow(&program, end);
                if deaf || self.plays_again() || !self.mixer.as_ref().is_some_and(follows) {
                    self.start(program, playhead, end);
                } else if let Some(stream) = &mut self.stream {
                    // An edit may have moved the end the mixer plays to.
                    stream.end = end;
                }
            }
            Sound::Queue => self.queue(program, playhead, preview_frames(elapsed)),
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

/// What a tick does with the sound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sound {
    /// Play ended: stop every sound.
    Stop,
    /// Stream anew from the playhead.
    Start,
    /// Go on with the stream that runs.
    Follow,
    /// Replace the held slice, on a host with no stream.
    Queue,
}

/// What a tick that leaves play `playing` does with the sound, `wrapped`
/// when it went round the end, `streaming` with a stream running, on an
/// output that `streams`.
///
/// Play with no stream on an output that streams gets one: the stream of
/// a play nobody ticked, in a covered window, is ended once heard, and the
/// slice a tick queues is only for a host with no stream.
fn sound_for(playing: bool, wrapped: bool, streaming: bool, streams: bool) -> Sound {
    if !playing {
        Sound::Stop
    } else if streaming && wrapped {
        Sound::Start
    } else if streaming {
        Sound::Follow
    } else if streams {
        Sound::Start
    } else {
        Sound::Queue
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
mod live_tests;

#[cfg(test)]
mod tests {
    use cutlass_eval::ReaderFactory;
    use cutlass_model::Micros;

    use super::{
        LINGER, LOOK, OVERRUN, Program, Sound, Stream, Ticked, Transport, UNTENDED, follow_audio,
        sound_for,
    };
    use crate::apple::{AudioHost, StreamClock};
    use crate::color_session;

    #[test]
    fn the_playhead_moves_by_elapsed_time_and_leans_toward_the_audio() {
        assert_eq!(follow_audio(1_000_000, 1_000_000), 1_000_000);
        assert_eq!(follow_audio(1_000_000, 1_016_000), 1_001_000);
        assert_eq!(follow_audio(1_000_000, 984_000), 999_000);
        assert_eq!(follow_audio(1_000_000, 1_100_000), 1_100_000);
        let stream = Stream {
            heard: true,
            ..Stream::new(Micros(2_000_000), Micros(i64::MAX), 0)
        };
        assert_eq!(
            stream.time_at(u64::from(crate::MIX_WINDOW)),
            Micros(2_020_000)
        );
    }

    #[test]
    fn a_device_that_never_plays_hands_the_playhead_to_the_wall() {
        let mut stream = Stream {
            heard: false,
            ..Stream::new(Micros(1_000_000), Micros(i64::MAX), 0)
        };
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
        let mut stream = Stream {
            heard: false,
            ..Stream::new(Micros(0), Micros(i64::MAX), 0)
        };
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
        let mut stream = Stream::new(Micros(0), Micros(i64::MAX), 0);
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
        let mut stream = Stream::new(Micros(0), Micros(i64::MAX), 0);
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

    #[test]
    fn a_quiet_output_is_let_go_after_a_while_and_wakes_for_the_next_sound() {
        use std::time::Instant;

        let session = color_session(1_000_000, 1_000_000);
        let readers = ReaderFactory::default();
        let mut transport = Transport::new();
        assert_eq!(transport.settle(), None, "nothing was opened");
        transport.open(AudioHost::Software);
        assert!(transport.settle().is_some(), "opened, and runs on a moment");
        assert_eq!(transport.settle_at(Instant::now() + LINGER), None);
        // A scrub's slice wakes it, and no pause follows to let it go again.
        transport.queue(program(&session, &readers), Micros(0), 480);
        assert!(!transport.resting);
        let left = transport.settle().expect("the slice may still sound");
        assert!(left <= LINGER);
        assert!(!transport.resting);
        assert_eq!(transport.settle_at(Instant::now() + LINGER), None);
        assert!(transport.resting, "the scrub left it running");
        assert_eq!(transport.settle(), None, "asked once, not every frame");
    }

    /// A voice sample is started with the timeline paused, so no tick ever
    /// stops its stream: it held the device, and a Mac awake, for good.
    #[test]
    fn a_stream_nobody_ticks_is_ended_and_the_device_let_go() {
        use std::time::Duration;

        let mut transport = Transport::new();
        transport.open(AudioHost::Software);
        let stream = Stream::new(Micros(0), Micros(1_000_000), 0);
        let began = stream.began;
        transport.stream = Some(stream);
        transport.resting = false;
        transport.quiet = None;
        // While it may still sound, the window is asked to look again soon.
        assert_eq!(transport.settle_at(began), Some(LOOK.1));
        let near = began + Duration::from_millis(990);
        assert_eq!(transport.settle_at(near), Some(LOOK.0));
        // Past its length, nothing heard yet: a device may start late.
        let late = began + Duration::from_secs(1) + OVERRUN - Duration::from_millis(1);
        assert_eq!(transport.settle_at(late), Some(LOOK.0));
        assert!(transport.is_streaming());
        // A device that never played it does not hold it for good.
        let over = began + Duration::from_secs(1) + OVERRUN;
        assert_eq!(transport.settle_at(over), Some(LINGER), "it lingers");
        assert!(!transport.is_streaming(), "the stream is ended");
        assert_eq!(transport.settle_at(over + LINGER), None);
        assert!(transport.resting && transport.quiet.is_none(), "let go");
    }

    #[test]
    fn a_stream_a_playhead_follows_is_left_to_its_tick() {
        use std::time::Duration;

        let mut transport = Transport::new();
        transport.open(AudioHost::Software);
        let mut stream = Stream::new(Micros(0), Micros(1_000_000), 0);
        let ticked = stream.began + Duration::from_secs(5);
        stream.ticked = Some(ticked);
        transport.stream = Some(stream);
        // Long past its end by the wall, as a looped play is: it is left
        // alone, and looked at again when the playhead would have left it.
        let soon = Duration::from_millis(20);
        assert_eq!(transport.settle_at(ticked + soon), Some(UNTENDED - soon));
        assert!(transport.is_streaming());
        // The playhead stopped following without a pause: now it is ended.
        assert_eq!(transport.settle_at(ticked + UNTENDED), Some(LINGER));
        assert!(!transport.is_streaming());
    }

    /// A window covered or minimised while it plays stops ticking. Nothing
    /// asked it to look again, so the stream and the device stayed for good.
    #[test]
    fn a_window_that_stops_ticking_is_asked_to_look_again_until_the_device_is_let_go() {
        use std::time::Duration;

        let mut transport = Transport::new();
        transport.open(AudioHost::Software);
        // A minute of timeline, covered half a second into it.
        let mut stream = Stream::new(Micros(0), Micros(60_000_000), 0);
        let began = stream.began;
        let covered = began + Duration::from_millis(500);
        stream.ticked = Some(covered);
        transport.stream = Some(stream);
        transport.resting = false;
        transport.quiet = None;
        // The passes that come with the cover fall while it is followed.
        let mut now = covered + Duration::from_millis(100);
        let mut asked = 0;
        while let Some(wait) = transport.settle_at(now) {
            assert!(wait > Duration::ZERO && wait <= LINGER, "{wait:?}");
            asked += 1;
            assert!(asked < 1000, "never let go");
            // The sound goes on for as long as it has something to play.
            let playing = now < began + Duration::from_secs(60);
            assert!(transport.is_streaming() || !playing, "cut short at {now:?}");
            now += wait;
        }
        assert!(!transport.is_streaming(), "the stream is ended");
        assert!(transport.resting && transport.quiet.is_none(), "let go");
        // Unheard on this output, it gets its length and the overrun.
        let whole = Duration::from_secs(60) + OVERRUN + LINGER;
        assert!(now >= began + whole && now < began + whole + LOOK.1 * 2);
    }

    #[test]
    fn play_with_no_stream_gets_one_where_the_output_streams() {
        // Play that ended stops the sound, whatever else.
        for (wrapped, streaming, streams) in [
            (false, false, false),
            (false, true, true),
            (true, true, true),
            (false, false, true),
        ] {
            assert_eq!(sound_for(false, wrapped, streaming, streams), Sound::Stop);
        }
        assert_eq!(sound_for(true, false, true, true), Sound::Follow);
        assert_eq!(sound_for(true, true, true, true), Sound::Start);
        // The stream was ended while nothing ticked: a tick that finds play
        // still on starts one, at a wrap and between wraps alike.
        assert_eq!(sound_for(true, true, false, true), Sound::Start);
        assert_eq!(sound_for(true, false, false, true), Sound::Start);
        // A host with no stream goes on slice by slice.
        assert_eq!(sound_for(true, false, false, false), Sound::Queue);
        assert_eq!(sound_for(true, true, false, false), Sound::Queue);
    }

    /// As the last, through a tick: the software output has no stream, so
    /// play on it stays on slices and is never asked for one.
    #[test]
    fn an_output_with_no_stream_plays_on_slices_after_its_stream_would_have_ended() {
        let session = color_session(1_000_000, 1_000_000);
        let readers = ReaderFactory::default();
        let mut transport = Transport::new();
        transport.open(AudioHost::Software);
        let end = Micros(1_000_000);
        transport.start(program(&session, &readers), Micros(0), end);
        assert!(!transport.is_streaming() && !transport.unstreamed);
        let ticked = transport.tick(program(&session, &readers), Micros(0), 16_000, end, true);
        assert!(ticked.playing && !transport.is_streaming());
        assert!(!transport.unstreamed && !transport.resting);
    }

    /// The real thing: a short stream nobody ticks, on the Mac's device.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "needs an audio output device"]
    fn a_macs_device_is_let_go_after_a_sample_nobody_ticks() {
        use std::time::{Duration, Instant};

        let session = color_session(500_000, 500_000);
        let readers = ReaderFactory::default();
        let mut transport = Transport::new();
        transport.open(AudioHost::current());
        transport.start(program(&session, &readers), Micros(0), Micros(500_000));
        assert!(transport.is_streaming());
        let began = Instant::now();
        // As the window does: look again when asked to.
        while transport.is_streaming() {
            let wait = transport
                .settle()
                .expect("a stream nobody ticks is watched");
            // Well before the wall alone would end it unheard.
            assert!(began.elapsed() < Duration::from_millis(1500), "never ended");
            std::thread::sleep(wait.min(Duration::from_millis(50)));
        }
        assert!(
            began.elapsed() >= Duration::from_millis(400),
            "ended before it was heard: {:?}",
            began.elapsed()
        );
        assert!(transport.settle().is_some(), "the device lingers");
        assert_eq!(transport.settle_at(Instant::now() + LINGER), None);
        let sink = transport.output().sink().expect("sink");
        sink.append(&[0_u8; 48_000]);
        let before = transport.output().clock().expect("clock").played;
        std::thread::sleep(Duration::from_millis(300));
        let taken = transport.output().clock().expect("clock").played - before;
        assert_eq!(taken, 0, "the device still runs after the sample");
    }

    /// Play in a window that is then covered: the device is let go once the
    /// cut has been heard, and looped play has a stream again on return.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "needs an audio output device"]
    fn a_macs_play_in_a_covered_window_lets_the_device_go_and_streams_again_on_return() {
        use std::time::{Duration, Instant};

        let taken = |transport: &Transport| {
            let sink = transport.output().sink().expect("sink");
            sink.append(&[0_u8; 48_000]);
            let before = transport.output().clock().expect("clock").played;
            std::thread::sleep(Duration::from_millis(300));
            transport.output().clock().expect("clock").played - before
        };
        let session = color_session(2_000_000, 2_000_000);
        let readers = ReaderFactory::default();
        let program = program(&session, &readers);
        let end = Micros(2_000_000);
        for looping in [true, false] {
            let mut transport = Transport::new();
            transport.open(AudioHost::current());
            transport.start(program, Micros(0), end);
            assert!(transport.is_streaming());
            // Shown for half a second: a tick a frame.
            let mut playhead = Micros(0);
            let mut last = Instant::now();
            let shown = Instant::now();
            while shown.elapsed() < Duration::from_millis(500) {
                std::thread::sleep(Duration::from_millis(16));
                let elapsed = i64::try_from(last.elapsed().as_micros()).unwrap();
                last = Instant::now();
                playhead = transport
                    .tick(program, playhead, elapsed, end, looping)
                    .playhead;
                transport.settle();
            }
            assert!(transport.is_streaming());
            // Covered: no tick, and a pass only when the last one asked.
            let covered = Instant::now();
            let mut ended = None;
            while let Some(wait) = transport.settle() {
                if ended.is_none() && !transport.is_streaming() {
                    ended = Some(covered.elapsed());
                }
                assert!(covered.elapsed() < Duration::from_secs(12), "never let go");
                std::thread::sleep(wait);
            }
            let ended = ended.expect("the stream was ended before the device went");
            assert!(
                ended >= Duration::from_millis(1300),
                "cut short of the cut's end: {ended:?}"
            );
            assert!(!transport.is_streaming());
            assert_eq!(taken(&transport), 0, "the device still runs");
            // Shown again: the whole gap comes with the first tick.
            let elapsed = i64::try_from(last.elapsed().as_micros()).unwrap();
            let ticked = transport.tick(program, playhead, elapsed, end, looping);
            assert_eq!(ticked.playing, looping);
            if !looping {
                assert!(!transport.is_streaming());
                continue;
            }
            assert!(transport.is_streaming(), "looped play has no stream");
            playhead = ticked.playhead;
            let mut last = Instant::now();
            let mut streamed = 0;
            let mut frames = 0;
            let back = Instant::now();
            // Long enough to go round the end again.
            while back.elapsed() < Duration::from_millis(2500) {
                std::thread::sleep(Duration::from_millis(16));
                let elapsed = i64::try_from(last.elapsed().as_micros()).unwrap();
                last = Instant::now();
                playhead = transport
                    .tick(program, playhead, elapsed, end, true)
                    .playhead;
                frames += 1;
                streamed += usize::from(transport.is_streaming());
            }
            assert_eq!(streamed, frames, "frames that played on a slice");
            assert!(transport.heard_frames().is_some_and(|heard| heard > 0));
            transport.silence();
        }
    }

    /// A Mac with Cutlass open and idle never went to sleep.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "needs an audio output device"]
    fn a_macs_device_runs_only_around_a_sound() {
        use std::time::{Duration, Instant};

        let taken = |transport: &Transport| {
            let sink = transport.output().sink().expect("sink");
            sink.append(&[0_u8; 48_000]);
            let before = transport.output().clock().expect("clock").played;
            std::thread::sleep(Duration::from_millis(300));
            transport.output().clock().expect("clock").played - before
        };
        let late = || Instant::now() + LINGER;
        let session = color_session(2_000_000, 2_000_000);
        let readers = ReaderFactory::default();
        let program = program(&session, &readers);
        let mut transport = Transport::new();
        transport.open(AudioHost::current());
        transport.settle_at(late());
        assert_eq!(taken(&transport), 0, "opened, nothing played yet");
        for _ in 0..2 {
            transport.start(program, Micros(0), Micros(2_000_000));
            assert!(transport.is_streaming());
            // A playhead follows it, as in timeline play.
            transport.tick(program, Micros(0), 1, Micros(2_000_000), false);
            assert!(transport.settle().is_some_and(|wait| wait <= UNTENDED));
            assert!(transport.is_streaming());
            assert!(taken(&transport) > 0, "play goes on");
            transport.silence();
            assert!(taken(&transport) > 0, "a pause keeps it for the next play");
            transport.settle_at(late());
            assert_eq!(taken(&transport), 0, "paused a while");
            transport.queue(program, Micros(0), 480);
            assert!(taken(&transport) > 0, "a scrub is heard");
            transport.settle_at(late());
            assert_eq!(taken(&transport), 0, "scrubbed a while ago");
        }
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

    /// A slider held while playing is an edit a frame: each restarted the
    /// stream, and the playhead stood still until the pointer was let go.
    #[test]
    #[ignore = "needs an audio output device"]
    fn an_edit_every_tick_does_not_hold_the_playhead() {
        let mut session = color_session(9_000_000, 9_000_000);
        let readers = ReaderFactory::default();
        let end = Micros(9_000_000);
        let clip = session.draft().tracks[0].segments[0].id.clone();
        // A step of an opacity slider, then of a volume one.
        for heard in [false, true] {
            let mut transport = Transport::new();
            transport.open(AudioHost::current());
            if transport.output().clock().is_none() {
                return;
            }
            transport.start(program(&session, &readers), Micros(0), end);
            let mut playhead = Micros(0);
            let mut last = std::time::Instant::now();
            for step in 0..60 {
                std::thread::sleep(std::time::Duration::from_micros(16_667));
                let level = 0.2 + f64::from(step) / 100.0;
                let segment_id = clip.clone();
                let edit = if heard {
                    cutlass_session::Request::SetVolume {
                        segment_id,
                        volume: level,
                    }
                } else {
                    cutlass_session::Request::SetOpacity {
                        segment_id,
                        opacity: level,
                    }
                };
                let revision = session.revision();
                session.apply(revision, &[edit]).expect("edit");
                assert_ne!(session.revision(), revision);
                let now = std::time::Instant::now();
                let elapsed = i64::try_from(now.duration_since(last).as_micros()).unwrap_or(0);
                last = now;
                playhead = transport
                    .tick(program(&session, &readers), playhead, elapsed, end, false)
                    .playhead;
                assert_eq!(transport.mix_revision(), Some(session.revision()));
            }
            assert!(playhead.0 > 500_000, "heard {heard}: {}", playhead.0);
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
