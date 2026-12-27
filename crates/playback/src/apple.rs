//! Preview audio.
//!
//! The device plays a held stream: Core Audio on Apple, WASAPI on Windows,
//! AAudio on Android, and the default ALSA device on Linux (PipeWire or
//! PulseAudio on most desktops), each through `cutlass-audio-stream`. A scrub
//! replaces it with one interleaved stereo slice; while playing, the mixer
//! thread appends to it through an [`AudioSink`], and the frames played are
//! the [`StreamClock`]. A host whose device does not open stays silent, and
//! pictures still play.
//!
//! [`copy_pipeline_sample`](crate::Player::copy_pipeline_sample) still copies
//! the sample the caller passes. The queued mix is a separate buffer.

use std::fmt;

use crate::playhead::PlayheadError;

/// Preview sample rate, in hertz.
pub const RATE: u32 = 48_000;

/// Interleaved stereo.
pub(crate) const CHANNELS: u16 = 2;

/// One stereo `f32` frame.
pub(crate) const FRAME_BYTES: usize = (CHANNELS as usize) * size_of::<f32>();

/// Largest slice the callback will look at. A longer slice is refused
/// before any of it is copied.
pub const MAX_SLICE_BYTES: usize = 64 * 1024;

/// Why the preview is not writing samples to a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioGap {
    /// This host has no output device, or the device did not open.
    NoDevice,
}

impl fmt::Display for AudioGap {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoDevice => formatter.write_str("the audio output device is missing"),
        }
    }
}

impl std::error::Error for AudioGap {}

/// Which output the caller asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioHost {
    /// A buffer in this process. No OS device is opened.
    Software,
    /// Core Audio queue.
    Apple,
    /// WASAPI shared-mode output.
    Windows,
    /// AAudio shared-mode output.
    Android,
    /// The default ALSA output.
    Linux,
    /// An operating system this build does not open.
    Unnamed,
}

impl AudioHost {
    #[must_use]
    pub fn current() -> Self {
        #[cfg(target_vendor = "apple")]
        {
            Self::Apple
        }
        #[cfg(target_os = "windows")]
        {
            Self::Windows
        }
        #[cfg(target_os = "android")]
        {
            Self::Android
        }
        #[cfg(target_os = "linux")]
        {
            Self::Linux
        }
        #[cfg(not(any(
            target_vendor = "apple",
            target_os = "windows",
            target_os = "android",
            target_os = "linux",
        )))]
        {
            Self::Unnamed
        }
    }
}

/// One sample landed in the buffer, or the output is silent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyOutcome {
    /// The first pipeline sample was copied. A longer slice kept the rest.
    Copied(usize),
    /// No device received the sample.
    Silent(AudioGap),
}

/// The bytes the callback last copied, and the live device when one is open.
struct SampleBuffer {
    copied: Vec<u8>,
    queued: Vec<u8>,
    #[cfg(target_vendor = "apple")]
    live: Option<cutlass_platform_apple::OutputQueue>,
    #[cfg(target_os = "windows")]
    live: Option<cutlass_platform_windows::OutputQueue>,
    #[cfg(target_os = "android")]
    live: Option<cutlass_platform_android::OutputQueue>,
    #[cfg(target_os = "linux")]
    live: Option<cutlass_platform_linux::OutputQueue>,
    /// A stream a test pulls from as a device would.
    #[cfg(test)]
    held: Option<std::sync::Arc<cutlass_audio_stream::Stream>>,
    /// Stands in for a device that closed its stream: where its clock stopped.
    #[cfg(test)]
    lost: Option<Option<StreamClock>>,
}

impl SampleBuffer {
    fn software() -> Self {
        Self {
            copied: Vec::new(),
            queued: Vec::new(),
            #[cfg(target_vendor = "apple")]
            live: None,
            #[cfg(target_os = "windows")]
            live: None,
            #[cfg(target_os = "android")]
            live: None,
            #[cfg(target_os = "linux")]
            live: None,
            #[cfg(test)]
            held: None,
            #[cfg(test)]
            lost: None,
        }
    }

    #[cfg(target_os = "linux")]
    fn alsa(queue: cutlass_platform_linux::OutputQueue) -> Self {
        Self {
            live: Some(queue),
            ..Self::software()
        }
    }

    #[cfg(target_vendor = "apple")]
    fn core_audio(queue: cutlass_platform_apple::OutputQueue) -> Self {
        Self {
            live: Some(queue),
            ..Self::software()
        }
    }

    #[cfg(target_os = "windows")]
    fn wasapi(queue: cutlass_platform_windows::OutputQueue) -> Self {
        Self {
            live: Some(queue),
            ..Self::software()
        }
    }

    #[cfg(target_os = "android")]
    fn aaudio(queue: cutlass_platform_android::OutputQueue) -> Self {
        Self {
            live: Some(queue),
            ..Self::software()
        }
    }

    fn copy_one(&mut self, sample: &[u8], buffer: &mut [u8]) -> Result<usize, PlayheadError> {
        let mut one = [0_u8; FRAME_BYTES];
        let copied = copy_one_sample(sample, FRAME_BYTES, &mut one)?;
        if buffer.len() < copied {
            return Err(PlayheadError::Truncated);
        }
        self.store_live(&one[..copied])?;
        buffer[..copied].copy_from_slice(&one[..copied]);
        self.copied = one[..copied].to_vec();
        Ok(copied)
    }

    fn set_slice(&mut self, sample: &[u8]) {
        if sample.len() > MAX_SLICE_BYTES
            || (!sample.is_empty() && !sample.len().is_multiple_of(FRAME_BYTES))
        {
            return;
        }
        self.queued = sample.to_vec();
        let _ = self.store_live(sample);
    }

    fn queued(&self) -> &[u8] {
        &self.queued
    }

    fn store_live(&self, sample: &[u8]) -> Result<(), PlayheadError> {
        #[cfg(target_vendor = "apple")]
        if let Some(queue) = &self.live {
            return queue.set_sample(sample).map_err(map_queue_error);
        }
        #[cfg(target_os = "windows")]
        if let Some(queue) = &self.live {
            return queue.set_sample(sample).map_err(map_windows);
        }
        #[cfg(target_os = "android")]
        if let Some(queue) = &self.live {
            return queue.set_sample(sample).map_err(map_android);
        }
        #[cfg(target_os = "linux")]
        if let Some(queue) = &self.live {
            return queue.set_sample(sample).map_err(map_linux);
        }
        let _ = (self, sample);
        Ok(())
    }

    fn sink(&self) -> Option<AudioSink> {
        #[cfg(test)]
        if let Some(held) = &self.held {
            return Some(AudioSink {
                to: SinkTo::Held(std::sync::Arc::clone(held)),
            });
        }
        #[cfg(any(
            target_vendor = "apple",
            target_os = "android",
            target_os = "windows",
            target_os = "linux"
        ))]
        if let Some(queue) = &self.live {
            return Some(AudioSink {
                to: SinkTo::Device(queue.sink()),
            });
        }
        let _ = self;
        None
    }

    fn clock(&self) -> Option<StreamClock> {
        #[cfg(test)]
        if let Some(stopped) = self.lost {
            return stopped;
        }
        #[cfg(test)]
        if let Some(held) = &self.held {
            return Some(StreamClock {
                played: held.played_frames().0,
                since: None,
                buffer: 0,
                buffered: held.buffered_frames(),
                latency: 0,
            });
        }
        #[cfg(any(
            target_vendor = "apple",
            target_os = "android",
            target_os = "windows",
            target_os = "linux"
        ))]
        if let Some(queue) = &self.live {
            let (played, moved) = queue.played_frames();
            return Some(StreamClock {
                played,
                since: moved.map(|moved| moved.elapsed()),
                buffer: queue.buffer_frames(),
                buffered: queue.buffered_frames(),
                latency: queue.latency_frames(),
            });
        }
        let _ = self;
        None
    }

    /// Start the device again. False when it would not start, or was
    /// unplugged.
    fn resume(&mut self) -> bool {
        #[cfg(target_vendor = "apple")]
        if let Some(queue) = &mut self.live {
            return queue.resume().is_ok();
        }
        #[cfg(any(target_os = "android", target_os = "windows", target_os = "linux"))]
        if let Some(queue) = &self.live {
            return queue.resume().is_ok();
        }
        let _ = self;
        true
    }

    /// Whether the device closed the stream under us. Only AAudio says so,
    /// when the sound moves to another output.
    fn lost(&self) -> bool {
        #[cfg(test)]
        if self.lost.is_some() {
            return true;
        }
        #[cfg(target_os = "android")]
        if let Some(queue) = &self.live {
            return queue.lost();
        }
        let _ = self;
        false
    }

    /// Let the device sleep while nothing plays. Only a phone does so at
    /// once: a desktop output runs on, a Mac's until [`Self::sleep`].
    fn rest(&mut self) {
        #[cfg(target_os = "ios")]
        if let Some(queue) = &mut self.live {
            queue.rest();
        }
        #[cfg(target_os = "android")]
        if let Some(queue) = &self.live {
            queue.pause();
        }
        let _ = self;
    }

    /// Let a Mac's device go after a while of quiet. A queue that runs
    /// keeps the Mac from sleeping, silent or not.
    fn sleep(&mut self) {
        #[cfg(target_os = "macos")]
        if let Some(queue) = &mut self.live {
            queue.rest();
        }
        let _ = self;
    }

    fn clear_stream(&mut self) {
        self.queued.clear();
        #[cfg(test)]
        if let Some(held) = &self.held {
            held.clear();
            return;
        }
        #[cfg(any(
            target_vendor = "apple",
            target_os = "android",
            target_os = "windows",
            target_os = "linux"
        ))]
        if let Some(queue) = &self.live {
            queue.clear();
            return;
        }
        let _ = self.store_live(&[]);
    }
}

/// Appends to a live stream from another thread, such as the mixer.
#[derive(Clone)]
pub struct AudioSink {
    to: SinkTo,
}

/// Where a sink's samples go. A host with no stream has none.
#[derive(Clone)]
enum SinkTo {
    #[cfg(target_vendor = "apple")]
    Device(cutlass_platform_apple::StreamSink),
    #[cfg(target_os = "android")]
    Device(cutlass_platform_android::StreamSink),
    #[cfg(target_os = "windows")]
    Device(cutlass_platform_windows::StreamSink),
    #[cfg(target_os = "linux")]
    Device(cutlass_platform_linux::StreamSink),
    /// The stream a test pulls from.
    #[cfg(test)]
    Held(std::sync::Arc<cutlass_audio_stream::Stream>),
}

impl AudioSink {
    /// Play `sample` after what is already streamed.
    pub fn append(&self, sample: &[u8]) {
        let _ = sample;
        match self.to {
            #[cfg(any(
                target_vendor = "apple",
                target_os = "android",
                target_os = "windows",
                target_os = "linux"
            ))]
            SinkTo::Device(ref device) => {
                let _ = device.append(sample);
            }
            #[cfg(test)]
            SinkTo::Held(ref held) => {
                let _ = held.append(sample);
            }
        }
    }

    /// Frames streamed that the device has not taken.
    #[must_use]
    pub fn buffered(&self) -> usize {
        match self.to {
            #[cfg(any(
                target_vendor = "apple",
                target_os = "android",
                target_os = "windows",
                target_os = "linux"
            ))]
            SinkTo::Device(ref device) => device.buffered_frames(),
            #[cfg(test)]
            SinkTo::Held(ref held) => held.buffered_frames(),
        }
    }

    /// Drop everything streamed and not yet played.
    pub fn clear(&self) {
        match self.to {
            #[cfg(any(
                target_vendor = "apple",
                target_os = "android",
                target_os = "windows",
                target_os = "linux"
            ))]
            SinkTo::Device(ref device) => device.clear(),
            #[cfg(test)]
            SinkTo::Held(ref held) => held.clear(),
        }
    }
}

/// Where a live stream is, in frames at the preview rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamClock {
    /// Frames handed to the device since it opened.
    pub played: u64,
    /// Time since `played` last moved.
    pub since: Option<std::time::Duration>,
    /// Frames the device takes at once.
    pub buffer: u64,
    /// Frames queued that the device has not taken.
    pub buffered: usize,
    /// Frames the device holds in its own buffers before they are heard.
    pub latency: u64,
}

impl StreamClock {
    /// Frames heard by now. The device takes whole buffers, so between two
    /// takes the count moves on by elapsed time, never past one buffer.
    #[must_use]
    pub fn heard(&self) -> u64 {
        let between = self.since.map_or(0, |since| {
            let frames = since.as_secs_f64() * f64::from(RATE);
            if frames.is_finite() && frames > 0.0 {
                (frames as u64).min(self.buffer)
            } else {
                0
            }
        });
        self.played
            .saturating_add(between)
            .saturating_sub(self.latency)
    }
}

enum OutputKind {
    /// Copies one pipeline sample into a buffer. Tests use this with no OS device.
    Buffer(SampleBuffer),
    /// Pictures still play. Samples are not written anywhere.
    Silent(AudioGap),
}

/// The preview's audio output.
pub struct AudioOutput {
    kind: OutputKind,
}

impl AudioOutput {
    /// An output that streams into `held`, for a test to pull from.
    #[cfg(test)]
    pub(crate) fn held(held: std::sync::Arc<cutlass_audio_stream::Stream>) -> Self {
        Self {
            kind: OutputKind::Buffer(SampleBuffer {
                held: Some(held),
                ..SampleBuffer::software()
            }),
        }
    }

    #[must_use]
    pub(crate) fn software() -> Self {
        Self {
            kind: OutputKind::Buffer(SampleBuffer::software()),
        }
    }

    /// Open the output for `host`. A device that does not open is
    /// silence, not an error.
    #[must_use]
    pub fn open(host: AudioHost) -> Self {
        match host {
            AudioHost::Software => Self::software(),
            AudioHost::Linux => open_linux(),
            AudioHost::Apple => open_apple(),
            AudioHost::Windows => open_windows(),
            AudioHost::Android => open_android(),
            AudioHost::Unnamed => Self {
                kind: OutputKind::Silent(AudioGap::NoDevice),
            },
        }
    }

    pub(crate) fn copy_one(
        &mut self,
        sample: &[u8],
        buffer: &mut [u8],
    ) -> Result<CopyOutcome, PlayheadError> {
        match &mut self.kind {
            OutputKind::Silent(gap) => Ok(CopyOutcome::Silent(*gap)),
            OutputKind::Buffer(queue) => queue.copy_one(sample, buffer).map(CopyOutcome::Copied),
        }
    }

    /// A handle another thread can stream through, or `None` on a host with
    /// no device stream.
    #[must_use]
    pub fn sink(&self) -> Option<AudioSink> {
        match &self.kind {
            OutputKind::Buffer(queue) => queue.sink(),
            OutputKind::Silent(_) => None,
        }
    }

    /// The live stream's clock, or `None` on a host with no device stream.
    /// A caller without a clock follows the wall clock.
    #[must_use]
    pub fn clock(&self) -> Option<StreamClock> {
        match &self.kind {
            OutputKind::Buffer(queue) => queue.clock(),
            OutputKind::Silent(_) => None,
        }
    }

    /// Make sure the device for `host` is playing before a stream starts:
    /// a stopped device is started again, and one that will not start, or
    /// never opened, is opened anew. True when the output was replaced, so
    /// anything holding the old one must let it go.
    pub fn wake(&mut self, host: AudioHost) -> bool {
        let reopen = match &mut self.kind {
            OutputKind::Buffer(queue) => queue.lost() || !queue.resume(),
            OutputKind::Silent(AudioGap::NoDevice) => {
                matches!(
                    host,
                    AudioHost::Apple | AudioHost::Windows | AudioHost::Android | AudioHost::Linux
                )
            }
        };
        if reopen {
            *self = Self::open(host);
            // An iPhone's output opens resting.
            if let OutputKind::Buffer(queue) = &mut self.kind {
                queue.resume();
            }
        }
        reopen
    }

    /// Whether the device closed its stream, so nothing sent is heard until
    /// the next [`Self::wake`] opens it anew.
    #[must_use]
    pub fn lost(&self) -> bool {
        match &self.kind {
            OutputKind::Buffer(queue) => queue.lost(),
            OutputKind::Silent(_) => false,
        }
    }

    /// Lose the device, as when the headphones it played on are unplugged.
    #[cfg(test)]
    pub(crate) fn lose(&mut self) {
        if let OutputKind::Buffer(queue) = &mut self.kind {
            queue.lost = Some(queue.clock());
        }
    }

    /// Let the device sleep until the next [`Self::wake`], on a phone.
    /// Elsewhere the device keeps running, so the next sound starts at once.
    pub fn rest(&mut self) {
        if let OutputKind::Buffer(queue) = &mut self.kind {
            queue.rest();
        }
    }

    /// Let the device go until the next [`Self::wake`], once nothing has
    /// sounded for a while. A Mac's does; Windows and Linux keep theirs.
    pub(crate) fn sleep(&mut self) {
        if let OutputKind::Buffer(queue) = &mut self.kind {
            queue.sleep();
        }
    }

    /// Drop everything streamed and not yet played.
    pub fn clear_stream(&mut self) {
        if let OutputKind::Buffer(queue) = &mut self.kind {
            queue.clear_stream();
        }
    }

    /// Replace the slice the callback walks. An empty slice is silence.
    /// A silent host keeps the previous gap and stores nothing.
    pub fn queue(&mut self, sample: &[u8]) {
        if let OutputKind::Buffer(queue) = &mut self.kind {
            queue.set_slice(sample);
        }
    }

    /// The slice [`Self::queue`] stored. Empty when this host is silent.
    #[must_use]
    pub fn queued(&self) -> &[u8] {
        match &self.kind {
            OutputKind::Buffer(queue) => queue.queued(),
            OutputKind::Silent(_) => &[],
        }
    }

    #[must_use]
    pub fn gap(&self) -> Option<AudioGap> {
        match self.kind {
            OutputKind::Silent(gap) => Some(gap),
            OutputKind::Buffer(_) => None,
        }
    }
}

fn open_apple() -> AudioOutput {
    #[cfg(target_vendor = "apple")]
    {
        // An iPhone's device waits for the first sound: a queue that starts
        // stops the music another app plays.
        #[cfg(target_os = "ios")]
        let queue = cutlass_platform_apple::OutputQueue::open_resting(RATE, CHANNELS);
        #[cfg(not(target_os = "ios"))]
        let queue = cutlass_platform_apple::OutputQueue::open(RATE, CHANNELS);
        match queue {
            Ok(queue) => AudioOutput {
                kind: OutputKind::Buffer(SampleBuffer::core_audio(queue)),
            },
            Err(_) => AudioOutput {
                kind: OutputKind::Silent(AudioGap::NoDevice),
            },
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        AudioOutput {
            kind: OutputKind::Silent(AudioGap::NoDevice),
        }
    }
}

fn open_windows() -> AudioOutput {
    #[cfg(target_os = "windows")]
    {
        match cutlass_platform_windows::OutputQueue::open(RATE, CHANNELS) {
            Ok(queue) => AudioOutput {
                kind: OutputKind::Buffer(SampleBuffer::wasapi(queue)),
            },
            Err(_) => AudioOutput {
                kind: OutputKind::Silent(AudioGap::NoDevice),
            },
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        AudioOutput {
            kind: OutputKind::Silent(AudioGap::NoDevice),
        }
    }
}

fn open_android() -> AudioOutput {
    #[cfg(target_os = "android")]
    {
        match cutlass_platform_android::OutputQueue::open(RATE, CHANNELS) {
            Ok(queue) => AudioOutput {
                kind: OutputKind::Buffer(SampleBuffer::aaudio(queue)),
            },
            Err(_) => AudioOutput {
                kind: OutputKind::Silent(AudioGap::NoDevice),
            },
        }
    }
    #[cfg(not(target_os = "android"))]
    {
        AudioOutput {
            kind: OutputKind::Silent(AudioGap::NoDevice),
        }
    }
}

fn open_linux() -> AudioOutput {
    #[cfg(target_os = "linux")]
    {
        match cutlass_platform_linux::OutputQueue::open(RATE, CHANNELS) {
            Ok(queue) => AudioOutput {
                kind: OutputKind::Buffer(SampleBuffer::alsa(queue)),
            },
            Err(_) => AudioOutput {
                kind: OutputKind::Silent(AudioGap::NoDevice),
            },
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        AudioOutput {
            kind: OutputKind::Silent(AudioGap::NoDevice),
        }
    }
}

#[cfg(target_vendor = "apple")]
fn map_queue_error(error: cutlass_platform_apple::QueueError) -> PlayheadError {
    match error {
        cutlass_platform_apple::QueueError::Truncated => PlayheadError::Truncated,
        cutlass_platform_apple::QueueError::Hostile => PlayheadError::Hostile,
        cutlass_platform_apple::QueueError::NoDevice
        | cutlass_platform_apple::QueueError::Format => PlayheadError::Hostile,
    }
}

#[cfg(target_os = "windows")]
fn map_windows(error: cutlass_platform_windows::QueueError) -> PlayheadError {
    match error {
        cutlass_platform_windows::QueueError::Truncated => PlayheadError::Truncated,
        cutlass_platform_windows::QueueError::Hostile => PlayheadError::Hostile,
        cutlass_platform_windows::QueueError::NoDevice
        | cutlass_platform_windows::QueueError::Format => PlayheadError::Hostile,
    }
}

#[cfg(target_os = "android")]
fn map_android(error: cutlass_platform_android::QueueError) -> PlayheadError {
    match error {
        cutlass_platform_android::QueueError::Truncated => PlayheadError::Truncated,
        cutlass_platform_android::QueueError::Hostile => PlayheadError::Hostile,
        cutlass_platform_android::QueueError::NoDevice
        | cutlass_platform_android::QueueError::Format => PlayheadError::Hostile,
    }
}

#[cfg(target_os = "linux")]
fn map_linux(error: cutlass_platform_linux::QueueError) -> PlayheadError {
    match error {
        cutlass_platform_linux::QueueError::Truncated => PlayheadError::Truncated,
        cutlass_platform_linux::QueueError::Hostile
        | cutlass_platform_linux::QueueError::NoDevice
        | cutlass_platform_linux::QueueError::Format => PlayheadError::Hostile,
    }
}

/// Copy the first pipeline sample into `buffer`.
///
/// An empty slice is one silent sample, so a missing mix does not stall the
/// clock. A short non-empty slice, or a buffer shorter than one sample, is
/// truncated. A slice past [`MAX_SLICE_BYTES`] is hostile and is not copied.
pub fn copy_one_sample(
    sample: &[u8],
    frame_bytes: usize,
    buffer: &mut [u8],
) -> Result<usize, PlayheadError> {
    if frame_bytes == 0 || frame_bytes > FRAME_BYTES {
        return Err(PlayheadError::Hostile);
    }
    if sample.len() > MAX_SLICE_BYTES {
        return Err(PlayheadError::Hostile);
    }
    if buffer.len() < frame_bytes {
        return Err(PlayheadError::Truncated);
    }
    if !sample.is_empty()
        && (sample.len() < frame_bytes || !sample.len().is_multiple_of(frame_bytes))
    {
        return Err(PlayheadError::Truncated);
    }
    if sample.is_empty() {
        buffer[..frame_bytes].fill(0);
    } else {
        buffer[..frame_bytes].copy_from_slice(&sample[..frame_bytes]);
    }
    Ok(frame_bytes)
}

#[cfg(test)]
mod tests {
    use cutlass_model::Micros;
    use cutlass_renderer_software::SoftwareDevice;

    use super::*;
    use crate::color_session;
    use crate::playhead::Player;

    const COLOR: [u8; 4] = [0x33, 0x66, 0x99, 0xFF];

    #[test]
    fn heard_frames_move_with_time_but_never_past_one_buffer() {
        let clock = |since_ms: u64| StreamClock {
            played: 10_000,
            since: Some(std::time::Duration::from_millis(since_ms)),
            buffer: 512,
            buffered: 0,
            latency: 1_536,
        };
        assert_eq!(clock(0).heard(), 10_000 - 1_536);
        assert_eq!(clock(5).heard(), 10_000 + 240 - 1_536);
        assert_eq!(clock(50).heard(), 10_000 + 512 - 1_536);
    }

    #[test]
    fn the_callback_copies_one_pipeline_sample() {
        let mut player = Player::new();
        let mut buffer = [0_u8; 32];
        let sample = [1_u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let outcome = player
            .copy_pipeline_sample(&sample, &mut buffer)
            .expect("copy");
        assert_eq!(outcome, CopyOutcome::Copied(FRAME_BYTES));
        assert_eq!(&buffer[..FRAME_BYTES], &sample[..FRAME_BYTES]);
        assert_eq!(&buffer[FRAME_BYTES..], &[0_u8; 24]);
        assert_eq!(player.audio_time(), Micros(1_000_000 / i64::from(RATE)));
    }

    #[test]
    fn an_empty_slice_is_one_silent_sample() {
        let mut player = Player::new();
        let mut buffer = [9_u8; 16];
        let outcome = player
            .copy_pipeline_sample(&[], &mut buffer)
            .expect("silence");
        assert_eq!(outcome, CopyOutcome::Copied(FRAME_BYTES));
        assert_eq!(&buffer[..FRAME_BYTES], &[0_u8; FRAME_BYTES]);
        assert_eq!(&buffer[FRAME_BYTES..], &[9_u8; 8]);
        assert_eq!(player.audio_time(), Micros(20));
    }

    #[test]
    fn a_truncated_or_hostile_sample_is_an_error() {
        let mut player = Player::new();
        let mut buffer = [0_u8; 16];
        let error = player
            .copy_pipeline_sample(&[1, 2, 3], &mut buffer)
            .expect_err("short");
        assert_eq!(error, PlayheadError::Truncated);
        assert_eq!(buffer, [0_u8; 16]);
        assert_eq!(player.audio_time(), Micros(0));

        let mut tiny = [0_u8; 4];
        let error = player
            .copy_pipeline_sample(&[1, 2, 3, 4, 5, 6, 7, 8], &mut tiny)
            .expect_err("buffer");
        assert_eq!(error, PlayheadError::Truncated);
        assert_eq!(tiny, [0_u8; 4]);

        let hostile = vec![0_u8; MAX_SLICE_BYTES + 1];
        let error = player
            .copy_pipeline_sample(&hostile, &mut buffer)
            .expect_err("hostile");
        assert_eq!(error, PlayheadError::Hostile);
        assert_eq!(player.audio_time(), Micros(0));
        assert_eq!(buffer, [0_u8; 16]);
    }

    #[test]
    fn a_host_with_no_device_stays_silent_and_pictures_still_play() {
        let session = color_session(1_000_000, 1_000_000);
        let mut player = Player::new();
        player.open_output(AudioHost::Unnamed);
        assert_eq!(player.output().gap(), Some(AudioGap::NoDevice));
        assert!(AudioGap::NoDevice.to_string().contains("missing"));
        let mut device = SoftwareDevice::new();
        let frame = player
            .seek(&session, &mut device, Micros(10))
            .expect("picture");
        assert_eq!(frame.rgba, COLOR.repeat(2));
        let mut buffer = [9_u8; 8];
        let outcome = player
            .copy_pipeline_sample(&[1, 2, 3, 4, 5, 6, 7, 8], &mut buffer)
            .expect("named");
        assert_eq!(outcome, CopyOutcome::Silent(AudioGap::NoDevice));
        assert_eq!(buffer, [9_u8; 8]);
        assert_eq!(player.audio_time(), Micros(0));
    }

    #[test]
    fn waking_keeps_a_working_output_and_tries_a_missing_device_again() {
        // The software buffer and a host with no device stay as they are.
        let mut software = AudioOutput::software();
        assert!(!software.wake(AudioHost::Software));
        let mut unnamed = AudioOutput::open(AudioHost::Unnamed);
        assert!(!unnamed.wake(AudioHost::Unnamed));
        // A device that never opened is opened again on the next play.
        let mut missing = AudioOutput::open(AudioHost::Unnamed);
        assert!(missing.wake(AudioHost::current()) || AudioHost::current() == AudioHost::Unnamed);
        // A device that is open starts again in place and streams.
        let host = AudioHost::current();
        let mut live = AudioOutput::open(host);
        if host != AudioHost::Unnamed && live.gap().is_none() {
            assert!(!live.wake(host));
            assert!(live.clock().is_some());
            assert!(live.sink().is_some());
        }
    }

    #[test]
    fn a_missing_device_is_a_named_result() {
        let output = AudioOutput::open(AudioHost::Unnamed);
        assert_eq!(output.gap(), Some(AudioGap::NoDevice));
        assert_eq!(
            AudioGap::NoDevice.to_string(),
            "the audio output device is missing"
        );
        #[cfg(not(target_vendor = "apple"))]
        {
            let apple = AudioOutput::open(AudioHost::Apple);
            assert_eq!(apple.gap(), Some(AudioGap::NoDevice));
        }
        #[cfg(not(target_os = "windows"))]
        {
            let mut windows = AudioOutput::open(AudioHost::Windows);
            assert_eq!(windows.gap(), Some(AudioGap::NoDevice));
            windows.queue(&[0_u8; 8]);
            assert!(windows.queued().is_empty());
        }
        #[cfg(not(target_os = "android"))]
        {
            let mut android = AudioOutput::open(AudioHost::Android);
            assert_eq!(android.gap(), Some(AudioGap::NoDevice));
            android.queue(&[0_u8; 8]);
            assert!(android.queued().is_empty());
        }
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    #[ignore = "opens the default Core Audio output"]
    fn opening_core_audio_names_a_queue_or_a_missing_device() {
        let output = AudioOutput::open(AudioHost::Apple);
        assert!(
            output.gap().is_none() || output.gap() == Some(AudioGap::NoDevice),
            "apple open must name the queue or the missing device"
        );
    }

    #[cfg(target_os = "windows")]
    #[test]
    #[ignore = "opens the default WASAPI output"]
    fn opening_wasapi_names_a_queue_or_a_missing_device() {
        let output = AudioOutput::open(AudioHost::Windows);
        assert!(
            output.gap().is_none() || output.gap() == Some(AudioGap::NoDevice),
            "wasapi open must name the queue or the missing device"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "opens the default ALSA output"]
    fn opening_alsa_names_a_queue_or_a_missing_device() {
        let output = AudioOutput::open(AudioHost::Linux);
        assert!(
            output.gap().is_none() || output.gap() == Some(AudioGap::NoDevice),
            "alsa open must name the queue or the missing device"
        );
    }

    #[cfg(target_os = "android")]
    #[test]
    #[ignore = "opens the default AAudio output"]
    fn opening_aaudio_names_a_queue_or_a_missing_device() {
        let output = AudioOutput::open(AudioHost::Android);
        assert!(
            output.gap().is_none() || output.gap() == Some(AudioGap::NoDevice),
            "aaudio open must name the queue or the missing device"
        );
    }

    #[test]
    fn the_current_host_matches_this_process() {
        #[cfg(target_vendor = "apple")]
        assert_eq!(AudioHost::current(), AudioHost::Apple);
        #[cfg(target_os = "windows")]
        assert_eq!(AudioHost::current(), AudioHost::Windows);
        #[cfg(target_os = "android")]
        assert_eq!(AudioHost::current(), AudioHost::Android);
        #[cfg(target_os = "linux")]
        assert_eq!(AudioHost::current(), AudioHost::Linux);
        #[cfg(not(any(
            target_vendor = "apple",
            target_os = "windows",
            target_os = "android",
            target_os = "linux",
        )))]
        assert_eq!(AudioHost::current(), AudioHost::Unnamed);
    }
}
