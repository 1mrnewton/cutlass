//! Shared-mode WASAPI output.
//!
//! One thread owns the COM client. It waits on the buffer event and fills
//! the render buffer from the held [`Stream`]: a scrub's slice, or the
//! mixer's samples appended back to back, so playing sound is one unbroken
//! stream. Past the end of what is held it writes silence. `AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM` lets the engine accept
//! 48 kHz stereo `f32` when the device mix format is different.

#![allow(unsafe_code)]

use std::ffi::c_void;
use std::mem::{size_of_val, transmute};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use cutlass_audio_stream::Stream;

use crate::format::{Guid, WaveFormatExtensible, float_stereo};
use crate::preview::{QueueError, layout};

const CLSCTX_ALL: u32 = 23;
const SHARE_SHARED: u32 = 0;
const STREAM_FLAGS: u32 = 0x0004_0000 | 0x0800_0000 | 0x8000_0000;
const BUFFER_SILENT: u32 = 0x2;
const WAIT_SLICE: u32 = 200;
const WAIT_TIMEOUT: u32 = 0x0000_0102;
/// `REFERENCE_TIME` units, 100 ns, in a second.
const TICKS_PER_SECOND: i64 = 10_000_000;

const CLSID_MM_DEVICE_ENUMERATOR: Guid = Guid {
    data1: 0xBCDE_0395,
    data2: 0xE52F,
    data3: 0x467C,
    data4: [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
};
const IID_IMM_DEVICE_ENUMERATOR: Guid = Guid {
    data1: 0xA956_64D2,
    data2: 0x9614,
    data3: 0x4F35,
    data4: [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
};
const IID_IAUDIO_CLIENT: Guid = Guid {
    data1: 0x1CB9_AD4C,
    data2: 0xDBFA,
    data3: 0x4C32,
    data4: [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2],
};
const IID_IAUDIO_RENDER_CLIENT: Guid = Guid {
    data1: 0xF294_ACFC,
    data2: 0x3146,
    data3: 0x4483,
    data4: [0xA7, 0xBF, 0xAD, 0xDC, 0xA7, 0xC2, 0x60, 0xE2],
};

type Slot = unsafe extern "system" fn();

#[link(name = "ole32")]
unsafe extern "system" {
    fn CoInitializeEx(reserved: *mut c_void, model: u32) -> i32;
    fn CoUninitialize();
    fn CoCreateInstance(
        clsid: *const Guid,
        outer: *mut c_void,
        context: u32,
        iid: *const Guid,
        out: *mut *mut c_void,
    ) -> i32;
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateEventW(attrs: *mut c_void, manual: i32, initial: i32, name: *const u16)
    -> *mut c_void;
    fn SetEvent(handle: *mut c_void) -> i32;
    fn WaitForSingleObject(handle: *mut c_void, millis: u32) -> u32;
    fn CloseHandle(handle: *mut c_void) -> i32;
}

macro_rules! com {
    ($object:expr, $index:expr, fn($($arg:ty),*) -> $ret:ty, $($value:expr),* $(,)?) => {{
        type Method = unsafe extern "system" fn(*mut c_void, $($arg),*) -> $ret;
        let method: Method = transmute(vslot($object, $index));
        method($object, $($value),*)
    }};
}

unsafe fn vslot(object: *mut c_void, index: usize) -> Slot {
    // SAFETY: the caller passes a live COM interface pointer, whose first
    // word points at its vtable, and an `index` inside that vtable.
    unsafe {
        let table = *object.cast::<*const Slot>();
        *table.add(index)
    }
}

struct Shared {
    stream: Stream,
}

/// Appends to a queue's stream from another thread, such as the mixer.
#[derive(Clone)]
pub struct StreamSink {
    shared: Arc<Shared>,
}

impl StreamSink {
    /// Play `sample` after what is held. See [`OutputQueue::append`].
    pub fn append(&self, sample: &[u8]) -> Result<(), QueueError> {
        Ok(self.shared.stream.append(sample)?)
    }

    /// Frames held that the device has not taken.
    #[must_use]
    pub fn buffered_frames(&self) -> usize {
        self.shared.stream.buffered_frames()
    }

    /// Drop every held frame.
    pub fn clear(&self) {
        self.shared.stream.clear();
    }
}

/// How the opened client takes frames, in frames at the stream's rate.
#[derive(Clone, Copy)]
struct Timing {
    /// Frames the engine asks for at each event: its period.
    period: u64,
    /// Frames between the render buffer and the speaker: the whole buffer,
    /// which a fill tops up, and the engine's own latency.
    latency: u64,
}

struct EventHandle(*mut c_void);

// SAFETY: an event handle belongs to the process, not to the thread that
// made it, and SetEvent and WaitForSingleObject may be called on it from any
// thread at once. It is closed only in Drop, when the last owner is gone.
unsafe impl Send for EventHandle {}
// SAFETY: as for Send; `&EventHandle` only signals the event.
unsafe impl Sync for EventHandle {}

impl EventHandle {
    fn create() -> Result<Self, QueueError> {
        // SAFETY: null security attributes and a null name are allowed. The
        // event is auto-reset and starts unsignaled; a null return is checked.
        let handle = unsafe { CreateEventW(ptr::null_mut(), 0, 0, ptr::null()) };
        if handle.is_null() {
            Err(QueueError::NoDevice)
        } else {
            Ok(Self(handle))
        }
    }

    fn signal(&self) {
        // SAFETY: `self.0` is the handle CreateEventW returned, open until
        // Drop.
        unsafe {
            let _ = SetEvent(self.0);
        }
    }
}

impl Drop for EventHandle {
    fn drop(&mut self) {
        if self.0.is_null() {
            return;
        }
        // SAFETY: `self.0` is the non-null handle from CreateEventW. It is
        // closed once here and nulled after.
        unsafe {
            let _ = CloseHandle(self.0);
        }
        self.0 = ptr::null_mut();
    }
}

struct Client {
    enumerator: *mut c_void,
    device: *mut c_void,
    audio: *mut c_void,
    render: *mut c_void,
    buffer_frames: u32,
    started: bool,
    com: bool,
}

impl Client {
    fn open(event: *mut c_void, format: &WaveFormatExtensible) -> Result<Self, ()> {
        // SAFETY: the reserved argument is null. This runs on the render
        // thread, and when it succeeds `com` is set so that Drop, on the
        // same thread, leaves COM again.
        if unsafe { CoInitializeEx(ptr::null_mut(), 0) } < 0 {
            return Err(());
        }
        let mut client = Self {
            enumerator: ptr::null_mut(),
            device: ptr::null_mut(),
            audio: ptr::null_mut(),
            render: ptr::null_mut(),
            buffer_frames: 0,
            started: false,
            com: true,
        };
        if client.bind(event, format).is_err() {
            return Err(());
        }
        Ok(client)
    }

    /// The engine's period and latency, at `rate` hertz. A period the
    /// engine does not report is taken as half the buffer.
    fn timing(&self, rate: u32) -> Timing {
        let buffer = u64::from(self.buffer_frames);
        let period = device_period(self.audio)
            .map(|ticks| ticks_to_frames(ticks, rate))
            .filter(|frames| *frames > 0)
            .unwrap_or(buffer / 2)
            .min(buffer);
        let engine = stream_latency(self.audio).map_or(0, |ticks| ticks_to_frames(ticks, rate));
        Timing {
            period,
            latency: buffer.saturating_add(engine),
        }
    }

    fn bind(&mut self, event: *mut c_void, format: &WaveFormatExtensible) -> Result<(), ()> {
        self.enumerator = enumerator()?;
        self.device = default_render(self.enumerator)?;
        self.audio = activate(self.device)?;
        initialize(self.audio, format)?;
        self.buffer_frames = buffer_frames(self.audio)?;
        set_event(self.audio, event)?;
        self.render = render_client(self.audio)?;
        start(self.audio)?;
        self.started = true;
        Ok(())
    }

    fn pump(&self, event: *mut c_void, shared: &Shared, stop: &AtomicBool) {
        while !stop.load(Ordering::Acquire) {
            // SAFETY: `event` is the handle of the `EventHandle` whose Arc
            // the render thread holds, so it stays open while this runs.
            let waited = unsafe { WaitForSingleObject(event, WAIT_SLICE) };
            if stop.load(Ordering::Acquire) {
                break;
            }
            if waited != 0 && waited != WAIT_TIMEOUT {
                break;
            }
            if self.fill(shared).is_err() {
                break;
            }
        }
    }

    fn fill(&self, shared: &Shared) -> Result<(), ()> {
        let mut padding = 0_u32;
        if invoke(self.audio, 6, &mut padding) < 0 {
            return Err(());
        }
        if padding > self.buffer_frames {
            return Err(());
        }
        let available = self.buffer_frames - padding;
        if available == 0 {
            return Ok(());
        }
        let mut data = ptr::null_mut();
        if render_get(self.render, available, &mut data) < 0 {
            return Err(());
        }
        let stride = shared.stream.frame_bytes();
        let Ok(frames) = usize::try_from(available) else {
            let _ = render_release(self.render, available, BUFFER_SILENT);
            return Err(());
        };
        let Some(bytes) = frames.checked_mul(stride) else {
            let _ = render_release(self.render, available, BUFFER_SILENT);
            return Err(());
        };
        if data.is_null() {
            let _ = render_release(self.render, available, BUFFER_SILENT);
            return Ok(());
        }
        // SAFETY: GetBuffer returned non-null `data` for `available` frames of
        // the format given to Initialize, whose block align is 8. `layout`
        // only lets 48 kHz stereo `f32` through, so `stride` is also 8 and
        // `bytes` is that buffer's length. The buffer is this thread's until
        // ReleaseBuffer below, and `out` is not used after it.
        let out = unsafe { std::slice::from_raw_parts_mut(data, bytes) };
        shared.stream.pull(out);
        if render_release(self.render, available, 0) < 0 {
            Err(())
        } else {
            Ok(())
        }
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        // SAFETY: each pointer is null or holds the one reference `bind`
        // stored, and `release` skips null. Stop (slot 11) runs only after
        // Start succeeded. This is the thread that entered COM in `open`, and
        // it leaves COM after the last release.
        unsafe {
            if self.started && !self.audio.is_null() {
                let _ = invoke_hr(self.audio, 11);
            }
            release(self.render);
            release(self.audio);
            release(self.device);
            release(self.enumerator);
            if self.com {
                CoUninitialize();
            }
        }
        self.render = ptr::null_mut();
        self.audio = ptr::null_mut();
        self.device = ptr::null_mut();
        self.enumerator = ptr::null_mut();
        self.com = false;
        self.started = false;
    }
}

/// A shared-mode WASAPI output. The render thread plays the held stream.
pub struct OutputQueue {
    shared: Arc<Shared>,
    stop: Arc<AtomicBool>,
    event: Arc<EventHandle>,
    thread: Option<JoinHandle<()>>,
    timing: Timing,
}

impl OutputQueue {
    /// Open the default shared-mode output at `rate` hertz and `channels`.
    pub fn open(rate: u32, channels: u16) -> Result<Self, QueueError> {
        let frame = layout(rate, channels)?;
        let format = float_stereo(rate);
        if size_of_format(&format) != 40 {
            return Err(QueueError::Format);
        }
        let shared = Arc::new(Shared {
            stream: Stream::new(frame)?,
        });
        let stop = Arc::new(AtomicBool::new(false));
        let event = Arc::new(EventHandle::create()?);
        let (tx, rx) = mpsc::channel();
        let thread_shared = Arc::clone(&shared);
        let thread_stop = Arc::clone(&stop);
        let thread_event = Arc::clone(&event);
        let spawned = thread::Builder::new()
            .name("cutlass-wasapi".to_owned())
            .spawn(move || {
                let handle = thread_event.0;
                match Client::open(handle, &format) {
                    Ok(client) => {
                        let _ = tx.send(Some(client.timing(rate)));
                        client.pump(handle, &thread_shared, &thread_stop);
                    }
                    Err(()) => {
                        let _ = tx.send(None);
                    }
                }
            });
        let Ok(thread) = spawned else {
            return Err(QueueError::NoDevice);
        };
        match rx.recv() {
            Ok(Some(timing)) => Ok(Self {
                shared,
                stop,
                event,
                thread: Some(thread),
                timing,
            }),
            _ => {
                stop.store(true, Ordering::Release);
                event.signal();
                let _ = thread.join();
                Err(QueueError::NoDevice)
            }
        }
    }

    /// Replace what the render thread plays, for a scrub. An empty slice
    /// is silence.
    pub fn set_sample(&self, sample: &[u8]) -> Result<(), QueueError> {
        Ok(self.shared.stream.set(sample)?)
    }

    /// Play `sample` after what is held, so a caller that keeps a little
    /// ahead is heard as one unbroken stream.
    pub fn append(&self, sample: &[u8]) -> Result<(), QueueError> {
        Ok(self.shared.stream.append(sample)?)
    }

    /// Frames held that the device has not taken.
    #[must_use]
    pub fn buffered_frames(&self) -> usize {
        self.shared.stream.buffered_frames()
    }

    /// Frames handed to WASAPI since the queue opened, and when that count
    /// last moved: the clock a player follows.
    #[must_use]
    pub fn played_frames(&self) -> (u64, Option<Instant>) {
        self.shared.stream.played_frames()
    }

    /// Frames the engine takes at each event: how far the count jumps.
    #[must_use]
    pub fn buffer_frames(&self) -> u64 {
        self.timing.period
    }

    /// Frames handed to WASAPI that are not heard yet: its render buffer
    /// and the engine's latency.
    #[must_use]
    pub fn latency_frames(&self) -> u64 {
        self.timing.latency
    }

    /// Drop every held frame. The played count stays.
    pub fn clear(&self) {
        self.shared.stream.clear();
    }

    /// Whether the device still plays: an error once its thread has ended,
    /// as it does when the device is unplugged. Open a new queue then.
    pub fn resume(&self) -> Result<(), QueueError> {
        match &self.thread {
            Some(thread) if !thread.is_finished() => Ok(()),
            _ => Err(QueueError::NoDevice),
        }
    }

    /// A handle another thread can append through while this queue plays.
    #[must_use]
    pub fn sink(&self) -> StreamSink {
        StreamSink {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl Drop for OutputQueue {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.event.signal();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn size_of_format(format: &WaveFormatExtensible) -> usize {
    size_of_val(format)
}

fn enumerator() -> Result<*mut c_void, ()> {
    let mut out = ptr::null_mut();
    // SAFETY: both GUIDs are statics, there is no outer object, and `out` is
    // a local that receives one `IMMDeviceEnumerator` reference, which the
    // `Client` owns from here.
    let hr = unsafe {
        CoCreateInstance(
            &CLSID_MM_DEVICE_ENUMERATOR,
            ptr::null_mut(),
            CLSCTX_ALL,
            &IID_IMM_DEVICE_ENUMERATOR,
            &mut out,
        )
    };
    if hr < 0 || out.is_null() {
        Err(())
    } else {
        Ok(out)
    }
}

fn default_render(enumerator: *mut c_void) -> Result<*mut c_void, ()> {
    let mut device = ptr::null_mut();
    // SAFETY: `enumerator` is the live `IMMDeviceEnumerator` the `Client`
    // holds. Slot 4 is GetDefaultAudioEndpoint(eRender, eConsole, out), and
    // `device` is a local that receives one reference.
    let hr = unsafe {
        com!(
            enumerator,
            4,
            fn(u32, u32, *mut *mut c_void) -> i32,
            0,
            0,
            &mut device,
        )
    };
    if hr < 0 || device.is_null() {
        Err(())
    } else {
        Ok(device)
    }
}

fn activate(device: *mut c_void) -> Result<*mut c_void, ()> {
    let mut audio = ptr::null_mut();
    // SAFETY: `device` is the live `IMMDevice` the `Client` holds. Slot 3 is
    // Activate(iid, context, params, out); null params are allowed, and
    // `audio` is a local that receives one `IAudioClient` reference.
    let hr = unsafe {
        com!(
            device,
            3,
            fn(*const Guid, u32, *mut c_void, *mut *mut c_void) -> i32,
            &IID_IAUDIO_CLIENT,
            CLSCTX_ALL,
            ptr::null_mut(),
            &mut audio,
        )
    };
    if hr < 0 || audio.is_null() {
        Err(())
    } else {
        Ok(audio)
    }
}

fn initialize(audio: *mut c_void, format: &WaveFormatExtensible) -> Result<(), ()> {
    // SAFETY: `audio` is the live `IAudioClient` the `Client` holds. Slot 3
    // is Initialize; `format` is the 40-byte packed `WAVEFORMATEXTENSIBLE`,
    // borrowed for the call, and a null session GUID is allowed.
    let hr = unsafe {
        com!(
            audio,
            3,
            fn(u32, u32, i64, i64, *const WaveFormatExtensible, *const Guid) -> i32,
            SHARE_SHARED,
            STREAM_FLAGS,
            0,
            0,
            format,
            ptr::null(),
        )
    };
    if hr < 0 { Err(()) } else { Ok(()) }
}

fn buffer_frames(audio: *mut c_void) -> Result<u32, ()> {
    let mut frames = 0_u32;
    // SAFETY: `audio` is the live `IAudioClient`; slot 4 is
    // GetBufferSize, which writes the local `frames`.
    let hr = unsafe { com!(audio, 4, fn(*mut u32) -> i32, &mut frames) };
    if hr < 0 || frames == 0 {
        Err(())
    } else {
        Ok(frames)
    }
}

fn stream_latency(audio: *mut c_void) -> Option<i64> {
    let mut ticks = 0_i64;
    // SAFETY: `audio` is the live, initialized `IAudioClient`; slot 5 is
    // GetStreamLatency, which writes the local `ticks`.
    let hr = unsafe { com!(audio, 5, fn(*mut i64) -> i32, &mut ticks) };
    (hr >= 0).then_some(ticks)
}

fn device_period(audio: *mut c_void) -> Option<i64> {
    let mut default = 0_i64;
    let mut minimum = 0_i64;
    // SAFETY: `audio` is the live `IAudioClient`; slot 9 is
    // GetDevicePeriod, which writes the two locals.
    let hr = unsafe {
        com!(
            audio,
            9,
            fn(*mut i64, *mut i64) -> i32,
            &mut default,
            &mut minimum,
        )
    };
    (hr >= 0).then_some(default)
}

/// `ticks` of 100 ns as whole frames at `rate` hertz. A negative time is none.
fn ticks_to_frames(ticks: i64, rate: u32) -> u64 {
    let frames = i128::from(ticks.max(0)) * i128::from(rate) / i128::from(TICKS_PER_SECOND);
    u64::try_from(frames).unwrap_or(u64::MAX)
}

fn set_event(audio: *mut c_void, event: *mut c_void) -> Result<(), ()> {
    // SAFETY: `audio` is the live `IAudioClient`; slot 13 is SetEventHandle.
    // `event` stays open while the client lives, because the render thread
    // holds the `EventHandle` Arc until after the client is dropped.
    let hr = unsafe { com!(audio, 13, fn(*mut c_void) -> i32, event) };
    if hr < 0 { Err(()) } else { Ok(()) }
}

fn render_client(audio: *mut c_void) -> Result<*mut c_void, ()> {
    let mut render = ptr::null_mut();
    // SAFETY: `audio` is the live `IAudioClient`; slot 14 is GetService, and
    // `render` is a local that receives one `IAudioRenderClient` reference.
    let hr = unsafe {
        com!(
            audio,
            14,
            fn(*const Guid, *mut *mut c_void) -> i32,
            &IID_IAUDIO_RENDER_CLIENT,
            &mut render,
        )
    };
    if hr < 0 || render.is_null() {
        Err(())
    } else {
        Ok(render)
    }
}

fn start(audio: *mut c_void) -> Result<(), ()> {
    // SAFETY: `audio` is the live, initialized `IAudioClient`; slot 10 is
    // Start, which takes no arguments.
    if unsafe { invoke_hr(audio, 10) } < 0 {
        Err(())
    } else {
        Ok(())
    }
}

fn invoke(object: *mut c_void, index: usize, padding: *mut u32) -> i32 {
    // SAFETY: the one caller passes the live `IAudioClient`, slot 6
    // (GetCurrentPadding), and a pointer to a local `u32`.
    unsafe { com!(object, index, fn(*mut u32) -> i32, padding) }
}

fn render_get(render: *mut c_void, frames: u32, data: *mut *mut u8) -> i32 {
    // SAFETY: callers pass the live `IAudioRenderClient` and a pointer to a
    // local; slot 3 is GetBuffer.
    unsafe { com!(render, 3, fn(u32, *mut *mut u8) -> i32, frames, data) }
}

fn render_release(render: *mut c_void, frames: u32, flags: u32) -> i32 {
    // SAFETY: callers pass the live `IAudioRenderClient` after a GetBuffer
    // of `frames`; slot 4 is ReleaseBuffer.
    unsafe { com!(render, 4, fn(u32, u32) -> i32, frames, flags) }
}

unsafe fn invoke_hr(object: *mut c_void, index: usize) -> i32 {
    // SAFETY: the caller passes a live `IAudioClient` and a slot that takes
    // no arguments and returns an HRESULT: Start (10) or Stop (11).
    unsafe { com!(object, index, fn() -> i32,) }
}

unsafe fn release(object: *mut c_void) {
    if object.is_null() {
        return;
    }
    // SAFETY: `object` is non-null and holds one reference the caller owns
    // and gives up here; slot 2 is IUnknown::Release.
    unsafe {
        let method: unsafe extern "system" fn(*mut c_void) -> u32 = transmute(vslot(object, 2));
        let _ = method(object);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_times_become_frames_at_the_preview_rate() {
        assert_eq!(ticks_to_frames(100_000, 48_000), 480);
        assert_eq!(ticks_to_frames(0, 48_000), 0);
        assert_eq!(ticks_to_frames(-5, 48_000), 0);
        assert_eq!(ticks_to_frames(i64::MAX, 48_000), 44_272_185_776_902_923);
    }

    #[test]
    fn a_queue_whose_device_is_gone_does_not_resume() {
        let (hold, wait) = mpsc::channel::<()>();
        let queue = OutputQueue {
            shared: Arc::new(Shared {
                stream: Stream::new(8).expect("stream"),
            }),
            stop: Arc::new(AtomicBool::new(false)),
            event: Arc::new(EventHandle::create().expect("event")),
            thread: Some(thread::spawn(move || {
                let _ = wait.recv();
            })),
            timing: Timing {
                period: 0,
                latency: 0,
            },
        };
        assert_eq!(queue.resume(), Ok(()));
        drop(hold);
        while queue
            .thread
            .as_ref()
            .is_some_and(|thread| !thread.is_finished())
        {
            thread::yield_now();
        }
        assert_eq!(queue.resume(), Err(QueueError::NoDevice));
    }

    #[test]
    #[ignore = "opens the default WASAPI output"]
    fn a_queue_opens_on_the_default_device() {
        let queue = OutputQueue::open(48_000, 2).expect("device");
        queue.set_sample(&[0_u8; 8]).expect("sample");
        queue.append(&[0_u8; 8]).expect("append");
        queue.sink().append(&[0_u8; 8]).expect("sink");
        assert!(queue.buffer_frames() > 0);
        assert!(queue.latency_frames() >= queue.buffer_frames());
    }
}
