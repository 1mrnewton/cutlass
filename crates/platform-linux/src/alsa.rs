//! Default-device ALSA output.
//!
//! One thread owns the PCM. It pulls a period from the held [`Stream`] (a
//! scrub's slice, or the mixer's samples appended back to back, so playing
//! sound is one unbroken stream) and writes it with `snd_pcm_writei`, which
//! blocks while the device buffer is full, so the device sets the pace. Past
//! the end of what is held it writes silence. An underrun is recovered and playing goes on; a device that
//! cannot recover ends the thread, and the queue stays silent.
//!
//! `libasound.so.2` is opened with `dlopen`, so neither the build nor a
//! system without ALSA needs it until a queue opens.

#![allow(unsafe_code)]

use std::ffi::{CStr, c_char, c_int, c_long, c_uint, c_ulong, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use cutlass_audio_stream::Stream;

use crate::preview::{QueueError, layout};

/// `RTLD_NOW`.
const LOAD_NOW: c_int = 2;
/// `SND_PCM_STREAM_PLAYBACK`.
const STREAM_PLAYBACK: c_int = 0;
/// `SND_PCM_FORMAT_FLOAT_LE`.
const FORMAT_FLOAT_LE: c_int = 14;
/// `SND_PCM_ACCESS_RW_INTERLEAVED`.
const ACCESS_RW_INTERLEAVED: c_int = 3;
/// Ask ALSA to resample when the device runs at another rate.
const SOFT_RESAMPLE: c_int = 1;
/// The device buffer, in microseconds: short enough to follow the playhead.
const LATENCY_US: c_uint = 40_000;
/// Frames written at a time: 10 ms at 48 kHz.
const PERIOD_FRAMES: usize = 480;
/// Writes in a row that take no frame before the device counts as gone. A
/// device can recover from every error and still fail every write, which
/// would hold the thread, and whoever closes the queue, for ever.
const STALLED_WRITES: u32 = 16;

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(file: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

type Open = unsafe extern "C" fn(*mut *mut c_void, *const c_char, c_int, c_int) -> c_int;
type SetParams =
    unsafe extern "C" fn(*mut c_void, c_int, c_int, c_uint, c_uint, c_int, c_uint) -> c_int;
type WriteI = unsafe extern "C" fn(*mut c_void, *const c_void, c_ulong) -> c_long;
type Recover = unsafe extern "C" fn(*mut c_void, c_int, c_int) -> c_int;
type GetParams = unsafe extern "C" fn(*mut c_void, *mut c_ulong, *mut c_ulong) -> c_int;
type Handle = unsafe extern "C" fn(*mut c_void) -> c_int;

/// The library and the few calls the queue makes.
struct Alsa {
    library: *mut c_void,
    open: Open,
    set_params: SetParams,
    writei: WriteI,
    recover: Recover,
    /// `snd_pcm_get_params`, which an old ALSA may lack.
    get_params: Option<GetParams>,
    drop: Handle,
    close: Handle,
}

impl Alsa {
    fn load() -> Option<Self> {
        // SAFETY: the name is a valid C string, and dlopen has no other
        // precondition.
        let library = unsafe { dlopen(c"libasound.so.2".as_ptr(), LOAD_NOW) };
        if library.is_null() {
            return None;
        }
        let found = (|| {
            Some(Self {
                library,
                // SAFETY: each symbol has this signature in alsa/pcm.h.
                open: unsafe { symbol::<Open>(library, c"snd_pcm_open")? },
                set_params: unsafe { symbol::<SetParams>(library, c"snd_pcm_set_params")? },
                writei: unsafe { symbol::<WriteI>(library, c"snd_pcm_writei")? },
                recover: unsafe { symbol::<Recover>(library, c"snd_pcm_recover")? },
                get_params: unsafe { symbol::<GetParams>(library, c"snd_pcm_get_params") },
                drop: unsafe { symbol::<Handle>(library, c"snd_pcm_drop")? },
                close: unsafe { symbol::<Handle>(library, c"snd_pcm_close")? },
            })
        })();
        if found.is_none() {
            // SAFETY: the handle came from dlopen and nothing from it is kept.
            unsafe { dlclose(library) };
        }
        found
    }
}

impl Drop for Alsa {
    fn drop(&mut self) {
        // SAFETY: the handle came from dlopen, and the PCM using it was
        // closed before the library is dropped.
        unsafe { dlclose(self.library) };
    }
}

/// Look `name` up in `library` as a function of type `F`.
///
/// # Safety
///
/// `F` must be the function pointer type of the symbol.
unsafe fn symbol<F: Copy>(library: *mut c_void, name: &CStr) -> Option<F> {
    // SAFETY: the handle is live and the name is a valid C string.
    let found = unsafe { dlsym(library, name.as_ptr()) };
    if found.is_null() || size_of::<F>() != size_of::<*mut c_void>() {
        return None;
    }
    // SAFETY: the caller names the symbol's type, which is a function
    // pointer the size of the address.
    Some(unsafe { std::mem::transmute_copy::<*mut c_void, F>(&found) })
}

/// An open PCM on the default device. Closed on drop.
struct Pcm {
    alsa: Alsa,
    handle: *mut c_void,
}

impl Pcm {
    fn open(device: &CStr, rate: u32, channels: u16) -> Option<Self> {
        let alsa = Alsa::load()?;
        let mut handle = ptr::null_mut();
        // SAFETY: the out pointer is valid and the device name is a C string.
        let opened = unsafe { (alsa.open)(&raw mut handle, device.as_ptr(), STREAM_PLAYBACK, 0) };
        if opened < 0 || handle.is_null() {
            return None;
        }
        let pcm = Self { alsa, handle };
        // SAFETY: the handle is an open PCM.
        let set = unsafe {
            (pcm.alsa.set_params)(
                pcm.handle,
                FORMAT_FLOAT_LE,
                ACCESS_RW_INTERLEAVED,
                c_uint::from(channels),
                rate,
                SOFT_RESAMPLE,
                LATENCY_US,
            )
        };
        (set >= 0).then_some(pcm)
    }

    /// Frames the device buffer holds, as ALSA set it up, or the latency
    /// asked for when ALSA does not say.
    fn buffer_frames(&self, rate: u32) -> u64 {
        let asked = u64::from(LATENCY_US) * u64::from(rate) / 1_000_000;
        let Some(get_params) = self.alsa.get_params else {
            return asked;
        };
        let mut buffer: c_ulong = 0;
        let mut period: c_ulong = 0;
        // SAFETY: the handle is an open PCM whose parameters are set, and
        // both out pointers are locals.
        let got = unsafe { get_params(self.handle, &raw mut buffer, &raw mut period) };
        if got < 0 || buffer == 0 {
            return asked;
        }
        #[allow(clippy::useless_conversion, reason = "c_ulong is u32 on 32-bit Linux")]
        u64::from(buffer)
    }

    /// Write whole frames from `bytes`. An underrun is recovered; false when
    /// the device is gone, or takes nothing after [`STALLED_WRITES`] tries.
    fn write(&self, bytes: &[u8], frame: usize) -> bool {
        let mut start = 0;
        let mut stalled = 0;
        while start + frame <= bytes.len() {
            let rest = &bytes[start..];
            let frames = c_ulong::try_from(rest.len() / frame).unwrap_or(0);
            // SAFETY: the handle is open, and `rest` holds `frames` whole
            // interleaved frames in the format the PCM was set to.
            let wrote = unsafe { (self.alsa.writei)(self.handle, rest.as_ptr().cast(), frames) };
            if wrote < 0 {
                let error = c_int::try_from(wrote).unwrap_or(c_int::MIN);
                // SAFETY: the handle is open; recover takes the error writei gave.
                if unsafe { (self.alsa.recover)(self.handle, error, 1) } < 0 {
                    return false;
                }
            }
            let taken = usize::try_from(wrote).unwrap_or(0);
            if taken == 0 {
                stalled += 1;
                if stalled == STALLED_WRITES {
                    return false;
                }
                continue;
            }
            stalled = 0;
            start += taken * frame;
        }
        true
    }
}

impl Drop for Pcm {
    fn drop(&mut self) {
        // SAFETY: the handle is open, and nothing uses it after close.
        unsafe {
            (self.alsa.drop)(self.handle);
            (self.alsa.close)(self.handle);
        }
    }
}

/// Appends to a queue's stream from another thread, such as the mixer.
#[derive(Clone)]
pub struct StreamSink {
    stream: Arc<Stream>,
}

impl StreamSink {
    /// Play `sample` after what is held. See [`OutputQueue::append`].
    pub fn append(&self, sample: &[u8]) -> Result<(), QueueError> {
        Ok(self.stream.append(sample)?)
    }

    /// Frames held that the device has not taken.
    #[must_use]
    pub fn buffered_frames(&self) -> usize {
        self.stream.buffered_frames()
    }

    /// Drop every held frame.
    pub fn clear(&self) {
        self.stream.clear();
    }
}

/// An ALSA output. The writer thread plays the held stream.
pub struct OutputQueue {
    stream: Arc<Stream>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    /// Frames the device buffer holds.
    device_frames: u64,
}

impl OutputQueue {
    /// Open the default ALSA output at `rate` hertz and `channels`.
    pub fn open(rate: u32, channels: u16) -> Result<Self, QueueError> {
        let frame = layout(rate, channels)?;
        let stream = Arc::new(Stream::new(frame)?);
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let thread_stream = Arc::clone(&stream);
        let thread_stop = Arc::clone(&stop);
        let spawned = thread::Builder::new()
            .name("cutlass-alsa".to_owned())
            .spawn(move || {
                // The PCM stays on this thread from open to close.
                let Some(pcm) = Pcm::open(c"default", rate, channels) else {
                    let _ = tx.send(None);
                    return;
                };
                let _ = tx.send(Some(pcm.buffer_frames(rate)));
                let mut period = vec![0_u8; PERIOD_FRAMES * frame];
                while !thread_stop.load(Ordering::Acquire) {
                    let filled = thread_stream.pull(&mut period);
                    if !pcm.write(&period[..filled], frame) {
                        break;
                    }
                }
            });
        let Ok(thread) = spawned else {
            return Err(QueueError::NoDevice);
        };
        if let Ok(Some(device_frames)) = rx.recv() {
            Ok(Self {
                stream,
                stop,
                thread: Some(thread),
                device_frames,
            })
        } else {
            let _ = thread.join();
            Err(QueueError::NoDevice)
        }
    }

    /// Replace what the writer thread plays, for a scrub. An empty slice is
    /// silence.
    pub fn set_sample(&self, sample: &[u8]) -> Result<(), QueueError> {
        Ok(self.stream.set(sample)?)
    }

    /// Play `sample` after what is held, so a caller that keeps a little
    /// ahead is heard as one unbroken stream.
    pub fn append(&self, sample: &[u8]) -> Result<(), QueueError> {
        Ok(self.stream.append(sample)?)
    }

    /// Frames held that the device has not taken.
    #[must_use]
    pub fn buffered_frames(&self) -> usize {
        self.stream.buffered_frames()
    }

    /// Frames handed to ALSA since the queue opened, and when that count
    /// last moved: the clock a player follows.
    #[must_use]
    pub fn played_frames(&self) -> (u64, Option<Instant>) {
        self.stream.played_frames()
    }

    /// Frames the writer takes at once: how far the count jumps.
    #[must_use]
    pub fn buffer_frames(&self) -> u64 {
        PERIOD_FRAMES as u64
    }

    /// Frames taken that are not heard yet: the device buffer, which a
    /// write tops up, and the period the writer holds while it waits.
    #[must_use]
    pub fn latency_frames(&self) -> u64 {
        self.device_frames.saturating_add(self.buffer_frames())
    }

    /// Drop every held frame. The played count stays.
    pub fn clear(&self) {
        self.stream.clear();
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
            stream: Arc::clone(&self.stream),
        }
    }
}

impl Drop for OutputQueue {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_refuses_a_bad_format() {
        assert!(matches!(OutputQueue::open(0, 2), Err(QueueError::Format)));
        assert!(matches!(
            OutputQueue::open(48_000, 1),
            Err(QueueError::Format)
        ));
    }

    #[test]
    fn a_queue_whose_device_is_gone_does_not_resume() {
        let (hold, wait) = mpsc::channel::<()>();
        let queue = OutputQueue {
            stream: Arc::new(Stream::new(8).expect("stream")),
            stop: Arc::new(AtomicBool::new(false)),
            thread: Some(thread::spawn(move || {
                let _ = wait.recv();
            })),
            device_frames: 0,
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
    fn the_null_device_takes_whole_periods_when_alsa_is_installed() {
        // ALSA's `null` plugin needs no hardware, so CI writes through the
        // same calls a real device gets.
        if Alsa::load().is_none() {
            return;
        }
        let pcm = Pcm::open(c"null", 48_000, 2).expect("null pcm");
        assert!(pcm.buffer_frames(48_000) > 0);
        let period = vec![0_u8; PERIOD_FRAMES * 8];
        for _ in 0..5 {
            assert!(pcm.write(&period, 8));
        }
        // A trailing partial frame is not written.
        assert!(pcm.write(&period[..12], 8));
        drop(pcm);
    }

    #[test]
    fn a_device_that_recovers_and_never_plays_is_given_up() {
        unsafe extern "C" fn open(
            _: *mut *mut c_void,
            _: *const c_char,
            _: c_int,
            _: c_int,
        ) -> c_int {
            0
        }
        unsafe extern "C" fn set(
            _: *mut c_void,
            _: c_int,
            _: c_int,
            _: c_uint,
            _: c_uint,
            _: c_int,
            _: c_uint,
        ) -> c_int {
            0
        }
        unsafe extern "C" fn broken_pipe(_: *mut c_void, _: *const c_void, _: c_ulong) -> c_long {
            -32
        }
        unsafe extern "C" fn recovered(_: *mut c_void, _: c_int, _: c_int) -> c_int {
            0
        }
        unsafe extern "C" fn done(_: *mut c_void) -> c_int {
            0
        }
        // SAFETY: a null name opens the program itself, which Drop closes.
        let library = unsafe { dlopen(ptr::null(), LOAD_NOW) };
        let pcm = Pcm {
            alsa: Alsa {
                library,
                open,
                set_params: set,
                writei: broken_pipe,
                recover: recovered,
                get_params: None,
                drop: done,
                close: done,
            },
            handle: ptr::null_mut(),
        };
        assert!(!pcm.write(&[0; 80], 8));
    }

    #[test]
    #[ignore = "opens the default ALSA output"]
    fn the_default_device_opens_plays_and_closes() {
        let queue = match OutputQueue::open(48_000, 2) {
            Ok(queue) => queue,
            Err(error) => {
                assert_eq!(error, QueueError::NoDevice);
                return;
            }
        };
        let tone: Vec<u8> = (0..4_800_u16)
            .flat_map(|n| {
                let value = (f32::from(n) * 0.06).sin() * 0.1;
                [value, value]
            })
            .flat_map(f32::to_le_bytes)
            .collect();
        queue.set_sample(&tone).expect("tone");
        thread::sleep(std::time::Duration::from_millis(150));
        queue.append(&tone).expect("append");
        queue.sink().append(&tone).expect("sink");
        thread::sleep(std::time::Duration::from_millis(250));
        assert!(queue.played_frames().0 > 0);
        assert!(queue.latency_frames() > queue.buffer_frames());
        drop(queue);
    }
}
