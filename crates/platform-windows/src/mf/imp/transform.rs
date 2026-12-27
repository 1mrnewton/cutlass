//! One Media Foundation transform, synchronous or asynchronous, behind the
//! same three calls: feed a sample, drain, flush.
//!
//! The in-box software codecs are synchronous: input goes in until the
//! transform says it is not accepting, and output comes out until it asks
//! for more input. A hardware encoder is asynchronous. It says when it wants
//! input and when it has output through its event queue, and calling it at
//! any other time is an error. Here the queue is polled, so a caller still
//! sees one blocking call that returns the samples that were ready.
//!
//! A transform that changes its output type mid-stream calls the codec's
//! `choose` back to pick the new type before more output is read.

use std::sync::{Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use super::com::{self, Activated, Com, DeviceManager, Hresult};
use super::turn::Turn;
use crate::limits::Quiet;

/// Output samples one call may read before the loop gives up on a
/// transform that never asks for more input.
const MAX_OUTPUTS: usize = 256;

/// How long an asynchronous transform may go without an event before a
/// call gives up on it.
const QUIET: Duration = Duration::from_secs(5);

/// The same while draining, when the pictures still owed are the end of the
/// file: longer, as giving up fails the export.
const DRAIN_QUIET: Duration = Duration::from_secs(20);

/// How long a hardware encoder that was let go is kept before it is freed.
const KEPT: Duration = Duration::from_secs(10);

/// The hardware encoders that were let go, each with when.
///
/// NVIDIA's (`nvEncMFTH264x.dll` 32.0.16.1088 on an RTX PRO 6000) still has
/// a callback on a work queue as it closes and holds no reference for it.
/// Freed at once, as it was, the callback ran on the freed encoder now and
/// then, within a fifth of a second, and that access violation ended the
/// program: so did one run in five of a test that stops four exports, on a
/// busy PC. Shut down and never freed, none did. So a closed encoder is
/// shut down at once, which gives the card its encoder session back, and
/// freed when another closes [`KEPT`] or more later. Those still here as
/// the program ends are never freed.
static LET_GO: Mutex<Vec<(Instant, Com)>> = Mutex::new(Vec::new());

/// Keep an encoder that is being let go, and free those kept long enough.
fn keep(mft: Com) {
    let now = Instant::now();
    let old: Vec<(Instant, Com)> = {
        let mut kept = LET_GO.lock().unwrap_or_else(PoisonError::into_inner);
        kept.push((now, mft));
        kept.extract_if(.., |(since, _)| {
            now.saturating_duration_since(*since) >= KEPT
        })
        .collect()
    };
    // Freed with the list unlocked, as freeing calls the driver.
    drop(old);
}

/// Picks the output type again after a stream change.
pub type Choose<'a> = &'a mut dyn FnMut(&Com) -> Result<(), Hresult>;

/// One output sample.
pub struct Taken {
    pub sample: Com,
    /// How many times `choose` had run in this call when it came out, so a
    /// sample from before a stream change is read by the type it has.
    pub changes: usize,
}

impl Taken {
    /// The same sample, as one that came out `before` stream changes later:
    /// for a call that goes on from where an earlier call stopped.
    pub fn after(self, before: usize) -> Self {
        Self {
            changes: self.changes + before,
            ..self
        }
    }
}

pub struct Transform {
    mft: Com,
    events: Option<Com>,
    /// `METransformNeedInput` events not yet answered with a sample.
    credit: u32,
    /// Stream changes answered in this call.
    changes: usize,
    provides: bool,
    size: usize,
    hardware: bool,
    /// Shuts the transform down, for one an `IMFActivate` made.
    _activated: Option<Activated>,
    /// Dropped after the transform that holds it.
    device: Option<DeviceManager>,
    /// Taken as a hardware encoder is let go and given up last, after the
    /// driver has closed it.
    closing: Option<Turn>,
}

impl Drop for Transform {
    fn drop(&mut self) {
        self.closing = self.turn();
        if self.events.is_some() {
            keep(self.mft.share());
        }
    }
}

impl Transform {
    /// Wrap a transform, unlocking it first when it is asynchronous.
    pub fn new(mft: Com, hardware: bool, device: Option<DeviceManager>) -> Result<Self, Hresult> {
        let events = if com::unlock_async(&mft)? {
            Some(com::event_generator(&mft)?)
        } else {
            None
        };
        Ok(Self {
            mft,
            events,
            credit: 0,
            changes: 0,
            provides: false,
            size: 0,
            hardware,
            _activated: None,
            device,
            closing: None,
        })
    }

    /// Shut the transform down when this is dropped.
    pub fn activated_by(mut self, activated: Activated) -> Self {
        self._activated = Some(activated);
        self
    }

    pub fn mft(&self) -> &Com {
        &self.mft
    }

    /// Whether this runs on the GPU: a hardware encoder, or a decoder that
    /// was handed a Direct3D device.
    pub fn hardware(&self) -> bool {
        self.hardware
    }

    /// A turn to close, for a hardware encoder: the only transform here
    /// that is asynchronous.
    fn turn(&self) -> Option<Turn> {
        self.events.is_some().then(Turn::take)
    }

    /// The Direct3D device a decoder was handed, whose textures hold its
    /// pictures.
    pub fn device(&self) -> Option<&Com> {
        self.device.as_ref().map(DeviceManager::device)
    }

    /// Read the output stream's sample rules after its type is set.
    pub fn refresh(&mut self) -> Result<(), Hresult> {
        let info = com::output_stream_info(&self.mft)?;
        self.provides = info.flags & com::MFT_OUTPUT_STREAM_PROVIDES_SAMPLES != 0;
        self.size = info.size as usize;
        Ok(())
    }

    pub fn start(&mut self) -> Result<(), Hresult> {
        self.refresh()?;
        com::message(&self.mft, com::MFT_MESSAGE_NOTIFY_BEGIN_STREAMING)?;
        com::message(&self.mft, com::MFT_MESSAGE_NOTIFY_START_OF_STREAM)
    }

    /// Hand in one sample and return the output that is ready.
    pub fn feed(&mut self, sample: &Com, choose: Choose<'_>) -> Result<Vec<Taken>, Hresult> {
        self.changes = 0;
        if self.events.is_some() {
            return self.feed_async(sample, choose);
        }
        let mut out = Vec::new();
        let mut code = com::process_input(&self.mft, sample);
        if code == com::MF_E_NOTACCEPTING {
            out = self.pull_all(choose)?;
            code = com::process_input(&self.mft, sample);
        }
        if code < 0 {
            return Err(code);
        }
        out.extend(self.pull_all(choose)?);
        Ok(out)
    }

    /// Every sample the transform still holds.
    pub fn drain(&mut self, choose: Choose<'_>) -> Result<Vec<Taken>, Hresult> {
        self.changes = 0;
        com::message(&self.mft, com::MFT_MESSAGE_NOTIFY_END_OF_STREAM)?;
        com::message(&self.mft, com::MFT_MESSAGE_COMMAND_DRAIN)?;
        let out = if self.events.is_some() {
            self.drain_async(choose)?
        } else {
            self.pull_all(choose)?
        };
        let _ = com::message(&self.mft, com::MFT_MESSAGE_NOTIFY_START_OF_STREAM);
        Ok(out)
    }

    /// Drop what is in flight. The configuration stays.
    pub fn flush(&mut self) {
        let _ = com::message(&self.mft, com::MFT_MESSAGE_COMMAND_FLUSH);
        if let Some(events) = &self.events {
            while let Ok(Some(kind)) = com::next_event(events, false) {
                if kind == com::EVENT_NEED_INPUT {
                    self.credit += 1;
                }
            }
        }
    }

    fn pull_all(&mut self, choose: Choose<'_>) -> Result<Vec<Taken>, Hresult> {
        let mut out = Vec::new();
        for _ in 0..MAX_OUTPUTS {
            match self.pull(choose)? {
                Some(sample) => out.push(sample),
                None => break,
            }
        }
        Ok(out)
    }

    /// One output sample, or `None` when the transform wants input.
    fn pull(&mut self, choose: Choose<'_>) -> Result<Option<Taken>, Hresult> {
        for _ in 0..2 {
            let provided = if self.provides {
                None
            } else {
                Some(com::empty_sample(self.size)?)
            };
            match com::process_output(&self.mft, provided) {
                Ok(sample) => {
                    return Ok(Some(Taken {
                        sample,
                        changes: self.changes,
                    }));
                }
                Err(com::MF_E_TRANSFORM_NEED_MORE_INPUT) => return Ok(None),
                Err(com::MF_E_TRANSFORM_STREAM_CHANGE) => {
                    choose(&self.mft)?;
                    self.changes += 1;
                    self.refresh()?;
                    // An asynchronous transform sends a fresh
                    // `METransformHaveOutput` once the new type is set, and
                    // reading before it is `E_UNEXPECTED`.
                    if self.events.is_some() {
                        return Ok(None);
                    }
                }
                Err(code) => return Err(code),
            }
        }
        Ok(None)
    }

    fn feed_async(&mut self, sample: &Com, choose: Choose<'_>) -> Result<Vec<Taken>, Hresult> {
        let mut out = Vec::new();
        let mut quiet = Quiet::since(Instant::now());
        while self.credit == 0 {
            match self.event()? {
                Some(com::EVENT_NEED_INPUT) => self.credit += 1,
                Some(com::EVENT_HAVE_OUTPUT) => {
                    out.extend(self.pull(choose)?);
                    quiet = Quiet::since(Instant::now());
                }
                Some(_) => {}
                None if quiet.until(Instant::now()) > QUIET => return Err(com::MF_E_NOTACCEPTING),
                None => thread::sleep(Duration::from_millis(1)),
            }
        }
        let code = com::process_input(&self.mft, sample);
        if code < 0 {
            return Err(code);
        }
        self.credit -= 1;
        while let Some(kind) = self.event()? {
            match kind {
                com::EVENT_NEED_INPUT => self.credit += 1,
                com::EVENT_HAVE_OUTPUT => out.extend(self.pull(choose)?),
                _ => {}
            }
        }
        Ok(out)
    }

    /// Only `METransformDrainComplete` says everything is out:
    /// <https://learn.microsoft.com/en-us/windows/win32/medfound/asynchronous-mfts>.
    /// A transform that goes quiet before it still holds pictures, so that is
    /// an error and never the end of the stream.
    fn drain_async(&mut self, choose: Choose<'_>) -> Result<Vec<Taken>, Hresult> {
        let mut out = Vec::new();
        let mut quiet = Quiet::since(Instant::now());
        loop {
            match self.event()? {
                Some(com::EVENT_DRAIN_COMPLETE) => return Ok(out),
                Some(com::EVENT_HAVE_OUTPUT) => {
                    out.extend(self.pull(choose)?);
                    quiet = Quiet::since(Instant::now());
                }
                Some(com::EVENT_NEED_INPUT) => self.credit += 1,
                Some(_) => {}
                None if quiet.until(Instant::now()) > DRAIN_QUIET => {
                    return Err(com::MF_E_NOTACCEPTING);
                }
                None => thread::sleep(Duration::from_millis(1)),
            }
        }
    }

    fn event(&self) -> Result<Option<u32>, Hresult> {
        match &self.events {
            Some(events) => com::next_event(events, false),
            None => Ok(None),
        }
    }
}
