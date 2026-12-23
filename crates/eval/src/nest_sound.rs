//! A compound clip's sound at its own speed, one window after another.
//!
//! The mix asks for a video frame of sound at a time. A compound clip at
//! another speed is its child's mix stretched to that speed, and a stretch
//! started again at every frame jumps there, as a file clip's did. A file
//! clip's reader follows it from window to window; a compound clip has no
//! reader, so whoever mixes one window after another keeps a [`Nests`] and
//! hands it to [`crate::audio_slice_kept`]. Each compound clip at another
//! speed then has a tape of its child's mix around the window and a
//! [`Stream`] that runs on from the window before.

use std::collections::HashMap;

use cutlass_audio::{Stream, StreamWindow, reach};
use cutlass_codec::access::{ChannelLayout, Pcm};
use cutlass_model::{Draft, Micros, Segment};

use crate::AudioError;
use crate::heard::{Read, micros_to_frames, source_at};

/// Compound clips followed at once. One more starts them all again, which
/// costs a seam and no more.
const MAX_FOLLOWED: usize = 64;

/// Child frames one tape may hold: 100 s at 48 kHz, so a stored speed of
/// thousands does not mix minutes of child for one window.
const MAX_TAPE_FRAMES: i64 = 4_800_000;

/// The running sound of the compound clips at another speed, for windows
/// mixed one after another. A new one is needed for another draft, or
/// after the draft changed.
#[derive(Default)]
pub struct Nests {
    tapes: HashMap<String, Tape>,
}

impl Nests {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Forget every compound clip followed so far.
    pub fn clear(&mut self) {
        self.tapes.clear();
    }

    /// The tape of the compound clip at `key`, taken out while its child is
    /// mixed: a compound clip inside it keeps its own tape here meanwhile.
    pub(crate) fn take(&mut self, key: &str) -> Option<Tape> {
        self.tapes.remove(key)
    }

    pub(crate) fn keep(&mut self, key: String, tape: Tape) {
        if self.tapes.len() >= MAX_FOLLOWED {
            self.tapes.clear();
        }
        self.tapes.insert(key, tape);
    }
}

/// One compound clip's child mix around the window being mixed, and the
/// stream that brings it to the clip's speed.
///
/// The frames are counted from the clip's first as heard: from its source
/// start going forward, from its end going backward.
pub(crate) struct Tape {
    layout: ChannelLayout,
    /// The frame `samples` starts at.
    first: i64,
    samples: Vec<f32>,
    stream: Stream,
}

impl Tape {
    fn past(&self) -> i64 {
        let frames = self.samples.len() / self.layout.len().max(1);
        self.first
            .saturating_add(i64::try_from(frames).unwrap_or(i64::MAX))
    }
}

/// The window of a compound clip to bring to its speed.
pub(crate) struct Take {
    /// The window's first sample that the clip covers, on the clip's own
    /// timeline.
    pub(crate) time: Micros,
    /// The samples of the window the clip covers.
    pub(crate) frames: u32,
    pub(crate) rate: u32,
}

/// The compound clip `segment`'s samples for `take`, at its speed, joined
/// to the window before when `tape` held it. `mix_child` mixes the child
/// from a child time for a count of frames; an empty mix is silence.
///
/// `None` when the clip plays at its child's own speed, holds still, or
/// cannot be followed: it is then mixed the plain way, window by window.
pub(crate) fn timed(
    tape: &mut Option<Tape>,
    draft: &Draft,
    segment: &Segment,
    take: &Take,
    mix_child: &mut dyn FnMut(Micros, u32) -> Result<Pcm, AudioError>,
) -> Result<Option<Pcm>, AudioError> {
    let rate = take.rate;
    let span = i64::try_from(u64::from(take.frames) * 1_000_000 / u64::from(rate.max(1)))
        .unwrap_or(i64::MAX);
    let at = source_at(draft, segment, take.time, span)
        .filter(|at| at.read != Read::Silent && at.speed != 1.0);
    let Some(at) = at else {
        *tape = None;
        return Ok(None);
    };
    let keep_pitch = !segment.is_tone_modify;
    let start = at.heard_micros() as f64 * f64::from(rate) / 1_000_000.0;
    let Ok(wanted) = reach(start, take.frames, rate, rate, at.speed, keep_pitch) else {
        *tape = None;
        return Ok(None);
    };
    let low = wanted.first.max(0);
    let mut high = wanted.first.saturating_add(i64::from(wanted.frames));
    let total = micros_to_frames(at.end.0.saturating_sub(at.first.0), rate);
    if total > 0 {
        high = high.min(total);
    }
    if high.saturating_sub(low) > MAX_TAPE_FRAMES {
        *tape = None;
        return Ok(None);
    }
    // A child that turns from one channel to two starts the tape again,
    // once.
    for _ in 0..2 {
        if !tape
            .as_ref()
            .is_some_and(|tape| tape.first <= low && low <= tape.past())
        {
            *tape = None;
        }
        let from = tape.as_ref().map_or(low, Tape::past);
        if high > from {
            let Ok(count) = u32::try_from(high - from) else {
                *tape = None;
                return Ok(None);
            };
            // Going backward the frames heard from `from` to `high` are
            // the child's last `high` to its last `from`, mixed forward.
            let child_time = match at.read {
                Read::Backward(first) => Micros(at.at_frame(high, rate).source.0.max(first.0)),
                Read::Forward | Read::Silent => at.at_frame(from, rate).source,
            };
            let mixed = mix_child(child_time, count)?;
            let held = tape.as_ref().map(|tape| tape.layout.clone());
            let Some((layout, mut samples)) = chunk(&mixed, count, held.as_ref()) else {
                *tape = None;
                return Ok(None);
            };
            if matches!(at.read, Read::Backward(_)) {
                samples = reversed(&samples, layout.len());
            }
            match tape {
                Some(tape) if tape.layout == layout => tape.samples.extend_from_slice(&samples),
                Some(_) => {
                    *tape = None;
                    continue;
                }
                None => {
                    *tape = Some(Tape {
                        layout,
                        first: from,
                        samples,
                        stream: Stream::new(),
                    });
                }
            }
        }
        let Some(held) = tape.as_mut() else {
            return Ok(None);
        };
        // The frames before this window's reach are done with.
        let channels = held.layout.len().max(1);
        let drop = usize::try_from(low.saturating_sub(held.first)).unwrap_or(0);
        let drop = drop.min(held.samples.len() / channels);
        held.samples.drain(..drop * channels);
        held.first = held.first.saturating_add(i64::try_from(drop).unwrap_or(0));
        let Ok(source) = Pcm::from_f32(rate, held.layout.clone(), held.samples.clone()) else {
            *tape = None;
            return Ok(None);
        };
        let index = micros_to_frames(take.time.0.saturating_sub(segment.target.start.0), rate);
        let window = held.stream.window(&StreamWindow {
            source: &source,
            first: held.first,
            start,
            index: u64::try_from(index).unwrap_or(0),
            frames: take.frames,
            rate,
            speed: at.speed,
            keep_pitch,
        });
        return match window {
            Ok(window) => Ok(Some(window)),
            Err(_) => {
                *tape = None;
                Ok(None)
            }
        };
    }
    *tape = None;
    Ok(None)
}

/// `count` frames of `mixed` as floats, in the layout a tape holding
/// `held` takes them in: an empty mix is silence, a short one ends in it,
/// and one channel joins a tape of two as the mix would spread it. `None`
/// for a mix no stream takes.
fn chunk(
    mixed: &Pcm,
    count: u32,
    held: Option<&ChannelLayout>,
) -> Option<(ChannelLayout, Vec<f32>)> {
    let count = usize::try_from(count).ok()?;
    if mixed.samples == 0 {
        let layout = held.cloned().unwrap_or_else(ChannelLayout::mono);
        let len = count.checked_mul(layout.len())?;
        return Some((layout, vec![0.0; len]));
    }
    let samples = mixed.as_f32()?;
    let channels = mixed.layout.len();
    if channels == 0 || channels > 2 {
        return None;
    }
    let (layout, mut samples) = match held {
        Some(held) if held.len() == 2 && channels == 1 => (
            held.clone(),
            samples
                .iter()
                .flat_map(|sample| [*sample, *sample])
                .collect(),
        ),
        _ => (mixed.layout.clone(), samples.to_vec()),
    };
    samples.resize(count.checked_mul(layout.len())?, 0.0);
    Some((layout, samples))
}

/// `samples` with its frames in the other order, each frame's channels
/// kept in place.
fn reversed(samples: &[f32], channels: usize) -> Vec<f32> {
    samples
        .chunks_exact(channels.max(1))
        .rev()
        .flatten()
        .copied()
        .collect()
}
