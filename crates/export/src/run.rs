//! Walk a range, encode each frame, and mux the packets.
//!
//! A frame is included when its start is inside the half-open range. With
//! a renderer the picture is eval's frame layers drawn on the GPU, so
//! recipe effects are in the file; without one it is `eval::frame` on the
//! CPU, which has no recipe effects: `cutlass_eval::recipe_effect_clips`
//! names the clips such a file is missing. Then the export clock. Audio is
//! the same mix playback uses, on the export clock, so a missing clip is an
//! error.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, SyncSender};

use cutlass_codec::access::SideData;
use cutlass_codec::{
    BlockAddition, FrameSize, Packet as FilePacket, StreamCodec, StreamParams, Timescale, Timestamp,
};
use cutlass_container::{Mux, MuxStatus, NewStream, TrackDuration, TrackId, Trim};
use cutlass_encode::{
    AudioInput, ChannelLayout, CodecParams, CpuFrame, EncodeFactory, Encoder, FrameInput,
    FrameTime, Nv12Frame, Packet as AccessPacket, Pcm, PixelFormat,
};
use cutlass_eval::{
    AudioError, ClipPcm, ClockKind, Device, EvalError, Fonts, Frame, MixWindow, Nests, OpenClips,
    ReaderFactory, Snapshot, audio_slice_kept, frame_in, layers_in, wait_export_frame,
};
use cutlass_gpu::Extent;
use cutlass_model::{Draft, FrameRate, Micros, SegmentId, TimeRange};
use cutlass_render::{Canvas, RenderError, Renderer};
use cutlass_renderer_software::SoftwareDevice;

use crate::config::{
    AudioExport, ExportError, ExportRequest, MAX_LOUDNESS_GAIN, check_audio, coded_size,
    output_size, validate,
};
use crate::movie::MovieSources;
use crate::scale::{rgba_len, scale_rgba};
use crate::sidecars::{file_name, sidecar_text_from, write_sidecar};
use crate::tags::{tag_encoder, track_color};

const MAX_SAMPLES_PER_FRAME: u32 = 480_000;

/// The most times a loudness target measures the limited mix again to
/// correct its gain.
const LOUDNESS_PASSES: usize = 8;

/// The most bytes of the mix kept in memory while a loudness target measures
/// it over and over: 23 minutes of stereo at 48 kHz, or 3 on a phone, whose
/// memory is short. A longer mix is made again for each pass.
const KEPT_MIX_BYTES: usize = if cfg!(any(target_os = "ios", target_os = "android")) {
    64 << 20
} else {
    512 << 20
};

/// The part of a movie's progress, in percent, that measuring the mix for a
/// loudness target takes. The passes are not known ahead, so each takes
/// half of what is left of the part.
const MEASURED_OF_MOVIE: u64 = 20;
/// The same for sound alone, where a pass costs about what writing does.
const MEASURED_OF_SOUND: u64 = 60;

/// One evaluated picture: its time and the canvas size it was drawn at.
/// The pixels go to the encoder and are not kept, so a long export holds
/// no more than the few pictures between its drawing and its encoder
/// ([`PICTURES_WAITING`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExportedFrame {
    pub time: Micros,
    pub width: u32,
    pub height: u32,
}

/// One evaluated picture with its pixels, on its way to the encoder.
struct Evaluated {
    frame: ExportedFrame,
    /// The size of the pixels: the canvas's, or the output's for a picture
    /// drawn larger than the canvas.
    size: (u32, u32),
    /// RGBA, or NV12 when `nv12` is set.
    pixels: Vec<u8>,
    /// Set only for a picture of a run that asked for NV12 ([`Kept::nv12`]).
    nv12: bool,
}

/// The muxed file and the pictures eval returned.
#[derive(Debug)]
pub struct ExportResult {
    pub frames: Vec<ExportedFrame>,
    pub output_width: u32,
    pub output_height: u32,
    pub finished: cutlass_container::FinishedMux,
    pub sidecar: Option<PathBuf>,
}

/// Borrowed inputs for one export.
pub struct ExportRun<'a, D, M> {
    pub draft: &'a Draft,
    pub device: &'a mut D,
    pub request: &'a ExportRequest,
    pub factory: &'a EncodeFactory,
    /// Opens video segments inside `frame`. An empty factory leaves those pictures out.
    pub readers: &'a ReaderFactory,
    pub mux: &'a mut M,
    pub destination: Option<&'a Path>,
    /// Project folder for a relative media path.
    pub root: Option<&'a Path>,
    /// Faces for text segments. A face this does not supply is not drawn.
    pub fonts: &'a dyn Fonts,
    /// Draws each frame on the GPU, as the preview does, so recipe effects
    /// are in the file. `None` composes on the CPU, without them.
    pub renderer: Option<&'a Renderer>,
    /// Told the frames encoded and the frames in all after each picture. With
    /// a loudness target the mix is measured first: that is told too, as the
    /// first [`MEASURED_OF_MOVIE`] percent of the frames, and the pictures
    /// take the rest. The last picture is always told as all of them.
    /// Returning false stops the export with [`ExportError::Cancelled`],
    /// and the mux is cancelled, so no part file is finished.
    pub progress: Option<&'a mut dyn FnMut(u64, u64) -> bool>,
}

struct TrackTicks {
    video: TrackId,
    audio: Option<TrackId>,
    video_scale: u32,
    audio_scale: u32,
    video_ticks: i64,
    audio_ticks: i64,
}

/// Frame indexes whose start lies in `range`.
///
/// The start is [`FrameRate::frame_start`]. A frame at the range end is excluded.
pub fn frame_indexes(rate: FrameRate, range: &TimeRange) -> Result<Vec<i64>, ExportError> {
    validate_rate(rate)?;
    if range.duration.0 <= 0 {
        return Err(ExportError::Range);
    }
    let end = range
        .start
        .0
        .checked_add(range.duration.0)
        .ok_or(ExportError::Range)?;
    let Some(first) = first_index(rate, range.start.0, end)? else {
        return Ok(Vec::new());
    };
    let Some(last) = last_index(rate, range.start.0, end)? else {
        return Ok(Vec::new());
    };
    if last < first {
        return Ok(Vec::new());
    }
    let span = u64::try_from(last - first).map_err(|_| ExportError::Limit)?;
    let count = span.checked_add(1).ok_or(ExportError::Limit)?;
    if count > crate::config::MAX_FRAMES {
        return Err(ExportError::Limit);
    }
    let mut indexes = Vec::with_capacity(usize::try_from(count).map_err(|_| ExportError::Limit)?);
    for index in first..=last {
        if rate.contains_frame(range, index) != Ok(true) {
            return Err(ExportError::Range);
        }
        indexes.push(index);
    }
    Ok(indexes)
}

/// Compares software RGBA from playback and export.
///
/// HDR and a buffer that is not tightly packed RGBA are errors. They are not
/// reported as a match.
pub fn same_software_pixels(
    draft: &Draft,
    width: u32,
    height: u32,
    playback: &[u8],
    exported: &[u8],
) -> Result<(), ExportError> {
    if draft_is_hdr(draft) {
        return Err(ExportError::HdrNotThisCase);
    }
    let Some(len) = rgba_len(width, height) else {
        return Err(ExportError::NotSoftwareRgba);
    };
    if playback.len() != len || exported.len() != len {
        return Err(ExportError::NotSoftwareRgba);
    }
    if playback != exported {
        return Err(ExportError::PixelMismatch);
    }
    Ok(())
}

/// Refuses a picture of `range` of `draft` that shows a 3D model, for an
/// export with no GPU to draw it on: a film without its subject is no use,
/// so it is said before any of it is written.
fn drawn_without_gpu(draft: &Draft, range: &TimeRange) -> Result<(), ExportError> {
    match cutlass_eval::model_clips(draft, range).first() {
        Some(clip) => Err(no_gpu(clip.name())),
        None => Ok(()),
    }
}

fn no_gpu(name: String) -> ExportError {
    ExportError::Model {
        name,
        reason: "this computer gave none".to_owned(),
    }
}

/// Evaluates `draft` over the request range, encodes, and muxes.
///
/// The draft is borrowed and not written. `audio` supplies PCM for each
/// audible segment at a timeline time, `count` mix frames at `rate`; mute,
/// volume, and fades are applied by the mix.
pub fn export<D, M, F>(
    mut run: ExportRun<'_, D, M>,
    mut audio: F,
) -> Result<ExportResult, ExportError>
where
    D: Device,
    M: Mux,
    F: FnMut(&SegmentId, Micros, u32, u32) -> Result<ClipPcm, ExportError>,
{
    validate(run.request)?;
    if run.renderer.is_none() {
        drawn_without_gpu(run.draft, &run.request.range)?;
    }
    if run.mux.family() != run.request.container {
        return Err(ExportError::Container);
    }
    let sidecar_body = prepare_sidecar(run.draft, run.request, run.destination)?;
    let indexes = frame_indexes(run.request.frame_rate, &run.request.range)?;
    let output = coded_size(
        run.request.codec,
        output_size(
            run.draft.canvas_config.width,
            run.draft.canvas_config.height,
            run.request.short_side,
        )?,
    );
    let mut video = open_video(run.factory, run.request, output)?;
    let mut audio_encoder = match open_audio(run.factory, run.request)? {
        Some(encoder) => {
            let settings = run.request.audio.as_ref().ok_or(ExportError::AudioLayout)?;
            let gain = loudness_gain(
                run.draft,
                run.request,
                settings,
                &mut audio,
                &mut |pass, done, total| {
                    let told = measured_share(MEASURED_OF_MOVIE, pass, done, total);
                    run.progress
                        .as_mut()
                        .is_none_or(|progress| progress(told, total))
                },
            )
            .map_err(|error| stop(run.mux, error))?;
            Some(AudioOut {
                encoder,
                master: Master::new(settings, gain)?,
                nests: Nests::new(),
            })
        }
        None => None,
    };
    let mut tracks = add_tracks(run.mux, run.request, output)?;
    let frames = match encode_pictures(
        &mut run,
        &mut *video,
        &mut audio_encoder,
        &mut tracks,
        &indexes,
        output,
        &mut audio,
    ) {
        Ok(frames) => frames,
        Err(error) => return Err(stop(run.mux, error)),
    };
    if let Err(error) = drain_encoders(
        run.mux,
        &mut *video,
        &mut audio_encoder,
        run.request.audio.as_ref(),
        &mut tracks,
    ) {
        return Err(stop(run.mux, error));
    }
    let finished = match finish_file(run.mux, &tracks) {
        Ok(finished) => finished,
        Err(error) => return Err(stop(run.mux, error)),
    };
    let sidecar = write_body(run.destination, run.request, sidecar_body)?;
    Ok(ExportResult {
        frames,
        output_width: output.0,
        output_height: output.1,
        finished,
        sidecar,
    })
}

/// Write only the timeline's sound over `request.range` into `mux`.
///
/// The mix is the one a movie carries, taken one frame window at a time at
/// `request.frame_rate`. The short side and the picture codec are not read.
/// `progress` hears the windows done and the windows in all, and stops the
/// export by returning false. With a loudness target the first
/// [`MEASURED_OF_SOUND`] percent is the measuring.
pub fn export_sound<M, F>(
    draft: &Draft,
    request: &ExportRequest,
    factory: &EncodeFactory,
    mux: &mut M,
    mut audio: F,
    progress: Option<&mut dyn FnMut(u64, u64) -> bool>,
) -> Result<cutlass_container::FinishedMux, ExportError>
where
    M: Mux,
    F: FnMut(&SegmentId, Micros, u32, u32) -> Result<ClipPcm, ExportError>,
{
    let settings = request.audio.as_ref().ok_or(ExportError::AudioLayout)?;
    validate_rate(request.frame_rate)?;
    check_audio(settings)?;
    if mux.family() != request.container {
        return Err(ExportError::Container);
    }
    let indexes = frame_indexes(request.frame_rate, &request.range)?;
    let mut encoder = open_audio(factory, request)?.ok_or(ExportError::AudioLayout)?;
    let mut progress = progress;
    let gain = loudness_gain(
        draft,
        request,
        settings,
        &mut audio,
        &mut |pass, done, total| {
            let told = measured_share(MEASURED_OF_SOUND, pass, done, total);
            progress.as_mut().is_none_or(|report| report(told, total))
        },
    )
    .map_err(|error| stop(mux, error))?;
    let measured = measured_part(settings, MEASURED_OF_SOUND);
    let mut master = Master::new(settings, gain)?;
    let stream = add_audio(mux, settings)?;
    let mut ticks = 0;
    let total = u64::try_from(indexes.len()).map_err(|_| ExportError::Limit)?;
    let mut nests = Nests::new();
    let written = (|| {
        for (done, index) in indexes.iter().enumerate() {
            let time = request
                .frame_rate
                .frame_start(*index)
                .ok_or(ExportError::FrameRate)?;
            let mixed = mix_window(draft, settings, request, time, &mut nests, &mut audio)?;
            let samples = master.run(mixed)?;
            push_sound(
                &mut *encoder,
                settings,
                samples,
                mux,
                stream.get(),
                &mut ticks,
            )?;
            if let Some(report) = progress.as_mut() {
                let done = u64::try_from(done + 1).map_err(|_| ExportError::Limit)?;
                if !report(written_share(measured, done, total), total) {
                    return Err(ExportError::Cancelled);
                }
            }
        }
        let rest = master.finish()?;
        push_sound(&mut *encoder, settings, rest, mux, stream.get(), &mut ticks)?;
        let packets = encoder.drain().map_err(ExportError::Encoder)?;
        write_packets(mux, stream.get(), &packets, &mut ticks)?;
        mux.interleave().map_err(ExportError::Mux)?;
        mux.finish(&[TrackDuration {
            track: stream,
            timescale: Timescale::new(settings.sample_rate),
            ticks,
        }])
        .map_err(|failed| ExportError::Mux(failed.reason().clone()))
    })();
    written.map_err(|error| stop(mux, error))
}

/// What [`measure_sound`] read: the levels of the mix as the request
/// masters it, and the gain its loudness target applied.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoundMeasure {
    pub levels: cutlass_audio::Levels,
    /// The gain, in dB, that brought the mix to the request's loudness
    /// target; 0 with no target, or when the mix is too short or too quiet
    /// to read.
    pub gain_db: f64,
}

/// Measure the mix a sound export of `request` would carry, taken one
/// frame window at a time as [`export_sound`] takes it: its loudness and
/// peaks after the request's loudness gain and limiter, before the file
/// clips it at full scale. A request with no ceiling and no loudness target
/// reads the mix as it sums. Nothing is encoded, and the codec and
/// container are not read. `progress` hears the windows done and the
/// windows in all, and stops the measuring by returning false. With a
/// loudness target the first [`MEASURED_OF_SOUND`] percent is finding the
/// gain.
pub fn measure_sound<F>(
    draft: &Draft,
    request: &ExportRequest,
    mut audio: F,
    progress: Option<&mut dyn FnMut(u64, u64) -> bool>,
) -> Result<SoundMeasure, ExportError>
where
    F: FnMut(&SegmentId, Micros, u32, u32) -> Result<ClipPcm, ExportError>,
{
    let settings = request.audio.as_ref().ok_or(ExportError::AudioLayout)?;
    validate_rate(request.frame_rate)?;
    check_audio(settings)?;
    let mut progress = progress;
    let gain_db = loudness_gain(
        draft,
        request,
        settings,
        &mut audio,
        &mut |pass, done, total| {
            let told = measured_share(MEASURED_OF_SOUND, pass, done, total);
            progress.as_mut().is_none_or(|report| report(told, total))
        },
    )?;
    let measured = measured_part(settings, MEASURED_OF_SOUND);
    let mut nests = Nests::new();
    let levels = measure_mastered(
        request,
        settings,
        gain_db,
        &mut |_, time| mix_window(draft, settings, request, time, &mut nests, &mut audio),
        &mut |done, total| {
            let told = written_share(measured, done, total);
            progress.as_mut().is_none_or(|report| report(told, total))
        },
    )?;
    Ok(SoundMeasure { levels, gain_db })
}

/// The mix of an export's windows, kept as it is first made so the passes of
/// a loudness target do not read every clip again. A mix past `room` bytes
/// is not kept.
struct KeptMix {
    windows: Vec<Pcm>,
    room: Option<usize>,
}

impl KeptMix {
    fn new(room: usize) -> Self {
        Self {
            windows: Vec::new(),
            room: Some(room),
        }
    }

    /// The window at `at`, counted from 0 and first asked for in order.
    fn window(
        &mut self,
        at: usize,
        make: impl FnOnce() -> Result<Pcm, ExportError>,
    ) -> Result<Pcm, ExportError> {
        if let Some(kept) = self.windows.get(at) {
            return Ok(kept.clone());
        }
        let made = make()?;
        if let Some(room) = self.room {
            let bytes = usize::try_from(made.samples)
                .unwrap_or(usize::MAX)
                .saturating_mul(made.layout.len())
                .saturating_mul(size_of::<f32>());
            self.room = room.checked_sub(bytes);
            if self.room.is_some() {
                self.windows.push(made.clone());
            } else {
                self.windows = Vec::new();
            }
        }
        Ok(made)
    }
}

/// The levels of the mix of `request` after a gain of `gain_db` and the
/// limiter `settings` name. `window` makes the mix of one frame's window,
/// by its place from 0 and its time. `progress` hears the windows done and the
/// windows in all, and stops the measuring by returning false.
fn measure_mastered(
    request: &ExportRequest,
    settings: &AudioExport,
    gain_db: f64,
    window: &mut dyn FnMut(usize, Micros) -> Result<Pcm, ExportError>,
    progress: &mut dyn FnMut(u64, u64) -> bool,
) -> Result<cutlass_audio::Levels, ExportError> {
    let weights: Vec<f64> = layout(settings.channels)?
        .channels()
        .iter()
        .map(|channel| cutlass_audio::channel_weight(*channel))
        .collect();
    let mut meter = cutlass_audio::Meter::new(settings.sample_rate, &weights)
        .map_err(|_| ExportError::AudioLayout)?;
    let mut master = Master::new(settings, gain_db)?;
    let indexes = frame_indexes(request.frame_rate, &request.range)?;
    let total = u64::try_from(indexes.len()).map_err(|_| ExportError::Limit)?;
    let measure = |meter: &mut cutlass_audio::Meter, pcm: Pcm| {
        meter
            .push(&floats(&pcm)?)
            .map_err(|error| ExportError::File(format!("the mix could not be measured: {error}")))
    };
    for (done, index) in indexes.iter().enumerate() {
        let time = request
            .frame_rate
            .frame_start(*index)
            .ok_or(ExportError::FrameRate)?;
        let mixed = window(done, time)?;
        measure(&mut meter, master.run(mixed)?)?;
        let done = u64::try_from(done + 1).map_err(|_| ExportError::Limit)?;
        if !progress(done, total) {
            return Err(ExportError::Cancelled);
        }
    }
    measure(&mut meter, master.finish()?)?;
    Ok(meter.levels())
}

/// The percent of the progress that measuring takes for `settings`: `part`
/// with a loudness target, none without.
fn measured_part(settings: &AudioExport, part: u64) -> u64 {
    if settings.loudness.is_some() { part } else { 0 }
}

/// How many of `total` steps to tell once measuring pass `pass`, from 0, has
/// done `done` of its windows. Each pass takes half of what is left of the
/// first `part` percent, so it always moves on and never reaches the end.
fn measured_share(part: u64, pass: usize, done: u64, total: u64) -> u64 {
    let part = total * part / 100;
    let left = part >> pass;
    part - left + (left - (left >> 1)) * done / total.max(1)
}

/// How many of `total` steps to tell once `done` of them are written after
/// measuring took the first `part` percent.
fn written_share(part: u64, done: u64, total: u64) -> u64 {
    let part = total * part / 100;
    part + (total - part) * done / total.max(1)
}

/// The gain, in dB, that brings the mix of `request` to the loudness
/// target `settings` name, the limiter after it: 0 with no target. The
/// mix is measured as it sums, the gain found, and the mix measured again
/// through that gain and the limiter, which takes some loudness off the
/// peaks; the gain is raised by what was lost, up to [`LOUDNESS_PASSES`]
/// times, until it lands within 0.1 LU; the gain that landed nearest is
/// the one taken. The mix is made once and kept for the passes, up to
/// [`KEPT_MIX_BYTES`]. A mix too short or too quiet to read (no integrated
/// loudness) is left at 0 dB, and no gain is past [`MAX_LOUDNESS_GAIN`].
/// `progress` hears the pass, from 0, its windows done and its windows in
/// all, and stops the measuring by returning false.
fn loudness_gain<F>(
    draft: &Draft,
    request: &ExportRequest,
    settings: &AudioExport,
    audio: &mut F,
    progress: &mut dyn FnMut(usize, u64, u64) -> bool,
) -> Result<f64, ExportError>
where
    F: FnMut(&SegmentId, Micros, u32, u32) -> Result<ClipPcm, ExportError>,
{
    let Some(target) = settings.loudness.map(f64::from) else {
        return Ok(0.0);
    };
    let raw = AudioExport {
        ceiling: None,
        ..settings.clone()
    };
    let read = |levels: cutlass_audio::Levels| levels.integrated.filter(|value| value.is_finite());
    let mut kept = KeptMix::new(KEPT_MIX_BYTES);
    let mut nests = Nests::new();
    let mut window = |at, time| {
        kept.window(at, || {
            mix_window(draft, settings, request, time, &mut nests, audio)
        })
    };
    let summed = measure_mastered(request, &raw, 0.0, &mut window, &mut |done, total| {
        progress(0, done, total)
    })?;
    let Some(loudness) = read(summed) else {
        return Ok(0.0);
    };
    let mut gain = (target - loudness).min(MAX_LOUDNESS_GAIN);
    if settings.ceiling.is_none() {
        return Ok(gain);
    }
    // Each dB of gain adds at most a dB of loudness, less as the limiter
    // takes more off the peaks: the next gain follows the slope the last
    // two passes found (a secant step), never steeper than one.
    let mut last = (0.0, loudness);
    // The gain that measured nearest the target, and how far off it was.
    let mut best: Option<(f64, f64)> = None;
    for pass in 1..=LOUDNESS_PASSES {
        let limited =
            measure_mastered(request, settings, gain, &mut window, &mut |done, total| {
                progress(pass, done, total)
            })?;
        let Some(limited) = read(limited) else {
            break;
        };
        let short = target - limited;
        if best.is_none_or(|(_, off)| short.abs() < off) {
            best = Some((gain, short.abs()));
        }
        if short.abs() < 0.1 {
            break;
        }
        let slope = if (gain - last.0).abs() > 1e-6 {
            ((limited - last.1) / (gain - last.0)).clamp(0.05, 1.0)
        } else {
            1.0
        };
        last = (gain, limited);
        gain = (gain + short / slope).min(MAX_LOUDNESS_GAIN);
    }
    Ok(best.map_or(gain, |(gain, _)| gain))
}

/// `pcm`'s samples as floats at full scale 1.0.
fn floats(pcm: &Pcm) -> Result<Vec<f32>, ExportError> {
    match pcm.as_f32() {
        Some(samples) => Ok(samples.to_vec()),
        None => Ok(pcm
            .as_i16()
            .ok_or(ExportError::AudioLayout)?
            .iter()
            .map(|sample| f32::from(*sample) / 32_768.0)
            .collect()),
    }
}

/// What an export does to its mix before coding it: one gain, then the
/// true-peak limiter, run over the whole range as one stream. With no gain
/// and no limiter the mix passes as it is.
struct Master {
    gain: f32,
    limiter: Option<cutlass_audio::Limiter>,
    rate: u32,
    layout: ChannelLayout,
}

impl Master {
    fn new(settings: &AudioExport, gain_db: f64) -> Result<Self, ExportError> {
        let limiter = settings
            .limiter_ceiling()
            .map(|ceiling| {
                cutlass_audio::Limiter::new(settings.sample_rate, settings.channels, ceiling)
            })
            .transpose()
            .map_err(|_| ExportError::Mastering)?;
        #[expect(clippy::cast_possible_truncation, reason = "a gain of f32 samples")]
        let gain = 10f64.powf(gain_db / 20.0) as f32;
        Ok(Self {
            gain,
            limiter,
            rate: settings.sample_rate,
            layout: layout(settings.channels)?,
        })
    }

    /// The mastered frames that are ready once `pcm`, the next window of
    /// the mix, is in. The limiter holds back a few milliseconds, which
    /// [`Self::finish`] lets out.
    fn run(&mut self, pcm: Pcm) -> Result<Pcm, ExportError> {
        if self.limiter.is_none() && (self.gain - 1.0).abs() < f32::EPSILON {
            return Ok(pcm);
        }
        let mut samples = floats(&pcm)?;
        for sample in &mut samples {
            *sample *= self.gain;
        }
        let Some(limiter) = self.limiter.as_mut() else {
            return self.pcm(samples);
        };
        let mut out = Vec::with_capacity(samples.len());
        limiter
            .push(&samples, &mut out)
            .map_err(|error| ExportError::File(format!("the mix could not be limited: {error}")))?;
        self.pcm(out)
    }

    /// The frames the limiter still holds, at the end of the range.
    fn finish(&mut self) -> Result<Pcm, ExportError> {
        let mut out = Vec::new();
        if let Some(limiter) = self.limiter.as_mut() {
            limiter.finish(&mut out);
        }
        self.pcm(out)
    }

    fn pcm(&self, samples: Vec<f32>) -> Result<Pcm, ExportError> {
        Pcm::from_f32(self.rate, self.layout.clone(), samples).map_err(|_| ExportError::AudioLayout)
    }
}

/// An export's sound encoder and the master its mix goes through first.
struct AudioOut {
    encoder: Box<dyn Encoder>,
    master: Master,
    /// The compound clips at another speed, followed from one video
    /// frame's sound to the next.
    nests: Nests,
}

/// Code `pcm` and write its packets; an empty piece, as the limiter's first
/// can be, is not sent to the encoder.
fn push_sound<M: Mux>(
    encoder: &mut dyn Encoder,
    settings: &AudioExport,
    pcm: Pcm,
    mux: &mut M,
    stream: u32,
    ticks: &mut i64,
) -> Result<(), ExportError> {
    if pcm.samples == 0 {
        return Ok(());
    }
    let pcm = coded_pcm(settings.codec, pcm)?;
    let packets = encoder
        .push(&AudioInput { pcm })
        .map_err(ExportError::Encoder)?;
    write_packets(mux, stream, &packets, ticks)
}

fn validate_rate(rate: FrameRate) -> Result<(), ExportError> {
    if rate.numerator == 0 || rate.denominator == 0 {
        Err(ExportError::FrameRate)
    } else {
        Ok(())
    }
}

fn first_index(rate: FrameRate, start: i64, end: i64) -> Result<Option<i64>, ExportError> {
    if start >= end || end <= 0 {
        return Ok(None);
    }
    let mut index = if start <= 0 {
        0
    } else {
        rate.frame_index(Micros(start))
            .ok_or(ExportError::FrameRate)?
    };
    for _ in 0..4 {
        let frame_start = rate.frame_start(index).ok_or(ExportError::FrameRate)?;
        if frame_start.0 >= end {
            return Ok(None);
        }
        if frame_start.0 >= start {
            return Ok(Some(index));
        }
        index = index.checked_add(1).ok_or(ExportError::Limit)?;
    }
    Err(ExportError::FrameRate)
}

fn last_index(rate: FrameRate, start: i64, end: i64) -> Result<Option<i64>, ExportError> {
    if end <= 0 {
        return Ok(None);
    }
    let index = rate
        .frame_index(Micros(end - 1))
        .ok_or(ExportError::FrameRate)?;
    let frame_start = rate.frame_start(index).ok_or(ExportError::FrameRate)?;
    if frame_start.0 >= start && frame_start.0 < end {
        Ok(Some(index))
    } else {
        Ok(None)
    }
}

fn draft_is_hdr(draft: &Draft) -> bool {
    if draft.color_space == 67 || draft.color_space == 2084 {
        return true;
    }
    draft.tracks.iter().any(|track| {
        track.segments.iter().any(|segment| {
            segment.hdr_vivid_settings.is_some()
                || segment
                    .hdr_settings
                    .as_ref()
                    .is_some_and(|hdr| hdr.mode != 0)
        })
    })
}

fn prepare_sidecar(
    draft: &Draft,
    request: &ExportRequest,
    destination: Option<&Path>,
) -> Result<Option<String>, ExportError> {
    let Some(sidecar) = &request.sidecar else {
        return Ok(None);
    };
    // The movie's clock starts at the first frame in the range.
    let end = request
        .range
        .start
        .0
        .saturating_add(request.range.duration.0);
    let origin = first_index(request.frame_rate, request.range.start.0, end)
        .ok()
        .flatten()
        .and_then(|first| request.frame_rate.frame_start(first))
        .unwrap_or(request.range.start);
    let body = sidecar_text_from(draft, &request.range, origin, sidecar.kind)?;
    let _ = file_name(sidecar.kind, &sidecar.name)?;
    match destination {
        Some(dir) if dir.is_dir() => Ok(Some(body)),
        _ => Err(ExportError::Path),
    }
}

fn write_body(
    destination: Option<&Path>,
    request: &ExportRequest,
    body: Option<String>,
) -> Result<Option<PathBuf>, ExportError> {
    let Some(body) = body else {
        return Ok(None);
    };
    let Some(sidecar) = &request.sidecar else {
        return Ok(None);
    };
    let Some(dir) = destination else {
        return Err(ExportError::Path);
    };
    let name = file_name(sidecar.kind, &sidecar.name)?;
    write_sidecar(dir, &name, &body).map(Some)
}

/// What a picture track carries before its first packet: a ProRes track
/// names its profile.
fn picture_extra(request: &ExportRequest) -> Vec<u8> {
    if request.codec == cutlass_codec::CodecId::Prores {
        request.prores.code().to_vec()
    } else {
        Vec::new()
    }
}

fn open_video(
    factory: &EncodeFactory,
    request: &ExportRequest,
    output: (u32, u32),
) -> Result<Box<dyn Encoder>, ExportError> {
    let mut params =
        CodecParams::with_format(request.codec, output.0, output.1, PixelFormat::Rgba8);
    params.bitrate = request.bitrate;
    params.constant_rate = request.constant_rate;
    tag_encoder(&mut params);
    if request.codec == cutlass_codec::CodecId::Prores {
        params.extra = request.prores.code().to_vec();
    }
    factory.open(&params).map_err(ExportError::Encoder)
}

fn open_audio(
    factory: &EncodeFactory,
    request: &ExportRequest,
) -> Result<Option<Box<dyn Encoder>>, ExportError> {
    let Some(audio) = &request.audio else {
        return Ok(None);
    };
    let mut params = CodecParams::audio(audio.codec, audio.sample_rate, layout(audio.channels)?);
    params.bitrate = audio.bitrate;
    // An MP3 at a named bitrate is that bitrate in every frame.
    params.constant_rate = audio.codec == cutlass_codec::CodecId::Mp3;
    if integer_sound(audio.codec) {
        // A WAV holds 16-bit samples, and so does an exported FLAC.
        params.sample_format = Some(cutlass_encode::SampleFormat::I16);
    }
    if audio.codec == cutlass_codec::CodecId::Alac {
        // Lossless keeps the float mix at 24 bits.
        params.sample_format = Some(cutlass_encode::SampleFormat::F32);
    }
    factory
        .open(&params)
        .map(Some)
        .map_err(ExportError::Encoder)
}

fn layout(channels: u16) -> Result<ChannelLayout, ExportError> {
    match channels {
        1 => Ok(ChannelLayout::mono()),
        2 => Ok(ChannelLayout::stereo()),
        _ => Err(ExportError::AudioLayout),
    }
}

fn add_tracks<M: Mux>(
    mux: &mut M,
    request: &ExportRequest,
    output: (u32, u32),
) -> Result<TrackTicks, ExportError> {
    let size = FrameSize::try_new(output.0, output.1).map_err(|_| ExportError::Canvas)?;
    let video = mux
        .add_stream(NewStream {
            params: StreamParams::video(
                StreamCodec::Known(request.codec),
                size,
                picture_extra(request),
            )
            .with_color(track_color(request.codec)),
            timescale: Timescale::new(request.frame_rate.numerator),
            language: None,
        })
        .map_err(ExportError::Mux)?;
    let audio = match &request.audio {
        Some(audio) => Some(add_audio(mux, audio)?),
        None => None,
    };
    Ok(TrackTicks {
        video,
        audio,
        video_scale: request.frame_rate.numerator,
        audio_scale: request
            .audio
            .as_ref()
            .map(|audio| audio.sample_rate)
            .unwrap_or(0),
        video_ticks: 0,
        audio_ticks: 0,
    })
}

fn add_audio<M: Mux>(mux: &mut M, audio: &AudioExport) -> Result<TrackId, ExportError> {
    let params = StreamParams::try_audio(
        StreamCodec::Known(audio.codec),
        audio.sample_rate,
        audio.channels,
        Vec::new(),
    )
    .map_err(|_| ExportError::AudioLayout)?;
    mux.add_stream(NewStream {
        params,
        timescale: Timescale::new(audio.sample_rate),
        language: None,
    })
    .map_err(ExportError::Mux)
}

/// The drawn pictures that may wait for the encoder, beside the one it has
/// and the one being drawn. Each is a canvas of RGBA, 33 MB at 4K, and a
/// phone's memory is short, so a phone keeps none waiting.
const PICTURES_WAITING: usize = if cfg!(any(target_os = "ios", target_os = "android")) {
    0
} else {
    1
};

/// One drawn picture on its way to the encoder.
struct Drawn {
    /// Its frame on the timeline.
    index: i64,
    /// The size of the pixels: the canvas's, or the output's for a picture
    /// drawn larger than the canvas.
    size: (u32, u32),
    /// RGBA, or NV12 when `nv12` is set.
    pixels: Vec<u8>,
    nv12: bool,
}

/// What the encoder gave when it took one picture. An encoder may hold
/// pictures back, so the packets can be an earlier picture's.
type Coded = Result<Vec<AccessPacket>, ExportError>;

/// What a run of pictures keeps from one to the next: the canvas they are
/// drawn on, with the buffer it is read back through, and the memory of the
/// pictures the encoder is done with. Made anew for each picture, a 4K
/// export took a texture, a buffer and a block of memory of 33 MB each from
/// the system every frame, and filling fresh memory cost more than the
/// copy of the picture.
#[derive(Default)]
struct Kept {
    canvas: Option<Canvas>,
    /// No more of these than the pictures between the drawing and the
    /// encoder: each was one of them, and each picture drawn takes one.
    spare: Vec<Vec<u8>>,
    /// The size whose pictures are read back as NV12, for an encoder that
    /// takes it: the GPU converts them and a third as many bytes and a bit
    /// are copied off it, 12 MB in place of 33 MB at 3840 by 2160. `None`
    /// reads every picture as RGBA.
    nv12: Option<(u32, u32)>,
}

impl Kept {
    /// The canvas to draw a picture of `size` on: the one before's when
    /// that was its size.
    fn canvas(&mut self, renderer: &Renderer, size: (u32, u32)) -> Result<&Canvas, ExportError> {
        if self
            .canvas
            .as_ref()
            .is_none_or(|canvas| canvas.size() != size)
        {
            // The old one goes first, so two are never held at once.
            self.canvas = None;
            self.canvas = Some(renderer.canvas(size.0, size.1).map_err(drawing)?);
        }
        self.canvas
            .as_ref()
            .ok_or_else(|| ExportError::Picture("canvas size".to_owned()))
    }

    /// Take back the memory of a picture the encoder is done with. It is
    /// kept only while a canvas is read back into it: pictures composed on
    /// the CPU come in memory of their own.
    fn give_back(&mut self, picture: Vec<u8>) {
        if self.canvas.is_some() && picture.capacity() > 0 {
            self.spare.push(picture);
        }
    }
}

/// What turns a drawn picture into the encoder's picture.
#[derive(Clone, Copy)]
struct Encoding {
    /// The frame the file's clock starts at: the range's first, as its
    /// sound does.
    origin: i64,
    output: (u32, u32),
    rate: FrameRate,
}

impl Encoding {
    /// `drawn` brought to the output's size and given to `video`, with the
    /// memory its pixels were in, for the next picture to be drawn in.
    fn coded(self, video: &mut dyn Encoder, drawn: Drawn) -> (Coded, Vec<u8>) {
        let (width, height) = drawn.size;
        if drawn.nv12 {
            return self.pushed_nv12(video, drawn);
        }
        if (width, height) == self.output {
            return self.pushed(video, drawn.index, drawn.pixels);
        }
        let coded = scale_rgba(width, height, &drawn.pixels, self.output.0, self.output.1)
            .and_then(|scaled| self.pushed(video, drawn.index, scaled).0);
        (coded, drawn.pixels)
    }

    /// The time in the file of the picture of frame `index`.
    fn time(self, index: i64) -> Result<FrameTime, ExportError> {
        index
            .checked_sub(self.origin)
            .ok_or(ExportError::Limit)
            .and_then(|shown| video_time(self.rate, shown))
    }

    /// `drawn`, an NV12 picture, given to `video` as it is, and its
    /// memory handed back. It is of the output's size: only a run whose
    /// every picture is drawn at that size asks for NV12.
    fn pushed_nv12(self, video: &mut dyn Encoder, drawn: Drawn) -> (Coded, Vec<u8>) {
        if drawn.size != self.output {
            let size = ExportError::Picture("canvas size".to_owned());
            return (Err(size), drawn.pixels);
        }
        let timing = match self.time(drawn.index) {
            Ok(timing) => timing,
            Err(error) => return (Err(error), drawn.pixels),
        };
        match Nv12Frame::new(drawn.size.0, drawn.size.1, drawn.pixels, timing) {
            Ok(picture) => {
                let coded = video.push_nv12(&picture).map_err(ExportError::Encoder);
                (coded, picture.into_bytes())
            }
            Err(error) => (Err(ExportError::Encoder(error)), Vec::new()),
        }
    }

    /// `rgba`, of the output's size, given to `video` as frame `index`,
    /// and handed back.
    fn pushed(self, video: &mut dyn Encoder, index: i64, rgba: Vec<u8>) -> (Coded, Vec<u8>) {
        let timing = match self.time(index) {
            Ok(timing) => timing,
            Err(error) => return (Err(error), rgba),
        };
        let picture = CpuFrame::new(
            self.output.0,
            self.output.1,
            PixelFormat::Rgba8,
            rgba,
            timing,
        );
        let input = match picture {
            Ok(picture) => FrameInput::Cpu(picture),
            Err(error) => return (Err(ExportError::Encoder(error)), Vec::new()),
        };
        let coded = video.push_frame(&input).map_err(ExportError::Encoder);
        match input {
            FrameInput::Cpu(picture) => (coded, picture.into_bytes()),
            FrameInput::Platform(_) => (coded, Vec::new()),
        }
    }
}

/// The part of an export that stays on the thread that asked for it: the
/// file, the sound, and the progress told.
struct Written<'w, 'r, D, M, F> {
    run: &'w mut ExportRun<'r, D, M>,
    audio_encoder: &'w mut Option<AudioOut>,
    tracks: &'w mut TrackTicks,
    audio: &'w mut F,
    frames: Vec<ExportedFrame>,
    measured: u64,
    total: u64,
}

impl<D, M, F> Written<'_, '_, D, M, F>
where
    D: Device,
    M: Mux,
    F: FnMut(&SegmentId, Micros, u32, u32) -> Result<ClipPcm, ExportError>,
{
    /// What follows a picture's encoding: its packets go to the file, then
    /// the sound under it, and the progress is told.
    fn settle(
        &mut self,
        index: i64,
        frame: ExportedFrame,
        coded: Coded,
    ) -> Result<(), ExportError> {
        write_packets(
            self.run.mux,
            self.tracks.video.get(),
            &coded?,
            &mut self.tracks.video_ticks,
        )?;
        self.frames.push(frame);
        encode_audio_window(self.run, self.audio_encoder, self.tracks, index, self.audio)?;
        if let Some(progress) = self.run.progress.as_mut() {
            let done = u64::try_from(self.frames.len()).map_err(|_| ExportError::Limit)?;
            if !progress(written_share(self.measured, done, self.total), self.total) {
                return Err(ExportError::Cancelled);
            }
        }
        Ok(())
    }
}

/// Each frame's picture, then the sound under it, so the file holds them
/// side by side and a player reads both from one place.
///
/// The pictures are drawn on this thread and encoded on another, so one is
/// drawn while the one before it is encoded. The file is the one a single
/// thread writes doing each step in turn, and so is the first thing that
/// goes wrong.
fn encode_pictures<D, M, F>(
    run: &mut ExportRun<'_, D, M>,
    video: &mut dyn Encoder,
    audio_encoder: &mut Option<AudioOut>,
    tracks: &mut TrackTicks,
    indexes: &[i64],
    output: (u32, u32),
    audio: &mut F,
) -> Result<Vec<ExportedFrame>, ExportError>
where
    D: Device,
    M: Mux,
    F: FnMut(&SegmentId, Micros, u32, u32) -> Result<ClipPcm, ExportError>,
{
    let total = u64::try_from(indexes.len()).map_err(|_| ExportError::Limit)?;
    let measured = run
        .request
        .audio
        .as_ref()
        .map_or(0, |settings| measured_part(settings, MEASURED_OF_MOVIE));
    let encoding = Encoding {
        origin: indexes.first().copied().unwrap_or(0),
        output,
        rate: run.request.frame_rate,
    };
    let mut file = Written {
        run,
        audio_encoder,
        tracks,
        audio,
        frames: Vec::with_capacity(indexes.len()),
        measured,
        total,
    };
    let mut clips = OpenClips::new();
    let mut kept = Kept {
        nv12: read_as_nv12(file.run.draft, file.run.renderer, &*video, output),
        ..Kept::default()
    };
    let two_threads = if one_thread() {
        None
    } else {
        let mut drawing = Drawing {
            encoding,
            indexes,
            clips: &mut clips,
            kept: &mut kept,
        };
        on_two_threads(&mut file, &mut *video, &mut drawing)
    };
    match two_threads {
        Some(written) => written?,
        // The encoder's thread did not start, and nothing is drawn yet:
        // each step in turn on this one.
        None => {
            for index in indexes {
                let (frame, drawn) =
                    drawn_picture(file.run, *index, output, &mut clips, &mut kept)?;
                let (coded, spare) = encoding.coded(video, drawn);
                kept.give_back(spare);
                file.settle(*index, frame, coded)?;
            }
        }
    }
    Ok(file.frames)
}

/// The size whose pictures this export reads back as NV12, if it does
/// ([`Kept::nv12`]): `video` takes NV12, the pictures are drawn on a GPU
/// that reads a canvas back that way, and the file is of the canvas's
/// size, so every picture is drawn at the size it is written at. A file
/// smaller than the canvas is averaged down from RGBA, and one larger has
/// pictures drawn at either size, so both stay RGBA.
fn read_as_nv12(
    draft: &Draft,
    renderer: Option<&Renderer>,
    video: &dyn Encoder,
    output: (u32, u32),
) -> Option<(u32, u32)> {
    let canvas = (
        u32::try_from(draft.canvas_config.width).ok()?,
        u32::try_from(draft.canvas_config.height).ok()?,
    );
    (canvas == output && video.takes_nv12() && renderer?.reads_nv12(output.0, output.1))
        .then_some(output)
}

/// Whether this export keeps to one thread. Only a test asks for that, to
/// hold the file two threads write against it.
fn one_thread() -> bool {
    #[cfg(test)]
    {
        ONE_THREAD.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        false
    }
}

#[cfg(test)]
thread_local! {
    // Set by a test for the exports it runs on its own thread.
    static ONE_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// What the drawing side of an export on two threads works from.
struct Drawing<'d> {
    encoding: Encoding,
    indexes: &'d [i64],
    clips: &'d mut OpenClips,
    kept: &'d mut Kept,
}

/// What the encoder's thread answers a picture with: what the encoder gave,
/// and the memory the picture was in.
type Answer = (Coded, Vec<u8>);

/// Draw each of the indexes on this thread while one more encodes the
/// picture before it, and write each as [`Written::settle`] does, in order.
/// `None` when that thread did not start, with nothing drawn.
fn on_two_threads<D, M, F>(
    file: &mut Written<'_, '_, D, M, F>,
    video: &mut dyn Encoder,
    drawing: &mut Drawing<'_>,
) -> Option<Result<(), ExportError>>
where
    D: Device,
    M: Mux,
    F: FnMut(&SegmentId, Micros, u32, u32) -> Result<ClipPcm, ExportError>,
{
    let encoding = drawing.encoding;
    std::thread::scope(|scope| {
        let (to_encoder, drawn) = std::sync::mpsc::sync_channel::<Drawn>(PICTURES_WAITING);
        let (to_file, coded) = std::sync::mpsc::channel::<Answer>();
        let started = std::thread::Builder::new()
            .name("cutlass-export-encode".to_owned())
            .spawn_scoped(scope, move || {
                for picture in drawn {
                    let answer = encoding.coded(video, picture);
                    let failed = answer.0.is_err();
                    // Nothing is encoded after a picture that failed, as
                    // nothing was when one thread did both.
                    if to_file.send(answer).is_err() || failed {
                        return;
                    }
                }
            });
        if let Err(error) = started {
            cutlass_logger::warn!("the export's encoder thread did not start: {error}");
            return None;
        }
        Some(drawn_ahead(file, to_encoder, &coded, drawing))
    })
}

/// The drawing side of [`on_two_threads`]: each picture goes to
/// `to_encoder`, and what comes back on `coded`, one answer a picture in
/// the order they went, is settled. Both ends are let go of on the way
/// out, which is what ends the encoder's thread.
fn drawn_ahead<D, M, F>(
    file: &mut Written<'_, '_, D, M, F>,
    to_encoder: SyncSender<Drawn>,
    coded: &Receiver<Answer>,
    drawing: &mut Drawing<'_>,
) -> Result<(), ExportError>
where
    D: Device,
    M: Mux,
    F: FnMut(&SegmentId, Micros, u32, u32) -> Result<ClipPcm, ExportError>,
{
    let output = drawing.encoding.output;
    // The pictures the encoder has and has not answered for, oldest first.
    let mut waiting = VecDeque::new();
    let mut undrawn = None;
    for index in drawing.indexes {
        // What the encoder has finished is written while it goes on, and
        // the next picture is drawn in the memory of one it is done with.
        while let Ok((answer, spare)) = coded.try_recv() {
            drawing.kept.give_back(spare);
            if let Some((index, frame)) = waiting.pop_front() {
                file.settle(index, frame, answer)?;
            }
        }
        match drawn_picture(file.run, *index, output, drawing.clips, drawing.kept) {
            Ok((frame, drawn)) => {
                // The encoder's thread leaves only after a picture that
                // failed, and that answer is read below.
                if to_encoder.send(drawn).is_err() {
                    break;
                }
                waiting.push_back((*index, frame));
            }
            Err(error) => {
                undrawn = Some(error);
                break;
            }
        }
    }
    drop(to_encoder);
    // The pictures before one that could not be drawn come before it in
    // the file, and what went wrong with one of them comes first too.
    while let Some((index, frame)) = waiting.pop_front() {
        let answer = coded.recv().map_or(
            Err(ExportError::Encoder(
                cutlass_codec::access::CodecError::InvalidApi {
                    what: "the encoder's thread stopped",
                },
            )),
            |(answer, _)| answer,
        );
        file.settle(index, frame, answer)?;
    }
    undrawn.map_or(Ok(()), Err)
}

/// The picture of frame `index`, drawn, with what the file's caller is
/// told of it.
fn drawn_picture<D, M>(
    run: &mut ExportRun<'_, D, M>,
    index: i64,
    output: (u32, u32),
    clips: &mut OpenClips,
    kept: &mut Kept,
) -> Result<(ExportedFrame, Drawn), ExportError>
where
    D: Device,
    M: Mux,
{
    let time = run
        .request
        .frame_rate
        .frame_start(index)
        .ok_or(ExportError::FrameRate)?;
    let ready = Micros(
        time.0
            .checked_add(run.request.late_by)
            .ok_or(ExportError::Range)?,
    );
    // An export only goes forward: a clip the movie has passed is closed,
    // so a movie of photos does not hold them all to its last frame.
    clips.forward_to(time);
    let evaluated = evaluated_frame(FrameInputs {
        draft: run.draft,
        device: run.device,
        time,
        ready_at: ready,
        media: run.readers,
        clips,
        root: run.root,
        fonts: run.fonts,
        renderer: run.renderer,
        output: Some(output),
        kept: Some(kept),
    })?;
    Ok((
        evaluated.frame,
        Drawn {
            index,
            size: evaluated.size,
            pixels: evaluated.pixels,
            nv12: evaluated.nv12,
        },
    ))
}

/// The sound of frame `index`'s window, when the export has sound.
fn encode_audio_window<D, M, F>(
    run: &mut ExportRun<'_, D, M>,
    audio_encoder: &mut Option<AudioOut>,
    tracks: &mut TrackTicks,
    index: i64,
    audio: &mut F,
) -> Result<(), ExportError>
where
    D: Device,
    M: Mux,
    F: FnMut(&SegmentId, Micros, u32, u32) -> Result<ClipPcm, ExportError>,
{
    let Some(out) = audio_encoder.as_mut() else {
        return Ok(());
    };
    let Some(settings) = run.request.audio.as_ref() else {
        return Ok(());
    };
    let Some(stream) = tracks.audio else {
        return Ok(());
    };
    let time = run
        .request
        .frame_rate
        .frame_start(index)
        .ok_or(ExportError::FrameRate)?;
    let mixed = mix_window(
        run.draft,
        settings,
        run.request,
        time,
        &mut out.nests,
        audio,
    )?;
    let samples = out.master.run(mixed)?;
    push_sound(
        &mut *out.encoder,
        settings,
        samples,
        run.mux,
        stream.get(),
        &mut tracks.audio_ticks,
    )
}

struct FrameInputs<'a, D> {
    draft: &'a Draft,
    device: &'a mut D,
    time: Micros,
    ready_at: Micros,
    media: &'a ReaderFactory,
    clips: &'a mut OpenClips,
    root: Option<&'a Path>,
    fonts: &'a dyn Fonts,
    renderer: Option<&'a Renderer>,
    /// The size the picture is written at, when it is not the canvas's.
    output: Option<(u32, u32)>,
    /// What a run of pictures keeps between them. `None` for one picture.
    kept: Option<&'a mut Kept>,
}

/// The size `renderer` draws a `canvas` sized picture at when it is written
/// at `output`: that size when it is larger, so a clip with more pixels
/// than the canvas, a title and a shape show them. A smaller one is drawn
/// at the canvas's and averaged down, and so is one past what the GPU's
/// textures hold or past the longest edge a picture read back may have
/// ([`cutlass_gpu::MAX_EDGE`]): its pixels are repeated, as before.
fn drawn_size(
    renderer: Option<&Renderer>,
    canvas: (u32, u32),
    output: Option<(u32, u32)>,
) -> (u32, u32) {
    match (renderer, output) {
        (Some(renderer), Some(output))
            if output.0 > canvas.0
                && output.1 > canvas.1
                && output.0.max(output.1)
                    <= renderer
                        .device()
                        .limits()
                        .max_texture_dimension_2d
                        .min(cutlass_gpu::MAX_EDGE) =>
        {
            output
        }
        _ => canvas,
    }
}

fn evaluated_frame<D: Device>(input: FrameInputs<'_, D>) -> Result<Evaluated, ExportError> {
    let FrameInputs {
        draft,
        device,
        time,
        ready_at,
        media,
        clips,
        root,
        fonts,
        renderer,
        output,
        kept,
    } = input;
    let width = u32::try_from(draft.canvas_config.width).map_err(|_| ExportError::Canvas)?;
    let height = u32::try_from(draft.canvas_config.height).map_err(|_| ExportError::Canvas)?;
    let canvas = (width, height);
    let larger = drawn_size(renderer, canvas, output);
    let snapshot = Snapshot::with_fonts(draft, fonts);
    let mut size = canvas;
    let picture = match renderer {
        Some(renderer) => {
            // A frame with work counted in pixels (a grain, a sharpening,
            // outlines) is drawn at the canvas's size and its pixels
            // repeated, so it looks as the preview and a canvas sized
            // export show it. Which a frame is shows only in its layers,
            // and titles are laid out for the size chosen, so the choice
            // starts as the frame before's and the layers are made again
            // when it was wrong: at the first frame and where such work
            // starts or stops.
            size = if clips.shown_scale() > 1.0 {
                larger
            } else {
                canvas
            };
            let mut layers = None;
            for _ in 0..2 {
                clips.set_shown_scale(f64::from(size.0) / f64::from(width.max(1)));
                let made = layers_in(&snapshot, time, device, media, clips, 0, root)
                    .map_err(|error| map_eval(draft, error))?;
                let right = if made.works_in_pixels() {
                    canvas
                } else {
                    larger
                };
                let settled = right == size;
                size = right;
                if settled {
                    layers = Some(made);
                    break;
                }
            }
            let layers = match layers {
                Some(layers) => layers,
                None => {
                    return Err(ExportError::Picture(
                        "the frame's layers changed".to_owned(),
                    ));
                }
            };
            match kept {
                Some(kept) => drawn(renderer, &layers, size, kept)?,
                None => drawn(renderer, &layers, size, &mut Kept::default())?,
            }
        }
        None => {
            clips.set_shown_scale(1.0);
            let frame = frame_in(&snapshot, time, device, media, clips, 0, root)
                .map_err(|error| map_eval(draft, error))?;
            Read { frame, nv12: false }
        }
    };
    // A clip whose file is there and did not open was left out of this
    // picture: the file would show a hole where the draft has a clip.
    if let Some(failed) = clips.take_failed().into_iter().next() {
        return Err(ExportError::Picture(format!(
            "clip {} did not open {}: {}",
            failed.segment.as_str(),
            failed.path.display(),
            failed.cause
        )));
    }
    let nv12 = picture.nv12;
    let picture = if nv12 {
        // The export's clock keeps a late picture, as it does below, and
        // what it checks of one is that it is as long as RGBA.
        picture.frame
    } else {
        wait_export_frame::<D::Error>(time, ready_at, picture.frame)
            .map_err(|error| map_eval(draft, error))?
    };
    if (picture.extent.width, picture.extent.height) != size {
        return Err(ExportError::Picture("canvas size".to_owned()));
    }
    Ok(Evaluated {
        frame: ExportedFrame {
            time,
            width,
            height,
        },
        size,
        pixels: picture.rgba,
        nv12,
    })
}

/// The picture at `time` as an export draws it: canvas-sized RGBA, with its
/// width and height.
pub(crate) fn still_rgba<D: Device>(
    draft: &Draft,
    device: &mut D,
    time: Micros,
    media: &ReaderFactory,
    root: Option<&Path>,
    fonts: &dyn Fonts,
    renderer: Option<&Renderer>,
) -> Result<(u32, u32, Vec<u8>), ExportError> {
    let mut clips = OpenClips::new();
    let evaluated = evaluated_frame(FrameInputs {
        draft,
        device,
        time,
        ready_at: time,
        media,
        clips: &mut clips,
        root,
        fonts,
        renderer,
        output: None,
        kept: None,
    })?;
    Ok((
        evaluated.frame.width,
        evaluated.frame.height,
        evaluated.pixels,
    ))
}

/// The most pixels a small picture's canvas and its photos have on their
/// longer edge: enough to shrink a card from, and what preview draws from.
const SMALL_EDGE: u32 = 2048;

/// The picture at `time` as [`still_rgba`] draws it, for a card that keeps
/// at most `rows` rows of it: a canvas longer than [`SMALL_EDGE`] is drawn
/// at that length, and photos are made no longer. The canvas can be as large
/// as its largest photo, and a full picture of a 64 megapixel one takes
/// gigabytes, more than a phone lets an app have. Without a `renderer` the
/// canvas keeps its size, as the CPU draws at no other.
pub(crate) fn small_rgba(
    sources: &MovieSources<'_>,
    time: Micros,
    rows: u32,
) -> Result<(u32, u32, Vec<u8>), ExportError> {
    let mut clips = OpenClips::new();
    clips.set_still_edge(SMALL_EDGE);
    let mut device = SoftwareDevice::new();
    let Some(renderer) = sources.renderer else {
        let evaluated = evaluated_frame(FrameInputs {
            draft: sources.draft,
            device: &mut device,
            time,
            ready_at: time,
            media: sources.readers,
            clips: &mut clips,
            root: sources.root,
            fonts: sources.fonts,
            renderer: None,
            output: None,
            kept: None,
        })?;
        return Ok((
            evaluated.frame.width,
            evaluated.frame.height,
            evaluated.pixels,
        ));
    };
    let snapshot = Snapshot::with_fonts(sources.draft, sources.fonts);
    let layers = layers_in(
        &snapshot,
        time,
        &mut device,
        sources.readers,
        &mut clips,
        0,
        sources.root,
    )
    .map_err(|error| map_eval(sources.draft, error))?;
    let (width, height) = small_size(layers.width, layers.height, rows);
    let canvas = renderer.canvas(width, height).map_err(drawing)?;
    renderer
        .draw_frame_scaled(&canvas, &layers)
        .map_err(drawing)?;
    let rgba = renderer.read(&canvas).map_err(drawing)?;
    Ok((width, height, rgba))
}

/// `width` by `height` brought down to [`SMALL_EDGE`] on its longer edge,
/// or to `rows` rows when that is larger; never made larger.
fn small_size(width: u32, height: u32, rows: u32) -> (u32, u32) {
    let share = |to: u32, from: u32| f64::from(to) / f64::from(from.max(1));
    let scale = share(SMALL_EDGE, width.max(height)).max(share(rows, height));
    if scale >= 1.0 {
        return (width, height);
    }
    cutlass_render::preview_size((width, height), scale)
}

/// A picture as it was read back or composed.
struct Read {
    /// Its size and its bytes, which are NV12 and not RGBA when `nv12` is
    /// set.
    frame: Frame,
    nv12: bool,
}

/// `layers` drawn on the GPU at `size` and read back, on the canvas and
/// into the memory `kept` has from the pictures before: as NV12 when the
/// run asked for that of pictures of this size, and as RGBA if not.
fn drawn(
    renderer: &Renderer,
    layers: &cutlass_eval::FrameLayers,
    size: (u32, u32),
    kept: &mut Kept,
) -> Result<Read, ExportError> {
    let mut pixels = kept.spare.pop().unwrap_or_default();
    let nv12 = kept.nv12 == Some(size);
    let canvas = kept.canvas(renderer, size)?;
    renderer
        .draw_frame_scaled(canvas, layers)
        .map_err(drawing)?;
    if nv12 {
        renderer.read_nv12_into(canvas, &mut pixels)
    } else {
        renderer.read_into(canvas, &mut pixels)
    }
    .map_err(drawing)?;
    Ok(Read {
        frame: Frame {
            extent: Extent {
                width: size.0,
                height: size.1,
            },
            rgba: pixels,
        },
        nv12,
    })
}

fn drawing(error: RenderError) -> ExportError {
    ExportError::Picture(error.to_string())
}

fn map_eval<E: std::fmt::Display>(draft: &Draft, error: EvalError<E>) -> ExportError {
    match error {
        EvalError::Canvas => ExportError::Canvas,
        EvalError::Wait => ExportError::Wait,
        EvalError::Compose(error) => ExportError::Picture(error.to_string()),
        EvalError::Model(clip) => no_gpu(cutlass_eval::model_name(draft, &clip)),
    }
}

/// The time of the file's frame `index`, counted from the file's first.
pub(crate) fn video_time(rate: FrameRate, index: i64) -> Result<FrameTime, ExportError> {
    let duration = i64::from(rate.denominator);
    let pts = index.checked_mul(duration).ok_or(ExportError::Limit)?;
    FrameTime::new(pts, duration, rate.numerator).map_err(|_| ExportError::FrameRate)
}

fn mix_window<F>(
    draft: &Draft,
    settings: &AudioExport,
    request: &ExportRequest,
    time: Micros,
    nests: &mut Nests,
    audio: &mut F,
) -> Result<Pcm, ExportError>
where
    F: FnMut(&SegmentId, Micros, u32, u32) -> Result<ClipPcm, ExportError>,
{
    let next = request
        .frame_rate
        .frame_start(
            request
                .frame_rate
                .frame_index(time)
                .ok_or(ExportError::FrameRate)?
                .checked_add(1)
                .ok_or(ExportError::Limit)?,
        )
        .ok_or(ExportError::FrameRate)?;
    let range_end = request
        .range
        .start
        .0
        .checked_add(request.range.duration.0)
        .ok_or(ExportError::Range)?;
    let end = next.0.min(range_end);
    let frames = samples_between(time.0, end, settings.sample_rate)?;
    if frames > MAX_SAMPLES_PER_FRAME {
        return Err(ExportError::Limit);
    }
    let mut source_error = None;
    let mixed = audio_slice_kept(
        &Snapshot::new(draft),
        time,
        // The export's limiter is its master's, run across the windows.
        MixWindow {
            rate: settings.sample_rate,
            limiter: 0,
            frames,
        },
        ClockKind::Export,
        // A compound clip at another speed runs on from the frame before.
        nests,
        |segment, when, count, rate| match audio(segment, when, count, rate) {
            Ok(pcm) => Ok(pcm),
            Err(error) => {
                source_error = Some(error);
                Err(AudioError::Source)
            }
        },
    );
    if let Some(error) = source_error {
        return Err(error);
    }
    let mixed = mixed.map_err(ExportError::Audio)?;
    if mixed.pcm.samples == 0 {
        silence(settings.sample_rate, settings.channels, frames)
    } else {
        to_channels(mixed.pcm, settings.channels)
    }
}

/// PCM and FLAC take the mix as 16-bit integers, clipped at full scale.
fn integer_sound(codec: cutlass_codec::CodecId) -> bool {
    matches!(
        codec,
        cutlass_codec::CodecId::Pcm | cutlass_codec::CodecId::Flac
    )
}

/// The mix as `codec` takes it: 16-bit for PCM and FLAC, floats for the
/// rest, and clipped at full scale either way. Loud clips sum past full
/// scale, and an encoder refuses such a sample, which failed the export.
/// A sample that is not a number is left for the encoder to refuse, except
/// for ALAC, which takes silence there.
fn coded_pcm(codec: cutlass_codec::CodecId, pcm: Pcm) -> Result<Pcm, ExportError> {
    if integer_sound(codec) {
        return to_i16(pcm);
    }
    let silent_nan = codec == cutlass_codec::CodecId::Alac;
    match pcm.as_f32() {
        Some(samples) if samples.iter().any(|sample| !(-1.0..=1.0).contains(sample)) => {
            let clipped = samples
                .iter()
                .map(|sample| {
                    if sample.is_nan() && silent_nan {
                        0.0
                    } else {
                        sample.clamp(-1.0, 1.0)
                    }
                })
                .collect();
            Pcm::from_f32(pcm.rate, pcm.layout.clone(), clipped)
                .map_err(|_| ExportError::AudioLayout)
        }
        _ => Ok(pcm),
    }
}

fn to_i16(pcm: Pcm) -> Result<Pcm, ExportError> {
    if pcm.as_i16().is_some() {
        return Ok(pcm);
    }
    let samples = pcm
        .as_f32()
        .ok_or(ExportError::AudioLayout)?
        .iter()
        .map(|sample| (sample.clamp(-1.0, 1.0) * 32_767.0).round() as i16)
        .collect();
    Pcm::from_i16(pcm.rate, pcm.layout.clone(), samples).map_err(|_| ExportError::AudioLayout)
}

/// `pcm` with `channels` channels, as the encoder was opened: mono is copied
/// to both sides, and stereo is averaged down to one.
fn to_channels(pcm: Pcm, channels: u16) -> Result<Pcm, ExportError> {
    let wanted = layout(channels)?;
    if pcm.layout == wanted {
        return Ok(pcm);
    }
    let from = pcm.layout.len();
    let samples: Vec<f32> = match pcm.as_f32() {
        Some(samples) => samples.to_vec(),
        None => pcm
            .as_i16()
            .ok_or(ExportError::AudioLayout)?
            .iter()
            .map(|sample| f32::from(*sample) / 32_768.0)
            .collect(),
    };
    let mixed: Vec<f32> = match (from, channels) {
        (1, 2) => samples
            .iter()
            .flat_map(|sample| [*sample, *sample])
            .collect(),
        (2, 1) => samples
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[left, right]| (left + right) / 2.0)
            .collect(),
        _ => return Err(ExportError::AudioLayout),
    };
    Pcm::from_f32(pcm.rate, wanted, mixed).map_err(|_| ExportError::AudioLayout)
}

fn samples_between(start: i64, end: i64, rate: u32) -> Result<u32, ExportError> {
    if rate == 0 || end < start || start < 0 {
        return Err(ExportError::Range);
    }
    let count = sample_index(end, rate)?
        .checked_sub(sample_index(start, rate)?)
        .ok_or(ExportError::Range)?;
    u32::try_from(count).map_err(|_| ExportError::Limit)
}

fn sample_index(micros: i64, rate: u32) -> Result<i64, ExportError> {
    let product = i128::from(micros)
        .checked_mul(i128::from(rate))
        .ok_or(ExportError::Limit)?;
    i64::try_from(product / 1_000_000).map_err(|_| ExportError::Limit)
}

fn silence(rate: u32, channels: u16, frames: u32) -> Result<Pcm, ExportError> {
    let layout = layout(channels)?;
    let count = usize::try_from(frames).map_err(|_| ExportError::Limit)?;
    let len = count.checked_mul(layout.len()).ok_or(ExportError::Limit)?;
    Pcm::from_f32(rate, layout, vec![0.0; len]).map_err(|_| ExportError::Audio(AudioError::Mix))
}

pub(crate) fn write_packets<M: Mux>(
    mux: &mut M,
    stream: u32,
    packets: &[AccessPacket],
    ticks: &mut i64,
) -> Result<(), ExportError> {
    for packet in packets {
        let mut additions = Vec::new();
        for side in &packet.side {
            match side {
                SideData::Config(config) => {
                    mux.set_config(TrackId::new(stream), config)
                        .map_err(|_| ExportError::SideData)?;
                }
                // A container with a gapless field records the priming and
                // padding; the others leave it in the file.
                SideData::Gapless {
                    encoder_delay,
                    trailing_padding,
                    ..
                } => {
                    let trim = Trim::new(
                        Some(u64::from(*encoder_delay)),
                        Some(u64::from(*trailing_padding)),
                    );
                    mux.set_trim(TrackId::new(stream), trim)
                        .map_err(ExportError::Mux)?;
                }
                // Data the container keeps beside the frame (a VP9 alpha
                // stream); a container without a place for it leaves it out.
                SideData::BlockAdditional { id, data } => additions.push(BlockAddition {
                    id: *id,
                    data: data.clone(),
                }),
                SideData::Protection { .. } => return Err(ExportError::SideData),
            }
        }
        let file = file_packet(stream, packet)?.with_additions(additions);
        let duration = file.timestamp().duration().ok_or(ExportError::Packet)?;
        mux.write_packet(&file).map_err(ExportError::Mux)?;
        *ticks = ticks.checked_add(duration).ok_or(ExportError::Limit)?;
    }
    Ok(())
}

fn file_packet(stream: u32, packet: &AccessPacket) -> Result<FilePacket, ExportError> {
    if packet.duration < 0 {
        return Err(ExportError::Packet);
    }
    let timestamp = Timestamp::try_new(Some(packet.pts), Some(packet.pts), Some(packet.duration))
        .map_err(|_| ExportError::Packet)?;
    FilePacket::try_new(
        stream,
        packet.data.clone(),
        timestamp,
        Timescale::new(packet.timescale),
        packet.keyframe,
    )
    .map_err(|_| ExportError::Packet)
}

fn drain_encoders<M: Mux>(
    mux: &mut M,
    video: &mut dyn Encoder,
    audio_encoder: &mut Option<AudioOut>,
    settings: Option<&AudioExport>,
    tracks: &mut TrackTicks,
) -> Result<(), ExportError> {
    let packets = video.drain().map_err(ExportError::Encoder)?;
    write_packets(mux, tracks.video.get(), &packets, &mut tracks.video_ticks)?;
    if let (Some(out), Some(stream), Some(settings)) =
        (audio_encoder.as_mut(), tracks.audio, settings)
    {
        // The limiter's last few milliseconds, then what the encoder holds.
        let rest = out.master.finish()?;
        push_sound(
            &mut *out.encoder,
            settings,
            rest,
            mux,
            stream.get(),
            &mut tracks.audio_ticks,
        )?;
        let packets = out.encoder.drain().map_err(ExportError::Encoder)?;
        write_packets(mux, stream.get(), &packets, &mut tracks.audio_ticks)?;
    }
    Ok(())
}

fn finish_file<M: Mux>(
    mux: &mut M,
    tracks: &TrackTicks,
) -> Result<cutlass_container::FinishedMux, ExportError> {
    mux.interleave().map_err(ExportError::Mux)?;
    let mut durations = vec![TrackDuration {
        track: tracks.video,
        timescale: Timescale::new(tracks.video_scale),
        ticks: tracks.video_ticks,
    }];
    if let Some(audio) = tracks.audio {
        durations.push(TrackDuration {
            track: audio,
            timescale: Timescale::new(tracks.audio_scale),
            ticks: tracks.audio_ticks,
        });
    }
    mux.finish(&durations)
        .map_err(|failed| ExportError::Mux(failed.reason().clone()))
}

pub(crate) fn stop<M: Mux>(mux: &mut M, error: ExportError) -> ExportError {
    if mux.status() == MuxStatus::Building {
        mux.cancel();
    }
    error
}

#[cfg(test)]
mod cuts;
#[cfg(test)]
mod larger;

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, OnceLock};

    use cutlass_codec::access::{CodecError, SideData};
    use cutlass_codec::{CodecId, ContainerId};
    use cutlass_container::{IndexPlace, Limits, Mux, MuxDraft, MuxMode, MuxStatus};
    use cutlass_encode::{
        AudioInput, ChannelLayout, CodecParams, EncodeFactory, Encoder, FrameInput, Packet, Pcm,
        PixelFormat,
    };
    use cutlass_eval::{ClipPcm, OpenClips, ReaderFactory, Snapshot, frame};
    use cutlass_model::{
        Draft, FrameRate, HdrSettings, MaterialAudioFade, MaterialColorConfig, MaterialId,
        MaterialText, Micros, Segment, TimeRange, Track, TrackAttribute, TrackType, WordColumns,
    };
    use cutlass_playback::Player;
    use cutlass_renderer_software::SoftwareDevice;
    use cutlass_session::Session;

    use super::{
        ExportRun, SoundMeasure, export, export_sound, frame_indexes, measure_sound,
        same_software_pixels, scale_rgba, to_channels,
    };
    use crate::config::{
        AudioExport, ExportError, ExportRequest, LOSSY_HEADROOM_DB, SidecarKind, SidecarRequest,
    };

    mod kept;
    mod multicam;
    mod nv12;
    mod threads;

    struct Stamp {
        codec: CodecId,
        width: u32,
        height: u32,
        side: bool,
        cancel: Arc<AtomicBool>,
    }

    impl Encoder for Stamp {
        fn codec(&self) -> CodecId {
            self.codec
        }

        fn push(&mut self, input: &AudioInput) -> Result<Vec<Packet>, CodecError> {
            let Some(samples) = input.pcm.as_f32() else {
                return Err(CodecError::InvalidApi { what: "f32" });
            };
            if samples.is_empty() {
                return Ok(Vec::new());
            }
            let duration = i64::from(input.pcm.samples);
            let data = samples
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect();
            Ok(vec![Packet::audio(data, 0, duration, input.pcm.rate)])
        }

        fn push_frame(&mut self, input: &FrameInput) -> Result<Vec<Packet>, CodecError> {
            let FrameInput::Cpu(frame) = input else {
                return Err(CodecError::Unsupported {
                    what: "platform picture",
                });
            };
            if frame.width() != self.width || frame.height() != self.height {
                return Err(CodecError::InvalidApi { what: "frame size" });
            }
            let mut packet = Packet::video(
                frame.bytes().to_vec(),
                frame.time().pts(),
                frame.time().duration(),
                frame.time().timescale(),
                true,
            );
            if self.side {
                packet.side.push(SideData::Config(vec![1]));
            }
            Ok(vec![packet])
        }

        fn drain(&mut self) -> Result<Vec<Packet>, CodecError> {
            Ok(Vec::new())
        }

        fn reset(&mut self) {}

        fn cancel_flag(&self) -> Arc<AtomicBool> {
            Arc::clone(&self.cancel)
        }
    }

    struct CopyAudio {
        pts: i64,
        cancel: Arc<AtomicBool>,
    }

    impl Encoder for CopyAudio {
        fn codec(&self) -> CodecId {
            CodecId::Opus
        }

        fn push(&mut self, input: &AudioInput) -> Result<Vec<Packet>, CodecError> {
            let Some(samples) = input.pcm.as_f32() else {
                return Err(CodecError::InvalidApi { what: "f32" });
            };
            if samples.is_empty() {
                return Ok(Vec::new());
            }
            let duration = i64::from(input.pcm.samples);
            let data = samples
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect();
            let packet = Packet::audio(data, self.pts, duration, input.pcm.rate);
            self.pts += duration;
            Ok(vec![packet])
        }

        fn push_frame(&mut self, _input: &FrameInput) -> Result<Vec<Packet>, CodecError> {
            Err(CodecError::Unsupported { what: "picture" })
        }

        fn drain(&mut self) -> Result<Vec<Packet>, CodecError> {
            Ok(Vec::new())
        }

        fn reset(&mut self) {}

        fn cancel_flag(&self) -> Arc<AtomicBool> {
            Arc::clone(&self.cancel)
        }
    }

    fn open_rgba(params: &CodecParams) -> Result<Box<dyn Encoder>, CodecError> {
        if params.bitrate != 2_000_000 || params.pixel != PixelFormat::Rgba8 {
            return Err(CodecError::Unsupported { what: "picture" });
        }
        Ok(Box::new(Stamp {
            codec: params.codec,
            width: params.width,
            height: params.height,
            side: params.codec == CodecId::Vp9,
            cancel: Arc::new(AtomicBool::new(false)),
        }))
    }

    fn open_pcm(params: &CodecParams) -> Result<Box<dyn Encoder>, CodecError> {
        let opus = params.codec == CodecId::Opus && params.bitrate == 128_000;
        if !opus && params.codec != CodecId::Alac {
            return Err(CodecError::Unsupported { what: "opus" });
        }
        Ok(Box::new(CopyAudio {
            pts: 0,
            cancel: Arc::new(AtomicBool::new(false)),
        }))
    }

    fn decline(_params: &CodecParams) -> Result<Box<dyn Encoder>, CodecError> {
        Err(CodecError::Unsupported { what: "platform" })
    }

    pub(super) fn factory() -> EncodeFactory {
        let mut factory = EncodeFactory::new();
        factory.register(CodecId::Gif, open_rgba);
        factory.register(CodecId::H264, open_rgba);
        factory.register(CodecId::Vp9, open_rgba);
        factory.register(CodecId::Opus, open_pcm);
        // Lossless: the limiter runs at the ceiling asked, not under it.
        factory.register(CodecId::Alac, open_pcm);
        factory.register(CodecId::Mjpeg, decline);
        factory
    }

    fn readers() -> &'static ReaderFactory {
        static READERS: OnceLock<ReaderFactory> = OnceLock::new();
        READERS.get_or_init(ReaderFactory::new)
    }

    /// Pixels from the playback clock and from `eval::frame` at `time`.
    fn played_rgba(draft: &Draft, time: Micros, device: &mut SoftwareDevice) -> Vec<u8> {
        let session = Session::open(draft.clone());
        let mut player = Player::new();
        player.set_readers(ReaderFactory::new());
        let scrubbed = player.scrub(&session, device, time).expect("scrub");
        let mut clips = OpenClips::new();
        let evaluated = frame(
            &Snapshot::new(draft),
            time,
            device,
            readers(),
            &mut clips,
            0,
        )
        .expect("eval");
        assert_eq!(scrubbed.rgba, evaluated.rgba);
        scrubbed.rgba
    }

    fn gif_request(range: TimeRange) -> ExportRequest {
        ExportRequest {
            range,
            short_side: 240,
            codec: CodecId::Gif,
            bitrate: 2_000_000,
            frame_rate: FrameRate::FPS_30,
            container: ContainerId::Isobmff,
            audio: None,
            sidecar: None,
            late_by: 0,
            constant_rate: false,
            prores: crate::ProresProfile::Standard,
        }
    }

    fn color_draft(width: i32, height: i32, span: i64) -> Draft {
        let mut draft = Draft::empty("draft");
        draft.duration = Micros(4_000_000);
        draft.canvas_config.width = width;
        draft.canvas_config.height = height;
        draft.materials.material_colors.push(MaterialColorConfig {
            id: "blue".into(),
            is_color_clip: true,
            solid_color: "0xFF0000FF".to_owned(),
            ..MaterialColorConfig::default()
        });
        draft.materials.material_colors.push(MaterialColorConfig {
            id: "red".into(),
            is_color_clip: true,
            solid_color: "0xFFFF0000".to_owned(),
            ..MaterialColorConfig::default()
        });
        // Red on the top row covers blue on the row under it.
        draft.tracks[0]
            .segments
            .push(Segment::new("over", "red", TimeRange::new(0, span)));
        let mut lower = Track::main("lower");
        lower
            .segments
            .push(Segment::new("under", "blue", TimeRange::new(0, span)));
        draft.tracks.insert(1, lower);
        draft
    }

    fn red(width: u32, height: u32) -> Vec<u8> {
        let pixels =
            usize::try_from(width).expect("width") * usize::try_from(height).expect("height");
        [255, 0, 0, 255].repeat(pixels)
    }

    fn clear(width: u32, height: u32) -> Vec<u8> {
        vec![0; usize::try_from(width * height * 4).expect("len")]
    }

    fn samples_of(packet: &cutlass_codec::Packet) -> Vec<f32> {
        packet
            .bytes()
            .chunks(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect()
    }

    #[test]
    fn frame_starts_inside_the_range_are_included_and_the_end_is_not() {
        let rate = FrameRate::FPS_30;
        assert_eq!(rate.frame_start(1), Some(Micros(33_334)));
        assert_eq!(rate.frame_start(2), Some(Micros(66_667)));
        assert_eq!(
            frame_indexes(rate, &TimeRange::new(0, 1_000_000)).expect("second"),
            (0..30).collect::<Vec<_>>()
        );
        assert_eq!(
            frame_indexes(rate, &TimeRange::new(0, 33_334)).expect("first"),
            vec![0]
        );
        assert_eq!(
            frame_indexes(rate, &TimeRange::new(33_334, 33_333)).expect("second frame"),
            vec![1]
        );
        assert_eq!(
            frame_indexes(rate, &TimeRange::new(1, 1)).expect("empty span"),
            Vec::<i64>::new()
        );
        assert_eq!(
            frame_indexes(rate, &TimeRange::new(0, 0)),
            Err(ExportError::Range)
        );
        assert_eq!(
            frame_indexes(rate, &TimeRange::new(0, i64::MAX)),
            Err(ExportError::Limit)
        );

        let drop = FrameRate::FPS_29_97;
        assert_eq!(drop.frame_start(1), Some(Micros(33_367)));
        assert_eq!(
            frame_indexes(drop, &TimeRange::new(0, 33_367)).expect("one"),
            vec![0]
        );
        assert_eq!(
            frame_indexes(drop, &TimeRange::new(0, 33_368)).expect("two"),
            vec![0, 1]
        );
    }

    #[test]
    fn a_scrubbed_frame_matches_eval_and_keeps_the_top_layer() {
        let draft = color_draft(1, 1, 1_000);
        let before = draft.clone();
        let mut device = SoftwareDevice::new();
        let rgba = played_rgba(&draft, Micros(0), &mut device);
        assert_eq!(rgba, [255, 0, 0, 255]);
        assert_eq!(draft, before);
    }

    #[test]
    fn the_mix_is_given_the_channels_the_encoder_was_opened_with() {
        let mono = Pcm::from_f32(48_000, ChannelLayout::mono(), vec![0.5, -0.25]).unwrap();
        let stereo = to_channels(mono.clone(), 2).unwrap();
        assert_eq!(stereo.layout, ChannelLayout::stereo());
        assert_eq!(stereo.as_f32().unwrap(), [0.5, 0.5, -0.25, -0.25]);
        let back = to_channels(stereo, 1).unwrap();
        assert_eq!(back.as_f32().unwrap(), [0.5, -0.25]);
        assert_eq!(to_channels(mono.clone(), 1).unwrap(), mono);
        assert_eq!(to_channels(mono, 6), Err(ExportError::AudioLayout));
    }

    #[test]
    fn progress_counts_each_frame_and_a_stop_cancels_the_file() {
        let draft = color_draft(16, 16, 1_000_000);
        let request = gif_request(TimeRange::new(0, 100_000));
        let factory = factory();
        let run = |progress: &mut dyn FnMut(u64, u64) -> bool| {
            let mut mux = MuxDraft::new(
                ContainerId::Isobmff,
                MuxMode::Progressive,
                IndexPlace::End,
                Limits::standard(),
            );
            let mut device = SoftwareDevice::new();
            let result = export(
                ExportRun {
                    draft: &draft,
                    device: &mut device,
                    request: &request,
                    factory: &factory,
                    readers: readers(),
                    mux: &mut mux,
                    destination: None,
                    root: None,
                    fonts: &cutlass_eval::NoFonts,
                    renderer: None,
                    progress: Some(progress),
                },
                |_, _, _, _| Ok(ClipPcm::Missing),
            );
            (result.map(|result| result.frames.len()), mux.status())
        };
        let mut seen = Vec::new();
        let (frames, _) = run(&mut |done, total| {
            seen.push((done, total));
            true
        });
        let frames = frames.expect("export");
        let total = u64::try_from(frames).unwrap();
        assert!(total > 1);
        let expected: Vec<(u64, u64)> = (1..=total).map(|done| (done, total)).collect();
        assert_eq!(seen, expected);
        let (stopped, status) = run(&mut |done, _| done < 2);
        assert_eq!(stopped, Err(ExportError::Cancelled));
        assert_ne!(status, MuxStatus::Finished);
    }

    /// A range that starts past 0 is a file that starts at 0: its pictures
    /// and its sound begin together, and it is as long as the range.
    #[test]
    fn a_range_past_the_start_begins_its_picture_with_its_sound() {
        let draft = sound_draft(&["voice"], 1.0, 4);
        // Frames 60 to 62 of the timeline, at 30 a second.
        let mut request = mastered_request(1, None, None);
        request.range = TimeRange::new(2_000_000, 100_000);
        let mut mux = MuxDraft::new(
            ContainerId::Isobmff,
            MuxMode::Progressive,
            IndexPlace::End,
            Limits::standard(),
        );
        let mut device = SoftwareDevice::new();
        let factory = factory();
        let result = export(
            ExportRun {
                draft: &draft,
                device: &mut device,
                request: &request,
                factory: &factory,
                readers: readers(),
                mux: &mut mux,
                destination: None,
                root: None,
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: None,
            },
            |_, _, frames, rate| {
                let frames = usize::try_from(frames).unwrap();
                Ok(ClipPcm::Ready(
                    Pcm::from_f32(rate, ChannelLayout::mono(), vec![0.25; frames]).unwrap(),
                ))
            },
        )
        .expect("ranged export");
        let drawn: Vec<Micros> = result.frames.iter().map(|frame| frame.time).collect();
        assert_eq!(
            drawn,
            [Micros(2_000_000), Micros(2_033_334), Micros(2_066_667)],
            "the timeline's own frames are drawn"
        );
        let starts = |stream: u32| -> Vec<i64> {
            result
                .finished
                .packets()
                .iter()
                .filter(|packet| packet.stream() == stream)
                .map(|packet| packet.timestamp().presentation().unwrap())
                .collect()
        };
        assert_eq!(starts(0), [0, 1, 2], "the picture starts with the file");
        assert_eq!(starts(1).first(), Some(&0), "and so does the sound");
        let durations = result.finished.durations();
        assert_eq!(durations[0].ticks, 3, "three frames long, not sixty-three");
    }

    fn gpu() -> Option<cutlass_render::Renderer> {
        let renderer = cutlass_render::Renderer::for_test().expect("a GPU is required");
        if renderer.is_none() {
            eprintln!("skipped: no GPU");
        }
        renderer
    }

    fn frames_of(draft: &Draft, renderer: Option<&cutlass_render::Renderer>) -> Vec<Vec<u8>> {
        let request = gif_request(TimeRange::new(0, 100_000));
        let mut mux = MuxDraft::new(
            ContainerId::Isobmff,
            MuxMode::Progressive,
            IndexPlace::End,
            Limits::standard(),
        );
        let mut device = SoftwareDevice::new();
        let factory = factory();
        // The test encoder passes the scaled pixels through as packets.
        export(
            ExportRun {
                draft,
                device: &mut device,
                request: &request,
                factory: &factory,
                readers: readers(),
                mux: &mut mux,
                destination: None,
                root: None,
                fonts: &cutlass_eval::NoFonts,
                renderer,
                progress: None,
            },
            |_, _, _, _| Ok(ClipPcm::Missing),
        )
        .expect("export")
        .finished
        .packets()
        .iter()
        .map(|packet| packet.bytes().to_vec())
        .collect()
    }

    /// `draft` with a white flash over everything from the start.
    fn flashed(mut draft: Draft) -> Draft {
        draft
            .materials
            .video_effects
            .push(cutlass_model::MaterialVideoEffect {
                id: "fx".into(),
                effect_id: "recipe/white-flash".to_owned(),
                ..cutlass_model::MaterialVideoEffect::default()
            });
        let mut row = Track::main("effects");
        row.kind = TrackType::Effect;
        let mut segment = Segment::new("fx", "fx", TimeRange::new(0, 1_000_000));
        segment.render_index = 11_000;
        row.segments.push(segment);
        // The top row, so the flash lights the clips under it.
        draft.tracks.insert(0, row);
        draft
    }

    #[test]
    fn a_gpu_export_matches_the_cpu_export_without_effects() {
        let Some(renderer) = gpu() else { return };
        let draft = color_draft(64, 36, 1_000_000);
        let gpu = frames_of(&draft, Some(&renderer));
        let cpu = frames_of(&draft, None);
        assert_eq!(gpu.len(), 3);
        assert_eq!(gpu, cpu);
    }

    #[test]
    fn a_recipe_effect_is_in_a_gpu_export_and_not_in_a_cpu_one() {
        let Some(renderer) = gpu() else { return };
        let draft = flashed(color_draft(64, 36, 1_000_000));
        let before = draft.clone();
        let gpu = frames_of(&draft, Some(&renderer));
        let cpu = frames_of(&draft, None);
        assert_eq!(draft, before);
        // The flash starts clear and climbs to 0.9 at 0.08 s, so frame 2 at
        // 30 fps (0.067 s) is three quarters of the way to white.
        assert_eq!(cpu[2], red(426, 240));
        assert!(
            gpu[2]
                .chunks(4)
                .all(|pixel| pixel[0] == 255 && (186..=196).contains(&pixel[1])),
            "{:?}",
            &gpu[2][..4]
        );
        assert_eq!(gpu[0], red(426, 240));
    }

    /// How many files the counted readers have open now, and the most
    /// there were at once.
    static LIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static MOST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    /// A photo's file, counted from its open to its drop.
    struct CountedStill(Box<dyn cutlass_container::Demux>);

    impl Drop for CountedStill {
        fn drop(&mut self) {
            LIVE.fetch_sub(1, Ordering::SeqCst);
        }
    }

    impl cutlass_container::Demux for CountedStill {
        fn family(&self) -> ContainerId {
            self.0.family()
        }
        fn streams(&self) -> &[cutlass_container::Stream] {
            self.0.streams()
        }
        fn gaps(&self) -> &[cutlass_container::Gap] {
            self.0.gaps()
        }
        fn read_packet(
            &mut self,
        ) -> Result<Option<cutlass_codec::Packet>, cutlass_container::ReadError> {
            self.0.read_packet()
        }
        fn seek(
            &mut self,
            to: cutlass_container::SeekTo,
        ) -> Result<cutlass_container::SeekLanding, cutlass_container::ReadError> {
            self.0.seek(to)
        }
        fn cancel(&mut self) {
            self.0.cancel();
        }
        fn consumed(&self) -> u64 {
            self.0.consumed()
        }
        fn indexed_end(&self, track: cutlass_container::TrackId) -> Option<i64> {
            self.0.indexed_end(track)
        }
    }

    /// The photo's file at `path`.
    fn open_still(
        path: &std::path::Path,
    ) -> Result<Box<dyn cutlass_container::Demux>, cutlass_container::OpenError> {
        let source = |error: std::io::Error| cutlass_container::OpenError::Source {
            message: error.to_string(),
        };
        let file = std::fs::File::open(path).map_err(source)?;
        let len = file.metadata().map_err(source)?.len();
        let still = cutlass_still::StillDemux::open(cutlass_container::Input::random(
            file,
            len,
            cutlass_still::still_limits(),
        ))?;
        Ok(Box::new(still))
    }

    /// The same, counted.
    fn open_counted(
        path: &std::path::Path,
    ) -> Result<Box<dyn cutlass_container::Demux>, cutlass_container::OpenError> {
        let still = open_still(path)?;
        let live = LIVE.fetch_add(1, Ordering::SeqCst) + 1;
        MOST.fetch_max(live, Ordering::SeqCst);
        Ok(Box::new(CountedStill(still)))
    }

    type OpenStill = fn(
        &std::path::Path,
    )
        -> Result<Box<dyn cutlass_container::Demux>, cutlass_container::OpenError>;

    /// Readers of PNG photos whose files `open` opens.
    fn still_readers(open: OpenStill) -> ReaderFactory {
        use cutlass_container::Probe as _;

        fn probe(header: &[u8]) -> cutlass_container::ProbeResult {
            cutlass_still::StillProbe.probe(header)
        }
        fn open_png(params: &CodecParams) -> Result<Box<dyn cutlass_decode::Decoder>, CodecError> {
            Ok(Box::new(cutlass_png::PngDecoder::open(params)?))
        }
        let mut readers = ReaderFactory::new();
        readers.register_container(probe, open);
        readers.decoders_mut().register(CodecId::Png, open_png);
        readers
    }

    #[test]
    fn a_small_picture_is_drawn_small_whatever_the_canvas() {
        use super::{SMALL_EDGE, small_size};
        for ((width, height), rows, small) in [
            // Up to the limit, its own size.
            ((1920, 1080), 360, (1920, 1080)),
            ((1080, 1920), 360, (1080, 1920)),
            ((SMALL_EDGE, SMALL_EDGE), 360, (SMALL_EDGE, SMALL_EDGE)),
            ((3840, 2160), 360, (2048, 1152)),
            ((7680, 7680), 360, (2048, 2048)),
            // A strip keeps the rows asked for.
            ((7680, 720), 360, (3840, 360)),
            ((7680, 100), 360, (7680, 100)),
            ((100, 7680), 360, (27, 2048)),
        ] {
            assert_eq!(
                small_size(width, height, rows),
                small,
                "{width}x{height} at {rows}"
            );
        }
    }

    #[test]
    fn a_card_of_a_large_photo_is_drawn_from_a_small_one_and_looks_the_same() {
        use crate::card::shrink;
        use image::ImageEncoder as _;

        let Some(renderer) = gpu() else { return };
        // A photo of four plain quarters, larger than a card is drawn from.
        let (width, height) = (4096_u32, 1024_u32);
        let rgb: Vec<u8> = (0..height)
            .flat_map(|y| (0..width).map(move |x| (x < 2048, y < 512)))
            .flat_map(|(left, top)| [if left { 220 } else { 30 }, if top { 200 } else { 60 }, 90])
            .collect();
        let path = std::env::temp_dir().join(format!("cutlass-card-{}.png", std::process::id()));
        image::codecs::png::PngEncoder::new(std::fs::File::create(&path).unwrap())
            .write_image(&rgb, width, height, image::ExtendedColorType::Rgb8)
            .unwrap();
        let mut draft = Draft::empty("large");
        draft.canvas_config.width = 4096;
        draft.canvas_config.height = 1024;
        let mut photo = cutlass_model::MaterialVideo::new("photo");
        photo.path = path.display().to_string();
        draft.materials.videos.push(photo);
        let mut segment = Segment::new("photo", "photo", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(segment);
        draft.duration = Micros(1_000_000);

        let readers = still_readers(open_still);
        let encoders = factory();
        let sources = crate::movie::MovieSources {
            draft: &draft,
            root: None,
            readers: &readers,
            fonts: &cutlass_eval::NoFonts,
            renderer: Some(&renderer),
            encoders: &encoders,
        };
        let small = crate::card::frame(&sources, Micros(0), 360).unwrap();
        // The photo goes to the GPU at most 2048 pixels long: 4 MB, not 16.
        let held = renderer.texture_bytes();
        assert!((1..=2048 * 512 * 4).contains(&held), "{held} bytes");

        let (width, height, rgba) = crate::still::still_picture(&sources, Micros(0)).unwrap();
        assert_eq!((width, height), (4096, 1024));
        let full = shrink(width, height, &rgba, 360).unwrap();
        assert_eq!((small.width, small.height), (full.width, full.height));
        // The middle row and column hold the photo's edges, and blend.
        for (at, (a, b)) in small.rgba.iter().zip(&full.rgba).enumerate() {
            let (x, y) = (at / 4 % 1440, at / 4 / 1440);
            let blends = (719..=720).contains(&x) || (179..=180).contains(&y);
            let most = if blends { 8 } else { 1 };
            assert!(a.abs_diff(*b) <= most, "{x},{y}: {a} for {b}");
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn an_export_of_photos_closes_each_one_the_movie_has_passed() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../engine/fixtures/pattern.png");
        let mut draft = Draft::empty("slides");
        draft.canvas_config.width = 240;
        draft.canvas_config.height = 240;
        let mut photo = cutlass_model::MaterialVideo::new("photo");
        photo.path = path.display().to_string();
        draft.materials.videos.push(photo);
        let photos = 6_i64;
        for place in 0..photos {
            let mut segment = Segment::new(
                format!("photo-{place}"),
                "photo",
                TimeRange::new(place * 1_000_000, 1_000_000),
            );
            segment.source_range = Some(TimeRange::new(0, 1_000_000));
            // Each sits somewhere else, so a frame shows which one it drew.
            segment.clip.transform.x = 0.05 * place as f64;
            draft.tracks[0].segments.push(segment);
        }
        draft.duration = Micros(photos * 1_000_000);
        let mut request = gif_request(TimeRange::new(0, photos * 1_000_000));
        request.frame_rate = FrameRate {
            numerator: 4,
            denominator: 1,
        };
        let readers = still_readers(open_counted);
        let mut mux = MuxDraft::new(
            ContainerId::Isobmff,
            MuxMode::Progressive,
            IndexPlace::End,
            Limits::standard(),
        );
        let mut device = SoftwareDevice::new();
        let factory = factory();
        let result = export(
            ExportRun {
                draft: &draft,
                device: &mut device,
                request: &request,
                factory: &factory,
                readers: &readers,
                mux: &mut mux,
                destination: None,
                root: None,
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: None,
            },
            |_, _, _, _| Ok(ClipPcm::Missing),
        )
        .expect("export");
        // A photo holds two open files, its own and its decode thread's.
        // The one on screen and those of the last second are open, never
        // all six.
        let most = MOST.load(Ordering::SeqCst);
        assert!(most >= 2, "the photos were read through the counted reader");
        assert!(most <= 6, "{most} files open at once for {photos} photos");
        assert_eq!(LIVE.load(Ordering::SeqCst), 0, "all closed at the end");

        // Every frame is the frame drawn with nothing closed.
        let packets = result.finished.packets();
        assert_eq!(packets.len(), 24);
        let mut clips = OpenClips::new();
        let mut seen = std::collections::HashSet::new();
        for (index, packet) in packets.iter().enumerate() {
            let time = request
                .frame_rate
                .frame_start(i64::try_from(index).expect("index"))
                .expect("time");
            let drawn = frame(
                &Snapshot::new(&draft),
                time,
                &mut device,
                &readers,
                &mut clips,
                0,
            )
            .expect("eval");
            assert_eq!(packet.bytes(), drawn.rgba, "frame {index}");
            seen.insert(drawn.rgba);
        }
        assert_eq!(clips.open_count(), 6);
        assert_eq!(seen.len(), 6, "each photo drew its own frame");
    }

    #[test]
    fn export_encodes_each_eval_frame_and_muxes_it_in_the_file_timescale() {
        let draft = color_draft(426, 240, 33_334);
        let before = draft.clone();
        let request = gif_request(TimeRange::new(0, 66_667));
        let mut mux = MuxDraft::new(
            ContainerId::Isobmff,
            MuxMode::Progressive,
            IndexPlace::End,
            Limits::standard(),
        );
        let mut device = SoftwareDevice::new();
        let factory = factory();
        let result = export(
            ExportRun {
                draft: &draft,
                device: &mut device,
                request: &request,
                factory: &factory,
                readers: readers(),
                mux: &mut mux,
                destination: None,
                root: None,
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: None,
            },
            |_, _, _, _| Ok(ClipPcm::Missing),
        )
        .expect("export");
        assert_eq!(draft, before);
        assert_eq!(draft.duration, Micros(4_000_000));
        assert_eq!(result.frames.len(), 2);
        assert_eq!(result.frames[1].time, Micros(33_334));
        assert_eq!(
            (result.frames[0].width, result.frames[0].height),
            (426, 240)
        );
        let packets = result.finished.packets();
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].bytes(), red(426, 240));
        assert_eq!(packets[1].bytes(), clear(426, 240));
        assert_eq!(packets[0].timestamp().presentation(), Some(0));
        assert_eq!(packets[1].timestamp().presentation(), Some(1));
        assert_eq!(packets[0].timestamp().duration(), Some(1));
        assert_eq!(packets[0].timescale().ticks_per_second(), 30);
        assert!(packets[0].keyframe());
        assert!(result.finished.interleaved());
        assert_eq!(result.finished.durations()[0].ticks, 2);
        assert_eq!(mux.status(), MuxStatus::Finished);

        let mut playback = SoftwareDevice::new();
        let first = played_rgba(&draft, Micros(0), &mut playback);
        let second = played_rgba(&draft, Micros(33_334), &mut playback);
        same_software_pixels(&draft, 426, 240, &first, packets[0].bytes()).expect("lock");
        same_software_pixels(&draft, 426, 240, &second, packets[1].bytes()).expect("lock");
        assert_eq!(first, red(426, 240));
    }

    #[test]
    fn a_late_picture_is_kept_and_a_declining_encoder_is_named() {
        let draft = color_draft(240, 135, 1_000_000);
        let before = draft.clone();
        let mut request = gif_request(TimeRange::new(0, 33_334));
        request.late_by = 50;
        let mut mux = MuxDraft::new(
            ContainerId::Isobmff,
            MuxMode::Progressive,
            IndexPlace::End,
            Limits::standard(),
        );
        let mut device = SoftwareDevice::new();
        let factory = factory();
        let result = export(
            ExportRun {
                draft: &draft,
                device: &mut device,
                request: &request,
                factory: &factory,
                readers: readers(),
                mux: &mut mux,
                destination: None,
                root: None,
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: None,
            },
            |_, _, _, _| Ok(ClipPcm::Missing),
        )
        .expect("late");
        assert_eq!(result.finished.packets()[0].bytes(), red(426, 240));
        assert_eq!(draft, before);

        let mut declined = gif_request(TimeRange::new(0, 33_334));
        declined.codec = CodecId::Mjpeg;
        declined.short_side = 480;
        let wide = color_draft(480, 270, 1_000_000);
        let before_wide = wide.clone();
        let mut mux = MuxDraft::new(
            ContainerId::Isobmff,
            MuxMode::Progressive,
            IndexPlace::End,
            Limits::standard(),
        );
        let error = export(
            ExportRun {
                draft: &wide,
                device: &mut device,
                request: &declined,
                factory: &factory,
                readers: readers(),
                mux: &mut mux,
                destination: None,
                root: None,
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: None,
            },
            |_, _, _, _| Ok(ClipPcm::Missing),
        )
        .expect_err("decline");
        assert_eq!(
            error,
            ExportError::Encoder(CodecError::Unsupported {
                what: "encoder rejected the parameters",
            })
        );
        assert_eq!(wide, before_wide);
        assert_eq!(mux.status(), MuxStatus::Building);

        declined.codec = CodecId::Av1;
        let error = export(
            ExportRun {
                draft: &wide,
                device: &mut device,
                request: &declined,
                factory: &factory,
                readers: readers(),
                mux: &mut mux,
                destination: None,
                root: None,
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: None,
            },
            |_, _, _, _| Ok(ClipPcm::Missing),
        )
        .expect_err("missing");
        assert_eq!(
            error,
            ExportError::Encoder(CodecError::Unsupported {
                what: "encoder is not registered",
            })
        );
    }

    #[test]
    fn packet_side_data_is_refused_and_the_draft_stays() {
        let draft = color_draft(480, 270, 1_000_000);
        let before = draft.clone();
        let mut request = gif_request(TimeRange::new(0, 33_334));
        request.codec = CodecId::Vp9;
        request.short_side = 480;
        let mut mux = MuxDraft::new(
            ContainerId::Isobmff,
            MuxMode::Progressive,
            IndexPlace::End,
            Limits::standard(),
        );
        let mut device = SoftwareDevice::new();
        let factory = factory();
        let error = export(
            ExportRun {
                draft: &draft,
                device: &mut device,
                request: &request,
                factory: &factory,
                readers: readers(),
                mux: &mut mux,
                destination: None,
                root: None,
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: None,
            },
            |_, _, _, _| Ok(ClipPcm::Missing),
        )
        .expect_err("side");
        assert_eq!(error, ExportError::SideData);
        assert_eq!(draft, before);
        assert_eq!(mux.status(), MuxStatus::Failed);
    }

    #[test]
    fn hdr_and_yuv_are_not_reported_as_a_software_match() {
        let mut draft = color_draft(2, 2, 1_000);
        let rgba = red(2, 2);
        same_software_pixels(&draft, 2, 2, &rgba, &rgba).expect("sdr");
        draft.tracks[0].segments[0].hdr_settings = Some(HdrSettings {
            mode: 6,
            intensity: 1.0,
            nits: 0.0,
            ..HdrSettings::default()
        });
        assert_eq!(
            same_software_pixels(&draft, 2, 2, &rgba, &rgba),
            Err(ExportError::HdrNotThisCase)
        );
        draft.tracks[0].segments[0].hdr_settings = None;
        draft.color_space = 2084;
        assert_eq!(
            same_software_pixels(&draft, 2, 2, &rgba, &rgba),
            Err(ExportError::HdrNotThisCase)
        );
        let yuv = vec![0_u8; 6];
        assert_eq!(
            same_software_pixels(&color_draft(2, 2, 1_000), 2, 2, &yuv, &yuv),
            Err(ExportError::NotSoftwareRgba)
        );
        let other = clear(2, 2);
        assert_eq!(
            same_software_pixels(&color_draft(2, 2, 1_000), 2, 2, &rgba, &other),
            Err(ExportError::PixelMismatch)
        );
    }

    #[test]
    fn a_hostile_packet_and_the_wrong_container_fail_closed() {
        let draft = color_draft(240, 135, 1_000_000);
        let before = draft.clone();
        let request = gif_request(TimeRange::new(0, 33_334));
        let mut limits = Limits::standard();
        limits.max_packet_bytes = 1;
        let mut mux = MuxDraft::new(
            ContainerId::Isobmff,
            MuxMode::Progressive,
            IndexPlace::End,
            limits,
        );
        let mut device = SoftwareDevice::new();
        let factory = factory();
        let error = export(
            ExportRun {
                draft: &draft,
                device: &mut device,
                request: &request,
                factory: &factory,
                readers: readers(),
                mux: &mut mux,
                destination: None,
                root: None,
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: None,
            },
            |_, _, _, _| Ok(ClipPcm::Missing),
        )
        .expect_err("hostile");
        assert!(matches!(error, ExportError::Mux(_)));
        assert_eq!(mux.status(), MuxStatus::Failed);
        assert_eq!(draft, before);

        let mut mux = MuxDraft::new(
            ContainerId::Matroska,
            MuxMode::Progressive,
            IndexPlace::End,
            Limits::standard(),
        );
        let error = export(
            ExportRun {
                draft: &draft,
                device: &mut device,
                request: &request,
                factory: &factory,
                readers: readers(),
                mux: &mut mux,
                destination: None,
                root: None,
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: None,
            },
            |_, _, _, _| Ok(ClipPcm::Missing),
        )
        .expect_err("family");
        assert_eq!(error, ExportError::Container);
        assert_eq!(mux.status(), MuxStatus::Building);
        assert_eq!(draft, before);
    }

    fn audio_settings() -> AudioExport {
        AudioExport {
            codec: CodecId::Opus,
            bitrate: 128_000,
            sample_rate: 4_000,
            channels: 1,
            ceiling: None,
            loudness: None,
        }
    }

    fn tone(value: f32) -> Pcm {
        Pcm::from_f32(4_000, ChannelLayout::mono(), vec![value; 4]).expect("pcm")
    }

    fn push_sound(draft: &mut Draft, id: &str, volume: f64, attribute: i32, fade: bool) {
        let mut track = Track::main(id);
        track.kind = TrackType::Audio;
        track.attribute = TrackAttribute(attribute);
        let mut segment = Segment::new(id, id, TimeRange::new(0, 1_000_000));
        segment.volume = volume;
        if fade {
            segment.extra_material_refs.push(MaterialId::new("fade"));
            draft.materials.audio_fades.push(MaterialAudioFade {
                id: MaterialId::new("fade"),
                fade_type: 2,
                fade_in_duration: Micros(1_000),
                fade_out_duration: Micros(0),
                ..MaterialAudioFade::default()
            });
        }
        track.segments.push(segment);
        draft.tracks.push(track);
    }

    fn audio_bytes(draft: &Draft, request: &ExportRequest) -> Vec<f32> {
        let mut mux = MuxDraft::new(
            ContainerId::Isobmff,
            MuxMode::Progressive,
            IndexPlace::End,
            Limits::standard(),
        );
        let mut device = SoftwareDevice::new();
        let factory = factory();
        let result = export(
            ExportRun {
                draft,
                device: &mut device,
                request,
                factory: &factory,
                readers: readers(),
                mux: &mut mux,
                destination: None,
                root: None,
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: None,
            },
            |segment, _when, frames, rate| {
                assert_eq!(frames, 4);
                assert_eq!(rate, 4_000);
                let value = if segment.as_str() == "other" {
                    1.0
                } else {
                    0.25
                };
                if segment.as_str() == "loud" {
                    Ok(ClipPcm::Ready(tone(1.0)))
                } else {
                    Ok(ClipPcm::Ready(tone(value)))
                }
            },
        )
        .expect("audio");
        let audio = result
            .finished
            .packets()
            .iter()
            .find(|packet| packet.stream() == 1)
            .expect("audio packet");
        assert_eq!(audio.timescale().ticks_per_second(), 4_000);
        samples_of(audio)
    }

    /// The levels of `draft`'s mix over its first second, each sound clip a
    /// full-scale 997 Hz sine at 48 kHz.
    fn measured(draft: &Draft) -> cutlass_audio::Levels {
        let mut request = gif_request(TimeRange::new(0, 1_000_000));
        request.audio = Some(AudioExport {
            sample_rate: 48_000,
            ..audio_settings()
        });
        measure_sound(draft, &request, sine_clips, None)
            .expect("measured")
            .levels
    }

    /// Each clip's sound: a full-scale 997 Hz sine, whole on the timeline
    /// clock; a clip whose id starts with "peaky" is a quiet one with a
    /// full-scale burst of 20 ms every quarter second.
    fn sine_clips(
        segment: &cutlass_model::SegmentId,
        when: Micros,
        frames: u32,
        rate: u32,
    ) -> Result<ClipPcm, ExportError> {
        let first = when.0 * i64::from(rate) / 1_000_000;
        let peaky = segment.as_str().starts_with("peaky");
        let samples = (0..i64::from(frames))
            .map(|index| {
                let time = (first + index) as f64 / f64::from(rate);
                let level = if peaky && time % 0.25 >= 0.02 {
                    0.05
                } else {
                    1.0
                };
                (level * (2.0 * std::f64::consts::PI * 997.0 * time).sin()) as f32
            })
            .collect();
        Ok(ClipPcm::Ready(
            Pcm::from_f32(rate, ChannelLayout::mono(), samples).expect("pcm"),
        ))
    }

    /// A draft of sound clips `ids`, each `volume` loud for `seconds`.
    fn sound_draft(ids: &[&str], volume: f64, seconds: i64) -> Draft {
        let mut draft = color_draft(240, 135, seconds * 1_000_000);
        for id in ids {
            let mut track = Track::main(*id);
            track.kind = TrackType::Audio;
            let mut segment = Segment::new(*id, *id, TimeRange::new(0, seconds * 1_000_000));
            segment.volume = volume;
            track.segments.push(segment);
            draft.tracks.push(track);
        }
        draft
    }

    /// A sound request for `draft`'s first `seconds`, mono 48 kHz, with
    /// `ceiling` and `loudness`, coded losslessly.
    fn mastered_request(
        seconds: i64,
        ceiling: Option<f32>,
        loudness: Option<f32>,
    ) -> ExportRequest {
        let mut request = gif_request(TimeRange::new(0, seconds * 1_000_000));
        request.audio = Some(AudioExport {
            codec: CodecId::Alac,
            sample_rate: 48_000,
            ceiling,
            loudness,
            ..audio_settings()
        });
        request
    }

    /// The project's stored mastering takes the same ranges an export does.
    #[test]
    fn the_project_mastering_ranges_are_the_exports() {
        use cutlass_model::Mastering;
        assert_eq!(Mastering::MIN_CEILING, cutlass_audio::MIN_CEILING_DB);
        assert_eq!(Mastering::MAX_CEILING, cutlass_audio::MAX_CEILING_DB);
        assert_eq!(Mastering::MIN_LOUDNESS, crate::MIN_LOUDNESS);
        assert_eq!(Mastering::MAX_LOUDNESS, crate::MAX_LOUDNESS);
        assert_eq!(Mastering::DEFAULT_CEILING, crate::DEFAULT_CEILING);
    }

    #[test]
    fn a_lossy_codec_is_limited_under_the_ceiling_to_leave_it_headroom() {
        let settings = |codec, ceiling| AudioExport {
            codec,
            ceiling,
            ..audio_settings()
        };
        for codec in [CodecId::Pcm, CodecId::Flac, CodecId::Alac] {
            assert_eq!(settings(codec, Some(-1.0)).limiter_ceiling(), Some(-1.0));
        }
        for codec in [CodecId::Aac, CodecId::Opus, CodecId::Mp3, CodecId::Vorbis] {
            assert_eq!(
                settings(codec, Some(-1.0)).limiter_ceiling(),
                Some(-1.0 - LOSSY_HEADROOM_DB)
            );
        }
        // Never under the limiter's own floor, and nothing with no ceiling.
        assert_eq!(
            settings(CodecId::Aac, Some(-24.0)).limiter_ceiling(),
            Some(cutlass_audio::MIN_CEILING_DB)
        );
        assert_eq!(settings(CodecId::Aac, None).limiter_ceiling(), None);
        // The hot mix a lossy encoder is handed sits the headroom lower.
        let draft = sound_draft(&["a", "b"], 1.0, 2);
        let mut request = mastered_request(2, Some(-1.0), None);
        if let Some(audio) = request.audio.as_mut() {
            audio.codec = CodecId::Opus;
        }
        let peak = db(levels_of(&exported_sound(&draft, &request)).true_peak);
        let lower = f64::from(-1.0 - LOSSY_HEADROOM_DB);
        assert!(peak <= lower + 0.01 && peak > lower - 0.2, "{peak} dBTP");
    }

    /// The samples a sound export of `request` writes.
    fn exported_sound(draft: &Draft, request: &ExportRequest) -> Vec<f32> {
        let mut mux = MuxDraft::new(
            ContainerId::Isobmff,
            MuxMode::Progressive,
            IndexPlace::End,
            Limits::standard(),
        );
        let finished =
            export_sound(draft, request, &factory(), &mut mux, sine_clips, None).expect("exported");
        finished.packets().iter().flat_map(samples_of).collect()
    }

    fn levels_of(samples: &[f32]) -> cutlass_audio::Levels {
        let mut meter = cutlass_audio::Meter::new(48_000, &[1.0]).expect("meter");
        meter.push(samples).expect("measured");
        meter.levels()
    }

    fn db(value: f64) -> f64 {
        20.0 * value.log10()
    }

    #[test]
    fn a_hot_mix_leaves_under_the_ceiling_and_every_sample_is_kept() {
        // Two full-scale sines sum to twice full scale: +6 dBTP.
        let draft = sound_draft(&["a", "b"], 1.0, 3);
        let limited = exported_sound(&draft, &mastered_request(3, Some(-1.0), None));
        assert_eq!(limited.len(), 3 * 48_000, "the limiter keeps every frame");
        let levels = levels_of(&limited);
        assert!(
            db(levels.true_peak) <= -0.99,
            "{} dBTP",
            db(levels.true_peak)
        );
        assert!(db(levels.true_peak) > -1.2, "{} dBTP", db(levels.true_peak));
        assert_eq!(levels.over, 0);
        // A lower ceiling is held too, and the sine stays a sine, not a
        // clipped square: its loudness falls with the ceiling.
        let lower = levels_of(&exported_sound(
            &draft,
            &mastered_request(3, Some(-6.0), None),
        ));
        assert!(db(lower.true_peak) <= -5.99, "{} dBTP", db(lower.true_peak));
        let drop = levels.integrated.expect("read") - lower.integrated.expect("read");
        assert!((drop - 5.0).abs() < 0.2, "{drop}");
        // With the limiter off the sum is clipped at full scale, as before.
        let clipped = exported_sound(&draft, &mastered_request(3, None, None));
        assert!(clipped.contains(&1.0));
        assert!(clipped.iter().all(|sample| sample.abs() <= 1.0));
    }

    /// A dense, harsh clip: a 110 Hz square wave under white noise, full
    /// scale, the same at the same time whichever window asks.
    fn harsh_clips(
        _segment: &cutlass_model::SegmentId,
        when: Micros,
        frames: u32,
        rate: u32,
    ) -> Result<ClipPcm, ExportError> {
        let first = when.0 * i64::from(rate) / 1_000_000;
        let samples = (0..i64::from(frames))
            .map(|index| {
                let at = first + index;
                let time = at as f64 / f64::from(rate);
                let square = if (2.0 * std::f64::consts::PI * 110.0 * time).sin() >= 0.0 {
                    0.7
                } else {
                    -0.7
                };
                // A fixed hash of the sample's index: white noise that
                // does not depend on how the mix is cut into windows.
                let hashed = (at as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .rotate_left(29)
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                let noise = (hashed >> 11) as f64 / (1_u64 << 53) as f64 * 2.0 - 1.0;
                (square + 0.3 * noise) as f32
            })
            .collect();
        Ok(ClipPcm::Ready(
            Pcm::from_f32(rate, ChannelLayout::mono(), samples).expect("pcm"),
        ))
    }

    /// v24 and ten more of the film remakes: a hot mix exported to AAC
    /// played back over full scale. Limited under the ceiling by the lossy
    /// headroom, the coded file decodes under the ceiling: its samples and
    /// its true peak. (The desktop on a Mac codes AAC with the platform
    /// encoder; this is the crate's own.)
    #[test]
    fn a_hot_dense_mix_coded_as_aac_decodes_under_the_ceiling() {
        use cutlass_decode::{Decoder, Output, Packet as AudioPacket};

        // The harsh clip at twice full scale: 6 dB over before the limiter.
        let draft = sound_draft(&["harsh"], 2.0, 3);
        let mut request = gif_request(TimeRange::new(0, 3_000_000));
        request.audio = Some(AudioExport {
            codec: CodecId::Aac,
            bitrate: 192_000,
            sample_rate: 48_000,
            channels: 2,
            ceiling: Some(-1.0),
            loudness: None,
        });
        let mut factory = EncodeFactory::new();
        cutlass_aac::register_encoders(&mut factory);
        let mut mux = Configured(MuxDraft::new(
            ContainerId::Isobmff,
            MuxMode::Progressive,
            IndexPlace::End,
            Limits::standard(),
        ));
        let finished = export_sound(&draft, &request, &factory, &mut mux, harsh_clips, None)
            .expect("exported");
        let mut decoder = cutlass_aac::AacDecoder::open(&CodecParams::audio(
            CodecId::Aac,
            48_000,
            ChannelLayout::stereo(),
        ))
        .expect("decoder");
        let mut decoded = Vec::new();
        for (at, stored) in finished.packets().iter().enumerate() {
            let packet = AudioPacket::audio(
                stored.bytes().to_vec(),
                i64::try_from(at).expect("index") * 1_024,
                1_024,
                48_000,
            );
            for output in Decoder::push(&mut decoder, &packet).expect("decode") {
                if let Output::Audio(audio) = output {
                    decoded.extend_from_slice(audio.pcm.as_f32().expect("floats"));
                }
            }
        }
        assert!(decoded.len() > 2 * 48_000 * 2, "{} samples", decoded.len());
        let mut meter = cutlass_audio::Meter::new(48_000, &[1.0, 1.0]).expect("meter");
        meter.push(&decoded).expect("measured");
        let levels = meter.levels();
        assert!(
            db(levels.sample_peak) <= -1.0,
            "{} dBFS",
            db(levels.sample_peak)
        );
        assert!(
            db(levels.true_peak) <= -1.0,
            "{} dBTP",
            db(levels.true_peak)
        );
        // It is limited, not turned down whole: it still reads loud.
        let loudness = levels.integrated.expect("read");
        assert!(loudness > -8.0, "{loudness} LUFS");
    }

    #[test]
    fn a_mix_under_the_ceiling_is_written_as_it_sums() {
        let draft = sound_draft(&["a"], 0.5, 1);
        let request = mastered_request(1, Some(-1.0), None);
        let unlimited = mastered_request(1, None, None);
        assert_eq!(
            exported_sound(&draft, &request),
            exported_sound(&draft, &unlimited)
        );
    }

    #[test]
    fn a_loudness_target_is_met_within_a_fifth_of_an_lu_under_the_ceiling() {
        // A quiet sine (-29 LUFS) is turned up to the target, and a peaky
        // mix, whose bursts the gain would push far past full scale, is
        // turned up and limited until it gets there.
        for (draft, target) in [
            (sound_draft(&["a"], 0.05, 4), -14.0_f32),
            (sound_draft(&["a"], 0.05, 4), -23.0),
            (sound_draft(&["peaky"], 1.0, 4), -14.0),
        ] {
            let request = mastered_request(4, Some(-1.0), Some(target));
            let samples = exported_sound(&draft, &request);
            let levels = levels_of(&samples);
            let integrated = levels.integrated.expect("read");
            assert!(
                (integrated - f64::from(target)).abs() < 0.2,
                "target {target}: {integrated:.2} LUFS, peak {:.2}",
                db(levels.true_peak)
            );
            assert!(
                db(levels.true_peak) <= -0.99,
                "{} dBTP",
                db(levels.true_peak)
            );
            // What `loudness` reads is what the file carries.
            let SoundMeasure {
                levels: read,
                gain_db,
            } = measure_sound(&draft, &request, sine_clips, None).expect("measured");
            assert_eq!(read.integrated, levels.integrated);
            assert_eq!(read.true_peak, levels.true_peak);
            assert!(gain_db > 0.0, "{gain_db}");
        }
    }

    /// Measuring for a target read the whole mix, up to nine times over,
    /// before the first progress call: 278 s at 0%, deaf to Stop.
    #[test]
    fn measuring_for_a_target_tells_its_progress_and_stops_when_asked() {
        let draft = sound_draft(&["peaky"], 1.0, 4);
        let request = mastered_request(4, Some(-1.0), Some(-14.0));
        let mux = || {
            MuxDraft::new(
                ContainerId::Isobmff,
                MuxMode::Progressive,
                IndexPlace::End,
                Limits::standard(),
            )
        };
        let windows = std::cell::Cell::new(0_usize);
        let clips = |id: &cutlass_model::SegmentId, when, frames, rate| {
            windows.set(windows.get() + 1);
            sine_clips(id, when, frames, rate)
        };
        // Told after every window, always forward, and whole at the end.
        let mut told = Vec::new();
        let mut late = 0;
        let mut last = 0;
        let finished = export_sound(
            &draft,
            &request,
            &factory(),
            &mut mux(),
            clips,
            Some(&mut |done, total| {
                told.push((done, total));
                late = late.max(windows.get() - last);
                last = windows.get();
                true
            }),
        )
        .expect("exported");
        assert_eq!(late, 1, "windows mixed with nothing told");
        assert!(told.is_sorted(), "{told:?}");
        let total = told.last().expect("told").1;
        assert_eq!(told.last(), Some(&(total, total)));
        assert_eq!(told.iter().filter(|(done, _)| *done == total).count(), 1);
        // Being heard changes no sample.
        let heard: Vec<f32> = finished.packets().iter().flat_map(samples_of).collect();
        assert_eq!(heard, exported_sound(&draft, &request));

        // A stop in the first pass is taken at once, and so is one in a
        // later pass, and the file is cancelled.
        let pass = usize::try_from(total).expect("windows");
        for at in [1, pass + 3] {
            windows.set(0);
            let mut mux = mux();
            let mut calls = 0;
            let stopped = export_sound(
                &draft,
                &request,
                &factory(),
                &mut mux,
                clips,
                Some(&mut |_, _| {
                    calls += 1;
                    calls < at
                }),
            );
            assert_eq!(stopped.err(), Some(ExportError::Cancelled));
            assert_eq!(calls, at, "told on after the stop");
            assert_eq!(windows.get(), at.min(pass), "mixed on after the stop");
            assert_eq!(mux.status(), MuxStatus::Failed);
        }

        // A movie tells it too, before its first picture.
        windows.set(0);
        let mut movie = mux();
        let mut first = None;
        let stopped = export(
            ExportRun {
                draft: &draft,
                device: &mut SoftwareDevice::new(),
                request: &request,
                factory: &factory(),
                readers: readers(),
                mux: &mut movie,
                destination: None,
                root: None,
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: Some(&mut |done, total| {
                    first.get_or_insert((done, total));
                    false
                }),
            },
            clips,
        );
        assert_eq!(stopped.err(), Some(ExportError::Cancelled));
        assert_eq!(windows.get(), 1);
        assert_eq!(first, Some((0, total)));
        assert_eq!(movie.status(), MuxStatus::Failed);
    }

    /// A target read and mixed every clip again for each of its passes.
    #[test]
    fn the_passes_of_a_target_make_the_mix_once() {
        let draft = sound_draft(&["peaky"], 1.0, 4);
        let request = mastered_request(4, Some(-1.0), Some(-14.0));
        let settings = request.audio.as_ref().expect("sound");
        let made = std::cell::Cell::new(0_usize);
        let mut passes = 0;
        let mut windows = 0;
        let mut clips = |id: &cutlass_model::SegmentId, when, frames, rate| {
            made.set(made.get() + 1);
            sine_clips(id, when, frames, rate)
        };
        super::loudness_gain(
            &draft,
            &request,
            settings,
            &mut clips,
            &mut |pass, _, total| {
                passes = pass + 1;
                windows = usize::try_from(total).expect("windows");
                true
            },
        )
        .expect("gain");
        assert!(passes > 2, "{passes} passes");
        assert_eq!(made.get(), windows);
    }

    #[test]
    fn a_mix_past_its_room_is_made_again_and_not_kept() {
        let window = |value: f32| {
            Pcm::from_f32(48_000, ChannelLayout::stereo(), vec![value; 8])
                .map_err(|_| ExportError::AudioLayout)
        };
        // Each window is 32 bytes.
        for (room, kept) in [(96, 3), (95, 0), (0, 0)] {
            let mut mix = super::KeptMix::new(room);
            let mut made = 0;
            for _ in 0..2 {
                for at in 0..3_u8 {
                    let pcm = mix
                        .window(usize::from(at), || {
                            made += 1;
                            window(f32::from(at))
                        })
                        .expect("window");
                    assert_eq!(pcm.as_f32(), Some(&[f32::from(at); 8][..]));
                }
            }
            assert_eq!(mix.windows.len(), kept, "{room}");
            assert_eq!(made, if kept == 3 { 3 } else { 6 }, "{room}");
        }
    }

    #[test]
    fn a_target_under_a_low_ceiling_takes_the_gain_that_measured_nearest() {
        // The peaky mix under a low ceiling: most of its bursts are
        // limited away, so each dB of gain adds far less loudness, and the
        // gain the search keeps is one it measured, not an untried step.
        let draft = sound_draft(&["peaky"], 1.0, 4);
        let request = mastered_request(4, Some(-6.0), Some(-14.0));
        let levels = levels_of(&exported_sound(&draft, &request));
        let integrated = levels.integrated.expect("read");
        assert!((integrated + 14.0).abs() < 0.2, "{integrated:.2} LUFS");
        assert!(
            db(levels.true_peak) <= -5.99,
            "{} dBTP",
            db(levels.true_peak)
        );
    }

    #[test]
    fn a_silent_or_short_mix_is_left_alone_by_a_loudness_target() {
        let silent = sound_draft(&["a"], 0.0, 1);
        let request = mastered_request(1, Some(-1.0), Some(-14.0));
        assert!(exported_sound(&silent, &request).iter().all(|s| *s == 0.0));
        let measure = measure_sound(&silent, &request, sine_clips, None).expect("measured");
        assert_eq!(measure.gain_db, 0.0);
        // Under 0.4 s there is no integrated loudness to bring anywhere.
        let short = sound_draft(&["a"], 0.1, 1);
        let mut brief = mastered_request(1, None, Some(-14.0));
        brief.range = TimeRange::new(0, 300_000);
        let measure = measure_sound(&short, &brief, sine_clips, None).expect("measured");
        assert_eq!(measure.gain_db, 0.0);
    }

    #[test]
    fn a_ceiling_or_target_out_of_range_writes_nothing() {
        let draft = sound_draft(&["a"], 1.0, 1);
        let before = draft.clone();
        for request in [
            mastered_request(1, Some(0.5), None),
            mastered_request(1, None, Some(-2.0)),
        ] {
            let mut mux = MuxDraft::new(
                ContainerId::Isobmff,
                MuxMode::Progressive,
                IndexPlace::End,
                Limits::standard(),
            );
            let refused = export_sound(&draft, &request, &factory(), &mut mux, sine_clips, None);
            assert_eq!(refused.err(), Some(ExportError::Mastering));
            assert_eq!(mux.status(), MuxStatus::Building, "no file was finished");
            assert_eq!(
                measure_sound(&draft, &request, sine_clips, None).err(),
                Some(ExportError::Mastering)
            );
        }
        assert_eq!(draft, before);
    }

    #[test]
    fn the_measured_mix_reads_its_loudness_and_the_samples_past_full_scale() {
        // One full-scale 997 Hz sine reads -3.01 LUFS (BS.1770-4, 2.1).
        let mut one = color_draft(240, 135, 1_000_000);
        push_sound(&mut one, "loud", 1.0, 0, false);
        let levels = measured(&one);
        let integrated = levels.integrated.expect("loudness");
        assert!((integrated + 3.01).abs() < 0.05, "{integrated}");
        assert!((levels.seconds - 1.0).abs() < 0.001);
        assert_eq!(levels.over, 0);
        // Two of them sum to twice the size, 6 dB louder, and the samples
        // the file clips are counted, not hidden by the clipping.
        push_sound(&mut one, "other", 1.0, 0, false);
        let levels = measured(&one);
        let integrated = levels.integrated.expect("loudness");
        assert!((integrated - 3.01).abs() < 0.05, "{integrated}");
        assert!(levels.sample_peak > 1.99);
        assert!(levels.over > 20_000, "{}", levels.over);
    }

    #[test]
    fn a_mix_past_full_scale_is_clipped_and_not_refused() {
        let mut request = gif_request(TimeRange::new(0, 1_000));
        request.frame_rate = FrameRate {
            numerator: 1_000,
            denominator: 1,
        };
        request.audio = Some(audio_settings());
        // Two full-scale clips sum to 2.0, and a boosted one reaches -3.0.
        let mut loud = color_draft(240, 135, 1_000_000);
        push_sound(&mut loud, "loud", 1.0, 0, false);
        push_sound(&mut loud, "other", 1.0, 0, false);
        assert_eq!(audio_bytes(&loud, &request), vec![1.0; 4]);
        let mut boosted = color_draft(240, 135, 1_000_000);
        push_sound(&mut boosted, "loud", -3.0, 0, false);
        assert_eq!(audio_bytes(&boosted, &request), vec![-1.0; 4]);
        // A mix inside full scale is handed over as it is.
        let mut quiet = color_draft(240, 135, 1_000_000);
        push_sound(&mut quiet, "loud", 0.75, 0, false);
        assert_eq!(audio_bytes(&quiet, &request), vec![0.75; 4]);
    }

    #[test]
    fn the_aac_encoder_takes_the_clipped_mix_and_refuses_the_raw_sum() {
        let mut request = gif_request(TimeRange::new(0, 200_000));
        request.audio = Some(AudioExport {
            codec: CodecId::Aac,
            bitrate: 128_000,
            sample_rate: 48_000,
            channels: 2,
            ceiling: None,
            loudness: None,
        });
        let mut factory = EncodeFactory::new();
        cutlass_aac::register_encoders(&mut factory);
        // Two full-scale clips, summed.
        let sum = Pcm::from_f32(48_000, ChannelLayout::stereo(), vec![2.0; 4_096]).expect("pcm");
        let mut raw = super::open_audio(&factory, &request)
            .expect("open")
            .expect("an encoder");
        assert!(matches!(
            raw.push(&AudioInput { pcm: sum.clone() }),
            Err(CodecError::OutOfRange)
        ));
        let clipped = super::coded_pcm(CodecId::Aac, sum).expect("clipped");
        assert!(
            clipped
                .as_f32()
                .expect("floats")
                .iter()
                .all(|sample| *sample == 1.0)
        );
        let mut encoder = super::open_audio(&factory, &request)
            .expect("open")
            .expect("an encoder");
        encoder
            .push(&AudioInput { pcm: clipped })
            .expect("the encoder takes the clipped mix");
        // A sample that is not a number is still the encoder's to refuse.
        let broken =
            Pcm::from_f32(48_000, ChannelLayout::stereo(), vec![f32::NAN, 2.0]).expect("pcm");
        let kept = super::coded_pcm(CodecId::Aac, broken).expect("kept");
        assert!(kept.as_f32().expect("floats")[0].is_nan());
        let silent =
            Pcm::from_f32(48_000, ChannelLayout::stereo(), vec![f32::NAN, 2.0]).expect("pcm");
        let alac = super::coded_pcm(CodecId::Alac, silent).expect("alac");
        assert_eq!(alac.as_f32().expect("floats"), [0.0, 1.0]);
    }

    fn wav_readers() -> ReaderFactory {
        fn open_wav(
            path: &std::path::Path,
        ) -> Result<Box<dyn cutlass_container::Demux>, cutlass_container::OpenError> {
            let file = std::fs::File::open(path).map_err(|error| {
                cutlass_container::OpenError::Source {
                    message: error.to_string(),
                }
            })?;
            let length = file
                .metadata()
                .map_err(|error| cutlass_container::OpenError::Source {
                    message: error.to_string(),
                })?
                .len();
            Ok(Box::new(cutlass_riff::WavDemux::open(file, length)?))
        }
        let mut readers = ReaderFactory::new();
        readers.register_container(cutlass_riff::probe, open_wav);
        cutlass_pcm::register_decoders(readers.decoders_mut());
        readers
    }

    /// One second of mono 16-bit PCM at 48 kHz, every sample `value`.
    fn write_wav(path: &std::path::Path, value: i16) {
        let rate = 48_000_u32;
        let payload: Vec<u8> = std::iter::repeat_n(value.to_le_bytes(), 48_000)
            .flatten()
            .collect();
        let data = u32::try_from(payload.len()).expect("size");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&rate.to_le_bytes());
        bytes.extend_from_slice(&(rate * 2).to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data.to_le_bytes());
        bytes.extend_from_slice(&payload);
        std::fs::write(path, bytes).expect("wav");
    }

    fn file_audio_samples(draft: &Draft, root: &std::path::Path) -> Vec<f32> {
        let mut request = gif_request(TimeRange::new(0, 2_000));
        request.frame_rate = FrameRate {
            numerator: 1_000,
            denominator: 1,
        };
        request.audio = Some(audio_settings());
        let mut mux = MuxDraft::new(
            ContainerId::Isobmff,
            MuxMode::Progressive,
            IndexPlace::End,
            Limits::standard(),
        );
        let mut device = SoftwareDevice::new();
        let factory = factory();
        let readers = wav_readers();
        let result = export(
            ExportRun {
                draft,
                device: &mut device,
                request: &request,
                factory: &factory,
                readers: &readers,
                mux: &mut mux,
                destination: None,
                root: Some(root),
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: None,
            },
            crate::file_audio(&readers, draft, Some(root)),
        )
        .expect("export");
        result
            .finished
            .packets()
            .iter()
            .filter(|packet| packet.stream() == 1)
            .flat_map(samples_of)
            .collect()
    }

    /// Two seconds of a full-scale 1 kHz sine, mono 16-bit at 48 kHz.
    fn write_sine_wav(path: &std::path::Path) {
        let rate = 48_000_u32;
        let payload: Vec<u8> = (0..2 * rate)
            .flat_map(|index| {
                let phase = 2.0 * std::f64::consts::PI * 1_000.0 * f64::from(index) / 48_000.0;
                ((phase.sin() * 32_767.0).round() as i16).to_le_bytes()
            })
            .collect();
        let data = u32::try_from(payload.len()).expect("size");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&rate.to_le_bytes());
        bytes.extend_from_slice(&(rate * 2).to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data.to_le_bytes());
        bytes.extend_from_slice(&payload);
        std::fs::write(path, bytes).expect("wav");
    }

    /// How far `samples` are from the best 1 kHz sine laid over them, in dB
    /// under that sine.
    fn off_the_tone(samples: &[f32]) -> f64 {
        let (mut ss, mut sc, mut cc, mut ys, mut yc) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let turn = |n: usize| std::f64::consts::TAU * 1_000.0 * n as f64 / 48_000.0;
        for (n, y) in samples.iter().enumerate() {
            let (s, c) = turn(n).sin_cos();
            ss += s * s;
            sc += s * c;
            cc += c * c;
            ys += f64::from(*y) * s;
            yc += f64::from(*y) * c;
        }
        let det = ss * cc - sc * sc;
        let (a, b) = ((ys * cc - yc * sc) / det, (yc * ss - ys * sc) / det);
        let (mut signal, mut error) = (0.0, 0.0);
        for (n, y) in samples.iter().enumerate() {
            let (s, c) = turn(n).sin_cos();
            let fit = a * s + b * c;
            signal += fit * fit;
            error += (f64::from(*y) - fit).powi(2);
        }
        10.0 * (error.max(1.0e-30) / signal).log10()
    }

    /// A compound clip at 1.5x with its pitch kept was stretched anew in
    /// every video frame of an export, 30 jumps a second, after a file
    /// clip's sound no longer was. A sound export and a movie export both
    /// follow it from frame to frame now, through the passes of a loudness
    /// target too.
    #[test]
    fn an_export_of_a_compound_clip_at_another_speed_has_no_seam_at_its_frames() {
        let root =
            std::env::temp_dir().join(format!("cutlass-export-group-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("root");
        write_sine_wav(&root.join("sine.wav"));
        // The sine for its two seconds, inside a compound clip that plays
        // a second and a half of it in a second.
        let mut inner = Draft::empty("inner");
        inner.duration = Micros(2_000_000);
        inner.materials.audios.push(cutlass_model::MaterialAudio {
            id: MaterialId::new("sine"),
            path: "sine.wav".to_owned(),
            duration: Micros(2_000_000),
            ..cutlass_model::MaterialAudio::default()
        });
        push_sound(&mut inner, "sine", 0.5, 0, false);
        {
            let segment = &mut inner.tracks.last_mut().expect("audio").segments[0];
            segment.target = TimeRange::new(0, 2_000_000);
            segment.source_range = Some(TimeRange::new(0, 2_000_000));
        }
        let mut draft = color_draft(240, 135, 1_000_000);
        draft.materials.drafts.push(cutlass_model::MaterialDraft {
            id: MaterialId::new("inside"),
            draft: Some(Box::new(inner)),
            ..cutlass_model::MaterialDraft::default()
        });
        let mut row = Track::main("groups");
        row.kind = TrackType::Audio;
        let mut group = Segment::new("group", "inside", TimeRange::new(0, 1_000_000));
        group.source_range = Some(TimeRange::new(0, 1_500_000));
        group.speed = 1.5;
        row.segments.push(group);
        draft.tracks.push(row);
        let readers = wav_readers();
        let mut request = gif_request(TimeRange::new(0, 1_000_000));
        for loudness in [None, Some(-23.0)] {
            request.audio = Some(AudioExport {
                sample_rate: 48_000,
                loudness,
                ..audio_settings()
            });
            let mut mux = MuxDraft::new(
                ContainerId::Isobmff,
                MuxMode::Progressive,
                IndexPlace::End,
                Limits::standard(),
            );
            let sound: Vec<f32> = export_sound(
                &draft,
                &request,
                &factory(),
                &mut mux,
                crate::file_audio(&readers, &draft, Some(&root)),
                None,
            )
            .expect("exported")
            .packets()
            .iter()
            .flat_map(samples_of)
            .collect();
            assert_eq!(sound.len(), 48_000);
            let off = off_the_tone(&sound[4_800..43_200]);
            assert!(off < -60.0, "sound, {loudness:?}: {off:.1} dB off the tone");
        }
        // A movie mixes each frame's sound as it draws the frame.
        request.audio = Some(AudioExport {
            sample_rate: 48_000,
            ..audio_settings()
        });
        let mut mux = MuxDraft::new(
            ContainerId::Isobmff,
            MuxMode::Progressive,
            IndexPlace::End,
            Limits::standard(),
        );
        let mut device = SoftwareDevice::new();
        let factory = factory();
        let movie: Vec<f32> = export(
            ExportRun {
                draft: &draft,
                device: &mut device,
                request: &request,
                factory: &factory,
                readers: &readers,
                mux: &mut mux,
                destination: None,
                root: Some(&root),
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: None,
            },
            crate::file_audio(&readers, &draft, Some(&root)),
        )
        .expect("export")
        .finished
        .packets()
        .iter()
        .filter(|packet| packet.stream() == 1)
        .flat_map(samples_of)
        .collect();
        assert_eq!(movie.len(), 48_000);
        let off = off_the_tone(&movie[4_800..43_200]);
        assert!(off < -60.0, "movie: {off:.1} dB off the tone");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A compound clip that is on the timeline twice, and one that is
    /// reversed, each over a clip at 1.5x with its pitch kept: the clip
    /// inside was followed by its id alone and first frame to last, so in
    /// both its stretch started again at every video frame of the movie.
    #[test]
    fn a_movie_of_a_sped_clip_in_a_compound_clip_used_twice_or_reversed_has_no_seam() {
        let root =
            std::env::temp_dir().join(format!("cutlass-export-twice-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("root");
        write_sine_wav(&root.join("sine.wav"));
        // A second and a half of the sine in a second, inside a compound
        // clip that plays at its own speed.
        let mut inner = Draft::empty("inner");
        inner.duration = Micros(1_000_000);
        inner.materials.audios.push(cutlass_model::MaterialAudio {
            id: MaterialId::new("sine"),
            path: "sine.wav".to_owned(),
            duration: Micros(2_000_000),
            ..cutlass_model::MaterialAudio::default()
        });
        push_sound(&mut inner, "sine", 0.25, 0, false);
        {
            let segment = &mut inner.tracks.last_mut().expect("audio").segments[0];
            segment.target = TimeRange::new(0, 1_000_000);
            segment.source_range = Some(TimeRange::new(0, 1_500_000));
            segment.speed = 1.5;
        }
        let readers = wav_readers();
        for (name, twice, reverse) in [("twice", true, false), ("reversed", false, true)] {
            let mut draft = color_draft(240, 135, 1_000_000);
            draft.materials.drafts.push(cutlass_model::MaterialDraft {
                id: MaterialId::new("inside"),
                draft: Some(Box::new(inner.clone())),
                ..cutlass_model::MaterialDraft::default()
            });
            for id in ["group", "copy"]
                .into_iter()
                .take(if twice { 2 } else { 1 })
            {
                let mut row = Track::main(id);
                row.kind = TrackType::Audio;
                let mut group = Segment::new(id, "inside", TimeRange::new(0, 1_000_000));
                group.source_range = Some(TimeRange::new(0, 1_000_000));
                group.reverse = reverse;
                row.segments.push(group);
                draft.tracks.push(row);
            }
            let mut request = gif_request(TimeRange::new(0, 1_000_000));
            request.audio = Some(AudioExport {
                sample_rate: 48_000,
                ..audio_settings()
            });
            let mut mux = MuxDraft::new(
                ContainerId::Isobmff,
                MuxMode::Progressive,
                IndexPlace::End,
                Limits::standard(),
            );
            let mut device = SoftwareDevice::new();
            let factory = factory();
            let movie: Vec<f32> = export(
                ExportRun {
                    draft: &draft,
                    device: &mut device,
                    request: &request,
                    factory: &factory,
                    readers: &readers,
                    mux: &mut mux,
                    destination: None,
                    root: Some(&root),
                    fonts: &cutlass_eval::NoFonts,
                    renderer: None,
                    progress: None,
                },
                crate::file_audio(&readers, &draft, Some(&root)),
            )
            .expect("export")
            .finished
            .packets()
            .iter()
            .filter(|packet| packet.stream() == 1)
            .flat_map(samples_of)
            .collect();
            assert_eq!(movie.len(), 48_000);
            // The worst 20 ms: one jump shows there.
            let worst = movie[4_800..43_200]
                .as_chunks::<960>()
                .0
                .iter()
                .map(|window| off_the_tone(window))
                .fold(f64::NEG_INFINITY, f64::max);
            assert!(worst < -60.0, "{name}: {worst:.1} dB off the tone");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// v24 and ten more of the film remakes: a hot mix played louder than
    /// the movie carried it. The same draft and the same time give the
    /// same mastered samples in playback and in a movie export (a lossy
    /// codec: the limiter the headroom under the ceiling), with the
    /// default ceiling and with a loudness target, whose gain the export
    /// measures and playback is handed.
    #[test]
    fn playback_hears_the_mastered_mix_the_movie_export_writes() {
        use cutlass_playback::{MixJob, PlayMastering, mastered_mix};

        let root =
            std::env::temp_dir().join(format!("cutlass-export-parity-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("root");
        write_sine_wav(&root.join("sine.wav"));
        let mut draft = color_draft(240, 135, 2_000_000);
        draft.materials.audios.push(cutlass_model::MaterialAudio {
            id: MaterialId::new("sine"),
            path: "sine.wav".to_owned(),
            duration: Micros(2_000_000),
            ..cutlass_model::MaterialAudio::default()
        });
        // Twice full scale: 6 dB over.
        push_sound(&mut draft, "sine", 2.0, 0, false);
        {
            let segment = &mut draft.tracks.last_mut().expect("audio").segments[0];
            segment.target = TimeRange::new(0, 2_000_000);
            segment.source_range = Some(TimeRange::new(0, 2_000_000));
        }
        let readers = wav_readers();
        for loudness in [None, Some(-20.0)] {
            draft.mastering.loudness = loudness;
            let mut request = gif_request(TimeRange::new(0, 2_000_000));
            request.audio = Some(AudioExport {
                codec: CodecId::Opus,
                sample_rate: 48_000,
                channels: 2,
                ceiling: draft.mastering.ceiling,
                loudness,
                ..audio_settings()
            });
            let gain = measure_sound(
                &draft,
                &request,
                crate::file_audio(&readers, &draft, Some(&root)),
                None,
            )
            .expect("measured")
            .gain_db;
            let mut mux = MuxDraft::new(
                ContainerId::Isobmff,
                MuxMode::Progressive,
                IndexPlace::End,
                Limits::standard(),
            );
            let exported: Vec<f32> = export_sound(
                &draft,
                &request,
                &factory(),
                &mut mux,
                crate::file_audio(&readers, &draft, Some(&root)),
                None,
            )
            .expect("exported")
            .packets()
            .iter()
            .flat_map(samples_of)
            .collect();
            assert_eq!(exported.len(), 2 * 2 * 48_000);
            let job = MixJob {
                draft: draft.clone(),
                revision: 0,
                root: Some(root.clone()),
                start: Micros(0),
                end: Micros(2_000_000),
                mastering: PlayMastering::of(&draft, gain),
            };
            let played = mastered_mix(&job, &readers, 2 * 48_000);
            assert_eq!(played.len(), exported.len());
            let apart = played
                .iter()
                .zip(&exported)
                .fold(0.0_f32, |most, (a, b)| most.max((a - b).abs()));
            assert!(apart < 1e-5, "{loudness:?}: {apart}");
            // And it is mastered: under the ceiling the headroom lower.
            let mut meter = cutlass_audio::Meter::new(48_000, &[1.0, 1.0]).expect("meter");
            meter.push(&played).expect("measured");
            let levels = meter.levels();
            let peak = db(levels.true_peak);
            assert!(peak <= -1.0 - f64::from(LOSSY_HEADROOM_DB) + 0.01, "{peak}");
            match loudness {
                // Held at the ceiling, not turned down whole.
                None => assert!(peak > -3.0, "{peak}"),
                Some(target) => {
                    let heard = levels.integrated.expect("read");
                    assert!((heard - f64::from(target)).abs() < 0.2, "{heard} {gain}");
                }
            }
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Normalize: a clip is measured alone, whatever its volume, and the
    /// gain stored for it brings it to the target in the export.
    #[test]
    fn a_clip_measured_alone_meets_its_target_with_the_gain_it_stores() {
        let root =
            std::env::temp_dir().join(format!("cutlass-export-clip-lufs-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("root");
        write_sine_wav(&root.join("sine.wav"));
        let mut draft = color_draft(240, 135, 2_000_000);
        draft.materials.audios.push(cutlass_model::MaterialAudio {
            id: MaterialId::new("sine"),
            path: "sine.wav".to_owned(),
            duration: Micros(2_000_000),
            ..cutlass_model::MaterialAudio::default()
        });
        push_sound(&mut draft, "sine", 1.0, 0, false);
        let id = {
            let segment = &mut draft.tracks.last_mut().expect("audio").segments[0];
            segment.target = TimeRange::new(0, 2_000_000);
            segment.source_range = Some(TimeRange::new(0, 2_000_000));
            segment.id.clone()
        };
        let readers = wav_readers();
        let loud = crate::clip_loudness(&draft, &id, &readers, Some(&root)).expect("measured");
        // The clip's own volume and a muted track do not change what it
        // measures: the gain goes under the volume.
        let mut quieter = draft.clone();
        {
            let track = quieter.tracks.last_mut().expect("audio");
            track.segments[0].volume = 0.25;
            track.attribute = TrackAttribute(TrackAttribute::MUTE);
        }
        let same = crate::clip_loudness(&quieter, &id, &readers, Some(&root)).expect("measured");
        assert!((same - loud).abs() < 1e-9, "{same} {loud}");

        let gain = crate::normalize_gain(loud, -23.0);
        draft.tracks.last_mut().expect("audio").segments[0].normalize =
            Some(cutlass_model::Normalize::new(-23.0, gain));
        let sound = AudioExport {
            ceiling: None,
            loudness: None,
            ..crate::MOVIE_SOUND
        };
        let heard = crate::measure_mix(
            &draft,
            TimeRange::new(0, 2_000_000),
            sound,
            &readers,
            Some(&root),
        )
        .expect("mix")
        .levels
        .integrated
        .expect("loudness");
        assert!((heard + 23.0).abs() < 0.1, "{heard} after {gain} dB");
        // Measured again, a normalized clip reads as before: its own gain
        // is not counted twice.
        let again = crate::clip_loudness(&draft, &id, &readers, Some(&root)).expect("measured");
        assert!((again - loud).abs() < 1e-9);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A clip's voice, normalize gain and filled side are heard alike in
    /// playback's windows and the export's frames, sample for sample.
    #[test]
    fn playback_hears_the_voice_and_gain_the_export_writes() {
        use cutlass_playback::{MixJob, PlayMastering, mastered_mix};

        let root =
            std::env::temp_dir().join(format!("cutlass-export-voice-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("root");
        write_sine_wav(&root.join("sine.wav"));
        let mut draft = color_draft(240, 135, 2_000_000);
        draft.materials.audios.push(cutlass_model::MaterialAudio {
            id: MaterialId::new("sine"),
            path: "sine.wav".to_owned(),
            duration: Micros(2_000_000),
            ..cutlass_model::MaterialAudio::default()
        });
        push_sound(&mut draft, "sine", 0.5, 0, false);
        draft.mastering = cutlass_model::Mastering {
            ceiling: None,
            loudness: None,
            ..draft.mastering.clone()
        };
        let readers = wav_readers();
        for voice in ["church", "deep", "right_ear", "glitch"] {
            {
                let segment = &mut draft.tracks.last_mut().expect("audio").segments[0];
                segment.target = TimeRange::new(0, 2_000_000);
                segment.source_range = Some(TimeRange::new(0, 2_000_000));
                segment.voice = Some(cutlass_model::VoiceChange::new(voice, 0.9));
                segment.normalize = Some(cutlass_model::Normalize::new(-14.0, 3.0));
                segment.fill_channel = Some(cutlass_model::FillChannel::Left);
            }
            let mut request = gif_request(TimeRange::new(0, 2_000_000));
            request.audio = Some(AudioExport {
                codec: CodecId::Opus,
                sample_rate: 48_000,
                channels: 2,
                ceiling: None,
                loudness: None,
                ..audio_settings()
            });
            let mut mux = MuxDraft::new(
                ContainerId::Isobmff,
                MuxMode::Progressive,
                IndexPlace::End,
                Limits::standard(),
            );
            let exported: Vec<f32> = export_sound(
                &draft,
                &request,
                &factory(),
                &mut mux,
                crate::file_audio(&readers, &draft, Some(&root)),
                None,
            )
            .expect("exported")
            .packets()
            .iter()
            .flat_map(samples_of)
            .collect();
            assert_eq!(exported.len(), 2 * 2 * 48_000);
            let job = MixJob {
                draft: draft.clone(),
                revision: 0,
                root: Some(root.clone()),
                start: Micros(0),
                end: Micros(2_000_000),
                mastering: PlayMastering::of(&draft, 0.0),
            };
            let played = mastered_mix(&job, &readers, 2 * 48_000);
            assert_eq!(played.len(), exported.len());
            let apart = played
                .iter()
                .zip(&exported)
                .fold(0.0_f32, |most, (a, b)| most.max((a - b).abs()));
            assert!(apart < 1e-5, "{voice}: {apart}");
            // The voice is heard: the export is not the plain clip's.
            let plain = {
                let mut plain = draft.clone();
                plain.tracks.last_mut().expect("audio").segments[0].voice = None;
                let job = MixJob {
                    draft: plain,
                    ..job
                };
                mastered_mix(&job, &readers, 2 * 48_000)
            };
            let changed = plain
                .iter()
                .zip(&exported)
                .fold(0.0_f32, |most, (a, b)| most.max((a - b).abs()));
            assert!(changed > 1e-2, "{voice} changed nothing");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn file_audio_reads_each_clip_from_the_project_and_a_path_outside_is_silent() {
        let root =
            std::env::temp_dir().join(format!("cutlass-export-sound-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("root");
        write_wav(&root.join("tone.wav"), 16_384);
        let mut draft = color_draft(240, 135, 1_000_000);
        draft.materials.audios.push(cutlass_model::MaterialAudio {
            id: MaterialId::new("tone"),
            path: "tone.wav".to_owned(),
            duration: Micros(1_000_000),
            ..cutlass_model::MaterialAudio::default()
        });
        push_sound(&mut draft, "tone", 1.0, 0, false);
        draft.tracks.last_mut().expect("audio").segments[0].source_range =
            Some(TimeRange::new(0, 1_000_000));
        let before = draft.clone();
        let samples = file_audio_samples(&draft, &root);
        assert_eq!(samples.len(), 8, "two frames of 4 kHz audio");
        // The file is silent before its first frame, so the first two
        // samples are the resampler's way up to the tone.
        assert!(samples[0] > 0.2 && samples[1] > 0.4, "{samples:?}");
        for sample in &samples[2..] {
            assert!((sample - 0.5).abs() < 0.01, "{samples:?}");
        }
        assert_eq!(draft, before);

        draft.materials.audios[0].path = "../tone.wav".to_owned();
        let escaped = file_audio_samples(&draft, &root);
        assert_eq!(escaped, vec![0.0; 8]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn each_clip_is_asked_for_its_sound_at_the_frame_time() {
        let mut request = gif_request(TimeRange::new(0, 3_000));
        request.frame_rate = FrameRate {
            numerator: 1_000,
            denominator: 1,
        };
        request.audio = Some(audio_settings());
        let mut draft = color_draft(240, 135, 1_000_000);
        push_sound(&mut draft, "loud", 1.0, 0, false);
        let mut mux = MuxDraft::new(
            ContainerId::Isobmff,
            MuxMode::Progressive,
            IndexPlace::End,
            Limits::standard(),
        );
        let mut device = SoftwareDevice::new();
        let factory = factory();
        let mut asked = Vec::new();
        export(
            ExportRun {
                draft: &draft,
                device: &mut device,
                request: &request,
                factory: &factory,
                readers: readers(),
                mux: &mut mux,
                destination: None,
                root: None,
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: None,
            },
            |segment, when, _, _| {
                asked.push((segment.as_str().to_owned(), when));
                Ok(ClipPcm::Ready(tone(1.0)))
            },
        )
        .expect("audio");
        let loud = |time| ("loud".to_owned(), Micros(time));
        assert_eq!(asked, vec![loud(0), loud(1_000), loud(2_000)]);
    }

    #[test]
    fn a_clip_that_starts_and_ends_inside_frames_is_written_at_its_own_times() {
        // Frames of a millisecond, four samples each at 4 kHz. The clip
        // starts half a frame in and ends half a frame into the third.
        let mut request = gif_request(TimeRange::new(0, 4_000));
        request.frame_rate = FrameRate {
            numerator: 1_000,
            denominator: 1,
        };
        request.audio = Some(audio_settings());
        let mut draft = color_draft(240, 135, 1_000_000);
        push_sound(&mut draft, "loud", 1.0, 0, false);
        draft.tracks.last_mut().expect("audio").segments[0].target = TimeRange::new(500, 2_000);
        let mut mux = MuxDraft::new(
            ContainerId::Isobmff,
            MuxMode::Progressive,
            IndexPlace::End,
            Limits::standard(),
        );
        let mut device = SoftwareDevice::new();
        let factory = factory();
        let mut asked = Vec::new();
        let result = export(
            ExportRun {
                draft: &draft,
                device: &mut device,
                request: &request,
                factory: &factory,
                readers: readers(),
                mux: &mut mux,
                destination: None,
                root: None,
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: None,
            },
            |_, when, frames, _| {
                asked.push((when, frames));
                // A whole frame of tone, whatever was asked for.
                Ok(ClipPcm::Ready(tone(1.0)))
            },
        )
        .expect("audio");
        // The clip is asked for from its own start, and for no more than is
        // left of it.
        assert_eq!(
            asked,
            vec![(Micros(500), 2), (Micros(1_000), 4), (Micros(2_000), 2)]
        );
        // Every frame is still four samples, so later sound stays in time.
        let samples: Vec<f32> = result
            .finished
            .packets()
            .iter()
            .filter(|packet| packet.stream() == 1)
            .flat_map(samples_of)
            .collect();
        let mut want = vec![0.0; 2];
        want.extend([1.0; 8]);
        want.extend([0.0; 6]);
        assert_eq!(samples, want);
    }

    /// A mux that notes which stream each packet arrives on, in order.
    struct Order {
        inner: MuxDraft,
        streams: Vec<u32>,
    }

    impl Mux for Order {
        fn family(&self) -> ContainerId {
            self.inner.family()
        }
        fn add_stream(
            &mut self,
            stream: cutlass_container::NewStream,
        ) -> Result<cutlass_container::TrackId, cutlass_container::MuxError> {
            self.inner.add_stream(stream)
        }
        fn write_packet(
            &mut self,
            packet: &cutlass_codec::Packet,
        ) -> Result<(), cutlass_container::MuxError> {
            self.streams.push(packet.stream());
            self.inner.write_packet(packet)
        }
        fn interleave(&mut self) -> Result<(), cutlass_container::MuxError> {
            self.inner.interleave()
        }
        fn cancel(&mut self) {
            self.inner.cancel();
        }
        fn finish(
            &mut self,
            durations: &[cutlass_container::TrackDuration],
        ) -> Result<cutlass_container::FinishedMux, cutlass_container::FailedMux> {
            self.inner.finish(durations)
        }
        fn status(&self) -> MuxStatus {
            self.inner.status()
        }
    }

    /// A draft mux that takes a codec's configuration, as an MP4 does.
    struct Configured(MuxDraft);

    impl Mux for Configured {
        fn family(&self) -> ContainerId {
            self.0.family()
        }
        fn add_stream(
            &mut self,
            stream: cutlass_container::NewStream,
        ) -> Result<cutlass_container::TrackId, cutlass_container::MuxError> {
            self.0.add_stream(stream)
        }
        fn write_packet(
            &mut self,
            packet: &cutlass_codec::Packet,
        ) -> Result<(), cutlass_container::MuxError> {
            self.0.write_packet(packet)
        }
        fn interleave(&mut self) -> Result<(), cutlass_container::MuxError> {
            self.0.interleave()
        }
        fn cancel(&mut self) {
            self.0.cancel();
        }
        fn finish(
            &mut self,
            durations: &[cutlass_container::TrackDuration],
        ) -> Result<cutlass_container::FinishedMux, cutlass_container::FailedMux> {
            self.0.finish(durations)
        }
        fn status(&self) -> MuxStatus {
            self.0.status()
        }
        fn set_config(
            &mut self,
            _track: cutlass_container::TrackId,
            _config: &[u8],
        ) -> Result<(), cutlass_container::MuxError> {
            Ok(())
        }
    }

    #[test]
    fn each_frame_s_sound_follows_its_picture_into_the_file() {
        let mut request = gif_request(TimeRange::new(0, 3_000));
        request.frame_rate = FrameRate {
            numerator: 1_000,
            denominator: 1,
        };
        request.audio = Some(audio_settings());
        let mut draft = color_draft(240, 135, 1_000_000);
        push_sound(&mut draft, "loud", 1.0, 0, false);
        let mut mux = Order {
            inner: MuxDraft::new(
                ContainerId::Isobmff,
                MuxMode::Progressive,
                IndexPlace::End,
                Limits::standard(),
            ),
            streams: Vec::new(),
        };
        let mut device = SoftwareDevice::new();
        let factory = factory();
        export(
            ExportRun {
                draft: &draft,
                device: &mut device,
                request: &request,
                factory: &factory,
                readers: readers(),
                mux: &mut mux,
                destination: None,
                root: None,
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: None,
            },
            |_, _, _, _| Ok(ClipPcm::Ready(tone(1.0))),
        )
        .expect("export");
        let video = mux.streams[0];
        let last_video = mux.streams.iter().rposition(|stream| *stream == video);
        let first_audio = mux.streams.iter().position(|stream| *stream != video);
        assert!(
            first_audio
                .zip(last_video)
                .is_some_and(|(audio, video)| audio < video),
            "sound came after every picture: {:?}",
            mux.streams
        );
    }

    #[test]
    fn exported_audio_is_the_mix_with_mute_solo_volume_and_fades() {
        let mut request = gif_request(TimeRange::new(0, 1_000));
        request.frame_rate = FrameRate {
            numerator: 1_000,
            denominator: 1,
        };
        request.audio = Some(audio_settings());

        let mut muted = color_draft(240, 135, 1_000_000);
        let before = muted.clone();
        push_sound(&mut muted, "loud", 1.0, TrackAttribute::MUTE, false);
        assert_eq!(audio_bytes(&muted, &request), vec![0.0; 4]);
        assert_eq!(muted.duration, before.duration);

        let mut gained = color_draft(240, 135, 1_000_000);
        push_sound(&mut gained, "loud", 0.5, 0, false);
        assert_eq!(audio_bytes(&gained, &request), vec![0.5; 4]);

        let mut faded = color_draft(240, 135, 1_000_000);
        push_sound(&mut faded, "loud", 1.0, 0, true);
        assert_eq!(audio_bytes(&faded, &request), vec![0.0, 0.25, 0.5, 0.75]);
        // The fade in ends with the clip's first frame. The frame after it
        // is a window of the same clip and is not faded again.
        let mut later = request.clone();
        later.range = TimeRange::new(1_000, 1_000);
        assert_eq!(audio_bytes(&faded, &later), vec![1.0; 4]);

        let mut solo = color_draft(240, 135, 1_000_000);
        push_sound(&mut solo, "heard", 1.0, TrackAttribute::SOLO, false);
        push_sound(&mut solo, "other", 1.0, TrackAttribute::MUTE_BY_SOLO, false);
        assert_eq!(audio_bytes(&solo, &request), vec![0.25; 4]);

        let mut summed = color_draft(240, 135, 1_000_000);
        push_sound(&mut summed, "left", 1.0, 0, false);
        push_sound(&mut summed, "right", 1.0, 0, false);
        assert_eq!(audio_bytes(&summed, &request), vec![0.5; 4]);

        let mut missing = color_draft(240, 135, 1_000_000);
        push_sound(&mut missing, "loud", 1.0, 0, false);
        let before_missing = missing.clone();
        let mut mux = MuxDraft::new(
            ContainerId::Isobmff,
            MuxMode::Progressive,
            IndexPlace::End,
            Limits::standard(),
        );
        let mut device = SoftwareDevice::new();
        let factory = factory();
        let error = export(
            ExportRun {
                draft: &missing,
                device: &mut device,
                request: &request,
                factory: &factory,
                readers: readers(),
                mux: &mut mux,
                destination: None,
                root: None,
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: None,
            },
            |_, _, _, _| Ok(ClipPcm::Missing),
        )
        .expect_err("wait");
        assert_eq!(
            error,
            ExportError::Audio(cutlass_eval::AudioError::NotReady)
        );
        assert_eq!(missing, before_missing);
    }

    #[test]
    fn a_range_past_the_start_writes_caption_times_that_start_with_its_picture() {
        let mut draft = color_draft(240, 135, 4_000_000);
        let mut text = MaterialText::new("words");
        text.content = "Later".to_owned();
        draft.materials.texts.push(text);
        draft.tracks[0].segments.push(Segment::new(
            "caption",
            "words",
            TimeRange::new(2_500_000, 500_000),
        ));
        let dir = std::env::temp_dir().join(format!(
            "cutlass-export-ranged-captions-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("dir");
        // In a sliver after frame 60 starts: the first frame drawn is 61.
        let mut request = gif_request(TimeRange::new(2_000_010, 1_000_000));
        request.sidecar = Some(SidecarRequest {
            kind: SidecarKind::Srt,
            name: "cut".to_owned(),
        });
        let mut mux = MuxDraft::new(
            ContainerId::Isobmff,
            MuxMode::Progressive,
            IndexPlace::End,
            Limits::standard(),
        );
        let mut device = SoftwareDevice::new();
        let factory = factory();
        let result = export(
            ExportRun {
                draft: &draft,
                device: &mut device,
                request: &request,
                factory: &factory,
                readers: readers(),
                mux: &mut mux,
                destination: Some(&dir),
                root: None,
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: None,
            },
            |_, _, _, _| Ok(ClipPcm::Missing),
        )
        .expect("ranged export with captions");
        assert_eq!(result.frames[0].time, Micros(2_033_334));
        let first = result.finished.packets()[0]
            .timestamp()
            .presentation()
            .unwrap();
        assert_eq!(first, 0, "the picture starts with the file");
        // The caption shows 466 ms after that first frame, for half a
        // second: its times are the file's, not the timeline's 2.5 s.
        let body = std::fs::read_to_string(result.sidecar.expect("path")).expect("read");
        assert_eq!(body, "1\n00:00:00,466 --> 00:00:00,966\nLater\n\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_sidecar_is_srt_or_plain_text_and_the_draft_stays() {
        let mut draft = color_draft(240, 135, 1_000_000);
        draft.duration = Micros(9_000);
        let mut text = MaterialText::new("words");
        text.font_name = "StyledFace".to_owned();
        text.words = WordColumns {
            start_time: vec![0],
            end_time: vec![500],
            text: vec!["Hello".to_owned()],
            ..WordColumns::default()
        };
        draft.materials.texts.push(text);
        draft.tracks[0].segments.push(Segment::new(
            "caption",
            "words",
            TimeRange::new(0, 1_000_000),
        ));
        let before = draft.clone();
        let dir = std::env::temp_dir().join(format!("cutlass-export-run-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("dir");
        let mut request = gif_request(TimeRange::new(0, 33_334));
        request.sidecar = Some(SidecarRequest {
            kind: SidecarKind::Srt,
            name: "captions".to_owned(),
        });
        let mut mux = MuxDraft::new(
            ContainerId::Isobmff,
            MuxMode::Progressive,
            IndexPlace::End,
            Limits::standard(),
        );
        let mut device = SoftwareDevice::new();
        let factory = factory();
        let result = export(
            ExportRun {
                draft: &draft,
                device: &mut device,
                request: &request,
                factory: &factory,
                readers: readers(),
                mux: &mut mux,
                destination: Some(&dir),
                root: None,
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: None,
            },
            |_, _, _, _| Ok(ClipPcm::Missing),
        )
        .expect("sidecar");
        let path = result.sidecar.expect("path");
        let body = std::fs::read_to_string(&path).expect("read");
        assert!(body.contains("Hello"));
        assert!(body.contains("-->"));
        assert!(!body.contains("StyledFace"));
        assert_eq!(draft, before);
        assert_eq!(draft.duration, Micros(9_000));

        request.sidecar.as_mut().expect("sidecar").kind = SidecarKind::Ass;
        let error = export(
            ExportRun {
                draft: &draft,
                device: &mut device,
                request: &request,
                factory: &factory,
                readers: readers(),
                mux: &mut MuxDraft::new(
                    ContainerId::Isobmff,
                    MuxMode::Progressive,
                    IndexPlace::End,
                    Limits::standard(),
                ),
                destination: Some(&dir),
                root: None,
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: None,
            },
            |_, _, _, _| Ok(ClipPcm::Missing),
        )
        .expect_err("ass");
        assert_eq!(error, ExportError::Ass);
        assert_eq!(draft, before);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn scaled_output_keeps_the_eval_pixels_and_encodes_the_fitted_size() {
        let draft = color_draft(960, 480, 1_000_000);
        let request = gif_request(TimeRange::new(0, 33_334));
        let mut mux = MuxDraft::new(
            ContainerId::Isobmff,
            MuxMode::Progressive,
            IndexPlace::End,
            Limits::standard(),
        );
        let mut device = SoftwareDevice::new();
        let factory = factory();
        let result = export(
            ExportRun {
                draft: &draft,
                device: &mut device,
                request: &request,
                factory: &factory,
                readers: readers(),
                mux: &mut mux,
                destination: None,
                root: None,
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: None,
            },
            |_, _, _, _| Ok(ClipPcm::Missing),
        )
        .expect("scale");
        assert_eq!(result.output_width, 480);
        assert_eq!(result.output_height, 240);
        assert_eq!(
            (result.frames[0].width, result.frames[0].height),
            (960, 480)
        );
        assert_eq!(result.finished.packets()[0].bytes(), red(480, 240));
        let mut playback = SoftwareDevice::new();
        let played = played_rgba(&draft, Micros(0), &mut playback);
        assert_eq!(played, red(960, 480));
        assert_eq!(
            scale_rgba(960, 480, &played, 480, 240).unwrap(),
            result.finished.packets()[0].bytes()
        );
    }

    #[test]
    fn shrinking_averages_what_each_pixel_covers_and_growing_repeats() {
        // Black and white columns, one pixel wide: nearest pixel would keep
        // only one of them.
        let stripes: Vec<u8> = (0..8 * 2)
            .flat_map(|index| {
                let value = if index % 2 == 0 { 0 } else { 255 };
                [value, value, value, 255]
            })
            .collect();
        let half = scale_rgba(8, 2, &stripes, 4, 1).expect("half");
        assert!(
            half.chunks(4).all(|pixel| pixel == [128, 128, 128, 255]),
            "{half:?}"
        );

        // A transparent pixel's colour stays out of its opaque neighbour.
        let edge = [255, 0, 0, 255, 0, 255, 0, 0];
        assert_eq!(
            scale_rgba(2, 1, &edge, 1, 1).expect("edge"),
            [255, 0, 0, 128]
        );

        // Two pixels grown to four repeat each one.
        let pair = [0, 0, 0, 255, 255, 255, 255, 255];
        let grown = scale_rgba(2, 1, &pair, 4, 1).expect("grown");
        let reds: Vec<u8> = grown.chunks(4).map(|pixel| pixel[0]).collect();
        assert_eq!(reds, [0, 0, 255, 255]);

        // A 1080p frame shrunk to 720p keeps a solid colour exactly.
        let solid = red(1920, 1080);
        assert_eq!(
            scale_rgba(1920, 1080, &solid, 1280, 720).expect("720"),
            red(1280, 720)
        );
    }

    #[test]
    fn an_audio_window_past_the_sample_cap_is_refused() {
        let draft = color_draft(240, 135, 1_000_000);
        let before = draft.clone();
        let mut request = gif_request(TimeRange::new(0, 1_000_000));
        request.frame_rate = FrameRate {
            numerator: 1,
            denominator: 1,
        };
        request.audio = Some(AudioExport {
            codec: CodecId::Opus,
            bitrate: 128_000,
            sample_rate: u32::MAX,
            channels: 1,
            ceiling: None,
            loudness: None,
        });
        let mut mux = MuxDraft::new(
            ContainerId::Isobmff,
            MuxMode::Progressive,
            IndexPlace::End,
            Limits::standard(),
        );
        let mut device = SoftwareDevice::new();
        let factory = factory();
        let error = export(
            ExportRun {
                draft: &draft,
                device: &mut device,
                request: &request,
                factory: &factory,
                readers: readers(),
                mux: &mut mux,
                destination: None,
                root: None,
                fonts: &cutlass_eval::NoFonts,
                renderer: None,
                progress: None,
            },
            |_, _, _, _| Ok(ClipPcm::Missing),
        )
        .expect_err("limit");
        assert_eq!(error, ExportError::Limit);
        assert_eq!(draft, before);
    }

    #[test]
    fn a_film_showing_a_model_is_refused_without_a_gpu_and_one_that_does_not_is_not() {
        let mut draft = Draft::empty("draft");
        (draft.canvas_config.width, draft.canvas_config.height) = (320, 180);
        draft.duration = Micros(2_000_000);
        draft.materials.videos.push(cutlass_model::MaterialVideo {
            id: "m".into(),
            path: "/nowhere/robot.glb".to_owned(),
            ..cutlass_model::MaterialVideo::default()
        });
        let mut segment = Segment::new("a", "m", TimeRange::new(1_000_000, 1_000_000));
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        draft.tracks[0].segments.push(segment);
        let run = |range: TimeRange| {
            let request = gif_request(range);
            let mut mux = MuxDraft::new(
                ContainerId::Isobmff,
                MuxMode::Progressive,
                IndexPlace::End,
                Limits::standard(),
            );
            let mut device = SoftwareDevice::new();
            let factory = factory();
            export(
                ExportRun {
                    draft: &draft,
                    device: &mut device,
                    request: &request,
                    factory: &factory,
                    readers: readers(),
                    mux: &mut mux,
                    destination: None,
                    root: None,
                    fonts: &cutlass_eval::NoFonts,
                    renderer: None,
                    progress: None,
                },
                |_, _, _, _| Ok(ClipPcm::Missing),
            )
        };
        let error = run(TimeRange::new(500_000, 1_000_000)).expect_err("a model");
        assert_eq!(
            error.to_string(),
            "the 3D model robot.glb is drawn on a graphics processor (GPU), \
             and this computer gave none"
        );
        assert!(run(TimeRange::new(0, 1_000_000)).is_ok());
        // One frame alone is refused the same way, as the backstop.
        let still = super::still_rgba(
            &draft,
            &mut SoftwareDevice::new(),
            Micros(1_500_000),
            readers(),
            None,
            &cutlass_eval::NoFonts,
            None,
        );
        assert_eq!(still.expect_err("a model"), error);
    }

    const SAMPLE_TTF: &[u8] = include_bytes!("../../font/fixtures/sample.ttf");

    struct SampleFace;

    impl cutlass_eval::Fonts for SampleFace {
        fn face(&self, path: &str) -> Option<&[u8]> {
            (path == "sample.ttf").then_some(SAMPLE_TTF)
        }
    }

    #[test]
    fn a_text_face_is_drawn_and_a_missing_face_is_not() {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 320;
        draft.canvas_config.height = 180;
        draft.duration = Micros(1_000_000);
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("caption"),
            content: "A".to_owned(),
            font_size: 64.0,
            font_path: "sample.ttf".to_owned(),
            text_color: "#FFFFFF".to_owned(),
            ..MaterialText::default()
        });
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "caption", TimeRange::new(0, 1_000_000)));
        let mut device = SoftwareDevice::new();
        let mut clips = OpenClips::new();
        let bare = super::evaluated_frame(super::FrameInputs {
            draft: &draft,
            device: &mut device,
            time: Micros(0),
            ready_at: Micros(0),
            media: readers(),
            clips: &mut clips,
            root: None,
            fonts: &cutlass_eval::NoFonts,
            renderer: None,
            output: None,
            kept: None,
        })
        .expect("bare");
        let mut clips = OpenClips::new();
        let drawn = super::evaluated_frame(super::FrameInputs {
            draft: &draft,
            device: &mut device,
            time: Micros(0),
            ready_at: Micros(0),
            media: readers(),
            clips: &mut clips,
            root: None,
            fonts: &SampleFace,
            renderer: None,
            output: None,
            kept: None,
        })
        .expect("drawn");
        assert!(bare.pixels.iter().all(|byte| *byte == 0));
        assert_ne!(bare.pixels, drawn.pixels);
        assert!(drawn.pixels.iter().any(|byte| *byte != 0));
    }
}
