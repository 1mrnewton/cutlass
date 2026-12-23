//! `PictureSource` over decoded pictures.
//!
//! Text and shapes never open a decoder. A platform buffer stays a platform
//! buffer. Coded video goes through `cutlass-color`. A still is scaled to
//! 8-bit, mapped through its gamma or profile, then premultiplied. A layout
//! neither path can convert is a named miss.

use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};

use cutlass_codec::access::{
    BitDepth, ColorMatrix, ColorPrimaries, ColorRange, ColorType, PixelFormat, Transfer,
    Transparency,
};
use cutlass_color::{Depth, Input, Layout, Matrix, Outcome, Picture as ColorPicture, Request};
use cutlass_container::DisplayQuarter;
use cutlass_decode::StillImage;
use cutlass_gpu::Extent;
use cutlass_model::{Draft, Micros, Segment, SegmentId};
use cutlass_picture::{CpuBytes, Picture, PictureSource, PlatformBuffer, Sample};

use crate::ahead::ReadAhead;
use crate::cache::FrameWindow;
use crate::clock::ClockKind;
use crate::error::EngineError;
use crate::map::{self, TimelineMap};
use crate::reader::{DecodedFrame, Media, MediaInfo, ReaderFactory};

/// Decoded pictures for one segment.
pub struct VideoSource {
    path: PathBuf,
    media: RefCell<Media>,
    pub(crate) map: TimelineMap,
    cache: RefCell<FrameWindow<DecodedFrame>>,
    clock: ClockKind,
    decodes: Cell<u32>,
    display: DisplayQuarter,
    /// A decode thread an export-clock read waits on instead of decoding here.
    ahead: Option<ReadAhead>,
    /// Off, a read whose picture the thread has not decoded yet returns the
    /// picture this clip showed last instead of waiting. Preview turns it off.
    patient: Cell<bool>,
    /// A read returned an earlier picture than the one asked for.
    stale: Cell<bool>,
    /// The clip has just come on, at this source time, and has shown no
    /// picture since. See [`Self::hold_from`].
    entered: Cell<Option<Micros>>,
    /// A read had no picture to give, and the caller should keep what it
    /// has on screen.
    missing: Cell<bool>,
    /// An animated GIF or WebP plays round and round for as long as its
    /// clip lasts: the length of one round.
    round: Option<i64>,
}

impl VideoSource {
    /// Decode this clip on its own thread, `frames` pictures ahead.
    ///
    /// The thread opens the file again through `factory`. An export-clock
    /// read then waits on it instead of decoding on the caller's thread, and
    /// moving forward finds the next picture already decoded. Playback-clock
    /// reads are unchanged.
    pub fn read_ahead(
        &mut self,
        factory: &ReaderFactory,
        frames: usize,
    ) -> Result<(), EngineError> {
        let mut media = factory.open(&self.path)?;
        media.set_still_edge(self.still_edge());
        self.ahead = Some(ReadAhead::start(media, self.map.source.clone(), frames)?);
        Ok(())
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Whether this source reads `plan` from the file `factory` would open
    /// for it now, unchanged since it was opened. Such a source shows the
    /// same pictures a new one would, with its decoded pictures and its
    /// thread already there.
    #[must_use]
    pub fn reads(&self, factory: &ReaderFactory, plan: &SegmentPlan) -> bool {
        let media = self.media.borrow();
        self.path == plan.path
            && self.map == plan.map
            && factory.stand_in(&plan.path) == media.opened()
            && media.unchanged()
    }

    #[must_use]
    pub fn info(&self) -> MediaInfo {
        self.media.borrow().info().clone()
    }

    /// Make a still's picture no longer than `edge`; see
    /// [`Media::set_still_edge`]. Set it before [`Self::read_ahead`]: a new
    /// edge drops the pictures stored and stops the decode thread, which
    /// would still make them at the old size.
    pub fn set_still_edge(&mut self, edge: u32) {
        let mut media = self.media.borrow_mut();
        let was = media.still_edge();
        media.set_still_edge(edge);
        if media.still_edge() != was {
            drop(media);
            self.cache.borrow_mut().clear();
            self.ahead = None;
        }
    }

    /// The longest edge a still's picture is made at.
    #[must_use]
    pub fn still_edge(&self) -> u32 {
        self.media.borrow().still_edge()
    }

    #[must_use]
    pub fn decodes(&self) -> u32 {
        self.decodes.get()
    }

    /// Clockwise quarter turn from the file. [`DisplayQuarter::Zero`] leaves
    /// the decoded picture unchanged.
    #[must_use]
    pub const fn display(&self) -> DisplayQuarter {
        self.display
    }

    #[must_use]
    pub fn cached(&self) -> usize {
        self.cache.borrow().len()
    }

    /// The picture's own time at timeline `time`, wrapped into one round
    /// for an animated still.
    fn source_at(&self, time: Micros) -> Result<Micros, map::MapError> {
        let source = map::map_timeline(&self.map, time)?;
        Ok(match self.round {
            Some(round) => Micros(source.0.rem_euclid(round)),
            None => source,
        })
    }

    /// The picture at `time`. Playback misses without decoding. Export decodes and waits.
    pub fn picture_at(&self, time: Micros) -> Result<Picture, EngineError> {
        to_picture(&self.frame_at(time)?)
    }

    /// Wait for the picture asked for, or not. See [`Self::take_stale`].
    pub fn set_patient(&self, patient: bool) {
        self.patient.set(patient);
    }

    /// Whether a read since the last call returned an earlier picture than
    /// the one asked for, because the clip's thread was still decoding it.
    /// The flag clears.
    pub fn take_stale(&self) -> bool {
        self.stale.replace(false)
    }

    /// The clip comes on at `time`. Until a picture it plays from there is
    /// decoded, a read that does not wait is [`EngineError::NotReady`] and
    /// marks the clip missing, instead of returning a picture the clip
    /// showed some other time or waiting for one. Once its thread has tried
    /// and found none, a read is what one that waits would be, and nothing
    /// is missing. `None` ends that. A time
    /// outside the clip, or a clip without a thread, changes nothing.
    pub fn hold_from(&self, time: Option<Micros>) {
        let from = time.filter(|_| self.ahead.is_some());
        self.entered
            .set(from.and_then(|time| self.source_at(time).ok()));
    }

    /// Whether a read since the last call had no picture to give. See
    /// [`Self::hold_from`]. The flag clears.
    pub fn take_missing(&self) -> bool {
        self.missing.replace(false)
    }

    /// Drop the decoded pictures and stop decoding until the clip is read
    /// or prefetched again. Its file stays open.
    pub fn rest(&self) {
        self.cache.borrow_mut().clear();
        if let Some(ahead) = &self.ahead {
            ahead.rest();
        }
    }

    /// Start decoding the picture at `time` on the clip's thread without
    /// waiting. A clip without a thread, or a time outside the clip, is left
    /// alone.
    pub fn prefetch(&self, time: Micros) {
        if let (Some(ahead), Ok(source)) = (&self.ahead, self.source_at(time)) {
            ahead.prefetch(source);
        }
    }

    /// The decoded picture at `time`, before color conversion, for a pass
    /// that converts on the GPU. It is cached and decoded like
    /// [`Self::picture_at`].
    pub fn decoded_at(&self, time: Micros) -> Result<DecodedFrame, EngineError> {
        self.frame_at(time)
    }

    /// The decoded picture at `time`. A clip that is not patient and whose
    /// thread has not decoded it yet returns the stored picture nearest it
    /// and marks itself stale. A clip with nothing stored waits.
    fn frame_at(&self, time: Micros) -> Result<DecodedFrame, EngineError> {
        let source = self.source_at(time)?;
        let cached = self.cache.borrow().get(source.0).cloned();
        if let Some(frame) = cached {
            self.entered.set(None);
            return Ok(frame);
        }
        if self.clock == ClockKind::Playback {
            return Err(EngineError::NotReady);
        }
        let held = match &self.ahead {
            Some(ahead) if !self.patient.get() => match ahead.try_picture(source)? {
                Some(held) => held,
                None => {
                    if let Some(entry) = self.entered.get() {
                        let Some(held) = ahead.since(entry, source)? else {
                            self.missing.set(true);
                            return Err(EngineError::NotReady);
                        };
                        self.entered.set(None);
                        self.stale.set(true);
                        return Ok(held.frame);
                    }
                    let shown = ahead
                        .nearest(source)
                        .map(|held| held.frame)
                        .or_else(|| self.cache.borrow().nearest(source.0).cloned());
                    if let Some(shown) = shown {
                        self.stale.set(true);
                        return Ok(shown);
                    }
                    ahead.picture(source)?
                }
            },
            Some(ahead) => ahead.picture(source)?,
            None => self.decode(source)?,
        };
        self.entered.set(None);
        let frame = held.frame.clone();
        self.cache
            .borrow_mut()
            .insert(held.start.0, held.end.0, held.frame);
        Ok(frame)
    }

    fn decode(&self, source: Micros) -> Result<crate::reader::HeldFrame, EngineError> {
        self.decodes.set(self.decodes.get().saturating_add(1));
        self.media.borrow_mut().decode_at(source, &self.map.source)
    }
}

impl PictureSource for VideoSource {
    fn sample(&self, time: Micros) -> Sample {
        match self.picture_at(time) {
            Ok(picture) => Sample::Ready(picture),
            Err(_) => Sample::Miss,
        }
    }
}

/// Opens the segment's file. The draft is only borrowed.
///
/// A relative path is opened from the process directory. [`open_segment_in`]
/// joins that path to a project folder instead.
pub fn open_segment(
    factory: &ReaderFactory,
    draft: &Draft,
    id: &SegmentId,
    clock: ClockKind,
    window: usize,
) -> Result<VideoSource, EngineError> {
    open_segment_in(factory, draft, id, clock, window, None)
}

/// Opens the segment's file. A relative path stays inside `root`.
///
/// An absolute path is opened as stored. Without `root`, a relative path is
/// opened from the process directory. `..` is refused when `root` is set.
pub fn open_segment_in(
    factory: &ReaderFactory,
    draft: &Draft,
    id: &SegmentId,
    clock: ClockKind,
    window: usize,
    root: Option<&Path>,
) -> Result<VideoSource, EngineError> {
    open_plan(factory, segment_plan_in(draft, id, root)?, clock, window)
}

/// The file and the time map a segment's pictures are read with.
///
/// Two sources opened from equal plans, on an unchanged file, show the
/// same pictures. See [`VideoSource::reads`].
#[derive(Clone, Debug, PartialEq)]
pub struct SegmentPlan {
    pub path: PathBuf,
    pub map: TimelineMap,
}

/// What [`open_segment_in`] opens for segment `id`, without opening it.
pub fn segment_plan_in(
    draft: &Draft,
    id: &SegmentId,
    root: Option<&Path>,
) -> Result<SegmentPlan, EngineError> {
    let segment = media_segment(draft, id)?;
    let Some(stored) = map::media_path(draft, segment) else {
        return Err(EngineError::MissingFile {
            path: PathBuf::new(),
        });
    };
    let path = located_media(root, stored).ok_or_else(|| EngineError::MissingFile {
        path: PathBuf::from(stored),
    })?;
    Ok(SegmentPlan {
        path,
        map: map::placement_of(draft, segment)?,
    })
}

/// Open the pictures `plan` names.
pub fn open_plan(
    factory: &ReaderFactory,
    plan: SegmentPlan,
    clock: ClockKind,
    window: usize,
) -> Result<VideoSource, EngineError> {
    open_at(factory, plan.map, clock, window, plan.path)
}

/// The segment `id` on `draft`, when it is a decoder input.
fn media_segment<'a>(draft: &'a Draft, id: &SegmentId) -> Result<&'a Segment, EngineError> {
    let segment = draft
        .tracks
        .iter()
        .flat_map(|track| track.segments.iter())
        .find(|segment| segment.id == *id)
        .ok_or(EngineError::MissingSegment)?;
    if map::is_graphic(draft, segment) {
        return Err(EngineError::NotMedia);
    }
    Ok(segment)
}

/// Opens the pictures of segment `id` from `path`, a file that holds the
/// stretch of the segment's own file starting at `held_from`: a copy made
/// of that stretch, such as an enhanced one. Each time is read from the
/// copy at its place in that stretch, so the clip's trim, speed, reverse
/// and freeze show the same frames they would from the source.
pub fn open_segment_from(
    factory: &ReaderFactory,
    draft: &Draft,
    id: &SegmentId,
    clock: ClockKind,
    window: usize,
    path: PathBuf,
    held_from: Micros,
) -> Result<VideoSource, EngineError> {
    open_plan(
        factory,
        segment_plan_from(draft, id, path, held_from)?,
        clock,
        window,
    )
}

/// What [`open_segment_from`] opens, without opening it.
pub fn segment_plan_from(
    draft: &Draft,
    id: &SegmentId,
    path: PathBuf,
    held_from: Micros,
) -> Result<SegmentPlan, EngineError> {
    let segment = media_segment(draft, id)?;
    let mut map = map::placement_of(draft, segment)?;
    let shift = |time: Micros| {
        time.0
            .checked_sub(held_from.0)
            .filter(|shifted| *shifted >= 0)
            .map(Micros)
            .ok_or(EngineError::Outside)
    };
    map.source.start = shift(map.source.start)?;
    map.freeze = map.freeze.map(shift).transpose()?;
    Ok(SegmentPlan { path, map })
}

fn open_at(
    factory: &ReaderFactory,
    map: TimelineMap,
    clock: ClockKind,
    window: usize,
    path: PathBuf,
) -> Result<VideoSource, EngineError> {
    let media = factory.open(&path)?;
    let display = media.info().display;
    let round = (media.info().family == cutlass_codec::ContainerId::Still)
        .then_some(media.info().duration)
        .flatten()
        .map(|duration| duration.0)
        .filter(|duration| *duration > 0);
    Ok(VideoSource {
        path,
        media: RefCell::new(media),
        map,
        cache: RefCell::new(FrameWindow::new(window)?),
        clock,
        decodes: Cell::new(0),
        display,
        ahead: None,
        patient: Cell::new(true),
        stale: Cell::new(false),
        entered: Cell::new(None),
        missing: Cell::new(false),
        round,
    })
}

/// A relative media path joined to `root`. `..` and a path outside `root` are refused.
#[must_use]
pub fn media_in_project(root: &Path, stored: &str) -> Option<PathBuf> {
    let path = Path::new(stored);
    if stored.is_empty() || path.is_absolute() {
        return None;
    }
    if path
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return None;
    }
    let joined = root.join(path);
    let root = root.canonicalize().ok()?;
    let canonical = joined.canonicalize().ok()?;
    canonical.starts_with(&root).then_some(canonical)
}

fn located_media(root: Option<&Path>, stored: &str) -> Option<PathBuf> {
    if stored.is_empty() {
        return None;
    }
    let path = Path::new(stored);
    if path.is_absolute() {
        return Some(path.to_path_buf());
    }
    match root {
        Some(root) => media_in_project(root, stored),
        None => Some(PathBuf::from(stored)),
    }
}

/// The CPU or platform picture for one decoded frame.
pub fn decoded_picture(frame: &DecodedFrame) -> Result<Picture, EngineError> {
    to_picture(frame)
}

fn to_picture(frame: &DecodedFrame) -> Result<Picture, EngineError> {
    match frame.on_cpu()?.as_ref() {
        DecodedFrame::Platform {
            width,
            height,
            token,
        } => Ok(Picture::Platform(PlatformBuffer {
            extent: Extent {
                width: *width,
                height: *height,
            },
            token: *token,
        })),
        DecodedFrame::Still(picture) => Ok(Picture::Cpu(picture.clone())),
        DecodedFrame::Coded {
            width,
            height,
            pixel,
            primaries,
            transfer,
            matrix,
            range,
            bytes,
        } => coded_bytes(
            *pixel,
            (*width, *height),
            (*primaries, *transfer, *matrix, *range),
            bytes,
        ),
        DecodedFrame::Surface { .. } => Err(EngineError::ColorMiss {
            layout: "surface".to_owned(),
        }),
    }
}

fn coded_bytes(
    pixel: PixelFormat,
    (width, height): (u32, u32),
    (primaries, transfer, matrix, range): (ColorPrimaries, Transfer, ColorMatrix, ColorRange),
    bytes: &[u8],
) -> Result<Picture, EngineError> {
    let miss = || EngineError::ColorMiss {
        layout: pixel_layout(pixel).to_owned(),
    };
    if pixel == PixelFormat::Rgba8 {
        // Straight sRGB RGBA, such as each frame of a GIF: premultiply it.
        let mut rgba = bytes.to_vec();
        for pixel in rgba.as_chunks_mut::<4>().0 {
            let alpha = pixel[3];
            for channel in &mut pixel[..3] {
                *channel = premultiply(*channel, alpha);
            }
        }
        return CpuBytes::new(width, height, rgba)
            .map(Picture::Cpu)
            .map_err(|_| miss());
    }
    let picture = planar(pixel, width, height, bytes)
        .and_then(|planes| planes.tagged(primaries, transfer, matrix, range))
        .ok_or_else(miss)?;
    let working = match cutlass_color::convert(Input::Cpu(picture), &Request::draft(0)) {
        Ok(Outcome::Working(working)) => working,
        Ok(Outcome::Platform { .. }) | Err(_) => return Err(miss()),
    };
    CpuBytes::new(width, height, working.rgba)
        .map(Picture::Cpu)
        .map_err(|_| miss())
}

/// The planes of a tightly packed planar picture, borrowed from its bytes.
struct Planes<'a> {
    layout: Layout,
    depth: Depth,
    /// The planes are G, B, and R.
    gbr: bool,
    width: u32,
    height: u32,
    y: &'a [u8],
    u: &'a [u8],
    v: &'a [u8],
}

/// Packed planar bytes are the first plane, then the second, then the third,
/// with no stride: the order `PictureOutput` stores. A sample past 8 bits
/// is two bytes. `None` for a format that is not three planes, or bytes of
/// another length.
fn planar(pixel: PixelFormat, width: u32, height: u32, bytes: &[u8]) -> Option<Planes<'_>> {
    use PixelFormat as P;
    let (layout, depth, gbr) = match pixel {
        P::Yuv420p => (Layout::Yuv420, Depth::Eight, false),
        P::Yuv422p => (Layout::Yuv422, Depth::Eight, false),
        P::Yuv440p => (Layout::Yuv440, Depth::Eight, false),
        P::Yuv444p => (Layout::Yuv444, Depth::Eight, false),
        P::Gbrp => (Layout::Yuv444, Depth::Eight, true),
        P::Yuv420p10 => (Layout::Yuv420, Depth::Ten, false),
        P::Yuv422p10 => (Layout::Yuv422, Depth::Ten, false),
        P::Yuv440p10 => (Layout::Yuv440, Depth::Ten, false),
        P::Yuv444p10 => (Layout::Yuv444, Depth::Ten, false),
        P::Gbrp10 => (Layout::Yuv444, Depth::Ten, true),
        P::Yuv420p12 => (Layout::Yuv420, Depth::Twelve, false),
        P::Yuv422p12 => (Layout::Yuv422, Depth::Twelve, false),
        P::Yuv440p12 => (Layout::Yuv440, Depth::Twelve, false),
        P::Yuv444p12 => (Layout::Yuv444, Depth::Twelve, false),
        P::Gbrp12 => (Layout::Yuv444, Depth::Twelve, true),
        P::None | P::Rgba8 | P::Gray8 | P::Gray10 => return None,
    };
    let sample = if depth == Depth::Eight { 1 } else { 2 };
    let (chroma_width, chroma_height) = pixel.chroma_wh(width, height)?;
    let plane = |w: u32, h: u32| -> Option<usize> {
        usize::try_from(w)
            .ok()?
            .checked_mul(usize::try_from(h).ok()?)?
            .checked_mul(sample)
    };
    let y_len = plane(width, height)?;
    let chroma_len = plane(chroma_width, chroma_height)?;
    let u_end = y_len.checked_add(chroma_len)?;
    let v_end = u_end.checked_add(chroma_len)?;
    if bytes.len() != v_end {
        return None;
    }
    Some(Planes {
        layout,
        depth,
        gbr,
        width,
        height,
        y: &bytes[..y_len],
        u: &bytes[y_len..u_end],
        v: &bytes[u_end..v_end],
    })
}

impl<'a> Planes<'a> {
    /// The picture the color crate converts, with the tags the stream
    /// names. GBR planes take no matrix. An unnamed matrix is BT.709 and
    /// an unnamed range is studio swing. `None` for a matrix the color
    /// crate has no weights for, or the identity matrix on planes that
    /// are not GBR.
    fn tagged(
        self,
        primaries: ColorPrimaries,
        transfer: Transfer,
        matrix: ColorMatrix,
        range: ColorRange,
    ) -> Option<ColorPicture<'a>> {
        let matrix = if self.gbr {
            Matrix::Identity
        } else {
            match Matrix::from_matrix(matrix).ok()? {
                Matrix::Identity => return None,
                named => named,
            }
        };
        Some(ColorPicture {
            layout: self.layout,
            depth: self.depth,
            width: self.width,
            height: self.height,
            y: self.y,
            u: self.u,
            v: self.v,
            y_stride: 0,
            chroma_stride: 0,
            range,
            matrix,
            primaries,
            curve: cutlass_color::curve_from_codec(transfer),
        })
    }
}

/// Coded samples become premultiplied 8-bit RGBA.
///
/// A depth below 8 bits and a 16-bit sample use `sample * 255 / max`.
/// Palette alpha past the table is opaque. A color key compares the coded
/// samples. The straight sample is mapped, then partial alpha is
/// `(channel * alpha + 127) / 255`. A gamma of zero, with no sRGB intent and
/// no readable profile, is a color miss.
///
/// A still with an edge past [`cutlass_gpu::MAX_EDGE`], such as a 61
/// megapixel photo or a panorama, is shrunk until its longer edge fits,
/// keeping its shape. A clip fits its picture to the canvas by shape, so it
/// is drawn at the same size with fewer pixels.
pub(crate) fn still_bytes(image: &StillImage, max_edge: u32) -> Result<CpuBytes, EngineError> {
    let miss = || EngineError::ColorMiss {
        layout: still_layout(image).to_owned(),
    };
    let (width, height, rgba) = still_rgba(image, max_edge).ok_or_else(miss)?;
    CpuBytes::new(width, height, rgba).map_err(|_| miss())
}

#[cfg(test)]
fn still_picture(image: &StillImage) -> Result<Picture, EngineError> {
    still_bytes(image, cutlass_gpu::MAX_EDGE).map(Picture::Cpu)
}

/// The still as premultiplied RGBA, shrunk by area to fit `max_edge`.
fn still_rgba(image: &StillImage, max_edge: u32) -> Option<(u32, u32, Vec<u8>)> {
    if image.width == 0 || image.height == 0 || max_edge == 0 {
        return None;
    }
    let channels = image.color.channels();
    if channels == 0 {
        return None;
    }
    let width = usize::try_from(image.width).ok()?;
    let height = usize::try_from(image.height).ok()?;
    let row_samples = width.checked_mul(channels)?;
    if image.samples.len() != row_samples.checked_mul(height)? {
        return None;
    }
    let map = cutlass_color::StillMap::prepare(&cutlass_color::StillTags {
        gamma_times_100000: image.gamma_times_100000,
        chromaticity: image.chromaticity,
        srgb_intent: image.srgb_intent,
        icc_profile: &image.icc_profile,
    })
    .ok()?;
    let row = |y: usize, line: &mut [u8]| -> Option<()> {
        let samples = image
            .samples
            .get(y.checked_mul(row_samples)?..y.checked_add(1)?.checked_mul(row_samples)?)?;
        for (chunk, slot) in samples.chunks(channels).zip(line.as_chunks_mut::<4>().0) {
            let (red, green, blue, alpha) = straight(image, chunk)?;
            let [red, green, blue] = map.map_rgb([red, green, blue]);
            slot[0] = premultiply(red, alpha);
            slot[1] = premultiply(green, alpha);
            slot[2] = premultiply(blue, alpha);
            slot[3] = alpha;
        }
        Some(())
    };
    let row_len = width.checked_mul(4)?;
    let (out_width, out_height) = fitted(image.width, image.height, max_edge);
    if (out_width, out_height) == (image.width, image.height) {
        let mut rgba = vec![0_u8; row_len.checked_mul(height)?];
        for (y, line) in rgba.chunks_exact_mut(row_len).enumerate() {
            row(y, line)?;
        }
        return Some((image.width, image.height, rgba));
    }
    let across = area_taps(width, usize::try_from(out_width).ok()?);
    let down = area_taps(height, usize::try_from(out_height).ok()?);
    let out_row = across.len().checked_mul(4)?;
    let mut line = vec![0_u8; row_len];
    // The last source row made narrow, kept because two output rows can
    // share it.
    let mut narrow = vec![0_f32; out_row];
    let mut narrow_row = None;
    let mut sum = vec![0_f32; out_row];
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(out_row.checked_mul(down.len())?)
        .ok()?;
    for (first, weights) in &down {
        sum.fill(0.0);
        for (offset, weight) in weights.iter().enumerate() {
            let y = first.checked_add(offset)?;
            if narrow_row != Some(y) {
                row(y, &mut line)?;
                narrow.fill(0.0);
                for ((first_x, weights_x), out) in across.iter().zip(narrow.as_chunks_mut::<4>().0)
                {
                    let pixels = line.get(first_x.checked_mul(4)?..)?.as_chunks::<4>().0;
                    for (weight_x, pixel) in weights_x.iter().zip(pixels) {
                        for (channel, sample) in out.iter_mut().zip(pixel) {
                            *channel += weight_x * f32::from(*sample);
                        }
                    }
                }
                narrow_row = Some(y);
            }
            for (total, value) in sum.iter_mut().zip(&narrow) {
                *total += weight * value;
            }
        }
        // Each premultiplied channel is at most its alpha in every source
        // pixel, so it still is after the same weighted sum and rounding.
        rgba.extend(
            sum.iter()
                .map(|value| value.round().clamp(0.0, 255.0) as u8),
        );
    }
    Some((out_width, out_height, rgba))
}

/// The still's own size, or its size shrunk until the longer edge is
/// `max_edge`, the other edge rounded and at least 1.
fn fitted(width: u32, height: u32, max_edge: u32) -> (u32, u32) {
    if width <= max_edge && height <= max_edge {
        return (width, height);
    }
    let long = u64::from(width.max(height));
    let shrink = |edge: u32| {
        let scaled = (u64::from(edge) * u64::from(max_edge) + long / 2) / long;
        u32::try_from(scaled.clamp(1, u64::from(max_edge))).unwrap_or(max_edge)
    };
    (shrink(width), shrink(height))
}

/// For each of `to` output samples, the first of the `from` source samples
/// it covers and the share of it each covered sample gives: an average over
/// the area. The shares of one output sample add up to 1.
fn area_taps(from: usize, to: usize) -> Vec<(usize, Vec<f32>)> {
    let step = from as f64 / to as f64;
    (0..to)
        .map(|out| {
            let start = out as f64 * step;
            let end = ((out + 1) as f64 * step).min(from as f64);
            let first = (start.floor() as usize).min(from.saturating_sub(1));
            let last = (end.ceil() as usize).clamp(first + 1, from);
            let weights = (first..last)
                .map(|at| {
                    let covered = end.min(at as f64 + 1.0) - start.max(at as f64);
                    (covered.max(0.0) / step) as f32
                })
                .collect();
            (first, weights)
        })
        .collect()
}

fn straight(image: &StillImage, samples: &[u16]) -> Option<(u8, u8, u8, u8)> {
    let max = image.depth.max_sample();
    match image.color {
        ColorType::Gray => {
            let sample = *samples.first()?;
            let gray = scale_sample(sample, max)?;
            let alpha = match &image.transparency {
                Transparency::None => 255,
                Transparency::ColorKey(key) if key.len() == 1 && key[0] == sample => 0,
                Transparency::ColorKey(key) if key.len() == 1 => 255,
                Transparency::ColorKey(_) | Transparency::PaletteAlpha(_) => return None,
            };
            Some((gray, gray, gray, alpha))
        }
        ColorType::GrayAlpha => {
            if !matches!(image.transparency, Transparency::None) {
                return None;
            }
            let gray = scale_sample(*samples.first()?, max)?;
            let alpha = scale_sample(*samples.get(1)?, max)?;
            Some((gray, gray, gray, alpha))
        }
        ColorType::Rgb => {
            let red_s = *samples.first()?;
            let green_s = *samples.get(1)?;
            let blue_s = *samples.get(2)?;
            let alpha = match &image.transparency {
                Transparency::None => 255,
                Transparency::ColorKey(key)
                    if key.len() == 3
                        && key[0] == red_s
                        && key[1] == green_s
                        && key[2] == blue_s =>
                {
                    0
                }
                Transparency::ColorKey(key) if key.len() == 3 => 255,
                Transparency::ColorKey(_) | Transparency::PaletteAlpha(_) => return None,
            };
            Some((
                scale_sample(red_s, max)?,
                scale_sample(green_s, max)?,
                scale_sample(blue_s, max)?,
                alpha,
            ))
        }
        ColorType::Rgba => {
            if !matches!(image.transparency, Transparency::None) {
                return None;
            }
            Some((
                scale_sample(*samples.first()?, max)?,
                scale_sample(*samples.get(1)?, max)?,
                scale_sample(*samples.get(2)?, max)?,
                scale_sample(*samples.get(3)?, max)?,
            ))
        }
        ColorType::Indexed => {
            let index = usize::from(*samples.first()?);
            let entry = image.palette.get(index)?;
            let alpha = match &image.transparency {
                Transparency::None => 255,
                Transparency::PaletteAlpha(table) => table.get(index).copied().unwrap_or(255),
                Transparency::ColorKey(_) => return None,
            };
            Some((entry.red, entry.green, entry.blue, alpha))
        }
    }
}

fn scale_sample(sample: u16, max: u16) -> Option<u8> {
    if max == 0 || sample > max {
        return None;
    }
    let scaled = u32::from(sample)
        .checked_mul(255)?
        .checked_div(u32::from(max))?;
    u8::try_from(scaled).ok()
}

fn premultiply(channel: u8, alpha: u8) -> u8 {
    if alpha == 255 {
        return channel;
    }
    let mixed = u16::from(channel) * u16::from(alpha) + 127;
    u8::try_from(mixed / 255).unwrap_or(0)
}

fn still_layout(image: &StillImage) -> &'static str {
    match (image.color, image.depth) {
        (ColorType::Gray, BitDepth::Eight) => "gray8",
        (ColorType::Rgb, BitDepth::Eight) => "rgb8",
        (ColorType::Rgba, BitDepth::Eight) => "rgba8",
        (ColorType::GrayAlpha, BitDepth::Eight) => "gray-alpha8",
        (ColorType::Indexed, BitDepth::Eight) => "indexed8",
        _ => "still",
    }
}

fn pixel_layout(pixel: PixelFormat) -> &'static str {
    match pixel {
        PixelFormat::Rgba8 => "rgba8",
        PixelFormat::Yuv420p => "yuv420p",
        PixelFormat::Yuv422p => "yuv422p",
        PixelFormat::Yuv440p => "yuv440p",
        PixelFormat::Yuv444p => "yuv444p",
        PixelFormat::Gbrp => "gbrp",
        PixelFormat::Yuv420p10 => "yuv420p10",
        PixelFormat::Yuv420p12 => "yuv420p12",
        PixelFormat::Yuv422p10 => "yuv422p10",
        PixelFormat::Yuv422p12 => "yuv422p12",
        PixelFormat::Yuv440p10 => "yuv440p10",
        PixelFormat::Yuv440p12 => "yuv440p12",
        PixelFormat::Yuv444p10 => "yuv444p10",
        PixelFormat::Yuv444p12 => "yuv444p12",
        PixelFormat::Gbrp10 => "gbrp10",
        PixelFormat::Gbrp12 => "gbrp12",
        PixelFormat::Gray8 => "gray8",
        PixelFormat::Gray10 => "gray10",
        PixelFormat::None => "none",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cutlass_codec::access::Rgb8;

    fn row(color: ColorType, depth: BitDepth, samples: Vec<u16>) -> StillImage {
        let channels = u32::try_from(color.channels()).unwrap_or(1);
        let width = u32::try_from(samples.len()).unwrap_or(0) / channels;
        StillImage::from_samples(width, 1, color, depth, samples)
    }

    fn rgba(image: StillImage) -> Vec<u8> {
        let Picture::Cpu(bytes) = still_picture(&image).expect("picture") else {
            panic!("cpu");
        };
        bytes.into_rgba()
    }

    #[test]
    fn a_relative_path_stays_inside_the_project_and_a_parent_is_refused() {
        let root = std::env::temp_dir().join(format!("cutlass-media-root-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("Resources")).expect("root");
        std::fs::write(root.join("Resources/clip.png"), b"png").expect("file");
        let resolved = media_in_project(&root, "Resources/clip.png").expect("inside");
        assert!(resolved.ends_with("Resources/clip.png"));
        assert!(media_in_project(&root, "../clip.png").is_none());
        assert!(media_in_project(&root, "/tmp/clip.png").is_none());
        assert!(media_in_project(&root, "").is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn eight_bit_color_keeps_its_samples_and_partial_alpha_is_premultiplied() {
        assert_eq!(
            rgba(row(
                ColorType::Rgb,
                BitDepth::Eight,
                vec![10, 20, 30, 40, 50, 60]
            )),
            vec![10, 20, 30, 255, 40, 50, 60, 255]
        );
        assert_eq!(
            rgba(row(ColorType::Gray, BitDepth::Eight, vec![7])),
            vec![7, 7, 7, 255]
        );
        assert_eq!(
            rgba(row(
                ColorType::Rgba,
                BitDepth::Eight,
                vec![200, 10, 20, 128]
            )),
            vec![100, 5, 10, 128]
        );
        assert_eq!(
            rgba(row(ColorType::GrayAlpha, BitDepth::Eight, vec![100, 128])),
            vec![50, 50, 50, 128]
        );
    }

    #[test]
    fn a_palette_a_color_key_and_a_narrow_sample_scale_to_eight_bits() {
        let mut indexed = row(ColorType::Indexed, BitDepth::Eight, vec![0, 1]);
        indexed.palette = vec![
            Rgb8 {
                red: 255,
                green: 0,
                blue: 0,
            },
            Rgb8 {
                red: 0,
                green: 255,
                blue: 0,
            },
        ];
        indexed.transparency = Transparency::PaletteAlpha(vec![0, 255]);
        assert_eq!(rgba(indexed), vec![0, 0, 0, 0, 0, 255, 0, 255]);

        let mut keyed = row(ColorType::Gray, BitDepth::Eight, vec![4, 5]);
        keyed.transparency = Transparency::ColorKey(vec![4]);
        assert_eq!(rgba(keyed), vec![0, 0, 0, 0, 5, 5, 5, 255]);

        assert_eq!(
            rgba(row(ColorType::Gray, BitDepth::One, vec![0, 1])),
            vec![0, 0, 0, 255, 255, 255, 255, 255]
        );
        assert_eq!(
            rgba(row(
                ColorType::Rgb,
                BitDepth::Sixteen,
                vec![65535, 0, 32896]
            )),
            vec![255, 0, 128, 255]
        );
    }

    #[test]
    fn reference_gamma_and_an_unreadable_profile_keep_the_samples() {
        let mut tagged = row(ColorType::Rgb, BitDepth::Eight, vec![1, 2, 3]);
        tagged.gamma_times_100000 = Some(45_455);
        tagged.icc_profile = vec![1, 2, 3, 4];
        assert_eq!(rgba(tagged), vec![1, 2, 3, 255]);
    }

    #[test]
    fn linear_gamma_is_encoded_before_premultiply() {
        let mut gray = row(ColorType::Gray, BitDepth::Eight, vec![128]);
        gray.gamma_times_100000 = Some(100_000);
        assert_eq!(rgba(gray), vec![186, 186, 186, 255]);

        let mut partial = row(ColorType::GrayAlpha, BitDepth::Eight, vec![100, 128]);
        partial.gamma_times_100000 = Some(100_000);
        assert_eq!(rgba(partial), vec![84, 84, 84, 128]);

        let mut wide = row(ColorType::Gray, BitDepth::Sixteen, vec![32_768]);
        wide.gamma_times_100000 = Some(100_000);
        assert_eq!(rgba(wide), vec![186, 186, 186, 255]);

        let mut intent = row(ColorType::Rgb, BitDepth::Eight, vec![128, 10, 20]);
        intent.gamma_times_100000 = Some(100_000);
        intent.srgb_intent = Some(0);
        assert_eq!(rgba(intent), vec![128, 10, 20, 255]);

        let mut zero_intent = row(ColorType::Rgb, BitDepth::Eight, vec![128, 10, 20]);
        zero_intent.gamma_times_100000 = Some(0);
        zero_intent.srgb_intent = Some(0);
        assert_eq!(rgba(zero_intent), vec![128, 10, 20, 255]);

        let mut broken = row(ColorType::Gray, BitDepth::Eight, vec![128]);
        broken.gamma_times_100000 = Some(100_000);
        broken.icc_profile = vec![1, 2, 3, 4];
        assert_eq!(rgba(broken), vec![186, 186, 186, 255]);

        let mut zero = row(ColorType::Gray, BitDepth::Eight, vec![128]);
        zero.gamma_times_100000 = Some(0);
        assert!(matches!(
            still_picture(&zero),
            Err(EngineError::ColorMiss { .. })
        ));
    }

    #[test]
    fn chromaticity_and_a_profile_move_the_straight_sample() {
        let mut shifted = row(ColorType::Rgb, BitDepth::Eight, vec![180, 80, 40]);
        shifted.gamma_times_100000 = Some(45_455);
        shifted.chromaticity = Some([
            31_270, 32_900, 50_000, 30_000, 30_000, 60_000, 15_000, 6_000,
        ]);
        assert_eq!(rgba(shifted), vec![180, 93, 86, 255]);

        let mut ignored = row(ColorType::Gray, BitDepth::Eight, vec![128]);
        ignored.gamma_times_100000 = Some(100_000);
        ignored.chromaticity = Some([31_270, 0, 64_000, 33_000, 30_000, 60_000, 15_000, 6_000]);
        assert_eq!(rgba(ignored), vec![186, 186, 186, 255]);

        let mut profiled = row(ColorType::Gray, BitDepth::Eight, vec![128]);
        profiled.gamma_times_100000 = Some(45_455);
        profiled.srgb_intent = Some(1);
        profiled.icc_profile = linear_bt709_profile();
        assert_eq!(rgba(profiled), vec![186, 186, 186, 255]);

        let mut indexed = row(ColorType::Indexed, BitDepth::Eight, vec![0]);
        indexed.palette = vec![Rgb8 {
            red: 128,
            green: 128,
            blue: 128,
        }];
        indexed.gamma_times_100000 = Some(100_000);
        assert_eq!(rgba(indexed), vec![186, 186, 186, 255]);
    }

    fn linear_bt709_profile() -> Vec<u8> {
        let columns = [
            [0.4124564, 0.2126729, 0.0193339],
            [0.3575761, 0.7151522, 0.1191920],
            [0.1804375, 0.0721750, 0.9503041],
        ];
        let illuminant = [0.95047, 1.0, 1.08883];
        let signatures: [[u8; 4]; 6] = [*b"rXYZ", *b"gXYZ", *b"bXYZ", *b"rTRC", *b"gTRC", *b"bTRC"];
        let mut tags = Vec::new();
        for column in columns {
            tags.push(xyz_tag(column));
        }
        for _ in 0..3 {
            tags.push(curv_tag(256));
        }
        let mut body = vec![0_u8; 128];
        body[16..20].copy_from_slice(b"RGB ");
        body[20..24].copy_from_slice(b"XYZ ");
        body[36..40].copy_from_slice(b"acsp");
        for (index, value) in illuminant.iter().enumerate() {
            let at = 68 + index * 4;
            body[at..at + 4].copy_from_slice(&fixed(*value).to_be_bytes());
        }
        let mut cursor = 132 + signatures.len() * 12;
        let mut entries = Vec::new();
        for (signature, tag) in signatures.iter().zip(&tags) {
            entries.push((*signature, cursor, tag.len()));
            cursor = cursor.saturating_add(tag.len()).div_ceil(4) * 4;
        }
        body.extend(
            u32::try_from(signatures.len())
                .expect("count")
                .to_be_bytes(),
        );
        for (signature, offset, size) in &entries {
            body.extend(signature);
            body.extend(u32::try_from(*offset).expect("offset").to_be_bytes());
            body.extend(u32::try_from(*size).expect("size").to_be_bytes());
        }
        for tag in tags {
            let pad = (4 - tag.len() % 4) % 4;
            body.extend(tag);
            body.extend(std::iter::repeat_n(0, pad));
        }
        let size = u32::try_from(body.len()).expect("size");
        body[..4].copy_from_slice(&size.to_be_bytes());
        body
    }

    fn xyz_tag(xyz: [f64; 3]) -> Vec<u8> {
        let mut tag = Vec::new();
        tag.extend(b"XYZ ");
        tag.extend([0, 0, 0, 0]);
        for value in xyz {
            tag.extend(fixed(value).to_be_bytes());
        }
        tag
    }

    fn curv_tag(gamma_8_8: u16) -> Vec<u8> {
        let mut tag = Vec::new();
        tag.extend(b"curv");
        tag.extend([0, 0, 0, 0]);
        tag.extend(1_u32.to_be_bytes());
        tag.extend(gamma_8_8.to_be_bytes());
        tag
    }

    fn fixed(value: f64) -> i32 {
        value.mul_add(65_536.0, 0.0).round() as i32
    }

    /// The RGBA of a coded picture with BT.709 primaries and transfer, the
    /// draft's own, so that only the matrix and the range move a sample.
    fn coded(
        pixel: PixelFormat,
        size: (u32, u32),
        matrix: ColorMatrix,
        range: ColorRange,
        bytes: &[u8],
    ) -> Result<Vec<u8>, EngineError> {
        let tags = (ColorPrimaries::Bt709, Transfer::Bt709, matrix, range);
        match coded_bytes(pixel, size, tags, bytes)? {
            Picture::Cpu(bytes) => Ok(bytes.into_rgba()),
            Picture::Platform(_) => panic!("cpu"),
        }
    }

    /// `samples` as little-endian `u16`.
    fn wide(samples: &[u16]) -> Vec<u8> {
        samples.iter().flat_map(|s| s.to_le_bytes()).collect()
    }

    const UNNAMED: (ColorMatrix, ColorRange) = (ColorMatrix::Unspecified, ColorRange::Unspecified);

    #[test]
    fn a_coded_picture_uses_the_range_its_stream_names() {
        // 2x2 4:2:0, luma 128, neutral chroma. Studio swing puts 128 at
        // (128 - 16) / 219; full range leaves it at 128 / 255.
        let bytes = [128, 128, 128, 128, 128, 128];
        let studio =
            coded(PixelFormat::Yuv420p, (2, 2), UNNAMED.0, UNNAMED.1, &bytes).expect("rgba");
        assert_eq!(&studio[..4], [130, 130, 130, 255]);
        let limited = coded(
            PixelFormat::Yuv420p,
            (2, 2),
            ColorMatrix::Bt709,
            ColorRange::Limited,
            &bytes,
        )
        .expect("rgba");
        assert_eq!(limited, studio);
        let full = coded(
            PixelFormat::Yuv420p,
            (2, 2),
            ColorMatrix::Bt709,
            ColorRange::Full,
            &bytes,
        )
        .expect("rgba");
        assert_eq!(&full[..4], [128, 128, 128, 255]);
    }

    #[test]
    fn a_coded_picture_uses_the_matrix_its_stream_names() {
        // One 4:4:4 sample with a strong red difference. The red weight of
        // BT.601 is larger than BT.709's, so its red gain is smaller.
        let bytes = [126, 128, 200];
        let rgba = |matrix| {
            coded(
                PixelFormat::Yuv444p,
                (1, 1),
                matrix,
                ColorRange::Limited,
                &bytes,
            )
            .expect("rgba")
        };
        let bt709 = rgba(ColorMatrix::Bt709);
        let bt601 = rgba(ColorMatrix::Bt601);
        let bt2020 = rgba(ColorMatrix::Bt2020);
        assert_eq!(rgba(ColorMatrix::Unspecified), bt709);
        // R = Y + 2 (1 - Kr) Cr with Cr = 72 / 224.
        let red = |kr: f64| {
            let y = (126.0 - 16.0) / 219.0;
            ((y + 2.0 * (1.0 - kr) * 72.0 / 224.0) * 255.0).round() as u8
        };
        assert_eq!(bt709[0], red(0.2126));
        assert_eq!(bt601[0], red(0.299));
        assert_eq!(bt2020[0], red(0.2627));
        assert!(bt601[0] < bt2020[0] && bt2020[0] < bt709[0]);
    }

    #[test]
    fn every_planar_layout_and_depth_becomes_a_picture() {
        // A neutral studio grey at each depth: 126, 504 and 2016 are the
        // same level, and neutral chroma is 128, 512 and 2048.
        let grey = [128, 128, 128, 255];
        for (pixel, size) in [
            (PixelFormat::Yuv420p, (2, 2)),
            (PixelFormat::Yuv422p, (2, 2)),
            (PixelFormat::Yuv422p, (3, 1)),
            (PixelFormat::Yuv440p, (2, 2)),
            (PixelFormat::Yuv440p, (1, 3)),
            (PixelFormat::Yuv444p, (2, 2)),
        ] {
            let (cw, ch) = pixel.chroma_wh(size.0, size.1).expect("planar");
            let mut bytes = vec![126u8; (size.0 * size.1) as usize];
            bytes.extend(vec![128u8; 2 * (cw * ch) as usize]);
            let rgba = coded(pixel, size, UNNAMED.0, UNNAMED.1, &bytes).expect("8-bit");
            assert_eq!(rgba.len(), (size.0 * size.1 * 4) as usize, "{pixel:?}");
            assert!(rgba.chunks(4).all(|p| p == grey), "{pixel:?}");
        }
        for (pixel, luma, chroma) in [
            (PixelFormat::Yuv420p10, 504u16, 512u16),
            (PixelFormat::Yuv422p10, 504, 512),
            (PixelFormat::Yuv440p10, 504, 512),
            (PixelFormat::Yuv444p10, 504, 512),
            (PixelFormat::Yuv420p12, 2016, 2048),
            (PixelFormat::Yuv422p12, 2016, 2048),
            (PixelFormat::Yuv440p12, 2016, 2048),
            (PixelFormat::Yuv444p12, 2016, 2048),
        ] {
            let (cw, ch) = pixel.chroma_wh(2, 2).expect("planar");
            let mut samples = vec![luma; 4];
            samples.extend(vec![chroma; 2 * (cw * ch) as usize]);
            let rgba = coded(pixel, (2, 2), UNNAMED.0, UNNAMED.1, &wide(&samples)).expect("wide");
            assert!(rgba.chunks(4).all(|p| p == grey), "{pixel:?}");
        }
    }

    #[test]
    fn gbr_planes_come_out_as_red_green_blue() {
        // Planes G, B, R. An identity stream is full range unless it says
        // otherwise; the unnamed range here is studio swing, as for Y′CbCr.
        let full = coded(
            PixelFormat::Gbrp,
            (1, 1),
            ColorMatrix::Identity,
            ColorRange::Full,
            &[10, 20, 30],
        )
        .expect("gbr");
        assert_eq!(full, [30, 10, 20, 255]);
        let ten = coded(
            PixelFormat::Gbrp10,
            (1, 1),
            ColorMatrix::Identity,
            ColorRange::Full,
            &wide(&[1023, 0, 512]),
        )
        .expect("gbr10");
        assert_eq!(ten, [128, 255, 0, 255]);
        let twelve = coded(
            PixelFormat::Gbrp12,
            (1, 1),
            ColorMatrix::Identity,
            ColorRange::Full,
            &wide(&[0, 4095, 2048]),
        )
        .expect("gbr12");
        assert_eq!(twelve, [128, 0, 255, 255]);
    }

    #[test]
    fn a_picture_the_color_crate_cannot_read_is_a_color_miss() {
        let miss = |pixel, size, matrix, bytes: &[u8]| {
            matches!(
                coded(pixel, size, matrix, ColorRange::Limited, bytes),
                Err(EngineError::ColorMiss { .. })
            )
        };
        // Bytes of another length, one grey plane, a matrix with no
        // weights, the identity matrix on planes that are not GBR, a
        // sample past its depth, and an odd 4:2:0 size.
        assert!(miss(
            PixelFormat::Yuv420p,
            (2, 2),
            ColorMatrix::Bt709,
            &[0; 5]
        ));
        assert!(miss(
            PixelFormat::Yuv420p10,
            (2, 2),
            ColorMatrix::Bt709,
            &[0; 6]
        ));
        assert!(miss(
            PixelFormat::Gray8,
            (2, 2),
            ColorMatrix::Bt709,
            &[0; 4]
        ));
        assert!(miss(
            PixelFormat::Yuv444p,
            (1, 1),
            ColorMatrix::Ycgco,
            &[0; 3]
        ));
        assert!(miss(
            PixelFormat::Yuv444p,
            (1, 1),
            ColorMatrix::Identity,
            &[0; 3]
        ));
        assert!(miss(
            PixelFormat::Yuv444p10,
            (1, 1),
            ColorMatrix::Bt709,
            &wide(&[1024, 512, 512])
        ));
        assert!(miss(
            PixelFormat::Yuv420p,
            (3, 3),
            ColorMatrix::Bt709,
            &[0; 17]
        ));
    }

    #[test]
    fn a_short_or_out_of_range_still_is_a_color_miss() {
        let short = StillImage::from_samples(2, 1, ColorType::Gray, BitDepth::Eight, vec![1]);
        assert!(matches!(
            still_picture(&short),
            Err(EngineError::ColorMiss { .. })
        ));
        let high = row(ColorType::Gray, BitDepth::Eight, vec![256]);
        assert!(matches!(
            still_picture(&high),
            Err(EngineError::ColorMiss { .. })
        ));
    }

    #[test]
    fn a_still_past_the_edge_cap_shrinks_to_fit_and_keeps_its_shape() {
        assert_eq!(fitted(6000, 4000, 8192), (6000, 4000));
        assert_eq!(fitted(8192, 8192, 8192), (8192, 8192));
        assert_eq!(fitted(9504, 6336, 8192), (8192, 5461));
        assert_eq!(fitted(16_000, 1000, 8192), (8192, 512));
        assert_eq!(fitted(1000, 16_000, 8192), (512, 8192));
        assert_eq!(fitted(100_000, 1, 8192), (8192, 1));
        for (from, to) in [(16_000, 8192), (9504, 8192), (3, 2), (7, 7), (5, 1)] {
            let taps = area_taps(from, to);
            assert_eq!(taps.len(), to);
            for (first, weights) in &taps {
                assert!(first + weights.len() <= from, "{from} to {to}");
                let total: f32 = weights.iter().sum();
                assert!((total - 1.0).abs() < 1e-4, "{from} to {to}: {total}");
            }
        }

        // A 16000 by 3 panorama, black on the left half and white on the
        // right, becomes 8192 by 2 with the edge where it was.
        let mut samples = Vec::new();
        for _ in 0..3 {
            samples.extend((0..16_000).map(|x| if x < 8000 { 0_u16 } else { 255 }));
        }
        let wide = StillImage::from_samples(16_000, 3, ColorType::Gray, BitDepth::Eight, samples);
        let Picture::Cpu(bytes) = still_picture(&wide).expect("picture") else {
            panic!("cpu");
        };
        assert_eq!((bytes.extent().width, bytes.extent().height), (8192, 2));
        let rgba = bytes.into_rgba();
        for y in 0..2 {
            let at = |x: usize| &rgba[(y * 8192 + x) * 4..(y * 8192 + x) * 4 + 4];
            assert_eq!(at(0), [0, 0, 0, 255]);
            assert_eq!(at(4095), [0, 0, 0, 255]);
            assert_eq!(at(4096), [255, 255, 255, 255]);
            assert_eq!(at(8191), [255, 255, 255, 255]);
        }
    }

    #[test]
    fn a_shrunk_still_keeps_a_flat_translucent_colour() {
        let samples = [200_u16, 100, 50, 128].repeat(8200 * 5);
        let image = StillImage::from_samples(8200, 5, ColorType::Rgba, BitDepth::Eight, samples);
        let Picture::Cpu(bytes) = still_picture(&image).expect("picture") else {
            panic!("cpu");
        };
        assert_eq!((bytes.extent().width, bytes.extent().height), (8192, 5));
        let want = [
            premultiply(200, 128),
            premultiply(100, 128),
            premultiply(50, 128),
            128,
        ];
        assert!(
            bytes
                .into_rgba()
                .as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| *pixel == want)
        );
    }
}
