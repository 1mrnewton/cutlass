//! The preview surface.
//!
//! The shell presents the device. Callers that need pixels use the CPU
//! readback from [`cutlass_eval::frame`]. A cached frame is keyed by the
//! draft revision, the timeline time, and the canvas size. A new revision
//! drops the cache.

use std::collections::VecDeque;
use std::path::Path;

use cutlass_eval::{Fonts, OpenClips, ReaderFactory, Snapshot};
use cutlass_gpu::Device;
use cutlass_model::{DraftId, Micros};
use cutlass_session::Session;

use crate::playhead::{PlayheadError, Readback};

/// Why a seek or a present did not return a picture.
#[derive(Debug, PartialEq, Eq)]
pub enum PresentError<E> {
    /// Eval refused the frame.
    Picture(cutlass_eval::EvalError<E>),
    /// The playhead time was refused.
    Playhead(PlayheadError),
}

impl<E: std::fmt::Display> std::fmt::Display for PresentError<E> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Picture(error) => write!(formatter, "{error}"),
            Self::Playhead(error) => write!(formatter, "{error}"),
        }
    }
}

impl<E: std::error::Error> std::error::Error for PresentError<E> {}

impl<E> From<PlayheadError> for PresentError<E> {
    fn from(error: PlayheadError) -> Self {
        Self::Playhead(error)
    }
}

/// How many composited readbacks the preview keeps.
///
/// A scrub looks at a handful of times. Four frames is enough to reuse the
/// last ones, and the search stays a short scan.
const CACHE_CAP: usize = 4;

/// The playhead frame was shown, or it arrived after the audio clock.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Presentation {
    /// CPU readback for this time.
    Shown(Readback),
    /// The picture missed its time. The audio clock was not moved.
    Dropped { audio_time: Micros },
}

pub(crate) struct Cache {
    draft: Option<DraftId>,
    revision: Option<u64>,
    frames: VecDeque<Entry>,
}

struct Entry {
    time: i64,
    width: i32,
    height: i32,
    readback: Readback,
}

impl Cache {
    pub(crate) fn new() -> Self {
        Self {
            draft: None,
            revision: None,
            frames: VecDeque::new(),
        }
    }

    fn reset(&mut self, draft: DraftId, revision: u64) {
        self.draft = Some(draft);
        self.revision = Some(revision);
        self.frames.clear();
    }

    pub(crate) fn lookup(
        &mut self,
        draft: &DraftId,
        revision: u64,
        time: Micros,
        width: i32,
        height: i32,
    ) -> Option<Readback> {
        if self.draft.as_ref() != Some(draft) || self.revision != Some(revision) {
            self.reset(draft.clone(), revision);
            return None;
        }
        self.frames
            .iter()
            .find(|entry| entry.time == time.0 && entry.width == width && entry.height == height)
            .map(|entry| entry.readback.clone())
    }

    pub(crate) fn store(
        &mut self,
        draft: DraftId,
        revision: u64,
        time: Micros,
        width: i32,
        height: i32,
        readback: Readback,
    ) {
        if self.draft.as_ref() != Some(&draft) || self.revision != Some(revision) {
            self.reset(draft, revision);
        }
        if let Some(existing) = self
            .frames
            .iter_mut()
            .find(|entry| entry.time == time.0 && entry.width == width && entry.height == height)
        {
            existing.readback = readback;
            return;
        }
        if self.frames.len() == CACHE_CAP {
            self.frames.pop_front();
        }
        self.frames.push_back(Entry {
            time: time.0,
            width,
            height,
            readback,
        });
    }
}

/// Composited pictures and the open movies behind them.
///
/// The picture key is the draft id, the revision, the timeline time, and the
/// canvas size. Four pictures is enough for a short scrub. A new time seeks
/// a movie that is already open. A new draft or revision drops both.
pub struct FrameCache {
    inner: Cache,
    clips: OpenClips,
}

impl FrameCache {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Cache::new(),
            clips: crate::preview_clips(),
        }
    }

    /// Drops every stored picture and every open file.
    pub fn clear(&mut self) {
        self.inner = Cache::new();
        self.clips.clear();
    }

    /// How many clips are open now, those inside compounds too.
    #[must_use]
    pub fn open_clips(&self) -> usize {
        self.clips.open_count()
    }

    /// Drops every stored picture and the faces read for retouched clips,
    /// keeping the open files: a face search landed, which changes no
    /// revision.
    pub fn forget_faces(&mut self) {
        self.inner = Cache::new();
        self.clips.forget_faces();
    }

    /// The picture at `time`. A stored key is returned without evaluating again.
    pub fn frame<D: Device>(
        &mut self,
        session: &Session,
        device: &mut D,
        time: Micros,
        media: &ReaderFactory,
        root: Option<&Path>,
        fonts: &dyn Fonts,
    ) -> Result<Readback, PresentError<D::Error>> {
        evaluate(
            &mut self.inner,
            &mut self.clips,
            session,
            device,
            time,
            media,
            DrawnWith { root, fonts },
        )
    }
}

pub(crate) struct DrawnWith<'a> {
    pub(crate) root: Option<&'a Path>,
    pub(crate) fonts: &'a dyn Fonts,
}

impl FrameCache {
    /// Wait for every clip's picture, or show a clip's last picture while
    /// the one asked for decodes. Preview does not wait, so a jump never
    /// stops the window.
    pub fn set_patient(&mut self, patient: bool) {
        self.clips.set_patient(patient);
    }

    /// Draw without 3D models, and count that as an earlier picture, until
    /// this is called with `false`. See [`OpenClips::hold_models`].
    pub fn hold_models(&mut self, held: bool) {
        self.clips.hold_models(held);
    }

    /// Draw without each 3D model that `gate` says the GPU has not got yet.
    /// See [`OpenClips::set_model_gate`].
    pub fn set_model_gate(&mut self, gate: Option<cutlass_eval::ModelGate>) {
        self.clips.set_model_gate(gate);
    }

    /// How many pictures each clip decodes ahead. See
    /// [`OpenClips::set_read_ahead`].
    pub fn set_read_ahead(&mut self, pictures: usize) {
        self.clips.set_read_ahead(pictures);
    }

    /// Whether the last frame showed an earlier picture than asked for. The
    /// caller draws again until this is false.
    pub fn take_stale(&mut self) -> bool {
        self.clips.take_stale()
    }

    /// While on, a multi-camera clip's camera that has just come on and has
    /// no decoded picture is left out of the frame, instead of the frame
    /// waiting for it. The caller has a picture on screen, asks
    /// [`Self::take_missing`] after each frame, and keeps that picture when
    /// it says yes.
    pub fn set_holding(&mut self, holding: bool) {
        self.clips.set_holding(holding);
    }

    /// Whether the last frame left out a camera that is not decoded yet.
    /// The caller does not show that frame, and draws again.
    pub fn take_missing(&mut self) -> bool {
        self.clips.take_missing()
    }

    /// Close the clips asked for longest ago past `keep`: see
    /// [`OpenClips::close_all_but`].
    pub fn close_all_but(&mut self, keep: usize) {
        self.clips.close_all_but(keep);
    }

    /// Open clips that start within `horizon` after `time` and start
    /// decoding their first pictures.
    pub fn preroll(
        &mut self,
        session: &Session,
        media: &ReaderFactory,
        root: Option<&Path>,
        time: Micros,
        horizon: Micros,
    ) {
        self.clips.set_project(root);
        self.clips
            .preroll(media, session.draft(), session.revision(), time, horizon);
    }

    /// The frame at `time` as GPU layers. The open clips are shared with [`Self::frame`]. Nothing is
    /// stored: the caller keeps what it drew.
    pub fn layers<D: Device>(
        &mut self,
        session: &Session,
        device: &mut D,
        time: Micros,
        media: &ReaderFactory,
        root: Option<&Path>,
        fonts: &dyn Fonts,
    ) -> Result<cutlass_eval::FrameLayers, PresentError<D::Error>> {
        cutlass_eval::layers_in(
            &Snapshot::with_fonts(session.draft(), fonts),
            time,
            device,
            media,
            &mut self.clips,
            session.revision(),
            root,
        )
        .map_err(PresentError::Picture)
    }
}

impl Default for FrameCache {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) fn evaluate<D: Device>(
    cache: &mut Cache,
    clips: &mut OpenClips,
    session: &Session,
    device: &mut D,
    time: Micros,
    media: &ReaderFactory,
    drawn: DrawnWith<'_>,
) -> Result<Readback, PresentError<D::Error>> {
    let draft = session.draft();
    let revision = session.revision();
    let width = draft.canvas_config.width;
    let height = draft.canvas_config.height;
    if let Some(hit) = cache.lookup(&draft.id, revision, time, width, height) {
        return Ok(hit);
    }
    let frame = cutlass_eval::frame_in(
        &Snapshot::with_fonts(draft, drawn.fonts),
        time,
        device,
        media,
        clips,
        revision,
        drawn.root,
    )
    .map_err(PresentError::Picture)?;
    let readback = Readback {
        width: frame.extent.width,
        height: frame.extent.height,
        rgba: frame.rgba,
    };
    cache.store(
        draft.id.clone(),
        revision,
        time,
        width,
        height,
        readback.clone(),
    );
    Ok(readback)
}

pub(crate) fn accept(audio_time: Micros, requested: Micros, readback: Readback) -> Presentation {
    if audio_time.0 > requested.0 {
        return Presentation::Dropped { audio_time };
    }
    Presentation::Shown(readback)
}

/// The stored duration is usable, and `time` sits on `[0, duration]`.
pub(crate) fn check_time(duration: Micros, time: Micros) -> Result<(), PlayheadError> {
    if duration.0 < 0 {
        return Err(PlayheadError::Duration);
    }
    if time.0 < 0 || time.0 > duration.0 {
        return Err(PlayheadError::Time);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use cutlass_gpu::{Blend, ClearColor, Device, Extent, Framebuffer, Pass, TexelSource};
    use cutlass_model::{DraftId, Micros, TrackAttribute};
    use cutlass_renderer_software::{SoftwareDevice, SoftwareError};
    use cutlass_session::Request;

    use super::*;
    use crate::color_session;
    use crate::playhead::{Player, Readback};

    #[test]
    fn preview_makes_photos_at_the_preview_edge_and_keeps_it_when_cleared() {
        let mut cache = FrameCache::new();
        assert_eq!(cache.clips.still_edge(), crate::PREVIEW_STILL_EDGE);
        cache.clear();
        assert_eq!(cache.clips.still_edge(), crate::PREVIEW_STILL_EDGE);
        // Export opens its own clips, at full size.
        assert_eq!(OpenClips::new().still_edge(), cutlass_gpu::MAX_EDGE);
    }

    #[test]
    fn the_cache_key_is_revision_time_and_canvas() {
        let mut cache = Cache::new();
        let id = DraftId::new("draft");
        let frame = Readback {
            width: 2,
            height: 1,
            rgba: vec![1, 2, 3, 4],
        };
        cache.store(id.clone(), 0, Micros(10), 2, 1, frame.clone());
        assert_eq!(
            cache.lookup(&id, 0, Micros(10), 2, 1).as_ref(),
            Some(&frame)
        );
        assert!(cache.lookup(&id, 0, Micros(11), 2, 1).is_none());
        assert!(cache.lookup(&id, 0, Micros(10), 4, 1).is_none());
        assert!(cache.lookup(&id, 1, Micros(10), 2, 1).is_none());
        let other = DraftId::new("other");
        assert!(cache.lookup(&other, 1, Micros(10), 2, 1).is_none());
    }

    struct Counting {
        inner: SoftwareDevice,
        created: u32,
    }

    impl Device for Counting {
        type Error = SoftwareError;

        fn create_framebuffer(&mut self, extent: Extent) -> Result<Framebuffer, Self::Error> {
            self.created += 1;
            self.inner.create_framebuffer(extent)
        }

        fn destroy_framebuffer(&mut self, framebuffer: Framebuffer) -> Result<(), Self::Error> {
            self.inner.destroy_framebuffer(framebuffer)
        }

        fn begin(&mut self, framebuffer: Framebuffer) -> Result<Pass, Self::Error> {
            self.inner.begin(framebuffer)
        }

        fn blend(&mut self, pass: Pass, blend: Blend) -> Result<(), Self::Error> {
            self.inner.blend(pass, blend)
        }

        fn clear(&mut self, pass: Pass, color: ClearColor) -> Result<(), Self::Error> {
            self.inner.clear(pass, color)
        }

        fn draw(&mut self, pass: Pass, source: TexelSource<'_>) -> Result<(), Self::Error> {
            self.inner.draw(pass, source)
        }

        fn end(&mut self, pass: Pass) -> Result<(), Self::Error> {
            self.inner.end(pass)
        }

        fn submit(&mut self, pass: Pass) -> Result<(), Self::Error> {
            self.inner.submit(pass)
        }

        fn read_rgba(&self, framebuffer: Framebuffer) -> Result<&[u8], Self::Error> {
            self.inner.read_rgba(framebuffer)
        }
    }

    #[test]
    fn a_repeated_seek_reuses_the_cached_frame_until_the_revision_changes() {
        let mut session = color_session(1_000_000, 1_000_000);
        let mut player = Player::new();
        let mut device = Counting {
            inner: SoftwareDevice::new(),
            created: 0,
        };
        let first = player
            .seek(&session, &mut device, Micros(10))
            .expect("first");
        assert_eq!(device.created, 1);
        let second = player
            .seek(&session, &mut device, Micros(10))
            .expect("cached");
        assert_eq!(device.created, 1);
        assert_eq!(first.rgba, second.rgba);
        session
            .apply(
                0,
                &[Request::SetTrackAttribute {
                    track_id: session.draft().tracks[0].id.clone(),
                    bit: TrackAttribute::HIDE,
                    on: true,
                }],
            )
            .expect("hide");
        let hidden = player
            .seek(&session, &mut device, Micros(10))
            .expect("revision");
        assert_eq!(device.created, 2);
        assert_eq!(hidden.rgba, vec![0, 0, 0, 0, 0, 0, 0, 0]);
    }
}
