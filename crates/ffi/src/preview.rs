//! The picture at a timeline time, drawn on the GPU.
//!
//! Media paths in the draft are read from the project folder. A phone
//! registers the Apple decoders first, then the Rust codecs. Eval hands the
//! frame over as layers; [`cutlass_render`] draws them on the phone's GPU
//! (Metal on Apple) and the canvas is read back for the shell to show.
//! There is no CPU fallback: a phone without a GPU device gets an error.
//! A shell that says how large it shows the picture gets it no larger than
//! that, drawn shrunk on the GPU: a 4K canvas read back whole every frame
//! is most of a phone's play time.
//! Every preview in the process draws on the one renderer [`crate::gpu`]
//! opens.
//!
//! The live picture goes another way: [`Preview::present`] draws it onto a
//! view the shell attached, a [`Screen`], on the same GPU, and nothing is
//! read back. The read-back stays for stills, thumbnails and Android.

use std::path::Path;
use std::sync::Arc;

use cutlass_eval::{Fonts, FrameLayers, ReaderFactory};
use cutlass_playback::FrameCache;
use cutlass_render::{Canvas, RenderError, Renderer};
use cutlass_renderer_software::SoftwareDevice;
use cutlass_session::{Micros, Session};

use crate::error::FfiError;
use crate::screen::Screen;

/// A composited picture, eight-bit premultiplied RGBA, rows top to bottom.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// What the last picture showed, so the same ask is not drawn twice.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Drawn {
    draft: String,
    revision: u64,
    time: Micros,
    /// The box it was drawn for.
    shown: Option<(u32, u32)>,
}

/// The readers, the open clips and the GPU behind [`crate::PhoneHost::frame`].
pub struct Preview {
    readers: ReaderFactory,
    cache: FrameCache,
    /// The process's renderer, taken on the first frame.
    renderer: Option<Arc<Renderer>>,
    canvas: Option<Arc<Canvas>>,
    last: Option<(Drawn, Picture)>,
    /// The last picture showed a clip early. See [`Preview::pending`].
    pending: bool,
    /// The most pixels the shell shows the picture at, each way; `None`
    /// draws the whole canvas.
    shown: Option<(u32, u32)>,
    /// The view the live picture is shown on, if the shell attached one.
    screen: Option<Box<dyn Screen>>,
    /// The canvas drawn for the view, the size it shows the picture at.
    screen_canvas: Option<Arc<Canvas>>,
    /// What the view shows, and the size it was drawn at.
    on_screen: Option<(Drawn, (u32, u32))>,
    /// The layers of the picture the view shows. A step of play that comes
    /// to the same ones draws nothing: see [`Self::present`].
    view_layers: Option<FrameLayers>,
    /// Canvases read back, so a test sees the view's path reads none.
    #[cfg(test)]
    reads: u32,
}

/// How far ahead playback opens clips, as on the desktop.
const PREROLL: Micros = Micros(1_000_000);

/// The clips the preview keeps open besides those on screen: the one just
/// left, and the next few a drag over the cuts goes back and forth across.
/// Each holds a decoder, a thread and up to eleven decoded pictures, 34 MB
/// of them at 1080p and four times that at 4K, and a phone has few hardware
/// decoders to give. Looking through a project held every clip it passed
/// until the next edit.
const KEEP_OPEN: usize = 4;

impl Preview {
    /// The phone's codecs and an empty cache.
    #[must_use]
    pub fn new() -> Self {
        Self::with_readers(crate::codecs::readers())
    }

    #[must_use]
    pub fn with_readers(readers: ReaderFactory) -> Self {
        Self {
            readers,
            cache: FrameCache::new(),
            renderer: None,
            canvas: None,
            last: None,
            pending: false,
            shown: None,
            screen: None,
            screen_canvas: None,
            on_screen: None,
            view_layers: None,
            #[cfg(test)]
            reads: 0,
        }
    }

    /// Draw pictures no larger than `width` by `height` pixels, the box the
    /// shell shows them in, keeping the canvas's shape; zero either way
    /// draws the whole canvas.
    pub fn show_at(&mut self, width: u32, height: u32) {
        self.shown = (width > 0 && height > 0).then_some((width, height));
    }

    /// Close every open clip and drop the pictures drawn, the most memory a
    /// preview holds, for an app out of sight. The view stays attached, and
    /// the next picture opens again what it needs and is the same.
    pub fn release_memory(&mut self) {
        self.cache.clear();
        self.last = None;
        self.on_screen = None;
        self.view_layers = None;
        self.canvas = None;
        self.screen_canvas = None;
    }

    /// Read each retouched clip's faces from the project again, and draw
    /// the next picture anew: a face search landed.
    pub fn forget_faces(&mut self) {
        self.cache.forget_faces();
        self.last = None;
        self.on_screen = None;
    }

    /// Close every clip the pictures are drawn from, giving back their
    /// memory. The view goes on showing its picture, and the next picture
    /// drawn opens the clips it needs again.
    pub(crate) fn close_clips(&mut self) {
        self.cache.clear();
        self.view_layers = None;
    }

    /// How many clips are open for the pictures now.
    #[cfg(test)]
    pub(crate) fn open_clips(&self) -> usize {
        self.cache.open_clips()
    }

    /// Draw the next picture whatever the view shows.
    #[cfg(test)]
    pub(crate) fn forget_the_view(&mut self) {
        self.on_screen = None;
        self.view_layers = None;
    }

    /// The readers playback mixes sound with.
    #[must_use]
    pub fn readers(&self) -> &ReaderFactory {
        &self.readers
    }

    /// The GPU the preview draws on, waiting for it to open if no frame
    /// has been drawn.
    pub(crate) fn renderer(&mut self) -> Result<&Renderer, FfiError> {
        if self.renderer.is_none() {
            self.renderer = Some(crate::gpu::renderer()?);
        }
        self.renderer
            .as_deref()
            .ok_or_else(|| drawing(RenderError::NoDevice("not opened".to_owned())))
    }

    /// The picture at `time`, waiting for every clip's picture. A time
    /// outside the cut draws the canvas alone.
    pub fn frame(
        &mut self,
        session: &Session,
        root: &Path,
        fonts: &dyn Fonts,
        time: Micros,
    ) -> Result<Picture, FfiError> {
        self.draw(session, root, fonts, time, true)
    }

    /// The picture at `time` during play, without waiting for a clip whose
    /// picture is still decoding: that clip shows the picture before it,
    /// and its thread moves on to the newest time asked. A late picture is
    /// never shown after its time has passed; the play goes on at the
    /// sound's pace. See [`Self::pending`].
    pub fn playing_frame(
        &mut self,
        session: &Session,
        root: &Path,
        fonts: &dyn Fonts,
        time: Micros,
    ) -> Result<Picture, FfiError> {
        self.draw(session, root, fonts, time, false)
    }

    /// Whether the last picture showed a clip at an earlier time than asked,
    /// because [`Self::playing_frame`] did not wait. It is not kept as the
    /// picture for that time, so asking again draws it again.
    #[must_use]
    pub fn pending(&self) -> bool {
        self.pending
    }

    /// Open the clips playback reaches within [`PREROLL`] of `time` and
    /// start decoding them, so a cut or a transition finds its next clip
    /// ready instead of opening the file on that frame.
    pub fn preroll(&mut self, session: &Session, root: &Path, time: Micros) {
        self.cache
            .preroll(session, &self.readers, Some(root), time, PREROLL);
    }

    /// Attach the view the live picture is shown on, or detach it with
    /// `None`. Only one is shown on at a time; the one before is let go.
    pub fn set_screen(&mut self, screen: Option<Box<dyn Screen>>) {
        self.screen = screen;
        self.on_screen = None;
        self.view_layers = None;
    }

    /// The attached view was laid out at `width` by `height` pixels.
    pub fn resize_screen(&mut self, width: u32, height: u32) {
        if let Some(screen) = self.screen.as_mut()
            && screen.size() != (width, height)
        {
            screen.resize(width, height);
            self.on_screen = None;
            self.view_layers = None;
        }
    }

    /// Canvases read back so far.
    #[cfg(test)]
    pub(crate) fn reads(&self) -> u32 {
        self.reads
    }

    /// Draw the picture at `time` and show it on the attached view, drawn
    /// no larger than the view and never read back. `patient` waits for
    /// every clip's picture, as [`Self::frame`] does; otherwise as
    /// [`Self::playing_frame`]. Returns the size the canvas was drawn at.
    /// The same ask on the same view is not drawn again: the view still
    /// shows it. Neither is another time whose layers are the same, as when
    /// play steps sixty times a second over a 30 fps movie or a photo: what
    /// moves between two frames of the project still moves. A view that
    /// missed its last picture is drawn on again.
    pub fn present(
        &mut self,
        session: &Session,
        root: &Path,
        fonts: &dyn Fonts,
        time: Micros,
        patient: bool,
    ) -> Result<(u32, u32), FfiError> {
        let Some((target, missed)) = self
            .screen
            .as_ref()
            .map(|screen| (screen.size(), screen.missed()))
        else {
            return Err(FfiError::Frame {
                reason: "no view is attached to show the picture on".to_owned(),
            });
        };
        if target.0 == 0 || target.1 == 0 {
            return Err(drawing(RenderError::Size {
                width: target.0,
                height: target.1,
            }));
        }
        if missed {
            self.on_screen = None;
            self.view_layers = None;
        }
        let key = self.key(session, time, Some(target))?;
        if patient
            && let Some((shown, size)) = &self.on_screen
            && *shown == key
        {
            self.pending = false;
            return Ok(*size);
        }
        let (layers, stale) = self.layers(session, root, fonts, time, patient)?;
        let size = fitted((layers.width, layers.height), Some(target));
        // Pictures are compared by their buffers first, which a clip shares
        // from one step to the next, so this costs next to nothing.
        if self.view_layers.as_ref() == Some(&layers) {
            self.pending = stale;
            self.on_screen = (!stale).then_some((key, size));
            return Ok(size);
        }
        let renderer = self.open()?;
        let draw_timer = crate::timing::Timer::start(("preview", "draw"));
        draw_into(&renderer, &mut self.screen_canvas, &layers, size)?;
        drop(draw_timer);
        let (Some(canvas), Some(screen)) = (self.screen_canvas.as_ref(), self.screen.as_mut())
        else {
            return Err(drawing(RenderError::Size {
                width: size.0,
                height: size.1,
            }));
        };
        self.on_screen = None;
        self.view_layers = None;
        let show_timer = crate::timing::Timer::start(("preview", "show on screen"));
        screen.show(&renderer, canvas).map_err(drawing)?;
        drop(show_timer);
        self.pending = stale;
        self.on_screen = (!stale).then_some((key, size));
        self.view_layers = Some(layers);
        Ok(size)
    }

    /// What a picture at `time` drawn for `shown` is known by.
    fn key(
        &self,
        session: &Session,
        time: Micros,
        shown: Option<(u32, u32)>,
    ) -> Result<Drawn, FfiError> {
        if time.0 < 0 {
            return Err(FfiError::Frame {
                reason: "the time is before the start".to_owned(),
            });
        }
        Ok(Drawn {
            draft: session.draft().id.to_string(),
            revision: session.revision(),
            time,
            shown,
        })
    }

    /// The layers at `time`, and whether a clip showed an earlier picture
    /// because play did not wait for it.
    fn layers(
        &mut self,
        session: &Session,
        root: &Path,
        fonts: &dyn Fonts,
        time: Micros,
        patient: bool,
    ) -> Result<(FrameLayers, bool), FfiError> {
        // Eval's CPU device draws the layers the GPU does not, such as text.
        let mut device = SoftwareDevice::new();
        self.cache.set_patient(patient);
        let _timer = crate::timing::Timer::start(("preview", "layers"));
        let layers = self
            .cache
            .layers(session, &mut device, time, &self.readers, Some(root), fonts)
            .map_err(|error| FfiError::Frame {
                reason: error.to_string(),
            })?;
        let stale = self.cache.take_stale();
        self.cache.close_all_but(KEEP_OPEN);
        Ok((layers, stale))
    }

    /// The process's renderer, taken on the first frame.
    fn open(&mut self) -> Result<Arc<Renderer>, FfiError> {
        if let Some(renderer) = &self.renderer {
            return Ok(Arc::clone(renderer));
        }
        let renderer = crate::gpu::renderer()?;
        self.renderer = Some(Arc::clone(&renderer));
        Ok(renderer)
    }

    fn draw(
        &mut self,
        session: &Session,
        root: &Path,
        fonts: &dyn Fonts,
        time: Micros,
        patient: bool,
    ) -> Result<Picture, FfiError> {
        let key = self.key(session, time, self.shown)?;
        if let Some((drawn, picture)) = &self.last
            && *drawn == key
        {
            self.pending = false;
            return Ok(picture.clone());
        }
        let (layers, stale) = self.layers(session, root, fonts, time, patient)?;
        let renderer = self.open()?;
        let size = fitted((layers.width, layers.height), self.shown);
        let draw_timer = crate::timing::Timer::start(("preview", "draw"));
        draw_into(&renderer, &mut self.canvas, &layers, size)?;
        drop(draw_timer);
        let Some(canvas) = self.canvas.as_ref() else {
            return Err(drawing(RenderError::Size {
                width: size.0,
                height: size.1,
            }));
        };
        #[cfg(test)]
        {
            self.reads += 1;
        }
        let picture = Picture {
            width: size.0,
            height: size.1,
            rgba: {
                let _timer = crate::timing::Timer::start(("preview", "read back"));
                renderer.read(canvas).map_err(drawing)?
            },
        };
        self.pending = stale;
        // Play never asks for the same time twice, so only a paused
        // picture is worth its copy.
        self.last = (!stale && patient).then(|| (key, picture.clone()));
        Ok(picture)
    }
}

/// Draw `layers` into the canvas in `slot`, made again when it is not
/// `size`; shrunk when `size` is smaller than the layers' canvas.
fn draw_into(
    renderer: &Renderer,
    slot: &mut Option<Arc<Canvas>>,
    layers: &FrameLayers,
    size: (u32, u32),
) -> Result<(), FfiError> {
    if slot.as_ref().is_none_or(|canvas| canvas.size() != size) {
        *slot = Some(Arc::new(renderer.canvas(size.0, size.1).map_err(drawing)?));
    }
    let Some(canvas) = slot.as_ref() else {
        return Err(drawing(RenderError::Size {
            width: size.0,
            height: size.1,
        }));
    };
    if size == (layers.width, layers.height) {
        renderer.draw_frame(canvas, layers).map_err(drawing)
    } else {
        renderer.draw_frame_scaled(canvas, layers).map_err(drawing)
    }
}

/// `canvas` shrunk to fit inside `shown`, keeping its shape; never larger.
fn fitted(canvas: (u32, u32), shown: Option<(u32, u32)>) -> (u32, u32) {
    let Some((width, height)) = shown else {
        return canvas;
    };
    let scale = (f64::from(width) / f64::from(canvas.0.max(1)))
        .min(f64::from(height) / f64::from(canvas.1.max(1)));
    if scale >= 1.0 {
        return canvas;
    }
    cutlass_render::preview_size(canvas, scale)
}

fn drawing(error: RenderError) -> FfiError {
    FfiError::Frame {
        reason: error.to_string(),
    }
}

impl Default for Preview {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::Preview;

    #[test]
    fn every_preview_in_the_process_draws_on_one_renderer() {
        let mut first = Preview::new();
        let mut second = Preview::new();
        let (Ok(a), Ok(b)) = (first.renderer(), second.renderer()) else {
            // No GPU on this machine: both previews got the same error.
            assert!(first.renderer().is_err() && second.renderer().is_err());
            return;
        };
        let (a, b) = (std::ptr::from_ref(a), std::ptr::from_ref(b));
        assert_eq!(a, b);
        assert!(first.renderer.is_some() && second.renderer.is_some());
        drop(first);
        // A preview let go leaves the renderer open for the next one.
        let mut third = Preview::new();
        assert_eq!(std::ptr::from_ref(third.renderer().unwrap()), b);
    }
}
