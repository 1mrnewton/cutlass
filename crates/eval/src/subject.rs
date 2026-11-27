//! Finding the people in a clip as it plays, for the body effects bound to
//! it, with no matte made ahead.
//!
//! The model lives outside this crate: the app hands it in as a
//! [`SubjectFinder`] with [`set_subject_finder`], once, for every draw in
//! the process, preview and export alike. A clip with no Remove BG of its
//! own then has its subject found from its own decoded picture each time
//! a new one is drawn: a small RGB copy goes to the finder, and what comes
//! back stands where a made matte video's picture would. With no finder
//! set, a body effect reads the matte a job made, as before.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};

use cutlass_codec::access::{ColorRange, PixelFormat};
use cutlass_color::Matrix;
use cutlass_engine::{DecodedFrame, VideoSource};
use cutlass_model::Micros;
use cutlass_picture::{CpuBytes, Picture, PictureSource, Sample};

/// The short side a frame is handed to the finder at, at least: the
/// picture is shrunk by a whole number of times to between this and twice
/// it, so a 4K frame costs no more to read than a 1080p one.
pub const SUBJECT_READ_SIDE: u32 = 256;

/// Finds the people in a frame.
pub trait SubjectFinder: Send + Sync {
    /// How much of each pixel of `rgb`, `width` by `height` pixels of
    /// three bytes each, row by row, is a person: one byte each, 255 for
    /// all, at the same size. `None` when the finder cannot tell, as when
    /// its model is missing; the body effects then leave the clip as it
    /// is.
    /// It may wait for its model to load.
    fn find(&self, width: u32, height: u32, rgb: &[u8]) -> Option<Vec<u8>>;

    /// Whether [`Self::find`] would answer without waiting for its model.
    /// The preview does not wait: it draws the clip without its subject,
    /// and draws it again until the finder is ready. Export waits.
    fn ready(&self) -> bool {
        true
    }
}

static FINDER: RwLock<Option<Arc<dyn SubjectFinder>>> = RwLock::new(None);

/// Sets the finder every draw in this process uses from its next revision,
/// or with `None`, takes it away.
pub fn set_subject_finder(finder: Option<Arc<dyn SubjectFinder>>) {
    *FINDER.write().unwrap_or_else(PoisonError::into_inner) = finder;
}

/// The finder set, if any.
pub(crate) fn subject_finder() -> Option<Arc<dyn SubjectFinder>> {
    FINDER
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

/// Which decoded picture a matte was found in, so a clip drawn again at a
/// time that shows the same picture is not read again: a video picture's
/// very bytes, or a photo's one picture.
enum Seen {
    Coded(Arc<Vec<u8>>),
    Still,
}

impl Seen {
    fn is(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Coded(a), Self::Coded(b)) => Arc::ptr_eq(a, b),
            (Self::Still, Self::Still) => true,
            _ => false,
        }
    }
}

/// One clip's subject, found as it is drawn.
pub(crate) struct LiveSubject {
    finder: Arc<dyn SubjectFinder>,
    /// The last picture read and the matte found in it, in the picture's
    /// stored turn.
    last: Mutex<Option<(Seen, CpuBytes)>>,
    /// Whether a draw waits for the finder, as export does.
    patient: AtomicBool,
    /// Whether a draw went without the subject because the finder was not
    /// ready, since the last [`Self::take_waiting`].
    waiting: AtomicBool,
}

impl LiveSubject {
    pub(crate) fn new(finder: Arc<dyn SubjectFinder>, patient: bool) -> Self {
        Self {
            finder,
            last: Mutex::new(None),
            patient: AtomicBool::new(patient),
            waiting: AtomicBool::new(false),
        }
    }

    pub(crate) fn set_patient(&self, patient: bool) {
        self.patient.store(patient, Ordering::Relaxed);
    }

    /// Whether a draw since the last call went without the subject while
    /// the finder was not ready. The flag clears.
    pub(crate) fn take_waiting(&self) -> bool {
        self.waiting.swap(false, Ordering::Relaxed)
    }

    /// The matte that finds the subject in `source`'s picture at `time`,
    /// grey in every channel, in the picture's stored turn and smaller than
    /// it. `None` while the picture is not decoded or when the finder
    /// cannot tell.
    pub(crate) fn matte(&self, source: &VideoSource, time: Micros) -> Option<CpuBytes> {
        if !self.patient.load(Ordering::Relaxed) && !self.finder.ready() {
            self.waiting.store(true, Ordering::Relaxed);
            return None;
        }
        let decoded = source.decoded_at(time).ok()?;
        let decoded = decoded.on_cpu().ok()?;
        let seen = match decoded.as_ref() {
            DecodedFrame::Coded { bytes, .. } => Seen::Coded(bytes.clone()),
            DecodedFrame::Still(_) => Seen::Still,
            DecodedFrame::Platform { .. } | DecodedFrame::Surface { .. } => return None,
        };
        let mut last = self.last.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((was, matte)) = last.as_ref()
            && was.is(&seen)
        {
            return Some(matte.clone());
        }
        let (width, height, rgb) = small_rgb(&decoded, source, time)?;
        let found = self.finder.find(width, height, &rgb)?;
        if found.len() != width as usize * height as usize {
            return None;
        }
        let grey = found.iter().flat_map(|&v| [v, v, v, 255]).collect();
        let matte = CpuBytes::new(width, height, grey).ok()?;
        *last = Some((seen, matte.clone()));
        Some(matte)
    }
}

/// How many times smaller a side of `short` pixels is read.
fn step(short: u32) -> u32 {
    (short / SUBJECT_READ_SIDE).max(1)
}

/// `source`'s picture at `time`, `decoded`, shrunk for the finder, as RGB.
fn small_rgb(
    decoded: &DecodedFrame,
    source: &VideoSource,
    time: Micros,
) -> Option<(u32, u32, Vec<u8>)> {
    if let DecodedFrame::Coded {
        width,
        height,
        pixel: PixelFormat::Yuv420p,
        matrix,
        range,
        bytes,
        ..
    } = decoded
        && let Some(small) = from_yuv420(
            (*width, *height),
            bytes,
            Matrix::from_matrix(*matrix).unwrap_or_default(),
            *range == ColorRange::Full,
        )
    {
        return Some(small);
    }
    // Any other picture: its RGBA, as the clip's own CPU path reads it.
    let Sample::Ready(Picture::Cpu(rgba)) = source.sample(time) else {
        return None;
    };
    from_rgba(&rgba)
}

/// An 8-bit 4:2:0 picture shrunk `step` times: each pixel the mean of the
/// four luma samples at its centre and the chroma sample under them.
fn from_yuv420(
    (width, height): (u32, u32),
    bytes: &[u8],
    matrix: Matrix,
    full: bool,
) -> Option<(u32, u32, Vec<u8>)> {
    let (w, h) = (width as usize, height as usize);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    if w == 0 || h == 0 || bytes.len() < w * h + 2 * cw * ch {
        return None;
    }
    let (luma, chroma) = bytes.split_at(w * h);
    let (cb, cr) = chroma.split_at(cw * ch);
    let (kr, kb) = match matrix {
        Matrix::Bt601 => (0.299, 0.114),
        Matrix::Bt2020 => (0.2627, 0.0593),
        Matrix::Bt709 | Matrix::Identity => (0.2126, 0.0722),
    };
    let kg = 1.0 - kr - kb;
    let (y0, y_span, c_span) = if full {
        (0.0, 255.0, 255.0)
    } else {
        (16.0, 219.0, 224.0)
    };
    let s = step(width.min(height)) as usize;
    let (sw, sh) = (w / s, h / s);
    let mut rgb = Vec::with_capacity(sw * sh * 3);
    for oy in 0..sh {
        // The two luma rows at the block's centre, inside the picture.
        let y = (oy * s + s / 2).min(h - 1);
        let rows = [y.saturating_sub(1).max(oy * s), y];
        for ox in 0..sw {
            let x = (ox * s + s / 2).min(w - 1);
            let cols = [x.saturating_sub(1).max(ox * s), x];
            let sum: u32 = rows
                .iter()
                .flat_map(|&r| cols.iter().map(move |&c| u32::from(luma[r * w + c])))
                .sum();
            let luma = (f64::from(sum) / 4.0 - y0) / y_span;
            let at = (y / 2) * cw + x / 2;
            let pb = (f64::from(cb[at]) - 128.0) / c_span;
            let pr = (f64::from(cr[at]) - 128.0) / c_span;
            let r = luma + 2.0 * (1.0 - kr) * pr;
            let b = luma + 2.0 * (1.0 - kb) * pb;
            let g = (luma - kr * r - kb * b) / kg;
            for channel in [r, g, b] {
                rgb.push((channel.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
        }
    }
    Some((sw as u32, sh as u32, rgb))
}

/// An RGBA picture shrunk `step` times, each pixel the one at its block's
/// centre, the alpha dropped.
fn from_rgba(picture: &CpuBytes) -> Option<(u32, u32, Vec<u8>)> {
    let (w, h) = (picture.width() as usize, picture.height() as usize);
    if w == 0 || h == 0 {
        return None;
    }
    let s = step(picture.width().min(picture.height())) as usize;
    let (sw, sh) = (w / s, h / s);
    let rgba = picture.rgba();
    let mut rgb = Vec::with_capacity(sw * sh * 3);
    for oy in 0..sh {
        let row = (oy * s + s / 2).min(h - 1) * w;
        for ox in 0..sw {
            let at = (row + (ox * s + s / 2).min(w - 1)) * 4;
            rgb.extend_from_slice(&rgba[at..at + 3]);
        }
    }
    Some((sw as u32, sh as u32, rgb))
}

#[cfg(test)]
mod tests;
