//! Play a multi-camera clip as a preview does and report what a person
//! would see: late frames at its cuts, files opened, and how long a live
//! switch takes to show the new angle.
//!
//! The angles are the files given, lined up at their starts. The clip is
//! first cut from one to the next at a steady pace and played through. Then
//! it is played whole and switched live at the same pace, each switch an
//! edit at the playhead as the viewer makes it. Time is the wall's, so a
//! frame that takes too long makes the next one skip ahead, as it does in
//! the app. The numbers are only as steady as the machine is quiet.
//!
//! ```sh
//! cargo run -p cutlass-ffi --release --example multicam_play -- 1.5 a.mp4 b.mp4 c.mp4 d.mp4
//! ```

#![allow(clippy::print_stdout)]

use std::error::Error;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use cutlass_codec::ContainerId;
use cutlass_container::{Demux, OpenError, ProbeResult};
use cutlass_eval::{NoFonts, ReaderFactory};
use cutlass_isobmff::IsoBmffFile;
use cutlass_model::{
    Angle, Draft, MaterialDraft, MaterialVideo, Micros, Multicam, Segment, TimeRange, Track,
};
use cutlass_playback::FrameCache;
use cutlass_render::{Canvas, Renderer};
use cutlass_renderer_software::SoftwareDevice;
use cutlass_session::{Request, Session};

type Failure = Box<dyn Error>;

/// Files opened since the last count.
static OPENS: AtomicU32 = AtomicU32::new(0);
/// How far ahead the preview opens clips, as the shells do.
const PREROLL: Micros = Micros(1_000_000);
/// A picture is late when it is not on the canvas within one frame of
/// 30 a second.
const LATE: Duration = Duration::from_micros(33_333);
/// The window paints 60 times a second.
const PAINT: Duration = Duration::from_micros(16_667);
/// Pictures looked at after each cut.
const AFTER: i64 = 250_000;

fn probe(header: &[u8]) -> ProbeResult {
    if header.get(4..8) == Some(b"ftyp") {
        return ProbeResult::Accept {
            family: ContainerId::Isobmff,
            examined: 8,
        };
    }
    ProbeResult::Refuse {
        examined: header.len().min(8),
    }
}

fn open(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    OPENS.fetch_add(1, Ordering::Relaxed);
    let file = File::open(path).map_err(|error| OpenError::Source {
        message: error.to_string(),
    })?;
    Ok(Box::new(IsoBmffFile::open(file)?))
}

/// A canvas of 1920 by 1080 with one clip over all of `files`' shared time.
fn multicam(files: &[String], length: i64) -> Draft {
    let mut inside = Draft::empty("inside");
    inside.canvas_config.width = 1920;
    inside.canvas_config.height = 1080;
    inside.duration = Micros(length);
    inside.tracks.clear();
    let mut angles = Vec::new();
    for (index, file) in files.iter().enumerate() {
        let mut video = MaterialVideo::new(format!("file-{index}"));
        video.kind = "video".to_owned();
        video.path.clone_from(file);
        video.duration = Micros(length);
        inside.materials.videos.push(video);
        let mut row = Track::main(format!("row-{index}"));
        let span = TimeRange::new(0, length);
        let mut clip = Segment::new(
            format!("clip-{index}"),
            format!("file-{index}"),
            span.clone(),
        );
        clip.source_range = Some(span);
        row.segments.push(clip);
        inside.tracks.push(row);
        angles.push(Angle {
            id: format!("angle-{index}"),
            track: format!("row-{index}").as_str().into(),
            ..Angle::default()
        });
    }
    let mut material = MaterialDraft::compound("cams".into(), "Cameras", inside);
    material.multicam = Some(Multicam {
        angles,
        ..Multicam::default()
    });
    let mut draft = Draft::empty("outer");
    draft.canvas_config.width = 1920;
    draft.canvas_config.height = 1080;
    draft.duration = Micros(length);
    draft.materials.drafts.push(material);
    let mut clip = Segment::new("cut-0", "cams", TimeRange::new(0, length));
    clip.source_range = Some(TimeRange::new(0, length));
    clip.angle = Some("angle-0".to_owned());
    draft.tracks[0].segments.push(clip);
    draft
}

/// The preview: open clips, the GPU they are drawn on, and what is on it.
struct Preview {
    cache: FrameCache,
    media: ReaderFactory,
    renderer: Renderer,
    canvas: Canvas,
    /// There is a picture on the canvas to keep while a camera is waited
    /// for.
    drawn: bool,
}

/// One paint: how long it held the window, and whether the canvas shows
/// the picture asked for.
struct Paint {
    took: Duration,
    ready: bool,
}

impl Preview {
    fn new() -> Result<Self, Failure> {
        let mut media = ReaderFactory::new();
        media.register_container(probe, open);
        *media.decoders_mut() = cutlass_ffi::decoders();
        let renderer = Renderer::headless()?;
        let canvas = renderer.canvas(1920, 1080)?;
        Ok(Self {
            cache: FrameCache::new(),
            media,
            renderer,
            canvas,
            drawn: false,
        })
    }

    fn paint(&mut self, session: &Session, time: Micros) -> Result<Paint, Failure> {
        let started = Instant::now();
        self.cache
            .preroll(session, &self.media, None, time, PREROLL);
        self.cache.set_patient(false);
        self.cache.set_holding(self.drawn);
        let layers = self
            .cache
            .layers(
                session,
                &mut SoftwareDevice::new(),
                time,
                &self.media,
                None,
                &NoFonts,
            )
            .map_err(|error| error.to_string())?;
        let missing = self.cache.take_missing();
        let ready = !self.cache.take_stale() && !missing;
        if !missing {
            self.renderer.draw_frame(&self.canvas, &layers)?;
            self.drawn = true;
        }
        Ok(Paint {
            took: started.elapsed(),
            ready,
        })
    }
}

fn millis(time: Duration) -> f64 {
    time.as_secs_f64() * 1000.0
}

fn micros(time: Duration) -> i64 {
    i64::try_from(time.as_micros()).unwrap_or(i64::MAX)
}

/// The median and the largest of `times`, in milliseconds.
fn spread(times: &mut [Duration]) -> (f64, f64) {
    times.sort_unstable();
    let middle = times.get(times.len() / 2).copied().unwrap_or_default();
    (
        millis(middle),
        millis(times.last().copied().unwrap_or_default()),
    )
}

/// Play the clip already cut every `pace`.
fn play_cuts(files: &[String], pace: i64, length: i64) -> Result<(), Failure> {
    let mut session = Session::open(multicam(files, length));
    let cuts: Vec<i64> = (1..)
        .map(|n| n * pace)
        .take_while(|at| *at < length)
        .collect();
    let mut left = "cut-0".to_owned();
    let mut requests = Vec::new();
    for (index, at) in cuts.iter().enumerate() {
        let right = format!("cut-{}", index + 1);
        requests.push(Request::SwitchAngle {
            segment_id: left.as_str().into(),
            at: Micros(*at),
            angle: format!("angle-{}", (index + 1) % files.len()),
            right_id: right.as_str().into(),
        });
        left = right;
    }
    session.apply(session.revision(), &requests)?;
    let mut preview = Preview::new()?;
    OPENS.store(0, Ordering::Relaxed);
    preview.paint(&session, Micros(0))?;
    let started = Instant::now();
    let (mut paints, mut late, mut late_at_cuts) = (0, 0, 0);
    let mut arrivals = Vec::new();
    let mut held = Vec::new();
    let mut waiting: Option<i64> = None;
    let mut last = 0;
    loop {
        let time = micros(started.elapsed());
        if time >= length {
            break;
        }
        // The last cut reached since the paint before.
        if let Some(cut) = cuts.iter().rfind(|cut| **cut > last && **cut <= time) {
            waiting = Some(*cut);
        }
        last = time;
        let paint = preview.paint(&session, Micros(time))?;
        let is_late = !paint.ready || paint.took > LATE;
        paints += 1;
        late += u32::from(is_late);
        if cuts.iter().any(|cut| (0..AFTER).contains(&(time - cut))) {
            late_at_cuts += u32::from(is_late);
            held.push(paint.took);
        }
        if paint.ready
            && let Some(cut) = waiting.take()
        {
            let shown = micros(started.elapsed()) - cut;
            arrivals.push(Duration::from_micros(u64::try_from(shown).unwrap_or(0)));
        }
        std::thread::sleep(PAINT.saturating_sub(paint.took));
    }
    let (middle, most) = spread(&mut arrivals);
    let (_, longest) = spread(&mut held);
    println!(
        "cuts: {} over {} angles; {paints} paints, {late} late, {late_at_cuts} of them within {} ms of a cut; \
         new angle on screen {middle:.1} ms after its cut (most {most:.1}); longest paint at a cut {longest:.1} ms; \
         files opened {}",
        cuts.len(),
        files.len(),
        AFTER / 1000,
        OPENS.load(Ordering::Relaxed)
    );
    Ok(())
}

/// Play the clip whole and switch it live every `pace`.
fn play_switches(files: &[String], pace: i64, length: i64) -> Result<(), Failure> {
    let mut session = Session::open(multicam(files, length));
    let mut preview = Preview::new()?;
    OPENS.store(0, Ordering::Relaxed);
    preview.paint(&session, Micros(0))?;
    let started = Instant::now();
    let mut showing = "cut-0".to_owned();
    let mut switches = 0;
    let mut asked: Option<Instant> = None;
    let mut arrivals = Vec::new();
    let mut held = Vec::new();
    loop {
        let time = micros(started.elapsed());
        if time >= length {
            break;
        }
        if time / pace > i64::try_from(switches)? {
            switches += 1;
            let right = format!("cut-{switches}");
            asked = Some(Instant::now());
            session.apply(
                session.revision(),
                &[Request::SwitchAngle {
                    segment_id: showing.as_str().into(),
                    at: Micros(time),
                    angle: format!("angle-{}", switches % files.len()),
                    right_id: right.as_str().into(),
                }],
            )?;
            showing = right;
        }
        let paint = preview.paint(&session, Micros(time))?;
        if let Some(from) = asked {
            held.push(paint.took);
            if paint.ready {
                arrivals.push(from.elapsed());
                asked = None;
            }
        }
        std::thread::sleep(PAINT.saturating_sub(paint.took));
    }
    let (middle, most) = spread(&mut arrivals);
    let (_, longest) = spread(&mut held);
    println!(
        "live: {switches} switches over {} angles; new angle on screen {middle:.1} ms after the switch (most {most:.1}); \
         longest paint while waiting {longest:.1} ms; files opened {}",
        files.len(),
        OPENS.load(Ordering::Relaxed)
    );
    Ok(())
}

fn main() -> Result<(), Failure> {
    let mut args = std::env::args().skip(1);
    let pace: f64 = args
        .next()
        .ok_or("seconds between cuts, then the files")?
        .parse()?;
    #[allow(clippy::cast_possible_truncation)]
    let pace = ((pace * 1_000_000.0) as i64).max(100_000);
    let files: Vec<String> = args.collect();
    if files.len() < 2 {
        return Err("a multi-camera clip has at least two files".into());
    }
    let factory = {
        let mut media = ReaderFactory::new();
        media.register_container(probe, open);
        *media.decoders_mut() = cutlass_ffi::decoders();
        media
    };
    let mut length = i64::MAX;
    for file in &files {
        let media = factory.open(Path::new(file))?;
        length = length.min(media.info().duration.map_or(0, |time| time.0));
    }
    play_cuts(&files, pace, length)?;
    play_switches(&files, pace, length)
}
