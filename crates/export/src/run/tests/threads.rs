//! An export draws its pictures on its own thread and encodes them on
//! another. The file is the one a single thread writes, and so is what the
//! export says went wrong.

use std::cell::RefCell;
use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use cutlass_gpu::{Blend, ClearColor, Device, Extent, Framebuffer, Pass, TexelSource};
use cutlass_renderer_software::SoftwareError;

use super::super::{ONE_THREAD, PICTURES_WAITING};
use super::*;

/// What the next [`Held`] encoder opened on this thread does.
#[derive(Default)]
struct Plan {
    /// The picture it refuses, counted from 0.
    refuse: Option<usize>,
    /// Run on the encoder's thread before it takes its first picture.
    first: Option<Box<dyn FnOnce() + Send>>,
    /// The thread each picture came on.
    threads: Arc<Mutex<Vec<ThreadId>>>,
}

thread_local! {
    static PLAN: RefCell<Plan> = RefCell::new(Plan::default());
}

/// An encoder that keeps each picture until the next one comes, as a
/// hardware encoder holds pictures back.
struct Held {
    plan: Plan,
    pictures: usize,
    kept: Option<Packet>,
    cancel: Arc<AtomicBool>,
}

impl Encoder for Held {
    fn codec(&self) -> CodecId {
        CodecId::Gif
    }

    fn push(&mut self, _input: &AudioInput) -> Result<Vec<Packet>, CodecError> {
        Err(CodecError::Unsupported { what: "sound" })
    }

    fn push_frame(&mut self, input: &FrameInput) -> Result<Vec<Packet>, CodecError> {
        let FrameInput::Cpu(frame) = input else {
            return Err(CodecError::Unsupported {
                what: "platform picture",
            });
        };
        self.plan
            .threads
            .lock()
            .expect("threads")
            .push(std::thread::current().id());
        if let Some(first) = self.plan.first.take() {
            first();
        }
        let number = self.pictures;
        self.pictures += 1;
        if self.plan.refuse == Some(number) {
            return Err(CodecError::InvalidApi { what: "refused" });
        }
        let packet = Packet::video(
            frame.bytes().to_vec(),
            frame.time().pts(),
            frame.time().duration(),
            frame.time().timescale(),
            true,
        );
        Ok(self.kept.replace(packet).into_iter().collect())
    }

    fn drain(&mut self) -> Result<Vec<Packet>, CodecError> {
        Ok(self.kept.take().into_iter().collect())
    }

    fn reset(&mut self) {}

    fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }
}

fn open_held(_params: &CodecParams) -> Result<Box<dyn Encoder>, CodecError> {
    Ok(Box::new(Held {
        plan: PLAN.with(RefCell::take),
        pictures: 0,
        kept: None,
        cancel: Arc::new(AtomicBool::new(false)),
    }))
}

/// A software device that counts the pictures begun on it, tells each to
/// whoever listens, and refuses the one asked for. A picture of these
/// drafts takes one framebuffer.
#[derive(Default)]
struct Watched {
    inner: SoftwareDevice,
    begun: Arc<AtomicUsize>,
    refuse: Option<usize>,
    told: Option<Sender<usize>>,
}

impl Device for Watched {
    type Error = SoftwareError;

    fn create_framebuffer(&mut self, extent: Extent) -> Result<Framebuffer, SoftwareError> {
        let number = self.begun.fetch_add(1, Ordering::SeqCst);
        if let Some(told) = &self.told {
            let _ = told.send(number);
        }
        if self.refuse == Some(number) {
            return Err(SoftwareError::Extent);
        }
        self.inner.create_framebuffer(extent)
    }

    fn destroy_framebuffer(&mut self, framebuffer: Framebuffer) -> Result<(), SoftwareError> {
        self.inner.destroy_framebuffer(framebuffer)
    }

    fn begin(&mut self, framebuffer: Framebuffer) -> Result<Pass, SoftwareError> {
        self.inner.begin(framebuffer)
    }

    fn blend(&mut self, pass: Pass, blend: Blend) -> Result<(), SoftwareError> {
        self.inner.blend(pass, blend)
    }

    fn clear(&mut self, pass: Pass, color: ClearColor) -> Result<(), SoftwareError> {
        self.inner.clear(pass, color)
    }

    fn draw(&mut self, pass: Pass, source: TexelSource<'_>) -> Result<(), SoftwareError> {
        self.inner.draw(pass, source)
    }

    fn end(&mut self, pass: Pass) -> Result<(), SoftwareError> {
        self.inner.end(pass)
    }

    fn submit(&mut self, pass: Pass) -> Result<(), SoftwareError> {
        self.inner.submit(pass)
    }

    fn read_rgba(&self, framebuffer: Framebuffer) -> Result<&[u8], SoftwareError> {
        self.inner.read_rgba(framebuffer)
    }
}

/// A mux that notes each packet it is given, in order.
struct Noted {
    inner: MuxDraft,
    packets: Vec<(u32, Vec<u8>)>,
}

impl Mux for Noted {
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
        self.packets
            .push((packet.stream(), packet.bytes().to_vec()));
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

/// What one export left behind.
#[derive(Debug, PartialEq)]
struct Left {
    /// The finished file, or why there is none.
    file: Result<cutlass_container::FinishedMux, ExportError>,
    /// Each packet's stream and bytes, in the order the file got them.
    packets: Vec<(u32, Vec<u8>)>,
    /// The progress told.
    told: Vec<(u64, u64)>,
    /// The time each window of sound was asked for.
    asked: Vec<i64>,
}

/// What an export is asked beside its frames.
#[derive(Default)]
struct Asked {
    plan: Plan,
    /// The picture the device refuses, counted from 0.
    undrawn: Option<usize>,
    /// The frames after which the progress says stop.
    stop_after: Option<u64>,
    /// Keep to one thread, as an export did before it had two.
    one_thread: bool,
}

/// Export `frames` frames, one a millisecond, of two colors over a tone.
fn exported(device: &mut Watched, frames: i64, asked: Asked) -> Left {
    let mut request = gif_request(TimeRange::new(0, frames * 1_000));
    request.frame_rate = FrameRate {
        numerator: 1_000,
        denominator: 1,
    };
    request.audio = Some(audio_settings());
    let mut draft = color_draft(240, 135, 1_000_000);
    push_sound(&mut draft, "loud", 1.0, 0, false);
    let mut factory = EncodeFactory::new();
    factory.register(CodecId::Gif, open_held);
    factory.register(CodecId::Opus, open_pcm);
    let mut mux = Noted {
        inner: MuxDraft::new(
            ContainerId::Isobmff,
            MuxMode::Progressive,
            IndexPlace::End,
            Limits::standard(),
        ),
        packets: Vec::new(),
    };
    let mut told = Vec::new();
    let mut windows = Vec::new();
    device.refuse = asked.undrawn;
    PLAN.with(|plan| plan.replace(asked.plan));
    ONE_THREAD.with(|one| one.set(asked.one_thread));
    let result = export(
        ExportRun {
            draft: &draft,
            device,
            request: &request,
            factory: &factory,
            readers: readers(),
            mux: &mut mux,
            destination: None,
            root: None,
            fonts: &cutlass_eval::NoFonts,
            renderer: None,
            progress: Some(&mut |done, total| {
                told.push((done, total));
                asked.stop_after != Some(done)
            }),
        },
        |_, time, _, _| {
            windows.push(time.0);
            Ok(ClipPcm::Ready(tone(1.0)))
        },
    );
    ONE_THREAD.with(|one| one.set(false));
    Left {
        file: result.map(|result| result.finished),
        packets: mux.packets,
        told,
        asked: windows,
    }
}

/// Run on the encoder's thread: wait for the device to begin its second
/// picture, and say whether it did before `patience` ran out.
fn second_picture(begun: &Receiver<usize>, patience: Duration) -> bool {
    let until = Instant::now() + patience;
    loop {
        match begun.recv_timeout(until.saturating_duration_since(Instant::now())) {
            Ok(number) if number >= 1 => return true,
            Ok(_) => {}
            Err(_) => return false,
        }
    }
}

#[test]
fn pictures_are_encoded_on_a_thread_of_their_own() {
    let threads = Arc::new(Mutex::new(Vec::new()));
    let mut device = Watched::default();
    let left = exported(
        &mut device,
        3,
        Asked {
            plan: Plan {
                threads: Arc::clone(&threads),
                ..Plan::default()
            },
            ..Asked::default()
        },
    );
    left.file.expect("export");
    assert_eq!(device.begun.load(Ordering::SeqCst), 3, "one a picture");
    let threads = threads.lock().expect("threads");
    assert_eq!(threads.len(), 3);
    let here = std::thread::current().id();
    assert!(
        threads.iter().all(|thread| *thread != here),
        "a picture was encoded on the thread that draws"
    );
    assert!(threads.iter().all(|thread| *thread == threads[0]));
}

#[test]
fn a_picture_is_drawn_while_the_one_before_it_is_encoded() {
    let (told, begun) = channel();
    let seen = Arc::new(AtomicBool::new(false));
    let saw = Arc::clone(&seen);
    let mut device = Watched {
        told: Some(told),
        ..Watched::default()
    };
    let left = exported(
        &mut device,
        4,
        Asked {
            plan: Plan {
                // The encoder holds its first picture until the second is
                // begun. An export that drew only after encoding would
                // never begin it.
                first: Some(Box::new(move || {
                    saw.store(
                        second_picture(&begun, Duration::from_secs(20)),
                        Ordering::SeqCst,
                    );
                })),
                ..Plan::default()
            },
            ..Asked::default()
        },
    );
    left.file.expect("export");
    assert!(
        seen.load(Ordering::SeqCst),
        "the second picture waited for the first to be encoded"
    );
}

#[test]
fn drawing_stays_a_few_pictures_ahead_of_the_encoder_and_no_more() {
    let (told, begun) = channel();
    let mut device = Watched {
        told: Some(told),
        ..Watched::default()
    };
    let count = Arc::clone(&device.begun);
    let ahead = Arc::new(AtomicUsize::new(usize::MAX));
    let found = Arc::clone(&ahead);
    let left = exported(
        &mut device,
        12,
        Asked {
            plan: Plan {
                // The encoder sits on its first picture long enough for
                // the drawing to run as far ahead as it is let.
                first: Some(Box::new(move || {
                    if second_picture(&begun, Duration::from_secs(20)) {
                        std::thread::sleep(Duration::from_millis(150));
                        found.store(count.load(Ordering::SeqCst), Ordering::SeqCst);
                    }
                })),
                ..Plan::default()
            },
            ..Asked::default()
        },
    );
    left.file.expect("export");
    // The one the encoder has, those waiting, and the one in hand.
    let most = PICTURES_WAITING + 2;
    let ahead = ahead.load(Ordering::SeqCst);
    assert!(
        (2..=most).contains(&ahead),
        "{ahead} pictures were begun while the encoder had its first; {most} is the most"
    );
}

#[test]
fn two_threads_write_the_file_one_thread_writes() {
    let run = |one_thread, stop_after| {
        let threads = Arc::new(Mutex::new(Vec::new()));
        let left = exported(
            &mut Watched::default(),
            6,
            Asked {
                plan: Plan {
                    threads: Arc::clone(&threads),
                    ..Plan::default()
                },
                stop_after,
                one_thread,
                ..Asked::default()
            },
        );
        let here = std::thread::current().id();
        let on_this = threads
            .lock()
            .expect("threads")
            .iter()
            .filter(|thread| **thread == here)
            .count();
        (left, on_this)
    };
    let (two, on_this) = run(false, None);
    assert_eq!(on_this, 0);
    let (one, on_this) = run(true, None);
    assert_eq!(on_this, 6, "the single thread encoded every picture");
    assert_eq!(two, one);
    two.file.as_ref().expect("export");
    // Each picture's packet comes out with the next picture, and its sound
    // follows it: six windows of sound between six pictures.
    assert_eq!(two.told, (1..=6).map(|done| (done, 6)).collect::<Vec<_>>());
    assert_eq!(
        two.asked,
        (0..6).map(|frame| frame * 1_000).collect::<Vec<_>>()
    );
    let video = two.packets[1].0;
    let streams: Vec<bool> = two.packets.iter().map(|packet| packet.0 == video).collect();
    let mut want = vec![false];
    want.extend([true, false].repeat(5));
    want.push(true);
    assert_eq!(streams, want);

    // A stop is told at the same frame, with the same packets behind it.
    let (two, _) = run(false, Some(2));
    let (one, _) = run(true, Some(2));
    assert_eq!(two.file, Err(ExportError::Cancelled));
    assert_eq!(two.told, [(1, 6), (2, 6)]);
    assert_eq!(two.asked, [0, 1_000]);
    assert_eq!(two, one);
}

#[test]
fn what_went_wrong_first_in_the_file_is_what_an_export_says() {
    let run = |one_thread, refuse, undrawn| {
        exported(
            &mut Watched::default(),
            6,
            Asked {
                plan: Plan {
                    refuse,
                    ..Plan::default()
                },
                undrawn,
                one_thread,
                ..Asked::default()
            },
        )
    };
    // The encoder refuses the third picture and the fourth cannot be
    // drawn. Two threads may find the fourth out first; the third comes
    // first in the file.
    let two = run(false, Some(2), Some(3));
    assert_eq!(
        two.file,
        Err(ExportError::Encoder(CodecError::InvalidApi {
            what: "refused"
        }))
    );
    assert_eq!(two.told, [(1, 6), (2, 6)]);
    assert_eq!(two.asked, [0, 1_000]);
    assert_eq!(two, run(true, Some(2), Some(3)));

    // A picture that cannot be drawn: the pictures before it are written
    // with their sound, and nothing after.
    let two = run(false, None, Some(3));
    assert!(matches!(two.file, Err(ExportError::Picture(_))));
    assert_eq!(two.told, [(1, 6), (2, 6), (3, 6)]);
    assert_eq!(two.asked, [0, 1_000, 2_000]);
    assert_eq!(two, run(true, None, Some(3)));

    // The other way round: the picture that cannot be drawn is before the
    // one the encoder would refuse.
    let two = run(false, Some(4), Some(1));
    assert!(matches!(two.file, Err(ExportError::Picture(_))));
    assert_eq!(two.told, [(1, 6)]);
    assert_eq!(two, run(true, Some(4), Some(1)));
}
