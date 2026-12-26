//! A run of pictures is drawn on one canvas, and each is read back into
//! the memory of a picture the encoder is done with.

use std::cell::RefCell;
use std::sync::Mutex;

use cutlass_render::{Canvas, Renderer};

use super::super::{
    Drawn, Encoding, FrameInputs, Kept, ONE_THREAD, PICTURES_WAITING, evaluated_frame, still_rgba,
};
use super::*;

/// The bytes of a picture of these drafts: 320 by 240, which is also the
/// size they are exported at, so the encoder is given the picture drawn.
const PICTURE: usize = 320 * 240 * 4;

/// Where a picture's pixels are in memory, and how many there are.
type Place = (usize, usize);

thread_local! {
    // Where the next `Seen` encoder opened on this thread notes its pictures.
    static NOTES: RefCell<Arc<Mutex<Vec<Place>>>> = RefCell::default();
}

/// An encoder that notes where each picture's pixels are.
struct Seen {
    at: Arc<Mutex<Vec<Place>>>,
    refuse: bool,
    cancel: Arc<AtomicBool>,
}

impl Seen {
    fn new(at: &Arc<Mutex<Vec<Place>>>) -> Self {
        Self {
            at: Arc::clone(at),
            refuse: false,
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl Encoder for Seen {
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
        let pixels = frame.bytes();
        self.at
            .lock()
            .expect("notes")
            .push((pixels.as_ptr().addr(), pixels.len()));
        if self.refuse {
            return Err(CodecError::InvalidApi { what: "refused" });
        }
        Ok(vec![Packet::video(
            vec![0],
            frame.time().pts(),
            frame.time().duration(),
            frame.time().timescale(),
            true,
        )])
    }

    fn drain(&mut self) -> Result<Vec<Packet>, CodecError> {
        Ok(Vec::new())
    }

    fn reset(&mut self) {}

    fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }
}

fn open_seen(_params: &CodecParams) -> Result<Box<dyn Encoder>, CodecError> {
    Ok(Box::new(Seen::new(
        &NOTES.with(|notes| Arc::clone(&notes.borrow())),
    )))
}

/// Where the encoder found each picture of a run of `frames` red frames
/// drawn on the GPU.
///
/// After each picture the test takes memory of a picture's size and holds
/// it to the end. Memory a picture gave up to the system would be taken up
/// by that, and the next picture would be somewhere new.
fn places(renderer: &Renderer, frames: usize, one_thread: bool) -> Vec<usize> {
    let span = i64::try_from(frames).expect("frames") * 1_000;
    let mut request = gif_request(TimeRange::new(0, span));
    request.frame_rate = FrameRate {
        numerator: 1_000,
        denominator: 1,
    };
    let draft = color_draft(320, 240, 1_000_000);
    let mut factory = EncodeFactory::new();
    factory.register(CodecId::Gif, open_seen);
    let mut mux = MuxDraft::new(
        ContainerId::Isobmff,
        MuxMode::Progressive,
        IndexPlace::End,
        Limits::standard(),
    );
    let at = Arc::new(Mutex::new(Vec::new()));
    NOTES.with(|notes| notes.replace(Arc::clone(&at)));
    let mut held = Vec::new();
    ONE_THREAD.with(|one| one.set(one_thread));
    let result = export(
        ExportRun {
            draft: &draft,
            device: &mut SoftwareDevice::new(),
            request: &request,
            factory: &factory,
            readers: readers(),
            mux: &mut mux,
            destination: None,
            root: None,
            fonts: &cutlass_eval::NoFonts,
            renderer: Some(renderer),
            progress: Some(&mut |_, _| {
                held.push(vec![1_u8; PICTURE]);
                true
            }),
        },
        |_, _, _, _| Ok(ClipPcm::Missing),
    );
    ONE_THREAD.with(|one| one.set(false));
    result.expect("export");
    let at = at.lock().expect("notes").clone();
    assert_eq!(at.len(), frames, "a picture a frame");
    assert!(
        at.iter().all(|(_, len)| *len == PICTURE),
        "pictures of the canvas's size"
    );
    at.into_iter().map(|(place, _)| place).collect()
}

#[test]
fn the_encoder_s_side_hands_back_the_memory_of_each_picture() {
    let at = Arc::new(Mutex::new(Vec::new()));
    let mut video = Seen::new(&at);
    let encoding = Encoding {
        origin: 0,
        output: (4, 2),
        rate: FrameRate::FPS_30,
    };

    // A picture of the output's size goes to the encoder as it is.
    let rgba = vec![9_u8; 4 * 2 * 4];
    let memory = rgba.as_ptr();
    let drawn = Drawn {
        index: 0,
        size: (4, 2),
        pixels: rgba,
        nv12: false,
    };
    let (coded, back) = encoding.coded(&mut video, drawn);
    assert_eq!(coded.expect("coded").len(), 1);
    assert_eq!((back.as_ptr(), back.len()), (memory, 32));
    assert_eq!(*at.lock().expect("notes"), [(memory.addr(), 32)]);

    // One of another size is scaled for it, and the one drawn comes back.
    let rgba = vec![9_u8; 8 * 4 * 4];
    let memory = rgba.as_ptr();
    let drawn = Drawn {
        index: 1,
        size: (8, 4),
        pixels: rgba,
        nv12: false,
    };
    let (coded, larger) = encoding.coded(&mut video, drawn);
    assert_eq!(coded.expect("coded").len(), 1);
    assert_eq!((larger.as_ptr(), larger.len()), (memory, 128));
    assert_eq!(at.lock().expect("notes")[1].1, 32, "scaled to the output");

    // A picture the encoder refuses comes back as well.
    video.refuse = true;
    let rgba = vec![9_u8; 4 * 2 * 4];
    let memory = rgba.as_ptr();
    let drawn = Drawn {
        index: 2,
        size: (4, 2),
        pixels: rgba,
        nv12: false,
    };
    let (coded, refused) = encoding.coded(&mut video, drawn);
    assert!(coded.is_err());
    assert_eq!((refused.as_ptr(), refused.len()), (memory, 32));
}

#[test]
fn memory_is_not_kept_for_pictures_composed_on_the_cpu() {
    // No canvas is read back into it, and a picture a frame would pile up.
    let mut kept = Kept::default();
    kept.give_back(vec![0; 16]);
    assert!(kept.spare.is_empty());
}

#[test]
fn a_picture_is_drawn_on_the_canvas_kept_and_read_into_the_memory_kept() {
    let Some(renderer) = gpu() else { return };
    // Red for the first two frames of three, then nothing.
    let draft = color_draft(320, 240, 50_000);
    let alone = |time: i64| {
        still_rgba(
            &draft,
            &mut SoftwareDevice::new(),
            Micros(time),
            readers(),
            None,
            &cutlass_eval::NoFonts,
            Some(&renderer),
        )
        .expect("still")
        .2
    };
    let mut kept = Kept::default();
    let mut device = SoftwareDevice::new();
    let mut clips = OpenClips::new();
    let mut picture = |time: i64, kept: &mut Kept| {
        evaluated_frame(FrameInputs {
            draft: &draft,
            device: &mut device,
            time: Micros(time),
            ready_at: Micros(time),
            media: readers(),
            clips: &mut clips,
            root: None,
            fonts: &cutlass_eval::NoFonts,
            renderer: Some(&renderer),
            output: None,
            kept: Some(kept),
        })
        .expect("picture")
        .pixels
    };

    let first = picture(0, &mut kept);
    assert_eq!(first, alone(0));
    let canvas = kept
        .canvas
        .as_ref()
        .expect("a canvas is kept")
        .texture()
        .clone();
    let memory = first.as_ptr();
    kept.give_back(first);
    assert_eq!(kept.spare.len(), 1);

    let second = picture(66_667, &mut kept);
    assert_eq!(second.as_ptr(), memory, "read into the memory handed back");
    assert!(kept.spare.is_empty());
    assert_eq!(
        kept.canvas.as_ref().map(Canvas::texture),
        Some(&canvas),
        "drawn on the same canvas"
    );
    assert_ne!(alone(0), alone(66_667));
    assert_eq!(second, alone(66_667), "with nothing of the picture before");

    // A picture of another size gets a canvas of that size.
    let other = kept.canvas(&renderer, (64, 48)).expect("canvas").size();
    assert_eq!(other, (64, 48));
    assert_ne!(kept.canvas.as_ref().map(Canvas::texture), Some(&canvas));
}

#[test]
fn a_run_s_pictures_are_the_ones_each_drawn_alone() {
    let Some(renderer) = gpu() else { return };
    // Red for the first two frames of three, then nothing: a canvas that
    // kept the picture before would show red in the third.
    let draft = color_draft(320, 240, 50_000);
    let alone: Vec<Vec<u8>> = (0..3)
        .map(|index| {
            still_rgba(
                &draft,
                &mut SoftwareDevice::new(),
                FrameRate::FPS_30.frame_start(index).expect("time"),
                readers(),
                None,
                &cutlass_eval::NoFonts,
                Some(&renderer),
            )
            .expect("still")
            .2
        })
        .collect();
    assert_eq!(alone[0], alone[1]);
    assert_ne!(alone[1], alone[2]);
    for one_thread in [false, true] {
        ONE_THREAD.with(|one| one.set(one_thread));
        let run = frames_of(&draft, Some(&renderer));
        ONE_THREAD.with(|one| one.set(false));
        assert!(run == alone, "one thread: {one_thread}");
    }
}

#[test]
fn a_run_on_one_thread_reads_every_picture_into_the_same_memory() {
    let Some(renderer) = gpu() else { return };
    let at = places(&renderer, 12, true);
    assert!(at.iter().all(|place| *place == at[0]), "{at:x?}");
}

#[test]
fn a_run_on_two_threads_reads_its_pictures_into_the_few_between_them() {
    let Some(renderer) = gpu() else { return };
    let mut at = places(&renderer, 24, false);
    at.sort_unstable();
    at.dedup();
    assert!(at.len() <= PICTURES_WAITING + 2, "{} places", at.len());
}
