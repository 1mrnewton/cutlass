//! An encoder that takes NV12 is given each picture converted on the GPU
//! and read back that way, and every other export stays RGBA.

use std::cell::RefCell;
use std::sync::Mutex;

use cutlass_encode::{FrameTime, Nv12Frame};
use cutlass_render::Renderer;

use super::super::{Drawn, Encoding, ONE_THREAD, PICTURES_WAITING};
use super::*;

/// A picture as the encoder was given it, and where its bytes were.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Given {
    Rgba(Vec<u8>),
    Nv12(Vec<u8>, usize),
}

thread_local! {
    // Whether the next `Takes` encoder opened on this thread takes NV12,
    // and where it notes its pictures.
    static NEXT: RefCell<(bool, Arc<Mutex<Vec<Given>>>)> = RefCell::default();
}

/// An encoder that notes each picture, and takes NV12 when told to.
struct Takes {
    nv12: bool,
    given: Arc<Mutex<Vec<Given>>>,
    refuse: bool,
    cancel: Arc<AtomicBool>,
}

impl Takes {
    fn packet(time: FrameTime) -> Vec<Packet> {
        vec![Packet::video(
            vec![0],
            time.pts(),
            time.duration(),
            time.timescale(),
            true,
        )]
    }
}

impl Encoder for Takes {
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
        let given = Given::Rgba(frame.bytes().to_vec());
        self.given.lock().expect("given").push(given);
        Ok(Self::packet(frame.time()))
    }

    fn takes_nv12(&self) -> bool {
        self.nv12
    }

    fn push_nv12(&mut self, input: &Nv12Frame) -> Result<Vec<Packet>, CodecError> {
        let given = Given::Nv12(input.bytes().to_vec(), input.bytes().as_ptr().addr());
        self.given.lock().expect("given").push(given);
        if self.refuse {
            return Err(CodecError::InvalidApi { what: "refused" });
        }
        Ok(Self::packet(input.time()))
    }

    fn drain(&mut self) -> Result<Vec<Packet>, CodecError> {
        Ok(Vec::new())
    }

    fn reset(&mut self) {}

    fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }
}

fn open_takes(_params: &CodecParams) -> Result<Box<dyn Encoder>, CodecError> {
    let (nv12, given) = NEXT.with(|next| next.borrow().clone());
    Ok(Box::new(Takes {
        nv12,
        given,
        refuse: false,
        cancel: Arc::new(AtomicBool::new(false)),
    }))
}

/// What an encoder that takes NV12 or does not is given for the first
/// `frames` frames of `draft`, written with a short side of `short_side`.
fn given(
    draft: &Draft,
    renderer: Option<&Renderer>,
    nv12: bool,
    (frames, short_side): (i64, u32),
    one_thread: bool,
) -> Vec<Given> {
    let end = FrameRate::FPS_30.frame_start(frames).expect("time").0;
    let mut request = gif_request(TimeRange::new(0, end));
    request.short_side = short_side;
    let mut factory = EncodeFactory::new();
    factory.register(CodecId::Gif, open_takes);
    let mut mux = MuxDraft::new(
        ContainerId::Isobmff,
        MuxMode::Progressive,
        IndexPlace::End,
        Limits::standard(),
    );
    let seen = Arc::new(Mutex::new(Vec::new()));
    NEXT.with(|next| next.replace((nv12, Arc::clone(&seen))));
    ONE_THREAD.with(|one| one.set(one_thread));
    let result = export(
        ExportRun {
            draft,
            device: &mut SoftwareDevice::new(),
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
    );
    ONE_THREAD.with(|one| one.set(false));
    result.expect("export");
    let seen = seen.lock().expect("given").clone();
    assert_eq!(seen.len(), usize::try_from(frames).expect("frames"));
    seen
}

#[test]
fn an_encoder_that_takes_nv12_is_given_each_picture_converted_on_the_gpu() {
    let Some(renderer) = gpu() else { return };
    // Red for the first two frames of eight, then nothing, written at the
    // canvas's size.
    let draft = color_draft(320, 240, 50_000);
    for one_thread in [false, true] {
        let as_rgba = given(&draft, Some(&renderer), false, (8, 240), one_thread);
        let as_nv12 = given(&draft, Some(&renderer), true, (8, 240), one_thread);
        let mut places = Vec::new();
        for (index, (rgba, nv12)) in as_rgba.iter().zip(&as_nv12).enumerate() {
            let Given::Rgba(rgba) = rgba else {
                panic!("an encoder that takes none was given NV12 for frame {index}");
            };
            let Given::Nv12(nv12, place) = nv12 else {
                panic!("frame {index} was given as RGBA");
            };
            let converted = cutlass_color::nv12::from_rgba(320, 240, rgba).expect("nv12");
            assert!(*nv12 == converted, "frame {index}, one thread {one_thread}");
            places.push(*place);
        }
        assert_ne!(as_nv12[1], as_nv12[2], "the pictures differ");
        // Each picture is read back into the memory of one the encoder is
        // done with, as an RGBA one is.
        places.sort_unstable();
        places.dedup();
        assert!(
            places.len() <= PICTURES_WAITING + 2,
            "{} places for 8 pictures",
            places.len()
        );
    }
}

#[test]
fn an_export_stays_rgba_where_its_pictures_are_not_drawn_as_the_file_has_them() {
    let rgba_of = |given: &[Given], len: usize| {
        for picture in given {
            let Given::Rgba(rgba) = picture else {
                panic!("a picture was given as NV12");
            };
            assert_eq!(rgba.len(), len);
        }
    };
    let draft = color_draft(320, 240, 50_000);
    // Composed on the CPU.
    rgba_of(&given(&draft, None, true, (3, 240), false), 320 * 240 * 4);
    let Some(renderer) = gpu() else { return };
    // A file smaller than the canvas is averaged down from RGBA.
    let large = color_draft(640, 480, 50_000);
    let smaller = given(&large, Some(&renderer), true, (3, 240), false);
    rgba_of(&smaller, 320 * 240 * 4);
    // One larger has pictures drawn at either size.
    let small = color_draft(160, 120, 50_000);
    let larger = given(&small, Some(&renderer), true, (3, 240), false);
    rgba_of(&larger, 320 * 240 * 4);
    // NV12 has no chroma for an odd edge.
    let odd = color_draft(321, 240, 50_000);
    let odd = given(&odd, Some(&renderer), true, (3, 240), false);
    rgba_of(&odd, 321 * 240 * 4);
}

#[test]
fn an_nv12_picture_goes_to_the_encoder_as_it_is_and_its_memory_comes_back() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut video = Takes {
        nv12: true,
        given: Arc::clone(&seen),
        refuse: false,
        cancel: Arc::new(AtomicBool::new(false)),
    };
    let encoding = Encoding {
        origin: 0,
        output: (4, 2),
        rate: FrameRate::FPS_30,
    };
    let drawn = |index: i64, size: (u32, u32)| {
        let pixels: Vec<u8> = (0..size.0 * size.1 * 3 / 2).map(|at| at as u8).collect();
        let memory = pixels.as_ptr();
        let drawn = Drawn {
            index,
            size,
            pixels,
            nv12: true,
        };
        (drawn, memory)
    };

    let (picture, memory) = drawn(0, (4, 2));
    let bytes = picture.pixels.clone();
    let (coded, back) = encoding.coded(&mut video, picture);
    assert_eq!(coded.expect("coded").len(), 1);
    assert_eq!((back.as_ptr(), back.len()), (memory, 12));
    assert_eq!(
        *seen.lock().expect("given"),
        [Given::Nv12(bytes, memory.addr())]
    );

    // One that is not of the file's size is not scaled, and not given.
    let (picture, memory) = drawn(1, (8, 4));
    let (coded, back) = encoding.coded(&mut video, picture);
    assert!(matches!(coded, Err(ExportError::Picture(_))));
    assert_eq!((back.as_ptr(), back.len()), (memory, 48));
    assert_eq!(seen.lock().expect("given").len(), 1);

    // A picture the encoder refuses comes back as well.
    video.refuse = true;
    let (picture, memory) = drawn(2, (4, 2));
    let (coded, back) = encoding.coded(&mut video, picture);
    assert!(matches!(coded, Err(ExportError::Encoder(_))));
    assert_eq!((back.as_ptr(), back.len()), (memory, 12));
}
