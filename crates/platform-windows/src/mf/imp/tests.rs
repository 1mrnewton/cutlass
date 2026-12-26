use cutlass_decode::{
    CodecError, CodecId, CodecParams, ColorPrimaries, DecodeFactory, Decoder, Output, Packet,
    PictureOutput, PictureSamples, PixelFormat, SideData,
};
use cutlass_encode::{CpuFrame, EncodeFactory, Encoder, FrameInput, FrameTime, PlatformFrame};

use super::com;
use super::transform::Transform;
use super::video::{
    HELD_UNITS, VideoDecoder, open_decoder, open_decoder_on, open_encoder, open_encoder_on,
};
use crate::nal;

fn video_params(width: u32, height: u32) -> CodecParams {
    codec_params(CodecId::H264, width, height)
}

fn codec_params(codec: CodecId, width: u32, height: u32) -> CodecParams {
    let mut params = CodecParams::with_format(codec, width, height, PixelFormat::Rgba8);
    params.bitrate = 500_000;
    params.primaries = ColorPrimaries::Bt709;
    params
}

fn solid(width: u32, height: u32, pixel: [u8; 4], pts: i64) -> FrameInput {
    let bytes = pixel.repeat(width as usize * height as usize);
    FrameInput::Cpu(
        CpuFrame::new(
            width,
            height,
            PixelFormat::Rgba8,
            bytes,
            FrameTime::new(pts, 1, 30).expect("time"),
        )
        .expect("frame"),
    )
}

fn encode(encoder: &mut dyn Encoder, width: u32, height: u32, frames: i64) -> Vec<Packet> {
    let mut packets = Vec::new();
    for pts in 0..frames {
        packets.extend(
            encoder
                .push_frame(&solid(width, height, [220, 10, 10, 255], pts))
                .expect("encode"),
        );
    }
    packets.extend(encoder.drain().expect("drain"));
    packets
}

fn config(packets: &[Packet]) -> Vec<u8> {
    packets
        .iter()
        .find_map(|packet| {
            packet.side.iter().find_map(|side| match side {
                SideData::Config(bytes) if !bytes.is_empty() => Some(bytes.clone()),
                _ => None,
            })
        })
        .expect("avcC")
}

fn decode_all(decoder: &mut dyn Decoder, packets: &[Packet]) -> Vec<PictureOutput> {
    let mut outputs = Vec::new();
    for packet in packets {
        outputs.extend(decoder.push(packet).expect("decode"));
    }
    outputs.extend(decoder.drain().expect("drain"));
    outputs
        .into_iter()
        .map(|output| match output {
            Output::Picture(picture) => picture,
            Output::Audio(_) => panic!("picture"),
        })
        .collect()
}

fn mean_channel(bytes: &[u8], channel: usize) -> u64 {
    let pixels = bytes.as_chunks::<4>().0;
    pixels
        .iter()
        .map(|pixel| u64::from(pixel[channel]))
        .sum::<u64>()
        / pixels.len() as u64
}

#[test]
fn h264_round_trips_a_solid_color() {
    let mut encoder = open_encoder(&video_params(64, 48)).expect("encode open");
    let packets = encode(encoder.as_mut(), 64, 48, 6);
    assert_eq!(packets.len(), 6);
    let first = &packets[0];
    assert!(first.keyframe, "the first unit is a keyframe");
    assert!(
        first
            .side
            .iter()
            .any(|side| matches!(side, SideData::Config(_))),
        "the first keyframe carries the avcC"
    );
    for (index, packet) in packets.iter().enumerate() {
        assert_eq!(
            (packet.pts, packet.duration, packet.timescale),
            (index as i64, 1, 30)
        );
        assert!(nal::split_lengths(&packet.data, 4).is_ok(), "length framed");
    }
    let avc = nal::avc_config(&config(&packets)).expect("avcC parses");
    assert_eq!(avc.profile, 66, "Baseline");

    let mut params = video_params(64, 48);
    params.extra = config(&packets);
    let mut decoder = open_decoder(&params).expect("decode open");
    let pictures = decode_all(decoder.as_mut(), &packets);
    assert_eq!(pictures.len(), 6);
    for (index, picture) in pictures.iter().enumerate() {
        assert_eq!(picture.pts(), index as i64);
        assert_eq!(picture.timescale(), 30);
        let info = picture.info();
        assert_eq!(
            (info.width, info.height, info.pixel),
            (64, 48, PixelFormat::Rgba8)
        );
        let PictureSamples::Cpu(bytes) = picture.samples() else {
            panic!("cpu");
        };
        let (red, green, blue) = (
            mean_channel(bytes, 0),
            mean_channel(bytes, 1),
            mean_channel(bytes, 2),
        );
        assert!(
            red > 180 && green < 50 && blue < 50,
            "red came back as {red} {green} {blue}"
        );
    }
    assert!(decoder.drain().expect("second drain").is_empty());
}

#[test]
fn h264_decodes_to_cpu_yuv_when_asked() {
    let mut encoder = open_encoder(&video_params(64, 48)).expect("encode open");
    let packets = encode(encoder.as_mut(), 64, 48, 2);
    let mut params = CodecParams::with_format(CodecId::H264, 64, 48, PixelFormat::Yuv420p);
    params.extra = config(&packets);
    let mut decoder = open_decoder(&params).expect("decode open");
    let pictures = decode_all(decoder.as_mut(), &packets);
    let picture = pictures.first().expect("a picture");
    assert_eq!(picture.info().pixel, PixelFormat::Yuv420p);
    let PictureSamples::Cpu(bytes) = picture.samples() else {
        panic!("cpu");
    };
    assert_eq!(bytes.len(), 64 * 48 * 3 / 2);
    let mean = |plane: &[u8]| {
        plane.iter().map(|&value| u64::from(value)).sum::<u64>() / plane.len() as u64
    };
    let (y, rest) = bytes.split_at(64 * 48);
    let (u, v) = rest.split_at(32 * 24);
    let (y, u, v) = (mean(y), mean(u), mean(v));
    assert!((40..=90).contains(&y), "red luma {y}");
    assert!(u < 128 && v > 180, "red chroma u {u} v {v}");
}

#[test]
fn annex_b_units_decode_without_an_avcc() {
    let mut encoder = open_encoder(&video_params(64, 48)).expect("encode open");
    let packets = encode(encoder.as_mut(), 64, 48, 3);
    let avc = nal::avc_config(&config(&packets)).expect("avcC");
    let mut annex_b = Vec::new();
    for (index, packet) in packets.iter().enumerate() {
        let mut nals = Vec::new();
        if index == 0 {
            nals.extend(
                avc.sps
                    .iter()
                    .chain(&avc.pps)
                    .cloned()
                    .map(|bytes| nal::Nal { bytes }),
            );
        }
        nals.extend(nal::split_lengths(&packet.data, 4).expect("lengths"));
        annex_b.push(Packet {
            data: nal::to_annex_b(&nals),
            side: Vec::new(),
            ..packet.clone()
        });
    }
    let mut decoder = open_decoder(&video_params(64, 48)).expect("decode open");
    assert_eq!(decode_all(decoder.as_mut(), &annex_b).len(), 3);
}

#[test]
fn a_frame_size_that_is_not_a_multiple_of_sixteen_is_cropped() {
    let mut encoder = open_encoder(&video_params(200, 120)).expect("encode open");
    let packets = encode(encoder.as_mut(), 200, 120, 2);
    let mut params = video_params(200, 120);
    params.extra = config(&packets);
    let mut decoder = open_decoder(&params).expect("decode open");
    let pictures = decode_all(decoder.as_mut(), &packets);
    let info = pictures.first().expect("a picture").info();
    assert_eq!((info.width, info.height), (200, 120));
}

/// Each picture keeps its own size, the ones the decoder still held when
/// the change came too.
#[test]
fn a_stream_that_changes_size_keeps_each_picture_whole() {
    let mut decoder = open_decoder(&video_params(64, 48)).expect("decode open");
    let mut packets = Vec::new();
    for (start, (width, height)) in [(64, 48), (320, 240), (96, 80)].into_iter().enumerate() {
        let mut encoder = open_encoder(&video_params(width, height)).expect("encode open");
        for mut packet in encode(encoder.as_mut(), width, height, 3) {
            packet.pts += start as i64 * 3;
            packets.push(packet);
        }
    }
    let sizes: Vec<_> = decode_all(decoder.as_mut(), &packets)
        .iter()
        .map(|picture| (picture.info().width, picture.info().height))
        .collect();
    let expected = [[(64, 48); 3], [(320, 240); 3], [(96, 80); 3]].concat();
    assert_eq!(sizes, expected);
}

#[test]
fn reset_starts_again_on_a_keyframe_with_the_config() {
    let mut encoder = open_encoder(&video_params(64, 48)).expect("encode open");
    let _ = encode(encoder.as_mut(), 64, 48, 2);
    encoder.reset();
    let again = encode(encoder.as_mut(), 64, 48, 2);
    assert!(again[0].keyframe);
    assert!(
        again[0]
            .side
            .iter()
            .any(|side| matches!(side, SideData::Config(_)))
    );

    let mut params = video_params(64, 48);
    params.extra = config(&again);
    let mut decoder = open_decoder(&params).expect("decode open");
    let _ = decoder.push(&again[0]).expect("decode");
    decoder.reset();
    assert!(decoder.drain().expect("drain").is_empty());
    assert_eq!(decode_all(decoder.as_mut(), &again).len(), 2);
}

#[test]
fn a_decoder_whose_gpu_failed_goes_on_in_software_after_a_reset() {
    let mut encoder = open_encoder(&video_params(64, 48)).expect("encode open");
    let packets = encode(encoder.as_mut(), 64, 48, 3);
    let mut params = video_params(64, 48);
    params.extra = config(&packets);
    let mut decoder = open_decoder_on(&params, true).expect("decode open");
    assert_eq!(decode_all(&mut decoder, &packets).len(), 3);
    decoder.fail();
    decoder.reset();
    assert!(!decoder.hardware());
    assert_eq!(decode_all(&mut decoder, &packets).len(), 3);
}

/// A driver with no decoder for a size is not handed the stream: the
/// transform would take every unit and give no picture, and no error.
#[test]
fn a_size_the_gpu_has_no_decoder_for_is_decoded_in_software() {
    com::enter().expect("com");
    let Ok(device) = com::DeviceManager::create() else {
        eprintln!("skipped: no Direct3D 11 device");
        return;
    };
    let h264 = &com::D3D11_DECODER_PROFILE_H264_VLD_NOFGT;
    assert!(
        !device.decodes(h264, 1 << 20, 1 << 20),
        "a picture too large"
    );
    assert!(
        !device.decodes(&com::MF_VIDEO_FORMAT_NV12, 1920, 1088),
        "not a decoder profile"
    );
    for (width, height) in [(48, 48), (64, 48), (64, 64), (320, 240), (1920, 1088)] {
        let decodes = device.decodes(h264, width, height);
        let on_gpu = open_decoder_on(&video_params(width, height), true)
            .expect("decode open")
            .hardware();
        eprintln!("h264 {width}x{height}: the driver decodes it {decodes}, opened on gpu {on_gpu}");
        assert!(decodes || !on_gpu, "{width}x{height}");
    }
}

/// The driver is asked about the size the file names. A stream that is in
/// truth another size, one the driver has no decoder for, is handed to the
/// GPU all the same, and its pictures then come from software.
#[test]
fn a_stream_of_another_size_than_its_file_names_gives_every_picture() {
    let mut encoder = open_encoder(&video_params(64, 48)).expect("encode open");
    let packets = encode(encoder.as_mut(), 64, 48, 6);
    let mut params = video_params(320, 240);
    params.extra = config(&packets);
    let mut decoder = open_decoder_on(&params, true).expect("decode open");
    let opened_on_gpu = decoder.hardware();
    let pictures = decode_all(&mut decoder, &packets);
    eprintln!(
        "opened on gpu {opened_on_gpu}, ended on gpu {}",
        decoder.hardware()
    );
    let shown: Vec<_> = pictures
        .iter()
        .map(|picture| (picture.pts(), picture.info().width, picture.info().height))
        .collect();
    let expected: Vec<_> = (0..6).map(|pts| (pts, 64, 48)).collect();
    assert_eq!(shown, expected);
}

/// A stand-in for a GPU decoder that takes every unit without a word and
/// gives no picture for the first `silent` of them, then one sample for
/// each later unit, with that unit's time: what the Microsoft decoder did
/// on an NVIDIA card with an H.264 stream 48 pixels high.
#[repr(C)]
struct Mute {
    table: *const [com::Slot; 26],
    silent: usize,
    taken: std::cell::Cell<usize>,
    ready: std::cell::RefCell<Option<com::Com>>,
}

/// `MFT_OUTPUT_DATA_BUFFER`.
#[repr(C)]
struct OutputBuffer {
    stream: u32,
    sample: *mut std::ffi::c_void,
    status: u32,
    events: *mut std::ffi::c_void,
}

/// The `IMFTransform` slots a decoder calls on a transform that is not
/// asynchronous and provides its own samples. Every other slot says it is
/// not there.
fn mute_table() -> [com::Slot; 26] {
    use std::ffi::c_void;
    use std::mem::{ManuallyDrop, transmute};

    /// `E_NOTIMPL`.
    const ABSENT: i32 = 0x8000_4001_u32 as i32;

    extern "system" fn absent(_: *mut c_void) -> i32 {
        ABSENT
    }
    extern "system" fn counted(_: *mut c_void) -> i32 {
        1
    }
    extern "system" fn stream_info(
        _: *mut c_void,
        _: u32,
        info: *mut com::OutputStreamInfo,
    ) -> i32 {
        // SAFETY: `com::output_stream_info` passes a local to fill.
        unsafe { (*info).flags = com::MFT_OUTPUT_STREAM_PROVIDES_SAMPLES };
        0
    }
    extern "system" fn message(_: *mut c_void, _: u32, _: usize) -> i32 {
        0
    }
    extern "system" fn input(this: *mut c_void, _: u32, sample: *mut c_void, _: u32) -> i32 {
        // SAFETY: the tests pass only their own `Mute`, which outlives its
        // decoder and is used on one thread.
        let mute = unsafe { &*this.cast::<Mute>() };
        mute.taken.set(mute.taken.get() + 1);
        if mute.taken.get() > mute.silent {
            // The caller keeps its reference to the sample it hands in.
            let unit = ManuallyDrop::new(com::Com::from_raw(sample).expect("sample"));
            let time = com::sample_time(&unit).expect("time");
            let picture = com::sample_from(&[0], time, 0).expect("sample");
            *mute.ready.borrow_mut() = Some(picture);
        }
        0
    }
    extern "system" fn output(
        this: *mut c_void,
        _: u32,
        _: u32,
        buffers: *mut OutputBuffer,
        _: *mut u32,
    ) -> i32 {
        // SAFETY: as in `input`.
        let mute = unsafe { &*this.cast::<Mute>() };
        match mute.ready.borrow_mut().take() {
            Some(sample) => {
                // The caller takes this reference over.
                let sample = ManuallyDrop::new(sample);
                // SAFETY: `com::process_output` passes one local buffer.
                unsafe { (*buffers).sample = sample.raw() };
                0
            }
            None => com::MF_E_TRANSFORM_NEED_MORE_INPUT,
        }
    }

    // SAFETY: each slot is a function pointer that is called only through
    // the signature it was written with, as `com!` names them. The slots
    // left as `absent` take their caller's arguments in registers or in
    // space the caller owns, and touch none of them.
    let (absent, counted, stream_info, message, input, output) = unsafe {
        (
            transmute::<extern "system" fn(*mut c_void) -> i32, com::Slot>(absent),
            transmute::<extern "system" fn(*mut c_void) -> i32, com::Slot>(counted),
            transmute::<
                extern "system" fn(*mut c_void, u32, *mut com::OutputStreamInfo) -> i32,
                com::Slot,
            >(stream_info),
            transmute::<extern "system" fn(*mut c_void, u32, usize) -> i32, com::Slot>(message),
            transmute::<extern "system" fn(*mut c_void, u32, *mut c_void, u32) -> i32, com::Slot>(
                input,
            ),
            transmute::<
                extern "system" fn(*mut c_void, u32, u32, *mut OutputBuffer, *mut u32) -> i32,
                com::Slot,
            >(output),
        )
    };
    let mut table = [absent; 26];
    (table[1], table[2]) = (counted, counted);
    (table[7], table[23], table[24], table[25]) = (stream_info, message, input, output);
    table
}

/// A software decoder for `params` with `mute` put in its place as the GPU
/// decoder. `mute` must be let go after the decoder.
fn decoder_on(params: &CodecParams, mute: &Mute) -> VideoDecoder {
    let mut decoder = open_decoder_on(params, false).expect("decode open");
    let mft = com::Com::from_raw((&raw const *mute).cast_mut().cast()).expect("object");
    let mut transform = Transform::new(mft, true, None).expect("transform");
    transform.start().expect("start");
    decoder.stand_in(transform);
    assert!(decoder.hardware());
    decoder
}

/// A stream from the software encoder at a size every decoder takes, with
/// the parameters to open its decoder.
fn software_stream(frames: i64) -> (CodecParams, Vec<Packet>) {
    let mut encoder = open_encoder_on(&video_params(96, 80), false).expect("encode open");
    let packets = encode(&mut encoder, 96, 80, frames);
    assert_eq!(packets.len() as i64, frames);
    let mut params = video_params(96, 80);
    params.extra = config(&packets);
    (params, packets)
}

fn times(outputs: Vec<Output>) -> Vec<i64> {
    outputs
        .into_iter()
        .map(|output| match output {
            Output::Picture(picture) => picture.pts(),
            Output::Audio(_) => panic!("picture"),
        })
        .collect()
}

#[test]
fn a_gpu_decoder_that_gives_no_picture_is_swapped_for_software_at_the_end() {
    let (params, packets) = software_stream(6);
    let table = mute_table();
    let mute = Mute {
        table: &table,
        silent: usize::MAX,
        taken: std::cell::Cell::new(0),
        ready: std::cell::RefCell::default(),
    };
    let mut decoder = decoder_on(&params, &mute);
    let mut shown = Vec::new();
    for packet in &packets {
        shown.extend(times(decoder.push(packet).expect("decode")));
    }
    assert!(shown.is_empty() && decoder.hardware());
    shown.extend(times(decoder.drain().expect("drain")));
    assert_eq!(shown, [0, 1, 2, 3, 4, 5]);
    assert!(!decoder.hardware());
    assert_eq!(mute.taken.get(), 6, "the GPU decoder was handed every unit");
}

/// The pictures the GPU decoder kept to itself come from software, and the
/// late one it did give is not shown twice.
#[test]
fn a_gpu_decoder_whose_first_picture_is_late_is_swapped_for_software() {
    let (params, packets) = software_stream(12);
    let table = mute_table();
    let mute = Mute {
        table: &table,
        silent: 8,
        taken: std::cell::Cell::new(0),
        ready: std::cell::RefCell::default(),
    };
    let mut decoder = decoder_on(&params, &mute);
    let mut shown = Vec::new();
    for packet in &packets[..9] {
        shown.extend(times(decoder.push(packet).expect("decode")));
    }
    assert!(!decoder.hardware(), "swapped as the ninth unit went in");
    for packet in &packets[9..] {
        shown.extend(times(decoder.push(packet).expect("decode")));
    }
    shown.extend(times(decoder.drain().expect("drain")));
    assert_eq!(shown, (0..12).collect::<Vec<_>>());
    assert_eq!(mute.taken.get(), 9);
}

#[test]
fn a_gpu_decoder_silent_for_too_many_units_is_swapped_before_the_end() {
    let frames = HELD_UNITS as i64 + 6;
    let (params, packets) = software_stream(frames);
    let table = mute_table();
    let mute = Mute {
        table: &table,
        silent: usize::MAX,
        taken: std::cell::Cell::new(0),
        ready: std::cell::RefCell::default(),
    };
    let mut decoder = decoder_on(&params, &mute);
    let mut shown = Vec::new();
    for packet in &packets[..HELD_UNITS] {
        shown.extend(times(decoder.push(packet).expect("decode")));
    }
    assert!(shown.is_empty() && decoder.hardware());
    shown.extend(times(decoder.push(&packets[HELD_UNITS]).expect("decode")));
    assert!(!decoder.hardware());
    assert!(!shown.is_empty(), "pictures come with no drain");
    for packet in &packets[HELD_UNITS + 1..] {
        shown.extend(times(decoder.push(packet).expect("decode")));
    }
    shown.extend(times(decoder.drain().expect("drain")));
    assert_eq!(shown, (0..frames).collect::<Vec<_>>());
}

/// The parameter sets go in with the first unit, which here is no keyframe
/// and is not kept. The software decoder is handed them again, as a file
/// holds them once, apart from its units.
#[test]
fn units_kept_from_a_later_keyframe_go_to_software_with_the_sets() {
    let (params, packets) = software_stream(6);
    let packets: Vec<Packet> = packets
        .into_iter()
        .map(|packet| Packet {
            side: Vec::new(),
            ..packet
        })
        .collect();
    let table = mute_table();
    let mute = Mute {
        table: &table,
        silent: usize::MAX,
        taken: std::cell::Cell::new(0),
        ready: std::cell::RefCell::default(),
    };
    let mut decoder = decoder_on(&params, &mute);
    let mut shown = times(decoder.push(&packets[1]).expect("decode"));
    for packet in &packets {
        shown.extend(times(decoder.push(packet).expect("decode")));
    }
    shown.extend(times(decoder.drain().expect("drain")));
    assert_eq!(shown, [0, 1, 2, 3, 4, 5]);
}

#[test]
fn units_from_before_a_reset_are_not_handed_to_software() {
    let (params, packets) = software_stream(6);
    let table = mute_table();
    let mute = Mute {
        table: &table,
        silent: usize::MAX,
        taken: std::cell::Cell::new(0),
        ready: std::cell::RefCell::default(),
    };
    let mut decoder = decoder_on(&params, &mute);
    for packet in &packets[..2] {
        assert!(decoder.push(packet).expect("decode").is_empty());
    }
    decoder.reset();
    assert!(decoder.drain().expect("drain").is_empty());
    assert!(decoder.hardware(), "nothing was kept, so nothing was lost");
    let shown: Vec<i64> = decode_all(&mut decoder, &packets)
        .iter()
        .map(PictureOutput::pts)
        .collect();
    assert_eq!(shown, [0, 1, 2, 3, 4, 5]);
}

/// Each picture the software decoder gives for the units kept is read by
/// the size it came out under, as with a decoder that was never swapped.
#[test]
fn units_kept_across_a_change_of_size_keep_each_picture_whole() {
    let mut packets = Vec::new();
    for (start, (width, height)) in [(96, 80), (200, 120)].into_iter().enumerate() {
        let mut encoder = open_encoder_on(&video_params(width, height), false).expect("open");
        for mut packet in encode(&mut encoder, width, height, 3) {
            packet.pts += start as i64 * 3;
            packets.push(packet);
        }
    }
    let table = mute_table();
    let mute = Mute {
        table: &table,
        silent: usize::MAX,
        taken: std::cell::Cell::new(0),
        ready: std::cell::RefCell::default(),
    };
    let mut decoder = decoder_on(&video_params(96, 80), &mute);
    let sizes: Vec<_> = decode_all(&mut decoder, &packets)
        .iter()
        .map(|picture| (picture.info().width, picture.info().height))
        .collect();
    assert_eq!(sizes, [[(96, 80); 3], [(200, 120); 3]].concat());
}

/// A decoder that gives the keyframe's picture first is left on the GPU,
/// and what it was handed is kept no longer.
#[test]
fn a_gpu_decoder_that_starts_with_the_keyframe_stays() {
    let (params, packets) = software_stream(4);
    let table = mute_table();
    let mute = Mute {
        table: &table,
        silent: 0,
        taken: std::cell::Cell::new(0),
        ready: std::cell::RefCell::default(),
    };
    let mut decoder = decoder_on(&params, &mute);
    for packet in &packets {
        // The stand-in's sample is no picture, so reading it fails; the
        // decoder is still the one it was.
        let _ = decoder.push(packet);
        assert!(decoder.hardware());
    }
    assert_eq!(mute.taken.get(), 4);
}

/// A picture that is shown before the keyframe may come out first though it
/// was handed in after it. Nothing was lost then, and the decoder stays.
#[test]
fn a_gpu_decoder_whose_first_picture_is_shown_before_the_keyframe_stays() {
    let (params, mut packets) = software_stream(3);
    for (packet, pts) in packets.iter_mut().zip([2, 0, 1]) {
        packet.pts = pts;
    }
    let table = mute_table();
    let mute = Mute {
        table: &table,
        silent: 1,
        taken: std::cell::Cell::new(0),
        ready: std::cell::RefCell::default(),
    };
    let mut decoder = decoder_on(&params, &mute);
    for packet in &packets {
        // As above, the stand-in's sample is no picture.
        let _ = decoder.push(packet);
        assert!(decoder.hardware());
    }
    assert_eq!(mute.taken.get(), 3);
}

/// A stream that is joined between two keyframes has no picture for the
/// units before the second, on any decoder. The first picture is then that
/// keyframe's, and the decoder stays.
#[test]
fn a_gpu_decoder_handed_units_before_its_first_keyframe_stays() {
    let (params, packets) = software_stream(34);
    assert!(packets[30].keyframe && !packets[28].keyframe && !packets[29].keyframe);
    let table = mute_table();
    let mute = Mute {
        table: &table,
        silent: 2,
        taken: std::cell::Cell::new(0),
        ready: std::cell::RefCell::default(),
    };
    let mut decoder = decoder_on(&params, &mute);
    for packet in &packets[28..] {
        // As above, the stand-in's sample is no picture.
        let _ = decoder.push(packet);
        assert!(decoder.hardware());
    }
    assert_eq!(mute.taken.get(), 6);
}

#[test]
fn a_platform_frame_is_declined() {
    let mut encoder = open_encoder(&video_params(64, 48)).expect("encode open");
    let frame =
        PlatformFrame::new(64, 48, 7, FrameTime::new(0, 1, 30).expect("time")).expect("frame");
    assert!(matches!(
        encoder.push_frame(&FrameInput::Platform(frame)),
        Err(CodecError::Unsupported { .. })
    ));
}

#[test]
fn an_odd_size_or_another_codec_is_declined() {
    assert!(matches!(
        open_decoder(&video_params(63, 48)),
        Err(CodecError::Unsupported { .. })
    ));
    assert!(matches!(
        open_encoder(&video_params(64, 47)),
        Err(CodecError::Unsupported { .. })
    ));
    let mut vp8 = video_params(64, 48);
    vp8.codec = CodecId::Vp8;
    assert!(matches!(
        open_decoder(&vp8),
        Err(CodecError::Unsupported { .. })
    ));
}

#[test]
fn an_empty_packet_is_an_invalid_call() {
    let mut decoder = open_decoder(&video_params(64, 48)).expect("open");
    let err = decoder.push(&Packet {
        stream: 0,
        data: Vec::new(),
        pts: 0,
        duration: 1,
        timescale: 30,
        keyframe: true,
        side: Vec::new(),
    });
    assert_eq!(
        err,
        Err(CodecError::InvalidApi {
            what: "empty packet"
        })
    );
}

#[test]
fn random_packets_fail_closed() {
    let mut decoder = open_decoder(&video_params(64, 48)).expect("open");
    let mut state = 0x1234_5678_u32;
    for _ in 0..32 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let len = (state % 48) as usize + 1;
        let data = (0..len)
            .map(|index| (state.wrapping_add(index as u32) % 256) as u8)
            .collect();
        let result = decoder.push(&Packet {
            stream: 0,
            data,
            pts: 0,
            duration: 1,
            timescale: 30,
            keyframe: false,
            side: Vec::new(),
        });
        assert!(
            result.as_ref().is_err() || result.as_ref().is_ok_and(Vec::is_empty),
            "a random packet made a picture"
        );
    }
}

#[test]
fn the_factory_uses_media_foundation_first() {
    let mut encoders = EncodeFactory::new();
    super::register_encoders(&mut encoders);
    let mut encoder = encoders.open(&video_params(64, 48)).expect("encoder");
    let packets = encode(encoder.as_mut(), 64, 48, 1);

    let mut decoders = DecodeFactory::new();
    super::register_decoders(&mut decoders);
    let mut params = video_params(64, 48);
    params.extra = config(&packets);
    let mut decoder = decoders.open(&params).expect("decoder");
    assert_eq!(decode_all(decoder.as_mut(), &packets).len(), 1);

    let mut none = DecodeFactory::new();
    super::register_decoders_with(&mut none, false);
    assert!(none.open(&params).is_err());
}

/// Encode red on one engine and decode on another, and check the colour.
/// Returns whether each side really ran on the GPU.
fn round_trip(
    codec: CodecId,
    (width, height): (u32, u32),
    encode_on_gpu: bool,
    decode_on_gpu: bool,
) -> Result<(bool, bool), CodecError> {
    let mut encoder = open_encoder_on(&codec_params(codec, width, height), encode_on_gpu)?;
    let encoded_on_gpu = encoder.hardware();
    let packets = encode(&mut encoder, width, height, 4);
    assert_eq!(packets.len(), 4, "{codec:?} {encoded_on_gpu}");
    assert!(packets[0].keyframe);
    let mut params = codec_params(codec, width, height);
    params.extra = config(&packets);
    let mut decoder = open_decoder_on(&params, decode_on_gpu)?;
    let pictures = decode_all(&mut decoder, &packets);
    let decoded_on_gpu = decoder.hardware();
    assert_eq!(
        pictures.len(),
        4,
        "{codec:?} decode on gpu {decoded_on_gpu}"
    );
    for (index, picture) in pictures.iter().enumerate() {
        assert_eq!(picture.pts(), index as i64);
        let info = picture.info();
        assert_eq!((info.width, info.height), (width, height));
        let PictureSamples::Cpu(bytes) = picture.samples() else {
            panic!("cpu");
        };
        let (red, green, blue) = (
            mean_channel(bytes, 0),
            mean_channel(bytes, 1),
            mean_channel(bytes, 2),
        );
        assert!(
            red > 180 && green < 50 && blue < 50,
            "{codec:?} gpu encode {encoded_on_gpu} decode {decoded_on_gpu}: {red} {green} {blue}"
        );
    }
    Ok((encoded_on_gpu, decoded_on_gpu))
}

#[test]
fn h264_round_trips_on_every_engine() {
    for size in [(64, 48), (1920, 1080)] {
        for (encode_on_gpu, decode_on_gpu) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            let ran = round_trip(CodecId::H264, size, encode_on_gpu, decode_on_gpu).expect("h264");
            eprintln!("h264 {size:?}: asked gpu {encode_on_gpu}/{decode_on_gpu}, ran {ran:?}");
            if !encode_on_gpu {
                assert!(!ran.0, "a software encode stays in software");
            }
            if !decode_on_gpu {
                assert!(!ran.1, "a software decode stays in software");
            }
        }
    }
}

#[test]
fn hevc_round_trips_when_windows_can() {
    for size in [(64, 48), (1920, 1080)] {
        for (encode_on_gpu, decode_on_gpu) in [(true, true), (true, false)] {
            match round_trip(CodecId::Hevc, size, encode_on_gpu, decode_on_gpu) {
                Ok(ran) => eprintln!(
                    "hevc {size:?}: asked gpu {encode_on_gpu}/{decode_on_gpu}, ran {ran:?}"
                ),
                Err(CodecError::Unsupported { what }) => {
                    eprintln!("hevc {size:?}: this Windows declines ({what})");
                }
                Err(error) => panic!("hevc {size:?}: {error}"),
            }
        }
    }
}

#[test]
fn an_hevc_config_is_a_real_hvcc() {
    let Ok(mut encoder) = open_encoder_on(&codec_params(CodecId::Hevc, 64, 48), true) else {
        return;
    };
    let packets = encode(&mut encoder, 64, 48, 1);
    let bytes = config(&packets);
    assert_eq!(bytes[0], 1, "configurationVersion");
    let sets = nal::hevc_config(&bytes).expect("hvcC parses");
    let kinds: Vec<_> = sets.nals.iter().map(|set| nal::hevc_type(set)).collect();
    assert_eq!(kinds, [Some(32), Some(33), Some(34)]);
}

/// A stopped export lets its encoder go with a picture still inside, and so
/// does quitting during one. NVIDIA's transform then ended the program a
/// moment after it was shut down.
#[test]
fn a_hardware_encoder_let_go_with_a_picture_inside_ends_nothing() {
    for _ in 0..8 {
        let Ok(mut encoder) = open_encoder_on(&video_params(1920, 1080), true) else {
            eprintln!("skipped: no H.264 encoder");
            return;
        };
        if !encoder.hardware() {
            eprintln!("skipped: no hardware encoder");
            return;
        }
        encoder
            .push_frame(&solid(1920, 1080, [220, 10, 10, 255], 0))
            .expect("encode");
        drop(encoder);
    }
    // Its worker ran within a second of the close.
    std::thread::sleep(std::time::Duration::from_secs(2));
}

/// A hardware HEVC encoder asked for B pictures emits units out of display
/// order (H.264 is asked for Baseline, which has none). Each decoder, on the GPU and off it, gives the pictures back in
/// display order with their own times.
#[test]
fn b_pictures_come_back_in_display_order() {
    super::video::TEST_B_PICTURES.with(|count| count.set(2));
    let encoder = open_encoder_on(&codec_params(CodecId::Hevc, 320, 240), true);
    super::video::TEST_B_PICTURES.with(|count| count.set(0));
    let mut encoder = match encoder {
        Ok(encoder) => encoder,
        Err(CodecError::Unsupported { what }) => {
            eprintln!("skipped: {what} cannot encode HEVC here");
            return;
        }
        Err(error) => panic!("encoder: {error:?}"),
    };
    if !encoder.hardware() {
        eprintln!("skipped: no hardware encoder to make B pictures");
        return;
    }
    let mut packets = Vec::new();
    for pts in 0..30 {
        let shade = (pts * 8) as u8;
        packets.extend(
            encoder
                .push_frame(&solid(320, 240, [shade, 255 - shade, 40, 255], pts))
                .expect("encode"),
        );
    }
    packets.extend(encoder.drain().expect("drain"));
    let order: Vec<i64> = packets.iter().map(|packet| packet.pts).collect();
    let reordered = order.windows(2).any(|pair| pair[1] < pair[0]);
    eprintln!("decode order {order:?}");
    if !reordered {
        eprintln!("skipped: the encoder made no B pictures");
        return;
    }
    let mut params = codec_params(CodecId::Hevc, 320, 240);
    params.extra = config(&packets);
    for on_gpu in [true, false] {
        let mut decoder = open_decoder_on(&params, on_gpu).expect("decoder");
        let pictures = decode_all(&mut decoder, &packets);
        let shown: Vec<i64> = pictures.iter().map(PictureOutput::pts).collect();
        assert_eq!(shown, (0..30).collect::<Vec<_>>(), "gpu {on_gpu}");
        for picture in &pictures {
            let PictureSamples::Cpu(bytes) = picture.samples() else {
                panic!("cpu");
            };
            let want = (picture.pts() * 8) as u64;
            let red = mean_channel(bytes, 0);
            assert!(
                red.abs_diff(want) <= 12,
                "gpu {on_gpu} pts {} red {red} want {want}",
                picture.pts()
            );
        }
    }
}

/// An object that only writes down what is called on it: an `IMFActivate`
/// that makes itself as the transform.
#[repr(C)]
struct Recorder {
    table: *const [com::Slot; 35],
    calls: std::cell::RefCell<Vec<&'static str>>,
}

#[test]
fn a_transform_made_from_an_activation_is_shut_down_once_released() {
    use std::ffi::c_void;
    use std::mem::transmute;

    fn note(this: *mut c_void, call: &'static str) -> i32 {
        // SAFETY: the test passes only its own `Recorder`, which outlives
        // every call and is used on one thread.
        let recorder = unsafe { &*this.cast::<Recorder>() };
        recorder.calls.borrow_mut().push(call);
        0
    }
    extern "system" fn add_ref(this: *mut c_void) -> i32 {
        note(this, "add")
    }
    extern "system" fn release(this: *mut c_void) -> i32 {
        note(this, "release")
    }
    extern "system" fn make(this: *mut c_void, _: *const c_void, out: *mut *mut c_void) -> i32 {
        // SAFETY: `com::activate` passes a local to receive the pointer.
        unsafe { *out = this };
        note(this, "make")
    }
    extern "system" fn shut_down(this: *mut c_void) -> i32 {
        note(this, "shut down")
    }

    // SAFETY: each slot is a function pointer that is called only through
    // the signature it was written with, as `com!` names them.
    let (add_ref, release, make, shut_down) = unsafe {
        (
            transmute::<extern "system" fn(*mut c_void) -> i32, com::Slot>(add_ref),
            transmute::<extern "system" fn(*mut c_void) -> i32, com::Slot>(release),
            transmute::<
                extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> i32,
                com::Slot,
            >(make),
            transmute::<extern "system" fn(*mut c_void) -> i32, com::Slot>(shut_down),
        )
    };
    let mut table = [add_ref; 35];
    (table[2], table[33], table[34]) = (release, make, shut_down);
    let recorder = Recorder {
        table: &table,
        calls: std::cell::RefCell::default(),
    };
    assert!(!recorder.table.is_null());
    let activation = com::Com::from_raw((&raw const recorder).cast_mut().cast()).expect("object");
    let (transform, activated) = com::activate(&activation).expect("transform");
    // The list of candidates goes as soon as one opens.
    drop(activation);
    drop(transform);
    drop(activated);
    assert_eq!(
        *recorder.calls.borrow(),
        ["make", "add", "release", "release", "shut down", "release"]
    );
}

/// A Windows N edition without the media feature pack has no Media
/// Foundation library, and Windows refuses to start a program that links
/// one that is missing.
#[test]
fn the_program_starts_without_media_foundation() {
    let program = std::fs::read(std::env::current_exe().expect("path")).expect("program");
    // Written backwards, so the name looked for is not in the program.
    let links = |backwards: &str| {
        let name: Vec<u8> = backwards.bytes().rev().collect();
        program
            .windows(name.len())
            .any(|part| part.eq_ignore_ascii_case(&name))
    };
    assert!(links("lld.23elo"), "the program's imports were not read");
    assert!(!links("lld.talpfm"));
}

#[test]
fn a_library_this_windows_lacks_is_none() {
    assert!(com::system_library("cutlass-no-such-library").is_none());
    assert!(com::system_library("kernel32").is_some());
}
