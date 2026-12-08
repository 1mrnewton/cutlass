//! The Rust HEVC encoder's stream in an MP4: `hvc1` with its `hvcC`, B
//! pictures out of order, a size off the 8×8 grid. Our demuxer and
//! decoder read it back, and ffmpeg's decoder, when installed, gives the
//! same pictures.

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use std::io::Cursor;
use std::path::PathBuf;
use std::process::Command;

use cutlass_decode::{CodecId, CodecParams, Packet as CodecPacket, VideoDecoder, Yuv420p};
use cutlass_encode::{VideoEncoder, VideoInput};
use cutlass_hevc::{HevcDecoder, HevcEncoder};
use cutlass_isobmff::{
    CodecId as BoxCodec, Demux, IsoBmff, IsoBmffMux, MuxOptions, Packet, SliceSource, StreamParams,
    Timescale,
};

const W: u32 = 120;
const H: u32 = 68;
const FRAMES: u32 = 14;

fn picture(t: u32) -> Yuv420p {
    let (w, h) = (W as usize, H as usize);
    let y: Vec<u8> = (0..w * h)
        .map(|i| {
            let (x, r) = ((i % w) as f32, (i / w) as f32);
            (128.0 + 60.0 * ((x + 3.0 * t as f32) * 0.2).sin() + 40.0 * (r * 0.13).cos()) as u8
        })
        .collect();
    let u = vec![110u8; w * h / 4];
    let v: Vec<u8> = (0..w * h / 4)
        .map(|i| (100 + (i + t as usize) % 60) as u8)
        .collect();
    Yuv420p::try_new(W, H, y, u, v).expect("picture")
}

fn ffmpeg_bin() -> Option<PathBuf> {
    [
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "ffmpeg",
    ]
    .into_iter()
    .map(PathBuf::from)
    .find(|path| {
        Command::new(path)
            .arg("-version")
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

#[test]
fn an_mp4_hvc1_track_plays_in_order() {
    let mut params = CodecParams::video(CodecId::Hevc, W, H);
    params.bitrate = 400_000;
    let mut encoder = HevcEncoder::open(&params).expect("encoder");
    encoder.set_keyframe_interval(300);
    let mut packets = Vec::new();
    for t in 0..FRAMES {
        let input = VideoInput {
            picture: picture(t),
            pts: i64::from(t),
            duration: 1,
            timescale: 30,
            force_keyframe: false,
        };
        packets.extend(encoder.push(&input).expect("encode"));
    }
    packets.extend(encoder.drain().expect("drain"));
    assert_eq!(packets.len(), FRAMES as usize);
    assert!(
        packets.windows(2).any(|p| p[1].pts < p[0].pts),
        "B pictures"
    );
    let config = encoder.extradata().to_vec();

    // One picture of reorder delay: decode times trail the display times.
    let mut stream = StreamParams::video(BoxCodec::Hevc, Timescale(30), W, H);
    stream.extradata = config.clone();
    let mut mux = IsoBmffMux::new(Cursor::new(Vec::new()), MuxOptions::default());
    let id = cutlass_isobmff::Mux::add_stream(&mut mux, &stream).expect("track");
    for (i, p) in packets.iter().enumerate() {
        let packet = Packet {
            track_id: id,
            payload: p.data.clone(),
            dts: i as i64,
            pts: p.pts + 1,
            duration: 1,
            timescale: Timescale(30),
            keyframe: p.keyframe,
        };
        cutlass_isobmff::Mux::write_packet(&mut mux, &packet).expect("write");
    }
    let file = mux.finish_into().expect("finish").into_inner();
    assert!(file.windows(4).any(|w| w == b"hvc1"));

    let mut source = SliceSource::new(&file);
    let mut movie = IsoBmff::open(&mut source).expect("open mp4");
    assert_eq!(movie.streams()[0].params.extradata, config);
    let mut decode_params = CodecParams::video(CodecId::Hevc, W, H);
    decode_params.extra = config;
    let mut decoder = HevcDecoder::open_with_threads(&decode_params, 1).expect("decoder");
    let mut ours = Vec::new();
    let mut shown = Vec::new();
    while let Some(packet) = movie.read_packet(&mut source).expect("read") {
        let input = CodecPacket::video(packet.payload, packet.pts, 1, 30, packet.keyframe);
        shown.extend(decoder.push(&input).expect("decode"));
    }
    shown.extend(decoder.drain().expect("drain"));
    assert_eq!(shown.len(), FRAMES as usize);
    for (i, out) in shown.iter().enumerate() {
        assert_eq!(out.pts, i as i64 + 1, "display order");
        assert_eq!((out.picture.width(), out.picture.height()), (W, H));
        ours.extend_from_slice(out.picture.y());
        ours.extend_from_slice(out.picture.u());
        ours.extend_from_slice(out.picture.v());
    }

    let Some(ffmpeg) = ffmpeg_bin() else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("cutlass-hevc-mp4-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let mp4 = dir.join("ours.mp4");
    std::fs::write(&mp4, &file).expect("mp4");
    let yuv = dir.join("ffmpeg.yuv");
    let status = Command::new(&ffmpeg)
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-i",
        ])
        .arg(&mp4)
        .args([
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&yuv)
        .output()
        .expect("ffmpeg");
    assert!(
        status.status.success() && status.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&status.stderr)
    );
    let theirs = std::fs::read(&yuv).expect("yuv");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(theirs == ours, "ffmpeg decodes the MP4 differently");
}
