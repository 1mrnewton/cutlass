//! Encodes raw 8-bit 4:2:0 frames with the Rust HEVC encoder into an
//! Annex B stream.
//!
//! Usage: hevcenc <in.yuv> <width> <height> <out.hevc> [--qp N]
//! [--bitrate BITS] [--fps N] [--frames N] [--threads N] [--h264]
//!
//! Prints the frame count, the stream size, the bitrate at `--fps` and
//! the time the encoder took. `--h264` codes with this repository's
//! H.264 encoder instead, to compare the two at one bitrate.

#![allow(clippy::print_stdout)]

use cutlass_decode::{CodecId, CodecParams, Yuv420p};
use cutlass_encode::{VideoEncoder, VideoInput};
use cutlass_h264::H264Encoder;
use cutlass_hevc::HevcEncoder;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        return Err("usage: hevcenc <in.yuv> <width> <height> <out.hevc> [--qp N] [--bitrate B] [--fps N] [--frames N]".into());
    }
    let width: u32 = args[2].parse().map_err(|_| "width")?;
    let height: u32 = args[3].parse().map_err(|_| "height")?;
    let option = |name: &str| -> Option<u64> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
    };
    let fps = option("--fps").unwrap_or(30) as u32;
    let raw = std::fs::read(&args[1]).map_err(|e| e.to_string())?;
    let y_len = (width * height) as usize;
    let c_len = y_len / 4;
    let frame_len = y_len + 2 * c_len;
    let frames = (raw.len() / frame_len).min(option("--frames").unwrap_or(u64::MAX) as usize);
    let h264 = args.iter().any(|a| a == "--h264");
    let codec = if h264 { CodecId::H264 } else { CodecId::Hevc };
    let mut params = CodecParams::video(codec, width, height);
    params.nal_length_size = 0;
    params.bitrate = option("--bitrate").unwrap_or(0) as u32;
    let mut encoder: Box<dyn VideoEncoder> = if h264 {
        Box::new(H264Encoder::open(&params).map_err(|e| e.to_string())?)
    } else {
        let mut hevc = HevcEncoder::open(&params).map_err(|e| e.to_string())?;
        if let Some(qp) = option("--qp") {
            hevc.set_qp(qp as i32);
        }
        if let Some(threads) = option("--threads") {
            hevc.set_threads(threads as usize);
        }
        Box::new(hevc)
    };
    let started = std::time::Instant::now();
    let mut stream = Vec::new();
    for index in 0..frames {
        let plane = &raw[index * frame_len..(index + 1) * frame_len];
        let picture = Yuv420p::try_new(
            width,
            height,
            plane[..y_len].to_vec(),
            plane[y_len..y_len + c_len].to_vec(),
            plane[y_len + c_len..].to_vec(),
        )
        .map_err(|e| e.to_string())?;
        let input = VideoInput {
            picture,
            pts: index as i64,
            duration: 1,
            timescale: fps,
            force_keyframe: false,
        };
        for p in encoder.push(&input).map_err(|e| e.to_string())? {
            stream.extend_from_slice(&p.data);
        }
    }
    for p in encoder.drain().map_err(|e| e.to_string())? {
        stream.extend_from_slice(&p.data);
    }
    let seconds = started.elapsed().as_secs_f64();
    std::fs::write(&args[4], &stream).map_err(|e| e.to_string())?;
    let kbps = stream.len() as f64 * 8.0 * f64::from(fps) / frames.max(1) as f64 / 1000.0;
    println!(
        "{frames} frames, {} bytes, {kbps:.1} kbit/s at {fps} fps, {seconds:.2} s ({:.2} fps)",
        stream.len(),
        frames as f64 / seconds
    );
    Ok(())
}
