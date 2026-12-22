//! A [`VideoEncoder`] behind the [`Encoder`] trait export drives.
//!
//! The Rust video encoders take 4:2:0 pictures and report their decoder
//! configuration once. Export hands every encoder RGBA through
//! [`Encoder::push_frame`] and reads the configuration from the first
//! packet's [`SideData::Config`], as the platform encoders write it. This
//! turns one into the other, so a host with no platform encoder, such as
//! Linux, still exports.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use cutlass_codec::CodecId;
use cutlass_codec::access::{CodecError, FrameError, Packet, PixelFormat, SideData, Yuv420p};

use crate::{AudioInput, CpuFrame, Encoder, FrameInput, VideoEncoder, VideoInput};

pub(crate) struct Planar {
    inner: Box<dyn VideoEncoder>,
    /// The configuration rode on a packet since the open or the last reset.
    configured: bool,
}

impl Planar {
    pub(crate) fn new(inner: Box<dyn VideoEncoder>) -> Self {
        Self {
            inner,
            configured: false,
        }
    }

    /// Put the configuration on the first packet out.
    fn configure(&mut self, mut packets: Vec<Packet>) -> Vec<Packet> {
        if !self.configured
            && let Some(first) = packets.first_mut()
        {
            self.configured = true;
            let extra = self.inner.extradata();
            if !extra.is_empty() {
                first.side.push(SideData::Config(extra.to_vec()));
            }
        }
        packets
    }
}

impl Encoder for Planar {
    fn codec(&self) -> CodecId {
        self.inner.codec()
    }

    fn push(&mut self, _input: &AudioInput) -> Result<Vec<Packet>, CodecError> {
        Err(CodecError::Unsupported {
            what: "audio input",
        })
    }

    fn push_frame(&mut self, input: &FrameInput) -> Result<Vec<Packet>, CodecError> {
        let FrameInput::Cpu(frame) = input else {
            return Err(CodecError::Unsupported {
                what: "platform frame",
            });
        };
        let picture = yuv420(frame)?;
        let time = frame.time();
        let packets = self.inner.push(&VideoInput {
            picture,
            pts: time.pts(),
            duration: time.duration(),
            timescale: time.timescale(),
            force_keyframe: false,
        })?;
        Ok(self.configure(packets))
    }

    fn drain(&mut self) -> Result<Vec<Packet>, CodecError> {
        let packets = self.inner.drain()?;
        Ok(self.configure(packets))
    }

    fn reset(&mut self) {
        self.inner.reset();
        self.configured = false;
    }

    fn cancel_flag(&self) -> Arc<AtomicBool> {
        self.inner.cancel_flag()
    }
}

/// `frame` as BT.709 limited-range 4:2:0, the signal an HD H.264 stream
/// with no colour description is read as. Each chroma sample is the mean
/// of its 2×2 block. Alpha is dropped.
fn yuv420(frame: &CpuFrame) -> Result<Yuv420p, CodecError> {
    let (width, height) = (frame.width(), frame.height());
    match frame.pixel() {
        PixelFormat::Rgba8 => {}
        PixelFormat::Yuv420p => {
            let luma = width as usize * height as usize;
            let bytes = frame.bytes();
            let (y, chroma) = bytes.split_at(luma);
            let (u, v) = chroma.split_at(chroma.len() / 2);
            return Yuv420p::try_new(width, height, y.to_vec(), u.to_vec(), v.to_vec())
                .map_err(frame_error);
        }
        _ => {
            return Err(CodecError::Unsupported {
                what: "pixel format",
            });
        }
    }
    if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(CodecError::Unsupported {
            what: "chroma format",
        });
    }
    let (w, h) = (width as usize, height as usize);
    let rgba = frame.bytes();
    let mut y = vec![0_u8; w * h];
    let mut u = vec![0_u8; w * h / 4];
    let mut v = vec![0_u8; w * h / 4];
    for row in (0..h).step_by(2) {
        for col in (0..w).step_by(2) {
            let mut sum = [0_i32; 3];
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let at = ((row + dy) * w + col + dx) * 4;
                let rgb = [
                    i32::from(rgba[at]),
                    i32::from(rgba[at + 1]),
                    i32::from(rgba[at + 2]),
                ];
                y[(row + dy) * w + col + dx] = luma(rgb);
                for (total, value) in sum.iter_mut().zip(rgb) {
                    *total += value;
                }
            }
            let (cb, cr) = chroma(sum);
            let at = (row / 2) * (w / 2) + col / 2;
            u[at] = cb;
            v[at] = cr;
        }
    }
    Yuv420p::try_new(width, height, y, u, v).map_err(frame_error)
}

/// BT.709 luma in 16..=235. The weights are 0.2126, 0.7152 and 0.0722 of
/// 219/255, in 16.16 fixed point; they sum to the white step exactly.
/// `cutlass-color` converts for the platform encoders with the same ones.
fn luma([r, g, b]: [i32; 3]) -> u8 {
    clamp(16 + ((11_966 * r + 40_254 * g + 4_064 * b + (1 << 15)) >> 16))
}

/// BT.709 Cb and Cr in 16..=240, from the sums of four pixels, in 16.16
/// fixed point. Each row of weights sums to zero, so a grey is 128.
fn chroma([r, g, b]: [i32; 3]) -> (u8, u8) {
    let cb = 128 + ((-6_596 * r - 22_188 * g + 28_784 * b + (1 << 17)) >> 18);
    let cr = 128 + ((28_784 * r - 26_145 * g - 2_639 * b + (1 << 17)) >> 18);
    (clamp(cb), clamp(cr))
}

fn clamp(value: i32) -> u8 {
    u8::try_from(value.clamp(0, 255)).unwrap_or(0)
}

fn frame_error(error: FrameError) -> CodecError {
    match error {
        FrameError::Limit => CodecError::Limit {
            what: "picture size",
        },
        _ => CodecError::InvalidApi {
            what: "picture size",
        },
    }
}

#[cfg(test)]
mod tests {
    use super::yuv420;
    use crate::{CpuFrame, FrameTime, PixelFormat};

    fn frame(width: u32, height: u32, rgba: [u8; 4]) -> CpuFrame {
        let bytes = rgba.repeat(width as usize * height as usize);
        let time = FrameTime::new(0, 1, 30).unwrap();
        CpuFrame::new(width, height, PixelFormat::Rgba8, bytes, time).unwrap()
    }

    /// The Y, Cb and Cr of a flat picture.
    fn codes([r, g, b]: [u8; 3]) -> [u8; 3] {
        let planes = yuv420(&frame(2, 2, [r, g, b, 255])).unwrap();
        [planes.y()[0], planes.u()[0], planes.v()[0]]
    }

    #[test]
    fn black_white_and_grey_have_no_colour() {
        assert_eq!(codes([0, 0, 0]), [16, 128, 128]);
        assert_eq!(codes([255, 255, 255]), [235, 128, 128]);
        assert_eq!(codes([128, 128, 128]), [126, 128, 128]);
    }

    #[test]
    fn primaries_are_the_bt709_values() {
        assert_eq!(codes([255, 0, 0]), [63, 102, 240]);
        assert_eq!(codes([0, 255, 0]), [173, 42, 26]);
        assert_eq!(codes([0, 0, 255]), [32, 240, 118]);
        assert_eq!(codes([255, 255, 0]), [219, 16, 138]);
    }

    #[test]
    fn a_frame_becomes_planes_and_an_odd_edge_is_refused() {
        let planes = yuv420(&frame(4, 2, [255, 255, 255, 0])).unwrap();
        assert_eq!(planes.y(), [235; 8]);
        assert_eq!(planes.u(), [128; 2]);
        assert!(yuv420(&frame(3, 2, [0, 0, 0, 255])).is_err());
    }
}
