//! Native HEVC encoder: Main profile, 8-bit 4:2:0.
//!
//! Each picture is one slice of 64×64 CTBs. A stream opens with an IDR
//! picture; another follows when the keyframe interval has passed or the
//! caller forces one; in an Annex B stream the parameter sets ride with
//! each. One picture is held back so the picture between two anchors can
//! be a B picture predicting from both; anchors are P pictures predicting
//! from the anchor before. Every coding unit is searched by rate and distortion
//! over the quadtree from 64×64 down to 8×8: skip and merge, a searched
//! vector of each list and both, and intra prediction.
//!
//! The loop filters run in a mirror decoder: each coded picture goes
//! through this crate's decoder, and what it shows is the picture later
//! ones predict from, so references match every decoder's bit for bit.

mod bitw;
mod cabac;
mod dct;
mod dist;
mod frame;
mod inter;
mod intra;
mod params;
mod pic;
mod rate;
mod sao;
mod syntax;
mod tables;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cutlass_decode::{
    CodecError, CodecId, CodecParams, ColorRange, MatrixCoefficients, Packet, VideoDecoder,
};
use cutlass_encode::{VideoEncoder, VideoInput};

use self::frame::Picture;
use self::inter::RefPic;
use self::params::{IDR_W_RADL, Seq, Signal, SliceHeader, SliceType, TRAIL_N, TRAIL_R};
use self::pic::Planes;
use self::rate::Rate;
use self::syntax::SliceInfo;
use crate::HevcDecoder;

/// Two seconds between IDR pictures when the caller names no interval.
const KEYFRAME_MS: u32 = 2000;

/// The largest edge and picture this encoder takes: level 6.2.
const MAX_EDGE: u32 = 8192;
const MAX_PIXELS: u64 = 35_651_584;

/// The most threads one picture's analysis takes.
const MAX_THREADS: usize = 16;

/// A picture held for coding.
struct Held {
    planes: Planes,
    pts: i64,
    duration: i64,
    timescale: u32,
}

pub struct HevcEncoder {
    width: u32,
    height: u32,
    seq: Seq,
    length_size: u8,
    vps: Vec<u8>,
    sps: Vec<u8>,
    pps: Vec<u8>,
    extra: Vec<u8>,
    /// Decodes each coded picture to the samples decoders show.
    mirror: HevcDecoder,
    /// Parameter sets for the mirror: no crop and no reordering, so each
    /// picture comes out whole as soon as it is decoded.
    mirror_sets: Vec<u8>,
    cancel: Arc<AtomicBool>,
    drained: bool,
    /// Threads that analyse rows of CTBs at once.
    threads: usize,
    rate: Rate,
    /// The last anchor's reconstruction and order count.
    anchor: Option<RefPic>,
    held: Option<Held>,
    /// Order count of the next picture shown, from the last IDR picture.
    next_poc: i32,
    keyframe_ms: u32,
    gop_ticks: i64,
    gop_timescale: u32,
    /// Reconstructions of the coded pictures, in coding order, kept for
    /// the tests that hold decoders to them.
    #[cfg(test)]
    recons: Vec<Planes>,
}

pub fn register_encoders(factory: &mut cutlass_encode::EncodeFactory) {
    factory.register_video(CodecId::Hevc, open_encoder);
}

fn open_encoder(params: &CodecParams) -> Result<Box<dyn VideoEncoder>, CodecError> {
    Ok(Box::new(HevcEncoder::open(params)?))
}

fn signal_of(params: &CodecParams) -> Signal {
    let full_range = match params.range {
        ColorRange::Unspecified => None,
        ColorRange::Limited | ColorRange::Studio => Some(false),
        ColorRange::Full => Some(true),
    };
    // Identity is for 4:4:4, and this encoder codes 4:2:0.
    let matrix = match params.matrix {
        MatrixCoefficients::Rgb => Signal::UNSPECIFIED,
        other => other.cicp(),
    };
    Signal {
        full_range,
        primaries: params.primaries.cicp(),
        transfer: params.transfer.cicp(),
        matrix,
    }
}

impl HevcEncoder {
    pub fn open(params: &CodecParams) -> Result<Self, CodecError> {
        if params.codec != CodecId::Hevc {
            return Err(CodecError::Unsupported { what: "codec" });
        }
        if params.width == 0
            || params.height == 0
            || params.width > MAX_EDGE
            || params.height > MAX_EDGE
            || u64::from(params.width) * u64::from(params.height) > MAX_PIXELS
        {
            return Err(CodecError::Limit { what: "coded size" });
        }
        if !params.width.is_multiple_of(2) || !params.height.is_multiple_of(2) {
            return Err(CodecError::Unsupported {
                what: "chroma format",
            });
        }
        let length_size = match params.nal_length_size {
            0 | 4 => params.nal_length_size,
            _ => {
                return Err(CodecError::Unsupported {
                    what: "nal length size",
                });
            }
        };
        let coded_w = params.width.div_ceil(8) * 8;
        let coded_h = params.height.div_ceil(8) * 8;
        let seq = Seq {
            width: coded_w,
            height: coded_h,
            crop: (coded_w - params.width, coded_h - params.height),
            level_idc: params::level_for(coded_w, coded_h, (60, 1), params.bitrate),
            signal: signal_of(params),
            dpb_minus1: 2,
            reorder: 1,
            log2_ctb: 6,
            log2_min_cb: 3,
            sao: true,
            amp: false,
            sign_hiding: false,
            qp_delta_depth: None,
            deblock: true,
            wavefronts: false,
            max_th_depth_intra: 0,
            max_th_depth_inter: 0,
        };
        let vps = params::vps(&seq);
        let sps = params::sps(&seq);
        let pps = params::pps(&seq);
        let extra = params::hvcc(&seq, &vps, &sps, &pps);
        let whole = Seq {
            crop: (0, 0),
            reorder: 0,
            ..seq
        };
        let mut mirror_sets = Vec::new();
        for nal in [&vps, &params::sps(&whole), &pps] {
            bitw::frame(&mut mirror_sets, nal, 0);
        }
        let mut mirror_params = CodecParams::video(CodecId::Hevc, coded_w, coded_h);
        mirror_params.nal_length_size = 0;
        let mirror = HevcDecoder::open_with_threads(&mirror_params, 1)?;
        Ok(Self {
            width: params.width,
            height: params.height,
            seq,
            length_size,
            vps,
            sps,
            pps,
            extra,
            mirror,
            mirror_sets,
            cancel: Arc::new(AtomicBool::new(false)),
            drained: false,
            threads: std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(MAX_THREADS),
            rate: Rate::new(
                params.bitrate,
                params.constant_rate,
                (params.width, params.height),
                30.0,
            ),
            anchor: None,
            held: None,
            next_poc: 0,
            keyframe_ms: KEYFRAME_MS,
            gop_ticks: 0,
            gop_timescale: 0,
            #[cfg(test)]
            recons: Vec::new(),
        })
    }

    /// The longest time from one IDR picture to the next. Zero codes no
    /// IDR picture for time alone.
    pub fn set_keyframe_interval(&mut self, milliseconds: u32) {
        self.keyframe_ms = milliseconds;
    }

    /// Analyse each picture on up to `threads` threads (at least one).
    /// The stream is the same for any number.
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads.clamp(1, MAX_THREADS);
    }

    /// Code every picture at this QP (0 to 51, B pictures two above),
    /// rate control off.
    pub fn set_qp(&mut self, qp: i32) {
        self.rate.fix(qp);
    }

    /// The QP of the next picture of type `kind`, shown as long as `frame`.
    fn plan(&mut self, kind: SliceType, frame: &Held) -> i32 {
        let seconds = frame.duration as f64 / f64::from(frame.timescale.max(1));
        let group = if self.keyframe_ms == 0 || seconds <= 0.0 {
            600.0
        } else {
            f64::from(self.keyframe_ms) / 1000.0 / seconds
        };
        self.rate.qp(kind, seconds, group)
    }

    /// Tell rate control what a picture cost.
    fn spent(&mut self, kind: SliceType, qp: i32, unit: &[u8], frame: &Held) {
        let seconds = frame.duration as f64 / f64::from(frame.timescale.max(1));
        self.rate.record(kind, qp, unit.len() * 8, seconds);
    }

    fn hold(&self, input: &VideoInput, duration: i64) -> Held {
        let picture = &input.picture;
        let (w, h) = (self.width as usize, self.height as usize);
        let (cw, ch) = (self.seq.width as usize, self.seq.height as usize);
        Held {
            planes: Planes {
                y: pad_plane(picture.y(), (w, h), (cw, ch)),
                u: pad_plane(picture.u(), (w / 2, h / 2), (cw / 2, ch / 2)),
                v: pad_plane(picture.v(), (w / 2, h / 2), (cw / 2, ch / 2)),
                w: cw,
                h: ch,
            },
            pts: input.pts,
            duration,
            timescale: input.timescale,
        }
    }

    fn group_due(&self, timescale: u32) -> bool {
        if self.keyframe_ms == 0 || self.gop_timescale == 0 {
            return false;
        }
        let ticks =
            i128::from(self.gop_ticks) * i128::from(timescale) / i128::from(self.gop_timescale);
        ticks * 1000 >= i128::from(self.keyframe_ms) * i128::from(timescale)
    }

    fn count(&mut self, duration: i64, timescale: u32, idr: bool) {
        if idr || self.gop_timescale == 0 {
            self.gop_ticks = 0;
            self.gop_timescale = timescale;
        } else if self.gop_timescale != timescale {
            let scaled =
                i128::from(self.gop_ticks) * i128::from(timescale) / i128::from(self.gop_timescale);
            self.gop_ticks = i64::try_from(scaled).unwrap_or(i64::MAX);
            self.gop_timescale = timescale;
        }
        self.gop_ticks = self.gop_ticks.saturating_add(duration.max(0));
    }

    /// Code one picture and return its access unit and the picture
    /// decoders show.
    fn code(
        &mut self,
        planes: &Planes,
        header: SliceHeader,
        refs: [Vec<RefPic>; 2],
    ) -> Result<(Vec<u8>, Planes), CodecError> {
        let slice = SliceInfo {
            intra_only: header.kind == SliceType::I,
            b: header.kind == SliceType::B,
            max_merge: header.max_merge,
            refs: [refs[0].len() as u32, refs[1].len() as u32],
            log2_min_cb: self.seq.log2_min_cb,
            sign_hiding: self.seq.sign_hiding,
        };
        let mut picture = Picture::new(
            planes,
            slice,
            header.qp,
            refs,
            header.poc as i32,
            self.seq.log2_ctb,
        );
        let ctbs = picture.analyze(self.threads);
        let mut header = header;
        let mut decided = Vec::new();
        if self.seq.sao {
            let lambda = picture.lambda;
            decided = sao::decide(
                planes,
                &picture.recon,
                self.seq.log2_ctb,
                (lambda, lambda),
                self.threads,
            );
            header.sao = (
                decided.iter().any(|p| p.uses(true)),
                decided.iter().any(|p| p.uses(false)),
            );
        }
        let data = picture.write(&ctbs, &decided, header.sao);
        let mut rbsp = params::slice_header(&self.seq, &header, &[]);
        rbsp.extend_from_slice(&data);
        let mut unit = Vec::new();
        // An Annex B stream carries the parameter sets before each IDR
        // picture. A length-prefixed one has them in the `hvcC` record
        // alone: under `hvc1` its parameter set arrays are marked complete,
        // which says the samples hold none.
        if header.nal_type == IDR_W_RADL && self.length_size == 0 {
            for nal in [&self.vps, &self.sps, &self.pps] {
                bitw::frame(&mut unit, nal, self.length_size);
            }
        }
        let nal = bitw::nal_unit(header.nal_type, &rbsp);
        bitw::frame(&mut unit, &nal, self.length_size);
        let shown = self.shown(header.nal_type == IDR_W_RADL, &nal)?;
        Ok((unit, shown))
    }

    /// Decode a coded picture in the mirror and return it, uncropped.
    fn shown(&mut self, idr: bool, nal: &[u8]) -> Result<Planes, CodecError> {
        let mut data = Vec::new();
        if idr {
            data.extend_from_slice(&self.mirror_sets);
        }
        bitw::frame(&mut data, nal, 0);
        let mut out = self.mirror.push(&Packet::video(data, 0, 1, 1, idr))?;
        let (w, h) = (self.seq.width as usize, self.seq.height as usize);
        let picture = match out.pop() {
            Some(o) if out.is_empty() && o.picture.y().len() == w * h => o.picture,
            _ => {
                return Err(CodecError::Malformed {
                    at_bit: 0,
                    what: "reference picture",
                });
            }
        };
        Ok(Planes {
            y: picture.y().to_vec(),
            u: picture.u().to_vec(),
            v: picture.v().to_vec(),
            w,
            h,
        })
    }

    fn encode_idr(&mut self, frame: Held) -> Result<Packet, CodecError> {
        self.next_poc = 1;
        let qp = self.plan(SliceType::I, &frame);
        let header = SliceHeader {
            nal_type: IDR_W_RADL,
            kind: SliceType::I,
            poc: 0,
            negative: Vec::new(),
            positive: Vec::new(),
            refs: (0, 0),
            sao: (false, false),
            max_merge: 5,
            qp,
        };
        let (unit, recon) = self.code(&frame.planes, header, [Vec::new(), Vec::new()])?;
        self.spent(SliceType::I, qp, &unit, &frame);
        self.keep(&recon);
        self.anchor = Some(RefPic {
            planes: Arc::new(recon),
            poc: 0,
        });
        Ok(Packet::video(
            unit,
            frame.pts,
            frame.duration,
            frame.timescale,
            true,
        ))
    }

    fn encode_p(&mut self, frame: Held, poc: i32) -> Result<Packet, CodecError> {
        let anchor = self.anchor.clone().ok_or(CodecError::InvalidApi {
            what: "reference picture",
        })?;
        let qp = self.plan(SliceType::P, &frame);
        let header = SliceHeader {
            nal_type: TRAIL_R,
            kind: SliceType::P,
            poc: poc as u32,
            negative: vec![((poc - anchor.poc) as u32, true)],
            positive: Vec::new(),
            refs: (1, 0),
            sao: (false, false),
            max_merge: 5,
            qp,
        };
        let (unit, recon) = self.code(&frame.planes, header, [vec![anchor], Vec::new()])?;
        self.spent(SliceType::P, qp, &unit, &frame);
        self.keep(&recon);
        self.anchor = Some(RefPic {
            planes: Arc::new(recon),
            poc,
        });
        Ok(Packet::video(
            unit,
            frame.pts,
            frame.duration,
            frame.timescale,
            false,
        ))
    }

    fn encode_b(
        &mut self,
        frame: Held,
        poc: i32,
        past: RefPic,
        future: RefPic,
    ) -> Result<Packet, CodecError> {
        let qp = self.plan(SliceType::B, &frame);
        let header = SliceHeader {
            nal_type: TRAIL_N,
            kind: SliceType::B,
            poc: poc as u32,
            negative: vec![((poc - past.poc) as u32, true)],
            positive: vec![((future.poc - poc) as u32, true)],
            refs: (1, 1),
            sao: (false, false),
            max_merge: 5,
            qp,
        };
        let (unit, recon) = self.code(&frame.planes, header, [vec![past], vec![future]])?;
        self.spent(SliceType::B, qp, &unit, &frame);
        self.keep(&recon);
        Ok(Packet::video(
            unit,
            frame.pts,
            frame.duration,
            frame.timescale,
            false,
        ))
    }

    #[cfg(test)]
    fn keep(&mut self, recon: &Planes) {
        self.recons.push(recon.clone());
    }

    #[cfg(not(test))]
    fn keep(&mut self, _recon: &Planes) {}
}

impl VideoEncoder for HevcEncoder {
    fn codec(&self) -> CodecId {
        CodecId::Hevc
    }

    fn push(&mut self, input: &VideoInput) -> Result<Vec<Packet>, CodecError> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(CodecError::Cancelled);
        }
        if input.picture.width() != self.width || input.picture.height() != self.height {
            return Err(CodecError::InvalidApi {
                what: "picture size",
            });
        }
        if input.timescale == 0 {
            return Err(CodecError::InvalidApi { what: "timescale" });
        }
        self.drained = false;
        let duration = if input.duration <= 0 {
            1
        } else {
            input.duration
        };
        let arrival = self.hold(input, duration);
        let key = input.force_keyframe || self.anchor.is_none() || self.group_due(input.timescale);
        self.count(duration, input.timescale, key);
        if key {
            let mut packets = Vec::new();
            if let Some(held) = self.held.take() {
                let poc = self.next_poc;
                packets.push(self.encode_p(held, poc)?);
            }
            packets.push(self.encode_idr(arrival)?);
            return Ok(packets);
        }
        let Some(held) = self.held.take() else {
            self.held = Some(arrival);
            return Ok(Vec::new());
        };
        let past = self.anchor.clone().ok_or(CodecError::InvalidApi {
            what: "reference picture",
        })?;
        let b_poc = self.next_poc;
        let p_poc = b_poc + 1;
        self.next_poc = p_poc + 1;
        let p = self.encode_p(arrival, p_poc)?;
        let future = self.anchor.clone().ok_or(CodecError::InvalidApi {
            what: "reference picture",
        })?;
        let b = self.encode_b(held, b_poc, past, future)?;
        Ok(vec![p, b])
    }

    fn drain(&mut self) -> Result<Vec<Packet>, CodecError> {
        if self.drained {
            return Ok(Vec::new());
        }
        self.drained = true;
        if let Some(held) = self.held.take() {
            let poc = self.next_poc;
            self.next_poc += 1;
            return Ok(vec![self.encode_p(held, poc)?]);
        }
        Ok(Vec::new())
    }

    fn reset(&mut self) {
        self.drained = false;
        self.anchor = None;
        self.held = None;
        self.next_poc = 0;
        self.gop_ticks = 0;
        self.gop_timescale = 0;
        self.mirror.reset();
        self.rate.reset();
        self.cancel.store(false, Ordering::Relaxed);
    }

    fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    fn extradata(&self) -> &[u8] {
        &self.extra
    }
}

/// `src` at `size`, copied into a `coded` plane with its last column and
/// row repeated into the padding.
fn pad_plane(src: &[u8], size: (usize, usize), coded: (usize, usize)) -> Vec<u8> {
    let ((w, h), (cw, ch)) = (size, coded);
    if (w, h) == (cw, ch) {
        return src.to_vec();
    }
    let mut out = Vec::with_capacity(cw * ch);
    for row in src.chunks_exact(w).take(h) {
        out.extend_from_slice(row);
        let last = row.last().copied().unwrap_or(128);
        out.resize(out.len() + (cw - w), last);
    }
    let last_row = out.len().saturating_sub(cw);
    while out.len() < cw * ch {
        out.extend_from_within(last_row..last_row + cw);
    }
    out
}

#[cfg(test)]
mod tests;
