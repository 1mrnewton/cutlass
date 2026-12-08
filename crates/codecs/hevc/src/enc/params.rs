//! Parameter sets (clauses 7.3.2.1 to 7.3.2.3), the slice segment header
//! (clause 7.3.6.1), the `hvcC` record (ISO/IEC 14496-15 clause 8.3.3)
//! and the level of Table A.8, for the Main profile streams this encoder
//! writes.

use super::bitw::{BitWriter, nal_unit};

pub const VPS: u8 = 32;
pub const SPS: u8 = 33;
pub const PPS: u8 = 34;
pub const IDR_W_RADL: u8 = 19;
pub const TRAIL_R: u8 = 1;
pub const TRAIL_N: u8 = 0;

/// Bits of `slice_pic_order_cnt_lsb`.
pub const POC_BITS: u32 = 8;

/// The colour description for the VUI, as ISO/IEC 23091-2 code points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Signal {
    /// `None` when the caller named no range.
    pub full_range: Option<bool>,
    pub primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
}

impl Signal {
    pub const UNSPECIFIED: u8 = 2;

    fn described(self) -> bool {
        self.primaries != Self::UNSPECIFIED
            || self.transfer != Self::UNSPECIFIED
            || self.matrix != Self::UNSPECIFIED
    }
}

/// What the sequence and picture parameter sets say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seq {
    /// Coded size: whole minimum coding blocks.
    pub width: u32,
    pub height: u32,
    /// Luma samples cut from the right and bottom by the conformance window
    /// (even).
    pub crop: (u32, u32),
    pub level_idc: u8,
    pub signal: Signal,
    /// `sps_max_dec_pic_buffering_minus1` and `sps_max_num_reorder_pics`.
    pub dpb_minus1: u32,
    pub reorder: u32,
    pub log2_ctb: u32,
    pub log2_min_cb: u32,
    pub sao: bool,
    pub amp: bool,
    pub sign_hiding: bool,
    /// `diff_cu_qp_delta_depth` when `cu_qp_delta_enabled_flag` is set.
    pub qp_delta_depth: Option<u32>,
    pub deblock: bool,
    pub wavefronts: bool,
    pub max_th_depth_intra: u32,
    pub max_th_depth_inter: u32,
}

impl Seq {
    pub fn ctb_cols(&self) -> u32 {
        self.width.div_ceil(1 << self.log2_ctb)
    }

    pub fn ctb_rows(&self) -> u32 {
        self.height.div_ceil(1 << self.log2_ctb)
    }
}

/// `profile_tier_level(1, 0)`: Main profile, Main tier, progressive frames.
fn profile_tier_level(w: &mut BitWriter, level_idc: u8) {
    w.u(2, 0); // general_profile_space
    w.bit(false); // general_tier_flag
    w.u(5, 1); // general_profile_idc: Main
    // Main streams conform to Main 10 as well (clause A.3.2).
    w.u(32, 0x6000_0000);
    w.bit(true); // general_progressive_source_flag
    w.bit(false); // general_interlaced_source_flag
    w.bit(false); // general_non_packed_constraint_flag
    w.bit(true); // general_frame_only_constraint_flag
    w.u(32, 0); // 43 reserved bits and general_inbld_flag
    w.u(12, 0);
    w.u(8, u32::from(level_idc));
}

pub fn vps(seq: &Seq) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.u(4, 0); // vps_video_parameter_set_id
    w.bit(true); // vps_base_layer_internal_flag
    w.bit(true); // vps_base_layer_available_flag
    w.u(6, 0); // vps_max_layers_minus1
    w.u(3, 0); // vps_max_sub_layers_minus1
    w.bit(true); // vps_temporal_id_nesting_flag
    w.u(16, 0xffff);
    profile_tier_level(&mut w, seq.level_idc);
    w.bit(true); // vps_sub_layer_ordering_info_present_flag
    w.ue(seq.dpb_minus1);
    w.ue(seq.reorder);
    w.ue(0); // vps_max_latency_increase_plus1
    w.u(6, 0); // vps_max_layer_id
    w.ue(0); // vps_num_layer_sets_minus1
    w.bit(false); // vps_timing_info_present_flag
    w.bit(false); // vps_extension_flag
    w.trailing();
    nal_unit(VPS, &w.finish())
}

pub fn sps(seq: &Seq) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.u(4, 0); // sps_video_parameter_set_id
    w.u(3, 0); // sps_max_sub_layers_minus1
    w.bit(true); // sps_temporal_id_nesting_flag
    profile_tier_level(&mut w, seq.level_idc);
    w.ue(0); // sps_seq_parameter_set_id
    w.ue(1); // chroma_format_idc: 4:2:0
    w.ue(seq.width);
    w.ue(seq.height);
    let cropped = seq.crop != (0, 0);
    w.bit(cropped); // conformance_window_flag
    if cropped {
        // In chroma samples (SubWidthC and SubHeightC are 2).
        w.ue(0);
        w.ue(seq.crop.0 / 2);
        w.ue(0);
        w.ue(seq.crop.1 / 2);
    }
    w.ue(0); // bit_depth_luma_minus8
    w.ue(0); // bit_depth_chroma_minus8
    w.ue(POC_BITS - 4); // log2_max_pic_order_cnt_lsb_minus4
    w.bit(true); // sps_sub_layer_ordering_info_present_flag
    w.ue(seq.dpb_minus1);
    w.ue(seq.reorder);
    w.ue(0); // sps_max_latency_increase_plus1
    w.ue(seq.log2_min_cb - 3);
    w.ue(seq.log2_ctb - seq.log2_min_cb);
    w.ue(0); // log2_min_luma_transform_block_size_minus2: 4×4
    w.ue(3); // log2_diff_max_min_luma_transform_block_size: 32×32
    w.ue(seq.max_th_depth_inter);
    w.ue(seq.max_th_depth_intra);
    w.bit(false); // scaling_list_enabled_flag
    w.bit(seq.amp); // amp_enabled_flag
    w.bit(seq.sao); // sample_adaptive_offset_enabled_flag
    w.bit(false); // pcm_enabled_flag
    w.ue(0); // num_short_term_ref_pic_sets: each slice header has its own
    w.bit(false); // long_term_ref_pics_present_flag
    w.bit(false); // sps_temporal_mvp_enabled_flag
    w.bit(true); // strong_intra_smoothing_enabled_flag
    let vui = seq.signal.full_range.is_some() || seq.signal.described();
    w.bit(vui); // vui_parameters_present_flag
    if vui {
        write_vui(&mut w, seq.signal);
    }
    w.bit(false); // sps_extension_present_flag
    w.trailing();
    nal_unit(SPS, &w.finish())
}

/// `vui_parameters()` (clause E.2.1) with the video signal type only.
fn write_vui(w: &mut BitWriter, signal: Signal) {
    w.bit(false); // aspect_ratio_info_present_flag
    w.bit(false); // overscan_info_present_flag
    w.bit(true); // video_signal_type_present_flag
    w.u(3, 5); // video_format: unspecified
    w.bit(signal.full_range == Some(true));
    let described = signal.described();
    w.bit(described); // colour_description_present_flag
    if described {
        w.u(8, u32::from(signal.primaries));
        w.u(8, u32::from(signal.transfer));
        w.u(8, u32::from(signal.matrix));
    }
    w.bit(false); // chroma_loc_info_present_flag
    w.bit(false); // neutral_chroma_indication_flag
    w.bit(false); // field_seq_flag
    w.bit(false); // frame_field_info_present_flag
    w.bit(false); // default_display_window_flag
    w.bit(false); // vui_timing_info_present_flag
    w.bit(false); // bitstream_restriction_flag
}

pub fn pps(seq: &Seq) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.ue(0); // pps_pic_parameter_set_id
    w.ue(0); // pps_seq_parameter_set_id
    w.bit(false); // dependent_slice_segments_enabled_flag
    w.bit(false); // output_flag_present_flag
    w.u(3, 0); // num_extra_slice_header_bits
    w.bit(seq.sign_hiding); // sign_data_hiding_enabled_flag
    w.bit(false); // cabac_init_present_flag
    w.ue(0); // num_ref_idx_l0_default_active_minus1
    w.ue(0); // num_ref_idx_l1_default_active_minus1
    w.se(0); // init_qp_minus26
    w.bit(false); // constrained_intra_pred_flag
    w.bit(false); // transform_skip_enabled_flag
    w.bit(seq.qp_delta_depth.is_some()); // cu_qp_delta_enabled_flag
    if let Some(depth) = seq.qp_delta_depth {
        w.ue(depth);
    }
    w.se(0); // pps_cb_qp_offset
    w.se(0); // pps_cr_qp_offset
    w.bit(false); // pps_slice_chroma_qp_offsets_present_flag
    w.bit(false); // weighted_pred_flag
    w.bit(false); // weighted_bipred_flag
    w.bit(false); // transquant_bypass_enabled_flag
    w.bit(false); // tiles_enabled_flag
    w.bit(seq.wavefronts); // entropy_coding_sync_enabled_flag
    w.bit(false); // pps_loop_filter_across_slices_enabled_flag
    w.bit(!seq.deblock); // deblocking_filter_control_present_flag
    if !seq.deblock {
        w.bit(false); // deblocking_filter_override_enabled_flag
        w.bit(true); // pps_deblocking_filter_disabled_flag
    }
    w.bit(false); // pps_scaling_list_data_present_flag
    w.bit(false); // lists_modification_present_flag
    w.ue(0); // log2_parallel_merge_level_minus2
    w.bit(false); // slice_segment_header_extension_present_flag
    w.bit(false); // pps_extension_present_flag
    w.trailing();
    nal_unit(PPS, &w.finish())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceType {
    B = 0,
    P = 1,
    I = 2,
}

/// One picture's slice segment header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SliceHeader {
    pub nal_type: u8,
    pub kind: SliceType,
    pub poc: u32,
    /// The short-term reference picture set: POC deltas below and above
    /// this picture, nearest first, each with `used_by_curr_pic`.
    pub negative: Vec<(u32, bool)>,
    pub positive: Vec<(u32, bool)>,
    /// Active references in list 0 and list 1.
    pub refs: (u32, u32),
    pub sao: (bool, bool),
    pub max_merge: u32,
    pub qp: i32,
}

/// The slice segment header and its `byte_alignment()`, with the entry
/// points of `substreams` (sizes in coded bytes, emulation prevention
/// included), one per CTB row past the first when wavefronts are on.
pub fn slice_header(seq: &Seq, header: &SliceHeader, substreams: &[usize]) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.bit(true); // first_slice_segment_in_pic_flag
    let irap = (16..=23).contains(&header.nal_type);
    if irap {
        w.bit(false); // no_output_of_prior_pics_flag
    }
    w.ue(0); // slice_pic_parameter_set_id
    w.ue(header.kind as u32);
    if header.nal_type != IDR_W_RADL {
        w.u(POC_BITS, header.poc & ((1 << POC_BITS) - 1));
        w.bit(false); // short_term_ref_pic_set_sps_flag
        // st_ref_pic_set(num_short_term_ref_pic_sets): no prediction.
        w.ue(header.negative.len() as u32);
        w.ue(header.positive.len() as u32);
        let mut last = 0;
        for &(delta, used) in &header.negative {
            w.ue(delta - last - 1);
            w.bit(used);
            last = delta;
        }
        last = 0;
        for &(delta, used) in &header.positive {
            w.ue(delta - last - 1);
            w.bit(used);
            last = delta;
        }
    }
    if seq.sao {
        w.bit(header.sao.0);
        w.bit(header.sao.1);
    }
    if header.kind != SliceType::I {
        let default = header.refs.0 == 1 && (header.kind == SliceType::P || header.refs.1 == 1);
        w.bit(!default); // num_ref_idx_active_override_flag
        if !default {
            w.ue(header.refs.0 - 1);
            if header.kind == SliceType::B {
                w.ue(header.refs.1 - 1);
            }
        }
        if header.kind == SliceType::B {
            w.bit(false); // mvd_l1_zero_flag
        }
        w.ue(5 - header.max_merge);
    }
    w.se(header.qp - 26); // slice_qp_delta
    if seq.wavefronts {
        let offsets = substreams.len().saturating_sub(1);
        w.ue(offsets as u32);
        if offsets > 0 {
            let largest = substreams[..offsets]
                .iter()
                .copied()
                .max()
                .unwrap_or(1)
                .max(1);
            let bits = usize::BITS - (largest - 1).leading_zeros();
            let bits = bits.max(1);
            w.ue(bits - 1);
            for &size in &substreams[..offsets] {
                w.u(bits, (size - 1) as u32);
            }
        }
    }
    // byte_alignment(): a one, then zeros.
    w.trailing();
    w.finish()
}

/// `HEVCDecoderConfigurationRecord` with one VPS, SPS and PPS.
pub fn hvcc(seq: &Seq, vps: &[u8], sps: &[u8], pps: &[u8]) -> Vec<u8> {
    let mut out = vec![1u8]; // configurationVersion
    out.push(1); // profile space 0, tier 0, profile 1
    out.extend_from_slice(&0x6000_0000u32.to_be_bytes());
    // Progressive, frame only, then 44 zero bits.
    out.extend_from_slice(&[0x90, 0, 0, 0, 0, 0]);
    out.push(seq.level_idc);
    out.extend_from_slice(&[0xf0, 0x00]); // min_spatial_segmentation_idc 0
    // parallelismType: 3 for wavefronts, 0 unknown.
    out.push(0xfc | if seq.wavefronts { 3 } else { 0 });
    out.push(0xfc | 1); // chromaFormat 4:2:0
    out.push(0xf8); // bitDepthLumaMinus8
    out.push(0xf8); // bitDepthChromaMinus8
    out.extend_from_slice(&[0, 0]); // avgFrameRate
    // constantFrameRate 0, numTemporalLayers 1, temporalIdNested 1,
    // lengthSizeMinusOne 3.
    out.push(0b00_001_1_11);
    out.push(3);
    for (kind, nal) in [(VPS, vps), (SPS, sps), (PPS, pps)] {
        out.push(0x80 | kind);
        out.extend_from_slice(&1u16.to_be_bytes());
        out.extend_from_slice(&(nal.len() as u16).to_be_bytes());
        out.extend_from_slice(nal);
    }
    out
}

/// One row of Table A.8 (Main tier): `MaxLumaPs`, `MaxLumaSr` and
/// `MaxBR` in 1000 bit/s.
struct Level {
    idc: u8,
    max_ps: u64,
    max_sr: u64,
    max_br: u64,
}

const LEVELS: [Level; 13] = [
    level(30, 36_864, 552_960, 128),
    level(60, 122_880, 3_686_400, 1_500),
    level(63, 245_760, 7_372_800, 3_000),
    level(90, 552_960, 16_588_800, 6_000),
    level(93, 983_040, 33_177_600, 10_000),
    level(120, 2_228_224, 66_846_720, 12_000),
    level(123, 2_228_224, 133_693_440, 20_000),
    level(150, 8_912_896, 267_386_880, 25_000),
    level(153, 8_912_896, 534_773_760, 40_000),
    level(156, 8_912_896, 1_069_547_520, 60_000),
    level(180, 35_651_584, 1_069_547_520, 60_000),
    level(183, 35_651_584, 2_139_095_040, 120_000),
    level(186, 35_651_584, 4_278_190_080, 240_000),
];

const fn level(idc: u8, max_ps: u64, max_sr: u64, max_br: u64) -> Level {
    Level {
        idc,
        max_ps,
        max_sr,
        max_br,
    }
}

/// The lowest level whose picture size, edges (clause A.4.1: at most
/// `sqrt(MaxLumaPs * 8)`), sample rate and bitrate hold the stream.
/// `rate` is frames per second as a fraction; `bitrate` in bit/s, 0 when
/// none is set.
pub fn level_for(width: u32, height: u32, rate: (u64, u64), bitrate: u32) -> u8 {
    let ps = u64::from(width) * u64::from(height);
    let edge = u64::from(width.max(height));
    let sr = ps.saturating_mul(rate.0) / rate.1.max(1);
    for l in &LEVELS {
        if ps <= l.max_ps
            && edge * edge <= l.max_ps * 8
            && sr <= l.max_sr
            && u64::from(bitrate) <= l.max_br * 1000
        {
            return l.idc;
        }
    }
    186
}

#[cfg(test)]
mod tests {
    use super::{
        Seq, Signal, SliceHeader, SliceType, hvcc, level_for, pps, slice_header, sps, vps,
    };
    use crate::ps::{parse_pps, parse_sps};

    pub fn seq() -> Seq {
        Seq {
            width: 1928,
            height: 1088,
            crop: (8, 8),
            level_idc: 123,
            signal: Signal {
                full_range: Some(false),
                primaries: 1,
                transfer: 1,
                matrix: 1,
            },
            dpb_minus1: 2,
            reorder: 1,
            log2_ctb: 6,
            log2_min_cb: 3,
            sao: true,
            amp: false,
            sign_hiding: true,
            qp_delta_depth: Some(1),
            deblock: true,
            wavefronts: true,
            max_th_depth_intra: 1,
            max_th_depth_inter: 0,
        }
    }

    #[test]
    fn the_decoder_reads_the_parameter_sets() {
        let seq = seq();
        let sps_nal = crate::nal::parse(&sps(&seq)).unwrap();
        assert_eq!(sps_nal.kind, 33);
        let parsed = parse_sps(&sps_nal.rbsp).unwrap();
        assert_eq!((parsed.width, parsed.height), (1928, 1088));
        assert_eq!(parsed.log2_ctb, 6);
        assert_eq!(parsed.log2_min_cb, 3);
        assert!(parsed.sao);
        let pps_nal = crate::nal::parse(&pps(&seq)).unwrap();
        let parsed = parse_pps(&pps_nal.rbsp).unwrap();
        assert!(parsed.sign_data_hiding);
        assert!(parsed.cu_qp_delta);
        let vps_nal = crate::nal::parse(&vps(&seq)).unwrap();
        assert_eq!(vps_nal.kind, 32);
    }

    #[test]
    fn hvcc_holds_three_arrays() {
        let seq = seq();
        let (v, s, p) = (vps(&seq), sps(&seq), pps(&seq));
        let record = hvcc(&seq, &v, &s, &p);
        assert!(crate::nal::is_hvcc(&record));
        let (size, nals) = crate::nal::hvcc(&record).unwrap();
        assert_eq!(size, 4);
        let kinds: Vec<u8> = nals.iter().map(|n| n.kind).collect();
        assert_eq!(kinds, [32, 33, 34]);
        assert_eq!(record[12], 123);
    }

    #[test]
    fn slice_header_ends_aligned() {
        let seq = seq();
        let header = SliceHeader {
            nal_type: 1,
            kind: SliceType::B,
            poc: 3,
            negative: vec![(1, true)],
            positive: vec![(1, true)],
            refs: (1, 1),
            sao: (true, true),
            max_merge: 5,
            qp: 30,
        };
        let bytes = slice_header(&seq, &header, &[100, 2000, 7]);
        assert!(bytes.last().is_some_and(|&b| b != 0));
    }

    #[test]
    fn levels_follow_table_a8() {
        assert_eq!(level_for(1920, 1080, (30, 1), 0), 120);
        assert_eq!(level_for(1920, 1080, (60, 1), 0), 123);
        assert_eq!(level_for(3840, 2160, (30, 1), 0), 150);
        assert_eq!(level_for(1280, 720, (30, 1), 0), 93);
        assert_eq!(level_for(1920, 1080, (30, 1), 15_000_000), 123);
        assert_eq!(level_for(64, 48, (30, 1), 0), 30);
        // 8192 wide is past level 5's edge of 8444 only by area: level 6.
        assert_eq!(level_for(8192, 4320, (30, 1), 0), 180);
    }
}
