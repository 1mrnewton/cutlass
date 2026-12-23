//! How much memory the frames of a stream may hold at once.
//!
//! Counting frames is not enough: a frame may be 64 samples or 35 million,
//! of one to six bytes each, and a few bytes in the stream make another.

/// The most sample bytes one unit may show in more than one frame. A unit
/// is meant to show one, or one for each spatial layer (7.5), but
/// `show_existing_frame` shows another in three bytes.
pub(super) const UNIT_BYTES: u64 = 256 << 20;

/// What a shown frame counts for at least: its headers and its records
/// take memory whatever its size.
const SHOWN_LEAST: u64 = 64 << 10;

/// The bytes of the samples of a `w` x `h` picture.
pub(super) fn picture_bytes(w: u32, h: u32, bit_depth: u32, sub_x: bool, sub_y: bool) -> u64 {
    let sample = if bit_depth > 8 { 2 } else { 1 };
    // The samples of all planes for every two of luma.
    let per_two = 2 + (4 >> (u32::from(sub_x) + u32::from(sub_y)));
    u64::from(w) * u64::from(h) * per_two * sample / 2
}

/// What a shown frame with `t35` bytes of messages counts for in its unit.
pub(super) fn shown_cost(picture: u64, t35: usize) -> u64 {
    picture.saturating_add(t35 as u64).max(SHOWN_LEAST)
}

#[cfg(test)]
mod tests {
    use super::super::super::obu::{
        FrameHeader, HeaderContext, OBU_FRAME, RefHeaderState, SequenceHeader, parse_frame_header,
        parse_sequence_header, split_obus,
    };
    use super::super::Av1Core;
    use super::{SHOWN_LEAST, picture_bytes, shown_cost};
    use crate::enc::bitwriter::write_obu;
    use crate::enc::obu_write::write_frame_header;

    /// A shown 64x64 key frame of the fixtures: its unit, its sequence
    /// header, its frame header and its tile group.
    fn key_frame() -> (Vec<u8>, SequenceHeader, FrameHeader, Vec<u8>) {
        let unit = include_bytes!("../../../fixtures/warp_0.obu").to_vec();
        let mut seq = SequenceHeader::default();
        for obu in split_obus(&unit).expect("unit") {
            if obu.obu_type == 1 {
                seq = parse_sequence_header(obu.payload).expect("sequence header");
                seq.choose_operating_point(0).expect("operating point");
            } else if obu.obu_type == OBU_FRAME {
                let refs: [RefHeaderState; 8] = Default::default();
                let ctx = HeaderContext {
                    seq: &seq,
                    refs: &refs,
                    temporal_id: 0,
                    spatial_id: 0,
                };
                let hdr = parse_frame_header(obu.payload, &ctx).expect("frame header");
                let tiles = obu.payload[hdr.header_bytes..].to_vec();
                return (unit, seq, hdr, tiles);
            }
        }
        panic!("no frame");
    }

    #[test]
    fn a_unit_of_hidden_frames_reuses_their_pictures() {
        let (mut unit, seq, mut hdr, tiles) = key_frame();
        hdr.show_frame = false;
        hdr.showable_frame = true;
        hdr.refresh_frame_flags = 1;
        let refs: [RefHeaderState; 8] = Default::default();
        let ctx = HeaderContext {
            seq: &seq,
            refs: &refs,
            temporal_id: 0,
            spatial_id: 0,
        };
        let mut frame = write_frame_header(&hdr, &ctx, &Default::default());
        frame.extend(&tiles);
        for _ in 0..40 {
            write_obu(&mut unit, OBU_FRAME, 0, 0, false, &frame);
        }
        let mut core = Av1Core::new();
        core.threads = 1;
        let shown = core.decode(&unit).expect("unit");
        assert_eq!(shown.len(), 1);
        assert!(core.slots[0].is_some());
        // Each hidden frame replaces the last, whose picture nothing else
        // holds.
        let held = core.outstanding.len();
        assert!(held <= 1, "{held} pictures held");
    }

    #[test]
    fn a_picture_counts_the_samples_of_all_its_planes() {
        assert_eq!(picture_bytes(64, 32, 8, true, true), 64 * 32 * 3 / 2);
        assert_eq!(picture_bytes(64, 32, 10, true, false), 64 * 32 * 4);
        assert_eq!(picture_bytes(64, 32, 12, false, false), 64 * 32 * 6);
        assert_eq!(picture_bytes(65536, 65536, 12, false, false), 6 << 32);
    }

    #[test]
    fn a_shown_frame_counts_its_messages_and_never_nothing() {
        assert_eq!(shown_cost(0, 0), SHOWN_LEAST);
        assert_eq!(shown_cost(1 << 20, 1 << 10), (1 << 20) + (1 << 10));
    }
}
