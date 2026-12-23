//! How much memory the frames of a stream may hold at once.
//!
//! Counting frames is not enough: a frame may be 64 samples or 35 million,
//! of one to six bytes each, and a few bytes in the stream make another.
//! So past the counts that keep the threads busy, frames are held back by
//! their bytes. The limits hold back no frame of a film in 4K.

/// The most the frames decoding at once may take (see [`frame_cost`]),
/// unless one alone takes more: seven 8K frames of an 8-bit film or five
/// of a 10-bit one. On 18 threads fewer make such films slower, and more
/// do not make them faster.
pub(super) const IN_FLIGHT_BYTES: u64 = 2560 << 20;

/// The most the shells lent to threads decoding tiles may take (see
/// [`shells`]): one for each of 18 threads at 4K.
const SHELL_BYTES: u64 = 1024 << 20;

/// The most sample bytes of the shown frames kept back for a later call
/// (see [`super::Av1Core::decode_delayed`]): ten 8K frames of an 8-bit film.
pub(super) const DELAYED_BYTES: u64 = 512 << 20;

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

/// About what decoding a `w` x `h` frame whose picture has `picture` bytes
/// takes: its mode info on the threads that parse, reconstruct and filter
/// it (6 bytes a luma sample), and three times its samples, for the
/// picture, its rows before the filters and its coefficients. Measured on
/// 8K frames at 8 threads: 350 MB each in 8-bit 4:2:0, 800 MB in 12-bit
/// 4:4:4.
pub(super) fn frame_cost(picture: u64, w: u32, h: u32) -> u64 {
    6 * u64::from(w) * u64::from(h) + 3 * picture
}

/// The most shells of a `w` x `h` frame whose picture has `picture` bytes
/// to lend at once: each keeps a picture and the mode info of its tiles
/// (2 bytes a luma sample).
pub(super) fn shells(picture: u64, w: u32, h: u32) -> usize {
    let one = 2 * u64::from(w) * u64::from(h) + picture;
    usize::try_from(SHELL_BYTES / one.max(1)).unwrap_or(usize::MAX)
}

/// Whether a frame that takes `cost` may decode beside those that take
/// `others`.
pub(super) fn has_room(others: impl Iterator<Item = u64>, cost: u64) -> bool {
    let others: u64 = others.sum();
    others == 0 || others + cost <= IN_FLIGHT_BYTES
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
    use super::super::{Av1Core, FrameJob, lock, malformed};
    use super::{
        DELAYED_BYTES, IN_FLIGHT_BYTES, SHOWN_LEAST, frame_cost, has_room, picture_bytes, shells,
        shown_cost,
    };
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

    /// How many frames of a size may decode at once by their cost.
    fn at_once(picture: u64, w: u32, h: u32) -> usize {
        let cost = frame_cost(picture, w, h);
        (0..100)
            .take_while(|&n| has_room(std::iter::repeat_n(cost, n), cost))
            .count()
    }

    #[test]
    fn large_frames_are_held_back_by_their_bytes_and_4k_films_are_not() {
        let film = picture_bytes(3840, 2160, 10, true, true);
        assert!(at_once(film, 3840, 2160) >= super::super::MAX_IN_FLIGHT);
        assert!(shells(film, 3840, 2160) >= 17);
        assert!(DELAYED_BYTES / film >= 18);
        let deep = picture_bytes(7680, 4320, 12, false, false);
        assert_eq!(at_once(deep, 7680, 4320), 3);
        assert_eq!(shells(deep, 7680, 4320), 4);
        // One frame always decodes, whatever it takes.
        assert!(has_room([].into_iter(), 2 * IN_FLIGHT_BYTES));
        assert!(!has_room([1].into_iter(), IN_FLIGHT_BYTES));
    }

    #[test]
    fn a_frame_waits_for_room_among_the_bytes_in_flight() {
        let mut core = Av1Core::new();
        core.threads = 8;
        let job = FrameJob::running();
        lock(&job.state).ended = Some(core.ended.clone());
        core.in_flight.push((job.clone(), 3, IN_FLIGHT_BYTES));
        std::thread::scope(|s| {
            let ends = s.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(50));
                job.finish(Err(malformed("test")));
            });
            core.limit_in_flight(3, 1);
            assert!(job.is_done(), "started with no room");
            ends.join().expect("thread");
        });
        assert!(core.in_flight.is_empty());
    }

    #[test]
    fn large_shown_frames_are_not_kept_back() {
        let (unit, ..) = key_frame();
        let mut core = Av1Core::new();
        core.threads = 8;
        core.decode_checked(&unit, 0, false).expect("unit");
        let picture = core.queue[0].job.wait();
        // As if the frame were still decoding and past the bytes that may
        // wait: it comes out though the delay would keep it.
        let job = FrameJob::running();
        core.queue[0].job = job.clone();
        assert!(core.take_outputs(8).expect("none").is_empty());
        core.queue[0].bytes = DELAYED_BYTES + 1;
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(50));
                job.finish(picture);
            });
            assert_eq!(core.take_outputs(8).expect("frame").len(), 1);
        });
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
