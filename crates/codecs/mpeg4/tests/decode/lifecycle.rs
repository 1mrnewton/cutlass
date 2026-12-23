//! Small fixtures through the decoder's whole life: display order and
//! times, drain, reset, damaged and hostile packets, and headers out of
//! band.
//!
//! Fixtures (`tests/fixtures`), FFmpeg 8.1.1 `mpeg4` encodes of
//! `testsrc2`, 10 pictures at 25 Hz, all with `-flags +bitexact`:
//!
//! - `asp.m4v`: 48x32, `-flags +mv4+qpel -bf 2 -mpeg_quant 1 -q:v 4
//!   -g 10`. Advanced Simple: B-VOPs, quarter samples, four vectors, the
//!   MPEG quantiser.
//! - `partitioned.m4v`: 48x32, `-data_partitioning 1 -ps 60 -q:v 6 -g 5`.
//!   Simple: video packets, data partitioning, I-VOPs at 0 and 5.
//! - `interlaced.m4v`: 48x64, `-flags +ildct+ilme -top 1 -bf 1 -q:v 4
//!   -g 10`. Field DCT, field prediction, B-VOPs.
//! - `packets.m4v`: 48x32, 3 pictures, `-ps 40 -q:v 4 -g 10 -bf 0`.
//!   Simple: video packets without data partitioning.
//!
//! - `iedge.m4v`: an FFmpeg 6.1.1 encode, 48x64, 5 pictures of
//!   `testsrc2` scrolled by `scroll=h=0.1:v=0.13`, `-flags
//!   +ildct+ilme+bitexact -bf 1 -me_range 64 -q:v 6`, with user data
//!   `Lavc56.60.100` put before the first VOP. Field predictions past the
//!   edge then decode with FFmpeg's `FF_BUG_IEDGE`.
//!
//! Each `.yuv` is FFmpeg's decode of its stream with `-threads 1
//! -cpuflags 0 -flags +bitexact -idct simple -fps_mode passthrough
//! -noautoscale -f rawvideo -pix_fmt yuv420p`.

use cutlass_decode::{CodecError, CodecId, CodecParams, Decoder, SideData};
use cutlass_mpeg4::EngineDecoder;

use crate::common::{Picture, decode_all, fixture, packet, pictures, split};

const FRAME: usize = 48 * 32 * 3 / 2;

fn open() -> EngineDecoder {
    EngineDecoder::open(&CodecParams::video(CodecId::Mpeg4, 0, 0)).expect("open")
}

fn joined(pictures: &[Picture]) -> Vec<u8> {
    pictures.iter().flat_map(|p| p.3.iter().copied()).collect()
}

/// `vop_coding_type` of each packet's VOP.
fn coding_types(packets: &[Vec<u8>]) -> Vec<u8> {
    packets
        .iter()
        .map(|p| {
            let at = p
                .windows(4)
                .position(|w| w == [0, 0, 1, 0xB6])
                .expect("a VOP");
            p[at + 4] >> 6
        })
        .collect()
}

/// Display indices of packets in decode order: each reference shows after
/// the B-VOPs that follow it.
fn display_order(types: &[u8]) -> Vec<i64> {
    let mut out = vec![0; types.len()];
    let mut last_ref = -1i64;
    let mut i = 0;
    while i < types.len() {
        let bs = types[i + 1..].iter().take_while(|&&t| t == 2).count();
        out[i] = last_ref + bs as i64 + 1;
        for b in 0..bs {
            out[i + 1 + b] = last_ref + 1 + b as i64;
        }
        last_ref = out[i];
        i += bs + 1;
    }
    out
}

#[test]
fn a_field_distance_at_the_end_of_its_range_decodes() {
    // 16x16 interlaced, 65535 ticks a second: I, field P, a B-VOP one tick
    // later that sets the frame period, a P-VOP after a GOV time code of
    // 31:63:63, then a direct B-VOP whose field distance no longer fits.
    let packets: [&[u8]; 5] = [
        &[
            0x00, 0x00, 0x01, 0x20, 0x00, 0x84, 0x7f, 0xff, 0xe8, 0x04, 0x20, 0x10, 0xe3, 0x1f,
            0x00, 0x00, 0x01, 0xb6, 0x10, 0x00, 0x0c, 0x44, 0x8c, 0xdb, 0x7e,
        ],
        &[0x00, 0x00, 0x01, 0xb6, 0x50, 0x00, 0xac, 0x22, 0x17, 0x9e],
        &[0x00, 0x00, 0x01, 0xb6, 0x90, 0x00, 0x1c, 0x44, 0x26],
        &[
            0x00, 0x00, 0x01, 0xb3, 0xff, 0xff, 0xc7, 0x00, 0x00, 0x01, 0xb6, 0x50, 0x00, 0xac,
            0x22, 0x17, 0x9e,
        ],
        &[0x00, 0x00, 0x01, 0xb6, 0x90, 0x00, 0x5c, 0x44, 0x26],
    ];
    let shown = decode_all(&mut open(), &packets.map(<[u8]>::to_vec));
    assert_eq!(shown.len(), 5);
}

#[test]
fn failed_packets_keep_only_the_newest_pictures() {
    // Each packet is a whole VOP and then one cut to its first byte, so it
    // fails after a picture it did decode.
    let vops = split(&fixture("partitioned.m4v"));
    let mut bad = vops[0].clone();
    bad.extend([0, 0, 1, 0xB6, 0xFF]);
    let mut decoder = open();
    decoder.push(&packet(vops[0].clone(), 0)).expect("I");
    for n in 1..=20 {
        assert!(decoder.push(&packet(bad.clone(), n)).is_err(), "{n}");
    }
    let shown = pictures(decoder.drain().expect("drain"));
    // The layer is low delay, so no reference is still waiting for display.
    let times: Vec<i64> = shown.iter().map(|p| p.2).collect();
    assert_eq!(times, [17, 18, 19, 20]);
}

#[test]
fn fixtures_decode_like_ffmpeg() {
    for name in ["asp", "partitioned", "interlaced"] {
        let packets = split(&fixture(&format!("{name}.m4v")));
        assert_eq!(packets.len(), 10, "{name}");
        let got = decode_all(&mut open(), &packets);
        assert_eq!(got.len(), 10, "{name}");
        assert!(
            joined(&got) == fixture(&format!("{name}.yuv")),
            "{name} differs from FFmpeg"
        );
    }
}

/// Streams libavcodec 55.66.100 to 57.66.103 wrote take part of a Cb
/// field prediction past the edge from Cr, as FFmpeg decodes them.
#[test]
fn old_libavcodec_field_predictions_past_the_edge_match_ffmpeg() {
    let packets = split(&fixture("iedge.m4v"));
    let got = decode_all(&mut open(), &packets);
    assert_eq!(got.len(), 5);
    assert!(
        joined(&got) == fixture("iedge.yuv"),
        "iedge differs from FFmpeg"
    );
}

#[test]
fn b_vops_leave_in_display_order_with_their_times() {
    let packets = split(&fixture("asp.m4v"));
    let types = coding_types(&packets);
    assert!(types.contains(&2), "the fixture has B-VOPs");
    let display = display_order(&types);
    let mut decoder = open();
    let mut got = Vec::new();
    for (data, &pts) in packets.iter().zip(&display) {
        got.extend(pictures(
            decoder.push(&packet(data.clone(), pts)).expect("push"),
        ));
    }
    // The last reference waits for a B-VOP that never comes.
    assert_eq!(got.len(), 9);
    got.extend(pictures(decoder.drain().expect("drain")));
    let times: Vec<i64> = got.iter().map(|p| p.2).collect();
    assert_eq!(times, (0..10).collect::<Vec<_>>());
    assert!(joined(&got) == fixture("asp.yuv"));
    assert!(decoder.drain().expect("drain").is_empty());
}

#[test]
fn reset_keeps_the_headers_and_resumes_at_the_next_i_vop() {
    let packets = split(&fixture("partitioned.m4v"));
    assert_eq!(coding_types(&packets)[5], 0, "an I-VOP at 5");
    let want = fixture("partitioned.yuv");
    let mut decoder = open();
    for (n, data) in packets.iter().enumerate().take(3) {
        decoder.push(&packet(data.clone(), n as i64)).expect("push");
    }
    decoder.reset();
    // A P-VOP right after a reset has nothing to predict from.
    let after = decoder.push(&packet(packets[3].clone(), 3));
    assert!(
        matches!(after, Err(CodecError::Malformed { .. })),
        "{after:?}"
    );
    let mut got = Vec::new();
    for (n, data) in packets.iter().enumerate().skip(5) {
        got.extend(pictures(
            decoder.push(&packet(data.clone(), n as i64)).expect("push"),
        ));
    }
    got.extend(pictures(decoder.drain().expect("drain")));
    assert_eq!(got.iter().map(|p| p.2).collect::<Vec<_>>(), [5, 6, 7, 8, 9]);
    assert!(joined(&got) == want[5 * FRAME..]);
}

#[test]
fn damage_lasts_until_the_next_i_vop() {
    let packets = split(&fixture("partitioned.m4v"));
    let want = fixture("partitioned.yuv");
    for k in 1..5 {
        let len = packets[k].len();
        let truncations = [1, len / 3, len / 2, len - 1].map(|cut| packets[k][..cut].to_vec());
        let mut flipped = packets[k].clone();
        flipped[len / 2] ^= 0x5A;
        for damaged in truncations.into_iter().chain([flipped]) {
            let mut decoder = open();
            let mut got = Vec::new();
            for (n, data) in packets.iter().enumerate() {
                let data = if n == k {
                    damaged.clone()
                } else {
                    data.clone()
                };
                match decoder.push(&packet(data, n as i64)) {
                    Ok(out) => got.extend(pictures(out)),
                    Err(e) => assert_eq!(n, k, "packet {n} failed after damage to {k}: {e}"),
                }
            }
            got.extend(pictures(decoder.drain().expect("drain")));
            let healed: Vec<Picture> = got.into_iter().filter(|p| p.2 >= 5).collect();
            assert_eq!(healed.len(), 5, "damage to {k}");
            assert!(joined(&healed) == want[5 * FRAME..], "damage to {k}");
        }
    }
}

#[test]
fn a_packet_holds_at_most_three_vops() {
    let packets = split(&fixture("partitioned.m4v"));
    assert_eq!(&coding_types(&packets)[..2], [0, 1]);
    let repeated = |n: usize| packets[1].repeat(n);
    let mut decoder = open();
    let first = pictures(decoder.push(&packet(packets[0].clone(), 0)).expect("I"));
    // One packet of a thousand P-VOPs would be a thousand pictures.
    for n in [4, 1000] {
        let refused = decoder.push(&packet(repeated(n), 1));
        assert!(
            matches!(refused, Err(CodecError::Limit { .. })),
            "{n}: {refused:?}"
        );
    }
    // The refused packets changed nothing: the next P-VOP decodes as the
    // stream's own second picture.
    let mut got = first;
    got.extend(pictures(
        decoder.push(&packet(packets[1].clone(), 1)).expect("P"),
    ));
    got.extend(pictures(decoder.drain().expect("drain")));
    assert_eq!(got.len(), 2);
    assert!(joined(&got) == fixture("partitioned.yuv")[..2 * FRAME]);
    // Three is the most, and decodes.
    let mut decoder = open();
    let mut three = pictures(decoder.push(&packet(packets[0].clone(), 0)).expect("I"));
    three.extend(pictures(
        decoder.push(&packet(repeated(3), 1)).expect("three"),
    ));
    three.extend(pictures(decoder.drain().expect("drain")));
    assert_eq!(three.len(), 4);
}

#[test]
fn video_packets_decode_under_a_layer_that_disables_them() {
    // Some encoders set resync_marker_disable and write video packets
    // anyway. FFmpeg still looks for the markers while the pictures end
    // in proper stuffing, and so does this decoder.
    let stream = fixture("packets.m4v");
    let want = fixture("packets.yuv");
    let vol = stream
        .windows(4)
        .position(|w| w == [0, 0, 1, 0x20])
        .expect("a VOL")
        + 4;
    // Payload byte 10 holds complexity_estimation_disable, then
    // resync_marker_disable (0x20), then data_partitioned.
    assert_eq!(stream[vol + 10], 0x43, "the fixture's layer");
    let mut flagged = stream.clone();
    flagged[vol + 10] |= 0x20;
    for data in [&stream, &flagged] {
        let got = decode_all(&mut open(), &split(data));
        assert_eq!(got.len(), 3);
        assert!(joined(&got) == want, "differs from FFmpeg");
    }
}

#[test]
fn hostile_bytes_fail_closed() {
    let headers = {
        let asp = fixture("asp.m4v");
        let vop = asp
            .windows(4)
            .position(|w| w == [0, 0, 1, 0xB6])
            .expect("a VOP");
        asp[..vop].to_vec()
    };
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for round in 0..400 {
        let len = (next() % 300) as usize;
        let mut data: Vec<u8> = (0..len).map(|_| next() as u8).collect();
        // Start most packets where a parser goes deep: a VOP, a VOL, or
        // a short header.
        let prefix: &[u8] = match round % 4 {
            0 => &[0, 0, 1, 0xB6],
            1 => &[0, 0, 1, 0x20],
            2 => &[0, 0, 0x80, 0x02],
            _ => &[],
        };
        data.splice(0..0, prefix.iter().copied());
        // Half the rounds have real headers in force first.
        let mut decoder = open();
        if round % 2 == 0 {
            decoder.push(&packet(headers.clone(), 0)).expect("headers");
        }
        if let Ok(out) = decoder.push(&packet(data, 1)) {
            for p in pictures(out) {
                assert_eq!(p.3.len(), p.0 as usize * p.1 as usize * 3 / 2);
            }
        }
        let _ = decoder.drain();
    }
}

#[test]
fn an_empty_packet_and_a_vop_before_any_vol_change_nothing() {
    let packets = split(&fixture("asp.m4v"));
    let mut decoder = open();
    assert!(
        decoder
            .push(&packet(Vec::new(), 0))
            .expect("empty")
            .is_empty()
    );
    let vop_only = {
        let p = &packets[1];
        let at = p
            .windows(4)
            .position(|w| w == [0, 0, 1, 0xB6])
            .expect("a VOP");
        p[at..].to_vec()
    };
    let early = decoder.push(&packet(vop_only, 0));
    assert!(
        matches!(early, Err(CodecError::Malformed { .. })),
        "{early:?}"
    );
    let got = decode_all(&mut decoder, &packets);
    assert!(joined(&got) == fixture("asp.yuv"));
}

#[test]
fn headers_may_come_from_the_configuration() {
    let packets = split(&fixture("asp.m4v"));
    let at = packets[0]
        .windows(4)
        .position(|w| w == [0, 0, 1, 0xB6])
        .expect("a VOP");
    let (headers, first) = packets[0].split_at(at);
    let mut bare = packets.clone();
    bare[0] = first.to_vec();

    let mut params = CodecParams::video(CodecId::Mpeg4, 48, 32);
    params.extra = headers.to_vec();
    let mut decoder = EngineDecoder::open(&params).expect("open");
    assert!(joined(&decode_all(&mut decoder, &bare)) == fixture("asp.yuv"));

    let mut decoder = open();
    let mut configured = packet(bare[0].clone(), 0);
    configured.side.push(SideData::Config(headers.to_vec()));
    let mut got = pictures(decoder.push(&configured).expect("push"));
    for (n, data) in bare.iter().enumerate().skip(1) {
        got.extend(pictures(
            decoder.push(&packet(data.clone(), n as i64)).expect("push"),
        ));
    }
    got.extend(pictures(decoder.drain().expect("drain")));
    assert!(joined(&got) == fixture("asp.yuv"));

    // A configuration holding a picture is not a configuration.
    params.extra = packets[0].clone();
    assert!(EngineDecoder::open(&params).is_err());
}

#[test]
fn opens_only_mpeg4_visual() {
    let refused = EngineDecoder::open(&CodecParams::video(CodecId::H264, 48, 32));
    assert!(matches!(refused, Err(CodecError::Unsupported { .. })));
    assert_eq!(open().codec(), CodecId::Mpeg4);
}

#[test]
fn a_refused_short_header_picture_leaves_the_layer_in_force() {
    let packets = split(&fixture("asp.m4v"));
    let at = packets[0]
        .windows(4)
        .position(|w| w == [0, 0, 1, 0xB6])
        .expect("a VOP");
    let (headers, first) = packets[0].split_at(at);
    let mut bare = packets.clone();
    bare[0] = first.to_vec();
    // Sub-QCIF short headers, quantiser 1: a predicted picture, which has
    // no reference in this stream, and an intra one whose macroblocks are
    // no code.
    let predicted = vec![0, 0, 0x80, 0x02, 0x06, 0x01, 0, 0, 0, 0];
    let mut intra = vec![0, 0, 0x80, 0x02, 0x04, 0x01];
    intra.extend([0; 64]);
    for stray in [predicted, intra] {
        let mut params = CodecParams::video(CodecId::Mpeg4, 48, 32);
        params.extra = headers.to_vec();
        let mut decoder = EngineDecoder::open(&params).expect("open");
        let mut got = Vec::new();
        for (n, data) in bare.iter().enumerate() {
            if n == 4 {
                let refused = decoder.push(&packet(stray.clone(), 99));
                assert!(refused.is_err(), "{refused:?}");
            }
            got.extend(pictures(
                decoder.push(&packet(data.clone(), n as i64)).expect("push"),
            ));
        }
        got.extend(pictures(decoder.drain().expect("drain")));
        assert_eq!(got.len(), 10);
        assert!(joined(&got) == fixture("asp.yuv"));
    }
}

#[test]
fn a_layer_change_that_fails_still_shows_the_picture_it_displaced() {
    let packets = split(&fixture("asp.m4v"));
    let mut want = Vec::new();
    let mut decoder = open();
    for (n, data) in packets.iter().enumerate().take(4) {
        want.extend(pictures(
            decoder.push(&packet(data.clone(), n as i64)).expect("push"),
        ));
    }
    let shown = want.len();
    want.extend(pictures(decoder.drain().expect("drain")));
    assert!(want.len() > shown, "a reference was waiting");

    // The 48x64 layer of another stream, its first VOP cut to nothing.
    let other = split(&fixture("interlaced.m4v"));
    let vop = other[0]
        .windows(4)
        .position(|w| w == [0, 0, 1, 0xB6])
        .expect("a VOP");
    let cut = other[0][..vop + 5].to_vec();
    let mut decoder = open();
    let mut got = Vec::new();
    for (n, data) in packets.iter().enumerate().take(4) {
        got.extend(pictures(
            decoder.push(&packet(data.clone(), n as i64)).expect("push"),
        ));
    }
    let refused = decoder.push(&packet(cut, 4));
    assert!(refused.is_err(), "{refused:?}");
    got.extend(pictures(decoder.drain().expect("drain")));
    assert_eq!(got.len(), want.len());
    assert!(got == want);
}

#[test]
fn a_layer_change_in_the_configuration_still_shows_the_picture_it_displaced() {
    let packets = split(&fixture("asp.m4v"));
    let other = split(&fixture("interlaced.m4v"));
    let mut want = Vec::new();
    let mut decoder = open();
    for (n, data) in packets.iter().enumerate().take(4) {
        want.extend(pictures(
            decoder.push(&packet(data.clone(), n as i64)).expect("push"),
        ));
    }
    want.extend(pictures(decoder.drain().expect("drain")));
    want.extend(decode_all(&mut open(), &other));

    // The 48x64 layer of another stream arrives as configuration.
    let at = other[0]
        .windows(4)
        .position(|w| w == [0, 0, 1, 0xB6])
        .expect("a VOP");
    let (headers, first) = other[0].split_at(at);
    let mut decoder = open();
    let mut got = Vec::new();
    for (n, data) in packets.iter().enumerate().take(4) {
        got.extend(pictures(
            decoder.push(&packet(data.clone(), n as i64)).expect("push"),
        ));
    }
    let mut configured = packet(first.to_vec(), 4);
    configured.side.push(SideData::Config(headers.to_vec()));
    got.extend(pictures(decoder.push(&configured).expect("push")));
    for (n, data) in other.iter().enumerate().skip(1) {
        got.extend(pictures(
            decoder
                .push(&packet(data.clone(), n as i64 + 4))
                .expect("push"),
        ));
    }
    got.extend(pictures(decoder.drain().expect("drain")));
    let sizes = |pictures: &[Picture]| pictures.iter().map(|p| (p.0, p.1)).collect::<Vec<_>>();
    assert_eq!(sizes(&got), sizes(&want));
    assert!(joined(&got) == joined(&want));
}

#[test]
fn a_refused_configuration_changes_nothing() {
    let packets = split(&fixture("asp.m4v"));
    let other = split(&fixture("interlaced.m4v"));
    // The layer of another stream, then a picture, which a configuration
    // may not hold.
    let mut stray = other[0].clone();
    stray.extend(&other[1]);
    let mut decoder = open();
    let mut got = Vec::new();
    for (n, data) in packets.iter().enumerate() {
        if n == 4 {
            let mut configured = packet(data.clone(), n as i64);
            configured.side.push(SideData::Config(stray.clone()));
            assert!(decoder.push(&configured).is_err());
        }
        got.extend(pictures(
            decoder.push(&packet(data.clone(), n as i64)).expect("push"),
        ));
    }
    got.extend(pictures(decoder.drain().expect("drain")));
    assert_eq!(got.len(), 10);
    assert!(joined(&got) == fixture("asp.yuv"));
}
