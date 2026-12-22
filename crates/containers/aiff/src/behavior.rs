//! Open, read, seek, and write behavior.

use std::io::Cursor;

use cutlass_codec::{
    CodecId, Packet, StreamCodec, StreamParams, Timescale, Timestamp, UnknownCodec,
};
use cutlass_container::{
    Demux, Landing, Limits, Mux, MuxError, NewStream, OpenError, ReadError, SeekError, SeekTo,
    TrackDuration, TrackId,
};

use crate::rate::encode_rate;
use crate::{AiffDemux, AiffMux, FEATURES};

fn chunk(id: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend(id);
    let size = u32::try_from(payload.len()).expect("chunk");
    out.extend(size.to_be_bytes());
    out.extend(payload);
    if payload.len() % 2 == 1 {
        out.push(0);
    }
    out
}

fn form(kind: &[u8; 4], chunks: &[Vec<u8>]) -> Vec<u8> {
    let mut body = Vec::from(*kind);
    for chunk in chunks {
        body.extend(chunk);
    }
    let mut file = Vec::from(*b"FORM");
    let size = u32::try_from(body.len()).expect("form");
    file.extend(size.to_be_bytes());
    file.extend(body);
    file
}

fn comm(channels: u16, frames: u32, bits: u16, rate: u32, compression: Option<[u8; 4]>) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend(channels.to_be_bytes());
    payload.extend(frames.to_be_bytes());
    payload.extend(bits.to_be_bytes());
    payload.extend(encode_rate(rate).expect("rate"));
    if let Some(tag) = compression {
        payload.extend(tag);
    }
    chunk(b"COMM", &payload)
}

fn ssnd(offset: u32, block: u32, sound: &[u8]) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend(offset.to_be_bytes());
    payload.extend(block.to_be_bytes());
    let junk = usize::try_from(offset).expect("offset");
    payload.extend(std::iter::repeat_n(0x5a, junk));
    payload.extend(sound);
    chunk(b"SSND", &payload)
}

fn pcm_file(sound: &[u8]) -> Vec<u8> {
    let frames = u32::try_from(sound.len() / 2).expect("frames");
    form(
        b"AIFF",
        &[comm(1, frames, 16, 44_100, None), ssnd(0, 0, sound)],
    )
}

fn open(bytes: &[u8]) -> AiffDemux<Cursor<Vec<u8>>> {
    let len = u64::try_from(bytes.len()).expect("len");
    AiffDemux::open(Cursor::new(bytes.to_vec()), len).expect("open")
}

fn open_err(bytes: &[u8]) -> OpenError {
    let len = u64::try_from(bytes.len()).expect("len");
    AiffDemux::open(Cursor::new(bytes.to_vec()), len).expect_err("error")
}

fn read_packets(demux: &mut AiffDemux<Cursor<Vec<u8>>>) -> Vec<Packet> {
    let mut packets = Vec::new();
    while let Some(packet) = demux.read_packet().expect("read") {
        packets.push(packet);
    }
    assert!(demux.read_packet().expect("end").is_none());
    packets
}

fn mux_frames(extra: [u8; 3], channels: u16, rate: u32, frames: &[&[u8]]) -> Vec<u8> {
    let mut mux = AiffMux::new(Cursor::new(Vec::new()));
    add_pcm(&mut mux, extra, channels, rate);
    for (index, frame) in frames.iter().enumerate() {
        let pts = i64::try_from(index).expect("pts");
        write_frame(&mut mux, frame, pts, rate);
    }
    let ticks = i64::try_from(frames.len()).expect("ticks");
    finish_ok(&mut mux, rate, ticks);
    mux.into_inner().into_inner()
}

fn add_pcm(mux: &mut AiffMux<Cursor<Vec<u8>>>, extra: [u8; 3], channels: u16, rate: u32) {
    let params = StreamParams::try_audio(
        StreamCodec::Known(CodecId::Pcm),
        rate,
        channels,
        extra.to_vec(),
    )
    .expect("params");
    mux.add_stream(NewStream {
        params,
        timescale: Timescale::new(rate),
        language: None,
    })
    .expect("stream");
}

fn write_frame(mux: &mut AiffMux<Cursor<Vec<u8>>>, frame: &[u8], pts: i64, rate: u32) {
    let packet = Packet::try_new(
        0,
        frame.to_vec(),
        Timestamp::try_new(Some(pts), Some(pts), Some(1)).expect("time"),
        Timescale::new(rate),
        true,
    )
    .expect("packet");
    mux.write_packet(&packet).expect("write");
}

fn finish_ok(mux: &mut AiffMux<Cursor<Vec<u8>>>, rate: u32, ticks: i64) {
    mux.finish(&[TrackDuration {
        track: TrackId::new(0),
        timescale: Timescale::new(rate),
        ticks,
    }])
    .expect("finish");
}

/// Gives at most 100 bytes a read, and fails once at the `fail_at`th.
struct Flaky {
    inner: Cursor<Vec<u8>>,
    reads: usize,
    fail_at: usize,
}

impl std::io::Read for Flaky {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.reads += 1;
        if self.reads == self.fail_at {
            return Err(std::io::Error::other("unplugged"));
        }
        let most = buf.len().min(100);
        self.inner.read(&mut buf[..most])
    }
}

impl std::io::Seek for Flaky {
    fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
        self.inner.seek(to)
    }
}

#[test]
fn packets_after_a_failed_read_are_the_same_packets() {
    let sound: Vec<u8> = (0..150_000u32).map(|n| (n * 7 % 251) as u8).collect();
    let bytes = pcm_file(&sound);
    let clean = read_packets(&mut open(&bytes));
    assert!(clean.len() > 1);
    let mut failed = 0;
    for fail_at in 1..1_600 {
        let flaky = Flaky {
            inner: Cursor::new(bytes.clone()),
            reads: 0,
            fail_at,
        };
        let Ok(mut demux) = AiffDemux::open(flaky, bytes.len() as u64) else {
            continue;
        };
        let mut read = Vec::new();
        let mut errors = 0;
        loop {
            match demux.read_packet() {
                Ok(Some(packet)) => read.push(packet),
                Ok(None) => break,
                Err(_) => errors += 1,
            }
            assert!(errors < 2);
        }
        failed += errors;
        assert!(read == clean, "read {fail_at}");
    }
    assert!(failed > 500);
    // A seek after the failure starts from the asked frame.
    let mut demux = AiffDemux::open(
        Flaky {
            inner: Cursor::new(bytes.clone()),
            reads: 0,
            fail_at: 50,
        },
        bytes.len() as u64,
    )
    .expect("open");
    assert!(demux.read_packet().is_err());
    demux
        .seek(SeekTo {
            track: 0,
            time: 0,
            end: None,
        })
        .expect("seek");
    assert!(demux.read_packet().expect("read").as_ref() == clean.first());
}

#[test]
fn a_pcm_file_returns_whole_frames_in_sample_ticks() {
    let sound = [0x00, 0x01, 0xff, 0xfe];
    let mut demux = open(&pcm_file(&sound));
    assert_eq!(demux.family(), cutlass_codec::ContainerId::Aiff);
    assert!(demux.gaps().is_empty());
    assert!(!demux.is_aifc());
    assert_eq!(demux.sample_rate(), 44_100);
    assert_eq!(demux.channels(), 1);
    assert_eq!(demux.duration_samples(), 2);
    let stream = &demux.streams()[0];
    assert_eq!(stream.timescale().ticks_per_second(), 44_100);
    assert_eq!(stream.params().extradata(), &[1, 1, 0]);
    assert_eq!(stream.params().codec(), &StreamCodec::Known(CodecId::Pcm));
    let before = demux.consumed();
    let packets = read_packets(&mut demux);
    assert_eq!(packets.len(), 1);
    assert_eq!(packets[0].bytes(), &sound);
    assert_eq!(packets[0].timestamp().presentation(), Some(0));
    assert_eq!(packets[0].timestamp().duration(), Some(2));
    assert!(packets[0].keyframe());
    assert_eq!(
        demux.consumed() - before,
        u64::try_from(sound.len()).expect("len")
    );
    assert_eq!(demux.indexed_end(TrackId::new(0)), Some(2));
    assert_eq!(demux.indexed_end(TrackId::new(1)), None);
    assert!(!demux.is_cut());
}

/// 100,000 mono 16-bit frames are three full runs of 32,768 frames, which
/// is 64 KiB, and the 1,696 that are left.
#[test]
fn a_long_pcm_file_is_packets_of_whole_frames() {
    let mut sound = Vec::new();
    for frame in 0..100_000_u32 {
        sound.extend_from_slice(&frame.to_be_bytes()[2..]);
    }
    let mut demux = open(&pcm_file(&sound));
    assert_eq!(demux.indexed_end(TrackId::new(0)), Some(100_000));
    let packets = read_packets(&mut demux);
    let runs: Vec<(Option<i64>, Option<i64>, usize)> = packets
        .iter()
        .map(|packet| {
            (
                packet.timestamp().presentation(),
                packet.timestamp().duration(),
                packet.bytes().len(),
            )
        })
        .collect();
    assert_eq!(
        runs,
        [
            (Some(0), Some(32_768), 65_536),
            (Some(32_768), Some(32_768), 65_536),
            (Some(65_536), Some(32_768), 65_536),
            (Some(98_304), Some(1_696), 3_392),
        ]
    );
    let joined: Vec<u8> = packets
        .iter()
        .flat_map(|packet| packet.bytes().to_vec())
        .collect();
    assert!(joined == sound);

    // A seek lands on the frame, and the next packet starts there.
    let landing = demux
        .seek(SeekTo {
            track: 0,
            time: 70_001,
            end: None,
        })
        .expect("seek");
    assert!(matches!(
        landing.landing,
        Landing::Packet {
            ordinal: 70_001,
            time: 70_001,
            preroll: 0,
            ..
        }
    ));
    let packet = demux.read_packet().expect("read").expect("packet");
    assert_eq!(packet.timestamp().presentation(), Some(70_001));
    assert_eq!(packet.timestamp().duration(), Some(29_999));
    assert_eq!(&packet.bytes()[..2], &70_001_u32.to_be_bytes()[2..]);
    assert!(demux.read_packet().expect("end").is_none());

    // A packet limit below 64 KiB shortens the run to the whole frames
    // the limit holds.
    let mut limits = Limits::standard();
    limits.max_packet_bytes = 5;
    let file = pcm_file(&sound);
    let len = u64::try_from(file.len()).expect("len");
    let mut small = AiffDemux::open_limited(Cursor::new(file), len, limits).expect("limited");
    let first = small.read_packet().expect("read").expect("packet");
    assert_eq!(first.bytes().len(), 4);
    assert_eq!(first.timestamp().duration(), Some(2));
}

#[test]
fn samples_are_not_read_until_a_packet_is_asked_for() {
    let mut sound = vec![0u8; 200_000];
    sound[0] = 1;
    sound[1] = 2;
    let file = pcm_file(&sound);
    let mut demux = open(&file);
    let before = demux.consumed();
    assert!(
        before + u64::try_from(sound.len()).expect("len")
            <= u64::try_from(file.len()).expect("file")
    );
    let packet = demux.read_packet().expect("read").expect("frame");
    assert_eq!(&packet.bytes()[..2], &[1, 2]);
    assert_eq!(packet.bytes().len(), 65_536);
    assert_eq!(demux.consumed() - before, 65_536);
}

#[test]
fn comm_after_ssnd_still_opens_on_a_random_file() {
    let sound = [0x12, 0x34];
    let file = form(b"AIFF", &[ssnd(0, 0, &sound), comm(1, 1, 16, 8_000, None)]);
    let mut demux = open(&file);
    let packet = demux.read_packet().expect("read").expect("frame");
    assert_eq!(packet.bytes(), &sound);
    assert_eq!(packet.timestamp().presentation(), Some(0));
}

#[test]
fn an_odd_name_chunk_is_skipped_and_the_samples_remain() {
    let sound = [0x00, 0x10, 0x00, 0x20];
    let file = form(
        b"AIFF",
        &[
            comm(1, 2, 16, 44_100, None),
            chunk(b"NAME", b"A"),
            ssnd(0, 0, &sound),
        ],
    );
    let mut demux = open(&file);
    assert_eq!(demux.skipped_chunks(), 1);
    let packets = read_packets(&mut demux);
    assert_eq!(packets.len(), 1);
    assert_eq!(packets[0].bytes(), &sound);
}

#[test]
fn ssnd_offset_is_skipped_and_block_size_is_not_a_frame() {
    let sound = [0x00, 0x01, 0x00, 0x02];
    let file = form(
        b"AIFF",
        &[comm(1, 2, 16, 16_000, None), ssnd(2, 512, &sound)],
    );
    let mut demux = open(&file);
    let packets = read_packets(&mut demux);
    assert_eq!(packets.len(), 1);
    assert_eq!(packets[0].bytes(), &sound);
    assert!(!packets[0].bytes().contains(&0x5a));
}

#[test]
fn seek_lands_on_the_sample_without_reading_the_payload() {
    let mut demux = open(&pcm_file(&[0, 1, 0, 2, 0, 3]));
    let consumed = demux.consumed();
    let landing = demux
        .seek(SeekTo {
            track: 0,
            time: 1,
            end: None,
        })
        .expect("seek");
    assert_eq!(demux.consumed(), consumed);
    assert_eq!(landing.payload_scans, 0);
    assert!(landing.index_used);
    match landing.landing {
        Landing::Packet {
            ordinal,
            time,
            keyframe,
            preroll,
            ..
        } => {
            assert_eq!(ordinal, 1);
            assert_eq!(time, 1);
            assert!(keyframe);
            assert_eq!(preroll, 0);
        }
        Landing::End => panic!("middle landed past the end"),
    }
    let packet = demux.read_packet().expect("read").expect("packet");
    assert_eq!(packet.bytes(), &[0, 2, 0, 3]);
    assert_eq!(packet.timestamp().presentation(), Some(1));
    assert_eq!(packet.timestamp().duration(), Some(2));
    let last = demux
        .seek(SeekTo {
            track: 0,
            time: 2,
            end: None,
        })
        .expect("last");
    match last.landing {
        Landing::Packet { ordinal, time, .. } => {
            assert_eq!(ordinal, 2);
            assert_eq!(time, 2);
        }
        Landing::End => panic!("last frame was past the end"),
    }
    let end = demux
        .seek(SeekTo {
            track: 0,
            time: 3,
            end: None,
        })
        .expect("end");
    assert!(matches!(end.landing, Landing::End));
    assert!(demux.read_packet().expect("none").is_none());
    let first = demux
        .seek(SeekTo {
            track: 0,
            time: -4,
            end: None,
        })
        .expect("first");
    match first.landing {
        Landing::Packet { ordinal, time, .. } => {
            assert_eq!(ordinal, 0);
            assert_eq!(time, 0);
        }
        Landing::End => panic!("negative time left the track"),
    }
}

#[test]
fn a_failed_seek_does_not_move_the_next_packet() {
    // 35,000 frames: the first packet is 32,768 of them.
    let mut sound = vec![0u8; 70_000];
    sound[65_536] = 9;
    let mut demux = open(&pcm_file(&sound));
    let _ = demux.read_packet().expect("first").expect("frame");
    let error = demux
        .seek(SeekTo {
            track: 4,
            time: 0,
            end: None,
        })
        .expect_err("track");
    assert!(matches!(error, ReadError::Seek(SeekError::UnknownTrack)));
    let next = demux.read_packet().expect("second").expect("frame");
    assert_eq!(next.timestamp().presentation(), Some(32_768));
    assert_eq!(next.bytes().len(), 4_464);
    assert_eq!(next.bytes()[0], 9);
}

#[test]
fn a_forward_reader_plays_in_order_and_refuses_seek() {
    let bytes = pcm_file(&[0, 1, 0, 2]);
    let mut demux = AiffDemux::open_forward(Cursor::new(bytes)).expect("forward");
    let error = demux
        .seek(SeekTo {
            track: 0,
            time: 0,
            end: None,
        })
        .expect_err("seek");
    assert!(matches!(error, ReadError::Seek(SeekError::ForwardOnly)));
    let packet = demux.read_packet().expect("read").expect("frame");
    assert_eq!(packet.bytes(), &[0, 1, 0, 2]);
    assert_eq!(packet.timestamp().duration(), Some(2));
}

#[test]
fn a_forward_reader_refuses_ssnd_before_comm() {
    let bytes = form(b"AIFF", &[ssnd(0, 0, &[0, 1]), comm(1, 1, 16, 8_000, None)]);
    let error = AiffDemux::open_forward(Cursor::new(bytes)).expect_err("order");
    assert!(error.to_string().contains("SSND before COMM"));
}

#[test]
fn a_forward_reader_skips_a_small_chunk_between_comm_and_ssnd() {
    let bytes = form(
        b"AIFF",
        &[
            comm(1, 1, 16, 8_000, None),
            chunk(b"NAME", b"hi"),
            ssnd(0, 0, &[0x0a, 0x0b]),
        ],
    );
    let mut demux = AiffDemux::open_forward(Cursor::new(bytes)).expect("forward");
    let packet = demux.read_packet().expect("read").expect("frame");
    assert_eq!(packet.bytes(), &[0x0a, 0x0b]);
}

#[test]
fn a_large_skipped_chunk_is_seeked_on_random_and_refused_forward() {
    let name = vec![b'a'; 80];
    let file = form(
        b"AIFF",
        &[
            comm(1, 1, 16, 8_000, None),
            chunk(b"NAME", &name),
            ssnd(0, 0, &[0, 1]),
        ],
    );
    let mut limits = Limits::standard();
    limits.max_header_bytes = 40;
    let len = u64::try_from(file.len()).expect("len");
    AiffDemux::open_limited(Cursor::new(file.clone()), len, limits).expect("random");
    let error = AiffDemux::open_forward_limited(Cursor::new(file), limits).expect_err("forward");
    assert!(matches!(error, OpenError::HostileSize { .. }));
}

/// The sound is what the file holds. `COMM` counting more frames than
/// `SSND` has, and a form size that is wrong either way, do not stop it.
#[test]
fn truncated_sound_and_a_wrong_form_size_play_what_is_there() {
    let short = form(b"AIFF", &[comm(1, 2, 16, 8_000, None), ssnd(0, 0, &[0, 1])]);
    let mut demux = open(&short);
    assert!(demux.is_cut());
    assert_eq!(demux.duration_samples(), 1);
    let packets = read_packets(&mut demux);
    assert_eq!(packets.len(), 1);
    assert_eq!(packets[0].bytes(), &[0, 1]);

    let mut huge = pcm_file(&[0, 1]);
    huge[4..8].copy_from_slice(&u32::MAX.to_be_bytes());
    let mut demux = open(&huge);
    assert!(!demux.is_cut());
    assert_eq!(read_packets(&mut demux)[0].bytes(), &[0, 1]);

    let mut past = pcm_file(&[0, 1, 0, 2]);
    let size = u32::from_be_bytes([past[4], past[5], past[6], past[7]]);
    past[4..8].copy_from_slice(&(size - 4).to_be_bytes());
    let mut demux = open(&past);
    assert!(!demux.is_cut());
    assert_eq!(demux.duration_samples(), 2);
    assert_eq!(read_packets(&mut demux)[0].bytes(), &[0, 1, 0, 2]);

    // More sound than `COMM` counts: the count is the length.
    let extra = form(
        b"AIFF",
        &[comm(1, 1, 16, 8_000, None), ssnd(0, 0, &[0, 1, 0, 2])],
    );
    let mut demux = open(&extra);
    assert!(!demux.is_cut());
    assert_eq!(read_packets(&mut demux)[0].bytes(), &[0, 1]);
}

/// A header that is not all there is still refused, with no stream list.
#[test]
fn a_cut_header_fails_closed() {
    // `COMM` states more bytes than the file has.
    let mut long_comm = pcm_file(&[0, 1]);
    long_comm[16..20].copy_from_slice(&400_u32.to_be_bytes());
    let error = open_err(&long_comm);
    assert!(matches!(error, OpenError::HostileSize { .. }));
    assert!(!error.streams_published());
    // The file stops inside the `SSND` offset and block size fields.
    let whole = pcm_file(&[0, 1]);
    let cut = &whole[..whole.len() - 6];
    let error = open_err(cut);
    assert!(matches!(error, OpenError::Truncated { .. }), "{error}");
    // A chunk before the sound that runs past the end.
    let mut name = form(
        b"AIFF",
        &[
            comm(1, 1, 16, 8_000, None),
            chunk(b"NAME", b"ab"),
            ssnd(0, 0, &[0, 1]),
        ],
    );
    name[42..46].copy_from_slice(&4_000_u32.to_be_bytes());
    assert_eq!(&name[38..42], b"NAME");
    assert!(matches!(open_err(&name), OpenError::HostileSize { .. }));
}

#[test]
fn a_short_file_an_unknown_form_and_a_zero_rate_are_refused() {
    assert!(matches!(
        open_err(b"FORM"),
        OpenError::Truncated { expected: 12, .. }
    ));
    assert!(matches!(
        open_err(b"FORM\x00\x00\x00\x00AIFF"),
        OpenError::Truncated {
            expected: 12,
            got: 8
        }
    ));
    assert!(matches!(
        open_err(b"RIFF\x00\x00\x00\x00WAVE"),
        OpenError::Unrecognized { .. }
    ));
    assert!(matches!(
        open_err(b"FORM\x00\x00\x00\x048SVX"),
        OpenError::Unrecognized { .. }
    ));
}

#[test]
fn duplicate_chunks_zero_channels_and_a_bad_width_are_refused() {
    let sound = [0u8, 1];
    let duplicate_comm = form(
        b"AIFF",
        &[
            comm(1, 1, 16, 8_000, None),
            comm(1, 1, 16, 8_000, None),
            ssnd(0, 0, &sound),
        ],
    );
    assert!(
        open_err(&duplicate_comm)
            .to_string()
            .contains("duplicate COMM")
    );
    let duplicate_ssnd = form(
        b"AIFF",
        &[
            comm(1, 1, 16, 8_000, None),
            ssnd(0, 0, &sound),
            ssnd(0, 0, &sound),
        ],
    );
    assert!(
        open_err(&duplicate_ssnd)
            .to_string()
            .contains("duplicate SSND")
    );
    let silent = form(b"AIFF", &[comm(0, 0, 16, 8_000, None), ssnd(0, 0, &[])]);
    assert!(open_err(&silent).to_string().contains("channel"));
    let wide = form(b"AIFF", &[comm(65, 0, 16, 8_000, None), ssnd(0, 0, &[])]);
    assert!(matches!(open_err(&wide), OpenError::HostileSize { .. }));
    for bits in [0, 33, 64] {
        let file = form(
            b"AIFF",
            &[comm(1, 1, bits, 8_000, None), ssnd(0, 0, &[0, 1, 2, 3])],
        );
        assert!(
            open_err(&file).to_string().contains("sample size"),
            "{bits}"
        );
    }
}

#[test]
fn too_many_chunks_are_refused() {
    let mut chunks = Vec::new();
    for _ in 0..4_095 {
        chunks.push(chunk(b"NAME", b""));
    }
    chunks.push(comm(1, 1, 16, 8_000, None));
    chunks.push(ssnd(0, 0, &[0, 1]));
    assert!(matches!(
        open_err(&form(b"AIFF", &chunks)),
        OpenError::HostileSize { .. }
    ));
}

#[test]
fn aifc_pcm_widths_keep_their_layout_bytes() {
    let s16 = [0x01, 0x02];
    let sowt = form(
        b"AIFC",
        &[comm(1, 1, 16, 8_000, Some(*b"sowt")), ssnd(0, 0, &s16)],
    );
    let mut demux = open(&sowt);
    assert!(demux.is_aifc());
    assert_eq!(demux.streams()[0].params().extradata(), &[1, 0, 0]);
    assert_eq!(read_packets(&mut demux)[0].bytes(), &s16);

    let bytes = [0x11, 0x22, 0x33];
    let in24 = form(
        b"AIFC",
        &[comm(1, 1, 24, 8_000, Some(*b"in24")), ssnd(0, 0, &bytes)],
    );
    assert_eq!(open(&in24).streams()[0].params().extradata(), &[2, 1, 0]);

    let float = 1.0f32.to_be_bytes();
    let fl32 = form(
        b"AIFC",
        &[comm(1, 1, 32, 8_000, Some(*b"fl32")), ssnd(0, 0, &float)],
    );
    let mut demux = open(&fl32);
    assert_eq!(demux.streams()[0].params().extradata(), &[4, 1, 0]);
    assert_eq!(read_packets(&mut demux)[0].bytes(), &float);

    let wide = 1.0f64.to_be_bytes();
    let fl64 = form(
        b"AIFC",
        &[comm(1, 1, 64, 8_000, Some(*b"fl64")), ssnd(0, 0, &wide)],
    );
    assert_eq!(open(&fl64).streams()[0].params().extradata(), &[5, 1, 0]);

    let eight = form(b"AIFF", &[comm(1, 1, 8, 8_000, None), ssnd(0, 0, &[0x80])]);
    assert_eq!(open(&eight).streams()[0].params().extradata(), &[6, 1, 0]);

    // QuickTime wrote the float tags in upper case as well.
    let upper32 = form(
        b"AIFC",
        &[comm(1, 1, 32, 8_000, Some(*b"FL32")), ssnd(0, 0, &float)],
    );
    assert_eq!(open(&upper32).streams()[0].params().extradata(), &[4, 1, 0]);
    let upper64 = form(
        b"AIFC",
        &[comm(1, 1, 64, 8_000, Some(*b"FL64")), ssnd(0, 0, &wide)],
    );
    assert_eq!(open(&upper64).streams()[0].params().extradata(), &[5, 1, 0]);
}

/// `raw ` is offset binary, 128 for silence: PCM coding 11, not the
/// signed bytes of plain AIFF, coding 6.
#[test]
fn aifc_raw_is_unsigned_eight_bit() {
    let raw = form(
        b"AIFC",
        &[
            comm(2, 2, 8, 8_000, Some(*b"raw ")),
            ssnd(0, 0, &[0x80, 0xFF, 0x00, 0x7F]),
        ],
    );
    let mut demux = open(&raw);
    assert_eq!(demux.streams()[0].params().extradata(), &[11, 1, 0]);
    let packets = read_packets(&mut demux);
    assert_eq!(packets[0].bytes(), &[0x80, 0xFF, 0x00, 0x7F]);
    assert_eq!(packets[0].timestamp().duration(), Some(2));
    let wide = form(
        b"AIFC",
        &[comm(1, 1, 16, 8_000, Some(*b"raw ")), ssnd(0, 0, &[0, 0])],
    );
    assert!(open_err(&wide).to_string().contains("sample size"));
}

/// A sample of 9 to 16 bits is two bytes and one of 17 to 24 is three,
/// left-justified, so it is read at the width of its bytes.
#[test]
fn a_depth_between_byte_widths_is_read_at_the_width_of_its_bytes() {
    for (bits, coding, width) in [
        (4_u16, 6_u8, 1_usize),
        (12, 1, 2),
        (16, 1, 2),
        (18, 2, 3),
        (20, 2, 3),
        (24, 2, 3),
        (30, 3, 4),
        (32, 3, 4),
    ] {
        let sound: Vec<u8> = (1..=u8::try_from(width * 4).expect("len")).collect();
        let file = form(
            b"AIFF",
            &[comm(2, 2, bits, 8_000, None), ssnd(0, 0, &sound)],
        );
        let mut demux = open(&file);
        assert_eq!(
            demux.streams()[0].params().extradata(),
            &[coding, 1, 0],
            "{bits}"
        );
        assert_eq!(demux.duration_samples(), 2, "{bits}");
        let packets = read_packets(&mut demux);
        assert_eq!(packets[0].bytes(), sound.as_slice(), "{bits}");
    }
    // The little-endian tag follows the same widths.
    let sowt = form(
        b"AIFC",
        &[
            comm(1, 1, 20, 8_000, Some(*b"sowt")),
            ssnd(0, 0, &[1, 2, 3]),
        ],
    );
    assert_eq!(open(&sowt).streams()[0].params().extradata(), &[2, 0, 0]);
}

/// 244800 / 11 Hz, as early Macintosh sound is stored, opens at the
/// nearest whole rate.
#[test]
fn a_fractional_rate_is_the_nearest_hertz() {
    let mut file = pcm_file(&[0, 1, 0, 2]);
    assert_eq!(&file[12..16], b"COMM");
    file[28..38].copy_from_slice(&[0x40, 0x0D, 0xAD, 0xDD, 0x17, 0x45, 0xD1, 0x74, 0x5D, 0x17]);
    let mut demux = open(&file);
    assert_eq!(demux.sample_rate(), 22_255);
    assert_eq!(demux.streams()[0].timescale().ticks_per_second(), 22_255);
    let packets = read_packets(&mut demux);
    assert_eq!(packets[0].timescale().ticks_per_second(), 22_255);
}

/// A `COMM` that counts no frames, as a writer that could not seek back
/// leaves it, takes its length from `SSND`; a last chunk with no pad byte
/// is whole.
#[test]
fn a_zero_frame_count_and_a_missing_pad_byte_play_the_sound() {
    let sound = [0, 1, 0, 2, 0, 3];
    let unset = form(b"AIFF", &[comm(1, 0, 16, 8_000, None), ssnd(0, 0, &sound)]);
    let mut demux = open(&unset);
    assert!(!demux.is_cut());
    assert_eq!(demux.duration_samples(), 3);
    assert_eq!(demux.indexed_end(TrackId::new(0)), Some(3));
    assert_eq!(read_packets(&mut demux)[0].bytes(), &sound);

    // Three 8-bit frames: `SSND` is 11 bytes, and its pad byte is absent.
    let mut odd = form(
        b"AIFF",
        &[comm(1, 3, 8, 8_000, None), ssnd(0, 0, &[1, 2, 3])],
    );
    assert_eq!(odd.pop(), Some(0));
    let mut demux = open(&odd);
    assert!(!demux.is_cut());
    assert_eq!(read_packets(&mut demux)[0].bytes(), &[1, 2, 3]);
    // Also when a later chunk is the odd one.
    let mut tail = form(
        b"AIFF",
        &[
            comm(1, 1, 16, 8_000, None),
            ssnd(0, 0, &[0, 1]),
            chunk(b"NAME", b"A"),
        ],
    );
    assert_eq!(tail.pop(), Some(0));
    let mut demux = open(&tail);
    assert_eq!(demux.skipped_chunks(), 1);
    assert_eq!(read_packets(&mut demux)[0].bytes(), &[0, 1]);

    // An empty sound under a zero count is an empty file, not an error.
    let empty = form(b"AIFF", &[comm(1, 0, 16, 8_000, None), ssnd(0, 0, &[])]);
    let mut demux = open(&empty);
    assert_eq!(demux.duration_samples(), 0);
    assert_eq!(demux.indexed_end(TrackId::new(0)), None);
    assert!(demux.read_packet().expect("read").is_none());
}

/// A forward reader cannot know the file is short until the input ends:
/// it returns the whole frames that arrive and then says it was cut.
#[test]
fn a_forward_reader_plays_a_cut_file_to_the_end_of_the_input() {
    let whole = pcm_file(&[0, 1, 0, 2, 0, 3, 0, 4]);
    let cut = whole[..whole.len() - 3].to_vec();
    let mut demux = AiffDemux::open_forward(Cursor::new(cut)).expect("forward");
    assert!(!demux.is_cut());
    let packet = demux.read_packet().expect("read").expect("packet");
    assert_eq!(packet.bytes(), &[0, 1, 0, 2]);
    assert_eq!(packet.timestamp().duration(), Some(2));
    assert!(demux.is_cut());
    assert!(demux.read_packet().expect("end").is_none());
}

#[test]
fn alaw_and_ulaw_are_pcm_codings_in_either_case() {
    for (tag, coding) in [(*b"alaw", 7), (*b"ulaw", 8), (*b"ALAW", 7), (*b"ULAW", 8)] {
        let file = form(
            b"AIFC",
            &[
                comm(2, 2, 8, 8_000, Some(tag)),
                ssnd(0, 0, &[0x11, 0x22, 0x33, 0x44]),
            ],
        );
        let mut demux = open(&file);
        let params = demux.streams()[0].params();
        assert_eq!(params.codec(), &StreamCodec::Known(CodecId::Pcm));
        assert_eq!(params.extradata(), &[coding, 1, 0]);
        let packets = read_packets(&mut demux);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].bytes(), &[0x11, 0x22, 0x33, 0x44]);
        assert_eq!(packets[0].timestamp().presentation(), Some(0));
        assert_eq!(packets[0].timestamp().duration(), Some(2));
    }
    let wide = form(
        b"AIFC",
        &[comm(1, 1, 16, 8_000, Some(*b"alaw")), ssnd(0, 0, &[0, 0])],
    );
    assert!(matches!(open_err(&wide), OpenError::Source { .. }));
}

#[test]
fn ima4_is_packetized_without_being_decoded() {
    let block = vec![0x3c; 34];
    let ima = form(
        b"AIFC",
        &[comm(1, 64, 16, 44_100, Some(*b"ima4")), ssnd(0, 0, &block)],
    );
    let mut demux = open(&ima);
    let packets = read_packets(&mut demux);
    assert_eq!(packets.len(), 1);
    assert_eq!(packets[0].bytes(), block.as_slice());
    assert_eq!(packets[0].timestamp().duration(), Some(64));
    assert_eq!(packets[0].timestamp().presentation(), Some(0));
}

#[test]
fn ima4_seek_uses_the_block_duration() {
    let sound = vec![0x11; 68];
    let file = form(
        b"AIFC",
        &[comm(1, 128, 16, 44_100, Some(*b"ima4")), ssnd(0, 0, &sound)],
    );
    let mut demux = open(&file);
    let early = demux
        .seek(SeekTo {
            track: 0,
            time: 63,
            end: None,
        })
        .expect("early");
    match early.landing {
        Landing::Packet { ordinal, time, .. } => {
            assert_eq!(ordinal, 0);
            assert_eq!(time, 0);
        }
        Landing::End => panic!("early block was past the end"),
    }
    let next = demux
        .seek(SeekTo {
            track: 0,
            time: 64,
            end: None,
        })
        .expect("next");
    match next.landing {
        Landing::Packet {
            ordinal,
            time,
            byte_position,
            ..
        } => {
            assert_eq!(ordinal, 1);
            assert_eq!(time, 64);
            assert_eq!(byte_position, early_byte(&early) + 34);
        }
        Landing::End => panic!("second block was past the end"),
    }
    let _ = early;
}

fn early_byte(landing: &cutlass_container::SeekLanding) -> u64 {
    match landing.landing {
        Landing::Packet { byte_position, .. } => byte_position,
        Landing::End => panic!("missing first block"),
    }
}

#[test]
fn mace_and_gsm_use_their_block_sizes() {
    let mac3 = form(
        b"AIFC",
        &[
            comm(1, 6, 8, 8_000, Some(*b"MAC3")),
            ssnd(0, 0, &[0xaa, 0xbb]),
        ],
    );
    let mut demux = open(&mac3);
    let packet = read_packets(&mut demux).pop().expect("packet");
    assert_eq!(packet.bytes(), &[0xaa, 0xbb]);
    assert_eq!(packet.timestamp().duration(), Some(6));

    let mac6 = form(
        b"AIFC",
        &[comm(1, 6, 8, 8_000, Some(*b"MAC6")), ssnd(0, 0, &[0xcc])],
    );
    let mut demux = open(&mac6);
    let packet = read_packets(&mut demux).pop().expect("packet");
    assert_eq!(packet.bytes(), &[0xcc]);
    assert_eq!(packet.timestamp().duration(), Some(6));

    let gsm = vec![0x7e; 33];
    let file = form(
        b"AIFC",
        &[comm(1, 160, 0, 8_000, Some(*b"GSM ")), ssnd(0, 0, &gsm)],
    );
    let mut demux = open(&file);
    let packet = read_packets(&mut demux).pop().expect("packet");
    assert_eq!(packet.bytes(), gsm.as_slice());
    assert_eq!(packet.timestamp().duration(), Some(160));
}

#[test]
fn an_unpacketized_compression_is_named_and_refused() {
    let file = form(
        b"AIFC",
        &[comm(1, 1, 16, 8_000, Some(*b"QDM2")), ssnd(0, 0, &[0, 1])],
    );
    let error = open_err(&file);
    assert!(error.to_string().contains("QDM2"));
    let partial = form(
        b"AIFC",
        &[comm(1, 63, 16, 8_000, Some(*b"ima4")), ssnd(0, 0, &[0; 34])],
    );
    assert!(open_err(&partial).to_string().contains("whole number"));
}

#[test]
fn cancel_stops_the_next_read() {
    let mut demux = open(&pcm_file(&[0, 1]));
    demux.cancel();
    assert!(matches!(demux.read_packet(), Err(ReadError::Cancelled)));
}

#[test]
fn a_mux_round_trip_keeps_big_endian_pcm_as_aiff() {
    let frames: [&[u8]; 2] = [&[0x00, 0x0a], &[0x00, 0x0b]];
    let bytes = mux_frames([1, 1, 0], 1, 48_000, &frames);
    assert_eq!(&bytes[0..4], b"FORM");
    assert_eq!(&bytes[8..12], b"AIFF");
    assert!(!bytes.windows(4).any(|window| window == b"sowt"));
    let mut demux = open(&bytes);
    assert!(!demux.is_aifc());
    assert_eq!(demux.streams()[0].params().extradata(), &[1, 1, 0]);
    let packets = read_packets(&mut demux);
    assert_eq!(packets.len(), 1);
    assert_eq!(packets[0].bytes(), [frames[0], frames[1]].concat());
    assert_eq!(packets[0].timestamp().duration(), Some(2));
}

#[test]
fn sowt_and_float_are_written_as_aifc() {
    let sowt = mux_frames([1, 0, 0], 1, 48_000, &[&[0x01, 0x00]]);
    assert_eq!(&sowt[8..12], b"AIFC");
    assert!(sowt.windows(4).any(|window| window == b"sowt"));
    assert!(sowt.windows(4).any(|window| window == b"FVER"));
    let mut demux = open(&sowt);
    assert_eq!(demux.skipped_chunks(), 1);
    assert_eq!(demux.streams()[0].params().extradata(), &[1, 0, 0]);
    assert_eq!(read_packets(&mut demux)[0].bytes(), &[0x01, 0x00]);

    let sample = 1.0f32.to_be_bytes();
    let float = mux_frames([4, 1, 0], 1, 48_000, &[&sample]);
    assert!(float.windows(4).any(|window| window == b"fl32"));
    assert_eq!(open(&float).streams()[0].params().extradata(), &[4, 1, 0]);

    let wide = 1.0f64.to_be_bytes();
    let fl64 = mux_frames([5, 1, 0], 1, 48_000, &[&wide]);
    assert!(fl64.windows(4).any(|window| window == b"fl64"));
}

#[test]
fn an_empty_mux_opens_and_has_no_packets() {
    let bytes = mux_frames([1, 1, 0], 1, 48_000, &[]);
    let mut demux = open(&bytes);
    assert_eq!(demux.duration_samples(), 0);
    assert!(demux.read_packet().expect("read").is_none());
    let error = demux
        .seek(SeekTo {
            track: 0,
            time: 0,
            end: None,
        })
        .expect_err("empty");
    assert!(matches!(error, ReadError::Seek(SeekError::Empty)));
}

#[test]
fn a_duration_mismatch_does_not_write_a_file() {
    let mut mux = AiffMux::new(Cursor::new(Vec::new()));
    add_pcm(&mut mux, [1, 1, 0], 1, 48_000);
    write_frame(&mut mux, &[0, 1], 0, 48_000);
    let failed = mux
        .finish(&[TrackDuration {
            track: TrackId::new(0),
            timescale: Timescale::new(48_000),
            ticks: 5,
        }])
        .expect_err("duration");
    assert!(matches!(
        failed.reason(),
        MuxError::DurationMismatch { track: 0 }
    ));
    assert!(failed.durations().is_none());
    assert!(mux.writer().get_ref().is_empty());
}

#[test]
fn mux_rejects_a_bad_stream_before_any_bytes() {
    let mut mux = AiffMux::new(Cursor::new(Vec::new()));
    let params =
        StreamParams::try_audio(StreamCodec::Known(CodecId::Pcm), 48_000, 1, vec![4, 0, 0])
            .expect("params");
    let error = mux
        .add_stream(NewStream {
            params,
            timescale: Timescale::new(48_000),
            language: None,
        })
        .expect_err("endian");
    assert!(error.to_string().contains("big-endian"));

    let mut mux = AiffMux::new(Cursor::new(Vec::new()));
    let params = StreamParams::try_audio(StreamCodec::Known(CodecId::Flac), 48_000, 1, vec![])
        .expect("flac");
    let error = mux
        .add_stream(NewStream {
            params,
            timescale: Timescale::new(48_000),
            language: None,
        })
        .expect_err("flac");
    assert!(matches!(error, MuxError::Rejected { .. }));

    let mut mux = AiffMux::new(Cursor::new(Vec::new()));
    let unknown = UnknownCodec::new(b"ulaw").expect("tag");
    let params =
        StreamParams::try_audio(StreamCodec::Unknown(unknown), 48_000, 1, vec![]).expect("unknown");
    let error = mux
        .add_stream(NewStream {
            params,
            timescale: Timescale::new(48_000),
            language: None,
        })
        .expect_err("unknown");
    assert!(matches!(error, MuxError::UnknownCodec(_)));
}

#[test]
fn a_short_packet_and_a_second_finish_fail() {
    let mut mux = AiffMux::new(Cursor::new(Vec::new()));
    add_pcm(&mut mux, [1, 1, 0], 1, 8_000);
    let packet = Packet::try_new(
        0,
        vec![0x00],
        Timestamp::try_new(Some(0), Some(0), Some(1)).expect("time"),
        Timescale::new(8_000),
        true,
    )
    .expect("packet");
    let error = mux.write_packet(&packet).expect_err("short");
    assert!(error.to_string().contains("one sample frame"));
    assert!(mux.writer().get_ref().is_empty());

    let bytes = mux_frames([1, 1, 0], 2, 8_000, &[&[0, 1, 0, 2]]);
    let mut demux = open(&bytes);
    assert_eq!(demux.channels(), 2);
    assert_eq!(read_packets(&mut demux)[0].bytes().len(), 4);

    let mut mux = AiffMux::new(Cursor::new(Vec::new()));
    add_pcm(&mut mux, [1, 1, 0], 1, 8_000);
    let duration = [TrackDuration {
        track: TrackId::new(0),
        timescale: Timescale::new(8_000),
        ticks: 0,
    }];
    mux.finish(&duration).expect("first");
    let again = mux.finish(&duration).expect_err("second");
    assert!(matches!(again.reason(), MuxError::AlreadyFinished));
}

#[test]
fn cancel_and_a_negative_duration_write_nothing() {
    let mut mux = AiffMux::new(Cursor::new(Vec::new()));
    add_pcm(&mut mux, [1, 1, 0], 1, 8_000);
    mux.cancel();
    let failed = mux
        .finish(&[TrackDuration {
            track: TrackId::new(0),
            timescale: Timescale::new(8_000),
            ticks: 0,
        }])
        .expect_err("cancel");
    assert!(matches!(failed.reason(), MuxError::Cancelled));
    assert!(mux.writer().get_ref().is_empty());

    let mut mux = AiffMux::new(Cursor::new(Vec::new()));
    add_pcm(&mut mux, [1, 1, 0], 1, 8_000);
    let failed = mux
        .finish(&[TrackDuration {
            track: TrackId::new(0),
            timescale: Timescale::new(8_000),
            ticks: -1,
        }])
        .expect_err("negative");
    assert!(matches!(failed.reason(), MuxError::NegativeDuration));
    assert!(mux.writer().get_ref().is_empty());
}

#[test]
fn mutated_bytes_fail_closed() {
    let original = pcm_file(&[0, 1, 0, 2, 0, 3, 0, 4]);
    let mut bytes = original.clone();
    for index in 0..original.len() {
        bytes[index] ^= 0xa5;
        let len = u64::try_from(bytes.len()).expect("len");
        if let Ok(mut demux) = AiffDemux::open(Cursor::new(bytes.clone()), len) {
            while let Ok(Some(_)) = demux.read_packet() {}
            let _ = demux.seek(SeekTo {
                track: 0,
                time: 1,
                end: None,
            });
        }
        let _ = AiffDemux::open(Cursor::new(bytes.clone()), 4);
        bytes[index] = original[index];
    }
    for len in 0..original.len() {
        let _ = AiffDemux::open(
            Cursor::new(original[..len].to_vec()),
            u64::try_from(len).expect("prefix"),
        );
    }
}

#[test]
fn the_support_matrix_names_each_row_once() {
    let mut names = Vec::new();
    for feature in FEATURES {
        assert!(!names.contains(&feature.name), "{}", feature.name);
        names.push(feature.name);
    }
    let row = |name: &str| {
        FEATURES
            .iter()
            .find(|feature| feature.name == name)
            .expect(name)
    };
    assert!(row("aiff").demux && row("aiff").mux);
    assert!(row("aifc").demux && row("aifc").mux);
    assert!(row("pcm-integer-be").demux && row("pcm-integer-be").mux);
    assert!(row("pcm-integer-le").demux && row("pcm-integer-le").mux);
    assert!(row("pcm-float").demux && row("pcm-float").mux);
    assert!(row("pcm-8").demux && row("pcm-8").mux);
    assert!(row("alaw-ulaw").demux && !row("alaw-ulaw").mux);
    assert!(row("ima4").demux && !row("ima4").mux);
    assert!(row("mace").demux && !row("mace").mux);
    assert!(row("gsm").demux && !row("gsm").mux);
    assert!(!row("other-compression").demux && !row("other-compression").mux);
    assert!(row("ssnd-offset").demux && !row("ssnd-offset").mux);
    assert!(row("unknown-chunk").demux && !row("unknown-chunk").mux);
}
