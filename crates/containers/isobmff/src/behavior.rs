//! Demux and mux behavior that does not depend on the muxer agreeing with itself
//! for every row. Hand-built files cover `stco`, `stz2`, an edit list, an empty
//! sync table, and hostile boxes. Mux round trips cover the writer.

use crate::{
    CodecId, Demux, Edit, Error, FileBrand, IsoBmff, IsoBmffFile, IsoBmffMux, MediaKind, Mux,
    MuxOptions, Packet, SliceSource, StreamParams, Timescale,
};
use std::io::{Cursor, Seek, SeekFrom, Write};

fn video() -> StreamParams {
    let mut params = StreamParams::video(CodecId::H264, Timescale(30), 16, 8);
    params.extradata = vec![1, 66, 0, 10];
    params.language = *b"eng";
    params
}

fn audio() -> StreamParams {
    let mut params = StreamParams::audio(
        CodecId::Aac,
        Timescale(48_000),
        48_000,
        2,
        16,
        Default::default(),
    );
    params.extradata = vec![0x12, 0x10];
    params
}

fn packet(dts: i64, pts: i64, duration: u32, payload: &[u8], keyframe: bool, scale: u32) -> Packet {
    Packet {
        track_id: 0,
        payload: payload.to_vec(),
        dts,
        pts,
        duration,
        timescale: Timescale(scale),
        keyframe,
    }
}

fn write_movie(options: MuxOptions, tracks: Vec<(StreamParams, Vec<Packet>)>) -> Vec<u8> {
    let mut mux = IsoBmffMux::new(Cursor::new(Vec::new()), options);
    let mut queued = Vec::new();
    for (params, packets) in tracks {
        let id = mux.add_stream(&params).expect("stream");
        queued.push((id, params.timescale, packets));
    }
    for (id, scale, packets) in queued {
        for mut packet in packets {
            packet.track_id = id;
            packet.timescale = scale;
            mux.write_packet(&packet).expect("packet");
        }
    }
    mux.finish_into().expect("finish").into_inner()
}

fn open(bytes: &[u8]) -> IsoBmff {
    let mut source = SliceSource::new(bytes);
    IsoBmff::open(&mut source).expect("open")
}

fn must_err(bytes: &[u8]) -> Error {
    match IsoBmff::open(&mut SliceSource::new(bytes)) {
        Ok(_) => panic!("opened a file that should fail"),
        Err(err) => err,
    }
}

#[test]
fn ac3_and_eac3_keep_separate_sample_entries() {
    for (codec, entry, config) in [
        (CodecId::Ac3, *b"ac-3", vec![0x11, 0x22, 0x33]),
        (CodecId::Eac3, *b"ec-3", vec![0x44, 0x55, 0x66, 0x77]),
    ] {
        let mut params =
            StreamParams::audio(codec, Timescale(48_000), 48_000, 2, 16, Default::default());
        params.extradata = config.clone();
        let bytes = write_movie(
            MuxOptions::default(),
            vec![(
                params,
                vec![packet(0, 0, 1536, &[0x0B, 0x77], true, 48_000)],
            )],
        );
        let movie = open(&bytes);
        let stream = &movie.streams()[0];
        assert_eq!(stream.params.codec, codec);
        assert_eq!(&stream.params.sample_entry, &entry);
        assert_eq!(stream.params.extradata, config);
        let box_name: &[u8] = if codec == CodecId::Ac3 {
            b"dac3"
        } else {
            b"dec3"
        };
        assert!(bytes.windows(4).any(|window| window == box_name));
        assert_eq!(read_all(&bytes)[0].payload, [0x0B, 0x77]);
    }
}

/// STREAMINFO of a one-second 44.1 kHz mono 16-bit sine as FFmpeg 9.0.2
/// encodes it.
const SINE_STREAMINFO: [u8; 34] = [
    0x04, 0x00, 0x04, 0x00, 0x00, 0x00, 0x55, 0x00, 0x01, 0x87, 0x0a, 0xc4, 0x40, 0xf0, 0x00, 0x00,
    0xac, 0x44, 0xa4, 0x84, 0xb6, 0x60, 0xd9, 0xe0, 0x33, 0xb0, 0x9b, 0xed, 0x9e, 0x68, 0x6a, 0x74,
    0x73, 0xec,
];

fn flac_params(extradata: Vec<u8>) -> StreamParams {
    let mut params = StreamParams::audio(
        CodecId::Flac,
        Timescale(44_100),
        44_100,
        1,
        16,
        Default::default(),
    );
    params.extradata = extradata;
    params
}

/// The payload of the first `kind` box in `bytes`.
fn box_payload<'a>(bytes: &'a [u8], kind: &[u8; 4]) -> &'a [u8] {
    let at = bytes
        .windows(4)
        .position(|window| window == kind)
        .expect("box");
    let size = u32::from_be_bytes(bytes[at - 4..at].try_into().expect("size"));
    &bytes[at + 4..at - 4 + size as usize]
}

#[test]
fn a_flac_entry_holds_a_dfla_box_from_each_form_of_configuration() {
    // `dfLa` is a FullBox, version 0 and flags 0, then the metadata blocks
    // with the last one flagged.
    let mut dfla = vec![0, 0, 0, 0, 0x80, 0, 0, 34];
    dfla.extend_from_slice(&SINE_STREAMINFO);
    let mut native = b"fLaC".to_vec();
    native.extend_from_slice(&dfla[4..]);
    // A Matroska CodecPrivate as FFmpeg writes it, with a comment block.
    let comment = [0x84, 0, 0, 8, 4, 0, 0, 0, b'L', b'a', b'v', b'f'];
    let mut native_comment = native.clone();
    native_comment[4] = 0;
    native_comment.extend_from_slice(&comment);
    let mut dfla_comment = dfla.clone();
    dfla_comment[4] = 0;
    dfla_comment.extend_from_slice(&comment);
    for (config, expected) in [
        (SINE_STREAMINFO.to_vec(), &dfla),
        (native, &dfla),
        (dfla.clone(), &dfla),
        (native_comment, &dfla_comment),
    ] {
        let bytes = write_movie(
            MuxOptions::default(),
            vec![(
                flac_params(config.clone()),
                vec![packet(0, 0, 4096, &[0xFF, 0xF8, 0x69], true, 44_100)],
            )],
        );
        assert_eq!(
            box_payload(&bytes, b"dfLa"),
            expected.as_slice(),
            "{config:x?}"
        );
        let movie = open(&bytes);
        let stream = &movie.streams()[0];
        assert_eq!(stream.params.codec, CodecId::Flac);
        assert_eq!(&stream.params.sample_entry, b"fLaC");
        assert_eq!(&stream.params.extradata, expected);
        assert_eq!(read_all(&bytes)[0].payload, [0xFF, 0xF8, 0x69]);
    }
    // Configuration that is not FLAC's is refused when the track is added
    // or when it arrives later; a track that never got any, at finish.
    let mut mux = IsoBmffMux::new(Cursor::new(Vec::new()), MuxOptions::default());
    let mut version_1 = dfla.clone();
    version_1[0] = 1;
    for bad in [
        vec![1, 2, 3],
        b"OpusHead\x01\x01\x38\x01\x44\xac\0\0\0\0\0".to_vec(),
        dfla[..41].to_vec(),
        version_1,
    ] {
        assert!(
            matches!(
                mux.add_stream(&flac_params(bad.clone())),
                Err(Error::Unsupported { .. })
            ),
            "{bad:x?}"
        );
    }
    let id = mux.add_stream(&flac_params(Vec::new())).expect("stream");
    assert!(matches!(
        mux.set_extradata(id, vec![0; 12]),
        Err(Error::Unsupported { .. })
    ));
    let mut frame = packet(0, 0, 4096, &[0xFF, 0xF8], true, 44_100);
    frame.track_id = id;
    mux.write_packet(&frame).expect("packet");
    assert_eq!(
        mux.finish_into().err(),
        Some(Error::Missing {
            what: "FLAC STREAMINFO"
        })
    );
}

/// STREAMINFO of a one-second 96 kHz stereo 24-bit sine as FFmpeg 9.0.2
/// encodes it.
const HIGH_STREAMINFO: [u8; 34] = [
    0x04, 0x00, 0x04, 0x00, 0x00, 0x03, 0x9d, 0x00, 0x05, 0x11, 0x17, 0x70, 0x03, 0x70, 0x00, 0x01,
    0x77, 0x00, 0xc9, 0x7e, 0xc9, 0x7a, 0x56, 0xa6, 0x1d, 0x7f, 0x07, 0x12, 0x8e, 0x9e, 0xb7, 0xce,
    0xfd, 0x44,
];

#[test]
fn a_flac_entry_states_streaminfo_and_halves_a_rate_above_65535() {
    // The caller's count and depth are not the stream's; STREAMINFO is.
    let mut params = StreamParams::audio(
        CodecId::Flac,
        Timescale(96_000),
        96_000,
        1,
        16,
        Default::default(),
    );
    params.extradata = HIGH_STREAMINFO.to_vec();
    let bytes = write_movie(
        MuxOptions::default(),
        vec![(
            params,
            vec![packet(0, 0, 1024, &[0xFF, 0xF8], true, 96_000)],
        )],
    );
    // Channel count, sample size, and the 16.16 rate as FFmpeg writes them
    // for this stream: 2, 24, and 48000.0, the encapsulation's halving.
    let entry = box_payload(&bytes, b"fLaC");
    assert_eq!(&entry[16..28], &[0, 2, 0, 24, 0, 0, 0, 0, 0xBB, 0x80, 0, 0]);
    // Reading takes the true rate from STREAMINFO, not the entry.
    let movie = open(&bytes);
    let MediaKind::Audio(audio) = movie.streams()[0].params.kind else {
        panic!("a sound track");
    };
    assert_eq!(
        (audio.sample_rate, audio.channels, audio.bits_per_sample),
        (96_000, 2, 24)
    );
}

fn read_all(bytes: &[u8]) -> Vec<Packet> {
    let mut movie = open(bytes);
    let mut source = SliceSource::new(bytes);
    let mut packets = Vec::new();
    while let Some(packet) = movie.read_packet(&mut source).expect("read") {
        packets.push(packet);
    }
    packets
}

#[test]
fn the_shared_demux_returns_the_same_sample_bytes() {
    let bytes = write_movie(
        MuxOptions::default(),
        vec![(video(), vec![packet(0, 3, 1, &[9, 8, 7], true, 30)])],
    );
    let mut file = IsoBmffFile::open(Cursor::new(bytes)).expect("open");
    assert_eq!(
        cutlass_container::Demux::family(&file),
        cutlass_codec::ContainerId::Isobmff
    );
    let streams = cutlass_container::Demux::streams(&file);
    assert_eq!(streams.len(), 1);
    assert_eq!(streams[0].timescale().ticks_per_second(), 30);
    assert_eq!(
        streams[0].params().codec(),
        &cutlass_codec::StreamCodec::Known(cutlass_codec::CodecId::H264)
    );
    assert_eq!(streams[0].params().extradata(), &[1, 66, 0, 10]);
    let before = cutlass_container::Demux::consumed(&file);
    let packet = cutlass_container::Demux::read_packet(&mut file)
        .expect("read")
        .expect("packet");
    assert_eq!(packet.bytes(), &[9, 8, 7]);
    assert_eq!(packet.timestamp().decode(), Some(0));
    assert_eq!(packet.timestamp().presentation(), Some(3));
    assert_eq!(packet.timestamp().duration(), Some(1));
    assert_eq!(packet.timescale().ticks_per_second(), 30);
    assert!(packet.keyframe());
    assert!(cutlass_container::Demux::consumed(&file) > before);
    let consumed = cutlass_container::Demux::consumed(&file);
    let landing = cutlass_container::Demux::seek(
        &mut file,
        cutlass_container::SeekTo {
            track: packet.stream(),
            time: 0,
            end: None,
        },
    )
    .expect("seek");
    assert!(landing.index_used);
    assert!(landing.entries_visited > 0);
    assert_eq!(landing.payload_scans, 0);
    assert_eq!(cutlass_container::Demux::consumed(&file), consumed);
    match landing.landing {
        cutlass_container::Landing::Packet {
            time,
            keyframe,
            byte_position,
            ..
        } => {
            assert_eq!(time, 3);
            assert!(keyframe);
            assert!(byte_position > 0);
        }
        cutlass_container::Landing::End => panic!("seek landed at the end"),
    }
    let again = cutlass_container::Demux::read_packet(&mut file)
        .expect("read")
        .expect("packet");
    assert_eq!(again.bytes(), &[9, 8, 7]);
    let failed = cutlass_container::Demux::seek(
        &mut file,
        cutlass_container::SeekTo {
            track: 99,
            time: 0,
            end: None,
        },
    );
    assert!(matches!(
        failed,
        Err(cutlass_container::ReadError::Seek(
            cutlass_container::SeekError::UnknownTrack
        ))
    ));
}

#[test]
fn moov_after_mdat_round_trips_times_and_bytes() {
    let bytes = write_movie(
        MuxOptions::default(),
        vec![(
            video(),
            vec![
                packet(0, 0, 30, b"one", true, 30),
                packet(30, 30, 30, b"two", true, 30),
            ],
        )],
    );
    assert!(bytes.windows(4).any(|word| word == b"mdat"));
    assert!(bytes.windows(4).any(|word| word == b"moov"));
    let movie = open(&bytes);
    assert_eq!(movie.movie_timescale().get(), 30);
    assert_eq!(movie.brands()[0], *b"isom");
    let stream = &movie.streams()[0];
    assert_eq!(stream.params.codec, CodecId::H264);
    assert_eq!(stream.params.extradata, vec![1, 66, 0, 10]);
    assert_eq!(stream.params.language, *b"eng");
    match stream.params.kind {
        MediaKind::Video(video) => {
            assert_eq!((video.width, video.height), (16, 8));
        }
        MediaKind::Audio(_) | MediaKind::Data => panic!("video track"),
    }
    let packets = read_all(&bytes);
    assert_eq!(packets.len(), 2);
    assert_eq!(packets[0].payload, b"one");
    assert_eq!(packets[1].payload, b"two");
    assert_eq!(packets[0].dts, 0);
    assert_eq!(packets[1].dts, 30);
    assert!(packets[0].keyframe);
}

#[test]
fn moov_before_mdat_matches_the_end_layout() {
    let samples = vec![
        packet(0, 10, 10, b"aaa", true, 30),
        packet(10, 0, 10, b"bbb", false, 30),
        packet(20, 20, 10, b"ccc", true, 30),
    ];
    let early = MuxOptions {
        moov_at_end: false,
        ..MuxOptions::default()
    };
    let first = read_all(&write_movie(early, vec![(video(), samples.clone())]));
    let last = read_all(&write_movie(
        MuxOptions::default(),
        vec![(video(), samples)],
    ));
    assert_eq!(first, last);
    assert_eq!(first[1].pts, 0);
    assert_eq!(first[1].dts, 10);
    assert!(!first[1].keyframe);
}

#[test]
fn an_edit_list_is_exposed_and_not_applied_to_packet_time() {
    let mut mux = IsoBmffMux::new(Cursor::new(Vec::new()), MuxOptions::default());
    let id = mux.add_stream(&video()).unwrap();
    mux.set_edits(
        id,
        vec![Edit {
            segment_duration: 30,
            media_time: Some(30),
            media_rate: 0x0001_0000,
        }],
    )
    .unwrap();
    let mut sample = packet(0, 0, 30, b"pic", true, 30);
    sample.track_id = id;
    mux.write_packet(&sample).unwrap();
    let bytes = mux.finish_into().unwrap().into_inner();
    let movie = open(&bytes);
    let edit = movie.streams()[0].edits[0];
    assert_eq!(edit.media_time, Some(30));
    assert_eq!(edit.segment_duration, 30);
    assert_eq!(read_all(&bytes)[0].dts, 0);
}

#[test]
fn a_caller_movie_timescale_keeps_edit_durations() {
    let mut video = video();
    video.timescale = Timescale(30_000);
    let mut audio = audio();
    audio.timescale = Timescale(44_100);
    let mut mux = IsoBmffMux::new(
        Cursor::new(Vec::new()),
        MuxOptions {
            movie_timescale: Some(1_000),
            ..MuxOptions::default()
        },
    );
    let video_id = mux.add_stream(&video).unwrap();
    let audio_id = mux.add_stream(&audio).unwrap();
    mux.set_edits(
        video_id,
        vec![Edit {
            segment_duration: 1_000,
            media_time: Some(0),
            media_rate: 0x0001_0000,
        }],
    )
    .unwrap();
    let mut picture = packet(0, 0, 3_000, b"v", true, 30_000);
    picture.track_id = video_id;
    mux.write_packet(&picture).unwrap();
    let mut sound = packet(0, 0, 1_024, b"a", true, 44_100);
    sound.track_id = audio_id;
    mux.write_packet(&sound).unwrap();
    let bytes = mux.finish_into().unwrap().into_inner();
    let movie = open(&bytes);
    assert_eq!(movie.movie_timescale().get(), 1_000);
    assert_eq!(movie.streams()[0].edits[0].segment_duration, 1_000);
    assert_eq!(movie.streams()[0].edits[0].media_time, Some(0));
    assert!(movie.streams()[1].edits.is_empty());
    let lcm = write_movie(
        MuxOptions::default(),
        vec![
            (video, vec![packet(0, 0, 3_000, b"v", true, 30_000)]),
            (audio, vec![packet(0, 0, 1_024, b"a", true, 44_100)]),
        ],
    );
    assert_ne!(open(&lcm).movie_timescale().get(), 1_000);
}

#[test]
fn an_unknown_edit_duration_uses_the_media_length() {
    let mut mux = IsoBmffMux::new(
        Cursor::new(Vec::new()),
        MuxOptions {
            movie_timescale: Some(1_000),
            ..MuxOptions::default()
        },
    );
    let mut params = video();
    params.timescale = Timescale(1_000);
    let id = mux.add_stream(&params).unwrap();
    mux.set_edits(
        id,
        vec![Edit {
            segment_duration: 0,
            media_time: Some(40),
            media_rate: 0x0001_0000,
        }],
    )
    .unwrap();
    let mut sample = packet(0, 0, 1_000, b"pic", true, 1_000);
    sample.track_id = id;
    mux.write_packet(&sample).unwrap();
    let bytes = mux.finish_into().unwrap().into_inner();
    let edit = open(&bytes).streams()[0].edits[0];
    assert_eq!(edit.segment_duration, 1_000);
    assert_eq!(edit.media_time, Some(40));
}

#[test]
fn a_zero_movie_timescale_is_rejected() {
    let mut mux = IsoBmffMux::new(
        Cursor::new(Vec::new()),
        MuxOptions {
            movie_timescale: Some(0),
            ..MuxOptions::default()
        },
    );
    let id = mux.add_stream(&video()).unwrap();
    let mut sample = packet(0, 0, 30, b"v", true, 30);
    sample.track_id = id;
    mux.write_packet(&sample).unwrap();
    assert_eq!(
        mux.finish().unwrap_err(),
        Error::Unsupported {
            what: "movie timescale 0",
        }
    );
}

#[test]
fn interleaved_tracks_read_in_file_order() {
    let mut mux = IsoBmffMux::new(Cursor::new(Vec::new()), MuxOptions::default());
    let video_id = mux.add_stream(&video()).unwrap();
    let audio_id = mux.add_stream(&audio()).unwrap();
    for (id, scale, sample) in [
        (video_id, 30, packet(0, 0, 30, b"V0", true, 30)),
        (audio_id, 48_000, packet(0, 0, 1024, b"A0", true, 48_000)),
        (video_id, 30, packet(30, 30, 30, b"V1", true, 30)),
    ] {
        let mut sample = sample;
        sample.track_id = id;
        sample.timescale = Timescale(scale);
        mux.write_packet(&sample).unwrap();
    }
    let bytes = mux.finish_into().unwrap().into_inner();
    let packets = read_all(&bytes);
    let payloads: Vec<_> = packets
        .iter()
        .map(|packet| packet.payload.as_slice())
        .collect();
    assert_eq!(
        payloads,
        [b"V0".as_slice(), b"A0".as_slice(), b"V1".as_slice()]
    );
    assert!(
        packets
            .iter()
            .any(|packet| packet.timescale.get() == 48_000)
    );
    assert_eq!(open(&bytes).brands()[0], *b"isom");
}

#[test]
fn brands_select_the_file_type() {
    for (brand, major) in [
        (FileBrand::Mov, *b"qt  "),
        (FileBrand::M4a, *b"M4A "),
        (FileBrand::M4v, *b"M4V "),
        (FileBrand::ThreeGp, *b"3gp4"),
    ] {
        let options = MuxOptions {
            brand,
            ..MuxOptions::default()
        };
        let bytes = write_movie(
            options,
            vec![(video(), vec![packet(0, 0, 30, b"x", true, 30)])],
        );
        assert_eq!(open(&bytes).brands()[0], major, "{brand:?}");
        assert!(crate::probe(&bytes));
    }
}

#[test]
fn seek_lands_on_a_sync_sample_that_displays_at_or_before_the_time() {
    // Decode order K0 P B B K4 P B B, where each keyframe displays 20 ticks
    // after it decodes. Display time 35 decodes at 30, so a decode-time
    // search lands on K4, which displays at 60.
    let bytes = write_movie(
        MuxOptions::default(),
        vec![(
            video(),
            vec![
                packet(0, 20, 10, b"K0", true, 30),
                packet(10, 50, 10, b"P1", false, 30),
                packet(20, 30, 10, b"B2", false, 30),
                packet(30, 40, 10, b"B3", false, 30),
                packet(40, 60, 10, b"K4", true, 30),
                packet(50, 90, 10, b"P5", false, 30),
                packet(60, 70, 10, b"B6", false, 30),
                packet(70, 80, 10, b"B7", false, 30),
            ],
        )],
    );
    let mut movie = open(&bytes);
    let mut source = SliceSource::new(&bytes);
    let at = movie.seek(&mut source, 1, 45).unwrap();
    assert_eq!(at.dts, 0);
    assert_eq!(
        movie.read_packet(&mut source).unwrap().unwrap().payload,
        b"K0"
    );
    let at = movie.seek(&mut source, 1, 65).unwrap();
    assert_eq!(at.dts, 40);
    // P5 decodes last but displays from 90 to 100, after the last decode
    // time ends at 80: a time in that span still lands on K4.
    let at = movie.seek(&mut source, 1, 85).unwrap();
    assert_eq!(at.dts, 40);
    assert_eq!(
        movie.read_packet(&mut source).unwrap().unwrap().payload,
        b"K4"
    );
}

#[test]
fn seek_lands_on_the_sync_sample_at_or_before_the_time() {
    let bytes = write_movie(
        MuxOptions::default(),
        vec![(
            video(),
            vec![
                packet(0, 0, 10, b"K0", true, 30),
                packet(10, 10, 10, b"D1", false, 30),
                packet(20, 20, 10, b"K2", true, 30),
            ],
        )],
    );
    let mut movie = open(&bytes);
    let mut source = SliceSource::new(&bytes);
    let at = movie.seek(&mut source, 1, 15).unwrap();
    assert_eq!(at.dts, 0);
    assert!(at.keyframe);
    assert!(at.used_index);
    assert_eq!(at.preroll, 1);
    assert_eq!(
        movie.read_packet(&mut source).unwrap().unwrap().payload,
        b"K0"
    );

    let at = movie.seek(&mut source, 1, 20).unwrap();
    assert_eq!(at.dts, 20);
    assert_eq!(at.preroll, 0);
    assert_eq!(
        movie.read_packet(&mut source).unwrap().unwrap().payload,
        b"K2"
    );

    let at = movie.seek(&mut source, 1, -5).unwrap();
    assert_eq!(at.dts, 0);
    let end = movie.seek(&mut source, 1, 1_000).unwrap();
    assert!(!end.keyframe);
    assert!(movie.read_packet(&mut source).unwrap().is_none());
}

#[test]
fn a_failed_seek_leaves_the_next_packet() {
    let bytes = write_movie(
        MuxOptions::default(),
        vec![(video(), vec![packet(0, 0, 30, b"stay", true, 30)])],
    );
    let mut movie = open(&bytes);
    let mut source = SliceSource::new(&bytes);
    let err = movie.seek(&mut source, 99, 0).unwrap_err();
    assert_eq!(err, Error::Missing { what: "track" });
    assert_eq!(
        movie.read_packet(&mut source).unwrap().unwrap().payload,
        b"stay"
    );
}

#[test]
fn a_local_fragmented_recording_keeps_the_sample_duration() {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../local-files/GOOGLE IS BACK! (Gemini 3.8 Flash).mp4");
    if !path.is_file() {
        eprintln!("skipped: the fragmented sample is not in ../local-files");
        return;
    }
    let mut source = crate::FileSource::open(&path).expect("open");
    let mut movie = IsoBmff::open(&mut source).expect("movie");
    let video = movie
        .streams()
        .iter()
        .find(|stream| matches!(stream.params.kind, MediaKind::Video(_)))
        .expect("video");
    let audio = movie
        .streams()
        .iter()
        .find(|stream| matches!(stream.params.kind, MediaKind::Audio(_)))
        .expect("audio");
    assert_eq!(video.params.duration_ticks, 30_303_273);
    assert_eq!(audio.params.duration_ticks, 44_549_568);
    let track = video.params.track_id;
    let at = movie.seek(&mut source, track, 0).expect("seek");
    assert!(at.keyframe);
    let packet = movie
        .read_packet(&mut source)
        .expect("read")
        .expect("packet");
    assert!(!packet.payload.is_empty());
    let mid = movie
        .seek(&mut source, track, 15_000_000)
        .expect("seek mid");
    assert!(mid.dts <= 15_000_000);
    assert!(movie.read_packet(&mut source).expect("read").is_some());
}

#[test]
fn a_fragmented_file_uses_sample_time_when_the_header_duration_is_empty() {
    let options = MuxOptions {
        fragmented: true,
        samples_per_fragment: 1,
        ..MuxOptions::default()
    };
    let bytes = write_movie(
        options,
        vec![
            (
                video(),
                vec![
                    packet(0, 0, 10, b"V0", true, 30),
                    packet(10, 10, 10, b"V1", true, 30),
                ],
            ),
            (
                audio(),
                vec![
                    packet(0, 0, 1_024, b"A0", true, 48_000),
                    packet(1_024, 1_024, 1_024, b"A1", true, 48_000),
                ],
            ),
        ],
    );
    let movie = open(&bytes);
    let video_duration = movie
        .streams()
        .iter()
        .find(|stream| matches!(stream.params.kind, MediaKind::Video(_)))
        .map(|stream| stream.params.duration_ticks);
    let audio_duration = movie
        .streams()
        .iter()
        .find(|stream| matches!(stream.params.kind, MediaKind::Audio(_)))
        .map(|stream| stream.params.duration_ticks);
    assert_eq!(video_duration, Some(20));
    assert_eq!(audio_duration, Some(2_048));
    let mut source = SliceSource::new(&bytes);
    let mut movie = open(&bytes);
    let at = movie.seek(&mut source, 1, 15).unwrap();
    assert_eq!(at.dts, 10);
    assert_eq!(
        movie.read_packet(&mut source).unwrap().unwrap().payload,
        b"V1"
    );
}

#[test]
fn fragmented_seek_crosses_to_the_sync_sample() {
    let options = MuxOptions {
        fragmented: true,
        samples_per_fragment: 1,
        ..MuxOptions::default()
    };
    let bytes = write_movie(
        options,
        vec![(
            video(),
            vec![
                packet(0, 0, 10, b"K0", true, 30),
                packet(10, 10, 10, b"D1", false, 30),
                packet(20, 20, 10, b"K2", true, 30),
            ],
        )],
    );
    assert_eq!(open(&bytes).brands()[0], *b"iso5");
    let packets = read_all(&bytes);
    assert_eq!(packets[1].payload, b"D1");
    assert_eq!(packets[1].dts, 10);
    let mut movie = open(&bytes);
    let mut source = SliceSource::new(&bytes);
    let at = movie.seek(&mut source, 1, 15).unwrap();
    assert_eq!(at.dts, 0);
    assert!(at.keyframe);
    assert_eq!(
        movie.read_packet(&mut source).unwrap().unwrap().payload,
        b"K0"
    );
    assert_eq!(
        movie.read_packet(&mut source).unwrap().unwrap().payload,
        b"D1"
    );
}

#[test]
fn a_fragment_keeps_the_caller_interleave() {
    let mut mux = IsoBmffMux::new(
        Cursor::new(Vec::new()),
        MuxOptions {
            fragmented: true,
            samples_per_fragment: 4,
            ..MuxOptions::default()
        },
    );
    let video_id = mux.add_stream(&video()).unwrap();
    let audio_id = mux.add_stream(&audio()).unwrap();
    let mut samples = [
        (video_id, packet(0, 0, 30, b"V0", true, 30)),
        (audio_id, packet(0, 2, 1_024, b"A0", true, 48_000)),
        (video_id, packet(30, 31, 30, b"V1", false, 30)),
        (audio_id, packet(1_024, 1_025, 1_024, b"A1", true, 48_000)),
    ];
    for (id, sample) in &mut samples {
        sample.track_id = *id;
        mux.write_packet(sample).unwrap();
    }
    let bytes = mux.finish_into().unwrap().into_inner();
    let packets = read_all(&bytes);
    let payloads: Vec<_> = packets
        .iter()
        .map(|packet| packet.payload.as_slice())
        .collect();
    assert_eq!(payloads, [b"V0".as_slice(), b"A0", b"V1", b"A1"]);
    assert_eq!(packets[1].pts - packets[1].dts, 2);
    assert_eq!(packets[2].pts - packets[2].dts, 1);
}

#[test]
fn dropping_the_muxer_does_not_write_the_index() {
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut mux = IsoBmffMux::new(&mut cursor, MuxOptions::default());
        let id = mux.add_stream(&video()).unwrap();
        let mut sample = packet(0, 0, 30, b"abcd", true, 30);
        sample.track_id = id;
        mux.write_packet(&sample).unwrap();
    }
    let bytes = cursor.into_inner();
    assert!(bytes.windows(4).any(|word| word == b"mdat"));
    assert!(!bytes.windows(4).any(|word| word == b"moov"));
    assert_eq!(must_err(&bytes), Error::HostileSize { at: 28, claimed: 0 });
}

#[test]
fn the_writer_rejects_a_broken_timeline_and_a_foreign_packet() {
    let mut mux = IsoBmffMux::new(Cursor::new(Vec::new()), MuxOptions::default());
    let id = mux.add_stream(&video()).unwrap();
    let mut sample = packet(5, 5, 30, b"late", true, 30);
    sample.track_id = id;
    assert!(matches!(
        mux.write_packet(&sample),
        Err(Error::Unsupported { .. })
    ));
    sample.dts = 0;
    sample.pts = 0;
    sample.timescale = Timescale(1);
    assert!(matches!(
        mux.write_packet(&sample),
        Err(Error::Unsupported { .. })
    ));
    let mut zero = video();
    zero.timescale = Timescale(0);
    assert!(mux.add_stream(&zero).is_err());
}

/// A writer that refuses the payload once, then accepts every later write.
struct FailPayload {
    inner: Cursor<Vec<u8>>,
    armed: bool,
}

impl Write for FailPayload {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if self.armed && buf == b"payl" {
            self.armed = false;
            return Err(std::io::Error::other("payload"));
        }
        self.inner.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

impl Seek for FailPayload {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.inner.seek(pos)
    }
}

#[test]
fn a_failed_payload_write_keeps_the_decode_time() {
    let mut mux = IsoBmffMux::new(
        FailPayload {
            inner: Cursor::new(Vec::new()),
            armed: true,
        },
        MuxOptions::default(),
    );
    let id = mux.add_stream(&video()).unwrap();
    let mut sample = packet(0, 0, 30, b"payl", true, 30);
    sample.track_id = id;
    assert!(matches!(mux.write_packet(&sample), Err(Error::Io { .. })));
    mux.write_packet(&sample).unwrap();
    let bytes = mux.finish_into().unwrap().inner.into_inner();
    let packets = read_all(&bytes);
    assert_eq!(packets.len(), 1);
    assert_eq!(packets[0].payload, b"payl");
    assert_eq!(packets[0].dts, 0);
}

#[test]
fn an_unknown_codec_still_returns_its_packets() {
    let mut params = StreamParams::video(CodecId::Unknown(*b"zzzz"), Timescale(1), 2, 2);
    params.sample_entry = *b"zzzz";
    let bytes = write_movie(
        MuxOptions::default(),
        vec![(params, vec![packet(0, 0, 1, b"raw", true, 1)])],
    );
    let movie = open(&bytes);
    assert_eq!(movie.streams()[0].params.codec, CodecId::Unknown(*b"zzzz"));
    assert_eq!(read_all(&bytes)[0].payload, b"raw");
}

#[test]
fn probe_and_open_reject_the_wrong_family_and_a_short_header() {
    assert!(!crate::probe(b""));
    assert!(!crate::probe(b"RIFF____"));
    assert_eq!(must_err(b""), Error::Truncated { at: 0, needed: 8 });
    assert_eq!(must_err(b"RIFF____"), Error::NotThisFamily);
    let unknown = box_of(b"ftyp", b"xxxx\0\0\0\0");
    assert!(matches!(
        IsoBmff::open(&mut SliceSource::new(&unknown)),
        Err(Error::UnsupportedBrand { .. })
    ));
}

#[test]
fn a_hand_built_stco_file_keeps_chunk_samples_edits_and_sync() {
    let bytes = hand_built(HandBuilt {
        wide_offsets: false,
        compact_sizes: false,
        sync: SyncTable::FirstOnly,
        negative_cts: true,
        version0_cts: false,
        edit: true,
        external: false,
        outside: false,
    });
    let movie = open(&bytes);
    let edit = &movie.streams()[0].edits[0];
    assert_eq!(edit.media_time, Some(1000));
    assert!(edit.media_rate == 0x0001_0000);
    let packets = read_all(&bytes);
    assert_eq!(packets.len(), 2);
    assert_eq!(packets[0].payload, b"abc");
    assert_eq!(packets[1].payload, b"WXYZ");
    assert_eq!(packets[0].dts, 0);
    assert_eq!(packets[1].dts, 1000);
    assert_eq!(packets[0].pts, 1000);
    assert_eq!(packets[1].pts, 0);
    assert!(packets[0].keyframe);
    assert!(!packets[1].keyframe);
    let mut movie = open(&bytes);
    let mut source = SliceSource::new(&bytes);
    let at = movie.seek(&mut source, 1, 1500).unwrap();
    assert_eq!(at.dts, 0);
    assert_eq!(at.preroll, 1);
}

#[test]
fn a_version_0_composition_table_keeps_a_negative_offset() {
    let bytes = hand_built(HandBuilt {
        wide_offsets: false,
        compact_sizes: false,
        sync: SyncTable::FirstOnly,
        negative_cts: true,
        version0_cts: true,
        edit: false,
        external: false,
        outside: false,
    });
    let packets = read_all(&bytes);
    assert_eq!(packets[0].pts - packets[0].dts, 1000);
    assert_eq!(packets[1].pts - packets[1].dts, -1000);
    let mut mux = IsoBmffMux::new(Cursor::new(Vec::new()), MuxOptions::default());
    let params = open(&bytes).streams()[0].params.clone();
    let id = mux.add_stream(&params).unwrap();
    for packet in &packets {
        let mut packet = packet.clone();
        packet.track_id = id;
        mux.write_packet(&packet).unwrap();
    }
    let written = mux.finish_into().unwrap().into_inner();
    let again = read_all(&written);
    assert_eq!(again[1].pts - again[1].dts, -1000);
}

#[test]
fn compact_sizes_and_wide_offsets_read_the_same_samples() {
    let bytes = hand_built(HandBuilt {
        wide_offsets: true,
        compact_sizes: true,
        sync: SyncTable::Absent,
        negative_cts: false,
        version0_cts: false,
        edit: false,
        external: false,
        outside: false,
    });
    let packets = read_all(&bytes);
    assert!(packets.iter().all(|packet| packet.keyframe));
    assert_eq!(packets[0].payload, b"abc");
    assert_eq!(packets[1].payload.len(), 4);
    assert_eq!(packets[1].payload, b"WXYZ");
}

#[test]
fn a_display_matrix_is_a_clockwise_quarter_turn_or_none() {
    let one = 1 << 16;
    let full = 1 << 30;
    let identity = identity_matrix();
    let spec = HandBuilt {
        wide_offsets: false,
        compact_sizes: false,
        sync: SyncTable::Absent,
        negative_cts: false,
        version0_cts: false,
        edit: false,
        external: false,
        outside: false,
    };
    let cases = [
        (
            [0, one, 0, -one, 0, 0, 0, 0, full],
            cutlass_container::DisplayQuarter::Clockwise90,
        ),
        (
            [-one, 0, 0, 0, -one, 0, 0, 0, full],
            cutlass_container::DisplayQuarter::Half,
        ),
        (
            [0, -one, 0, one, 0, 0, 0, 0, full],
            cutlass_container::DisplayQuarter::Clockwise270,
        ),
        (identity, cutlass_container::DisplayQuarter::Zero),
        (
            [-one, 0, 0, 0, one, 0, 0, 0, full],
            cutlass_container::DisplayQuarter::Zero,
        ),
    ];
    for (track, expect) in cases {
        let bytes = hand_built_matrices(spec, identity, track);
        assert_eq!(open(&bytes).streams()[0].display, expect);
        let file = IsoBmffFile::open(Cursor::new(bytes)).expect("open");
        assert_eq!(
            cutlass_container::Demux::streams(&file)[0].display(),
            expect
        );
    }
    let wiped = hand_built_matrices(spec, [0; 9], [0, one, 0, -one, 0, 0, 0, 0, full]);
    assert_eq!(
        open(&wiped).streams()[0].display,
        cutlass_container::DisplayQuarter::Zero
    );
    let written = write_movie(
        MuxOptions::default(),
        vec![(video(), vec![packet(0, 0, 1, &[1], true, 30)])],
    );
    assert_eq!(
        open(&written).streams()[0].display,
        cutlass_container::DisplayQuarter::Zero
    );
}

#[test]
fn an_empty_sync_table_can_be_read_and_cannot_be_seeked() {
    let bytes = hand_built(HandBuilt {
        wide_offsets: false,
        compact_sizes: false,
        sync: SyncTable::Empty,
        negative_cts: false,
        version0_cts: false,
        edit: false,
        external: false,
        outside: false,
    });
    assert_eq!(read_all(&bytes).len(), 2);
    let mut movie = open(&bytes);
    let mut source = SliceSource::new(&bytes);
    let err = movie.seek(&mut source, 1, 0).unwrap_err();
    assert!(matches!(err, Error::SeekLimited { .. }));
    assert_eq!(
        movie.read_packet(&mut source).unwrap().unwrap().payload,
        b"abc"
    );
}

#[test]
fn a_sample_outside_mdat_and_an_external_url_fail_closed() {
    let outside = hand_built(HandBuilt {
        wide_offsets: false,
        compact_sizes: false,
        sync: SyncTable::Absent,
        negative_cts: false,
        version0_cts: false,
        edit: false,
        external: false,
        outside: true,
    });
    let mut movie = open(&outside);
    let err = movie
        .read_packet(&mut SliceSource::new(&outside))
        .unwrap_err();
    assert!(matches!(err, Error::SampleExtendsPastMedia { .. }));

    let external = hand_built(HandBuilt {
        wide_offsets: false,
        compact_sizes: false,
        sync: SyncTable::Absent,
        negative_cts: false,
        version0_cts: false,
        edit: false,
        external: true,
        outside: false,
    });
    assert_eq!(must_err(&external), Error::ExternalReference);
}

#[test]
fn hostile_size_and_deep_wave_boxes_are_errors() {
    let hostile = [0, 0, 0, 40, b'm', b'o', b'o', b'v'];
    assert!(matches!(
        IsoBmff::open(&mut SliceSource::new(&hostile)),
        Err(Error::HostileSize { .. })
    ));
    let nested = nested_wave_movie(40);
    assert!(matches!(
        IsoBmff::open(&mut SliceSource::new(&nested)),
        Err(Error::Nesting { .. })
    ));
}

#[test]
fn durations_accumulate_in_the_file_timescale() {
    let mut samples = Vec::new();
    let mut dts = 0i64;
    for duration in [1u32, 2, 2, 5, 1, 8, 3] {
        samples.push(packet(
            dts,
            dts,
            duration,
            &[u8::try_from(duration).unwrap()],
            true,
            1000,
        ));
        dts += i64::from(duration);
    }
    let mut params = video();
    params.timescale = Timescale(1000);
    let packets = read_all(&write_movie(MuxOptions::default(), vec![(params, samples)]));
    let mut expect = 0i64;
    for packet in packets {
        assert_eq!(packet.dts, expect);
        assert_eq!(packet.pts, expect);
        expect += i64::from(packet.duration);
    }
    assert_eq!(expect, 1 + 2 + 2 + 5 + 1 + 8 + 3);
}

#[test]
fn a_heif_item_is_one_packet() {
    let tile = b"hevc-tile";
    let bytes = heif_item(tile);
    assert!(crate::probe(&bytes));
    let movie = open(&bytes);
    assert_eq!(movie.streams()[0].params.codec, CodecId::Hevc);
    assert_eq!(movie.streams()[0].params.timescale.get(), 1);
    let packets = read_all(&bytes);
    assert_eq!(packets.len(), 1);
    assert_eq!(packets[0].payload, tile);
    assert_eq!(packets[0].dts, 0);
    assert!(packets[0].keyframe);
}

#[test]
fn seek_reads_the_landed_sample_and_not_the_media_prefix() {
    let bytes = write_movie(
        MuxOptions::default(),
        vec![(
            video(),
            vec![
                packet(0, 0, 10, &[1u8; 64], true, 30),
                packet(10, 10, 10, &[2u8; 64], true, 30),
                packet(20, 20, 10, &[3u8; 64], true, 30),
            ],
        )],
    );
    let mut source = Counting::new(bytes);
    let mut movie = IsoBmff::open(&mut source).unwrap();
    source.reads.clear();
    let at = movie.seek(&mut source, 1, 20).unwrap();
    assert_eq!(at.dts, 20);
    assert!(
        source.reads.iter().all(|(_, len)| *len <= 16),
        "seek walked media bytes: {:?}",
        source.reads
    );
    let packet = movie.read_packet(&mut source).unwrap().unwrap();
    assert_eq!(packet.payload, vec![3u8; 64]);
    assert!(source.reads.iter().any(|(_, len)| *len == 64));
}

struct Counting {
    data: Vec<u8>,
    reads: Vec<(u64, usize)>,
}

impl Counting {
    fn new(data: Vec<u8>) -> Self {
        Self {
            data,
            reads: Vec::new(),
        }
    }
}

impl crate::Source for Counting {
    fn len(&self) -> u64 {
        u64::try_from(self.data.len()).unwrap_or(0)
    }

    fn read_exact_at(&mut self, at: u64, buf: &mut [u8]) -> Result<(), Error> {
        self.reads.push((at, buf.len()));
        SliceSource::new(&self.data).read_exact_at(at, buf)
    }
}

#[derive(Clone, Copy)]
struct HandBuilt {
    wide_offsets: bool,
    compact_sizes: bool,
    sync: SyncTable,
    negative_cts: bool,
    version0_cts: bool,
    edit: bool,
    external: bool,
    outside: bool,
}

#[derive(Clone, Copy)]
enum SyncTable {
    Absent,
    Empty,
    FirstOnly,
}

fn hand_built(spec: HandBuilt) -> Vec<u8> {
    hand_built_matrices(spec, [0; 9], [0; 9])
}

fn hand_built_matrices(spec: HandBuilt, movie: [i32; 9], track: [i32; 9]) -> Vec<u8> {
    let payload = b"abcWXYZ";
    let ftyp = box_of(b"ftyp", b"isom\0\0\0\0isom");
    let mdat = box_of(b"mdat", payload);
    let data_at = u64::try_from(ftyp.len()).unwrap() + 8;
    let chunk_at = if spec.outside {
        data_at + 10_000
    } else {
        data_at
    };
    let mut trak = Vec::new();
    trak.extend(tkhd_matrix(&track));
    if spec.edit {
        let mut elst = u32_bytes(1);
        elst.extend(u32_bytes(2000));
        elst.extend(1_000i32.to_be_bytes());
        elst.extend(u32_bytes(0x0001_0000));
        trak.extend(box_of(b"edts", &box_of(b"elst", &fullbox(&elst))));
    }
    let mut stbl = Vec::new();
    stbl.extend(box_of(b"stsd", &stsd_visual()));
    let mut stts = u32_bytes(1);
    stts.extend(u32_bytes(2));
    stts.extend(u32_bytes(1000));
    stbl.extend(box_of(b"stts", &fullbox(&stts)));
    if spec.negative_cts {
        let mut ctts = vec![u8::from(!spec.version0_cts), 0, 0, 0];
        ctts.extend(u32_bytes(2));
        ctts.extend(u32_bytes(1));
        ctts.extend(1_000i32.to_be_bytes());
        ctts.extend(u32_bytes(1));
        ctts.extend((-1_000i32).to_be_bytes());
        stbl.extend(box_of(b"ctts", &ctts));
    }
    let mut stsc = u32_bytes(1);
    stsc.extend(u32_bytes(1));
    stsc.extend(u32_bytes(2));
    stsc.extend(u32_bytes(1));
    stbl.extend(box_of(b"stsc", &fullbox(&stsc)));
    if spec.compact_sizes {
        let mut stz2 = vec![0, 0, 0, 0, 0, 0, 0, 8];
        stz2.extend(u32_bytes(2));
        stz2.push(3);
        stz2.push(4);
        stbl.extend(box_of(b"stz2", &stz2));
    } else {
        let mut stsz = u32_bytes(0);
        stsz.extend(u32_bytes(2));
        stsz.extend(u32_bytes(3));
        stsz.extend(u32_bytes(4));
        stbl.extend(box_of(b"stsz", &fullbox(&stsz)));
    }
    if spec.wide_offsets {
        let mut co64 = u32_bytes(1);
        co64.extend(chunk_at.to_be_bytes());
        stbl.extend(box_of(b"co64", &fullbox(&co64)));
    } else {
        let mut stco = u32_bytes(1);
        stco.extend(u32_bytes(u32::try_from(chunk_at).unwrap()));
        stbl.extend(box_of(b"stco", &fullbox(&stco)));
    }
    match spec.sync {
        SyncTable::Absent => {}
        SyncTable::Empty => stbl.extend(box_of(b"stss", &fullbox(&u32_bytes(0)))),
        SyncTable::FirstOnly => {
            let mut stss = u32_bytes(1);
            stss.extend(u32_bytes(1));
            stbl.extend(box_of(b"stss", &fullbox(&stss)));
        }
    }
    let url_flags: [u8; 4] = if spec.external {
        [0, 0, 0, 0]
    } else {
        [0, 0, 0, 1]
    };
    let dref = {
        let url = box_of(b"url ", &url_flags);
        let mut body = u32_bytes(1);
        body.extend(url);
        box_of(b"dinf", &box_of(b"dref", &fullbox(&body)))
    };
    let minf = {
        let mut body = dref;
        body.extend(box_of(b"stbl", &stbl));
        box_of(b"minf", &body)
    };
    let mdhd = {
        let mut body = vec![0u8; 12];
        body.extend(u32_bytes(1000));
        body.extend(u32_bytes(2000));
        body.extend(0u16.to_be_bytes());
        body.extend(0u16.to_be_bytes());
        box_of(b"mdhd", &body)
    };
    let hdlr = box_of(b"hdlr", &[0, 0, 0, 0, 0, 0, 0, 0, b'v', b'i', b'd', b'e']);
    let mut mdia = mdhd;
    mdia.extend(hdlr);
    mdia.extend(minf);
    trak.extend(box_of(b"mdia", &mdia));
    let moov = {
        let mut body = mvhd_matrix(1000, &movie);
        body.extend(box_of(b"trak", &trak));
        box_of(b"moov", &body)
    };
    let mut file = ftyp;
    file.extend(mdat);
    file.extend(moov);
    file
}

fn nested_wave_movie(depth: usize) -> Vec<u8> {
    let mut child = Vec::new();
    for _ in 0..depth {
        child = box_of(b"wave", &child);
    }
    let mut entry = vec![0u8; 78];
    entry.extend(child);
    let stsd = box_of(
        b"stsd",
        &fullbox(&{
            let mut body = u32_bytes(1);
            body.extend(box_of(b"avc1", &entry));
            body
        }),
    );
    let stbl = box_of(b"stbl", &stsd);
    let minf = box_of(b"minf", &stbl);
    let mdhd = box_of(
        b"mdhd",
        &[
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x03, 0xe8, 0, 0, 0, 0, 0, 0, 0, 0,
        ],
    );
    let hdlr = box_of(b"hdlr", &[0, 0, 0, 0, 0, 0, 0, 0, b'v', b'i', b'd', b'e']);
    let mut mdia = mdhd;
    mdia.extend(hdlr);
    mdia.extend(minf);
    let mut trak = tkhd();
    trak.extend(box_of(b"mdia", &mdia));
    let mut moov = mvhd(1000);
    moov.extend(box_of(b"trak", &trak));
    let mut file = box_of(b"ftyp", b"isom\0\0\0\0isom");
    file.extend(box_of(b"moov", &moov));
    file
}

fn heif_item(tile: &[u8]) -> Vec<u8> {
    let ftyp = box_of(b"ftyp", b"mif1\0\0\0\0heic");
    let hdlr = box_of(b"hdlr", &[0, 0, 0, 0, 0, 0, 0, 0, b'p', b'i', b'c', b't']);
    let pitm = box_of(b"pitm", &fullbox(&1u16.to_be_bytes()));
    let mut infe = vec![2, 0, 0, 0];
    infe.extend(1u16.to_be_bytes());
    infe.extend(0u16.to_be_bytes());
    infe.extend(b"hvc1");
    let infe = box_of(b"infe", &infe);
    let mut iinf_body = 1u16.to_be_bytes().to_vec();
    iinf_body.extend(infe);
    let iinf = box_of(b"iinf", &fullbox(&iinf_body));
    let mut meta_head = vec![0, 0, 0, 0];
    meta_head.extend(hdlr);
    meta_head.extend(pitm);
    meta_head.extend(iinf);
    let iloc = iloc_box(0, u32::try_from(tile.len()).unwrap());
    let data_at = ftyp.len() + 8 + meta_head.len() + iloc.len() + 8;
    let iloc = iloc_box(
        u32::try_from(data_at).unwrap(),
        u32::try_from(tile.len()).unwrap(),
    );
    meta_head.extend(iloc);
    let mut file = ftyp;
    file.extend(box_of(b"meta", &meta_head));
    file.extend(box_of(b"mdat", tile));
    file
}

fn iloc_box(offset: u32, length: u32) -> Vec<u8> {
    let mut body = vec![0x44, 0];
    body.extend(1u16.to_be_bytes());
    body.extend(1u16.to_be_bytes());
    body.extend(0u16.to_be_bytes());
    body.extend(1u16.to_be_bytes());
    body.extend(offset.to_be_bytes());
    body.extend(length.to_be_bytes());
    box_of(b"iloc", &fullbox(&body))
}

fn tkhd() -> Vec<u8> {
    tkhd_matrix(&[0; 9])
}

fn tkhd_matrix(matrix: &[i32; 9]) -> Vec<u8> {
    let mut body = vec![0, 0, 0, 3];
    body.extend_from_slice(&[0; 8]);
    body.extend(u32_bytes(1));
    body.extend_from_slice(&[0; 4]);
    body.extend(u32_bytes(2000));
    body.extend_from_slice(&[0; 16]);
    body.extend(matrix_bytes(matrix));
    body.extend(u32_bytes(2u32 << 16));
    body.extend(u32_bytes(1u32 << 16));
    box_of(b"tkhd", &body)
}

fn mvhd(timescale: u32) -> Vec<u8> {
    mvhd_matrix(timescale, &[0; 9])
}

fn mvhd_matrix(timescale: u32, matrix: &[i32; 9]) -> Vec<u8> {
    let mut body = vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    body.extend(timescale.to_be_bytes());
    body.extend(u32_bytes(2000));
    body.extend(u32_bytes(0x0001_0000));
    body.extend(0x0100u16.to_be_bytes());
    body.extend_from_slice(&[0; 10]);
    body.extend(matrix_bytes(matrix));
    body.extend_from_slice(&[0; 24]);
    body.extend(u32_bytes(2));
    box_of(b"mvhd", &body)
}

fn matrix_bytes(matrix: &[i32; 9]) -> Vec<u8> {
    let mut out = Vec::with_capacity(36);
    for value in matrix {
        out.extend(value.to_be_bytes());
    }
    out
}

fn identity_matrix() -> [i32; 9] {
    let one = 1 << 16;
    [one, 0, 0, 0, one, 0, 0, 0, 1 << 30]
}

fn stsd_visual() -> Vec<u8> {
    let mut entry = vec![0u8; 78];
    entry[7] = 1;
    let mut body = u32_bytes(1);
    body.extend(box_of(b"avc1", &entry));
    fullbox(&body)
}

pub(crate) fn fullbox(payload: &[u8]) -> Vec<u8> {
    let mut body = vec![0, 0, 0, 0];
    body.extend_from_slice(payload);
    body
}

pub(crate) fn box_of(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = u32_bytes(u32::try_from(payload.len() + 8).unwrap());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    out
}

pub(crate) fn u32_bytes(value: u32) -> Vec<u8> {
    value.to_be_bytes().to_vec()
}

/// Cut the trailing `mfra`, so only the `moof` boxes say where samples are.
fn without_mfra(mut bytes: Vec<u8>) -> Vec<u8> {
    let mut at = 0usize;
    while at + 8 <= bytes.len() {
        let size = u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        if &bytes[at + 4..at + 8] == b"mfra" {
            bytes.truncate(at);
            break;
        }
        at += usize::try_from(size).expect("size");
    }
    bytes
}

/// Cut every `sidx` and the trailing `mfra`, so only the `moof` boxes say
/// where samples are, as in a CMAF file a phone app wrote.
fn without_index(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut at = 0usize;
    while at + 8 <= bytes.len() {
        let size = usize::try_from(u32::from_be_bytes([
            bytes[at],
            bytes[at + 1],
            bytes[at + 2],
            bytes[at + 3],
        ]))
        .expect("size");
        if !matches!(&bytes[at + 4..at + 8], b"sidx" | b"mfra") {
            out.extend_from_slice(&bytes[at..at + size]);
        }
        at += size;
    }
    out
}

#[test]
fn a_fragmented_file_without_sidx_or_mfra_seeks_through_its_moof_boxes() {
    let options = MuxOptions {
        fragmented: true,
        samples_per_fragment: 2,
        ..MuxOptions::default()
    };
    let names: Vec<String> = (0..9).map(|index| format!("S{index}")).collect();
    let packets = names
        .iter()
        .enumerate()
        .map(|(index, name)| {
            let dts = i64::try_from(index).unwrap() * 10;
            packet(dts, dts, 10, name.as_bytes(), index % 3 == 0, 30)
        })
        .collect();
    let bytes = without_mfra(write_movie(options, vec![(video(), packets)]));
    for (target, landing, first) in [
        (0, 0, b"S0"),
        (25, 0, b"S0"),
        (35, 30, b"S3"),
        (59, 30, b"S3"),
        (60, 60, b"S6"),
        (85, 60, b"S6"),
    ] {
        let mut movie = open(&bytes);
        let mut source = SliceSource::new(&bytes);
        let at = movie.seek(&mut source, 1, target).expect("seek");
        assert_eq!(at.dts, landing, "target {target}");
        assert!(at.keyframe);
        let read = movie.read_packet(&mut source).unwrap().unwrap();
        assert_eq!(read.payload, first, "target {target}");
    }
    let mut movie = open(&bytes);
    let mut source = SliceSource::new(&bytes);
    movie.seek(&mut source, 1, 35).expect("seek");
    let mut rest = Vec::new();
    while let Some(packet) = movie.read_packet(&mut source).unwrap() {
        rest.push(packet.payload);
    }
    assert_eq!(rest, [b"S3", b"S4", b"S5", b"S6", b"S7", b"S8"]);
}

/// `bytes` with an empty `stss` added to the first track's `stbl`, as a
/// CMAF writer leaves in a `moov` that lists no samples. Sizes up the tree
/// grow with it; a `moof` reads its data from its own start, so moving it
/// is safe.
fn with_empty_stss(bytes: &[u8]) -> Vec<u8> {
    fn rebuild(level: &[u8], path: &[&[u8; 4]], add: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut at = 0usize;
        let mut done = false;
        while at + 8 <= level.len() {
            let size = usize::try_from(u32::from_be_bytes([
                level[at],
                level[at + 1],
                level[at + 2],
                level[at + 3],
            ]))
            .unwrap();
            let kind: [u8; 4] = level[at + 4..at + 8].try_into().unwrap();
            let payload = &level[at + 8..at + size];
            match path.split_first() {
                Some((first, rest)) if !done && kind == **first => {
                    done = true;
                    let mut inner = if rest.is_empty() {
                        payload.to_vec()
                    } else {
                        rebuild(payload, rest, add)
                    };
                    if rest.is_empty() {
                        inner.extend_from_slice(add);
                    }
                    out.extend(box_of(&kind, &inner));
                }
                _ => out.extend_from_slice(&level[at..at + size]),
            }
            at += size;
        }
        out
    }
    let stss = box_of(b"stss", &fullbox(&u32_bytes(0)));
    rebuild(bytes, &[b"moov", b"trak", b"mdia", b"minf", b"stbl"], &stss)
}

/// A CMAF file's `moov` lists no samples, and its writer may still leave an
/// empty `stss` there. That table speaks only of the `moov`'s own samples;
/// the fragments mark their keyframes in their own sample flags, so a seek
/// still lands on one. Read as "no keyframes", every seek was refused and
/// the player drew the clip black.
#[test]
fn an_empty_sync_table_beside_fragments_does_not_stop_a_seek() {
    let options = MuxOptions {
        fragmented: true,
        samples_per_fragment: 2,
        ..MuxOptions::default()
    };
    let names: Vec<String> = (0..9).map(|index| format!("S{index}")).collect();
    let packets = names
        .iter()
        .enumerate()
        .map(|(index, name)| {
            let dts = i64::try_from(index).unwrap() * 10;
            packet(dts, dts, 10, name.as_bytes(), index % 3 == 0, 30)
        })
        .collect();
    let plain = without_index(&write_movie(options, vec![(video(), packets)]));
    let bytes = with_empty_stss(&plain);
    assert_eq!(bytes.len(), plain.len() + 16, "the stss went in");
    for (target, landing, first) in [(0, 0, b"S0"), (35, 30, b"S3"), (85, 60, b"S6")] {
        let mut movie = open(&bytes);
        let mut source = SliceSource::new(&bytes);
        let at = movie.seek(&mut source, 1, target).expect("seek");
        assert_eq!(at.dts, landing, "target {target}");
        assert!(at.keyframe);
        let read = movie.read_packet(&mut source).unwrap().unwrap();
        assert_eq!(read.payload, first, "target {target}");
    }
    // The shared demuxer the player reads through lands the same way.
    let mut file = IsoBmffFile::open(Cursor::new(bytes)).expect("open");
    let landed = cutlass_container::Demux::seek(
        &mut file,
        cutlass_container::SeekTo {
            track: 1,
            time: 35,
            end: None,
        },
    )
    .expect("seek");
    assert!(matches!(
        landed.landing,
        cutlass_container::Landing::Packet {
            time: 30,
            keyframe: true,
            ..
        }
    ));
}

/// With no `mfra`, a fragmented file ends in a sample's bytes. Read as the
/// index's size they pointed into the media, at bytes that are no box, and
/// every seek past the first fragment failed. Only an `mfro` names an index.
#[test]
fn a_last_sample_that_looks_like_an_index_size_is_not_one() {
    let options = MuxOptions {
        fragmented: true,
        samples_per_fragment: 2,
        ..MuxOptions::default()
    };
    // The last sample ends in 0xFF bytes then the number 20: "the index is
    // the last 20 bytes", whose first four read as a size past the file.
    let mut last = b"S5".to_vec();
    last.extend([0xFF; 16]);
    last.extend(20u32.to_be_bytes());
    let payloads: Vec<Vec<u8>> = (0..5)
        .map(|index| format!("S{index}").into_bytes())
        .chain([last])
        .collect();
    let packets = payloads
        .iter()
        .enumerate()
        .map(|(index, payload)| {
            let dts = i64::try_from(index).unwrap() * 10;
            packet(dts, dts, 10, payload, index % 3 == 0, 30)
        })
        .collect();
    let bytes = without_index(&write_movie(options, vec![(video(), packets)]));
    assert_eq!(bytes[bytes.len() - 4..], 20u32.to_be_bytes());
    for (target, landing, first) in [(0, 0, b"S0"), (35, 30, b"S3"), (55, 30, b"S3")] {
        let mut movie = open(&bytes);
        let mut source = SliceSource::new(&bytes);
        let at = movie.seek(&mut source, 1, target).expect("seek");
        assert_eq!(at.dts, landing, "target {target}");
        let read = movie.read_packet(&mut source).unwrap().unwrap();
        assert_eq!(read.payload, first, "target {target}");
    }
}

#[test]
fn a_local_fragmented_file_without_an_index_seeks_to_two_seconds() {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../local-files/16929689_1920_1080_30fps.mp4");
    let Ok(bytes) = std::fs::read(&path) else {
        eprintln!("skipped: {} is missing", path.display());
        return;
    };
    let mut movie = open(&bytes);
    let mut source = SliceSource::new(&bytes);
    let (track, scale) = movie
        .streams()
        .iter()
        .find(|stream| matches!(stream.params.kind, MediaKind::Video(_)))
        .map(|stream| (stream.params.track_id, stream.params.timescale.get()))
        .expect("video");
    let target = i64::from(scale) * 2;
    let at = movie.seek(&mut source, track, target).expect("seek");
    assert!(at.keyframe);
    assert!(at.dts <= target);
    let mut covered = false;
    let mut first = true;
    while let Some(packet) = movie.read_packet(&mut source).unwrap() {
        if packet.track_id != track {
            continue;
        }
        if first {
            assert!(packet.keyframe);
            assert!(packet.pts <= target);
            first = false;
        }
        if packet.pts <= target && target < packet.pts + i64::from(packet.duration) {
            covered = true;
            break;
        }
    }
    assert!(covered);
}

#[test]
fn the_indexed_end_is_the_latest_end_reading_every_packet_finds() {
    // Reordered pictures: the last one in decode order is not the last shown.
    let pictures = vec![
        packet(0, 1, 1, b"I", true, 30),
        packet(1, 4, 1, b"P", false, 30),
        packet(2, 2, 1, b"B", false, 30),
        packet(3, 3, 1, b"B", false, 30),
    ];
    let sound = vec![
        packet(0, 0, 1024, b"A0", true, 48_000),
        packet(1024, 1024, 1000, b"A1", true, 48_000),
    ];
    let bytes = write_movie(
        MuxOptions::default(),
        vec![(video(), pictures), (audio(), sound)],
    );
    let mut file = IsoBmffFile::open(Cursor::new(bytes)).expect("open");
    let streams = cutlass_container::Demux::streams(&file).to_vec();
    let mut read = std::collections::HashMap::new();
    while let Some(packet) = cutlass_container::Demux::read_packet(&mut file).expect("read") {
        let timestamp = packet.timestamp();
        let end = timestamp.presentation().expect("pts") + timestamp.duration().expect("duration");
        let latest = read.entry(packet.stream()).or_insert(end);
        *latest = (*latest).max(end);
    }
    for stream in &streams {
        assert_eq!(
            cutlass_container::Demux::indexed_end(&file, stream.id()),
            read.get(&stream.id().get()).copied(),
        );
    }
    assert_eq!(
        cutlass_container::Demux::indexed_end(&file, streams[0].id()),
        Some(5)
    );
    assert_eq!(
        cutlass_container::Demux::indexed_end(&file, cutlass_container::TrackId::new(99)),
        None
    );

    // A fragmented file loads its later samples as it reads, so its index
    // is not complete at open.
    let fragmented = write_movie(
        MuxOptions {
            fragmented: true,
            samples_per_fragment: 1,
            ..MuxOptions::default()
        },
        vec![(video(), vec![packet(0, 0, 1, b"I", true, 30)])],
    );
    let file = IsoBmffFile::open(Cursor::new(fragmented)).expect("open");
    let id = cutlass_container::Demux::streams(&file)[0].id();
    assert_eq!(cutlass_container::Demux::indexed_end(&file, id), None);
}
