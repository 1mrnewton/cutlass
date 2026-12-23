//! Files built to cost far more than their size to open or seek. Each test
//! bounds the bytes read or held, not the time taken.
#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use std::io::{Cursor, Read, Seek, SeekFrom};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use cutlass_codec::{CodecId, StreamCodec};
use cutlass_container::{Demux, OpenError, SeekTo};
use cutlass_mpegts::crc::crc32;
use cutlass_mpegts::{MAX_HELD_BYTES, TsDemux};

const FIXTURE: &[u8] = include_bytes!("fixtures/h264_aac.ts");

/// `head`, then zeros up to `length`, with the bytes read counted.
struct ThenZeros {
    head: Vec<u8>,
    length: u64,
    at: u64,
    read: Arc<AtomicU64>,
}

impl Read for ThenZeros {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let left = usize::try_from(self.length.saturating_sub(self.at)).unwrap();
        let count = out.len().min(left);
        out[..count].fill(0);
        let at = usize::try_from(self.at).unwrap();
        if let Some(rest) = self.head.get(at..) {
            let known = rest.len().min(count);
            out[..known].copy_from_slice(&rest[..known]);
        }
        self.at += count as u64;
        self.read.fetch_add(count as u64, Relaxed);
        Ok(count)
    }
}

impl Seek for ThenZeros {
    fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
        self.at = match to {
            SeekFrom::Start(at) => at,
            SeekFrom::End(by) => self.length.checked_add_signed(by).unwrap(),
            SeekFrom::Current(by) => self.at.checked_add_signed(by).unwrap(),
        };
        Ok(self.at)
    }
}

/// One packet with a whole table section.
fn table(pid: u16, id: u8, number: u16, body: &[u8]) -> Vec<u8> {
    let length = u16::try_from(5 + body.len() + 4).unwrap();
    let mut section = vec![id];
    section.extend_from_slice(&(0xB000 | length).to_be_bytes());
    section.extend_from_slice(&number.to_be_bytes());
    section.extend_from_slice(&[0xC1, 0, 0]);
    section.extend_from_slice(body);
    let crc = crc32(&section);
    section.extend_from_slice(&crc.to_be_bytes());
    let mut packet = vec![0x47, 0x40 | (pid >> 8) as u8, pid as u8, 0x10, 0];
    packet.extend_from_slice(&section);
    packet.resize(188, 0xFF);
    packet
}

#[test]
fn an_open_without_packets_to_read_does_not_read_or_keep_the_whole_file() {
    // A PAT that names a PMT which never comes, a few null packets, zeros.
    let mut head = table(0, 0, 1, &[0, 1, 0xF0, 0]);
    for _ in 0..8 {
        head.extend_from_slice(&[0x47, 0x1F, 0xFF, 0x10]);
        head.resize(head.len() + 184, 0xFF);
    }
    let length = 256 << 20;
    let read = Arc::new(AtomicU64::new(0));
    let reader = |read: &Arc<AtomicU64>| ThenZeros {
        head: head.clone(),
        length,
        at: 0,
        read: Arc::clone(read),
    };
    let result = TsDemux::open(reader(&read), length);
    assert!(matches!(result, Err(OpenError::Source { .. })));
    assert!(
        read.load(Relaxed) < 20 << 20,
        "{} bytes read",
        read.load(Relaxed)
    );
    read.store(0, Relaxed);
    let result = TsDemux::open_forward(reader(&read));
    assert!(matches!(result, Err(OpenError::Source { .. })));
    assert!(
        read.load(Relaxed) < 20 << 20,
        "{} bytes read",
        read.load(Relaxed)
    );
}

#[test]
fn a_seek_does_not_read_a_long_run_of_garbage_at_every_probe() {
    let length = 200 << 20;
    let reader = ThenZeros {
        head: FIXTURE.to_vec(),
        length,
        at: 0,
        read: Arc::default(),
    };
    let mut demux = TsDemux::open(reader, length).expect("open");
    let (track, start) = (demux.streams()[0].id().get(), demux.start());
    let landing = demux.seek(SeekTo {
        track,
        time: start + 9000,
        end: Some(i64::MAX),
    });
    assert!(landing.is_ok(), "{landing:?}");
    let cost = demux.last_seek();
    assert!(cost.bytes < 120 << 20, "{cost:?}");
    // Reading still passes the garbage to the end.
    let mut packets = 0;
    while demux.read_packet().expect("read").is_some() {
        packets += 1;
    }
    assert!(packets > 10);
}

/// Packets of one PID with a running continuity counter.
struct Writer {
    pid: u16,
    count: u8,
    out: Vec<u8>,
}

impl Writer {
    const fn new(pid: u16) -> Self {
        Self {
            pid,
            count: 0,
            out: Vec::new(),
        }
    }

    /// One PES packet of unstated length with a PTS. `random_access` marks
    /// its first transport packet.
    fn pes(&mut self, pts: u64, payload: &[u8], random_access: bool) {
        let mut data = vec![0, 0, 1, 0xE0, 0, 0, 0x80, 0x80, 5];
        data.push(0x21 | ((pts >> 30) as u8 & 7) << 1);
        data.push((pts >> 22) as u8);
        data.push((pts >> 14) as u8 | 1);
        data.push((pts >> 7) as u8);
        data.push((pts << 1) as u8 | 1);
        data.extend_from_slice(payload);
        let mut rest = data.as_slice();
        let mut first = true;
        while !rest.is_empty() {
            let flagged = first && random_access;
            let room = if flagged { 182 } else { 184 };
            let (now, later) = rest.split_at(rest.len().min(room));
            let start = if first { 0x40 } else { 0 };
            self.out.push(0x47);
            self.out.push(start | (self.pid >> 8) as u8);
            self.out.push(self.pid as u8);
            let field = 184 - now.len();
            if field == 0 {
                self.out.push(0x10 | self.count);
            } else {
                self.out.push(0x30 | self.count);
                self.out.push(u8::try_from(field - 1).unwrap());
                if field > 1 {
                    self.out.push(if flagged { 0x40 } else { 0 });
                    self.out.resize(self.out.len() + field - 2, 0xFF);
                }
            }
            self.out.extend_from_slice(now);
            self.count = (self.count + 1) & 15;
            rest = later;
            first = false;
        }
    }
}

/// The tables of one program of H.264 streams on `pids`.
fn tables(pids: &[u16]) -> Vec<u8> {
    let mut out = table(0, 0, 1, &[0, 1, 0xF0, 0]);
    let mut body = vec![0xE0 | (pids[0] >> 8) as u8, pids[0] as u8, 0xF0, 0];
    for pid in pids {
        body.extend_from_slice(&[0x1B, 0xE0 | (pid >> 8) as u8, *pid as u8, 0xF0, 0]);
    }
    out.extend(table(0x1000, 2, 1, &body));
    out
}

fn open(bytes: Vec<u8>) -> TsDemux<Cursor<Vec<u8>>> {
    let length = bytes.len() as u64;
    TsDemux::open(Cursor::new(bytes), length).expect("open")
}

#[test]
fn a_pid_listed_twice_does_not_move_the_streams_after_it() {
    let mut out = table(0, 0, 1, &[0, 1, 0xF0, 0]);
    // H.264 on 0x100 twice, the null PID, then AC-3 on 0x101.
    let mut body = vec![0xE1, 0, 0xF0, 0];
    for (kind, pid) in [(0x1B, 0x100_u16), (0x1B, 0x100), (3, 0x1FFF), (0x81, 0x101)] {
        body.extend_from_slice(&[kind, 0xE0 | (pid >> 8) as u8, pid as u8, 0xF0, 0]);
    }
    out.extend(table(0x1000, 2, 1, &body));
    let mut video = Writer::new(0x100);
    for index in 0..20 {
        video.pes(90_000 + index * 3600, &idr(100), true);
    }
    out.extend(video.out);
    let demux = open(out);
    let got: Vec<_> = demux
        .streams()
        .iter()
        .map(|stream| (stream.id().get(), stream.params().codec().clone()))
        .collect();
    assert_eq!(
        got,
        [
            (0x100, StreamCodec::Known(CodecId::H264)),
            (0x101, StreamCodec::Known(CodecId::Ac3)),
        ]
    );
    assert_eq!(demux.elementary_streams().len(), 2);
}

/// An IDR slice with some data after it.
fn idr(len: usize) -> Vec<u8> {
    let mut out = vec![0, 0, 0, 1, 0x65, 0x88];
    out.resize(6 + len, 0x55);
    out
}

#[test]
fn a_seek_reads_the_start_of_each_picture_once() {
    let mut video = Writer::new(0x100);
    video.pes(90_000, &idr(100), true);
    // Filler units only: nothing says whether a picture is a keyframe.
    let filler = [0, 0, 1, 0x0C].repeat(16_400);
    for index in 1..12 {
        video.pes(90_000 + index * 3600, &filler, false);
    }
    let mut bytes = tables(&[0x100]);
    bytes.extend(video.out);
    let length = bytes.len() as u64;
    let mut demux = open(bytes);
    let landing = demux.seek(SeekTo {
        track: 0x100,
        time: 90_000 + 11 * 3600,
        end: Some(i64::MAX),
    });
    assert!(landing.is_ok(), "{landing:?}");
    let cost = demux.last_seek();
    assert!(cost.head_bytes > 500_000, "{cost:?}");
    assert!(cost.head_bytes <= length, "{cost:?}");
}

#[test]
fn packets_held_after_a_seek_are_bounded_by_their_bytes() {
    let (mut sought, mut other) = (Writer::new(0x100), Writer::new(0x101));
    let mut bytes = tables(&[0x100, 0x101]);
    for index in 0..20 {
        sought.pes(90_000 + index * 3600, &idr(100), true);
    }
    bytes.append(&mut sought.out);
    // Two thirds more than may be held, before the landing's end is seen.
    let picture = idr(1 << 20);
    let pictures = 5 * (MAX_HELD_BYTES >> 20) as u64 / 3;
    for index in 0..pictures {
        other.pes(90_000 + index * 3600, &picture, true);
        bytes.append(&mut other.out);
    }
    sought.pes(90_000 + 20 * 3600, &idr(100), true);
    bytes.append(&mut sought.out);
    let mut demux = open(bytes);
    let landing = demux.seek(SeekTo {
        track: 0x100,
        time: 90_000 + 19 * 3600,
        end: Some(i64::MAX),
    });
    assert!(landing.is_ok(), "{landing:?}");
    let first = demux.read_packet().expect("read").expect("landing");
    assert_eq!(first.stream(), 0x100);
    assert!(demux.held_dropped() > 0);
    let mut held = 0;
    while let Some(packet) = demux.read_packet().expect("read") {
        held += packet.bytes().len();
    }
    // What was held, and at most one picture framed after the landing.
    assert!(held <= MAX_HELD_BYTES + (2 << 20), "{held} bytes");
    assert!(held >= MAX_HELD_BYTES / 2, "{held} bytes");
}
