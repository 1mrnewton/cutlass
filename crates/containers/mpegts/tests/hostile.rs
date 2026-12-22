//! Files built to cost far more than their size to open or seek. Each test
//! bounds the bytes read or held, not the time taken.
#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use cutlass_container::{Demux, OpenError, SeekTo};
use cutlass_mpegts::TsDemux;
use cutlass_mpegts::crc::crc32;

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
