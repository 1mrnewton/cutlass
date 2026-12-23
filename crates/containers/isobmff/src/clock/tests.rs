use std::io::Cursor;
use std::process::Command;

use cutlass_container::{Demux, FileClock, ReadError, Timecode};

use super::{EPOCH, unix_seconds};
use crate::IsoBmffFile;
use crate::behavior::{box_of, fullbox, u32_bytes};

/// A movie of one timecode track.
#[derive(Clone)]
struct Movie {
    created: Vec<u8>,
    flags: u32,
    timescale: u32,
    frame: u32,
    counted: u8,
    /// The media timescale of the track, which may differ from its
    /// description's.
    media: u32,
    /// Each sample's frame number and length in media ticks.
    samples: Vec<(i32, u32)>,
    /// Each edit's length in the movie's 1000 ticks a second, and its media
    /// time, -1 for an empty one.
    edits: Vec<(u32, i32)>,
    /// Bytes of the description that are written.
    entry: usize,
    sample_size: u32,
    outside: bool,
}

/// Four seconds of 29.97 from `number`, dropping frames when `drop`.
fn ntsc(number: i32, drop: bool) -> Movie {
    Movie {
        created: u32_bytes(0),
        flags: u32::from(drop),
        timescale: 30_000,
        frame: 1_001,
        counted: 30,
        media: 30_000,
        samples: vec![(number, 120_120)],
        edits: Vec::new(),
        entry: 26,
        sample_size: 4,
        outside: false,
    }
}

impl Movie {
    fn bytes(&self) -> Vec<u8> {
        let ftyp = box_of(b"ftyp", b"qt  \0\0\0\0qt  ");
        let mut media = Vec::new();
        for (number, _) in &self.samples {
            media.extend(number.to_be_bytes());
        }
        let at = ftyp.len() + 8 + if self.outside { 5_000 } else { 0 };
        let mut file = ftyp;
        file.extend(box_of(b"mdat", &media));

        let wide = self.created.len() == 8;
        let mut mvhd = vec![u8::from(wide), 0, 0, 0];
        mvhd.extend(&self.created);
        mvhd.extend(vec![0; self.created.len()]);
        mvhd.extend(u32_bytes(1_000));
        mvhd.extend(vec![0; self.created.len()]);

        let mut entry = vec![0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0];
        entry.extend(u32_bytes(self.flags));
        entry.extend(u32_bytes(self.timescale));
        entry.extend(u32_bytes(self.frame));
        entry.extend([self.counted, 0]);
        entry.truncate(self.entry);
        let mut stsd = u32_bytes(1);
        stsd.extend(box_of(b"tmcd", &entry));

        let count = u32::try_from(self.samples.len()).unwrap();
        let mut stts = u32_bytes(count);
        for (_, length) in &self.samples {
            stts.extend(u32_bytes(1));
            stts.extend(u32_bytes(*length));
        }
        let mut stsc = u32_bytes(1);
        for word in [1, count, 1] {
            stsc.extend(u32_bytes(word));
        }
        let mut stsz = u32_bytes(self.sample_size);
        stsz.extend(u32_bytes(count));
        let mut stco = u32_bytes(1);
        stco.extend(u32_bytes(u32::try_from(at).unwrap()));
        let mut stbl = box_of(b"stsd", &fullbox(&stsd));
        stbl.extend(box_of(b"stts", &fullbox(&stts)));
        stbl.extend(box_of(b"stsc", &fullbox(&stsc)));
        stbl.extend(box_of(b"stsz", &fullbox(&stsz)));
        stbl.extend(box_of(b"stco", &fullbox(&stco)));

        let mut mdhd = vec![0; 12];
        mdhd.extend(u32_bytes(self.media));
        mdhd.extend([0; 8]);
        let mut mdia = box_of(b"mdhd", &mdhd);
        mdia.extend(box_of(b"hdlr", b"\0\0\0\0mhlrtmcd"));
        mdia.extend(box_of(b"minf", &box_of(b"stbl", &stbl)));

        let mut tkhd = vec![0; 12];
        tkhd.extend(u32_bytes(1));
        tkhd.extend([0; 68]);
        let mut trak = box_of(b"tkhd", &tkhd);
        if !self.edits.is_empty() {
            let mut elst = u32_bytes(u32::try_from(self.edits.len()).unwrap());
            for (length, media) in &self.edits {
                elst.extend(u32_bytes(*length));
                elst.extend(media.to_be_bytes());
                elst.extend(u32_bytes(0x0001_0000));
            }
            trak.extend(box_of(b"edts", &box_of(b"elst", &fullbox(&elst))));
        }
        trak.extend(box_of(b"mdia", &mdia));
        let mut moov = box_of(b"mvhd", &mvhd);
        moov.extend(box_of(b"trak", &trak));
        file.extend(box_of(b"moov", &moov));
        file
    }

    fn clock(&self) -> FileClock {
        IsoBmffFile::open(Cursor::new(self.bytes()))
            .unwrap()
            .clock()
            .unwrap()
    }

    /// The timecode in ticks, and its day.
    fn ticks(&self) -> Option<(i64, i64)> {
        self.clock().timecode.map(|code| (code.ticks, code.day))
    }
}

#[test]
fn a_timecode_is_its_frame_number_in_real_time() {
    // One hour on the digits, with no numbers dropped, is 108,000 frames.
    assert_eq!(
        ntsc(108_000, false).clock().timecode,
        Some(Timecode {
            ticks: 108_000 * 1_001,
            day: 86_400 * 30 * 1_001,
            timescale: cutlass_codec::Timescale::new(30_000),
        })
    );
    // 01:00:00;00 is frame 107,892, 3.6 ms short of an hour, and a day of
    // dropped numbers is 86 ms short of one.
    let (ticks, day) = ntsc(107_892, true).ticks().unwrap();
    assert_eq!(ticks, 107_892 * 1_001);
    assert_eq!(day, 2_589_408 * 1_001);
    assert_eq!((ticks * 1_000 / 30_000, day / 30_000), (3_599_996, 86_399));
    // Midnight, as a counter that was never set reads.
    assert_eq!(ntsc(0, true).ticks().unwrap().0, 0);
    // 25 frames a second, and a flag that means nothing at that rate.
    let mut pal = ntsc(90_000, true);
    (pal.timescale, pal.frame, pal.counted) = (25, 1, 25);
    assert_eq!(pal.ticks(), Some((90_000, 2_160_000)));
}

#[test]
fn a_count_at_half_the_rate_or_a_rate_rounded_down_is_read_as_meant() {
    // 59.94 counted in 30s: number 1,800 is a minute.
    let mut fast = ntsc(1_800, true);
    fast.timescale = 60_000;
    assert_eq!(fast.ticks(), Some((3_600 * 1_001, 2 * 2_589_408 * 1_001)));
    let mut down = ntsc(1_800, false);
    down.counted = 29;
    assert_eq!(down.ticks(), ntsc(1_800, false).ticks());
}

#[test]
fn an_edit_list_moves_the_timecode_with_the_picture() {
    // Two seconds trimmed off the start without writing the media again.
    let mut trimmed = ntsc(0, false);
    trimmed.edits = vec![(2_000, 60_000)];
    assert_eq!(trimmed.ticks().unwrap().0, 60_000);
    // The track starts half a second into the movie.
    let mut late = ntsc(300, false);
    late.edits = vec![(500, -1), (4_000, 0)];
    assert_eq!(late.ticks().unwrap().0, 300 * 1_001 - 15_000);
    // A counter that jumps: what plays first is in the second sample.
    let mut jumps = ntsc(0, false);
    jumps.samples = vec![(0, 30_000), (9_000, 90_000)];
    jumps.edits = vec![(1_000, 45_000)];
    assert_eq!(jumps.ticks().unwrap().0, 9_000 * 1_001 + 15_000);
    // The track counts in another timescale than its description.
    let mut other = trimmed;
    other.media = 600;
    other.samples = vec![(0, 2_400)];
    other.edits = vec![(2_000, 1_200)];
    assert_eq!(other.ticks().unwrap().0, 60_000);
}

#[test]
fn a_timecode_that_cannot_be_right_is_absent_and_the_file_still_opens() {
    type Spoil = fn(&mut Movie);
    let good = ntsc(1_800, false);
    assert!(good.ticks().is_some());
    let broken: [(&str, Spoil); 11] = [
        ("negative", |movie| movie.samples[0].0 = -1),
        ("a day and more", |movie| movie.samples[0].0 = 86_400 * 30),
        ("the largest", |movie| movie.samples[0].0 = i32::MAX),
        ("no timescale", |movie| movie.timescale = 0),
        ("no frame length", |movie| movie.frame = 0),
        ("no count", |movie| movie.counted = 0),
        ("a frame of days", |movie| movie.frame = u32::MAX),
        ("a cut description", |movie| movie.entry = 24),
        ("a bare description", |movie| movie.entry = 8),
        ("small samples", |movie| movie.sample_size = 2),
        ("outside the media", |movie| movie.outside = true),
    ];
    for (what, spoil) in broken {
        let mut movie = good.clone();
        spoil(&mut movie);
        movie.created = u32_bytes(u32::MAX);
        let clock = movie.clock();
        assert_eq!(clock.timecode, None, "{what}");
        assert!(clock.created.is_some(), "{what}");
    }
    let mut none = good;
    none.samples.clear();
    assert_eq!(none.ticks(), None);
}

#[test]
fn no_cut_and_no_changed_byte_panics() {
    let whole = ntsc(1_800, true).bytes();
    for end in 0..whole.len() {
        if let Ok(mut file) = IsoBmffFile::open(Cursor::new(whole[..end].to_vec())) {
            let _ = file.clock();
        }
    }
    for at in 0..whole.len() {
        for value in [0, 1, 0x7f, 0x80, 0xff] {
            let mut bytes = whole.clone();
            bytes[at] = value;
            if let Ok(mut file) = IsoBmffFile::open(Cursor::new(bytes)) {
                let _ = file.clock();
            }
        }
    }
}

#[test]
fn a_creation_time_is_seconds_from_1970_and_zero_is_absent() {
    let made = |bytes: Vec<u8>| {
        let mut movie = ntsc(0, false);
        movie.created = bytes;
        movie.clock().created
    };
    assert_eq!(made(u32_bytes(0)), None);
    assert_eq!(made(vec![0; 8]), None);
    // 23 December 2026, 10:00:00 UTC.
    let at = 1_798_020_000_i64;
    let stored = at + EPOCH;
    assert_eq!(made(u32_bytes(u32::try_from(stored).unwrap())), Some(at));
    assert_eq!(made(stored.to_be_bytes().to_vec()), Some(at));
    // Counted from 1970 by mistake.
    assert_eq!(made(u32_bytes(u32::try_from(at).unwrap())), Some(at));
    assert_eq!(made(u64::MAX.to_be_bytes().to_vec()), None);
    assert_eq!(made((1_u64 << 62).to_be_bytes().to_vec()), None);
    assert_eq!(unix_seconds(u64::try_from(EPOCH).unwrap()), Some(0));
}

#[test]
fn a_cancelled_file_is_not_asked() {
    let mut file = IsoBmffFile::open(Cursor::new(ntsc(0, false).bytes())).unwrap();
    file.cancel();
    assert_eq!(file.clock(), Err(ReadError::Cancelled));
}

/// FFmpeg is an oracle, not a dependency: without it this says so and stops.
#[test]
fn ffmpeg_writes_the_clocks_this_reads() {
    let path = std::env::temp_dir().join(format!("isobmff-clock-{}.mov", std::process::id()));
    for (rate, timecode, frames, day) in [
        ("30000/1001", "01:00:00;02", 107_894, 2_589_408),
        ("30000/1001", "01:00:00:02", 108_002, 2_592_000),
        ("25", "10:20:30:05", 930_755, 2_160_000),
        ("60000/1001", "00:10:00;04", 35_968, 5_178_816),
    ] {
        let made = Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-f", "lavfi", "-i"])
            .arg(format!("testsrc=duration=0.4:size=32x32:rate={rate}"))
            .args(["-c:v", "mpeg4", "-timecode", timecode])
            .args(["-metadata", "creation_time=2026-12-23T10:00:00Z"])
            .arg(&path)
            .status();
        if !made.is_ok_and(|status| status.success()) {
            eprintln!("not available: ffmpeg");
            return;
        }
        let clock = IsoBmffFile::open(std::fs::File::open(&path).unwrap())
            .unwrap()
            .clock()
            .unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(clock.created, Some(1_798_020_000));
        let code = clock.timecode.unwrap();
        let scale = i64::from(code.timescale.ticks_per_second());
        let (top, bottom) = rate.split_once('/').unwrap_or((rate, "1"));
        let (top, bottom): (i64, i64) = (top.parse().unwrap(), bottom.parse().unwrap());
        assert_eq!(code.ticks * top, frames * bottom * scale, "{timecode}");
        assert_eq!(code.day * top, day * bottom * scale, "{timecode}");
    }
}
