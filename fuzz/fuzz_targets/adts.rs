//! The adts demuxer: the fuzzer's bytes as a whole file, opened every way
//! the crate offers, read, and seeked. See `cutlass_fuzz::exercise`.

#![no_main]

use std::io::Cursor;

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let len = data.len() as u64;
    if let Ok(mut demux) = cutlass_adts::AdtsSeekFile::open(Cursor::new(data), len) {
        cutlass_fuzz::exercise(&mut demux, data);
    }
    if let Ok(mut demux) = cutlass_adts::AdtsFile::open(Cursor::new(data)) {
        cutlass_fuzz::exercise(&mut demux, data);
    }
    if let Ok(mut demux) = cutlass_adts::LatmFile::open(Cursor::new(data)) {
        cutlass_fuzz::exercise(&mut demux, data);
    }
});
