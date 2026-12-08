//! The isobmff demuxer: the fuzzer's bytes as a whole file, opened every way
//! the crate offers, read, and seeked. See `cutlass_fuzz::exercise`.

#![no_main]

use std::io::Cursor;

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(mut demux) = cutlass_isobmff::IsoBmffFile::open(Cursor::new(data)) {
        cutlass_fuzz::exercise(&mut demux, data);
    }
});
