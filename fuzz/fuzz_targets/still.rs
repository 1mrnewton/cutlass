//! The still demuxer: the fuzzer's bytes as a whole file, opened every way
//! the crate offers, read, and seeked. See `cutlass_fuzz::exercise`.

#![no_main]

use std::io::Cursor;

use cutlass_container::{Input, Limits};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let len = data.len() as u64;
    let input = Input::random(Cursor::new(data), len, Limits::standard());
    if let Ok(mut demux) = cutlass_still::StillDemux::open(input) {
        cutlass_fuzz::exercise(&mut demux, data);
    }
});
