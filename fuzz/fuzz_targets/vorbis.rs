//! The vorbis decoder: parameters, extradata and audio packets from
//! the fuzzer, through the openers `register_decoders` adds. See `cutlass_fuzz`.

#![no_main]

use cutlass_codec::CodecId;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    cutlass_fuzz::decode(cutlass_vorbis::register_decoders, CodecId::Vorbis, false, data);
});
