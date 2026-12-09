//! The mpeg4 decoder: parameters, extradata and video packets from
//! the fuzzer, through the openers `register_engine_decoders` adds. See `cutlass_fuzz`.

#![no_main]

use cutlass_codec::CodecId;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    cutlass_fuzz::decode(cutlass_mpeg4::register_engine_decoders, CodecId::Mpeg4, true, data);
});
