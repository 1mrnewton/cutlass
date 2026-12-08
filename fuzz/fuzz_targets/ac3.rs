//! The ac3 decoder (E-AC-3; its decoder also plays an AC-3 core): parameters, extradata and audio packets from
//! the fuzzer, through the openers `register_decoders` adds. See `cutlass_fuzz`.

#![no_main]

use cutlass_codec::CodecId;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    cutlass_fuzz::decode(cutlass_ac3::register_decoders, CodecId::Eac3, false, data);
});
