//! The H.264 sample kernels whose vector versions load and store through
//! pointers after one bounds check a block (`cutlass-h264-kernels`): each
//! is called on a plane of fuzzer-chosen length with a fuzzer-chosen start,
//! row distance, size, mode and weights. Run under AddressSanitizer (the
//! cargo-fuzz default), a read or write outside the slice is a finding even
//! when it does not crash; a `false` answer is the expected refusal.

#![no_main]

use cutlass_h264_kernels::deblock::{self, Edge, Filter, MbEdges};
use cutlass_h264_kernels::intra::{self, Near4, Near8};
use cutlass_h264_kernels::mc::{self, BiWeight, Block, UniWeight};
use cutlass_h264_kernels::residual;
use libfuzzer_sys::fuzz_target;

struct Bytes<'a>(&'a [u8]);

impl Bytes<'_> {
    fn byte(&mut self) -> u8 {
        let Some((&first, rest)) = self.0.split_first() else {
            return 0;
        };
        self.0 = rest;
        first
    }

    fn small(&mut self, limit: usize) -> usize {
        let value = usize::from(u16::from_le_bytes([self.byte(), self.byte()]));
        value % (limit + 1)
    }

    fn flag(&mut self) -> bool {
        self.byte() & 1 == 1
    }

    fn int(&mut self, low: i32, high: i32) -> i32 {
        let span = i64::from(high) - i64::from(low) + 1;
        let raw = i64::from(u16::from_le_bytes([self.byte(), self.byte()]));
        i32::try_from(i64::from(low) + raw % span).unwrap_or(low)
    }

    fn filter(&mut self) -> Option<Filter> {
        self.flag().then(|| Filter {
            alpha: self.byte(),
            beta: self.byte(),
            tc0: self
                .flag()
                .then(|| [0; 4].map(|_: i8| i8::from_le_bytes([self.byte()]))),
        })
    }
}

/// Plane lengths stay small so out-of-bounds starts and strides are common.
const MAX_PLANE: usize = 2_048;

fuzz_target!(|data: &[u8]| {
    let mut bytes = Bytes(data);
    let len = bytes.small(MAX_PLANE);
    let mut plane: Vec<u8> = (0..len).map(|index| (index * 37 % 251) as u8).collect();
    let source: Vec<u8> = (0..bytes.small(MAX_PLANE))
        .map(|index| (index * 53 % 241) as u8)
        .collect();
    let other: Vec<u8> = (0..bytes.small(MAX_PLANE))
        .map(|index| (index * 11 % 233) as u8)
        .collect();
    for _ in 0..8 {
        let at = bytes.small(MAX_PLANE + 64);
        let down = bytes.small(256);
        let mode = bytes.byte() % 10;
        match bytes.byte() % 17 {
            0 => {
                intra::pred16(&mut plane, at, down, mode, (bytes.flag(), bytes.flag()));
            }
            1 => {
                intra::pred_chroma(&mut plane, at, down, mode, (bytes.flag(), bytes.flag()));
            }
            2 => {
                let near = Near8 {
                    above: bytes.flag(),
                    above_right: bytes.flag(),
                    left: bytes.flag(),
                    corner: bytes.flag(),
                };
                intra::pred8(&mut plane, at, down, mode, near);
            }
            3 => {
                let near = Near4 {
                    above: bytes.flag(),
                    above_right: bytes.flag(),
                    left: bytes.flag(),
                };
                intra::pred4(&mut plane, at, down, mode, near);
            }
            4 => {
                let block = [0; 16].map(|_: i32| bytes.int(-4096, 4095));
                residual::idct4_add(&mut plane, at, down, &block);
            }
            5 => {
                let block = [0; 64].map(|_: i32| bytes.int(-4096, 4095));
                residual::idct8_add(&mut plane, at, down, &block);
            }
            6 => {
                let size = if bytes.flag() { 4 } else { 8 };
                residual::dc_add(&mut plane, at, down, bytes.int(-512, 512), size);
            }
            7 => {
                let dcs = [0; 4].map(|_: i32| bytes.int(-512, 512));
                residual::dc_add_quads(&mut plane, at, down, dcs);
            }
            8 => {
                let rows = [[bytes.byte(); 8]; 8];
                residual::store(&mut plane, at, down, &rows);
            }
            9 | 10 => {
                let block = Block {
                    src: &source,
                    stride: bytes.small(256),
                    at: (bytes.small(64), bytes.small(64)),
                    size: (bytes.small(20), bytes.small(20)),
                };
                let frac = (bytes.byte() % 8, bytes.byte() % 8);
                if mode % 2 == 0 {
                    mc::luma_block(&mut plane, down, block, (frac.0 % 4, frac.1 % 4));
                } else {
                    mc::chroma_block(&mut plane, down, block, frac);
                }
            }
            11 => {
                let size = (bytes.small(20), bytes.small(20));
                mc::avg_block(&mut plane, down, &source, &other, size);
            }
            12 => {
                let size = (bytes.small(20), bytes.small(20));
                let weight = UniWeight {
                    weight: bytes.int(-300, 300),
                    offset: bytes.int(-300, 300),
                    shift: bytes.int(-2, 17),
                };
                mc::scale_block(&mut plane, down, size, weight);
            }
            13 | 14 => {
                let size = (bytes.small(20), bytes.small(20));
                let weight = BiWeight {
                    w0: bytes.int(-300, 300),
                    w1: bytes.int(-300, 300),
                    shift: bytes.int(-2, 17),
                    offset: bytes.int(-300, 300),
                };
                if mode % 2 == 0 {
                    mc::weight_onto(&mut plane, down, &source, size, weight);
                } else {
                    mc::weight_block(&mut plane, down, &source, &other, size, weight);
                }
            }
            15 => {
                let edge = Edge {
                    at,
                    down,
                    vertical: bytes.flag(),
                    alpha: bytes.int(0, 255),
                    beta: bytes.int(0, 255),
                    tc0: bytes
                        .flag()
                        .then(|| [0; 4].map(|_: i8| i8::from_le_bytes([bytes.byte()]))),
                };
                if mode % 2 == 0 {
                    deblock::luma_edge(&mut plane, edge);
                } else {
                    deblock::chroma_edge(&mut plane, edge);
                }
            }
            _ => {
                let edges = MbEdges {
                    at,
                    down,
                    vertical: [0; 4].map(|_: u8| bytes.filter()),
                    horizontal: [0; 4].map(|_: u8| bytes.filter()),
                };
                if mode % 2 == 0 {
                    deblock::luma_mb(&mut plane, &edges);
                } else {
                    deblock::chroma_mb(&mut plane, &edges);
                }
            }
        }
    }
});
