//! RBSP bit writer, Exp-Golomb codes (clause 9.2) and NAL unit framing
//! with emulation prevention (clause 7.4.2).

/// Bits written most significant first into bytes.
#[derive(Default)]
pub struct BitWriter {
    bytes: Vec<u8>,
    /// Bits of the last partial byte, held in the low end of `cur`.
    cur: u32,
    used: u32,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// The low `n` bits of `value`, `n` at most 32.
    pub fn u(&mut self, n: u32, value: u32) {
        for i in (0..n).rev() {
            self.bit(value >> i & 1 != 0);
        }
    }

    pub fn bit(&mut self, on: bool) {
        self.cur = self.cur << 1 | u32::from(on);
        self.used += 1;
        if self.used == 8 {
            self.bytes.push(self.cur as u8);
            self.cur = 0;
            self.used = 0;
        }
    }

    /// `ue(v)`.
    pub fn ue(&mut self, value: u32) {
        let coded = u64::from(value) + 1;
        let len = 64 - coded.leading_zeros();
        for _ in 1..len {
            self.bit(false);
        }
        for i in (0..len).rev() {
            self.bit(coded >> i & 1 != 0);
        }
    }

    /// `se(v)`: positive values take the odd codes.
    pub fn se(&mut self, value: i32) {
        let code = if value > 0 {
            (i64::from(value) * 2 - 1) as u32
        } else {
            (-i64::from(value) * 2) as u32
        };
        self.ue(code);
    }

    pub fn aligned(&self) -> bool {
        self.used == 0
    }

    /// `rbsp_trailing_bits()`: a one, then zeros to the byte boundary.
    pub fn trailing(&mut self) {
        self.bit(true);
        while self.used != 0 {
            self.bit(false);
        }
    }

    /// Whole bytes appended at a byte boundary.
    pub fn bytes(&mut self, data: &[u8]) {
        debug_assert!(self.aligned());
        self.bytes.extend_from_slice(data);
    }

    pub fn finish(mut self) -> Vec<u8> {
        while self.used != 0 {
            self.bit(false);
        }
        self.bytes
    }
}

/// A NAL unit: the two-byte header (layer 0, temporal id 0) and `rbsp`
/// with an emulation prevention byte before each `0x00 0x00 0x0X`
/// (X at most 3), and after a final zero byte.
pub fn nal_unit(kind: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len() + rbsp.len() / 64 + 4);
    out.push(kind << 1);
    out.push(1);
    let mut zeros = 0;
    for &byte in rbsp {
        if zeros >= 2 && byte <= 3 {
            out.push(3);
            zeros = 0;
        }
        out.push(byte);
        zeros = if byte == 0 { zeros + 1 } else { 0 };
    }
    if rbsp.last() == Some(&0) {
        out.push(3);
    }
    out
}

/// Append `nal` to an access unit: after a 4-byte start code when
/// `length_size` is 0 (Annex B), else after its length.
pub fn frame(out: &mut Vec<u8>, nal: &[u8], length_size: u8) {
    if length_size == 0 {
        out.extend_from_slice(&[0, 0, 0, 1]);
    } else {
        let len = nal.len() as u64;
        for i in (0..u32::from(length_size)).rev() {
            out.push((len >> (8 * i)) as u8);
        }
    }
    out.extend_from_slice(nal);
}

#[cfg(test)]
mod tests {
    use super::{BitWriter, frame, nal_unit};
    use crate::bits::Bits;

    #[test]
    fn exp_golomb_reads_back() {
        let mut w = BitWriter::new();
        let values = [
            0u32,
            1,
            2,
            3,
            4,
            7,
            8,
            255,
            256,
            65_535,
            1 << 20,
            u32::MAX - 1,
        ];
        let signed = [0i32, 1, -1, 2, -2, 100, -100, 32_767, -32_768];
        for &v in &values {
            w.ue(v);
        }
        for &v in &signed {
            w.se(v);
        }
        w.u(5, 0b10110);
        w.trailing();
        let data = w.finish();
        let mut r = Bits::new(&data);
        for &v in &values {
            assert_eq!(r.ue().unwrap(), v);
        }
        for &v in &signed {
            assert_eq!(r.se().unwrap(), v);
        }
        assert_eq!(r.u(5).unwrap(), 0b10110);
        assert!(r.bit().unwrap());
        assert!(r.left() < 8);
    }

    #[test]
    fn emulation_prevention_round_trips() {
        let rbsp = [0u8, 0, 1, 0, 0, 0, 0, 0, 3, 5, 0, 0, 2, 0, 0];
        let nal = nal_unit(1, &rbsp);
        assert!(
            !nal.windows(3).any(|w| w[0] == 0 && w[1] == 0 && w[2] <= 2),
            "no start code inside"
        );
        let parsed = crate::nal::parse(&nal).unwrap();
        assert_eq!(parsed.kind, 1);
        // The cabac_zero_word style trailing 0x03 is dropped by the parser.
        assert_eq!(&parsed.rbsp[..rbsp.len()], &rbsp);
    }

    #[test]
    fn framing_prefixes_length_or_start_code() {
        let mut out = Vec::new();
        frame(&mut out, &[0x40, 1, 9], 4);
        frame(&mut out, &[0x42, 1], 0);
        assert_eq!(out, [0, 0, 0, 3, 0x40, 1, 9, 0, 0, 0, 1, 0x42, 1]);
    }
}
