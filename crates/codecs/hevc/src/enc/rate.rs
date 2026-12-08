//! Rate control: one base QP for the stream, I and P pictures at it and
//! B pictures two above, chosen before each picture so the bits the
//! stream is predicted to spend per picture meet the target.
//!
//! Each picture type keeps the bits and QP of its last picture; a
//! picture's bits are taken to halve for every six QP steps. The base QP
//! is the one whose predicted average over a group of pictures (one I,
//! the rest P and B in turn) comes closest to the target per picture,
//! less one second's share of what has been spent over the budget so far.
//! At a constant rate the budget starts again every second, so an easy
//! second does not save bits for a hard one.

use super::params::SliceType;

/// The QP range rate control keeps to.
const MIN_QP: i32 = 10;
const MAX_QP: i32 = 48;
/// How far the base QP moves from one picture to the next.
const MAX_STEP: i32 = 3;
/// B pictures sit this far above the base QP.
pub const B_OFFSET: i32 = 2;

#[derive(Clone, Copy, Debug)]
struct Model {
    bits: f64,
    qp: i32,
}

impl Model {
    fn at(self, qp: i32) -> f64 {
        self.bits * ((self.qp - qp) as f64 / 6.0).exp2()
    }
}

#[derive(Clone, Debug)]
pub struct Rate {
    /// Bits per second; zero codes every picture at `base`.
    bitrate: u64,
    constant: bool,
    base: i32,
    spent: f64,
    budget: f64,
    /// Time coded in the current second at a constant rate, in seconds.
    window: f64,
    /// Last picture of each type: I, P, B.
    models: [Option<Model>; 3],
}

fn slot(kind: SliceType) -> usize {
    match kind {
        SliceType::I => 0,
        SliceType::P => 1,
        SliceType::B => 2,
    }
}

impl Rate {
    /// `rate` is the expected pictures per second.
    pub fn new(bitrate: u32, constant: bool, (w, h): (u32, u32), rate: f64) -> Self {
        Self {
            bitrate: u64::from(bitrate),
            constant,
            base: initial_qp(bitrate, (w, h), rate),
            spent: 0.0,
            budget: 0.0,
            window: 0.0,
            models: [None; 3],
        }
    }

    pub fn controlled(&self) -> bool {
        self.bitrate > 0
    }

    /// Code every picture at `qp` from now on, rate control off.
    pub fn fix(&mut self, qp: i32) {
        self.bitrate = 0;
        self.base = qp.clamp(0, 51);
    }

    pub fn reset(&mut self) {
        self.spent = 0.0;
        self.budget = 0.0;
        self.window = 0.0;
        self.models = [None; 3];
    }

    /// The QP of the next picture, of type `kind`, shown for `seconds`,
    /// in a group of `group` pictures from one I picture to the next.
    pub fn qp(&mut self, kind: SliceType, seconds: f64, group: f64) -> i32 {
        if self.controlled() && seconds > 0.0 {
            self.plan(seconds, group.max(1.0));
        }
        let qp = match kind {
            SliceType::B => self.base + B_OFFSET,
            _ => self.base,
        };
        qp.clamp(0, 51)
    }

    fn predict(&self, kind: usize, qp: i32) -> Option<f64> {
        let [i, p, b] = self.models;
        let p_at = |qp: i32| {
            p.map(|m| m.at(qp))
                .or_else(|| i.map(|m| m.at(qp) / 6.0))
                .or_else(|| b.map(|m| m.at(qp) / 0.6))
        };
        match kind {
            0 => i.map(|m| m.at(qp)).or_else(|| p_at(qp).map(|v| v * 6.0)),
            1 => p_at(qp),
            _ => b.map(|m| m.at(qp)).or_else(|| p_at(qp).map(|v| v * 0.6)),
        }
    }

    fn plan(&mut self, seconds: f64, group: f64) {
        let per_picture = self.bitrate as f64 * seconds;
        let pictures_per_second = (1.0 / seconds).max(1.0);
        let over = self.spent - self.budget;
        let target =
            (per_picture - over / pictures_per_second).clamp(per_picture * 0.25, per_picture * 4.0);
        let others = ((group - 1.0) / 2.0).max(0.0);
        let mut best: Option<(f64, i32)> = None;
        for qp in MIN_QP..=MAX_QP {
            let (Some(i), Some(p), Some(b)) = (
                self.predict(0, qp),
                self.predict(1, qp),
                self.predict(2, qp + B_OFFSET),
            ) else {
                return;
            };
            let average = (i + others * (p + b)) / group;
            let miss = (average / target).ln().abs();
            if best.is_none_or(|(m, _)| miss < m) {
                best = Some((miss, qp));
            }
        }
        if let Some((_, qp)) = best {
            self.base = qp.clamp(self.base - MAX_STEP, self.base + MAX_STEP);
        }
    }

    /// A picture of type `kind` came out at `bits` with `qp` and is shown
    /// for `seconds`.
    pub fn record(&mut self, kind: SliceType, qp: i32, bits: usize, seconds: f64) {
        if !self.controlled() {
            return;
        }
        let bits = bits as f64;
        self.models[slot(kind)] = Some(Model { bits, qp });
        self.spent += bits;
        self.budget += self.bitrate as f64 * seconds.max(0.0);
        if self.constant {
            self.window += seconds.max(0.0);
            if self.window >= 1.0 {
                self.window = 0.0;
                self.spent = 0.0;
                self.budget = 0.0;
            }
        }
    }
}

/// A first QP from the bits per pixel the rate allows.
fn initial_qp(bitrate: u32, (w, h): (u32, u32), rate: f64) -> i32 {
    let pixels = f64::from(w) * f64::from(h) * rate;
    if bitrate == 0 || pixels <= 0.0 {
        return 28;
    }
    let bpp = f64::from(bitrate) / pixels;
    let qp = 30.0 + 6.0 * (0.06 / bpp).log2();
    (qp.round() as i32).clamp(MIN_QP + 4, MAX_QP - 4)
}

#[cfg(test)]
mod tests {
    use super::{B_OFFSET, Rate, SliceType};

    /// A picture that costs `scale` × 2^((30 − qp) / 6) kilobits.
    fn bits(scale: f64, qp: i32) -> usize {
        (scale * 1000.0 * ((30 - qp) as f64 / 6.0).exp2()) as usize
    }

    #[test]
    fn the_rate_settles_on_the_target() {
        let mut rate = Rate::new(2_000_000, false, (1920, 1080), 30.0);
        let mut total = 0usize;
        let seconds = 1.0 / 30.0;
        for n in 0..600 {
            let kind = if n % 60 == 0 {
                SliceType::I
            } else if n % 2 == 1 {
                SliceType::P
            } else {
                SliceType::B
            };
            let qp = rate.qp(kind, seconds, 60.0);
            let scale = match kind {
                SliceType::I => 400.0,
                SliceType::P => 80.0,
                SliceType::B => 50.0,
            };
            let b = bits(scale, qp);
            rate.record(kind, qp, b, seconds);
            if n >= 300 {
                total += b;
            }
        }
        let rate_bps = total as f64 / 10.0;
        assert!(
            (rate_bps / 2_000_000.0 - 1.0).abs() < 0.05,
            "{rate_bps} bit/s"
        );
    }

    #[test]
    fn b_pictures_sit_above_the_base() {
        let mut rate = Rate::new(0, false, (640, 360), 30.0);
        rate.fix(27);
        assert_eq!(rate.qp(SliceType::P, 0.04, 50.0), 27);
        assert_eq!(rate.qp(SliceType::B, 0.04, 50.0), 27 + B_OFFSET);
    }
}
