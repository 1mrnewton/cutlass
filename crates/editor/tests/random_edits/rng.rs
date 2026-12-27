//! A small repeatable source of numbers, and the odd values an edit may be
//! sent. The same seed gives the same run on every machine.

use cutlass_model::Micros;
use cutlass_session::MAX_TIMELINE;

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    /// SplitMix64, which any seed starts well.
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A number from 0 to 1.
    pub fn unit(&mut self) -> f64 {
        self.below(10_001) as f64 / 10_000.0
    }

    /// A number below `n`; 0 when `n` is.
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        usize::try_from(self.next() % (n as u64)).unwrap()
    }

    /// True `percent` times in a hundred.
    pub fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }

    pub fn flip(&mut self) -> bool {
        self.chance(50)
    }

    pub fn pick<'a, T>(&mut self, from: &'a [T]) -> Option<&'a T> {
        from.get(self.below(from.len()))
    }

    pub fn one<T: Copy>(&mut self, from: &[T]) -> T {
        *self.pick(from).unwrap()
    }

    pub fn between(&mut self, from: i64, to: i64) -> i64 {
        if to <= from {
            return from;
        }
        let span = to.abs_diff(from).saturating_add(1);
        from.wrapping_add_unsigned(self.next() % span)
    }

    /// A number from `from` to `to`, and now and then one no slider sends.
    pub fn number(&mut self, from: f64, to: f64) -> f64 {
        if self.chance(6) {
            return self.one(&[
                0.0,
                -1.0,
                1e-300,
                1e300,
                -1e300,
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                from,
                to,
                to * 2.0,
            ]);
        }
        let share = f64::from(u32::try_from(self.next() >> 32).unwrap()) / f64::from(u32::MAX);
        from + (to - from) * share
    }

    /// A time from `from` to `to`, and now and then one no pointer sends.
    pub fn time(&mut self, from: i64, to: i64) -> Micros {
        if self.chance(5) {
            return Micros(self.one(&[
                0,
                1,
                -1,
                -1_000_000,
                MAX_TIMELINE,
                MAX_TIMELINE + 1,
                i64::MAX,
                i64::MIN,
            ]));
        }
        let time = self.between(from, to);
        // Half of them on a frame of 30 a second, where clips meet.
        if self.flip() {
            Micros(time / 100_000 * 100_000)
        } else {
            Micros(time)
        }
    }
}
