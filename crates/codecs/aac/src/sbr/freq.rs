//! Frequency band tables of ISO/IEC 14496-3:2009, 4.6.18.3: the master
//! table, the high, low, noise and limiter tables, and the patches of the
//! HF generator (4.6.18.6.3).
//!
//! Every table is rebuilt from the header when its spectrum fields change.
//! A header whose tables break the limits of 4.6.18.3.6 is an error, not a
//! table the decoder clamps.

use cutlass_decode::CodecError;

/// The start-frequency offsets of table 4.82, by SBR output rate.
const START_OFFSETS: [[i8; 16]; 6] = [
    [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7],
    [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13],
    [-5, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16],
    [-6, -4, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16],
    [-4, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16, 20],
    [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16, 20, 24],
];

/// The header fields the tables are built from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Spectrum {
    pub start_freq: u8,
    pub stop_freq: u8,
    pub xover_band: u8,
    pub freq_scale: u8,
    pub alter_scale: bool,
    pub noise_bands: u8,
}

/// The tables one header gives.
#[derive(Clone, Debug, Default)]
pub(crate) struct Tables {
    /// First QMF band of the SBR range.
    pub kx: usize,
    /// Number of QMF bands in the SBR range.
    pub m: usize,
    /// The lowest band of the master table.
    pub k0: usize,
    /// High resolution band borders, `n_high + 1` entries.
    pub high: Vec<usize>,
    /// Low resolution band borders, `n_low + 1` entries.
    pub low: Vec<usize>,
    /// Noise band borders, `n_q + 1` entries.
    pub noise: Vec<usize>,
    /// Limiter band borders, `n_lim + 1` entries.
    pub limiter: Vec<usize>,
    /// Each patch: its first source band and its width.
    pub patches: Vec<(usize, usize)>,
}

impl Tables {
    pub fn n_high(&self) -> usize {
        self.high.len() - 1
    }

    pub fn n_low(&self) -> usize {
        self.low.len() - 1
    }

    pub fn n_q(&self) -> usize {
        self.noise.len() - 1
    }

    /// The band borders for a frequency resolution: 1 is high, 0 is low.
    pub fn bands(&self, high: bool) -> &[usize] {
        if high { &self.high } else { &self.low }
    }

    /// Builds every table for `rate`, the SBR output rate in Hz.
    pub fn build(rate: u32, spectrum: &Spectrum, limiter_bands: u8) -> Result<Self, CodecError> {
        let master = master(rate, spectrum)?;
        let n_master = master.len() - 1;
        let xover = usize::from(spectrum.xover_band);
        if xover >= n_master {
            return Err(bad("sbr crossover band"));
        }
        let high = master[xover..].to_vec();
        let n_high = high.len() - 1;
        let kx = high[0];
        let m = high[n_high] - kx;
        if kx + m > 64 {
            return Err(bad("sbr stop band"));
        }
        if kx > 32 {
            return Err(bad("sbr start band"));
        }
        let n_low = (n_high + 1) / 2;
        let odd = n_high % 2;
        let mut low = Vec::with_capacity(n_low + 1);
        low.push(high[0]);
        for k in 1..=n_low {
            low.push(high[2 * k - odd]);
        }
        let k2 = master[n_master];
        let ratio = log2(k2 as f64 / kx as f64);
        let n_q = (f64::from(spectrum.noise_bands) * ratio).round().max(1.0) as usize;
        if n_q > 5 {
            return Err(bad("sbr noise bands"));
        }
        let mut noise = Vec::with_capacity(n_q + 1);
        noise.push(low[0]);
        let mut at = 0usize;
        for k in 1..=n_q {
            at += (n_low - at) / (n_q + 1 - k);
            noise.push(low[at]);
        }
        let k0 = master[0];
        let patches = patches(rate, &master, k0, kx, m)?;
        let limiter = limiter(&low, kx, &patches, limiter_bands);
        Ok(Self {
            kx,
            m,
            k0,
            high,
            low,
            noise,
            limiter,
            patches,
        })
    }

    /// Rebuilds only the limiter table, for a header that changed nothing
    /// else.
    pub fn set_limiter(&mut self, limiter_bands: u8) {
        self.limiter = limiter(&self.low, self.kx, &self.patches, limiter_bands);
    }
}

fn bad(what: &'static str) -> CodecError {
    CodecError::Malformed { at_bit: 0, what }
}

fn log2(value: f64) -> f64 {
    value.log2()
}

/// The offsets row of table 4.82 for an output rate.
fn offsets(rate: u32) -> Result<&'static [i8; 16], CodecError> {
    let row = match rate {
        16_000 => 0,
        22_050 => 1,
        24_000 => 2,
        32_000 => 3,
        44_100 | 48_000 | 64_000 => 4,
        88_200 | 96_000 => 5,
        _ => {
            return Err(CodecError::Unsupported {
                what: "sbr sample rate",
            });
        }
    };
    Ok(&START_OFFSETS[row])
}

/// `count` band widths that split `start..stop` on a logarithmic scale
/// (4.6.18.3.2, the `vDk` of a region), in ascending order.
fn log_widths(start: usize, stop: usize, count: usize) -> Vec<isize> {
    let base = stop as f64 / start as f64;
    let mut widths = Vec::with_capacity(count);
    let mut previous = start as isize;
    for k in 1..=count {
        let present = (start as f64 * base.powf(k as f64 / count as f64)).round() as isize;
        widths.push(present - previous);
        previous = present;
    }
    widths.sort_unstable();
    widths
}

/// The master frequency band table, 4.6.18.3.2.
fn master(rate: u32, spectrum: &Spectrum) -> Result<Vec<usize>, CodecError> {
    let offsets = offsets(rate)?;
    let temp: u32 = if rate < 32_000 {
        3_000
    } else if rate < 64_000 {
        4_000
    } else {
        5_000
    };
    let start_min = ((temp << 7) + (rate >> 1)) / rate;
    let stop_min = ((temp << 8) + (rate >> 1)) / rate;
    let k0 = i64::from(start_min) + i64::from(offsets[usize::from(spectrum.start_freq & 15)]);
    if k0 <= 0 {
        return Err(bad("sbr start frequency"));
    }
    let k0 = k0 as usize;
    let k2 = match spectrum.stop_freq {
        0..=13 => {
            let stop_min = stop_min as usize;
            let mut widths = log_widths(stop_min, 64, 13);
            widths.sort_unstable();
            let extra: isize = widths
                .iter()
                .take(usize::from(spectrum.stop_freq))
                .sum::<isize>();
            (stop_min as isize + extra).max(0) as usize
        }
        14 => 2 * k0,
        15 => 3 * k0,
        _ => return Err(bad("sbr stop frequency")),
    }
    .min(64);
    if k2 <= k0 {
        return Err(bad("sbr stop frequency"));
    }
    // 4.6.18.3.6: the SBR range may span at most this many QMF bands.
    let max_bands = if rate <= 32_000 {
        48
    } else if rate == 44_100 {
        35
    } else {
        32
    };
    if k2 - k0 > max_bands {
        return Err(bad("sbr band count"));
    }
    let mut master = Vec::with_capacity(49);
    if spectrum.freq_scale == 0 {
        let dk: usize = if spectrum.alter_scale { 2 } else { 1 };
        let n_master = if spectrum.alter_scale {
            ((k2 - k0 + 2) >> 2) << 1
        } else {
            ((k2 - k0) >> 1) << 1
        };
        if n_master == 0 {
            return Err(bad("sbr master table"));
        }
        let mut widths = vec![dk as isize; n_master];
        let diff = (k2 - k0) as isize - (n_master * dk) as isize;
        if diff < 0 {
            widths[0] -= 1;
            if diff < -1 && n_master > 1 {
                widths[1] -= 1;
            }
        } else if diff > 0 {
            widths[n_master - 1] += 1;
        }
        master.push(k0);
        for width in widths {
            if width <= 0 {
                return Err(bad("sbr master table"));
            }
            let next = master[master.len() - 1] + width as usize;
            master.push(next);
        }
    } else {
        // Table 4.83: 12, 10 or 8 bands per octave; half of that here.
        let half = (7 - usize::from(spectrum.freq_scale.min(3))) as f64;
        let (two_regions, k1) = if (k2 as f64) / (k0 as f64) > 2.2449 {
            (true, 2 * k0)
        } else {
            (false, k2)
        };
        let n0 = 2 * (half * log2(k1 as f64 / k0 as f64)).round() as usize;
        if n0 == 0 {
            return Err(bad("sbr master table"));
        }
        let widths0 = log_widths(k0, k1, n0);
        master.push(k0);
        for &width in &widths0 {
            if width <= 0 {
                return Err(bad("sbr master table"));
            }
            let next = master[master.len() - 1] + width as usize;
            master.push(next);
        }
        if two_regions {
            let warp = if spectrum.alter_scale { 1.3 } else { 1.0 };
            let n1 = 2 * (half * log2(k2 as f64 / k1 as f64) / warp).round() as usize;
            if n1 > 0 {
                let mut widths1 = log_widths(k1, k2, n1);
                let max0 = widths0.last().copied().unwrap_or(0);
                if widths1[0] < max0 {
                    let change = (max0 - widths1[0]).min((widths1[n1 - 1] - widths1[0]) / 2);
                    widths1[0] += change;
                    widths1[n1 - 1] -= change;
                    widths1.sort_unstable();
                }
                for width in widths1 {
                    if width <= 0 {
                        return Err(bad("sbr master table"));
                    }
                    let next = master[master.len() - 1] + width as usize;
                    master.push(next);
                }
            }
        }
    }
    if master.len() < 2 || master.len() > 49 || master[master.len() - 1] > 64 {
        return Err(bad("sbr master table"));
    }
    Ok(master)
}

/// The patches of the HF generator, 4.6.18.6.3: each one copies a range of
/// low bands up to the next free high band.
fn patches(
    rate: u32,
    master: &[usize],
    k0: usize,
    kx: usize,
    m: usize,
) -> Result<Vec<(usize, usize)>, CodecError> {
    let n_master = master.len() - 1;
    let goal = (((1000u64 << 11) + u64::from(rate >> 1)) / u64::from(rate)) as usize;
    let mut k = if goal < kx + m {
        let mut k = 0;
        while k < n_master && master[k] < goal {
            k += 1;
        }
        k
    } else {
        n_master
    };
    let mut patches: Vec<(usize, usize)> = Vec::new();
    let mut msb = k0;
    let mut usb = kx;
    let mut previous = None;
    for _ in 0..64 {
        if previous == Some((k, msb)) {
            return Err(bad("sbr patches"));
        }
        previous = Some((k, msb));
        let mut j = k;
        let mut sb;
        let mut odd;
        loop {
            sb = master[j];
            odd = (sb + k0) % 2;
            if !(sb as isize > k0 as isize - 1 + msb as isize - odd as isize) || j == 0 {
                break;
            }
            j -= 1;
        }
        let width = sb.saturating_sub(usb);
        let start = (k0 as isize - odd as isize - width as isize).max(0) as usize;
        if width > 0 {
            // 4.6.18.3.6 allows five patches. A sixth is accepted here, as
            // other decoders do, and dropped below when it is narrow.
            if patches.len() >= 6 {
                return Err(bad("sbr patches"));
            }
            patches.push((start, width));
            usb = sb;
            msb = sb;
        } else {
            msb = kx;
        }
        if master[k] - sb < 3 {
            k = n_master;
        }
        if sb == kx + m {
            if patches.len() > 1 && patches.last().is_some_and(|patch| patch.1 < 3) {
                patches.pop();
            }
            return checked(patches, k0);
        }
    }
    Err(bad("sbr patches"))
}

fn checked(patches: Vec<(usize, usize)>, k0: usize) -> Result<Vec<(usize, usize)>, CodecError> {
    if patches.is_empty() || patches.len() > 6 {
        return Err(bad("sbr patches"));
    }
    for &(start, width) in &patches {
        if start + width > k0 || start + width > 32 {
            return Err(bad("sbr patches"));
        }
    }
    Ok(patches)
}

/// The limiter band table, 4.6.18.3.5: the low table plus the patch
/// borders, with bands narrower than the limiter resolution merged.
fn limiter(low: &[usize], kx: usize, patches: &[(usize, usize)], limiter_bands: u8) -> Vec<usize> {
    let n_low = low.len() - 1;
    if limiter_bands == 0 {
        return vec![low[0], low[n_low]];
    }
    let per_octave = [1.2f64, 2.0, 3.0][usize::from(limiter_bands.clamp(1, 3)) - 1];
    let mut borders = vec![kx];
    for &(_, width) in patches {
        let next = borders[borders.len() - 1] + width;
        borders.push(next);
    }
    let mut table: Vec<usize> = low.to_vec();
    table.extend(borders.iter().skip(1).take(patches.len().saturating_sub(1)));
    table.sort_unstable();
    // The top of the range is kept too: when the last narrow patch was
    // dropped the patch borders stop short of it, and the table would
    // otherwise merge down to a single border.
    let top = low[n_low];
    let is_border = |value: usize| value == top || borders.contains(&value);
    let mut k = 1usize;
    while k < table.len() {
        let lower = table[k - 1];
        let upper = table[k];
        let octaves = if lower > 0 {
            log2(upper as f64 / lower as f64)
        } else {
            f64::INFINITY
        };
        if upper != lower && octaves * per_octave >= 0.49 {
            k += 1;
            continue;
        }
        if upper == lower || !is_border(upper) {
            table.remove(k);
        } else if !is_border(lower) {
            table.remove(k - 1);
        } else {
            k += 1;
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use super::{Spectrum, Tables, limiter, log_widths};

    fn spectrum(start: u8, stop: u8, scale: u8, alter: bool, xover: u8) -> Spectrum {
        Spectrum {
            start_freq: start,
            stop_freq: stop,
            xover_band: xover,
            freq_scale: scale,
            alter_scale: alter,
            noise_bands: 2,
        }
    }

    /// Hand-checked against the formulas of 4.6.18.3: 44.1 kHz output,
    /// start 5, stop 9, the default scale.
    #[test]
    fn master_table_for_a_common_header() {
        let tables = Tables::build(44_100, &spectrum(5, 9, 2, true, 0), 2).unwrap();
        // startMin = round(4000 * 128 / 44100) = 12, plus offset 2.
        assert_eq!(tables.k0, 14);
        assert_eq!(tables.kx, 14);
        assert!(tables.high.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(tables.high[0], tables.low[0]);
        assert_eq!(tables.high.last(), tables.low.last());
        assert_eq!(tables.n_low(), tables.n_high().div_ceil(2));
        assert_eq!(tables.noise[0], tables.kx);
        assert_eq!(tables.noise.last(), tables.low.last());
        // Patches cover the SBR range exactly, from bands below k0.
        let covered: usize = tables.patches.iter().map(|patch| patch.1).sum();
        assert_eq!(covered, tables.m);
        assert!(
            tables
                .patches
                .iter()
                .all(|&(start, width)| start + width <= tables.k0)
        );
    }

    #[test]
    fn linear_scale_bands_are_one_or_two_wide() {
        let tables = Tables::build(48_000, &spectrum(3, 7, 0, false, 0), 2).unwrap();
        assert!(tables.high.windows(2).all(|pair| pair[1] - pair[0] <= 2));
        let doubled = Tables::build(48_000, &spectrum(3, 7, 0, true, 0), 2).unwrap();
        assert!(
            doubled
                .high
                .windows(2)
                .all(|pair| (1..=3).contains(&(pair[1] - pair[0])))
        );
    }

    #[test]
    fn log_widths_sum_to_the_range() {
        for (start, stop, count) in [(10, 64, 13), (12, 24, 8), (20, 48, 6)] {
            let widths = log_widths(start, stop, count);
            assert_eq!(widths.iter().sum::<isize>(), (stop - start) as isize);
            assert!(widths.windows(2).all(|pair| pair[0] <= pair[1]));
        }
    }

    #[test]
    fn a_crossover_past_the_table_is_refused() {
        let bands = Tables::build(44_100, &spectrum(5, 9, 2, true, 0), 2)
            .unwrap()
            .n_high();
        let past = u8::try_from(bands).unwrap();
        assert!(Tables::build(44_100, &spectrum(5, 9, 2, true, past), 2).is_err());
    }

    #[test]
    fn an_unknown_rate_is_unsupported() {
        assert!(Tables::build(14_700, &spectrum(5, 9, 2, true, 0), 2).is_err());
    }

    #[test]
    fn limiter_off_is_one_band() {
        let table = limiter(&[10, 14, 20, 30], 10, &[(2, 8), (4, 12)], 0);
        assert_eq!(table, vec![10, 30]);
        let table = limiter(&[10, 14, 20, 30], 10, &[(2, 8), (4, 12)], 3);
        assert_eq!(table.first(), Some(&10));
        assert_eq!(table.last(), Some(&30));
        assert!(table.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn every_header_at_every_rate_builds_or_errors() {
        for rate in [
            16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 64_000, 88_200, 96_000,
        ] {
            for start in 0..16 {
                for stop in 0..16 {
                    for scale in 0..4 {
                        for alter in [false, true] {
                            for xover in 0..8 {
                                let spec = spectrum(start, stop, scale, alter, xover);
                                for lim in 0..4 {
                                    if let Ok(tables) = Tables::build(rate, &spec, lim) {
                                        assert!(tables.kx + tables.m <= 64);
                                        assert!(tables.n_q() <= 5 && tables.n_q() >= 1);
                                        assert!(tables.n_high() <= 48);
                                        assert!(tables.limiter.len() >= 2);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
