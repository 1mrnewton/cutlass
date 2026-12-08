//! Spelling to phones for words the dictionary does not have: the small
//! sequence-to-sequence network of `g2p_en` (Kyubyong Park and Jongseok
//! Kim, Apache-2.0), trained on CMUdict, run on Cutlass's engine.
//!
//! A GRU reads the letters and an end mark; a second GRU, started from
//! the first one's last state, writes one ARPAbet phone a step, each step
//! fed the phone before, until it writes the end mark or 20 phones. The
//! weights are `checkpoint20.npz` as the authors publish it.

use cutlass_ml::weights::Weights;
use cutlass_ml::{Linear, MlError, Precision};

use super::lexicon::Phone;

/// Width of a letter's or a phone's embedding, and of the GRU state.
const WIDTH: usize = 256;
/// Letters: padding, unknown, end, then a to z.
const LETTERS: usize = 29;
/// Phones: padding, unknown, start, end, then 70 ARPAbet phones with
/// stress.
const OUTPUTS: usize = 74;
const START: usize = 2;
const END: usize = 3;
/// The most phones written for one word.
const LONGEST: usize = 20;

/// The network's phone list after its four marks, in its order.
const OUTPUT_PHONES: [&str; 70] = [
    "AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2", "AO0", "AO1", "AO2", "AW0",
    "AW1", "AW2", "AY0", "AY1", "AY2", "B", "CH", "D", "DH", "EH0", "EH1", "EH2", "ER0", "ER1",
    "ER2", "EY0", "EY1", "EY2", "F", "G", "HH", "IH0", "IH1", "IH2", "IY0", "IY1", "IY2", "JH",
    "K", "L", "M", "N", "NG", "OW0", "OW1", "OW2", "OY0", "OY1", "OY2", "P", "R", "S", "SH", "T",
    "TH", "UH0", "UH1", "UH2", "UW", "UW0", "UW1", "UW2", "V", "W", "Y", "Z", "ZH",
];

/// One GRU: its two layers, and the width of its state.
struct Gru {
    input: Linear,
    hidden: Linear,
}

impl Gru {
    fn load(weights: &Weights, side: &str) -> Result<Self, MlError> {
        let three = 3 * WIDTH;
        let layer = |w: &str, b: &str| {
            Linear::new(
                weights.get(&format!("{side}_{w}"), &[three, WIDTH])?,
                Some(weights.get(&format!("{side}_{b}"), &[three])?.to_vec()),
                three,
                WIDTH,
                Precision::Float,
            )
        };
        Ok(Self {
            input: layer("w_ih", "b_ih")?,
            hidden: layer("w_hh", "b_hh")?,
        })
    }

    /// One step from state `h` on input `x`, PyTorch's GRU cell: gates
    /// reset and update, then the new candidate.
    fn step(&self, x: &[f32], h: &mut [f32]) -> Result<(), MlError> {
        let xi = self.input.forward(x, 1)?;
        let hh = self.hidden.forward(h, 1)?;
        for j in 0..WIDTH {
            let r = cutlass_ml::sigmoid(xi[j] + hh[j]);
            let z = cutlass_ml::sigmoid(xi[WIDTH + j] + hh[WIDTH + j]);
            let n = r.mul_add(hh[2 * WIDTH + j], xi[2 * WIDTH + j]).tanh();
            h[j] = (1.0 - z).mul_add(n, z * h[j]);
        }
        Ok(())
    }
}

/// The spelling-to-phones network.
pub struct G2p {
    letters: Vec<f32>,
    phones: Vec<f32>,
    encoder: Gru,
    decoder: Gru,
    out: Linear,
    /// [`OUTPUT_PHONES`] parsed.
    table: Vec<Phone>,
}

impl G2p {
    /// The network from its weights.
    ///
    /// # Errors
    ///
    /// [`MlError::File`] when a weight is missing or the wrong shape.
    pub fn new(weights: &Weights) -> Result<Self, MlError> {
        let table = OUTPUT_PHONES
            .iter()
            .map(|text| Phone::parse(text).ok_or(MlError::File))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            letters: weights.get("enc_emb", &[LETTERS, WIDTH])?.to_vec(),
            phones: weights.get("dec_emb", &[OUTPUTS, WIDTH])?.to_vec(),
            encoder: Gru::load(weights, "enc")?,
            decoder: Gru::load(weights, "dec")?,
            out: Linear::new(
                weights.get("fc_w", &[OUTPUTS, WIDTH])?,
                Some(weights.get("fc_b", &[OUTPUTS])?.to_vec()),
                OUTPUTS,
                WIDTH,
                Precision::Float,
            )?,
            table,
        })
    }

    /// The phones of `word`, in lower case; letters outside a to z count
    /// as unknown. Empty for an empty word.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] only if the weights disagree with each other.
    pub fn predict(&self, word: &str) -> Result<Vec<Phone>, MlError> {
        if word.is_empty() {
            return Ok(Vec::new());
        }
        let mut h = vec![0.0; WIDTH];
        let letters = word
            .chars()
            .map(|c| match c {
                'a'..='z' => 3 + (c as usize - 'a' as usize),
                _ => 1,
            })
            .chain([2]);
        for letter in letters {
            let x = &self.letters[letter * WIDTH..(letter + 1) * WIDTH];
            self.encoder.step(x, &mut h)?;
        }
        let mut previous = START;
        let mut phones = Vec::new();
        for _ in 0..LONGEST {
            let x = &self.phones[previous * WIDTH..(previous + 1) * WIDTH];
            self.decoder.step(x, &mut h)?;
            let logits = self.out.forward(&h, 1)?;
            let best = logits
                .iter()
                .enumerate()
                .fold((0, f32::NEG_INFINITY), |best, (i, &v)| {
                    if v > best.1 { (i, v) } else { best }
                })
                .0;
            if best == END {
                break;
            }
            if let Some(phone) = best.checked_sub(4).and_then(|i| self.table.get(i)) {
                phones.push(*phone);
            }
            previous = best;
        }
        Ok(phones)
    }
}
