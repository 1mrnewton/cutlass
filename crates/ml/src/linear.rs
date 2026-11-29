//! A linear layer: a packed weight and an optional bias.

use crate::bytes::{self, ByteMatrix, Quantized};
use crate::float::{self, Matrix};
use crate::{MlError, check};

/// How a layer holds its weight. See the crate's notes for the trade.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// 32-bit floats, as trained.
    Float,
    /// Signed bytes with a scale per output.
    Bytes,
}

enum Packed {
    Float(Matrix),
    Bytes(ByteMatrix),
}

/// `x · Wᵀ + b` over rows of `x`.
pub struct Linear {
    weight: Packed,
    bias: Option<Vec<f32>>,
}

impl Linear {
    /// A layer from a weight stored as `outputs` rows of `inputs`, the way
    /// a checkpoint stores it, and a bias of `outputs` values.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when the weight or the bias is not that size.
    pub fn new(
        weight: &[f32],
        bias: Option<Vec<f32>>,
        outputs: usize,
        inputs: usize,
        precision: Precision,
    ) -> Result<Self, MlError> {
        check(weight, outputs, inputs)?;
        if bias.as_ref().is_some_and(|bias| bias.len() != outputs) {
            return Err(MlError::Shape);
        }
        let weight = match precision {
            Precision::Float => Packed::Float(Matrix::from_weight(weight, outputs, inputs)),
            Precision::Bytes => Packed::Bytes(ByteMatrix::from_quantized(&Quantized::of(
                weight, outputs, inputs,
            )?)),
        };
        Ok(Self { weight, bias })
    }

    /// A layer from a weight already in bytes, as a file keeps it.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when the bias is not one value per output.
    pub fn from_quantized(weight: &Quantized, bias: Option<Vec<f32>>) -> Result<Self, MlError> {
        if bias
            .as_ref()
            .is_some_and(|bias| bias.len() != weight.outputs())
        {
            return Err(MlError::Shape);
        }
        Ok(Self {
            weight: Packed::Bytes(ByteMatrix::from_quantized(weight)),
            bias,
        })
    }

    /// The width of a row going in.
    #[must_use]
    pub fn inputs(&self) -> usize {
        match &self.weight {
            Packed::Float(weight) => weight.rows(),
            Packed::Bytes(weight) => weight.rows(),
        }
    }

    /// The width of a row coming out.
    #[must_use]
    pub fn outputs(&self) -> usize {
        match &self.weight {
            Packed::Float(weight) => weight.columns(),
            Packed::Bytes(weight) => weight.columns(),
        }
    }

    /// The bytes of memory the packed weight takes.
    #[must_use]
    pub fn held(&self) -> usize {
        match &self.weight {
            Packed::Float(weight) => weight.held(),
            Packed::Bytes(weight) => weight.held(),
        }
    }

    /// The layer over `rows` rows of `input`: `rows` rows of
    /// [`Self::outputs`].
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when `input` is not `rows` rows of
    /// [`Self::inputs`].
    pub fn forward(&self, input: &[f32], rows: usize) -> Result<Vec<f32>, MlError> {
        check(input, rows, self.inputs())?;
        let mut out = match &self.bias {
            Some(bias) => bias.repeat(rows),
            None => vec![0.0; rows * self.outputs()],
        };
        match &self.weight {
            Packed::Float(weight) => float::product_threads(input, rows, weight, &mut out),
            Packed::Bytes(weight) => bytes::product_threads(input, rows, weight, &mut out),
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::tests::noise;

    #[test]
    fn a_layer_is_the_weight_times_the_row_plus_the_bias() {
        let weight = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        for precision in [Precision::Float, Precision::Bytes] {
            let layer = Linear::new(&weight, Some(vec![10.0, 20.0]), 2, 3, precision).unwrap();
            assert_eq!((layer.inputs(), layer.outputs()), (3, 2));
            let out = layer.forward(&[1.0, 0.0, -1.0, 0.0, 2.0, 0.0], 2).unwrap();
            for (got, want) in out.iter().zip([8.0, 18.0, 14.0, 30.0]) {
                assert!((got - want).abs() < 0.1, "{precision:?}: {got} for {want}");
            }
        }
        let layer = Linear::new(&weight, None, 2, 3, Precision::Float).unwrap();
        assert_eq!(layer.forward(&[1.0, 1.0, 1.0], 1).unwrap(), [6.0, 15.0]);
    }

    #[test]
    fn a_weight_a_bias_or_an_input_of_the_wrong_size_is_refused() {
        let weight = [0.0; 6];
        assert!(Linear::new(&weight, None, 2, 4, Precision::Float).is_err());
        assert!(Linear::new(&weight, Some(vec![0.0; 3]), 2, 3, Precision::Bytes).is_err());
        let layer = Linear::new(&weight, None, 2, 3, Precision::Bytes).unwrap();
        assert_eq!(layer.forward(&[0.0; 5], 2).err(), Some(MlError::Shape));
        assert_eq!(layer.forward(&[], 0).unwrap(), Vec::<f32>::new());
    }

    #[test]
    fn bytes_hold_about_a_quarter_of_what_floats_do() {
        let mut seed = 3;
        let weight: Vec<f32> = (0..1024 * 1024).map(|_| noise(&mut seed)).collect();
        let float = Linear::new(&weight, None, 1024, 1024, Precision::Float).unwrap();
        let bytes = Linear::new(&weight, None, 1024, 1024, Precision::Bytes).unwrap();
        assert!(float.held() >= 4 * 1024 * 1024);
        assert!(bytes.held() * 39 < float.held() * 10);
    }

    #[test]
    fn a_layer_fed_no_numbers_answers_without_a_panic() {
        let weight = [1.0, f32::NAN, f32::INFINITY, 4.0];
        for precision in [Precision::Float, Precision::Bytes] {
            let layer = Linear::new(&weight, None, 2, 2, precision).unwrap();
            let out = layer.forward(&[f32::NAN, 1.0], 1).unwrap();
            assert_eq!(out.len(), 2);
        }
    }

    #[test]
    fn a_layer_from_stored_bytes_answers_as_the_one_made_from_floats() {
        let mut seed = 8;
        let weight: Vec<f32> = (0..40 * 50).map(|_| noise(&mut seed)).collect();
        let bias: Vec<f32> = (0..40).map(|_| noise(&mut seed)).collect();
        let input: Vec<f32> = (0..3 * 50).map(|_| noise(&mut seed)).collect();
        let made = Linear::new(&weight, Some(bias.clone()), 40, 50, Precision::Bytes).unwrap();
        let stored = Quantized::of(&weight, 40, 50).unwrap();
        let read = Linear::from_quantized(&stored, Some(bias)).unwrap();
        assert_eq!(
            read.forward(&input, 3).unwrap(),
            made.forward(&input, 3).unwrap()
        );
        assert!(Linear::from_quantized(&stored, Some(vec![0.0; 39])).is_err());
    }
}
