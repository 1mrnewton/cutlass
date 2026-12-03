//! Whether this device's GPU gives the shaders' answers.
//!
//! A shader can compile and still be wrong on one GPU: on Metal a store
//! into one lane of a vector in workgroup memory was lost, and burn's
//! kernels gave wrong masks on an iPhone. So before a model trusts a GPU,
//! [`Gpu::check`] runs every operation on made-up values at shapes that
//! are not whole tiles, once on the GPU and once as plain sums on the CPU,
//! and compares. It takes a few milliseconds.
//!
//! A driver can abort the process instead of answering wrong; a shell that
//! cannot afford that runs the check in a process of its own.

use cutlass_ml::Quantized;

use crate::{Epilogue, Gpu, GpuError, Product, Strided, Tensor};

/// The most a GPU answer may differ from the CPU's, against the largest
/// value. The tests see differences near 1e-6; a wrong shader is off by
/// whole values.
const WORST: f32 = 1e-4;

impl Gpu {
    /// Run every operation on the GPU and on the CPU and compare. `Ok`
    /// gives the largest difference seen, against each answer's largest
    /// value.
    ///
    /// # Errors
    ///
    /// [`GpuError::Disagrees`] when an answer is past what rounding
    /// explains, naming the operation, and the errors of running it.
    pub fn check(&self) -> Result<f32, GpuError> {
        let mut run = Run {
            gpu: self,
            seed: 7,
            worst: 0.0,
        };
        run.linear()?;
        run.products()?;
        run.norm()?;
        run.attention()?;
        run.convolution()?;
        Ok(run.worst)
    }
}

struct Run<'a> {
    gpu: &'a Gpu,
    seed: u64,
    worst: f32,
}

impl Run<'_> {
    /// Values between -1 and 1, the same on every run.
    fn values(&mut self, count: usize) -> Vec<f32> {
        (0..count)
            .map(|_| {
                self.seed = self
                    .seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((self.seed >> 40) as f32 / (1u64 << 24) as f32).mul_add(2.0, -1.0)
            })
            .collect()
    }

    fn upload(&mut self, count: usize) -> Result<(Vec<f32>, Tensor), GpuError> {
        let values = self.values(count);
        let tensor = self.gpu.upload(&values)?;
        Ok((values, tensor))
    }

    /// Read `tensor` and hold it to `want`.
    fn compare(&mut self, what: &str, tensor: &Tensor, want: &[f32]) -> Result<(), GpuError> {
        let got = self.gpu.read(tensor)?;
        if got.len() != want.len() {
            return Err(GpuError::Shape);
        }
        let top = want.iter().fold(0.0f32, |top, value| top.max(value.abs()));
        let worst = got
            .iter()
            .zip(want)
            .fold(0.0f32, |worst, (got, want)| worst.max((got - want).abs()))
            / top.max(1e-6);
        // NaN is not below the limit either.
        if worst.is_nan() || worst > WORST {
            return Err(GpuError::Disagrees(format!("{what} is off by {worst}")));
        }
        self.worst = self.worst.max(worst);
        Ok(())
    }

    /// The byte multiply with each of its endings, at a shape that is not
    /// whole tiles in rows, outputs or steps.
    fn linear(&mut self) -> Result<(), GpuError> {
        let (rows, outputs, inputs) = (70, 130, 40);
        let weight = self.values(outputs * inputs);
        let bias = self.values(outputs);
        let input = self.values(rows * inputs);
        let stored = Quantized::of(&weight, outputs, inputs).map_err(|_| GpuError::Shape)?;
        let layer = self.gpu.linear(&stored, Some(&bias))?;
        let width = layer.padded_inputs();
        let padded: Vec<f32> = input
            .chunks(inputs)
            .flat_map(|row| {
                row.iter()
                    .copied()
                    .chain(std::iter::repeat_n(0.0, width - inputs))
            })
            .collect();
        let x = self.gpu.upload(&padded)?;
        let mut want = vec![0.0f32; rows * outputs];
        for (row, out) in input.chunks(inputs).zip(want.chunks_mut(outputs)) {
            for (o, value) in out.iter_mut().enumerate() {
                let bytes = &stored.bytes()[o * inputs..][..inputs];
                let sum = row
                    .iter()
                    .zip(bytes)
                    .fold(0.0f32, |sum, (x, w)| x.mul_add(f32::from(*w), sum));
                *value = sum.mul_add(stored.scales()[o], bias[o]);
            }
        }
        let silu = |v: f32| v / (1.0 + (-v).exp());
        let gelu = |v: f32| v * 0.5 * (1.0 + cutlass_ml::erf(v * std::f32::consts::FRAC_1_SQRT_2));
        for (name, epilogue, ended) in [
            ("the byte multiply", Epilogue::Store, want.clone()),
            (
                "the byte multiply with ReLU",
                Epilogue::Relu,
                want.iter().map(|v| v.max(0.0)).collect(),
            ),
            (
                "the byte multiply with SiLU",
                Epilogue::Silu,
                want.iter().map(|v| silu(*v)).collect(),
            ),
            (
                "the byte multiply with GELU",
                Epilogue::Gelu,
                want.iter().map(|v| gelu(*v)).collect(),
            ),
        ] {
            let out = self.gpu.zeros(rows * outputs)?;
            let mut pass = self.gpu.record();
            pass.linear(&x, rows, &layer, &out, epilogue)?;
            self.gpu.submit(pass);
            self.compare(name, &out, &ended)?;
        }
        let (start, out) = self.upload(rows * outputs)?;
        let mut pass = self.gpu.record();
        pass.linear(&x, rows, &layer, &out, Epilogue::Add(0.5))?;
        self.gpu.submit(pass);
        let added: Vec<f32> = start
            .iter()
            .zip(&want)
            .map(|(s, w)| w.mul_add(0.5, *s))
            .collect();
        self.compare("the byte multiply's residual", &out, &added)
    }

    /// The float multiply over two heads side by side, with the right side
    /// read both ways.
    fn products(&mut self) -> Result<(), GpuError> {
        let (rows, heads, width, others) = (70, 2, 20, 90);
        let (a, ga) = self.upload(rows * heads * width)?;
        let (b, gb) = self.upload(others * heads * width)?;
        let heads_at = Strided {
            offset: 0,
            row: heads * width,
            batch: width,
        };
        for transposed in [true, false] {
            let b_at = if transposed {
                heads_at
            } else {
                Strided {
                    offset: 0,
                    row: others,
                    batch: width * others,
                }
            };
            let c = self.gpu.zeros(heads * rows * others)?;
            let mut pass = self.gpu.record();
            pass.matmul(
                Product {
                    m: rows,
                    n: others,
                    k: width,
                    batch: heads,
                },
                (&ga, heads_at),
                (&gb, b_at),
                transposed,
                (
                    &c,
                    Strided {
                        offset: 0,
                        row: others,
                        batch: rows * others,
                    },
                ),
            )?;
            self.gpu.submit(pass);
            let mut want = vec![0.0f32; heads * rows * others];
            for head in 0..heads {
                for i in 0..rows {
                    for j in 0..others {
                        let mut sum = 0.0f32;
                        for s in 0..width {
                            let left = a[i * heads * width + head * width + s];
                            let right = if transposed {
                                b[j * heads * width + head * width + s]
                            } else {
                                b[head * width * others + s * others + j]
                            };
                            sum = left.mul_add(right, sum);
                        }
                        want[(head * rows + i) * others + j] = sum;
                    }
                }
            }
            self.compare("the float multiply", &c, &want)?;
        }
        Ok(())
    }

    /// Layer norm at the encoder's width.
    fn norm(&mut self) -> Result<(), GpuError> {
        let (rows, width) = (5, 1024);
        let (input, gi) = self.upload(rows * width)?;
        let (weight, gw) = self.upload(width)?;
        let (bias, gb) = self.upload(width)?;
        let want =
            cutlass_ml::layer_norm(&input, &weight, &bias, 1e-5).map_err(|_| GpuError::Shape)?;
        let out = self.gpu.zeros(input.len())?;
        let mut pass = self.gpu.record();
        pass.layer_norm(&gi, &gw, &gb, &out, width, 1e-5)?;
        self.gpu.submit(pass);
        self.compare("layer norm", &out, &want)
    }

    /// The queries' two biases and the relative-position softmax.
    fn attention(&mut self) -> Result<(), GpuError> {
        let (time, heads, width) = (9, 2, 6);
        let columns = heads * width;
        let (query, gq) = self.upload(time * columns)?;
        let (bias_u, gu) = self.upload(columns)?;
        let (bias_v, gv) = self.upload(columns)?;
        let u = self.gpu.zeros(query.len())?;
        let v = self.gpu.zeros(query.len())?;
        let mut pass = self.gpu.record();
        pass.biased(&gq, &gu, &gv, &u, &v)?;
        self.gpu.submit(pass);
        let plus = |bias: &[f32]| -> Vec<f32> {
            query
                .iter()
                .enumerate()
                .map(|(at, q)| q + bias[at % columns])
                .collect()
        };
        self.compare("the first position bias", &u, &plus(&bias_u))?;
        self.compare("the second position bias", &v, &plus(&bias_v))?;

        let span = 2 * time - 1;
        let (scores, gs) = self.upload(heads * time * time)?;
        let (placed, gp) = self.upload(heads * time * span)?;
        let mut want = scores;
        for head in 0..heads {
            for i in 0..time {
                let row = &mut want[(head * time + i) * time..][..time];
                for (j, score) in row.iter_mut().enumerate() {
                    *score = (*score + placed[(head * time + i) * span + time - 1 - i + j]) * 0.25;
                }
                cutlass_ml::softmax_rows(row, time).map_err(|_| GpuError::Shape)?;
            }
        }
        let mut pass = self.gpu.record();
        pass.relative_softmax(&gs, &gp, heads, time, 0.25)?;
        self.gpu.submit(pass);
        self.compare("the relative softmax", &gs, &want)?;

        let (plain, gplain) = self.upload(heads * time * time)?;
        let mut want = plain;
        for row in want.chunks_mut(time) {
            for score in row.iter_mut() {
                *score *= 0.125;
            }
            cutlass_ml::softmax_rows(row, time).map_err(|_| GpuError::Shape)?;
        }
        let mut pass = self.gpu.record();
        pass.softmax(&gplain, heads, time, 0.125)?;
        self.gpu.submit(pass);
        self.compare("the softmax", &gplain, &want)
    }

    /// The convolution's gate, then the depthwise convolution with its
    /// folded norm and SiLU.
    fn convolution(&mut self) -> Result<(), GpuError> {
        let (time, width, taps) = (12, 5, 9);
        let (wide, gwide) = self.upload(time * 2 * width)?;
        let gated = self.gpu.zeros(time * width)?;
        let mut pass = self.gpu.record();
        pass.gate(&gwide, &gated, width)?;
        self.gpu.submit(pass);
        let want_gated: Vec<f32> = wide
            .chunks(2 * width)
            .flat_map(|row| {
                let (left, right) = row.split_at(width);
                left.iter()
                    .zip(right)
                    .map(|(l, r)| l * cutlass_ml::sigmoid(*r))
                    .collect::<Vec<_>>()
            })
            .collect();
        self.compare("the gate", &gated, &want_gated)?;

        let (filter, gf) = self.upload(taps * width)?;
        let (bias, gb) = self.upload(width)?;
        let (scale, gsc) = self.upload(width)?;
        let (shift, gsh) = self.upload(width)?;
        let out = self.gpu.zeros(time * width)?;
        let mut pass = self.gpu.record();
        pass.depthwise(&gated, &gf, &gb, &gsc, &gsh, &out)?;
        self.gpu.submit(pass);
        let mut want = vec![0.0f32; time * width];
        for frame in 0..time {
            for c in 0..width {
                let mut sum = bias[c];
                for s in 0..taps {
                    if let Some(source) = (frame + s).checked_sub(taps / 2).filter(|v| *v < time) {
                        sum = filter[s * width + c].mul_add(want_gated[source * width + c], sum);
                    }
                }
                let normed = sum.mul_add(scale[c], shift[c]);
                want[frame * width + c] = normed * cutlass_ml::sigmoid(normed);
            }
        }
        self.compare("the depthwise convolution", &out, &want)
    }
}
