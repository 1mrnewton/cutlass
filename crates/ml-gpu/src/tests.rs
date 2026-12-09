use std::time::Instant;

use cutlass_ml::{Precision, Quantized};

use super::*;

/// A small repeatable stream of values between -1 and 1.
fn noise(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32).mul_add(2.0, -1.0)
}

fn values(count: usize, seed: &mut u64) -> Vec<f32> {
    (0..count).map(|_| noise(seed)).collect()
}

/// The GPU, or `None` on a machine without one.
fn gpu() -> Option<Gpu> {
    match Gpu::open() {
        Ok(gpu) => Some(gpu),
        Err(error) if std::env::var_os("CUTLASS_REQUIRE_GPU").is_some() => {
            panic!("{error}")
        }
        Err(error) => {
            eprintln!("skipped: {error}");
            None
        }
    }
}

/// The largest difference between two answers, against the largest value.
fn worst(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let top = want.iter().fold(0.0f32, |top, value| top.max(value.abs()));
    got.iter()
        .zip(want)
        .fold(0.0f32, |worst, (got, want)| worst.max((got - want).abs()))
        / top.max(1e-6)
}

/// `rows` of `inputs` padded to the layer's width.
fn padded(input: &[f32], inputs: usize, width: usize) -> Vec<f32> {
    input
        .chunks(inputs)
        .flat_map(|row| {
            let mut row = row.to_vec();
            row.resize(width, 0.0);
            row
        })
        .collect()
}

#[test]
fn a_byte_layer_answers_as_the_cpu_float_layer_of_the_same_weight() {
    let Some(gpu) = gpu() else { return };
    let mut seed = 5;
    // Rows and outputs that are not whole tiles, inputs not a whole step.
    for (rows, outputs, inputs) in [(1, 3, 5), (70, 130, 40), (375, 256, 1024)] {
        let weight = values(outputs * inputs, &mut seed);
        let bias = values(outputs, &mut seed);
        let input = values(rows * inputs, &mut seed);
        let stored = Quantized::of(&weight, outputs, inputs).unwrap();
        // The CPU float layer of the weight as the bytes hold it.
        let rounded: Vec<f32> = stored
            .bytes()
            .chunks(inputs)
            .zip(stored.scales())
            .flat_map(|(row, scale)| row.iter().map(move |byte| f32::from(*byte) * scale))
            .collect();
        let cpu = cutlass_ml::Linear::new(
            &rounded,
            Some(bias.clone()),
            outputs,
            inputs,
            Precision::Float,
        )
        .unwrap();
        let layer = gpu.linear(&stored, Some(&bias)).unwrap();
        let x = gpu
            .upload(&padded(&input, inputs, layer.padded_inputs()))
            .unwrap();
        let want = cpu.forward(&input, rows).unwrap();
        for (epilogue, want) in [
            (Epilogue::Store, want.clone()),
            (Epilogue::Relu, want.iter().map(|v| v.max(0.0)).collect()),
            (
                Epilogue::Silu,
                want.iter().map(|v| v / (1.0 + (-v).exp())).collect(),
            ),
        ] {
            let out = gpu.zeros(rows * outputs).unwrap();
            let mut pass = gpu.record();
            pass.linear(&x, rows, &layer, &out, epilogue).unwrap();
            gpu.submit(pass);
            let got = gpu.read(&out).unwrap();
            let error = worst(&got, &want);
            assert!(
                error < 1e-5,
                "{rows}x{outputs}x{inputs} {epilogue:?}: {error}"
            );
        }
        // A residual: half the answer added to what is there.
        let start = values(rows * outputs, &mut seed);
        let out = gpu.upload(&start).unwrap();
        let mut pass = gpu.record();
        pass.linear(&x, rows, &layer, &out, Epilogue::Add(0.5))
            .unwrap();
        gpu.submit(pass);
        let want: Vec<f32> = start
            .iter()
            .zip(&want)
            .map(|(s, w)| w.mul_add(0.5, *s))
            .collect();
        assert!(worst(&gpu.read(&out).unwrap(), &want) < 1e-5);
    }
}

#[test]
fn a_tensor_of_the_wrong_size_is_refused() {
    let Some(gpu) = gpu() else { return };
    let stored = Quantized::of(&[0.5; 6], 2, 3).unwrap();
    assert_eq!(
        gpu.linear(&stored, Some(&[0.0; 3])).err(),
        Some(GpuError::Shape)
    );
    let layer = gpu.linear(&stored, None).unwrap();
    let x = gpu.zeros(16).unwrap();
    let out = gpu.zeros(3).unwrap();
    let mut pass = gpu.record();
    assert_eq!(
        pass.linear(&x, 1, &layer, &out, Epilogue::Store),
        Err(GpuError::Shape)
    );
    assert_eq!(gpu.write(&out, &[0.0; 2]), Err(GpuError::Shape));
    assert_eq!(gpu.read(&gpu.zeros(0).unwrap()).unwrap(), Vec::<f32>::new());
}

/// How fast the byte multiply runs at the encoder's largest shape.
/// `cargo test -p cutlass-ml-gpu --release -- --ignored --nocapture speed`
#[test]
#[ignore = "a measurement, not a check"]
fn speed_of_the_byte_multiply() {
    let Some(gpu) = gpu() else { return };
    println!("{}", gpu.name());
    let mut seed = 9;
    for (rows, outputs, inputs) in [(375, 4096, 1024), (375, 1024, 4096), (375, 1024, 1024)] {
        let stored = Quantized::of(&values(outputs * inputs, &mut seed), outputs, inputs).unwrap();
        let layer = gpu.linear(&stored, None).unwrap();
        let x = gpu.upload(&values(rows * inputs, &mut seed)).unwrap();
        let out = gpu.zeros(rows * outputs).unwrap();
        let runs = 50;
        let mut best = f64::MAX;
        for _ in 0..3 {
            let started = Instant::now();
            let mut pass = gpu.record();
            for _ in 0..runs {
                pass.linear(&x, rows, &layer, &out, Epilogue::Store)
                    .unwrap();
            }
            gpu.submit(pass);
            gpu.read(&out).unwrap();
            best = best.min(started.elapsed().as_secs_f64() / f64::from(runs));
        }
        let flops = 2.0 * (rows * outputs * inputs) as f64;
        println!(
            "{rows}x{outputs}x{inputs}: {:.3} ms, {:.0} GFLOP/s",
            best * 1e3,
            flops / best / 1e9
        );
    }
}

#[test]
fn a_float_product_reads_each_heads_columns_in_place() {
    let Some(gpu) = gpu() else { return };
    let mut seed = 11;
    // Two heads of 20 columns side by side in rows of 40, 70 rows.
    let (rows, heads, width, others) = (70, 2, 20, 90);
    let a = values(rows * heads * width, &mut seed);
    let b = values(others * heads * width, &mut seed);
    let ga = gpu.upload(&a).unwrap();
    let gb = gpu.upload(&b).unwrap();
    for transposed in [true, false] {
        // Transposed: b is `others` rows of the heads' columns. Not: b is
        // `width` rows of `others`, one block per head.
        let (b_at, k) = if transposed {
            (
                Strided {
                    offset: 0,
                    row: heads * width,
                    batch: width,
                },
                width,
            )
        } else {
            (
                Strided {
                    offset: 0,
                    row: others,
                    batch: width * others,
                },
                width,
            )
        };
        let c = gpu.zeros(heads * rows * others).unwrap();
        let mut pass = gpu.record();
        pass.matmul(
            Product {
                m: rows,
                n: others,
                k,
                batch: heads,
            },
            (
                &ga,
                Strided {
                    offset: 0,
                    row: heads * width,
                    batch: width,
                },
            ),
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
        )
        .unwrap();
        gpu.submit(pass);
        let got = gpu.read(&c).unwrap();
        let mut want = vec![0.0f32; heads * rows * others];
        for head in 0..heads {
            for i in 0..rows {
                for j in 0..others {
                    let mut sum = 0.0f32;
                    for s in 0..k {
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
        assert!(worst(&got, &want) < 1e-5, "transposed {transposed}");
    }
    // A matrix that would run past its tensor is refused.
    let c = gpu.zeros(10).unwrap();
    let mut pass = gpu.record();
    let at = Strided {
        offset: 0,
        row: 40,
        batch: 0,
    };
    assert_eq!(
        pass.matmul(
            Product {
                m: 70,
                n: 90,
                k: 20,
                batch: 1
            },
            (&ga, at),
            (&gb, at),
            true,
            (&c, at)
        ),
        Err(GpuError::Shape)
    );
}

#[test]
fn layer_norm_answers_as_the_cpu_one() {
    let Some(gpu) = gpu() else { return };
    let mut seed = 13;
    for width in [3, 1024, 1500] {
        let rows = 7;
        let input = values(rows * width, &mut seed);
        let weight = values(width, &mut seed);
        let bias = values(width, &mut seed);
        let want = cutlass_ml::layer_norm(&input, &weight, &bias, 1e-5).unwrap();
        let out = gpu.zeros(input.len()).unwrap();
        let mut pass = gpu.record();
        pass.layer_norm(
            &gpu.upload(&input).unwrap(),
            &gpu.upload(&weight).unwrap(),
            &gpu.upload(&bias).unwrap(),
            &out,
            width,
            1e-5,
        )
        .unwrap();
        gpu.submit(pass);
        assert!(worst(&gpu.read(&out).unwrap(), &want) < 1e-5, "{width}");
    }
}

#[test]
fn the_attention_pieces_answer_as_the_cpu_ones() {
    let Some(gpu) = gpu() else { return };
    let mut seed = 17;
    let (time, heads, width) = (9, 2, 6);
    let query = values(time * heads * width, &mut seed);
    let bias_u = values(heads * width, &mut seed);
    let bias_v = values(heads * width, &mut seed);
    let u = gpu.zeros(query.len()).unwrap();
    let v = gpu.zeros(query.len()).unwrap();
    let mut pass = gpu.record();
    pass.biased(
        &gpu.upload(&query).unwrap(),
        &gpu.upload(&bias_u).unwrap(),
        &gpu.upload(&bias_v).unwrap(),
        &u,
        &v,
    )
    .unwrap();
    gpu.submit(pass);
    let want_u: Vec<f32> = query
        .iter()
        .enumerate()
        .map(|(at, q)| q + bias_u[at % (heads * width)])
        .collect();
    assert!(worst(&gpu.read(&u).unwrap(), &want_u) < 1e-6);
    let want_v: Vec<f32> = query
        .iter()
        .enumerate()
        .map(|(at, q)| q + bias_v[at % (heads * width)])
        .collect();
    assert!(worst(&gpu.read(&v).unwrap(), &want_v) < 1e-6);

    let span = 2 * time - 1;
    let scores = values(heads * time * time, &mut seed);
    let placed = values(heads * time * span, &mut seed);
    let mut want = scores.clone();
    for head in 0..heads {
        for i in 0..time {
            let row = &mut want[(head * time + i) * time..][..time];
            for (j, score) in row.iter_mut().enumerate() {
                *score = (*score + placed[(head * time + i) * span + time - 1 - i + j]) * 0.25;
            }
            cutlass_ml::softmax_rows(row, time).unwrap();
        }
    }
    let gscores = gpu.upload(&scores).unwrap();
    let mut pass = gpu.record();
    pass.relative_softmax(&gscores, &gpu.upload(&placed).unwrap(), heads, time, 0.25)
        .unwrap();
    gpu.submit(pass);
    assert!(worst(&gpu.read(&gscores).unwrap(), &want) < 1e-5);
}

#[test]
fn the_convolution_pieces_answer_as_the_cpu_ones() {
    let Some(gpu) = gpu() else { return };
    let mut seed = 19;
    let (time, width, taps) = (12, 5, 9);
    let wide = values(time * 2 * width, &mut seed);
    let gated = gpu.zeros(time * width).unwrap();
    let mut pass = gpu.record();
    pass.gate(&gpu.upload(&wide).unwrap(), &gated, width)
        .unwrap();
    gpu.submit(pass);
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
    assert!(worst(&gpu.read(&gated).unwrap(), &want_gated) < 1e-6);

    let filter = values(taps * width, &mut seed);
    let bias = values(width, &mut seed);
    let scale = values(width, &mut seed);
    let shift = values(width, &mut seed);
    let out = gpu.zeros(time * width).unwrap();
    let mut pass = gpu.record();
    pass.depthwise(
        &gated,
        &gpu.upload(&filter).unwrap(),
        &gpu.upload(&bias).unwrap(),
        &gpu.upload(&scale).unwrap(),
        &gpu.upload(&shift).unwrap(),
        &out,
    )
    .unwrap();
    gpu.submit(pass);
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
    assert!(worst(&gpu.read(&out).unwrap(), &want) < 1e-5);
}

#[test]
fn the_device_check_passes_on_this_gpu() {
    let Some(gpu) = gpu() else { return };
    let worst = gpu.check().unwrap();
    assert!(worst < 1e-5, "{worst}");
}

/// A new tensor reads back as zeros, after another of the same size was
/// written and dropped, so a buffer's memory is not handed on as it was.
#[test]
fn zeros_are_zeros() {
    let Some(gpu) = gpu() else {
        return;
    };
    let len = 1 << 20;
    drop(gpu.upload(&vec![7.0; len]).unwrap());
    let zeros = gpu.zeros(len).unwrap();
    assert!(gpu.read(&zeros).unwrap().iter().all(|value| *value == 0.0));
    assert_eq!(gpu.read(&gpu.zeros(0).unwrap()).unwrap(), Vec::<f32>::new());
}

#[test]
fn marks_tell_which_parts_ran_to_their_end() {
    let Some(gpu) = gpu() else { return };
    let marks = gpu.marks(3).unwrap();
    assert!(
        !gpu.marked(&marks).unwrap(),
        "a mark set before any part ran"
    );
    for at in 0..3 {
        gpu.submit_marked(gpu.record(), &marks, at).unwrap();
    }
    assert!(gpu.marked(&marks).unwrap());
    gpu.clear_marks(&marks);
    gpu.submit_marked(gpu.record(), &marks, 0).unwrap();
    // A part ended before its end sets no mark: here, one never marked.
    gpu.submit(gpu.record());
    gpu.submit_marked(gpu.record(), &marks, 2).unwrap();
    assert!(!gpu.marked(&marks).unwrap());
    assert_eq!(
        gpu.submit_marked(gpu.record(), &marks, 3).err(),
        Some(GpuError::Shape)
    );
}
