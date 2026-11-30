//! Made-up weights for a model's tests: every weight the model asks for,
//! with the shape it asks for, filled as PyTorch starts a layer (uniform
//! within one over the root of what each output reads). A batch norm's
//! variance is kept between a half and one and a half, so the folding
//! divides by something sensible.

use std::cell::RefCell;
use std::collections::HashMap;

use cutlass_ml::MlError;

use crate::engine::Source;

/// Weights by name, each with its shape.
pub(crate) type Made = HashMap<String, (Vec<usize>, Vec<f32>)>;

/// Answers every name with zeros, and notes what was asked.
struct Asked {
    names: RefCell<Vec<(String, Vec<usize>)>>,
    zeros: Vec<f32>,
}

impl Source for Asked {
    fn get(&self, name: &str, shape: &[usize]) -> Result<&[f32], MlError> {
        self.names
            .borrow_mut()
            .push((name.to_owned(), shape.to_vec()));
        self.zeros
            .get(..shape.iter().product::<usize>())
            .ok_or(MlError::Shape)
    }
}

/// Every weight `build` reads, made up from `seed`.
pub(crate) fn made_up(seed: u64, build: impl Fn(&dyn Source) -> Result<(), MlError>) -> Made {
    let asked = Asked {
        names: RefCell::new(Vec::new()),
        zeros: vec![0.0; 1 << 22],
    };
    build(&asked).unwrap();
    let mut state = seed;
    let mut uniform = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 40) as f32 / (1u64 << 24) as f32).mul_add(2.0, -1.0)
    };
    let mut made = Made::new();
    for (name, shape) in asked.names.into_inner() {
        let count: usize = shape.iter().product();
        let reads: usize = shape.iter().skip(1).product::<usize>().max(1);
        let values = if name.ends_with("running_var") {
            (0..count).map(|_| 1.0 + 0.5 * uniform()).collect()
        } else {
            let bound = 1.0 / (reads as f32).sqrt();
            (0..count).map(|_| uniform() * bound).collect()
        };
        made.insert(name, (shape, values));
    }
    made
}

/// Whether this machine has a GPU to test on; says so when not.
pub(crate) fn gpu_or_skip() -> bool {
    let has = cutlass_ml_gpu::Gpu::shared().is_ok();
    if !has {
        let _ = std::io::Write::write_all(&mut std::io::stderr(), b"skipped: no GPU\n");
    }
    has
}
