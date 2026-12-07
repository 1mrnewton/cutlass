//! Core ML: a compiled model (`.mlmodelc`) with one float input and one
//! float output, on the compute units the caller names.
//!
//! Apple's `MLModel` is used "on one thread or one dispatch queue at a
//! time", so predictions go through a mutex. Every call runs inside an
//! autorelease pool: the threads that call it are Rust threads, which have
//! none, and Core ML hands back autoreleased arrays.

use std::ffi::c_void;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::Mutex;

use block2::RcBlock;
use objc2::AnyThread;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_core_ml::{
    MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureProvider, MLFeatureValue, MLModel,
    MLModelConfiguration, MLMultiArray, MLMultiArrayDataType,
};
use objc2_foundation::{
    NSArray, NSDictionary, NSError, NSInteger, NSNumber, NSProcessInfo, NSString, NSURL,
};

/// The most values one input or output may hold: 64 Mi floats, 256 MB.
const MOST_VALUES: usize = 1 << 26;

/// Where Core ML may run a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ComputeUnits {
    Cpu,
    CpuAndGpu,
    /// The CPU and the Neural Engine, not the GPU (iOS 16 and macOS 13 on).
    CpuAndNeuralEngine,
    /// Whatever Core ML picks.
    All,
}

impl ComputeUnits {
    /// Its name in a log or a record: `cpu`, `gpu`, `ane` or `all`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::CpuAndGpu => "gpu",
            Self::CpuAndNeuralEngine => "ane",
            Self::All => "all",
        }
    }

    /// The units named by [`Self::name`].
    #[must_use]
    pub fn named(name: &str) -> Option<Self> {
        [
            Self::Cpu,
            Self::CpuAndGpu,
            Self::CpuAndNeuralEngine,
            Self::All,
        ]
        .into_iter()
        .find(|units| units.name() == name)
    }

    fn ml(self) -> MLComputeUnits {
        match self {
            Self::Cpu => MLComputeUnits::CPUOnly,
            Self::CpuAndGpu => MLComputeUnits::CPUAndGPU,
            Self::CpuAndNeuralEngine => MLComputeUnits::CPUAndNeuralEngine,
            Self::All => MLComputeUnits::All,
        }
    }
}

/// Why a model did not load or predict.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoreMlError {
    /// The model did not load; Core ML's words.
    Load(String),
    /// A prediction failed; Core ML's words.
    Predict(String),
    /// The input's values do not fill its shape, or a shape is too large.
    Shape,
    /// The output is missing, or not 16- or 32-bit floats.
    Output,
}

fn words(error: &NSError) -> String {
    error.localizedDescription().to_string()
}

/// A loaded Core ML model with one float input and one float output.
pub struct CoreMlModel {
    model: Mutex<Retained<MLModel>>,
    input: Retained<NSString>,
    output: Retained<NSString>,
}

// SAFETY: the model is only touched through the mutex, so one thread at a
// time uses it, as Apple's documentation asks; the two names are immutable
// strings, which Foundation lets any thread read.
unsafe impl Send for CoreMlModel {}
// SAFETY: as for `Send`: shared access goes through the mutex.
unsafe impl Sync for CoreMlModel {}

impl CoreMlModel {
    /// Load the compiled model at `path` (a `.mlmodelc` folder) to run on
    /// `units`, its input named `input` and its output `output`. The first
    /// load on a device may compile the model for its units, which can
    /// take many seconds; Core ML keeps that for later loads. Call it off
    /// the interface's thread.
    ///
    /// # Errors
    ///
    /// [`CoreMlError::Load`] when the folder is not a model Core ML loads.
    pub fn load(
        path: &Path,
        units: ComputeUnits,
        input: &str,
        output: &str,
    ) -> Result<Self, CoreMlError> {
        if !path.is_dir() {
            return Err(CoreMlError::Load(format!(
                "{} is not a model",
                path.display()
            )));
        }
        let url = NSURL::from_directory_path(path)
            .ok_or_else(|| CoreMlError::Load(format!("{} has no URL", path.display())))?;
        let model = autoreleasepool(|_| {
            // SAFETY: `new` returns a fresh configuration owned here.
            let configuration = unsafe { MLModelConfiguration::new() };
            // SAFETY: a plain setter taking one of the enum's values.
            unsafe { configuration.setComputeUnits(units.ml()) };
            // SAFETY: `url` is a file URL and `configuration` a live
            // configuration; the call returns a model or an error.
            unsafe { MLModel::modelWithContentsOfURL_configuration_error(&url, &configuration) }
                .map_err(|error| CoreMlError::Load(words(&error)))
        })?;
        Ok(Self {
            model: Mutex::new(model),
            input: NSString::from_str(input),
            output: NSString::from_str(output),
        })
    }

    /// The output for `values` laid out in `shape`, first axis outermost,
    /// as 32-bit floats in the same order.
    ///
    /// # Errors
    ///
    /// [`CoreMlError::Shape`] when `values` does not fill `shape`,
    /// [`CoreMlError::Predict`] when Core ML refuses, [`CoreMlError::Output`]
    /// when the output is not floats.
    pub fn predict(&self, values: &[f32], shape: &[usize]) -> Result<Vec<f32>, CoreMlError> {
        let count = shape
            .iter()
            .try_fold(1usize, |all, side| all.checked_mul(*side))
            .filter(|count| *count == values.len() && *count <= MOST_VALUES && !shape.is_empty())
            .ok_or(CoreMlError::Shape)?;
        let model = self
            .model
            .lock()
            .map_err(|_| CoreMlError::Predict("a prediction panicked".to_owned()))?;
        autoreleasepool(|_| {
            let array = input_array(values, shape, count)?;
            // SAFETY: `array` is a live multi-array.
            let value = unsafe { MLFeatureValue::featureValueWithMultiArray(&array) };
            let object: &AnyObject = value.as_ref();
            let dictionary: Retained<NSDictionary<NSString, AnyObject>> =
                NSDictionary::from_slices(&[&*self.input], &[object]);
            // SAFETY: every value in the dictionary is an MLFeatureValue,
            // as the initializer takes.
            let provider = unsafe {
                MLDictionaryFeatureProvider::initWithDictionary_error(
                    MLDictionaryFeatureProvider::alloc(),
                    &dictionary,
                )
            }
            .map_err(|error| CoreMlError::Predict(words(&error)))?;
            let provider = ProtocolObject::<dyn MLFeatureProvider>::from_ref(&*provider);
            // SAFETY: the model is held under the mutex, and `provider`
            // lives for the call.
            let out = unsafe { model.predictionFromFeatures_error(provider) }
                .map_err(|error| CoreMlError::Predict(words(&error)))?;
            // SAFETY: a lookup by name on the provider Core ML returned.
            let feature =
                unsafe { out.featureValueForName(&self.output) }.ok_or(CoreMlError::Output)?;
            // SAFETY: the value's own accessor; `None` when it is not an
            // array.
            let array = unsafe { feature.multiArrayValue() }.ok_or(CoreMlError::Output)?;
            read_array(&array)
        })
    }
}

/// A contiguous float32 multi-array holding `values` in `shape`.
fn input_array(
    values: &[f32],
    shape: &[usize],
    count: usize,
) -> Result<Retained<MLMultiArray>, CoreMlError> {
    let sides: Vec<Retained<NSNumber>> = shape
        .iter()
        .map(|side| NSInteger::try_from(*side).map(NSNumber::new_isize))
        .collect::<Result<_, _>>()
        .map_err(|_| CoreMlError::Shape)?;
    let sides = NSArray::from_retained_slice(&sides);
    // SAFETY: a fresh allocation with a shape of positive sides and a
    // float type; Core ML answers an error for a shape it cannot hold.
    let array = unsafe {
        MLMultiArray::initWithShape_dataType_error(
            MLMultiArray::alloc(),
            &sides,
            MLMultiArrayDataType::Float32,
        )
    }
    .map_err(|error| CoreMlError::Predict(words(&error)))?;
    let fits = std::cell::Cell::new(false);
    let fill = RcBlock::new(
        |bytes: NonNull<c_void>, size: NSInteger, strides: NonNull<NSArray<NSNumber>>| {
            // SAFETY: Core ML passes the array's strides, alive for the block.
            let strides = unsafe { strides.as_ref() };
            if !contiguous(strides, shape)
                || usize::try_from(size).map_or(true, |size| size < count * 4)
            {
                return;
            }
            // SAFETY: the buffer holds `size` bytes, at least `count` floats
            // laid out first-major (checked above), and is ours to write for
            // the block's duration.
            let out =
                unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr().cast::<f32>(), count) };
            out.copy_from_slice(values);
            fits.set(true);
        },
    );
    // SAFETY: the block only writes inside the buffer it is given.
    unsafe { array.getMutableBytesWithHandler(&fill) };
    if fits.get() {
        Ok(array)
    } else {
        Err(CoreMlError::Shape)
    }
}

/// Whether `strides` lay `shape` out first-major with no gaps.
fn contiguous(strides: &NSArray<NSNumber>, shape: &[usize]) -> bool {
    let strides: Vec<isize> = strides.iter().map(|stride| stride.as_isize()).collect();
    let mut expected = 1isize;
    strides.len() == shape.len()
        && shape.iter().zip(&strides).rev().all(|(side, stride)| {
            let fits = *stride == expected;
            expected = expected.saturating_mul(isize::try_from(*side).unwrap_or(isize::MAX));
            fits
        })
}

/// The values of a float multi-array, first axis outermost, whatever its
/// strides.
fn read_array(array: &MLMultiArray) -> Result<Vec<f32>, CoreMlError> {
    // SAFETY: plain accessors of a live array.
    let (kind, shape, strides) = unsafe { (array.dataType(), array.shape(), array.strides()) };
    let width = match kind {
        MLMultiArrayDataType::Float32 => 4,
        MLMultiArrayDataType::Float16 => 2,
        _ => return Err(CoreMlError::Output),
    };
    let shape: Vec<usize> = shape
        .iter()
        .map(|side| usize::try_from(side.as_isize()))
        .collect::<Result<_, _>>()
        .map_err(|_| CoreMlError::Output)?;
    let strides: Vec<usize> = strides
        .iter()
        .map(|side| usize::try_from(side.as_isize()))
        .collect::<Result<_, _>>()
        .map_err(|_| CoreMlError::Output)?;
    let count = shape
        .iter()
        .try_fold(1usize, |all, side| all.checked_mul(*side))
        .filter(|count| *count <= MOST_VALUES && strides.len() == shape.len())
        .ok_or(CoreMlError::Output)?;
    // The furthest element, plus one: the bytes the strides reach.
    let reach = shape
        .iter()
        .zip(&strides)
        .try_fold(1usize, |all, (side, stride)| {
            side.checked_sub(1)?.checked_mul(*stride)?.checked_add(all)
        })
        .ok_or(CoreMlError::Output)?;
    let mut out = Vec::with_capacity(count);
    let read = std::cell::RefCell::new(&mut out);
    let copy = RcBlock::new(|bytes: NonNull<c_void>, size: NSInteger| {
        if count == 0 || usize::try_from(size).map_or(true, |size| size < reach * width) {
            return;
        }
        // SAFETY: the buffer holds `size` bytes, which covers every element
        // the strides reach (checked above); it is read only in the block.
        let buffer =
            unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<u8>(), reach * width) };
        let Ok(mut out) = read.try_borrow_mut() else {
            return;
        };
        let mut index = vec![0usize; shape.len()];
        for _ in 0..count {
            let at = index
                .iter()
                .zip(&strides)
                .map(|(i, s)| i * s)
                .sum::<usize>()
                * width;
            let value = match width {
                4 => buffer
                    .get(at..at + 4)
                    .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]])),
                _ => buffer
                    .get(at..at + 2)
                    .map(|b| half_to_f32(u16::from_ne_bytes([b[0], b[1]]))),
            };
            out.push(value.unwrap_or(f32::NAN));
            for (axis, side) in shape.iter().enumerate().rev() {
                if let Some(i) = index.get_mut(axis) {
                    *i += 1;
                    if *i < *side {
                        break;
                    }
                    *i = 0;
                }
            }
        }
    });
    // SAFETY: the block only reads inside the buffer it is given.
    unsafe { array.getBytesWithHandler(&copy) };
    drop(copy);
    if out.len() == count {
        Ok(out)
    } else {
        Err(CoreMlError::Output)
    }
}

/// An IEEE half as a float.
fn half_to_f32(half: u16) -> f32 {
    let sign = if half & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((half >> 10) & 0x1f);
    let fraction = f32::from(half & 0x3ff);
    sign * match exponent {
        0 => fraction * 2f32.powi(-24),
        31 if fraction == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + fraction / 1024.0) * 2f32.powi(exponent - 15),
    }
}

/// The system's version in words, such as `Version 26.1 (Build 23B85)`:
/// what a record of a check on this device keys on, as a new system may
/// compile a model differently.
#[must_use]
pub fn os_version() -> String {
    NSProcessInfo::processInfo()
        .operatingSystemVersionString()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves_read_as_floats() {
        assert_eq!(half_to_f32(0x3c00), 1.0);
        assert_eq!(half_to_f32(0xc000), -2.0);
        assert_eq!(half_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(half_to_f32(0x7bff), 65_504.0);
        assert!(half_to_f32(0x7c00).is_infinite());
        assert!(half_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn compute_units_go_by_their_names() {
        for units in [
            ComputeUnits::Cpu,
            ComputeUnits::CpuAndGpu,
            ComputeUnits::CpuAndNeuralEngine,
            ComputeUnits::All,
        ] {
            assert_eq!(ComputeUnits::named(units.name()), Some(units));
        }
        assert_eq!(ComputeUnits::named("tpu"), None);
    }

    /// `tests/fixtures/affine.mlmodelc`: `y = 2 x + 1` over a float input
    /// `x` of shape [2, 3], made with coremltools 9.0 (`tools/whisper-coreml`
    /// README).
    #[test]
    fn a_model_predicts_on_every_compute_unit() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/affine.mlmodelc");
        let input = [0.0, 1.0, -2.0, 0.5, 100.0, -0.25];
        for units in [
            ComputeUnits::Cpu,
            ComputeUnits::CpuAndGpu,
            ComputeUnits::CpuAndNeuralEngine,
            ComputeUnits::All,
        ] {
            let model = CoreMlModel::load(&path, units, "x", "y").unwrap();
            let out = model.predict(&input, &[2, 3]).unwrap();
            assert_eq!(out, [1.0, 3.0, -3.0, 2.0, 201.0, 0.5], "{units:?}");
            // From another thread, as a job calls it.
            let out = std::thread::scope(|scope| {
                scope
                    .spawn(|| model.predict(&input, &[2, 3]))
                    .join()
                    .unwrap()
            });
            assert_eq!(out.unwrap().len(), 6);
            assert_eq!(model.predict(&input[..5], &[2, 3]), Err(CoreMlError::Shape));
            assert_eq!(model.predict(&input, &[]), Err(CoreMlError::Shape));
            assert!(matches!(
                model.predict(&input, &[3, 2]),
                Err(CoreMlError::Predict(_))
            ));
        }
        let named_wrong = CoreMlModel::load(&path, ComputeUnits::Cpu, "x", "z").unwrap();
        assert_eq!(
            named_wrong.predict(&input, &[2, 3]),
            Err(CoreMlError::Output)
        );
    }

    #[test]
    fn a_folder_that_is_not_a_model_does_not_load() {
        let dir = std::env::temp_dir().join(format!("cutlass-coreml-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(matches!(
            CoreMlModel::load(&dir, ComputeUnits::Cpu, "x", "y"),
            Err(CoreMlError::Load(_))
        ));
        assert!(matches!(
            CoreMlModel::load(&dir.join("missing.mlmodelc"), ComputeUnits::Cpu, "x", "y"),
            Err(CoreMlError::Load(_))
        ));
        std::fs::remove_dir_all(dir).unwrap();
        assert!(!os_version().is_empty());
    }
}
