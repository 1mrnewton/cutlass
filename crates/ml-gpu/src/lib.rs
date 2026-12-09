//! The inference engine's GPU path: the operations a hand-written model
//! needs, as wgpu compute shaders in WGSL.
//!
//! wgpu turns the one set of shaders into Metal on Apple devices, Vulkan
//! on Android and Linux, and Direct3D 12 or Vulkan on Windows. Every
//! shader keeps to what every GPU has: 32-bit integers and floats,
//! workgroups of 256, and the device's own limits, which [`Gpu::open`]
//! reads and checks. Two optional features are used where the GPU has
//! them, each with a way without: half precision for the convolutions
//! that ask for it, and subgroups for the sums and largest values that
//! would otherwise meet in shared memory.
//!
//! Values live on the GPU as [`Tensor`]s of 32-bit floats and stay there
//! between operations: a model records its whole forward pass into a
//! [`Recorder`], submits it once and reads back only its answer. A weight
//! that meets the input through a matrix multiply is a [`Linear`], kept in
//! bytes with a scale per output as [`cutlass_ml::Quantized`] holds it, so
//! a model takes a quarter of the memory its floats would. The input
//! stays in floats: only the weight is rounded, which keeps the answer
//! closer to the float model's than the CPU's byte path, which rounds both.
//!
//! The GPU's answers are not trusted before [`Gpu::check`] has held every
//! operation to the CPU's on this device; the shaders' own tests do the
//! same at more shapes.

#![forbid(unsafe_code)]

mod check;
mod graph;
mod ops;
mod shaders;

pub use graph::{GpuConv, GpuGraph, GpuTensor};
pub use ops::{Epilogue, Product, Strided};

use std::sync::mpsc;

use cutlass_ml::Quantized;

use shaders::Pipelines;

/// Invocations in every workgroup the shaders use.
const WORKGROUP: u32 = 256;

/// Why the GPU did not run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuError {
    /// No GPU, or one that runs no compute shaders or lacks what these
    /// shaders need; the reason says which.
    NoDevice(String),
    /// A tensor does not have the size an operation's shape says, or a
    /// size is past what one dispatch can cover.
    Shape,
    /// The device was lost or a read back did not finish.
    Lost(String),
    /// [`Gpu::check`] found an operation whose answers differ from the
    /// CPU's; the reason names it.
    Disagrees(String),
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoDevice(why) => write!(f, "no GPU for the models: {why}"),
            Self::Shape => f.write_str("a tensor does not have the size its shape says"),
            Self::Lost(why) => write!(f, "the GPU stopped: {why}"),
            Self::Disagrees(why) => write!(f, "the GPU's answers are wrong: {why}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// The GPU [`Gpu::shared`] opens once for the whole process.
static SHARED: std::sync::OnceLock<Result<std::sync::Arc<Gpu>, GpuError>> =
    std::sync::OnceLock::new();

/// A GPU opened for the models, with its shaders built.
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: Pipelines,
    limits: wgpu::Limits,
    name: String,
    /// Whether it is a Mali GPU (Arm's vendor id), whose shaders want few
    /// registers an invocation and gain nothing from shared memory: its
    /// products and linear layers run as matmul_mali.wgsl and
    /// graph/linear4.wgsl. The timings set it either way.
    mali: std::sync::atomic::AtomicBool,
    /// One word, bound where a shader's input goes unread.
    nothing: wgpu::Buffer,
    /// The graph operations' pipelines, built when first asked for: for
    /// maps stored in f32, and for maps stored in f16.
    graph: std::sync::OnceLock<std::sync::Arc<graph::Pipelines>>,
    graph_half: std::sync::OnceLock<std::sync::Arc<graph::Pipelines>>,
    /// The two without subgroups, for the tests.
    #[cfg(test)]
    plain: [std::sync::OnceLock<std::sync::Arc<graph::Pipelines>>; 2],
    /// Buffers no tensor holds any more, kept to be used again.
    pool: std::sync::Arc<graph::Pool>,
}

/// Floats on the GPU.
pub struct Tensor {
    buffer: wgpu::Buffer,
    len: usize,
}

impl Tensor {
    /// How many floats it holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether it holds none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// A linear layer on the GPU: its weight in bytes with a scale per
/// output, and a bias (zeros when the layer has none).
pub struct Linear {
    weight: wgpu::Buffer,
    scale: wgpu::Buffer,
    bias: wgpu::Buffer,
    outputs: usize,
    inputs: usize,
    /// The inputs padded to the multiply's step; a padded weight is zero
    /// there, and the input is padded by the caller.
    padded: usize,
}

impl Linear {
    /// The width of a row going in.
    #[must_use]
    pub fn inputs(&self) -> usize {
        self.inputs
    }

    /// The width of a row coming out.
    #[must_use]
    pub fn outputs(&self) -> usize {
        self.outputs
    }
}

/// The multiply's step along the inputs.
const STEP: usize = 16;

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

impl Gpu {
    /// The machine's high-performance GPU, with every shader built.
    ///
    /// # Errors
    ///
    /// [`GpuError::NoDevice`] when there is none, or it cannot run these
    /// shaders.
    pub fn open() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..wgpu::RequestAdapterOptions::default()
        }))
        .map_err(|error| GpuError::NoDevice(error.to_string()))?;
        let limits = adapter.limits();
        able(adapter.get_downlevel_capabilities().flags, &limits)?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("cutlass-ml-gpu"),
            // Both optional: the shaders have a way without each.
            required_features: adapter.features()
                & (wgpu::Features::SHADER_F16 | wgpu::Features::SUBGROUP),
            required_limits: limits.clone(),
            ..wgpu::DeviceDescriptor::default()
        }))
        .map_err(|error| GpuError::NoDevice(error.to_string()))?;
        let pipelines = Pipelines::new(&device);
        let info = adapter.get_info();
        let nothing = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cutlass-ml-gpu nothing"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        Ok(Self {
            device,
            queue,
            pipelines,
            limits,
            name: format!("{} ({:?})", info.name, info.backend),
            mali: std::sync::atomic::AtomicBool::new(info.vendor == 0x13B5),
            nothing,
            graph: std::sync::OnceLock::new(),
            graph_half: std::sync::OnceLock::new(),
            #[cfg(test)]
            plain: [std::sync::OnceLock::new(), std::sync::OnceLock::new()],
            pool: std::sync::Arc::default(),
        })
    }

    /// The machine's GPU opened once for the whole process, the same
    /// handle to every model. Opening is tried once; its answer is kept.
    ///
    /// # Errors
    ///
    /// [`GpuError::NoDevice`] as [`Self::open`] gives it.
    pub fn shared() -> Result<std::sync::Arc<Self>, GpuError> {
        SHARED
            .get_or_init(|| Self::open().map(std::sync::Arc::new))
            .clone()
    }

    /// Frees the buffers the shared GPU keeps for maps to come, when it
    /// was opened: for after a model's work, so the next model, or the
    /// CPU, has that memory. A phone stops an app that holds too much.
    /// Returns the bytes freed.
    pub fn release_shared() -> u64 {
        match SHARED.get() {
            Some(Ok(gpu)) => gpu.pool.release(),
            _ => 0,
        }
    }

    /// The most floats one tensor can hold here.
    #[must_use]
    pub fn largest(&self) -> usize {
        usize::try_from(self.limits.max_storage_buffer_binding_size / 4).unwrap_or(usize::MAX)
    }

    /// The GPU's name and the graphics interface wgpu reaches it through.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    fn storage(&self, bytes: &[u8]) -> Result<wgpu::Buffer, GpuError> {
        use wgpu::util::DeviceExt;
        let size = u64::try_from(bytes.len()).map_err(|_| GpuError::Shape)?;
        if size > self.limits.max_storage_buffer_binding_size {
            return Err(GpuError::Shape);
        }
        // An empty binding is not allowed; one word stands in.
        let contents = if bytes.is_empty() { &[0; 4][..] } else { bytes };
        Ok(self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            }))
    }

    /// `values` copied onto the GPU.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when it is past one binding's limit.
    pub fn upload(&self, values: &[f32]) -> Result<Tensor, GpuError> {
        Ok(Tensor {
            buffer: self.storage(&bytes_of(values))?,
            len: values.len(),
        })
    }

    /// `len` zeros on the GPU.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when it is past one binding's limit.
    pub fn zeros(&self, len: usize) -> Result<Tensor, GpuError> {
        let bytes = len.checked_mul(4).ok_or(GpuError::Shape)?;
        let size = u64::try_from(bytes.max(4)).map_err(|_| GpuError::Shape)?;
        if size > self.limits.max_storage_buffer_binding_size {
            return Err(GpuError::Shape);
        }
        // WebGPU starts every buffer at zero, so nothing is copied up: a
        // copy went through a mapped staging buffer as large again.
        Ok(Tensor {
            buffer: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            len,
        })
    }

    /// Replace what `tensor` holds with `values`, which must be as long.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when it is not.
    pub fn write(&self, tensor: &Tensor, values: &[f32]) -> Result<(), GpuError> {
        if values.len() != tensor.len {
            return Err(GpuError::Shape);
        }
        if !values.is_empty() {
            self.queue
                .write_buffer(&tensor.buffer, 0, &bytes_of(values));
        }
        Ok(())
    }

    /// A linear layer from a weight in bytes and an optional bias of one
    /// value per output.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when the bias is not one value per output, or
    /// the weight is past one binding's limit.
    pub fn linear(&self, weight: &Quantized, bias: Option<&[f32]>) -> Result<Linear, GpuError> {
        let (outputs, inputs) = (weight.outputs(), weight.inputs());
        if bias.is_some_and(|bias| bias.len() != outputs) {
            return Err(GpuError::Shape);
        }
        let padded = inputs.div_ceil(STEP) * STEP;
        let mut words = vec![0u8; outputs * padded];
        if inputs > 0 {
            for (row, bytes) in words.chunks_mut(padded).zip(weight.bytes().chunks(inputs)) {
                for (word, byte) in row.iter_mut().zip(bytes) {
                    *word = byte.to_le_bytes()[0];
                }
            }
        }
        let zeros = vec![0.0; outputs];
        Ok(Linear {
            weight: self.storage(&words)?,
            scale: self.storage(&bytes_of(weight.scales()))?,
            bias: self.storage(&bytes_of(bias.unwrap_or(&zeros)))?,
            outputs,
            inputs,
            padded,
        })
    }

    /// What `tensor` holds, once every submitted pass has run.
    ///
    /// # Errors
    ///
    /// [`GpuError::Lost`] when the device stops before the copy is read.
    pub fn read(&self, tensor: &Tensor) -> Result<Vec<f32>, GpuError> {
        let bytes = self.read_bytes(&tensor.buffer, tensor.len * 4)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect())
    }

    /// The first `bytes` of `buffer`, read as [`Self::read`] reads: a
    /// whole number of words, so a little past `bytes` when it is not.
    pub(crate) fn read_bytes(
        &self,
        buffer: &wgpu::Buffer,
        bytes: usize,
    ) -> Result<Vec<u8>, GpuError> {
        if bytes == 0 {
            return Ok(Vec::new());
        }
        let size = u64::try_from(bytes.next_multiple_of(4)).map_err(|_| GpuError::Shape)?;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, size);
        self.queue.submit([encoder.finish()]);
        let slice = staging.slice(..);
        let (sender, receiver) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| GpuError::Lost(error.to_string()))?;
        receiver
            .recv()
            .map_err(|error| GpuError::Lost(error.to_string()))?
            .map_err(|error| GpuError::Lost(error.to_string()))?;
        let values = slice
            .get_mapped_range()
            .map_err(|error| GpuError::Lost(error.to_string()))?
            .to_vec();
        staging.unmap();
        Ok(values)
    }

    /// `count` marks, for a pass submitted in `count` parts to tell
    /// whether every part ran to its end ([`Self::submit_marked`]).
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when `count` words do not fit one binding.
    pub fn marks(&self, count: usize) -> Result<Marks, GpuError> {
        Ok(Marks {
            words: self.zeros(count)?.buffer,
            set: self.storage(&MARK.to_le_bytes())?,
            count,
        })
    }

    /// Clear `marks` for the parts of the next pass. Runs before what is
    /// submitted next.
    pub fn clear_marks(&self, marks: &Marks) {
        if marks.count > 0 {
            self.queue
                .write_buffer(&marks.words, 0, &vec![0; marks.count * 4]);
        }
    }

    /// [`Self::submit`], then set mark `at` once all of it has run. A
    /// command buffer the system ends before its end, which on Apple's
    /// GPUs it does to one that runs too long and which wgpu does not
    /// report, leaves its mark clear.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when `at` is not one of `marks`.
    pub fn submit_marked(
        &self,
        recorder: Recorder<'_>,
        marks: &Marks,
        at: usize,
    ) -> Result<(), GpuError> {
        if at >= marks.count {
            return Err(GpuError::Shape);
        }
        let Recorder {
            pass, mut encoder, ..
        } = recorder;
        drop(pass);
        let offset = u64::try_from(at * 4).map_err(|_| GpuError::Shape)?;
        encoder.copy_buffer_to_buffer(&marks.set, 0, &marks.words, offset, 4);
        self.queue.submit([encoder.finish()]);
        Ok(())
    }

    /// Whether every part marked since [`Self::clear_marks`] ran to its
    /// end. Waits for them.
    ///
    /// # Errors
    ///
    /// [`GpuError::Lost`] when the read back did not finish.
    pub fn marked(&self, marks: &Marks) -> Result<bool, GpuError> {
        let bytes = self.read_bytes(&marks.words, marks.count * 4)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .all(|word| u32::from_le_bytes(*word) == MARK))
    }

    /// A new pass to record operations into.
    #[must_use]
    pub fn record(&self) -> Recorder<'_> {
        Recorder {
            gpu: self,
            pass: None,
            encoder: self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default()),
        }
    }

    /// Run what `recorder` holds. A [`Self::read`] after it waits for it.
    pub fn submit(&self, recorder: Recorder<'_>) {
        let Recorder { pass, encoder, .. } = recorder;
        drop(pass);
        self.queue.submit([encoder.finish()]);
    }

    fn uniform(&self, words: &[u32]) -> wgpu::Buffer {
        use wgpu::util::DeviceExt;
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: &bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            })
    }

    /// Workgroups along one side, or [`GpuError::Shape`] past the limit.
    fn groups(&self, count: usize) -> Result<u32, GpuError> {
        let count = u32::try_from(count).map_err(|_| GpuError::Shape)?;
        if count > self.limits.max_compute_workgroups_per_dimension {
            return Err(GpuError::Shape);
        }
        Ok(count)
    }
}

/// What a part that ran to its end leaves in its mark.
const MARK: u32 = 1;

/// Words a pass's parts set as each runs to its end: [`Gpu::marks`].
pub struct Marks {
    words: wgpu::Buffer,
    set: wgpu::Buffer,
    count: usize,
}

/// Operations recorded for one submission, every dispatch in one compute
/// pass: wgpu orders the dispatches of a pass and makes each one's writes
/// seen by the next, and a pass for each dispatch cost the GPU more than
/// a small dispatch's own work.
pub struct Recorder<'a> {
    gpu: &'a Gpu,
    /// The compute pass every dispatch goes into, one after another; it
    /// ends before the encoder does.
    pass: Option<Box<wgpu::ComputePass<'static>>>,
    encoder: wgpu::CommandEncoder,
}

/// Whether a GPU with these capabilities runs the shaders.
fn able(flags: wgpu::DownlevelFlags, limits: &wgpu::Limits) -> Result<(), GpuError> {
    if !flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS) {
        return Err(GpuError::NoDevice(
            "the GPU runs no compute shaders".to_owned(),
        ));
    }
    if limits.max_compute_invocations_per_workgroup < WORKGROUP
        || limits.max_compute_workgroup_size_x < WORKGROUP
        // The byte multiply's two tiles; WebGPU's own minimum, which
        // Vulkan, Metal and Direct3D 12 devices all meet.
        || limits.max_compute_workgroup_storage_size < 16 * 1024
        || limits.max_storage_buffers_per_shader_stage < 6
    {
        return Err(GpuError::NoDevice(
            "the GPU's compute limits are below what the shaders use".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
