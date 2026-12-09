//! A stopwatch on the GPU, for benches: marks written between draws in a
//! batch, read back as how long the GPU took between them. Only where the
//! device writes timestamps inside a list of commands (Vulkan, DX12; not
//! Apple's GPUs).

use crate::{Batch, RenderError, Renderer};

/// Room for `count` marks, made by [`Renderer::gpu_clock`].
pub struct GpuClock {
    set: wgpu::QuerySet,
    resolved: wgpu::Buffer,
    read: wgpu::Buffer,
    count: u32,
}

/// What a device needs to write marks between draws.
pub(crate) const FEATURES: wgpu::Features =
    wgpu::Features::TIMESTAMP_QUERY.union(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);

impl Renderer {
    /// A clock of `count` marks, or none when this device cannot write them.
    #[must_use]
    pub fn gpu_clock(&self, count: u32) -> Option<GpuClock> {
        if count == 0 || !self.device.features().contains(FEATURES) {
            return None;
        }
        let bytes = u64::from(count) * 8;
        let buffer = |label, usage| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        Some(GpuClock {
            set: self.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("cutlass-render clock"),
                ty: wgpu::QueryType::Timestamp,
                count,
            }),
            resolved: buffer(
                "cutlass-render clock resolved",
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            ),
            read: buffer(
                "cutlass-render clock read",
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            ),
            count,
        })
    }

    /// Every mark of `clock` in milliseconds after its first, once the GPU
    /// has run all that was sent. Marks never written read as nonsense.
    ///
    /// # Errors
    /// When the marks cannot be read back.
    pub fn read_clock(&self, clock: &GpuClock) -> Result<Vec<f64>, RenderError> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cutlass-render clock"),
            });
        encoder.resolve_query_set(&clock.set, 0..clock.count, &clock.resolved, 0);
        encoder.copy_buffer_to_buffer(&clock.resolved, 0, &clock.read, 0, None);
        self.submit(encoder.finish());
        let slice = clock.read.slice(..);
        let (send, receive) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| RenderError::Readback(error.to_string()))?;
        receive
            .recv()
            .map_err(|error| RenderError::Readback(error.to_string()))?
            .map_err(|error| RenderError::Readback(error.to_string()))?;
        let period = f64::from(self.queue.get_timestamp_period());
        let ticks: Vec<u64> = {
            let mapped = slice
                .get_mapped_range()
                .map_err(|error| RenderError::Readback(error.to_string()))?;
            mapped
                .as_chunks::<8>()
                .0
                .iter()
                .map(|bytes| u64::from_le_bytes(*bytes))
                .collect()
        };
        clock.read.unmap();
        let first = ticks.first().copied().unwrap_or_default();
        Ok(ticks
            .iter()
            .map(|tick| tick.wrapping_sub(first) as f64 * period / 1e6)
            .collect())
    }
}

impl Batch<'_> {
    /// Mark `index` of `clock` here: the GPU writes the time it gets to
    /// this point of the batch.
    pub fn mark(&mut self, clock: &GpuClock, index: u32) {
        self.encoder.write_timestamp(&clock.set, index);
    }
}
