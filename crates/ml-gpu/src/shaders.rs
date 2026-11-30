//! The compute pipelines, built once when the GPU is opened.

/// Every pipeline the operations dispatch.
pub(crate) struct Pipelines {
    pub(crate) linear: wgpu::ComputePipeline,
    pub(crate) matmul: wgpu::ComputePipeline,
    pub(crate) norm: wgpu::ComputePipeline,
    pub(crate) biased: wgpu::ComputePipeline,
    pub(crate) softmax: wgpu::ComputePipeline,
    pub(crate) gate: wgpu::ComputePipeline,
    pub(crate) depthwise: wgpu::ComputePipeline,
}

pub(crate) fn pipeline(
    device: &wgpu::Device,
    label: &str,
    source: &str,
    entry: &str,
) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

impl Pipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let build = |label: &str, source: &str| pipeline(device, label, source, "main");
        Self {
            linear: build(
                "cutlass-ml-gpu linear",
                include_str!("../shaders/linear.wgsl"),
            ),
            matmul: build(
                "cutlass-ml-gpu matmul",
                include_str!("../shaders/matmul.wgsl"),
            ),
            norm: build("cutlass-ml-gpu norm", include_str!("../shaders/norm.wgsl")),
            biased: build(
                "cutlass-ml-gpu attention",
                include_str!("../shaders/attention.wgsl"),
            ),
            softmax: build(
                "cutlass-ml-gpu softmax",
                include_str!("../shaders/softmax.wgsl"),
            ),
            gate: build("cutlass-ml-gpu gate", include_str!("../shaders/gate.wgsl")),
            depthwise: build(
                "cutlass-ml-gpu depthwise",
                include_str!("../shaders/convolution.wgsl"),
            ),
        }
    }
}
