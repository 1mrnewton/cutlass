//! [`Backend`] on the GPU: each map is a buffer, each operation one or
//! two compute shaders recorded into a pass that is submitted only when a
//! value is read back, so a whole model runs as one submission.
//!
//! A convolution is an implicit matrix multiply: every output pixel's
//! window is read in place, tap by tap, never laid out. A depthwise one
//! is a loop over the window per output value. A transposed one
//! multiplies each input pixel by the weight, then each output value
//! gathers its taps from those products. A deformable one lays out a
//! strip of windows read bilinearly at their moved places, then
//! multiplies them. Bias, scale, residual and activation are applied as
//! the sums are stored.
//!
//! Buffers a map no longer holds go back to a pool and are given to the
//! next map of the same size, so a model run frame after frame allocates
//! nothing after its first frame.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use cutlass_ml::MlError;
use cutlass_ml::graph::{Act, Backend, Binary, ConvSpec, Fill, Outside, Post, Resize, Shape};

use crate::ops::Product;
use crate::{Gpu, GpuError, Recorder, Strided, Tensor, bytes_of};

/// The most bytes the pool keeps; a buffer given back past it is freed.
const POOL_BYTES: u64 = 2 << 30;
/// The most floats a deformable convolution lays out at once.
const STRIP_FLOATS: usize = 1 << 25;

/// Buffers waiting to be used again, by size.
#[derive(Default)]
pub(crate) struct Pool {
    free: Mutex<(HashMap<u64, Vec<wgpu::Buffer>>, u64)>,
}

impl Pool {
    fn take(&self, size: u64) -> Option<wgpu::Buffer> {
        let mut free = self.free.lock().ok()?;
        let buffer = free.0.get_mut(&size)?.pop()?;
        free.1 -= size;
        Some(buffer)
    }

    fn give(&self, buffer: wgpu::Buffer) {
        let size = buffer.size();
        if let Ok(mut free) = self.free.lock()
            && free.1 + size <= POOL_BYTES
        {
            free.1 += size;
            free.0.entry(size).or_default().push(buffer);
        }
    }
}

/// A buffer that goes back to its pool when the last map holding it goes.
struct Slot {
    buffer: wgpu::Buffer,
    pool: Arc<Pool>,
}

impl Drop for Slot {
    fn drop(&mut self) {
        // A handle on the same buffer; this one goes with the slot.
        self.pool.give(self.buffer.clone());
    }
}

/// A map on the GPU.
#[derive(Clone)]
pub struct GpuTensor {
    slot: Arc<Slot>,
    shape: Shape,
}

impl GpuTensor {
    fn buffer(&self) -> &wgpu::Buffer {
        &self.slot.buffer
    }

    fn len(&self) -> usize {
        self.shape.len().unwrap_or(0)
    }

    fn view(&self) -> Tensor {
        Tensor {
            buffer: self.buffer().clone(),
            len: self.len(),
        }
    }
}

enum ConvKind {
    /// `taps * inputs` rows by outputs, a matrix per group.
    Dense,
    /// Weights by tap then channel.
    Depthwise,
    /// `inputs` rows by `taps * outputs`.
    Transposed,
}

/// A convolution's weights on the GPU.
pub struct GpuConv {
    spec: ConvSpec,
    kind: ConvKind,
    weight: wgpu::Buffer,
    /// Bias, scale and slopes, a value per output each.
    extra: wgpu::Buffer,
    flags: u32,
    act: [u32; 3],
}

/// Every graph pipeline.
pub(crate) struct Pipelines {
    /// The convolutions in f32, then in f16 when the GPU has it.
    conv: [wgpu::ComputePipeline; 2],
    conv4: [wgpu::ComputePipeline; 2],
    depthwise: wgpu::ComputePipeline,
    depthwise4: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
    columns: wgpu::ComputePipeline,
    binary: wgpu::ComputePipeline,
    unary: wgpu::ComputePipeline,
    rows: wgpu::ComputePipeline,
    group_stats: wgpu::ComputePipeline,
    group_apply: wgpu::ComputePipeline,
    pool: wgpu::ComputePipeline,
    resize: wgpu::ComputePipeline,
    permute: wgpu::ComputePipeline,
    permute4: wgpu::ComputePipeline,
    copy: wgpu::ComputePipeline,
    place: wgpu::ComputePipeline,
    grid: wgpu::ComputePipeline,
    rotary: wgpu::ComputePipeline,
}

const PRELUDE: &str = include_str!("../shaders/graph/prelude.wgsl");
const EPILOGUE: &str = include_str!("../shaders/graph/epilogue.wgsl");

/// The source with each `// unroll NAME COUNT` .. `// end unroll` block
/// written out COUNT times, NAME standing for `0u`, `1u` and on. naga
/// guards every loop against running forever, and that guard keeps the
/// shader compiler from unrolling a hot loop itself.
fn unroll(lines: &[&str]) -> String {
    let mut out = String::new();
    let mut at = 0;
    while at < lines.len() {
        let words: Vec<&str> = lines[at].split_whitespace().collect();
        let ["//", "unroll", name, count] = words.as_slice() else {
            out.push_str(lines[at]);
            out.push('\n');
            at += 1;
            continue;
        };
        // The block's end, past any blocks inside it.
        let mut depth = 1;
        let mut end = at + 1;
        while end < lines.len() {
            let inner: Vec<&str> = lines[end].split_whitespace().collect();
            match inner.as_slice() {
                ["//", "unroll", _, _] => depth += 1,
                ["//", "end", "unroll"] => depth -= 1,
                _ => {}
            }
            if depth == 0 {
                break;
            }
            end += 1;
        }
        let inside = unroll(&lines[at + 1..end.min(lines.len())]);
        for i in 0..count.parse::<usize>().unwrap_or(0) {
            out.push_str(&format!("{{\nlet {name} = {i}u;\n{inside}}}\n"));
        }
        at = end + 1;
    }
    out
}

const CONV: &str = include_str!("../shaders/graph/conv.wgsl");
const CONV4: &str = include_str!("../shaders/graph/conv4.wgsl");

/// `body` with its `hf` in half precision, or in f32, and only its
/// lines for that precision: a line ending `// half` is kept in half
/// alone, one ending `// full` in f32 alone.
fn typed(body: &str, half: bool) -> String {
    let drop = if half { "// full" } else { "// half" };
    let body: String = body
        .lines()
        .filter(|line| !line.trim_end().ends_with(drop))
        .map(|line| format!("{line}\n"))
        .collect();
    if half {
        format!("enable f16;\nalias hf = f16;\n{body}")
    } else {
        format!("alias hf = f32;\n{body}")
    }
}

impl Pipelines {
    fn new(device: &wgpu::Device, half: bool) -> Self {
        let build = |label: &str, body: &str, finish: bool| {
            let body = body.to_owned();
            // Directives such as `enable f16;` come before everything.
            let (directives, rest): (Vec<&str>, Vec<&str>) =
                body.lines().partition(|line| line.starts_with("enable "));
            let (directives, rest) = (directives.join("\n"), unroll(&rest));
            let source = if finish {
                format!("{directives}\n{PRELUDE}\n{EPILOGUE}\n{rest}")
            } else {
                format!("{directives}\n{PRELUDE}\n{rest}")
            };
            crate::shaders::pipeline(device, label, &source, "main")
        };
        Self {
            conv: [
                build("graph conv", &typed(CONV, false), true),
                build("graph conv half", &typed(CONV, half), true),
            ],
            conv4: [
                build("graph conv4", &typed(CONV4, false), true),
                build("graph conv4 half", &typed(CONV4, half), true),
            ],
            depthwise: build(
                "graph depthwise",
                include_str!("../shaders/graph/depthwise.wgsl"),
                true,
            ),
            depthwise4: build(
                "graph depthwise4",
                include_str!("../shaders/graph/depthwise4.wgsl"),
                true,
            ),
            gather: build(
                "graph gather",
                include_str!("../shaders/graph/gather.wgsl"),
                true,
            ),
            columns: build(
                "graph columns",
                include_str!("../shaders/graph/columns.wgsl"),
                false,
            ),
            binary: build(
                "graph binary",
                include_str!("../shaders/graph/binary.wgsl"),
                false,
            ),
            unary: build(
                "graph unary",
                include_str!("../shaders/graph/unary.wgsl"),
                false,
            ),
            rows: build(
                "graph rows",
                include_str!("../shaders/graph/rows.wgsl"),
                false,
            ),
            group_stats: build(
                "graph group stats",
                include_str!("../shaders/graph/group_stats.wgsl"),
                false,
            ),
            group_apply: build(
                "graph group apply",
                include_str!("../shaders/graph/group_apply.wgsl"),
                false,
            ),
            pool: build(
                "graph pool",
                include_str!("../shaders/graph/pool.wgsl"),
                false,
            ),
            resize: build(
                "graph resize",
                include_str!("../shaders/graph/resize.wgsl"),
                false,
            ),
            permute: build(
                "graph permute",
                include_str!("../shaders/graph/permute.wgsl"),
                false,
            ),
            permute4: build(
                "graph permute4",
                include_str!("../shaders/graph/permute4.wgsl"),
                false,
            ),
            copy: build(
                "graph copy",
                include_str!("../shaders/graph/copy.wgsl"),
                false,
            ),
            place: build(
                "graph place",
                include_str!("../shaders/graph/place.wgsl"),
                false,
            ),
            grid: build(
                "graph grid",
                include_str!("../shaders/graph/grid.wgsl"),
                false,
            ),
            rotary: build(
                "graph rotary",
                include_str!("../shaders/graph/rotary.wgsl"),
                false,
            ),
        }
    }
}

/// The GPU as a [`Backend`]: operations are recorded, and submitted when
/// a value is read.
pub struct GpuGraph {
    gpu: Arc<Gpu>,
    pipes: Arc<Pipelines>,
    /// The pass being recorded into: ended, so dropped, before
    /// `encoder`. Boxed, as it is large and a graph is moved about.
    pass: Option<Box<wgpu::ComputePass<'static>>>,
    /// What has been recorded and not yet submitted.
    encoder: Option<wgpu::CommandEncoder>,
    /// Which of a pair of pipelines: 1 for half precision.
    precision: usize,
}

fn device(error: GpuError) -> MlError {
    match error {
        GpuError::Shape => MlError::Shape,
        _ => MlError::Device,
    }
}

fn word(value: usize) -> Result<u32, MlError> {
    u32::try_from(value).map_err(|_| MlError::Shape)
}

fn signed(value: isize, side: usize) -> Result<u32, MlError> {
    let side = isize::try_from(side).map_err(|_| MlError::Shape)?;
    word(value.rem_euclid(side).unsigned_abs())
}

/// Workgroups of 256 for `count` invocations, along two sides when one
/// would be past the limit; `flat` in the prelude reads them back.
fn spread(count: usize) -> Result<(u32, u32, u32), MlError> {
    let groups = count.div_ceil(256);
    Ok((
        word(groups.min(65_535))?,
        word(groups.div_ceil(65_535).max(1))?,
        1,
    ))
}

/// A workgroup each for `count` rows, along two sides past 65535.
fn each(count: usize) -> Result<(u32, u32, u32), MlError> {
    Ok((
        word(count.min(65_535))?,
        word(count.div_ceil(65_535).max(1))?,
        1,
    ))
}

/// The activation's number in the prelude and its two values.
fn act_words(act: Act) -> [u32; 3] {
    let (kind, a, b) = match act {
        Act::None => (0, 0.0, 0.0),
        Act::Relu => (1, 0.0, 0.0),
        Act::Clip(low, high) => (2, low, high),
        Act::Leaky(slope) => (3, slope, 0.0),
        Act::Prelu => (4, 0.0, 0.0),
        Act::Gelu => (5, 0.0, 0.0),
        Act::Sigmoid => (6, 0.0, 0.0),
        Act::Silu => (7, 0.0, 0.0),
        Act::Tanh => (8, 0.0, 0.0),
        Act::HardSwish => (9, 0.0, 0.0),
        Act::HardSigmoid(slope, offset) => (10, slope, offset),
        Act::Affine(scale, shift) => (11, scale, shift),
    };
    [kind, f32::to_bits(a), f32::to_bits(b)]
}

fn dims(shape: Shape) -> Result<[u32; 4], MlError> {
    Ok([
        word(shape.n)?,
        word(shape.h)?,
        word(shape.w)?,
        word(shape.c)?,
    ])
}

/// What a convolution-shaped dispatch reads its window from.
#[derive(Clone, Copy)]
struct Window {
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    spec: ConvSpec,
}

impl Window {
    fn words(self) -> Result<[u32; 12], MlError> {
        let s = self.spec;
        Ok([
            word(self.in_h)?,
            word(self.in_w)?,
            word(self.out_h)?,
            word(self.out_w)?,
            word(s.kernel.0)?,
            word(s.kernel.1)?,
            word(s.stride.0)?,
            word(s.stride.1)?,
            word(s.dilation.0)?,
            word(s.dilation.1)?,
            word(s.pads[0])?,
            word(s.pads[1])?,
        ])
    }
}

/// One implicit multiply: its sizes, where it reads and where it writes.
struct Gemm<'a> {
    m: usize,
    n: usize,
    k: usize,
    /// Rows read as they are, `a_stride` apart.
    plain: Option<usize>,
    in_c: usize,
    cin_g: usize,
    out_c: usize,
    first: usize,
    groups: usize,
    window: Window,
    x: &'a wgpu::Buffer,
    weight: &'a wgpu::Buffer,
    extra: &'a wgpu::Buffer,
    flags: u32,
    act: [u32; 3],
    residual: Option<&'a wgpu::Buffer>,
    out: &'a wgpu::Buffer,
}

impl GpuGraph {
    /// The graph operations on `gpu` in f32; the first graph builds the
    /// shaders.
    #[must_use]
    pub fn new(gpu: Arc<Gpu>) -> Self {
        let half = gpu.device.features().contains(wgpu::Features::SHADER_F16);
        let pipes = Arc::clone(
            gpu.graph
                .get_or_init(|| Arc::new(Pipelines::new(&gpu.device, half))),
        );
        Self {
            gpu,
            pipes,
            pass: None,
            encoder: None,
            precision: 0,
        }
    }

    /// The GPU it runs on.
    #[must_use]
    pub fn gpu(&self) -> &Arc<Gpu> {
        &self.gpu
    }

    /// The same, with convolutions summed in half precision where the GPU
    /// has it: about one and a half times as fast, a few thousandths off.
    #[must_use]
    pub fn half(gpu: Arc<Gpu>) -> Self {
        let mut graph = Self::new(gpu);
        let has = graph
            .gpu
            .device
            .features()
            .contains(wgpu::Features::SHADER_F16);
        graph.precision = usize::from(has);
        graph
    }

    /// Whether its convolutions run in half precision.
    #[must_use]
    pub fn half_precision(&self) -> bool {
        self.precision == 1
    }

    /// Run what has been recorded; [`Backend::read`] does this itself.
    pub fn flush(&mut self) {
        // The pass ends before its encoder is finished.
        self.pass = None;
        if let Some(encoder) = self.encoder.take() {
            self.gpu.queue.submit([encoder.finish()]);
        }
    }

    /// `record` given the pass being recorded.
    fn recording<R>(&mut self, record: impl FnOnce(&mut Recorder<'_>) -> R) -> R {
        let encoder = self.encoder.take().unwrap_or_else(|| {
            self.gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
        });
        let mut recorder = Recorder {
            gpu: &self.gpu,
            pass: self.pass.take(),
            encoder,
        };
        let answer = record(&mut recorder);
        let Recorder { pass, encoder, .. } = recorder;
        self.pass = pass;
        self.encoder = Some(encoder);
        answer
    }

    fn run(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        buffers: &[&wgpu::Buffer],
        params: &[u32],
        groups: (u32, u32, u32),
    ) -> Result<(), MlError> {
        if groups.0 == 0 || groups.1 == 0 || groups.2 == 0 {
            return Ok(());
        }
        let limit = self.gpu.limits.max_compute_workgroups_per_dimension;
        if groups.0 > limit || groups.1 > limit || groups.2 > limit {
            return Err(MlError::Shape);
        }
        let mut words = params.to_vec();
        words.resize(params.len().div_ceil(4).max(1) * 4, 0);
        self.recording(|recorder| recorder.dispatch(pipeline, buffers, &words, groups));
        Ok(())
    }

    /// A buffer for `len` floats, from the pool when one is free.
    fn alloc(&self, len: usize) -> Result<wgpu::Buffer, MlError> {
        let bytes = len.checked_mul(4).ok_or(MlError::Shape)?;
        let size = u64::try_from(bytes.max(4)).map_err(|_| MlError::Shape)?;
        if size > self.gpu.limits.max_storage_buffer_binding_size {
            return Err(MlError::Shape);
        }
        if let Some(buffer) = self.gpu.pool.take(size) {
            return Ok(buffer);
        }
        Ok(self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }))
    }

    fn wrap(&self, buffer: wgpu::Buffer, shape: Shape) -> GpuTensor {
        GpuTensor {
            slot: Arc::new(Slot {
                buffer,
                pool: Arc::clone(&self.gpu.pool),
            }),
            shape,
        }
    }

    fn output(&self, shape: Shape) -> Result<GpuTensor, MlError> {
        Ok(self.wrap(self.alloc(shape.len()?)?, shape))
    }

    fn upload(&self, values: &[f32]) -> Result<wgpu::Buffer, MlError> {
        self.gpu.storage(&bytes_of(values)).map_err(device)
    }

    fn gemm(&mut self, g: &Gemm<'_>) -> Result<(), MlError> {
        let w = g.window.words()?;
        let params = [
            word(g.m)?,
            word(g.n)?,
            word(g.k)?,
            u32::from(g.plain.is_some()),
            w[0],
            w[1],
            word(g.in_c)?,
            word(g.cin_g)?,
            w[2],
            w[3],
            word(g.out_c)?,
            word(g.first)?,
            w[4],
            w[5],
            w[6],
            w[7],
            w[8],
            w[9],
            w[10],
            w[11],
            g.flags | if g.residual.is_some() { 8 } else { 0 },
            g.act[0],
            g.act[1],
            g.act[2],
            word(g.plain.unwrap_or(0))?,
        ];
        let nothing = self.gpu.nothing.clone();
        let groups = (
            word(g.n.div_ceil(64))?,
            word(g.m.div_ceil(128))?,
            word(g.groups)?,
        );
        // Four channels a load when no four straddle a group or a row.
        let fours = g.cin_g.is_multiple_of(4)
            && g.in_c.is_multiple_of(4)
            && g.plain.is_none_or(|stride| stride.is_multiple_of(4))
            && (g.plain.is_some() || g.cin_g > 0);
        let pipes = Arc::clone(&self.pipes);
        let pipeline = if fours {
            &pipes.conv4[self.precision]
        } else {
            &pipes.conv[self.precision]
        };
        self.run(
            pipeline,
            &[
                g.x,
                g.weight,
                g.extra,
                g.residual.unwrap_or(&nothing),
                g.out,
            ],
            &params,
            groups,
        )
    }

    /// A depthwise or gather dispatch: one value per invocation through a
    /// window, finished.
    fn windowed(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        buffers: &[&wgpu::Buffer],
        conv: &GpuConv,
        window: Window,
        count: usize,
        residual: bool,
    ) -> Result<(), MlError> {
        let w = window.words()?;
        let params = [
            word(count)?,
            w[0],
            w[1],
            word(conv.spec.outputs)?,
            w[2],
            w[3],
            w[4],
            w[5],
            w[6],
            w[7],
            w[8],
            w[9],
            w[10],
            w[11],
            conv.flags | if residual { 8 } else { 0 },
            conv.act[0],
            conv.act[1],
            conv.act[2],
        ];
        self.run(pipeline, buffers, &params, spread(count)?)
    }

    fn rows(
        &mut self,
        x: &GpuTensor,
        mode: u32,
        weight: Option<(&GpuTensor, &GpuTensor)>,
        eps: f32,
    ) -> Result<GpuTensor, MlError> {
        let s = x.shape;
        let out = self.output(s)?;
        if s.c == 0 {
            return Ok(out);
        }
        let rows = s.len()? / s.c;
        let nothing = self.gpu.nothing.clone();
        let (w, b) = weight.map_or((&nothing, &nothing), |(w, b)| (w.buffer(), b.buffer()));
        // About four values an invocation: a narrow row shares its
        // workgroup with others.
        let lanes = s.c.div_ceil(4).next_power_of_two().min(64);
        let params = [word(rows)?, word(s.c)?, mode, eps.to_bits(), word(lanes)?];
        let pipes = Arc::clone(&self.pipes);
        let pipeline = &pipes.rows;
        self.run(
            pipeline,
            &[x.buffer(), w, b, out.buffer()],
            &params,
            each(rows.div_ceil(64 / lanes))?,
        )?;
        Ok(out)
    }

    fn place(
        &mut self,
        x: &GpuTensor,
        out_shape: Shape,
        mode: u32,
        fill: u32,
        at: [usize; 4],
    ) -> Result<GpuTensor, MlError> {
        let s = x.shape;
        let out = self.output(out_shape)?;
        let count = out_shape.len()?;
        let params = [
            word(count)?,
            mode,
            fill,
            word(s.c)?,
            word(s.h)?,
            word(s.w)?,
            word(out_shape.h)?,
            word(out_shape.w)?,
            word(at[0])?,
            word(at[1])?,
            word(at[2])?,
            word(at[3])?,
        ];
        let pipes = Arc::clone(&self.pipes);
        let pipeline = &pipes.place;
        self.run(
            pipeline,
            &[x.buffer(), out.buffer()],
            &params,
            spread(count)?,
        )?;
        Ok(out)
    }
}

fn taps(spec: ConvSpec) -> usize {
    spec.kernel.0 * spec.kernel.1
}

impl Backend for GpuGraph {
    type Tensor = GpuTensor;
    type Conv = GpuConv;

    fn shape(&self, t: &GpuTensor) -> Shape {
        t.shape
    }

    fn tensor(&mut self, values: &[f32], shape: Shape) -> Result<GpuTensor, MlError> {
        if shape.len()? != values.len() {
            return Err(MlError::Shape);
        }
        let buffer = self.upload(values)?;
        Ok(self.wrap(buffer, shape))
    }

    fn read(&mut self, t: &GpuTensor) -> Result<Vec<f32>, MlError> {
        self.flush();
        self.gpu.read(&t.view()).map_err(device)
    }

    fn reshape(&mut self, t: &GpuTensor, shape: Shape) -> Result<GpuTensor, MlError> {
        if shape.len()? != t.len() {
            return Err(MlError::Shape);
        }
        Ok(GpuTensor {
            slot: Arc::clone(&t.slot),
            shape,
        })
    }

    fn conv_weights(
        &mut self,
        spec: ConvSpec,
        weight: &[f32],
        bias: Option<&[f32]>,
        post: Post,
    ) -> Result<GpuConv, MlError> {
        spec.check(weight, bias, &post)?;
        let taps = taps(spec);
        let groups = spec.groups;
        let (kind, packed) = if spec.transposed {
            if groups != 1 {
                return Err(MlError::Shape);
            }
            let cout = spec.outputs;
            let width = taps * cout;
            let mut packed = vec![0.0; spec.inputs * width];
            for (at, value) in packed.iter_mut().enumerate() {
                let (ic, col) = (at / width, at % width);
                let (tap, oc) = (col / cout, col % cout);
                *value = weight[(ic * cout + oc) * taps + tap];
            }
            (ConvKind::Transposed, packed)
        } else if groups == spec.inputs && groups == spec.outputs && groups > 1 {
            let c = spec.inputs;
            let mut packed = vec![0.0; weight.len()];
            for (channel, filter) in weight.chunks(taps).enumerate() {
                for (tap, value) in filter.iter().enumerate() {
                    packed[tap * c + channel] = *value;
                }
            }
            (ConvKind::Depthwise, packed)
        } else {
            let cin = spec.inputs / groups;
            let cout = spec.outputs / groups;
            let k = taps * cin;
            let mut packed = vec![0.0; weight.len()];
            for (at, value) in packed.iter_mut().enumerate() {
                let (g, rest) = (at / (k * cout), at % (k * cout));
                let (row, oc) = (rest / cout, rest % cout);
                let (tap, ic) = (row / cin, row % cin);
                *value = weight[((g * cout + oc) * cin + ic) * taps + tap];
            }
            (ConvKind::Dense, packed)
        };
        let c = spec.outputs;
        let mut extra = vec![0.0; 3 * c];
        let mut flags = 0;
        if let Some(bias) = bias {
            extra[..c].copy_from_slice(bias);
            flags |= 1;
        }
        if let Some(scale) = &post.scale {
            extra[c..2 * c].copy_from_slice(scale);
            flags |= 2;
        }
        if let Some(slopes) = &post.slopes {
            extra[2 * c..].copy_from_slice(slopes);
            flags |= 4;
        }
        Ok(GpuConv {
            spec,
            kind,
            weight: self.upload(&packed)?,
            extra: self.upload(&extra)?,
            flags,
            act: act_words(post.act),
        })
    }

    fn conv(
        &mut self,
        conv: &GpuConv,
        x: &GpuTensor,
        residual: Option<&GpuTensor>,
    ) -> Result<GpuTensor, MlError> {
        let spec = conv.spec;
        let s = x.shape;
        if s.c != spec.inputs {
            return Err(MlError::Shape);
        }
        let (h, w) = spec.output(s.h, s.w)?;
        let out_shape = Shape::new(s.n, h, w, spec.outputs);
        if residual.is_some_and(|r| r.shape != out_shape) {
            return Err(MlError::Shape);
        }
        let out = self.output(out_shape)?;
        let window = Window {
            in_h: s.h,
            in_w: s.w,
            out_h: h,
            out_w: w,
            spec,
        };
        let nothing = self.gpu.nothing.clone();
        let res = residual.map(GpuTensor::buffer);
        match conv.kind {
            ConvKind::Dense => {
                let groups = spec.groups;
                let cin_g = spec.inputs / groups;
                let one = spec.kernel == (1, 1) && spec.stride == (1, 1) && spec.pads == [0; 4];
                self.gemm(&Gemm {
                    m: out_shape.pixels(),
                    n: spec.outputs / groups,
                    k: taps(spec) * cin_g,
                    plain: one.then_some(s.c),
                    in_c: s.c,
                    cin_g,
                    out_c: spec.outputs,
                    first: 0,
                    groups,
                    window,
                    x: x.buffer(),
                    weight: &conv.weight,
                    extra: &conv.extra,
                    flags: conv.flags,
                    act: conv.act,
                    residual: res,
                    out: out.buffer(),
                })?;
            }
            ConvKind::Depthwise => {
                let pipes = Arc::clone(&self.pipes);
                // Four channels an invocation when they come in fours.
                let fours = spec.outputs.is_multiple_of(4);
                let pipeline = if fours {
                    &pipes.depthwise4
                } else {
                    &pipes.depthwise
                };
                self.windowed(
                    pipeline,
                    &[
                        x.buffer(),
                        &conv.weight,
                        &conv.extra,
                        res.unwrap_or(&nothing),
                        out.buffer(),
                    ],
                    conv,
                    window,
                    out_shape.len()? / if fours { 4 } else { 1 },
                    res.is_some(),
                )?;
            }
            ConvKind::Transposed => {
                let width = taps(spec) * spec.outputs;
                let cols = self.alloc(s.pixels() * width)?;
                self.gemm(&Gemm {
                    m: s.pixels(),
                    n: width,
                    k: s.c,
                    plain: Some(s.c),
                    in_c: s.c,
                    cin_g: s.c,
                    out_c: width,
                    first: 0,
                    groups: 1,
                    window,
                    x: x.buffer(),
                    weight: &conv.weight,
                    extra: &nothing,
                    flags: 0,
                    act: [0; 3],
                    residual: None,
                    out: &cols,
                })?;
                let pipes = Arc::clone(&self.pipes);
                let pipeline = &pipes.gather;
                self.windowed(
                    pipeline,
                    &[&cols, &conv.extra, res.unwrap_or(&nothing), out.buffer()],
                    conv,
                    window,
                    out_shape.len()?,
                    res.is_some(),
                )?;
                self.gpu.pool.give(cols);
            }
        }
        Ok(out)
    }

    fn deform(
        &mut self,
        conv: &GpuConv,
        x: &GpuTensor,
        offsets: &GpuTensor,
        mask: &GpuTensor,
    ) -> Result<GpuTensor, MlError> {
        let spec = conv.spec;
        if !matches!(conv.kind, ConvKind::Dense) || spec.groups != 1 {
            return Err(MlError::Shape);
        }
        let s = x.shape;
        let (h, w) = spec.output(s.h, s.w)?;
        let out_shape = Shape::new(s.n, h, w, spec.outputs);
        let taps = taps(spec);
        if s.c != spec.inputs
            || offsets.shape != Shape::new(s.n, h, w, 2 * taps)
            || mask.shape != Shape::new(s.n, h, w, taps)
        {
            return Err(MlError::Shape);
        }
        let out = self.output(out_shape)?;
        let window = Window {
            in_h: s.h,
            in_w: s.w,
            out_h: h,
            out_w: w,
            spec,
        };
        let row = taps * s.c;
        let pixels = out_shape.pixels();
        let strip = (STRIP_FLOATS / row.max(1)).clamp(1, pixels.max(1));
        let cols = self.alloc(strip * row)?;
        let wv = window.words()?;
        for first in (0..pixels).step_by(strip) {
            let count = strip.min(pixels - first);
            let params = [
                word(count)?,
                word(first)?,
                wv[0],
                wv[1],
                word(s.c)?,
                wv[2],
                wv[3],
                wv[4],
                wv[5],
                wv[6],
                wv[7],
                wv[8],
                wv[9],
                wv[10],
                wv[11],
            ];
            let pipes = Arc::clone(&self.pipes);
            let pipeline = &pipes.columns;
            self.run(
                pipeline,
                &[x.buffer(), offsets.buffer(), mask.buffer(), &cols],
                &params,
                spread(count * row)?,
            )?;
            self.gemm(&Gemm {
                m: count,
                n: spec.outputs,
                k: row,
                plain: Some(row),
                in_c: row,
                cin_g: 0,
                out_c: spec.outputs,
                first,
                groups: 1,
                window,
                x: &cols,
                weight: &conv.weight,
                extra: &conv.extra,
                flags: conv.flags,
                act: conv.act,
                residual: None,
                out: out.buffer(),
            })?;
        }
        self.gpu.pool.give(cols);
        Ok(out)
    }

    fn binary(&mut self, op: Binary, a: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor, MlError> {
        let shape = cutlass_ml::graph::spread(a.shape, b.shape)?;
        let out = self.output(shape)?;
        let count = shape.len()?;
        let op = match op {
            Binary::Add => 0,
            Binary::Sub => 1,
            Binary::Mul => 2,
            Binary::Div => 3,
        };
        let mut params = vec![word(count)?, op, 0, 0];
        params.extend(dims(shape)?);
        params.extend(dims(a.shape)?);
        params.extend(dims(b.shape)?);
        let pipes = Arc::clone(&self.pipes);
        let pipeline = &pipes.binary;
        self.run(
            pipeline,
            &[a.buffer(), b.buffer(), out.buffer()],
            &params,
            spread(count)?,
        )?;
        Ok(out)
    }

    fn unary(&mut self, act: Act, x: &GpuTensor) -> Result<GpuTensor, MlError> {
        if act == Act::Prelu {
            return Err(MlError::Shape);
        }
        let out = self.output(x.shape)?;
        let count = x.len();
        let [kind, a, b] = act_words(act);
        let pipes = Arc::clone(&self.pipes);
        let pipeline = &pipes.unary;
        self.run(
            pipeline,
            &[x.buffer(), out.buffer()],
            &[word(count)?, kind, a, b],
            spread(count)?,
        )?;
        Ok(out)
    }

    fn matmul(
        &mut self,
        a: &GpuTensor,
        b: &GpuTensor,
        b_transposed: bool,
    ) -> Result<GpuTensor, MlError> {
        let (sa, sb) = (a.shape, b.shape);
        let (m, k) = (sa.w, sa.c);
        let (kb, n) = if b_transposed {
            (sb.c, sb.w)
        } else {
            (sb.w, sb.c)
        };
        if k != kb || !(sb.n == sa.n || sb.n == 1) || !(sb.h == sa.h || sb.h == 1) {
            return Err(MlError::Shape);
        }
        let out_shape = Shape::new(sa.n, sa.h, m, n);
        let out = self.output(out_shape)?;
        if m * n * k == 0 {
            return Ok(out);
        }
        let (av, bv, cv) = (a.view(), b.view(), out.view());
        if sa.n * sa.h == 1
            && let Some(slices) = slices_of(m, n, k)
        {
            return self
                .sliced(
                    Product { m, n, k, batch: 1 },
                    (&av, &bv, &cv),
                    b_transposed,
                    slices,
                )
                .map(|()| out);
        }
        let b_matrix = sb.w * sb.c;
        // One dispatch when b's batches line up with a's; otherwise one
        // per image, b's heads spread or not.
        let shared = sb.n * sb.h == 1;
        let whole = sb.n == sa.n && sb.h == sa.h;
        let passes: Vec<(usize, usize, usize, usize)> = if shared || whole {
            vec![(0, 0, sa.n * sa.h, if shared { 0 } else { b_matrix })]
        } else {
            (0..sa.n)
                .map(|i| {
                    let image = if sb.n == 1 { 0 } else { i };
                    let stride = if sb.h == 1 { 0 } else { b_matrix };
                    (i, image * sb.h * b_matrix, sa.h, stride)
                })
                .collect()
        };
        self.recording(|recorder| {
            for (i, b_offset, batch, b_stride) in passes {
                recorder
                    .matmul(
                        Product { m, n, k, batch },
                        (
                            &av,
                            Strided {
                                offset: i * sa.h * m * k,
                                row: k,
                                batch: m * k,
                            },
                        ),
                        (
                            &bv,
                            Strided {
                                offset: b_offset,
                                row: sb.c,
                                batch: b_stride,
                            },
                        ),
                        b_transposed,
                        (
                            &cv,
                            Strided {
                                offset: i * sa.h * m * n,
                                row: n,
                                batch: m * n,
                            },
                        ),
                    )
                    .map_err(device)?;
            }
            Ok(out)
        })
    }

    fn softmax(&mut self, x: &GpuTensor) -> Result<GpuTensor, MlError> {
        self.rows(x, 0, None, 0.0)
    }

    fn layer_norm(
        &mut self,
        x: &GpuTensor,
        weight: &GpuTensor,
        bias: &GpuTensor,
        eps: f32,
    ) -> Result<GpuTensor, MlError> {
        if weight.len() != x.shape.c || bias.len() != x.shape.c {
            return Err(MlError::Shape);
        }
        self.rows(x, 1, Some((weight, bias)), eps)
    }

    fn l2_normalize(&mut self, x: &GpuTensor, eps: f32) -> Result<GpuTensor, MlError> {
        self.rows(x, 2, None, eps)
    }

    fn group_norm(&mut self, x: &GpuTensor, groups: usize, eps: f32) -> Result<GpuTensor, MlError> {
        let s = x.shape;
        if groups == 0 || !s.c.is_multiple_of(groups) {
            return Err(MlError::Shape);
        }
        let out = self.output(s)?;
        let count = s.len()?;
        if count == 0 {
            return Ok(out);
        }
        let per = s.c / groups;
        let plane = s.h * s.w;
        let stats = self.alloc(2 * s.n * groups)?;
        let pipes = Arc::clone(&self.pipes);
        let pipeline = &pipes.group_stats;
        self.run(
            pipeline,
            &[x.buffer(), &stats],
            &[
                word(plane)?,
                word(s.c)?,
                word(groups)?,
                word(per)?,
                eps.to_bits(),
            ],
            (word(s.n * groups)?, 1, 1),
        )?;
        let pipes = Arc::clone(&self.pipes);
        let pipeline = &pipes.group_apply;
        self.run(
            pipeline,
            &[x.buffer(), &stats, out.buffer()],
            &[
                word(count)?,
                word(plane)?,
                word(s.c)?,
                word(per)?,
                word(groups)?,
            ],
            spread(count)?,
        )?;
        self.gpu.pool.give(stats);
        Ok(out)
    }

    fn mean_pool(
        &mut self,
        x: &GpuTensor,
        out_h: usize,
        out_w: usize,
    ) -> Result<GpuTensor, MlError> {
        let s = x.shape;
        if out_h == 0 || out_w == 0 || s.h == 0 || s.w == 0 {
            return Err(MlError::Shape);
        }
        let shape = Shape::new(s.n, out_h, out_w, s.c);
        self.pool(x, shape, 0, (1, 1), (1, 1), [0; 4])
    }

    fn max_pool(
        &mut self,
        x: &GpuTensor,
        kernel: (usize, usize),
        stride: (usize, usize),
        pads: [usize; 4],
    ) -> Result<GpuTensor, MlError> {
        let s = x.shape;
        let spec = ConvSpec {
            kernel,
            stride,
            pads,
            ..ConvSpec::square(s.c, s.c, 1, 1, 0)
        };
        let (h, w) = spec.output(s.h, s.w)?;
        self.pool(x, Shape::new(s.n, h, w, s.c), 1, kernel, stride, pads)
    }

    fn resize(
        &mut self,
        x: &GpuTensor,
        h: usize,
        w: usize,
        mode: Resize,
    ) -> Result<GpuTensor, MlError> {
        let s = x.shape;
        if h == 0 || w == 0 || s.h == 0 || s.w == 0 {
            return Err(MlError::Shape);
        }
        let shape = Shape::new(s.n, h, w, s.c);
        let out = self.output(shape)?;
        let count = shape.len()?;
        let (kind, corners, a) = match mode {
            Resize::Nearest => (0, 0, 0.0),
            Resize::Bilinear { align_corners } => (1, u32::from(align_corners), 0.0),
            Resize::Bicubic { a } => (2, 0, a),
        };
        let params = [
            word(count)?,
            kind,
            corners,
            word(s.c)?,
            word(s.h)?,
            word(s.w)?,
            word(h)?,
            word(w)?,
            (s.h as f32 / h as f32).to_bits(),
            (s.w as f32 / w as f32).to_bits(),
            f32::to_bits(a),
        ];
        let pipes = Arc::clone(&self.pipes);
        let pipeline = &pipes.resize;
        self.run(
            pipeline,
            &[x.buffer(), out.buffer()],
            &params,
            spread(count)?,
        )?;
        Ok(out)
    }

    fn permute(
        &mut self,
        x: &GpuTensor,
        dims6: [usize; 6],
        order: [usize; 6],
        shape: Shape,
    ) -> Result<GpuTensor, MlError> {
        let len = x.len();
        let mut seen = [false; 6];
        for o in order {
            if o >= 6 || seen[o] {
                return Err(MlError::Shape);
            }
            seen[o] = true;
        }
        if dims6.iter().try_fold(1usize, |a, d| a.checked_mul(*d)) != Some(len)
            || shape.len()? != len
        {
            return Err(MlError::Shape);
        }
        let mut strides = [1usize; 6];
        for i in (0..5).rev() {
            strides[i] = strides[i + 1] * dims6[i + 1];
        }
        let out = self.output(shape)?;
        let (dims, strides) = merged(order.map(|o| (dims6[o], strides[o])));
        // Four values a load and a store when each run along the last
        // side is whole fours.
        let fours = dims[5] % 4 == 0 && strides[5] == 1 && strides[..5].iter().all(|s| s % 4 == 0);
        let (count, last) = if fours {
            (len / 4, dims[5] / 4)
        } else {
            (len, dims[5])
        };
        let sides = dims.iter().rev().take_while(|d| **d > 1).count().max(1);
        let mut params = vec![word(count)?, word(sides)?, 0, 0];
        for d in &dims[..5] {
            params.push(word(*d)?);
        }
        params.push(word(last)?);
        params.extend([0, 0]);
        for s in &strides[..5] {
            params.push(word(if fours { s / 4 } else { *s })?);
        }
        params.push(if fours { 1 } else { word(strides[5])? });
        params.extend([0, 0]);
        let pipes = Arc::clone(&self.pipes);
        let pipeline = if fours {
            &pipes.permute4
        } else {
            &pipes.permute
        };
        self.run(
            pipeline,
            &[x.buffer(), out.buffer()],
            &params,
            spread(count)?,
        )?;
        Ok(out)
    }

    fn concat(&mut self, parts: &[&GpuTensor]) -> Result<GpuTensor, MlError> {
        let Some(first) = parts.first() else {
            return Err(MlError::Shape);
        };
        let s = first.shape;
        if parts
            .iter()
            .any(|p| (p.shape.n, p.shape.h, p.shape.w) != (s.n, s.h, s.w))
        {
            return Err(MlError::Shape);
        }
        let c: usize = parts.iter().map(|p| p.shape.c).sum();
        let out = self.output(Shape::new(s.n, s.h, s.w, c))?;
        let mut at = 0;
        for part in parts {
            self.copy(part, 0, part.shape.c, &out, at)?;
            at += part.shape.c;
        }
        Ok(out)
    }

    fn channels(
        &mut self,
        x: &GpuTensor,
        first: usize,
        count: usize,
    ) -> Result<GpuTensor, MlError> {
        let s = x.shape;
        if first + count > s.c {
            return Err(MlError::Shape);
        }
        let out = self.output(Shape::new(s.n, s.h, s.w, count))?;
        self.copy(x, first, count, &out, 0)?;
        Ok(out)
    }

    fn pad(&mut self, x: &GpuTensor, pads: [usize; 4], fill: Fill) -> Result<GpuTensor, MlError> {
        let s = x.shape;
        let [top, left, bottom, right] = pads;
        if fill == Fill::Reflect && (top >= s.h || bottom >= s.h || left >= s.w || right >= s.w) {
            return Err(MlError::Shape);
        }
        if fill != Fill::Zeros && (s.h == 0 || s.w == 0) {
            return Err(MlError::Shape);
        }
        let shape = Shape::new(s.n, s.h + top + bottom, s.w + left + right, s.c);
        let fill = match fill {
            Fill::Zeros => 0,
            Fill::Reflect => 1,
            Fill::Edge => 2,
        };
        self.place(x, shape, 0, fill, [top, left, 0, 0])
    }

    fn crop(
        &mut self,
        x: &GpuTensor,
        top: usize,
        left: usize,
        h: usize,
        w: usize,
    ) -> Result<GpuTensor, MlError> {
        let s = x.shape;
        if top + h > s.h || left + w > s.w {
            return Err(MlError::Shape);
        }
        self.place(x, Shape::new(s.n, h, w, s.c), 1, 0, [top, left, 0, 0])
    }

    fn roll(&mut self, x: &GpuTensor, down: isize, across: isize) -> Result<GpuTensor, MlError> {
        let s = x.shape;
        if s.h == 0 || s.w == 0 {
            return Ok(x.clone());
        }
        let (down, across) = (signed(down, s.h)?, signed(across, s.w)?);
        self.place(x, s, 2, 0, [0, 0, down as usize, across as usize])
    }

    fn grid_sample(
        &mut self,
        x: &GpuTensor,
        grid: &GpuTensor,
        align_corners: bool,
        outside: Outside,
    ) -> Result<GpuTensor, MlError> {
        let s = x.shape;
        let g = grid.shape;
        if g.c != 2 || g.n != s.n || s.h == 0 || s.w == 0 {
            return Err(MlError::Shape);
        }
        let shape = Shape::new(s.n, g.h, g.w, s.c);
        let out = self.output(shape)?;
        let count = shape.len()?;
        let params = [
            word(count)?,
            word(s.c)?,
            word(s.h)?,
            word(s.w)?,
            word(g.h)?,
            word(g.w)?,
            u32::from(align_corners),
            u32::from(outside == Outside::Border),
        ];
        let pipes = Arc::clone(&self.pipes);
        let pipeline = &pipes.grid;
        self.run(
            pipeline,
            &[x.buffer(), grid.buffer(), out.buffer()],
            &params,
            spread(count)?,
        )?;
        Ok(out)
    }

    fn rotary(
        &mut self,
        x: &GpuTensor,
        cos: &GpuTensor,
        sin: &GpuTensor,
    ) -> Result<GpuTensor, MlError> {
        let s = x.shape;
        if !s.c.is_multiple_of(2) || cos.shape != sin.shape {
            return Err(MlError::Shape);
        }
        let half = Shape::new(s.n, s.h, s.w, s.c / 2);
        if cutlass_ml::graph::spread(half, cos.shape)? != half {
            return Err(MlError::Shape);
        }
        let out = self.output(s)?;
        let count = half.len()?;
        let mut params = vec![word(count)?, 0, 0, 0];
        params.extend(dims(half)?);
        params.extend(dims(cos.shape)?);
        let pipes = Arc::clone(&self.pipes);
        let pipeline = &pipes.rotary;
        self.run(
            pipeline,
            &[x.buffer(), cos.buffer(), sin.buffer(), out.buffer()],
            &params,
            spread(count)?,
        )?;
        Ok(out)
    }
}

impl GpuGraph {
    fn pool(
        &mut self,
        x: &GpuTensor,
        shape: Shape,
        mode: u32,
        kernel: (usize, usize),
        stride: (usize, usize),
        pads: [usize; 4],
    ) -> Result<GpuTensor, MlError> {
        let s = x.shape;
        let out = self.output(shape)?;
        let count = shape.len()?;
        let params = [
            word(count)?,
            mode,
            word(s.h)?,
            word(s.w)?,
            word(s.c)?,
            word(shape.h)?,
            word(shape.w)?,
            word(kernel.0)?,
            word(kernel.1)?,
            word(stride.0)?,
            word(stride.1)?,
            word(pads[0])?,
            word(pads[1])?,
        ];
        let pipes = Arc::clone(&self.pipes);
        let pipeline = &pipes.pool;
        self.run(
            pipeline,
            &[x.buffer(), out.buffer()],
            &params,
            spread(count)?,
        )?;
        Ok(out)
    }

    /// `count` channels of `x` from `first` into `out` from `at`.
    fn copy(
        &mut self,
        x: &GpuTensor,
        first: usize,
        count: usize,
        out: &GpuTensor,
        at: usize,
    ) -> Result<(), MlError> {
        let total = x.shape.pixels() * count;
        let params = [
            word(total)?,
            word(count)?,
            word(x.shape.c)?,
            word(first)?,
            word(out.shape.c)?,
            word(at)?,
        ];
        let pipes = Arc::clone(&self.pipes);
        let pipeline = &pipes.copy;
        self.run(
            pipeline,
            &[x.buffer(), out.buffer()],
            &params,
            spread(total)?,
        )
    }

    /// One product `a · b` (or `a · bᵀ`) into `c`, its `k` cut into
    /// `slices` runs multiplied side by side, then the runs' products
    /// summed by a product with a row of ones.
    fn sliced(
        &mut self,
        size: Product,
        (a, b, c): (&Tensor, &Tensor, &Tensor),
        b_transposed: bool,
        slices: usize,
    ) -> Result<(), MlError> {
        let Product { m, n, k, .. } = size;
        let run = k / slices;
        let parts = self.output(Shape::rows(slices, m * n))?;
        let ones = self.wrap(self.upload(&vec![1.0; slices])?, Shape::rows(1, slices));
        let (parts_view, ones_view) = (parts.view(), ones.view());
        // Run s of b: its rows (or, transposed, its columns) from s * run.
        let b_at = if b_transposed {
            Strided {
                offset: 0,
                row: k,
                batch: run,
            }
        } else {
            Strided {
                offset: 0,
                row: n,
                batch: run * n,
            }
        };
        self.recording(|recorder| {
            recorder.matmul(
                Product {
                    m,
                    n,
                    k: run,
                    batch: slices,
                },
                (
                    a,
                    Strided {
                        offset: 0,
                        row: k,
                        batch: run,
                    },
                ),
                (b, b_at),
                b_transposed,
                (
                    &parts_view,
                    Strided {
                        offset: 0,
                        row: n,
                        batch: m * n,
                    },
                ),
            )?;
            recorder.matmul(
                Product {
                    m: 1,
                    n: m * n,
                    k: slices,
                    batch: 1,
                },
                (
                    &ones_view,
                    Strided {
                        offset: 0,
                        row: slices,
                        batch: 0,
                    },
                ),
                (
                    &parts_view,
                    Strided {
                        offset: 0,
                        row: m * n,
                        batch: 0,
                    },
                ),
                false,
                (
                    c,
                    Strided {
                        offset: 0,
                        row: m * n,
                        batch: 0,
                    },
                ),
            )
        })
        .map_err(device)
    }
}

/// The output's sides and where each reads in the input, with the sides
/// of 1 dropped and each two sides that read on in one run joined, packed
/// to the end of six with sides of 1.
fn merged(sides: [(usize, usize); 6]) -> ([usize; 6], [usize; 6]) {
    let mut kept: Vec<(usize, usize)> = Vec::with_capacity(6);
    for (dim, stride) in sides {
        if dim == 1 {
            continue;
        }
        match kept.last_mut() {
            Some(last) if last.1 == stride * dim => *last = (last.0 * dim, stride),
            _ => kept.push((dim, stride)),
        }
    }
    let (mut dims, mut strides) = ([1; 6], [0; 6]);
    for (at, (dim, stride)) in (6 - kept.len()..6).zip(kept) {
        dims[at] = dim;
        strides[at] = stride;
    }
    if dims[5] == 1 {
        strides[5] = 1;
    }
    (dims, strides)
}

/// How many runs to cut a product's `k` into, if any: when its output is
/// so few 64 by 64 tiles that most of the GPU would wait while each
/// tile's workgroup went down all of `k`. Each run is at least 128 long
/// and they divide `k` evenly.
fn slices_of(m: usize, n: usize, k: usize) -> Option<usize> {
    let tiles = m.div_ceil(64) * n.div_ceil(64);
    if tiles >= 64 || k < 512 {
        return None;
    }
    let mut slices = 1;
    while tiles * slices < 128 && k.is_multiple_of(slices * 2) && k / (slices * 2) >= 128 {
        slices *= 2;
    }
    (slices > 1).then_some(slices)
}

#[cfg(test)]
mod tests;
