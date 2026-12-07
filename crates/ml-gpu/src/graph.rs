//! [`Backend`] on the GPU: each map is a buffer, each operation one or
//! two compute shaders recorded into a pass that is submitted only when a
//! value is read back, so a whole model runs as one submission.
//!
//! A convolution is an implicit matrix multiply: every output pixel's
//! window is read in place, tap by tap, never laid out. A depthwise one
//! is a loop over the window per output value. A transposed one
//! multiplies each input pixel by the weight, then each output value
//! gathers its taps from those products. A deformable one reads each
//! window bilinearly at its moved places as the multiply loads it, or,
//! when its channels do not come in fours, lays out a strip of windows
//! first. Bias, scale, residual and activation are applied as the sums
//! are stored.
//!
//! Buffers a map no longer holds go back to a pool and are given to the
//! next map of the same size, so a model run frame after frame allocates
//! nothing after its first frame.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use cutlass_ml::MlError;
use cutlass_ml::graph::{
    Act, Backend, Binary, ConvSpec, Fill, Outside, Post, Resize, Shape, in_row_parts, rows_within,
};

use crate::ops::Product;
use crate::{Gpu, GpuError, Recorder, Strided, Tensor, bytes_of};

/// The most bytes the pool keeps; past it, the buffers given back longest
/// ago are freed.
const POOL_BYTES: u64 = 2 << 30;
/// Buffers larger than this are handed out in whole steps of it.
const POOL_STEP: u64 = 1 << 20;
/// The most floats a deformable convolution lays out at once.
const STRIP_FLOATS: usize = 1 << 25;

/// Buffers waiting to be used again, by size, shared by every graph on a
/// GPU.
///
/// A buffer given back may still be read or written by work a graph has
/// recorded and not yet submitted, and a graph on another thread could
/// take it, write it and submit first. So a buffer given back waits until
/// every graph that had work unsubmitted when it came back has submitted
/// it: the queue runs submissions in order, and no graph can record new
/// work on a buffer no map holds. A graph need not wait for its own work,
/// which runs in the order it was recorded.
#[derive(Default)]
pub(crate) struct Pool {
    free: Mutex<Free>,
}

/// The pool's buffers, each size's in the order they were given back
/// (with the count of givings at that time), and their bytes; the buffers
/// still waiting, each with the moment it came back; and the graphs with
/// work unsubmitted, each with the moment it began.
#[derive(Default)]
struct Free {
    sizes: HashMap<u64, Vec<(u64, wgpu::Buffer)>>,
    bytes: u64,
    given: u64,
    /// Counts givings back and graphs beginning work: the moments above.
    moment: u64,
    waiting: Vec<(u64, wgpu::Buffer)>,
    open: HashMap<u64, u64>,
    graphs: u64,
}

impl Pool {
    /// A buffer of `size` for graph `graph`: a kept one, or one still
    /// waiting only on `graph`'s own work, which runs in the order it was
    /// recorded.
    fn take(&self, size: u64, graph: u64) -> Option<wgpu::Buffer> {
        let mut free = self.free.lock().ok()?;
        if let Some((_, buffer)) = free.sizes.get_mut(&size).and_then(Vec::pop) {
            free.bytes -= size;
            return Some(buffer);
        }
        let first = free
            .open
            .iter()
            .filter(|(open, _)| **open != graph)
            .map(|(_, moment)| *moment)
            .min()
            .unwrap_or(u64::MAX);
        let at = free
            .waiting
            .iter()
            .position(|(moment, buffer)| *moment < first && buffer.size() == size)?;
        Some(free.waiting.remove(at).1)
    }

    /// Frees every buffer kept; those still waiting on unsubmitted work
    /// stay until it is submitted. Returns the bytes freed.
    pub(crate) fn release(&self) -> u64 {
        let Ok(mut free) = self.free.lock() else {
            return 0;
        };
        let bytes = free.bytes;
        free.sizes.clear();
        free.bytes = 0;
        bytes
    }

    /// The bytes of the buffers kept to be used again.
    #[cfg(test)]
    pub(crate) fn kept(&self) -> u64 {
        self.free.lock().map_or(0, |free| free.bytes)
    }

    /// A new graph's number.
    fn graph(&self) -> u64 {
        self.free.lock().map_or(0, |mut free| {
            free.graphs += 1;
            free.graphs
        })
    }

    /// Graph `graph` began recording work it has not submitted.
    fn opened(&self, graph: u64) {
        if let Ok(mut free) = self.free.lock() {
            free.moment += 1;
            let moment = free.moment;
            free.open.insert(graph, moment);
        }
    }

    /// Graph `graph` submitted its work, or dropped it unsubmitted.
    fn submitted(&self, graph: u64) {
        if let Ok(mut free) = self.free.lock() {
            free.open.remove(&graph);
            Self::settle(&mut free);
        }
    }

    /// Gives `buffer` back, to be used again once it is safe.
    fn give(&self, buffer: wgpu::Buffer) {
        if let Ok(mut free) = self.free.lock() {
            free.moment += 1;
            let moment = free.moment;
            free.waiting.push((moment, buffer));
            Self::settle(&mut free);
        }
    }

    /// Keeps each waiting buffer given back before every open graph began.
    fn settle(free: &mut Free) {
        let first = free.open.values().copied().min().unwrap_or(u64::MAX);
        let ready = free.waiting.partition_point(|(moment, _)| *moment < first);
        let ready: Vec<wgpu::Buffer> = free
            .waiting
            .drain(..ready)
            .map(|(_, buffer)| buffer)
            .collect();
        for buffer in ready {
            Self::keep(free, buffer);
        }
    }

    /// Keeps `buffer`, freeing the buffers given back longest ago while
    /// the pool holds more than [`POOL_BYTES`]: a run whose sizes have
    /// changed then keeps the new sizes, not the old.
    fn keep(free: &mut Free, buffer: wgpu::Buffer) {
        let size = buffer.size();
        free.given += 1;
        let given = free.given;
        free.bytes += size;
        free.sizes.entry(size).or_default().push((given, buffer));
        while free.bytes > POOL_BYTES {
            let oldest = free
                .sizes
                .iter()
                .filter_map(|(size, buffers)| Some((buffers.first()?.0, *size)))
                .min();
            let Some((_, size)) = oldest else {
                break;
            };
            if let Some(buffers) = free.sizes.get_mut(&size) {
                buffers.remove(0);
                if buffers.is_empty() {
                    free.sizes.remove(&size);
                }
            }
            free.bytes -= size;
        }
    }
}

/// The bytes the pool hands out for `size`: past [`POOL_STEP`], rounded up
/// to a whole step, so maps a little different in size share buffers.
fn pooled_size(size: u64) -> u64 {
    if size > POOL_STEP {
        size.div_ceil(POOL_STEP) * POOL_STEP
    } else {
        size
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

/// A map on the GPU, its values in f32, or in f16 when the graph that
/// made it stores half precision.
#[derive(Clone)]
pub struct GpuTensor {
    slot: Arc<Slot>,
    shape: Shape,
    half: bool,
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
    /// Few rows and long sums: four rows a workgroup, the sum split four
    /// ways.
    conv_rows: wgpu::ComputePipeline,
    /// Linear layers over rows of tokens for a Mali GPU: four rows by
    /// four columns an invocation, without shared memory.
    linear4: wgpu::ComputePipeline,
    /// 32 outputs or fewer, in f32: by eight, sixteen or 32 columns
    /// ([`NARROW`]), then by channels one or four a load.
    conv_narrow: [[wgpu::ComputePipeline; 2]; 3],
    /// A deformable convolution read as it multiplies, likewise.
    deform4: [wgpu::ComputePipeline; 2],
    depthwise: wgpu::ComputePipeline,
    depthwise4: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
    columns: wgpu::ComputePipeline,
    binary: wgpu::ComputePipeline,
    unary: wgpu::ComputePipeline,
    rows: wgpu::ComputePipeline,
    group_stats: wgpu::ComputePipeline,
    group_apply: wgpu::ComputePipeline,
    /// A large map's statistics in parts, then the parts joined.
    group_parts: wgpu::ComputePipeline,
    group_merge: wgpu::ComputePipeline,
    pool: wgpu::ComputePipeline,
    /// A mean over large regions, a workgroup each.
    pool_mean: wgpu::ComputePipeline,
    resize: wgpu::ComputePipeline,
    /// Four channels an invocation.
    resize4: wgpu::ComputePipeline,
    /// Rows of at most 256, several to a workgroup.
    narrow: wgpu::ComputePipeline,
    /// A split convolution's runs added up and finished.
    split: wgpu::ComputePipeline,
    /// A convolution with few outputs, a pixel to an invocation.
    thin: wgpu::ComputePipeline,
    permute: wgpu::ComputePipeline,
    /// The permute moving four floats at a time.
    permute4: wgpu::ComputePipeline,
    /// A map stored in the other precision turned into this set's, where
    /// the GPU has f16.
    cast: Option<wgpu::ComputePipeline>,
    copy: wgpu::ComputePipeline,
    place: wgpu::ComputePipeline,
    grid: wgpu::ComputePipeline,
    rotary: wgpu::ComputePipeline,
    /// Attention with heads [`ATTENTION_WIDTHS`] wide.
    attention: [wgpu::ComputePipeline; 3],
    /// Attention in tiles, one for each of [`TILED`].
    attention_tiled: Vec<wgpu::ComputePipeline>,
    /// Attention's scores' rows' largest and sums, the shares times the
    /// values in runs of keys, and the runs added.
    attention_stats: wgpu::ComputePipeline,
    attention_values: wgpu::ComputePipeline,
    attention_sum: wgpu::ComputePipeline,
    /// The products for maps stored in f16; the GPU's own for f32.
    products: Option<crate::shaders::Products>,
}

/// The widths of a head [`Backend::attention`] runs in one pass, unless
/// [`TILED`] has the width and there are no maps to add; others run in
/// passes over [`PASSES_KEYS`] keys or more, or else as a multiply, a
/// softmax and a multiply. On the M5 Pro one pass
/// takes BiRefNet's windows (49 keys, heads of 32, a bias and a mask) in
/// 1.2 ms where the steps take 3.0, and a head of 32 over 256 keys in
/// half the time.
const ATTENTION_WIDTHS: [usize; 3] = [16, 32, 64];
/// How many invocations share a query row's keys in attention: two was
/// as quick as four or eight on short rows and quicker on long ones.
const ATTENTION_SPLITS: usize = 2;

/// How attention_tiled.wgsl cuts the work for one width of head: the
/// invocations of a workgroup, the rows and keys it takes at a time, the
/// scores' rows and keys each invocation works out, and the output's rows
/// and fours of columns each holds.
#[derive(Clone, Copy, Debug)]
struct Tiled {
    width: usize,
    /// For a Mali GPU: fewer sums an invocation, within the 64 words of
    /// registers it keeps before it runs fewer invocations at once.
    mali: bool,
    threads: usize,
    rows: usize,
    keys: usize,
    score_rows: usize,
    score_keys: usize,
    out_rows: usize,
    out_fours: usize,
}

impl Tiled {
    /// attention_tiled.wgsl for this cut: its constants written in, and
    /// the counts of its unrolled blocks.
    fn source(self) -> String {
        let d4 = self.width / 4;
        let words = [
            ("D4", d4),
            ("THREADS", self.threads),
            ("BR", self.rows),
            ("BC", self.keys),
            ("SR", self.score_rows),
            ("SC", self.score_keys),
            ("TR", self.out_rows),
            ("TC4", self.out_fours),
            ("TILE", self.rows * self.keys),
            ("ACC", self.out_rows * self.out_fours),
            ("SCORES", self.score_rows * self.score_keys),
        ];
        let mut out: String = words
            .iter()
            .map(|(name, value)| format!("const {name}: u32 = {value}u;\n"))
            .collect();
        for line in include_str!("../shaders/graph/attention_tiled.wgsl").lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if let ["//", "unroll", name, count] = parts.as_slice()
                && let Some((_, value)) = words.iter().find(|(word, _)| word == count)
            {
                out.push_str(&format!("// unroll {name} {value}\n"));
            } else {
                out.push_str(line);
                out.push('\n');
            }
        }
        out
    }
}

/// The widths of a head attention_tiled.wgsl runs, and how: for heads of
/// 96, a cut for windows of 16 queries or fewer too. On the M5 Pro, heads
/// of 64 over 721 to 2442 keys (Depth Anything) took 27 to 37% less time
/// than in steps or attention.wgsl, Hiera's global attention (4 heads of
/// 96 over 4096) 7.1 ms where steps took 9.7, and its windows from 30 to
/// 75% less.
const TILED: [Tiled; 4] = [
    Tiled {
        width: 64,
        mali: true,
        threads: 128,
        rows: 32,
        keys: 32,
        score_rows: 2,
        score_keys: 4,
        out_rows: 2,
        out_fours: 2,
    },
    Tiled {
        width: 64,
        mali: false,
        threads: 128,
        rows: 64,
        keys: 32,
        score_rows: 4,
        score_keys: 4,
        out_rows: 4,
        out_fours: 2,
    },
    Tiled {
        width: 96,
        mali: false,
        threads: 128,
        rows: 64,
        keys: 32,
        score_rows: 4,
        score_keys: 4,
        out_rows: 4,
        out_fours: 3,
    },
    Tiled {
        width: 96,
        mali: false,
        threads: 128,
        rows: 16,
        keys: 16,
        score_rows: 1,
        score_keys: 2,
        out_rows: 1,
        out_fours: 3,
    },
];

const PRELUDE: &str = include_str!("../shaders/graph/prelude.wgsl");
const EPILOGUE: &str = include_str!("../shaders/graph/epilogue.wgsl");

/// The source with each `// unroll NAME COUNT` .. `// end unroll` block
/// written out COUNT times, NAME standing for `0u`, `1u` and on. naga
/// guards every loop against running forever, and that guard keeps the
/// shader compiler from unrolling a hot loop itself.
pub(crate) fn unroll(lines: &[&str]) -> String {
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
const CONV_NARROW: &str = include_str!("../shaders/graph/conv_narrow.wgsl");
const DEFORM4: &str = include_str!("../shaders/graph/deform4.wgsl");
const RESIZE: &str = include_str!("../shaders/graph/resize.wgsl");
const PERMUTE: &str = include_str!("../shaders/graph/permute.wgsl");

/// conv_narrow.wgsl for `rows` rows an invocation and `cols` columns,
/// reading `x` four channels a load or one.
fn narrow(rows: usize, cols: usize, fours: bool) -> String {
    let x = if fours {
        "@group(0) @binding(0) var<storage, read> x: array<vec4<sf>>;\n\
         fn load4(at: i32) -> vec4<f32> { return vec4<f32>(x[at / 4]); }\n\
         fn load1(at: i32) -> f32 { return f32(x[at / 4][at % 4]); }"
    } else {
        "@group(0) @binding(0) var<storage, read> x: array<sf>;\n\
         fn load4(at: i32) -> vec4<f32> { return vec4<f32>(f32(x[at]), f32(x[at + 1]), f32(x[at + 2]), f32(x[at + 3])); }\n\
         fn load1(at: i32) -> f32 { return f32(x[at]); }"
    };
    let body = CONV_NARROW
        .replace("COLS_COUNT", &(cols / 4).to_string())
        .replace("ROWS_COUNT", &rows.to_string());
    format!(
        "const ROWS: u32 = {rows}u;\nconst COLS: u32 = {}u;\nconst FOURS: bool = {fours};\n{x}\n{body}",
        cols / 4
    )
}

/// `body` with its `hf` in half precision, or in f32. A line ending
/// `// in half` is kept only in half, one ending `// in f32` only in f32.
fn typed(body: &str, half: bool) -> String {
    let drop = if half { "// in f32" } else { "// in half" };
    let body: String = body
        .lines()
        .filter(|line| !line.trim_end().ends_with(drop))
        .flat_map(|line| [line, "\n"])
        .collect();
    if half {
        format!("enable f16;\nalias hf = f16;\n{body}")
    } else {
        format!("alias hf = f32;\n{body}")
    }
}

/// `body` for a GPU with subgroups or without: of each `// if subgroups`
/// .. `// else` .. `// end if`, the first part with them and the second
/// without, the `// else` part being optional.
fn chosen(body: &str, subgroups: bool) -> String {
    let mut out = String::new();
    // Inside a block: whether this part is kept.
    let mut keep: Option<bool> = None;
    for line in body.lines() {
        match line.trim() {
            "// if subgroups" => keep = Some(subgroups),
            "// else" if keep.is_some() => keep = Some(!subgroups),
            "// end if" => keep = None,
            _ if keep != Some(false) => {
                out.push_str(line);
                out.push('\n');
            }
            _ => {}
        }
    }
    out
}

/// `body` with its maps' values `sf`: stored in f16 when `half`, else in
/// f32. A shader reads them into f32 and works in f32, and turns what it
/// stores back into `sf`, so in f32 the turns cost nothing.
pub(crate) fn stored(body: &str, half: bool) -> String {
    if half {
        format!("enable f16;\nalias sf = f16;\n{body}")
    } else {
        format!("alias sf = f32;\n{body}")
    }
}

impl Pipelines {
    /// Every graph pipeline, its tiles in f16 where `half` asks (the
    /// second of each pair), its maps stored in f16 when `store_half`,
    /// and reducing through subgroups where `subgroups`.
    fn new(device: &wgpu::Device, half: bool, store_half: bool, subgroups: bool) -> Self {
        let build = |label: &str, body: &str, finish: bool| {
            let body = stored(&chosen(body, subgroups), store_half);
            // Directives such as `enable f16;` come before everything,
            // each once.
            let (mut directives, rest): (Vec<&str>, Vec<&str>) =
                body.lines().partition(|line| line.starts_with("enable "));
            directives.dedup();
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
            conv_rows: build(
                "graph conv rows",
                include_str!("../shaders/graph/conv_rows.wgsl"),
                true,
            ),
            linear4: build(
                "graph linear4",
                include_str!("../shaders/graph/linear4.wgsl"),
                true,
            ),
            conv_narrow: NARROW.map(|(cols, rows)| {
                [false, true]
                    .map(|fours| build("graph conv narrow", &narrow(rows, cols, fours), true))
            }),
            deform4: [
                build("graph deform4", &typed(DEFORM4, false), false),
                build("graph deform4 half", &typed(DEFORM4, half), false),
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
            group_parts: build(
                "graph group parts",
                include_str!("../shaders/graph/group_parts.wgsl"),
                false,
            ),
            group_merge: build(
                "graph group merge",
                include_str!("../shaders/graph/group_merge.wgsl"),
                false,
            ),
            pool: build(
                "graph pool",
                include_str!("../shaders/graph/pool.wgsl"),
                false,
            ),
            pool_mean: build(
                "graph pool mean",
                include_str!("../shaders/graph/pool_mean.wgsl"),
                false,
            ),
            resize: build("graph resize", RESIZE, false),
            resize4: build(
                "graph resize4",
                &RESIZE
                    .replace("alias V = f32;", "alias V = vec4<f32>;")
                    .replace("alias SV = sf;", "alias SV = vec4<sf>;"),
                false,
            ),
            narrow: build(
                "graph narrow rows",
                include_str!("../shaders/graph/narrow.wgsl"),
                false,
            ),
            split: build(
                "graph split",
                include_str!("../shaders/graph/split.wgsl"),
                true,
            ),
            thin: build(
                "graph thin",
                include_str!("../shaders/graph/thin.wgsl"),
                true,
            ),
            permute: build("graph permute", PERMUTE, false),
            permute4: build(
                "graph permute4",
                &PERMUTE.replace("array<sf>", "array<vec4<sf>>"),
                false,
            ),
            cast: half.then(|| {
                // The other precision, as the cast reads it.
                let other = if store_half { "f32" } else { "f16" };
                build(
                    "graph cast",
                    &format!(
                        "enable f16;\nalias other = {other};\n{}",
                        include_str!("../shaders/graph/cast.wgsl")
                    ),
                    false,
                )
            }),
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
            attention: ATTENTION_WIDTHS.map(|width| {
                let source = include_str!("../shaders/graph/attention.wgsl")
                    .replace("D4", &(width / 4).to_string())
                    .replace("SPLITS", &ATTENTION_SPLITS.to_string())
                    .replace("MINE", &(16 / ATTENTION_SPLITS).to_string());
                build("graph attention", &source, false)
            }),
            attention_tiled: TILED
                .iter()
                .map(|tiled| build("graph attention tiled", &tiled.source(), false))
                .collect(),
            attention_stats: build(
                "graph attention stats",
                include_str!("../shaders/graph/attention_stats.wgsl"),
                false,
            ),
            attention_values: build(
                "graph attention values",
                include_str!("../shaders/graph/attention_values.wgsl"),
                false,
            ),
            attention_sum: build(
                "graph attention sum",
                include_str!("../shaders/graph/attention_sum.wgsl"),
                false,
            ),
            products: store_half.then(|| crate::shaders::Products::new(device, true)),
        }
    }
}

/// The GPU as a [`Backend`]: operations are recorded, and submitted when
/// a value is read.
pub struct GpuGraph {
    gpu: Arc<Gpu>,
    /// Its number in the GPU's pool.
    id: u64,
    /// The pass being recorded into, ended before its encoder.
    pass: Option<Box<wgpu::ComputePass<'static>>>,
    /// What has been recorded and not yet submitted.
    encoder: Option<wgpu::CommandEncoder>,
    /// Dispatches recorded so far.
    recorded: usize,
    /// Which of a pair of pipelines: 1 for half precision.
    precision: usize,
    /// Whether rows and attention's shares meet in shared memory even
    /// where the GPU's subgroups would do, as the shaders written for
    /// subgroups fall back to where they are too small or not all full;
    /// the tests set it to hold that way to the CPU.
    shared: bool,
    /// Whether its shaders are built without subgroups, as on a GPU
    /// without them, for the tests.
    #[cfg(test)]
    plain: bool,
    /// Whether the maps it writes now hold f16 rather than f32.
    half_store: bool,
    /// Whether it was made to keep its maps in f16, which
    /// [`Backend::set_full_precision`] turns off for a while.
    half_maps: bool,
    /// Whether linear layers run as linear4.wgsl, as on a Mali GPU.
    linear4: bool,
}

impl Drop for GpuGraph {
    /// Work recorded and not submitted never runs: the pool need not wait
    /// for it.
    fn drop(&mut self) {
        self.pass = None;
        if self.encoder.take().is_some() {
            self.gpu.pool.submitted(self.id);
        }
    }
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

/// The workgroups a GPU wants busy at once, about: the M5 Pro has 20
/// cores of up to a few workgroups of 128 each.
const BUSY: usize = 160;

/// Whether a convolution runs a value to an invocation rather than as a
/// multiply: one group, at most 4 outputs from at most 128 values a
/// window, over at least 16,384 pixels. On the M5 Pro a 3x3 from 9 maps
/// to 1 at 1024 by 1024 takes 0.84 ms this way and 4.4 as a multiply;
/// from 3 maps to 9 both take 2.9 ms.
fn thin(spec: ConvSpec, pixels: usize) -> bool {
    spec.groups == 1 && spec.outputs <= 4 && taps(spec) * spec.inputs <= 128 && pixels >= 16_384
}

/// How many steps each run takes when a convolution's `k` steps are cut
/// into runs: when its `m` by `n` gives fewer than a quarter of [`BUSY`]
/// tiles and it has steps enough for at least two runs of 256.
fn split_chunk(m: usize, n: usize, k: usize) -> Option<usize> {
    let tiles = m.div_ceil(128) * n.div_ceil(64);
    if tiles * 4 > BUSY || k < 512 {
        return None;
    }
    let parts = (BUSY / tiles).clamp(2, k / 256);
    Some(k.div_ceil(parts).next_multiple_of(16))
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

/// Whether `gpu` is a Mali GPU (Arm's vendor id), whose shaders want few
/// registers an invocation and gain nothing from shared memory.
fn gpu_is_mali(gpu: &Gpu) -> bool {
    gpu.mali.load(std::sync::atomic::Ordering::Relaxed)
}

impl GpuGraph {
    /// The graph operations on `gpu` in f32; the first graph to record
    /// an operation builds the shaders.
    #[must_use]
    pub fn new(gpu: Arc<Gpu>) -> Self {
        let id = gpu.pool.graph();
        let linear4 = gpu_is_mali(&gpu);
        Self {
            gpu,
            id,
            pass: None,
            encoder: None,
            recorded: 0,
            precision: 0,
            shared: false,
            #[cfg(test)]
            plain: false,
            half_store: false,
            half_maps: false,
            linear4,
        }
    }

    /// The same with linear layers run as on a Mali GPU or not, for the
    /// timings to set side by side.
    #[cfg(test)]
    pub(crate) fn linear4(mut self, on: bool) -> Self {
        self.linear4 = on;
        self
    }

    /// The same with the shaders written for subgroups told to meet in
    /// shared memory, as they do where the subgroups are too small or not
    /// all full.
    #[cfg(test)]
    pub(crate) fn shared_memory(gpu: Arc<Gpu>) -> Self {
        let mut graph = Self::new(gpu);
        graph.shared = true;
        graph
    }

    /// The same with every reduction through shared memory, as on a GPU
    /// without subgroups, for the tests to hold that way to the CPU too.
    #[cfg(test)]
    pub(crate) fn without_subgroups(gpu: Arc<Gpu>) -> Self {
        let mut graph = Self::new(gpu);
        graph.plain = true;
        graph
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

    /// This graph with its maps stored in f16 where the GPU has it, so
    /// each operation reads and writes half the bytes; every operation still
    /// works in f32 (or, with [`Self::half`], multiplies as that says),
    /// and [`Backend::tensor`] and [`Backend::read`] turn the values at
    /// the edges. Its maps go only to graphs that store as it does: a
    /// model built on one runs on another made the same way. These
    /// shaders are a set of their own, built when first used.
    #[must_use]
    pub fn storing_half(mut self) -> Self {
        if !self
            .gpu
            .device
            .features()
            .contains(wgpu::Features::SHADER_F16)
        {
            return self;
        }
        self.half_store = true;
        self.half_maps = true;
        self
    }

    /// The pipelines for maps stored as this graph stores them, built by
    /// the first graph that asks: a process running only models that
    /// store f16 builds only those.
    fn pipes(&self) -> Arc<Pipelines> {
        let gpu = &self.gpu;
        let features = gpu.device.features();
        let half = features.contains(wgpu::Features::SHADER_F16);
        #[cfg(test)]
        if self.plain {
            let plain = &gpu.plain[usize::from(self.half_store)];
            return Arc::clone(plain.get_or_init(|| {
                Arc::new(Pipelines::new(&gpu.device, half, self.half_store, false))
            }));
        }
        let subgroups = features.contains(wgpu::Features::SUBGROUP);
        let pipes = if self.half_store {
            &gpu.graph_half
        } else {
            &gpu.graph
        };
        Arc::clone(pipes.get_or_init(|| {
            Arc::new(Pipelines::new(
                &gpu.device,
                half,
                self.half_store,
                subgroups,
            ))
        }))
    }

    /// Whether its maps hold f16.
    #[must_use]
    pub fn half_storage(&self) -> bool {
        self.half_store
    }

    /// The bytes a value of a map takes.
    fn value_bytes(&self) -> usize {
        if self.half_store { 2 } else { 4 }
    }

    /// `x` as this graph now writes its maps: `x` itself, or where it
    /// is stored in the other precision a copy turned into this one (one
    /// dispatch), so the operations that read it need take only one.
    fn mine(&mut self, x: &GpuTensor) -> Result<GpuTensor, MlError> {
        if x.half == self.half_store {
            return Ok(x.clone());
        }
        let pipes = self.pipes();
        let Some(cast) = &pipes.cast else {
            return Err(MlError::Shape);
        };
        let out = self.output(x.shape)?;
        let count = x.len();
        self.run(
            cast,
            &[x.buffer(), out.buffer()],
            &[word(count)?],
            spread(count)?,
        )?;
        Ok(out)
    }

    /// [`Self::mine`] of each of `maps`.
    fn all_mine(&mut self, maps: &[&GpuTensor]) -> Result<Vec<GpuTensor>, MlError> {
        maps.iter().map(|map| self.mine(map)).collect()
    }

    /// The dispatches recorded since it was made, for profiles.
    #[must_use]
    pub fn dispatches(&self) -> usize {
        self.recorded
    }

    /// Run what has been recorded; [`Backend::read`] does this itself.
    pub fn flush(&mut self) {
        self.pass = None;
        if let Some(encoder) = self.encoder.take() {
            self.gpu.queue.submit([encoder.finish()]);
            self.gpu.pool.submitted(self.id);
        }
    }

    /// `record` given the pass being recorded.
    fn recording<R>(&mut self, record: impl FnOnce(&mut Recorder<'_>) -> R) -> R {
        let encoder = self.encoder.take().unwrap_or_else(|| {
            self.gpu.pool.opened(self.id);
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
        // Submitted in batches, so the GPU starts on the first while the
        // rest are recorded.
        self.recorded += 1;
        if self.recorded.is_multiple_of(SUBMIT_EVERY) {
            self.flush();
        }
        Ok(())
    }

    /// A buffer for `len` values of a map, from the pool when one is free.
    fn alloc(&self, len: usize) -> Result<wgpu::Buffer, MlError> {
        self.alloc_bytes(len, self.value_bytes())
    }

    /// A buffer for `len` f32s: statistics, which stay in f32 whatever
    /// the maps hold.
    fn alloc_f32(&self, len: usize) -> Result<wgpu::Buffer, MlError> {
        self.alloc_bytes(len, 4)
    }

    /// A buffer for `len` values of `each` bytes, in whole words.
    fn alloc_bytes(&self, len: usize, each: usize) -> Result<wgpu::Buffer, MlError> {
        let bytes = len.checked_mul(each).ok_or(MlError::Shape)?;
        let size = u64::try_from(bytes.next_multiple_of(4).max(4)).map_err(|_| MlError::Shape)?;
        let limit = self.gpu.limits.max_storage_buffer_binding_size;
        if size > limit {
            return Err(MlError::Shape);
        }
        let size = pooled_size(size).min(limit);
        if let Some(buffer) = self.gpu.pool.take(size, self.id) {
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
            half: self.half_store,
        }
    }

    fn output(&self, shape: Shape) -> Result<GpuTensor, MlError> {
        Ok(self.wrap(self.alloc(shape.len()?)?, shape))
    }

    /// `values` in f32: weights, which stay in f32 whatever the maps
    /// hold.
    fn upload(&self, values: &[f32]) -> Result<wgpu::Buffer, MlError> {
        self.gpu.storage(&bytes_of(values)).map_err(device)
    }

    /// `values` as this graph's maps hold them: in f16 rounded to the
    /// nearest, whole words.
    fn upload_map(&self, values: &[f32]) -> Result<wgpu::Buffer, MlError> {
        if !self.half_store {
            return self.upload(values);
        }
        let mut bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| half::f16::from_f32(*value).to_le_bytes())
            .collect();
        bytes.resize(bytes.len().next_multiple_of(4), 0);
        self.gpu.storage(&bytes).map_err(device)
    }

    /// Values `first` on of `x` permuted (see [`Backend::permute`]), as
    /// many as `shape` holds.
    fn permuted(
        &mut self,
        x: &GpuTensor,
        dims6: [usize; 6],
        order: [usize; 6],
        first: usize,
        shape: Shape,
    ) -> Result<GpuTensor, MlError> {
        let x = &self.mine(x)?;
        let len = x.len();
        let mut seen = [false; 6];
        for o in order {
            if o >= 6 || seen[o] {
                return Err(MlError::Shape);
            }
            seen[o] = true;
        }
        let wanted = shape.len()?;
        if dims6.iter().try_fold(1usize, |a, d| a.checked_mul(*d)) != Some(len)
            || first.checked_add(wanted).is_none_or(|end| end > len)
        {
            return Err(MlError::Shape);
        }
        let mut strides = [1usize; 6];
        for i in (0..5).rev() {
            strides[i] = strides[i + 1] * dims6[i + 1];
        }
        let out = self.output(shape)?;
        // The output's sides with where each reads, those of 1 left out
        // and each run of sides that stay together in the input made one.
        let mut sides: Vec<(usize, usize)> = Vec::with_capacity(6);
        for o in order {
            let (dim, stride) = (dims6[o], strides[o]);
            if dim == 1 {
                continue;
            }
            match sides.last_mut() {
                Some(last) if last.1 == stride * dim => *last = (last.0 * dim, stride),
                _ => sides.push((dim, stride)),
            }
        }
        // Four floats at a time when the last side is read in fours: then
        // every other side's stride is a whole number of its length.
        let four = first.is_multiple_of(4)
            && wanted.is_multiple_of(4)
            && sides.last().is_some_and(|&(dim, stride)| {
                stride == 1
                    && dim.is_multiple_of(4)
                    && sides.iter().all(|s| s.1.is_multiple_of(4) || s.1 == 1)
            });
        let (count, first) = if four {
            for side in &mut sides {
                if side.1 == 1 {
                    side.0 /= 4;
                } else {
                    side.1 /= 4;
                }
            }
            (wanted / 4, first / 4)
        } else {
            (wanted, first)
        };
        let mut dims = [1u32; 6];
        let mut reads = [0u32; 6];
        for (at, &(dim, stride)) in (6 - sides.len()..6).zip(&sides) {
            dims[at] = word(dim)?;
            reads[at] = word(stride)?;
        }
        let mut params = vec![word(count)?, word(first)?, 0, 0];
        params.extend(dims);
        params.extend([0, 0]);
        params.extend(reads);
        params.extend([0, 0]);
        let pipes = self.pipes();
        let pipeline = if four {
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
        let buffers = [
            g.x,
            g.weight,
            g.extra,
            g.residual.unwrap_or(&nothing),
            g.out,
        ];
        if self.linear4
            && g.groups == 1
            && g.plain.is_some_and(|stride| stride.is_multiple_of(4))
            && [g.n, g.k, g.out_c, g.first]
                .iter()
                .all(|v| v.is_multiple_of(4))
        {
            let groups = (word(g.n.div_ceil(4 * 16))?, word(g.m.div_ceil(4 * 16))?, 1);
            let pipes = self.pipes();
            return self.run(&pipes.linear4, &buffers, &params, groups);
        }
        let tiles = g.n.div_ceil(64) * g.m.div_ceil(128) * g.groups;
        if tiles < ROWS_BELOW && g.k >= ROWS_FROM_K && g.m <= ROWS_UP_TO {
            // Too few tiles to fill the GPU: four rows a workgroup instead.
            let groups = (
                word(g.n.div_ceil(64))?,
                word(g.m.div_ceil(4))?,
                word(g.groups)?,
            );
            let pipes = self.pipes();
            return self.run(&pipes.conv_rows, &buffers, &params, groups);
        }
        // Four channels a load when no four straddle a group or a row.
        let fours = g.cin_g.is_multiple_of(4)
            && g.in_c.is_multiple_of(4)
            && g.plain.is_none_or(|stride| stride.is_multiple_of(4))
            && (g.plain.is_some() || g.cin_g > 0);
        let pipes = self.pipes();
        let which = NARROW.iter().position(|(cols, _)| g.n <= *cols);
        if let (Some(which), 0) = (which, self.precision) {
            let rows = NARROW[which].1;
            let narrow_groups = g.m.div_ceil(64 * rows);
            if (NARROW_FROM..=65_535).contains(&narrow_groups) {
                let pipeline = &pipes.conv_narrow[which][usize::from(fours)];
                let groups = (word(narrow_groups)?, 1, word(g.groups)?);
                return self.run(pipeline, &buffers, &params, groups);
            }
        }
        if fours
            && g.groups == 1
            && let Some(chunk) = split_chunk(g.m, g.n, g.k)
        {
            return self.gemm_split(g, params, chunk);
        }
        let pipeline = if fours {
            &pipes.conv4[self.precision]
        } else {
            &pipes.conv[self.precision]
        };
        let groups = (
            word(g.n.div_ceil(64))?,
            word(g.m.div_ceil(128))?,
            word(g.groups)?,
        );
        self.run(pipeline, &buffers, &params, groups)
    }

    /// [`Self::gemm`] with its steps cut into runs of `chunk`, each run's
    /// sums kept apart, then added up and finished.
    fn gemm_split(&mut self, g: &Gemm<'_>, params: [u32; 25], chunk: usize) -> Result<(), MlError> {
        let parts = g.k.div_ceil(chunk);
        let sums = self.output(Shape::rows(parts * g.m, g.n))?;
        let mut words = params.to_vec();
        words.push(word(chunk)?);
        let pipes = self.pipes();
        let nothing = self.gpu.nothing.clone();
        self.run(
            &pipes.conv4[self.precision],
            &[g.x, g.weight, &nothing, &nothing, sums.buffer()],
            &words,
            (
                word(g.n.div_ceil(64))?,
                word(g.m.div_ceil(128))?,
                word(parts)?,
            ),
        )?;
        let finish = [
            word(g.m)?,
            word(g.n)?,
            word(parts)?,
            word(g.first)?,
            word(g.out_c)?,
            g.flags | if g.residual.is_some() { 8 } else { 0 },
            g.act[0],
            g.act[1],
            g.act[2],
        ];
        self.run(
            &pipes.split,
            &[
                sums.buffer(),
                g.extra,
                g.residual.unwrap_or(&nothing),
                g.out,
            ],
            &finish,
            spread(g.m * g.n)?,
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
        let x = &self.mine(x)?;
        let weight = match weight {
            Some((w, b)) => Some((self.mine(w)?, self.mine(b)?)),
            None => None,
        };
        let weight = weight.as_ref().map(|(w, b)| (w, b));
        let s = x.shape;
        let out = self.output(s)?;
        if s.c == 0 {
            return Ok(out);
        }
        let rows = s.len()? / s.c;
        let nothing = self.gpu.nothing.clone();
        let (w, b) = weight.map_or((&nothing, &nothing), |(w, b)| (w.buffer(), b.buffer()));
        // Rows of up to 256 shared by a workgroup, at most four values to
        // an invocation; longer ones a workgroup each.
        let lanes: usize = match s.c {
            0..=64 => 16,
            65..=128 => 32,
            129..=256 => 64,
            _ => 0,
        };
        let params = [
            word(rows)?,
            word(s.c)?,
            mode,
            eps.to_bits(),
            word(lanes)?,
            u32::from(self.shared),
            0,
            0,
        ];
        let pipes = self.pipes();
        let (pipeline, groups) = match 256_usize.checked_div(lanes) {
            Some(per_group) => (&pipes.narrow, each(rows.div_ceil(per_group))?),
            None => (&pipes.rows, each(rows)?),
        };
        self.run(pipeline, &[x.buffer(), w, b, out.buffer()], &params, groups)?;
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
        let x = &self.mine(x)?;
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
        let pipes = self.pipes();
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

/// Below this many 128 by 64 tiles a convolution leaves most of a GPU
/// idle, and runs four rows a workgroup instead, when its sums are long
/// enough for the split to pay and its rows few: past 128 rows the tiles
/// win again. On the M5 Pro this took PP-HumanSeg's pass from 7.4 ms to
/// 6.5 ms.
const ROWS_BELOW: usize = 16;
const ROWS_FROM_K: usize = 64;
const ROWS_UP_TO: usize = 128;
/// A convolution with 32 outputs a group or fewer, in f32, runs a few rows
/// an invocation and every column when it has this many workgroups of 64
/// invocations: for at most eight columns two rows, sixteen two, 32 one.
/// More rows an invocation, more sums for each to hold, ran slower on the
/// M5 Pro: MODNet's 64 to 16 3x3 at 448x256 took 0.84 ms with two rows
/// and 1.8 with four; its 64 to 32 at 448x256 took 1.65 ms with one row,
/// 3.2 ms as 128 by 64 tiles.
const NARROW: [(usize, usize); 3] = [(8, 2), (16, 2), (32, 1)];
const NARROW_FROM: usize = 16;
/// Group norm over a map whose groups each hold this many values or more
/// (and with 256 channels or fewer) gathers its statistics in about
/// `GROUP_PARTS` parts an image, of at least `GROUP_PART_VALUES` values.
const GROUP_PARTS_FROM: usize = 8192;
const GROUP_PARTS: usize = 128;
const GROUP_PART_VALUES: usize = 4096;
/// Dispatches recorded between submissions: 6.5 ms to 5.9 ms for
/// PP-HumanSeg's pass of about 150.
const SUBMIT_EVERY: usize = 32;
/// Regions of this many pixels or more are averaged a workgroup each.
const WIDE_POOL: usize = 64;

fn taps(spec: ConvSpec) -> usize {
    spec.kernel.0 * spec.kernel.1
}

/// [`Backend::attention`] as a multiply, the extra maps added, a softmax
/// and a multiply: for heads of other widths.
fn attention_in_steps(
    b: &mut GpuGraph,
    q: &GpuTensor,
    k: &GpuTensor,
    v: &GpuTensor,
    extra: &[&GpuTensor],
) -> Result<GpuTensor, MlError> {
    // The scores are taken a share of the queries at a time where they
    // would pass what the GPU binds.
    let most = usize::try_from(b.gpu.limits.max_storage_buffer_binding_size)
        .map_err(|_| MlError::Shape)?
        / b.value_bytes();
    let rows = rows_within(q.shape, k.shape, most);
    let k = laid_out(b, k)?;
    in_row_parts(b, q, extra, rows, |b, q, extra| {
        let mut scores = b.matmul(q, &k, false)?;
        for map in extra {
            scores = b.binary(Binary::Add, &scores, map)?;
        }
        let shares = b.softmax(&scores)?;
        b.matmul(&shares, v, false)
    })
}

/// `k` with each batch turned, its width by its rows, for `q · kᵀ` to
/// read as it lies, once for every part of the queries: on the M5 Pro
/// 1167 queries by 28,736 keys of 256 (SAM 2's memories) took 5.3 ms so
/// against 6.4 reading `k` transposed, and Hiera's 4 heads of 2048 by
/// 4096 of 96 3.0 against 3.2.
fn laid_out(b: &mut GpuGraph, k: &GpuTensor) -> Result<GpuTensor, MlError> {
    let s = k.shape;
    b.permute(
        k,
        [s.n, s.h, s.w, s.c, 1, 1],
        [0, 1, 3, 2, 4, 5],
        Shape::new(s.n, s.h, s.c, s.w),
    )
}

/// [`Backend::attention`] as a multiply, the extra maps added, then each
/// row's largest score and sum, and the shares worked out as they are
/// multiplied by the values, in runs of keys added up after when the
/// rows and values alone would leave the GPU idle. The shares are never
/// written out. `None` where the sides do not suit: keys, a head's width
/// or the values' not in fours, more than 65,535 heads, or `k` and `v`
/// with different counts of images, heads or rows.
fn attention_in_passes(
    b: &mut GpuGraph,
    q: &GpuTensor,
    k: &GpuTensor,
    v: &GpuTensor,
    extra: &[&GpuTensor],
) -> Result<Option<GpuTensor>, MlError> {
    let (sq, sk) = (q.shape, k.shape);
    let fits = |s: Shape| (s.n == sq.n || s.n == 1) && (s.h == sq.h || s.h == 1);
    let sv = v.shape;
    let suits = sk.w.is_multiple_of(4)
        && sq.c.is_multiple_of(4)
        && sv.c.is_multiple_of(4)
        && sq.n * sq.h <= 65_535;
    if !suits || (sv.n, sv.h, sv.w) != (sk.n, sk.h, sk.w) || !fits(sk) {
        return Ok(None);
    }
    let most = usize::try_from(b.gpu.limits.max_storage_buffer_binding_size)
        .map_err(|_| MlError::Shape)?
        / b.value_bytes();
    let rows = rows_within(sq, sk, most);
    let k = laid_out(b, k)?;
    in_row_parts(b, q, extra, rows, |b, q, extra| {
        let mut scores = b.matmul(q, &k, false)?;
        for map in extra {
            scores = b.binary(Binary::Add, &scores, map)?;
        }
        passes_after(b, &scores, v)
    })
    .map(Some)
}

/// The shares of `scores` times `v`, for [`attention_in_passes`].
fn passes_after(b: &mut GpuGraph, scores: &GpuTensor, v: &GpuTensor) -> Result<GpuTensor, MlError> {
    let (ss, sv) = (scores.shape, v.shape);
    let (m, keys, d) = (ss.w, ss.c, sv.c);
    let batches = ss.n * ss.h;
    let out = b.output(Shape::new(ss.n, ss.h, m, d))?;
    if m * batches * d == 0 {
        return Ok(out);
    }
    let pipes = b.pipes();
    let rows = batches * m;
    let stats = b.alloc_f32(rows * 2)?;
    b.run(
        &pipes.attention_stats,
        &[scores.buffer(), &stats],
        &[word(rows)?, word(keys)?],
        each(rows)?,
    )?;
    // Runs of keys enough to give the GPU a few workgroups each.
    let tiles = m.div_ceil(128) * d.div_ceil(64) * batches;
    let parts = (4 * BUSY)
        .div_ceil(tiles)
        .min(keys / 256)
        .min(65_535 / batches.max(1))
        .max(1);
    let run = keys.div_ceil(parts).next_multiple_of(16);
    let parts = keys.div_ceil(run);
    let flags = u32::from(sv.n > 1) | u32::from(sv.h > 1) << 1;
    let target = if parts > 1 {
        b.output(Shape::new(1, 1, parts * batches * m, d))?
    } else {
        out.clone()
    };
    b.run(
        &pipes.attention_values,
        &[scores.buffer(), v.buffer(), &stats, target.buffer()],
        &[
            word(m)?,
            word(d)?,
            word(keys)?,
            word(run)?,
            word(parts)?,
            word(ss.h)?,
            flags,
            word(sv.h)?,
        ],
        (
            word(d.div_ceil(64))?,
            word(m.div_ceil(128))?,
            word(batches * parts)?,
        ),
    )?;
    if parts > 1 {
        let count = rows * d / 4;
        b.run(
            &pipes.attention_sum,
            &[target.buffer(), out.buffer()],
            &[word(count)?, word(m * d / 4)?, word(parts)?],
            spread(count)?,
        )?;
    }
    b.gpu.pool.give(stats);
    Ok(out)
}

/// The fewest keys [`attention_in_passes`] takes: on the M5 Pro, SAM 2's
/// memory attention (4096 queries, one head of 256) over 28,736 keys took
/// 29.5 ms in passes and 36.1 in steps, over 4096 keys 4.5 and 5.1, but
/// heads of 64 over 676 keys 0.47 and 0.42.
const PASSES_KEYS: usize = 1024;

/// Which of [`TILED`] runs attention of `queries` with heads `width` wide
/// and `extras` maps added, if one does: of those for the width, the one
/// taking the fewest rows that are still at least `queries`, or else the
/// one taking the most.
fn tiled_for(width: usize, queries: usize, extras: usize, mali: bool) -> Option<usize> {
    if extras > 0 {
        return None;
    }
    // A Mali GPU's own cut where it has one for the width.
    let mali = mali && TILED.iter().any(|tiled| tiled.mali && tiled.width == width);
    let fits = || {
        TILED
            .iter()
            .enumerate()
            .filter(move |(_, tiled)| tiled.width == width && tiled.mali == mali)
    };
    fits()
        .filter(|(_, tiled)| tiled.rows >= queries)
        .min_by_key(|(_, tiled)| tiled.rows)
        .or_else(|| fits().max_by_key(|(_, tiled)| tiled.rows))
        .map(|(at, _)| at)
}

/// [`Backend::attention`] by attention_tiled.wgsl, cut as `TILED[at]`.
fn attention_tiled(
    b: &mut GpuGraph,
    at: usize,
    q: &GpuTensor,
    k: &GpuTensor,
    v: &GpuTensor,
    merged: bool,
) -> Result<GpuTensor, MlError> {
    let tiled = TILED.get(at).ok_or(MlError::Shape)?;
    let (sq, sk) = (q.shape, k.shape);
    let fits = |s: Shape| (s.n == sq.n || s.n == 1) && (s.h == sq.h || s.h == 1);
    if sq.c != tiled.width || sk.c != sq.c || v.shape != sk || !fits(sk) || sk.w == 0 {
        return Err(MlError::Shape);
    }
    let out = if merged {
        b.output(Shape::new(sq.n, 1, sq.w, sq.h * sq.c))?
    } else {
        b.output(sq)?
    };
    let batches = sq.n * sq.h;
    if sq.w * batches == 0 {
        return Ok(out);
    }
    let flags = u32::from(sk.n > 1)
        | u32::from(sk.h > 1) << 1
        | u32::from(merged) << 2
        | u32::from(b.shared) << 3;
    let pipes = b.pipes();
    let pipeline = pipes.attention_tiled.get(at).ok_or(MlError::Shape)?;
    b.run(
        pipeline,
        &[q.buffer(), k.buffer(), v.buffer(), out.buffer()],
        &[
            word(sq.w)?,
            word(sk.w)?,
            word(sq.h)?,
            flags,
            word(sk.h)?,
            word(batches)?,
        ],
        (
            word(sq.w.div_ceil(tiled.rows))?,
            word(batches.min(65_535))?,
            word(batches.div_ceil(65_535))?,
        ),
    )?;
    Ok(out)
}

/// [`Backend::attention`] by attention.wgsl, for heads `ATTENTION_WIDTHS[width]`
/// wide.
fn attention_one_pass(
    b: &mut GpuGraph,
    width: usize,
    q: &GpuTensor,
    k: &GpuTensor,
    v: &GpuTensor,
    extra: &[&GpuTensor],
) -> Result<GpuTensor, MlError> {
    let (sq, sk) = (q.shape, k.shape);
    let (m, d, n) = (sq.w, sq.c, sk.w);
    let fits = |s: Shape| (s.n == sq.n || s.n == 1) && (s.h == sq.h || s.h == 1);
    if ATTENTION_WIDTHS.get(width) != Some(&d) || v.shape != sk || extra.len() > 2 {
        return Err(MlError::Shape);
    }
    if sk.c != d || !fits(sk) || n == 0 {
        return Err(MlError::Shape);
    }
    for map in extra {
        let s = map.shape;
        if s.w != m || s.c != n || !fits(s) {
            return Err(MlError::Shape);
        }
    }
    let out = b.output(sq)?;
    let batches = sq.n * sq.h;
    if m * batches == 0 {
        return Ok(out);
    }
    let has = |s: Shape| u32::from(s.n > 1) | u32::from(s.h > 1) << 1;
    let mut flags = has(sk) | word(extra.len())? << 6;
    let mut heads = [0; 2];
    for (i, map) in extra.iter().enumerate() {
        flags |= has(map.shape) << (2 + 2 * i);
        heads[i] = word(map.shape.h)?;
    }
    let e1 = extra.first().map_or(q.buffer(), |map| map.buffer());
    let e2 = extra.get(1).map_or(q.buffer(), |map| map.buffer());
    let pipes = b.pipes();
    b.run(
        &pipes.attention[width],
        &[q.buffer(), k.buffer(), v.buffer(), e1, e2, out.buffer()],
        &[
            word(m)?,
            word(n)?,
            word(sq.h)?,
            flags,
            word(sk.h)?,
            heads[0],
            heads[1],
            word(batches)?,
        ],
        (
            word(m.div_ceil(64 / ATTENTION_SPLITS))?,
            word(batches.min(65_535))?,
            word(batches.div_ceil(65_535))?,
        ),
    )?;
    Ok(out)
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
        let buffer = self.upload_map(values)?;
        Ok(self.wrap(buffer, shape))
    }

    fn read(&mut self, t: &GpuTensor) -> Result<Vec<f32>, MlError> {
        self.flush();
        if !t.half {
            return self.gpu.read(&t.view()).map_err(device);
        }
        let len = t.len();
        let bytes = self
            .gpu
            .read_bytes(t.buffer(), len.checked_mul(2).ok_or(MlError::Shape)?)
            .map_err(device)?;
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .take(len)
            .map(|pair| half::f16::from_le_bytes(*pair).to_f32())
            .collect())
    }

    fn set_full_precision(&mut self, full: bool) -> bool {
        let was = !self.half_store;
        self.half_store = self.half_maps && !full;
        was
    }

    fn reshape(&mut self, t: &GpuTensor, shape: Shape) -> Result<GpuTensor, MlError> {
        if shape.len()? != t.len() {
            return Err(MlError::Shape);
        }
        Ok(GpuTensor {
            slot: Arc::clone(&t.slot),
            shape,
            half: t.half,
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
        let x = &self.mine(x)?;
        let residual = residual.map(|r| self.mine(r)).transpose()?;
        let residual = residual.as_ref();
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
            ConvKind::Dense if thin(spec, out_shape.pixels()) => {
                let w = window.words()?;
                let params = [
                    word(out_shape.len()?)?,
                    w[0],
                    w[1],
                    word(spec.outputs)?,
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
                    conv.flags | if res.is_some() { 8 } else { 0 },
                    conv.act[0],
                    conv.act[1],
                    conv.act[2],
                    word(s.c)?,
                    0,
                ];
                let pipes = self.pipes();
                self.run(
                    &pipes.thin,
                    &[
                        x.buffer(),
                        &conv.weight,
                        &conv.extra,
                        res.unwrap_or(&nothing),
                        out.buffer(),
                    ],
                    &params,
                    spread(out_shape.len()?)?,
                )?;
            }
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
                let pipes = self.pipes();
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
                let pipes = self.pipes();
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
        let x = &self.mine(x)?;
        let offsets = &self.mine(offsets)?;
        let mask = &self.mine(mask)?;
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
        if s.c.is_multiple_of(4) {
            self.deform_fused(conv, window, [x, offsets, mask], &out)?;
            return Ok(out);
        }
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
            let pipes = self.pipes();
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
        let a = &self.mine(a)?;
        let b = &self.mine(b)?;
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
        let pipes = self.pipes();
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
        let x = &self.mine(x)?;
        if act == Act::Prelu {
            return Err(MlError::Shape);
        }
        let out = self.output(x.shape)?;
        let count = x.len();
        let [kind, a, b] = act_words(act);
        let pipes = self.pipes();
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
        let a = &self.mine(a)?;
        let b = &self.mine(b)?;
        let (sa, sb) = (a.shape, b.shape);
        let (m, k) = (sa.w, sa.c);
        let (kb, n) = if b_transposed {
            (sb.c, sb.w)
        } else {
            (sb.w, sb.c)
        };
        if k != kb {
            return Err(MlError::Shape);
        }
        // One `a` for each of `b`'s: one dispatch, `a` read again for each.
        if sa.n * sa.h == 1 && sb.n * sb.h > 1 {
            let batch = sb.n * sb.h;
            let out = self.output(Shape::new(sb.n, sb.h, m, n))?;
            if m * n * k == 0 {
                return Ok(out);
            }
            let (av, bv, cv) = (a.view(), b.view(), out.view());
            // The graph's own products, as below: maps stored in f16 are
            // not read as f32.
            let pipes = self.pipes();
            self.recording(|recorder| {
                recorder.product(
                    pipes.products.as_ref(),
                    Product { m, n, k, batch },
                    (
                        &av,
                        Strided {
                            offset: 0,
                            row: k,
                            batch: 0,
                        },
                    ),
                    (
                        &bv,
                        Strided {
                            offset: 0,
                            row: sb.c,
                            batch: sb.w * sb.c,
                        },
                    ),
                    b_transposed,
                    (
                        &cv,
                        Strided {
                            offset: 0,
                            row: n,
                            batch: m * n,
                        },
                    ),
                )
            })
            .map_err(device)?;
            return Ok(out);
        }
        if !(sb.n == sa.n || sb.n == 1) || !(sb.h == sa.h || sb.h == 1) {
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
        let pipes = self.pipes();
        self.recording(|recorder| {
            for (i, b_offset, batch, b_stride) in passes {
                recorder
                    .product(
                        pipes.products.as_ref(),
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

    fn attention(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        extra: &[&GpuTensor],
    ) -> Result<GpuTensor, MlError> {
        let (q, k, v) = (&self.mine(q)?, &self.mine(k)?, &self.mine(v)?);
        let extra = self.all_mine(extra)?;
        let extra = &extra.iter().collect::<Vec<_>>()[..];
        let (sq, sk, sv) = (q.shape, k.shape, v.shape);
        let (m, d, n) = (sq.w, sq.c, sk.w);
        if let Some(at) = tiled_for(d, m, extra.len(), gpu_is_mali(&self.gpu))
            && sk == sv
        {
            return attention_tiled(self, at, q, k, v, false);
        }
        let width = ATTENTION_WIDTHS.iter().position(|&w| w == d);
        // Where one pass measured quicker on the M5 Pro than steps: heads
        // of 64 over more keys took about as long either way, and Depth
        // Anything at 518 (1369 keys) 5% longer in one pass.
        let quicker = d <= 32 || sk.w <= 256;
        match (width, sk == sv, extra.len() <= 2, quicker) {
            (Some(width), true, true, true) => attention_one_pass(self, width, q, k, v, extra),
            // Passes cost more than they save over fewer keys.
            _ if n >= PASSES_KEYS => match attention_in_passes(self, q, k, v, extra)? {
                Some(out) => Ok(out),
                None => attention_in_steps(self, q, k, v, extra),
            },
            _ => attention_in_steps(self, q, k, v, extra),
        }
    }

    fn attention_merged(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        extra: &[&GpuTensor],
    ) -> Result<GpuTensor, MlError> {
        let (q, k, v) = (&self.mine(q)?, &self.mine(k)?, &self.mine(v)?);
        let extra = self.all_mine(extra)?;
        let extra = &extra.iter().collect::<Vec<_>>()[..];
        let (sq, sk) = (q.shape, k.shape);
        if let Some(at) = tiled_for(sq.c, sq.w, extra.len(), gpu_is_mali(&self.gpu))
            && sk == v.shape
        {
            return attention_tiled(self, at, q, k, v, true);
        }
        let mixed = self.attention(q, k, v, extra)?;
        self.permute(
            &mixed,
            [sq.n, sq.h, sq.w, sq.c, 1, 1],
            [0, 2, 1, 3, 4, 5],
            Shape::new(sq.n, 1, sq.w, sq.h * sq.c),
        )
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
        let x = &self.mine(x)?;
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
        let stats = self.alloc_f32(2 * s.n * groups)?;
        let pipes = self.pipes();
        if s.c <= 256 && plane * per >= GROUP_PARTS_FROM {
            // A workgroup a group would read the whole map alone: parts of
            // the map a workgroup each, every channel, then joined.
            let chunk = plane
                .div_ceil(GROUP_PARTS)
                .max(GROUP_PART_VALUES.div_ceil(s.c));
            let chunks = plane.div_ceil(chunk);
            let parts = self.alloc_f32(3 * s.n * groups * chunks)?;
            self.run(
                &pipes.group_parts,
                &[x.buffer(), &parts],
                &[
                    word(plane)?,
                    word(s.c)?,
                    word(groups)?,
                    word(per)?,
                    word(chunk)?,
                    word(chunks)?,
                ],
                (word(chunks)?, word(s.n)?, 1),
            )?;
            self.run(
                &pipes.group_merge,
                &[&parts, &stats],
                &[word(s.n * groups)?, word(chunks)?, eps.to_bits()],
                (word((s.n * groups).div_ceil(64))?, 1, 1),
            )?;
            self.gpu.pool.give(parts);
        } else {
            self.run(
                &pipes.group_stats,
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
        }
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
        let x = &self.mine(x)?;
        let s = x.shape;
        if h == 0 || w == 0 || s.h == 0 || s.w == 0 {
            return Err(MlError::Shape);
        }
        let shape = Shape::new(s.n, h, w, s.c);
        let out = self.output(shape)?;
        // Four channels an invocation when they come in fours.
        let four = s.c.is_multiple_of(4);
        let lanes = if four { 4 } else { 1 };
        let count = shape.len()? / lanes;
        let (kind, corners, a) = match mode {
            Resize::Nearest => (0, 0, 0.0),
            Resize::Bilinear { align_corners } => (1, u32::from(align_corners), 0.0),
            Resize::Bicubic { a } => (2, 0, a),
        };
        let params = [
            word(count)?,
            kind,
            corners,
            word(s.c / lanes)?,
            word(s.h)?,
            word(s.w)?,
            word(h)?,
            word(w)?,
            (s.h as f32 / h as f32).to_bits(),
            (s.w as f32 / w as f32).to_bits(),
            f32::to_bits(a),
        ];
        let pipes = self.pipes();
        let pipeline = if four { &pipes.resize4 } else { &pipes.resize };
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
        if shape.len()? != x.len() {
            return Err(MlError::Shape);
        }
        self.permuted(x, dims6, order, 0, shape)
    }

    fn permute_parts(
        &mut self,
        x: &GpuTensor,
        dims6: [usize; 6],
        order: [usize; 6],
        each: Shape,
        parts: usize,
    ) -> Result<Vec<GpuTensor>, MlError> {
        let len = each.len()?;
        if len.checked_mul(parts) != Some(x.len()) {
            return Err(MlError::Shape);
        }
        (0..parts)
            .map(|part| self.permuted(x, dims6, order, part * len, each))
            .collect()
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
        let parts = self.all_mine(parts)?;
        let c: usize = parts.iter().map(|p| p.shape.c).sum();
        let out = self.output(Shape::new(s.n, s.h, s.w, c))?;
        let mut at = 0;
        for part in &parts {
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
        let x = &self.mine(x)?;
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
        let x = &self.mine(x)?;
        let grid = &self.mine(grid)?;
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
        let pipes = self.pipes();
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
        let x = &self.mine(x)?;
        let cos = &self.mine(cos)?;
        let sin = &self.mine(sin)?;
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
        let pipes = self.pipes();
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
    /// A deformable convolution whose windows are read bilinearly as the
    /// multiply loads them; `x` has a whole number of fours of channels.
    fn deform_fused(
        &mut self,
        conv: &GpuConv,
        window: Window,
        [x, offsets, mask]: [&GpuTensor; 3],
        out: &GpuTensor,
    ) -> Result<(), MlError> {
        let spec = conv.spec;
        let m = out.shape.pixels();
        let n = spec.outputs;
        let w = window.words()?;
        let params = [
            word(m)?,
            word(n)?,
            word(taps(spec) * x.shape.c)?,
            w[0],
            w[1],
            word(x.shape.c)?,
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
            conv.flags,
            conv.act[0],
            conv.act[1],
            conv.act[2],
            word(spec.outputs)?,
        ];
        let groups = (word(n.div_ceil(64))?, word(m.div_ceil(128))?, 1);
        let pipes = self.pipes();
        let pipeline = &pipes.deform4[self.precision];
        self.run(
            pipeline,
            &[
                x.buffer(),
                &conv.weight,
                &conv.extra,
                offsets.buffer(),
                mask.buffer(),
                out.buffer(),
            ],
            &params,
            groups,
        )
    }

    fn pool(
        &mut self,
        x: &GpuTensor,
        shape: Shape,
        mode: u32,
        kernel: (usize, usize),
        stride: (usize, usize),
        pads: [usize; 4],
    ) -> Result<GpuTensor, MlError> {
        let x = &self.mine(x)?;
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
        let pipes = self.pipes();
        let region = s.h.div_ceil(shape.h.max(1)) * s.w.div_ceil(shape.w.max(1));
        if mode == 0 && region >= WIDE_POOL && shape.pixels() <= 65_535 {
            // A workgroup for each output pixel's sixteen channels.
            let groups = (word(s.c.div_ceil(16))?, word(shape.pixels())?, 1);
            self.run(
                &pipes.pool_mean,
                &[x.buffer(), out.buffer()],
                &params,
                groups,
            )?;
            return Ok(out);
        }
        self.run(
            &pipes.pool,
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
        let pipes = self.pipes();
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
        let ones = self.wrap(self.upload_map(&vec![1.0; slices])?, Shape::rows(1, slices));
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
        let pipes = self.pipes();
        let products = pipes.products.as_ref();
        self.recording(|recorder| {
            recorder.product(
                products,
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
            recorder.product(
                products,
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

/// How many runs to cut a product's `k` into, if any: when its output is
/// so few tiles (of 64 columns by 64 rows, or by 128 when there are more
/// than 64) that most of the GPU would wait while each tile's workgroup
/// went down all of `k`. Each run is at least 128 long and they divide
/// `k` evenly.
fn slices_of(m: usize, n: usize, k: usize) -> Option<usize> {
    let rows = if m > 64 { 128 } else { 64 };
    let tiles = m.div_ceil(rows) * n.div_ceil(64);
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
