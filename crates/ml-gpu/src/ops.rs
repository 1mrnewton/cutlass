//! The operations a [`Recorder`] records.

use crate::shaders::Products;
use crate::{GpuError, Linear, Recorder, Tensor};

/// What a linear layer does with its answer before it is stored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Epilogue {
    /// Stored as it is.
    Store,
    /// SiLU, then stored.
    Silu,
    /// ReLU, then stored.
    Relu,
    /// GELU in its exact form (erf), then stored.
    Gelu,
    /// Times the factor, added to what the output holds: a residual.
    Add(f32),
}

/// A matrix inside a tensor: where it starts, how far apart its rows
/// are, and how far apart one batch's matrix is from the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Strided {
    pub offset: usize,
    pub row: usize,
    pub batch: usize,
}

/// The sizes of a batch of products: `batch` times, `m` rows by `n`
/// columns, summed over `k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Product {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub batch: usize,
}

fn word(value: usize) -> Result<u32, GpuError> {
    u32::try_from(value).map_err(|_| GpuError::Shape)
}

/// Whether a matrix of `rows` by `columns` read through `at`, `batch`
/// times, stays inside `len` values.
fn inside(at: Strided, rows: usize, columns: usize, batch: usize, len: usize) -> bool {
    if rows == 0 || columns == 0 || batch == 0 {
        return true;
    }
    let last = (|| {
        at.offset
            .checked_add((batch - 1).checked_mul(at.batch)?)?
            .checked_add((rows - 1).checked_mul(at.row)?)?
            .checked_add(columns - 1)
    })();
    last.is_some_and(|last| last < len)
}

/// Workgroups of 256 for `count` invocations, along two sides when one
/// side would be past the limit. The shaders read the index back as
/// `x + y * 65535 * 256`.
fn spread(count: usize) -> Result<(u32, u32, u32), GpuError> {
    let groups = count.div_ceil(256);
    let wide = groups.min(65_535);
    let tall = groups.div_ceil(65_535).max(1);
    Ok((word(wide)?, word(tall)?, 1))
}

impl Recorder<'_> {
    pub(crate) fn dispatch(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        buffers: &[&wgpu::Buffer],
        params: &[u32],
        groups: (u32, u32, u32),
    ) {
        let uniform = self.gpu.uniform(params);
        let layout = pipeline.get_bind_group_layout(0);
        let mut entries: Vec<wgpu::BindGroupEntry<'_>> = buffers
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: buffers.len() as u32,
            resource: uniform.as_entire_binding(),
        });
        let group = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &entries,
            });
        let encoder = &mut self.encoder;
        let pass = self.pass.get_or_insert_with(|| {
            Box::new(
                encoder
                    .begin_compute_pass(&wgpu::ComputePassDescriptor::default())
                    .forget_lifetime(),
            )
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups.0, groups.1, groups.2);
    }

    /// `out = input · Wᵀ + b` over `rows` rows, then `epilogue`. `input`
    /// is `rows` rows of the layer's inputs padded to a multiple of 16
    /// (see [`Linear::padded_inputs`]); `out` is `rows` rows of its outputs.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when a tensor is not that size.
    pub fn linear(
        &mut self,
        input: &Tensor,
        rows: usize,
        layer: &Linear,
        out: &Tensor,
        epilogue: Epilogue,
    ) -> Result<(), GpuError> {
        if rows.checked_mul(layer.padded) != Some(input.len)
            || rows.checked_mul(layer.outputs) != Some(out.len)
        {
            return Err(GpuError::Shape);
        }
        if rows == 0 || layer.outputs == 0 {
            return Ok(());
        }
        let (act, alpha, add) = match epilogue {
            Epilogue::Store => (0, 1.0f32, 0),
            Epilogue::Silu => (1, 1.0, 0),
            Epilogue::Relu => (2, 1.0, 0),
            Epilogue::Gelu => (3, 1.0, 0),
            Epilogue::Add(alpha) => (0, alpha, 1),
        };
        let params = [
            word(rows)?,
            word(layer.outputs)?,
            word(layer.padded)?,
            act,
            alpha.to_bits(),
            add,
            0,
            0,
        ];
        let groups = (
            self.gpu.groups(layer.outputs.div_ceil(128))?,
            self.gpu.groups(rows.div_ceil(128))?,
            1,
        );
        let pipeline = &self.gpu.pipelines.linear;
        self.dispatch(
            pipeline,
            &[
                &input.buffer,
                &layer.weight,
                &layer.scale,
                &layer.bias,
                &out.buffer,
            ],
            &params,
            groups,
        );
        Ok(())
    }
}

impl Recorder<'_> {
    /// `c = a · b` (or `a · bᵀ`) for each matrix of the batch, each read
    /// through its [`Strided`] place in its tensor.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when a matrix runs past its tensor, or `c`
    /// shares a tensor with `a` or `b`.
    pub fn matmul(
        &mut self,
        size: Product,
        a: (&Tensor, Strided),
        b: (&Tensor, Strided),
        b_transposed: bool,
        c: (&Tensor, Strided),
    ) -> Result<(), GpuError> {
        self.product(None, size, a, b, b_transposed, c)
    }

    /// [`Self::matmul`] by `products`, or by the GPU's own for maps
    /// stored in f32.
    pub(crate) fn product(
        &mut self,
        products: Option<&Products>,
        size: Product,
        a: (&Tensor, Strided),
        b: (&Tensor, Strided),
        b_transposed: bool,
        c: (&Tensor, Strided),
    ) -> Result<(), GpuError> {
        let (b_rows, b_columns) = if b_transposed {
            (size.n, size.k)
        } else {
            (size.k, size.n)
        };
        if !inside(a.1, size.m, size.k, size.batch, a.0.len)
            || !inside(b.1, b_rows, b_columns, size.batch, b.0.len)
            || !inside(c.1, size.m, size.n, size.batch, c.0.len)
        {
            return Err(GpuError::Shape);
        }
        if size.m == 0 || size.n == 0 || size.batch == 0 {
            return Ok(());
        }
        let params = [
            word(size.m)?,
            word(size.n)?,
            word(size.k)?,
            u32::from(b_transposed),
            word(a.1.offset)?,
            word(a.1.row)?,
            word(a.1.batch)?,
            word(b.1.offset)?,
            word(b.1.row)?,
            word(b.1.batch)?,
            word(c.1.offset)?,
            word(c.1.row)?,
            word(c.1.batch)?,
            0,
            0,
            0,
        ];
        // Four steps a load when every row of a (and, transposed, of b)
        // starts on a whole four, in 128 rows a workgroup when there are
        // more than 64.
        let whole = |at: Strided| {
            [at.offset, at.row, at.batch]
                .iter()
                .all(|v| v.is_multiple_of(4))
        };
        let fours =
            size.m > 64 && size.k.is_multiple_of(4) && whole(a.1) && (!b_transposed || whole(b.1));
        let products = products.unwrap_or(&self.gpu.pipelines.products);
        // On a Mali GPU, four steps and four columns a load where every row
        // starts on a whole four: the beat model's attention products over
        // 1500 frames took 11.0 and 5.6 ms on a Pixel 6 Pro this way,
        // where matmul4.wgsl took 23.5 and 36.
        if self.gpu.mali.load(std::sync::atomic::Ordering::Relaxed)
            && size.k.is_multiple_of(4)
            && size.n.is_multiple_of(4)
            && whole(a.1)
            && whole(b.1)
            && whole(c.1)
        {
            let groups = (
                self.gpu.groups(size.n.div_ceil(4 * 16))?,
                self.gpu.groups(size.m.div_ceil(4 * 16))?,
                self.gpu.groups(size.batch)?,
            );
            self.dispatch(
                &products.mali,
                &[&a.0.buffer, &b.0.buffer, &c.0.buffer],
                &params,
                groups,
            );
            return Ok(());
        }
        let (rows, pipeline) = if fours {
            (128, &products.matmul4[usize::from(b_transposed)])
        } else {
            (64, &products.matmul)
        };
        let groups = (
            self.gpu.groups(size.n.div_ceil(64))?,
            self.gpu.groups(size.m.div_ceil(rows))?,
            self.gpu.groups(size.batch)?,
        );
        self.dispatch(
            pipeline,
            &[&a.0.buffer, &b.0.buffer, &c.0.buffer],
            &params,
            groups,
        );
        Ok(())
    }

    /// Layer norm over each row of `weight`'s width. Rows of `input` and
    /// `out` are `stride` apart; `out`'s padding past the width is left
    /// as it is.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when the sizes do not agree or the width is
    /// past 4096.
    pub fn layer_norm(
        &mut self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        out: &Tensor,
        stride: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let width = weight.len;
        if bias.len != width
            || width > 4096
            || width > stride
            || stride == 0
            || !input.len.is_multiple_of(stride)
            || out.len != input.len
        {
            return Err(GpuError::Shape);
        }
        let rows = input.len / stride;
        if rows == 0 || width == 0 {
            return Ok(());
        }
        let params = [word(width)?, word(stride)?, eps.to_bits(), 0];
        let groups = (self.gpu.groups(rows)?, 1, 1);
        let pipeline = &self.gpu.pipelines.norm;
        self.dispatch(
            pipeline,
            &[&input.buffer, &weight.buffer, &bias.buffer, &out.buffer],
            &params,
            groups,
        );
        Ok(())
    }

    /// The queries, `time` rows of `bias_u`'s width, with each bias row
    /// added: into `u` and into `v`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when the sizes do not agree.
    pub fn biased(
        &mut self,
        query: &Tensor,
        bias_u: &Tensor,
        bias_v: &Tensor,
        u: &Tensor,
        v: &Tensor,
    ) -> Result<(), GpuError> {
        let width = bias_u.len;
        if width == 0
            || bias_v.len != width
            || !query.len.is_multiple_of(width)
            || u.len != query.len
            || v.len != query.len
        {
            return Err(GpuError::Shape);
        }
        let params = [word(query.len / width)?, word(width)?, 0, 0];
        let pipeline = &self.gpu.pipelines.biased;
        self.dispatch(
            pipeline,
            &[
                &query.buffer,
                &bias_u.buffer,
                &bias_v.buffer,
                &u.buffer,
                &v.buffer,
            ],
            &params,
            spread(query.len)?,
        );
        Ok(())
    }

    /// Relative-position scores into weights: `scores` holds `heads`
    /// squares of `time`, `placed` the same heads' `time` rows of
    /// `2 * time - 1` distances. Each score gains its distance's value,
    /// is scaled, and each row becomes a softmax.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when the sizes do not agree.
    pub fn relative_softmax(
        &mut self,
        scores: &Tensor,
        placed: &Tensor,
        heads: usize,
        time: usize,
        scale: f32,
    ) -> Result<(), GpuError> {
        let span = (2 * time).saturating_sub(1);
        if heads.checked_mul(time * time) != Some(scores.len)
            || heads.checked_mul(time * span) != Some(placed.len)
        {
            return Err(GpuError::Shape);
        }
        if heads == 0 || time == 0 {
            return Ok(());
        }
        let params = [word(time)?, word(span)?, scale.to_bits(), 0];
        let groups = (self.gpu.groups(time)?, self.gpu.groups(heads)?, 1);
        let pipeline = &self.gpu.pipelines.softmax;
        self.dispatch(pipeline, &[&scores.buffer, &placed.buffer], &params, groups);
        Ok(())
    }

    /// Scores into weights: `scores` holds `heads` squares of `time`;
    /// each score is scaled and each row becomes a softmax.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when the sizes do not agree.
    pub fn softmax(
        &mut self,
        scores: &Tensor,
        heads: usize,
        time: usize,
        scale: f32,
    ) -> Result<(), GpuError> {
        if heads.checked_mul(time * time) != Some(scores.len) {
            return Err(GpuError::Shape);
        }
        if heads == 0 || time == 0 {
            return Ok(());
        }
        // A span of zero: no distances are read.
        let params = [word(time)?, 0, scale.to_bits(), 0];
        let groups = (self.gpu.groups(time)?, self.gpu.groups(heads)?, 1);
        let pipeline = &self.gpu.pipelines.softmax;
        self.dispatch(
            pipeline,
            &[&scores.buffer, &self.gpu.nothing],
            &params,
            groups,
        );
        Ok(())
    }

    /// Each row of `2 * width` in `input` becomes its first half times
    /// the sigmoid of its second, in `out`.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when the sizes do not agree.
    pub fn gate(&mut self, input: &Tensor, out: &Tensor, width: usize) -> Result<(), GpuError> {
        if width == 0 || !out.len.is_multiple_of(width) || input.len != out.len * 2 {
            return Err(GpuError::Shape);
        }
        let params = [word(out.len / width)?, word(width)?, 0, 0];
        let pipeline = &self.gpu.pipelines.gate;
        self.dispatch(
            pipeline,
            &[&input.buffer, &out.buffer],
            &params,
            spread(out.len)?,
        );
        Ok(())
    }

    /// A depthwise convolution along time over rows of `bias`'s width,
    /// `taps` holding each step's weights for every channel, then a
    /// scale and a shift per channel, then SiLU.
    ///
    /// # Errors
    ///
    /// [`GpuError::Shape`] when the sizes do not agree.
    pub fn depthwise(
        &mut self,
        input: &Tensor,
        taps: &Tensor,
        bias: &Tensor,
        scale: &Tensor,
        shift: &Tensor,
        out: &Tensor,
    ) -> Result<(), GpuError> {
        let width = bias.len;
        if width == 0
            || scale.len != width
            || shift.len != width
            || !taps.len.is_multiple_of(width)
            || !input.len.is_multiple_of(width)
            || out.len != input.len
        {
            return Err(GpuError::Shape);
        }
        let params = [
            word(input.len / width)?,
            word(width)?,
            word(taps.len / width)?,
            0,
        ];
        let pipeline = &self.gpu.pipelines.depthwise;
        self.dispatch(
            pipeline,
            &[
                &input.buffer,
                &taps.buffer,
                &bias.buffer,
                &scale.buffer,
                &shift.buffer,
                &out.buffer,
            ],
            &params,
            spread(input.len)?,
        );
        Ok(())
    }
}

impl Linear {
    /// The width an input row must have on the GPU: the layer's inputs
    /// rounded up to the multiply's step, the rest zeros.
    #[must_use]
    pub fn padded_inputs(&self) -> usize {
        self.padded
    }
}
