//! A backend that times each operation of another, for the models' GPU
//! profiles: where a run's time goes.

use std::time::Instant;

use cutlass_ml::MlError;
use cutlass_ml::graph::{Act, Backend, Binary, ConvSpec, Fill, Post, Resize, Shape};

/// A backend that waits for each operation and adds its time to its
/// kind's, to find where a run goes; or, with `double`, runs one kind of
/// operation twice without waiting, so a whole run's extra time is that
/// kind's share (`DOUBLED=1`), free of the waits' own cost.
pub(crate) struct Timed<'a, B: Backend> {
    pub(crate) b: &'a mut B,
    pub(crate) sync: B::Tensor,
    pub(crate) spent: std::collections::BTreeMap<String, (u32, std::time::Duration)>,
    /// Unsynced, running each operation whose kind starts with this twice.
    pub(crate) double: Option<&'static str>,
}

impl<B: Backend> Timed<'_, B> {
    fn time<T>(&mut self, kind: String, op: impl Fn(&mut B) -> T) -> T {
        if let Some(double) = self.double {
            if kind.starts_with(double) {
                let _ = op(self.b);
            }
            return op(self.b);
        }
        let started = Instant::now();
        let out = op(self.b);
        // Only waits: a failed read shows in the operation itself.
        let _ = self.b.read(&self.sync);
        let entry = self.spent.entry(kind).or_default();
        entry.0 += 1;
        entry.1 += started.elapsed();
        out
    }
}

impl<B: Backend> Backend for Timed<'_, B> {
    type Tensor = B::Tensor;
    type Conv = (B::Conv, ConvSpec);

    fn shape(&self, t: &Self::Tensor) -> Shape {
        self.b.shape(t)
    }
    fn tensor(&mut self, values: &[f32], shape: Shape) -> Result<Self::Tensor, MlError> {
        self.time("tensor".into(), |b| b.tensor(values, shape))
    }
    fn read(&mut self, t: &Self::Tensor) -> Result<Vec<f32>, MlError> {
        self.time("read".into(), |b| b.read(t))
    }
    fn reshape(&mut self, t: &Self::Tensor, shape: Shape) -> Result<Self::Tensor, MlError> {
        self.b.reshape(t, shape)
    }
    fn set_full_precision(&mut self, full: bool) -> bool {
        self.b.set_full_precision(full)
    }
    fn conv_weights(
        &mut self,
        spec: ConvSpec,
        weight: &[f32],
        bias: Option<&[f32]>,
        post: Post,
    ) -> Result<Self::Conv, MlError> {
        Ok((self.b.conv_weights(spec, weight, bias, post)?, spec))
    }
    fn conv(
        &mut self,
        conv: &Self::Conv,
        x: &Self::Tensor,
        residual: Option<&Self::Tensor>,
    ) -> Result<Self::Tensor, MlError> {
        let s = self.b.shape(x);
        let c = conv.1;
        let kind = format!(
            "conv {}x{} {}->{} at {}x{}",
            c.kernel.0, c.kernel.1, c.inputs, c.outputs, s.h, s.w
        );
        self.time(kind, |b| b.conv(&conv.0, x, residual))
    }
    fn deform(
        &mut self,
        conv: &Self::Conv,
        x: &Self::Tensor,
        offsets: &Self::Tensor,
        mask: &Self::Tensor,
    ) -> Result<Self::Tensor, MlError> {
        let s = self.b.shape(x);
        let kind = format!(
            "deform {}x{} at {}x{}",
            conv.1.kernel.0, conv.1.kernel.1, s.h, s.w
        );
        self.time(kind, |b| b.deform(&conv.0, x, offsets, mask))
    }
    fn binary(
        &mut self,
        op: Binary,
        a: &Self::Tensor,
        c: &Self::Tensor,
    ) -> Result<Self::Tensor, MlError> {
        let s = self.b.shape(a);
        self.time(format!("binary {op:?} {s:?}"), |b| b.binary(op, a, c))
    }
    fn unary(&mut self, act: Act, x: &Self::Tensor) -> Result<Self::Tensor, MlError> {
        self.time("unary".into(), |b| b.unary(act, x))
    }
    fn matmul(
        &mut self,
        a: &Self::Tensor,
        c: &Self::Tensor,
        t: bool,
    ) -> Result<Self::Tensor, MlError> {
        let s = self.b.shape(a);
        self.time(format!("matmul {t} {s:?}"), |b| b.matmul(a, c, t))
    }
    fn softmax(&mut self, x: &Self::Tensor) -> Result<Self::Tensor, MlError> {
        let s = self.b.shape(x);
        self.time(format!("softmax {s:?}"), |b| b.softmax(x))
    }
    fn attention(
        &mut self,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        extra: &[&Self::Tensor],
    ) -> Result<Self::Tensor, MlError> {
        let s = self.b.shape(q);
        self.time(format!("attention {s:?}"), |b| b.attention(q, k, v, extra))
    }
    fn layer_norm(
        &mut self,
        x: &Self::Tensor,
        w: &Self::Tensor,
        bias: &Self::Tensor,
        eps: f32,
    ) -> Result<Self::Tensor, MlError> {
        self.time("layer norm".into(), |b| b.layer_norm(x, w, bias, eps))
    }
    fn l2_normalize(&mut self, x: &Self::Tensor, eps: f32) -> Result<Self::Tensor, MlError> {
        self.time("l2".into(), |b| b.l2_normalize(x, eps))
    }
    fn group_norm(
        &mut self,
        x: &Self::Tensor,
        groups: usize,
        eps: f32,
    ) -> Result<Self::Tensor, MlError> {
        self.time("group norm".into(), |b| b.group_norm(x, groups, eps))
    }
    fn mean_pool(&mut self, x: &Self::Tensor, h: usize, w: usize) -> Result<Self::Tensor, MlError> {
        self.time("mean pool".into(), |b| b.mean_pool(x, h, w))
    }
    fn max_pool(
        &mut self,
        x: &Self::Tensor,
        k: (usize, usize),
        s: (usize, usize),
        p: [usize; 4],
    ) -> Result<Self::Tensor, MlError> {
        self.time("max pool".into(), |b| b.max_pool(x, k, s, p))
    }
    fn resize(
        &mut self,
        x: &Self::Tensor,
        h: usize,
        w: usize,
        mode: Resize,
    ) -> Result<Self::Tensor, MlError> {
        self.time("resize".into(), |b| b.resize(x, h, w, mode))
    }
    fn permute(
        &mut self,
        x: &Self::Tensor,
        dims: [usize; 6],
        order: [usize; 6],
        shape: Shape,
    ) -> Result<Self::Tensor, MlError> {
        self.time("permute".into(), |b| b.permute(x, dims, order, shape))
    }
    fn attention_merged(
        &mut self,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        extra: &[&Self::Tensor],
    ) -> Result<Self::Tensor, MlError> {
        let shape = self.b.shape(q);
        self.time(format!("attention {shape:?}"), |b| {
            b.attention_merged(q, k, v, extra)
        })
    }
    fn permute_parts(
        &mut self,
        x: &Self::Tensor,
        dims: [usize; 6],
        order: [usize; 6],
        each: Shape,
        parts: usize,
    ) -> Result<Vec<Self::Tensor>, MlError> {
        self.time("permute parts".into(), |b| {
            b.permute_parts(x, dims, order, each, parts)
        })
    }
    fn concat(&mut self, parts: &[&Self::Tensor]) -> Result<Self::Tensor, MlError> {
        self.time("concat".into(), |b| b.concat(parts))
    }
    fn channels(
        &mut self,
        x: &Self::Tensor,
        first: usize,
        count: usize,
    ) -> Result<Self::Tensor, MlError> {
        self.time("channels".into(), |b| b.channels(x, first, count))
    }
    fn pad(
        &mut self,
        x: &Self::Tensor,
        pads: [usize; 4],
        fill: Fill,
    ) -> Result<Self::Tensor, MlError> {
        self.time("pad".into(), |b| b.pad(x, pads, fill))
    }
    fn crop(
        &mut self,
        x: &Self::Tensor,
        top: usize,
        left: usize,
        h: usize,
        w: usize,
    ) -> Result<Self::Tensor, MlError> {
        self.time("crop".into(), |b| b.crop(x, top, left, h, w))
    }
    fn roll(
        &mut self,
        x: &Self::Tensor,
        down: isize,
        across: isize,
    ) -> Result<Self::Tensor, MlError> {
        self.time("roll".into(), |b| b.roll(x, down, across))
    }
    fn grid_sample(
        &mut self,
        x: &Self::Tensor,
        grid: &Self::Tensor,
        align: bool,
        outside: cutlass_ml::graph::Outside,
    ) -> Result<Self::Tensor, MlError> {
        self.time("grid".into(), |b| b.grid_sample(x, grid, align, outside))
    }
    fn rotary(
        &mut self,
        x: &Self::Tensor,
        cos: &Self::Tensor,
        sin: &Self::Tensor,
    ) -> Result<Self::Tensor, MlError> {
        self.time("rotary".into(), |b| b.rotary(x, cos, sin))
    }
}
