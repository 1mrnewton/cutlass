//! What a vision model is written against, once, to run on the CPU or the
//! GPU: a [`Backend`] holds feature maps ([`Backend::Tensor`]) and the
//! prepared weights of convolutions ([`Backend::Conv`]), and does the
//! operations the models need on them.
//!
//! A map is four sides, [`Shape`]: batch, height, width and channels, kept
//! channels last, so a pixel's channels sit side by side. A sequence of
//! tokens is a map one pixel tall, and attention's heads are its batch. A
//! matrix product works on the last two sides of each of the first two.
//!
//! [`Cpu`] is this crate's backend, on rayon's threads; it is also the
//! reference the GPU's is held to. A weight is given as PyTorch and ONNX
//! store it, and each backend packs it its own way.

mod cpu;
#[cfg(test)]
mod tests;

pub use cpu::{Cpu, CpuConv, CpuTensor, spread};

use crate::MlError;

/// A feature map's four sides: batch, height, width and channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Shape {
    pub n: usize,
    pub h: usize,
    pub w: usize,
    pub c: usize,
}

impl Shape {
    #[must_use]
    pub const fn new(n: usize, h: usize, w: usize, c: usize) -> Self {
        Self { n, h, w, c }
    }

    /// One image of `h` by `w` with `c` channels.
    #[must_use]
    pub const fn image(h: usize, w: usize, c: usize) -> Self {
        Self::new(1, h, w, c)
    }

    /// `rows` rows of `width`: a matrix, or tokens.
    #[must_use]
    pub const fn rows(rows: usize, width: usize) -> Self {
        Self::new(1, 1, rows, width)
    }

    /// Its count of values, or [`MlError::Shape`] past `usize`.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when it does not fit.
    pub fn len(self) -> Result<usize, MlError> {
        self.n
            .checked_mul(self.h)
            .and_then(|v| v.checked_mul(self.w))
            .and_then(|v| v.checked_mul(self.c))
            .ok_or(MlError::Shape)
    }

    /// Whether it holds no values.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.n == 0 || self.h == 0 || self.w == 0 || self.c == 0
    }

    /// Its pixels: batch times height times width.
    #[must_use]
    pub const fn pixels(self) -> usize {
        self.n * self.h * self.w
    }

    pub(crate) const fn dims(self) -> [usize; 4] {
        [self.n, self.h, self.w, self.c]
    }
}

/// What is done to each value after a convolution, or by
/// [`Backend::unary`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Act {
    #[default]
    None,
    Relu,
    /// Held between the two: `Clip(0, 6)` is ReLU6.
    Clip(f32, f32),
    /// `x` above zero, `slope * x` below.
    Leaky(f32),
    /// A slope per channel, given in [`Post::slopes`]; only after a
    /// convolution.
    Prelu,
    /// The exact GELU, with erf.
    Gelu,
    Sigmoid,
    Silu,
    Tanh,
    /// `x * clip(x + 3, 0, 6) / 6`.
    HardSwish,
    /// `clip(slope * x + offset, 0, 1)`: PyTorch's is 1/6 and 0.5,
    /// Paddle's 0.2 and 0.5.
    HardSigmoid(f32, f32),
    /// `scale * x + shift`.
    Affine(f32, f32),
}

impl Act {
    /// `self` applied to `x`, with `slope` the channel's PReLU slope.
    #[must_use]
    pub fn apply(self, x: f32, slope: f32) -> f32 {
        match self {
            Self::None => x,
            Self::Relu => x.max(0.0),
            Self::Clip(low, high) => x.max(low).min(high),
            Self::Leaky(s) => {
                if x < 0.0 {
                    x * s
                } else {
                    x
                }
            }
            Self::Prelu => {
                if x < 0.0 {
                    x * slope
                } else {
                    x
                }
            }
            Self::Gelu => 0.5 * x * (1.0 + crate::erf(x * std::f32::consts::FRAC_1_SQRT_2)),
            Self::Sigmoid => crate::sigmoid(x),
            Self::Silu => x * crate::sigmoid(x),
            Self::Tanh => x.tanh(),
            Self::HardSwish => x * (x + 3.0).clamp(0.0, 6.0) / 6.0,
            Self::HardSigmoid(slope, offset) => slope.mul_add(x, offset).clamp(0.0, 1.0),
            Self::Affine(scale, shift) => scale.mul_add(x, shift),
        }
    }
}

/// What a convolution does after its sum and bias: times [`Post::scale`]
/// (a value per channel), plus the residual given to [`Backend::conv`],
/// then [`Post::act`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Post {
    pub act: Act,
    /// The PReLU slope of each output channel, for [`Act::Prelu`].
    pub slopes: Option<Vec<f32>>,
    /// A factor for each output channel.
    pub scale: Option<Vec<f32>>,
}

impl Post {
    /// Only `act`.
    #[must_use]
    pub fn act(act: Act) -> Self {
        Self {
            act,
            ..Self::default()
        }
    }
}

/// A convolution's shape. A weight is stored as PyTorch stores it:
/// `outputs * (inputs / groups) * height * width`, or for a transposed one
/// `inputs * (outputs / groups) * height * width`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvSpec {
    pub inputs: usize,
    pub outputs: usize,
    /// The window's height and width.
    pub kernel: (usize, usize),
    /// Steps down and across.
    pub stride: (usize, usize),
    /// Zeros at the top, left, bottom and right (for a transposed one,
    /// what is cut from the output there, as PyTorch's `padding`).
    pub pads: [usize; 4],
    pub dilation: (usize, usize),
    pub groups: usize,
    pub transposed: bool,
}

impl ConvSpec {
    /// A square `side` window stepping by `stride` with `pad` on every
    /// side, one group.
    #[must_use]
    pub const fn square(
        inputs: usize,
        outputs: usize,
        side: usize,
        stride: usize,
        pad: usize,
    ) -> Self {
        Self {
            inputs,
            outputs,
            kernel: (side, side),
            stride: (stride, stride),
            pads: [pad; 4],
            dilation: (1, 1),
            groups: 1,
            transposed: false,
        }
    }

    /// The same with `groups`.
    #[must_use]
    pub const fn grouped(self, groups: usize) -> Self {
        Self { groups, ..self }
    }

    /// A transposed convolution of a square `side` window.
    #[must_use]
    pub const fn transposed(
        inputs: usize,
        outputs: usize,
        side: usize,
        stride: usize,
        pad: usize,
    ) -> Self {
        Self {
            transposed: true,
            ..Self::square(inputs, outputs, side, stride, pad)
        }
    }

    /// The weight's count of values.
    #[must_use]
    pub const fn weights(self) -> usize {
        let groups = if self.groups == 0 { 1 } else { self.groups };
        self.inputs / groups * self.outputs * self.kernel.0 * self.kernel.1
    }

    /// The output's height and width for an input of `h` by `w`.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when the window does not fit or a step is 0.
    pub fn output(self, h: usize, w: usize) -> Result<(usize, usize), MlError> {
        let [top, left, bottom, right] = self.pads;
        let (kh, kw) = self.kernel;
        let (sh, sw) = self.stride;
        let (dh, dw) = self.dilation;
        if sh == 0 || sw == 0 || dh == 0 || dw == 0 || kh == 0 || kw == 0 {
            return Err(MlError::Shape);
        }
        if self.transposed {
            let side = |input: usize, stride: usize, before: usize, after: usize, reach: usize| {
                (input.checked_sub(1)?)
                    .checked_mul(stride)?
                    .checked_add(reach)?
                    .checked_sub(before + after)
            };
            return Ok((
                side(h, sh, top, bottom, dh * (kh - 1) + 1).ok_or(MlError::Shape)?,
                side(w, sw, left, right, dw * (kw - 1) + 1).ok_or(MlError::Shape)?,
            ));
        }
        let side = |input: usize, stride: usize, before: usize, after: usize, reach: usize| {
            (input + before + after)
                .checked_sub(reach)
                .map(|room| room / stride + 1)
        };
        Ok((
            side(h, sh, top, bottom, dh * (kh - 1) + 1).ok_or(MlError::Shape)?,
            side(w, sw, left, right, dw * (kw - 1) + 1).ok_or(MlError::Shape)?,
        ))
    }

    /// Whether the groups, weight and channels agree.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when they do not.
    pub fn check(self, weight: &[f32], bias: Option<&[f32]>, post: &Post) -> Result<(), MlError> {
        let groups = self.groups;
        let fine = groups > 0
            && self.inputs.is_multiple_of(groups)
            && self.outputs.is_multiple_of(groups)
            && weight.len() == self.weights()
            && bias.is_none_or(|bias| bias.len() == self.outputs)
            && post.slopes.as_ref().is_none_or(|s| s.len() == self.outputs)
            && post.scale.as_ref().is_none_or(|s| s.len() == self.outputs)
            && (post.act != Act::Prelu || post.slopes.is_some())
            && self.output(1_000, 1_000).is_ok();
        if fine { Ok(()) } else { Err(MlError::Shape) }
    }
}

/// An operation between two maps of the same shape, or one whose sides of
/// 1 are spread over the other's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
}

impl Binary {
    #[must_use]
    pub fn apply(self, a: f32, b: f32) -> f32 {
        match self {
            Self::Add => a + b,
            Self::Sub => a - b,
            Self::Mul => a * b,
            Self::Div => a / b,
        }
    }
}

/// How [`Backend::resize`] samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Resize {
    /// PyTorch's `nearest`: the source pixel `floor(out * in / size)`.
    Nearest,
    /// Linear between the four nearest pixels; with `align_corners` the
    /// corner pixels' centres meet, without it the source is
    /// `(out + 0.5) * in / size - 0.5`, held inside the map.
    Bilinear { align_corners: bool },
    /// Cubic convolution with `a` (PyTorch's is -0.75), half-pixel
    /// centres, edges held.
    Bicubic { a: f32 },
}

/// How [`Backend::pad`] fills.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill {
    Zeros,
    /// Mirrored about the edge pixel, as PyTorch's `reflect`.
    Reflect,
    /// The edge pixel repeated.
    Edge,
}

/// What [`Backend::grid_sample`] reads past the edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outside {
    Zeros,
    /// The nearest edge pixel.
    Border,
}

/// Operations on feature maps, on one device. Every call checks its sizes
/// and answers [`MlError::Shape`] when they do not agree.
pub trait Backend {
    /// A map on the device; a clone is another handle on the same values.
    type Tensor: Clone;
    /// A convolution's weights, packed for the device.
    type Conv;

    /// The sides of `t`.
    fn shape(&self, t: &Self::Tensor) -> Shape;

    /// `values` as a map of `shape`.
    fn tensor(&mut self, values: &[f32], shape: Shape) -> Result<Self::Tensor, MlError>;

    /// What `t` holds, finished.
    fn read(&mut self, t: &Self::Tensor) -> Result<Vec<f32>, MlError>;

    /// The same values seen as `shape`, which must hold as many.
    fn reshape(&mut self, t: &Self::Tensor, shape: Shape) -> Result<Self::Tensor, MlError>;

    /// A convolution of `spec`, its weight as PyTorch stores it.
    fn conv_weights(
        &mut self,
        spec: ConvSpec,
        weight: &[f32],
        bias: Option<&[f32]>,
        post: Post,
    ) -> Result<Self::Conv, MlError>;

    /// `conv` on `x`, with `residual` (shaped as the output) added before
    /// the activation.
    fn conv(
        &mut self,
        conv: &Self::Conv,
        x: &Self::Tensor,
        residual: Option<&Self::Tensor>,
    ) -> Result<Self::Tensor, MlError>;

    /// A modulated deformable convolution (torchvision's `deform_conv2d`,
    /// one offset group): each tap reads `x` bilinearly at its place moved
    /// by `offsets` (channels `2k` down and `2k + 1` across for tap `k`),
    /// times `mask` (channel `k`), zero outside.
    fn deform(
        &mut self,
        conv: &Self::Conv,
        x: &Self::Tensor,
        offsets: &Self::Tensor,
        mask: &Self::Tensor,
    ) -> Result<Self::Tensor, MlError>;

    /// `op` between `a` and `b`, a side of 1 in either spread over the
    /// other's.
    fn binary(
        &mut self,
        op: Binary,
        a: &Self::Tensor,
        b: &Self::Tensor,
    ) -> Result<Self::Tensor, MlError>;

    /// `act` on each value; not [`Act::Prelu`].
    fn unary(&mut self, act: Act, x: &Self::Tensor) -> Result<Self::Tensor, MlError>;

    /// For each of the first two sides, `a · b` (or `a · bᵀ`) over the
    /// last two: `a` is `m` by `k`, `b` is `k` by `n` (`n` by `k`). A `b`
    /// with first sides of 1 is used for every one of `a`'s, and an `a`
    /// with first sides of 1 for every one of `b`'s.
    fn matmul(
        &mut self,
        a: &Self::Tensor,
        b: &Self::Tensor,
        b_transposed: bool,
    ) -> Result<Self::Tensor, MlError>;

    /// Softmax along the channels.
    fn softmax(&mut self, x: &Self::Tensor) -> Result<Self::Tensor, MlError>;

    /// Attention for each of the first two sides: `softmax(q · kᵀ + each
    /// of `extra`) · v`, where `q` is `m` by `d`, `k` is `n` by `d`, `v`
    /// is `n` by a width of its own (the output's), and each extra map is
    /// `m` by `n`. `k`, `v` and the extra
    /// maps may have first sides of 1, used for every one of `q`'s, as
    /// [`Backend::matmul`] and [`Backend::binary`] spread them. Any
    /// scale is the caller's, folded into `q`. A backend may run it
    /// without writing the scores out; this one writes them, at most
    /// [`ATTENTION_SCORES`] at a time.
    fn attention(
        &mut self,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        extra: &[&Self::Tensor],
    ) -> Result<Self::Tensor, MlError> {
        let rows = rows_within(self.shape(q), self.shape(k), ATTENTION_SCORES);
        in_row_parts(self, q, extra, rows, |b, q, extra| {
            let mut scores = b.matmul(q, k, true)?;
            for map in extra {
                scores = b.binary(Binary::Add, &scores, map)?;
            }
            let shares = b.softmax(&scores)?;
            b.matmul(&shares, v, false)
        })
    }

    /// [`Backend::attention`] with each image's heads side by side again:
    /// for `q` of `n` images by `h` heads by `m` rows by `d`, `n` by 1 by
    /// `m` rows by `h` times `d`, each row its heads in turn. A backend
    /// may write them so without a permute.
    fn attention_merged(
        &mut self,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        extra: &[&Self::Tensor],
    ) -> Result<Self::Tensor, MlError> {
        let s = self.shape(q);
        let mixed = self.attention(q, k, v, extra)?;
        let width = s.h.checked_mul(s.c).ok_or(MlError::Shape)?;
        self.permute(
            &mixed,
            [s.n, s.h, s.w, s.c, 1, 1],
            [0, 2, 1, 3, 4, 5],
            Shape::new(s.n, 1, s.w, width),
        )
    }

    /// Layer norm along the channels, then times `weight` plus `bias`
    /// (each one value per channel).
    fn layer_norm(
        &mut self,
        x: &Self::Tensor,
        weight: &Self::Tensor,
        bias: &Self::Tensor,
        eps: f32,
    ) -> Result<Self::Tensor, MlError>;

    /// Each pixel's channels divided by their length (at least `eps`).
    fn l2_normalize(&mut self, x: &Self::Tensor, eps: f32) -> Result<Self::Tensor, MlError>;

    /// Group norm without its scale and shift: the channels in `groups`
    /// runs, each normalised over its channels and every pixel of an
    /// image. `groups` equal to the channels is instance norm.
    fn group_norm(
        &mut self,
        x: &Self::Tensor,
        groups: usize,
        eps: f32,
    ) -> Result<Self::Tensor, MlError>;

    /// The mean of each `h / out_h` by `w / out_w` region, as PyTorch's
    /// `adaptive_avg_pool2d` splits it.
    fn mean_pool(
        &mut self,
        x: &Self::Tensor,
        out_h: usize,
        out_w: usize,
    ) -> Result<Self::Tensor, MlError>;

    /// The largest value in each window, padding never the largest.
    fn max_pool(
        &mut self,
        x: &Self::Tensor,
        kernel: (usize, usize),
        stride: (usize, usize),
        pads: [usize; 4],
    ) -> Result<Self::Tensor, MlError>;

    /// `x` resized to `h` by `w`.
    fn resize(
        &mut self,
        x: &Self::Tensor,
        h: usize,
        w: usize,
        mode: Resize,
    ) -> Result<Self::Tensor, MlError>;

    /// The values of `x`, seen as six sides `dims` (their product is its
    /// length), with the sides put in the order `order`. Pixel shuffles,
    /// windows, heads and transposes are this.
    fn permute(
        &mut self,
        x: &Self::Tensor,
        dims: [usize; 6],
        order: [usize; 6],
        shape: Shape,
    ) -> Result<Self::Tensor, MlError>;

    /// [`Backend::permute`]'s values cut into `parts` maps of shape
    /// `each`, one after another: a joint query, key and value split into
    /// heads, each read once. A backend may write each part straight from
    /// `x`.
    fn permute_parts(
        &mut self,
        x: &Self::Tensor,
        dims: [usize; 6],
        order: [usize; 6],
        each: Shape,
        parts: usize,
    ) -> Result<Vec<Self::Tensor>, MlError> {
        let rows = each.n.checked_mul(each.h).ok_or(MlError::Shape)?;
        let all = rows.checked_mul(parts).ok_or(MlError::Shape)?;
        let whole = self.permute(x, dims, order, Shape::new(1, all, each.w, each.c))?;
        (0..parts)
            .map(|part| {
                let piece = self.crop(&whole, part * rows, 0, rows, each.w)?;
                self.reshape(&piece, each)
            })
            .collect()
    }

    /// Maps of the same batch, height and width side by side along the
    /// channels.
    fn concat(&mut self, parts: &[&Self::Tensor]) -> Result<Self::Tensor, MlError>;

    /// `count` channels of `x` from `first`.
    fn channels(
        &mut self,
        x: &Self::Tensor,
        first: usize,
        count: usize,
    ) -> Result<Self::Tensor, MlError>;

    /// `x` with `pads` (top, left, bottom, right) added by `fill`.
    fn pad(
        &mut self,
        x: &Self::Tensor,
        pads: [usize; 4],
        fill: Fill,
    ) -> Result<Self::Tensor, MlError>;

    /// The `h` by `w` part of `x` from `top`, `left`.
    fn crop(
        &mut self,
        x: &Self::Tensor,
        top: usize,
        left: usize,
        h: usize,
        w: usize,
    ) -> Result<Self::Tensor, MlError>;

    /// `x` moved `down` and `across` (each mod its side), as `torch.roll`.
    fn roll(
        &mut self,
        x: &Self::Tensor,
        down: isize,
        across: isize,
    ) -> Result<Self::Tensor, MlError>;

    /// `x` read bilinearly at `grid` (two channels, across then down, -1
    /// to 1 corner to corner with `align_corners`), as PyTorch's
    /// `grid_sample`.
    fn grid_sample(
        &mut self,
        x: &Self::Tensor,
        grid: &Self::Tensor,
        align_corners: bool,
        outside: Outside,
    ) -> Result<Self::Tensor, MlError>;

    /// Rotary positions on interleaved pairs: `(a, b)` becomes
    /// `(a cos - b sin, b cos + a sin)`, `cos` and `sin` one value per
    /// pair spread as [`Backend::binary`] spreads.
    fn rotary(
        &mut self,
        x: &Self::Tensor,
        cos: &Self::Tensor,
        sin: &Self::Tensor,
    ) -> Result<Self::Tensor, MlError>;

    /// Whether the maps written from here on are kept in full precision
    /// (`full`) or as the backend keeps them, which may be in f16; it
    /// answers what was asked before, to put back. A backend that keeps
    /// every map in f32, as the CPU does, does nothing.
    fn set_full_precision(&mut self, full: bool) -> bool {
        let _ = full;
        true
    }

    /// `run` with the maps it writes kept in full precision (see
    /// [`Backend::set_full_precision`]): the operations a model's
    /// accuracy rests on, on a backend that otherwise keeps its maps in
    /// f16. Maps of either precision go into any operation.
    fn in_full_precision<R>(&mut self, run: impl FnOnce(&mut Self) -> R) -> R
    where
        Self: Sized,
    {
        let was = self.set_full_precision(true);
        let answer = run(self);
        self.set_full_precision(was);
        answer
    }
}

/// The most attention scores [`Backend::attention`] writes out at a time
/// when it writes them: the queries are taken a share at a time past it.
pub const ATTENTION_SCORES: usize = 1 << 25;

/// How many of `q`'s rows attention to `k` can take at once and write at
/// most `most` scores.
#[must_use]
pub fn rows_within(q: Shape, k: Shape, most: usize) -> usize {
    (most / (q.n * q.h * k.w).max(1)).max(1)
}

/// Attention run by `run` on `q` (and each of `extra`, a score map for
/// each of `q`'s rows) `rows` rows at a time, the answers put back in
/// order: `run` takes a share of the queries and the same share of the
/// maps.
///
/// # Errors
///
/// Whatever `run` returns, or [`MlError::Shape`] when the answers do not
/// line up.
pub fn in_row_parts<B, F>(
    b: &mut B,
    q: &B::Tensor,
    extra: &[&B::Tensor],
    rows: usize,
    mut run: F,
) -> Result<B::Tensor, MlError>
where
    B: Backend + ?Sized,
    F: FnMut(&mut B, &B::Tensor, &[&B::Tensor]) -> Result<B::Tensor, MlError>,
{
    let sq = b.shape(q);
    if rows >= sq.w {
        return run(b, q, extra);
    }
    let mut parts = Vec::with_capacity(sq.w.div_ceil(rows));
    let mut width = 0;
    let mut start = 0;
    while start < sq.w {
        let take = rows.min(sq.w - start);
        let part = b.crop(q, 0, start, sq.h, take)?;
        let maps = extra
            .iter()
            .map(|map| {
                let s = b.shape(map);
                b.crop(map, 0, start, s.h, take)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let maps: Vec<&B::Tensor> = maps.iter().collect();
        let out = run(b, &part, &maps)?;
        let so = b.shape(&out);
        width = so.c;
        // Each image's and head's rows side by side, so the parts join
        // along the channels in order.
        parts.push(b.reshape(&out, Shape::new(so.n, so.h, 1, so.w * so.c))?);
        start += take;
    }
    let parts: Vec<&B::Tensor> = parts.iter().collect();
    let joined = b.concat(&parts)?;
    b.reshape(&joined, Shape::new(sq.n, sq.h, sq.w, width))
}
