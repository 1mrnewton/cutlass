// A 1 by 1 convolution over rows laid out one after another (a linear
// layer over tokens), for a Mali GPU: no shared memory and few registers.
// Each invocation works out four rows by four columns, reading its rows'
// fours of `x` and four rows of the weight four columns wide straight
// from memory, which the GPU's caches serve to the invocations sharing
// them. conv4.wgsl's 8 by 8 sums an invocation, its tiles in shared
// memory and its barriers suit Apple's GPUs, but a Mali GPU keeps 64
// words an invocation in registers before it runs fewer at once, and its
// shared memory is ordinary memory behind the same caches.
//
// `k` (the inputs), `n` (the outputs), the rows' stride and the output's
// channels all come in fours, and the output is stored four channels at
// a time.

struct Params {
    m: u32,
    n: u32,
    k: u32,
    mode: u32,
    in_h: u32,
    in_w: u32,
    in_c: u32,
    cin_g: u32,
    out_h: u32,
    out_w: u32,
    out_c: u32,
    first: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    dh: u32,
    dw: u32,
    pt: u32,
    pl: u32,
    flags: u32,
    act: u32,
    act_a: f32,
    act_b: f32,
    a_stride: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<storage, read> x: array<vec4<sf>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> extra: array<f32>;
@group(0) @binding(3) var<storage, read> residual: array<sf>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<sf>>;
@group(0) @binding(5) var<uniform> p: Params;

fn finished(sum: vec4<f32>, channel: u32, at: u32) -> vec4<f32> {
    return vec4<f32>(
        finish(sum.x, channel, at),
        finish(sum.y, channel + 1u, at + 1u),
        finish(sum.z, channel + 2u, at + 2u),
        finish(sum.w, channel + 3u, at + 3u),
    );
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let n4 = p.n / 4u;
    let col4 = id.x;
    let row0 = id.y * 4u;
    if (col4 >= n4 || row0 >= p.m) {
        return;
    }
    let stride4 = p.a_stride / 4u;
    let last = p.m - 1u;
    let r0 = min(row0, last) * stride4;
    let r1 = min(row0 + 1u, last) * stride4;
    let r2 = min(row0 + 2u, last) * stride4;
    let r3 = min(row0 + 3u, last) * stride4;
    var s0 = vec4<f32>(0.0);
    var s1 = vec4<f32>(0.0);
    var s2 = vec4<f32>(0.0);
    var s3 = vec4<f32>(0.0);
    let k4 = p.k / 4u;
    var at_w = col4;
    for (var kk = 0u; kk < k4; kk++) {
        let b0 = w[at_w];
        let b1 = w[at_w + n4];
        let b2 = w[at_w + 2u * n4];
        let b3 = w[at_w + 3u * n4];
        at_w += 4u * n4;
        let a0 = vec4<f32>(x[r0 + kk]);
        let a1 = vec4<f32>(x[r1 + kk]);
        let a2 = vec4<f32>(x[r2 + kk]);
        let a3 = vec4<f32>(x[r3 + kk]);
        s0 = fma(vec4<f32>(a0.x), b0, fma(vec4<f32>(a0.y), b1, fma(vec4<f32>(a0.z), b2, fma(vec4<f32>(a0.w), b3, s0))));
        s1 = fma(vec4<f32>(a1.x), b0, fma(vec4<f32>(a1.y), b1, fma(vec4<f32>(a1.z), b2, fma(vec4<f32>(a1.w), b3, s1))));
        s2 = fma(vec4<f32>(a2.x), b0, fma(vec4<f32>(a2.y), b1, fma(vec4<f32>(a2.z), b2, fma(vec4<f32>(a2.w), b3, s2))));
        s3 = fma(vec4<f32>(a3.x), b0, fma(vec4<f32>(a3.y), b1, fma(vec4<f32>(a3.z), b2, fma(vec4<f32>(a3.w), b3, s3))));
    }
    let channel = col4 * 4u;
    let base = (p.first + row0) * p.out_c + channel;
    out[base / 4u] = vec4<sf>(finished(s0, channel, base));
    if (row0 + 1u < p.m) {
        let at = base + p.out_c;
        out[at / 4u] = vec4<sf>(finished(s1, channel, at));
    }
    if (row0 + 2u < p.m) {
        let at = base + 2u * p.out_c;
        out[at / 4u] = vec4<sf>(finished(s2, channel, at));
    }
    if (row0 + 3u < p.m) {
        let at = base + 3u * p.out_c;
        out[at / 4u] = vec4<sf>(finished(s3, channel, at));
    }
}
