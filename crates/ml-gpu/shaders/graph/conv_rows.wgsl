// The convolution of conv.wgsl for few output pixels and long sums, where
// its 128 by 64 tiles would leave most of the GPU idle: a squeeze and
// excitation's 1x1 on one pixel, or the deepest layers of a small map.
// Each workgroup takes 4 rows by 64 columns, and its four slices of 64
// invocations each sum a quarter of the steps, every fourth one, for the
// four rows; the slices' sums are added in workgroup memory and each slice
// finishes one row. Sums are f32. Params, buffers and `mode` as conv.wgsl.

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

@group(0) @binding(0) var<storage, read> x: array<sf>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> extra: array<f32>;
@group(0) @binding(3) var<storage, read> residual: array<sf>;
@group(0) @binding(4) var<storage, read_write> out: array<sf>;
@group(0) @binding(5) var<uniform> p: Params;

// Each slice's sums: slice, row, column.
var<workgroup> sums: array<f32, 1024>;

@compute @workgroup_size(64, 4)
fn main(
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let row0 = group.y * 4u;
    let col = group.x * 64u + local.x;
    let slice = local.y;
    let g = group.z;
    let chan = i32(g * p.cin_g);
    let w_base = g * p.k * p.n;
    let in_c = i32(p.in_c);
    let in_w = i32(p.in_w);
    let inside_n = col < p.n;

    // Where each of the four rows' windows start, as conv.wgsl's `starts`.
    var base: array<i32, 4>;
    var top: array<i32, 4>;
    var left: array<i32, 4>;
    var real: array<bool, 4>;
    for (var r = 0u; r < 4u; r++) {
        let row = row0 + r;
        let ox = row % p.out_w;
        let rest = row / p.out_w;
        top[r] = i32((rest % p.out_h) * p.sh) - i32(p.pt);
        left[r] = i32(ox * p.sw) - i32(p.pl);
        let image = i32(rest / p.out_h);
        if (p.mode == 1u) {
            base[r] = i32(row * p.a_stride);
        } else {
            base[r] = ((image * i32(p.in_h) + top[r]) * in_w + left[r]) * in_c;
        }
        real[r] = row < p.m;
    }

    var acc = vec4<f32>(0.0);
    for (var step = slice; step < p.k; step += 4u) {
        var dy = 0;
        var dx = 0;
        var offset = 0;
        if (p.mode == 1u) {
            offset = chan + i32(step);
        } else {
            let tap = step / max(p.cin_g, 1u);
            let ci = step - tap * p.cin_g;
            let ky = tap / p.kw;
            let kx = tap - ky * p.kw;
            dy = i32(ky * p.dh);
            dx = i32(kx * p.dw);
            offset = (dy * in_w + dx) * in_c + chan + i32(ci);
        }
        var weight = 0.0;
        if (inside_n) {
            weight = w[w_base + step * p.n + col];
        }
        var four = vec4<f32>(0.0);
        // unroll r 4
        var ok = real[r];
        if (p.mode == 0u) {
            let iy = top[r] + dy;
            let ix = left[r] + dx;
            ok = ok && iy >= 0 && ix >= 0 && iy < i32(p.in_h) && ix < in_w;
        }
        if (ok) {
            four[r] = f32(x[base[r] + offset]);
        }
        // end unroll
        acc = fma(four, vec4<f32>(weight), acc);
    }
    for (var r = 0u; r < 4u; r++) {
        sums[(slice * 4u + r) * 64u + local.x] = acc[r];
    }
    workgroupBarrier();
    // Slice `s` finishes row `s`.
    let row = row0 + slice;
    if (row < p.m && inside_n) {
        var total = 0.0;
        for (var s = 0u; s < 4u; s++) {
            total += sums[(s * 4u + slice) * 64u + local.x];
        }
        let channel = g * p.n + col;
        let at = (p.first + row) * p.out_c + channel;
        out[at] = sf(finish(total, channel, at));
    }
}
