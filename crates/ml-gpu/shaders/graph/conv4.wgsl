// The convolution of conv.wgsl when a group's channels come four at a
// time: each load reads four channels of a pixel, which is most of the
// work. `hf` is the precision the tiles are kept in: f32, or f16 for a
// graph made to run in half (as burn runs these models on Apple GPUs).
// In half, the 16 steps of one tile are summed in f16 and the tiles in
// f32: summed in f16 throughout, a 64-channel layer of Real-ESRGAN ended
// eleven levels from PyTorch. In f32 every step goes straight into the
// sums (a line ending `// in half` is kept only in half, one ending
// `// in f32` only in f32): a tile's sums kept apart as well held twice
// the registers and ran a 720p layer 1.4 times as long. 128 rows by 64
// columns per workgroup of 128, 8 by 8 per invocation, 16 steps at a
// time. An invocation's rows are 16 apart and its columns run in two
// fours 32 apart, so neighbours in a SIMD group read neighbouring words
// of the tiles and write neighbouring outputs: 4 to 6% quicker on the M5
// Pro than eight rows and eight columns side by side.
//
// With `chunk` set (one group only), the workgroups' third side cuts the
// steps into runs of `chunk`, and each run's sums are stored as they are
// into its own `m` by `n` part of `out`, for split.wgsl to add up and
// finish: few rows with many steps then still fill the GPU.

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
    chunk: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> extra: array<f32>;
@group(0) @binding(3) var<storage, read> residual: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>; // out in ones
@group(0) @binding(4) var<storage, read_write> out: array<vec4<f32>>; // out in fours
@group(0) @binding(5) var<uniform> p: Params;

// The first `count` of `v` into `out` from `at` on: four at a time where
// every output comes in fours (`at` then a multiple of four), which ran
// linears with few inputs and many outputs up to a tenth quicker.
fn put(at: u32, v: vec4<f32>, count: u32) {
    out[at / 4u] = v; // out in fours
    for (var j = 0u; j < count; j++) { out[at + j] = v[j]; } // out in ones
}

// Each of the tile's 128 rows by its four steps of four; each step by the
// tile's 64 columns, four to a vector; and where each row's window
// starts: its offset in `x` in fours, its top, its left, and whether it
// is a row at all.
var<workgroup> tile_a: array<vec4<hf>, 512>;
var<workgroup> tile_b: array<vec4<hf>, 256>;
var<workgroup> starts: array<vec4<i32>, 128>;

@compute @workgroup_size(8, 16)
fn main(
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let row0 = group.y * 128u;
    let col0 = group.x * 64u;
    var g = group.z;
    var k_begin = 0u;
    var k_end = p.k;
    if (p.chunk > 0u) {
        g = 0u;
        k_begin = group.z * p.chunk;
        k_end = min(p.k, k_begin + p.chunk);
    }
    let chan = i32(g * p.cin_g);
    let w_base = g * p.k * p.n;
    let in_c = i32(p.in_c);
    let in_w = i32(p.in_w);

    {
        let r = row0 + index;
        let ox = r % p.out_w;
        let rest = r / p.out_w;
        let top = i32((rest % p.out_h) * p.sh) - i32(p.pt);
        let left = i32(ox * p.sw) - i32(p.pl);
        let image = i32(rest / p.out_h);
        var base: i32;
        if (p.mode == 1u) {
            base = i32(r * p.a_stride);
        } else {
            base = ((image * i32(p.in_h) + top) * in_w + left) * in_c;
        }
        starts[index] = vec4<i32>(base, top, left, select(0, 1, r < p.m));
    }
    workgroupBarrier();

    var acc: array<vec4<f32>, 16>;
    for (var k0 = k_begin; k0 < k_end; k0 += 16u) {
        // unroll q 4
        {
            let at = index + q * 128u;
            let row = at / 4u;
            let kq = at % 4u;
            let step = k0 + kq * 4u;
            let s = starts[row];
            var ok = step < k_end && s.w == 1;
            var offset = chan + i32(step);
            if (p.mode == 0u) {
                let tap = step / p.cin_g;
                let ci = step - tap * p.cin_g;
                let ky = tap / p.kw;
                let kx = tap - ky * p.kw;
                let dy = i32(ky * p.dh);
                let dx = i32(kx * p.dw);
                let iy = s.y + dy;
                let ix = s.z + dx;
                ok = ok && iy >= 0 && ix >= 0 && iy < i32(p.in_h) && ix < in_w;
                offset = (dy * in_w + dx) * in_c + chan + i32(ci);
            }
            var four = vec4<f32>(0.0);
            if (ok) {
                four = x[(s.x + offset) / 4];
            }
            tile_a[row * 4u + kq] = vec4<hf>(four);
        }
        // end unroll
        // unroll q 2
        {
            let at = index + q * 128u;
            let along = k0 + at / 16u;
            let col = col0 + (at % 16u) * 4u;
            var b4 = vec4<f32>(0.0);
            if (along < k_end) {
                let from_w = w_base + along * p.n + col;
                if (col + 3u < p.n) {
                    b4 = vec4<f32>(w[from_w], w[from_w + 1u], w[from_w + 2u], w[from_w + 3u]);
                } else {
                    for (var j = 0u; j < 4u; j++) {
                        if (col + j < p.n) {
                            b4[j] = w[from_w + j];
                        }
                    }
                }
            }
            tile_b[at] = vec4<hf>(b4);
        }
        // end unroll
        workgroupBarrier();
        var part: array<vec4<hf>, 16>; // in half
        for (var kq = 0u; kq < 4u; kq++) {
            var a: array<vec4<hf>, 8>;
            // unroll r 8
            a[r] = tile_a[(local.y + r * 16u) * 4u + kq];
            // end unroll
            // unroll t 4
            {
                let b0 = tile_b[(kq * 4u + t) * 16u + local.x];
                let b1 = tile_b[(kq * 4u + t) * 16u + local.x + 8u];
                // unroll r 8
                part[r * 2u] = fma(vec4<hf>(a[r][t]), b0, part[r * 2u]); // in half
                part[r * 2u + 1u] = fma(vec4<hf>(a[r][t]), b1, part[r * 2u + 1u]); // in half
                acc[r * 2u] = fma(vec4<f32>(a[r][t]), vec4<f32>(b0), acc[r * 2u]); // in f32
                acc[r * 2u + 1u] = fma(vec4<f32>(a[r][t]), vec4<f32>(b1), acc[r * 2u + 1u]); // in f32
                // end unroll
            }
            // end unroll
        }
        // unroll i 16
        acc[i] += vec4<f32>(part[i]); // in half
        // end unroll
        workgroupBarrier();
    }
    // unroll i 8
    {
        let row = row0 + local.y + i * 16u;
        if (row < p.m) {
            // unroll h 2
            {
                let col = col0 + h * 32u + local.x * 4u;
                if (col < p.n) {
                    let count = min(4u, p.n - col);
                    var v = vec4<f32>(acc[i * 2u + h]);
                    if (p.chunk > 0u) {
                        put((group.z * p.m + row) * p.n + col, v, count);
                    } else {
                        let channel = g * p.n + col;
                        let at = (p.first + row) * p.out_c + channel;
                        // unroll j 4
                        if (j < count) {
                            v[j] = finish(v[j], channel + j, at + j);
                        }
                        // end unroll
                        put(at, v, count);
                    }
                }
            }
            // end unroll
        }
    }
    // end unroll
}
