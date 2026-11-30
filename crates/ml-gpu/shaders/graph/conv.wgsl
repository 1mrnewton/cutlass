// A convolution as an implicit matrix multiply over channels-last maps:
// `m` output pixels by a group's `n` outputs, summed over `k`, the
// window's taps then the group's channels. The windows are never laid
// out: each step reads the pixel its tap lands on, zero past the edge.
// With `mode` 1 the rows are read as they are, `a_stride` apart: a 1x1
// convolution, or columns another shader laid out; output rows then
// start at `first`. `hf` is the precision the tiles are kept in, as
// conv4.wgsl; the sums are f32. The group is the workgroups' third side. 128 rows by
// 64 columns per workgroup of 128, 8 by 8 per invocation, 16 steps at a
// time.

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

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> extra: array<f32>;
@group(0) @binding(3) var<storage, read> residual: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

// Step `s` of the 16 by the tile's 128 rows, four to a vector; step `s`
// by its 64 columns; and where each row's window starts: its offset in
// `x`, its top, its left, and whether it is a row at all.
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
    // Split along the sum (`pad0` steps a part, a part a workgroup
    // layer): each part's sums go to `out` as they are, part by part, for
    // conv_sum.wgsl to add and finish.
    let split = p.pad0 > 0u;
    let g = select(group.z, 0u, split);
    let k_begin = select(0u, group.z * p.pad0, split);
    let k_end = select(p.k, min(p.k, k_begin + p.pad0), split);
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

    // Loads: sixteen rows at one step, and two vectors of the weight.
    let lane = index % 16u;
    let block = index / 16u;
    var acc: array<vec4<f32>, 16>;
    for (var k0 = k_begin; k0 < k_end; k0 += 16u) {
        let step = k0 + lane;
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
        let inside_k = step < k_end;
        for (var q = 0u; q < 4u; q++) {
            var four = vec4<f32>(0.0);
            for (var i = 0u; i < 4u; i++) {
                let s = starts[block * 16u + q * 4u + i];
                let iy = s.y + dy;
                let ix = s.z + dx;
                var ok = inside_k && s.w == 1;
                if (p.mode == 0u) {
                    ok = ok && iy >= 0 && ix >= 0 && iy < i32(p.in_h) && ix < in_w;
                }
                if (ok) {
                    four[i] = x[s.x + offset];
                }
            }
            tile_a[lane * 32u + block * 4u + q] = vec4<hf>(four);
        }
        for (var q = 0u; q < 2u; q++) {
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
        workgroupBarrier();
        for (var s = 0u; s < 16u; s++) {
            let a0 = tile_a[s * 32u + local.y * 2u];
            let a1 = tile_a[s * 32u + local.y * 2u + 1u];
            let b0 = tile_b[s * 16u + local.x * 2u];
            let b1 = tile_b[s * 16u + local.x * 2u + 1u];
            acc[0] = fma(vec4<f32>(f32(a0.x)), vec4<f32>(b0), acc[0]);
            acc[1] = fma(vec4<f32>(f32(a0.x)), vec4<f32>(b1), acc[1]);
            acc[2] = fma(vec4<f32>(f32(a0.y)), vec4<f32>(b0), acc[2]);
            acc[3] = fma(vec4<f32>(f32(a0.y)), vec4<f32>(b1), acc[3]);
            acc[4] = fma(vec4<f32>(f32(a0.z)), vec4<f32>(b0), acc[4]);
            acc[5] = fma(vec4<f32>(f32(a0.z)), vec4<f32>(b1), acc[5]);
            acc[6] = fma(vec4<f32>(f32(a0.w)), vec4<f32>(b0), acc[6]);
            acc[7] = fma(vec4<f32>(f32(a0.w)), vec4<f32>(b1), acc[7]);
            acc[8] = fma(vec4<f32>(f32(a1.x)), vec4<f32>(b0), acc[8]);
            acc[9] = fma(vec4<f32>(f32(a1.x)), vec4<f32>(b1), acc[9]);
            acc[10] = fma(vec4<f32>(f32(a1.y)), vec4<f32>(b0), acc[10]);
            acc[11] = fma(vec4<f32>(f32(a1.y)), vec4<f32>(b1), acc[11]);
            acc[12] = fma(vec4<f32>(f32(a1.z)), vec4<f32>(b0), acc[12]);
            acc[13] = fma(vec4<f32>(f32(a1.z)), vec4<f32>(b1), acc[13]);
            acc[14] = fma(vec4<f32>(f32(a1.w)), vec4<f32>(b0), acc[14]);
            acc[15] = fma(vec4<f32>(f32(a1.w)), vec4<f32>(b1), acc[15]);
        }
        workgroupBarrier();
    }
    // unroll i 8
    {
        let row = row0 + local.y * 8u + i;
        if (row < p.m) {
            // unroll h 2
            {
                let sum = acc[i * 2u + h];
                for (var j = 0u; j < 4u; j++) {
                    let col = col0 + local.x * 8u + h * 4u + j;
                    if (col < p.n && split) {
                        out[(group.z * p.m + row) * p.n + col] = f32(sum[j]);
                    } else if (col < p.n) {
                        let channel = g * p.n + col;
                        let at = (p.first + row) * p.out_c + channel;
                        out[at] = finish(f32(sum[j]), channel, at);
                    }
                }
            }
            // end unroll
        }
    }
    // end unroll
}
