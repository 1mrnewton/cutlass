// The convolution of conv.wgsl for a group of 32 outputs or fewer, where
// conv.wgsl's 64 columns would be mostly empty: each invocation takes
// `ROWS` rows and every column, so a row's window is read only by the
// one invocation that needs it and kept in no tile, and the weights are
// shared 64 steps at a time. `ROWS`, `COLS` (vectors of four columns),
// `FOURS` and `x` with `load1` and `load4` are put in front as graph.rs
// builds it: four channels a load when no four straddle a group or a
// row. The sums are f32. Params as conv.wgsl.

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

@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> extra: array<f32>;
@group(0) @binding(3) var<storage, read> residual: array<sf>;
@group(0) @binding(4) var<storage, read_write> out: array<sf>;
@group(0) @binding(5) var<uniform> p: Params;

// 64 steps by `COLS` vectors of columns.
var<workgroup> tile_w: array<vec4<f32>, 512>;

@compute @workgroup_size(64)
fn main(
    @builtin(local_invocation_index) index: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let row0 = group.x * 64u * ROWS;
    let g = group.z;
    let chan = i32(g * p.cin_g);
    let w_base = g * p.k * p.n;
    let in_c = i32(p.in_c);
    let in_w = i32(p.in_w);
    let in_h = i32(p.in_h);

    // Where each of the rows' windows starts: its offset in `x`, its
    // top, its left, and whether it is a row at all. Rows 64 apart, so
    // neighbouring invocations read neighbouring pixels.
    var starts: array<vec4<i32>, ROWS>;
    // unroll j ROWS_COUNT
    {
        let r = row0 + index + j * 64u;
        let ox = r % p.out_w;
        let rest = r / p.out_w;
        let top = i32((rest % p.out_h) * p.sh) - i32(p.pt);
        let left = i32(ox * p.sw) - i32(p.pl);
        let image = i32(rest / p.out_h);
        var base: i32;
        if (p.mode == 1u) {
            base = i32(r * p.a_stride);
        } else {
            base = ((image * in_h + top) * in_w + left) * in_c;
        }
        starts[j] = vec4<i32>(base, top, left, select(0, 1, r < p.m));
    }
    // end unroll

    var acc: array<vec4<f32>, ROWS * COLS>;
    for (var k0 = 0u; k0 < p.k; k0 += 64u) {
        // unroll q COLS_COUNT
        {
            let at = index + q * 64u;
            let along = k0 + at / COLS;
            let col = (at % COLS) * 4u;
            var b4 = vec4<f32>(0.0);
            if (along < p.k && col < p.n) {
                let from_w = w_base + along * p.n + col;
                for (var j = 0u; j < 4u; j++) {
                    if (col + j < p.n) {
                        b4[j] = w[from_w + j];
                    }
                }
            }
            tile_w[at] = b4;
        }
        // end unroll
        workgroupBarrier();
        let steps = min(64u, p.k - k0);
        let stride = select(1u, 4u, FOURS);
        for (var s = 0u; s < steps; s += stride) {
            let step = k0 + s;
            var dy = 0;
            var dx = 0;
            var offset = chan + i32(step);
            if (p.mode == 0u) {
                let tap = step / max(p.cin_g, 1u);
                let ci = step - tap * p.cin_g;
                let ky = tap / p.kw;
                let kx = tap - ky * p.kw;
                dy = i32(ky * p.dh);
                dx = i32(kx * p.dw);
                offset = (dy * in_w + dx) * in_c + chan + i32(ci);
            }
            // unroll j ROWS_COUNT
            {
                let st = starts[j];
                let iy = st.y + dy;
                let ix = st.z + dx;
                var ok = st.w == 1;
                if (p.mode == 0u) {
                    ok = ok && iy >= 0 && ix >= 0 && iy < in_h && ix < in_w;
                }
                if (FOURS) {
                    var a = vec4<f32>(0.0);
                    if (ok) {
                        a = load4(st.x + offset);
                    }
                    // unroll t 4
                    {
                        // unroll c COLS_COUNT
                        acc[j * COLS + c] = fma(vec4<f32>(a[t]), tile_w[(s + t) * COLS + c], acc[j * COLS + c]);
                        // end unroll
                    }
                    // end unroll
                } else {
                    var a = 0.0;
                    if (ok) {
                        a = load1(st.x + offset);
                    }
                    // unroll c COLS_COUNT
                    acc[j * COLS + c] = fma(vec4<f32>(a), tile_w[s * COLS + c], acc[j * COLS + c]);
                    // end unroll
                }
            }
            // end unroll
        }
        workgroupBarrier();
    }
    // unroll j ROWS_COUNT
    {
        let row = row0 + index + j * 64u;
        if (row < p.m) {
            // unroll c COLS_COUNT
            {
                let sum = acc[j * COLS + c];
                for (var i = 0u; i < 4u; i++) {
                    let col = c * 4u + i;
                    if (col < p.n) {
                        let channel = g * p.n + col;
                        let at = (p.first + row) * p.out_c + channel;
                        out[at] = sf(finish(sum[i], channel, at));
                    }
                }
            }
            // end unroll
        }
    }
    // end unroll
}
