// A convolution as an implicit matrix multiply over channels-last maps:
// `m` output pixels by a group's `n` outputs, summed over `k`, the
// window's taps then the group's channels. The windows are never laid
// out: each step reads the pixel its tap lands on, zero past the edge.
// With `mode` 1 the rows are read as they are, `a_stride` apart: a 1x1
// convolution, or columns another shader laid out; output rows then
// start at `first`. The group is the workgroups' third side. 64 by 64
// per workgroup, 4 by 4 per invocation, 16 steps at a time.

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

var<workgroup> tile_a: array<vec4<f32>, 256>;
var<workgroup> tile_b: array<vec4<f32>, 256>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let row0 = group.y * 64u;
    let col0 = group.x * 64u;
    let g = group.z;
    let block = index / 16u;
    let lane = index % 16u;
    let chan = g * p.cin_g;
    let w_base = g * p.k * p.n;

    // The four rows this invocation loads: where their windows start.
    var top: array<i32, 4>;
    var left: array<i32, 4>;
    var image: array<u32, 4>;
    var live: array<bool, 4>;
    for (var i = 0u; i < 4u; i++) {
        let r = row0 + block * 4u + i;
        live[i] = r < p.m;
        let ox = r % p.out_w;
        let rest = r / p.out_w;
        top[i] = i32((rest % p.out_h) * p.sh) - i32(p.pt);
        left[i] = i32(ox * p.sw) - i32(p.pl);
        image[i] = rest / p.out_h;
    }

    var acc: array<vec4<f32>, 4>;
    for (var k0 = 0u; k0 < p.k; k0 += 16u) {
        let step = k0 + lane;
        var four = vec4<f32>(0.0);
        if (step < p.k) {
            if (p.mode == 1u) {
                for (var i = 0u; i < 4u; i++) {
                    if (live[i]) {
                        four[i] = x[(row0 + block * 4u + i) * p.a_stride + chan + step];
                    }
                }
            } else {
                let tap = step / p.cin_g;
                let ci = step - tap * p.cin_g;
                let ky = tap / p.kw;
                let kx = tap - ky * p.kw;
                let dy = i32(ky * p.dh);
                let dx = i32(kx * p.dw);
                for (var i = 0u; i < 4u; i++) {
                    let iy = top[i] + dy;
                    let ix = left[i] + dx;
                    if (live[i] && iy >= 0 && ix >= 0 && u32(iy) < p.in_h && u32(ix) < p.in_w) {
                        four[i] = x[((image[i] * p.in_h + u32(iy)) * p.in_w + u32(ix)) * p.in_c + chan + ci];
                    }
                }
            }
        }
        tile_a[lane * 16u + block] = four;

        let along = k0 + block;
        let col = col0 + lane * 4u;
        var b4 = vec4<f32>(0.0);
        if (along < p.k) {
            let at = w_base + along * p.n + col;
            for (var j = 0u; j < 4u; j++) {
                if (col + j < p.n) {
                    b4[j] = w[at + j];
                }
            }
        }
        tile_b[block * 16u + lane] = b4;
        workgroupBarrier();
        for (var s = 0u; s < 16u; s++) {
            let a = tile_a[s * 16u + local.y];
            let b = tile_b[s * 16u + local.x];
            acc[0] = fma(vec4<f32>(a.x), b, acc[0]);
            acc[1] = fma(vec4<f32>(a.y), b, acc[1]);
            acc[2] = fma(vec4<f32>(a.z), b, acc[2]);
            acc[3] = fma(vec4<f32>(a.w), b, acc[3]);
        }
        workgroupBarrier();
    }
    for (var i = 0u; i < 4u; i++) {
        let row = row0 + local.y * 4u + i;
        if (row >= p.m) {
            continue;
        }
        for (var j = 0u; j < 4u; j++) {
            let col = col0 + local.x * 4u + j;
            if (col < p.n) {
                let channel = g * p.n + col;
                let at = (p.first + row) * p.out_c + channel;
                out[at] = finish(acc[i][j], channel, at);
            }
        }
    }
}
