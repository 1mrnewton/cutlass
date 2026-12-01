// A convolution of one group with a few outputs from a short window over
// many pixels, such as a few maps at a frame's full size: one output
// value per invocation, its window summed in f32, where conv.wgsl's
// 64-column tiles would sit mostly empty. `w` holds `in_c` rows a tap of
// `out_c` weights.

struct Params {
    count: u32,
    in_h: u32,
    in_w: u32,
    out_c: u32,
    out_h: u32,
    out_w: u32,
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
    in_c: u32,
    pad0: u32,
}

@group(0) @binding(0) var<storage, read> x: array<sf>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> extra: array<f32>;
@group(0) @binding(3) var<storage, read> residual: array<sf>;
@group(0) @binding(4) var<storage, read_write> out: array<sf>;
@group(0) @binding(5) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = flat(id);
    if (at >= p.count) {
        return;
    }
    let outs = p.out_c;
    let channel = at % outs;
    let pixel = at / outs;
    let ox = pixel % p.out_w;
    let rest = pixel / p.out_w;
    let oy = rest % p.out_h;
    let n = rest / p.out_h;
    let top = i32(oy * p.sh) - i32(p.pt);
    let left = i32(ox * p.sw) - i32(p.pl);
    var sum = 0.0;
    for (var ky = 0u; ky < p.kh; ky++) {
        let iy = top + i32(ky * p.dh);
        if (iy < 0 || u32(iy) >= p.in_h) {
            continue;
        }
        for (var kx = 0u; kx < p.kw; kx++) {
            let ix = left + i32(kx * p.dw);
            if (ix < 0 || u32(ix) >= p.in_w) {
                continue;
            }
            let from_x = ((n * p.in_h + u32(iy)) * p.in_w + u32(ix)) * p.in_c;
            var from_w = (ky * p.kw + kx) * p.in_c * outs + channel;
            for (var c = 0u; c < p.in_c; c++) {
                sum = fma(f32(x[from_x + c]), w[from_w], sum);
                from_w += outs;
            }
        }
    }
    out[at] = sf(finish(sum, channel, at));
}
