// A depthwise convolution over a channels-last map, four channels of one
// output pixel per invocation; `w` holds each tap's weights for every
// channel. The channels are whole fours.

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
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read> x: array<vec4<sf>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> extra: array<f32>;
@group(0) @binding(3) var<storage, read> residual: array<sf>;
@group(0) @binding(4) var<storage, read_write> out: array<sf>;
@group(0) @binding(5) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    // `count` is in fours.
    let at4 = flat(id);
    if (at4 >= p.count) {
        return;
    }
    let c4 = p.out_c / 4u;
    let four = at4 % c4;
    let pixel = at4 / c4;
    let ox = pixel % p.out_w;
    let rest = pixel / p.out_w;
    let oy = rest % p.out_h;
    let n = rest / p.out_h;
    let top = i32(oy * p.sh) - i32(p.pt);
    let left = i32(ox * p.sw) - i32(p.pl);
    var sum = vec4<f32>(0.0);
    for (var ky = 0u; ky < p.kh; ky++) {
        let iy = top + i32(ky * p.dh);
        if (iy < 0 || u32(iy) >= p.in_h) {
            continue;
        }
        let row = (n * p.in_h + u32(iy)) * p.in_w;
        for (var kx = 0u; kx < p.kw; kx++) {
            let ix = left + i32(kx * p.dw);
            if (ix < 0 || u32(ix) >= p.in_w) {
                continue;
            }
            sum = fma(vec4<f32>(x[(row + u32(ix)) * c4 + four]), w[(ky * p.kw + kx) * c4 + four], sum);
        }
    }
    let channel = four * 4u;
    let at = at4 * 4u;
    for (var j = 0u; j < 4u; j++) {
        out[at + j] = sf(finish(sum[j], channel + j, at + j));
    }
}
