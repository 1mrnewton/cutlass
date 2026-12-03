// A transposed convolution's second half: each output value gathers the
// products its taps landed on, from `cols`, each input pixel's taps then
// outputs, and is finished.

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

@group(0) @binding(0) var<storage, read> cols: array<sf>;
@group(0) @binding(1) var<storage, read> extra: array<f32>;
@group(0) @binding(2) var<storage, read> residual: array<sf>;
@group(0) @binding(3) var<storage, read_write> out: array<sf>;
@group(0) @binding(4) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = flat(id);
    if (at >= p.count) {
        return;
    }
    let c = p.out_c;
    let width = p.kh * p.kw * c;
    let channel = at % c;
    let pixel = at / c;
    let ox = pixel % p.out_w;
    let rest = pixel / p.out_w;
    let oy = rest % p.out_h;
    let n = rest / p.out_h;
    var sum = 0.0;
    for (var ky = 0u; ky < p.kh; ky++) {
        let reach_y = i32(oy + p.pt) - i32(ky * p.dh);
        if (reach_y < 0 || u32(reach_y) % p.sh != 0u || u32(reach_y) / p.sh >= p.in_h) {
            continue;
        }
        let iy = u32(reach_y) / p.sh;
        for (var kx = 0u; kx < p.kw; kx++) {
            let reach_x = i32(ox + p.pl) - i32(kx * p.dw);
            if (reach_x < 0 || u32(reach_x) % p.sw != 0u || u32(reach_x) / p.sw >= p.in_w) {
                continue;
            }
            let ix = u32(reach_x) / p.sw;
            sum += f32(cols[((n * p.in_h + iy) * p.in_w + ix) * width + (ky * p.kw + kx) * c + channel]);
        }
    }
    out[at] = sf(finish(sum, channel, at));
}
