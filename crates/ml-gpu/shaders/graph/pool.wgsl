// Pooling, one output value per invocation: `mode` 0 the mean of each
// region as PyTorch's adaptive pooling splits it, 1 the largest value in
// each window (padding never the largest).

struct Params {
    count: u32,
    mode: u32,
    in_h: u32,
    in_w: u32,
    c: u32,
    out_h: u32,
    out_w: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    pt: u32,
    pl: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<storage, read> x: array<sf>;
@group(0) @binding(1) var<storage, read_write> out: array<sf>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = flat(id);
    if (at >= p.count) {
        return;
    }
    let channel = at % p.c;
    let pixel = at / p.c;
    let ox = pixel % p.out_w;
    let rest = pixel / p.out_w;
    let oy = rest % p.out_h;
    let n = rest / p.out_h;
    let image = n * p.in_h;
    if (p.mode == 0u) {
        let y0 = oy * p.in_h / p.out_h;
        let y1 = ((oy + 1u) * p.in_h + p.out_h - 1u) / p.out_h;
        let x0 = ox * p.in_w / p.out_w;
        let x1 = ((ox + 1u) * p.in_w + p.out_w - 1u) / p.out_w;
        var sum = 0.0;
        for (var y = y0; y < y1; y++) {
            for (var x1i = x0; x1i < x1; x1i++) {
                sum += f32(x[((image + y) * p.in_w + x1i) * p.c + channel]);
            }
        }
        out[at] = sf(sum / f32((y1 - y0) * (x1 - x0)));
    } else {
        var top = bitcast<f32>(0xff800000u);
        for (var ky = 0u; ky < p.kh; ky++) {
            let iy = i32(oy * p.sh + ky) - i32(p.pt);
            if (iy < 0 || u32(iy) >= p.in_h) {
                continue;
            }
            for (var kx = 0u; kx < p.kw; kx++) {
                let ix = i32(ox * p.sw + kx) - i32(p.pl);
                if (ix < 0 || u32(ix) >= p.in_w) {
                    continue;
                }
                top = max(top, f32(x[((image + u32(iy)) * p.in_w + u32(ix)) * p.c + channel]));
            }
        }
        out[at] = sf(top);
    }
}
