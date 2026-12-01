// A deformable convolution's first half: for `count` output pixels from
// `first`, each tap's place moved by its offset, read bilinearly (zero
// outside) and times its mask, laid out as a row of taps then channels.

struct Params {
    count: u32,
    first: u32,
    in_h: u32,
    in_w: u32,
    in_c: u32,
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
    pad0: u32,
}

@group(0) @binding(0) var<storage, read> x: array<sf>;
@group(0) @binding(1) var<storage, read> offsets: array<sf>;
@group(0) @binding(2) var<storage, read> mask: array<sf>;
@group(0) @binding(3) var<storage, read_write> cols: array<sf>;
@group(0) @binding(4) var<uniform> p: Params;

fn pick(n: u32, y: f32, x0: f32, ci: u32) -> f32 {
    if (y < 0.0 || x0 < 0.0 || y >= f32(p.in_h) || x0 >= f32(p.in_w)) {
        return 0.0;
    }
    return f32(x[((n * p.in_h + u32(y)) * p.in_w + u32(x0)) * p.in_c + ci]);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = flat(id);
    let taps = p.kh * p.kw;
    let row = taps * p.in_c;
    if (at >= p.count * row) {
        return;
    }
    let local_pixel = at / row;
    let within = at % row;
    let k = within / p.in_c;
    let ci = within % p.in_c;
    let pixel = p.first + local_pixel;
    let ox = pixel % p.out_w;
    let rest = pixel / p.out_w;
    let oy = rest % p.out_h;
    let n = rest / p.out_h;
    let ky = k / p.kw;
    let kx = k % p.kw;
    let dy = f32(offsets[pixel * 2u * taps + 2u * k]);
    let dx = f32(offsets[pixel * 2u * taps + 2u * k + 1u]);
    let m = f32(mask[pixel * taps + k]);
    let sy = f32(oy * p.sh + ky * p.dh) - f32(p.pt) + dy;
    let sx = f32(ox * p.sw + kx * p.dw) - f32(p.pl) + dx;
    var v = 0.0;
    if (sy > -1.0 && sx > -1.0 && sy < f32(p.in_h) && sx < f32(p.in_w)) {
        let y0 = floor(sy);
        let x0 = floor(sx);
        let ly = sy - y0;
        let lx = sx - x0;
        v = (1.0 - ly) * (1.0 - lx) * pick(n, y0, x0, ci)
            + (1.0 - ly) * lx * pick(n, y0, x0 + 1.0, ci)
            + ly * (1.0 - lx) * pick(n, y0 + 1.0, x0, ci)
            + ly * lx * pick(n, y0 + 1.0, x0 + 1.0, ci);
        v *= m;
    }
    cols[at] = sf(v);
}
