// The mean of each region as PyTorch's adaptive pooling splits it, for
// regions too large for pool.wgsl's one invocation each: a squeeze and
// excitation's mean over a whole map. A workgroup takes 16 channels of
// one output pixel; its 16 slices each sum every sixteenth pixel of the
// region, and the slices' sums are added in workgroup memory. Params as
// pool.wgsl.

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

var<workgroup> sums: array<f32, 256>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let channel = group.x * 16u + local.x;
    let pixel = group.y;
    let ox = pixel % p.out_w;
    let rest = pixel / p.out_w;
    let oy = rest % p.out_h;
    let n = rest / p.out_h;
    let y0 = oy * p.in_h / p.out_h;
    let y1 = ((oy + 1u) * p.in_h + p.out_h - 1u) / p.out_h;
    let x0 = ox * p.in_w / p.out_w;
    let x1 = ((ox + 1u) * p.in_w + p.out_w - 1u) / p.out_w;
    let across = x1 - x0;
    let area = (y1 - y0) * across;
    var sum = 0.0;
    if (channel < p.c) {
        for (var at = local.y; at < area; at += 16u) {
            let y = y0 + at / across;
            let xi = x0 + at % across;
            sum += f32(x[((n * p.in_h + y) * p.in_w + xi) * p.c + channel]);
        }
    }
    sums[local.y * 16u + local.x] = sum;
    workgroupBarrier();
    if (local.y == 0u && channel < p.c) {
        var total = 0.0;
        for (var s = 0u; s < 16u; s++) {
            total += sums[s * 16u + local.x];
        }
        out[pixel * p.c + channel] = sf(total / f32(area));
    }
}
