// A modulated deformable convolution in one pass, when the input's
// channels come four at a time: conv4.wgsl's multiply, with each row of
// the A tile read bilinearly (zero outside) at its tap's place moved by
// the offset and times the mask, as the tile is loaded, so the windows are
// never laid out in memory. Tap k's offsets are channels 2k (down) and
// 2k + 1 (across) of its pixel, its mask channel k. Bias, scale and the
// activation are applied as the sums are stored; there is no residual.
// 128 rows by 64 columns per workgroup of 128, 8 by 8 per invocation, 16
// steps at a time. In half each tile's 16 steps are summed in f16 and the
// tiles in f32; in f32 every step goes straight into the sums, as in
// conv4.wgsl (a line ending `// in half` or `// in f32` is kept only in
// that precision).

struct Params {
    m: u32,
    n: u32,
    k: u32,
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
    flags: u32,
    act: u32,
    act_a: f32,
    act_b: f32,
    out_c: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> extra: array<f32>;
@group(0) @binding(3) var<storage, read> offsets: array<f32>;
@group(0) @binding(4) var<storage, read> mask: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
@group(0) @binding(6) var<uniform> p: Params;

var<workgroup> tile_a: array<vec4<hf>, 512>;
var<workgroup> tile_b: array<vec4<hf>, 256>;
// Each row's pixel, its window's top and left, and whether it is a row.
var<workgroup> starts: array<vec4<i32>, 128>;

// Four channels from `c4` of pixel (`y`, `x0`) of image `image`, zero
// outside.
fn corner(image: i32, y: f32, x0: f32, c4: i32) -> vec4<f32> {
    if (y < 0.0 || x0 < 0.0 || y >= f32(p.in_h) || x0 >= f32(p.in_w)) {
        return vec4<f32>(0.0);
    }
    let c = i32(p.in_c) / 4;
    return x[((image * i32(p.in_h) + i32(y)) * i32(p.in_w) + i32(x0)) * c + c4];
}

fn finish(sum: f32, channel: u32) -> f32 {
    var v = sum;
    if ((p.flags & 1u) != 0u) {
        v += extra[channel];
    }
    if ((p.flags & 2u) != 0u) {
        v *= extra[p.out_c + channel];
    }
    var slope = 0.0;
    if ((p.flags & 4u) != 0u) {
        slope = extra[2u * p.out_c + channel];
    }
    return activate(v, p.act, p.act_a, p.act_b, slope);
}

@compute @workgroup_size(8, 16)
fn main(
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let row0 = group.y * 128u;
    let col0 = group.x * 64u;
    let taps = p.kh * p.kw;

    {
        let r = row0 + index;
        let ox = r % p.out_w;
        let rest = r / p.out_w;
        let top = i32((rest % p.out_h) * p.sh) - i32(p.pt);
        let left = i32(ox * p.sw) - i32(p.pl);
        starts[index] = vec4<i32>(i32(r), top, left, select(0, 1, r < p.m));
    }
    workgroupBarrier();

    var acc: array<vec4<f32>, 16>;
    for (var k0 = 0u; k0 < p.k; k0 += 16u) {
        // unroll q 4
        {
            let at = index + q * 128u;
            let row = at / 4u;
            let kq = at % 4u;
            let step = k0 + kq * 4u;
            let s = starts[row];
            var four = vec4<f32>(0.0);
            if (step < p.k && s.w == 1) {
                let pixel = u32(s.x);
                let tap = step / p.in_c;
                let ci = step - tap * p.in_c;
                let ky = tap / p.kw;
                let kx = tap - ky * p.kw;
                let dy = offsets[(pixel * taps + tap) * 2u];
                let dx = offsets[(pixel * taps + tap) * 2u + 1u];
                let m = mask[pixel * taps + tap];
                let sy = f32(s.y + i32(ky * p.dh)) + dy;
                let sx = f32(s.z + i32(kx * p.dw)) + dx;
                if (sy > -1.0 && sx > -1.0 && sy < f32(p.in_h) && sx < f32(p.in_w)) {
                    let image = i32(pixel / (p.out_h * p.out_w));
                    let c4 = i32(ci / 4u);
                    let y0 = floor(sy);
                    let x0 = floor(sx);
                    let ly = sy - y0;
                    let lx = sx - x0;
                    four = ((1.0 - ly) * (1.0 - lx) * m) * corner(image, y0, x0, c4)
                        + ((1.0 - ly) * lx * m) * corner(image, y0, x0 + 1.0, c4)
                        + (ly * (1.0 - lx) * m) * corner(image, y0 + 1.0, x0, c4)
                        + (ly * lx * m) * corner(image, y0 + 1.0, x0 + 1.0, c4);
                }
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
            if (along < p.k) {
                let from_w = along * p.n + col;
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
            a[r] = tile_a[(local.y * 8u + r) * 4u + kq];
            // end unroll
            // unroll t 4
            {
                let b0 = tile_b[(kq * 4u + t) * 16u + local.x * 2u];
                let b1 = tile_b[(kq * 4u + t) * 16u + local.x * 2u + 1u];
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
        let row = row0 + local.y * 8u + i;
        if (row < p.m) {
            // unroll h 2
            {
                let sum = acc[i * 2u + h];
                for (var j = 0u; j < 4u; j++) {
                    let col = col0 + local.x * 8u + h * 4u + j;
                    if (col < p.n) {
                        out[row * p.out_c + col] = finish(f32(sum[j]), col);
                    }
                }
            }
            // end unroll
        }
    }
    // end unroll
}
