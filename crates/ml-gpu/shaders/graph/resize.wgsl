// A map resized, one output value per invocation. `mode` 0 nearest (the
// source `floor(out * scale)`), 1 bilinear (`corners` set: the corner
// pixels' centres meet), 2 bicubic with `a`, half-pixel centres and edges
// held. `scale_y` and `scale_x` are the input over the output side,
// worked out as the CPU works them out. `V` is one value, and `SV` one
// as it is stored: graph.rs builds a second pipeline with four channels
// to a value, `c` then counting fours.

alias V = f32;
alias SV = sf;

struct Params {
    count: u32,
    mode: u32,
    corners: u32,
    c: u32,
    in_h: u32,
    in_w: u32,
    out_h: u32,
    out_w: u32,
    scale_y: f32,
    scale_x: f32,
    a: f32,
    pad0: u32,
}

@group(0) @binding(0) var<storage, read> x: array<SV>;
@group(0) @binding(1) var<storage, read_write> out: array<SV>;
@group(0) @binding(2) var<uniform> p: Params;

fn at(n: u32, y: u32, xx: u32, channel: u32) -> u32 {
    return ((n * p.in_h + y) * p.in_w + xx) * p.c + channel;
}

// The source place of output `d` along a side of `input` read as `size`.
fn linear_source(d: u32, input: u32, size: u32, scale: f32) -> f32 {
    if (p.corners == 1u) {
        if (size > 1u) {
            return f32(d) * f32(input - 1u) / f32(size - 1u);
        }
        return 0.0;
    }
    return max((f32(d) + 0.5) * scale - 0.5, 0.0);
}

fn cubic(t: f32) -> vec4<f32> {
    let a = p.a;
    let t1 = t + 1.0;
    let t2 = 1.0 - t;
    let t3 = 2.0 - t;
    let far0 = ((a * t1 - 5.0 * a) * t1 + 8.0 * a) * t1 - 4.0 * a;
    let near0 = ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0;
    let near1 = ((a + 2.0) * t2 - (a + 3.0)) * t2 * t2 + 1.0;
    let far1 = ((a * t3 - 5.0 * a) * t3 + 8.0 * a) * t3 - 4.0 * a;
    return vec4<f32>(far0, near0, near1, far1);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = flat(id);
    if (i >= p.count) {
        return;
    }
    let channel = i % p.c;
    let pixel = i / p.c;
    let ox = pixel % p.out_w;
    let rest = pixel / p.out_w;
    let oy = rest % p.out_h;
    let n = rest / p.out_h;
    if (p.mode == 0u) {
        let sy = min(u32(floor(f32(oy) * p.scale_y)), p.in_h - 1u);
        let sx = min(u32(floor(f32(ox) * p.scale_x)), p.in_w - 1u);
        out[i] = x[at(n, sy, sx, channel)];
    } else if (p.mode == 1u) {
        let sy = linear_source(oy, p.in_h, p.out_h, p.scale_y);
        let sx = linear_source(ox, p.in_w, p.out_w, p.scale_x);
        let y0 = min(u32(floor(sy)), p.in_h - 1u);
        let x0 = min(u32(floor(sx)), p.in_w - 1u);
        let y1 = min(y0 + 1u, p.in_h - 1u);
        let x1 = min(x0 + 1u, p.in_w - 1u);
        let ly = sy - f32(y0);
        let lx = sx - f32(x0);
        let a = V(x[at(n, y0, x0, channel)]);
        let b = V(x[at(n, y0, x1, channel)]);
        let c = V(x[at(n, y1, x0, channel)]);
        let d = V(x[at(n, y1, x1, channel)]);
        let top = a + (b - a) * lx;
        let bottom = c + (d - c) * lx;
        out[i] = SV(top + (bottom - top) * ly);
    } else {
        let sy = (f32(oy) + 0.5) * p.scale_y - 0.5;
        let sx = (f32(ox) + 0.5) * p.scale_x - 0.5;
        let by = floor(sy);
        let bx = floor(sx);
        let wy = cubic(sy - by);
        let wx = cubic(sx - bx);
        var sum = V(0.0);
        for (var j = 0; j < 4; j++) {
            let yy = u32(clamp(i32(by) + j - 1, 0, i32(p.in_h) - 1));
            var line = V(0.0);
            for (var k = 0; k < 4; k++) {
                let xx = u32(clamp(i32(bx) + k - 1, 0, i32(p.in_w) - 1));
                line += wx[k] * V(x[at(n, yy, xx, channel)]);
            }
            sum += wy[j] * line;
        }
        out[i] = SV(sum);
    }
}
