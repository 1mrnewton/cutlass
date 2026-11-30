// The conformer block's depthwise convolution: one filter per channel along time, `taps` steps centred on
// the frame, then the batch norm folded to a scale and a shift, then SiLU.
// `taps[s * width + c]` is channel `c`'s weight for step `s`.

struct Params {
    time: u32,
    width: u32,
    taps: u32,
    pad0: u32,
}

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> taps: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read> scale: array<f32>;
@group(0) @binding(4) var<storage, read> shift: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
@group(0) @binding(6) var<uniform> p: Params;

fn index_of(id: vec3<u32>) -> u32 {
    return id.x + id.y * 65535u * 256u;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = index_of(id);
    if (at >= p.time * p.width) {
        return;
    }
    let frame = at / p.width;
    let channel = at % p.width;
    let reach = p.taps / 2u;
    var sum = bias[channel];
    for (var s = 0u; s < p.taps; s++) {
        let source = i32(frame + s) - i32(reach);
        if (source >= 0 && source < i32(p.time)) {
            sum = fma(taps[s * p.width + channel], input[u32(source) * p.width + channel], sum);
        }
    }
    let normed = fma(sum, scale[channel], shift[channel]);
    out[at] = normed / (1.0 + exp(-normed));
}
