// attention_values.wgsl's parts added up: each batch's `parts` maps of
// `size` fours, one after another, into one. Fours are spread over two
// sides as `flat` reads them.

struct Params {
    count: u32,
    size: u32,
    parts: u32,
}

@group(0) @binding(0) var<storage, read> x: array<vec4<sf>>;
@group(0) @binding(1) var<storage, read_write> out: array<vec4<sf>>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = flat(id);
    if (i >= p.count) {
        return;
    }
    let batch = i / p.size;
    let at = batch * p.parts * p.size + i % p.size;
    var sum = vec4<f32>(x[at]);
    for (var part = 1u; part < p.parts; part++) {
        sum += vec4<f32>(x[at + part * p.size]);
    }
    out[i] = vec4<sf>(sum);
}
