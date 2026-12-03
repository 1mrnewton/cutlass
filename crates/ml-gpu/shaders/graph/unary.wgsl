// An activation on each value.

struct Params {
    count: u32,
    act: u32,
    act_a: f32,
    act_b: f32,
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
    out[at] = sf(activate(f32(x[at]), p.act, p.act_a, p.act_b, 0.0));
}
