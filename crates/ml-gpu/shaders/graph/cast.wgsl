// A map stored in the other precision (`other`) turned into this set's
// (`sf`), value by value.

struct Params {
    count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<storage, read> x: array<other>;
@group(0) @binding(1) var<storage, read_write> out: array<sf>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = flat(id);
    if (at >= p.count) {
        return;
    }
    out[at] = sf(x[at]);
}
