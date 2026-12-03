// Each row's running sums for the defocus disc: entry i of a row the sum
// of its first i pixels' whole byte values, one thread a row.

struct Soft {
    field: vec4<f32>,
    // Width, height.
    params: vec4<u32>,
};

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var sums: texture_storage_2d<rgba32uint, write>;
@group(0) @binding(2) var<uniform> soft: Soft;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let width = i32(soft.params.x);
    let height = i32(soft.params.y);
    let y = i32(id.x);
    if (y >= height) {
        return;
    }
    var sum = vec4<u32>(0u);
    textureStore(sums, vec2<i32>(0, y), sum);
    for (var x = 0; x < width; x = x + 1) {
        sum = sum + vec4<u32>(round(textureLoad(source, vec2<i32>(x, y), 0) * 255.0));
        textureStore(sums, vec2<i32>(x + 1, y), sum);
    }
}
