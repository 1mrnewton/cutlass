
struct Blur {
    // Radius, 1 for rows and 0 for columns, width, height.
    params: vec4<u32>,
};

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> blur: Blur;

fn at(line: i32, index: i32, rows: bool) -> vec2<i32> {
    if (rows) {
        return vec2<i32>(index, line);
    }
    return vec2<i32>(line, index);
}

fn sample(line: i32, index: i32, length: i32, rows: bool) -> vec4<f32> {
    let clamped = clamp(index, 0, length - 1);
    return round(textureLoad(source, at(line, clamped, rows), 0) * 255.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let radius = i32(blur.params.x);
    let rows = blur.params.y == 1u;
    let width = i32(blur.params.z);
    let height = i32(blur.params.w);
    let line = i32(id.x);
    var lines = width;
    var length = height;
    if (rows) {
        lines = height;
        length = width;
    }
    if (line >= lines) {
        return;
    }
    let window = f32(2 * radius + 1);
    var sum = vec4<f32>(0.0);
    for (var k = -radius; k <= radius; k = k + 1) {
        sum = sum + sample(line, k, length, rows);
    }
    for (var index = 0; index < length; index = index + 1) {
        textureStore(output, at(line, index, rows), floor(sum / window) / 255.0);
        sum = sum + sample(line, index + radius + 1, length, rows)
            - sample(line, index - radius, length, rows);
    }
}
