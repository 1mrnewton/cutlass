@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
    return kernel(in.position.xy / fx.size);
}

// The chain's last draw, straight into the canvas format: from encoded
// values, or from light.
@fragment
fn fs_last_encoded(in: Out) -> @location(0) vec4<f32> {
    return held(kernel(in.position.xy / fx.size));
}

@fragment
fn fs_last_light(in: Out) -> @location(0) vec4<f32> {
    return held(encoded_of(kernel(in.position.xy / fx.size)));
}

// A step's last draw when the next step wants the other values.
@fragment
fn fs_into_encoded(in: Out) -> @location(0) vec4<f32> {
    return encoded_of(kernel(in.position.xy / fx.size));
}

@fragment
fn fs_into_light(in: Out) -> @location(0) vec4<f32> {
    return light_of(kernel(in.position.xy / fx.size));
}
