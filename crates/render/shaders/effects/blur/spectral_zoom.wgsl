// A zoom blur whose samples run red, green, blue along the ray, so lights
// smear into bands of a rainbow. a: amount, rainbow, highlights, x. b: y,
// how many times smaller `other` is than the picture.
fn spectral_zoom(uv: vec2<f32>) -> vec4<f32> {
    let amount = fx.a.x;
    if (amount <= 0.0) {
        return fetch(uv);
    }
    let toward = (vec2<f32>(0.5) + vec2<f32>(fx.a.w, fx.b.x) - uv) * amount;
    // Samples far apart are taken from the smaller picture, so they blend
    // instead of showing as copies; the two cross over from two to four
    // pixels.
    let apart = length(toward * fx.size) / 32.0;
    let coarse = select(0.0, smoothstep(2.0, 4.0, apart), fx.b.y > 1.0);
    var sum = vec4<f32>(0.0);
    if (coarse < 1.0) {
        sum = spectral_ray(false, uv, toward) * (1.0 - coarse);
    }
    if (coarse > 0.0) {
        sum = sum + spectral_ray(true, uv, toward) * coarse;
    }
    return sum;
}

// The 32 samples from `uv` along `toward`. Bright ones count more, in the
// weight as in the sum, so light spreads far but never past its own
// brightness: a white wall stays white and does not blow out.
fn spectral_ray(smaller: bool, uv: vec2<f32>, toward: vec2<f32>) -> vec4<f32> {
    var sum = vec4<f32>(0.0);
    var weight = vec4<f32>(0.0);
    for (var k = 0; k < 32; k = k + 1) {
        let s = (f32(k) + 0.5) / 32.0;
        let c = sample_either(smaller, uv + toward * s);
        let band = max(vec3<f32>(0.0), vec3<f32>(1.0) - abs(vec3<f32>(s) - vec3<f32>(0.15, 0.5, 0.85)) * 2.6);
        let level = max(c.r, max(c.g, c.b));
        let light = 1.0 + fx.a.z * smoothstep(0.15, 0.9, level);
        let part = vec4<f32>(mix(vec3<f32>(1.0), band, fx.a.y), 1.0) * light;
        sum = sum + c * part;
        weight = weight + part;
    }
    return sum / weight;
}
