// Half the size through a 1 3 3 1 filter each way: four bilinear samples
// three quarters of a texel either side of the texel's middle. Unlike the
// plain mean of the two by two under it, the filter keeps a thin line
// where it was, so a blur drawn small does not move it.
fn halve(uv: vec2<f32>) -> vec4<f32> {
    let d = 0.75 / vec2<f32>(textureDimensions(source));
    return (fetch(uv + vec2<f32>(-d.x, -d.y)) + fetch(uv + vec2<f32>(d.x, -d.y))
        + fetch(uv + vec2<f32>(-d.x, d.y)) + fetch(uv + vec2<f32>(d.x, d.y))) * 0.25;
}

// `source`, or `other` when `from_other`, at `at` with no mip. Helpers pick
// the global by a flag rather than taking a texture argument: some GPU
// drivers' shader compilers crash on textures passed to functions.
fn sample_either(from_other: bool, at: vec2<f32>) -> vec4<f32> {
    if (from_other) {
        return textureSampleLevel(other, linear_sampler, at, 0.0);
    }
    return textureSampleLevel(source, linear_sampler, at, 0.0);
}

// The picture (`source`, or `other` when `from_other`), smaller than the one
// drawn, at `uv` through a cubic B-spline: four bilinear samples, so no seam
// of its texels shows when it is brought up to size.
fn bspline(from_other: bool, uv: vec2<f32>) -> vec4<f32> {
    var dims = vec2<f32>(textureDimensions(source));
    if (from_other) {
        dims = vec2<f32>(textureDimensions(other));
    }
    let p = uv * dims - vec2<f32>(0.5);
    let i = floor(p);
    let f = p - i;
    let f2 = f * f;
    let f3 = f2 * f;
    let w0 = (vec2<f32>(1.0) - 3.0 * f + 3.0 * f2 - f3) / 6.0;
    let w1 = (vec2<f32>(4.0) - 6.0 * f2 + 3.0 * f3) / 6.0;
    let w2 = (vec2<f32>(1.0) + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
    let w3 = f3 / 6.0;
    let g0 = w0 + w1;
    let g1 = w2 + w3;
    let low = (i - vec2<f32>(1.0) + w1 / g0 + vec2<f32>(0.5)) / dims;
    let high = (i + vec2<f32>(1.0) + w3 / g1 + vec2<f32>(0.5)) / dims;
    return (sample_either(from_other, vec2<f32>(low.x, low.y)) * g0.x
        + sample_either(from_other, vec2<f32>(high.x, low.y)) * g1.x) * g0.y
        + (sample_either(from_other, vec2<f32>(low.x, high.y)) * g0.x
        + sample_either(from_other, vec2<f32>(high.x, high.y)) * g1.x) * g1.y;
}

// The picture read, smaller than the one drawn, brought up to its size.
fn smooth_up(uv: vec2<f32>) -> vec4<f32> {
    return bspline(false, uv);
}
