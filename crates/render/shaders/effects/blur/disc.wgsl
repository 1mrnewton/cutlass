// The mean of `picture` over a disc `reach` wide each way around `uv`:
// 48 taps on a sunflower spiral.
fn disc(picture: texture_2d<f32>, uv: vec2<f32>, reach: vec2<f32>) -> vec4<f32> {
    var sum = vec4<f32>(0.0);
    for (var k = 0; k < 48; k = k + 1) {
        let r = sqrt((f32(k) + 0.5) / 48.0);
        let turn = f32(k) * 2.3999632;
        let at = uv + vec2<f32>(cos(turn), sin(turn)) * r * reach;
        sum = sum + textureSampleLevel(picture, linear_sampler, at, 0.0);
    }
    return sum / 48.0;
}
