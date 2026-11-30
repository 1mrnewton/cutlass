fn zoom_blur(uv: vec2<f32>) -> vec4<f32> {
    let centre = vec2<f32>(0.5) + fx.a.yz;
    let toward = (centre - uv) * fx.a.x;
    var sum = vec4<f32>(0.0);
    for (var k = 0; k < 32; k = k + 1) {
        sum = sum + fetch(uv + toward * (f32(k) / 31.0));
    }
    return sum / 32.0;
}
