fn motion_blur(uv: vec2<f32>) -> vec4<f32> {
    let turn = radians(fx.a.y);
    let reach = fx.a.x * min(fx.size.x, fx.size.y);
    let step = vec2<f32>(cos(turn), -sin(turn)) * reach / fx.size / 16.0;
    var sum = vec4<f32>(0.0);
    for (var k = -16; k <= 16; k = k + 1) {
        sum = sum + fetch(uv + step * f32(k));
    }
    return sum / 33.0;
}
