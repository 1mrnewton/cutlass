fn rays(uv: vec2<f32>) -> vec4<f32> {
    let base = fetch(uv);
    let toward = (vec2<f32>(0.5) + fx.a.yz - uv) * fx.a.w;
    var light = vec3<f32>(0.0);
    for (var k = 0; k < 40; k = k + 1) {
        let t = f32(k) / 39.0;
        let c = fetch(uv + toward * t);
        light = light + max(straight(c) - vec3<f32>(fx.b.x), vec3<f32>(0.0)) * c.a * (1.0 - t);
    }
    return covered(vec4<f32>(base.rgb + light / 10.0 * fx.a.x, base.a));
}
