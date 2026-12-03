fn hue(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let rgb = straight(c);
    // Turn about the grey axis, keeping brightness.
    let turn = radians(fx.a.x);
    let k = vec3<f32>(0.57735);
    let cs = cos(turn);
    let turned = rgb * cs + cross(k, rgb) * sin(turn) + k * dot(k, rgb) * (1.0 - cs);
    return premultiplied(turned, c.a);
}
