fn grade(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    var rgb = straight(c) + vec3<f32>(fx.a.x);
    rgb = (rgb - vec3<f32>(0.5)) * fx.a.y + vec3<f32>(0.5);
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    rgb = mix(vec3<f32>(luma), rgb, fx.a.z);
    return premultiplied(rgb, c.a);
}
