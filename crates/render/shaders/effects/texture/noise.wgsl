fn noise(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let pixel = vec2<u32>(uv * fx.size);
    let grain = (rand(pixel.x, pixel.y, u32(fx.a.y)) - 0.5) * fx.a.x;
    return vec4<f32>(clamp(c.rgb + vec3<f32>(grain * c.a), vec3<f32>(0.0), vec3<f32>(c.a)), c.a);
}
