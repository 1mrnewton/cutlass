// One bank of fog: clouds bent by slower clouds.
fn fog_bank(p: vec2<f32>, z: f32, sd: f32) -> f32 {
    let w = vec2<f32>(
        fbm3(vec3<f32>(p * 0.8 + sd, z), 3),
        fbm3(vec3<f32>(p * 0.8 + sd + 31.0, z), 3),
    ) - 0.5;
    return fbm3(vec3<f32>(p + w * 1.1, z * 1.6 + sd), 5);
}

// amount, time, seed, fill | scale, wind_x, wind_y, ground | red, green, blue
fn fog(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0) {
        return c;
    }
    let t = fx.a.y;
    let seed = fx.a.z;
    let wind = fx.b.yz;
    let p = uv * frame_shape() * 1.6 / max(fx.b.x, 0.01);
    let z = t * 0.06;
    // A far bank and a near one: the near one is bigger and faster.
    let back = fog_bank(p * 1.5 - wind * t * 0.025, z, seed * 7.1);
    let front = fog_bank(p * 0.8 - wind * t * 0.06 + 9.0, z * 1.3, seed * 3.3 + 50.0);
    let edge = 0.62 - 0.3 * fx.a.w;
    let v = smoothstep(edge, edge + 0.35, back) * 0.6 + smoothstep(edge, edge + 0.4, front) * 0.7;
    let lie = mix(1.0, smoothstep(0.25, 1.0, uv.y + (front - 0.5) * 0.3), fx.b.w);
    return screened(c, fx.c.xyz * clamp(v * lie * fx.a.x * 0.55, 0.0, 1.0));
}
