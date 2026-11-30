// A kept picture, `other`, over the picture so far, both in light; code.y
// 1 says the kept picture holds encoded values. a.x is the mode: 0 adds,
// 1 screens, 2 multiplies, 3 keeps the lighter, 4 is the kept picture
// itself. a.y mixes from the picture so far to the mode's result.
fn blend(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    var o = textureSampleLevel(other, linear_sampler, uv, 0.0);
    if (fx.code.y == 1u) {
        o = light_of(o);
    }
    var r = o;
    switch (u32(round(fx.a.x))) {
        case 0u: { r = vec4<f32>(c.rgb + o.rgb, c.a); }
        case 1u: {
            // Screen, which past white is an add.
            let lit = clamp(c.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
            r = vec4<f32>(c.rgb + o.rgb * (1.0 - lit), c.a);
        }
        case 2u: {
            // Where the kept picture is clear the picture so far stays.
            let top = o.rgb / max(o.a, 1e-6);
            r = vec4<f32>(c.rgb * mix(vec3<f32>(1.0), top, o.a), c.a);
        }
        case 3u: { r = vec4<f32>(max(c.rgb, o.rgb), c.a); }
        // The kept picture only where the subject is, or only where it is
        // not. Body blocks' WGSL comes after this, in the same module.
        case 5u: { r = mix(c, o, subject_share(uv, false)); }
        case 6u: { r = mix(c, o, 1.0 - subject_share(uv, true)); }
        default: {}
    }
    return mix(c, r, fx.a.y);
}
