
// Linear light from a Rec. 709 encoded value, and back. Past 1 the power
// segment carries on, so a highlight past white keeps its place.
fn to_light(encoded: vec3<f32>) -> vec3<f32> {
    let e = max(encoded, vec3<f32>(0.0));
    return select(pow((e + 0.099) / 1.099, vec3<f32>(1.0 / 0.45)), e / 4.5, e < vec3<f32>(0.081));
}

fn to_encoded(light: vec3<f32>) -> vec3<f32> {
    let l = max(light, vec3<f32>(0.0));
    return select(1.099 * pow(l, vec3<f32>(0.45)) - 0.099, 4.5 * l, l < vec3<f32>(0.018));
}

// Light past a colour's coverage: what a block that adds light lays on
// where the picture is thin or clear, as a glow's halo past a shape's edge.
// The part over the clear share, 1 - alpha, is light of its own; the rest
// stays with the surface, past white if it is brighter than white.
fn spill(c: vec4<f32>) -> vec3<f32> {
    let a = clamp(c.a, 0.0, 1.0);
    return max(c.rgb - vec3<f32>(a), vec3<f32>(0.0)) * (1.0 - a);
}

// A premultiplied colour from one side to the other. The surface is
// converted through its straight colour; light of its own is converted as
// it is, so a halo over a clear picture keeps the brightness it has over
// black. Coverage is untouched.
fn light_of(c: vec4<f32>) -> vec4<f32> {
    let own = spill(c);
    var surface = vec3<f32>(0.0);
    if (c.a > 0.0) {
        surface = to_light((c.rgb - own) / c.a) * c.a;
    }
    return vec4<f32>(surface + to_light(own), max(c.a, 0.0));
}

// Coverage, then, rises to the brightest channel of light of its own, so
// light past the picture's edge shows wherever the picture lands.
fn encoded_of(c: vec4<f32>) -> vec4<f32> {
    let own = spill(c);
    var surface = vec3<f32>(0.0);
    if (c.a > 0.0) {
        surface = to_encoded((c.rgb - own) / c.a) * c.a;
    }
    return covered(vec4<f32>(surface + to_encoded(own), max(c.a, 0.0)));
}

// Coverage at least the brightest channel, up to 1: light laid where the
// picture is clear becomes picture there.
fn covered(c: vec4<f32>) -> vec4<f32> {
    let top = min(max(c.r, max(c.g, c.b)), 1.0);
    return vec4<f32>(c.rgb, max(c.a, top));
}

// What the canvas can hold: alpha from 0 to 1, no channel above it. Light
// past coverage is shown, not dropped: coverage rises to it first.
fn held(c: vec4<f32>) -> vec4<f32> {
    let a = clamp(covered(c).a, 0.0, 1.0);
    return vec4<f32>(clamp(c.rgb, vec3<f32>(0.0), vec3<f32>(a)), a);
}
