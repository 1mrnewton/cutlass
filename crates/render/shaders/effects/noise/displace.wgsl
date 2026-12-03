// What the picture shows at `uv` once moved: a reflection past the frame
// (edge 0), the far side (1) or nothing (2).
fn fetch_past_edge(uv: vec2<f32>, edge: f32) -> vec4<f32> {
    let how = u32(round(edge));
    if (how == 1u) {
        return fetch(fract(uv));
    }
    if (how == 2u && (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)))) {
        return vec4<f32>(0.0);
    }
    return fetch(uv);
}

// The picture moved by a map. a: amount, along, direction, kind. b: size,
// detail, time, seed. c: x, y, stretch, angle. d: edge. code.y 2 moves by
// the block's own noise; otherwise `other` is the map, 1 when it holds
// encoded values.
fn displace(uv: vec2<f32>) -> vec4<f32> {
    if (fx.a.x <= 0.0) {
        return fetch(uv);
    }
    let along = fx.a.y > 0.5;
    var push = vec2<f32>(0.0);
    if (fx.code.y == 2u) {
        let first = noise_grey(uv, fx.a.w, fx.b.x, fx.b.y, fx.b.z, fx.b.w, fx.c.xy, fx.c.z, fx.c.w);
        if (along) {
            push = vec2<f32>(first, first);
        } else {
            // A second noise from a far seed, for the push down.
            let second = noise_grey(uv, fx.a.w, fx.b.x, fx.b.y, fx.b.z, fx.b.w + 211.7, fx.c.xy, fx.c.z, fx.c.w);
            push = vec2<f32>(first, second);
        }
    } else {
        var map = textureSampleLevel(other, linear_sampler, uv, 0.0);
        if (fx.code.y == 0u) {
            map = encoded_of(map);
        }
        let rgb = straight(map);
        if (along) {
            push = vec2<f32>(luma(rgb));
        } else {
            push = rgb.rg;
        }
    }
    var way = (push - vec2<f32>(0.5)) * 2.0;
    if (along) {
        let d = radians(fx.a.z);
        way = vec2<f32>(cos(d), sin(d)) * way.x;
    }
    // From shorter sides to the frame's own shares.
    let moved = way * fx.a.x * min(fx.size.x, fx.size.y) / fx.size;
    return fetch_past_edge(uv + moved, fx.d.x);
}
