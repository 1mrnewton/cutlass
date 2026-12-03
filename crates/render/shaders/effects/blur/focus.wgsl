fn focus(uv: vec2<f32>) -> vec4<f32> {
    let kind = u32(fx.a.y + 0.5);
    let p = from_point(uv, vec2<f32>(0.0));
    let sharp = fx.a.z * 0.5;
    var weight = 0.0;
    if (kind == 0u) {
        weight = smoothstep(sharp, sharp + 0.25, abs(uv.y - 0.5 - fx.a.w));
    } else {
        weight = smoothstep(sharp, sharp + 0.4, length(p));
    }
    var sum = vec4<f32>(0.0);
    if (kind == 2u) {
        // Taps along an arc around the middle.
        let spin = radians(fx.b.x) * weight * min(fx.a.x * 10.0, 1.0);
        for (var k = -16; k <= 16; k = k + 1) {
            let a = spin * f32(k) / 16.0;
            let q = vec2<f32>(p.x * cos(a) - p.y * sin(a), p.x * sin(a) + p.y * cos(a));
            sum = sum + fetch(to_uv(q, vec2<f32>(0.0)));
        }
        return sum / 33.0;
    }
    // The blur's radius here, in pixels. A wide one is taken from `other`,
    // the picture made `shrink` times smaller, so its taps stay close
    // enough to blend instead of showing as copies; a narrow one from the
    // picture itself, whose 48 taps are at most two pixels apart up to
    // eight pixels out. The two cross over from four to eight pixels.
    let wide = fx.a.x * weight * min(fx.size.x, fx.size.y);
    let reach = wide / fx.size;
    let shrink = max(fx.b.y, 1.0);
    let coarse = select(0.0, smoothstep(4.0, 8.0, wide), shrink > 1.0);
    if (coarse < 1.0) {
        sum = disc(source, uv, reach) * (1.0 - coarse);
    }
    if (coarse > 0.0) {
        sum = sum + disc(other, uv, reach) * coarse;
    }
    return sum;
}
