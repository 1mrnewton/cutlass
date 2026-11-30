// Where a pixel is on the film, in the pixels of a frame 1080 on its
// shorter side: the measure film dirt and tape lines are sized in.
fn film_at(uv: vec2<f32>) -> vec2<f32> {
    return uv * frame_shape() * 1080.0;
}

// One layer of grain specks, about -1 to 1, for one colour layer on one
// frame.
fn grain_specks(at: vec2<f32>, cell: f32, frame: f32, channel: f32, seed: f32) -> f32 {
    let slide = hash22(vec2<f32>(frame * 1.37 + channel * 91.0, seed * 7.13 + cell)) * 4096.0;
    // A frame too small to show a speck draws specks a pixel wide and
    // that much weaker, as many small specks average out in one pixel.
    let shown = max(cell, 1080.0 / min(fx.size.x, fx.size.y) * 0.8);
    let q = at / shown + slide;
    // Two lots of hills, the second turned, so no grid shows.
    let n = vnoise(q) + vnoise(turn(q, 0.9) * 1.31 + 57.0) - 1.0;
    return n * 2.2 * cell / shown;
}

fn grain_layer(at: vec2<f32>, frame: f32, channel: f32) -> f32 {
    let size = fx.a.w;
    let clump = fx.b.x;
    let fine = grain_specks(at, size, frame, channel, fx.a.z);
    let big = grain_specks(at, size * 2.7, frame, channel + 3.0, fx.a.z);
    return (fine + big * clump) / (1.0 + clump * 0.6);
}

// amount, time, seed, size | clump, colour
fn film_grain(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0) {
        return c;
    }
    let frame = film_frame(fx.a.y);
    let at = film_at(uv);
    var g = vec3<f32>(grain_layer(at, frame, 0.0));
    if (fx.b.y > 0.0) {
        let own = vec3<f32>(grain_layer(at, frame, 1.0), grain_layer(at, frame, 2.0), grain_layer(at, frame, 3.0));
        g = mix(g, own, fx.b.y);
    }
    return overlaid(c, clamp(vec3<f32>(0.5) + g * fx.a.x, vec3<f32>(0.0), vec3<f32>(1.0)));
}
