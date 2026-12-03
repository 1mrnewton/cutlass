fn rainbow(h: f32) -> vec3<f32> {
    return 0.5 + 0.5 * cos(TAU * (vec3<f32>(h) + vec3<f32>(0.0, 0.33, 0.67)));
}

// The picture's light around `uv`, out to `reach`: a disc takes the
// colour of the brightest light it finds, as a lens spreads a lamp or a
// window into a disc, and is as bright as that light; it is faint where
// the picture is dark all round.
fn bokeh_light(uv: vec2<f32>, reach: vec2<f32>) -> vec3<f32> {
    var colour = vec3<f32>(0.0);
    var weight = 0.0;
    var brightest = 0.0;
    for (var i = 0; i < 9; i = i + 1) {
        var at = uv;
        if (i > 0) {
            let a = f32(i) * TAU / 8.0;
            at = uv + vec2<f32>(cos(a), sin(a)) * reach;
        }
        let seen = fetch(at).rgb;
        let lum = dot(seen, vec3<f32>(0.2126, 0.7152, 0.0722));
        let w = lum * lum * lum + 0.0001;
        colour = colour + seen * w;
        weight = weight + w;
        brightest = max(brightest, lum);
    }
    colour = colour / weight;
    let top = max(colour.r, max(colour.g, colour.b));
    return colour / max(top, 0.04) * (0.1 + 0.9 * smoothstep(0.08, 0.55, brightest));
}

// One depth of out-of-focus discs: a grid of cells, a disc in some.
// `shift` is how far `p` was moved, so a disc finds the picture under it.
fn bokeh_discs(p: vec2<f32>, shift: f32, cells: f32, sd: f32) -> vec3<f32> {
    let time = fx.a.y;
    let fill = fx.a.w;
    let size = fx.b.x;
    let tint = fx.b.zwx;
    let g = p * cells;
    let id = floor(g);
    var sum = vec3<f32>(0.0);
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let cell = id + vec2<f32>(f32(dx), f32(dy));
            let h = hash22(cell + sd);
            let h2 = hash22(cell * 1.9 + sd + 7.0);
            if (h2.x > 0.5 * fill) {
                continue;
            }
            let wander = vec2<f32>(
                sin(time * (0.2 + 0.3 * h.x) + h.y * TAU),
                cos(time * (0.17 + 0.25 * h.y) + h.x * TAU),
            );
            let at = cell + 0.5 + (h - 0.5) * 0.6 + 0.14 * wander;
            let r = (0.16 + 0.3 * h2.y) * size;
            let d = length(g - at);
            let disc = 1.0 - smoothstep(r - 0.035, r, d);
            // A real out-of-focus disc is a little brighter at its rim.
            let rim = 0.55 + 0.45 * smoothstep(r * 0.55, r, d);
            let breathe = mix(0.35, 1.0, 0.5 + 0.5 * sin(time * (0.5 + h.x) + h2.y * TAU));
            var colour = mix(vec3<f32>(tint.x, tint.y, fx.c.x), rainbow(h.y), fx.b.y);
            if (fx.c.y > 0.0) {
                let shape = frame_shape();
                let under = (at / cells - vec2<f32>(shift)) / shape;
                let reach = vec2<f32>(r * 1.5 / cells) / shape;
                colour = mix(colour, bokeh_light(under, reach), fx.c.y);
            }
            sum = sum + colour * disc * rim * breathe;
        }
    }
    return sum;
}

// amount, time, seed, fill | size, colours, red, green | blue, scene
fn bokeh(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    if (fx.a.x <= 0.0) {
        return c;
    }
    let seed = fx.a.z;
    let p = uv * frame_shape();
    let light = bokeh_discs(p, 0.0, 2.6, seed * 3.7) * 0.5
        + bokeh_discs(p + 5.0, 5.0, 4.5, seed * 9.1 + 20.0) * 0.7
        + bokeh_discs(p + 9.0, 9.0, 8.0, seed * 5.3 + 60.0) * 0.6;
    return screened(c, light * fx.a.x);
}
