// progress, reverse, angle, size | glow, hold, seed, colour
//
// `other` is the drift map: every noise here is a read of it.
const FILAMENT_THREADS: f32 = 6.0;

fn filament(uv: vec2<f32>) -> vec4<f32> {
    let c = fetch(uv);
    let progress = clamp(mix(fx.a.x, 1.0 - fx.a.x, step(0.5, fx.a.y)), 0.0, 1.0);
    if (progress <= 0.0) {
        return c;
    }
    if (progress >= 1.0) {
        return vec4<f32>(0.0);
    }
    let drift = textureSampleLevel(other, linear_sampler, uv, 0.0);
    // How far along the front's way, 0 to 1 whatever the frame's shape.
    let a = radians(fx.a.z);
    let way = vec2<f32>(cos(a), sin(a));
    let reach = dot(abs(way), 0.5 * frame_shape());
    let along = dot(from_middle(uv), way) / reach * 0.5 + 0.5;
    let bright = luma(straight(c));
    let hold = 0.35 * fx.b.y;
    let ragged = along + 0.35 * (drift.b - 0.5) + hold * smoothstep(0.25, 0.9, bright);
    let front = progress * (1.6 + hold) - 0.25;
    let keep = smoothstep(front - 0.03, front + 0.09, ragged);
    let age = clamp(front - along, 0.0, 1.0);
    var light = vec3<f32>(0.0);
    let alive = (1.0 - smoothstep(0.25, 0.95, age - 0.3 * bright)) * (1.0 - smoothstep(0.8, 1.0, progress));
    if (keep < 1.0 && alive > 0.0) {
        for (var k = 0; k < 4; k = k + 1) {
            let f = f32(k);
            // Each layer of threads is pulled its own way by the flow,
            // and finer than the last.
            let pull = turn(drift.rg, f * 1.9);
            let finer = 0.6 + 0.45 * f;
            let at = (uv + pull * (0.1 + 0.45 * age) / frame_shape()) * finer + vec2<f32>(0.37, 0.19) * f;
            let line = thread(textureSampleLevel(other, linear_sampler, at, 0.0).a, FILAMENT_THREADS / max(fx.a.w, 0.01) * finer);
            // Its colour comes along with it from where the picture was.
            let came = fetch(clamp(uv + pull * 0.35 * age / frame_shape(), vec2<f32>(0.0), vec2<f32>(1.0)));
            light = light + came.rgb * (0.35 + 2.6 * smoothstep(0.08, 0.7, luma(came.rgb))) * line;
        }
    }
    light = light * 1.5 * fx.b.x * (1.0 - keep) * alive * emitter_colour(fx.b.w);
    return glowed(c * keep, light);
}
