@group(0) @binding(0) var<uniform> retouch: Retouch;
@group(0) @binding(1) var retouch_picture: texture_2d<f32>;
@group(0) @binding(2) var retouch_first: texture_2d<f32>;
@group(0) @binding(3) var retouch_second: texture_2d<f32>;

struct Out {
    @builtin(position) position: vec4<f32>,
};

struct Two {
    @location(0) first: vec4<f32>,
    @location(1) second: vec4<f32>,
};

@vertex
fn vs(@builtin(vertex_index) index: u32) -> Out {
    let x = f32((index << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(index & 2u) * 2.0 - 1.0;
    var out: Out;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

// The mean of each of eight values within its own radius, `d` running
// along one axis; `across` reads the picture's taps, else the first pass's
// two fours. See `box_mean` in retouch.rs.
fn retouch_box(p: vec2<f32>, grow: f32, across: bool) -> Two {
    var out: Two;
    out.first = vec4<f32>(0.0);
    out.second = vec4<f32>(0.0);
    let k = retouch_owner(p, grow);
    if (k < 0) {
        return out;
    }
    let f = retouch_face(k);
    let smooth_reach = f.radii.x;
    let spot_reach = f.radii.y;
    let wide = f.radii.z;
    let size = vec2<i32>(retouch_size());
    let x = i32(p.x);
    let y = i32(p.y);
    var sum0 = vec4<f32>(0.0);
    var sum1 = vec4<f32>(0.0);
    var count0 = vec4<f32>(0.0);
    var count1 = 0.0;
    for (var d = -wide; d <= wide; d = d + 1) {
        var at = vec2<i32>(x, y + d);
        var limit = size.y;
        var along = y + d;
        if (across) {
            at = vec2<i32>(x + d, y);
            limit = size.x;
            along = x + d;
        }
        if (along < 0 || along >= limit) {
            continue;
        }
        var a = vec4<f32>(0.0);
        var b = vec4<f32>(0.0);
        if (across) {
            let taps = retouch_taps(retouch_straight(textureLoad(retouch_picture, at, 0)));
            a = taps[0];
            b = taps[1];
        } else {
            a = textureLoad(retouch_first, at, 0);
            b = textureLoad(retouch_second, at, 0);
        }
        let ad = abs(d);
        let in_smooth = select(0.0, 1.0, ad <= smooth_reach);
        let in_spot = select(0.0, 1.0, ad <= spot_reach);
        let reach = vec4<f32>(in_smooth, in_smooth, in_spot, in_smooth);
        sum0 = sum0 + a * reach;
        count0 = count0 + reach;
        sum1 = sum1 + b;
        count1 = count1 + 1.0;
    }
    out.first = select(vec4<f32>(0.0), sum0 / max(count0, vec4<f32>(1.0)), count0 > vec4<f32>(0.0));
    if (count1 > 0.0) {
        out.second = sum1 / count1;
    }
    return out;
}

@fragment
fn fs_across(in: Out) -> Two {
    return retouch_box(in.position.xy, 2.0, true);
}

@fragment
fn fs_down(in: Out) -> Two {
    return retouch_box(in.position.xy, 1.0, false);
}

@fragment
fn fs_finish(in: Out) -> @location(0) vec4<f32> {
    let at = vec2<i32>(in.position.xy);
    let own = textureLoad(retouch_picture, at, 0);
    let p = in.position.xy;
    let k = retouch_owner(p, 0.0);
    if (k < 0) {
        return own;
    }
    let c = retouch_straight(own);
    if (c.a <= 0.0) {
        return own;
    }
    let rgb = retouch_touched(
        retouch_face(k),
        p,
        c.rgb,
        textureLoad(retouch_first, at, 0),
        textureLoad(retouch_second, at, 0),
    );
    // Half away from zero, as the CPU rounds to bytes.
    let bytes = clamp(floor(rgb * c.a * 255.0 + vec3<f32>(0.5)), vec3<f32>(0.0), vec3<f32>(255.0));
    return vec4<f32>(bytes / 255.0, own.a);
}
