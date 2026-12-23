// A 3D model's triangles, in linear light. What is written is premultiplied
// and within 0 to 1, so that the samples of a pixel, and one see-through
// surface over another, mix as light does. `model_final.wgsl` turns the
// finished picture into the canvas's colours.
//
// Surfaces are the format's: a base colour that is matt or metal, with a
// shine as wide as it is rough. All the light on them is the room's, from the
// cube maps `model_room.wgsl` draws.

struct View {
    // A point (x, y, z) in the camera's frame, w = -z ahead of it, is drawn
    // at clip.xy * (x, y) + clip.zw * w.
    clip: vec4<f32>,
    // The depth nothing nearer is drawn at, and how much of its shine a
    // surface that is no metal keeps.
    near: f32,
    shine: f32,
    pad: vec2<f32>,
    // Rows that take a direction in the camera's frame to the room's, and to
    // the one the main light is kept in.
    room: array<vec4<f32>, 3>,
    key: array<vec4<f32>, 3>,
};

struct Part {
    // Rows that take a point of the mesh to the camera's frame. Joints move
    // a point out of the mesh into the model first, and then these go on.
    place: array<vec4<f32>, 3>,
    // Rows that turn a normal of the mesh the same way.
    turn: array<vec4<f32>, 3>,
    // 1 where the mesh has its first and second texture coordinates; 1 where
    // the part is mirrored, so that its front runs clockwise.
    kind: vec4<f32>,
    // Where its joints and weights start in `still`, how many texels of them
    // a vertex has, or 0 for a part no joint moves, where the first joint is
    // in `moving`, and the number of the part's first vertex.
    joints: vec4<u32>,
    // Where its morph targets start in `still`, how many texels a vertex has
    // in each, how many vertices there are, and how many targets show.
    morphs: vec4<u32>,
    // Where the targets that show are listed in `moving`.
    shown: vec4<u32>,
};

// A texture's place on the mesh: rows that take the mesh's coordinates to the
// texture's. The first row's w is which coordinates, or -1 for no texture;
// the second's is how strongly it counts.
struct Use {
    x: vec4<f32>,
    y: vec4<f32>,
};

struct Look {
    color: vec4<f32>,
    // w: 1 for a surface no light falls on.
    glow: vec4<f32>,
    // How much of a metal it is, how rough, and the least alpha shown.
    kind: vec4<f32>,
    color_use: Use,
    surface_use: Use,
    normal_use: Use,
    shade_use: Use,
    glow_use: Use,
};

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> part: Part;
// What bends the vertices, as `model_bend.rs` lays it out: what the file says
// of each, and what this frame's pose does to the joints and targets.
@group(0) @binding(2) var still: texture_2d<u32>;
@group(0) @binding(3) var moving: texture_2d<u32>;

@group(1) @binding(0) var<uniform> look: Look;
@group(1) @binding(1) var color_map: texture_2d<f32>;
@group(1) @binding(2) var color_sampler: sampler;
@group(1) @binding(3) var surface_map: texture_2d<f32>;
@group(1) @binding(4) var surface_sampler: sampler;
@group(1) @binding(5) var normal_map: texture_2d<f32>;
@group(1) @binding(6) var normal_sampler: sampler;
@group(1) @binding(7) var shade_map: texture_2d<f32>;
@group(1) @binding(8) var shade_sampler: sampler;
@group(1) @binding(9) var glow_map: texture_2d<f32>;
@group(1) @binding(10) var glow_sampler: sampler;

// What a mirror and a matt surface get from the room and from its main
// light, and how much of it a surface sends back.
@group(2) @binding(0) var room_shine: texture_cube<f32>;
@group(2) @binding(1) var key_shine: texture_cube<f32>;
@group(2) @binding(2) var room_glow: texture_cube<f32>;
@group(2) @binding(3) var key_glow: texture_cube<f32>;
@group(2) @binding(4) var shares: texture_2d<f32>;
@group(2) @binding(5) var smooth_sampler: sampler;

struct Vertex {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) uv: vec4<f32>,
    @location(3) color: vec4<f32>,
    @location(4) tangent: vec4<f32>,
};

struct Point {
    @builtin(position) position: vec4<f32>,
    // In the camera's frame.
    @location(0) seen: vec3<f32>,
    // In the mesh's space, or in the model's when joints have moved it.
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec4<f32>,
    @location(4) color: vec4<f32>,
};

fn unit(v: vec3<f32>) -> vec3<f32> {
    return v / max(length(v), 1e-20);
}

fn of_still(at: u32) -> vec4<u32> {
    let row = textureDimensions(still).x;
    return textureLoad(still, vec2<u32>(at % row, at / row), 0);
}

fn of_moving(at: u32) -> vec4<u32> {
    let row = textureDimensions(moving).x;
    return textureLoad(moving, vec2<u32>(at % row, at / row), 0);
}

// `vertex`, the one numbered `own` of the part, with the targets that show
// added to it.
fn morphed(vertex: Vertex, own: u32) -> Vertex {
    var out = vertex;
    if part.morphs.w == 0u {
        return out;
    }
    for (var i = 0u; i < part.morphs.w; i++) {
        let two = of_moving(part.shown.x + i / 2u);
        let target_weight = select(two.xy, two.zw, (i & 1u) == 1u);
        let weight = bitcast<f32>(target_weight.y);
        let at = part.morphs.x + (target_weight.x * part.morphs.z + own) * part.morphs.y;
        out.position += weight * bitcast<vec3<f32>>(of_still(at).xyz);
        if part.morphs.y > 1u {
            let turn = weight * bitcast<vec3<f32>>(of_still(at + 1u).xyz);
            out.normal += vec4<f32>(turn, 0.0);
        }
        if part.morphs.y > 2u {
            let turn = weight * bitcast<vec3<f32>>(of_still(at + 2u).xyz);
            out.tangent += vec4<f32>(turn, 0.0);
        }
    }
    out.normal = vec4<f32>(unit(out.normal.xyz), 0.0);
    return out;
}

// `vertex` moved by the mean of its joints, each counted as it is weighted.
fn jointed(vertex: Vertex, own: u32) -> Vertex {
    var out = vertex;
    if part.joints.y == 0u {
        return out;
    }
    var x = vec4<f32>();
    var y = vec4<f32>();
    var z = vec4<f32>();
    var all = 0.0;
    for (var i = 0u; i < part.joints.y * 4u; i++) {
        let four = of_still(part.joints.x + own * part.joints.y + i / 4u);
        let two = select(four.xz, four.yw, (i & 2u) == 2u);
        let pair = select(two & vec2<u32>(0xffffu), two >> vec2<u32>(16u), (i & 1u) == 1u);
        if pair.y == 0u {
            continue;
        }
        let weight = f32(pair.y);
        let at = part.joints.z + pair.x * 3u;
        x += weight * bitcast<vec4<f32>>(of_moving(at));
        y += weight * bitcast<vec4<f32>>(of_moving(at + 1u));
        z += weight * bitcast<vec4<f32>>(of_moving(at + 2u));
        all += weight;
    }
    // The weights are rounded; what they add up to is taken out again.
    x /= all;
    y /= all;
    z /= all;
    let at = vec4<f32>(vertex.position, 1.0);
    out.position = vec3<f32>(dot(x, at), dot(y, at), dot(z, at));

    // A normal turns as the surface it stands on does, which for one that is
    // stretched is not how a line along the surface turns. The size of the
    // joints is taken out first: a file in small units has tiny ones.
    let widest = max(max(length(x.xyz), length(y.xyz)), max(length(z.xyz), 1e-30));
    let a = x.xyz / widest;
    let b = y.xyz / widest;
    let c = z.xyz / widest;
    let side = select(1.0, -1.0, dot(a, cross(b, c)) < 0.0);
    let n = vertex.normal.xyz;
    let turned = side * vec3<f32>(dot(cross(b, c), n), dot(cross(c, a), n), dot(cross(a, b), n));
    // One pressed flat along its normal has none; it keeps the one it had.
    if dot(turned, turned) > 1e-12 {
        out.normal = vec4<f32>(unit(turned), 0.0);
    }
    let t = vertex.tangent.xyz;
    let along = unit(vec3<f32>(dot(a, t), dot(b, t), dot(c, t)));
    out.tangent = vec4<f32>(along, vertex.tangent.w * side);
    return out;
}

@vertex
fn vs(file: Vertex, @builtin(vertex_index) index: u32) -> Point {
    let own = index - part.joints.w;
    let vertex = jointed(morphed(file, own), own);
    let at = vec4<f32>(vertex.position, 1.0);
    let seen = vec3<f32>(dot(part.place[0], at), dot(part.place[1], at), dot(part.place[2], at));
    let ahead = -seen.z;
    var out: Point;
    // The depth is near / ahead: 1 at the near plane, down to 0 far away,
    // which is where floating point has the most room. Past the near plane,
    // and behind the camera, it is over 1, so the triangle is cut there.
    out.position = vec4<f32>(view.clip.xy * seen.xy + view.clip.zw * ahead, view.near, ahead);
    out.seen = seen;
    out.normal = vertex.normal.xyz;
    out.tangent = vertex.tangent;
    out.uv = vertex.uv;
    out.color = vertex.color * look.color;
    return out;
}

// Whether the texture of `used` is on this part.
fn on(used: Use) -> bool {
    return used.x.w >= 0.0 && select(part.kind.x, part.kind.y, used.x.w > 0.5) > 0.5;
}

fn place_of(used: Use, uv: vec4<f32>) -> vec2<f32> {
    let own = vec3<f32>(select(uv.xy, uv.zw, used.x.w > 0.5), 1.0);
    return vec2<f32>(dot(used.x.xyz, own), dot(used.y.xyz, own));
}

// The surface's own colour, straight alpha.
fn surface(in: Point) -> vec4<f32> {
    if !on(look.color_use) {
        return in.color;
    }
    return in.color * textureSample(color_map, color_sampler, place_of(look.color_use, in.uv));
}

fn faced(rows: array<vec4<f32>, 3>, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(rows[0].xyz, v), dot(rows[1].xyz, v), dot(rows[2].xyz, v));
}

// The way light past what a screen shows is held in it. Up to KNEE nothing
// changes, so a colour in an even light stays that colour. Past it the
// brightest part nears 1 without reaching it, the other two follow so that
// the hue stays, and the more there was too much the whiter it gets, as a
// lamp does.
const KNEE = 0.8;

fn held(light: vec3<f32>) -> vec3<f32> {
    let peak = max(max(light.r, light.g), light.b);
    if peak <= KNEE {
        return light;
    }
    let shown = 1.0 - (1.0 - KNEE) * exp(-(peak - KNEE) / (1.0 - KNEE));
    let over = peak - shown;
    return mix(light * (shown / peak), vec3<f32>(shown), over / (over + 6.0));
}

fn lit(in: Point, color: vec3<f32>, front: bool) -> vec3<f32> {
    // Every texture is read before anything branches on a pixel's own value.
    var metal = look.kind.x;
    var rough = look.kind.y;
    if on(look.surface_use) {
        let at = place_of(look.surface_use, in.uv);
        let texel = textureSample(surface_map, surface_sampler, at);
        rough *= texel.g;
        metal *= texel.b;
    }
    var open = 1.0;
    if on(look.shade_use) {
        let at = place_of(look.shade_use, in.uv);
        let texel = textureSample(shade_map, shade_sampler, at);
        open = 1.0 + look.shade_use.y.w * (texel.r - 1.0);
    }
    var glow = look.glow.rgb;
    if on(look.glow_use) {
        glow *= textureSample(glow_map, glow_sampler, place_of(look.glow_use, in.uv)).rgb;
    }

    // The slope is put on in the mesh's own space and turned with it, so a
    // part stretched or mirrored bends light as its true surface would.
    let smooth_normal = unit(in.normal);
    var bent = smooth_normal;
    var uneven = 0.0;
    if on(look.normal_use) {
        let at = place_of(look.normal_use, in.uv);
        let texel = textureSample(normal_map, normal_sampler, at);
        let along = in.tangent.xyz - smooth_normal * dot(smooth_normal, in.tangent.xyz);
        let tangent = unit(along);
        let across = cross(smooth_normal, tangent) * select(-1.0, 1.0, in.tangent.w > 0.0);
        let strength = look.normal_use.y.w;
        let slope = (texel.xyz * 2.0 - 1.0) * vec3<f32>(strength, strength, 1.0);
        let whole = tangent * slope.x + across * slope.y + smooth_normal * slope.z;
        if dot(along, along) > 1e-8 && dot(whole, whole) > 1e-12 {
            bent = whole;
        }
        uneven = (1.0 - texel.a) * strength;
    }
    var normal = unit(faced(part.turn, bent));
    // Slopes finer than a pixel, of the map and of the mesh, spread the shine
    // as wide as they are apart; drawn as they fall they would sparkle.
    let dx = dpdx(normal);
    let dy = dpdy(normal);
    let apart = min(0.5 * (dot(dx, dx) + dot(dy, dy)), 0.18) + 2.0 * uneven * uneven;
    // The back of a surface seen from both sides faces the viewer too.
    if front == (part.kind.z > 0.5) {
        normal = -normal;
    }
    if look.glow.w > 0.5 {
        return clamp(color, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    let spread = clamp(rough * rough, 0.0, 1.0);
    rough = sqrt(sqrt(min(spread * spread + apart, 1.0)));
    let viewer = -unit(in.seen);
    let facing = clamp(dot(normal, viewer), 0.0, 1.0);
    let mirrored = reflect(-viewer, normal);

    // What is sent back at once, and by facets that light met twice. What is
    // not goes into the surface and comes out in its colour, but for metal.
    let share = textureSampleLevel(
        shares, smooth_sampler, (vec2<f32>(facing, rough) * 63.0 + 0.5) / 64.0, 0.0
    ).rg;
    let own = mix(vec3<f32>(0.04 * view.shine), color, metal);
    let edge = mix(view.shine, 1.0, metal);
    let once = own * share.x + edge * share.y;
    let sent = once * (1.0 + own * (1.0 / max(share.x + share.y, 1e-3) - 1.0));
    let kept = max(1.0 - max(max(sent.r, sent.g), sent.b), 0.0);
    let matt = color * (1.0 - metal) * kept;

    let level = pow(rough, 0.8) * 5.0;
    let shine = textureSampleLevel(room_shine, smooth_sampler, faced(view.room, mirrored), level).rgb
        + textureSampleLevel(key_shine, smooth_sampler, faced(view.key, mirrored), level).rgb;
    let falls = textureSampleLevel(room_glow, smooth_sampler, faced(view.room, normal), 0.0).rgb
        + textureSampleLevel(key_glow, smooth_sampler, faced(view.key, normal), 0.0).rgb;
    // A hollow sees less of the room, and a rough one mirrors more of it.
    let clear = clamp(mix(1.0, open, 0.5 + 0.5 * rough), 0.0, 1.0);
    return held(sent * shine * clear + matt * falls * open + glow);
}

@fragment
fn fs_solid(in: Point, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    return vec4<f32>(lit(in, surface(in).rgb, front), 1.0);
}

struct Masked {
    @location(0) color: vec4<f32>,
    @builtin(sample_mask) samples: u32,
};

// How many of a pixel's four samples a cut-out covers: all or none, but for
// the pixel its edge runs through.
fn covered(alpha: f32, cutoff: f32) -> u32 {
    let soft = fwidth(alpha);
    if soft < 1e-4 || (alpha >= 1.0 && cutoff <= 1.0) {
        return select(0u, 4u, alpha >= cutoff);
    }
    return u32(clamp((alpha - cutoff) / soft + 0.5, 0.0, 1.0) * 4.0 + 0.5);
}

@fragment
fn fs_mask(in: Point, @builtin(front_facing) front: bool) -> Masked {
    let color = surface(in);
    let light = lit(in, color.rgb, front);
    let count = covered(color.a, look.kind.z);
    if count == 0u {
        discard;
    }
    var masks = array<u32, 5>(0u, 1u, 9u, 11u, 15u);
    var out: Masked;
    out.color = vec4<f32>(light, 1.0);
    out.samples = masks[count];
    return out;
}

@fragment
fn fs_blend(in: Point, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let color = surface(in);
    let alpha = clamp(color.a, 0.0, 1.0);
    return vec4<f32>(lit(in, color.rgb, front) * alpha, alpha);
}

// The model from straight below, for the shadow it lays on the ground (see
// `model_ground.wgsl`). `part.place` takes a point to where it is on the
// shadow's square, and how high it is in the model's box, 0 to 1; the lowest
// surface is the nearest. `view.clip.xy` makes of that its height over the
// ground, in texels of the square.
@vertex
fn vs_under(file: Vertex, @builtin(vertex_index) index: u32) -> Point {
    let own = index - part.joints.w;
    let vertex = jointed(morphed(file, own), own);
    let at = vec4<f32>(vertex.position, 1.0);
    let seen = vec3<f32>(dot(part.place[0], at), dot(part.place[1], at), dot(part.place[2], at));
    var out: Point;
    out.position = vec4<f32>(seen.xy, 0.99 - 0.98 * clamp(seen.z, 0.0, 1.0), 1.0);
    out.seen = seen;
    out.normal = vertex.normal.xyz;
    out.tangent = vertex.tangent;
    out.uv = vertex.uv;
    out.color = vertex.color * look.color;
    return out;
}

// As much of the ground as a surface covers, and that times its height.
fn hides(in: Point, much: f32) -> vec4<f32> {
    let high = max(in.seen.z * view.clip.x + view.clip.y, 0.0);
    return vec4<f32>(much, much * high, 0.0, much);
}

@fragment
fn fs_under_solid(in: Point) -> @location(0) vec4<f32> {
    return hides(in, 1.0);
}

@fragment
fn fs_under_mask(in: Point) -> Masked {
    let count = covered(surface(in).a, look.kind.z);
    if count == 0u {
        discard;
    }
    var masks = array<u32, 5>(0u, 1u, 9u, 11u, 15u);
    var out: Masked;
    out.color = hides(in, 1.0);
    out.samples = masks[count];
    return out;
}

@fragment
fn fs_under_blend(in: Point) -> @location(0) vec4<f32> {
    return hides(in, clamp(surface(in).a, 0.0, 1.0));
}
