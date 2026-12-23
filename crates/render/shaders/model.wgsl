// A 3D model's triangles, in linear light. What is written is premultiplied
// and within 0 to 1, so that the samples of a pixel, and one see-through
// surface over another, mix as light does. `model_final.wgsl` turns the
// finished picture into the canvas's colours.

struct View {
    // A point (x, y, z) in the camera's frame, w = -z ahead of it, is drawn
    // at clip.xy * (x, y) + clip.zw * w.
    clip: vec4<f32>,
    // Toward the light in the camera's frame, and its strength.
    sun: vec4<f32>,
    // Light from all round, and the depth nothing nearer is drawn at.
    sky: f32,
    near: f32,
    pad: vec2<f32>,
};

struct Part {
    // Rows that take a point of the mesh to the camera's frame.
    place: array<vec4<f32>, 3>,
    // Rows that turn a normal of the mesh the same way.
    turn: array<vec4<f32>, 3>,
    color: vec4<f32>,
    // Rows that take the mesh's coordinates to the texture's.
    uv: array<vec4<f32>, 2>,
    // Which coordinates, or -1 for no texture; the least alpha shown; 1 for
    // a surface no light falls on; 1 where the part is mirrored, so that its
    // front runs clockwise.
    kind: vec4<f32>,
};

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> part: Part;
@group(1) @binding(0) var color_map: texture_2d<f32>;
@group(1) @binding(1) var color_sampler: sampler;

struct Vertex {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) uv: vec4<f32>,
    @location(3) color: vec4<f32>,
};

struct Point {
    @builtin(position) position: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
};

@vertex
fn vs(vertex: Vertex) -> Point {
    let at = vec4<f32>(vertex.position, 1.0);
    let seen = vec3<f32>(dot(part.place[0], at), dot(part.place[1], at), dot(part.place[2], at));
    let ahead = -seen.z;
    var out: Point;
    // The depth is near / ahead: 1 at the near plane, down to 0 far away,
    // which is where floating point has the most room. Past the near plane,
    // and behind the camera, it is over 1, so the triangle is cut there.
    out.position = vec4<f32>(view.clip.xy * seen.xy + view.clip.zw * ahead, view.near, ahead);
    let n = vertex.normal.xyz;
    out.normal = vec3<f32>(
        dot(part.turn[0].xyz, n),
        dot(part.turn[1].xyz, n),
        dot(part.turn[2].xyz, n),
    );
    let uv = vec3<f32>(select(vertex.uv.xy, vertex.uv.zw, part.kind.x > 0.5), 1.0);
    out.uv = vec2<f32>(dot(part.uv[0].xyz, uv), dot(part.uv[1].xyz, uv));
    out.color = vertex.color * part.color;
    return out;
}

// The surface's own colour, straight alpha.
fn surface(in: Point) -> vec4<f32> {
    let texel = textureSample(color_map, color_sampler, in.uv);
    return in.color * select(vec4<f32>(1.0), texel, part.kind.x >= 0.0);
}

fn lit(in: Point, color: vec3<f32>, front: bool) -> vec3<f32> {
    let length = length(in.normal);
    var normal = in.normal / max(length, 1e-20);
    // The back of a surface seen from both sides faces the viewer too.
    if front == (part.kind.w > 0.5) {
        normal = -normal;
    }
    let sun = view.sun.w * max(dot(normal, view.sun.xyz), 0.0);
    let light = select(view.sky + sun, 1.0, part.kind.z > 0.5);
    return clamp(color * light, vec3<f32>(0.0), vec3<f32>(1.0));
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
    let count = covered(color.a, part.kind.y);
    if count == 0u {
        discard;
    }
    var masks = array<u32, 5>(0u, 1u, 9u, 11u, 15u);
    var out: Masked;
    out.color = vec4<f32>(lit(in, color.rgb, front), 1.0);
    out.samples = masks[count];
    return out;
}

@fragment
fn fs_blend(in: Point, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let color = surface(in);
    let alpha = clamp(color.a, 0.0, 1.0);
    return vec4<f32>(lit(in, color.rgb, front) * alpha, alpha);
}
