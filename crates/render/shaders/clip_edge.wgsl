// A clip's round corners and border: `cutlass_eval::EdgeField` on the GPU,
// the same arithmetic. Each canvas pixel is taken back to the card, and how
// much of it is inside comes from the distance to the edge over how much
// that changes across the pixel.

struct Edge {
    // The canvas-to-card frame's rows in xyz.
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    // Half the card's size, its corner radius, its border's width.
    card: vec4<f32>,
    // The border's premultiplied colour.
    color: vec4<f32>,
};

@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var<uniform> edge: Edge;

@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32((index << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(index & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

fn weight(at: vec2<f32>) -> f32 {
    return edge.row2.x * at.x + edge.row2.y * at.y + edge.row2.z;
}

// How far canvas point `at` is outside a box `half` with corners `round`.
fn away(at: vec2<f32>, half: vec2<f32>, round: f32) -> f32 {
    let w = weight(at);
    let point = vec2<f32>(
        edge.row0.x * at.x + edge.row0.y * at.y + edge.row0.z,
        edge.row1.x * at.x + edge.row1.y * at.y + edge.row1.z,
    ) / w;
    let q = abs(point) - half + vec2<f32>(round);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - round;
}

fn inside(at: vec2<f32>, inset: f32) -> f32 {
    let half = edge.card.xy - vec2<f32>(inset);
    if (half.x <= 0.0 || half.y <= 0.0) {
        return 0.0;
    }
    let across = vec2<f32>(0.5, 0.0);
    let down = vec2<f32>(0.0, 0.5);
    // Behind the camera, or on its horizon.
    if (min(min(weight(at - across), weight(at + across)),
            min(weight(at - down), weight(at + down))) <= 0.0) {
        return 0.0;
    }
    let round = max(edge.card.z - inset, 0.0);
    let change = vec2<f32>(
        away(at + across, half, round) - away(at - across, half, round),
        away(at + down, half, round) - away(at - down, half, round),
    );
    let step = max(length(change), 1e-4);
    return clamp(0.5 - away(at, half, round) / step, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let color = textureLoad(picture, vec2<i32>(position.xy), 0);
    let card = inside(position.xy, 0.0);
    var kept = 1.0;
    if (edge.card.w > 0.0) {
        kept = inside(position.xy, edge.card.w);
    }
    return mix(edge.color, color, kept) * card;
}
