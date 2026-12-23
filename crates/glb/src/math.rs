//! The little matrix and vector work a scene needs. Matrices are in column
//! order, as the format stores them.

pub(crate) type Mat4 = [f32; 16];

pub(crate) const IDENTITY: Mat4 = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

pub(crate) fn multiply(left: &Mat4, right: &Mat4) -> Mat4 {
    let mut out = [0.0; 16];
    for (column, from) in out
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(right.as_chunks::<4>().0)
    {
        for (row, slot) in column.iter_mut().enumerate() {
            *slot = (0..4).map(|at| left[at * 4 + row] * from[at]).sum();
        }
    }
    out
}

/// A point moved by an affine matrix.
pub(crate) fn transform(matrix: &Mat4, point: [f32; 3]) -> [f32; 3] {
    let [x, y, z] = point;
    [0, 1, 2]
        .map(|row| matrix[row] * x + matrix[4 + row] * y + matrix[8 + row] * z + matrix[12 + row])
}

/// Scale, then turn, then move. The turn need not be a unit quaternion.
pub(crate) fn compose(translation: [f32; 3], rotation: [f32; 4], scale: [f32; 3]) -> Mat4 {
    let [x, y, z, w] = unit_turn(rotation).map(|part| part as f32);
    let columns = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + z * w),
            2.0 * (x * z - y * w),
        ],
        [
            2.0 * (x * y - z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + x * w),
        ],
        [
            2.0 * (x * z + y * w),
            2.0 * (y * z - x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];
    let mut out = IDENTITY;
    for ((slots, column), scale) in out
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(columns)
        .zip(scale)
    {
        for (slot, value) in slots.iter_mut().zip(column) {
            *slot = value * scale;
        }
    }
    out[12..15].copy_from_slice(&translation);
    out
}

/// `turn` at length one, or no turn when it has no length.
fn unit_turn(turn: [f32; 4]) -> [f64; 4] {
    let turn = turn.map(f64::from);
    let length = turn.iter().map(|part| part * part).sum::<f64>().sqrt();
    if length > 0.0 {
        turn.map(|part| part / length)
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// Part of the way from one turn to another, the short way round and at an
/// even speed.
pub(crate) fn slerp(from: [f32; 4], to: [f32; 4], along: f64) -> [f32; 4] {
    let (from, to) = (unit_turn(from), unit_turn(to));
    let cos: f64 = from.iter().zip(to).map(|(from, to)| from * to).sum();
    // A turn and its negative are the same turn.
    let side = if cos < 0.0 { -1.0 } else { 1.0 };
    let angle = (cos * side).min(1.0).acos();
    let sin = angle.sin();
    // Too close for the angle to matter: a straight line.
    let (first, second) = if sin < 1e-6 {
        (1.0 - along, along)
    } else {
        (
            ((1.0 - along) * angle).sin() / sin,
            (along * angle).sin() / sin,
        )
    };
    [0, 1, 2, 3].map(|at| (from[at] * first + to[at] * side * second) as f32)
}

pub(crate) fn wide(vector: [f32; 3]) -> [f64; 3] {
    vector.map(f64::from)
}

pub(crate) fn sub(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

pub(crate) fn dot(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

pub(crate) fn cross(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

/// `vector` at length one, or `None` when it has no direction.
pub(crate) fn unit(vector: [f64; 3]) -> Option<[f64; 3]> {
    let length = dot(vector, vector).sqrt();
    (length > 1e-150 && length.is_finite()).then(|| vector.map(|part| part / length))
}

pub(crate) fn narrow(vector: [f64; 3]) -> [f32; 3] {
    vector.map(|part| part as f32)
}

/// Some direction square to `normal`.
pub(crate) fn square_to(normal: [f64; 3]) -> [f64; 3] {
    let axis = if normal[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let along = dot(axis, normal);
    let flat = [0, 1, 2].map(|at| axis[at] - normal[at] * along);
    unit(flat).unwrap_or(axis)
}
