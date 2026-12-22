//! Typed views of the file's buffers. Every offset, step and count is
//! checked once, when an accessor is opened; reading an element after that
//! allocates nothing.

use serde_json::Value;

use crate::document::Document;
use crate::{GlbError, json};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Component {
    I8,
    U8,
    I16,
    U16,
    U32,
    F32,
}

impl Component {
    fn read(value: &Value, key: &'static str) -> Result<Self, GlbError> {
        Ok(match json::whole(value, key)? {
            Some(5120) => Self::I8,
            Some(5121) => Self::U8,
            Some(5122) => Self::I16,
            Some(5123) => Self::U16,
            Some(5125) => Self::U32,
            Some(5126) => Self::F32,
            _ => return Err(GlbError::Field(key)),
        })
    }

    fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::U32 | Self::F32 => 4,
        }
    }
}

/// Elements a fixed step apart.
#[derive(Clone, Copy)]
struct Strided<'a> {
    bytes: &'a [u8],
    stride: usize,
    size: usize,
}

impl<'a> Strided<'a> {
    /// `count` elements of `size` bytes from `offset` on, all inside the
    /// view.
    fn open(
        document: &'a Document<'_>,
        view: usize,
        offset: usize,
        size: usize,
        count: usize,
    ) -> Result<Self, GlbError> {
        let (bytes, stride) = document.view(view)?;
        let stride = stride.unwrap_or(size);
        if stride < size {
            return Err(GlbError::Field("byteStride"));
        }
        let fits = count
            .checked_sub(1)
            .and_then(|steps| steps.checked_mul(stride))
            .and_then(|last| last.checked_add(size))
            .and_then(|length| length.checked_add(offset))
            .is_some_and(|end| end <= bytes.len());
        if !fits {
            return Err(GlbError::Damaged("an accessor is outside its buffer view"));
        }
        Ok(Self {
            bytes: &bytes[offset..],
            stride,
            size,
        })
    }

    fn at(&self, index: usize) -> &'a [u8] {
        let start = index.saturating_mul(self.stride);
        self.bytes
            .get(start..start.saturating_add(self.size))
            .unwrap_or(&[])
    }
}

/// Elements that stand in for some of the others.
#[derive(Clone, Copy)]
struct Sparse<'a> {
    count: usize,
    places: Strided<'a>,
    kind: Component,
    values: Strided<'a>,
}

impl<'a> Sparse<'a> {
    fn place(&self, at: usize) -> u32 {
        whole(self.places.at(at), self.kind)
    }

    /// The value standing in for element `index`. The places are in rising
    /// order.
    fn find(&self, index: u32) -> Option<&'a [u8]> {
        let (mut low, mut high) = (0, self.count);
        while low < high {
            let middle = low + (high - low) / 2;
            let place = self.place(middle);
            if place == index {
                return Some(self.values.at(middle));
            }
            if place < index {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        None
    }
}

/// One accessor, open.
#[derive(Clone, Copy)]
pub(crate) struct Accessor<'a> {
    pub(crate) count: usize,
    pub(crate) component: Component,
    /// Numbers in an element.
    pub(crate) width: usize,
    normalized: bool,
    base: Option<Strided<'a>>,
    sparse: Option<Sparse<'a>>,
}

impl<'a> Accessor<'a> {
    pub(crate) fn open(document: &'a Document<'_>, index: usize) -> Result<Self, GlbError> {
        let accessor = document.item("accessors", index)?;
        let component = Component::read(accessor, "componentType")?;
        let width = match json::text(accessor, "type")? {
            Some("SCALAR") => 1,
            Some("VEC2") => 2,
            Some("VEC3") => 3,
            Some("VEC4") => 4,
            // Smaller matrices are never read; four numbers a column, so
            // these have no gaps between columns at any component size.
            Some("MAT4") => 16,
            _ => return Err(GlbError::Field("type")),
        };
        let count = json::whole(accessor, "count")?.ok_or(GlbError::Field("count"))?;
        if count == 0 || u32::try_from(count).is_err() {
            return Err(GlbError::Field("count"));
        }
        let size = component.size() * width;
        let offset = json::whole(accessor, "byteOffset")?.unwrap_or(0);
        let base = json::whole(accessor, "bufferView")?
            .map(|view| Strided::open(document, view, offset, size, count))
            .transpose()?;
        let sparse = accessor
            .get("sparse")
            .map(|sparse| open_sparse(document, sparse, count, size))
            .transpose()?;
        Ok(Self {
            count,
            component,
            width,
            normalized: json::switch(accessor, "normalized")?,
            base,
            sparse,
        })
    }

    /// Whether the file holds bytes for every element.
    pub(crate) fn has_base(&self) -> bool {
        self.base.is_some()
    }

    /// Whether the file holds bytes for any element. One that holds none
    /// is all zeros.
    pub(crate) fn has_bytes(&self) -> bool {
        self.base.is_some() || self.sparse.is_some()
    }

    fn at(&self, index: usize) -> &'a [u8] {
        self.sparse
            .and_then(|sparse| sparse.find(u32::try_from(index).ok()?))
            .or_else(|| self.base.map(|base| base.at(index)))
            .unwrap_or(&[])
    }

    /// Element `index` as whole numbers; zeros past its width.
    pub(crate) fn wholes<const N: usize>(&self, index: usize) -> [u32; N] {
        let mut out = [0; N];
        let parts = self.at(index).chunks_exact(self.component.size());
        for (slot, part) in out.iter_mut().zip(parts) {
            *slot = whole(part, self.component);
        }
        out
    }

    /// Element `index` as numbers; zeros past its width. A number that is
    /// not finite is refused.
    pub(crate) fn numbers<const N: usize>(&self, index: usize) -> Result<[f32; N], GlbError> {
        let mut out = [0.0; N];
        let parts = self.at(index).chunks_exact(self.component.size());
        for (slot, part) in out.iter_mut().zip(parts) {
            *slot = self.number(part);
            if !slot.is_finite() {
                return Err(GlbError::Damaged("it holds numbers that are not finite"));
            }
        }
        Ok(out)
    }

    fn number(&self, part: &[u8]) -> f32 {
        let scale = |value: f32, most: f32| {
            if self.normalized {
                (value / most).max(-1.0)
            } else {
                value
            }
        };
        match (self.component, part) {
            (Component::I8, [a]) => scale(f32::from(i8::from_le_bytes([*a])), 127.0),
            (Component::U8, [a]) => scale(f32::from(*a), 255.0),
            (Component::I16, [a, b]) => scale(f32::from(i16::from_le_bytes([*a, *b])), 32_767.0),
            (Component::U16, [a, b]) => scale(f32::from(u16::from_le_bytes([*a, *b])), 65_535.0),
            (Component::U32, [a, b, c, d]) => u32::from_le_bytes([*a, *b, *c, *d]) as f32,
            (Component::F32, [a, b, c, d]) => f32::from_le_bytes([*a, *b, *c, *d]),
            _ => 0.0,
        }
    }
}

fn open_sparse<'a>(
    document: &'a Document<'_>,
    sparse: &Value,
    count: usize,
    size: usize,
) -> Result<Sparse<'a>, GlbError> {
    let bad = GlbError::Field("sparse");
    let held = json::whole(sparse, "count")?.ok_or(bad.clone())?;
    if held == 0 || held > count {
        return Err(bad);
    }
    let part = |key: &'static str, size: Option<usize>| {
        let part = sparse.get(key).ok_or(GlbError::Field("sparse"))?;
        let kind = match size {
            Some(_) => Component::U8,
            None => Component::read(part, "componentType")?,
        };
        let view = json::whole(part, "bufferView")?.ok_or(GlbError::Field("sparse"))?;
        let offset = json::whole(part, "byteOffset")?.unwrap_or(0);
        let size = size.unwrap_or(kind.size());
        Strided::open(document, view, offset, size, held).map(|open| (open, kind))
    };
    let (places, kind) = part("indices", None)?;
    if !matches!(kind, Component::U8 | Component::U16 | Component::U32) {
        return Err(bad);
    }
    let (values, _) = part("values", Some(size))?;
    Ok(Sparse {
        count: held,
        places,
        kind,
        values,
    })
}

fn whole(part: &[u8], kind: Component) -> u32 {
    match (kind, part) {
        (Component::U8, [a]) => u32::from(*a),
        (Component::U16, [a, b]) => u32::from(u16::from_le_bytes([*a, *b])),
        (Component::U32, [a, b, c, d]) => u32::from_le_bytes([*a, *b, *c, *d]),
        _ => 0,
    }
}
