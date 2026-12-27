//! HEIF still images: the item walk that finds a photo's primary picture.
//!
//! ISO/IEC 23008-12 stores a photo as items in a `meta` box, not as a
//! track. `pitm` names the primary item, `iinf` gives each item's type,
//! `iloc` says where its bytes are, `iref` links a `grid` item to its tiles
//! (`dimg`), and `iprp` hands each item its properties: the HEVC decoder
//! configuration (`hvcC`), the size (`ispe`), the colour (`colr`), and the
//! transforms that make the stored picture upright (`clap`, `irot`,
//! `imir`), applied in the order the item lists them.
//!
//! A phone photo is a grid: a 4032 by 3024 picture is 48 tiles of 512 by
//! 512, each its own HEVC picture, joined and cut to the grid's output
//! size. This module reads that layout and nothing else. The tiles are
//! decoded by `cutlass-heic`, which reads the layout again from the packet:
//! the packet is the whole file.
//!
//! Only HEVC pictures (`hvc1`) are read. AVIF (`av01`) is refused, and so
//! are thumbnails, alpha planes, depth maps and gain maps, which are other
//! items the primary picture does not need.

use crate::bytes::{at, u16_be, u32_be};
use crate::fail::{Fail, as_u64, hostile, truncated};
use crate::frame::{Frame, Sequence, StillKind};
use crate::limits::MAX_FILE_BYTES;

/// The most boxes read at one level, and the most items, properties and
/// associations: far more than a photo stores, and few enough that a
/// hostile count is refused before it is walked. It is also the most
/// extents an `iloc` lists over all its items: an extent whose fields are
/// zero bytes wide costs the file nothing.
const MAX_ENTRIES: usize = 65_536;

/// The most bytes read for a `grid` item's own header.
const GRID_BYTES: usize = 12;

/// The most tiles in a grid. A 48 megapixel photo is 192 tiles of 512.
pub const MAX_TILES: usize = 4096;

/// The most crops, turns and flips of one photo. A photo has at most one of
/// each. Each one is a pass over the whole picture, for a byte of the file.
const MAX_TRANSFORMS: usize = 8;

/// The longest edge of a photo, before or after its transforms.
pub const MAX_EDGE: u32 = 32_768;

/// Brands whose files are HEVC still images.
const IMAGE_BRANDS: [&[u8; 4]; 4] = [b"heic", b"heix", b"heim", b"heis"];

/// Brands that say "an image file" without naming the codec.
const GENERIC_BRANDS: [&[u8; 4]; 2] = [b"mif1", b"mif2"];

/// The most `ftyp` bytes read to find an image brand behind a generic one.
pub(crate) const MAX_FTYP_BYTES: usize = 256;

/// Why a HEIF file could not be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeifError {
    message: String,
}

impl HeifError {
    fn from_fail(fail: Fail) -> Self {
        let message = match fail {
            Fail::Truncated { expected, got } => {
                format!("heif needs {expected} bytes and has {got}")
            }
            Fail::Hostile { declared, limit } => {
                format!("heif declares {declared}, past the limit of {limit}")
            }
            Fail::Unrecognized => "not a heif image".to_owned(),
            Fail::Bad(message) => message.to_owned(),
        };
        Self { message }
    }
}

impl std::fmt::Display for HeifError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for HeifError {}

/// One step from the stored picture to the upright one, in the order the
/// file lists them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transform {
    /// Keep `width` by `height` from `left`, `top` (`clap`).
    Crop {
        left: u32,
        top: u32,
        width: u32,
        height: u32,
    },
    /// Turn anticlockwise by this many quarter turns, 1 to 3 (`irot`).
    Rotate { quarters: u8 },
    /// Flip left to right (`imir` axis 0, a vertical axis), or top to
    /// bottom (`imir` axis 1, a horizontal axis).
    Mirror { top_to_bottom: bool },
}

/// The `nclx` colour description: ITU-T H.273 code points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nclx {
    pub primaries: u16,
    pub transfer: u16,
    pub matrix: u16,
    pub full_range: bool,
}

/// The primary picture of a HEIF file, as stored and as shown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeifImage {
    /// The size the tiles make once joined and cut, before the transforms.
    pub coded_width: u32,
    pub coded_height: u32,
    /// The size after the transforms: the photo upright.
    pub width: u32,
    pub height: u32,
    /// Tiles across and down. A picture that is not a grid is one tile.
    pub columns: u32,
    pub rows: u32,
    /// The HEVC decoder configuration record (`hvcC`) of the tiles.
    pub config: Vec<u8>,
    /// Each tile's bytes, row by row: one or more ranges of the file,
    /// as start and length, joined in order.
    pub tiles: Vec<Vec<(usize, usize)>>,
    pub transforms: Vec<Transform>,
    /// `nclx`, when the file names one.
    pub color: Option<Nclx>,
    /// An ICC profile (`prof` or `rICC`), when the file has one.
    pub icc: Vec<u8>,
}

impl HeifImage {
    /// The bytes of tile `index` of `file`, the file this was read from.
    #[must_use]
    pub fn tile(&self, file: &[u8], index: usize) -> Option<Vec<u8>> {
        let ranges = self.tiles.get(index)?;
        let mut bytes = Vec::new();
        for &(start, len) in ranges {
            let end = start.checked_add(len)?;
            bytes.extend_from_slice(file.get(start..end)?);
        }
        Some(bytes)
    }
}

/// Whether `header` is the start of a HEVC HEIF image, as far as it shows.
///
/// `None` means more bytes are needed: the major brand is a generic image
/// brand, and the compatible brands that name the codec come after it.
pub(crate) fn is_image(header: &[u8]) -> Option<bool> {
    if header.len() < 12 {
        return if header.len() >= 8 && header.get(4..8) != Some(b"ftyp") {
            Some(false)
        } else {
            None
        };
    }
    if header.get(4..8) != Some(b"ftyp") {
        return Some(false);
    }
    let major = header.get(8..12)?;
    if IMAGE_BRANDS.iter().any(|brand| major == brand.as_slice()) {
        return Some(true);
    }
    if !GENERIC_BRANDS.iter().any(|brand| major == brand.as_slice()) {
        return Some(false);
    }
    let size = usize::try_from(u32::from_be_bytes([
        header[0], header[1], header[2], header[3],
    ]))
    .unwrap_or(usize::MAX);
    if !(16..=MAX_FTYP_BYTES).contains(&size) {
        return Some(false);
    }
    if header.len() < size {
        return None;
    }
    let compatible = header.get(16..size)?;
    Some(
        compatible
            .as_chunks::<4>()
            .0
            .iter()
            .any(|brand| IMAGE_BRANDS.contains(&brand)),
    )
}

/// The `ftyp` length the probe needs to decide, from its first 4 bytes.
pub(crate) fn ftyp_len(header: &[u8]) -> usize {
    header
        .get(0..4)
        .map(|size| u32::from_be_bytes([size[0], size[1], size[2], size[3]]))
        .and_then(|size| usize::try_from(size).ok())
        .map_or(12, |size| size.clamp(12, MAX_FTYP_BYTES))
}

/// Read the primary picture of the HEIF `file`.
pub fn read(file: &[u8]) -> Result<HeifImage, HeifError> {
    read_image(file).map_err(HeifError::from_fail)
}

pub(crate) fn parse(file: &[u8]) -> Result<Sequence, Fail> {
    let image = read_image(file)?;
    Ok(Sequence {
        kind: StillKind::Heic,
        animated: false,
        width: image.width,
        height: image.height,
        loop_count: None,
        frames: vec![Frame::still(file.len())],
    })
}

/// A box: its type and where its payload is in the file.
#[derive(Clone, Copy)]
struct Atom {
    kind: [u8; 4],
    start: usize,
    end: usize,
}

impl Atom {
    fn payload<'a>(&self, file: &'a [u8]) -> Result<&'a [u8], Fail> {
        file.get(self.start..self.end)
            .ok_or(truncated(as_u64(self.end), as_u64(file.len())))
    }
}

/// The boxes from `from` to `to` of `file`.
fn atoms(file: &[u8], from: usize, to: usize) -> Result<Vec<Atom>, Fail> {
    let mut found = Vec::new();
    let mut index = from;
    while index < to {
        if to - index < 8 {
            return Err(Fail::Bad("heif box header is cut short"));
        }
        let small = u64::from(u32_be(file, index)?);
        let kind_bytes = at(file, index + 4, 4)?;
        let kind = [kind_bytes[0], kind_bytes[1], kind_bytes[2], kind_bytes[3]];
        let (header, size) = match small {
            0 => (8, as_u64(to - index)),
            1 => {
                let high = u64::from(u32_be(file, index + 8)?);
                let low = u64::from(u32_be(file, index + 12)?);
                (16, (high << 32) | low)
            }
            size => (8, size),
        };
        let header_end = if kind == *b"uuid" {
            header + 16
        } else {
            header
        };
        let left = as_u64(to - index);
        if size < as_u64(header_end) || size > left {
            return Err(hostile(size, left));
        }
        let size = usize::try_from(size).map_err(|_| hostile(size, left))?;
        found.push(Atom {
            kind,
            start: index + header_end,
            end: index + size,
        });
        if found.len() > MAX_ENTRIES {
            return Err(hostile(as_u64(found.len()), as_u64(MAX_ENTRIES)));
        }
        index += size;
    }
    Ok(found)
}

/// The children of a full box (one with a version and flags).
fn full_children(file: &[u8], atom: Atom) -> Result<Vec<Atom>, Fail> {
    if atom.end < atom.start + 4 {
        return Err(Fail::Bad("heif full box has no version"));
    }
    atoms(file, atom.start + 4, atom.end)
}

/// A cursor over one box's payload.
struct Fields<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Fields<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], Fail> {
        let bytes = at(self.data, self.at, len)?;
        self.at += len;
        Ok(bytes)
    }

    fn u8(&mut self) -> Result<u8, Fail> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, Fail> {
        let value = u16_be(self.data, self.at)?;
        self.at += 2;
        Ok(value)
    }

    fn u32(&mut self) -> Result<u32, Fail> {
        let value = u32_be(self.data, self.at)?;
        self.at += 4;
        Ok(value)
    }

    /// A big-endian number `bytes` long: 0, 4 or 8 in `iloc`.
    fn number(&mut self, bytes: u8) -> Result<u64, Fail> {
        match bytes {
            0 => Ok(0),
            4 => self.u32().map(u64::from),
            8 => {
                let high = u64::from(self.u32()?);
                let low = u64::from(self.u32()?);
                Ok((high << 32) | low)
            }
            _ => Err(Fail::Bad("heif iloc field size is not 0, 4 or 8")),
        }
    }

    /// Version and flags of a full box.
    fn version(&mut self) -> Result<(u8, u32), Fail> {
        let version = self.u8()?;
        let flags = self.take(3)?;
        Ok((
            version,
            (u32::from(flags[0]) << 16) | (u32::from(flags[1]) << 8) | u32::from(flags[2]),
        ))
    }

    fn id(&mut self, wide: bool) -> Result<u32, Fail> {
        if wide {
            self.u32()
        } else {
            self.u16().map(u32::from)
        }
    }
}

/// Where one item's bytes are.
struct Location {
    id: u32,
    method: u8,
    base: u64,
    extents: Vec<(u64, u64)>,
}

/// Everything the `meta` box says.
#[derive(Default)]
struct Meta {
    primary: Option<u32>,
    types: Vec<(u32, [u8; 4])>,
    locations: Vec<Location>,
    /// `dimg` references: a derived item and the items it is made from.
    derived: Vec<(u32, Vec<u32>)>,
    properties: Vec<Atom>,
    /// Each item's properties, as 1-based indices into `properties`.
    associations: Vec<(u32, Vec<u16>)>,
    idat: Option<(usize, usize)>,
}

impl Meta {
    fn kind(&self, id: u32) -> Option<[u8; 4]> {
        self.types
            .iter()
            .find(|(item, _)| *item == id)
            .map(|(_, kind)| *kind)
    }

    /// The properties of item `id`, in the order it lists them.
    fn properties_of(&self, id: u32) -> Vec<Atom> {
        self.associations
            .iter()
            .filter(|(item, _)| *item == id)
            .flat_map(|(_, indices)| indices.iter())
            .filter_map(|&index| {
                usize::from(index)
                    .checked_sub(1)
                    .and_then(|at| self.properties.get(at))
            })
            .copied()
            .collect()
    }

    fn property(&self, id: u32, kind: &[u8; 4]) -> Option<Atom> {
        self.properties_of(id)
            .into_iter()
            .find(|atom| atom.kind == *kind)
    }

    /// The ranges of `file` that hold item `id`. Together they are no longer
    /// than what they are cut from, so extents that repeat or overlap cannot
    /// make an item larger than its file.
    fn ranges(&self, file: &[u8], id: u32) -> Result<Vec<(usize, usize)>, Fail> {
        let Some(location) = self.locations.iter().find(|location| location.id == id) else {
            return Err(Fail::Bad("heif item has no location"));
        };
        let (origin, limit) = match location.method {
            0 => (0, file.len()),
            1 => self
                .idat
                .ok_or(Fail::Bad("heif item is in a missing idat"))?,
            _ => return Err(Fail::Bad("heif item is built from other items")),
        };
        let mut ranges = Vec::with_capacity(location.extents.len());
        let mut total = 0_u64;
        for &(offset, length) in &location.extents {
            let start = as_u64(origin)
                .checked_add(location.base)
                .and_then(|value| value.checked_add(offset))
                .ok_or(hostile(offset, as_u64(limit)))?;
            let length = if length == 0 {
                as_u64(limit).saturating_sub(start)
            } else {
                length
            };
            let end = start
                .checked_add(length)
                .ok_or(hostile(length, as_u64(limit)))?;
            if end > as_u64(limit) || length == 0 {
                return Err(truncated(end, as_u64(limit)));
            }
            total = total.saturating_add(length);
            if total > as_u64(limit - origin) {
                return Err(hostile(total, as_u64(limit - origin)));
            }
            let start = usize::try_from(start).map_err(|_| hostile(start, as_u64(limit)))?;
            let length = usize::try_from(length).map_err(|_| hostile(length, as_u64(limit)))?;
            ranges.push((start, length));
        }
        if ranges.is_empty() {
            return Err(Fail::Bad("heif item has no bytes"));
        }
        Ok(ranges)
    }

    /// The first bytes of item `id`, at most `most`.
    fn head(&self, file: &[u8], id: u32, most: usize) -> Result<Vec<u8>, Fail> {
        let mut bytes = Vec::with_capacity(most);
        for (start, length) in self.ranges(file, id)? {
            let length = length.min(most - bytes.len());
            bytes.extend_from_slice(at(file, start, length)?);
            if bytes.len() == most {
                break;
            }
        }
        Ok(bytes)
    }
}

fn read_image(file: &[u8]) -> Result<HeifImage, Fail> {
    if is_image(file) != Some(true) {
        return Err(Fail::Unrecognized);
    }
    let top = atoms(file, 0, file.len())?;
    let Some(meta_box) = top.iter().find(|atom| atom.kind == *b"meta") else {
        return Err(Fail::Bad("heif file has no meta box"));
    };
    let meta = read_meta(file, *meta_box)?;
    let primary = meta
        .primary
        .ok_or(Fail::Bad("heif file names no primary item"))?;
    let kind = meta
        .kind(primary)
        .ok_or(Fail::Bad("heif primary item has no type"))?;
    let (columns, rows, coded_width, coded_height, tile_ids) = match &kind {
        b"grid" => {
            let grid = meta.head(file, primary, GRID_BYTES)?;
            let (rows, columns, width, height) = read_grid(&grid)?;
            let Some((_, tiles)) = meta.derived.iter().find(|(item, _)| *item == primary) else {
                return Err(Fail::Bad("heif grid has no tiles"));
            };
            let count = usize::try_from(rows * columns).unwrap_or(usize::MAX);
            if tiles.len() != count || count > MAX_TILES {
                return Err(Fail::Bad("heif grid names the wrong number of tiles"));
            }
            (columns, rows, width, height, tiles.clone())
        }
        b"hvc1" => {
            let (width, height) = meta
                .property(primary, b"ispe")
                .map(|atom| read_ispe(file, atom))
                .transpose()?
                .ok_or(Fail::Bad("heif picture has no size"))?;
            (1, 1, width, height, vec![primary])
        }
        b"av01" => return Err(Fail::Bad("AVIF is not read")),
        _ => return Err(Fail::Bad("heif primary item is not a HEVC picture")),
    };
    if coded_width == 0 || coded_height == 0 {
        return Err(Fail::Bad("heif picture is empty"));
    }
    if coded_width > MAX_EDGE || coded_height > MAX_EDGE {
        return Err(hostile(
            u64::from(coded_width.max(coded_height)),
            u64::from(MAX_EDGE),
        ));
    }
    // Tiles may name one item many times, so what they add up to is held to
    // what a file of separate tiles could have.
    let mut tiles = Vec::with_capacity(tile_ids.len());
    let mut range_count = 0_usize;
    let mut byte_count = 0_u64;
    for &tile in &tile_ids {
        if meta.kind(tile) != Some(*b"hvc1") {
            return Err(Fail::Bad("heif tile is not a HEVC picture"));
        }
        let ranges = meta.ranges(file, tile)?;
        range_count += ranges.len();
        if range_count > MAX_ENTRIES {
            return Err(hostile(as_u64(range_count), as_u64(MAX_ENTRIES)));
        }
        for &(_, length) in &ranges {
            byte_count = byte_count.saturating_add(as_u64(length));
        }
        if byte_count > MAX_FILE_BYTES {
            return Err(hostile(byte_count, MAX_FILE_BYTES));
        }
        tiles.push(ranges);
    }
    let first = tile_ids
        .first()
        .copied()
        .ok_or(Fail::Bad("heif grid has no tiles"))?;
    let config = meta
        .property(first, b"hvcC")
        .ok_or(Fail::Bad("heif picture has no decoder configuration"))?
        .payload(file)?
        .to_vec();
    let colours: Vec<Atom> = meta
        .properties_of(primary)
        .into_iter()
        .chain(meta.properties_of(first))
        .filter(|atom| atom.kind == *b"colr")
        .collect();
    let (color, icc) = read_colours(file, &colours)?;
    let (transforms, width, height) = read_transforms(
        file,
        &meta.properties_of(primary),
        coded_width,
        coded_height,
    )?;
    Ok(HeifImage {
        coded_width,
        coded_height,
        width,
        height,
        columns,
        rows,
        config,
        tiles,
        transforms,
        color,
        icc,
    })
}

fn read_meta(file: &[u8], meta_box: Atom) -> Result<Meta, Fail> {
    let mut meta = Meta::default();
    let mut linked = 0_usize;
    let mut extents = 0_usize;
    for atom in full_children(file, meta_box)? {
        let payload = atom.payload(file)?;
        match &atom.kind {
            b"pitm" => {
                let mut fields = Fields::new(payload);
                let (version, _) = fields.version()?;
                meta.primary = Some(fields.id(version > 0)?);
            }
            b"iinf" => meta.types = read_iinf(file, atom)?,
            b"iloc" => meta.locations = read_iloc(payload, &mut extents)?,
            b"iref" => meta.derived = read_iref(file, atom)?,
            b"idat" => meta.idat = Some((atom.start, atom.end)),
            b"iprp" => {
                for child in atoms(file, atom.start, atom.end)? {
                    match &child.kind {
                        b"ipco" => meta.properties = atoms(file, child.start, child.end)?,
                        b"ipma" => {
                            let found = read_ipma(child.payload(file)?)?;
                            // An item counts too: it may name no property.
                            linked += found.len();
                            linked += found.iter().map(|(_, links)| links.len()).sum::<usize>();
                            if linked > MAX_ENTRIES {
                                return Err(hostile(as_u64(linked), as_u64(MAX_ENTRIES)));
                            }
                            meta.associations.extend(found);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    Ok(meta)
}

fn read_iinf(file: &[u8], atom: Atom) -> Result<Vec<(u32, [u8; 4])>, Fail> {
    let mut fields = Fields::new(atom.payload(file)?);
    let (version, _) = fields.version()?;
    let _count = fields.id(version > 0)?;
    let first = atom.start + fields.at;
    let mut types = Vec::new();
    for entry in atoms(file, first, atom.end)? {
        if entry.kind != *b"infe" {
            continue;
        }
        let mut fields = Fields::new(entry.payload(file)?);
        let (version, _) = fields.version()?;
        if version < 2 {
            continue;
        }
        let id = fields.id(version > 2)?;
        let _protection = fields.u16()?;
        let kind = fields.take(4)?;
        types.push((id, [kind[0], kind[1], kind[2], kind[3]]));
    }
    Ok(types)
}

/// The items of an `iloc`. `total` counts the extents of every `iloc` in the
/// file, as each box is read however many there are.
fn read_iloc(payload: &[u8], total: &mut usize) -> Result<Vec<Location>, Fail> {
    let mut fields = Fields::new(payload);
    let (version, _) = fields.version()?;
    if version > 2 {
        return Err(Fail::Bad("heif iloc version is past 2"));
    }
    let sizes = fields.u8()?;
    let more = fields.u8()?;
    let (offset_size, length_size) = (sizes >> 4, sizes & 0x0f);
    let base_size = more >> 4;
    let index_size = if version == 0 { 0 } else { more & 0x0f };
    let count = fields.id(version == 2)?;
    let count = usize::try_from(count).unwrap_or(usize::MAX);
    if count > MAX_ENTRIES {
        return Err(hostile(as_u64(count), as_u64(MAX_ENTRIES)));
    }
    let mut locations = Vec::with_capacity(count);
    for _ in 0..count {
        let id = fields.id(version == 2)?;
        let method = if version == 0 {
            0
        } else {
            u8::try_from(fields.u16()? & 0x0f).unwrap_or(u8::MAX)
        };
        let _reference = fields.u16()?;
        let base = fields.number(base_size)?;
        let extents = usize::from(fields.u16()?);
        *total += extents;
        if *total > MAX_ENTRIES {
            return Err(hostile(as_u64(*total), as_u64(MAX_ENTRIES)));
        }
        let mut ranges = Vec::with_capacity(extents);
        for _ in 0..extents {
            let _index = fields.number(index_size)?;
            let offset = fields.number(offset_size)?;
            let length = fields.number(length_size)?;
            ranges.push((offset, length));
        }
        locations.push(Location {
            id,
            method,
            base,
            extents: ranges,
        });
    }
    Ok(locations)
}

fn read_iref(file: &[u8], atom: Atom) -> Result<Vec<(u32, Vec<u32>)>, Fail> {
    let mut fields = Fields::new(atom.payload(file)?);
    let (version, _) = fields.version()?;
    let mut derived = Vec::new();
    for reference in atoms(file, atom.start + 4, atom.end)? {
        if reference.kind != *b"dimg" {
            continue;
        }
        let mut fields = Fields::new(reference.payload(file)?);
        let from = fields.id(version > 0)?;
        let count = usize::from(fields.u16()?);
        let mut to = Vec::with_capacity(count);
        for _ in 0..count {
            to.push(fields.id(version > 0)?);
        }
        derived.push((from, to));
    }
    Ok(derived)
}

fn read_ipma(payload: &[u8]) -> Result<Vec<(u32, Vec<u16>)>, Fail> {
    let mut fields = Fields::new(payload);
    let (version, flags) = fields.version()?;
    let count = usize::try_from(fields.u32()?).unwrap_or(usize::MAX);
    if count > MAX_ENTRIES {
        return Err(hostile(as_u64(count), as_u64(MAX_ENTRIES)));
    }
    let mut associations = Vec::with_capacity(count);
    for _ in 0..count {
        let id = fields.id(version > 0)?;
        let links = usize::from(fields.u8()?);
        let mut indices = Vec::with_capacity(links);
        for _ in 0..links {
            let index = if flags & 1 == 1 {
                fields.u16()? & 0x7fff
            } else {
                u16::from(fields.u8()? & 0x7f)
            };
            indices.push(index);
        }
        associations.push((id, indices));
    }
    Ok(associations)
}

/// Rows, columns, and the output width and height of a `grid` item.
fn read_grid(data: &[u8]) -> Result<(u32, u32, u32, u32), Fail> {
    let mut fields = Fields::new(data);
    let version = fields.u8()?;
    if version != 0 {
        return Err(Fail::Bad("heif grid version is not 0"));
    }
    let flags = fields.u8()?;
    let rows = u32::from(fields.u8()?) + 1;
    let columns = u32::from(fields.u8()?) + 1;
    let (width, height) = if flags & 1 == 1 {
        (fields.u32()?, fields.u32()?)
    } else {
        (u32::from(fields.u16()?), u32::from(fields.u16()?))
    };
    Ok((rows, columns, width, height))
}

fn read_ispe(file: &[u8], atom: Atom) -> Result<(u32, u32), Fail> {
    let mut fields = Fields::new(atom.payload(file)?);
    let _ = fields.version()?;
    Ok((fields.u32()?, fields.u32()?))
}

fn read_colours(file: &[u8], colours: &[Atom]) -> Result<(Option<Nclx>, Vec<u8>), Fail> {
    let mut color = None;
    let mut icc = Vec::new();
    for atom in colours {
        let payload = atom.payload(file)?;
        let mut fields = Fields::new(payload);
        match fields.take(4)? {
            b"nclx" if color.is_none() => {
                color = Some(Nclx {
                    primaries: fields.u16()?,
                    transfer: fields.u16()?,
                    matrix: fields.u16()?,
                    full_range: fields.u8()? & 0x80 != 0,
                });
            }
            b"prof" | b"rICC" if icc.is_empty() => {
                icc = payload.get(4..).unwrap_or_default().to_vec();
            }
            _ => {}
        }
    }
    Ok((color, icc))
}

/// The primary item's transforms, in its own order, and the size they
/// leave.
fn read_transforms(
    file: &[u8],
    properties: &[Atom],
    mut width: u32,
    mut height: u32,
) -> Result<(Vec<Transform>, u32, u32), Fail> {
    let mut transforms = Vec::new();
    for atom in properties {
        let payload = atom.payload(file)?;
        match &atom.kind {
            b"clap" => {
                let crop = clean_aperture(payload, width, height)?;
                let whole = Transform::Crop {
                    left: 0,
                    top: 0,
                    width,
                    height,
                };
                if let Transform::Crop {
                    width: kept_width,
                    height: kept_height,
                    ..
                } = crop
                    && crop != whole
                {
                    width = kept_width;
                    height = kept_height;
                    transforms.push(crop);
                }
            }
            b"irot" => {
                let quarters = Fields::new(payload).u8()? & 3;
                if quarters != 0 {
                    if quarters % 2 == 1 {
                        std::mem::swap(&mut width, &mut height);
                    }
                    transforms.push(Transform::Rotate { quarters });
                }
            }
            b"imir" => {
                let axis = Fields::new(payload).u8()? & 1;
                transforms.push(Transform::Mirror {
                    top_to_bottom: axis == 1,
                });
            }
            _ => {}
        }
        if transforms.len() > MAX_TRANSFORMS {
            return Err(hostile(as_u64(transforms.len()), as_u64(MAX_TRANSFORMS)));
        }
    }
    Ok((transforms, width, height))
}

/// The rectangle a `clap` box keeps of a `width` by `height` picture: its
/// size rounded to whole samples, centred on the picture's centre moved by
/// the box's offset, and kept inside the picture.
fn clean_aperture(payload: &[u8], width: u32, height: u32) -> Result<Transform, Fail> {
    let mut fields = Fields::new(payload);
    let mut fraction = || -> Result<f64, Fail> {
        let numerator = fields.u32()?;
        let denominator = fields.u32()?;
        if denominator == 0 {
            return Err(Fail::Bad("heif clap has a zero denominator"));
        }
        Ok(f64::from(numerator) / f64::from(denominator))
    };
    let kept_width = fraction()?;
    let kept_height = fraction()?;
    let horizontal = signed_fraction(payload, 16)?;
    let vertical = signed_fraction(payload, 24)?;
    let keep = |size: f64, whole: u32| -> u32 {
        let rounded = size.round();
        if rounded < 1.0 {
            1
        } else if rounded >= f64::from(whole) {
            whole
        } else {
            // In range: a positive value below `whole`, a u32.
            rounded as u32
        }
    };
    let kept_width = keep(kept_width, width);
    let kept_height = keep(kept_height, height);
    let start = |whole: u32, kept: u32, offset: f64| -> u32 {
        let left = (f64::from(whole) - 1.0) / 2.0 + offset - (f64::from(kept) - 1.0) / 2.0;
        let most = whole - kept;
        let left = left.round();
        if left <= 0.0 {
            0
        } else if left >= f64::from(most) {
            most
        } else {
            // In range: a positive value below `most`, a u32.
            left as u32
        }
    };
    Ok(Transform::Crop {
        left: start(width, kept_width, horizontal),
        top: start(height, kept_height, vertical),
        width: kept_width,
        height: kept_height,
    })
}

/// A signed numerator and an unsigned denominator at `index` of `payload`.
fn signed_fraction(payload: &[u8], index: usize) -> Result<f64, Fail> {
    let numerator = i32::from_be_bytes(u32_be(payload, index)?.to_be_bytes());
    let denominator = u32_be(payload, index + 4)?;
    if denominator == 0 {
        return Err(Fail::Bad("heif clap has a zero denominator"));
    }
    Ok(f64::from(numerator) / f64::from(denominator))
}
