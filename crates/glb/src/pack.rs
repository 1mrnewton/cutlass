//! A `.gltf` and the files beside it put into one GLB file, so that from
//! then on a model is always one file.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::document::{MESHOPT, check_required, check_version, data_uri};
use crate::limits::{Cap, Limits};
use crate::{GlbError, image, json, side};

/// Reads the `.gltf` file at `path`, and every file it names, into the bytes
/// of one GLB file, within the default [`Limits`].
///
/// The files it names must be in its own folder or in a folder inside that
/// one. Everything the scene says is kept, also what this crate does not
/// read. [`crate::Model::parse`] says whether the result can be shown.
///
/// # Errors
///
/// The file cannot be read, is damaged, past a limit, or needs something
/// this crate does not read; or a file it names is missing, cannot be read,
/// or is outside its folder.
pub fn pack(path: &Path) -> Result<Vec<u8>, GlbError> {
    pack_within(path, &Limits::default())
}

/// As [`pack`], within `limits`. The `.gltf` and the files it names together
/// count as the file.
///
/// # Errors
///
/// As [`pack`].
pub fn pack_within(path: &Path, limits: &Limits) -> Result<Vec<u8>, GlbError> {
    let name = path.file_name().unwrap_or(path.as_os_str());
    let name = name.to_string_lossy();
    let text = side::read_file(path, &name, limits.file_bytes, limits)?;
    pack_text(text, folder_of(path), limits)
}

fn folder_of(path: &Path) -> &Path {
    match path.parent() {
        Some(folder) if !folder.as_os_str().is_empty() => folder,
        _ => Path::new("."),
    }
}

/// The files the `.gltf` file at `path` is made of besides itself, whether
/// they are there or not, so that someone who brings them along with it
/// brings one model. An address [`pack`] refuses names none, and a file
/// that cannot be read has none.
#[must_use]
pub fn side_files(path: &Path) -> Vec<PathBuf> {
    let limits = Limits::default();
    let name = path.to_string_lossy();
    let Ok(text) = side::read_file(path, &name, limits.file_bytes, &limits) else {
        return Vec::new();
    };
    let Ok(root) = parsed(&text, &limits) else {
        return Vec::new();
    };
    let folder = folder_of(path);
    let mut files = Vec::new();
    for list in ["buffers", "images"] {
        let items = root.get(list).and_then(Value::as_array);
        for item in items.into_iter().flatten() {
            // Data written into the file is no address of one, and is
            // refused here as any other scheme is.
            if let Some(address) = item.get("uri").and_then(Value::as_str)
                && let Ok(file) = side::relative(address)
            {
                files.push(folder.join(file));
            }
        }
    }
    files.sort_unstable();
    files.dedup();
    files
}

/// The scene in the text of a `.gltf`. What is written into it as `data:`
/// leaves it when it is packed, so its length is held to no cap here.
fn parsed(text: &[u8], limits: &Limits) -> Result<Value, GlbError> {
    json::parse_any_length(text.strip_prefix(b"\xef\xbb\xbf").unwrap_or(text), limits)
}

/// As [`pack_within`], for the text of a `.gltf` whose files are in
/// `folder`.
///
/// # Errors
///
/// As [`pack`].
pub fn pack_text(text: Vec<u8>, folder: &Path, limits: &Limits) -> Result<Vec<u8>, GlbError> {
    Cap::FileBytes.hold(text.len(), limits.file_bytes)?;
    if text.starts_with(b"glTF") {
        // A GLB file under the other name.
        return Ok(text);
    }
    let mut root = parsed(&text, limits)?;
    let mut packer = Packer {
        folder,
        limits,
        left: limits.file_bytes - text.len(),
        pieces: Vec::new(),
        end: 0,
        files: HashMap::new(),
    };
    drop(text);
    check_version(&root)?;
    check_required(&root)?;
    packer.buffers(&mut root)?;
    packer.images(&mut root)?;
    packer.write(root)
}

/// Bytes put in the packed file.
#[derive(Clone, Copy)]
struct Place {
    start: usize,
    length: usize,
    /// What they are, when they are a picture.
    mime: Option<&'static str>,
}

struct Packer<'a> {
    folder: &'a Path,
    limits: &'a Limits,
    /// Bytes that may still be read.
    left: usize,
    /// What the packed file's buffer is made of. Each starts at a multiple
    /// of four, so numbers stay where they may be.
    pieces: Vec<Vec<u8>>,
    end: usize,
    /// Files already in it: one named twice is held once.
    files: HashMap<PathBuf, Place>,
}

impl Packer<'_> {
    /// The bytes at `address`, put in the packed file.
    fn fetch(&mut self, address: &str) -> Result<Place, GlbError> {
        if let Some(bytes) = data_uri(address)? {
            return Ok(self.add(bytes));
        }
        let path = side::relative(address)?;
        if let Some(place) = self.files.get(&path) {
            return Ok(*place);
        }
        let bytes = side::read(self.folder, address, &path, self.left, self.limits)?;
        self.left -= bytes.len();
        let place = self.add(bytes);
        self.files.insert(path, place);
        Ok(place)
    }

    fn add(&mut self, bytes: Vec<u8>) -> Place {
        let place = Place {
            start: self.end,
            length: bytes.len(),
            mime: image::mime(&bytes),
        };
        self.end += bytes.len().next_multiple_of(4);
        self.pieces.push(bytes);
        place
    }

    /// Makes all buffers one, and moves the views of them. A buffer with no
    /// bytes, which a compressor leaves in place of the plain ones, stays
    /// one: the second.
    fn buffers(&mut self, root: &mut Value) -> Result<(), GlbError> {
        json::list(root, "bufferViews")?;
        let mut places = Vec::with_capacity(json::list(root, "buffers")?.len());
        for buffer in items(root, "buffers") {
            let length = json::whole(buffer, "byteLength")?.ok_or(GlbError::Field("byteLength"))?;
            places.push(match take_address(buffer)? {
                Some(address) => {
                    let place = self.fetch(&address)?;
                    if place.length < length {
                        return Err(GlbError::Damaged("a buffer is cut short"));
                    }
                    Some(place)
                }
                None => None,
            });
        }
        for view in items(root, "bufferViews") {
            move_view(view, &places)?;
            for name in MESHOPT {
                let packed = view.get_mut("extensions").and_then(|all| all.get_mut(name));
                if let Some(packed) = packed {
                    move_view(packed, &places)?;
                }
            }
        }
        if !places.is_empty() {
            root["buffers"] = json!([{}]);
            if places.iter().any(Option::is_none) {
                let most = json::list(root, "bufferViews")?.iter().map(end_of).max();
                root["buffers"] = json!([{}, {"byteLength": most.unwrap_or(0).max(1)}]);
            }
        }
        Ok(())
    }

    /// Gives each image that has an address a view of the buffer instead.
    fn images(&mut self, root: &mut Value) -> Result<(), GlbError> {
        json::list(root, "images")?;
        let mut next = json::list(root, "bufferViews")?.len();
        let mut views = Vec::new();
        for image in items(root, "images") {
            let Some(address) = take_address(image)? else {
                continue;
            };
            let place = self.fetch(&address)?;
            if place.length == 0 {
                return Err(GlbError::Texture("it is cut short".to_owned()));
            }
            views.push(json!({
                "buffer": 0, "byteOffset": place.start, "byteLength": place.length,
            }));
            // By its first bytes when they say, else as the file calls it.
            let said = json::text(image, "mimeType")?.map(str::to_owned);
            let mime = place.mime.map(str::to_owned).or(said);
            image["mimeType"] = json!(mime.as_deref().unwrap_or("application/octet-stream"));
            image["bufferView"] = json!(next);
            next += 1;
        }
        if views.is_empty() {
            return Ok(());
        }
        match root.get_mut("bufferViews").and_then(Value::as_array_mut) {
            Some(list) => list.append(&mut views),
            None => root["bufferViews"] = Value::Array(views),
        }
        if root.get("buffers").is_none() {
            root["buffers"] = json!([{}]);
        }
        Ok(())
    }

    /// The GLB file.
    fn write(self, mut root: Value) -> Result<Vec<u8>, GlbError> {
        if let Some(first) = items(&mut root, "buffers").first_mut() {
            first["byteLength"] = json!(self.end);
        }
        let mut text =
            serde_json::to_vec(&root).map_err(|error| GlbError::Json(error.to_string()))?;
        json::hold(&text, self.limits)?;
        text.resize(text.len().next_multiple_of(4), b' ');
        let bin = if self.end > 0 { 8 + self.end } else { 0 };
        let length = Cap::FileBytes.hold(20 + text.len() + bin, self.limits.file_bytes)?;
        let word = |length: usize| {
            u32::try_from(length)
                .map(u32::to_le_bytes)
                .map_err(|_| GlbError::Limit(Cap::FileBytes, u64::from(u32::MAX)))
        };
        let mut out = Vec::with_capacity(length);
        out.extend(b"glTF");
        out.extend(2_u32.to_le_bytes());
        out.extend(word(length)?);
        out.extend(word(text.len())?);
        out.extend(b"JSON");
        out.append(&mut text);
        if self.end > 0 {
            out.extend(word(self.end)?);
            out.extend(b"BIN\0");
            for piece in self.pieces {
                out.extend_from_slice(&piece);
                out.resize(out.len() + piece.len().next_multiple_of(4) - piece.len(), 0);
            }
        }
        Ok(out)
    }
}

/// The items of the list under `key`, none when there is no list.
fn items<'a>(root: &'a mut Value, key: &str) -> &'a mut [Value] {
    match root.get_mut(key) {
        Some(Value::Array(items)) => items,
        _ => &mut [],
    }
}

/// Takes the `uri` out of a buffer or an image.
fn take_address(item: &mut Value) -> Result<Option<String>, GlbError> {
    let Some(item) = item.as_object_mut() else {
        return Err(GlbError::Field("uri"));
    };
    match item.remove("uri") {
        None => Ok(None),
        Some(Value::String(address)) => Ok(Some(address)),
        Some(_) => Err(GlbError::Field("uri")),
    }
}

/// Points a view of a buffer at the same bytes in the one buffer.
fn move_view(view: &mut Value, places: &[Option<Place>]) -> Result<(), GlbError> {
    let buffer = json::whole(view, "buffer")?.ok_or(GlbError::Field("buffer"))?;
    let place = places.get(buffer).ok_or(GlbError::Field("buffer"))?;
    let Some(place) = place else {
        view["buffer"] = json!(1);
        return Ok(());
    };
    let start = json::whole(view, "byteOffset")?.unwrap_or(0);
    let length = json::whole(view, "byteLength")?.ok_or(GlbError::Field("byteLength"))?;
    // Else it would show bytes of the next file.
    if start
        .checked_add(length)
        .is_none_or(|end| end > place.length)
    {
        return Err(GlbError::Damaged("a buffer view is outside its buffer"));
    }
    view["buffer"] = json!(0);
    view["byteOffset"] = json!(place.start + start);
    Ok(())
}

/// Where a view says it ends, for the size of a buffer that is not there.
fn end_of(view: &Value) -> usize {
    let part = |key| view.get(key).and_then(json::as_whole).unwrap_or(0);
    part("byteOffset").saturating_add(part("byteLength"))
}
