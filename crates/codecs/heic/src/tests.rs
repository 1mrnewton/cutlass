//! HEIC files built here, box by box, around tiles from the Rust HEVC
//! encoder: flat colour tiles, so where each one lands after the grid is
//! joined, cut, turned and mirrored can be read back from the picture.

use cutlass_decode::{
    BitDepth, CodecError, CodecId, CodecParams, ColorRange, ColorType, DecodeFactory,
    MatrixCoefficients, Packet, StillImage, Yuv420p,
};
use cutlass_encode::{VideoEncoder, VideoInput};
use cutlass_hevc::HevcEncoder;

use super::{HeifImage, decode_heic, decode_tiles};

/// Full-range BT.601 Y′CbCr of red, green, blue and white.
const RED: [u8; 3] = [76, 85, 255];
const GREEN: [u8; 3] = [150, 44, 21];
const BLUE: [u8; 3] = [29, 255, 107];
const WHITE: [u8; 3] = [255, 128, 128];

const TILE: u32 = 64;

/// One flat tile of `colour`: the decoder configuration and the picture.
fn tile(colour: [u8; 3]) -> (Vec<u8>, Vec<u8>) {
    tile_of(colour, TILE, TILE)
}

/// [`tile`] of `width` by `height`.
fn tile_of(colour: [u8; 3], width: u32, height: u32) -> (Vec<u8>, Vec<u8>) {
    let mut params = CodecParams::video(CodecId::Hevc, width, height);
    params.range = ColorRange::Full;
    params.matrix = MatrixCoefficients::Bt601;
    let mut encoder = HevcEncoder::open(&params).unwrap();
    let samples = (width * height) as usize;
    let picture = Yuv420p::try_new(
        width,
        height,
        vec![colour[0]; samples],
        vec![colour[1]; samples / 4],
        vec![colour[2]; samples / 4],
    )
    .unwrap();
    let mut packets = encoder
        .push(&VideoInput {
            picture,
            pts: 0,
            duration: 1,
            timescale: 1,
            force_keyframe: true,
        })
        .unwrap();
    packets.extend(encoder.drain().unwrap());
    (encoder.extradata().to_vec(), packets.remove(0).data)
}

fn boxed(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = u32::try_from(payload.len() + 8)
        .unwrap()
        .to_be_bytes()
        .to_vec();
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    out
}

fn full(kind: &[u8; 4], version: u8, payload: &[u8]) -> Vec<u8> {
    let mut body = vec![version, 0, 0, 0];
    body.extend_from_slice(payload);
    boxed(kind, &body)
}

/// What the file says about its picture.
struct Layout {
    columns: u8,
    rows: u8,
    /// The grid's output size; `None` stores one tile as the picture.
    output: Option<(u16, u16)>,
    /// `irot` quarter turns anticlockwise, when stored.
    turn: Option<u8>,
    /// `imir` axis, when stored.
    mirror: Option<u8>,
    /// Store an `nclx` colour box naming full-range BT.601.
    nclx: bool,
    major: &'static [u8; 4],
}

impl Layout {
    fn grid(columns: u8, rows: u8, width: u16, height: u16) -> Self {
        Self {
            columns,
            rows,
            output: Some((width, height)),
            turn: None,
            mirror: None,
            nclx: true,
            major: b"heic",
        }
    }
}

const GRID_ID: u16 = 100;

/// A HEIC file of `tiles` (row by row) laid out as `layout` says.
fn heic(layout: &Layout, tiles: &[[u8; 3]]) -> Vec<u8> {
    let encoded: Vec<_> = tiles.iter().map(|&colour| tile(colour)).collect();
    let config = encoded[0].0.clone();
    let ids: Vec<u16> = (1..=u16::try_from(tiles.len()).unwrap()).collect();
    let is_grid = layout.output.is_some();
    let primary = if is_grid { GRID_ID } else { ids[0] };

    let mut grid = vec![0, 0, layout.rows - 1, layout.columns - 1];
    if let Some((width, height)) = layout.output {
        grid.extend_from_slice(&width.to_be_bytes());
        grid.extend_from_slice(&height.to_be_bytes());
    }

    // Properties, 1-based: decoder configuration, tile size, picture size,
    // colour, turn, mirror.
    let mut properties = boxed(b"hvcC", &config);
    let mut size = Vec::new();
    size.extend_from_slice(&TILE.to_be_bytes());
    size.extend_from_slice(&TILE.to_be_bytes());
    properties.extend(full(b"ispe", 0, &size));
    let (width, height) = layout.output.map_or((TILE, TILE), |(width, height)| {
        (u32::from(width), u32::from(height))
    });
    let mut size = Vec::new();
    size.extend_from_slice(&width.to_be_bytes());
    size.extend_from_slice(&height.to_be_bytes());
    properties.extend(full(b"ispe", 0, &size));
    let mut colour = b"nclx".to_vec();
    for code in [1_u16, 13, 6] {
        colour.extend_from_slice(&code.to_be_bytes());
    }
    colour.push(0x80);
    properties.extend(boxed(b"colr", &colour));
    properties.extend(boxed(b"irot", &[layout.turn.unwrap_or(0)]));
    properties.extend(boxed(b"imir", &[layout.mirror.unwrap_or(0)]));

    let mut picture_properties = vec![3_u8];
    if layout.nclx {
        picture_properties.push(4);
    }
    if layout.turn.is_some() {
        picture_properties.push(0x80 | 5);
    }
    if layout.mirror.is_some() {
        picture_properties.push(0x80 | 6);
    }
    let mut associations: Vec<(u16, Vec<u8>)> = Vec::new();
    for &id in &ids {
        if is_grid {
            associations.push((id, vec![0x80 | 1, 2]));
        } else {
            let mut own = vec![0x80 | 1];
            own.extend(&picture_properties);
            associations.push((id, own));
        }
    }
    if is_grid {
        associations.push((GRID_ID, picture_properties));
    }
    let mut ipma = u32::try_from(associations.len())
        .unwrap()
        .to_be_bytes()
        .to_vec();
    for (id, links) in &associations {
        ipma.extend_from_slice(&id.to_be_bytes());
        ipma.push(u8::try_from(links.len()).unwrap());
        ipma.extend(links);
    }
    let iprp = boxed(
        b"iprp",
        &[boxed(b"ipco", &properties), full(b"ipma", 0, &ipma)].concat(),
    );

    let mut infos = Vec::new();
    let mut entries = 0_u16;
    let mut info = |id: u16, kind: &[u8; 4]| {
        let mut body = id.to_be_bytes().to_vec();
        body.extend_from_slice(&[0, 0]);
        body.extend_from_slice(kind);
        body.push(0);
        infos.extend(full(b"infe", 2, &body));
        entries += 1;
    };
    for &id in &ids {
        info(id, b"hvc1");
    }
    if is_grid {
        info(GRID_ID, b"grid");
    }
    let iinf = full(
        b"iinf",
        0,
        &[entries.to_be_bytes().to_vec(), infos].concat(),
    );

    let iref = if is_grid {
        let mut body = GRID_ID.to_be_bytes().to_vec();
        body.extend_from_slice(&u16::try_from(ids.len()).unwrap().to_be_bytes());
        for id in &ids {
            body.extend_from_slice(&id.to_be_bytes());
        }
        full(b"iref", 0, &boxed(b"dimg", &body))
    } else {
        Vec::new()
    };

    let mut hdlr = vec![0; 4];
    hdlr.extend_from_slice(b"pict");
    hdlr.extend_from_slice(&[0; 13]);
    let hdlr = full(b"hdlr", 0, &hdlr);
    let pitm = full(b"pitm", 0, &primary.to_be_bytes());
    let idat = boxed(b"idat", &grid);

    // `iloc` holds absolute offsets of the tiles in `mdat`; its size does
    // not depend on them, so the meta box is built once to measure it.
    let meta_with = |mdat_payload: u32| {
        let count = ids.len() + usize::from(is_grid);
        let mut iloc = vec![0x44, 0x00];
        iloc.extend_from_slice(&u16::try_from(count).unwrap().to_be_bytes());
        let mut at = mdat_payload;
        for (id, (_, bytes)) in ids.iter().zip(&encoded) {
            iloc.extend_from_slice(&id.to_be_bytes());
            iloc.extend_from_slice(&[0, 0, 0, 0, 0, 1]);
            iloc.extend_from_slice(&at.to_be_bytes());
            let len = u32::try_from(bytes.len()).unwrap();
            iloc.extend_from_slice(&len.to_be_bytes());
            at += len;
        }
        if is_grid {
            iloc.extend_from_slice(&GRID_ID.to_be_bytes());
            iloc.extend_from_slice(&[0, 1, 0, 0, 0, 1, 0, 0, 0, 0]);
            iloc.extend_from_slice(&u32::try_from(grid.len()).unwrap().to_be_bytes());
        }
        full(
            b"meta",
            0,
            &[
                hdlr.clone(),
                pitm.clone(),
                iinf.clone(),
                full(b"iloc", 1, &iloc),
                iref.clone(),
                iprp.clone(),
                idat.clone(),
            ]
            .concat(),
        )
    };
    let mut ftyp = layout.major.to_vec();
    ftyp.extend_from_slice(&[0, 0, 0, 0]);
    ftyp.extend_from_slice(b"mif1heic");
    let ftyp = boxed(b"ftyp", &ftyp);
    let head = ftyp.len() + meta_with(0).len() + 8;
    let meta = meta_with(u32::try_from(head).unwrap());
    let mdat: Vec<u8> = encoded
        .iter()
        .flat_map(|(_, bytes)| bytes.clone())
        .collect();
    [ftyp, meta, boxed(b"mdat", &mdat)].concat()
}

/// The RGB of pixel (`x`, `y`) of an 8-bit RGB picture.
fn pixel(image: &StillImage, x: u32, y: u32) -> [u16; 3] {
    let at = usize::try_from((y * image.width + x) * 3).unwrap();
    [
        image.samples[at],
        image.samples[at + 1],
        image.samples[at + 2],
    ]
}

fn near(found: [u16; 3], wanted: [u16; 3]) -> bool {
    found
        .iter()
        .zip(wanted)
        .all(|(&found, wanted)| found.abs_diff(wanted) <= 8)
}

const RED_RGB: [u16; 3] = [255, 0, 0];
const GREEN_RGB: [u16; 3] = [0, 255, 0];
const BLUE_RGB: [u16; 3] = [0, 0, 255];
const WHITE_RGB: [u16; 3] = [255, 255, 255];

#[test]
fn a_grid_of_tiles_is_joined_and_cut_to_its_output_size() {
    let file = heic(&Layout::grid(2, 2, 120, 100), &[RED, GREEN, BLUE, WHITE]);
    let image = decode_heic(&file).unwrap();
    assert_eq!((image.width, image.height), (120, 100));
    assert_eq!(
        (image.color, image.depth),
        (ColorType::Rgb, BitDepth::Eight)
    );
    let corners = [
        pixel(&image, 2, 2),
        pixel(&image, 117, 2),
        pixel(&image, 2, 97),
        pixel(&image, 117, 97),
    ];
    let wanted = [RED_RGB, GREEN_RGB, BLUE_RGB, WHITE_RGB];
    for (found, wanted) in corners.into_iter().zip(wanted) {
        assert!(near(found, wanted), "{found:?} is not {wanted:?}");
    }
}

#[test]
fn a_turn_makes_the_picture_upright() {
    // A quarter turn anticlockwise: the stored top right comes to the top
    // left, and the stored 120 by 100 shows 100 by 120.
    let mut layout = Layout::grid(2, 2, 120, 100);
    layout.turn = Some(1);
    let image = decode_heic(&heic(&layout, &[RED, GREEN, BLUE, WHITE])).unwrap();
    assert_eq!((image.width, image.height), (100, 120));
    assert!(near(pixel(&image, 2, 2), GREEN_RGB));
    assert!(near(pixel(&image, 97, 2), WHITE_RGB));
    assert!(near(pixel(&image, 2, 117), RED_RGB));
    assert!(near(pixel(&image, 97, 117), BLUE_RGB));

    // Three quarter turns anticlockwise, a phone held upright.
    layout.turn = Some(3);
    let image = decode_heic(&heic(&layout, &[RED, GREEN, BLUE, WHITE])).unwrap();
    assert_eq!((image.width, image.height), (100, 120));
    assert!(near(pixel(&image, 2, 2), BLUE_RGB));
    assert!(near(pixel(&image, 97, 2), RED_RGB));
}

#[test]
fn a_mirror_flips_the_picture() {
    let mut layout = Layout::grid(2, 1, 128, 64);
    layout.mirror = Some(0);
    let image = decode_heic(&heic(&layout, &[RED, BLUE])).unwrap();
    assert!(near(pixel(&image, 2, 30), BLUE_RGB));
    assert!(near(pixel(&image, 125, 30), RED_RGB));

    let mut layout = Layout::grid(1, 2, 64, 128);
    layout.mirror = Some(1);
    let image = decode_heic(&heic(&layout, &[RED, BLUE])).unwrap();
    assert!(near(pixel(&image, 30, 2), BLUE_RGB));
    assert!(near(pixel(&image, 30, 125), RED_RGB));
}

#[test]
fn one_tile_is_the_picture_and_the_stream_names_its_colour() {
    let mut layout = Layout::grid(1, 1, 0, 0);
    layout.output = None;
    layout.nclx = false;
    let image = decode_heic(&heic(&layout, &[GREEN])).unwrap();
    assert_eq!((image.width, image.height), (64, 64));
    assert!(near(pixel(&image, 32, 32), GREEN_RGB));
}

#[test]
fn the_still_container_opens_a_heic_as_one_upright_picture() {
    use cutlass_container::{Demux, Input, Limits};
    let mut layout = Layout::grid(2, 2, 120, 100);
    layout.turn = Some(3);
    layout.major = b"mif1";
    let file = heic(&layout, &[RED, GREEN, BLUE, WHITE]);
    let length = u64::try_from(file.len()).unwrap();
    let input = Input::random(
        std::io::Cursor::new(file.clone()),
        length,
        Limits::standard(),
    );
    let mut demux = cutlass_still::StillDemux::open(input).unwrap();
    assert_eq!(demux.kind(), cutlass_still::StillKind::Heic);
    let size = demux.streams()[0].params().size().unwrap();
    assert_eq!((size.width(), size.height()), (100, 120));
    let packet = demux.read_packet().unwrap().unwrap();
    assert_eq!(packet.bytes(), file.as_slice());
    assert!(demux.read_packet().unwrap().is_none());

    let mut factory = DecodeFactory::new();
    super::register_decoders(&mut factory);
    let mut decoder = factory
        .open(&CodecParams::video(CodecId::Heic, 100, 120))
        .unwrap();
    let pictures = decoder
        .decode_picture(&Packet::video(file, 0, 0, 0, true))
        .unwrap();
    assert_eq!(
        (pictures[0].image.width, pictures[0].image.height),
        (100, 120)
    );
}

#[test]
fn a_broken_file_is_an_error_and_not_a_panic() {
    let file = heic(&Layout::grid(2, 2, 120, 100), &[RED, GREEN, BLUE, WHITE]);
    for cut in [12, 40, file.len() / 2, file.len() - 1] {
        assert!(decode_heic(&file[..cut]).is_err(), "cut at {cut}");
    }
    // The grid asks for more tiles than it links.
    let mut short = Layout::grid(2, 2, 120, 100);
    short.rows = 3;
    assert!(matches!(
        decode_heic(&heic(&short, &[RED, GREEN, BLUE, WHITE])),
        Err(CodecError::Malformed { .. })
    ));
    // A grid output larger than its tiles cover.
    let too_big = heic(&Layout::grid(2, 2, 200, 100), &[RED, GREEN, BLUE, WHITE]);
    assert!(decode_heic(&too_big).is_err());
}

#[test]
fn a_photo_past_the_pixel_limit_is_refused_before_its_tiles_decode() {
    let file = heic(&Layout::grid(1, 1, 8200, 8192), &[RED]);
    assert_eq!(
        decode_heic(&file).unwrap_err(),
        CodecError::Limit {
            what: "heif picture size"
        }
    );
}

#[test]
fn tiles_larger_than_their_share_of_the_photo_are_refused() {
    let (config, bytes) = tile_of(RED, 256, 256);
    // A grid whose every cell names the same bytes: each cell is decoded
    // and kept.
    let layout = |columns: u32, rows: u32| HeifImage {
        coded_width: 1024,
        coded_height: 1024,
        width: 1024,
        height: 1024,
        columns,
        rows,
        config: config.clone(),
        tiles: vec![vec![(0, bytes.len())]; (columns * rows) as usize],
        transforms: Vec::new(),
        color: None,
        icc: Vec::new(),
    };
    assert_eq!(decode_tiles(&bytes, &layout(4, 4)).unwrap().len(), 16);
    assert_eq!(
        decode_tiles(&bytes, &layout(64, 64)).map(|tiles| tiles.len()),
        Err(CodecError::Limit {
            what: "pictures in one packet"
        })
    );
}
