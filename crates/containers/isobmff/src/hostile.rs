//! Small files that ask for far more work or memory than they hold.

use crate::IsoBmff;
use crate::legacy::{Demux, Error, SliceSource};
use crate::limits::MAX_SAMPLES;

/// The three words of a sample table that states a constant size.
#[derive(Clone, Copy)]
struct Stated {
    size: u32,
    count: u32,
}

fn boxed(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = words(&[u32::try_from(payload.len() + 8).unwrap()]);
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    out
}

/// A box with a zero version and flags word before `rows`.
fn full(kind: &[u8; 4], rows: &[u32]) -> Vec<u8> {
    let mut body = vec![0; 4];
    body.extend(words(rows));
    boxed(kind, &body)
}

fn words(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_be_bytes())
        .collect()
}

fn ftyp() -> Vec<u8> {
    boxed(b"ftyp", b"isom\0\0\0\0isom")
}

fn mvhd() -> Vec<u8> {
    full(b"mvhd", &[0, 0, 1000, 0])
}

/// A `video` track of `stated` samples in one chunk at `chunk`.
fn trak(id: u32, chunk: u32, stated: Stated, before_mdia: &[u8]) -> Vec<u8> {
    let mut tkhd = vec![0, 0, id, 0, 0];
    tkhd.extend([0; 15]);
    let mut entry = vec![0; 78];
    entry[7] = 1;
    let mut stsd = vec![0, 0, 0, 0, 0, 0, 0, 1];
    stsd.extend(boxed(b"avc1", &entry));
    let mut stbl = boxed(b"stsd", &stsd);
    if stated.count > 0 {
        stbl.extend(full(b"stts", &[1, stated.count, 1]));
        stbl.extend(full(b"stsc", &[1, 1, stated.count, 1]));
        stbl.extend(full(b"stco", &[1, chunk]));
    }
    stbl.extend(full(b"stsz", &[stated.size, stated.count]));
    let mut mdia = full(b"mdhd", &[0, 0, 1000, 0, 0]);
    mdia.extend(boxed(b"hdlr", b"\0\0\0\0\0\0\0\0vide"));
    mdia.extend(boxed(b"minf", &boxed(b"stbl", &stbl)));
    let mut body = full(b"tkhd", &tkhd);
    body.extend_from_slice(before_mdia);
    body.extend(boxed(b"mdia", &mdia));
    boxed(b"trak", &body)
}

fn moov(children: &[Vec<u8>]) -> Vec<u8> {
    let mut body = mvhd();
    body.extend(children.concat());
    boxed(b"moov", &body)
}

fn open(bytes: &[u8]) -> Result<IsoBmff, Error> {
    IsoBmff::open(&mut SliceSource::new(bytes))
}

fn refused(bytes: &[u8]) -> Error {
    match open(bytes) {
        Ok(_) => panic!("the file opened"),
        Err(error) => error,
    }
}

#[test]
fn a_constant_size_claims_no_more_samples_than_the_file_has_bytes() {
    let count = u32::try_from(MAX_SAMPLES).unwrap();
    let mut file = ftyp();
    file.extend(moov(&[trak(1, 0, Stated { size: 1, count }, &[])]));
    assert_eq!(
        refused(&file),
        Error::HostileSize {
            at: 0,
            claimed: MAX_SAMPLES
        }
    );
    // A size the file does hold still opens and reads.
    let stated = Stated { size: 2, count: 3 };
    let mut file = ftyp();
    let data_at = u32::try_from(file.len() + 8).unwrap();
    file.extend(boxed(b"mdat", b"aabbcc"));
    file.extend(moov(&[trak(1, data_at, stated, &[])]));
    let mut movie = open(&file).unwrap();
    let mut source = SliceSource::new(&file);
    for want in [b"aa", b"bb", b"cc"] {
        assert_eq!(
            movie.read_packet(&mut source).unwrap().unwrap().payload,
            want
        );
    }
    assert!(movie.read_packet(&mut source).unwrap().is_none());
}

/// A movie whose samples are all in fragments, with one `trex` for track 1.
fn fragmented(trex: &[Vec<u8>]) -> Vec<u8> {
    let mut file = ftyp();
    file.extend(moov(&[
        trak(1, 0, Stated { size: 0, count: 0 }, &[]),
        boxed(b"mvex", &trex.concat()),
    ]));
    file
}

fn trex(id: u32, size: u32) -> Vec<u8> {
    full(b"trex", &[id, 1, 1, size, 0])
}

/// A fragment of `count` samples of one byte, with no row for any of them.
fn traf(id: u32, count: u32) -> Vec<u8> {
    let mut body = boxed(b"tfhd", &words(&[0x18, id, 1, 1]));
    body.extend(boxed(b"trun", &words(&[0, count])));
    boxed(b"traf", &body)
}

/// Read to the end, and count the packets of a file that opens.
fn packets(bytes: &[u8]) -> Result<usize, Error> {
    let mut source = SliceSource::new(bytes);
    let mut movie = IsoBmff::open(&mut source)?;
    let mut count = 0;
    while movie.read_packet(&mut source)?.is_some() {
        count += 1;
    }
    Ok(count)
}

#[test]
fn a_run_without_rows_claims_no_more_samples_than_the_file_has_bytes() {
    let mut file = fragmented(&[trex(1, 1)]);
    file.extend(boxed(b"moof", &traf(1, 4_000_000)));
    assert!(matches!(
        refused(&file),
        Error::HostileSize {
            claimed: 4_000_000,
            ..
        }
    ));
    // Many runs that each fit do not add up to more than a few passes.
    let mut file = fragmented(&[trex(1, 1)]);
    for _ in 0..40 {
        file.extend(boxed(b"moof", &traf(1, 1_000)));
    }
    assert!(matches!(
        refused(&file),
        Error::HostileSize { claimed: 1_000, .. }
    ));
}

#[test]
fn a_fragment_of_an_unknown_track_costs_nothing_and_keeps_the_next_ones_place() {
    // The run of track 9 holds the first two bytes, and track 1 follows it.
    let mut file = fragmented(&[trex(1, 1)]);
    let mut run = boxed(b"tfhd", &words(&[0x18, 9, 1, 1]));
    let at = words(&[1, 2, 0]);
    run.extend(boxed(b"trun", &at));
    let known = traf(1, 3);
    let moof_len = 8 + 8 + run.len() + known.len();
    let offset = u32::try_from(moof_len + 8).unwrap().to_be_bytes();
    let last = run.len() - 4;
    run[last..].copy_from_slice(&offset);
    let mut body = boxed(b"traf", &run);
    body.extend(known);
    let moof = boxed(b"moof", &body);
    assert_eq!(moof.len(), moof_len);
    file.extend(moof);
    file.extend(boxed(b"mdat", b"xxabc"));
    let mut source = SliceSource::new(&file);
    let mut movie = IsoBmff::open(&mut source).unwrap();
    for want in [b"a", b"b", b"c"] {
        let packet = movie.read_packet(&mut source).unwrap().unwrap();
        assert_eq!((packet.track_id, packet.payload.as_slice()), (1, &want[..]));
    }
    assert!(movie.read_packet(&mut source).unwrap().is_none());

    // 400 fragments of four million samples each, 1.6 billion in all.
    let mut file = fragmented(&[trex(1, 1)]);
    for _ in 0..400 {
        file.extend(boxed(b"moof", &traf(9, 4_000_000)));
    }
    assert_eq!(packets(&file), Ok(0));
}

#[test]
fn fragment_defaults_are_found_by_track_and_not_by_a_scan() {
    // 60,000 defaults and 60,000 fragments that name the last one: 3.6
    // billion comparisons by scan, and a copy of every default per `moof`.
    let rows: Vec<Vec<u8>> = (2..60_000).chain([1]).map(|id| trex(id, 1)).collect();
    let mut file = fragmented(&rows);
    let empty = boxed(b"traf", &boxed(b"tfhd", &words(&[0, 1])));
    file.extend(boxed(b"moof", &empty.repeat(60_000)));
    for _ in 0..20_000 {
        file.extend(boxed(b"moof", &[]));
    }
    let started = std::time::Instant::now();
    assert_eq!(packets(&file), Ok(0));
    assert!(started.elapsed().as_secs() < 10, "{:?}", started.elapsed());

    // The first default for a track is the one that counts.
    let mut file = fragmented(&[trex(1, 2), trex(1, 3)]);
    let mut run = boxed(b"tfhd", &words(&[0x02_0000, 1]));
    let offset = u32::try_from(8 + 8 + 16 + 20 + 8).unwrap();
    run.extend(boxed(b"trun", &words(&[1, 2, offset])));
    file.extend(boxed(b"moof", &boxed(b"traf", &run)));
    file.extend(boxed(b"mdat", b"aabb"));
    let mut source = SliceSource::new(&file);
    let mut movie = IsoBmff::open(&mut source).unwrap();
    for want in [b"aa", b"bb"] {
        assert_eq!(
            movie.read_packet(&mut source).unwrap().unwrap().payload,
            want
        );
    }
}

#[test]
fn a_file_of_empty_fragments_and_media_is_read_in_one_pass() {
    // 200,000 pairs: twenty billion comparisons if each looks through the
    // media found before it.
    let mut file = fragmented(&[trex(1, 1)]);
    let mut pair = boxed(b"moof", &[]);
    pair.extend(boxed(b"mdat", b"x"));
    file.extend(pair.repeat(200_000));
    let started = std::time::Instant::now();
    assert_eq!(packets(&file), Ok(0));
    assert!(started.elapsed().as_secs() < 10, "{:?}", started.elapsed());
}

/// [`fragmented`], with a media duration stated, so that opening the file
/// does not walk its fragments.
fn fragmented_and_timed() -> Vec<u8> {
    let mut file = fragmented(&[trex(1, 1)]);
    let mdhd = file.windows(4).position(|kind| kind == b"mdhd").unwrap();
    file[mdhd + 20..mdhd + 24].copy_from_slice(&5_000u32.to_be_bytes());
    file
}

#[test]
fn one_read_passes_a_bounded_number_of_boxes() {
    // Linear, but a file of a few gigabytes kept one call busy for minutes.
    let count = usize::try_from(crate::limits::MAX_ATOMS).unwrap();
    for (kind, start) in [(b"free", boxed(b"moof", &[])), (b"moof", Vec::new())] {
        let mut file = fragmented_and_timed();
        file.extend(start);
        file.extend(boxed(kind, &[]).repeat(count + 10));
        assert!(matches!(
            packets(&file),
            Err(Error::Limit { what: "boxes", .. })
        ));
    }
}

#[test]
fn reading_on_does_not_give_the_same_bytes_again_without_end() {
    // 40 fragments of 1,000 samples over the same 1,000 bytes. Ten times as
    // long a file would hold a hundred times the packets.
    let mut file = ftyp();
    let base = u32::try_from(file.len() + 8).unwrap();
    let head = boxed(b"mdat", &[7; 1_000]);
    file.extend(head);
    file.extend(fragmented_and_timed().split_off(ftyp().len()));
    let mut run = boxed(b"tfhd", &words(&[0x19, 1, 0, base, 1, 1]));
    run.extend(boxed(b"trun", &words(&[0, 1_000])));
    let moof = boxed(b"moof", &boxed(b"traf", &run));
    let mut few = file.clone();
    few.extend(moof.repeat(3));
    assert_eq!(packets(&few), Ok(3_000));
    file.extend(moof.repeat(40));
    assert!(matches!(
        packets(&file),
        Err(Error::HostileSize { claimed: 1_000, .. })
    ));
}

/// A HEIF file whose `meta` lists `ids` as items of kind `kind`, then `boxes`.
fn heif(ids: std::ops::RangeInclusive<u32>, boxes: &[Vec<u8>]) -> Vec<u8> {
    let mut iinf = words(&[0x0100_0000, u32::try_from(ids.clone().count()).unwrap()]);
    for id in ids {
        let mut infe = words(&[0x0300_0000, id]);
        infe.extend([0, 0]);
        infe.extend(b"hvc1");
        iinf.extend(boxed(b"infe", &infe));
    }
    let mut meta = vec![0; 4];
    meta.extend(boxed(b"hdlr", b"\0\0\0\0\0\0\0\0pict"));
    meta.extend(boxed(b"iinf", &iinf));
    meta.extend(boxes.concat());
    let mut file = boxed(b"ftyp", b"mif1\0\0\0\0heic");
    file.extend(boxed(b"meta", &meta));
    file
}

/// An `iloc` of version 2, whose rows are `(id, extent_count, extents)`.
fn iloc(widths: u8, rows: &[(u32, u16, Vec<u8>)]) -> Vec<u8> {
    let mut body = vec![2, 0, 0, 0, widths, 0];
    body.extend(words(&[u32::try_from(rows.len()).unwrap()]));
    for (id, count, extents) in rows {
        body.extend(words(&[*id]));
        body.extend([0; 4]);
        body.extend(count.to_be_bytes());
        body.extend(extents);
    }
    boxed(b"iloc", &body)
}

#[test]
fn item_extents_of_no_width_are_not_walked() {
    // 200,000 rows of 65,535 extents: thirteen billion, in 2.4 MB.
    let rows: Vec<_> = (0..200_000).map(|_| (1, u16::MAX, Vec::new())).collect();
    let started = std::time::Instant::now();
    assert_eq!(
        refused(&heif(1..=1, &[iloc(0, &rows)])),
        Error::Unsupported {
            what: "split item extents"
        }
    );
    assert!(started.elapsed().as_secs() < 10, "{:?}", started.elapsed());
    // The rows after an item in pieces are still found: item 2 is read at
    // its own place, and a list cut short is an error.
    let split = words(&[1, 1, 2, 1, 3, 1]);
    let short = heif(1..=1, &[iloc(0x44, &[(1, 3, split[..20].to_vec())])]);
    assert!(matches!(refused(&short), Error::Truncated { .. }));
    let file = heif(
        2..=2,
        &[iloc(0x44, &[(1, 3, split), (2, 1, words(&[4, 4]))])],
    );
    let mut file = file;
    file.extend(boxed(b"mdat", b"x"));
    let mut source = SliceSource::new(&file);
    let mut movie = IsoBmff::open(&mut source).unwrap();
    assert_eq!(
        movie.read_packet(&mut source),
        Err(Error::SampleExtendsPastMedia { offset: 4, size: 4 })
    );
}

/// An `iprp` whose one property is the `config` that every id is given.
fn iprp(ids: std::ops::RangeInclusive<u32>, config: &[u8]) -> Vec<u8> {
    let mut ipma = words(&[0x0100_0000, u32::try_from(ids.clone().count()).unwrap()]);
    for id in ids {
        ipma.extend(words(&[id]));
        ipma.extend([1, 1]);
    }
    let mut body = boxed(b"ipco", &boxed(b"hvcC", config));
    body.extend(boxed(b"ipma", &ipma));
    boxed(b"iprp", &body)
}

#[test]
fn items_that_share_a_configuration_do_not_each_copy_it() {
    // 20,000 items and one megabyte: 20 GB as copies, and a copy each is
    // seconds of work even when none is kept.
    let config = vec![7; 1 << 20];
    let rows: Vec<_> = (1..=20_000).map(|id| (id, 1, words(&[0, 1]))).collect();
    let file = heif(1..=20_000, &[iloc(0x44, &rows), iprp(1..=20_000, &config)]);
    let started = std::time::Instant::now();
    let movie = open(&file).unwrap();
    assert!(started.elapsed().as_secs() < 10, "{:?}", started.elapsed());
    assert_eq!(movie.streams().len(), 1);
    assert_eq!(movie.streams()[0].params.extradata, config);
    assert_eq!(movie.streams()[0].params.duration_ticks, 20_000);
}

#[test]
fn kinds_of_item_do_not_multiply_a_configuration() {
    // 64 kinds that share 2 MB: 128 MB of streams from one property.
    let mut file = heif(
        1..=64,
        &[
            iloc(
                0x44,
                &(1..=64)
                    .map(|id| (id, 1, words(&[0, 1])))
                    .collect::<Vec<_>>(),
            ),
            iprp(1..=64, &vec![7; 2 << 20]),
        ],
    );
    let mut kind = 0u8;
    for at in 0..2_000 {
        if file[at..].starts_with(b"hvc1") {
            file[at + 3] = kind;
            kind += 1;
        }
    }
    assert_eq!(kind, 64);
    assert!(matches!(
        refused(&file),
        Error::Limit {
            what: "item configuration",
            ..
        }
    ));
}

#[test]
fn item_rows_find_their_item_without_a_scan() {
    // 100,000 items, and as many rows in each list that name none of them:
    // twenty billion comparisons by scan.
    let absent = 200_001..=300_000;
    let rows: Vec<_> = absent.clone().map(|id| (id, 0, Vec::new())).collect();
    let file = heif(1..=100_000, &[iloc(0, &rows), iprp(absent, b"x")]);
    let started = std::time::Instant::now();
    assert_eq!(refused(&file), Error::Missing { what: "moov" });
    assert!(started.elapsed().as_secs() < 10, "{:?}", started.elapsed());
}

#[test]
fn the_boxes_at_the_top_of_a_file_are_counted() {
    let mut file = ftyp();
    let count = usize::try_from(crate::limits::MAX_ATOMS).unwrap();
    file.extend(boxed(b"mdat", &[]).repeat(count));
    assert!(matches!(refused(&file), Error::Limit { what: "boxes", .. }));
}

#[test]
fn index_rows_of_every_sidx_share_one_limit() {
    let mut body = words(&[0, 1, 1000, 0, 0, 65_535]);
    body.extend(words(&[1, 1, 0]).repeat(65_535));
    let sidx = boxed(b"sidx", &body);
    let mut file = ftyp();
    file.extend(sidx.repeat(62));
    let error = refused(&file);
    assert!(
        matches!(error, Error::Limit { what: "table rows", value } if value < 4_100_000),
        "{error:?}"
    );
}

#[test]
fn the_edit_limit_holds_for_a_list_in_several_boxes() {
    let stated = Stated { size: 0, count: 0 };
    let elst = |count: u32| {
        let mut rows = vec![count];
        rows.extend([1, 0, 0x0001_0000].repeat(usize::try_from(count).unwrap()));
        full(b"elst", &rows)
    };
    let movie = |edts: &[Vec<u8>]| {
        let mut file = ftyp();
        file.extend(moov(&[trak(1, 0, stated, &edts.concat())]));
        file
    };
    let limit = Error::Limit {
        what: "edits",
        value: 4_097,
    };
    let in_one = [elst(4_000), elst(97)].concat();
    assert_eq!(refused(&movie(&[boxed(b"edts", &in_one)])), limit);
    let apart = [boxed(b"edts", &elst(4_000)), boxed(b"edts", &elst(97))];
    assert_eq!(refused(&movie(&apart)), limit);
    let full_list = [elst(4_000), elst(96)].concat();
    let opened = open(&movie(&[boxed(b"edts", &full_list)])).unwrap();
    assert_eq!(opened.streams()[0].edits.len(), 4_096);
}

#[test]
fn two_tracks_with_one_id_are_refused() {
    let stated = Stated { size: 0, count: 0 };
    let movie = |second| {
        let mut file = ftyp();
        file.extend(moov(&[
            trak(1, 0, stated, &[]),
            trak(second, 0, stated, &[]),
        ]));
        file
    };
    assert_eq!(refused(&movie(1)), Error::DuplicateTrack { id: 1 });
    assert!(matches!(
        crate::IsoBmffFile::open(std::io::Cursor::new(movie(1))),
        Err(cutlass_container::OpenError::DuplicateTrack { id: 1 })
    ));
    assert_eq!(open(&movie(2)).unwrap().streams().len(), 2);
}
