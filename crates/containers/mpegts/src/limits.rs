//! Work and memory bounds for a hostile transport stream.
//!
//! `cutlass_container::Limits` caps one access unit, the track count, and
//! the header window. These constants bound what a transport stream adds on
//! top: the resync scan, one PSI section, the open-time scan, the tail scan
//! that finds the duration, and the seek bisection.

/// One transport packet, ITU-T H.222.0 clause 2.4.3.2.
pub const TS_PACKET_BYTES: usize = 188;

/// The sync byte that starts every transport packet.
pub const SYNC_BYTE: u8 = 0x47;

/// Bytes the probe looks at: five packets at the widest stride (204) with
/// the first sync anywhere in the first packet.
pub const PROBE_BYTES: usize = 1024;

/// Consecutive sync bytes at one stride that settle the packet size.
pub const SYNC_RUN: usize = 5;

/// Bytes searched for sync bytes in one step after a lost sync. The open
/// searches at most [`MAX_OPEN_SCAN_BYTES`] in all, one bisection probe
/// [`MAX_PROBE_WINDOW_BYTES`] and the rest of a seek
/// [`MAX_SEEK_RESYNC_BYTES`]; a plain read searches on to the next packet.
pub const MAX_RESYNC_BYTES: usize = 1 << 20;

/// Largest PSI section, `section_length` 4093 plus its three header bytes
/// (clause 2.4.4.1). PAT and PMT are capped lower, at 1024, by the
/// specification; private sections use the full span.
pub const MAX_SECTION_BYTES: usize = 4096;

/// Programs read from the PAT. A PAT section holds at most 253.
pub const MAX_PROGRAMS: usize = 256;

/// Descriptors walked in one descriptor loop.
pub const MAX_DESCRIPTORS: usize = 256;

/// Bytes read from the start of the file while open looks for the PAT,
/// the PMT, and the first access unit of each stream.
pub const MAX_OPEN_SCAN_BYTES: u64 = 16 * 1024 * 1024;

/// Bytes read back from the end of the file to find the last timestamp.
/// The window starts at 1 MiB and doubles up to this bound.
pub const MAX_TAIL_SCAN_BYTES: u64 = 16 * 1024 * 1024;

/// Bisection probes in one seek.
pub const MAX_SEEK_PROBES: u32 = 64;

/// Bytes one bisection probe reads before it gives up on finding a
/// timestamp of the track it seeks.
pub const MAX_PROBE_WINDOW_BYTES: u64 = 4 * 1024 * 1024;

/// Bytes without a packet one seek searches outside its bisection probes.
/// Past them the seek takes the input as ended there.
pub const MAX_SEEK_RESYNC_BYTES: u64 = 64 * 1024 * 1024;

/// Seek windows widened backwards, each twice the last, while looking for
/// the keyframe before the target.
pub const MAX_SEEK_WIDENINGS: u32 = 24;

/// Bytes of transport headers one seek reads back from the target looking
/// for a random access point before it frames the stream instead.
pub const MAX_RANDOM_ACCESS_SCAN_BYTES: u64 = 64 * 1024 * 1024;

/// Packets of other tracks held after a seek until the landing packet is
/// returned.
pub const MAX_HELD_PACKETS: usize = 4096;

/// Bytes those packets may hold together. The oldest are dropped past it.
pub const MAX_HELD_BYTES: usize = 32 * 1024 * 1024;

/// Bytes the PES buffers and pending access units of all tracks may hold
/// together. One access unit is still capped by `Limits::max_packet_bytes`.
pub const MAX_BUFFERED_BYTES: usize = 96 * 1024 * 1024;

/// Bytes of a PES payload kept at open to learn a stream's parameters.
pub const MAX_PARAMS_BYTES: usize = 1 << 20;

/// PES packets of one stream searched at open for its parameters.
pub const MAX_PARAMS_PES: u32 = 64;
