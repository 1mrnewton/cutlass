//! The movie files export writes, and which picture and sound codecs each
//! one holds.
//!
//! One table for every shell: the desktop's export dialog offers only what
//! fits, and a request that does not fit is refused with why before any
//! frame is drawn. The lists are what the crate's own muxers write and have
//! been checked by writing and reading one movie a format back (a test in
//! `movie.rs`), not every pairing the container's specification allows.

use std::path::Path;

use cutlass_codec::{CodecId, ContainerId};

/// A movie file: its container, and for MP4 and MOV and for Matroska and
/// WebM, which of the two.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MovieFormat {
    #[default]
    Mp4,
    Mov,
    Mkv,
    Webm,
    Avi,
    /// An MPEG transport stream.
    Ts,
}

impl MovieFormat {
    /// Every format, in the order the export dialog lists them.
    pub const ALL: [Self; 6] = [
        Self::Mp4,
        Self::Mov,
        Self::Mkv,
        Self::Webm,
        Self::Avi,
        Self::Ts,
    ];

    /// The name the export dialog shows.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Mp4 => "MP4",
            Self::Mov => "MOV",
            Self::Mkv => "MKV",
            Self::Webm => "WebM",
            Self::Avi => "AVI",
            Self::Ts => "TS",
        }
    }

    /// The file extension, without the dot.
    #[must_use]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mov => "mov",
            Self::Mkv => "mkv",
            Self::Webm => "webm",
            Self::Avi => "avi",
            Self::Ts => "ts",
        }
    }

    /// The container the muxer writes. WebM is Matroska with fewer
    /// codecs, and a `.webm` destination asks the muxer for it.
    #[must_use]
    pub const fn container(self) -> ContainerId {
        match self {
            Self::Mp4 | Self::Mov => ContainerId::Isobmff,
            Self::Mkv | Self::Webm => ContainerId::Matroska,
            Self::Avi => ContainerId::Avi,
            Self::Ts => ContainerId::MpegTs,
        }
    }

    /// The format a movie file's extension names, ignoring case. `.m4v`
    /// is an MP4 and `.m2ts` and `.mts` are transport streams.
    #[must_use]
    pub fn of_path(path: &Path) -> Option<Self> {
        let extension = path.extension()?.to_str()?.to_ascii_lowercase();
        Some(match extension.as_str() {
            "mp4" | "m4v" => Self::Mp4,
            "mov" => Self::Mov,
            "mkv" => Self::Mkv,
            "webm" => Self::Webm,
            "avi" => Self::Avi,
            "ts" | "m2ts" | "mts" => Self::Ts,
            _ => return None,
        })
    }

    /// Whether this file holds pictures coded with `codec`.
    #[must_use]
    pub const fn holds_picture(self, codec: CodecId) -> bool {
        use CodecId::{Av1, H264, Hevc, Mjpeg, Mpeg2, Mpeg4, Prores, Vp8, Vp9};
        match self {
            Self::Mp4 => matches!(codec, H264 | Hevc | Av1 | Mpeg4 | Vp8 | Mpeg2),
            Self::Mov => matches!(codec, H264 | Hevc | Mpeg4 | Prores | Mjpeg),
            Self::Mkv => matches!(
                codec,
                H264 | Hevc | Av1 | Mpeg4 | Vp8 | Vp9 | Mpeg2 | Prores | Mjpeg
            ),
            Self::Webm => matches!(codec, Vp8 | Vp9 | Av1),
            Self::Avi => matches!(codec, H264 | Hevc | Av1 | Mpeg4 | Vp8 | Vp9 | Mpeg2 | Mjpeg),
            Self::Ts => matches!(codec, H264 | Hevc | Mpeg4 | Mpeg2),
        }
    }

    /// Whether this file holds sound coded with `codec` beside its
    /// pictures.
    #[must_use]
    pub const fn holds_sound(self, codec: CodecId) -> bool {
        use CodecId::{Aac, Ac3, Alac, Eac3, Flac, Mp3, Opus, Pcm, Vorbis};
        match self {
            Self::Mp4 => matches!(codec, Aac | Alac | Ac3 | Eac3),
            Self::Mov => matches!(codec, Aac | Alac | Ac3 | Eac3 | Pcm),
            Self::Mkv => matches!(
                codec,
                Aac | Alac | Ac3 | Eac3 | Pcm | Flac | Mp3 | Opus | Vorbis
            ),
            Self::Webm => matches!(codec, Opus | Vorbis),
            Self::Avi => matches!(codec, Aac | Ac3 | Eac3 | Pcm | Flac | Mp3),
            Self::Ts => matches!(codec, Aac | Ac3 | Eac3 | Mp3 | Opus),
        }
    }

    /// Why this file cannot hold `picture` pictures with `sound` beside
    /// them, or `None` when it can. The reason names where the codec goes
    /// instead, so a refusal says what to change.
    #[must_use]
    pub fn refusal(self, picture: CodecId, sound: Option<CodecId>) -> Option<String> {
        if !self.holds_picture(picture) {
            let homes: Vec<Self> = Self::ALL
                .into_iter()
                .filter(|format| format.holds_picture(picture))
                .collect();
            return Some(format!(
                "{} is written in {}",
                codec_name(picture),
                either(&homes)
            ));
        }
        let sound = sound?;
        if self.holds_sound(sound) {
            return None;
        }
        let held: Vec<&str> = SOUNDS
            .into_iter()
            .filter(|codec| self.holds_sound(*codec))
            .map(codec_name)
            .collect();
        Some(format!(
            "{} holds {} sound, not {}",
            article(self),
            list(&held, "or"),
            codec_name(sound)
        ))
    }

    /// The codec a dialog falls back to when the one chosen does not fit.
    #[must_use]
    pub const fn first_picture(self) -> CodecId {
        match self {
            Self::Webm => CodecId::Vp8,
            _ => CodecId::H264,
        }
    }

    /// The sound codec a dialog falls back to when the one chosen does not
    /// fit.
    #[must_use]
    pub const fn first_sound(self) -> CodecId {
        match self {
            Self::Webm => CodecId::Opus,
            _ => CodecId::Aac,
        }
    }
}

/// The sound codecs a movie can carry, in the order a refusal lists them.
const SOUNDS: [CodecId; 9] = [
    CodecId::Aac,
    CodecId::Alac,
    CodecId::Ac3,
    CodecId::Eac3,
    CodecId::Pcm,
    CodecId::Flac,
    CodecId::Mp3,
    CodecId::Opus,
    CodecId::Vorbis,
];

/// What a codec is called, the same in every language.
#[must_use]
pub fn codec_name(codec: CodecId) -> &'static str {
    match codec {
        CodecId::H264 => "H.264",
        CodecId::Hevc => "HEVC",
        CodecId::Av1 => "AV1",
        CodecId::Mpeg4 => "MPEG-4",
        CodecId::Mpeg2 => "MPEG-2",
        CodecId::Vp8 => "VP8",
        CodecId::Vp9 => "VP9",
        CodecId::Prores => "ProRes",
        CodecId::Mjpeg => "Motion JPEG",
        CodecId::Aac => "AAC",
        CodecId::Alac => "ALAC",
        CodecId::Ac3 => "AC-3",
        CodecId::Eac3 => "E-AC-3",
        CodecId::Pcm => "PCM",
        CodecId::Flac => "FLAC",
        CodecId::Mp3 => "MP3",
        CodecId::Opus => "Opus",
        CodecId::Vorbis => "Vorbis",
        _ => "this codec",
    }
}

/// "a MOV", "an MKV": the article goes by how the name is said.
fn article(format: MovieFormat) -> String {
    let an = matches!(
        format,
        MovieFormat::Mp4 | MovieFormat::Mkv | MovieFormat::Avi
    );
    format!("{} {}", if an { "an" } else { "a" }, format.label())
}

/// "a MOV or an MKV"; "no movie" when nothing holds it.
fn either(formats: &[MovieFormat]) -> String {
    if formats.is_empty() {
        return "no movie".to_owned();
    }
    let named: Vec<String> = formats.iter().copied().map(article).collect();
    let named: Vec<&str> = named.iter().map(String::as_str).collect();
    list(&named, "or")
}

/// "A, B or C".
fn list(items: &[&str], last: &str) -> String {
    match items {
        [] => String::new(),
        [one] => (*one).to_owned(),
        [rest @ .., end] => format!("{} {last} {end}", rest.join(", ")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refusal_says_where_the_codec_goes_instead() {
        use CodecId::*;
        assert_eq!(MovieFormat::Mp4.refusal(H264, Some(Aac)), None);
        assert_eq!(MovieFormat::Mp4.refusal(H264, None), None);
        assert_eq!(
            MovieFormat::Mp4.refusal(Prores, None).as_deref(),
            Some("ProRes is written in a MOV or an MKV")
        );
        assert_eq!(
            MovieFormat::Mov.refusal(Vp9, Some(Aac)).as_deref(),
            Some("VP9 is written in an MKV, a WebM or an AVI")
        );
        assert_eq!(
            MovieFormat::Webm.refusal(Vp8, Some(Aac)).as_deref(),
            Some("a WebM holds Opus or Vorbis sound, not AAC")
        );
        assert_eq!(
            MovieFormat::Mp4.refusal(H264, Some(Pcm)).as_deref(),
            Some("an MP4 holds AAC, ALAC, AC-3 or E-AC-3 sound, not PCM")
        );
        assert_eq!(
            MovieFormat::Ts.refusal(Mpeg4, Some(Flac)).as_deref(),
            Some("a TS holds AAC, AC-3, E-AC-3, MP3 or Opus sound, not FLAC")
        );
    }

    #[test]
    fn a_file_name_names_its_format_and_back() {
        for format in MovieFormat::ALL {
            let name = format!("cut.{}", format.extension().to_uppercase());
            assert_eq!(MovieFormat::of_path(Path::new(&name)), Some(format));
        }
        assert_eq!(
            MovieFormat::of_path(Path::new("a.m2ts")),
            Some(MovieFormat::Ts)
        );
        assert_eq!(
            MovieFormat::of_path(Path::new("a.m4v")),
            Some(MovieFormat::Mp4)
        );
        assert_eq!(MovieFormat::of_path(Path::new("a.gif")), None);
        assert_eq!(MovieFormat::of_path(Path::new("cut")), None);
    }

    #[test]
    fn each_format_holds_what_its_muxer_writes() {
        use CodecId::*;
        assert!(MovieFormat::Mov.holds_picture(Prores));
        assert!(!MovieFormat::Mp4.holds_picture(Prores));
        assert!(!MovieFormat::Mov.holds_picture(Av1));
        assert!(MovieFormat::Mkv.holds_picture(Prores) && MovieFormat::Mkv.holds_picture(Vp9));
        assert!(!MovieFormat::Webm.holds_picture(H264));
        assert!(!MovieFormat::Ts.holds_picture(Vp8));
        assert!(!MovieFormat::Avi.holds_picture(Prores));
        assert!(MovieFormat::Mov.holds_sound(Pcm) && !MovieFormat::Mp4.holds_sound(Pcm));
        assert!(!MovieFormat::Webm.holds_sound(Aac));
        assert!(MovieFormat::Ts.holds_sound(Opus) && !MovieFormat::Avi.holds_sound(Opus));
        assert!(MovieFormat::Mkv.holds_sound(Flac));
        for format in MovieFormat::ALL {
            assert!(format.holds_picture(format.first_picture()), "{format:?}");
            assert!(format.holds_sound(format.first_sound()), "{format:?}");
            assert_eq!(MovieFormat::default(), MovieFormat::Mp4);
        }
    }
}
