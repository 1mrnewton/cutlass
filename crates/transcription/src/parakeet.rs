use std::path::Path;

use cutlass_ml::{Linear, Precision};
use safetensors::tensor::{Dtype, SafeTensors};

use crate::conformer::{CTC, Conformer, HIDDEN, Tensors};
use crate::features::{self, ENCODER_HOP_MS, N_MELS};
use crate::prepare::Pcm;
use crate::search::{self, Span};
use crate::words::{RecognizedWord, Utterance};
use crate::{ModelError, RecognizeError, Recognizer};

const VOCAB: usize = 1025;
const BLANK: usize = 1024;
/// Word-piece boundary in the vocabulary.
const BOUNDARY: char = '\u{2581}';

/// FastConformer CTC.
///
/// `open` reads `model.safetensors` and `tokenizer.json` from `dir`. The graph
/// is the 0.6B English checkpoint: 24 layers, 80 mel bins, vocabulary 1025,
/// blank at 1024. It runs on `cutlass-ml`, on the CPU, in 32-bit floats.
pub struct Parakeet {
    encoder: Conformer,
    /// The CTC head: a 1 by 1 convolution, which is a linear layer over
    /// the encoder's rows.
    ctc: Linear,
    vocab: Vec<String>,
}

impl Tensors for SafeTensors<'_> {
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, ModelError> {
        let view = self.tensor(name).map_err(|_| ModelError::Weights)?;
        if view.dtype() != Dtype::F32 || view.shape() != shape {
            return Err(ModelError::Shape);
        }
        let (values, rest) = view.data().as_chunks::<4>();
        if !rest.is_empty() {
            return Err(ModelError::Weights);
        }
        Ok(values
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect())
    }
}

impl Parakeet {
    pub fn cpu(dir: &Path) -> Result<Self, ModelError> {
        let bytes =
            std::fs::read(dir.join("model.safetensors")).map_err(|_| ModelError::Weights)?;
        let file = SafeTensors::deserialize(&bytes).map_err(|_| ModelError::Weights)?;
        let weights: &dyn Tensors = &file;
        let encoder = Conformer::load(weights, &CTC, Precision::Float)?;
        let weight = weights.get("ctc_head.weight", &[VOCAB, HIDDEN, 1])?;
        let bias = weights.get("ctc_head.bias", &[VOCAB])?;
        let ctc = Linear::new(&weight, Some(bias), VOCAB, HIDDEN, Precision::Float)
            .map_err(|_| ModelError::Shape)?;
        let vocab = load_vocab(&dir.join("tokenizer.json"))?;
        Ok(Self {
            encoder,
            ctc,
            vocab,
        })
    }

    /// One row of [`VOCAB`] scores per encoder frame.
    fn logits(&self, mel: &[f32], frames: usize) -> Result<Vec<Vec<f32>>, ModelError> {
        let (hidden, time) = self.encoder.encode(mel, frames)?;
        let logits = self
            .ctc
            .forward(&hidden, time)
            .map_err(|_| ModelError::Shape)?;
        Ok(logits.chunks(VOCAB).map(<[f32]>::to_vec).collect())
    }
}

impl Recognizer for Parakeet {
    fn sample_rate(&self) -> u32 {
        features::SAMPLE_RATE
    }

    fn recognize(&self, pcm: &Pcm) -> Result<Vec<Utterance>, RecognizeError> {
        if pcm.sample_rate != features::SAMPLE_RATE {
            return Err(RecognizeError::SampleRate {
                expected: features::SAMPLE_RATE,
                actual: pcm.sample_rate,
            });
        }
        let mel = features::conformer_mel(&pcm.samples).map_err(|_| RecognizeError::Model)?;
        let frames = mel.len() / N_MELS;
        if frames == 0 {
            return Ok(Vec::new());
        }
        let rows = self
            .logits(&mel, frames)
            .map_err(|_| RecognizeError::Model)?;
        let spans = search::collapse(&rows, VOCAB, BLANK).map_err(|_| RecognizeError::Search)?;
        let words = pieces_to_words(&spans, &self.vocab, ENCODER_HOP_MS, false)
            .map_err(|_| RecognizeError::Search)?;
        if words.is_empty() {
            Ok(Vec::new())
        } else {
            Ok(vec![Utterance { words }])
        }
    }
}

pub(crate) fn pieces_to_words(
    spans: &[Span],
    vocab: &[String],
    hop_ms: i64,
    lone_boundary_splits: bool,
) -> Result<Vec<RecognizedWord>, search::SearchError> {
    let mut open: Option<OpenWord> = None;
    let mut words = Vec::new();
    for span in spans {
        let Some(piece) = vocab.get(span.token) else {
            return Err(search::SearchError::Shape);
        };
        if piece.is_empty() || piece == "<unk>" {
            continue;
        }
        let (boundary, body) = match piece.strip_prefix(BOUNDARY) {
            Some(body) => (true, body),
            None => (false, piece.as_str()),
        };
        if body == "<unk>" {
            continue;
        }
        if boundary && (lone_boundary_splits || !body.is_empty()) {
            finish_word(&mut words, open.take(), hop_ms)?;
        }
        if body.is_empty() {
            continue;
        }
        match open.as_mut() {
            Some(word) => {
                word.text.push_str(body);
                // Punctuation is often given late, in the pause after the
                // word: it joins the word's text, not its time.
                if body.chars().any(char::is_alphanumeric) {
                    word.end = span.end;
                }
            }
            None => {
                open = Some(OpenWord {
                    text: body.to_owned(),
                    start: span.start,
                    end: span.end,
                });
            }
        }
    }
    finish_word(&mut words, open, hop_ms)?;
    Ok(words)
}

struct OpenWord {
    text: String,
    start: usize,
    end: usize,
}

fn finish_word(
    words: &mut Vec<RecognizedWord>,
    open: Option<OpenWord>,
    hop_ms: i64,
) -> Result<(), search::SearchError> {
    let Some(open) = open else {
        return Ok(());
    };
    if open.text.is_empty() {
        return Ok(());
    }
    let (start_ms, end_ms) = crate::timestamp::span_ms(open.start, open.end, hop_ms)?;
    words.push(RecognizedWord {
        text: open.text,
        start_ms,
        end_ms,
    });
    Ok(())
}

fn load_vocab(path: &Path) -> Result<Vec<String>, ModelError> {
    let bytes = std::fs::read(path).map_err(|_| ModelError::Weights)?;
    let value: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|_| ModelError::Weights)?;
    let vocab = value
        .get("model")
        .and_then(|model| model.get("vocab"))
        .and_then(|vocab| vocab.as_object())
        .ok_or(ModelError::Weights)?;
    let mut pieces = vec![String::new(); VOCAB];
    for (piece, id) in vocab {
        let Some(id) = id.as_u64() else {
            return Err(ModelError::Weights);
        };
        let id = usize::try_from(id).map_err(|_| ModelError::Weights)?;
        let Some(slot) = pieces.get_mut(id) else {
            return Err(ModelError::Weights);
        };
        *slot = piece.clone();
    }
    if pieces.iter().take(BLANK).any(String::is_empty) {
        return Err(ModelError::Weights);
    }
    Ok(pieces)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use cutlass_model::{Draft, MaterialText, TimeRange};
    use cutlass_session::Session;

    use super::*;
    use crate::file::FileSource;
    use crate::job::Job;
    use crate::search::Span;

    #[test]
    fn a_missing_checkpoint_is_refused() {
        let error = Parakeet::cpu(Path::new("no-such-parakeet"));
        assert!(matches!(error, Err(ModelError::Weights)));
    }

    #[test]
    fn pieces_join_on_the_word_boundary() {
        let vocab = vec!["▁go".to_owned(), "ogle".to_owned(), "▁is".to_owned()];
        let spans = [
            Span {
                token: 0,
                start: 0,
                end: 1,
            },
            Span {
                token: 1,
                start: 2,
                end: 2,
            },
            Span {
                token: 2,
                start: 4,
                end: 4,
            },
        ];
        let words = pieces_to_words(&spans, &vocab, 80, false).unwrap();
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].text, "google");
        assert_eq!((words[0].start_ms, words[0].end_ms), (0, 240));
        assert_eq!(words[1].text, "is");
        assert_eq!((words[1].start_ms, words[1].end_ms), (320, 400));
    }

    #[test]
    fn late_punctuation_does_not_stretch_its_word_into_the_pause() {
        let vocab = vec!["▁lane".to_owned(), ".".to_owned(), "▁on".to_owned()];
        let piece = |token, start, end| Span { token, start, end };
        // "lane" ends at frame 3; its full stop comes ten frames later.
        let spans = [piece(0, 1, 3), piece(1, 13, 13), piece(2, 15, 15)];
        let words = pieces_to_words(&spans, &vocab, 80, false).unwrap();
        assert_eq!(words[0].text, "lane.");
        assert_eq!((words[0].start_ms, words[0].end_ms), (80, 320));
        assert_eq!(words[1].text, "on");
    }

    #[test]
    fn the_gemini_opening_becomes_words() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        let model = root.join("parakeet-ctc-0.6b");
        let wav = root.join("GOOGLE IS BACK! (Gemini 3.8 Flash).wav");
        if !model.join("model.safetensors").is_file() || !wav.is_file() {
            crate::weights_missing("the CTC weights or the Gemini sound");
            eprintln!("skipped: the weights or the sound are missing");
            return;
        }
        let recognizer = Parakeet::cpu(&model).unwrap();
        let mut draft = Draft::empty("D");
        let material_id = cutlass_model::MaterialId::new("caption");
        draft
            .materials
            .texts
            .push(MaterialText::new(material_id.clone()));
        let mut session = Session::open(draft);
        let job = Job::start(&session);
        let mut source = FileSource::new(&wav);
        job.recognize(
            &mut session,
            &material_id,
            &mut source,
            &TimeRange::new(0, 4_000_000),
            &recognizer,
        )
        .unwrap();
        let text = &session.draft().materials.texts[0];
        assert_eq!(
            text.words.text,
            ["google", "is", "back", "they", "just", "dropped", "gemini"]
        );
        assert_eq!(
            text.words.start_time,
            [160, 960, 1680, 2240, 2560, 2800, 3280]
        );
        assert_eq!(
            text.words.end_time,
            [640, 1040, 1760, 2320, 2640, 3200, 3840]
        );
        assert_eq!(text.current_words.text, text.words.text);
        assert_eq!(text.current_words.start_time, text.words.start_time);
        assert_eq!(text.current_words.end_time, text.words.end_time);
        assert_eq!(text.content, "google is back they just dropped gemini");
        assert_eq!(text.base_content, text.content);
    }
}
