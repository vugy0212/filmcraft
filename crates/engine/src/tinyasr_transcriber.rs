//! Speech-to-text backend powered by `tinyasr` (quantized INT4 Zipformer2 + Silero VAD + tinylid).
//!
//! Implements [`craft_asr::transcribe::Transcriber`] so all FilmCraft transcription features
//! (`transcript.generate`, `sequence.transcribe`, Text panel, auto-transcribe, caching, and
//! chunked long-recording transcription) work out of the box with local `tinyasr` models.

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use craft_asr::transcribe::{
    Options, ProgressFn, SpeechError, Transcriber, Transcript, Word, seconds_tick,
};
use flate2::read::GzDecoder;
use tinyasr::lid::Model as LidModel;
use tinyasr::{DEFAULT_BEAM, Models, SAMPLE_RATE, Transcription, Word as TinyWord};

const VAD_FILE: &str = "silero_vad.onnx";
const LID_FILE: &str = "tinylid.bin";
const PARA_FILE: &str = "tinypar.tpar";

/// All ISO language codes supported by the bundled `tinyasr` model packs.
pub const SUPPORTED_LANGS: &[&str] = &[
    "hr", "sr", "bs", "sl", "bg", "mk", "en", "es", "it", "pt", "ru", "uk", "fr", "de", "pl",
    "cs", "sk", "hu", "fi", "et", "nl", "sv", "no", "da", "is", "af", "ro", "sq", "tr", "az",
    "id", "ms", "hi", "mr", "ur", "ta", "te", "kn", "ml", "gu", "pa", "si", "or", "as", "ka",
    "hy", "kk", "ky", "lt", "lv", "th", "lo", "tt", "ba", "ar", "am", "be", "bn", "el", "fa",
    "he", "ja", "km", "ko", "ku", "mn", "my", "tg", "tk", "uz", "vi", "yue", "zh",
];

/// Maps a language code (e.g. `"hr"`, `"hr-HR"`, `"sr_Latn"`) to its `.tzf` model pack filename.
pub fn model_pack_for_lang(lang: &str) -> Option<&'static str> {
    let norm = lang.trim().to_ascii_lowercase().replace('_', "-");
    let base = norm.split('-').next().unwrap_or("");
    match base {
        "bg" | "sr" | "hr" | "bs" | "sl" | "mk" => Some("bg-sr-hr-bs-sl-mk.tzf"),
        "en" | "es" | "it" | "pt" => Some("en-es-it-pt.tzf"),
        "ru" | "uk" => Some("en-ru-uk.tzf"),
        "fr" | "de" => Some("fr-de.tzf"),
        "pl" | "cs" | "sk" => Some("pl-cs-sk.tzf"),
        "hu" | "fi" | "et" => Some("hu-fi-et.tzf"),
        "nl" | "sv" | "no" | "nb" | "nn" | "da" | "is" | "af" => Some("nl-sv-no-da-is-af.tzf"),
        "ro" | "sq" => Some("ro-sq.tzf"),
        "tr" | "az" => Some("tr-az.tzf"),
        "id" | "ms" => Some("id-ms.tzf"),
        "hi" | "mr" | "ur" => Some("hi-mr-ur.tzf"),
        "ta" | "te" | "kn" | "ml" => Some("ta-te-kn-ml.tzf"),
        "gu" | "pa" | "si" | "or" | "as" => Some("gu-bn-pa-si-or-as.tzf"),
        "ka" | "hy" => Some("ka-hy.tzf"),
        "kk" | "ky" => Some("kk-ky.tzf"),
        "lt" | "lv" => Some("lt-lv.tzf"),
        "th" | "lo" => Some("th-lo.tzf"),
        "tt" | "ba" => Some("tt-ba.tzf"),
        "ar" => Some("ar.tzf"),
        "am" => Some("am.tzf"),
        "be" => Some("be.tzf"),
        "bn" => Some("bn.tzf"),
        "el" => Some("el.tzf"),
        "fa" => Some("fa.tzf"),
        "he" => Some("he.tzf"),
        "ja" => Some("ja.tzf"),
        "km" => Some("km.tzf"),
        "ko" => Some("ko.tzf"),
        "ku" => Some("ku.tzf"),
        "mn" => Some("mn.tzf"),
        "my" => Some("my.tzf"),
        "tg" => Some("tg.tzf"),
        "tk" => Some("tk.tzf"),
        "uz" => Some("uz.tzf"),
        "vi" => Some("vi.tzf"),
        "yue" => Some("yue.tzf"),
        "zh" => Some("zh.tzf"),
        _ => None,
    }
}

fn default_source_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("TINYASR_MODELS_DIR") {
        return Some(PathBuf::from(dir));
    }
    let bundled = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../tinyasr/models"));
    bundled.is_dir().then_some(bundled)
}

fn worker_threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get().clamp(1, 6))
}

fn non_empty_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() > 0)
}

/// Ensures `filename` is present (uncompressed) in `target_dir`, unpacking `<filename>.gz` from
/// `source_dir` if needed.
fn ensure_unpacked(
    target_dir: &Path,
    source_dir: Option<&Path>,
    filename: &str,
) -> Result<PathBuf, SpeechError> {
    let dest = target_dir.join(filename);
    if non_empty_file(&dest) {
        return Ok(dest);
    }
    let src_dir = source_dir.ok_or_else(|| SpeechError::NotInstalled(filename.to_string()))?;
    let gz_path = src_dir.join(format!("{filename}.gz"));
    if !non_empty_file(&gz_path) {
        let plain_src = src_dir.join(filename);
        if non_empty_file(&plain_src) {
            return Ok(plain_src);
        }
        return Err(SpeechError::NotInstalled(filename.to_string()));
    }
    std::fs::create_dir_all(target_dir)?;
    let tmp = target_dir.join(format!("{filename}.tmp"));
    let src_file = File::open(&gz_path)?;
    let mut decoder = GzDecoder::new(BufReader::new(src_file));
    let out_file = File::create(&tmp)?;
    let mut writer = BufWriter::new(out_file);
    std::io::copy(&mut decoder, &mut writer)?;
    drop(writer);
    std::fs::rename(&tmp, &dest)?;
    Ok(dest)
}

/// Local `tinyasr` speech-to-text backend implementing FilmCraft's [`Transcriber`] trait.
pub struct TinyAsrTranscriber {
    models_dir: PathBuf,
    source_dir: Option<PathBuf>,
    cached: Mutex<Option<(String, Arc<Models>)>>,
}

impl TinyAsrTranscriber {
    /// Creates a transcriber that stores unpacked models in `models_dir`.
    pub fn new(models_dir: PathBuf) -> Self {
        Self {
            models_dir,
            source_dir: default_source_dir(),
            cached: Mutex::new(None),
        }
    }

    fn detect_language(&self, audio: &[f32]) -> Result<String, SpeechError> {
        let lid_path = ensure_unpacked(&self.models_dir, self.source_dir.as_deref(), LID_FILE)?;
        let vad_path = ensure_unpacked(&self.models_dir, self.source_dir.as_deref(), VAD_FILE)?;
        let lid_bytes = std::fs::read(&lid_path)?;
        let vad_bytes = std::fs::read(&vad_path)?;
        let mut lid = LidModel::from_bytes(&lid_bytes).map_err(|e| SpeechError::Model(e.to_string()))?;
        lid.set_vad(&vad_bytes).map_err(|e| SpeechError::Model(e.to_string()))?;
        lid.set_threads(worker_threads());
        let sample_limit = (30 * SAMPLE_RATE as usize).min(audio.len());
        let detected = lid
            .detect(&audio[..sample_limit], SUPPORTED_LANGS)
            .map_or_else(|| "en".to_string(), |(lang, _)| lang);
        Ok(detected)
    }

    fn load_models(&self, pack: &str) -> Result<Arc<Models>, SpeechError> {
        {
            let guard = self.cached.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some((cached_pack, models)) = guard.as_ref()
                && cached_pack == pack
            {
                return Ok(Arc::clone(models));
            }
        }
        let asr_path = ensure_unpacked(&self.models_dir, self.source_dir.as_deref(), pack)?;
        let vad_path = ensure_unpacked(&self.models_dir, self.source_dir.as_deref(), VAD_FILE)?;
        let mut models =
            Models::load_file(&asr_path, &vad_path).map_err(|e| SpeechError::Model(e.to_string()))?;
        if let Ok(para_path) = ensure_unpacked(&self.models_dir, self.source_dir.as_deref(), PARA_FILE) {
            let _ = models.set_para_file(Some(&para_path));
        }
        models.set_threads(worker_threads());
        let arc = Arc::new(models);
        let mut guard = self.cached.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some((pack.to_string(), Arc::clone(&arc)));
        Ok(arc)
    }
}

fn push_tiny_words(out: &mut Vec<Word>, piece: Vec<TinyWord>) {
    for w in piece {
        let start = seconds_tick(f64::from(w.start));
        let end = seconds_tick(f64::from(w.end)).max(start);
        if w.join
            && let Some(prev) = out.last_mut()
        {
            prev.text.push_str(&w.text);
            prev.end = prev.end.max(end);
            continue;
        }
        let trimmed = w.text.trim();
        if trimmed.is_empty() {
            continue;
        }
        out.push(Word {
            text: trimmed.to_string(),
            start,
            end,
            speaker: None,
            confidence: 1.0,
        });
    }
}

fn normalize_lang_arg(lang: &str) -> String {
    let norm = lang.trim().to_ascii_lowercase().replace('_', "-");
    norm.split('-').next().unwrap_or("").to_string()
}

impl Transcriber for TinyAsrTranscriber {
    fn id(&self) -> String {
        "tinyasr".to_string()
    }

    fn transcribe(
        &self,
        audio: &[f32],
        opts: &Options,
        progress: ProgressFn,
    ) -> Result<Transcript, SpeechError> {
        if audio.is_empty() {
            return Ok(Transcript { source: self.id(), ..Transcript::default() });
        }
        if !progress(0.02, "Loading the speech model") {
            return Err(SpeechError::Cancelled);
        }
        let lang = match opts.language.as_deref().map(str::trim).filter(|s| !s.is_empty() && *s != "auto") {
            Some(l) => normalize_lang_arg(l),
            None => self.detect_language(audio)?,
        };
        let pack = model_pack_for_lang(&lang)
            .ok_or_else(|| SpeechError::UnknownModel(format!("unsupported language `{lang}`")))?;
        let models = self.load_models(pack)?;
        let mut tr = Transcription::new(&models, &lang, DEFAULT_BEAM).map_err(SpeechError::Model)?;

        let chunk_len = SAMPLE_RATE as usize;
        let total_samples = audio.len().max(1);
        for (idx, chunk) in audio.chunks(chunk_len).enumerate() {
            let frac = 0.05 + 0.10 * ((idx * chunk_len) as f32 / total_samples as f32);
            if !progress(frac, "Analysing audio") {
                return Err(SpeechError::Cancelled);
            }
            tr.push(chunk);
        }
        tr.finish();

        let duration_secs = (audio.len() as f32 / SAMPLE_RATE as f32).max(0.001);
        let mut words = Vec::new();
        for piece in tr {
            let last_end = piece.last().map_or(0.0, |w| w.end);
            push_tiny_words(&mut words, piece);
            let frac = (0.15 + 0.83 * (last_end / duration_secs)).clamp(0.15, 0.98);
            if !progress(frac, "Transcribing") {
                return Err(SpeechError::Cancelled);
            }
        }
        progress(1.0, "Done");
        Ok(Transcript {
            language: lang,
            source: self.id(),
            speakers: Vec::new(),
            words,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{TinyWord, model_pack_for_lang, push_tiny_words};
    use craft_asr::transcribe::Word;

    #[test]
    fn maps_languages_to_model_packs() {
        assert_eq!(model_pack_for_lang("hr"), Some("bg-sr-hr-bs-sl-mk.tzf"));
        assert_eq!(model_pack_for_lang("hr-HR"), Some("bg-sr-hr-bs-sl-mk.tzf"));
        assert_eq!(model_pack_for_lang("sr_Latn"), Some("bg-sr-hr-bs-sl-mk.tzf"));
        assert_eq!(model_pack_for_lang("en"), Some("en-es-it-pt.tzf"));
        assert_eq!(model_pack_for_lang("de"), Some("fr-de.tzf"));
        assert_eq!(model_pack_for_lang("xx"), None);
    }

    #[test]
    fn joins_subword_pieces_without_extra_spaces() {
        let mut out: Vec<Word> = Vec::new();
        push_tiny_words(
            &mut out,
            vec![
                TinyWord { text: "Dobro".into(), start: 0.0, end: 0.4, join: false },
                TinyWord { text: "jutro,".into(), start: 0.5, end: 0.9, join: false },
                TinyWord { text: "svi!".into(), start: 0.9, end: 1.2, join: true },
            ],
        );
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].text, "Dobro");
        assert_eq!(out[1].text, "jutro,svi!");
        assert!(out[1].end > out[1].start);
    }

    #[test]
    fn unpacks_and_transcribes_with_croatian_model() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let t = super::TinyAsrTranscriber::new(tmp.path().to_path_buf());
        let silence = vec![0.0_f32; super::SAMPLE_RATE as usize];
        let opts = super::Options { language: Some("hr".into()), diarize: false, max_speakers: 1 };
        let mut progress = |_f: f32, _s: &str| true;
        let result = super::Transcriber::transcribe(&t, &silence, &opts, &mut progress).expect("transcribe hr");
        assert_eq!(result.language, "hr");
        assert_eq!(result.source, "tinyasr");
        assert!(tmp.path().join("bg-sr-hr-bs-sl-mk.tzf").is_file());
        assert!(tmp.path().join("silero_vad.onnx").is_file());
    }
}
