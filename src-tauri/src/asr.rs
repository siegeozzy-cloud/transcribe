//! Speech-to-text with whisper.cpp (via whisper-rs). Runs fully offline.
//!
//! Pipeline: Silero VAD finds speech -> speech regions are packed together (silence removed,
//! which avoids Whisper "hallucinating" text in long pauses) -> Whisper transcribes with
//! per-token timestamps -> every timestamp is mapped back to the original timeline.
//!
//! We do the VAD packing ourselves instead of using whisper.cpp's built-in VAD because the
//! built-in one only maps *segment* times back to the original audio, not *token* times, and
//! we need accurate word times to line words up with speakers.

use anyhow::{Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use whisper_rs::{
    DtwMode, DtwModelPreset, DtwParameters, FullParams, SamplingStrategy, WhisperContext,
    WhisperContextParameters, WhisperVadContext, WhisperVadContextParams, WhisperVadParams,
};

use crate::audio::SAMPLE_RATE;
use crate::models::Family;

const SR: f64 = SAMPLE_RATE as f64;
/// Silence inserted between packed speech regions so Whisper still "hears" a pause.
const GAP_SECS: f64 = 0.3;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Word {
    pub start: f64,
    pub end: f64,
    /// Includes the leading space if the word had one, so `concat` rebuilds the text.
    pub text: String,
}

#[derive(Clone, Debug)]
pub struct AsrSegment {
    pub words: Vec<Word>,
}

pub struct AsrOutput {
    pub segments: Vec<AsrSegment>,
    pub language: String,
}

// ---------------------------------------------------------------------------------------------
// Model cache: loading a 0.5-3 GB model takes seconds, so keep the last one in memory.

#[derive(Default)]
pub struct Engine {
    cached: Mutex<Option<(PathBuf, Arc<WhisperContext>)>>,
}

impl Engine {
    fn context(&self, model: &Path, family: Family) -> Result<Arc<WhisperContext>> {
        let mut slot = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((p, ctx)) = slot.as_ref()
            && p == model {
                return Ok(ctx.clone());
            }
        *slot = None; // free the old model before loading a new one
        let mut params = WhisperContextParameters::default();
        // DTW gives much more precise word timings, which matters for speaker alignment.
        let preset = match family {
            Family::LargeV3 => Some(DtwModelPreset::LargeV3),
            Family::LargeV3Turbo => Some(DtwModelPreset::LargeV3Turbo),
            Family::Small => Some(DtwModelPreset::Small),
        };
        if let Some(model_preset) = preset {
            params.dtw_parameters(DtwParameters {
                mode: DtwMode::ModelPreset { model_preset },
                ..Default::default()
            });
        }
        let path = model.to_str().ok_or_else(|| anyhow!("model path is not valid UTF-8"))?;
        let ctx = WhisperContext::new_with_params(path, params)
            .map_err(|e| anyhow!("failed to load the speech model ({e:?}). The file may be corrupt; delete and re-download it."))?;
        let ctx = Arc::new(ctx);
        *slot = Some((model.to_path_buf(), ctx.clone()));
        Ok(ctx)
    }
}

// ---------------------------------------------------------------------------------------------
// VAD + packing

/// Speech regions in seconds, from Silero VAD.
pub fn speech_regions(vad_model: &Path, samples: &[f32]) -> Result<Vec<(f64, f64)>> {
    run_vad(vad_model, samples, 400, 250, 0.3)
}

/// Individual utterances (split at pauses >= 150 ms), for per-utterance language checks.
pub fn utterances(vad_model: &Path, samples: &[f32]) -> Result<Vec<(f64, f64)>> {
    run_vad(vad_model, samples, 150, 30, 0.0)
}

fn run_vad(vad_model: &Path, samples: &[f32], min_silence_ms: i32, pad_ms: i32, merge_gap: f64) -> Result<Vec<(f64, f64)>> {
    let mut cparams = WhisperVadContextParams::new();
    cparams.set_n_threads(2);
    cparams.set_use_gpu(false);
    let path = vad_model.to_str().ok_or_else(|| anyhow!("VAD path is not valid UTF-8"))?;
    let mut vad = WhisperVadContext::new(path, cparams).map_err(|e| anyhow!("VAD init: {e:?}"))?;

    let mut p = WhisperVadParams::new();
    p.set_threshold(0.4);
    p.set_min_speech_duration(200);
    p.set_min_silence_duration(min_silence_ms);
    p.set_speech_pad(pad_ms);
    // Whisper works on 30 s windows; long regions are fine, it slides over them.
    p.set_max_speech_duration(f32::MAX);

    let segs = vad.segments_from_samples(p, samples).map_err(|e| anyhow!("VAD: {e:?}"))?;
    let total = samples.len() as f64 / SR;
    let mut out: Vec<(f64, f64)> = Vec::new();
    for s in segs {
        let (a, b) = ((s.start as f64 / 100.0).max(0.0), (s.end as f64 / 100.0).min(total));
        if b <= a {
            continue;
        }
        // Merge regions separated by tiny gaps (padding can make them overlap).
        match out.last_mut() {
            Some(last) if a - last.1 < merge_gap => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    Ok(out)
}

/// Maps a time in the packed (silence-removed) audio back to the original recording.
#[derive(Debug)]
pub struct TimeMap {
    /// (packed_start, original_start, length) in seconds, sorted.
    chunks: Vec<(f64, f64, f64)>,
}

impl TimeMap {
    pub fn to_original(&self, t: f64) -> f64 {
        let i = self.chunks.partition_point(|c| c.0 <= t);
        if i == 0 {
            return self.chunks.first().map_or(t, |c| c.1);
        }
        let (p, o, len) = self.chunks[i - 1];
        o + (t - p).clamp(0.0, len)
    }

    /// Maps a word span. Anchored on the end (the reliable side of DTW timings): the start
    /// never reaches back across removed silence into the previous speech region.
    pub fn span_to_original(&self, s: f64, e: f64) -> (f64, f64) {
        let oe = self.to_original(e);
        let i = self.chunks.partition_point(|c| c.0 <= e);
        let floor = if i == 0 { oe } else { self.chunks[i - 1].1 };
        (self.to_original(s).max(floor).min(oe), oe)
    }
}

pub fn pack(samples: &[f32], regions: &[(f64, f64)]) -> (Vec<f32>, TimeMap) {
    let gap = vec![0.0f32; (GAP_SECS * SR) as usize];
    let mut packed = Vec::new();
    let mut chunks = Vec::new();
    for (i, &(a, b)) in regions.iter().enumerate() {
        if i > 0 {
            packed.extend_from_slice(&gap);
        }
        let (sa, sb) = ((a * SR) as usize, ((b * SR) as usize).min(samples.len()));
        if sb <= sa {
            continue;
        }
        chunks.push((packed.len() as f64 / SR, sa as f64 / SR, (sb - sa) as f64 / SR));
        packed.extend_from_slice(&samples[sa..sb]);
    }
    (packed, TimeMap { chunks })
}

// ---------------------------------------------------------------------------------------------
// Transcription

/// Whisper's "prompt" biases it toward the style it sees. A short code-switched sample makes it
/// keep English words in English instead of translating or "Tagalog-izing" them.
fn style_prompt(lang: &str) -> Option<&'static str> {
    match lang {
        "tl" => Some(
            "Okay, so ang plan natin today is i-review yung meeting notes. \
             Sige, tapos i-check din natin yung schedule para next week.",
        ),
        "hi" => Some("नमस्ते, आज की meeting में हम project के बारे में बात करेंगे।"),
        _ => None,
    }
}

/// Whisper's own "auto" only listens to the first 30 s and then *translates* everything else
/// into that language (in testing, a Hindi speaker in an English-first meeting was dropped
/// entirely). Instead we probe short slices across the whole recording. If Tagalog or Hindi is
/// clearly present anywhere we transcribe in that language: Whisper's Tagalog/Hindi modes keep
/// English words in English, so mixed meetings (Taglish, Hinglish) come out right.
fn detect_language(
    state: &mut whisper_rs::WhisperState,
    packed: &[f32],
    vad_model: Option<&Path>,
    threads: usize,
    cancel: &AtomicBool,
) -> Result<&'static str> {
    // Probe whole utterances: each probe then holds one person speaking one language. (Fixed
    // 5-10 s windows mixed a short Hindi line with English around it and missed it in testing.)
    // Each probe costs a full encoder pass (~1 s on a laptop GPU, several on CPU), so at most
    // 12, spread evenly over the recording. Picking the language skips all this.
    const MAX_PROBES: usize = 12;
    const MAX_PROBE_SECS: f64 = 8.0;
    let secs = packed.len() as f64 / SR;
    let mut probes: Vec<(f64, f64)> = vad_model
        .and_then(|m| utterances(m, packed).ok())
        .unwrap_or_default()
        .into_iter()
        .filter(|(a, b)| b - a >= 1.0)
        .map(|(a, b)| (a, b.min(a + MAX_PROBE_SECS)))
        .collect();
    if probes.is_empty() {
        // fall back to evenly spaced 5 s windows
        let n = ((secs / 5.0).ceil() as usize).clamp(1, MAX_PROBES);
        let last = (secs - 5.0).max(0.0);
        probes = (0..n).map(|i| {
            let a = if n == 1 { 0.0 } else { last * i as f64 / (n - 1) as f64 };
            (a, (a + 5.0).min(secs))
        }).collect();
    }
    if probes.len() > MAX_PROBES {
        let k = probes.len();
        probes = (0..MAX_PROBES).map(|i| probes[i * (k - 1) / (MAX_PROBES - 1)]).collect();
    }

    let mut votes: Vec<(&'static str, f32)> = Vec::new();
    for (at, end) in probes {
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        let a = (at * SR) as usize;
        let b = ((end * SR) as usize).min(packed.len());
        if b <= a || state.pcm_to_mel(&packed[a..b], threads).is_err() {
            continue;
        }
        let Ok((id, probs)) = state.lang_detect(0, threads) else { continue };
        let Some(code) = whisper_rs::get_lang_str(id) else { continue };
        let pr = |c| whisper_rs::get_lang_id(c).and_then(|i| probs.get(i as usize).copied()).unwrap_or(0.0);
        // Spoken Hindi and Urdu are nearly identical (the model splits its confidence between
        // them); our users expect Hindi in Devanagari.
        let vote = match code {
            "hi" | "ur" => ("hi", pr("hi") + pr("ur")),
            c => (c, probs.get(id as usize).copied().unwrap_or(0.0)),
        };
        if std::env::var_os("TRANSCRIBE_DEBUG_LANG").is_some() {
            eprintln!("  slice {at:6.1}s: {vote:?} | en {:.2} hi {:.2} ur {:.2} tl {:.2}", pr("en"), pr("hi"), pr("ur"), pr("tl"));
        }
        votes.push(vote);
    }
    Ok(pick_language(&votes))
}

/// Languages that override an English majority (their Whisper modes handle code-switching).
const MIXED_LANGS: [&str; 2] = ["hi", "tl"];

fn pick_language(votes: &[(&'static str, f32)]) -> &'static str {
    // Strong evidence of Hindi/Tagalog anywhere: two confident slices, or one very confident.
    let mut best: Option<(&'static str, usize, f32)> = None;
    for code in MIXED_LANGS {
        let ps: Vec<f32> = votes.iter().filter(|v| v.0 == code && v.1 >= 0.5).map(|v| v.1).collect();
        let max = ps.iter().copied().fold(0.0, f32::max);
        if (ps.len() >= 2 || max >= 0.75)
            && best.is_none_or(|b| (ps.len(), max) > (b.1, b.2)) {
                best = Some((code, ps.len(), max));
            }
    }
    if let Some((code, ..)) = best {
        return code;
    }
    // Otherwise the most common language (ties -> higher total confidence).
    let mut tally: Vec<(&'static str, usize, f32)> = Vec::new();
    for &(code, p) in votes {
        match tally.iter_mut().find(|t| t.0 == code) {
            Some(t) => {
                t.1 += 1;
                t.2 += p;
            }
            None => tally.push((code, 1, p)),
        }
    }
    tally
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then(a.2.total_cmp(&b.2)))
        .map_or("en", |t| t.0)
}

pub struct Request<'a> {
    pub model: &'a Path,
    pub family: Family,
    pub language: &'a str,
    pub vocabulary: Option<&'a str>,
    /// Enables per-utterance language detection in "auto" mode.
    pub vad_model: Option<&'a Path>,
}

pub fn transcribe(
    engine: &Engine,
    req: &Request,
    packed: &[f32],
    map: &TimeMap,
    cancel: Arc<AtomicBool>,
    on_progress: impl FnMut(i32) + 'static,
) -> Result<AsrOutput> {
    let ctx = engine.context(req.model, req.family)?;
    let mut state = ctx.create_state().map_err(|e| anyhow!("{e:?}"))?;

    let mut params = FullParams::new(SamplingStrategy::BeamSearch { beam_size: 5, patience: -1.0 });
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 8);
    params.set_n_threads(threads as i32);
    let lang: &str = match req.language {
        "" | "auto" => detect_language(&mut state, packed, req.vad_model, threads, &cancel)?,
        l => l,
    };
    params.set_language(Some(lang));
    params.set_token_timestamps(true);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_special(false);
    params.set_print_timestamps(false);
    params.set_suppress_nst(true);

    let mut prompt = String::new();
    if let Some(p) = style_prompt(lang) {
        prompt.push_str(p);
    }
    if let Some(v) = req.vocabulary.map(str::trim).filter(|v| !v.is_empty()) {
        if !prompt.is_empty() {
            prompt.push(' ');
        }
        // NUL bytes would make whisper-rs panic.
        prompt.push_str(&v.replace('\0', ""));
    }
    if !prompt.is_empty() {
        params.set_initial_prompt(&prompt);
    }

    params.set_progress_callback_safe(on_progress);

    // NOTE: whisper-rs 0.16's `set_abort_callback_safe` casts its user data to the wrong type
    // (undefined behaviour: it aborted every run with "failed to encode" in testing), so we
    // register a plain C callback that reads the AtomicBool directly.
    unsafe extern "C" fn should_abort(user_data: *mut std::ffi::c_void) -> bool {
        // SAFETY: points at the AtomicBool inside `cancel`, which outlives `state.full`.
        unsafe { (*(user_data as *const AtomicBool)).load(Ordering::Relaxed) }
    }
    unsafe {
        params.set_abort_callback(Some(should_abort));
        params.set_abort_callback_user_data(Arc::as_ptr(&cancel) as *mut std::ffi::c_void);
    }

    let res = state.full(params, packed);
    if cancel.load(Ordering::Relaxed) {
        bail!("cancelled");
    }
    res.map_err(|e| anyhow!("transcription failed: {e:?}"))?;

    let language = whisper_rs::get_lang_id(lang)
        .and_then(whisper_rs::get_lang_str_full)
        .unwrap_or(lang)
        .to_string();

    let eot = ctx.token_eot();
    let mut segments = Vec::new();
    // End time of the previous text token; DTW gives token *end* times (whisper.cpp stores
    // the moment the alignment enters token k+1 on token k), so a token starts where the
    // previous one ended.
    let mut prev_end: Option<f64> = None;
    for seg in state.as_iter() {
        let seg_t0 = seg.start_timestamp() as f64 / 100.0;
        let seg_t1 = seg.end_timestamp() as f64 / 100.0;

        // (bytes, start, end) per text token. Special/timestamp tokens have ids >= EOT.
        let mut toks: Vec<(Vec<u8>, f64, f64)> = Vec::new();
        for i in 0..seg.n_tokens() {
            let Some(tok) = seg.get_token(i) else { continue };
            if tok.token_id() >= eot {
                continue;
            }
            let Ok(bytes) = tok.to_bytes() else { continue };
            let d = tok.token_data();
            let (t0, t1) = if d.t_dtw >= 0 {
                let end = (d.t_dtw as f64 / 100.0).clamp(seg_t0, seg_t1);
                let start = prev_end.unwrap_or(seg_t0).max(seg_t0 - 1.0).min(end);
                prev_end = Some(end);
                (start, end)
            } else {
                // No DTW: whisper's heuristic per-token times.
                let a = (d.t0 as f64 / 100.0).clamp(seg_t0, seg_t1);
                (a, (d.t1 as f64 / 100.0).clamp(a, seg_t1))
            };
            toks.push((bytes.to_vec(), t0, t1));
        }
        let words = tokens_to_words(&toks);
        if words.iter().all(|w| w.text.trim().is_empty()) {
            continue;
        }
        let words: Vec<Word> = words
            .into_iter()
            .map(|w| {
                let (start, end) = map.span_to_original(w.start, w.end);
                Word { start, end, text: w.text }
            })
            .collect();
        segments.push(AsrSegment { words });
    }
    Ok(AsrOutput { segments, language })
}

/// Joins BPE tokens `(bytes, start, end)` into words. A token starting with a space begins a
/// new word; punctuation and word pieces attach to the previous word. Bytes are joined before
/// UTF-8 decoding because one Devanagari/accented character can be split across tokens.
fn tokens_to_words(toks: &[(Vec<u8>, f64, f64)]) -> Vec<Word> {
    let mut words: Vec<(Vec<u8>, f64, f64)> = Vec::new();
    for (bytes, t0, t1) in toks {
        let starts_word = bytes.first() == Some(&b' ') || words.is_empty();
        if starts_word {
            words.push((bytes.clone(), *t0, *t1));
        } else {
            let w = words.last_mut().unwrap();
            w.0.extend_from_slice(bytes);
            w.2 = w.2.max(*t1);
        }
    }
    words
        .into_iter()
        .map(|(bytes, start, end)| {
            let text = String::from_utf8_lossy(&bytes).into_owned();
            // A word after a pause would otherwise "start" where the previous word ended.
            // Cap it at a plausible length for its text (~14 characters per second).
            let chars = text.trim().chars().count() as f64;
            let max_len = (0.25 + 0.07 * chars).clamp(0.3, MAX_WORD_SECS);
            Word { start: start.max(end - max_len), end, text }
        })
        .collect()
}

const MAX_WORD_SECS: f64 = 1.5;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_map_roundtrip() {
        let samples = vec![0.1f32; (10.0 * SR) as usize];
        // speech at 1-2 s and 5-7 s
        let (packed, map) = pack(&samples, &[(1.0, 2.0), (5.0, 7.0)]);
        assert_eq!(packed.len(), ((1.0 + GAP_SECS + 2.0) * SR) as usize);
        assert!((map.to_original(0.0) - 1.0).abs() < 1e-6);
        assert!((map.to_original(0.5) - 1.5).abs() < 1e-6);
        // inside the inserted gap -> clamps to end of first region
        assert!((map.to_original(1.0 + GAP_SECS / 2.0) - 2.0).abs() < 1e-6);
        assert!((map.to_original(1.0 + GAP_SECS + 1.0) - 6.0).abs() < 1e-6);
        // a word ending 0.5 s into the 2nd region whose start (0.8) lies in the 1st region
        // must not reach back across the removed silence
        let (s, e) = map.span_to_original(0.8, 1.0 + GAP_SECS + 0.5);
        assert!((s - 5.0).abs() < 1e-6 && (e - 5.5).abs() < 1e-6, "{s} {e}");
    }

    #[test]
    fn language_vote_prefers_confident_non_english() {
        assert_eq!(pick_language(&[("en", 0.9), ("en", 0.8), ("hi", 0.8)]), "hi");
        assert_eq!(pick_language(&[("en", 0.9), ("tl", 0.6), ("en", 0.9), ("tl", 0.55)]), "tl");
        // one weak slice isn't enough
        assert_eq!(pick_language(&[("en", 0.9), ("en", 0.9), ("tl", 0.6)]), "en");
        // a noisy slice detected as some other language never overrides English
        assert_eq!(pick_language(&[("en", 0.9), ("en", 0.9), ("ja", 0.95)]), "en");
        assert_eq!(pick_language(&[("es", 0.9), ("es", 0.8), ("en", 0.9)]), "es");
        assert_eq!(pick_language(&[]), "en");
    }

    #[test]
    fn tokens_join_into_words() {
        let toks = vec![
            (b" Hel".to_vec(), 0.0, 0.2),
            (b"lo".to_vec(), 0.2, 0.4),
            (b",".to_vec(), 0.4, 0.5),
            (b" world".to_vec(), 0.5, 0.9),
            // "é" split across two tokens, after a long pause
            (vec![b' ', b'c', b'a', b'f', 0xC3], 0.9, 5.0),
            (vec![0xA9], 5.0, 5.2),
        ];
        let w = tokens_to_words(&toks);
        assert_eq!(w.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(), [" Hello,", " world", " caf\u{e9}"]);
        assert_eq!((w[0].start, w[0].end), (0.0, 0.5));
        // " café" = 4 chars -> at most 0.25 + 4 * 0.07 s long, despite the 4 s pause before it
        assert!((w[2].start - (5.2 - 0.53)).abs() < 1e-9 && w[2].end == 5.2, "{:?}", w[2]);
    }
}
