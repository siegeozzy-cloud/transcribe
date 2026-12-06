//! Voiceprints (Phase 4): a fixed-size embedding per speaker, computed with the same TitaNet
//! model used for diarization. Used to recognise people across recordings.
//!
//! Voiceprints are biometric data: they're stored only in the local database and the user can
//! delete them from the People screen.

use anyhow::{Result, anyhow};
use sherpa_onnx::{SpeakerEmbeddingExtractor, SpeakerEmbeddingExtractorConfig};
use std::collections::HashMap;
use std::path::Path;

use crate::align::Segment;
use crate::audio::SAMPLE_RATE;

const SR: f64 = SAMPLE_RATE as f64;
/// Audio used per speaker: enough for a stable voiceprint, bounded for speed.
const MAX_SECS_PER_SPEAKER: f64 = 90.0;
const MAX_PIECE_SECS: f64 = 10.0;
const MIN_PIECE_SECS: f64 = 1.0;

/// Cosine similarity at/above which a speaker is recognised as a known person.
/// Calibrated with TitaNet-small (`tests::calibrate`): real people across separate recordings
/// scored >= 0.585 even on 2-8 s clips; different people <= 0.398 (synthetic meetings: same
/// 0.83-0.94, different <= 0.41). 0.50 leaves margin on both sides.
pub const MATCH_THRESHOLD: f32 = 0.50;

pub struct Extractor(SpeakerEmbeddingExtractor);

impl Extractor {
    pub fn new(model: &Path, threads: i32) -> Result<Self> {
        let config = SpeakerEmbeddingExtractorConfig {
            model: Some(model.to_str().ok_or_else(|| anyhow!("model path is not UTF-8"))?.to_string()),
            num_threads: threads,
            debug: std::env::var_os("TRANSCRIBE_DEBUG_VOICE").is_some(),
            provider: Some("cpu".into()),
        };
        SpeakerEmbeddingExtractor::create(&config)
            .map(Self)
            .ok_or_else(|| anyhow!("could not load the voice model"))
    }

    /// L2-normalised embedding of a stretch of 16 kHz audio.
    pub fn embed(&self, samples: &[f32]) -> Option<Vec<f32>> {
        let stream = self.0.create_stream()?;
        stream.accept_waveform(SAMPLE_RATE as i32, samples);
        stream.input_finished();
        if !self.0.is_ready(&stream) {
            return None;
        }
        self.0.compute(&stream).map(normalized)
    }

    /// Average voiceprint of `pieces` (time ranges in seconds), weighted by duration.
    pub fn embed_ranges(&self, samples: &[f32], pieces: &[(f64, f64)]) -> Option<Vec<f32>> {
        let mut acc: Option<Vec<f32>> = None;
        for &(a, b) in pieces {
            let (sa, sb) = ((a * SR) as usize, ((b * SR) as usize).min(samples.len()));
            if sb <= sa {
                continue;
            }
            let Some(e) = self.embed(&samples[sa..sb]) else { continue };
            let w = (b - a) as f32;
            match acc.as_mut() {
                None => acc = Some(e.iter().map(|x| x * w).collect()),
                Some(v) => v.iter_mut().zip(&e).for_each(|(x, y)| *x += y * w),
            }
        }
        acc.map(normalized)
    }
}

pub fn normalized(mut v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
    v
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb) }
}

/// Picks the audio to fingerprint a speaker: their longest stretches of speech, cut into
/// pieces of at most 10 s, up to 90 s total. Very short bits (< 1 s) are only used when
/// nothing longer exists, since they give noisy embeddings.
pub fn pieces_for(segments: &[Segment], speaker: u32) -> Vec<(f64, f64)> {
    let mut segs: Vec<(f64, f64)> = segments
        .iter()
        .filter(|s| s.speaker == speaker && s.end > s.start)
        .map(|s| (s.start, s.end))
        .collect();
    segs.sort_by(|a, b| (b.1 - b.0).total_cmp(&(a.1 - a.0)));
    if segs.first().is_some_and(|s| s.1 - s.0 >= MIN_PIECE_SECS) {
        segs.retain(|s| s.1 - s.0 >= MIN_PIECE_SECS);
    }
    let mut out = Vec::new();
    let mut total = 0.0;
    'outer: for (a, b) in segs {
        let mut t = a;
        while t < b {
            let e = (t + MAX_PIECE_SECS).min(b);
            if e - t < 0.5 && t > a {
                break; // don't add a tiny tail
            }
            out.push((t, e));
            total += e - t;
            if total >= MAX_SECS_PER_SPEAKER {
                break 'outer;
            }
            t = e;
        }
    }
    out
}

/// One voiceprint per speaker in a transcript.
pub fn speaker_prints(ex: &Extractor, samples: &[f32], segments: &[Segment]) -> HashMap<u32, Vec<f32>> {
    let mut ids: Vec<u32> = segments.iter().map(|s| s.speaker).collect();
    ids.sort_unstable();
    ids.dedup();
    ids.into_iter()
        .filter_map(|id| ex.embed_ranges(samples, &pieces_for(segments, id)).map(|e| (id, e)))
        .collect()
}

pub struct Known {
    pub person_id: i64,
    pub prints: Vec<Vec<f32>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Recognition {
    pub speaker: u32,
    pub person_id: i64,
    pub score: f32,
}

/// Matches transcript speakers to known people. A person's score is their best-matching saved
/// voiceprint (people sound different on different mics). Assignment is one-to-one, best pairs
/// first, so two speakers in one meeting are never both labelled as the same person.
pub fn recognise(speakers: &HashMap<u32, Vec<f32>>, people: &[Known], threshold: f32) -> Vec<Recognition> {
    let mut pairs: Vec<Recognition> = Vec::new();
    for (&speaker, emb) in speakers {
        for p in people {
            let score = p.prints.iter().map(|v| cosine(emb, v)).fold(f32::MIN, f32::max);
            if score >= threshold {
                pairs.push(Recognition { speaker, person_id: p.person_id, score });
            }
        }
    }
    pairs.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut out: Vec<Recognition> = Vec::new();
    for r in pairs {
        if out.iter().all(|o| o.speaker != r.speaker && o.person_id != r.person_id) {
            out.push(r);
        }
    }
    out.sort_by_key(|r| r.speaker);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(speaker: u32, start: f64, end: f64) -> Segment {
        Segment { start, end, text: "x".into(), speaker, words: vec![] }
    }

    #[test]
    fn pieces_prefer_long_speech_and_are_bounded() {
        let segs = vec![seg(0, 0.0, 0.5), seg(0, 1.0, 26.0), seg(1, 30.0, 31.0), seg(0, 40.0, 42.0)];
        let p = pieces_for(&segs, 0);
        // longest first, chopped into <= 10 s pieces, the 0.5 s bit dropped
        assert_eq!(p, vec![(1.0, 11.0), (11.0, 21.0), (21.0, 26.0), (40.0, 42.0)]);
        // only short speech -> still used
        assert_eq!(pieces_for(&[seg(2, 0.0, 0.6)], 2), vec![(0.0, 0.6)]);
        let long: Vec<Segment> = (0..20).map(|i| seg(0, i as f64 * 20.0, i as f64 * 20.0 + 15.0)).collect();
        let total: f64 = pieces_for(&long, 0).iter().map(|(a, b)| b - a).sum();
        assert!(total <= MAX_SECS_PER_SPEAKER + MAX_PIECE_SECS);
    }

    #[test]
    fn recognition_is_one_to_one_and_thresholded() {
        let speakers: HashMap<u32, Vec<f32>> =
            [(0, vec![1.0, 0.0, 0.0]), (1, vec![0.9, 0.1, 0.0]), (2, vec![0.0, 0.0, 1.0])].into();
        let people = vec![
            Known { person_id: 10, prints: vec![vec![1.0, 0.0, 0.0]] },
            Known { person_id: 20, prints: vec![vec![0.0, 1.0, 0.0], vec![0.0, 0.0, 1.0]] },
        ];
        let r = recognise(&speakers, &people, 0.5);
        // speaker 0 and 1 both resemble person 10; only the better one (0) gets it.
        // speaker 2 matches person 20 through their second voiceprint.
        assert_eq!(r.iter().map(|r| (r.speaker, r.person_id)).collect::<Vec<_>>(), vec![(0, 10), (2, 20)]);
        assert!(recognise(&speakers, &people, 1.01).is_empty());
    }

    /// Prints same-person vs different-person similarity on real recordings and on two
    /// synthetic meetings. Run with:
    /// TEST_MODELS_DIR=... TEST_SR_DIR=... TEST_MEETING1=... TEST_MEETING2=...
    /// cargo test --release calibrate -- --ignored --nocapture
    #[test]
    #[ignore]
    fn calibrate() {
        use crate::models;
        use std::sync::atomic::AtomicBool;
        let dir = std::path::PathBuf::from(std::env::var("TEST_MODELS_DIR").unwrap());
        let ex = Extractor::new(&models::helper_path(&dir, &models::EMBEDDING), 4).unwrap();
        let no = AtomicBool::new(false);

        // 1) real people, separate recordings (some cross-language)
        let sr = std::path::PathBuf::from(std::env::var("TEST_SR_DIR").unwrap());
        let mut items: Vec<(String, String, Vec<f32>)> = Vec::new();
        for e in std::fs::read_dir(&sr).unwrap() {
            let p = e.unwrap().path();
            let name = p.file_name().unwrap().to_string_lossy().to_string();
            // "speaker1_a_cn" and "speaker1_a_en" come from different datasets (different people)
            let who = if name.starts_with("speaker") {
                name.replace("_a_", "_").replace("_b_", "_")
            } else {
                name.split('-').next().unwrap().to_string()
            };
            let s = crate::audio::load_16k_mono(&p, &no).unwrap();
            items.push((who, name, ex.embed(&s).unwrap()));
        }
        let (mut same, mut diff) = (Vec::new(), Vec::new());
        for i in 0..items.len() {
            for j in i + 1..items.len() {
                let c = cosine(&items[i].2, &items[j].2);
                if items[i].0 == items[j].0 { same.push((c, &items[i].1, &items[j].1)) } else { diff.push((c, &items[i].1, &items[j].1)) }
            }
        }
        same.sort_by(|a, b| a.0.total_cmp(&b.0));
        diff.sort_by(|a, b| b.0.total_cmp(&a.0));
        println!("REAL same-person: n={} min={:.3} p10={:.3} median={:.3}", same.len(), same[0].0, same[same.len() / 10].0, same[same.len() / 2].0);
        println!("  lowest same: {:?}", &same[..3]);
        println!("REAL different:   n={} max={:.3} p90={:.3}", diff.len(), diff[0].0, diff[diff.len() / 10].0);
        println!("  highest diff: {:?}", &diff[..3]);

        // 2) synthetic meetings: per-speaker prints from known turns, meeting1 vs meeting2
        let turns1 = [(0.0, 6.4, "Samantha"), (6.8, 14.1, "Daniel"), (18.1, 25.8, "Rishi"), (26.2, 30.3, "Samantha"), (30.7, 33.3, "Rishi"), (33.7, 39.5, "Lekha"), (40.0, 42.6, "Daniel")];
        let s1 = crate::audio::load_16k_mono(std::env::var("TEST_MEETING1").unwrap().as_ref(), &no).unwrap();
        let s2 = crate::audio::load_16k_mono(std::env::var("TEST_MEETING2").unwrap().as_ref(), &no).unwrap();
        // meeting2 = 5 lines, each followed by 0.5 s of silence; durations via TEST_MEETING2_LENS
        let lens: Vec<f64> = std::env::var("TEST_MEETING2_LENS").unwrap().split(',').map(|x| x.parse().unwrap()).collect();
        let mut t = 0.0;
        let regions: Vec<(f64, f64)> = lens.iter().map(|l| { let r = (t, t + l); t += l + 0.5; r }).collect();
        let who2 = ["Rishi", "Lekha", "Daniel", "Samantha", "Rishi"];
        let print_of = |s: &[f32], ranges: Vec<(f64, f64)>| ex.embed_ranges(s, &ranges).unwrap();
        for a in ["Samantha", "Daniel", "Rishi", "Lekha"] {
            let pa = print_of(&s1, turns1.iter().filter(|t| t.2 == a).map(|t| (t.0, t.1)).collect());
            let row: Vec<String> = ["Samantha", "Daniel", "Rishi", "Lekha"].iter().map(|b| {
                let rb: Vec<(f64, f64)> = regions.iter().zip(who2).filter(|(_, w)| w == b).map(|(r, _)| *r).collect();
                if rb.is_empty() { return format!("{b}:-"); }
                format!("{b}:{:.2}", cosine(&pa, &print_of(&s2, rb)))
            }).collect();
            println!("SYNTH {a:9} vs meeting2 -> {}", row.join("  "));
        }
    }
}
