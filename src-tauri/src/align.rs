//! Combines Whisper words with diarization turns: each word gets the speaker who was talking
//! during it, and Whisper segments are split wherever the speaker changes mid-sentence.

use crate::asr::{AsrSegment, Word};
use crate::diarize::Turn;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub speaker: u32,
    pub words: Vec<Word>,
}

/// Diarization turns shorter than this are often boundary artefacts (seen in testing: a 0.3 s
/// "turn" of the previous speaker at the start of a new speaker's sentence). They only count
/// when no longer turn overlaps the word.
const MIN_RELIABLE_TURN: f64 = 0.4;

fn speaker_for(word: &Word, turns: &[Turn]) -> Option<u32> {
    if turns.is_empty() {
        return None;
    }
    let (s, e) = (word.start, word.end.max(word.start + 0.05));
    let reliable = |t: &&Turn| t.end - t.start >= MIN_RELIABLE_TURN;
    let by_overlap = |only_reliable: bool| {
        let mut overlap: HashMap<u32, f64> = HashMap::new();
        for t in turns {
            if t.start >= e {
                break; // sorted by start
            }
            if only_reliable && !reliable(&t) {
                continue;
            }
            let o = e.min(t.end) - s.max(t.start);
            if o > 0.0 {
                *overlap.entry(t.speaker).or_default() += o;
            }
        }
        overlap
            .into_iter()
            .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))
            .map(|(spk, _)| spk)
    };
    if let Some(spk) = by_overlap(true) {
        return Some(spk);
    }
    // Word falls in a gap: a nearby reliable turn beats a tiny overlapping one.
    let mid = (s + e) / 2.0;
    if let Some(t) = nearest(turns.iter().filter(reliable), mid).filter(|t| gap(t, mid) < 1.0) {
        return Some(t.speaker);
    }
    by_overlap(false).or_else(|| nearest(turns.iter(), mid).map(|t| t.speaker))
}

fn nearest<'a>(turns: impl Iterator<Item = &'a Turn>, x: f64) -> Option<&'a Turn> {
    turns.min_by(|a, b| gap(a, x).total_cmp(&gap(b, x)))
}

fn gap(t: &Turn, x: f64) -> f64 {
    if x < t.start { t.start - x } else if x > t.end { x - t.end } else { 0.0 }
}

/// Removes implausible one/two-word speaker flips caused by imprecise word timestamps.
fn smooth(labels: &mut [u32], words: &[Word]) {
    let runs = |labels: &[u32]| {
        let mut r: Vec<(usize, usize)> = Vec::new(); // [start, end)
        for i in 0..labels.len() {
            match r.last_mut() {
                Some(last) if labels[last.0] == labels[i] => last.1 = i + 1,
                _ => r.push((i, i + 1)),
            }
        }
        r
    };
    let r = runs(labels);
    for k in 0..r.len() {
        let (a, b) = r[k];
        let n = b - a;
        let dur = words[b - 1].end - words[a].start;
        let prev = (k > 0).then(|| labels[r[k - 1].0]);
        let next = (k + 1 < r.len()).then(|| labels[r[k + 1].0]);
        // Whisper sometimes squeezes several words into ~0 s (e.g. when it paraphrases);
        // their speaker label is then meaningless. Give them to the longer neighbour.
        if n >= 2 && dur < 0.05 * n as f64 {
            let len = |i: usize| r[i].1 - r[i].0;
            let target = match (prev, next) {
                (Some(p), Some(q)) => Some(if len(k - 1) >= len(k + 1) { p } else { q }),
                (p, q) => p.or(q),
            };
            if let Some(sp) = target {
                labels[a..b].iter_mut().for_each(|l| *l = sp);
            }
            continue;
        }
        let short = n <= 2 && dur < 1.0;
        if !short {
            continue;
        }
        let replacement = match (prev, next) {
            // A-B-A sandwich: B is almost certainly A.
            (Some(p), Some(q)) if p == q => Some(p),
            // Edge of a sentence: a single short word is usually timing noise.
            (Some(p), None) if n == 1 && dur < 0.6 => Some(p),
            (None, Some(q)) if n == 1 && dur < 0.6 => Some(q),
            _ => None,
        };
        if let Some(sp) = replacement {
            labels[a..b].iter_mut().for_each(|l| *l = sp);
        }
    }
}

fn make_segment(words: Vec<Word>, speaker: u32) -> Segment {
    let text = words.iter().map(|w| w.text.as_str()).collect::<String>().trim().to_string();
    Segment {
        start: words.first().map_or(0.0, |w| w.start),
        end: words.last().map_or(0.0, |w| w.end),
        text,
        speaker,
        words,
    }
}

pub fn assign(asr: Vec<AsrSegment>, turns: &[Turn]) -> Vec<Segment> {
    let mut out: Vec<Segment> = Vec::new();
    let mut last_speaker: u32 = 0;

    for seg in asr {
        if seg.words.is_empty() {
            continue;
        }
        let mut labels: Vec<u32> = seg
            .words
            .iter()
            .map(|w| speaker_for(w, turns).unwrap_or(last_speaker))
            .collect();
        smooth(&mut labels, &seg.words);

        let mut cur: Vec<Word> = Vec::new();
        let mut cur_spk = labels[0];
        for (w, spk) in seg.words.into_iter().zip(labels) {
            if spk != cur_spk && !cur.is_empty() {
                out.push(make_segment(std::mem::take(&mut cur), cur_spk));
            }
            cur_spk = spk;
            cur.push(w);
        }
        if !cur.is_empty() {
            out.push(make_segment(cur, cur_spk));
        }
        last_speaker = cur_spk;
    }
    out.retain(|s| !s.text.is_empty());
    renumber(&mut out);
    out
}

/// Speaker 1 = first person to talk, Speaker 2 = second, ...
fn renumber(segments: &mut [Segment]) {
    let mut map: HashMap<u32, u32> = HashMap::new();
    for s in segments.iter_mut() {
        let next = map.len() as u32;
        s.speaker = *map.entry(s.speaker).or_insert(next);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(start: f64, end: f64, text: &str) -> Word {
        Word { start, end, text: text.into() }
    }
    fn t(start: f64, end: f64, speaker: u32) -> Turn {
        Turn { start, end, speaker }
    }

    #[test]
    fn splits_sentence_on_speaker_change_and_renumbers() {
        let asr = vec![AsrSegment {
            words: vec![
                w(0.0, 0.5, " Kumusta"),
                w(0.5, 1.0, " ka?"),
                w(2.0, 2.5, " Okay"),
                w(2.5, 3.0, " lang"),
                w(3.0, 3.5, " ako."),
            ],
        }];
        // diarizer labels the first voice as cluster 7, the second as cluster 3
        let turns = vec![t(0.0, 1.2, 7), t(1.8, 3.6, 3)];
        let out = assign(asr, &turns);
        assert_eq!(out.len(), 2);
        assert_eq!((out[0].speaker, out[0].text.as_str()), (0, "Kumusta ka?"));
        assert_eq!((out[1].speaker, out[1].text.as_str()), (1, "Okay lang ako."));
        assert_eq!((out[1].start, out[1].end), (2.0, 3.5));
    }

    #[test]
    fn smooths_single_word_flip() {
        let asr = vec![AsrSegment {
            words: vec![
                w(0.0, 0.5, " one"),
                w(0.5, 1.0, " two"),
                w(1.0, 1.3, " three"),
                w(1.3, 2.0, " four"),
                w(2.0, 2.5, " five"),
            ],
        }];
        // a tiny turn from another speaker in the middle (timestamp noise)
        let turns = vec![t(0.0, 1.0, 0), t(1.0, 1.3, 1), t(1.3, 3.0, 0)];
        let out = assign(asr, &turns);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].text, "one two three four five");
    }

    #[test]
    fn collapsed_timestamps_join_neighbour() {
        let mut words: Vec<Word> = (0..4).map(|i| w(10.0 + i as f64 * 0.01, 10.0 + i as f64 * 0.01, " x")).collect();
        words.extend((0..6).map(|i| w(10.1 + i as f64 * 0.5, 10.6 + i as f64 * 0.5, " y")));
        // the 4 collapsed words sit in a tiny turn of speaker 9
        let turns = vec![t(9.9, 10.05, 9), t(10.05, 14.0, 1)];
        let out = assign(vec![AsrSegment { words }], &turns);
        assert_eq!(out.len(), 1, "{out:?}");
    }

    #[test]
    fn ignores_tiny_boundary_turn() {
        let asr = vec![AsrSegment { words: vec![w(33.3, 33.9, " main"), w(34.0, 34.5, " design")] }];
        let turns = vec![t(30.7, 33.1, 2), t(33.65, 33.97, 0), t(33.97, 39.4, 3)];
        let out = assign(asr, &turns);
        assert_eq!(out.len(), 1, "{out:?}");
    }

    #[test]
    fn word_in_gap_uses_nearest_turn_and_no_turns_means_one_speaker() {
        let asr = vec![AsrSegment { words: vec![w(5.0, 5.4, " hi"), w(5.4, 6.0, " there")] }];
        let out = assign(asr.clone(), &[t(0.0, 1.0, 4), t(6.5, 9.0, 2)]);
        assert_eq!(out.len(), 1); // both nearest to the 2nd turn
        let out = assign(asr, &[]);
        assert_eq!(out[0].speaker, 0);
    }
}
