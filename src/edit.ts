// Pure transcript-editing operations. Every function returns new objects (never mutates), so
// the previous state can be kept for undo.
import type { Names, Segment, Word } from "./types";

export type { Names };

export interface Doc {
  segments: Segment[];
  names: Names;
}

export const nameOf = (names: Names, id: number) => names[id]?.trim() || `Speaker ${id + 1}`;

/** Speaker ids in order of first appearance. */
export function speakerIds(segments: Segment[]): number[] {
  const seen: number[] = [];
  for (const s of segments) if (!seen.includes(s.speaker)) seen.push(s.speaker);
  return seen;
}

export function nextSpeakerId(segments: Segment[], names: Names): number {
  const ids = [...speakerIds(segments), ...Object.keys(names).map(Number)];
  return ids.length ? Math.max(...ids) + 1 : 0;
}

export function rename(doc: Doc, id: number, name: string): Doc {
  return { ...doc, names: { ...doc.names, [id]: name.trim() } };
}

/** Reassign the segments at `indices` (e.g. one sentence, or a whole paragraph). */
export function assign(doc: Doc, indices: number[], speaker: number): Doc {
  const set = new Set(indices);
  return {
    ...doc,
    segments: doc.segments.map((s, i) => (set.has(i) ? { ...s, speaker } : s)),
  };
}

/** Everything said by `from` is now attributed to `into`. */
export function merge(doc: Doc, from: number, into: number): Doc {
  const names = { ...doc.names };
  delete names[from];
  return {
    segments: doc.segments.map((s) => (s.speaker === from ? { ...s, speaker: into } : s)),
    names,
  };
}

/** Seconds spoken per speaker. */
export function talkTime(segments: Segment[]): Map<number, number> {
  const m = new Map<number, number>();
  for (const s of segments) m.set(s.speaker, (m.get(s.speaker) ?? 0) + Math.max(0, s.end - s.start));
  return m;
}

/** Consecutive segments from the same speaker form one paragraph ("block"), like Otter. */
export interface Block {
  speaker: number;
  start: number;
  /** indices into `segments` */
  indices: number[];
}

export function toBlocks(segments: Segment[]): Block[] {
  const blocks: Block[] = [];
  segments.forEach((seg, i) => {
    const last = blocks[blocks.length - 1];
    if (last && last.speaker === seg.speaker) last.indices.push(i);
    else blocks.push({ speaker: seg.speaker, start: seg.start, indices: [i] });
  });
  return blocks;
}

/**
 * Replaces a sentence's text. Word timings (used for playback highlighting and click-to-seek)
 * are kept when the number of words is unchanged (typo fixes); otherwise they're spread over
 * the sentence's time span in proportion to word length.
 */
export function retime(seg: Segment, text: string): Word[] {
  const tokens = text.trim().split(/\s+/).filter(Boolean);
  if (!tokens.length) return [];
  if (tokens.length === seg.words.length) {
    return seg.words.map((w, i) => ({ ...w, text: " " + tokens[i] }));
  }
  const total = tokens.reduce((n, t) => n + t.length, 0);
  const span = Math.max(0, seg.end - seg.start);
  let t = seg.start;
  return tokens.map((tok) => {
    const d = (span * tok.length) / total;
    const w = { start: t, end: t + d, text: " " + tok };
    t += d;
    return w;
  });
}

/** Edits one sentence's text. Clearing it removes the sentence. */
export function editText(doc: Doc, index: number, text: string): Doc {
  const clean = text.replace(/\s+/g, " ").trim();
  if (!clean) return { ...doc, segments: doc.segments.filter((_, i) => i !== index) };
  return {
    ...doc,
    segments: doc.segments.map((s, i) => (i === index ? { ...s, text: clean, words: retime(s, clean) } : s)),
  };
}

/** Flat, time-ordered word list for playback highlighting: [segment index, word index, start, end]. */
export function wordTimeline(segments: Segment[]): [number, number, number, number][] {
  const out: [number, number, number, number][] = [];
  segments.forEach((s, si) => s.words.forEach((w, wi) => out.push([si, wi, w.start, w.end])));
  out.sort((a, b) => a[2] - b[2]);
  return out;
}

/** Index into `timeline` of the word being spoken at `t` (or the last one before it), or -1. */
export function wordAt(timeline: [number, number, number, number][], t: number): number {
  let lo = 0, hi = timeline.length - 1, ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (timeline[mid][2] <= t) { ans = mid; lo = mid + 1; } else hi = mid - 1;
  }
  return ans;
}

/** Case- and accent-insensitive "find in transcript". */
export function findMatches(segments: Segment[], query: string): number[] {
  const norm = (x: string) => x.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase();
  const q = norm(query.trim());
  if (!q) return [];
  return segments.flatMap((s, i) => (norm(s.text).includes(q) ? [i] : []));
}
