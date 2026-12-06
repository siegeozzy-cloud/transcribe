export interface ModelInfo {
  id: string;
  label: string;
  size_mb: number;
  note: string;
  downloaded: boolean;
}

export interface Word {
  start: number;
  end: number;
  text: string;
}

export interface Segment {
  start: number;
  end: number;
  text: string;
  speaker: number;
  words: Word[];
}

export type Names = Record<number, string>;

export interface SpeakerLink {
  speaker: number;
  person_id: number | null;
  person_name: string | null;
  /** recognized automatically, not confirmed by the user */
  auto: boolean;
  score: number | null;
  has_print: boolean;
}

/** A transcript as stored in the library. */
export interface Stored {
  id: number;
  title: string;
  file: string;
  duration: number;
  language: string;
  model: string;
  created_at: number;
  updated_at: number;
  segments: Segment[];
  names: Names;
  speakers: SpeakerLink[];
  summary: SummaryInfo | null;
}

export interface SummaryInfo {
  /** Markdown */
  text: string;
  model: string;
  created_at: number;
}

export interface LocalModel {
  name: string;
  size: number;
}

export interface OllamaStatus {
  running: boolean;
  version: string | null;
  models: LocalModel[];
}

export type SummaryEvent = { kind: "reading"; part: number; parts: number } | { kind: "token"; text: string };

export interface PullProgress {
  model: string;
  status: string;
  completed: number;
  total: number;
}

export interface UpdateInfo {
  version: string;
  current: string;
  notes: string | null;
  date: string | null;
}

export interface Finished {
  transcript: Stored;
  warnings: string[];
}

export interface Summary {
  id: number;
  title: string;
  file: string;
  duration: number;
  language: string;
  num_speakers: number;
  created_at: number;
  updated_at: number;
}

export interface Hit {
  transcript_id: number;
  title: string;
  /** -1 = the title matched */
  segment: number;
  start: number;
  /** matched words are wrapped in \u0001 ... \u0002 */
  snippet: string;
}

export interface Person {
  id: number;
  name: string;
  voiceprints: number;
  transcripts: number;
  created_at: number;
}

export type Stage = "preparing" | "decoding" | "transcribing" | "speakers" | "voices" | "done";

export interface Progress {
  stage: Stage;
  percent: number;
  transcribe: number;
  /** -1 when speaker detection isn't running */
  speakers: number;
}

export const LANGUAGES = [
  { code: "auto", label: "Auto-detect", hint: "Finds English, Tagalog or Hindi anywhere in the file." },
  { code: "en", label: "English only", hint: "Fastest. Other languages will be skipped or translated." },
  { code: "tl", label: "Tagalog / Taglish", hint: "Keeps English words in English." },
  { code: "hi", label: "Hindi / Hinglish", hint: "Hindi in Devanagari, English words stay English." },
];

export const SPEAKER_OPTIONS = [
  { value: 0, label: "Detect automatically" },
  { value: 1, label: "Just one person" },
  ...[2, 3, 4, 5, 6, 7, 8].map((n) => ({ value: n, label: `${n} people` })),
];
