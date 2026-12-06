// Typed wrappers around the Rust commands (src-tauri/src/lib.rs).
import { invoke } from "@tauri-apps/api/core";
import type { Finished, Hit, ModelInfo, Names, OllamaStatus, Person, Segment, Stored, Summary, SummaryInfo, UpdateInfo } from "./types";

export const api = {
  listModels: () => invoke<ModelInfo[]>("list_models"),
  downloadModel: (id: string) => invoke<void>("download_model", { id }),

  transcribe: (args: { path: string; model: string; language: string; vocabulary: string; numSpeakers: number }) =>
    invoke<Finished>("transcribe_file", args),
  cancel: () => invoke<void>("cancel_transcription"),

  list: () => invoke<Summary[]>("list_transcripts"),
  get: (id: number) => invoke<Stored>("get_transcript", { id }),
  save: (id: number, title: string, segments: Segment[], names: Names) =>
    invoke<number>("save_transcript", { id, title, segments, names }),
  remove: (id: number) => invoke<void>("delete_transcript", { id }),
  search: (query: string) => invoke<Hit[]>("search", { query }),
  relink: (id: number, path: string) => invoke<void>("relink_file", { id, path }),
  saveText: (path: string, contents: string) => invoke<void>("save_text", { path, contents }),

  playbackSource: (id: number) => invoke<{ path: string; exists: boolean }>("playback_source", { id }),
  playbackFallback: (id: number) => invoke<string>("playback_fallback", { id }),

  people: () => invoke<Person[]>("list_people"),
  renamePerson: (id: number, name: string) => invoke<void>("rename_person", { id, name }),
  deletePerson: (id: number) => invoke<void>("delete_person", { id }),
  remember: (id: number, speaker: number, name: string) => invoke<Stored>("remember_speaker", { id, speaker, name }),
  forget: (id: number, speaker: number) => invoke<Stored>("forget_speaker", { id, speaker }),

  ollamaStatus: (url: string) => invoke<OllamaStatus>("ollama_status", { url }),
  ollamaPull: (url: string, model: string) => invoke<void>("ollama_pull", { url, model }),
  cancelPull: () => invoke<void>("cancel_pull"),
  summarize: (id: number, url: string, model: string, language: string) =>
    invoke<SummaryInfo>("summarize_transcript", { id, url, model, language }),
  cancelSummary: () => invoke<void>("cancel_summary"),
  deleteSummary: (id: number) => invoke<void>("delete_summary", { id }),

  checkUpdate: () => invoke<UpdateInfo | null>("check_update"),
  installUpdate: () => invoke<void>("install_update"),
};

export const baseName = (p: string) => p.split(/[\\/]/).pop() ?? p;
export const errText = (e: unknown) => (typeof e === "string" ? e : e instanceof Error ? e.message : String(e));
