import { useCallback, useEffect, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import { api, errText } from "./api";
import type { OllamaStatus, PullProgress } from "./types";

export const OLLAMA_DOWNLOAD = "https://ollama.com/download";
export const DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434";

export interface AiSettings {
  url: string;
  model: string;
  /** en | tl | hi | same */
  language: string;
}

export const DEFAULT_AI: AiSettings = { url: DEFAULT_OLLAMA_URL, model: "gemma3:4b", language: "en" };

/** Free models that work well for meeting summaries in English, Tagalog and Hindi. */
export const RECOMMENDED = [
  { name: "gemma3:4b", size: "3.3 GB", note: "Recommended. Good with Tagalog and Hindi. Needs 8 GB of RAM." },
  { name: "gemma3:1b", size: "0.8 GB", note: "For older or low-memory computers. Shorter, simpler summaries." },
  { name: "qwen2.5:7b", size: "4.7 GB", note: "Most detailed. Needs 16 GB of RAM; slow without a GPU." },
];

export const SUMMARY_LANGUAGES = [
  { code: "en", label: "English" },
  { code: "tl", label: "Filipino (Tagalog)" },
  { code: "hi", label: "Hindi" },
  { code: "same", label: "Same as the conversation" },
];

/** Ollama names models "name:tag"; a bare name means ":latest". */
export function hasModel(status: OllamaStatus | null, model: string): boolean {
  const m = model.trim();
  return !!status?.models.some((x) => x.name === m || x.name === `${m}:latest`);
}

export const gb = (bytes: number) => `${(bytes / 1e9).toFixed(1)} GB`;

export interface Ollama {
  status: OllamaStatus | null;
  checking: boolean;
  refresh: () => Promise<void>;
  pulling: PullProgress | null;
  pull: (model: string) => Promise<boolean>;
  cancelPull: () => void;
}

export function useOllama(url: string, onError: (msg: string) => void): Ollama {
  const [status, setStatus] = useState<OllamaStatus | null>(null);
  const [checking, setChecking] = useState(false);
  const [pulling, setPulling] = useState<PullProgress | null>(null);

  const refresh = useCallback(async () => {
    setChecking(true);
    try {
      setStatus(await api.ollamaStatus(url));
    } catch {
      setStatus({ running: false, version: null, models: [] });
    } finally {
      setChecking(false);
    }
  }, [url]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  useEffect(() => {
    const un = listen<PullProgress>("ollama-pull-progress", (e) => setPulling((p) => (p ? { ...e.payload } : p)));
    return () => void un.then((f) => f());
  }, []);

  const pull = useCallback(
    async (model: string) => {
      setPulling({ model, status: "starting", completed: 0, total: 0 });
      try {
        await api.ollamaPull(url, model);
        await refresh();
        return true;
      } catch (e) {
        const msg = errText(e);
        if (msg !== "Cancelled.") onError(`Couldn't download ${model}: ${msg}`);
        return false;
      } finally {
        setPulling(null);
      }
    },
    [url, refresh, onError],
  );

  const cancelPull = useCallback(() => void api.cancelPull(), []);

  return { status, checking, refresh, pulling, pull, cancelPull };
}

/** "Downloading… 42%" for the layer being pulled. */
export function pullText(p: PullProgress): string {
  if (p.total > 0 && p.status.startsWith("pulling")) return `Downloading ${p.model}… ${Math.floor((p.completed / p.total) * 100)}%`;
  if (p.status === "success") return "Done";
  return `${p.status.charAt(0).toUpperCase()}${p.status.slice(1)}…`;
}
