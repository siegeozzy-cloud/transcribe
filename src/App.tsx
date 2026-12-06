import { useCallback, useEffect, useReducer, useRef, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { open } from "@tauri-apps/plugin-dialog";
import type { ModelInfo, Person, Progress, Summary, UpdateInfo } from "./types";
import { api, baseName, errText } from "./api";
import { DEFAULT_AI, useOllama, type AiSettings } from "./ollama";
import { Editor, type Focus } from "./components/Editor";
import { Library } from "./components/Library";
import { NewTranscription, type Settings } from "./components/NewTranscription";
import { People } from "./components/People";
import { QueueView, type QueueItem } from "./components/QueueView";
import { Settings as SettingsView } from "./components/Settings";
import "./App.css";

const MEDIA_EXT = ["mp3", "wav", "m4a", "aac", "flac", "ogg", "oga", "opus", "webm", "wma", "mp4", "m4v", "mov", "mkv", "avi", "aiff", "aif", "caf", "3gp", "amr"];
const isMedia = (p: string) => MEDIA_EXT.includes(p.split(".").pop()?.toLowerCase() ?? "");

type View =
  | { kind: "new" }
  | { kind: "job" }
  | { kind: "transcript"; id: number; focus: Focus | null; warnings: string[] }
  | { kind: "people" }
  | { kind: "settings" };

/** Settings survive restarts. */
function usePersisted<T>(key: string, initial: T) {
  const [v, setV] = useState<T>(() => {
    try {
      const raw = localStorage.getItem(key);
      return raw === null ? initial : (JSON.parse(raw) as T);
    } catch {
      return initial;
    }
  });
  useEffect(() => localStorage.setItem(key, JSON.stringify(v)), [key, v]);
  return [v, setV] as const;
}

/** Defaults, carrying over choices saved by version 0.1 (one key per setting). */
function defaultSettings(): Settings {
  const old = <T,>(key: string, fallback: T): T => {
    try {
      const raw = localStorage.getItem(key);
      return raw === null ? fallback : (JSON.parse(raw) as T);
    } catch {
      return fallback;
    }
  };
  return {
    model: old("model", "large-v3-turbo-q5_0"),
    language: old("language", "auto"),
    numSpeakers: old("numSpeakers", 0),
    vocabulary: old("vocabulary", ""),
  };
}

const DEFAULT_SETTINGS = defaultSettings();
const START: Progress = { stage: "preparing", percent: 0, transcribe: 0, speakers: -1 };

export default function App() {
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [settings, setSettings] = usePersisted<Settings>("settings", DEFAULT_SETTINGS);
  const [learnVoices, setLearnVoices] = usePersisted("learnVoices", true);
  const [ai, setAi] = usePersisted<AiSettings>("ai", DEFAULT_AI);
  const [autoUpdate, setAutoUpdate] = usePersisted("autoUpdate", true);

  const [items, setItems] = useState<Summary[]>([]);
  const [people, setPeople] = useState<Person[]>([]);
  const [view, setView] = useState<View>({ kind: "new" });
  const viewRef = useRef(view);
  viewRef.current = view;

  const [dl, setDl] = useState<{ id: string; pct: number } | null>(null);
  const [job, setJob] = useState<{ file: string; progress: Progress; cancelling: boolean } | null>(null);
  const [notice, setNotice] = useState<{ text: string; action?: { label: string; run: () => void } } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [update, setUpdate] = useState<{ info: UpdateInfo; installing: boolean; pct: number | null } | null>(null);

  const showError = useCallback((m: string) => setError(m), []);
  const ollama = useOllama(ai.url, showError);

  const refreshModels = useCallback(() => api.listModels().then(setModels).catch((e) => setError(errText(e))), []);
  const refreshList = useCallback(() => api.list().then(setItems).catch((e) => setError(errText(e))), []);
  const refreshPeople = useCallback(() => api.people().then(setPeople).catch((e) => setError(errText(e))), []);

  const openTranscript = useCallback((id: number, focus?: { segment: number; start: number }, warnings: string[] = []) => {
    setView({ kind: "transcript", id, focus: focus ? { ...focus, nonce: Date.now() } : null, warnings });
  }, []);

  // ---------------------------------------------------------------- batch queue
  // The queue lives in a ref (read synchronously by the runner); `rerender` shows changes.
  const queue = useRef<QueueItem[]>([]);
  const [, rerender] = useReducer((x: number) => x + 1, 0);
  const setQueue = (q: QueueItem[]) => {
    queue.current = q;
    rerender();
  };
  const patch = (key: number, p: Partial<QueueItem>) => setQueue(queue.current.map((i) => (i.key === key ? { ...i, ...p } : i)));
  const nextKey = useRef(1);
  const pumping = useRef(false);

  async function pump() {
    if (pumping.current) return;
    pumping.current = true;
    try {
      let item: QueueItem | undefined;
      while ((item = queue.current.find((i) => i.status === "waiting"))) {
        patch(item.key, { status: "running" });
        setJob({ file: item.path, cancelling: false, progress: START });
        try {
          const done = await api.transcribe({ path: item.path, ...item.settings });
          patch(item.key, { status: "done", transcriptId: done.transcript.id, title: done.transcript.title, warnings: done.warnings });
          await refreshList();
          refreshPeople();
        } catch (e) {
          const msg = errText(e);
          patch(item.key, msg === "Cancelled." ? { status: "cancelled" } : { status: "failed", error: msg });
        } finally {
          setJob(null);
        }
      }
      finished();
    } finally {
      pumping.current = false;
    }
  }

  function finished() {
    const q = queue.current;
    const done = q.filter((i) => i.status === "done");
    const onJob = viewRef.current.kind === "job";
    if (q.length === 1) {
      const [only] = q;
      if (only.status === "done" && onJob) {
        openTranscript(only.transcriptId!, undefined, only.warnings);
        setQueue([]);
      } else if (only.status === "done") {
        setNotice({
          text: `Finished transcribing “${only.title}”.`,
          action: {
            label: "Open",
            run: () => {
              setQueue([]);
              openTranscript(only.transcriptId!, undefined, only.warnings);
            },
          },
        });
      } else if (only.status === "failed") {
        setError(only.error ?? "Transcription failed.");
        if (onJob) setView({ kind: "new" });
        setQueue([]);
      } else if (onJob) {
        setView({ kind: "new" });
        setQueue([]);
      }
    } else if (!onJob && q.length) {
      setNotice({ text: `Finished ${done.length} of ${q.length} files.`, action: { label: "Show", run: () => setView({ kind: "job" }) } });
    }
  }

  function enqueue(paths: string[]) {
    const media = paths.filter(isMedia);
    const skipped = paths.length - media.length;
    if (!media.length) {
      setError(paths.length === 1 ? `“${baseName(paths[0])}” isn't an audio or video file.` : "None of those files are audio or video files.");
      return;
    }
    const model = models.find((m) => m.id === settings.model);
    if (!model?.downloaded) {
      setView({ kind: "new" });
      setError("Download the selected model first.");
      return;
    }
    setError(null);
    setNotice(skipped ? { text: `Skipped ${skipped} ${skipped === 1 ? "file that isn't" : "files that aren't"} audio or video.` } : null);
    // a new batch replaces a finished one
    const busy = queue.current.some((i) => i.status === "waiting" || i.status === "running");
    const base = busy ? queue.current : [];
    const queued = new Set(base.filter((i) => i.status === "waiting" || i.status === "running").map((i) => i.path));
    const added = media
      .filter((p) => !queued.has(p))
      .map((path): QueueItem => ({ key: nextKey.current++, path, settings: { ...settings }, status: "waiting" }));
    setQueue([...base, ...added]);
    setView({ kind: "job" });
    pump();
  }
  const enqueueRef = useRef(enqueue);
  enqueueRef.current = enqueue;

  async function cancelCurrent() {
    setJob((j) => (j ? { ...j, cancelling: true } : j));
    await api.cancel().catch(() => {});
  }

  function cancelAll() {
    setQueue(queue.current.map((i) => (i.status === "waiting" ? { ...i, status: "cancelled" } : i)));
    if (job) cancelCurrent();
  }

  // ---------------------------------------------------------------- updates

  const checkUpdate = useCallback(async () => {
    const info = await api.checkUpdate();
    if (info) setUpdate((u) => u ?? { info, installing: false, pct: null });
    return info;
  }, []);

  async function installUpdate() {
    if (job) {
      setError("Finish or cancel the transcription before updating.");
      return;
    }
    setUpdate((u) => u && { ...u, installing: true });
    try {
      await api.installUpdate(); // restarts the app when done
    } catch (e) {
      setError(errText(e));
      setUpdate((u) => u && { ...u, installing: false, pct: null });
    }
  }

  // ---------------------------------------------------------------- startup

  useEffect(() => {
    refreshModels();
    refreshPeople();
    api
      .list()
      .then((list) => {
        setItems(list);
        if (list.length && viewRef.current.kind === "new") openTranscript(list[0].id);
      })
      .catch((e) => setError(errText(e)));

    const unlisten = [
      listen<{ id: string; downloaded: number; total: number }>("model-download-progress", (e) =>
        setDl({ id: e.payload.id, pct: e.payload.total ? Math.round((e.payload.downloaded / e.payload.total) * 100) : 0 }),
      ),
      listen<Progress>("transcribe-progress", (e) => setJob((j) => (j ? { ...j, progress: e.payload } : j))),
      listen<{ downloaded: number; total: number | null }>("update-progress", (e) =>
        setUpdate((u) => u && { ...u, pct: e.payload.total ? Math.round((e.payload.downloaded / e.payload.total) * 100) : null }),
      ),
      getCurrentWebview().onDragDropEvent((e) => {
        const p = e.payload;
        if (p.type === "enter" || p.type === "over") setDragging(true);
        else if (p.type === "leave") setDragging(false);
        else if (p.type === "drop") {
          setDragging(false);
          if (p.paths.length) enqueueRef.current(p.paths);
        }
      }),
    ];
    return () => unlisten.forEach((u) => u.then((f) => f()));
  }, [refreshModels, refreshPeople, openTranscript]);

  // Quietly look for a new version a few seconds after start (not in development builds).
  useEffect(() => {
    if (!autoUpdate || import.meta.env.DEV) return;
    const t = window.setTimeout(() => checkUpdate().catch(() => {}), 4000);
    return () => window.clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function downloadModel() {
    setError(null);
    setDl({ id: settings.model, pct: 0 });
    try {
      await api.downloadModel(settings.model);
      await refreshModels();
    } catch (e) {
      setError(`Download failed: ${errText(e)}. Check your internet connection and try again.`);
    } finally {
      setDl(null);
    }
  }

  async function pickFiles() {
    const picked = await open({ multiple: true, filters: [{ name: "Audio / Video", extensions: MEDIA_EXT }] });
    const paths = Array.isArray(picked) ? picked : typeof picked === "string" ? [picked] : [];
    if (paths.length) enqueue(paths);
  }

  const q = queue.current;
  const active = q.filter((i) => i.status === "running" || i.status === "waiting").length;
  const selected = view.kind === "transcript" ? view.id : null;

  return (
    <div className="app">
      <Library
        items={items}
        selected={selected}
        view={view.kind}
        busy={!!job}
        busyLabel={active > 1 ? `Transcribing… (${active} left)` : undefined}
        onOpen={openTranscript}
        onNew={() => {
          if (job || active) setView({ kind: "job" });
          else {
            setQueue([]);
            setView({ kind: "new" });
          }
        }}
        onPeople={() => {
          refreshPeople();
          setView({ kind: "people" });
        }}
        onSettings={() => setView({ kind: "settings" })}
      />

      <main className="main">
        {update && (
          <div className="update-banner">
            <span>
              <strong>Transcribe {update.info.version}</strong> is available.
              {update.info.notes && <span className="muted"> {update.info.notes.split("\n")[0]}</span>}
            </span>
            {update.installing ? (
              <span className="muted">{update.pct === null ? "Downloading update…" : `Downloading update… ${update.pct}%`}</span>
            ) : (
              <>
                <button className="primary" onClick={installUpdate}>
                  Install and restart
                </button>
                <button className="link" onClick={() => setUpdate(null)}>
                  Later
                </button>
              </>
            )}
          </div>
        )}
        {error && (
          <div className="error" role="alert">
            <span>{error}</span>
            <button className="link" onClick={() => setError(null)} aria-label="Dismiss">
              ✕
            </button>
          </div>
        )}
        {notice && (
          <div className="notice">
            <span>{notice.text}</span>
            {notice.action && (
              <button
                className="primary"
                onClick={() => {
                  setNotice(null);
                  notice.action!.run();
                }}
              >
                {notice.action.label}
              </button>
            )}
            <button className="link" onClick={() => setNotice(null)} aria-label="Dismiss">
              ✕
            </button>
          </div>
        )}
        {job && view.kind !== "job" && (
          <button className="job-strip" onClick={() => setView({ kind: "job" })}>
            Transcribing {baseName(job.file)}… {job.progress.stage === "transcribing" ? `${job.progress.transcribe}%` : ""}
            {active > 1 ? ` · ${active - 1} more waiting` : ""}
          </button>
        )}

        {view.kind === "job" && q.length > 0 ? (
          <QueueView
            queue={q}
            job={job}
            onCancel={cancelCurrent}
            onCancelAll={cancelAll}
            onRemove={(key) => setQueue(queue.current.filter((i) => i.key !== key))}
            onOpen={(i) => openTranscript(i.transcriptId!, undefined, i.warnings)}
            onAddMore={pickFiles}
            onClear={() => {
              setQueue([]);
              setView({ kind: "new" });
            }}
          />
        ) : view.kind === "transcript" ? (
          <Editor
            key={view.id}
            id={view.id}
            focus={view.focus}
            warnings={view.warnings}
            people={people}
            learnVoices={learnVoices}
            ai={ai}
            onAiChange={(s) => setAi((old) => ({ ...old, ...s }))}
            ollama={ollama}
            onOpenSettings={() => setView({ kind: "settings" })}
            onSaved={refreshList}
            onDeleted={() => {
              refreshList();
              refreshPeople();
              setView({ kind: "new" });
            }}
            onPeopleChanged={refreshPeople}
            onError={showError}
          />
        ) : view.kind === "people" ? (
          <People
            people={people}
            learnVoices={learnVoices}
            onLearnVoices={setLearnVoices}
            onChanged={() => {
              refreshPeople();
              refreshList();
            }}
            onError={showError}
          />
        ) : view.kind === "settings" ? (
          <SettingsView
            ai={ai}
            onAiChange={(s) => setAi((old) => ({ ...old, ...s }))}
            ollama={ollama}
            autoUpdate={autoUpdate}
            onAutoUpdate={setAutoUpdate}
            onCheckUpdate={checkUpdate}
          />
        ) : (
          <NewTranscription
            models={models}
            settings={settings}
            onChange={(s) => setSettings((old) => ({ ...old, ...s }))}
            download={dl}
            onDownload={downloadModel}
            dragging={dragging}
            onPick={pickFiles}
          />
        )}

        {dragging && view.kind !== "new" && (
          <div className="drop-overlay">
            <p>Drop to transcribe</p>
          </div>
        )}
      </main>
    </div>
  );
}
