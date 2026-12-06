import { useEffect, useMemo, useRef, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import { ask } from "@tauri-apps/plugin-dialog";
import { openUrl } from "@tauri-apps/plugin-opener";
import { api, errText } from "../api";
import { parseMarkdown, type Span } from "../markdown";
import { hasModel, OLLAMA_DOWNLOAD, pullText, RECOMMENDED, SUMMARY_LANGUAGES, type AiSettings, type Ollama } from "../ollama";
import type { SummaryEvent, SummaryInfo } from "../types";

function Spans({ spans }: { spans: Span[] }) {
  return (
    <>
      {spans.map((s, i) => {
        let el: React.ReactNode = s.text;
        if (s.code) el = <code>{el}</code>;
        if (s.italic) el = <em>{el}</em>;
        if (s.bold) el = <strong>{el}</strong>;
        return <span key={i}>{el}</span>;
      })}
    </>
  );
}

export function Markdown({ text }: { text: string }) {
  const blocks = useMemo(() => parseMarkdown(text), [text]);
  return (
    <div className="md">
      {blocks.map((b, i) => {
        if (b.type === "heading") {
          const H = (b.level <= 2 ? "h3" : "h4") as "h3" | "h4";
          return (
            <H key={i}>
              <Spans spans={b.spans} />
            </H>
          );
        }
        if (b.type === "paragraph") {
          return (
            <p key={i}>
              <Spans spans={b.spans} />
            </p>
          );
        }
        const L = b.ordered ? "ol" : "ul";
        return (
          <L key={i} className={b.items.some((it) => it.checked !== null) ? "tasks" : ""}>
            {b.items.map((it, j) => (
              <li key={j}>
                {it.checked !== null && <span className={`check ${it.checked ? "on" : ""}`} aria-hidden />}
                <Spans spans={it.spans} />
              </li>
            ))}
          </L>
        );
      })}
    </div>
  );
}

async function copyText(text: string) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
}

export function SummaryPanel({ transcriptId, summary, ai, ollama, onAiChange, onChange, beforeSummarize, onOpenSettings, onError, onClose }: {
  transcriptId: number;
  summary: SummaryInfo | null;
  ai: AiSettings;
  ollama: Ollama;
  onAiChange: (s: Partial<AiSettings>) => void;
  onChange: (s: SummaryInfo | null) => void;
  /** saves pending edits so the summary reads the latest text */
  beforeSummarize: () => Promise<void>;
  onOpenSettings: () => void;
  onError: (msg: string) => void;
  onClose: () => void;
}) {
  const [busy, setBusy] = useState<{ text: string; part?: number; parts?: number } | null>(null);
  const [copied, setCopied] = useState(false);
  const busyRef = useRef(false);
  busyRef.current = !!busy;
  const { status, pulling } = ollama;

  // Ollama may have been started since we last looked.
  useEffect(() => {
    ollama.refresh();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const un = listen<{ id: number; event: SummaryEvent }>("summary-progress", (e) => {
      if (e.payload.id !== transcriptId) return;
      const ev = e.payload.event;
      setBusy((b) => {
        if (!b) return b;
        return ev.kind === "reading" ? { ...b, part: ev.part, parts: ev.parts } : { text: b.text + ev.text };
      });
    });
    return () => void un.then((f) => f());
  }, [transcriptId]);

  // Leaving the transcript stops a summary in progress.
  useEffect(() => () => void (busyRef.current && api.cancelSummary()), []);

  async function run() {
    if (summary) {
      const ok = await ask("Replace the current summary with a new one?", { title: "Summarize again", kind: "info", okLabel: "Replace", cancelLabel: "Cancel" });
      if (!ok) return;
    }
    setBusy({ text: "" });
    try {
      await beforeSummarize();
      onChange(await api.summarize(transcriptId, ai.url, ai.model, ai.language));
    } catch (e) {
      const msg = errText(e);
      if (msg !== "Cancelled.") onError(msg);
      ollama.refresh();
    } finally {
      setBusy(null);
    }
  }

  async function remove() {
    const ok = await ask("Delete this summary?", { title: "Delete summary", kind: "warning", okLabel: "Delete", cancelLabel: "Cancel" });
    if (!ok) return;
    try {
      await api.deleteSummary(transcriptId);
      onChange(null);
    } catch (e) {
      onError(errText(e));
    }
  }

  const ready = !!status?.running && hasModel(status, ai.model);
  const recommended = RECOMMENDED.find((r) => r.name === ai.model);

  let body: React.ReactNode;
  if (busy) {
    body = (
      <>
        <p className="muted">
          {busy.text
            ? "Writing…"
            : busy.parts
              ? `Reading part ${busy.part} of ${busy.parts}…`
              : "Starting the AI model… (the first summary after a restart takes longer)"}
        </p>
        {busy.text && <Markdown text={busy.text} />}
        <div className="row">
          <button onClick={() => api.cancelSummary()}>Stop</button>
          <span className="muted">Keep this transcript open until it's done.</span>
        </div>
      </>
    );
  } else if (summary) {
    body = (
      <>
        <Markdown text={summary.text} />
        <p className="hint">
          Written by {summary.model} on {new Date(summary.created_at * 1000).toLocaleDateString()}. AI summaries can contain
          mistakes: check important details in the transcript.
        </p>
        <div className="row">
          <button
            onClick={async () => {
              await copyText(summary.text);
              setCopied(true);
              window.setTimeout(() => setCopied(false), 1500);
            }}
          >
            {copied ? "Copied" : "Copy"}
          </button>
          <button onClick={run} disabled={!ready}>
            Summarize again
          </button>
          <button className="danger" onClick={remove}>
            Delete
          </button>
        </div>
      </>
    );
  } else if (!status) {
    body = <p className="muted">Checking for Ollama…</p>;
  } else if (!status.running) {
    body = (
      <div className="setup">
        <p>Summaries are written by a free AI model that runs on this computer, using <strong>Ollama</strong>. Nothing is uploaded.</p>
        <ol>
          <li>
            <button className="link accent" onClick={() => openUrl(OLLAMA_DOWNLOAD)}>
              Download Ollama
            </button>{" "}
            and install it.
          </li>
          <li>Start Ollama (it runs in the background, near the clock).</li>
          <li>
            <button onClick={() => ollama.refresh()} disabled={ollama.checking}>
              {ollama.checking ? "Checking…" : "Check again"}
            </button>
          </li>
        </ol>
      </div>
    );
  } else if (!hasModel(status, ai.model)) {
    body = (
      <div className="setup">
        <p>
          The model <strong>{ai.model}</strong> isn't downloaded yet
          {recommended ? ` (${recommended.size}, one time only)` : ""}.
        </p>
        {pulling ? (
          <div className="row">
            <span>{pullText(pulling)}</span>
            <button onClick={ollama.cancelPull}>Cancel</button>
          </div>
        ) : (
          <div className="row">
            <button className="primary" onClick={() => ollama.pull(ai.model)}>
              Download {ai.model}
            </button>
            {status.models.length > 0 && (
              <select value="" onChange={(e) => e.target.value && onAiChange({ model: e.target.value })} aria-label="Use a downloaded model">
                <option value="">Or use a downloaded model…</option>
                {status.models.map((m) => (
                  <option key={m.name} value={m.name}>
                    {m.name}
                  </option>
                ))}
              </select>
            )}
          </div>
        )}
        <button className="link accent" onClick={onOpenSettings}>
          Choose another model
        </button>
      </div>
    );
  } else {
    body = (
      <div className="setup">
        <p className="muted">Get a short summary, key points, decisions and action items, written on this computer by {ai.model}.</p>
        <label className="inline">
          Language
          <select value={ai.language} onChange={(e) => onAiChange({ language: e.target.value })}>
            {SUMMARY_LANGUAGES.map((l) => (
              <option key={l.code} value={l.code}>
                {l.label}
              </option>
            ))}
          </select>
        </label>
        <button className="primary" onClick={run}>
          ✨ Summarize
        </button>
      </div>
    );
  }

  return (
    <aside className="summary-panel" aria-label="AI summary">
      <header>
        <h2>AI summary</h2>
        <button className="link" onClick={onClose} aria-label="Close summary">
          ✕
        </button>
      </header>
      {body}
    </aside>
  );
}
