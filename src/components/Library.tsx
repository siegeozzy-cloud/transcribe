import { Fragment, useEffect, useState } from "react";
import type { Hit, Summary } from "../types";
import { api, errText } from "../api";
import { clock } from "../format";

/** Search snippets mark matches with \u0001 … \u0002. */
function Snippet({ text }: { text: string }) {
  const parts = text.split(/(\u0001[^\u0002]*\u0002)/);
  return (
    <>
      {parts.map((p, i) =>
        p.startsWith("\u0001") ? <mark key={i}>{p.slice(1, -1)}</mark> : <Fragment key={i}>{p}</Fragment>,
      )}
    </>
  );
}

function when(sec: number): string {
  const d = new Date(sec * 1000);
  const today = new Date();
  if (d.toDateString() === today.toDateString()) return d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  return d.toLocaleDateString([], { month: "short", day: "numeric", year: d.getFullYear() === today.getFullYear() ? undefined : "numeric" });
}

export function Library({ items, selected, view, busy, busyLabel, onOpen, onNew, onPeople, onSettings }: {
  items: Summary[];
  selected: number | null;
  view: "new" | "job" | "transcript" | "people" | "settings";
  busy: boolean;
  busyLabel?: string;
  onOpen: (id: number, focus?: { segment: number; start: number }) => void;
  onNew: () => void;
  onPeople: () => void;
  onSettings: () => void;
}) {
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<Hit[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  // debounced full-text search; re-run when the library changes
  useEffect(() => {
    const q = query.trim();
    if (!q) {
      setHits(null);
      return;
    }
    let alive = true;
    const t = window.setTimeout(() => {
      api
        .search(q)
        .then((h) => alive && (setHits(h), setError(null)))
        .catch((e) => alive && setError(errText(e)));
    }, 200);
    return () => {
      alive = false;
      window.clearTimeout(t);
    };
  }, [query, items]);

  const groups = new Map<number, { title: string; hits: Hit[] }>();
  for (const h of hits ?? []) {
    const g = groups.get(h.transcript_id) ?? { title: h.title, hits: [] };
    if (h.segment >= 0) g.hits.push(h);
    groups.set(h.transcript_id, g);
  }

  return (
    <aside className="library">
      <div className="library-head">
        <h1>Transcribe</h1>
        <button className={`primary wide ${view === "new" || view === "job" ? "current" : ""}`} onClick={onNew}>
          {busy ? (busyLabel ?? "Transcribing…") : "+ New transcript"}
        </button>
        <input
          type="search"
          placeholder="Search all transcripts"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => e.key === "Escape" && setQuery("")}
          aria-label="Search all transcripts"
        />
      </div>

      <nav className="library-list">
        {error && <p className="muted pad">{error}</p>}
        {hits !== null ? (
          groups.size === 0 ? (
            <p className="muted pad">No results for “{query.trim()}”.</p>
          ) : (
            [...groups].map(([id, g]) => (
              <div key={id} className="hit-group">
                <button className={`item ${selected === id ? "selected" : ""}`} onClick={() => onOpen(id)}>
                  <span className="item-title">{g.title}</span>
                </button>
                {g.hits.map((h) => (
                  <button key={h.segment} className="hit" onClick={() => onOpen(id, { segment: h.segment, start: h.start })}>
                    <span className="muted">{clock(h.start)}</span> <Snippet text={h.snippet} />
                  </button>
                ))}
              </div>
            ))
          )
        ) : items.length === 0 ? (
          <p className="muted pad">Your transcripts will appear here.</p>
        ) : (
          items.map((t) => (
            <button key={t.id} className={`item ${selected === t.id && view === "transcript" ? "selected" : ""}`} onClick={() => onOpen(t.id)} title={t.file}>
              <span className="item-title">{t.title}</span>
              <span className="muted">
                {when(t.created_at)} · {clock(t.duration)} · {t.num_speakers} {t.num_speakers === 1 ? "speaker" : "speakers"}
              </span>
            </button>
          ))
        )}
      </nav>

      <div className="library-foot">
        <button className={`people-link ${view === "people" ? "current" : ""}`} onClick={onPeople}>
          People &amp; voices
        </button>
        <button className={`people-link ${view === "settings" ? "current" : ""}`} onClick={onSettings}>
          Settings
        </button>
      </div>
    </aside>
  );
}
