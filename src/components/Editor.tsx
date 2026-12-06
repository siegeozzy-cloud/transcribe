import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ask, save as saveDialog } from "@tauri-apps/plugin-dialog";
import type { Person, SpeakerLink, Stored, SummaryInfo } from "../types";
import type { AiSettings, Ollama } from "../ollama";
import { SummaryPanel } from "./SummaryPanel";
import { api, errText } from "../api";
import { clock, toSrt, toTxt, toVtt } from "../format";
import {
  assign,
  editText,
  findMatches,
  merge,
  nameOf,
  nextSpeakerId,
  rename,
  speakerIds,
  talkTime,
  wordAt,
  wordTimeline,
  type Doc,
} from "../edit";
import { Menu, type MenuItem } from "./Menu";
import { Player, type PlayerHandle } from "./Player";
import { colorClass, NameInput, TranscriptBody } from "./TranscriptBody";

/** Where to jump when the transcript was opened from a search result. */
export interface Focus {
  segment: number;
  start: number;
  nonce: number;
}

type MenuState = { x: number; y: number; items: MenuItem[] } | null;

const LANGUAGE_NAMES: Record<string, string> = { en: "English", tl: "Tagalog", hi: "Hindi" };
const SAVE_DELAY_MS = 700;

const isTyping = (t: EventTarget | null) => {
  const el = t as HTMLElement | null;
  return !!el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT" || el.isContentEditable);
};

export function Editor({ id, focus, warnings, people, learnVoices, ai, onAiChange, ollama, onOpenSettings, onSaved, onDeleted, onPeopleChanged, onError }: {
  id: number;
  focus: Focus | null;
  warnings: string[];
  people: Person[];
  learnVoices: boolean;
  ai: AiSettings;
  onAiChange: (s: Partial<AiSettings>) => void;
  ollama: Ollama;
  onOpenSettings: () => void;
  /** the title or speaker count may have changed */
  onSaved: () => void;
  onDeleted: () => void;
  onPeopleChanged: () => void;
  onError: (msg: string) => void;
}) {
  const [stored, setStored] = useState<Stored | null>(null);
  const [doc, setDoc] = useState<Doc>({ segments: [], names: {} });
  const [title, setTitle] = useState("");
  const [history, setHistory] = useState<Doc[]>([]);
  const [saveState, setSaveState] = useState<"saved" | "pending" | "saving" | "error">("saved");

  const [menu, setMenu] = useState<MenuState>(null);
  const [renaming, setRenaming] = useState<{ id: number; where: string } | null>(null);
  const [editing, setEditing] = useState<number | null>(null);
  const [learning, setLearning] = useState<number | null>(null);
  const [find, setFind] = useState<{ query: string; cur: number } | null>(null);
  const [summaryOpen, setSummaryOpen] = useState(() => localStorage.getItem("summaryOpen") === "true");
  useEffect(() => localStorage.setItem("summaryOpen", String(summaryOpen)), [summaryOpen]);

  const player = useRef<PlayerHandle>(null);
  const scroller = useRef<HTMLElement>(null);
  const findInput = useRef<HTMLInputElement>(null);

  // ---------- load & autosave ----------

  // Latest values for callbacks that must stay stable (memoised body, unmount flush).
  const docRef = useRef(doc);
  docRef.current = doc;
  const titleRef = useRef(title);
  titleRef.current = title;
  const dirty = useRef(false);
  const timer = useRef<number | undefined>(undefined);

  useEffect(() => {
    let alive = true;
    api
      .get(id)
      .then((t) => {
        if (!alive) return;
        setStored(t);
        setDoc({ segments: t.segments, names: t.names });
        setTitle(t.title);
      })
      .catch((e) => onError(errText(e)));
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id]);

  const flushSave = useCallback(async () => {
    window.clearTimeout(timer.current);
    if (!dirty.current) return;
    dirty.current = false;
    setSaveState("saving");
    const d = docRef.current;
    try {
      await api.save(id, titleRef.current.trim() || "Untitled", d.segments, d.names);
      setSaveState(dirty.current ? "pending" : "saved");
      onSaved();
    } catch (e) {
      dirty.current = true;
      setSaveState("error");
      onError(`Couldn't save your changes: ${errText(e)}`);
    }
  }, [id, onSaved, onError]);

  const flushRef = useRef(flushSave);
  flushRef.current = flushSave;

  const touch = useCallback(() => {
    dirty.current = true;
    setSaveState("pending");
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => flushRef.current(), SAVE_DELAY_MS);
  }, []);

  // Never lose edits when switching transcripts or closing the editor.
  useEffect(() => () => void flushRef.current(), []);

  const historyRef = useRef(history);
  historyRef.current = history;

  /** An undoable edit. */
  const edit = useCallback(
    (next: Doc) => {
      const h = [...historyRef.current.slice(-99), docRef.current];
      historyRef.current = h;
      setHistory(h);
      setDoc(next);
      docRef.current = next;
      touch();
    },
    [touch],
  );

  const undo = useCallback(() => {
    const h = historyRef.current;
    if (!h.length) return;
    const prev = h[h.length - 1];
    historyRef.current = h.slice(0, -1);
    setHistory(historyRef.current);
    setDoc(prev);
    docRef.current = prev;
    touch();
  }, [touch]);

  // ---------- playback highlighting ----------

  const timeline = useMemo(() => wordTimeline(doc.segments), [doc.segments]);
  const timelineRef = useRef(timeline);
  timelineRef.current = timeline;
  const activeEl = useRef<HTMLElement | null>(null);
  const lastTime = useRef(0);
  const userScrolledAt = useRef(0);

  const highlight = useCallback((t: number, follow: boolean) => {
    lastTime.current = t;
    const tl = timelineRef.current;
    const i = wordAt(tl, t);
    // nothing highlighted in long silences after a word
    const el = i >= 0 && t <= tl[i][3] + 1.5 ? document.getElementById(`w-${tl[i][0]}-${tl[i][1]}`) : null;
    if (el === activeEl.current) return;
    activeEl.current?.classList.remove("active");
    el?.classList.add("active");
    activeEl.current = el;
    const box = scroller.current;
    if (follow && el && box && Date.now() - userScrolledAt.current > 4000) {
      const r = el.getBoundingClientRect();
      const b = box.getBoundingClientRect();
      if (r.top < b.top + 40 || r.bottom > b.bottom - 60) el.scrollIntoView({ block: "center", behavior: "smooth" });
    }
  }, []);

  const onTime = useCallback((t: number) => highlight(t, true), [highlight]);

  // the body re-renders after edits: re-apply the highlight to the new elements
  useEffect(() => {
    activeEl.current = null;
    highlight(lastTime.current, false);
  }, [doc, editing, highlight]);

  // ---------- focus from search ----------

  const focused = useRef<number | null>(null);
  useEffect(() => {
    if (!stored || !focus || focused.current === focus.nonce) return;
    focused.current = focus.nonce;
    if (focus.segment >= 0) {
      const el = document.getElementById(`s-${focus.segment}`);
      el?.scrollIntoView({ block: "center" });
      el?.classList.add("flash");
      window.setTimeout(() => el?.classList.remove("flash"), 2000);
      player.current?.seek(focus.start, false);
    }
  }, [stored, focus]);

  // ---------- find in transcript ----------

  const matches = useMemo(() => (find ? findMatches(doc.segments, find.query) : []), [doc.segments, find]);
  const matchSet = useMemo(() => new Set(matches), [matches]);
  const currentMatch = find && matches.length ? matches[Math.min(find.cur, matches.length - 1)] : null;

  useEffect(() => {
    if (currentMatch !== null) document.getElementById(`s-${currentMatch}`)?.scrollIntoView({ block: "center" });
  }, [currentMatch]);

  const stepFind = (delta: number) =>
    setFind((f) => (f && matches.length ? { ...f, cur: (Math.min(f.cur, matches.length - 1) + delta + matches.length) % matches.length } : f));

  // ---------- keyboard ----------

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const mod = e.ctrlKey || e.metaKey;
      if (mod && e.key.toLowerCase() === "f") {
        e.preventDefault();
        setFind((f) => f ?? { query: "", cur: 0 });
        window.setTimeout(() => findInput.current?.select(), 0);
        return;
      }
      if (mod && e.key.toLowerCase() === "s") {
        e.preventDefault();
        flushRef.current();
        return;
      }
      if (isTyping(e.target)) return;
      if (mod && e.key.toLowerCase() === "z" && !e.shiftKey) {
        e.preventDefault();
        undo();
      } else if (e.key === " " && !mod && (e.target as HTMLElement).tagName !== "BUTTON") {
        e.preventDefault();
        player.current?.toggle();
      } else if (e.key === "ArrowLeft" && e.altKey) {
        player.current?.skip(-5);
      } else if (e.key === "ArrowRight" && e.altKey) {
        player.current?.skip(5);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [undo]);

  // ---------- speakers & voices ----------

  const { segments, names } = doc;
  const ids = speakerIds(segments);
  const links = stored?.speakers ?? [];
  const linkOf = (speaker: number): SpeakerLink | undefined =>
    links.find((l) => l.speaker === speaker && l.person_id !== null);

  /** Applies a voice-memory result without touching the user's other edits. */
  const applyVoices = (t: Stored, speaker: number) => {
    setStored((s) => (s ? { ...s, speakers: t.speakers } : t));
    setDoc((d) => {
      const n = { ...d.names };
      if (t.names[speaker] !== undefined) n[speaker] = t.names[speaker];
      else delete n[speaker];
      const next = { ...d, names: n };
      docRef.current = next;
      return next;
    });
    onPeopleChanged();
  };

  async function remember(speaker: number, name: string) {
    setLearning(speaker);
    try {
      await flushSave(); // the voice is measured from the saved transcript
      applyVoices(await api.remember(id, speaker, name), speaker);
    } catch (e) {
      onError(`Couldn't learn this voice: ${errText(e)}`);
    } finally {
      setLearning(null);
    }
  }

  async function forget(speaker: number, keepName?: string) {
    try {
      await flushSave();
      applyVoices(await api.forget(id, speaker), speaker);
      if (keepName) {
        edit(rename(docRef.current, speaker, keepName));
      }
    } catch (e) {
      onError(errText(e));
    }
  }

  async function finishRename(speaker: number, value: string | null) {
    setRenaming(null);
    if (value === null) return;
    const name = value.trim();
    const link = linkOf(speaker);
    const same = name === nameOf(names, speaker);
    // retyping the recognized name confirms it (when learning voices)
    if (same && !(link?.auto && learnVoices)) return;

    // Same name as another speaker here: it's the same person, so offer to merge.
    const twin = name && !same ? ids.find((o) => o !== speaker && nameOf(names, o).toLowerCase() === name.toLowerCase()) : undefined;
    if (twin !== undefined) {
      const ok = await ask(`"${nameOf(names, twin)}" is already a speaker in this transcript. Merge both into one speaker?`, {
        title: "Merge speakers",
        kind: "info",
        okLabel: "Merge",
        cancelLabel: "Keep separate",
      });
      if (ok) {
        edit(merge(docRef.current, speaker, twin));
        return;
      }
    }

    if (!same) edit(rename(docRef.current, speaker, name));
    if (!name) {
      if (link) await forget(speaker);
      return;
    }
    if (learnVoices) await remember(speaker, name);
    else if (link && link.person_name?.toLowerCase() !== name.toLowerCase()) await forget(speaker, name);
  }

  // ---------- menus ----------

  const assignItems = (indices: number[], current: number): MenuItem[] => [
    ...ids
      .filter((o) => o !== current)
      .map((o) => ({
        label: (
          <>
            <span className={`swatch ${colorClass(o)}`} /> {nameOf(names, o)}
          </>
        ),
        onSelect: () => edit(assign(docRef.current, indices, o)),
      })),
    {
      label: "+ New speaker",
      onSelect: () => {
        const n = nextSpeakerId(docRef.current.segments, docRef.current.names);
        edit(assign(docRef.current, indices, n));
        setRenaming({ id: n, where: `block-${indices[0]}` });
      },
    },
  ];

  const voiceItems = (speaker: number): MenuItem[] => {
    const link = linkOf(speaker);
    const label = nameOf(names, speaker);
    if (link?.auto) {
      return [
        { label: `Recognized by voice · ${Math.round((link.score ?? 0) * 100)}% match`, heading: true, divider: true, onSelect: () => {} },
        { label: `✓ Yes, this is ${link.person_name}`, onSelect: () => remember(speaker, link.person_name ?? label) },
        { label: `✕ Not ${link.person_name}`, onSelect: () => forget(speaker) },
      ];
    }
    if (link) {
      return [{ label: `Stop recognizing ${link.person_name}'s voice here`, divider: true, onSelect: () => forget(speaker, label) }];
    }
    if (names[speaker]?.trim()) {
      return [{ label: `Remember ${label}'s voice`, divider: true, onSelect: () => remember(speaker, label) }];
    }
    return [];
  };

  const speakerMenu = useCallback(
    (e: React.MouseEvent, speaker: number, where: string, blockIndices?: number[]) => {
      e.stopPropagation();
      const d = docRef.current;
      const others = speakerIds(d.segments).filter((o) => o !== speaker);
      const items: MenuItem[] = [{ label: `Rename "${nameOf(d.names, speaker)}"…`, onSelect: () => setRenaming({ id: speaker, where }) }];
      items.push(...voiceItems(speaker));
      if (blockIndices) {
        items.push(
          { label: "Play this paragraph", divider: true, onSelect: () => player.current?.seek(d.segments[blockIndices[0]].start) },
          { label: "This paragraph was said by…", heading: true, divider: true, onSelect: () => {} },
          ...assignItems(blockIndices, speaker),
        );
      }
      if (others.length) {
        items.push(
          { label: `Merge "${nameOf(d.names, speaker)}" into…`, heading: true, divider: true, onSelect: () => {} },
          ...others.map((o) => ({
            label: (
              <>
                <span className={`swatch ${colorClass(o)}`} /> {nameOf(d.names, o)}
              </>
            ),
            onSelect: () => edit(merge(docRef.current, speaker, o)),
          })),
        );
      }
      setMenu({ x: e.clientX, y: e.clientY, items });
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [doc, stored, learnVoices],
  );

  const sentenceMenu = useCallback(
    (e: React.MouseEvent, index: number) => {
      const s = docRef.current.segments[index];
      setMenu({
        x: e.clientX,
        y: e.clientY,
        items: [
          { label: `▶ Play from ${clock(s.start)}`, onSelect: () => player.current?.seek(s.start) },
          { label: "Edit text", onSelect: () => setEditing(index) },
          { label: "This sentence was said by…", heading: true, divider: true, onSelect: () => {} },
          ...assignItems([index], s.speaker),
        ],
      });
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [doc, stored],
  );

  const onWord = useCallback((seg: number, word: number) => {
    const w = docRef.current.segments[seg]?.words[word];
    if (!w || window.getSelection()?.toString()) return; // let people select text
    player.current?.seek(w.start);
  }, []);

  const onEditDone = useCallback(
    (index: number, text: string | null) => {
      setEditing(null);
      if (text === null || text.replace(/\s+/g, " ").trim() === docRef.current.segments[index]?.text) return;
      edit(editText(docRef.current, index, text));
    },
    [edit],
  );

  const onRenameDone = useCallback(
    (speaker: number, v: string | null) => void finishRename(speaker, v),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [doc, stored, learnVoices],
  );

  // ---------- toolbar actions ----------

  async function exportAs(kind: "txt" | "srt" | "vtt" | "md") {
    const base = (title.trim() || "transcript").replace(/[\\/:*?"<>|]+/g, "-");
    const name = kind === "md" ? `${base} - summary.md` : `${base}.${kind}`;
    const path = await saveDialog({ defaultPath: name, filters: [{ name: kind.toUpperCase(), extensions: [kind] }] });
    if (!path) return;
    const contents =
      kind === "md" ? `# ${title.trim() || "Summary"}\n\n${stored?.summary?.text ?? ""}\n` : { txt: toTxt, srt: toSrt, vtt: toVtt }[kind](doc.segments, doc.names);
    await api.saveText(path, contents).catch((e) => onError(`Couldn't save the file: ${errText(e)}`));
  }

  async function remove() {
    const ok = await ask(`Delete "${title}"? This can't be undone. The audio file itself is not deleted.`, {
      title: "Delete transcript",
      kind: "warning",
      okLabel: "Delete",
      cancelLabel: "Cancel",
    });
    if (!ok) return;
    window.clearTimeout(timer.current);
    dirty.current = false;
    try {
      await api.remove(id);
      onDeleted();
    } catch (e) {
      onError(errText(e));
    }
  }

  if (!stored) return <div className="loading muted">Loading…</div>;

  const talk = talkTime(segments);
  const totalTalk = [...talk.values()].reduce((a, b) => a + b, 0) || 1;
  const lang = LANGUAGE_NAMES[stored.language] ?? stored.language.toUpperCase();

  return (
    <div className="editor">
      <header className="toolbar">
        <div className="title">
          <input
            className="title-input"
            value={title}
            onChange={(e) => {
              setTitle(e.target.value);
              touch();
            }}
            onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
            maxLength={200}
            aria-label="Title"
          />
          <span className="muted">
            {clock(stored.duration)} · {lang} · {ids.length} {ids.length === 1 ? "speaker" : "speakers"} ·{" "}
            {new Date(stored.created_at * 1000).toLocaleDateString()}
            <span className={`save-state ${saveState}`}>
              {" · "}
              {{ saved: "Saved", pending: "Editing…", saving: "Saving…", error: "Not saved" }[saveState]}
            </span>
          </span>
        </div>
        <div className="actions">
          <button onClick={undo} disabled={!history.length} title="Undo (Ctrl+Z)">
            Undo
          </button>
          <button onClick={() => (setFind((f) => (f ? null : { query: "", cur: 0 })), window.setTimeout(() => findInput.current?.focus(), 0))} title="Find (Ctrl+F)">
            Find
          </button>
          <button className={summaryOpen ? "toggled" : ""} onClick={() => setSummaryOpen((o) => !o)} aria-pressed={summaryOpen} title="AI summary">
            ✨ Summary
          </button>
          <button
            onClick={(e) =>
              setMenu({
                x: e.clientX,
                y: e.clientY + 12,
                items: [
                  { label: "Text (.txt)", onSelect: () => exportAs("txt") },
                  { label: "Subtitles (.srt)", onSelect: () => exportAs("srt") },
                  { label: "Web subtitles (.vtt)", onSelect: () => exportAs("vtt") },
                  { label: "Summary (.md)", onSelect: () => exportAs("md"), disabled: !stored.summary },
                ],
              })
            }
          >
            Export ▾
          </button>
          <button className="danger" onClick={remove} title="Delete transcript">
            Delete
          </button>
        </div>
      </header>

      <Player
        ref={player}
        transcriptId={id}
        duration={stored.duration}
        onTime={onTime}
        onRelinked={() => api.get(id).then((t) => setStored((s) => (s ? { ...s, file: t.file } : t)))}
      />

      <section className="speakers-bar">
        {ids.map((sp) => {
          const link = linkOf(sp);
          return (
            <div key={sp} className="speaker-chip">
              <span className={`swatch ${colorClass(sp)}`} />
              {renaming?.id === sp && renaming.where === "bar" ? (
                <NameInput value={nameOf(names, sp)} onDone={(v) => finishRename(sp, v)} />
              ) : (
                <button className="link" onClick={(e) => speakerMenu(e, sp, "bar")} title="Rename, merge or manage voice">
                  {nameOf(names, sp)}
                </button>
              )}
              {learning === sp ? (
                <span className="pill">Learning voice…</span>
              ) : link?.auto ? (
                <button className="pill auto" onClick={(e) => speakerMenu(e, sp, "bar")} title="Recognized by voice. Click to confirm or correct.">
                  Recognized {Math.round((link.score ?? 0) * 100)}%
                </button>
              ) : link ? (
                <span className="pill known" title="This voice is remembered and will be recognized in new recordings.">
                  Voice known
                </span>
              ) : null}
              <span className="muted">{Math.round(((talk.get(sp) ?? 0) / totalTalk) * 100)}%</span>
            </div>
          );
        })}
        <span className="muted hint-inline">Click a word to play · double-click to edit · right-click for more</span>
      </section>

      {find && (
        <div className="find-bar">
          <input
            ref={findInput}
            autoFocus
            placeholder="Find in transcript"
            value={find.query}
            onChange={(e) => setFind({ query: e.target.value, cur: 0 })}
            onKeyDown={(e) => {
              if (e.key === "Enter") stepFind(e.shiftKey ? -1 : 1);
              if (e.key === "Escape") setFind(null);
            }}
            aria-label="Find in transcript"
          />
          <span className="muted">
            {find.query.trim() ? (matches.length ? `${Math.min(find.cur, matches.length - 1) + 1} of ${matches.length}` : "No matches") : ""}
          </span>
          <button onClick={() => stepFind(-1)} disabled={!matches.length} aria-label="Previous match">
            ↑
          </button>
          <button onClick={() => stepFind(1)} disabled={!matches.length} aria-label="Next match">
            ↓
          </button>
          <button className="link" onClick={() => setFind(null)} aria-label="Close find">
            ✕
          </button>
        </div>
      )}

      <div className="editor-body">
      <section className="transcript" ref={scroller} onWheel={() => (userScrolledAt.current = Date.now())} onTouchMove={() => (userScrolledAt.current = Date.now())}>
        {warnings.map((w) => (
          <div key={w} className="warning">
            {w}
          </div>
        ))}
        {!segments.length && <p className="muted">No speech was found in this recording.</p>}
        <TranscriptBody
          segments={segments}
          names={names}
          links={links}
          matches={matchSet}
          currentMatch={currentMatch}
          editing={editing}
          renaming={renaming?.where.startsWith("block-") ? renaming : null}
          learning={learning}
          onWord={onWord}
          onSentenceMenu={sentenceMenu}
          onSpeakerMenu={speakerMenu}
          onStartEdit={setEditing}
          onEditDone={onEditDone}
          onRenameDone={onRenameDone}
        />
      </section>
      {summaryOpen && (
        <SummaryPanel
          transcriptId={id}
          summary={stored.summary}
          ai={ai}
          ollama={ollama}
          onAiChange={onAiChange}
          onChange={(summary: SummaryInfo | null) => setStored((s) => (s ? { ...s, summary } : s))}
          beforeSummarize={flushSave}
          onOpenSettings={onOpenSettings}
          onError={onError}
          onClose={() => setSummaryOpen(false)}
        />
      )}
      </div>

      <datalist id="people-names">
        {people.map((p) => (
          <option key={p.id} value={p.name} />
        ))}
      </datalist>
      {menu && <Menu {...menu} onClose={() => setMenu(null)} />}
    </div>
  );
}
