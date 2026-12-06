import { memo, useState } from "react";
import type { Segment, SpeakerLink } from "../types";
import { clock } from "../format";
import { nameOf, toBlocks, type Names } from "../edit";

export const colorClass = (id: number) => `s${id % 8}`;

/** Click-to-edit speaker name, with known people offered as suggestions. */
export function NameInput({ value, onDone }: { value: string; onDone: (v: string | null) => void }) {
  const [v, setV] = useState(value);
  return (
    <input
      className="name-input"
      autoFocus
      list="people-names"
      value={v}
      onFocus={(e) => e.currentTarget.select()}
      onChange={(e) => setV(e.target.value)}
      onBlur={() => onDone(v)}
      onKeyDown={(e) => {
        if (e.key === "Enter") e.currentTarget.blur();
        if (e.key === "Escape") onDone(null);
      }}
      maxLength={40}
      aria-label="Speaker name"
    />
  );
}

function SentenceEditor({ text, onDone }: { text: string; onDone: (v: string | null) => void }) {
  const [v, setV] = useState(text);
  return (
    <textarea
      className="sentence-edit"
      autoFocus
      value={v}
      rows={Math.max(1, Math.ceil(v.length / 80))}
      onChange={(e) => setV(e.target.value)}
      onBlur={() => onDone(v)}
      onKeyDown={(e) => {
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          e.currentTarget.blur();
        }
        if (e.key === "Escape") onDone(null);
      }}
      aria-label="Edit sentence"
    />
  );
}

export interface BodyProps {
  segments: Segment[];
  names: Names;
  links: SpeakerLink[];
  matches: Set<number>;
  currentMatch: number | null;
  editing: number | null;
  renaming: { id: number; where: string } | null;
  learning: number | null;
  onWord: (seg: number, word: number) => void;
  onSentenceMenu: (e: React.MouseEvent, index: number) => void;
  onSpeakerMenu: (e: React.MouseEvent, speaker: number, where: string, indices: number[]) => void;
  onStartEdit: (index: number) => void;
  onEditDone: (index: number, text: string | null) => void;
  onRenameDone: (speaker: number, value: string | null) => void;
}

/**
 * The transcript itself. Memoised: playback position updates never re-render it (the current
 * word is highlighted by toggling a CSS class directly, see Editor).
 */
export const TranscriptBody = memo(function TranscriptBody(p: BodyProps) {
  const blocks = toBlocks(p.segments);
  return (
    <>
      {blocks.map((b) => {
        const where = `block-${b.indices[0]}`;
        const link = p.links.find((l) => l.speaker === b.speaker && l.person_id !== null);
        return (
          <article key={where} className="block">
            <div className="who">
              {p.renaming?.id === b.speaker && p.renaming.where === where ? (
                <NameInput value={nameOf(p.names, b.speaker)} onDone={(v) => p.onRenameDone(b.speaker, v)} />
              ) : (
                <button
                  className={`speaker ${colorClass(b.speaker)} ${link?.auto ? "auto" : ""}`}
                  onClick={(e) => p.onSpeakerMenu(e, b.speaker, where, b.indices)}
                  title={link?.auto ? `Recognized by voice (${Math.round((link.score ?? 0) * 100)}% match). Click to confirm or correct.` : "Rename, reassign or merge"}
                >
                  {nameOf(p.names, b.speaker)}
                  {link?.auto && <span className="badge">?</span>}
                  {p.learning === b.speaker && <span className="spinner" aria-label="Learning voice" />}
                </button>
              )}
              <span className="muted">{clock(b.start)}</span>
            </div>
            <p>
              {b.indices.map((i) => {
                const s = p.segments[i];
                const cls = ["sentence", p.matches.has(i) ? "found" : "", p.currentMatch === i ? "current" : ""].join(" ");
                if (p.editing === i) {
                  return <SentenceEditor key={i} text={s.text} onDone={(v) => p.onEditDone(i, v)} />;
                }
                return (
                  <span
                    key={i}
                    id={`s-${i}`}
                    className={cls}
                    onContextMenu={(e) => {
                      e.preventDefault();
                      p.onSentenceMenu(e, i);
                    }}
                    onDoubleClick={() => p.onStartEdit(i)}
                  >
                    {s.words.length
                      ? s.words.map((w, wi) => (
                          <span key={wi} id={`w-${i}-${wi}`} className="word" onClick={() => p.onWord(i, wi)}>
                            {w.text}
                          </span>
                        ))
                      : s.text}{" "}
                  </span>
                );
              })}
            </p>
          </article>
        );
      })}
    </>
  );
});
