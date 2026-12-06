import { useState } from "react";
import { ask } from "@tauri-apps/plugin-dialog";
import type { Person } from "../types";
import { api, errText } from "../api";

function PersonRow({ person, onChanged, onError }: { person: Person; onChanged: () => void; onError: (m: string) => void }) {
  const [editing, setEditing] = useState(false);
  const [name, setName] = useState(person.name);

  async function commit() {
    setEditing(false);
    const n = name.trim();
    if (!n || n === person.name) {
      setName(person.name);
      return;
    }
    try {
      await api.renamePerson(person.id, n);
      onChanged();
    } catch (e) {
      setName(person.name);
      onError(errText(e));
    }
  }

  async function remove() {
    const ok = await ask(
      `Forget ${person.name}'s voice? They won't be recognized in new recordings. Names already in your transcripts stay as they are.`,
      { title: "Forget voice", kind: "warning", okLabel: "Forget", cancelLabel: "Cancel" },
    );
    if (!ok) return;
    try {
      await api.deletePerson(person.id);
      onChanged();
    } catch (e) {
      onError(errText(e));
    }
  }

  return (
    <li className="person">
      <div className="avatar" aria-hidden>
        {person.name.trim().charAt(0).toUpperCase()}
      </div>
      <div className="person-body">
        {editing ? (
          <input
            className="name-input"
            autoFocus
            value={name}
            onChange={(e) => setName(e.target.value)}
            onBlur={commit}
            onKeyDown={(e) => {
              if (e.key === "Enter") e.currentTarget.blur();
              if (e.key === "Escape") (setName(person.name), setEditing(false));
            }}
            maxLength={40}
            aria-label="Name"
          />
        ) : (
          <strong>{person.name}</strong>
        )}
        <span className="muted">
          {person.voiceprints} voice {person.voiceprints === 1 ? "sample" : "samples"} · in {person.transcripts}{" "}
          {person.transcripts === 1 ? "transcript" : "transcripts"}
          {person.voiceprints === 0 && " · won't be recognized until named again"}
        </span>
      </div>
      <button onClick={() => setEditing(true)}>Rename</button>
      <button className="danger" onClick={remove}>
        Forget
      </button>
    </li>
  );
}

export function People({ people, learnVoices, onLearnVoices, onChanged, onError }: {
  people: Person[];
  learnVoices: boolean;
  onLearnVoices: (v: boolean) => void;
  onChanged: () => void;
  onError: (m: string) => void;
}) {
  return (
    <div className="people">
      <h2>People &amp; voices</h2>
      <p className="muted">
        When you name a speaker, Transcribe remembers what their voice sounds like and labels them automatically in new
        recordings. Voice samples are stored only on this computer and never uploaded.
      </p>

      <label className="toggle">
        <input type="checkbox" checked={learnVoices} onChange={(e) => onLearnVoices(e.target.checked)} />
        Learn voices when I name speakers
      </label>

      {people.length === 0 ? (
        <p className="empty">No one yet. Open a transcript and give a speaker a name.</p>
      ) : (
        <ul className="people-list">
          {people.map((p) => (
            <PersonRow key={`${p.id}-${p.name}`} person={p} onChanged={onChanged} onError={onError} />
          ))}
        </ul>
      )}

      <p className="hint">
        Recognition works best with at least 10 seconds of clear speech per person. If someone is labelled wrongly, click
        their name in the transcript and choose “Not …”: that sample is discarded so the mistake isn't repeated.
      </p>
    </div>
  );
}
