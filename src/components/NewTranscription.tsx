import { LANGUAGES, SPEAKER_OPTIONS, type ModelInfo } from "../types";

export interface Settings {
  model: string;
  language: string;
  numSpeakers: number;
  vocabulary: string;
}

const size = (mb: number) => (mb >= 1000 ? `${(mb / 1000).toFixed(1)} GB` : `${mb} MB`);

export function NewTranscription({ models, settings, onChange, download, onDownload, dragging, onPick }: {
  models: ModelInfo[];
  settings: Settings;
  onChange: (s: Partial<Settings>) => void;
  download: { id: string; pct: number } | null;
  onDownload: () => void;
  dragging: boolean;
  onPick: () => void;
}) {
  const selected = models.find((m) => m.id === settings.model);
  const langHint = LANGUAGES.find((l) => l.code === settings.language)?.hint;
  const ready = !!selected?.downloaded;

  return (
    <div className="new">
      <div
        className={`drop ${dragging ? "over" : ""} ${ready ? "" : "disabled"}`}
        onClick={() => ready && onPick()}
        role="button"
        tabIndex={0}
        aria-disabled={!ready}
        onKeyDown={(e) => ready && (e.key === "Enter" || e.key === " ") && onPick()}
      >
        <p className="big">{ready ? "Drop audio or video files here" : "Download a model to get started"}</p>
        <p>{ready ? "or click to browse · several files are transcribed one after another · mp3, wav, m4a, mp4, mov, mkv…" : "Choose a model below. It's downloaded once and then works offline."}</p>
      </div>

      <div className="settings">
        <div className="field">
          <label htmlFor="model">Model</label>
          <select id="model" value={settings.model} onChange={(e) => onChange({ model: e.target.value })} disabled={!!download}>
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.downloaded ? "✓ " : ""}
                {m.label} · {size(m.size_mb)}
              </option>
            ))}
          </select>
          {selected && <p className="hint">{selected.note}</p>}
          {selected && !selected.downloaded && (
            <button className="primary" onClick={onDownload} disabled={!!download}>
              {download ? `Downloading… ${download.pct}%` : `Download model (${size(selected.size_mb)})`}
            </button>
          )}
        </div>

        <div className="field">
          <label htmlFor="language">Language</label>
          <select id="language" value={settings.language} onChange={(e) => onChange({ language: e.target.value })}>
            {LANGUAGES.map((l) => (
              <option key={l.code} value={l.code}>
                {l.label}
              </option>
            ))}
          </select>
          {langHint && <p className="hint">{langHint}</p>}
        </div>

        <div className="field">
          <label htmlFor="speakers">Speakers</label>
          <select id="speakers" value={settings.numSpeakers} onChange={(e) => onChange({ numSpeakers: Number(e.target.value) })}>
            {SPEAKER_OPTIONS.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
          <p className="hint">If you know how many people talk, choosing it gives the most accurate labels.</p>
        </div>

        <div className="field">
          <label htmlFor="vocab">Names &amp; special words</label>
          <textarea
            id="vocab"
            rows={2}
            placeholder="e.g. Juan, Priya, Makati, Jollibee, standup"
            value={settings.vocabulary}
            onChange={(e) => onChange({ vocabulary: e.target.value })}
          />
          <p className="hint">Optional. Helps spell names and jargon correctly.</p>
        </div>
      </div>
    </div>
  );
}
