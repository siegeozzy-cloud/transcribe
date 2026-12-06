import { useEffect, useState } from "react";
import { getVersion } from "@tauri-apps/api/app";
import { openUrl } from "@tauri-apps/plugin-opener";
import { DEFAULT_OLLAMA_URL, gb, hasModel, OLLAMA_DOWNLOAD, pullText, RECOMMENDED, SUMMARY_LANGUAGES, type AiSettings, type Ollama } from "../ollama";
import type { UpdateInfo } from "../types";

export function Settings({ ai, onAiChange, ollama, autoUpdate, onAutoUpdate, onCheckUpdate }: {
  ai: AiSettings;
  onAiChange: (s: Partial<AiSettings>) => void;
  ollama: Ollama;
  autoUpdate: boolean;
  onAutoUpdate: (v: boolean) => void;
  /** resolves to the update found (also shown in the app's banner), or null */
  onCheckUpdate: () => Promise<UpdateInfo | null>;
}) {
  const [version, setVersion] = useState("");
  const [url, setUrl] = useState(ai.url);
  const [custom, setCustom] = useState("");
  const [check, setCheck] = useState<{ state: "idle" | "checking" | "none" | "found" | "error"; text?: string }>({ state: "idle" });
  const { status, pulling } = ollama;

  useEffect(() => {
    getVersion().then(setVersion).catch(() => {});
    ollama.refresh();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const installed = status?.models ?? [];
  const recommendedNames = new Set(RECOMMENDED.map((r) => r.name));
  const others = installed.filter((m) => !recommendedNames.has(m.name));

  async function checkNow() {
    setCheck({ state: "checking" });
    try {
      const u = await onCheckUpdate();
      setCheck(u ? { state: "found", text: `Version ${u.version} is available. Use the banner at the top to install it.` } : { state: "none" });
    } catch (e) {
      setCheck({ state: "error", text: String(e) });
    }
  }

  const modelRow = (name: string, size: string, note: string) => {
    const have = hasModel(status, name);
    const selected = ai.model === name;
    return (
      <li key={name} className={`model-row ${selected ? "selected" : ""}`}>
        <label>
          <input type="radio" name="ai-model" checked={selected} onChange={() => onAiChange({ model: name })} />
          <span>
            <strong>{name}</strong> <span className="muted">· {size}</span>
            <br />
            <span className="muted">{note}</span>
          </span>
        </label>
        {have ? (
          <span className="pill known">Downloaded</span>
        ) : pulling?.model === name ? (
          <span className="row">
            <span className="muted">{pullText(pulling)}</span>
            <button onClick={ollama.cancelPull}>Cancel</button>
          </span>
        ) : (
          <button onClick={() => ollama.pull(name)} disabled={!status?.running || !!pulling}>
            Download
          </button>
        )}
      </li>
    );
  };

  return (
    <div className="settings-view">
      <h2>Settings</h2>

      <section>
        <h3>AI summaries</h3>
        <p className="muted">
          Summaries are written by a free AI model running on this computer through Ollama. Transcripts never leave your
          computer.
        </p>
        <div className="status-line">
          {status === null ? (
            <span className="muted">Checking for Ollama…</span>
          ) : status.running ? (
            <span>
              <span className="dot-ok" /> Ollama {status.version ?? ""} is running
            </span>
          ) : (
            <span>
              <span className="dot-off" /> Ollama isn't running.{" "}
              <button className="link accent" onClick={() => openUrl(OLLAMA_DOWNLOAD)}>
                Download Ollama
              </button>
              , install and start it, then
            </span>
          )}
          <button onClick={() => ollama.refresh()} disabled={ollama.checking}>
            {ollama.checking ? "Checking…" : "Check again"}
          </button>
        </div>

        <h4>Model</h4>
        <ul className="model-list">
          {RECOMMENDED.map((r) => modelRow(r.name, r.size, r.note))}
          {others.map((m) => modelRow(m.name, gb(m.size), "Downloaded in Ollama"))}
          {!recommendedNames.has(ai.model) && !others.some((m) => m.name === ai.model) && modelRow(ai.model, "?", "Custom model")}
        </ul>
        <form
          className="row"
          onSubmit={(e) => {
            e.preventDefault();
            if (custom.trim()) {
              onAiChange({ model: custom.trim() });
              setCustom("");
            }
          }}
        >
          <input value={custom} onChange={(e) => setCustom(e.target.value)} placeholder="Other Ollama model, e.g. llama3.2:3b" aria-label="Other model name" />
          <button type="submit" disabled={!custom.trim()}>
            Use
          </button>
        </form>

        <div className="field-row">
          <label htmlFor="sum-lang">Summary language</label>
          <select id="sum-lang" value={ai.language} onChange={(e) => onAiChange({ language: e.target.value })}>
            {SUMMARY_LANGUAGES.map((l) => (
              <option key={l.code} value={l.code}>
                {l.label}
              </option>
            ))}
          </select>
        </div>
        <div className="field-row">
          <label htmlFor="ollama-url">Ollama address</label>
          <input
            id="ollama-url"
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            onBlur={() => onAiChange({ url: url.trim() || DEFAULT_OLLAMA_URL })}
            onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
          />
        </div>
      </section>

      <section>
        <h3>Updates</h3>
        <div className="row">
          <span>Version {version}</span>
          <button onClick={checkNow} disabled={check.state === "checking"}>
            {check.state === "checking" ? "Checking…" : "Check for updates"}
          </button>
          {check.state === "none" && <span className="muted">You have the latest version.</span>}
          {(check.state === "found" || check.state === "error") && <span className="muted">{check.text}</span>}
        </div>
        <label className="toggle">
          <input type="checkbox" checked={autoUpdate} onChange={(e) => onAutoUpdate(e.target.checked)} />
          Check for updates when the app starts
        </label>
      </section>

      <section>
        <h3>About</h3>
        <p className="muted">
          Transcribe works offline. Your recordings, transcripts and voice samples stay on this computer. The internet is
          used only to download models and updates.
        </p>
        <p className="credits">
          Built with Whisper (MIT, OpenAI) · whisper.cpp (MIT) · sherpa-onnx (Apache-2.0) · pyannote segmentation 3.0
          (MIT) · Silero VAD (MIT) · Tauri (MIT/Apache-2.0) · SQLite (public domain) · Ollama (MIT).
          <br />
          Speaker recognition uses NVIDIA NeMo TitaNet-small, licensed under CC-BY-4.0.
        </p>
      </section>
    </div>
  );
}
