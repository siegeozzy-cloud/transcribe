import { forwardRef, useCallback, useEffect, useImperativeHandle, useRef, useState } from "react";
import { convertFileSrc } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { api, baseName, errText } from "../api";
import { clock } from "../format";

export interface PlayerHandle {
  seek: (t: number, play?: boolean) => void;
  toggle: () => void;
  skip: (delta: number) => void;
}

type Status = "loading" | "ready" | "converting" | "missing" | "error";
const SPEEDS = [1, 1.25, 1.5, 1.75, 2, 0.75];

/**
 * Plays the original recording. Formats the webview can't play (Opus, WMA, some video
 * containers) are converted once to a cached WAV. If the file moved, the user can locate it.
 */
export const Player = forwardRef<PlayerHandle, {
  transcriptId: number;
  duration: number;
  onTime: (t: number) => void;
  onRelinked: () => void;
}>(function Player({ transcriptId, duration, onTime, onRelinked }, ref) {
  const audio = useRef<HTMLAudioElement>(null);
  const [src, setSrc] = useState<string | null>(null);
  const [status, setStatus] = useState<Status>("loading");
  const [path, setPath] = useState("");
  const [triedFallback, setTriedFallback] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [speed, setSpeed] = useState(1);
  const [message, setMessage] = useState("");
  const pendingSeek = useRef<number | null>(null);

  const load = useCallback(async () => {
    setStatus("loading");
    setTriedFallback(false);
    setSrc(null);
    try {
      const p = await api.playbackSource(transcriptId);
      setPath(p.path);
      if (!p.exists) {
        setStatus("missing");
        return;
      }
      setSrc(convertFileSrc(p.path));
    } catch (e) {
      setStatus("error");
      setMessage(errText(e));
    }
  }, [transcriptId]);

  useEffect(() => {
    load();
  }, [load]);

  async function fallback() {
    setTriedFallback(true);
    setStatus("converting");
    try {
      setSrc(convertFileSrc(await api.playbackFallback(transcriptId)));
    } catch (e) {
      setStatus("error");
      setMessage(errText(e));
    }
  }

  async function locate() {
    const p = await open({ multiple: false, title: `Locate ${baseName(path)}` });
    if (typeof p !== "string") return;
    try {
      await api.relink(transcriptId, p);
      onRelinked();
      load();
    } catch (e) {
      setMessage(errText(e));
    }
  }

  // Smooth word highlighting while playing (timeupdate only fires ~4x/second).
  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    const tick = () => {
      const t = audio.current?.currentTime ?? 0;
      onTime(t);
      setTime(t);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, onTime]);

  useImperativeHandle(ref, () => ({
    seek(t, play = true) {
      const a = audio.current;
      if (!a || status !== "ready") {
        pendingSeek.current = t;
        return;
      }
      a.currentTime = Math.max(0, t);
      setTime(a.currentTime);
      onTime(a.currentTime);
      if (play) a.play().catch(() => {});
    },
    toggle() {
      const a = audio.current;
      if (!a || status !== "ready") return;
      if (a.paused) a.play().catch(() => {});
      else a.pause();
    },
    skip(delta) {
      const a = audio.current;
      if (!a || status !== "ready") return;
      a.currentTime = Math.max(0, a.currentTime + delta);
      onTime(a.currentTime);
    },
  }), [status, onTime]);

  const total = audio.current?.duration && isFinite(audio.current.duration) ? audio.current.duration : duration;

  if (status === "missing") {
    return (
      <div className="player missing">
        <span>
          Audio file not found: <span className="muted">{path}</span>
        </span>
        <button onClick={locate}>Locate file…</button>
        {message && <span className="muted">{message}</span>}
      </div>
    );
  }

  return (
    <div className="player">
      {src && (
        <audio
          ref={audio}
          src={src}
          preload="metadata"
          onLoadedMetadata={(e) => {
            setStatus("ready");
            e.currentTarget.playbackRate = speed;
            if (pendingSeek.current !== null) {
              e.currentTarget.currentTime = pendingSeek.current;
              onTime(pendingSeek.current);
              setTime(pendingSeek.current);
              pendingSeek.current = null;
            }
          }}
          onError={() => (triedFallback ? (setStatus("error"), setMessage("This file can't be played.")) : fallback())}
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          onEnded={() => setPlaying(false)}
          onTimeUpdate={(e) => !playing && setTime(e.currentTarget.currentTime)}
        />
      )}
      <button className="icon" onClick={() => audio.current && (audio.current.currentTime -= 5)} disabled={status !== "ready"} title="Back 5 s" aria-label="Back 5 seconds">
        ↺5
      </button>
      <button
        className="play"
        onClick={() => (audio.current?.paused ? audio.current.play().catch(() => {}) : audio.current?.pause())}
        disabled={status !== "ready"}
        title="Play / pause (Space)"
        aria-label={playing ? "Pause" : "Play"}
      >
        {playing ? "❚❚" : "▶"}
      </button>
      <button className="icon" onClick={() => audio.current && (audio.current.currentTime += 5)} disabled={status !== "ready"} title="Forward 5 s" aria-label="Forward 5 seconds">
        5↻
      </button>
      <span className="time">{clock(time)}</span>
      <input
        type="range"
        className="seek"
        min={0}
        max={total || 0}
        step={0.1}
        value={Math.min(time, total || 0)}
        disabled={status !== "ready"}
        onChange={(e) => {
          const t = Number(e.target.value);
          if (audio.current) audio.current.currentTime = t;
          setTime(t);
          onTime(t);
        }}
        aria-label="Seek"
      />
      <span className="time muted">{clock(total || 0)}</span>
      <button
        className="speed"
        onClick={() => {
          const next = SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length];
          setSpeed(next);
          if (audio.current) audio.current.playbackRate = next;
        }}
        title="Playback speed"
      >
        {speed}×
      </button>
      {status === "loading" && <span className="muted">Loading audio…</span>}
      {status === "converting" && <span className="muted">Preparing audio for playback…</span>}
      {status === "error" && <span className="muted">{message}</span>}
    </div>
  );
});
