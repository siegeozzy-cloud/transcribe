import type { Segment } from "./types";
import { nameOf, toBlocks, type Names } from "./edit";

export function clock(sec: number): string {
  const s = Math.floor(sec);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const ss = String(s % 60).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
}

function stamp(sec: number, sep: "," | "."): string {
  const ms = Math.round(sec * 1000);
  const h = String(Math.floor(ms / 3_600_000)).padStart(2, "0");
  const m = String(Math.floor((ms % 3_600_000) / 60_000)).padStart(2, "0");
  const s = String(Math.floor((ms % 60_000) / 1000)).padStart(2, "0");
  const r = String(ms % 1000).padStart(3, "0");
  return `${h}:${m}:${s}${sep}${r}`;
}

const joinText = (segments: Segment[], indices: number[]) =>
  indices.map((i) => segments[i].text).join(" ");

export function toTxt(segments: Segment[], names: Names): string {
  return toBlocks(segments)
    .map((b) => `${nameOf(names, b.speaker)}  ${clock(b.start)}\n${joinText(segments, b.indices)}`)
    .join("\n\n") + "\n";
}

export function toSrt(segments: Segment[], names: Names): string {
  return segments
    .map(
      (s, i) =>
        `${i + 1}\n${stamp(s.start, ",")} --> ${stamp(s.end, ",")}\n${nameOf(names, s.speaker)}: ${s.text}`,
    )
    .join("\n\n") + "\n";
}

export function toVtt(segments: Segment[], names: Names): string {
  const esc = (t: string) => t.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  return (
    "WEBVTT\n\n" +
    segments
      .map((s) => `${stamp(s.start, ".")} --> ${stamp(s.end, ".")}\n<v ${esc(nameOf(names, s.speaker))}>${esc(s.text)}`)
      .join("\n\n") +
    "\n"
  );
}
