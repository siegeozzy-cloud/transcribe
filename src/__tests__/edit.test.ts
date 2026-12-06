import { expect, test } from "vitest";
import { assign, editText, findMatches, merge, nameOf, nextSpeakerId, rename, retime, speakerIds, talkTime, toBlocks, wordAt, wordTimeline } from "../edit";
import { toSrt, toTxt, toVtt } from "../format";

const seg = (speaker: number, start: number, text: string) => ({ speaker, start, end: start + 1, text, words: [] });
const doc = {
  segments: [seg(0, 0, "Kumusta?"), seg(1, 1, "Okay lang."), seg(1, 2, "Ikaw?"), seg(0, 3, "Mabuti.")],
  names: {} as Record<number, string>,
};

test("blocks group consecutive segments by speaker", () => {
  expect(speakerIds(doc.segments)).toEqual([0, 1]);
  expect(toBlocks(doc.segments).map((b) => b.indices)).toEqual([[0], [1, 2], [3]]);
  expect(nameOf({}, 1)).toBe("Speaker 2");
});

test("rename is immutable and trims", () => {
  const renamed = rename(doc, 1, "  Maria ");
  expect(nameOf(renamed.names, 1)).toBe("Maria");
  expect(doc.names[1]).toBeUndefined();
  expect(nameOf(rename(doc, 1, "   ").names, 1)).toBe("Speaker 2"); // blank -> default
});

test("assigning one sentence to a new speaker splits the paragraph", () => {
  const id = nextSpeakerId(doc.segments, doc.names);
  expect(id).toBe(2);
  const split = assign(doc, [2], id);
  expect(toBlocks(split.segments).map((b) => b.speaker)).toEqual([0, 1, 2, 0]);
});

test("merge moves everything and drops the old name", () => {
  const merged = merge(rename(doc, 1, "Maria"), 1, 0);
  expect(toBlocks(merged.segments)).toHaveLength(1);
  expect(merged.names[1]).toBeUndefined();
  expect(talkTime(merged.segments).get(0)).toBe(4);
});

test("exports use speaker names; VTT is escaped", () => {
  const named = rename(doc, 0, "Juan <host>");
  expect(toTxt(named.segments, named.names)).toMatch(/^Juan <host> {2}0:00\nKumusta\?\n\nSpeaker 2 {2}0:01\nOkay lang\. Ikaw\?/);
  expect(toSrt(named.segments, named.names)).toMatch(/^1\n00:00:00,000 --> 00:00:01,000\nJuan <host>: Kumusta\?/);
  expect(toVtt(named.segments, named.names)).toContain("<v Juan &lt;host&gt;>Kumusta?");
});

const timed = {
  speaker: 0, start: 10, end: 12, text: "Kumusta ka?",
  words: [{ start: 10, end: 11, text: " Kumusta" }, { start: 11, end: 12, text: " ka?" }],
};

test("editing text keeps timings for typo fixes, spreads them otherwise", () => {
  expect(retime(timed, "Kamusta ka?").map((w) => [w.start, w.text])).toEqual([[10, " Kamusta"], [11, " ka?"]]);
  const spread = retime(timed, "ab cd");
  expect(spread.map((w) => [w.start, w.end])).toEqual([[10, 11], [11, 12]]);
  const d = editText({ segments: [timed, timed], names: {} }, 0, "  Hello   there ");
  expect(d.segments[0].text).toBe("Hello there");
  expect(editText({ segments: [timed, timed], names: {} }, 0, "  ").segments).toHaveLength(1);
});

test("playback finds the current word", () => {
  const tl = wordTimeline([timed, { ...timed, start: 0, end: 2, words: [{ start: 0, end: 2, text: " Uy" }] }]);
  expect(tl.map((w) => w[2])).toEqual([0, 10, 11]);
  expect(wordAt(tl, -1)).toBe(-1);
  expect(tl[wordAt(tl, 10.5)].slice(0, 2)).toEqual([0, 0]);
  expect(tl[wordAt(tl, 99)].slice(0, 2)).toEqual([0, 1]);
});

test("find ignores case and accents", () => {
  const segs = [{ ...timed, text: "Mañana na lang" }, { ...timed, text: "Okay" }];
  expect(findMatches(segs, "MANANA")).toEqual([0]);
  expect(findMatches(segs, " ")).toEqual([]);
});
