import { expect, test } from "vitest";
import { parseInline, parseMarkdown } from "../markdown";

test("inline formatting", () => {
  expect(parseInline("**Maria**: send *draft* by `Fri`")).toEqual([
    { text: "Maria", bold: true },
    { text: ": send " },
    { text: "draft", italic: true },
    { text: " by " },
    { text: "Fri", code: true },
  ]);
  expect(parseInline("2 * 3 = 6")).toEqual([{ text: "2 * 3 = 6" }]);
});

test("summary structure", () => {
  const md = `## Summary
The team agreed to ship.
It went well.

## Action items
- [ ] **Maria**: update notes
- [x] Lekha: fix bug
  before Friday
1. first
2. second
---
<script>alert(1)</script>`;
  const b = parseMarkdown(md);
  expect(b.map((x) => x.type)).toEqual(["heading", "paragraph", "heading", "list", "list", "paragraph"]);
  expect(b[1]).toEqual({ type: "paragraph", spans: [{ text: "The team agreed to ship. It went well." }] });
  const tasks = b[3];
  if (tasks.type !== "list") throw new Error();
  expect(tasks.items.map((i) => i.checked)).toEqual([false, true]);
  expect(tasks.items[1].spans.map((s) => s.text).join("")).toBe("Lekha: fix bug before Friday");
  expect(b[4].type === "list" && b[4].ordered).toBe(true);
  // HTML stays text
  expect(b[5]).toEqual({ type: "paragraph", spans: [{ text: "<script>alert(1)</script>" }] });
});
