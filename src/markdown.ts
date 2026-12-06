// A tiny Markdown subset for AI summaries: headings, bullet/numbered/check lists, paragraphs,
// **bold**, *italic*, `code`. Parsed to data (never HTML), so model output can't inject markup.

export interface Span {
  text: string;
  bold?: boolean;
  italic?: boolean;
  code?: boolean;
}

export interface ListItem {
  spans: Span[];
  /** null = plain bullet */
  checked: boolean | null;
}

export type MdBlock =
  | { type: "heading"; level: number; spans: Span[] }
  | { type: "paragraph"; spans: Span[] }
  | { type: "list"; ordered: boolean; items: ListItem[] };

export function parseInline(s: string): Span[] {
  const out: Span[] = [];
  const re = /(\*\*[^*]+\*\*|__[^_]+__|`[^`]+`|\*[^*\s][^*]*\*|_[^_\s][^_]*_)/g;
  let last = 0;
  for (const m of s.matchAll(re)) {
    const i = m.index ?? 0;
    if (i > last) out.push({ text: s.slice(last, i) });
    const t = m[0];
    if (t.startsWith("**") || t.startsWith("__")) out.push({ text: t.slice(2, -2), bold: true });
    else if (t.startsWith("`")) out.push({ text: t.slice(1, -1), code: true });
    else out.push({ text: t.slice(1, -1), italic: true });
    last = i + t.length;
  }
  if (last < s.length) out.push({ text: s.slice(last) });
  return out;
}

export function parseMarkdown(src: string): MdBlock[] {
  const blocks: MdBlock[] = [];
  let para: string[] = [];
  const flush = () => {
    if (para.length) blocks.push({ type: "paragraph", spans: parseInline(para.join(" ")) });
    para = [];
  };
  for (const raw of src.replace(/\r\n?/g, "\n").split("\n")) {
    const line = raw.trim();
    if (!line) {
      flush();
      continue;
    }
    const h = /^(#{1,6})\s+(.*?)\s*#*$/.exec(line);
    if (h) {
      flush();
      blocks.push({ type: "heading", level: h[1].length, spans: parseInline(h[2]) });
      continue;
    }
    const bullet = /^[-*+•]\s+(.*)$/.exec(line);
    const num = /^\d+[.)]\s+(.*)$/.exec(line);
    if (bullet || num) {
      flush();
      let text = (bullet ?? num)![1];
      let checked: boolean | null = null;
      const cb = /^\[([ xX])\]\s*(.*)$/.exec(text);
      if (cb) {
        checked = cb[1] !== " ";
        text = cb[2];
      }
      const ordered = !!num;
      const prev = blocks[blocks.length - 1];
      const item = { spans: parseInline(text), checked };
      if (prev?.type === "list" && prev.ordered === ordered) prev.items.push(item);
      else blocks.push({ type: "list", ordered, items: [item] });
      continue;
    }
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(line)) {
      flush();
      continue;
    }
    // a wrapped line continues the list item above it
    const prev = blocks[blocks.length - 1];
    if (!para.length && prev?.type === "list" && /^\s{2,}/.test(raw)) {
      const it = prev.items[prev.items.length - 1];
      it.spans.push({ text: " " }, ...parseInline(line));
      continue;
    }
    para.push(line);
  }
  flush();
  return blocks;
}
