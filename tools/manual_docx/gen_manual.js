// MANUAL.md -> MANUAL.docx (docx-js + marked). Usage: node gen_manual.js MANUAL.md MANUAL.docx
const fs = require("fs");
const { marked } = require("marked");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
  Table, TableRow, TableCell, WidthType, ShadingType, BorderStyle,
  TableOfContents, Footer, PageNumber, LevelFormat, ExternalHyperlink,
  PageBreak,
} = require("docx");

const [, , SRC, DST] = process.argv;
const md = fs.readFileSync(SRC, "utf8");
const tokens = marked.lexer(md);

// A4, 2 cm margins
const PAGE_W = 11906, MARGIN = 1134, CONTENT_W = PAGE_W - 2 * MARGIN;
const FONT = "Calibri", MONO = "Consolas";

function limpio(fmt) { const { titulo, ...r } = fmt; return r; }

function decode(s) {
  return s.replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">").replace(/&amp;/g, "&");
}

// ---- inline text -> TextRun[] ----
function inline(toks, fmt = {}) {
  const out = [];
  for (const t of toks || []) {
    switch (t.type) {
      case "strong": out.push(...inline(t.tokens, { ...fmt, bold: true })); break;
      case "em": out.push(...inline(t.tokens, { ...fmt, italics: true })); break;
      case "del": out.push(...inline(t.tokens, { ...fmt, strike: true })); break;
      case "codespan":
        out.push(new TextRun({ text: decode(t.text), font: MONO,
          size: fmt.titulo ? undefined : 19, bold: fmt.bold, italics: fmt.italics,
          shading: fmt.titulo ? undefined
            : { type: ShadingType.CLEAR, color: "auto", fill: "EEF1F4" } }));
        break;
      case "link": {
        const runs = inline(t.tokens, { ...fmt, color: "1F5F99", underline: {} });
        if (/^https?:/.test(t.href)) out.push(new ExternalHyperlink({ link: t.href, children: runs }));
        else out.push(...runs);   // internal links of the markdown table of contents: plain text
        break;
      }
      case "br": out.push(new TextRun({ text: "", break: 1 })); break;
      case "text":
        if (t.tokens) out.push(...inline(t.tokens, fmt));
        else out.push(new TextRun({ text: decode(t.text), ...limpio(fmt) }));
        break;
      case "escape": out.push(new TextRun({ text: decode(t.text), ...limpio(fmt) })); break;
      case "html": break;
      default:
        if (t.text) out.push(new TextRun({ text: decode(t.text), ...limpio(fmt) }));
    }
  }
  return out;
}

// ---- lists: one numbering instance per ordered list ----
let instancia = 0;
function lista(t, nivel, children) {
  const inst = ++instancia;
  for (const item of t.items) {
    let primero = true;
    for (const sub of item.tokens) {
      if (sub.type === "list") { lista(sub, nivel + 1, children); continue; }
      const runs = sub.type === "text" || sub.type === "paragraph"
        ? inline(sub.tokens || [{ type: "text", text: sub.text }]) : null;
      if (!runs) { bloque(sub, children); continue; }
      children.push(new Paragraph({
        children: runs,
        numbering: primero
          ? { reference: t.ordered ? "numeros" : "vinetas", level: Math.min(nivel, 2), instance: inst }
          : undefined,
        indent: primero ? undefined : { left: 720 * (nivel + 1) },
        spacing: { after: 60 },
      }));
      primero = false;
    }
  }
}

// ---- tables ----
function tabla(t) {
  const ncol = t.header.length;
  const largo = Array(ncol).fill(4);
  const medir = (c, j) => { largo[j] = Math.max(largo[j], Math.min(60, (c.text || "").length)); };
  t.header.forEach(medir);
  t.rows.forEach(r => r.forEach(medir));
  const tot = largo.reduce((a, b) => a + b, 0);
  const anchos = largo.map(l => Math.max(900, Math.round(CONTENT_W * l / tot)));
  const ajuste = CONTENT_W - anchos.reduce((a, b) => a + b, 0);
  anchos[anchos.indexOf(Math.max(...anchos))] += ajuste;
  const borde = { style: BorderStyle.SINGLE, size: 4, color: "B7C3CF" };
  const celda = (c, j, cab) => new TableCell({
    width: { size: anchos[j], type: WidthType.DXA },
    borders: { top: borde, bottom: borde, left: borde, right: borde },
    shading: cab ? { type: ShadingType.CLEAR, color: "auto", fill: "DCE6F0" } : undefined,
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    children: [new Paragraph({ children: inline(c.tokens, cab ? { bold: true } : {}),
      spacing: { after: 0 } })],
  });
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: anchos,
    rows: [new TableRow({ tableHeader: true, children: t.header.map((c, j) => celda(c, j, true)) }),
      ...t.rows.map(r => new TableRow({ children: r.map((c, j) => celda(c, j, false)) }))],
  });
}

const NIVEL = { 1: HeadingLevel.TITLE, 2: HeadingLevel.HEADING_1, 3: HeadingLevel.HEADING_2,
  4: HeadingLevel.HEADING_3, 5: HeadingLevel.HEADING_4 };

function bloque(t, children) {
  switch (t.type) {
    case "heading":
      // in a heading `code` is monospaced but without shading (it shows in the table of contents)
      children.push(new Paragraph({ heading: NIVEL[t.depth] || HeadingLevel.HEADING_4,
        children: inline(t.tokens, { titulo: true }),
        pageBreakBefore: t.depth === 2 && children.length > 3 }));
      break;
    case "paragraph":
      children.push(new Paragraph({ children: inline(t.tokens), spacing: { after: 120 } }));
      break;
    case "list": lista(t, 0, children); break;
    case "table": children.push(tabla(t)); children.push(new Paragraph({ children: [] })); break;
    case "code": {
      const lineas = decode(t.text).split("\n");
      lineas.forEach((l, i) => children.push(new Paragraph({
        children: [new TextRun({ text: l.length ? l : " ", font: MONO, size: 17 })],
        shading: { type: ShadingType.CLEAR, color: "auto", fill: "F3F5F7" },
        spacing: { before: i === 0 ? 80 : 0, after: i === lineas.length - 1 ? 120 : 0, line: 240 },
        indent: { left: 180, right: 180 },
        keepLines: true,
      })));
      break;
    }
    case "blockquote":
      for (const sub of t.tokens) {
        const runs = inline(sub.tokens || [{ type: "text", text: sub.text || "" }], { italics: true });
        children.push(new Paragraph({ children: runs, indent: { left: 400 },
          border: { left: { style: BorderStyle.SINGLE, size: 18, color: "7A9CC6", space: 8 } },
          spacing: { after: 120 } }));
      }
      break;
    case "hr": case "space": case "html": break;
    default:
      if (t.text) children.push(new Paragraph({ children: [new TextRun(decode(t.text))] }));
  }
}

// ---- document ----
const children = [];
let i = 0;
// title page: title + subtitle
if (tokens[i] && tokens[i].type === "heading" && tokens[i].depth === 1) {
  children.push(new Paragraph({ heading: HeadingLevel.TITLE, alignment: AlignmentType.CENTER,
    spacing: { before: 2400 }, children: inline(tokens[i].tokens) }));
  i++;
}
while (i < tokens.length && tokens[i].type !== "heading") {
  if (tokens[i].type === "paragraph")
    children.push(new Paragraph({ alignment: AlignmentType.CENTER, children: inline(tokens[i].tokens),
      spacing: { after: 240 } }));
  i++;
}
// the markdown "## Contents" / "## Indice" is replaced by a real Word table of contents
children.push(new Paragraph({ children: [new PageBreak()] }));
// table-of-contents title WITHOUT a heading style: otherwise the TOC lists itself
// the title follows the manual's own heading: "Contents" (MANUAL.md) or "Índice" (MANUAL_ES.md)
const tocHeading = tokens[i] && tokens[i].type === "heading" && /^(Contents|Índice|Indice)$/.test(tokens[i].text.trim());
const tocTitle = tocHeading ? tokens[i].text.trim() : "Contents";
// the docx title and the footer follow the same language as the manual itself
const manualTitle = /^(Índice|Indice)$/.test(tocTitle) ? "Manual de usuario" : "User manual";
children.push(new Paragraph({ spacing: { after: 200 },
  children: [new TextRun({ text: tocTitle, bold: true, size: 32, color: "1F3B5C" })] }));
children.push(new TableOfContents(tocTitle, { hyperlink: true, headingStyleRange: "1-2" }));
if (tocHeading) {
  i++;
  while (i < tokens.length && tokens[i].type !== "heading") i++;
}
for (; i < tokens.length; i++) bloque(tokens[i], children);

const doc = new Document({
  creator: "molechestra", title: `${manualTitle} — molechestra`,
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { size: 48, bold: true, color: "1F3B5C" } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 32, bold: true, color: "1F3B5C" }, paragraph: { spacing: { before: 240, after: 160 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 27, bold: true, color: "2C5A85" }, paragraph: { spacing: { before: 240, after: 120 }, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 24, bold: true, color: "3D6E99" }, paragraph: { spacing: { before: 180, after: 100 }, outlineLevel: 2 } },
      { id: "Heading4", name: "Heading 4", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 22, bold: true, italics: true }, paragraph: { spacing: { before: 120, after: 80 }, outlineLevel: 3 } },
    ],
  },
  numbering: { config: [
    { reference: "vinetas", levels: [0, 1, 2].map(l => ({ level: l, format: LevelFormat.BULLET,
      text: ["•", "◦", "▪"][l], alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 720 * (l + 1), hanging: 360 } } } })) },
    { reference: "numeros", levels: [0, 1, 2].map(l => ({ level: l, format: LevelFormat.DECIMAL,
      text: `%${l + 1}.`, alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 720 * (l + 1), hanging: 360 } } } })) },
  ] },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: 16838 },
      margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [`molechestra — ${manualTitle} · `, PageNumber.CURRENT], size: 18, color: "777777" })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(DST, b); console.log("written", DST, b.length, "bytes,", children.length, "blocks"); });
