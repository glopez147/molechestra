# MANUAL.md -> MANUAL.docx

There is no pandoc or LibreOffice on the development PC: the .docx comes from
`gen_manual.js` (docx-js + marked) and then Word, through COM, fills in the table
of contents and saves. If `MANUAL.md` changes, regenerate the .docx.

```bash
cd tools/manual_docx && npm install          # once (node_modules is not versioned)
node gen_manual.js ../../MANUAL.md ../../MANUAL.docx
```

```powershell
# table of contents + a PDF to check (Word "disconnects" on closing: the files are fine)
& .\word_toc.ps1 -Docx "<absolute path>\MANUAL.docx" -Pdf "<absolute path>\MANUAL.pdf"
```

What it expects from the markdown: a single `#` (title), chapters with `##`, and
numbered sections (`### 7.3`) one level below their chapter. The table of contents
takes Word levels 1-2 (`##` and `###`).
