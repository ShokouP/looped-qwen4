# arXiv source

This directory holds the arXiv-ready LaTeX source of the report. It is generated from
`../paper.md` by `convert.py` in the research workspace (`report/latex/convert.py`) and
compiles with TeX Live 2025 / Tectonic 0.17 (XeLaTeX or pdfLaTeX; the source is ASCII-only).

## Files

| File | Contents |
|---|---|
| `paper.tex` | Complete ASCII LaTeX source, `article` class, 18 pages |
| `figures/` | The five figures used by `paper.tex` (same PNG files as the HTML build) |
| `arxiv-source.zip` | Upload bundle for arXiv: `paper.tex` + `figures/` (223 kB) |
| `paper-arxiv.pdf` | PDF built from `paper.tex` with Tectonic 0.17 |

## Rebuild

```bash
tectonic paper.tex            # or: pdflatex paper.tex (run twice for references)
```

The HTML build (`../paper.html`, `../paper.pdf`) uses the same Markdown source with a
different stylesheet and is 17 pages; the LaTeX build is 18 pages. Content is the same.

## Notes

- The arXiv version is English-only. The bilingual (English + Chinese) abstract is in the
  HTML/PDF build and in the Markdown source; the LaTeX class would need CJK packages that are
  not guaranteed to compile in the arXiv TeX environment, so the Chinese abstract is omitted.
- Long tokens are broken with `\allowbreak`; code blocks use `listings` with line wrapping.
- Tables and figures are numbered by LaTeX (`Table 1`, `Figure 1`, ...), in the same order as
  the Markdown build.
