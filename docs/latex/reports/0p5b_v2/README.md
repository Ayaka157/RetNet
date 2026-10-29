# RetNet-0.5B technical report — 2026-10-29 edition (bilingual shared source)

The current 0.5B report is authored as **one bilingual body**
(`body.tex`, heavy use of `\tr{<Chinese>}{<English>}`) and two thin wrappers:

| Edition | Wrapper | Output |
|---|---|---|
| Chinese | `docs/latex/zh/RetNet-0.5B-技术报告.tex` | `docs/latex/zh/RetNet-0.5B-技术报告.pdf` (16 pages) |
| English | `docs/latex/en/RetNet-0.5B-Technical-Report.tex` | `docs/latex/en/RetNet-0.5B-Technical-Report.pdf` (17 pages) |

Build (XeLaTeX twice per edition, from each wrapper's directory; figures are found at
`../../../figures/`):

```powershell
$env:PATH = "C:\Program Files\MiKTeX\miktex\bin\x64;$env:PATH"
cd docs/latex/zh; xelatex -interaction=nonstopmode "RetNet-0.5B-技术报告.tex"; xelatex -interaction=nonstopmode "RetNet-0.5B-技术报告.tex"
cd ../en;        xelatex -interaction=nonstopmode "RetNet-0.5B-Technical-Report.tex"; xelatex -interaction=nonstopmode "RetNet-0.5B-Technical-Report.tex"
```

The wrapper defines `\tr` to select one language *before* `body.tex` is read, so structure, tables
and figures are written once. This edition supersedes the 2026-10-13 report; the old
`mktex.py` 0p5b configuration and `reports/0p5b/en_supplement.tex` are kept only as legacy for
the 272M pipeline and are no longer used to build the 0.5B report.
