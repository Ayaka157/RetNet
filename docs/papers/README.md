# RetNet-0.5B long-context technical report v3

Bilingual, 2026-11-13. Both editions share the same body structure, evidence and numbers.

| Edition | PDF | LaTeX source |
|---|---|---|
| English (EN-US) | [RetNet-Long-Context-Technical-Report-EN-US.pdf](RetNet-Long-Context-Technical-Report-EN-US.pdf) | `docs/latex/en/RetNet-Long-Context-Technical-Report-EN.tex` + `docs/latex/reports/longctx_v3/en_body.tex` |
| Chinese (ZH-CN) | [RetNet-Long-Context-Technical-Report-ZH-CN.pdf](RetNet-Long-Context-Technical-Report-ZH-CN.pdf) | `docs/latex/zh/RetNet-Long-Context-Technical-Report-ZH.tex` + `docs/latex/reports/longctx_v3/zh_body.tex` |

Build (from each wrapper directory, XeLaTeX twice):

```powershell
xelatex -interaction=nonstopmode -halt-on-error RetNet-Long-Context-Technical-Report-EN.tex
xelatex -interaction=nonstopmode -halt-on-error RetNet-Long-Context-Technical-Report-EN.tex
```

The Chinese wrapper is built the same way with `RetNet-Long-Context-Technical-Report-ZH.tex`.

## Contents

The report covers the executed 8k GLA-S run, the corrected interpretation of the 16k and
answer-only arms, a controlled four-arm context probe, the 23.4 CNY remaining-budget arithmetic,
and the newest released success model, **v21.3-chat**. The 8k checkpoint is labelled a
long-document adaptation artifact, not an effective-8k release.
