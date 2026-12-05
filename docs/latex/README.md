# Technical Reports — LaTeX Sources & Build Guide (`docs/latex/`)

This directory holds the XeLaTeX sources, vector figure generators, and PDF verification utilities for the bilingual technical reports published in [`../papers/`](../papers/).

## 1. Current mainline report — SWA-RetNet-v2 (513M) & Tide (SFT v3) (2026-11-29)

| Edition | Wrapper `.tex` | Body `.tex` | Output PDF | Pages |
| --- | --- | --- | --- | :---: |
| English (EN-US) | `en/SWA-RetNet-v2-Tide-Technical-Report-EN.tex` | `reports/tide_v3/en_body.tex` | `../papers/SWA-RetNet-v2-Tide-Technical-Report-EN-US.pdf` | 16 |
| Chinese (ZH-CN) | `zh/SWA-RetNet-v2-Tide-Technical-Report-ZH.tex` | `reports/tide_v3/zh_body.tex` | `../papers/SWA-RetNet-v2-Tide-Technical-Report-ZH-CN.pdf` | 15 |

### Vector figures (`makefigs_tide.py`)
Matplotlib vector PDF generator reading logged metrics (`$RETNET_V2_LOG_DIR` + `logs/retnet_v2/`) and producing four figures under `figures/tide_v3/`:
- `fig-tide-pretrain.pdf` — 2k WSD stable → 4k cosine decay pretraining loss & domain val CE
- `fig-tide-sft-v3.pdf` — Tide SFT v3 5,600-step multi-objective validation curves
- `fig-tide-context.pdf` — 4k beyond-SWA two-arm `Δ_marginal` context utilization (Base / SFT v2 / Tide)
- `fig-tide-o1-scaling.pdf` — Local RTX 3070 O(1) decode throughput and peak VRAM across 512 / 2k / 4k

### Build commands (XeLaTeX)

```powershell
# 1. Regenerate Tide vector figures
python docs/latex/makefigs_tide.py

# 2. Compile EN-US and ZH-CN editions twice (for TOC & cross-references)
cd docs/latex/en
xelatex -interaction=nonstopmode -halt-on-error SWA-RetNet-v2-Tide-Technical-Report-EN.tex
xelatex -interaction=nonstopmode -halt-on-error SWA-RetNet-v2-Tide-Technical-Report-EN.tex

cd ../zh
xelatex -interaction=nonstopmode -halt-on-error SWA-RetNet-v2-Tide-Technical-Report-ZH.tex
xelatex -interaction=nonstopmode -halt-on-error SWA-RetNet-v2-Tide-Technical-Report-ZH.tex
```

Copy the compiled PDFs from `docs/latex/en/` and `docs/latex/zh/` into `docs/papers/` when updating published reports.

---

## 2. Legacy v21 report — RetNet-0.5B Long-Context v3 (2026-11-13)

| Edition | Wrapper `.tex` | Body `.tex` | Output PDF |
| --- | --- | --- | --- |
| English (EN-US) | `en/RetNet-Long-Context-Technical-Report-EN.tex` | `reports/longctx_v3/en_body.tex` | `../papers/RetNet-Long-Context-Technical-Report-EN-US.pdf` |
| Chinese (ZH-CN) | `zh/RetNet-Long-Context-Technical-Report-ZH.tex` | `reports/longctx_v3/zh_body.tex` | `../papers/RetNet-Long-Context-Technical-Report-ZH-CN.pdf` |

Shared styling lives in `preamble-common.tex`. Legacy 272M/0.5B figure and verification scripts (`makefigs.py`, `mktex.py`, `report.py`, `verify.py`, `langcheck.py`, `pdfbounds.py`, `pdfcheck.py`) remain in this directory for historical reproducibility.

## 3. Quality checks

```powershell
python docs/latex/report.py     # Summarize pages, errors, undefined refs, Overfull hbox/vbox from .log
python docs/latex/pdfbounds.py  # Verify no text or drawing overflows page margins (PyMuPDF)
python docs/latex/langcheck.py  # Audit language separation across EN/ZH PDFs
```
