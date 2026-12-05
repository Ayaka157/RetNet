# LaTeX Sources for Technical Reports (`docs/latex/`)

XeLaTeX sources, figure generators, and PDF check scripts for the bilingual technical reports published in [`../papers/`](../papers/).

## 1. SWA-RetNet-v2 and Tide report (2026-11-29)

| Edition | Wrapper `.tex` | Body `.tex` | Published PDF | Pages |
| --- | --- | --- | --- | :---: |
| English (EN-US) | `en/SWA-RetNet-v2-Tide-Technical-Report-EN.tex` | `reports/tide_v3/en_body.tex` | `../papers/SWA-RetNet-v2-Tide-Technical-Report-EN-US.pdf` | 16 |
| Chinese (ZH-CN) | `zh/SWA-RetNet-v2-Tide-Technical-Report-ZH.tex` | `reports/tide_v3/zh_body.tex` | `../papers/SWA-RetNet-v2-Tide-Technical-Report-ZH-CN.pdf` | 15 |

`makefigs_tide.py` generates four vector PDF figures under `figures/tide_v3/` from logged training/eval metrics (`$RETNET_V2_LOG_DIR` and `logs/retnet_v2/`): `fig-tide-pretrain.pdf`, `fig-tide-sft-v3.pdf`, `fig-tide-context.pdf`, and `fig-tide-o1-scaling.pdf`.

Build with XeLaTeX (run twice per edition so the TOC and cross-references settle):

```powershell
python docs/latex/makefigs_tide.py

cd docs/latex/en
xelatex -interaction=nonstopmode -halt-on-error SWA-RetNet-v2-Tide-Technical-Report-EN.tex
xelatex -interaction=nonstopmode -halt-on-error SWA-RetNet-v2-Tide-Technical-Report-EN.tex

cd ../zh
xelatex -interaction=nonstopmode -halt-on-error SWA-RetNet-v2-Tide-Technical-Report-ZH.tex
xelatex -interaction=nonstopmode -halt-on-error SWA-RetNet-v2-Tide-Technical-Report-ZH.tex
```

Copy the resulting PDFs into `docs/papers/` when publishing an update.

## 2. Legacy v21 Long-Context report (2026-11-13)

| Edition | Wrapper `.tex` | Body `.tex` | Published PDF |
| --- | --- | --- | --- |
| English (EN-US) | `en/RetNet-Long-Context-Technical-Report-EN.tex` | `reports/longctx_v3/en_body.tex` | `../papers/RetNet-Long-Context-Technical-Report-EN-US.pdf` |
| Chinese (ZH-CN) | `zh/RetNet-Long-Context-Technical-Report-ZH.tex` | `reports/longctx_v3/zh_body.tex` | `../papers/RetNet-Long-Context-Technical-Report-ZH-CN.pdf` |

Shared macros and styling live in `preamble-common.tex`. Legacy helper scripts (`makefigs.py`, `mktex.py`, `report.py`, `verify.py`, `langcheck.py`, `pdfbounds.py`, `pdfcheck.py`) remain here for checking PDF margins, logs, and language separation:

```powershell
python docs/latex/report.py
python docs/latex/pdfbounds.py
python docs/latex/langcheck.py
```
