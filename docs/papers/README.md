# Technical Reports (`docs/papers/`)

## 1. SWA-RetNet-v2 (513M) & Tide (SFT v3) — Current Mainline (2026-11-29)

Bilingual, 2026-11-29. Both editions share identical structure, metrics, tables, and four vector PDF figures generated from archived training/evaluation logs (`docs/latex/makefigs_tide.py`).

| Edition | PDF | Pages | LaTeX source |
| --- | --- | :---: | --- |
| English (EN-US) | [SWA-RetNet-v2-Tide-Technical-Report-EN-US.pdf](SWA-RetNet-v2-Tide-Technical-Report-EN-US.pdf) | 16 | `docs/latex/en/SWA-RetNet-v2-Tide-Technical-Report-EN.tex` + `docs/latex/reports/tide_v3/en_body.tex` |
| Chinese (ZH-CN) | [SWA-RetNet-v2-Tide-Technical-Report-ZH-CN.pdf](SWA-RetNet-v2-Tide-Technical-Report-ZH-CN.pdf) | 15 | `docs/latex/zh/SWA-RetNet-v2-Tide-Technical-Report-ZH.tex` + `docs/latex/reports/tide_v3/zh_body.tex` |

Build (XeLaTeX twice from each wrapper directory):

```powershell
python docs/latex/makefigs_tide.py
cd docs/latex/en; xelatex -interaction=nonstopmode -halt-on-error SWA-RetNet-v2-Tide-Technical-Report-EN.tex; xelatex -interaction=nonstopmode -halt-on-error SWA-RetNet-v2-Tide-Technical-Report-EN.tex
cd ../zh;         xelatex -interaction=nonstopmode -halt-on-error SWA-RetNet-v2-Tide-Technical-Report-ZH.tex; xelatex -interaction=nonstopmode -halt-on-error SWA-RetNet-v2-Tide-Technical-Report-ZH.tex
```

**Contents:** Covers the 513,081,852-parameter hybrid architecture (19 Multi-Scale Gated Delta-Retention + 5 Local SWA `W=512` layers, 14.79 MiB constant O(1) decode cache), architecture ablation, 5.45B-token WSD 2k→4k pretraining (`2.6035` val CE, zero decay collapse), root-cause diagnosis of SFT v2 short-turn echo, Tide (SFT v3) 5,600-step multi-objective training (`dialogue 1.7677`, `+0.032` LM drift, 5-mode `<|think|>`), 4k beyond-SWA context utilization, honest head-to-head comparison (`9/14` vs SFT v2 `14/14` vs legacy `v21.3-chat` `4/14`), local RTX 3070 O(1) scaling, serving guardrails, compute profile, and limitations.

---

## 2. RetNet-0.5B Long-Context Technical Report v3 — Legacy v21 Lineage (2026-11-13)

Bilingual, 2026-11-13. Retained as historical evidence for the legacy 504M scalar RetNet (`v21`) lineage.

| Edition | PDF | LaTeX source |
| --- | --- | --- |
| English (EN-US) | [RetNet-Long-Context-Technical-Report-EN-US.pdf](RetNet-Long-Context-Technical-Report-EN-US.pdf) | `docs/latex/en/RetNet-Long-Context-Technical-Report-EN.tex` + `docs/latex/reports/longctx_v3/en_body.tex` |
| Chinese (ZH-CN) | [RetNet-Long-Context-Technical-Report-ZH-CN.pdf](RetNet-Long-Context-Technical-Report-ZH-CN.pdf) | `docs/latex/zh/RetNet-Long-Context-Technical-Report-ZH.tex` + `docs/latex/reports/longctx_v3/zh_body.tex` |

**Contents:** Covers the legacy 8k GLA-S run, the 16k and answer-only arms, a controlled four-arm context probe, and the legacy **v21.3-chat** release.
