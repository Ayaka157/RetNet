# scripts/repair/ — repair_v21 pipeline (tools v2, live)

The pipeline that turned the dead 504 M shell (`retnet_500m_v21_export`, criterion 3.5027) into the
repaired headline (v21.1, criterion 2.4885). Source scripts only; generated outputs live in
`checkpoints/`, `data_cache/` and `logs/` (gitignored).

| Script | Role |
| --- | --- |
| `plan_build_data.py` | build `repair_main` / `repair_anneal` hardlink mixes, `val_pack`, run the EOS/shape audit (`ALL PASS`) |
| `plan_surgery.py` | function-preserving revival of 338 M dead parameters + γ candidates (`revived`, `revived_g1`) |
| `plan_verify.py` | identity check (`max|Δlogits| = 0`) and the 1,920-slab liveness audit |
| `plan_freeze.py` | documented contingency: freeze L18/19 768:1024 gates / mask read-side gradients |
| `plan_eval.py` | the criterion evaluator (5 files, 4,454,400 tokens) + by-position + context metrics |
| `plan_analyze.py`, `common_*.py`, `gla_*`, `verify_*` | analysis helpers, shared probes, optional GLA-S conversion/probe/test scripts |

Canonical status: **live**, part of `scripts/` (tools v2). Reproduced results and gate definitions:
[`../../docs/RESULTS.md`](../../docs/RESULTS.md), [`../../docs/EVAL.md`](../../docs/EVAL.md); the full
plans/reviews are archived in [`../../docs/archive/plans-2026-10/repair_v21/`](../../docs/archive/plans-2026-10/repair_v21/).
