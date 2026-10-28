# scripts/longctx/ — long-context + retrieval pipeline (tools v2, live)

The Tier-0 16k pipeline (v21.2) and the retrieval pilot. Source scripts only; generated packs live in
`data_cache/longctx` and `data_cache/needle`, results in `logs/longctx` / `logs/needle` (gitignored).

| Script | Role |
| --- | --- |
| `build_longctx_data.py` | tokenise long documents (Wikimedia/Gutenberg), build within-document L1 rows, holdout `val_docs`, then A1/A2/A3 training mixes (`docs` / `mixes` modes) |
| `calibrate_gamma.py` | offline γ calibration candidates C0–C3 (one/two heads per layer → γ≈0.9999–0.99995), manifest + invariants |
| `longctx_eval.py` | gate suite: 2k criterion, within-document by-position 4/8/16/32k, needle-in-haystack (120/depth, null arm), `Δ_marginal_long`, γ-revert control |
| `chat_val.py` | chat validation loss on `chat_pack_v13` val |
| `build_needle_data.py` | needle-augmented 8k/16k training packs matching the evaluator template |
| `needle_probe.py` | teacher-forced needle probe on a fixed dev slice (`item_acc`, digit accuracy) |

Canonical status: **live**, part of `scripts/` (tools v2). Result: 2k 2.5524, 16k long-tail 2.5942,
needle ≈ chance (T2 partial), pilot negative — [`../../docs/RESULTS.md`](../../docs/RESULTS.md);
plans/reviews archived at
[`../../docs/archive/plans-2026-10/long_context/`](../../docs/archive/plans-2026-10/long_context/).
