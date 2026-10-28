# data_cache/ — canonical data packs (live artefacts, gitignored)

On-disk token packs; not in git. Canonical set (one version per pack): `chat_pack_v13`, `pretrain_v2`,
`repair_main`, `repair_anneal`, `longctx`, `needle`, `val_pack`, `wikitext103_v16k`, `wikitext2`,
`nonhf`, plus the inventory files `index.json`, `dataset_survey.json`, `INDEX.md`. Shapes, token counts
and purposes are documented in [`../docs/DATA.md`](../docs/DATA.md); `index.json` records per-dataset
dtype/shape/provenance/live-consumers/retention-class.

- `chat_pack_v13` is the tokenizer source (`bpe_tokenizer.json`, 20k BPE) used by every pack and by serving.
- `repair_main` / `repair_anneal` are **hardlink farms** of `pretrain_v2` — never upload/copy them;
  rebuild on the training instance (`scripts/repair/plan_build_data.py --mode mixes`).
- `val_pack` fixes the 5-file criterion (4,454,400 tokens) — do not replace it without a plan round.
- `longctx/` keeps the durable long-document token streams, L1 rows and holdout docs; the A1/A2/A3 mixes
  and `val_16k_flat` are rebuilt with `scripts/longctx/build_longctx_data.py mixes`.
- Legacy packs (`a_grade`, `chat_corpus`, `chat_pack_v3..v10`, `pretrain_merged`, `roleplay`, …) are in
  `../archive/20261028_reorg/data_legacy/`. Rebuild recipes for packs that were not pulled:
  `../archive/20261028_recover/RECIPES.md`.

Rebuild/data rules: [`../docs/TRAINING.md`](../docs/TRAINING.md), [`../RUNBOOK.md`](../RUNBOOK.md) §2.
