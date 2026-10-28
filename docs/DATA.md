# DATA — canonical data packs

`data_cache/` is gitignored: the packs live on disk only and are not part of the repository. This page
is the canonical list — names, formats, token counts, purpose. Authority:
[`../CANONICAL.md`](../CANONICAL.md) §3. Machine-readable inventory: `data_cache/index.json`
(dtype/shape/provenance/live consumers/retention class per dataset) and `data_cache/INDEX.md`.

Tokenizer shared by every pack and by serving: `data_cache/chat_pack_v13/bpe_tokenizer.json`
(ByteLevel BPE, vocab 20,000, 1,471,319 B; its sha256 is recorded in the long-context pack metadata).

## 1. Canonical packs

| Pack | Format | Size / tokens | Built by | Purpose |
| --- | --- | --- | --- | --- |
| `pretrain_v2` | flat int16 shards (`*.npy`) + `manifest.json` | 56 train shards, **2,811,343,623** tokens; 6 val shards (5,470,698 tokens); 5.25 GiB | `scripts/prepare_pretrain_v2.py` (+ shard merge) | pretraining corpus: chinese_fineweb_edu_v2 (20 shards, 1,013.8 M), fineweb_edu (10, 504.8 M), skypile (10, 504.1 M), cosmopedia (8, 403.4 M), wikipedia_zh (4, 203.0 M), open_web_math (3, 151.9 M), poetry_zh (1, 30.4 M); 62.3 % Chinese / 37.7 % English |
| `chat_pack_v13` | packed `train.ids.npy [269561, 2049] int16` + `train.wcode.npy uint8`; val 833 rows | **552,330,489** tokens (reply 358.9 M / prompt 144.5 M / plain 32.8 M) | `scripts/build_chat_mix_v13.py` from `chat_pack_v9` | chat/SFT corpus: v9 stream re-sliced to 2048 + R1/wiki/ruozhiba re-encoded with full `<think>` CoT (reader cap 4000 chars); also the tokenizer source and the wcode definition |
| `repair_main` | 46 hardlinks into `pretrain_v2` (`*.npy`) | **2,307,246,540** tokens, 54.0559 % zh | `scripts/repair/plan_build_data.py --mode mixes` | R1 heal+main training mix: all non-skypile train shards, natural ratio; **no bytes copied** |
| `repair_anneal` | 30 hardlinks into `pretrain_v2` | **1,499,835,100** tokens, 83.1560 % zh | same builder, `--mode mixes` | R2 anneal mix: 25 zh shards + fineweb 0–1 + cosmopedia 0–1 + math 0 (Chinese-heavy) |
| `val_pack` | `val.ids.npy [2175, 2049] int16` + `val.wcode.npy uint8` (all ones) | **4,454,400** evaluated tokens | `plan_build_data.py --mode valpack` | fixed criterion validation: per criterion file (CFE, cosmo, fineweb, math, wiki), sorted-file order, skypile excluded; **the 2k criterion numbers are defined on this** |
| `longctx` | `tokens/` (three flat token streams), `longdocs_l1/` (packed rows + `row_doc.npy` + `doc_index.json`), `val_docs/` | `longdocs_l1`: 13,053 rows @ width 16,385, **166,416,471** real tokens (213,873,405 slots); `tokens/`: wikisource_zh 448.0 M + wikisource_en 261.1 M + gutenberg 1.7 M tokens; `val_docs/`: 540 holdout docs | `scripts/longctx/build_longctx_data.py docs --seq-len 16384` | 16k long-context training data: within-document rows (100 % single-document in L1), 2 % doc-hash holdout split dev/eval; sources Wikimedia (zh/en Wikisource) + Gutenberg only |
| `needle` | `train_16k` (2,000 rows), `train_8k` (800 rows), `val_16k` (200 rows), each `ids/wcode` at seq_len+1 | 16k rows are 16,385 wide | `scripts/longctx/build_needle_data.py` | retrieval pilot: one needle per sequence at depth 0.1/0.5/0.9 with the exact evaluator template; query+5-digit answer at the end; wcode context 2 / needle 1 / query 2 / answer 1 (train-split docs; val uses dev-slice holdout docs) |
| `wikitext103_v16k` | flat int64 | 124,324,096 train + 259,961 val tokens | legacy builder | **incompatible** 16k-vocab English baseline; not usable with the 20k model (kept as a legacy benchmark pack) |
| `wikitext2` | flat int64 | 2,742,124 train + 289,200 val tokens | legacy builder | **incompatible** English baseline; early smoke-test pack |
| `nonhf` | raw corpus tree (2,318 files) | Gutenberg texts, wiki dumps, etc. | downloads | ROOT source material for the long-context packs; not tokenised |

Plus `data_cache/index.json` (inventory), `dataset_survey.json` (dataset survey metadata), `INDEX.md`.

Note on `longctx`: the run also used `mixA1` (A1 long docs) / `mixA2` (mixed replay) / `chat16k` (A3 chat
tail) / `val_16k_flat` (100-row in-run monitor). These are **generated** by
`python scripts/longctx/build_longctx_data.py mixes --seq-len 16384`; they were instance-side during the
run and only the durable packs above were pulled back.

## 2. Data rules that make the numbers valid

1. **Criterion definition is fixed to `val_pack`**: 5 files, 4,454,400 tokens, skypile excluded. The
   evaluator defaults to exactly this; `--all-files` is a diagnostic only (all-6 gives ≈3.5773 for the
   v21.0 baseline, not the criterion).
2. **Holdout is by document hash** for long-context packs (`sha1(text)[:8] % 100 < 2`; then dev/eval
   40/60), so by-position/needle gates are measured on documents the run never saw.
3. **EOS hygiene:** the flat mixes are audited to an EOS id-2 rate of 0.03–0.15 %. The measured rates
   were 0.11211 % (`repair_main`) and 0.11851 % (`repair_anneal`) on the 1,000-row sample, and the exact
   whole-mix rates 0.10389 % / 0.10383 %; `--mode audit` must print `ALL PASS` before a paid run.
4. **Hardlink mixes, not copies:** `repair_main`/`repair_anneal` share inodes with `pretrain_v2`
   (`fsutil hardlink list` verified: one inode, 0 bytes duplicated). Never upload the mixes; rebuild
   them on the training instance.
5. **Tokenizer identity:** all packs are 20k BPE. Packs with a different vocabulary
   (`wikitext103_v16k`, `wikitext2`) are marked incompatible and are excluded from training by
   construction.

## 3. Legacy packs (archived)

The old chat lineage (`chat_pack_v3..v10`, `chat_corpus`, `chat_recovery_mix`, `chat_sft_mix`,
`extra_sft`, `extra_sft2`, `a_grade`, `literature`, `roleplay`, `pretrain_merged`, `_resume_probe`) was
moved to `archive/20261028_reorg/data_legacy/` during the 2026-10-28 reorganisation. They are history:
each was either an ancestor of a kept pack, superseded, or a raw corpus source. The 2026-10-17 inventory
is preserved at
[`docs/archive/notes-2026-10/21b_数据集盘点_20261017.md`](../docs/archive/notes-2026-10/21b_数据集盘点_20261017.md).

## 4. Rebuilding packs that are not kept

Some packs from the old machines were intentionally not pulled (size or user choice): `hf_pack_code2`,
`hf_pack_sft`, `hf_pack_ctx16k` and their chain dependencies. Exact rebuild steps — source URLs,
download manifests, builder commands, expected `meta.json` values and MD5s — are preserved in
[`../archive/20261028_recover/RECIPES.md`](../archive/20261028_recover/RECIPES.md). The recovered
per-dataset `meta.json` files are in `archive/20261028_recover/extracted/`.

## 5. Disk discipline

- Big files only on E:. The canonical packs occupy **≈10 GB** on disk (10.33 GB measured; `repair_main`
  / `repair_anneal` are hardlinks and add no bytes).
- Never edit a pack in place: rebuild into a new directory and update
  `scripts/repair/plan_build_data.py` / the task plan, then archive the old pack.
- Before moving/deleting a pack, check `data_cache/index.json` for its retention class and live
  consumers. `ROOT` corpora (`a_grade`, `chat_corpus`, `nonhf`) are not derivable from the token packs.
