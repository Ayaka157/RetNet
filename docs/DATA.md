# DATA — datasets, formats, and hygiene rules

Data artifacts live outside git (`data_cache/` and external training directories are gitignored). This document specifies the dataset schemas, token counts, and hygiene rules for both the current **SWA-RetNet-v2 / Tide** mainline and the legacy **v21** baseline.

Authority: [`../CANONICAL.md`](../CANONICAL.md) · Training protocols: [`TRAINING.md`](TRAINING.md) · Reproduction: [`REPRODUCTION.md`](REPRODUCTION.md).

---

## 1. Current mainline — SWA-RetNet-v2 & Tide (32k Bilingual BPE)

### 1.1 Tokenizer (`tokenizer_32k.json`)

- `32,768`-token bilingual ZH+EN ByteLevel BPE (`2,474,425` bytes, SHA-256 `7e304040fd8e42bdc18d127c6ddd1c72de517ac3f46e307bb6076202b766179a`).
- Reserved single-token special IDs:
  `0:<|pad|>`, `1:<|bos|>`, `2:<|eos|>`, `3:<|im_start|>`, `4:<|im_end|>`, `5:<|system|>`, `6:<|user|>`, `7:<|assistant|>`, `8:<|think|>`, `9:<|/think|>`.

### 1.2 Pretraining corpus (`scripts/retnet_v2/build_pretrain_data.py`)

Contiguous `uint16` binary shards (`train/*.bin` — 77 shards, `7.58B` total clean tokens; `val/*.bin` — 4 disjoint validation shards, `10M` tokens total):

| Pool | Sampling weight | Shards (`train/`) | Source family |
| --- | :---: | :---: | --- |
| `en_edu` | `42%` | 32 (`en_edu_0000..0031.bin`) | English educational web (`FineWeb-Edu` family) |
| `zh_edu` | `24%` | 18 (`zh_edu_0000..0017.bin`) | Chinese educational web (`Chinese-FineWeb-Edu-v2`) |
| `zh_hq` | `20%` | 16 (`zh_hq_0000..0015.bin`) | High-quality Chinese (`BAAI/CCI3-HQ`) |
| `math` | `14%` | 11 (`math_0000..0010.bin`) | Mathematical web & reasoning (`HuggingFaceTB/finemath`) |

`SWA-RetNet-v2-0.5B-Base` consumed `5.453B` unique tokens (`4.719B` @ 2k WSD stable + `0.734B` @ 4k cosine decay) from this `7.58B` pool.

### 1.3 Tide SFT v3 dataset (`scripts/retnet_v2/build_sft_v3.py`)

Packed 4k rows: `train.ids.npy` / `val.ids.npy` (`uint16`, width `4097`), `train.wcode.npy` / `val.wcode.npy` (`uint8`, width `4097`), plus `train.meta.jsonl` / `val.meta.jsonl`, `manifest.json`, and `samples_preview.md`.
Total: **`132,919` train rows** and **`2,612` entity-disjoint val rows** (`97.10M` supervised tokens + `30.80M` strictly masked `code=2` context/filler tokens):

| Pool | `wcode` | Train rows | Supervised tokens | Sources |
| --- | :---: | :---: | :---: | --- |
| `zh_chat` | `1` (`dialogue`) | `50,854` | *(52.09M combined)* | `opencsg/smoltalk-chinese` (16 subsets), `swift/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT`, `short_switch_zh` |
| `en_chat` | `1` (`dialogue`) | `32,715` | *(combined above)* | `HuggingFaceTB/smoltalk` (7 clean subsets, excluding `systemchats-30k`), `short_switch_en` |
| `tide` | `5` (`tide`) | `25,669` | `15.63M` | `liucong/Chinese-DeepSeek-R1-Distill-data-110k-SFT` (`score >= 8`), `Magpie-Align/Magpie-Reasoning-V2-250K-CoT-Deepseek-R1-Llama-70B`, curated Tide persona / commonsense / playful riffing / 5-mode calibration |
| `memory` | `4` (`memory`), fillers `2` | `11,681` | `0.79M` (`30.80M` masked) | 0–3.5k bilingual fact updates, corrections, condition-choice, abstention, roleplay |
| `lm` | `3` (`lm`) | `12,000` | `28.58M` | 1024/2048/4096 continuous pretraining replay |

### 1.4 Mainline data hygiene rules

1. **Strict filler masking (`code=2`):** Every filler assistant turn inside long-context memory trajectories is masked to zero loss, eliminating the short-turn Chinese echo defect seen in SFT v2.
2. **Balanced `<|think|>` audit:** `16,370 / 16,370` train CoT rows and `350 / 350` val CoT rows are verified 100% paired (`8:<|think|>` and `9:<|/think|>`).
3. **Entity-disjoint validation:** Memory update/correction validation rows use strictly disjoint entities from training rows.
4. **Noise & roleplay filtering:** `BAD_NOISE_RE` filters malformed roleplay, age/safety template artifacts, and broken formatting before packing.

---

## 2. Legacy baseline — v21 data packs (20k BPE, `data_cache/`)

Retained for legacy v21 comparison and reproducibility. All active v21 packs use `data_cache/chat_pack_v13/bpe_tokenizer.json` (20,000-token ByteLevel BPE, `int16` token IDs):

| Pack | Format | Size / tokens | Builder | Purpose |
| --- | --- | --- | --- | --- |
| `pretrain_v2` | Flat `int16` shards (`*.npy`) | 56 train shards (**2.811B** tok) + 6 val shards (`5.47M` tok) | `scripts/prepare_pretrain_v2.py` | 62.3% ZH / 37.7% EN pretraining pool (CFE v2, FineWeb-Edu, SkyPile, Cosmopedia, Wiki-ZH, OpenWebMath, Poetry-ZH) |
| `chat_pack_v13` | Packed `[269561, 2049]` `int16` + `wcode` `uint8`; val 833 rows | **552.33M** tokens | `scripts/build_chat_mix_v13.py` | Legacy v21 chat SFT corpus (prompt down-weighted at `0.1`, not zero-masked) |
| `repair_main` / `repair_anneal` | Hardlinks into `pretrain_v2` | `2.307B` (54.1% ZH) / `1.500B` (83.2% ZH) | `scripts/repair/plan_build_data.py --mode mixes` | R1 heal+main and R2 anneal mixes (zero extra bytes via hardlinks) |
| `val_pack` | Packed `[2175, 2049]` `int16` | **4,454,400** tokens | `scripts/repair/plan_build_data.py --mode valpack` | Fixed 5-file held-out criterion (CFE, cosmo, fineweb, math, wiki; SkyPile excluded) |
| `longctx` | Flat streams + 16k packed `longdocs_l1` + `val_docs` (540 holdout docs) | `166.42M` real tokens in L1 (`13,053` rows @ `16,385`) | `scripts/longctx/build_longctx_data.py` | 16k within-document packs (Wikisource ZH/EN + Gutenberg), 2% doc-hash holdout |
| `needle` | Packed 8k/16k `ids` + `wcode` | `2,000` train @ 16k, `800` @ 8k, `200` val @ 16k | `scripts/longctx/build_needle_data.py` | Legacy retrieval pilot packs |

Legacy hygiene notes: `plan_build_data.py --mode audit` verifies EOS id-2 rate (`0.03–0.15%`, measured `0.104%`) and exact `val_pack` dimensions; incompatible legacy packs (`wikitext103_v16k`, `wikitext2`) are excluded by vocabulary checks.
