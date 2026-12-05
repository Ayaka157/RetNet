# Data

Tokenized datasets are gitignored and live on disk only. This page documents the 32k BPE corpora used by SWA-RetNet-v2 and Tide, followed by the legacy 20k BPE packs kept for v21 comparison.

## 1. SWA-RetNet-v2 & Tide (32k bilingual BPE)

### Tokenizer (`tokenizer_32k.json`)
A `32,768`-token ZH+EN ByteLevel BPE (`2,474,425` bytes, SHA-256 `7e304040fd8e42bdc18d127c6ddd1c72de517ac3f46e307bb6076202b766179a`) with 10 reserved special tokens: `0:<|pad|>`, `1:<|bos|>`, `2:<|eos|>`, `3:<|im_start|>`, `4:<|im_end|>`, `5:<|system|>`, `6:<|user|>`, `7:<|assistant|>`, `8:<|think|>`, `9:<|/think|>`.

### Pretraining shards (`scripts/retnet_v2/build_pretrain_data.py`)
Contiguous `uint16` `.bin` files: 77 training shards (`7.58B` clean tokens) plus 4 disjoint validation shards (`val/*.bin`, `10M` tokens). `SWA-RetNet-v2-0.5B-Base` trained on `5.453B` unique tokens from this pool (`4.719B` at 2k + `0.734B` at 4k).

| Pool | Mix weight | Train shards | Source family |
| --- | :---: | :---: | --- |
| `en_edu` | `42%` | 32 (`en_edu_0000..0031.bin`) | FineWeb-Edu family |
| `zh_edu` | `24%` | 18 (`zh_edu_0000..0017.bin`) | Chinese-FineWeb-Edu-v2 |
| `zh_hq` | `20%` | 16 (`zh_hq_0000..0015.bin`) | `BAAI/CCI3-HQ` |
| `math` | `14%` | 11 (`math_0000..0010.bin`) | `HuggingFaceTB/finemath` |

### Tide SFT v3 dataset (`scripts/retnet_v2/build_sft_v3.py`)
Packed 4k sequences stored in `train/val.{ids.npy, wcode.npy, meta.jsonl}` (`uint16` IDs and `uint8` weight codes, width `4097`), alongside `manifest.json` and `samples_preview.md`.

The full build produces **`132,919` training rows** and **`2,612` entity-disjoint validation rows** (`97.10M` supervised tokens + `30.80M` zero-loss masked `code=2` context and filler tokens):

| Pool | `wcode` | Train rows | Supervised tok | Sources |
| --- | :---: | :---: | :---: | --- |
| `zh_chat` | `1` (`dialogue`) | `50,854` | *(52.09M w/ en)* | `opencsg/smoltalk-chinese` (16 subsets), `swift/Chinese-Qwen3-235B-2507-Distill-data-110k-SFT`, `short_switch_zh` |
| `en_chat` | `1` (`dialogue`) | `32,715` | *(above)* | `HuggingFaceTB/smoltalk` (7 clean subsets; `systemchats-30k` dropped), `short_switch_en` |
| `tide` | `5` (`tide`) | `25,669` | `15.63M` | `liucong/Chinese-DeepSeek-R1-Distill-data-110k-SFT` (`score >= 8`), `Magpie-Reasoning-V2-250K-CoT-Deepseek-R1-Llama-70B`, curated Tide persona / commonsense / playful riffing / 5-mode calibration |
| `memory` | `4` (fillers `2`) | `11,681` | `0.79M` (`30.80M` masked) | 0–3.5k bilingual fact updates, corrections, condition-choice, abstention, roleplay |
| `lm` | `3` (`lm`) | `12,000` | `28.58M` | 1024/2048/4096 continuous pretraining replay |

Why the builder is picky about masking and filtering: in SFT v2, synthetic filler turns inside long-context memory trajectories were recycled and supervised, which taught the model to parrot those fillers in short chats. SFT v3 sets every filler assistant turn to `wcode=2` (zero loss), strips malformed roleplay/age-boilerplate rows with `BAD_NOISE_RE`, keeps memory validation entities disjoint from training entities, and verifies that all `16,370` train and `350` val CoT rows have balanced `<|think|>` / `<|/think|>` pairs.

## 2. Legacy v21 data packs (`data_cache/`, 20k BPE)

All active v21 packs share `data_cache/chat_pack_v13/bpe_tokenizer.json` (20,000-token ByteLevel BPE, `int16`):

| Pack | Format | Size | Builder | Purpose |
| --- | --- | --- | --- | --- |
| `pretrain_v2` | Flat `int16` `.npy` | 56 train (`2.811B` tok) + 6 val (`5.47M`) | `scripts/prepare_pretrain_v2.py` | 62.3% ZH / 37.7% EN v21 pretraining pool |
| `chat_pack_v13` | Packed `[269561, 2049]` + `wcode` | `552.33M` tok (val 833 rows) | `scripts/build_chat_mix_v13.py` | Legacy v21 chat SFT (`wcode=2` weighted `0.1`) |
| `repair_main` / `repair_anneal` | Hardlinks into `pretrain_v2` | `2.307B` / `1.500B` tok | `scripts/repair/plan_build_data.py --mode mixes` | R1 and R2 mixes (zero duplicated bytes) |
| `val_pack` | Packed `[2175, 2049]` | `4,454,400` tok | `plan_build_data.py --mode valpack` | Fixed 5-file v21 criterion (SkyPile excluded) |
| `longctx` | Flat streams + 16k packed L1 | `166.42M` real tok (`13,053` rows) | `scripts/longctx/build_longctx_data.py` | 16k within-document packs (Wikisource + Gutenberg, 2% doc-hash holdout) |
| `needle` | Packed 8k / 16k | `2,000` @ 16k, `800` @ 8k, `200` val | `scripts/longctx/build_needle_data.py` | Legacy retrieval pilot |

`plan_build_data.py --mode audit` checks EOS id-2 rate (`0.03–0.15%`, measured `0.104%`) and exact `val_pack` dimensions. Early English packs (`wikitext103_v16k`, `wikitext2`) use incompatible vocabularies and are excluded from training.
