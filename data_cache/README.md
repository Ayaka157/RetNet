# data_cache/ — local data artefacts (gitignored)

Tokenized datasets and validation packs live on disk only (gitignored).

- **Current mainline (SWA-RetNet-v2 / Tide, 32k bilingual BPE):** built with `scripts/retnet_v2/build_pretrain_data.py` (`7.58B` `uint16` `.bin` pretrain shards + `10M` disjoint `val/*.bin`) and `scripts/retnet_v2/build_sft_v3.py` (`132,919` train / `2,612` entity-disjoint val 4k packed `.npy` rows with strict `code=2` filler masking).
- **Legacy v21 baseline (20k BPE):** `pretrain_v2`, `chat_pack_v13` (tokenizer source `bpe_tokenizer.json`), hardlink mixes `repair_main` / `repair_anneal`, `val_pack` (4,454,400-token 5-file criterion), `longctx`, and `needle`.

Full schemas, token counts, and hygiene rules: [`../docs/DATA.md`](../docs/DATA.md) and [`../docs/REPRODUCTION.md`](../docs/REPRODUCTION.md).
