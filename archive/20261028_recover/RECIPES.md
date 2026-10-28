# Reconstruction recipes — datasets skipped from the machine rescue (2026-10-28)

These packs were **not** pulled (size / user chose "models only"). Everything needed to rebuild
them is preserved locally: the builder scripts, the tokenizer, the per-dataset download manifests
with exact URLs + byte sizes, and the expected output metadata/hashes.

## Shared prerequisites

| Item | Where |
|---|---|
| Builder scripts | `archive/20261028_recover/extracted/B/scripts/` (`build_flat_corpus.py`, `build_sft_mix.py`, `build_ctx_mix.py`, `_prep_ext.py`, `_data_supervisor.py`, `build_chat_mix_v13.py`) |
| Tokenizer (BPE, vocab 20 000) | `data_cache/chat_pack_v13/bpe_tokenizer.json` (1,471,319 B, md5 `afcfce861f855cfd41a31dc77b65bf8d`, local copy present) |
| Raw-download manifest (URL + local path + bytes) | `archive/20261028_recover/extracted/C/logs/_dl_manifest_full.tsv` (**62 rows** — every raw file of all four corpora: 26 Ling-Coder parquet + 16 Fineweb-Edu tars + finemath + 12 ChineseWebText parquet, plus READMEs/licence); the shorter `_dl_manifest.tsv` (31 rows) is in `extracted/A/logs/` |
| `prog_zh` download manifest | `archive/20261028_recover/extracted/B/logs/_prog_manifest.tsv` (3 rows) |
| Expected output hashes | `archive/20261028_recover/remote_B_md5.txt` (35 lines: shards of code2 / sft / ctx16k / ctx16k_val) |
| Expected `meta.json` values | quoted below for every pack; also inside `extracted/B/data_cache/*/meta.json` |

Work dir = repo root. `python` = a CUDA-free environment with `numpy`, `pyarrow`, `tqdm` is enough.
Tokenisation is CPU-bound; it was done on a full 208-core instance — a 0.5-core quota box is not practical.
Disk: raw corpora needed ≈ 9 GB (ling_coder 6.26 GB + finemath 0.21 GB + textbook tars 0.28 GB + prog 0.74 GB + chinese_web 1.52 GB) + rebuilt packs ≈ 13 GB.

`build_flat_corpus.py` produces **flat** shards: concatenated token stream, `int16`, default 250 M
tokens/shard, `--add-eos` off (document boundaries are lost). `build_sft_mix.py` produces a **packed**
`train.ids.npy [rows, 2049]` + `train.wcode.npy` (0=pad, 1=reply, 2=prompt, 3=plain).

---

## 1. `hf_pack_code2` — 5,000,000,841 tokens, 21 int16 shards (~10.0 GB) — SKIPPED

Source: HF dataset **`inclusionAI/Ling-Coder-SFT`**, parquet files
`data/train_00000_of_00026.parquet` … `data/train_00025_of_00026.parquet` (26 parquet files,
~244 MB each, last one 146 MB; **6.260 GB total**; `_dl_manifest.tsv` has 27 `ling_coder` rows =
26 parquet + README.md). URL pattern is in `_dl_manifest.tsv` (`ling_coder` rows).

```bash
# download (either curl -C - per manifest row, or:)
python - <<'PY'
from pathlib import Path
import subprocess
root = Path("data/hf/ling_coder"); (root / "data").mkdir(parents=True, exist_ok=True)
base = "https://huggingface.co/datasets/inclusionAI/Ling-Coder-SFT/resolve/main/data/"
for i in range(26):
    fn = f"train_{i:05d}_of_00026.parquet"
    subprocess.check_call(["curl", "-L", "-C", "-", "-o", str(root / "data" / fn), base + fn])
PY

# tokenize
python -u scripts/build_flat_corpus.py \
  --tokenizer data_cache/chat_pack_v13/bpe_tokenizer.json \
  --out data_cache/hf_pack_code2 \
  --parquet 'data/hf/ling_coder/data/*.parquet' \
  --text-field auto --max-tokens 5000000000 --tokens-per-shard 250000000
```

Expected `meta.json`: `records_seen 3501971`, `records_errors 0`, `total_tokens 5000000841`,
`text_fields ["messages","tags","languages"]`, `sep "\n\n"`, `add_eos false`, dtype int16,
shards = 20 × 250,000,000 + 841 tokens, built 2026-10-18 22:22.
MD5 (see full list): `shard_00000 6deca2b0f1b17083f38b9ebe4921d18a`, `shard_00020 9fe5b67bf675bfab96ac37e977bda55b`.

Related: the older `hf_pack_code` (2,500,002,203 tokens, 11 shards, `built_at 2026-10-18 15:34`) uses
the same raw data with `--max-tokens 2500000000` (`_data_supervisor.py` spec `cap=2_500_000_000`).

## 2. `hf_pack_math` — 175,967,567 tokens, 1 shard (352 MB) — dependency of sft / ctx16k

Source: HF dataset **`TiWu-Lab/math-zh`**, only `finemath.parquet` (210,477,717 B) was used
(the dataset's `infimm-webmath…` files were not consumed).

```bash
python -u scripts/build_flat_corpus.py \
  --tokenizer data_cache/chat_pack_v13/bpe_tokenizer.json \
  --out data_cache/hf_pack_math \
  --parquet 'data/hf/math_zh/finemath.parquet' \
  --text-field auto --max-tokens 300000000 --tokens-per-shard 250000000
```

Expected: `total_tokens 175967567`, `records_seen 72315`, errors 0, one shard, built 2026-10-18 20:24.

## 3. `hf_pack_textbook` — 211,145,827 tokens, 1 shard (422 MB) — dependency of sft

Source: HF dataset **`opencsg/Fineweb-Edu-Chinese-V3`**, **16 `*.tar.gz` files (0.284 GB)** plus
README + license (18 manifest rows). Names/sizes in `_dl_manifest.tsv`, e.g. `csdn_article_sft.tar.gz`
121,640,342 B, publisher textbook tars, `高质量文档结构化数据_*` shards.

```bash
# download all tar.gz rows of manifest into data/hf/fineweb_edu_zh_v3/, then:
mkdir -p data/hf/fineweb_edu_zh_v3/_extracted
for t in data/hf/fineweb_edu_zh_v3/*.tar.gz; do tar xzf "$t" -C data/hf/fineweb_edu_zh_v3/_extracted; done

python -u scripts/build_flat_corpus.py \
  --tokenizer data_cache/chat_pack_v13/bpe_tokenizer.json \
  --out data_cache/hf_pack_textbook \
  --jsonl 'data/hf/fineweb_edu_zh_v3/_extracted/**/*.jsonl' 'data/hf/fineweb_edu_zh_v3/_extracted/**/*.json' \
  --text-field auto --skip stats.json --max-tokens 400000000 --tokens-per-shard 250000000
```

Expected: `total_tokens 211145827`, `records_seen 562812`, `records_errors 375208`, text fields
`instruction,input,output,metadata`, built 2026-10-18 15:57.
⚠ The extraction contains ~696,600 files, **2/3 are `stats.json`** — `--skip stats.json` is
mandatory, otherwise the builder's >1 % error-rate guard aborts the run.

## 4. `hf_pack_prog` — 325,107,347 tokens, 2 shards (650 MB) — dependency of ctx16k

Source: HF dataset **`BAAI/IndustryCorpus2_computer_programming_code`**, 3 files (URLs in
`_prog_manifest.tsv`): `chinese/high/rank_00025.parquet` (285,840,630 B),
`chinese/low/rank_00163.parquet` (87,046,491 B), `chinese/middle/rank_00380.parquet` (366,926,258 B).

```bash
python -u scripts/build_flat_corpus.py \
  --tokenizer data_cache/chat_pack_v13/bpe_tokenizer.json \
  --out data_cache/hf_pack_prog \
  --parquet 'data/hf/prog_zh/**/*.parquet' \
  --text-field text --max-tokens 350000000 --tokens-per-shard 250000000
```

Expected: `total_tokens 325107347`, shards 250,000,000 + 75,107,347, `records_seen 338467`,
built 2026-10-18 22:30.
⚠ **`--text-field text` is mandatory**: these parquets carry ~10 numeric metadata columns
(`alnum_ratio`, `perplexity`, `industry_type`, …) which `auto` would concatenate into the corpus.

## 5. `hf_pack_sft` — 300,000 rows × 2049 tok = 614,400,000 tokens, packed (~1.8 GB) — SKIPPED

```bash
python scripts/build_sft_mix.py --out data_cache/hf_pack_sft --rows 300000
```

Defaults (seed 1234): mix by rows `chat 0.40 / code 0.35 / textbook 0.15 / math 0.10`
→ 120,000 / 105,000 / 45,000 / 30,000 rows; row width 2049 (seq_len 2048 + 1).
Inputs: `data_cache/chat_pack_v13` (packed, **wcode preserved**), `data_cache/hf_pack_code2`,
`data_cache/hf_pack_textbook`, `data_cache/hf_pack_math`.
Outputs: `train.ids.npy (300000, 2049) int16` (1,229,400,128 B),
`train.wcode.npy uint8` (614,700,128 B), plus `val.ids.npy` / `val.wcode.npy` that are
**byte-identical copies of `chat_pack_v13`'s val split** (md5 `9f02d69e938fb399d357a4f9db798068` /
`8926e0df0d07be0c41433755c360579d`; verified locally), and `meta.json` with the mix counts.
Expected md5: `train.ids fc3a634b41d715079cb6a3c39e8d7d89`, `train.wcode da560e53e4478d154faeeb9a2b5ec1ce`.

## 6. `hf_pack_ctx16k` — 500,000,000 tokens, 2 flat int16 shards (~1.0 GB) — SKIPPED

```bash
python scripts/build_ctx_mix.py --out data_cache/hf_pack_ctx16k --tokens 500000000
```

Mix (token budget): `code2 60 %` (300 M) + `sft 25 %` (125 M) + `math 10 %` (50 M) + `prog 5 %` (25 M).
Interleaves sources so the mix is uniform; shard flush every 250 M tokens.
Output: `meta.json` (`total_tokens 500000000`, `mode "flat"`, note "v22 16K 上下文扩展用；含 25% 对话…")
+ `shard_00000.npy` / `shard_00001.npy`.
MD5: `shard_00000 6deca2b0f1b17083f38b9ebe4921d18a` (identical to code2 shard 0 — code2 contributes
the first 250 M tokens of this mix), `shard_00001 20c3ee3805c1940a28194e3e6e777a14`.
Notes: flat mode — the code/math/prog sources have **no document boundaries** (their tokenisation ran
with `--add-eos` off); the SFT-derived sentences are repacked with `EOS=2` appended.

Its val pair **was kept** (`downloaded/B/data_cache/ctx16k_val/`): 200 rows × 16,385 tokens,
`val.ids.npy` 6,554,128 B (`c6af53f3bed876b28a504a7c49659420`), `val.wcode.npy` 3,277,128 B
(`c0080d743868105d77610c6ed4cf4cab`). No builder script for it was found in the recovered code
(generated ad-hoc during v22 prep), so the file itself is the recipe.

---

## Extra skipped packs (not required for the six above, kept for completeness)

| Pack | Tokens | Recipe |
|---|---|---|
| `hf_pack_code` | 2,500,002,203 | same as code2, `--max-tokens 2500000000`; 11 shards |
| `hf_pack_chinese_web` | 234,659,117 | `Morton-Li/ChineseWebText2.0-HighQuality` **12 parquet (1.524 GB)**, `--text-field auto --max-tokens 700000000` |
| `hf_pack_math` / `hf_pack_textbook` / `hf_pack_prog` | see above | chain dependencies, included here |

## Reproduce → verify checklist

1. Download raw corpora from the manifests; every row has expected byte size — check before tokenising
   (`_data_supervisor.py` deletes only files *larger* than expected and retries; files *smaller* are
   still downloading).
2. Run the command for each pack in dependency order: `code2`, `math`, `textbook`, `prog` →
   `sft` → `ctx16k`.
3. Compare every rebuilt `meta.json` with the values above (token counts, `records_seen`,
   `text_fields`, `sep`, `add_eos`, shard token counts, `dtype`).
4. Compare shard MD5s against `archive/20261028_recover/remote_B_md5.txt`. Exact byte-for-byte
   reproduction also requires the same tokenizer (md5-check `bpe_tokenizer.json` first), same
   parquet file versions (hence the URL+size manifest entries) and the same builder code
   (`extracted/B/scripts/`, md5-checked from the Oct-18 machine snapshot).
5. Total rebuild cost: ≈ 9 GB download (only the needed files; the raw `math_zh` extra 3 GB of
   `infimm-webmath…` was not used) + ~30–60 min tokenisation on 208 cores (source machines did this
   overnight) + the intermediate packs above.


