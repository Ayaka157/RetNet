"""High-speed cloud Gate 1 pipeline for RetNet-v2 (500M SWA-RetNet) via ModelScope direct CDN:
1. Train a clean 32,768 bilingual ZH+EN ByteLevel BPE tokenizer on ~120MB balanced text.
2. Concurrently download parquet/jsonl files from modelscope.cn into /dev/shm (RAM disk),
   tokenize in parallel across 64 CPU workers into uint16 .bin shards, and immediately delete raw files.
3. Build strictly disjoint held-out validation packs per domain (EN / ZH_Edu / ZH_HQ / Math)
   and emit a verified SHA256 + decoded spot-check manifest.

Target clean mix (~9.6B train tokens, ~19.2 GB uint16 on disk):
  - 42% (~4.0B) EN Edu:     HuggingFaceFW/fineweb-edu (sample/10BT/000..013)
  - 24% (~2.3B) ZH Edu:     opencsg/Fineweb-Edu-Chinese-V2.1 (4_5/000000..009744)
  - 20% (~1.9B) ZH HQ:      BAAI/CCI3-HQ (data/part_000000..000671.jsonl)
  - 14% (~1.4B) Math/Logic: HuggingFaceTB/finemath (finemath-4plus/train-00000..00063-of-00064)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = [
    "<|pad|>",       # 0
    "<|bos|>",       # 1
    "<|eos|>",       # 2
    "<|im_start|>",  # 3
    "<|im_end|>",    # 4
    "<|system|>",    # 5
    "<|user|>",      # 6
    "<|assistant|>", # 7
    "<|think|>",     # 8
    "<|/think|>",    # 9
    "<|reserved_0|>",
    "<|reserved_1|>",
    "<|reserved_2|>",
    "<|reserved_3|>",
    "<|reserved_4|>",
    "<|reserved_5|>",
]
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
VOCAB_SIZE = 32768

_WORKER_TOK: Tokenizer | None = None


def _init_worker(tok_path: str) -> None:
    global _WORKER_TOK
    _WORKER_TOK = Tokenizer.from_file(tok_path)


def _encode_batch(texts: List[str]) -> np.ndarray:
    assert _WORKER_TOK is not None
    encs = _WORKER_TOK.encode_batch(texts)
    total = sum(len(e.ids) + 1 for e in encs)
    out = np.empty(total, dtype=np.uint16)
    pos = 0
    for e in encs:
        ids = e.ids
        n = len(ids)
        if n == 0:
            continue
        out[pos : pos + n] = ids
        out[pos + n] = EOS_ID
        pos += n + 1
    return out[:pos]


def modelscope_url(repo_id: str, filename: str) -> str:
    return f"https://modelscope.cn/datasets/{repo_id}/resolve/master/{filename}"


def download_url(url: str, dest: Path, timeout: int = 120, max_bytes: int | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "RetNet-v2-DataBuilder/1.0"})
    written = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as f:
        while True:
            chunk = resp.read(2 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            written += len(chunk)
            if max_bytes is not None and written >= max_bytes:
                break
    return dest


def download_file_retry(repo_id: str, filename: str, shm_dir: Path) -> Path:
    url = modelscope_url(repo_id, filename)
    dest = shm_dir / repo_id.replace("/", "_") / filename
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(4):
        try:
            download_url(url, tmp)
            tmp.rename(dest)
            return dest
        except Exception as e:
            tmp.unlink(missing_ok=True)
            if attempt == 3:
                raise e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def read_texts_from_file(path: Path) -> List[str]:
    if path.suffix == ".parquet":
        pf = pq.ParquetFile(path)
        cols = pf.schema_arrow.names
        for cand in ("text", "content", "document", "body"):
            if cand in cols:
                text_col = cand
                break
        else:
            raise ValueError(f"No text column in {path}: {cols}")
        tbl = pf.read(columns=[text_col])
        return [t for t in tbl.column(text_col).to_pylist() if isinstance(t, str) and len(t) >= 32]

    texts: List[str] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            t = obj.get("text") or obj.get("content") or obj.get("document") or ""
            if isinstance(t, str) and len(t) >= 32:
                texts.append(t)
    return texts


def train_bilingual_tokenizer(
    out_path: Path,
    shm_dir: Path,
    sources: List[Tuple[str, str, List[str], int]],
) -> None:
    if out_path.exists():
        print(f"[tok] Using existing tokenizer: {out_path}", flush=True)
        return

    print("[tok] Sampling balanced bilingual text from ModelScope for 32k tokenizer...", flush=True)
    corpus_file = shm_dir / "tok_train_sample.txt"
    tok_dl = shm_dir / "tok_dl"
    tok_dl.mkdir(parents=True, exist_ok=True)
    written_bytes = 0

    # Download sample files concurrently first!
    sample_tasks = []
    for name, repo_id, files, target_mb in sources:
        # 1 file for large parquets/jsonl, 4 small files for zh_edu
        n_files = 4 if name == "zh_edu" else 1
        for fn in files[:n_files]:
            sample_tasks.append((name, repo_id, fn, target_mb))

    dl_results: dict[str, List[Path]] = {s[0]: [] for s in sources}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [(name, pool.submit(download_file_retry, repo_id, fn, tok_dl)) for name, repo_id, fn, _ in sample_tasks]
        for name, fut in futs:
            dl_results[name].append(fut.result())

    with corpus_file.open("w", encoding="utf-8") as fout:
        for name, _, _, target_mb in sources:
            src_bytes = 0
            limit_bytes = target_mb * 1024 * 1024
            for p in dl_results[name]:
                texts = read_texts_from_file(p)
                p.unlink(missing_ok=True)
                for t in texts:
                    line = t.replace("\r\n", "\n").strip()
                    if not line:
                        continue
                    b = line.encode("utf-8")
                    fout.write(line + "\n")
                    src_bytes += len(b) + 1
                    if src_bytes >= limit_bytes:
                        break
                if src_bytes >= limit_bytes:
                    break
            written_bytes += src_bytes
            print(f"[tok]   {name}: {src_bytes / 1e6:.1f} MB sampled", flush=True)

    shutil.rmtree(tok_dl, ignore_errors=True)
    print(f"[tok] Training ByteLevel BPE vocab={VOCAB_SIZE} on {written_bytes / 1e6:.1f} MB...", flush=True)
    t0 = time.perf_counter()
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train([str(corpus_file)], trainer=trainer)
    corpus_file.unlink(missing_ok=True)

    assert tok.get_vocab_size() == VOCAB_SIZE, tok.get_vocab_size()
    assert tok.token_to_id("<|pad|>") == PAD_ID
    assert tok.token_to_id("<|bos|>") == BOS_ID
    assert tok.token_to_id("<|eos|>") == EOS_ID

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))
    print(f"[tok] Saved {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)

    for label, sample in [
        ("EN", "Multi-scale gated delta retention updates key-value memory by erasing stale entries."),
        ("ZH", "多尺度门控增量保持网络通过擦除旧键值并按误差覆写来提升长对话记忆能力。"),
    ]:
        enc = tok.encode(sample)
        dec = tok.decode(enc.ids)
        print(f"[tok]   check {label}: chars={len(sample)} -> tokens={len(enc.ids)} roundtrip_ok={dec == sample}", flush=True)


def tokenize_texts_parallel(texts: List[str], pool: ProcessPoolExecutor, batch_size: int = 2048) -> np.ndarray:
    chunks = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
    arrays = list(pool.map(_encode_batch, chunks))
    return np.concatenate(arrays) if arrays else np.empty(0, dtype=np.uint16)


def build_domain_shards(
    pool: ProcessPoolExecutor,
    domain: str,
    repo_id: str,
    files: List[str],
    target_train_tokens: int,
    target_val_tokens: int,
    out_dir: Path,
    shm_dir: Path,
    shard_tokens: int = 100_000_000,
    prefetch_workers: int = 12,
) -> dict:
    # Reserve the LAST file(s) strictly for held-out validation; never touch in train!
    val_files = files[-2:] if len(files) >= 4 else [files[-1]]
    train_files = files[: -len(val_files)]
    dl_dir = shm_dir / f"dl_{domain}"
    dl_dir.mkdir(parents=True, exist_ok=True)

    # 1. Validation pack
    val_path = out_dir / "val" / f"{domain}.bin"
    val_path.parent.mkdir(parents=True, exist_ok=True)
    if val_path.exists():
        val_n = val_path.stat().st_size // 2
        print(f"[{domain}] Existing val {val_path.name}: {val_n:,} tokens", flush=True)
    else:
        val_buf = []
        val_n = 0
        for vf in val_files:
            p = download_file_retry(repo_id, vf, dl_dir)
            texts = read_texts_from_file(p)
            p.unlink(missing_ok=True)
            arr = tokenize_texts_parallel(texts, pool)
            val_buf.append(arr)
            val_n += len(arr)
            if val_n >= target_val_tokens:
                break
        val_arr = np.concatenate(val_buf)[:target_val_tokens]
        val_arr.tofile(val_path)
        val_n = len(val_arr)
        print(f"[{domain}] Built val {val_path.name}: {val_n:,} tokens from {val_files}", flush=True)

    # 2. Train shards
    train_dir = out_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(train_dir.glob(f"{domain}_*.bin"))
    total_written = sum(f.stat().st_size // 2 for f in existing)
    shard_idx = len(existing)
    if total_written >= target_train_tokens:
        print(f"[{domain}] Already have {total_written:,} / {target_train_tokens:,} train tokens, skipping.", flush=True)
        shutil.rmtree(dl_dir, ignore_errors=True)
        return {"domain": domain, "train_tokens": total_written, "val_tokens": val_n, "shards": shard_idx}

    buf: List[np.ndarray] = []
    buf_len = 0
    t0 = time.perf_counter()
    used_files = 0

    def flush_shard(force: bool = False):
        nonlocal buf, buf_len, shard_idx, total_written
        if not buf or (not force and buf_len < shard_tokens):
            return
        cat = np.concatenate(buf)
        while len(cat) >= shard_tokens and total_written < target_train_tokens:
            take = min(shard_tokens, target_train_tokens - total_written)
            sp = train_dir / f"{domain}_{shard_idx:04d}.bin"
            cat[:take].tofile(sp)
            total_written += take
            shard_idx += 1
            cat = cat[take:]
        if force and len(cat) > 0 and total_written < target_train_tokens:
            take = min(len(cat), target_train_tokens - total_written)
            sp = train_dir / f"{domain}_{shard_idx:04d}.bin"
            cat[:take].tofile(sp)
            total_written += take
            shard_idx += 1
            cat = np.empty(0, dtype=np.uint16)
        buf = [cat] if len(cat) > 0 else []
        buf_len = len(cat)

    def _safe_dl(fname: str):
        try:
            return fname, download_file_retry(repo_id, fname, dl_dir)
        except Exception as e:
            return fname, e

    with ThreadPoolExecutor(max_workers=prefetch_workers) as dl_pool:
        idx = 0
        while idx < len(train_files) and total_written < target_train_tokens:
            window = train_files[idx : idx + prefetch_workers]
            idx += len(window)
            futures = [dl_pool.submit(_safe_dl, fn) for fn in window]
            for fut in futures:
                fname, res = fut.result()
                if isinstance(res, Exception):
                    print(f"[{domain}] WARN download failed {fname}: {res}", flush=True)
                    continue
                if total_written >= target_train_tokens:
                    res.unlink(missing_ok=True)
                    continue
                try:
                    texts = read_texts_from_file(res)
                finally:
                    res.unlink(missing_ok=True)
                if not texts:
                    continue
                arr = tokenize_texts_parallel(texts, pool)
                used_files += 1
                buf.append(arr)
                buf_len += len(arr)
                flush_shard(force=False)
            elapsed = time.perf_counter() - t0
            rate = total_written / max(elapsed, 1e-6)
            print(
                f"[{domain}] {total_written/1e9:.2f}B / {target_train_tokens/1e9:.2f}B "
                f"(files={used_files}, shards={shard_idx}, rate={rate/1e6:.2f}M tok/s)",
                flush=True,
            )

    flush_shard(force=True)
    shutil.rmtree(dl_dir, ignore_errors=True)
    return {
        "domain": domain,
        "repo_id": repo_id,
        "val_files": val_files,
        "train_files_used": used_files,
        "train_tokens": total_written,
        "val_tokens": val_n,
        "shards": shard_idx,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("/root/autodl-tmp/retnet_v2_data"))
    parser.add_argument("--shm-dir", type=Path, default=Path("/dev/shm/retnet_v2_dl"))
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--prefetch", type=int, default=12)
    parser.add_argument("--total-billions", type=float, default=9.6)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.shm_dir.mkdir(parents=True, exist_ok=True)

    # Exact deterministic ModelScope file lists (verified against repo tree, zero slow listing!)
    en_edu_files = [f"sample/10BT/{i:03d}_00000.parquet" for i in range(14)]
    zh_edu_files = [f"4_5/{i:06d}.parquet" for i in range(1200)] + ["4_5/009743.parquet", "4_5/009744.parquet"]
    zh_hq_files = [f"data/part_{i:06d}.jsonl" for i in range(672)]
    math_files = [f"finemath-4plus/train-{i:05d}-of-00064.parquet" for i in range(64)]

    tok_sources = [
        ("en_edu", "HuggingFaceFW/fineweb-edu", en_edu_files, 45),
        ("zh_edu", "opencsg/Fineweb-Edu-Chinese-V2.1", zh_edu_files, 30),
        ("zh_hq", "BAAI/CCI3-HQ", zh_hq_files, 30),
        ("math", "HuggingFaceTB/finemath", math_files, 15),
    ]
    tok_path = args.out_dir / "tokenizer_32k.json"
    train_bilingual_tokenizer(tok_path, args.shm_dir, tok_sources)

    scale = args.total_billions * 1_000_000_000
    plan = [
        ("en_edu", "HuggingFaceFW/fineweb-edu", en_edu_files, int(scale * 0.42), 4_000_000),
        ("zh_edu", "opencsg/Fineweb-Edu-Chinese-V2.1", zh_edu_files, int(scale * 0.24), 2_000_000),
        ("zh_hq", "BAAI/CCI3-HQ", zh_hq_files, int(scale * 0.20), 2_000_000),
        ("math", "HuggingFaceTB/finemath", math_files, int(scale * 0.14), 2_000_000),
    ]

    summary = {"vocab_size": VOCAB_SIZE, "tokenizer": str(tok_path), "domains": []}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(str(tok_path),)) as pool:
        for domain, repo_id, files, tr_tok, va_tok in plan:
            # FineWeb-Edu parquets are ~2.2GB each so cap prefetch=4 there; smaller files use full prefetch
            pf = 4 if domain == "en_edu" else args.prefetch
            info = build_domain_shards(
                pool, domain, repo_id, files, tr_tok, va_tok, args.out_dir, args.shm_dir, prefetch_workers=pf,
            )
            summary["domains"].append(info)

    summary["total_train_tokens"] = sum(d["train_tokens"] for d in summary["domains"])
    summary["total_val_tokens"] = sum(d["val_tokens"] for d in summary["domains"])
    summary["tokenizer_sha256"] = hashlib.sha256(tok_path.read_bytes()).hexdigest()

    tok = Tokenizer.from_file(str(tok_path))
    spot = {}
    for d in summary["domains"]:
        vp = args.out_dir / "val" / f"{d['domain']}.bin"
        mm = np.memmap(vp, dtype=np.uint16, mode="r")
        eos_frac = float((mm == EOS_ID).mean())
        spot[d["domain"]] = {
            "eos_rate": round(eos_frac, 6),
            "sample_decode": tok.decode(mm[:120].tolist())[:200],
        }
    summary["spot_checks"] = spot
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
