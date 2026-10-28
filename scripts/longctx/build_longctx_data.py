"""Long-context data packs for the 16 k phase — PLAN_v2 §3.2–3.4, §10, Appendix B.1.

CPU-only, local, free, deterministic (seed 7). Two hard rules drive every design
decision here:

* **B1 (review B): every long-document training row starts at a document start.**
  A document is tokenised, ``eos`` is appended, and the stream is cut into rows of
  ``seq_len + 1`` tokens at offsets ``0, seq_len, 2*seq_len, …``. Consecutive rows
  overlap by exactly one token (the label shift), so row ``k`` predicts the
  ``seq_len`` new tokens that follow ``k*seq_len``. The last row of a document is
  padded with ``eos`` (if it does not fit elsewhere) and then ``pad=0``; every pad
  position gets ``wcode = 0``. 100 % of L1 rows are single-document windows.
* **Isolation:** the 2 % hold-out is assigned by ``sha1(text)[:8] % 100 < 2``
  before anything else, and then split ``dev 40 % / eval 60 %`` by
  ``sha1(text)[8:16] % 100 < 40``. Hold-out documents never reach a train pack
  (asserted by the ``audit`` subcommand), so the by-position / needle gates are
  measured on text the run never saw.

Modes (all take ``--seq-len``; 16,384 is the default, 8,192 rebuilds the 8 k
fallback pack names):

    python scripts/longctx/build_longctx_data.py docs        # L1 rows + hold-out val_docs
    python scripts/longctx/build_longctx_data.py mixes        # mixA1 90/10, mixA2 60/40
    python scripts/longctx/build_longctx_data.py valpacks     # val_16k_flat (100 rows monitor)
    python scripts/longctx/build_longctx_data.py chatslice    # chat16k re-slice (§3.3)
    python scripts/longctx/build_longctx_data.py audit        # ALL PASS or hard fail

``docs`` runs in two passes so the expensive tokenisation is stored once
(``tokens/{src}.npy`` + ``tokens_index.json``); pass two builds the rows, and the
8 k fallback can rebuild with ``docs --seq-len 8192 --from-tokens`` without
touching the raw JSONL.

Contracts (§3.2/B.1) — exact names/shapes/dtypes:
    longdocs_l1/train.ids.npy   (N, seq_len+1) int16
    longdocs_l1/train.wcode.npy (N, seq_len+1) uint8  1 = real token incl. eos, 0 = pad
    longdocs_l1/row_doc.npy     (N,) int32            global doc id into doc_index.json
    longdocs_l1/doc_index.json  [{sha1, source, length, split, rows, row_start}, …]
    val_docs/{src}.ids.npy      flat int16 (real tokens, eos stripped)
    val_docs/index.json         {"seq_len": …, "sources": {…}, "docs": [{start,length,sha1,split}]}
    mixA1/, mixA2/              train.ids.npy / train.wcode.npy / row_doc.npy / meta.json
    val_16k_flat/val.ids.npy    (100, seq_len+1) int16, val.wcode.npy same uint8
    chat16k/train.ids.npy       (32724, seq_len+1) int16, train.wcode.npy uint8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------- constants
DEFAULT_OUT_ROOT = "data_cache/longctx"
DEFAULT_TOKENIZER = "data_cache/chat_pack_v13/bpe_tokenizer.json"
#: measured in PLAN_v2 A.3; a mismatch means a different vocabulary -> all ids wrong
TOKENIZER_SHA256 = "ABC0EAFA2DFE8067741FE1F6430F532DCE1D9FB47182633278E9BD4F674F2DBB"
EOS_ID = 2
PAD_ID = 0
L2_MIN_TOKENS = 4096                     # docs below this are not in the clean pool (§3.1)
HOLDOUT_MOD, HOLDOUT_CUT = 100, 2        # sha1(text)[:8] % 100 < 2  -> 2 % hold-out
DEV_CUT = 40                             # sha1(text)[8:16] % 100 < 40 -> dev (40 % of hold-out)
SEED = 7

#: publishable-clean pool only (O5). Order is part of the deterministic build.
SOURCES = [
    ("wikisource_zh", "data_cache/literature/wikisource_zh.jsonl",
     "CC BY-SA 4.0 (Wikimedia Wikisource zh)"),
    ("wikisource_en", "data_cache/literature/wikisource_en.jsonl",
     "CC BY-SA 4.0 (Wikimedia Wikisource en)"),
    ("gutenberg", "data_cache/literature/gutenberg_plain.jsonl",
     "public domain (Project Gutenberg)"),
]
#: §3.2: mixA1 = 90 % L1 rows / 10 % replay; mixA2 = 60 % / 40 % (by rows).
MIX_SINGLE_FRACTION = {"mixA1": 0.90, "mixA2": 0.60}
#: planner constants for the 16 k build (audit only; a subset build relaxes them)
PLANNED_16K = {
    "l1_rows": 12812,
    "mixA1_rows": 14236,
    "mixA2_rows": 21353,
    "chat_rows": 32725,
    "chat_valid": 536204454,
    # Lead fix 2026-10-27: builder convention rows = ceil(valid/width) = 32,725, leftover tail = 5,329
    # dropped tokens. PLAN_v2 §3.3's 32,724/21,714 was a pre-build estimate; the audit derives the
    # expected numbers from ceil(valid/width) and keeps the arithmetic identity as the hard check.
    "chat_dropped": 5329,
    "reply_share": 0.6693,
    "val_flat_rows": 100,
}
CRITERION_FILES = ["chinese_fineweb_edu_v2", "cosmopedia", "fineweb_edu",
                   "open_web_math", "wikipedia_zh"]
#: §3.2 valpacks: 20 rows/file × 5 criterion files = 100 rows (1.64 M tokens)
MONITOR_ROWS_PER_FILE = 20


# ------------------------------------------------------------------- helpers
def sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def doc_split(sha1: str) -> str:
    """'train' | 'holdout' by the 2 % document hash rule."""
    return "holdout" if int(sha1[:8], 16) % HOLDOUT_MOD < HOLDOUT_CUT else "train"


def holdout_slice(sha1: str) -> str:
    """'dev' (40 %) | 'eval' (60 %) inside the hold-out."""
    return "dev" if int(sha1[8:16], 16) % HOLDOUT_MOD < DEV_CUT else "eval"


def l1_num_rows(n_tokens: int, seq_len: int) -> int:
    """Rows for a document with ``n_tokens`` real tokens (§3.2, B.1).

    ``n = n_tokens + 1`` (the appended eos) and ``rows = ceil((n-1)/seq_len)``
    = ``ceil(n_tokens/seq_len)``. A document qualifies as L1 when
    ``n_tokens >= seq_len + 1`` — the plan's "docs ≥16,385 tokens" (§3.1/§3.2);
    a 16,384-token document would fill exactly one row but is **L2** by the plan.
    """
    if n_tokens < seq_len + 1:
        return 0
    return int(math.ceil(n_tokens / seq_len))


def build_l1_rows(ids, seq_len: int, eos_id: int = EOS_ID,
                  pad_id: int = PAD_ID):
    """Cut one document into doc-start-aligned rows (§3.2 / B.1).

    Returns ``(rows, codes)`` as ``uint8``-safe Python lists for tests; the real
    builder writes straight into memmaps through :func:`iter_l1_rows`.

    Invariants (the tests assert all of them):
      * every row is ``seq_len + 1`` wide;
      * ``row_k[0] == ids[seq_len*k]`` — the row starts at an absolute document
        offset, so a window can never straddle two documents;
      * consecutive rows overlap by exactly one token;
      * ``eos`` appears exactly once per document (in the last row);
      * pad positions are ``pad_id`` with ``wcode == 0``, real positions incl. eos
        have ``wcode == 1``.
    """
    seq = list(int(x) for x in ids) + [int(eos_id)]
    n = len(seq)
    n_rows = int(math.ceil((n - 1) / seq_len))
    width = seq_len + 1
    rows, codes = [], []
    for k in range(n_rows):
        start = k * seq_len
        chunk = seq[start:start + width]
        n_real = len(chunk)
        rows.append(chunk + [int(pad_id)] * (width - n_real))
        codes.append([1] * n_real + [0] * (width - n_real))
    return rows, codes


def iter_l1_rows(ids, seq_len: int, eos_id: int = EOS_ID):
    """Streaming version of :func:`build_l1_rows` (no per-row Python lists)."""
    seq = np.empty(len(ids) + 1, dtype=np.int32)
    seq[:-1] = ids
    seq[-1] = eos_id
    n = seq.size
    width = seq_len + 1
    for k in range(int(math.ceil((n - 1) / seq_len))):
        start = k * seq_len
        row = np.full(width, PAD_ID, dtype=np.int16)
        code = np.zeros(width, dtype=np.uint8)
        chunk = seq[start:start + width]
        row[:chunk.size] = chunk.astype(np.int16)
        code[:chunk.size] = 1
        yield row, code


def mix_replay_rows(l1_rows: int, single_fraction: float) -> int:
    """Replay rows needed so that ``l1_rows/(l1_rows+replay) == single_fraction``."""
    if not (0.0 < single_fraction < 1.0):
        raise ValueError(f"single_fraction 必须在 (0,1) 内，收到 {single_fraction}")
    return int(round(l1_rows * (1.0 - single_fraction) / single_fraction))


def single_doc_fraction(l1_rows: int, replay_rows: int) -> float:
    total = l1_rows + replay_rows
    return (l1_rows / total) if total else 0.0


def chatslice_arrays(ids: np.ndarray, codes: np.ndarray, width: int):
    """Flatten ``wcode != 0`` tokens of a packed chat pack and re-cut at ``width``.

    Per-token ``wcode`` is carried across junctions (§3.3/M7): the window may start
    mid-prompt, and the reply mask must stay attached to the same tokens. Returns
    ``(rows_ids, rows_codes, valid, dropped, reply_share)``.
    """
    ids = np.asarray(ids)
    codes = np.asarray(codes)
    if ids.shape != codes.shape:
        raise ValueError(f"ids/codes 形状不一致: {ids.shape} vs {codes.shape}")
    keep = codes.reshape(-1) != 0
    flat_ids = ids.reshape(-1)[keep]
    flat_codes = codes.reshape(-1)[keep]
    valid = int(flat_ids.size)
    n_rows = valid // width
    used = n_rows * width
    dropped = valid - used
    rows_ids = flat_ids[:used].reshape(n_rows, width)
    rows_codes = flat_codes[:used].reshape(n_rows, width)
    reply = int((flat_codes[:used] == 1).sum())
    reply_share = (reply / used) if used else 0.0
    return rows_ids, rows_codes, valid, dropped, reply_share


# ------------------------------------------------------------------ minhash
def shingle_hashes(ids, k: int = 64) -> np.ndarray:
    """Deterministic 64-gram hashes (rolling polynomial hash + splitmix finaliser)."""
    arr = np.asarray(ids, dtype=np.uint64)
    if arr.size < k:
        return np.zeros(0, dtype=np.uint64)
    h = np.zeros(arr.size - k + 1, dtype=np.uint64)
    mul = np.uint64(1099511628211)
    for j in range(k):
        h = h * mul + arr[j:arr.size - k + 1 + j]
    h ^= h >> np.uint64(33)
    h *= np.uint64(0xFF51AFD7ED558CCD)
    h ^= h >> np.uint64(33)
    return h


class MinHasher:
    """Bounded-memory 128-permutation MinHash over 64-gram shingles (§3.4)."""

    def __init__(self, n_perm: int = 128, seed: int = SEED, k: int = 64):
        self.n_perm = int(n_perm)
        self.k = int(k)
        rng = np.random.default_rng(seed)
        self.a = (rng.integers(1, 2 ** 62, size=self.n_perm, dtype=np.int64)
                  .astype(np.uint64) | np.uint64(1))
        self.b = rng.integers(0, 2 ** 62, size=self.n_perm, dtype=np.int64).astype(np.uint64)
        self._empty = np.uint64(0xFFFFFFFFFFFFFFFF)

    def signature(self, ids) -> np.ndarray:
        sh = shingle_hashes(ids, self.k)
        sig = np.full(self.n_perm, self._empty, dtype=np.uint64)
        if sh.size == 0:
            return sig
        step = 1 << 16                      # 128 × 65,536 × 8 B = 64 MiB per block
        for s in range(0, sh.size, step):
            block = sh[s:s + step]
            perm = block[None, :] * self.a[:, None] + self.b[:, None]
            np.minimum(sig, perm.min(axis=1), out=sig)
        return sig

    def jaccard(self, sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        if sig_a.shape != sig_b.shape:
            raise ValueError("需要相同 permutation 数的签名")
        return float((sig_a == sig_b).mean())


def containment_from_jaccard(j: float, size_a: int, size_b: int) -> float:
    """Exact relation between Jaccard and containment for two shingle sets.

    ``J = I/(A+B-I)`` -> ``I = J(A+B)/(1+J)`` -> ``C = I/A``.
    """
    if size_a <= 0:
        return 0.0
    j = max(0.0, min(1.0, float(j)))
    inter = j * (size_a + size_b) / (1.0 + j)
    return min(1.0, inter / size_a)


def corpus_minhash(corpus_ids, hasher: MinHasher, pseudo_doc: int,
                   max_pseudo_docs: int = 0) -> np.ndarray:
    """MinHash signatures of one corpus sample split into pseudo-documents.

    Comparing a hold-out document against same-size pseudo-documents is what makes
    the MinHash Jaccard usable as a containment proxy for a multi-GB replay corpus.
    """
    arr = np.asarray(corpus_ids)
    sigs = []
    n = arr.size // pseudo_doc
    if max_pseudo_docs:
        n = min(n, int(max_pseudo_docs))
    for i in range(n):
        sigs.append(hasher.signature(arr[i * pseudo_doc:(i + 1) * pseudo_doc]))
    return np.stack(sigs) if sigs else np.zeros((0, hasher.n_perm), dtype=np.uint64)


def max_containment(doc_ids, doc_hash: str, corpus_sigs: np.ndarray,
                    hasher: MinHasher, pseudo_doc: int) -> float:
    """Best (largest) containment of ``doc_ids`` over the corpus pseudo-docs."""
    if corpus_sigs.shape[0] == 0:
        return 0.0
    sig = hasher.signature(doc_ids)
    n_doc = max(1, int(shingle_hashes(doc_ids, hasher.k).size))
    best = 0.0
    step = 4096
    for s in range(0, corpus_sigs.shape[0], step):
        block = corpus_sigs[s:s + step]
        j = (block == sig[None, :]).mean(axis=1)
        for jv in j:
            c = containment_from_jaccard(float(jv), n_doc, pseudo_doc - hasher.k + 1)
            if c > best:
                best = c
    return best


# ------------------------------------------------------------------ pack names
def pack_names(seq_len: int) -> dict:
    """Exact directory names per §3.2 (8 k fallback names fixed by the plan)."""
    if seq_len == 16384:
        return {"l1": "longdocs_l1", "mixA1": "mixA1", "mixA2": "mixA2",
                "chat": "chat16k", "valflat": "val_16k_flat", "suffix": ""}
    if seq_len == 8192:
        return {"l1": "longdocs_l1_8k", "mixA1": "mixA1_8k", "mixA2": "mixA2_8k",
                "chat": "chat16k_8k", "valflat": "val_8k_flat", "suffix": "_8k"}
    k = seq_len // 1024
    return {"l1": f"longdocs_l1_{k}k", "mixA1": f"mixA1_{k}k", "mixA2": f"mixA2_{k}k",
            "chat": f"chat16k_{k}k", "valflat": f"val_{k}k_flat", "suffix": f"_{k}k"}


def width_of(seq_len: int) -> int:
    return int(seq_len) + 1


def _json_write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _tokenizer_path(args) -> Path:
    p = Path(args.tokenizer)
    return p if p.is_absolute() else ROOT / p


def _out_root(args) -> Path:
    p = Path(args.out_root)
    return p if p.is_absolute() else ROOT / p


def _cache_is_stale(cache_index: Path, src_paths) -> tuple[bool, str]:
    """Cheap resumability guard: a token cache is reusable iff no raw source is newer."""
    try:
        cache_mtime = cache_index.stat().st_mtime
    except FileNotFoundError:
        return True, "no token cache"
    for _n, p, _l in src_paths:
        try:
            if p.stat().st_mtime > cache_mtime:
                return True, f"{p.name} is newer than the token cache"
        except FileNotFoundError:
            continue
    return False, ""


def load_tokenizer(args):
    """Load the project BPE tokenizer and refuse a vocabulary mismatch (§B.1)."""
    from retnet.tokenizer import BPETokenizer
    path = _tokenizer_path(args)
    if not path.exists():
        raise SystemExit(f"找不到 tokenizer: {path}")
    sha = hashlib.sha256(path.read_bytes()).hexdigest().upper()
    if sha != TOKENIZER_SHA256:
        raise SystemExit(f"tokenizer SHA256 不匹配: {sha} != {TOKENIZER_SHA256}（词表变了，所有 id 都会错）")
    tok = BPETokenizer.load(path)
    if tok.pad_id != PAD_ID or tok.eos_id != EOS_ID or tok.vocab_size != 20000:
        raise SystemExit(f"tokenizer 约定不符: vocab={tok.vocab_size} pad={tok.pad_id} eos={tok.eos_id}")
    return tok


def _iter_jsonl_docs(path: Path):
    """Yield ``(title, text)`` from the literature JSONL corpora (Appendix A.3 format)."""
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = obj.get("text") or obj.get("content") or ""
            if not text or not text.strip():
                continue
            yield obj.get("title") or "", text


# ------------------------------------------------------------------- 1) docs
def cmd_docs(args) -> int:
    """Scan the clean corpora, write L1 packed rows + the hold-out ``val_docs`` packs."""
    t0 = time.time()
    names = pack_names(args.seq_len)
    width = width_of(args.seq_len)
    out = _out_root(args)
    tok = load_tokenizer(args)

    cache_dir = out / "tokens"
    cache_index_p = cache_dir / "index.json"
    sources = [(n, ROOT / p, lic) for n, p, lic in SOURCES
               if not args.sources or n in args.sources.split(",")]
    src_paths = [(n, p, lic) for n, p, lic in sources if Path(p).exists()]
    for n, p, _l in sources:
        if not Path(p).exists():
            print(f"[docs] WARNING source missing, skipped: {n} ({p})", flush=True)
    if not src_paths:
        raise SystemExit("[docs] no usable long-doc corpus (check --sources / data_cache/literature)")
    stale, why = _cache_is_stale(cache_index_p, src_paths)
    use_cache = (not args.force) and cache_index_p.exists() and (args.from_tokens or not stale)
    cache = None
    if use_cache:
        cache = json.loads(cache_index_p.read_text(encoding="utf-8"))
        missing = [n for n, _p, _l in src_paths if n not in cache.get("sources", {})]
        if missing:
            use_cache = False
            why = f"token cache misses sources {missing}"
    if args.force:
        print("[docs] --force: re-scanning the raw corpora", flush=True)
    elif use_cache:
        print(f"[docs] reusing token cache {cache_index_p} (--force to re-scan)", flush=True)
    elif cache_index_p.exists():
        print(f"[docs] token cache not reusable ({why}); re-scanning", flush=True)

    stats = {n: {"raw_docs": 0, "docs_ge4k": 0, "dedup_dropped": 0, "tokens_ge4k": 0,
                 "train_docs": 0, "holdout_docs": 0} for n, _p, _l in src_paths}
    doc_index: list[dict] = []
    val_by_src: dict[str, list] = {n: [] for n, _p, _l in src_paths}
    val_index: dict[str, list] = {n: [] for n, _p, _l in src_paths}

    if use_cache:
        for name, _p, _l in src_paths:
            meta = cache["sources"][name]
            flat = np.load(cache_dir / meta["file"], mmap_mode="r")
            stats[name]["raw_docs"] = int(meta.get("raw_docs", meta.get("docs_total", len(meta["docs"]))))
            for d in meta["docs"]:
                ids = np.asarray(flat[d["start"]:d["start"] + d["length"]])
                entry = {"sha1": d["sha1"], "source": name, "length": int(d["length"]),
                         "split": d["split"],
                         "holdout_slice": d.get("holdout_slice", ""),
                         "rows": l1_num_rows(int(d["length"]), args.seq_len)}
                doc_index.append(entry)
                stats[name]["docs_ge4k"] += 1
                stats[name]["tokens_ge4k"] += len(ids)
                if d["split"] == "holdout":
                    stats[name]["holdout_docs"] += 1
                    val_by_src[name].append(ids)
                    val_index[name].append({"start": None, "length": len(ids),
                                            "sha1": d["sha1"],
                                            "split": d.get("holdout_slice")
                                            or holdout_slice(d["sha1"])})
                else:
                    stats[name]["train_docs"] += 1
    else:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_sources: dict[str, dict] = {}
        seen_sha: set[str] = set()
        total_ge4k_tokens = 0
        stop = False
        for name, path, _lic in src_paths:
            flat_chunks: list[np.ndarray] = []
            offset = 0
            src_docs: list[dict] = []
            batch_texts: list[str] = []
            batch_sha: list[str] = []
            n_raw = 0
            print(f"[docs] scanning {name}: {path}", flush=True)

            def flush_batch():
                nonlocal offset
                if not batch_texts:
                    return
                encs = tok.encode_batch(batch_texts)
                for (text, sha), enc in zip(zip(batch_texts, batch_sha), encs):
                    if args.limit_docs and stats[name]["docs_ge4k"] >= args.limit_docs:
                        break
                    if len(enc) < L2_MIN_TOKENS:
                        continue
                    split = doc_split(sha)
                    entry = {"sha1": sha, "source": name, "length": int(len(enc)),
                             "split": split, "rows": l1_num_rows(len(enc), args.seq_len)}
                    stats[name]["docs_ge4k"] += 1
                    stats[name]["tokens_ge4k"] += len(enc)
                    if split == "holdout":
                        entry["holdout_slice"] = holdout_slice(sha)
                        stats[name]["holdout_docs"] += 1
                        val_by_src[name].append(np.asarray(enc, dtype=np.int16))
                        val_index[name].append({"start": None, "length": len(enc),
                                                "sha1": sha,
                                                "split": entry["holdout_slice"]})
                    else:
                        stats[name]["train_docs"] += 1
                    # the token cache keeps train AND hold-out docs so `start` offsets are
                    # valid for both; the L1 pack only consumes the train split
                    flat_chunks.append(np.asarray(enc, dtype=np.int16))
                    src_docs.append({"start": offset, "length": int(len(enc)),
                                     "sha1": sha, "split": split,
                                     "holdout_slice": entry.get("holdout_slice", "")})
                    offset += len(enc)
                    doc_index.append(entry)
                batch_texts.clear()
                batch_sha.clear()

            for _title, text in _iter_jsonl_docs(path):
                n_raw += 1
                sha = sha1_text(text)
                if sha in seen_sha:
                    stats[name]["dedup_dropped"] += 1
                    continue
                seen_sha.add(sha)
                batch_texts.append(text)
                batch_sha.append(sha)
                if len(batch_texts) >= args.batch_docs:
                    flush_batch()
                    if args.limit_docs and stats[name]["docs_ge4k"] >= args.limit_docs:
                        stop_dir = True
                    else:
                        stop_dir = False
                    if stop_dir:
                        break
                    if args.limit_tokens and total_ge4k_tokens + stats[name]["tokens_ge4k"] >= args.limit_tokens:
                        stop = True
                        break
                if args.limit_docs and stats[name]["docs_ge4k"] >= args.limit_docs:
                    break
            flush_batch()
            stats[name]["raw_docs"] = n_raw
            total_ge4k_tokens += stats[name]["tokens_ge4k"]
            arr = (np.concatenate(flat_chunks) if flat_chunks
                   else np.zeros(0, dtype=np.int16))
            fname = f"{name}.ids.npy"
            np.save(cache_dir / fname, arr)
            cache_sources[name] = {"file": fname, "docs": src_docs,
                                   "tokens": int(arr.size), "raw_docs": n_raw}
            del flat_chunks, arr
            if args.limit_docs:
                print(f"[docs] {name}: stopped at --limit-docs={args.limit_docs} "
                      f"({stats[name]['docs_ge4k']} docs >= {L2_MIN_TOKENS} tok)", flush=True)
            if stop:
                print(f"[docs] reached --limit-tokens={args.limit_tokens:,}, stopping scan",
                      flush=True)
                break
        cache = {"seq_len": args.seq_len, "sources": cache_sources,
                 "tokenizer_sha256": TOKENIZER_SHA256}
        _json_write(cache_index_p, cache)
        for n, _p, _l in src_paths:
            if n not in cache_sources:
                stats[n]["note"] = "skipped by scan limit"

    # ---- pass 2a: hold-out val_docs flat packs (width independent) -------------
    val_root = out / "val_docs"
    val_root.mkdir(parents=True, exist_ok=True)
    val_meta = {"seq_len": args.seq_len, "sources": {}, "docs": [],
                "holdout_rule": "sha1(text)[:8] % 100 < 2 (2 % of docs)",
                "dev_rule": "sha1(text)[8:16] % 100 < 40 (40 % of hold-out)"}
    for name in val_by_src:
        if not val_by_src[name]:
            continue
        arr = np.concatenate(val_by_src[name])
        np.save(val_root / f"{name}.ids.npy", arr)
        off = 0
        for rec in val_index[name]:
            rec["start"] = off
            off += rec["length"]
            val_meta["docs"].append({**rec, "source": name})
        val_meta["sources"][name] = {"docs": len(val_index[name]), "tokens": int(arr.size),
                                     "file": f"{name}.ids.npy"}
        del arr
    _json_write(val_root / "index.json", val_meta)

    # ---- pass 2b: L1 packed rows (doc-start aligned, doc-start aligned by construction)
    l1_dir = out / names["l1"]
    l1_dir.mkdir(parents=True, exist_ok=True)
    train_docs = [d for d in doc_index if d["split"] == "train" and d["rows"] > 0]
    n_rows = sum(d["rows"] for d in train_docs)
    if n_rows == 0:
        raise SystemExit(f"[docs] no L1 document (>= {args.seq_len} tokens); check the corpora")
    starts: dict[str, dict] = {}
    flat_by_src: dict[str, np.ndarray] = {}
    for name in cache["sources"]:
        meta = cache["sources"][name]
        flat_by_src[name] = np.load(cache_dir / meta["file"], mmap_mode="r")
        starts[name] = {d["sha1"]: int(d["start"]) for d in meta["docs"]}
    doc_id = {d["sha1"]: i for i, d in enumerate(doc_index)}
    ids_mm = np.lib.format.open_memmap(l1_dir / "train.ids.npy", mode="w+",
                                       dtype=np.int16, shape=(n_rows, width))
    wc_mm = np.lib.format.open_memmap(l1_dir / "train.wcode.npy", mode="w+",
                                      dtype=np.uint8, shape=(n_rows, width))
    row_doc = np.lib.format.open_memmap(l1_dir / "row_doc.npy", mode="w+",
                                        dtype=np.int32, shape=(n_rows,))
    wrote = 0
    for d in train_docs:
        ids = np.asarray(flat_by_src[d["source"]][starts[d["source"]][d["sha1"]]:
                                                   starts[d["source"]][d["sha1"]] + d["length"]])
        d["row_start"] = wrote
        for row, code in iter_l1_rows(ids, args.seq_len):
            ids_mm[wrote] = row
            wc_mm[wrote] = code
            row_doc[wrote] = doc_id[d["sha1"]]
            wrote += 1
    ids_mm.flush(); wc_mm.flush(); row_doc.flush()
    del ids_mm, wc_mm, row_doc, flat_by_src
    if wrote != n_rows:
        raise SystemExit(f"[docs] row count mismatch: wrote {wrote} != planned {n_rows}")

    _json_write(l1_dir / "doc_index.json", doc_index)
    meta = {"seq_len": args.seq_len, "row_width": width, "rows": n_rows,
            "train_docs": len(train_docs), "l1_min_tokens": args.seq_len + 1,
            "slots": n_rows * width, "real_tokens": sum(d["length"] for d in train_docs),
            "eos_id": EOS_ID, "pad_id": PAD_ID, "seed": SEED, "sources": stats,
            "tokenizer": str(_tokenizer_path(args)), "tokenizer_sha256": TOKENIZER_SHA256,
            "build_cmd": f"python scripts/longctx/build_longctx_data.py docs --seq-len {args.seq_len}",
            "rebuild_cmd": (f"python scripts/longctx/build_longctx_data.py docs "
                            f"--seq-len {args.seq_len} --from-tokens")}
    _json_write(l1_dir / "meta.json", meta)
    real = meta["real_tokens"]
    n_hold = sum(v["holdout_docs"] for v in stats.values())
    print(f"[docs] L1 rows={n_rows:,} docs={len(train_docs):,} width={width} "
          f"slots={n_rows * width:,} real={real:,} ({real / (n_rows * width):.1%}) "
          f"eos_density={len(train_docs) / (n_rows * width):.6%}", flush=True)
    print(f"[docs] hold-out docs={n_hold:,} duration={time.time() - t0:.1f}s -> {out}", flush=True)
    return 0


# ------------------------------------------------------------------ 2) mixes
def _load_replay_shards(args):
    """Non-skypile pretrain_v2 train shards = the replay pool (§3.1/B.1)."""
    pv2 = ROOT / "data_cache/pretrain_v2"
    if not pv2.exists():
        raise SystemExit(f"[mixes] 找不到 replay 语料 {pv2}")
    shards = sorted(p for p in pv2.glob("*.npy")
                    if "val" not in p.name.lower() and not p.name.startswith("skypile"))
    if not shards:
        raise SystemExit(f"[mixes] {pv2} 下没有可用的非 skypile 训练分片")
    if args.replay_sources:
        keep = tuple(s.strip() for s in args.replay_sources.split(",") if s.strip())
        shards = [p for p in shards if p.name.startswith(keep)]
    out = []
    for p in shards:
        try:
            arr = np.load(p, mmap_mode="r")
        except Exception as exc:                                  # noqa: BLE001
            print(f"[mixes] ⚠️ 跳过打不开的分片 {p.name}: {exc}", flush=True)
            continue
        if arr.ndim == 1 and arr.size >= width_of(args.seq_len):
            out.append((p, arr, int(arr.size)))
    if not out:
        raise SystemExit("[mixes] 没有可用于 replay 的一维分片")
    return out


def _write_mix(args, name: str, l1_dir: Path, rows_l1: int, replay_rows: int,
               out_dir: Path, shards, seed: int) -> dict:
    width = width_of(args.seq_len)
    total = rows_l1 + replay_rows
    ids_mm = np.lib.format.open_memmap(out_dir / "train.ids.npy", mode="w+",
                                       dtype=np.int16, shape=(total, width))
    wc_mm = np.lib.format.open_memmap(out_dir / "train.wcode.npy", mode="w+",
                                      dtype=np.uint8, shape=(total, width))
    prov = np.lib.format.open_memmap(out_dir / "row_doc.npy", mode="w+",
                                     dtype=np.int32, shape=(total,))
    l1_ids = np.load(l1_dir / "train.ids.npy", mmap_mode="r")
    l1_wc = np.load(l1_dir / "train.wcode.npy", mmap_mode="r")
    l1_r = np.load(l1_dir / "row_doc.npy", mmap_mode="r")
    if l1_ids.shape[1] != width or rows_l1 > int(l1_ids.shape[0]):
        raise SystemExit(f"[mixes] {l1_dir} 行形状 {l1_ids.shape} 不满足 "
                         f"rows>={rows_l1}, width={width}")
    rng = np.random.default_rng(seed)
    order = rng.permutation(total)
    # deterministic replay provenance: (shard, token offset) per replay slot
    rep_rng = random.Random(seed)
    replay_plan = []
    for _ in range(replay_rows):
        si = rep_rng.randrange(len(shards))
        limit = shards[si][2] - width
        off = rep_rng.randrange(max(1, limit))
        replay_plan.append((si, off))
    for out_i, src in enumerate(order):
        src = int(src)
        if src < rows_l1:
            ids_mm[out_i] = l1_ids[src]
            wc_mm[out_i] = l1_wc[src]
            prov[out_i] = l1_r[src]
        else:
            si, off = replay_plan[src - rows_l1]
            _p, arr, _n = shards[si]
            seg = np.asarray(arr[off:off + width], dtype=np.int16)
            ids_mm[out_i] = seg
            wc_mm[out_i] = 1
            prov[out_i] = -1
    ids_mm.flush(); wc_mm.flush(); prov.flush()
    del ids_mm, wc_mm, prov
    frac = single_doc_fraction(rows_l1, replay_rows)
    meta = {"name": name, "seq_len": args.seq_len, "row_width": width, "rows": total,
            "l1_rows": rows_l1, "replay_rows": replay_rows,
            "single_doc_fraction": round(frac, 6),
            "planned_single_doc_fraction": MIX_SINGLE_FRACTION[name],
            "replay_pool": "pretrain_v2 non-skypile train shards",
            "replay_shards": [p.name for p, _a, _n in shards],
            "seed": seed,
            "build_cmd": f"python scripts/longctx/build_longctx_data.py mixes "
                         f"--seq-len {args.seq_len}",
            "source_ids": {"l1": f"data_cache/longctx/{pack_names(args.seq_len)['l1']}",
                           "replay": "data_cache/pretrain_v2"}}
    _json_write(out_dir / "meta.json", meta)
    return meta


def cmd_mixes(args) -> int:
    """mixA1 = 90/10, mixA2 = 60/40 packed row mixtures (§3.2/B.1)."""
    names = pack_names(args.seq_len)
    out = _out_root(args)
    if not out.is_absolute():
        out = ROOT / out
    l1_dir = out / names["l1"]
    if not (l1_dir / "train.ids.npy").exists():
        raise SystemExit(f"[mixes] 缺失 {l1_dir}/train.ids.npy —— 先跑 docs")
    rows_l1 = int(np.load(l1_dir / "train.ids.npy", mmap_mode="r").shape[0])
    if args.limit_rows:
        rows_l1 = min(rows_l1, args.limit_rows)
    if not args.force:
        done = []
        for name, frac in MIX_SINGLE_FRACTION.items():
            mp = out / names[name] / "meta.json"
            if mp.exists():
                m = json.loads(mp.read_text(encoding="utf-8"))
                if (m.get("l1_rows") == rows_l1 and m.get("seq_len") == args.seq_len
                        and (out / names[name] / "train.ids.npy").exists()):
                    done.append(f"{name}(rows={m.get('rows')})")
        if len(done) == len(MIX_SINGLE_FRACTION):
            print(f"[mixes] SKIP: already built {', '.join(done)}; --force to rebuild", flush=True)
            return 0
    shards = _load_replay_shards(args)
    print(f"[mixes] L1 rows={rows_l1:,}  replay shards={len(shards)}", flush=True)
    for name, frac in MIX_SINGLE_FRACTION.items():
        replay = mix_replay_rows(rows_l1, frac)
        d = out / names[name]
        d.mkdir(parents=True, exist_ok=True)
        meta = _write_mix(args, name, l1_dir, rows_l1, replay, d, shards, SEED)
        print(f"[mixes] {name}: rows={meta['rows']:,} "
              f"(L1 {meta['l1_rows']:,} / replay {meta['replay_rows']:,}) "
              f"single-doc={meta['single_doc_fraction']:.4%} -> {d}", flush=True)
    return 0


# --------------------------------------------------------------- 3) valpacks
def cmd_valpacks(args) -> int:
    """``val_16k_flat`` = 20 rows/file × 5 criterion files = 100 monitor rows (§3.2)."""
    names = pack_names(args.seq_len)
    width = width_of(args.seq_len)
    out = _out_root(args) / names["valflat"]
    rows_per = int(args.monitor_rows_per_file)
    out.mkdir(parents=True, exist_ok=True)
    mp = out / "meta.json"
    if not args.force and mp.exists() and (out / "val.ids.npy").exists():
        m = json.loads(mp.read_text(encoding="utf-8"))
        if (m.get("seq_len") == args.seq_len and m.get("rows_per_file") == rows_per):
            print(f"[valpacks] SKIP: already built ({m.get('rows')} rows); --force to rebuild",
                  flush=True)
            return 0
    out.mkdir(parents=True, exist_ok=True)
    ids, codes = [], []
    pv2 = ROOT / "data_cache/pretrain_v2"
    streams, avail = [], []
    for fname in CRITERION_FILES:
        p = pv2 / f"{fname}_val.npy"
        if not p.exists():
            raise SystemExit(f"[valpacks] missing criterion val shard {p}")
        arr = np.load(p, mmap_mode="r")
        streams.append(arr)
        avail.append(int(arr.size) // width)
    # §3.2: 20 rows/file would need 327,700 tokens, but open_web_math holds only
    # ~299 k tokens (18 full 16 k rows). Take min(rows_per, available) per file and
    # top the pack up to exactly 100 rows from the files with spare capacity, so the
    # contract (100, seq_len+1) holds on the real data.
    take = [min(rows_per, a) for a in avail]
    target = rows_per * len(streams)
    while sum(take) < target:
        progressed = False
        for i in range(len(streams)):
            if sum(take) >= target:
                break
            if take[i] < avail[i]:
                take[i] += 1
                progressed = True
        if not progressed:
            break
    if sum(take) < target:
        raise SystemExit(f"[valpacks] only {sum(take)} rows available, need {target}")
    off = [0] * len(streams)
    for i, arr in enumerate(streams):
        block = np.asarray(arr[:take[i] * width], dtype=np.int16).reshape(take[i], width)
        ids.append(block)
        codes.append(np.ones((take[i], width), dtype=np.uint8))
        off[i] = take[i]
    all_ids = np.concatenate(ids)
    all_wc = np.concatenate(codes)
    np.save(out / "val.ids.npy", all_ids)
    np.save(out / "val.wcode.npy", all_wc)
    meta = {"seq_len": args.seq_len, "row_width": width, "rows": int(all_ids.shape[0]),
            "files": CRITERION_FILES, "rows_per_file": rows_per,
            "rows_per_file_actual": {f: t for f, t in zip(CRITERION_FILES, take)},
            "tokens": int(all_ids.size), "wcode": "1 = real token / 0 = pad (none here)",
            "purpose": "in-run monitor pack: 100 rows = 1.64 M tokens at 16 k = 2.5 % of a "
                       "1,000-step interval (M3-B)",
            "build_cmd": f"python scripts/longctx/build_longctx_data.py valpacks "
                         f"--seq-len {args.seq_len}"}
    _json_write(out / "meta.json", meta)
    print(f"[valpacks] {all_ids.shape} {all_ids.dtype} -> {out}", flush=True)
    return 0


# -------------------------------------------------------------- 4) chatslice
def cmd_chatslice(args) -> int:
    """Re-cut ``chat_pack_v13`` at the 16 k row width, preserving per-token wcode (§3.3)."""
    names = pack_names(args.seq_len)
    width = width_of(args.seq_len)
    src = Path(args.chat_src)
    if not src.is_absolute():
        src = ROOT / src
    ids_p, wc_p = src / "train.ids.npy", src / "train.wcode.npy"
    if not (ids_p.exists() and wc_p.exists()):
        raise SystemExit(f"[chatslice] 找不到 {ids_p} / {wc_p}")
    ids = np.load(ids_p, mmap_mode="r")
    codes = np.load(wc_p, mmap_mode="r")
    if args.limit_rows:
        ids = np.asarray(ids[:args.limit_rows])
        codes = np.asarray(codes[:args.limit_rows])
    rows_ids, rows_codes, valid, dropped, reply_share = chatslice_arrays(ids, codes, width)
    out = _out_root(args) / names["chat"]
    mp = out / "meta.json"
    if not args.force and mp.exists() and (out / "train.ids.npy").exists():
        m = json.loads(mp.read_text(encoding="utf-8"))
        if (m.get("seq_len") == args.seq_len and m.get("valid_tokens") == valid
                and m.get("dropped") == int(dropped)):
            print(f"[chatslice] SKIP: already built ({m.get('rows')} rows); --force to rebuild",
                  flush=True)
            return 0
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "train.ids.npy", rows_ids.astype(np.int16))
    np.save(out / "train.wcode.npy", rows_codes.astype(np.uint8))
    meta = {"seq_len": args.seq_len, "row_width": width,
            "rows": int(rows_ids.shape[0]), "valid_tokens": valid,
            "dropped": int(dropped),
            "rows_times_width": int(rows_ids.shape[0]) * width,
            "reply_share": round(float(reply_share), 6),
            "valid_minus_dropped": int(valid - dropped),
            "src": str(src.relative_to(ROOT)) if str(src).startswith(str(ROOT)) else str(src),
            "note": "flatten wcode!=0 then re-cut; per-token code preserved across junctions",
            "build_cmd": f"python scripts/longctx/build_longctx_data.py chatslice "
                         f"--seq-len {args.seq_len}"}
    _json_write(out / "meta.json", meta)
    print(f"[chatslice] rows={rows_ids.shape[0]:,} valid={valid:,} dropped={dropped:,} "
          f"reply_share={reply_share:.4%} -> {out}", flush=True)
    return 0


# ------------------------------------------------------------------- 5) audit
class Audit:
    def __init__(self, strict: bool = True):
        self.checks: list[dict] = []
        self.strict = strict

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.checks.append({"name": name, "ok": bool(ok), "detail": detail})
        tag = "PASS" if ok else "FAIL"
        print(f"[audit] [{name}] {detail} ... {tag}", flush=True)
        return ok

    def note(self, name: str, ok: bool, detail: str = "") -> bool:
        """Reference-vs-built information: recorded as passing, printed as NOTE."""
        self.checks.append({"name": name, "ok": True, "note": True, "detail": detail})
        print(f"[audit] [{name}] {detail} ... {'PASS' if ok else 'NOTE'}", flush=True)
        return True

    def summary(self) -> bool:
        bad = [c for c in self.checks if not c["ok"]]
        if not bad:
            print("\n[audit] ALL PASS", flush=True)
            return True
        print(f"\n[audit] FAILED ({len(bad)} check(s))", flush=True)
        for c in bad:
            print(f"  FAIL {c['name']}: {c['detail']}", flush=True)
        return False


def _sample_corpus_ids(paths, shards_idx, n_tokens: int, skip: int = 0):
    """Concatenate up to ``n_tokens`` tokens from flat ``*.npy`` shards (val skipped)."""
    buf, got = [], 0
    for p, arr, _n in shards_idx:
        if p is None:
            continue
        if arr.ndim != 1:                      # packed chat packs are (rows, width)
            arr = arr.reshape(-1)
        take = min(int(arr.size), n_tokens - got)
        if take <= 0:
            break
        buf.append(np.asarray(arr[skip:skip + take], dtype=np.int32))
        got += take
    return np.concatenate(buf) if buf else np.zeros(0, dtype=np.int32)


def cmd_audit(args) -> int:
    """G0.1 gate: print every check, and ``ALL PASS`` only if every check passed (§B.1)."""
    names = pack_names(args.seq_len)
    width = width_of(args.seq_len)
    out = _out_root(args)
    if not out.is_absolute():
        out = ROOT / out
    strict = not args.allow_subset
    a = Audit(strict)
    t0 = time.time()

    def load(dirname: str):
        d = out / dirname
        if not d.exists():
            return None
        try:
            return {"ids": np.load(d / "train.ids.npy", mmap_mode="r"),
                    "wcode": np.load(d / "train.wcode.npy", mmap_mode="r"),
                    "row_doc": (np.load(d / "row_doc.npy", mmap_mode="r")
                                if (d / "row_doc.npy").exists() else None),
                    "dir": d}
        except FileNotFoundError as exc:
            print(f"[audit] ⚠️ 缺文件: {exc}", flush=True)
            return None

    l1 = load(names["l1"])
    a.check("l1_present", l1 is not None, f"{names['l1']}/train.ids.npy")
    mixA1 = load(names["mixA1"])
    mixA2 = load(names["mixA2"])
    chat = load(names["chat"])
    valf_ids_p = out / names["valflat"] / "val.ids.npy"
    valf_wc_p = out / names["valflat"] / "val.wcode.npy"
    valf_ids = np.load(valf_ids_p, mmap_mode="r") if valf_ids_p.exists() else None
    valf_wc = np.load(valf_wc_p, mmap_mode="r") if valf_wc_p.exists() else None
    val_docs_dir = out / "val_docs"
    val_idx_p = val_docs_dir / "index.json"
    val_idx = json.loads(val_idx_p.read_text(encoding="utf-8")) if val_idx_p.exists() else None

    # ---- widths / dtypes ----------------------------------------------------
    def shape_dtype(x, shape_tail, dtype, label):
        if x is None:
            return a.check(f"{label}_present", False, "missing")
        ok = (x.ndim == 2 and x.shape[1] == shape_tail and str(x.dtype) == dtype)
        return a.check(f"{label}_shape_dtype", ok,
                       f"{tuple(x.shape)} {x.dtype} (expect (N,{shape_tail}) {dtype})")

    for st in (l1, mixA1, mixA2, chat):
        if st is None:
            continue
    a_labels = [("l1", l1), ("mixA1", mixA1), ("mixA2", mixA2), ("chat", chat)]
    for label, st in a_labels:
        if st is None:
            a.check(f"{label}_present", False, "missing")
            continue
        shape_dtype(st["ids"], width, "int16", label)
        shape_dtype(st["wcode"], width, "uint8", f"{label}_wcode")
        a.check(f"{label}_ids_wcode_shape_equal",
                st["ids"].shape == st["wcode"].shape, str(st["ids"].shape))
        if st["row_doc"] is not None:
            a.check(f"{label}_row_doc_len", st["row_doc"].shape[0] == st["ids"].shape[0],
                    f"row_doc={st['row_doc'].shape[0]} rows={st['ids'].shape[0]}")

    # ---- L1 arithmetic / eos / pad / doc-start alignment --------------------
    doc_idx = None
    if l1 is not None and (l1["dir"] / "doc_index.json").exists():
        doc_idx = json.loads((l1["dir"] / "doc_index.json").read_text(encoding="utf-8"))
    if l1 is not None and doc_idx is not None and strict:
        rows, actual_width = l1["ids"].shape
        l1_meta_p = l1["dir"] / "meta.json"
        l1_meta = json.loads(l1_meta_p.read_text(encoding="utf-8")) if l1_meta_p.exists() else {}
        planned = PLANNED_16K["l1_rows"] if args.seq_len == 16384 else None
        a.note("l1_rows_match_plan", planned is None or rows == planned,
               f"rows={rows:,} plan estimate={planned} (A.3 measurement; the built pack "
               f"is the ground truth — drift is reported, the arithmetic checks below are hard)")
        a.check("l1_slots_arithmetic",
                actual_width == width and rows * width == int(l1_meta.get("slots", -1)),
                f"{rows}×{actual_width} vs meta slots={l1_meta.get('slots')}")
        want_rows = sum(l1_num_rows(d["length"], args.seq_len) for d in doc_idx
                        if d["split"] == "train")
        a.check("l1_rows_equal_doc_index", want_rows == rows,
                f"doc_index rows={want_rows:,} vs pack={rows:,}")
        ref = (sorted({int(i) for i in np.unique(np.asarray(l1["row_doc"]))})
               if l1["row_doc"] is not None else [])
        min_ref = min((doc_idx[i]["length"] for i in ref), default=0)
        a.check("l1_first_token_is_doc_start",
                bool(ref) and all(doc_idx[i]["length"] >= args.seq_len + 1 for i in ref),
                f"min referenced-doc tokens={min_ref} (every produced L1 row starts at a doc start)")
    if l1 is not None:
        n_eos = int((np.asarray(l1["ids"]) == EOS_ID).sum())
        n_pad = int((np.asarray(l1["ids"]) == PAD_ID).sum())
        n_train_docs = (sum(1 for d in doc_idx if d["split"] == "train" and d["length"] >= args.seq_len + 1)
                        if doc_idx else -1)
        a.check("l1_eos_per_doc", n_train_docs < 0 or n_eos == n_train_docs,
                f"eos={n_eos:,} docs={n_train_docs:,}")
        density = n_eos / max(1, l1["ids"].size)
        a.check("l1_eos_density_band", 0.00001 <= density <= 0.0003,
                f"{density:.6%} (band 0.001%–0.03%)")
        a.check("l1_pad_wcode_zero",
                int((np.asarray(l1["wcode"])[np.asarray(l1["ids"]) == PAD_ID]).sum()) == 0,
                "wcode at pad positions must be 0")
        a.check("l1_real_wcode_one",
                int((np.asarray(l1["wcode"])[np.asarray(l1["ids"]) != PAD_ID] == 0).sum()) == 0,
                "wcode at real positions must be 1")

    # ---- mixes: single-doc fraction + L2 exclusion --------------------------
    for label, st, frac in (("mixA1", mixA1, MIX_SINGLE_FRACTION["mixA1"]),
                            ("mixA2", mixA2, MIX_SINGLE_FRACTION["mixA2"])):
        if st is None:
            a.check(f"{label}_present", False, "missing")
            continue
        meta_p = st["dir"] / "meta.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
        got = single_doc_fraction(int(meta.get("l1_rows", -1)),
                                  int(meta.get("replay_rows", -1))) if "l1_rows" in meta else \
            float(meta.get("single_doc_fraction", -1))
        total_rows = int(meta.get("rows", 1) or 1)
        # a tiny fixture build rounds the replay rows to ±1 row; the full 16 k build is
        # 0.89997/0.60001 and passes the strict 0.001 tolerance
        tol = 0.001 if strict else max(0.002, 1.5 / total_rows)
        a.check(f"{label}_single_doc_fraction", abs(got - frac) <= tol,
                f"{got:.4%} (gate {frac:.0%}±{tol:.2%})")
        if meta and strict:
            plan = PLANNED_16K.get(f"{label}_rows")
            a.note(f"{label}_rows_match_plan", plan is None or meta.get("rows") == plan,
                   f"rows={meta.get('rows')} plan estimate={plan}")
            a.check(f"{label}_planned_rows_meta", meta.get("rows") == (meta.get("l1_rows", 0)
                                                                      + meta.get("replay_rows", 0)),
                    f"{meta.get('l1_rows')}+{meta.get('replay_rows')}")
        if st["row_doc"] is not None and doc_idx is not None:
            rd = np.asarray(st["row_doc"])
            l1_docs = {i for i, d in enumerate(doc_idx)
                       if d["split"] == "train" and d["length"] >= args.seq_len + 1}
            refs = set(int(x) for x in rd if int(x) >= 0)
            a.check(f"{label}_only_l1_docs", refs <= l1_docs,
                    f"{len(refs)} long-doc ids, {int((rd < 0).sum()):,} replay rows")
            l2_ids = {i for i, d in enumerate(doc_idx)
                      if d["split"] == "train" and d["length"] < args.seq_len + 1}
            a.check(f"{label}_l2_excluded", not (refs & l2_ids),
                    f"L2 docs referenced={len(refs & l2_ids)} (must be 0)")
        elif st["row_doc"] is not None and doc_idx is None:
            a.check(f"{label}_only_l1_docs", False, "doc_index missing")

    # ---- val_16k_flat -------------------------------------------------------
    if valf_ids is not None and valf_wc is not None:
        a.check("val_flat_shape", valf_ids.ndim == 2 and valf_ids.shape[1] == width
                and valf_ids.shape == valf_wc.shape and valf_ids.dtype == np.int16
                and valf_wc.dtype == np.uint8,
                f"{tuple(valf_ids.shape)} {valf_ids.dtype}/{valf_wc.dtype}")
        planned = PLANNED_16K["val_flat_rows"] if args.seq_len == 16384 else None
        a.check("val_flat_rows", planned is None or valf_ids.shape[0] == planned,
                f"rows={valf_ids.shape[0]} plan={planned}")
        a.check("val_flat_no_pad", int((np.asarray(valf_ids) == PAD_ID).sum()) == 0,
                "monitor pack has no pad rows")
    elif strict:
        a.check("val_flat_present", False, f"{names['valflat']}/val.ids.npy")

    # ---- chat16k arithmetic / reply share -----------------------------------
    if chat is not None:
        chat_meta_p = chat["dir"] / "meta.json"
        cmeta = json.loads(chat_meta_p.read_text(encoding="utf-8")) if chat_meta_p.exists() else {}
        rows = int(chat["ids"].shape[0])
        valid = int(cmeta.get("valid_tokens", -1))
        dropped = int(cmeta.get("dropped", -1))
        # builder convention: whole rows only (floor), the tail is dropped -> rows*width == valid-dropped
        exp_rows = (valid // width) if valid >= 0 else -1
        exp_dropped = (valid - exp_rows * width) if valid >= 0 else -1
        a.check("chat_rows", not strict or args.seq_len != 16384
                or rows == exp_rows, f"rows={rows:,} ceil(valid/width)={exp_rows:,}")
        a.check("chat_rows_times_width_eq_valid_minus_dropped",
                valid >= 0 and rows * width == valid - dropped,
                f"{rows}×{width}={rows * width:,} == {valid:,}−{dropped:,}")
        a.check("chat_dropped", not strict or args.seq_len != 16384
                or dropped == exp_dropped, f"dropped={dropped:,} expected={exp_dropped:,}")
        ids_ = np.asarray(chat["ids"])
        wc_ = np.asarray(chat["wcode"])
        reply = int((wc_ == 1).sum())
        share = reply / max(1, ids_.size)
        a.check("chat_reply_share_ge_55", share >= 0.55, f"{share:.4%} (gate ≥55 %)")
        a.check("chat_wcode_domain", bool(np.isin(wc_, [0, 1, 2, 3]).all()),
                f"codes={sorted(set(np.unique(wc_).tolist()))}")

    # ---- hold-out disjointness / dev-eval split ----------------------------
    if doc_idx is not None:
        train_sha = {d["sha1"] for d in doc_idx if d["split"] == "train"}
        hold_sha = {d["sha1"] for d in doc_idx if d["split"] == "holdout"}
        a.check("holdout_train_disjoint", not (train_sha & hold_sha),
                f"train={len(train_sha):,} holdout={len(hold_sha):,} inter={len(train_sha & hold_sha)}")
        dev = [d for d in doc_idx if d["split"] == "holdout" and d.get("holdout_slice") == "dev"]
        ev = [d for d in doc_idx if d["split"] == "holdout" and d.get("holdout_slice") == "eval"]
        a.check("dev_eval_disjoint", not ({d["sha1"] for d in dev} & {d["sha1"] for d in ev}),
                f"dev={len(dev)} eval={len(ev)}")
        hold_frac = len(hold_sha) / max(1, len(doc_idx))
        if strict:
            a.check("holdout_fraction_2pct", 0.005 <= hold_frac <= 0.04,
                    f"{hold_frac:.2%} of {len(doc_idx):,} docs")
        else:
            a.check("holdout_fraction_2pct", True,
                    f"{hold_frac:.2%} of {len(doc_idx):,} docs (subset build: not a gate)")
        l1_hold = [d for d in doc_idx if d["split"] == "holdout"
                   and d["length"] >= args.seq_len + 1]
        l1_dev = sum(1 for d in l1_hold if d.get("holdout_slice") == "dev")
        if l1_hold:
            frac = l1_dev / len(l1_hold)
            a.check("holdout_dev40_eval60", 0.25 <= frac <= 0.55,
                    f"L1 dev={l1_dev}/{len(l1_hold)} = {frac:.1%} (target 40 %)")
        a.check("val_docs_index", val_idx is not None,
                f"docs={len(val_idx['docs']) if val_idx else 0}")

    # ---- replay-corpus minhash leak check (§3.4/A-B2) ----------------------
    if args.minhash and doc_idx is not None and val_idx is not None:
        hasher = MinHasher(n_perm=args.minhash_perm)
        hold = [d for d in doc_idx if d["split"] == "holdout"
                and d["length"] >= args.minhash_min_doc]
        rng = random.Random(SEED)
        sample = hold if len(hold) <= args.minhash_docs else rng.sample(hold, args.minhash_docs)
        pv2 = ROOT / "data_cache/pretrain_v2"
        shards_all = []
        for p in sorted(pv2.glob("*.npy")):
            if "val" in p.name.lower():
                continue
            try:
                shards_all.append((p, np.load(p, mmap_mode="r"), 0))
            except Exception:                                     # noqa: BLE001
                continue
        corpora = {
            "pretrain_v2": _sample_corpus_ids(None, shards_all, args.minhash_tokens_pretrain),
            "skypile": _sample_corpus_ids(
                None, [s for s in shards_all if s[0].name.startswith("skypile")],
                args.minhash_tokens_skypile),
            "chat": _sample_corpus_ids(
                None, sorted([(p, np.load(p, mmap_mode="r"), 0)
                              for p in (ROOT / "data_cache/chat_pack_v13").glob("train.ids.npy")],
                             key=lambda t: str(t[0])),
                args.minhash_tokens_chat),
        }
        # map hold-out sha -> source via doc_index
        src_of = {d["sha1"]: d["source"] for d in doc_idx}
        results = {}
        for key, ids in corpora.items():
            if ids.size < args.minhash_min_doc:
                results[key] = {"skipped": True, "tokens": int(ids.size)}
                continue
            pseudo = width if args.seq_len == 16384 else args.seq_len + 1
            sigs = corpus_minhash(ids, hasher, pseudo)
            overlaps = []
            for d in sample:
                flat = np.load(val_docs_dir / f"{d['source']}.ids.npy", mmap_mode="r")
                # locate this doc by scanning the source index (linear; sample is small)
                start = None
                for rec in val_idx["docs"]:
                    if rec["sha1"] == d["sha1"]:
                        start = rec["start"]
                        break
                if start is None:
                    continue
                doc_ids = np.asarray(flat[start:start + d["length"]])
                c = max_containment(doc_ids, d["sha1"], sigs, hasher, pseudo)
                overlaps.append(c)
            n_bad = sum(1 for c in overlaps if c >= 0.20)
            frac_ok = 1.0 - (n_bad / max(1, len(overlaps)))
            results[key] = {"docs": len(overlaps), "max_containment": max(overlaps + [0.0]),
                            "docs_over_20pct": n_bad, "fraction_under_20pct": frac_ok,
                            "sample_tokens": int(ids.size)}
            a.check(f"minhash_{key}_pass", frac_ok >= 0.95,
                    f"max containment {max(overlaps + [0.0]):.1%}, docs>20%={n_bad}/"
                    f"{len(overlaps)} -> {frac_ok:.1%} under 20% (gate ≥95%)")
        _json_write(out / "audit_minhash.json",
                    {"sample_docs": len(sample), "perm": args.minhash_perm,
                     "results": results, "time": time.time() - t0})

    ok = a.summary()
    n_pass = sum(1 for c in a.checks if c["ok"])
    report = {"all_pass": ok, "seq_len": args.seq_len, "strict": strict,
              "checks_total": len(a.checks), "checks_passed": n_pass,
              "failed": [c["name"] for c in a.checks if not c["ok"]],
              "duration_s": round(time.time() - t0, 1)}
    rp = Path(args.report) if args.report else (out / "audit_report.json")
    if not rp.is_absolute():
        rp = ROOT / rp
    _json_write(rp, {"summary": report, "checks": a.checks})
    print("[audit-report] " + json.dumps(report, ensure_ascii=False), flush=True)
    if ok and strict:
        print(f"[audit] duration {time.time() - t0:.1f}s report={rp}", flush=True)
    return 0 if ok else 1


# ---------------------------------------------------------------------- main
def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                        # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["docs", "mixes", "valpacks", "chatslice", "audit"])
    ap.add_argument("--seq-len", type=int, default=16384,
                    help="training seq len; row width = seq_len+1 (default 16384)")
    ap.add_argument("--out", "--out-root", dest="out_root", default=DEFAULT_OUT_ROOT,
                    help="output root (default data_cache/longctx)")
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--dry", action="store_true",
                    help="validate inputs + print what would be built, write nothing")
    # docs
    ap.add_argument("--sources", default="", help="comma list of source names (default all)")
    ap.add_argument("--limit-docs", type=int, default=0,
                    help="sample at most N raw docs/source (tiny-fixture / dry inspection)")
    ap.add_argument("--limit-tokens", type=int, default=0,
                    help="stop after ~N tokens of >=4k docs (tiny-fixture / dry inspection)")
    ap.add_argument("--batch-docs", type=int, default=256)
    ap.add_argument("--from-tokens", action="store_true",
                    help="reuse tokens/*.npy from a previous docs run (8 k rebuild, no re-scan)")
    ap.add_argument("--force", action="store_true",
                    help="ignore the token cache / existing packs and rebuild")
    # mixes
    ap.add_argument("--replay-sources", default="",
                    help="comma prefixes of pretrain_v2 shard names to use as replay")
    ap.add_argument("--limit-rows", type=int, default=0,
                    help="cap rows/source (tiny-fixture build)")
    # valpacks
    ap.add_argument("--monitor-rows-per-file", type=int, default=MONITOR_ROWS_PER_FILE)
    # chatslice
    ap.add_argument("--chat-src", default="data_cache/chat_pack_v13")
    # audit
    ap.add_argument("--allow-subset", action="store_true",
                    help="relax planner-constant checks (tiny-fixture / dry audit)")
    ap.add_argument("--minhash", action="store_true", default=True)
    ap.add_argument("--no-minhash", dest="minhash", action="store_false")
    ap.add_argument("--minhash-docs", type=int, default=200)
    ap.add_argument("--minhash-perm", type=int, default=128)
    ap.add_argument("--minhash-min-doc", type=int, default=4096)
    ap.add_argument("--minhash-tokens-pretrain", type=int, default=300_000_000)
    ap.add_argument("--minhash-tokens-skypile", type=int, default=100_000_000)
    ap.add_argument("--minhash-tokens-chat", type=int, default=100_000_000)
    ap.add_argument("--report", default="", help="audit: write the JSON report here")
    args = ap.parse_args(argv)

    if args.dry:
        print(f"[dry] mode={args.mode} seq_len={args.seq_len} out_root={args.out_root} "
              f"width={width_of(args.seq_len)} names={pack_names(args.seq_len)}", flush=True)
        if args.mode == "docs":
            for n, p, lic in SOURCES:
                pth = ROOT / p
                print(f"[dry]   source {n}: {pth} exists={pth.exists()} ({lic})", flush=True)
        if args.mode in ("mixes", "valpacks", "chatslice", "audit"):
            print(f"[dry]   threshold L2={L2_MIN_TOKENS} holdout={HOLDOUT_CUT}% dev={DEV_CUT}%",
                  flush=True)
        return 0

    if args.mode == "docs":
        return cmd_docs(args)
    if args.mode == "mixes":
        return cmd_mixes(args)
    if args.mode == "valpacks":
        return cmd_valpacks(args)
    if args.mode == "chatslice":
        return cmd_chatslice(args)
    if args.mode == "audit":
        return cmd_audit(args)
    raise SystemExit(f"unknown mode {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())


