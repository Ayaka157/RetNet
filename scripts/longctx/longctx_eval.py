"""Long-context evaluator — PLAN_v2 §8 (single source of truth) and §8.3.

Everything here is measured with **γ pinned to fp32** (§8.0/B2). ``from_pretrained(dtype=bf16)``
round-trips the per-head decay through bf16 (0.9999 -> 1.0 at ulp 0.0039), so a bf16
evaluator would measure a *different* decay function than the fp32-trained model. The
loader therefore (1) loads the model bf16, (2) **reloads every ``blocks.*.msr.gamma``
from ``model.safetensors`` as fp32 and pins it** (the ``reload_gates_fp32`` pattern),
(3) asserts the reloaded values equal the checkpoint / ``gamma_manifest.json`` values,
and only then moves the model to the device.

Metrics (§8.1):

* ``--criterion``  2 k 5-file criterion, 4,454,400 tokens. Reports the fp32-γ number
                  **and** the explicitly labelled ``repair_comparable`` bf16-γ number.
* ``--bypos``      within-document by-position loss at S ∈ ``--seqs`` (4 k/8 k/16 k,
                  32 k zero-shot). Rows are cut inside one hold-out document, never
                  across. Aggregate **per document first**, then a document-cluster
                  bootstrap 95 % CI; long-tail = last 25 % of positions; slope =
                  last bucket − first bucket. Sources with <10 windows are pooled.
* ``--ctx``        the flat-window ``Δ_ablate``/``Δ_marginal`` from
                  ``scripts.repair.plan_eval`` — reported as a **labelled proxy only**
                  (M5-B); the gate metric is the within-document two-arm Δ_marginal.
* ``--needle``     needle-in-haystack, 120 items/depth at 16 k (depths 0.1/0.5/0.9),
                  70 % zh / 30 % en, one pre-registered primary endpoint (16 k digit
                  accuracy, pooled depths, languages equal-weighted, eval slice,
                  item-level paired 95 % CI), null arm, Holm-adjusted secondary cells.
* ``two-arm``      within-document Δ_marginal_long at 16 k: CE(512-token arm) −
                  CE(S−256-token arm), both scoring the last 256 positions.
* ``--gamma-revert-to``  G4 control: same weights with only the calibrated heads'
                  γ reverted to the C-end values (§8.2(g)).

Output: one JSON record per invocation appended to ``logs/longctx/longctx_eval.jsonl``
(default). ``--baseline TAG|file.jsonl`` supplies the paired baseline (the G1/P0 record
with the same item keys) for Δ and the paired CI.

Usage (§8.2):

    python scripts/longctx/longctx_eval.py --model checkpoints/longctx/base_c1 \\
        --tag g1_cal_c1 --criterion --dev-slice --gamma-fp32
    python scripts/longctx/longctx_eval.py --model checkpoints/longctx/gates/g3_10800 \\
        --tag g3 --eval-slice --criterion --bypos --ctx \\
        --seqs 4096,8192,16384 --needle --needle-items 120 --gamma-fp32
    python scripts/longctx/longctx_eval.py --model checkpoints/longctx/run1 \\
        --tag g4_gamma_revert --gamma-revert-to checkpoints/retnet_500m_repair_heldout \\
        --bypos --seqs 16384 --needle --needle-items 120
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ["RETNET_FAST_CHUNKWISE"] = "1"          # must be set before retnet_hf import

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                                             # noqa: E402

#: §B.3 / PLAN_v1 A.3: measured ids of " 0".." 9" on this tokenizer
DIGIT_IDS = [1907, 378, 752, 918, 1130, 1124, 1357, 1459, 1516, 1525]
NEEDLE_TEXT = {"zh": "【重要提示】保险箱密码是 4 8 3 7 1。",
               "en": "IMPORTANT: the safe passcode is 4 8 3 7 1."}
QUERY_TEXT = {"zh": "\n问题：保险箱密码是多少？\n答案：保险箱密码是",
              "en": "\nQuestion: What is the safe passcode?\nAnswer: The safe passcode is"}
GAMMA_SUFFIX = ".msr.gamma"
LONGTAIL_BUCKETS = 2                                  # last 25 % of 8 buckets
N_BUCKETS = 8
DEFAULT_LANG_WEIGHTS = {"zh": 0.7, "en": 0.3}
DEFAULT_VAL_DOCS = "data_cache/longctx/val_docs"
DEFAULT_OUT = "logs/longctx/longctx_eval.jsonl"
DEFAULT_MANIFEST_CANDIDATES = [
    "checkpoints/longctx/gamma_manifest.json",
    "checkpoints/longctx/base_c1/gamma_manifest.json",
]


# ============================================================== small statistics
def bootstrap_ci(values, n_boot: int = 1000, seed: int = 1234,
                 alpha: float = 0.05, stat=np.mean) -> tuple[float, float]:
    """Percentile bootstrap CI of ``stat(values)`` (deterministic)."""
    a = np.asarray(list(values), dtype=np.float64)
    if a.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    stats = stat(a[idx], axis=1)
    return (float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2)))


def paired_bootstrap_ci(deltas, n_boot: int = 2000, seed: int = 1234,
                        alpha: float = 0.05) -> dict:
    """Paired item-level bootstrap: Δ, 95 % CI, and a two-sided bootstrap p-value."""
    d = np.asarray(list(deltas), dtype=np.float64)
    if d.size == 0:
        return {"delta": float("nan"), "ci": [float("nan"), float("nan")],
                "p_value": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    delta = float(d.mean())
    lo, hi = float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
    p = float(2 * min((means <= 0).mean(), (means >= 0).mean()))
    return {"delta": delta, "ci": [lo, hi], "p_value": min(1.0, p), "n": int(d.size)}


def holm_adjust(pvals: list[float]) -> list[float]:
    """Holm–Bonferroni step-down adjusted p-values (same order as the input)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    out = [1.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        adj = (m - rank) * float(pvals[i])
        running = max(running, min(1.0, adj))
        out[i] = running
    return out


def windows_per_doc(length: int, seq_len: int) -> int:
    """``floor(n/(S+1))`` within-document windows for a document of ``n`` tokens."""
    return max(0, int(length) // (int(seq_len) + 1))


def two_arm_slices(seq_len: int, tail: int = 256, arm_a: int = 512) -> dict:
    """§8.1(d) geometry: arm A = ``x[S-arm_a:]`` @ offset S-arm_a; arm B = ``x[tail:S]``."""
    s = int(seq_len)
    return {"tail": tail, "arm_a_start": s - arm_a, "arm_b_start": tail,
            "arm_a_len": arm_a, "arm_b_len": s - tail,
            "tail_label_start": s - tail}


def aggregate_by_document(doc_bucket_rows: list[list[float] | np.ndarray]) -> np.ndarray:
    """Equal-weight prompt over documents: ``mean_d(mean_w(bucket CE))``.

    Per-document aggregation first is what makes the CI a *document*-cluster bootstrap
    (A-minor fix): 16 k windows of the same document are correlated, so counting them
    as independent samples would understate the CI.
    """
    per_doc = [np.asarray(x, dtype=np.float64).mean(axis=0)
               for x in doc_bucket_rows if np.asarray(x).size]
    if not per_doc:
        return np.zeros(N_BUCKETS)
    return np.stack(per_doc).mean(axis=0)


def long_tail(profile) -> float:
    p = np.asarray(profile, dtype=np.float64)
    return float(p[-LONGTAIL_BUCKETS:].mean())


def slope(profile) -> float:
    p = np.asarray(profile, dtype=np.float64)
    return float(p[-1] - p[0])


# ============================================================== γ fp32 pinning
def _state_gamma(model_dir: str | Path) -> dict:
    """Read only ``*.msr.gamma`` tensors from a checkpoint as fp32 (no full load)."""
    from safetensors.torch import load_file
    d = Path(model_dir)
    if not d.is_absolute():
        d = ROOT / d
    files = sorted(d.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"[eval] {d} 下没有 *.safetensors")
    sd = {}
    for f in files:
        sd.update(load_file(str(f)))
    return {k: v.float() for k, v in sd.items() if k.endswith(GAMMA_SUFFIX)}


def cast_gamma_bf16(model) -> int:
    """Emulate the repair's bf16-γ evaluator (only for the labelled repair-comparable 2 k number)."""
    import torch
    n = 0
    for name, p in model.named_parameters():
        if name.endswith(GAMMA_SUFFIX):
            p.data = p.data.to(torch.bfloat16)
            n += 1
    return n


def pin_gamma_fp32(model) -> int:
    n = 0
    for name, p in model.named_parameters():
        if name.endswith(GAMMA_SUFFIX):
            p.data = p.data.to(__import__("torch").float32)
            p.requires_grad_(False)
            n += 1
    return n


def reload_gamma_fp32(model, model_dir) -> dict:
    """The §8.0/B2 pin: exact fp32 γ from ``model.safetensors``, then pinned."""
    import torch
    sd = _state_gamma(model_dir)
    if not sd:
        raise SystemExit(f"[eval] {model_dir} 里没有 γ 张量")
    # 2026-10-28 Lead fix: do NOT route through load_state_dict — the model parameters may be bf16
    # at this point (cast_gamma_bf16 ran for the repair-comparable number), so load_state_dict would
    # round the fp32 γ into bf16 (0.99995 -> 1.0) and the exact reload assert below would fail.
    params = dict(model.named_parameters())
    for name, val in sd.items():
        p = params.get(name)
        if p is None:
            continue
        p.data = val.detach().to(device=p.device, dtype=torch.float32)
        p.requires_grad_(False)
        assert torch.equal(p.data.detach().cpu(), val.detach().cpu()), f"{name} fp32 reload mismatch"
    # manifest assertion (§8.0: "assert γ == manifest values")
    man = None
    for cand in [Path(model_dir) / "gamma_manifest.json",
                 *[ROOT / c for c in DEFAULT_MANIFEST_CANDIDATES]]:
        if Path(cand).exists():
            man = json.loads(Path(cand).read_text(encoding="utf-8"))
            break
    n_checked = 0
    if man is not None:
        by_key = {}
        for c in man.get("changes", []):
            by_key.setdefault(c["key"], {})[int(c["head"])] = float(c["after"])
        for name, p in model.named_parameters():
            if not name.endswith(GAMMA_SUFFIX) or name not in by_key:
                continue
            for h, after in sorted(by_key[name].items()):
                if abs(float(p.data[h]) - after) > 1e-7:
                    raise SystemExit(f"[eval] REFUSED: {name}[{h}]={float(p.data[h]):.9f} "
                                     f"!= manifest {after:.9f}")
                n_checked += 1
    return {"dtype": "float32", "tensors": len(sd), "n_heads_checked_vs_manifest": n_checked,
            "manifest": str(man.get("dst")) if man else None}


def revert_gamma_from(model, revert_to, manifest_path=None, model_dir=None) -> dict:
    """G4 control: copy only the calibrated heads' C-end fp32 γ into the model."""
    import torch
    src_sd = _state_gamma(revert_to)
    man_path = None
    for cand in ([manifest_path] if manifest_path else []) + [
            (Path(model_dir) / "gamma_manifest.json") if model_dir else None,
            *[ROOT / c for c in DEFAULT_MANIFEST_CANDIDATES]]:
        if cand and Path(cand).exists():
            man_path = Path(cand)
            break
    heads_by_key: dict[str, set[int]] = {}
    if man_path is not None:
        man = json.loads(man_path.read_text(encoding="utf-8"))
        for c in man.get("changes", []):
            if c.get("changed"):
                heads_by_key.setdefault(c["key"], set()).add(int(c["head"]))
    else:
        # no manifest: fall back to any head that differs from the revert-to checkpoint
        for name, p in model.named_parameters():
            if name.endswith(GAMMA_SUFFIX) and name in src_sd:
                diff = (p.data.cpu().to(torch.float64) != src_sd[name].cpu().to(torch.float64))
                heads_by_key[name] = set(int(i) for i in diff.nonzero().flatten())
        print("[eval] WARNING --gamma-revert-to without manifest: reverted every γ head that "
              "differs from the C-end checkpoint", flush=True)
    n_reverted = 0
    for name, p in model.named_parameters():
        if not name.endswith(GAMMA_SUFFIX):
            continue
        if name in src_sd:
            heads = heads_by_key.get(name, set())
            for h in sorted(heads):
                p.data[h] = src_sd[name][h].to(p.data.dtype)
                n_reverted += 1
    return {"reverted_heads": n_reverted, "layers": len(heads_by_key),
            "manifest": str(man_path) if man_path else None}


def load_model(model_dir: str, device: str = "cpu", gamma_fp32: bool = True,
               gamma_revert_to: str | None = None, gamma_manifest: str | None = None):
    """bf16 model -> fp32 γ reload/pin -> (optional revert) -> .to(device).eval()."""
    import torch
    from retnet_hf import RetNetForCausalLM
    t0 = time.time()
    m = RetNetForCausalLM.from_pretrained(str(model_dir), dtype=torch.bfloat16)
    m.config.mode = "chunkwise"
    m.config.chunk_size = 128
    info = {"model": str(model_dir), "device": device, "weights": "bf16"}
    if gamma_fp32:
        info["gamma"] = reload_gamma_fp32(m, model_dir)
    if gamma_revert_to:
        info["gamma_revert"] = revert_gamma_from(m, gamma_revert_to, gamma_manifest,
                                                 model_dir=model_dir)
        info["gamma"]["dtype"] = "float32 (reverted heads)"
    import torch as _torch
    for name, p in m.named_parameters():
        if name.endswith(GAMMA_SUFFIX):
            p.requires_grad_(False)
            info.setdefault("gamma_dtype_seen", str(p.dtype))
    m = m.to(device).eval()
    total = sum(p.numel() for p in m.parameters())
    nz = sum(int((p != 0).sum()) for p in m.parameters())
    info.update({"params": total, "live_ratio": nz / total, "load_s": round(time.time() - t0, 1)})
    print(f"[eval] load {model_dir} dev={device} weights=bf16 "
          f"γ={info.get('gamma_dtype_seen', '?')} live={nz / total:.6f} "
          f"({info['load_s']}s)", flush=True)
    return m, info


# ============================================================== data (val_docs)
def load_val_docs(root: str = DEFAULT_VAL_DOCS) -> dict:
    """Load ``val_docs`` (the 2 % document-hash hold-out) written by the data builder."""
    d = Path(root)
    if not d.is_absolute():
        d = ROOT / d
    idx_p = d / "index.json"
    if not idx_p.exists():
        raise SystemExit(f"[eval] 缺少 {idx_p} —— 先跑 build_longctx_data.py docs")
    idx = json.loads(idx_p.read_text(encoding="utf-8"))
    arrays = {}
    for name, meta in idx["sources"].items():
        arrays[name] = np.load(d / meta["file"], mmap_mode="r")
    return {"root": d, "index": idx, "arrays": arrays}


def select_docs(val: dict, slice_name: str) -> list[dict]:
    """Filter hold-out documents by dev/eval/all **and** the language of the source."""
    docs = []
    for rec in val["index"]["docs"]:
        s = rec.get("split", "eval")
        if slice_name == "dev" and s != "dev":
            continue
        if slice_name == "eval" and s != "eval":
            continue
        lang = "zh" if rec["source"] == "wikisource_zh" else "en"
        docs.append({**rec, "lang": lang})
    return docs


def _doc_ids(val: dict, rec: dict) -> np.ndarray:
    arr = val["arrays"][rec["source"]]
    return np.asarray(arr[rec["start"]:rec["start"] + rec["length"]], dtype=np.int64)


def build_doc_windows(val: dict, docs: list[dict], seq_len: int,
                      max_windows_per_source: int = 60) -> list[dict]:
    """Cut within-document windows of exactly ``seq_len+1`` tokens; deterministic caps."""
    out, per_src = [], {}
    width = seq_len + 1
    for rec in sorted(docs, key=lambda r: (r["source"], r["sha1"])):
        n = windows_per_doc(rec["length"], seq_len)
        if n <= 0:
            continue
        src = rec["source"]
        if max_windows_per_source and per_src.get(src, 0) >= max_windows_per_source:
            continue
        take = n
        if max_windows_per_source:
            take = min(n, max_windows_per_source - per_src.get(src, 0))
        ids = _doc_ids(val, rec)
        for w in range(take):
            start = w * width
            out.append({"doc": rec["sha1"], "source": src, "lang": rec["lang"],
                        "window": w, "ids": ids[start:start + width]})
        per_src[src] = per_src.get(src, 0) + take
    return out


# ============================================================== criterion (§8.1a)
def eval_criterion(model, device: str, batch: int = 2, max_windows: int = 0,
                   files: list[str] | None = None) -> dict:
    """2 k criterion via ``plan_eval._windows``/``_ce_from_logits`` (single source)."""
    import torch
    from scripts.repair.plan_eval import CRITERION, _ce_from_logits, _windows
    names = files or CRITERION
    tok_total, loss_sum, rows = 0, 0.0, []
    with torch.inference_mode():
        for name in names:
            x_np, n_total, n_used = _windows(name, 2048, max_windows, "all")
            x = torch.from_numpy(x_np[:, :-1]).to(device)
            y = torch.from_numpy(x_np[:, 1:]).to(device)
            tot, cnt = 0.0, 0
            for i in range(0, x.shape[0], batch):
                logits = model._forward_hidden(x[i:i + batch], mode="chunkwise",
                                               chunk_size=128)
                ce = _ce_from_logits(logits, y[i:i + batch])
                tot += float(ce.double().sum())
                cnt += ce.numel()
            file_loss = tot / max(1, cnt)
            rows.append({"file": name, "loss": file_loss, "tokens": cnt,
                         "windows_total": n_total, "windows_used": n_used})
            loss_sum += tot
            tok_total += cnt
            print(f"[eval] criterion {name:26s} loss={file_loss:.4f} windows={n_used}",
                  flush=True)
    return {"loss": loss_sum / max(1, tok_total), "tokens": tok_total, "per_file": rows}


# ============================================================== by-position (§8.1b)
def eval_bypos(model, val: dict, docs: list[dict], seq_len: int, device: str,
               batch: int = 2, max_windows_per_source: int = 60,
               n_boot: int = 1000) -> dict:
    """Within-document by-position loss: 8 buckets, per-doc aggregation + doc-cluster CI."""
    import torch
    # Lead fix 2026-10-28: eval_bypos used the shared CE helper without importing it (NameError on
    # the first by-position run); import from the single source (plan_eval) at call time.
    from scripts.repair.plan_eval import _ce_from_logits
    windows = build_doc_windows(val, docs, seq_len, max_windows_per_source)
    if not windows:
        return {"seq_len": seq_len, "windows": 0}
    n_boot = int(n_boot)
    per = seq_len // N_BUCKETS
    bucket_rows: dict[str, list[np.ndarray]] = {}
    n_win_per_src: dict[str, int] = {}
    with torch.inference_mode():
        for i in range(0, len(windows), batch):
            chunk = windows[i:i + batch]
            x = torch.from_numpy(np.stack([w["ids"][:-1] for w in chunk])).to(device)
            y = torch.from_numpy(np.stack([w["ids"][1:] for w in chunk])).to(device)
            logits = model._forward_hidden(x, mode="chunkwise", chunk_size=128)
            ce = _ce_from_logits(logits, y).double().cpu().numpy()          # [B, S]
            for b, w in enumerate(chunk):
                prof = np.array([ce[b, k * per:(k + 1) * per].mean()
                                 for k in range(N_BUCKETS)])
                bucket_rows.setdefault(w["doc"], []).append(prof)
                n_win_per_src[w["source"]] = n_win_per_src.get(w["source"], 0) + 1
    profile = aggregate_by_document(list(bucket_rows.values()))
    lt, sl = long_tail(profile), slope(profile)
    docs_profiles = [np.stack(v).mean(axis=0) for v in bucket_rows.values()]
    rng = np.random.default_rng(1234)
    boot_lt, boot_sl = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(docs_profiles), size=len(docs_profiles))
        p = np.stack([docs_profiles[j] for j in idx]).mean(axis=0)
        boot_lt.append(long_tail(p))
        boot_sl.append(slope(p))
    return {
        "seq_len": seq_len, "windows": len(windows), "documents": len(bucket_rows),
        "windows_per_source": n_win_per_src,
        "buckets": [round(float(v), 6) for v in profile],
        "long_tail": round(lt, 6), "slope": round(sl, 6),
        "long_tail_ci95": [round(float(v), 6) for v in
                           (np.quantile(boot_lt, 0.025), np.quantile(boot_lt, 0.975))],
        "slope_ci95": [round(float(v), 6) for v in
                       (np.quantile(boot_sl, 0.025), np.quantile(boot_sl, 0.975))],
        "aggregation": "per-document mean first; document-cluster bootstrap 1000x",
        "long_tail_def": f"mean of last {LONGTAIL_BUCKETS}/{N_BUCKETS} buckets",
    }


def eval_two_arm(model, val: dict, docs: list[dict], seq_len: int, device: str,
                 batch: int = 1, max_windows_per_source: int = 40) -> dict:
    """§8.1(d) within-document two-arm Δ_marginal_long (the 16 k gate metric)."""
    import torch
    from scripts.repair.plan_eval import _ce_from_logits
    g = two_arm_slices(seq_len)
    if g["arm_a_start"] < 0 or g["arm_b_start"] >= g["tail_label_start"]:
        return {"seq_len": seq_len, "error": "geometry invalid"}
    windows = build_doc_windows(val, docs, seq_len, max_windows_per_source)
    if not windows:
        return {"seq_len": seq_len, "windows": 0}
    ce_a_sum, ce_b_sum, n_used = 0.0, 0.0, 0
    with torch.inference_mode():
        for i in range(0, len(windows), batch):
            chunk = windows[i:i + batch]
            ids = np.stack([w["ids"] for w in chunk])
            x = torch.from_numpy(ids[:, :-1]).to(device)
            y = torch.from_numpy(ids[:, 1:]).to(device)
            tail_y = y[:, g["tail_label_start"]:]
            lg_a = model._forward_hidden(x[:, g["arm_a_start"]:], mode="chunkwise",
                                         offset=g["arm_a_start"], chunk_size=128)
            # Lead fix 2026-10-28: arm B must score the SAME last-256 labels with the full context.
            # The old code fed x[256:S-256] (offset 256), whose last 256 logits predict labels
            # S-511..S-256 while tail_y is S-256..S-1 -> a 256-token misalignment that produced
            # CE ~= log(V) and made delta_marginal_long spuriously ≈ -8.5.
            lg_b = model._forward_hidden(x, mode="chunkwise", offset=0, chunk_size=128)
            ce_a = _ce_from_logits(lg_a[:, -g["tail"]:], tail_y).double().mean().item()
            ce_b = _ce_from_logits(lg_b[:, -g["tail"]:], tail_y).double().mean().item()
            ce_a_sum += ce_a * len(chunk)
            ce_b_sum += ce_b * len(chunk)
            n_used += len(chunk)
    if n_used == 0:
        return {"seq_len": seq_len, "windows": 0}
    ce_a, ce_b = ce_a_sum / n_used, ce_b_sum / n_used
    return {"seq_len": seq_len, "windows": n_used, "ce_arm_a_512": round(ce_a, 6),
            "ce_arm_b_S_minus_256": round(ce_b, 6),
            "delta_marginal_long": round(ce_a - ce_b, 6),
            "definition": "CE(x[S-512:]@S-512, last 256) - CE(full context @0, last 256)"}


# ============================================================== needle (§8.1c)
def needle_rng(doc_sha1: str, seq_len: int, depth: float, item: int,
               seed: int = 1234) -> random.Random:
    key = f"{doc_sha1}-{seq_len}-{depth}-{item}-{seed}"
    import hashlib
    return random.Random(int(hashlib.sha1(key.encode()).hexdigest()[:16], 16))


def sample_digits(rng: random.Random) -> list[int]:
    return rng.sample(range(10), 5)


def _tokenize_needle(tok, lang: str, digits: list[int]) -> dict:
    needle = NEEDLE_TEXT[lang]
    # the template carries the digits "4 8 3 7 1" as tokens; rebuild for the sampled digits
    base = list(digits)
    needle_text = needle.replace("4 8 3 7 1", " ".join(map(str, base)))
    query_text = QUERY_TEXT[lang]
    answer_ids = []
    for d in base:
        enc = tok.encode(f" {d}")
        if len(enc) != 1:
            raise SystemExit(f"[eval] digit ' {d}' is not a single token: {enc}")
        answer_ids.append(enc[0])
    return {"needle_ids": tok.encode(needle_text),
            "query_ids": tok.encode(query_text),
            "answer_ids": answer_ids, "digits": base, "needle_text": needle_text,
            "query_text": query_text}


def build_needle_sequence(hay_ids, needle_ids, query_ids, answer_ids, seq_len: int,
                          depth: float, insert: bool = True, eos_id: int = 2) -> np.ndarray:
    """Build exactly ``seq_len + 1`` tokens with the needle at depth ``d`` (§B.3).

    ``haystack = first S − |needle| − |query| − 5 tokens inside one document``;
    the needle is inserted at ``round(d·(H−1))``. The query is appended and the
    5 answer digit tokens are the labels being scored, then ``eos``. The null arm
    (``insert=False``) replaces the needle with plain haystack tokens, keeping the
    same length and position statistics. Always exactly ``S+1`` tokens (m5-B).
    """
    n_n, n_q, n_a = len(needle_ids), len(query_ids), len(answer_ids)
    H = int(seq_len) - n_n - n_q - n_a
    if H < 2:
        raise ValueError(f"seq_len {seq_len} too small for needle+query ({n_n}+{n_q}+{n_a})")
    hay = np.asarray(hay_ids[:H], dtype=np.int64)
    if float(hay.size) < H:
        raise ValueError(f"haystack has only {hay.size} tokens, need {H}")
    pos = int(round(float(depth) * (H - 1)))
    pos = max(0, min(H, pos))
    if insert:
        seq = np.concatenate([hay[:pos], np.asarray(needle_ids, np.int64), hay[pos:]])
    else:
        extra = np.asarray(hay_ids[H:H + n_n], dtype=np.int64)
        if extra.size < n_n:                       # short document: repeat the tail
            extra = np.concatenate([extra, np.resize(extra, n_n - extra.size)])
        seq = np.concatenate([hay, extra])
    seq = np.concatenate([seq, np.asarray(query_ids, np.int64),
                          np.asarray(answer_ids, np.int64), np.array([eos_id], np.int64)])
    out = np.asarray(seq, dtype=np.int64)
    if out.size != int(seq_len) + 1:
        raise AssertionError(f"needle sequence length {out.size} != seq_len+1={seq_len + 1}")
    return out


def needle_answer_positions(seq_len: int, n_needle: int, n_query: int, n_ans: int,
                            insert: bool = True) -> list[int]:
    """Label positions (0-based, over the ``S`` labels) of the 5 answer digits."""
    H = int(seq_len) - n_needle - n_query - n_ans
    base = H + (n_needle if insert else n_needle) + n_query      # first answer token index
    return [base + j - 1 for j in range(n_ans)]


def make_needle_items(val: dict, docs: list[dict], seq_len: int, depths: list[float],
                      n_items: int, tok, seed: int = 1234) -> list[dict]:
    """Deterministic item list: 70 % zh / 30 % en, docs from the requested slice (§B.3)."""
    n_zh = int(round(DEFAULT_LANG_WEIGHTS["zh"] * n_items))
    by_lang = {"zh": [d for d in docs if d["lang"] == "zh"],
               "en": [d for d in docs if d["lang"] == "en"]}
    # a needle + query + 5 answers + eos must fit; require a genuinely long document
    need_len = seq_len + 8
    by_lang = {k: [d for d in v if d["length"] >= need_len] for k, v in by_lang.items()}
    items = []
    item_i = 0
    for depth in depths:
        for i in range(int(n_items)):
            lang = "zh" if i < n_zh else "en"
            pool = by_lang[lang] or by_lang["zh"] or by_lang["en"]
            if not pool:
                raise SystemExit(f"[eval] no hold-out document long enough for S={seq_len}")
            rng = needle_rng("needle-pool", seq_len, depth, i, seed)
            doc = pool[rng.randrange(len(pool))]
            digits = sample_digits(needle_rng(doc["sha1"], seq_len, depth, i, seed + 1))
            texts = _tokenize_needle(tok, lang, digits)
            hay = _doc_ids(val, doc)
            seq = build_needle_sequence(hay, texts["needle_ids"], texts["query_ids"],
                                        texts["answer_ids"], seq_len, depth, insert=True)
            null = build_needle_sequence(hay, texts["needle_ids"], texts["query_ids"],
                                         texts["answer_ids"], seq_len, depth, insert=False)
            items.append({"key": f"S{seq_len}|d{depth}|i{i}", "seq_len": seq_len,
                          "depth": depth, "item": i, "lang": lang,
                          "doc": doc["sha1"], "digits": digits,
                          "answer_ids": texts["answer_ids"],
                          "n_needle": len(texts["needle_ids"]),
                          "n_query": len(texts["query_ids"]),
                          "ids": seq, "null_ids": null})
            item_i += 1
    return items


def eval_needle(model, items: list[dict], device: str, batch: int = 2) -> dict:
    """Digit/item accuracy, per-position CE and the null arm (§8.1c/§B.3)."""
    import torch
    import torch.nn.functional as F
    res = []
    with torch.inference_mode():
        for is_null in (False, True):
            for i in range(0, len(items), batch):
                chunk = items[i:i + batch]
                seqs = np.stack([it["null_ids" if is_null else "ids"] for it in chunk])
                x = torch.from_numpy(seqs[:, :-1]).to(device)
                logits = model._forward_hidden(x, mode="chunkwise", chunk_size=128)
                for b, it in enumerate(chunk):
                    pos = needle_answer_positions(it["seq_len"], it["n_needle"],
                                                  it["n_query"], len(it["answer_ids"]),
                                                  insert=not is_null)
                    digs = it["answer_ids"]
                    hit, ce = [], []
                    for j, p in enumerate(pos):
                        lg = logits[b, p].double().cpu()
                        hit.append(int(int(lg[DIGIT_IDS].argmax()) == int(it["digits"][j])))
                        lsm = F.log_softmax(lg, dim=-1)
                        ce.append(float(-lsm[digs[j]]))
                    rec = {"digit_acc": float(np.mean(hit)), "item_acc": float(all(hit)),
                           "ce": float(np.mean(ce)), "hits": hit}
                    if is_null:
                        it["null_res"] = rec
                    else:
                        it["res"] = rec
                del logits
    for it in items:
        r = it.get("res", {})
        res.append({"key": it["key"], "seq_len": it["seq_len"], "depth": it["depth"],
                    "item": it["item"], "lang": it["lang"], "doc": it["doc"],
                    "digits": it["digits"],
                    "digit_acc": r.get("digit_acc", float("nan")),
                    "item_acc": r.get("item_acc", float("nan")),
                    "null_digit_acc": it.get("null_res", {}).get("digit_acc", float("nan")),
                    "delta_ce": r.get("ce", float("nan")) - it.get("null_res", {}).get("ce", float("nan"))})
    return {"items": res}


def needle_endpoint(items: list[dict], baseline_items: list[dict] | None = None) -> dict:
    """Primary endpoint (§8.1c): 16 k digit accuracy, depths pooled, zh/en equal weight."""
    def pooled(rows):
        by_lang = {}
        for r in rows:
            by_lang.setdefault(r["lang"], []).append(r["digit_acc"])
        per_lang = {k: float(np.mean(v)) for k, v in by_lang.items()}
        return float(np.mean(list(per_lang.values()))), per_lang

    rows = [r for r in items if r["seq_len"] == 16384]
    if not rows:
        return {}
    acc, per_lang = pooled(rows)
    null_acc, null_per_lang = pooled([{**r, "digit_acc": r["null_digit_acc"]} for r in rows])
    out = {"seq_len": 16384, "digit_acc_pooled": round(acc, 6),
           "digit_acc_per_lang": {k: round(v, 6) for k, v in per_lang.items()},
           "null_digit_acc_pooled": round(null_acc, 6),
           "item_acc": round(float(np.mean([r["item_acc"] for r in rows])), 6),
           "delta_ce": round(float(np.nanmean([r["delta_ce"] for r in rows])), 6),
           "n_items": len(rows),
           "endpoint": "eval slice, 3 depths pooled, zh/en equal-weighted, item-level paired CI"}
    if baseline_items:
        base = {(b["seq_len"], b["depth"], b["item"]): b for b in baseline_items}
        diffs = [r["digit_acc"] - base[(r["seq_len"], r["depth"], r["item"])]["digit_acc"]
                 for r in rows if (r["seq_len"], r["depth"], r["item"]) in base]
        out["paired_vs_baseline"] = paired_bootstrap_ci(diffs)
    return out


def secondary_cells(items: list[dict], baseline_items: list[dict] | None = None) -> dict:
    """Per-depth / per-language / per-seq cells with Holm-adjusted p-values (§8.1c)."""
    if not baseline_items:
        return {}
    base = {(b["seq_len"], b["depth"], b["item"]): b for b in baseline_items}
    cells, pvals = [], []
    keys = sorted({(it["seq_len"], it["depth"], it["lang"]) for it in items})
    for key in keys:
        rows = [it for it in items if (it["seq_len"], it["depth"], it["lang"]) == key]
        diffs = [r["digit_acc"] - base[(r["seq_len"], r["depth"], r["item"])]["digit_acc"]
                 for r in rows if (r["seq_len"], r["depth"], r["item"]) in base]
        stat = paired_bootstrap_ci(diffs)
        cells.append({f"seq_len": key[0], "depth": key[1], "lang": key[2],
                      "n": len(diffs), "delta": stat["delta"], "ci95": stat["ci"]})
        pvals.append(stat["p_value"])
    adj = holm_adjust(pvals)
    for c, p in zip(cells, adj):
        c["p_holm"] = p
    return {"cells": cells}


# ============================================================== ctx flat proxy
def eval_ctx_proxy(model, device: str, seqs: list[int], batch: int = 2,
                   files: list[str] | None = None, max_windows: int = 32) -> dict:
    """Flat-window ``Δ_ablate``/``Δ_marginal`` (``plan_eval``) — **labelled proxy only**."""
    from scripts.repair.plan_eval import CRITERION, eval_file
    rows = []
    for name in files or CRITERION[:2]:
        for s in seqs:
            if s < 1024:
                continue
            rec = eval_file(model, name, s, batch, max_windows, "all", False, True, device)
            rec["label"] = "flat_window_proxy (not a gate; gate = within-doc two-arm)"
            rows.append(rec)
            print(f"[eval] ctx proxy {name} S={s} delta_ablate={rec.get('delta_ablate', 0):+.4f} "
                  f"delta_marginal={rec.get('delta_marginal', 0):+.4f}", flush=True)
    return {"rows": rows, "note": "plan_eval flat-window version — labelled proxy (M5-B)"}


# ============================================================== shared helpers
def load_baseline(spec: str | None) -> dict | None:
    if not spec:
        return None
    p = Path(spec)
    if not p.is_absolute():
        p = ROOT / p if (ROOT / p).exists() else Path(spec)
    if p.exists():
        last = None
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                last = json.loads(line)
        return last
    # spec may be a bare tag: look it up in the default JSONL
    p = ROOT / DEFAULT_OUT
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("tag") == spec:
                    return rec
    raise SystemExit(f"[eval] baseline {spec!r} 找不到（既不是文件也不是 tag）")


def _json_default(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, default=_json_default) + "\n")


def _resolve_device(args) -> str:
    import torch
    if args.device and args.device != "auto":
        return args.device
    return "cuda" if torch.cuda.is_available() else "cpu"


# ===================================================================== main
def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                        # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--criterion", action="store_true", help="2 k 5-file criterion (§8.1a)")
    ap.add_argument("--bypos", action="store_true", help="within-document by-position (§8.1b)")
    ap.add_argument("--ctx", action="store_true", help="flat-window ctx proxy (labelled)")
    ap.add_argument("--needle", action="store_true", help="needle-in-haystack (§8.1c)")
    ap.add_argument("--seqs", default="4096,8192,16384",
                    help="comma list of S for bypos/ctx/needle (32768 = zero-shot)")
    ap.add_argument("--needle-items", type=int, default=120, help="items per depth (§8.1c)")
    ap.add_argument("--needle-depths", default="0.1,0.5,0.9")
    ap.add_argument("--dev-slice", action="store_true", default=False)
    ap.add_argument("--eval-slice", action="store_true", default=False)
    ap.add_argument("--all", action="store_true", default=False,
                    help="use both dev and eval hold-out documents (default)")
    ap.add_argument("--gamma-fp32", action="store_true", default=True,
                    help="pin γ to the exact fp32 checkpoint values (§8.0, default on)")
    ap.add_argument("--no-gamma-fp32", dest="gamma_fp32", action="store_false")
    ap.add_argument("--gamma-revert-to", default="",
                    help="G4 control: revert the calibrated heads' γ to this checkpoint")
    ap.add_argument("--gamma-manifest", default="",
                    help="gamma_manifest.json used by --gamma-revert-to")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--max-windows-per-source", type=int, default=60)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--baseline", default="",
                    help="tag or JSONL with the same needle items (for Δ and paired CI)")
    ap.add_argument("--val-docs", default=DEFAULT_VAL_DOCS)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    if not (args.criterion or args.bypos or args.needle or args.ctx):
        ap.error("至少选一个: --criterion / --bypos / --needle / --ctx")

    seqs = [int(s) for s in args.seqs.split(",") if s.strip()]
    depths = [float(d) for d in args.needle_depths.split(",") if d.strip()]
    slice_name = "dev" if args.dev_slice else ("eval" if args.eval_slice else "all")
    device = _resolve_device(args)
    t0 = time.time()
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out

    model, minfo = load_model(args.model, device, gamma_fp32=args.gamma_fp32,
                              gamma_revert_to=args.gamma_revert_to or None,
                              gamma_manifest=args.gamma_manifest or None)
    rec = {"tag": args.tag, "model": args.model, "slice": slice_name,
           "seqs": seqs, "device": device, "args": vars(args), "load": minfo,
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}

    baseline = load_baseline(args.baseline or None)

    if args.criterion:
        bc = None
        if args.gamma_fp32:
            # repair-comparable number first: the model exactly as the repair evaluator saw it
            cast_gamma_bf16(model)
            bc = eval_criterion(model, device, args.batch, 0)
            print(f"[eval] criterion repair-comparable (bf16 γ) = {bc['loss']:.4f}", flush=True)
            reload_gamma_fp32(model, args.model)
        crit = eval_criterion(model, device, args.batch, 0)
        crit["repair_comparable"] = bc["loss"] if bc else None
        crit["label"] = ("fp32-γ pinned; repair-comparable bf16-γ number reported separately "
                         "(§8.0)")
        rec["criterion"] = crit
        print(f"[eval] criterion fp32-γ = {crit['loss']:.4f}  "
              f"repair-comparable = {crit.get('repair_comparable')}", flush=True)

    val = docs = None
    if args.bypos or args.needle or args.ctx:
        val = load_val_docs(args.val_docs)
        docs = select_docs(val, slice_name)
        if not docs:
            raise SystemExit(f"[eval] {slice_name} slice 没有 hold-out 文档")
        print(f"[eval] hold-out docs: {len(docs)} ({slice_name}); "
              f"sources={sorted({d['source'] for d in docs})}", flush=True)

    if args.bypos:
        bypos = {}
        for s in seqs:
            batch = 1 if s >= 32768 else args.batch
            r = eval_bypos(model, val, docs, s, device, batch,
                           args.max_windows_per_source, args.n_boot)
            bypos[str(s)] = r
            if r.get("windows"):
                print(f"[eval] bypos S={s}: windows={r['windows']} docs={r['documents']} "
                      f"long_tail={r['long_tail']:.4f} {r['long_tail_ci95']} "
                      f"slope={r['slope']:+.4f}", flush=True)
            else:
                print(f"[eval] bypos S={s}: no window (docs too short)", flush=True)
        rec["bypos"] = bypos
        rec["two_arm"] = {str(s): eval_two_arm(model, val, docs, s, device,
                                               batch=1 if s >= 32768 else args.batch,
                                               max_windows_per_source=min(
                                                   args.max_windows_per_source, 40))
                          for s in seqs if s >= 4096}
        for s, r in rec["two_arm"].items():
            if "delta_marginal_long" in r:
                print(f"[eval] two-arm S={s}: Δ_marginal_long="
                      f"{r['delta_marginal_long']:+.4f} (windows={r['windows']})", flush=True)

    if args.ctx:
        rec["ctx_proxy"] = eval_ctx_proxy(model, device, [s for s in seqs if s >= 4096],
                                          args.batch, None, 32)

    if args.needle:
        from retnet.tokenizer import BPETokenizer
        tok = BPETokenizer.load(str(ROOT / "data_cache/chat_pack_v13/bpe_tokenizer.json"))
        needle = {}
        for s in seqs:
            items = make_needle_items(val, docs, s, depths, args.needle_items, tok)
            batch = 1 if s >= 32768 else args.batch
            res = eval_needle(model, items, device, batch)
            if s == 16384:
                base_items = None
                if baseline and baseline.get("needle"):
                    base_items = baseline["needle"].get("16384", {}).get("items")
                res["endpoint"] = needle_endpoint(res["items"], base_items)
                res["secondary"] = secondary_cells(res["items"], base_items)
                if res["endpoint"]:
                    print(f"[eval] needle PRIMARY endpoint @16k: "
                          f"acc={res['endpoint']['digit_acc_pooled']:.4f} "
                          f"null={res['endpoint']['null_digit_acc_pooled']:.4f} "
                          f"n={res['endpoint']['n_items']} "
                          f"Δ={res['endpoint'].get('paired_vs_baseline', {}).get('delta')} "
                          f"CI={res['endpoint'].get('paired_vs_baseline', {}).get('ci')}",
                          flush=True)
            acc = float(np.mean([it["digit_acc"] for it in res["items"]]))
            print(f"[eval] needle S={s}: digit_acc={acc:.4f} items={len(res['items'])} "
                  f"depths={depths}", flush=True)
            needle[str(s)] = res
        rec["needle"] = needle

    rec["seconds"] = round(time.time() - t0, 1)
    append_jsonl(out, rec)
    print(f"\n[eval] {args.tag}: done in {rec['seconds']}s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
