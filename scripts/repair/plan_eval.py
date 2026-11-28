"""Criterion evaluator for the repair plan — fast chunkwise only, 5-file default.

Why this file exists (PLAN_v2 Appendix A P1): `scripts/eval_holdout.py` (a) needs
`RETNET_FAST_CHUNKWISE=1` set before import or bf16 reference chunkwise raises, (b) globs all six
`*val*.npy` including skypile so it prints 3.5773 instead of the 3.5023 criterion, (c) has no
position/context probes, (d) has no select/report row split. This is the drop-in evaluator the
runbook uses; it defaults to the 5 criterion shards (4,454,400 tokens) and excludes skypile.

Usage:
  python scripts/repair/plan_eval.py --model checkpoints/retnet_500m_v21_export --tag p0_base
  python scripts/repair/plan_eval.py --model <ckpt> --tag g1 --by-position --ctx-ablation
  python scripts/repair/plan_eval.py --model <ckpt> --tag sel --rows even
  python scripts/repair/plan_eval.py --model <ckpt> --tag all6 --all-files

Context metrics — contiguous two-arm protocol (cross-validated by both reviewers):
  delta_ablate   = L(tail with no preceding tokens, offset=1792) − L(tail inside the full window)
                   context-use floor; baseline ≈ +0.24…+0.26 (CFE) / +0.20 (wiki)
  delta_marginal = L(tail after 512 tokens) − L(tail after 1792 tokens), both at their absolute
                   offsets, CE on the last 256 positions -> **the 2 k metric**; baseline
                   −0.0127 CFE / +0.0182 wiki, i.e. effective context ≈256 tokens
  validation     = |L(tail|1792-suffix) − L(tail|full window)|  (bf16 ≤5e-3; measured 6.6e-4…1.7e-3)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

os.environ["RETNET_FAST_CHUNKWISE"] = "1"   # must be set before retnet_hf import

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

CRITERION = ["chinese_fineweb_edu_v2", "cosmopedia", "fineweb_edu",
             "open_web_math", "wikipedia_zh"]
ALL_SIX = CRITERION + ["skypile"]


def ctx512_arm_start(cut: int) -> int:
    """Start index of the P=512 arm: 512-token pass with 256 tokens of context before the tail.

    PLAN.md §4.4: forward(x[1536:], offset=1536) on seq=2048 (cut = seq-256 = 1792) — a 512-token
    pass whose tail positions (1792..2047) see 256 preceding tokens. B-A1: the previous code used
    `cut-512` (=1280), i.e. a 768-token pass / 512 tokens of context, which measured a different
    quantity and did not reproduce the published delta_marginal.
    """
    return int(cut) - 256


def _load(model_dir: str, device: str, dtype: str = "bf16"):
    import json
    import torch
    from retnet_hf import RetNetForCausalLM
    dt = getattr(torch, dtype) if dtype != "bf16" else torch.bfloat16
    mdir = ROOT / model_dir
    # GLA-S evaluator pin (same class as B's P8.2 training-path pin): a converted checkpoint built
    # with P8.1 constructs HeadGate modules, and `from_pretrained(dtype=bf16)` would cast the gate
    # tensors to bf16 (7 mantissa bits -> ~3 % mask error), so GC0b/GC2/GC3 would measure a different
    # function than the trained fp32-gate model. Reload the fp32 gate tensors BEFORE pinning/moving.
    gla_rank = 0
    cfg = mdir / "config.json"
    if cfg.exists():
        try:
            gla_rank = int(json.loads(cfg.read_text(encoding="utf-8")).get("gla_rank", 0) or 0)
        except Exception:                                          # noqa: BLE001
            gla_rank = 0
    m = RetNetForCausalLM.from_pretrained(str(mdir), dtype=dt)
    if gla_rank > 0:
        from retnet_hf.gla_train_patch import (assert_gates_fp32, pin_gates_fp32,
                                              reload_gates_fp32)
        reload_gates_fp32(m, str(mdir))       # exact fp32 gate tensors, then fp32 pin + assert
        pin_gates_fp32(m)
        n_gate = assert_gates_fp32(m)
        print(f"[eval] GLA-S gates pinned fp32 ({n_gate:,} params) on {model_dir}", flush=True)
    m = m.to(device).eval()
    m.config.mode = "chunkwise"
    m.config.chunk_size = 128
    return m


def _windows(name: str, seq: int, max_win: int = 0, rows: str = "all"):
    import numpy as np
    p = ROOT / "data_cache" / "pretrain_v2" / f"{name}_val.npy"
    arr = np.load(p, mmap_mode="r")
    n = int(arr.shape[0]) // (seq + 1)
    if max_win:
        n = min(n, max_win)
    idx = list(range(n))
    if rows == "even":
        idx = idx[0::2]
    elif rows == "odd":
        idx = idx[1::2]
    out = np.stack([np.asarray(arr[i * (seq + 1):(i + 1) * (seq + 1)], dtype=np.int64)
                    for i in idx])
    return out, n, len(idx)


def _ce_from_logits(logits, labels):
    """Per-token CE with the batch/sequence shape preserved: [B, seq]."""
    import torch
    import torch.nn.functional as F
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                         labels.reshape(-1), reduction="none")
    return ce.reshape(labels.shape)


def standard_lm_loss(model, input_ids, labels):
    """Measure plain token CE independently of a checkpoint's training objective."""
    from retnet_hf.modeling_retnet import _chunked_weighted_ce
    logits = model(input_ids=input_ids).logits
    return _chunked_weighted_ce(logits, labels, None, 0.0)


def eval_file(m, name, seq, batch, max_win, rows, bypos, ctxab, device):
    import numpy as np
    import torch
    x_np, n_total, n_used = _windows(name, seq, max_win, rows)
    x = torch.from_numpy(x_np[:, :-1]).to(device)
    y = torch.from_numpy(x_np[:, 1:]).to(device)
    tot_loss, tot_tok = 0.0, 0
    pos_sum = torch.zeros(seq, dtype=torch.float64)
    pos_cnt = 0
    ctx = {"full_tail": 0.0, "ctx_tail": 0.0, "noctx_tail": 0.0, "marg_tail": 0.0,
           "valid_max": 0.0, "windows": 0}
    nb = 8
    per = seq // nb
    with torch.inference_mode():
        for i in range(0, x.shape[0], batch):
            xb, yb = x[i:i + batch], y[i:i + batch]
            loss = standard_lm_loss(m, xb, yb)
            tot_loss += float(loss) * yb.numel()
            tot_tok += yb.numel()
            if bypos or ctxab:
                lg = m._forward_hidden(xb, mode="chunkwise")   # logits, same path
                ce = _ce_from_logits(lg, yb)                    # [B, seq]
                if bypos:
                    pos_sum += ce.double().sum(0).cpu()
                    pos_cnt += ce.shape[0]
            if ctxab:
                cut = seq - 256
                tail_y = yb[:, cut:]
                full_tail = ce[:, cut:].mean().item()
                # --- contiguous two-arm protocol, cross-validated by both reviewers (A r3 / B B17) ---
                # P=1792 arm: forward the whole suffix x[:, 256:] at offset=256, CE on the last 256
                # positions (absolute 1792..2047). This is the "full context" arm and must match
                # the full-window tail (validation row).
                lg1792 = m._forward_hidden(xb[:, 256:], mode="chunkwise", offset=256,
                                           return_state=False)
                ce1792 = float(_ce_from_logits(lg1792[:, -256:], tail_y).mean())
                # P=512 arm (PLAN §4.4 / B-A1): forward x[:, cut-256:] (512-token pass) at
                # offset=cut-256, so the 256-position tail has 256 tokens of context.
                # delta_marginal = CE(P=512) - CE(P=1792): do the extra 1280 tokens help?
                _start = ctx512_arm_start(cut)
                lg512 = m._forward_hidden(xb[:, _start:], mode="chunkwise",
                                          offset=_start, return_state=False)
                ce512 = float(_ce_from_logits(lg512[:, -256:], tail_y).mean())
                # ablation arm: the tail alone (no preceding tokens), same absolute offset=cut.
                lg_no = m._forward_hidden(xb[:, cut:], mode="chunkwise", states=None,
                                          offset=cut, return_state=False)
                ce_no = float(_ce_from_logits(lg_no, tail_y).mean())
                ctx["full_tail"] += full_tail
                ctx["ctx_tail"] += ce1792
                ctx["noctx_tail"] += ce_no
                ctx["marg_tail"] += ce512
                ctx["valid_max"] = max(ctx["valid_max"], abs(full_tail - ce1792))
                ctx["windows"] += 1
    rec = {"file": name, "tokens": tot_tok, "loss": tot_loss / max(1, tot_tok),
           "windows_total": n_total, "windows_used": n_used}
    if bypos and pos_cnt:
        prof = (pos_sum / pos_cnt).tolist()
        rec["by_position_256"] = [round(sum(prof[k * per:(k + 1) * per]) / per, 5)
                                  for k in range(nb)]
        rec["bypos_last_minus_first"] = round(rec["by_position_256"][-1]
                                              - rec["by_position_256"][0], 5)
    if ctxab and ctx["windows"]:
        w = ctx["windows"]
        ctx_tail = ctx["ctx_tail"] / w
        noctx = ctx["noctx_tail"] / w
        full = ctx["full_tail"] / w
        marg = ctx["marg_tail"] / w
        rec.update({"full_tail_loss": full,
                    "ctx_tail_loss": ctx_tail,
                    "noctx_tail_loss": noctx,
                    "marg_tail_loss": marg,
                    # ablation metric: does a zero-state 256-token tail lose vs the full window?
                    "delta_ablate": noctx - full,
                    "delta_ctx": noctx - ctx_tail,
                    # 2k metric: CE(P=512) - CE(P=1792); do the extra 1280 tokens help?
                    "delta_marginal": marg - ctx_tail,
                    "ablation_valid_max": ctx["valid_max"]})
    return rec


def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default="model")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-windows-per-file", type=int, default=0)
    ap.add_argument("--rows", choices=["all", "even", "odd"], default="all")
    ap.add_argument("--files", default="", help="comma list; default = 5 criterion shards")
    ap.add_argument("--all-files", action="store_true", help="include skypile (diagnostic only)")
    ap.add_argument("--by-position", action="store_true")
    ap.add_argument("--ctx-ablation", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "float32"])
    ap.add_argument("--out", default="logs/holdout_eval.jsonl")
    args = ap.parse_args(argv)
    import torch
    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = args.dtype if dev == "cuda" else "float32"
    t0 = time.time()
    m = _load(args.model, dev, dt)
    total_p = sum(p.numel() for p in m.parameters())
    nz = sum(int((p != 0).sum()) for p in m.parameters())
    print(f"[load] {args.model} dev={dev} dtype={dt} mode=chunkwise chunk={args.chunk_size} "
          f"live={nz:,}/{total_p:,} ({nz / total_p:.6%}) ({time.time() - t0:.1f}s)", flush=True)
    names = ([n.strip() for n in args.files.split(",") if n.strip()]
             if args.files else (ALL_SIX if args.all_files else CRITERION))
    print(f"[eval] files={names} (criterion={len(names) == 5 and not args.all_files})", flush=True)
    rows = []
    for nm in names:
        rec = eval_file(m, nm, args.seq_len, args.batch, args.max_windows_per_file,
                        args.rows, args.by_position, args.ctx_ablation, dev)
        rows.append(rec)
        extra = ""
        if "delta_ctx" in rec:
            extra = (f"  d_ablate={rec['delta_ablate']:+.4f} d_marginal={rec['delta_marginal']:+.4f}"
                     f" full={rec['full_tail_loss']:.4f} ctx={rec['ctx_tail_loss']:.4f}"
                     f" marg={rec['marg_tail_loss']:.4f} noctx={rec['noctx_tail_loss']:.4f}"
                     f" valid={rec['ablation_valid_max']:.1e}")
        print(f"  {nm:26s} {rec['tokens']:>9,} tok  loss={rec['loss']:.4f}{extra}", flush=True)
        if "by_position_256" in rec:
            print(f"      by-pos {rec['by_position_256']}  last-first={rec['bypos_last_minus_first']:+.3f}",
                  flush=True)
    tok = sum(r["tokens"] for r in rows)
    avg = sum(r["loss"] * r["tokens"] for r in rows) / tok
    rec = {"tag": args.tag, "model": args.model, "loss": avg, "tokens": tok,
           "n_files": len(rows), "rows": args.rows, "per_file": rows,
           "live_ratio": nz / total_p, "device": dev, "dtype": dt,
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if args.ctx_ablation:
        ctxf = [r for r in rows if "delta_marginal" in r]
        if ctxf:
            cw = sum(r["tokens"] for r in ctxf)

            def wavg(key):
                return sum(r[key] * r["tokens"] for r in ctxf) / cw
            rec["ctx_weighted"] = {"delta_ablate": wavg("delta_ablate"),
                                   "delta_marginal": wavg("delta_marginal"),
                                   "delta_ctx": wavg("delta_ctx"),
                                   "ablation_valid_max": max(r["ablation_valid_max"]
                                                             for r in ctxf)}
            print(f"[ctx-weighted] delta_ablate={rec['ctx_weighted']['delta_ablate']:+.4f}  "
                  f"delta_marginal={rec['ctx_weighted']['delta_marginal']:+.4f}  "
                  f"valid_max={rec['ctx_weighted']['ablation_valid_max']:.2e}", flush=True)
            if rec["ctx_weighted"]["ablation_valid_max"] > 5e-2:
                print("[ctx] WARNING validation row > 5e-2: do not report context numbers",
                      flush=True)
    with open(ROOT / args.out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"\n[{args.tag}] criterion weightedaverage = {avg:.4f} over {tok:,} tokens "
          f"({len(rows)} files)  -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
