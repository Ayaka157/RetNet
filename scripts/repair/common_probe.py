"""Cheap probes on the RTX 3070: gamma/context variants and Delta_ctx.

Runs the *training* chunkwise path (RETNET_FAST_CHUNKWISE=1) and reports held-out
loss on a fixed sample of the 5 criterion val shards, plus per-position loss and
the short-vs-long context gap.

    python scripts/repair/common_probe.py --model checkpoints/repair_probe/v21_revived2
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RETNET_FAST_CHUNKWISE", "1")
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from retnet_hf import RetNetForCausalLM  # noqa: E402

SEQ = 2048
FILES = ["chinese_fineweb_edu_v2_val.npy", "cosmopedia_val.npy", "fineweb_edu_val.npy",
         "open_web_math_val.npy", "wikipedia_zh_val.npy"]


def get_windows(n_per_file: int) -> list[tuple[str, torch.Tensor]]:
    out = []
    for name in FILES:
        arr = np.load(ROOT / "data_cache/pretrain_v2" / name, mmap_mode="r")
        rows = int(arr.shape[0]) // (SEQ + 1)
        for r in range(min(n_per_file, rows)):
            chunk = np.asarray(arr[r * (SEQ + 1):(r + 1) * (SEQ + 1)], dtype=np.int64)
            out.append((name, torch.from_numpy(chunk)))
    return out


def ce_vector(model, win: torch.Tensor, device) -> torch.Tensor:
    x = win[:-1].unsqueeze(0).to(device)
    y = win[1:].unsqueeze(0).to(device)
    with torch.inference_mode():
        out = model(input_ids=x, labels=y)
        ce = F.cross_entropy(out.logits.float().reshape(-1, out.logits.shape[-1]),
                             y.reshape(-1), reduction="none")
    return ce


def eval_loss(model, wins, device) -> tuple[float, list[torch.Tensor]]:
    tot = 0.0
    n = 0
    ces = []
    for _, win in wins:
        ce = ce_vector(model, win, device)
        ces.append(ce.float().cpu())
        tot += float(ce.sum())
        n += ce.numel()
    return tot / n, ces


def set_gamma(model, values: torch.Tensor) -> None:
    for b in model.blocks:
        b.msr.gamma.data.copy_(values.to(b.msr.gamma.device))


def gamma_design(n: int) -> torch.Tensor:
    return 1.0 - torch.pow(2.0, -5.0 - torch.arange(n, dtype=torch.float32))


def gamma_half_life(n: int, lo: float, hi: float) -> torch.Tensor:
    hl = torch.logspace(float(np.log2(lo)), float(np.log2(hi)), n)
    return torch.exp(-torch.log(torch.tensor(2.0)) / hl)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/repair_probe/v21_revived2")
    ap.add_argument("--windows", type=int, default=6, help="windows per file")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="logs/repair_probe.json")
    args = ap.parse_args()

    dev = torch.device(args.device)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    t0 = time.time()
    model = RetNetForCausalLM.from_pretrained(args.model, dtype=dtype).to(dev).eval()
    model.config.mode = "chunkwise"
    model.config.chunk_size = 128
    print(f"[load] {args.model} {dtype} {time.time() - t0:.1f}s", flush=True)

    wins = get_windows(args.windows)
    print(f"[val] {len(wins)} windows = {len(wins) * SEQ:,} tokens", flush=True)

    res: dict = {"model": args.model, "windows": len(wins), "variants": {}}

    def run(tag: str) -> None:
        t = time.time()
        loss, ces = eval_loss(model, wins, dev)
        dt = time.time() - t
        pos = torch.stack(ces)  # [W, L]
        buckets = [float(pos[:, i * 256:(i + 1) * 256].mean()) for i in range(8)]
        # Delta_ctx: loss on the last 256 positions with full vs truncated context
        d = []
        for name, win in wins:
            short = win[-(256 + 1):]
            ce_s = ce_vector(model, short, dev).float().cpu()
            d.append(float(ce_s.mean() - ces[len(d)][-256:].mean()))
        dctx = float(np.mean(d))
        res["variants"][tag] = {"loss": loss, "by_pos": buckets, "d_ctx": dctx,
                                "seconds": dt}
        print(f"[{tag}] loss={loss:.4f} d_ctx={dctx:+.4f} "
              f"pos={['%.3f' % b for b in buckets]} {dt:.1f}s", flush=True)

    n_heads = model.config.num_heads
    run("baseline")

    # gentle: ep3's live-head level (~0.848 median) -- load ep3 gamma per layer
    try:
        from safetensors import safe_open
        with safe_open(str(ROOT / "checkpoints/retnet_500m_v15b_ep3/model.safetensors"),
                       framework="pt") as f:
            g0 = f.get_tensor("blocks.0.msr.gamma").clone()
        set_gamma(model, g0)
        run("gamma_ep3_layer0")
    except Exception as exc:  # pragma: no cover
        print("ep3 gamma skipped:", exc, flush=True)

    set_gamma(model, gamma_half_life(n_heads, 8.0, 8192.0))
    run("gamma_hl_8_8192")

    set_gamma(model, gamma_half_life(n_heads, 16.0, 2048.0))
    run("gamma_hl_16_2048")

    set_gamma(model, gamma_design(n_heads))
    run("gamma_design")

    # layers 18/19: turn on the trained 768:1024 block (beta stays), nothing else
    for i in (18, 19):
        for nm in ("norm1", "norm2"):
            g = getattr(model.blocks[i], nm).gamma_new
            g.data[:256] = 1.0
    run("plus_1024_gates")

    print(json.dumps(res, indent=2), flush=True)
    Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
