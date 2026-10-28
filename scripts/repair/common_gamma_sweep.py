"""Gamma-sensitivity sweep: how much held-out loss does a longer memory cost?

Each variant preserves each layer's own learned per-head pattern where possible;
only the variant's stated knob changes.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("RETNET_FAST_CHUNKWISE", "1")
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/repair"))

import torch  # noqa: E402
from common_probe import ce_vector, eval_loss, get_windows  # noqa: E402
from retnet_hf import RetNetForCausalLM  # noqa: E402


def main() -> None:
    dev = torch.device("cuda")
    model = RetNetForCausalLM.from_pretrained(
        "checkpoints/repair_probe/v21_revived2", dtype=torch.bfloat16).to(dev).eval()
    model.config.mode = "chunkwise"
    model.config.chunk_size = 128
    wins = get_windows(3)
    bases = [b.msr.gamma.detach().clone() for b in model.blocks]
    print("L0 gamma", [round(float(x), 4) for x in bases[0]], flush=True)
    print("L18 gamma", [round(float(x), 4) for x in bases[18]], flush=True)

    res: dict = {}

    def run(tag: str) -> None:
        loss, ces = eval_loss(model, wins, dev)
        pos = torch.stack(ces)
        d = []
        for i, (_, win) in enumerate(wins):
            ce_s = ce_vector(model, win[-(257):], dev).float().cpu()
            d.append(float(ce_s.mean() - ces[i][-256:].mean()))
        b = [float(pos[:, j * 256:(j + 1) * 256].mean()) for j in range(8)]
        res[tag] = {"loss": loss, "d_ctx": float(sum(d) / len(d)), "by_pos": b}
        print(f"[{tag:24s}] loss={loss:.4f} d_ctx={res[tag]['d_ctx']:+.4f} "
              f"slope={b[-1] - b[0]:+.4f}", flush=True)

    def set_all(fn) -> None:
        for i, blk in enumerate(model.blocks):
            blk.msr.gamma.data.copy_(fn(bases[i]))

    run("baseline")
    for s in (1.02, 1.05, 1.10, 1.20):
        set_all(lambda g, s=s: (g * s).clamp(max=0.999999))
        run(f"scale_{s}")
    for fl in (0.90, 0.95, 0.98):
        set_all(lambda g, fl=fl: torch.maximum(g, torch.full_like(g, fl)))
        run(f"floor_{fl}")

    # extend only the k longest heads of each layer to a floor
    for k, fl in ((4, 0.98), (6, 0.98), (8, 0.98), (6, 0.99)):
        def extend(g, k=k, fl=fl):
            g = g.clone()
            idx = torch.topk(g, k).indices
            g[idx] = torch.maximum(g[idx], torch.tensor(fl))
            return g
        set_all(extend)
        run(f"top{k}_floor{fl}")

    # 1024 gates alone (layers 18/19 trained block), gamma back to baseline
    for i, blk in enumerate(model.blocks):
        blk.msr.gamma.data.copy_(bases[i])
    for i in (18, 19):
        for nm in ("norm1", "norm2"):
            getattr(model.blocks[i], nm).gamma_new.data[:256] = 1.0
    run("gates1024_only")
    set_all(lambda g: (g * 1.05).clamp(max=0.999999))
    run("gates1024_scale1.05")

    Path("logs/repair_gamma_sweep.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
