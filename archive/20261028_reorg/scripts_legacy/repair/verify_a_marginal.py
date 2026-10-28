"""Reviewer A — verify the delivered plan_eval.py marginal-context arm against the settled protocol.

Settled definitions (Lead 01:51):
  Δ_ablate  = T_short − T_full  (zero state, same offset; "does context help at all")
  Δ_marginal= T_short − T_1792  (state from 256 tokens vs 1792 tokens at the same tail positions;
                                 "does context beyond 256 help")
where the 1792-context arm must be the CONTIGUOUS prefix: forward(x[256:], offset=256), last-256 CE.

plan_eval.py instead builds the marginal arm as: states from x[:256] -> tail x[1792:], skipping the
1536-token middle of the window. This script compares all arms on the same windows.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["RETNET_FAST_CHUNKWISE"] = "1"        # must precede retnet_hf import
import numpy as np                                # noqa: E402
import torch                                      # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def ce(logits, labels):
    return torch.nn.functional.cross_entropy(logits[0].float(), labels[0], reduction="none")


def main() -> int:
    from retnet_hf import RetNetForCausalLM
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    m = RetNetForCausalLM.from_pretrained("checkpoints/retnet_500m_v21_export", dtype=dtype).to(dev)
    m.config.mode = "chunkwise"
    m.config.chunk_size = 128
    m.eval()

    for name in ("chinese_fineweb_edu_v2", "wikipedia_zh"):
        a = np.load(f"data_cache/pretrain_v2/{name}_val.npy", mmap_mode="r")
        nwin = 2
        rows = []
        with torch.inference_mode():
            for w in range(nwin):
                arr = np.asarray(a[w * 2049:(w + 1) * 2049], dtype=np.int64)
                x = torch.from_numpy(arr[:-1])[None, :].to(dev)
                y = torch.from_numpy(arr[1:])[None, :].to(dev)
                # 1) full window
                full = m(input_ids=x, labels=y).logits
                t_full = float(ce(full[..., :, :], y)[1792:].mean()) if False else \
                    float(ce(full, y)[1792:].mean())
                # 2) ablation arm: zero state, 256 tokens, absolute offset 1792
                xs, ys = x[:, 1792:], y[:, 1792:]
                t_short = float(ce(m(input_ids=xs, labels=ys, offset=1792).logits, ys).mean())
                # 3) correct 1792-context arm: contiguous prefix x[256:], offset 256, tail CE
                xl, yl = x[:, 256:], y[:, 256:]
                lg = m(input_ids=xl, labels=yl, offset=256).logits
                t_1792 = float(ce(lg, yl)[-256:].mean())
                # 4) plan_eval.py's marginal arm: states from x[:256] -> tail (gap)
                _, states = m._forward_hidden(x[:, :256], mode="chunkwise", return_state=True)
                lg_marg = m._forward_hidden(xs, mode="chunkwise", states=states,
                                            offset=1792, return_state=False)
                t_marg = float(ce(lg_marg, ys).mean())
                rows.append((t_full, t_short, t_1792, t_marg))
        tf = np.mean([r[0] for r in rows]); ts = np.mean([r[1] for r in rows])
        tl = np.mean([r[2] for r in rows]); tm = np.mean([r[3] for r in rows])
        print(f"\n{name} ({nwin} windows, {dev}/{dtype})")
        print(f"  T_full={tf:.5f}  T_short(256)={ts:.5f}  T_1792={tl:.5f}  T_planmarg={tm:.5f}")
        print(f"  Δ_ablate (correct)      = T_short - T_full  = {ts - tf:+.5f}")
        print(f"  Δ_marginal (correct)    = T_short - T_1792  = {ts - tl:+.5f}")
        print(f"  Δ_marginal (plan_eval)  = T_short - T_planmarg? no: marg-ctx = "
              f"{tm - tf:+.5f}  [plan_eval reports marg-ctx_tail]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
