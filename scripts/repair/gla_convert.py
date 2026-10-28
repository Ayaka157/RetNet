"""Function-preserving conversion of a repaired RetNet checkpoint to GLA-S (input-dependent scalar
decay), plus export / load / round-trip verification.

Variant: **GLA-S = input-dependent scalar log-decay per head** (grouped GLA with G=1 of the grouped
family; **not** full per-channel GLA). Gate: `z = W2(W1 x) + b`, `g = min(z, 0)`, decay = exp(g);
init `W2 = 0`, `b = log γ`, so the converted model computes the same function as the scalar kernel.

The gate is a **registered submodule** (`blocks.*.msr.gate`), parameters fp32, so it appears in
`model.parameters()`, `state_dict()`, DDP and `save_pretrained`. Native gate construction inside
`from_pretrained` needs the P8 modeling patch (config flags + `HeadGate` in `MultiScaleRetention`);
until that patch is applied this module's `load_gla()` is the documented loader: load base weights,
attach gates with the function-preserving init, then load the gate tensors by name and verify
bit-equality.

CLI
    python scripts/repair/gla_convert.py --src checkpoints/retnet_500m_repair_heldout \
        --dst checkpoints/retnet_500m_repair_heldout_gla --rank 8 --groups 1 --layers all
    python scripts/repair/gla_convert.py --check checkpoints/retnet_500m_repair_heldout_gla
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from retnet_hf import RetNetForCausalLM  # noqa: E402
from scripts.repair.gla_bench import make_gla_forward  # noqa: E402
from scripts.repair.gla_kernel import HeadGate  # noqa: E402

GATE_INDEX = "gla_index.json"


def attach_gates(model, rank=8, groups=1, layers="all"):
    """Register `msr.gate` on the selected layers and route chunkwise through GLA-S."""
    n = len(model.blocks)
    if isinstance(layers, (list, tuple)):
        idx = [int(i) for i in layers]                    # metadata round-trip from gla_index.json
    elif layers == "all":
        idx = list(range(n))
    else:
        idx = list(range(n - int(layers), n))
    for i in idx:
        msr = model.blocks[i].msr
        gate = HeadGate(msr.d_model, msr.num_heads, rank=rank, groups=groups,
                        gamma=msr.gamma.detach())
        msr.gate = gate                      # P8.1 sets a `gate` placeholder attribute
        msr.forward = make_gla_forward(msr, gate)
    model.config.gla_rank = int(rank)
    model.config.gla_groups = int(groups)
    model.config.gla_layers = list(idx)
    return idx


def convert(src: str, dst: str, rank=8, groups=1, layers="all", dtype=torch.float32) -> dict:
    m = RetNetForCausalLM.from_pretrained(str(ROOT / src), dtype=dtype).cpu().eval()
    idx = attach_gates(m, rank=rank, groups=groups, layers=layers)
    ngate = sum(p.numel() for n, p in m.named_parameters() if ".gate." in n)
    nkeys = sum(1 for k in m.state_dict() if ".gate." in k)
    d = Path(ROOT / dst)
    d.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(str(d), safe_serialization=True)
    shutil.copyfile(ROOT / src / "config.json", d / "config.json")
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    cfg.update({"gla_variant": "GLA-S (input-dependent scalar per head, G=1)",
                "gla_rank": int(rank), "gla_groups": int(groups), "gla_layers": list(idx),
                "gla_logdecay_form": "g = min(W2(W1x)+b, 0), b=log gamma"})
    (d / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    for extra in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if (ROOT / src / extra).exists():
            shutil.copyfile(ROOT / src / extra, d / extra)
    (d / GATE_INDEX).write_text(json.dumps(
        {"rank": rank, "groups": groups, "layers": list(idx), "gate_params": ngate,
         "gate_state_dict_keys": nkeys}, indent=1), encoding="utf-8")
    rep = {"src": src, "dst": dst, "layers": len(idx), "gate_params": ngate,
           "gate_state_dict_keys": nkeys,
           "total_params": sum(p.numel() for p in m.parameters()),
           "base_params": 504_179_896}
    print(f"[convert] {src} -> {dst}: layers={len(idx)} gate_params={ngate:,} keys={nkeys} "
          f"total={rep['total_params']:,}")
    return rep


def pin_gates_fp32(model):
    """Keep HeadGate parameters fp32 on a bf16 model (bf16 load casts every parameter; the gate path
    must stay fp32 - Reviewer A r2 C2iv). Call after any from_pretrained(dtype=bf16) + gate attach."""
    from scripts.repair.gla_kernel import HeadGate
    n = 0
    for m in model.modules():
        if isinstance(m, HeadGate):
            m.float()
            n += sum(p.numel() for p in m.parameters())
    return n


def load_gla(model_dir: str, dtype=torch.float32, device="cpu"):
    """Documented loader until the P8 patch: base weights + gates, gate tensors loaded from disk."""
    d = ROOT / model_dir
    meta = json.loads((d / GATE_INDEX).read_text()) if (d / GATE_INDEX).exists() else {}
    base = RetNetForCausalLM.from_pretrained(str(d), dtype=dtype, ignore_mismatched_sizes=True)
    attach_gates(base, rank=meta.get("rank", 8), groups=meta.get("groups", 1),
                 layers=meta.get("layers", "all"))
    pin_gates_fp32(base)                       # gates are fp32 even when the model is bf16
    from safetensors import safe_open
    gate_params = {n for n, _ in base.named_parameters() if ".gate." in n}
    with safe_open(str(d / "model.safetensors"), framework="pt") as f:
        gate_sd = {k: f.get_tensor(k).to(torch.float32) for k in f.keys() if ".gate." in k}
    missing, unexpected = base.load_state_dict(gate_sd, strict=False)
    assert not [n for n in missing if ".gate." in n], f"gate keys missing: {missing}"
    assert not [n for n in unexpected if ".gate." in n], f"gate keys unexpected: {unexpected}"
    assert set(gate_sd) == gate_params, (len(gate_sd), len(gate_params))
    return base.to(device)


def check(model_dir: str) -> dict:
    """Real GC0a gate: scalar reference vs converted GLA-S, fp32, chunkwise, 128 tokens.

    B-CODING-1: the reference must be an **explicit scalar** model. On the patched tree a converted
    dir's config carries `gla_rank`, so `from_pretrained(<gla dir>)` would build gates and this check
    would compare GLA-vs-GLA (vacuous: it passed even with corrupted gates). The reference is built
    from the same weights with `gla_rank=0, gla_groups=1, gla_layers=None` (function-preserving init
    means the converted model at init must match it).
    """
    import json as _json
    from retnet_hf.modeling_retnet import RetNetHFConfig
    d = ROOT / model_dir
    from safetensors import safe_open
    torch.manual_seed(1234)
    m = load_gla(model_dir, dtype=torch.float32, device="cpu").eval()
    with safe_open(str(d / "model.safetensors"), framework="pt") as f:
        mism = [n for n, p in m.named_parameters()
                if ".gate." in n and not torch.equal(f.get_tensor(n), p.detach().cpu())]
    # explicit scalar reference (same base weights, no gates)
    cfg = RetNetHFConfig.from_pretrained(str(d))
    cfg.gla_rank, cfg.gla_groups, cfg.gla_layers = 0, 1, None
    base = RetNetForCausalLM.from_pretrained(
        str(d), config=cfg, dtype=torch.float32,
        ignore_mismatched_sizes=True).eval()
    for model in (base, m):
        model.config.mode = "chunkwise"
        model.config.chunk_size = 128
    vocab = int(getattr(base.config, "vocab_size", 20000) or 20000)
    ids = torch.randint(1, max(2, vocab), (1, 128))            # B-CODING-1: no hardcoded 20,000
    with torch.inference_mode():
        lb = base(input_ids=ids, labels=ids).logits
        lg = m(input_ids=ids, labels=ids).logits
    dmax = float((lb - lg).abs().max())
    res = {"model": model_dir, "gate_tensor_mismatches": mism,
           "max_dlogits_fp32": dmax, "vocab": vocab,
           "pass": (not mism) and dmax <= 1e-4}
    print(f"[check] {model_dir}: gate mismatches={len(mism)} max|dlogits|={dmax:.3e} "
          f"(scalar reference, vocab={vocab}) pass={res['pass']}")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="")
    ap.add_argument("--dst", default="")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--groups", type=int, default=1)
    ap.add_argument("--layers", default="all")
    ap.add_argument("--check", default="")
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if args.check:
        return 0 if check(args.check)["pass"] else 2
    if not (args.src and args.dst):
        raise SystemExit("need --src and --dst (or --check DIR)")
    convert(args.src, args.dst, rank=args.rank, groups=args.groups, layers=args.layers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
