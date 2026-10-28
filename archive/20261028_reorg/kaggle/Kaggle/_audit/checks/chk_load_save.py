"""from_pretrained on the real 272M init checkpoint + tied-weight save_pretrained."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import torch
from transformers.utils import logging as hf_logging

sys.path.insert(0, str(Path(__file__).parent))
import harness  # noqa: E402

hf_logging.set_verbosity_warning()
logging.basicConfig(level=logging.WARNING)

g = harness.cell4_globals()
Config, Model = g["RetNetHFConfig"], g["RetNetForCausalLM"]

print("=" * 78)
print("A. RetNetForCausalLM.from_pretrained(<272M init checkpoint>)")
print("=" * 78)
cfg = Config.from_pretrained(str(harness.MODEL_DIR))
model = Model.from_pretrained(str(harness.MODEL_DIR))
print("  loaded ok; params:", sum(p.numel() for p in model.parameters()))
print("  param dtype:", next(model.parameters()).dtype)
print("  config.dtype:", cfg.dtype, " tie_weights:", cfg.tie_weights,
      " tie_word_embeddings:", cfg.tie_word_embeddings)
print("  lm_head.weight IS embedding.weight:", model.lm_head.weight is model.embedding.weight)
print("  _tied_weights_keys:", getattr(model, "_tied_weights_keys", None))
gam = model.blocks[0].msr.gamma
print("  gamma is Parameter:", isinstance(gam, torch.nn.Parameter), " dtype:", gam.dtype,
      " requires_grad:", gam.requires_grad)
print("  gamma values (fp32, first 6):", [round(float(v), 7) for v in gam[:6]])
bf = gam.float().to(torch.bfloat16)
print("  gamma collapse to 1.0 in bf16:", int((bf == 1.0).sum()), "/", bf.numel())
del model

print()
print("=" * 78)
print("B. final export: save_pretrained(state_dict=cpu state_dict) with tied weights")
print("=" * 78)
tmp = Path(__file__).parent / "_tmp" / "export"
tmp.mkdir(parents=True, exist_ok=True)
small = Config(vocab_size=64, d_model=32, num_layers=1, num_heads=2, value_dim=64,
               ffn_dim=64, dropout=0.0, use_gla=True, use_growth_ln=True, growth_old_dim=24,
               tie_weights=True)
m = Model(small)
sd = m.state_dict()
print("  state_dict keys:", len(sd), "| lm_head/embedding aliased in state_dict (keep_vars=False):",
      sd["lm_head.weight"] is sd["embedding.weight"])
sd_keep = m.state_dict(keep_vars=True)
print("  state_dict(keep_vars=True) aliased:", sd_keep["lm_head.weight"] is sd_keep["embedding.weight"])
final_state = {k: v.detach().cpu() for k, v in sd.items()}
print("  after .detach().cpu() aliased:", final_state["lm_head.weight"] is final_state["embedding.weight"])
try:
    m.save_pretrained(str(tmp), state_dict=final_state, safe_serialization=True)
except Exception as e:
    print("  save_pretrained RAISED:", type(e).__name__, "->", str(e)[:200])
else:
    import safetensors
    with safetensors.safe_open(str(tmp / "model.safetensors"), framework="pt") as f:
        keys = list(f.keys())
    print("  saved. tensors in file:", len(keys))
    print("  tied key present twice:", "lm_head.weight" in keys and "embedding.weight" in keys)
    print("  file size MB:", round((tmp / "model.safetensors").stat().st_size / 1e6, 3))
    print("  files:", [p.name for p in tmp.iterdir()])
    m2 = Model.from_pretrained(str(tmp))
    print("  reload ok; tied:", m2.lm_head.weight is m2.embedding.weight,
          "| max|w diff| embedding:", float((m2.embedding.weight.float()
                                            - m.embedding.weight.float()).abs().max()))
