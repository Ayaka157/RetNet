import os, sys
os.environ["RETNET_FAST_CHUNKWISE"]="1"
sys.path.insert(0,"."); sys.path.insert(0,"scripts/repair")
import torch
from retnet_hf import RetNetForCausalLM
from gla_bench import load, patch_gla   # planner's delivered integration
dev="cuda"
m=load(device=dev, dtype=torch.bfloat16).eval()
ids=torch.randint(1,20000,(1,256),device=dev)
with torch.inference_mode():
    try:
        base=float(m(input_ids=ids, labels=ids).loss)
        print("baseline bf16 loss", base)
    except Exception as e:
        print("baseline error", e)
patch_gla(m, layers="all", rank=8, groups=1, device=dev, dtype=torch.bfloat16)
with torch.inference_mode():
    try:
        l=float(m(input_ids=ids, labels=ids).loss)
        print("patched bf16 loss OK:", l)
    except Exception as e:
        print("PATCHED FORWARD ERROR:", type(e).__name__, str(e)[:200])
