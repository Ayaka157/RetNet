import numpy as np, torch, sys
from pathlib import Path
ROOT=Path(".").resolve(); sys.path.insert(0,str(ROOT))
from retnet_hf import RetNetForCausalLM
m=RetNetForCausalLM.from_pretrained("checkpoints/retnet_500m_v21_export",dtype=torch.float32)
m.config.mode="chunkwise"; m.config.chunk_size=128; m.eval()
a=np.load("data_cache/pretrain_v2/wikipedia_zh_val.npy",mmap_mode="r")
arr=np.asarray(a[:2049],dtype=np.int64)
x=torch.from_numpy(arr[:-1])[None,:]; y=torch.from_numpy(arr[1:])[None,:]
def ce(lg,lab): return torch.nn.functional.cross_entropy(lg[0].float(),lab[0],reduction="none")
with torch.inference_mode():
    full=m(input_ids=x,labels=y); cef=ce(full.logits,y)
    sx,sy=x[:,1792:],y[:,1792:]
    t=m(input_ids=sx,labels=sy); o=m(input_ids=sx,labels=sy,offset=1792)
print("wiki: Lfull_last256",round(float(cef[1792:].mean()),5),
      "trunc",round(float(ce(t.logits,sy).mean()),5),
      "offset",round(float(ce(o.logits,sy).mean()),5),
      "max|dlogits|",float((t.logits-o.logits).abs().max()))
# also: beginning-of-window loss vs short-only loss (consistency)
print("L full positions 0-255:",round(float(cef[:256].mean()),5))
