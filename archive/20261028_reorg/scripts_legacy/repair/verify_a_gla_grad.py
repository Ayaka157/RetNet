import os, sys
os.environ["RETNET_FAST_CHUNKWISE"]="1"
sys.path.insert(0,"."); sys.path.insert(0,"scripts/repair")
import numpy as np, torch
from gla_bench import load, patch_gla
dev="cuda"
m=load(device=dev, dtype=torch.bfloat16).train()
patch_gla(m, layers="all", rank=8, groups=1, device=dev, dtype=torch.bfloat16)
a=np.load("data_cache/pretrain_v2/chinese_fineweb_edu_v2_val.npy", mmap_mode="r")
arr=np.asarray(a[:2049],dtype=np.int64)
x=torch.from_numpy(arr[:-1])[None,:].to(dev); y=torch.from_numpy(arr[1:])[None,:].to(dev)
out=m(input_ids=x, labels=y); out.loss.backward()
rows=[]
for n,p in m.named_parameters():
    if ".gate." in n:
        g=p.grad
        rows.append((n, tuple(p.shape), None if g is None else float(g.abs().max())))
print("loss", float(out.loss))
for r in rows[:6]: print(r)
import collections
stats=collections.defaultdict(lambda:[0,0.0])
for n,p in m.named_parameters():
    if ".gate." in n:
        kind=n.split(".")[-2]+"."+n.split(".")[-1]
        stats[kind][0]+=1
        stats[kind][1]=max(stats[kind][1], 0.0 if p.grad is None else float(p.grad.abs().max()))
print("per-kind (count, max|grad|):", dict(stats))
