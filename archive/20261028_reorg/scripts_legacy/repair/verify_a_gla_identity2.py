import os, sys
os.environ["RETNET_FAST_CHUNKWISE"]="1"
sys.path.insert(0,"."); sys.path.insert(0,"scripts/repair")
import numpy as np, torch
from gla_bench import load, patch_gla
FILES=["chinese_fineweb_edu_v2","cosmopedia","fineweb_edu","open_web_math","wikipedia_zh"]
wins=[]
for n in FILES:
    a=np.load(f"data_cache/pretrain_v2/{n}_val.npy", mmap_mode="r")
    for w in range(2):
        arr=np.asarray(a[w*2049:(w+1)*2049],dtype=np.int64); wins.append((n,arr[:-1],arr[1:]))
dev="cuda"
m=load(device=dev, dtype=torch.bfloat16).eval()
def ev(m):
    per={}; tl=tt=0
    with torch.inference_mode():
        for n,xi,yi in wins:
            x=torch.from_numpy(xi)[None,:].to(dev); y=torch.from_numpy(yi)[None,:].to(dev)
            l=float(m(input_ids=x,labels=y).loss); tl+=l*y.numel(); tt+=y.numel()
            per.setdefault(n,[0.,0]); per[n][0]+=l*y.numel(); per[n][1]+=y.numel()
    return tl/tt,{k:v[0]/v[1] for k,v in per.items()}
b,bp=ev(m)
patch_gla(m, layers="all", rank=8, groups=1, device=dev, dtype=torch.bfloat16)
c,cp=ev(m)
print(f"[planner shipped path, bf16 cuda] criterion-style loss {b:.6f} -> {c:.6f}  delta={c-b:+.2e} nat")
for k in FILES: print(f"   {k:26s} {bp[k]:.5f} -> {cp[k]:.5f} d={cp[k]-bp[k]:+.2e}")
print("gate dtypes:", [p.dtype for n,p in m.named_parameters() if ".gate." in n][:4])
