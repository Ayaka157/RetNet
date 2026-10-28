import numpy as np
a=np.load("data_cache/pretrain_v2/chinese_fineweb_edu_v2_00000.npy",mmap_mode="r")
n=a.shape[0]
print("cfe0 shape",a.shape,"dtype",a.dtype)
# count candidate special ids on first 5M tokens
x=np.asarray(a[:5_000_000])
for tid in (0,1,2,3,19999):
    c=int((x==tid).sum())
    print(f"id {tid}: {c} ({100*c/len(x):.4f}%)")
print("doc boundaries ~", int((x==1).sum())+int((x==2).sum()))
