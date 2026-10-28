import os, sys
os.environ["RETNET_FAST_CHUNKWISE"]="1"
import numpy as np, torch
sys.path.insert(0,".")
from retnet_hf import RetNetForCausalLM
dev="cuda" if torch.cuda.is_available() else "cpu"; dtype=torch.bfloat16 if dev=="cuda" else torch.float32
m=RetNetForCausalLM.from_pretrained("checkpoints/retnet_500m_v21_export",dtype=dtype).to(dev)
m.config.mode="chunkwise"; m.config.chunk_size=128; m.eval()
def ce(lg,lab): return torch.nn.functional.cross_entropy(lg[0].float(),lab[0],reduction="none")
for name in ("chinese_fineweb_edu_v2","wikipedia_zh"):
    a=np.load(f"data_cache/pretrain_v2/{name}_val.npy",mmap_mode="r"); acc={}
    with torch.inference_mode():
        for w in range(2):
            arr=np.asarray(a[w*2049:(w+1)*2049],dtype=np.int64)
            x=torch.from_numpy(arr[:-1])[None,:].to(dev); y=torch.from_numpy(arr[1:])[None,:].to(dev)
            tf=float(ce(m(input_ids=x,labels=y).logits,y)[1792:].mean()); acc.setdefault("full",[]).append(tf)
            for P in (1792,1024,512):
                cut=2048-P
                lg=m(input_ids=x[:,cut:],labels=y[:,cut:],offset=cut).logits
                acc.setdefault(f"ctx{P}",[]).append(float(ce(lg,y[:,cut:])[-256:].mean()))
            xs,ys=x[:,1792:],y[:,1792:]
            acc.setdefault("zero",[]).append(float(ce(m(input_ids=xs,labels=ys,offset=1792).logits,ys).mean()))
    print(f"\n{name}:")
    for k in ("full","ctx1792","ctx1024","ctx512","zero"):
        print(f"  {k:8s} = {np.mean(acc[k]):.5f}")
    print(f"  Δ_ablate(zero-full)      = {np.mean(acc['zero'])-np.mean(acc['full']):+.5f}")
    print(f"  marginal ctx512-ctx1792  = {np.mean(acc['ctx512'])-np.mean(acc['ctx1792']):+.5f}")
    print(f"  marginal ctx1024-ctx1792 = {np.mean(acc['ctx1024'])-np.mean(acc['ctx1792']):+.5f}")
