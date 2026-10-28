import json, torch
from safetensors import safe_open
for name in ("v21_revived","v21_revived2"):
    p=f"checkpoints/repair_probe/{name}"
    rep=json.load(open(p+"/revive_report.json"))
    print("###",name,"report params:",rep["params"],"gamma:",rep["gamma"])
    with safe_open(p+"/model.safetensors",framework="pt") as f:
        keys=list(f.keys()); nz=0; tot=0; details={}
        for k in keys:
            t=f.get_tensor(k); nz+=int((t!=0).sum()); tot+=t.numel()
        for k in ["blocks.18.msr.out_proj.weight","blocks.18.ffn.2.weight","blocks.19.msr.out_proj.weight","blocks.19.ffn.2.weight"]:
            t=f.get_tensor(k); details[k]={"rows768_1024_nz":int((t[768:1024]!=0).sum()),"rows1024_1408_nz":int((t[1024:1408]!=0).sum()),"rows0_768_nz":int((t[0:768]!=0).sum())}
        for k in ["final_norm.gamma_new","final_norm.beta_new","blocks.18.norm1.gamma_new","blocks.18.norm1.beta_new","blocks.18.norm2.gamma_new","blocks.19.norm2.beta_new"]:
            t=f.get_tensor(k); details[k]={"nz":int((t!=0).sum()),"n":t.numel(),"absmax":round(float(t.abs().max()),6)}
    print("file nonzero:",f"{nz:,}/{tot:,}  zeros={tot-nz:,}")
    print(json.dumps(details,indent=1))
