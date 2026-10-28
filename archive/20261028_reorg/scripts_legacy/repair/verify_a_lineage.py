import torch
from safetensors import safe_open
paths={"growth":"checkpoints/retnet_500m","v15b":"checkpoints/retnet_500m_v15b","ep3":"checkpoints/retnet_500m_v15b_ep3","v21":"checkpoints/retnet_500m_v21_export","probe":"checkpoints/probe_500m"}
keys=["blocks.18.msr.q_proj.weight","blocks.18.msr.v_proj.weight","blocks.18.msr.out_proj.weight","blocks.18.ffn.2.weight","blocks.19.msr.q_proj.weight","blocks.0.msr.q_proj.weight","blocks.18.msr.gamma","blocks.18.norm1.beta_new","blocks.18.norm1.gamma_new"]
sd={}
for n,p in paths.items():
    with safe_open(p+"/model.safetensors",framework="pt") as f:
        sd[n]={k:f.get_tensor(k) for k in keys}
base=sd["growth"]
print("== nonzero count per shared tensor vs growth product (is zero-pattern identical?) ==")
for k in keys:
    row=[]
    for n in ("growth","v15b","ep3","v21"):
        t=sd[n][k]; row.append(f"{n}:{int((t!=0).sum())}")
    print(f"{k:45s}", " ".join(row))
print("\n== max|diff| vs growth product in regions (18/19) ==")
for k in ["blocks.18.msr.q_proj.weight","blocks.18.msr.v_proj.weight","blocks.18.msr.out_proj.weight","blocks.18.ffn.2.weight"]:
    g=base[k]
    print(k, "shape", list(g.shape))
    regions={"rows0-768 x cols0-768":(0,768,0,768),"rows0-768 x cols768-1024":(0,768,768,1024),
             "rows768-1024 x cols0-768":(768,1024,0,768),"rows768-1024 x cols768-1024":(768,1024,768,1024)}
    for rn,(r0,r1,c0,c1) in regions.items():
        if r1>g.shape[0] or c1>g.shape[1]: continue
        vals=[]
        for n in ("v15b","ep3","v21"):
            d=(sd[n][k][r0:r1,c0:c1]-g[r0:r1,c0:c1]).abs().max().item()
            vals.append(f"{n}:{d:.3e}")
        print(f"   {rn:32s}"," ".join(vals))
print("\n== probe_500m (random init) stats vs v21 slices ==")
q=sd["probe"]["blocks.18.msr.q_proj.weight"]; qv=sd["v21"]["blocks.18.msr.q_proj.weight"]
for nm,t in (("probe q[0:768,0:768]",q[0:768,0:768]),("v21 q[0:768,0:768]",qv[0:768,0:768]),
             ("probe q[768:1024,768:1024]",q[768:1024,768:1024]),("v21 q[768:1024,768:1024]",qv[768:1024,768:1024])):
    print(f"{nm:28s} std={t.std():.5f} absmax={t.abs().max():.4f} kurt={float((((t-t.mean())**4).mean()/(t.var()**2))):.2f}")
print("\n== gamma/beta evolution ==")
for n in ("growth","v15b","ep3","v21"):
    print(n,"gamma18",[round(float(x),4) for x in sd[n]["blocks.18.msr.gamma"]])
    print("   beta18",[round(float(x),4) for x in sd[n]["blocks.18.norm1.beta_new"][:6]],"absmax",round(float(sd[n]["blocks.18.norm1.beta_new"].abs().max()),5))
    print("   gamma_new18 absmax",round(float(sd[n]["blocks.18.norm1.gamma_new"].abs().max()),6))
