import json, statistics
from safetensors import safe_open
ckpts={"ep3":"checkpoints/retnet_500m_v15b_ep3","v15b":"checkpoints/retnet_500m_v15b","500m_growth":"checkpoints/retnet_500m","v21":"checkpoints/retnet_500m_v21_export"}
for name,path in ckpts.items():
    with safe_open(path+"/model.safetensors",framework="pt") as f:
        keys=[k for k in f.keys() if k.endswith("msr.gamma")]
        g={k:f.get_tensor(k) for k in keys}
    live=[]; dead=[]
    for k in sorted(g, key=lambda x:int(x.split(".")[1])):
        i=int(k.split(".")[1]); v=g[k].tolist()
        nl=12 if i<18 else 16
        live+=v[:nl]; dead+=v[nl:]
    print(f"{name:12s} n_tensors={len(g)} live_heads_median={statistics.median(live):.4f} live_min={min(live):.4f} live_max={max(live):.4f} dead_uniq={sorted(set(round(x,6) for x in dead))[:3]}")
# design formula values for 22 heads
print("design 1-2^(-5-h):", [round(1-2**(-5-h),6) for h in range(22)])
print("half-life design h0..11:", [round(0.693147/(-__import__('math').log(1-2**(-5-h))),1) for h in range(12)])
# exact weighted means from holdout_eval.jsonl
rows=[json.loads(l) for l in open("logs/holdout_eval.jsonl")]
for r in rows:
    pf=r["per_file"]; tot=sum(p["tokens"] for p in pf)
    w=sum(p["loss"]*p["tokens"] for p in pf)/tot
    print(r["tag"], "tokens",tot,"weighted",round(w,6),"reported",round(r["loss"],6))
