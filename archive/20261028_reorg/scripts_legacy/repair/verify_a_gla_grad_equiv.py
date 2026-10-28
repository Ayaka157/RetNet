import os, sys
os.environ["RETNET_FAST_CHUNKWISE"]="1"
sys.path.insert(0,"."); sys.path.insert(0,"scripts/repair")
import torch
from retnet_hf.retention_fast import chunkwise_batched
from gla_kernel import gla_chunkwise
B,H,L,kd,vd,C=1,22,2048,64,128,128
torch.manual_seed(0)
q=(torch.randn(B,H,L,kd,device="cuda")*0.1).to(torch.bfloat16).requires_grad_(True)
k=(torch.randn(B,H,L,kd,device="cuda")*0.1).to(torch.bfloat16).requires_grad_(True)
v=(torch.randn(B,H,L,vd,device="cuda")*0.1).to(torch.bfloat16).requires_grad_(True)
gamma=torch.linspace(0.55,0.95,H,device="cuda")
g=torch.log(gamma)[None,None,:].expand(B,L,H).contiguous()
def grads(fn):
    q.grad=k.grad=v.grad=None
    o,_=fn(); o.float().sum().backward()
    return [x.grad.clone() for x in (q,k,v)]
gb=grads(lambda: chunkwise_batched(q,k,v,gamma,None,C))
gg=grads(lambda: gla_chunkwise(q,k,v,g,None,C))
for name,a,b in zip(("dq","dk","dv"),gb,gg):
    print(f"{name}: max|diff|={float((a-b).abs().max()):.3e}  rel={float((a-b).abs().max())/max(1e-9,float(a.abs().max())):.2e}  scale={float(a.abs().max()):.3f}")
