"""Probe: does a LOCAL written memory (kNN residual table) beat the global linear M?
Seed 0, 64x64 studio. Store (e, r) pairs for the three rooms as they arrive (one pass);
read z = S(e) + weighted mean of r over the k nearest stored e's. No SGD anywhere.
"""
import sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "atelier" / "src"))
from atelier.canvas import EyeCanvas, HandAdapter, eval_domains, load_canvas, native_latents, render_canvas, train_eye_hand
from atelier.pacs import ACADEMY_DOMAIN, DOMAINS, ROOM_DOMAINS, load_pacs
from atelier.validate import _seed_all
ALL=list(DOMAINS); OLD=[ACADEMY_DOMAIN, ROOM_DOMAINS[0], ROOM_DOMAINS[1]]
dev=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
pacs=load_pacs(ROOT.parent/'atelier'/'data'/'pacs'); ae=load_canvas(dev)
Ltr={d: native_latents(ae,pacs['train'][d],dev) for d in ALL}; Lte={d: native_latents(ae,pacs['test'][d],dev) for d in ALL}
_seed_all(0); train=pacs['train']; test=pacs['test']
eye=EyeCanvas().to(dev); hand=HandAdapter().to(dev)
train_eye_hand(eye,hand,train[ACADEMY_DOMAIN],Ltr[ACADEMY_DOMAIN],epochs=20,batch=128,lr=1e-3,seed=100,device=dev)
for p in eye.parameters(): p.requires_grad_(False)
eye.eval(); hand.eval()
Etr={d: eye(train[d].to(dev)).float().cpu().flatten(1).numpy() for d in ALL}
Ete={d: eye(test[d].to(dev)).float().cpu().flatten(1).numpy() for d in ALL}
with torch.no_grad():
    Str={d: hand(torch.from_numpy(Etr[d]).view(-1,4,8,8).to(dev)).flatten(1).cpu().numpy() for d in ALL}
    Ste={d: hand(torch.from_numpy(Ete[d]).view(-1,4,8,8).to(dev)).flatten(1).cpu().numpy() for d in ALL}
Rtr={d: (Ltr[d].flatten(1).numpy()-Str[d]).astype(np.float32) for d in ALL}

def eval_residual(knn_fn, name, add_S=True):
    out={}
    for d in ALL:
        rhat = knn_fn(Ete[d])
        z = (Ste[d] + rhat) if add_S else rhat
        z = torch.from_numpy(z.astype(np.float32)).view(-1,4,8,8)
        rec = render_canvas(ae, z, dev); x = test[d]
        out[d]=float(((rec-x)**2).flatten(1).mean(1).mean().item())
    old=float(np.mean([out[d] for d in OLD])); allm=float(np.mean([out[d] for d in ALL]))
    print(f"{name:<38} old={old:.4f} all={allm:.4f}  " + " ".join(f"{k[:5]}:{v:.4f}" for k,v in out.items()))
    return old, allm

# stored memory = all train plates of the rooms (one pass, one r per plate, 1 KB each)
keys = np.concatenate([Etr[d] for d in ROOM_DOMAINS], 0)
vals = np.concatenate([Rtr[d] for d in ROOM_DOMAINS], 0)
mu = Etr[ACADEMY_DOMAIN].mean(0); sd = Etr[ACADEMY_DOMAIN].std(0)+1e-6
kn = (keys-mu)/sd; vn = (vals*1.0).astype(np.float32)
knsq = (kn*kn).sum(1)

def make_knn_k(ks=(1,8,32,128), temp=1.0):
    def fn(Q):
        q=(Q-mu)/sd; qsq=(q*q).sum(1, keepdims=True)
        D = qsq + knsq[None,:] - 2*(q@kn.T)
        out=np.empty((len(q), 256), np.float32)
        k=max(ks)
        idx=np.argpartition(D, k, axis=1)[:, :k]
        for i in range(len(q)):
            di=D[i, idx[i]]; order=np.argsort(di); ii=idx[i][order]; dd=di[order]
            w=1.0/(dd+1e-3)
            out[i]=(vn[ii]*w[:,None]).sum(0)/w.sum()
        return out
    return fn

for k in (1, 8, 32, 128):
    def fn(Q, k=k):
        q=(Q-mu)/sd; qsq=(q*q).sum(1, keepdims=True)
        D = qsq + knsq[None,:] - 2*(q@kn.T)
        idx=np.argpartition(D, k, axis=1)[:, :k]
        out=np.empty((len(q), 256), np.float32)
        for i in range(len(q)):
            ii=idx[i]; dd=D[i, ii]; order=np.argsort(dd); ii=ii[order]; dd=dd[order]
            w=1.0/(dd+1e-3); out[i]=(vn[ii]*w[:,None]).sum(0)/w.sum()
        return out
    eval_residual(fn, f"kNN residual · all rooms stored · k={k}")
print("memory of all room pairs:", round(keys.nbytes*2/1e6,2), "MB (e + r, float32)")
print("slow hand only (no write) old/all: please compare 0.0126 / 0.0118 seed 0")
