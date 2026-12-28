"""Probe (seed 0): does including the Academy room (photo) in the write — or anchoring it to zero correction — stop the old-domain harm?
"""
import sys, math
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
Rtr={d: (Ltr[d].flatten(1).numpy()-Str[d]).astype(np.float64) for d in ALL}
mu=Etr[ACADEMY_DOMAIN].mean(0); sd=Etr[ACADEMY_DOMAIN].std(0)+1e-6
def feats(E):
    Es=(E-mu)/sd
    return np.concatenate([Es, np.ones((len(Es),1),np.float32)],1).astype(np.float64)
def ev(M, add_S=True):
    out={}
    for d in ALL:
        z=feats(Ete[d])@M
        if add_S: z=z+Ste[d]
        z=torch.from_numpy(z.astype(np.float32)).view(-1,4,8,8)
        rec=render_canvas(ae,z,dev); x=test[d]
        out[d]=float(((rec-x)**2).flatten(1).mean(1).mean().item())
    old=np.mean([out[d] for d in OLD]); allm=np.mean([out[d] for d in ALL])
    return old, allm, {k:round(v,4) for k,v in out.items()}
base={}
for d in ALL:
    rec=render_canvas(ae, torch.from_numpy(Ste[d].astype(np.float32)).view(-1,4,8,8), dev)
    base[d]=float(((rec-test[d])**2).flatten(1).mean(1).mean().item())
print('slow hand only:', round(np.mean([base[d] for d in OLD]),4), round(np.mean([base[d] for d in ALL]),4))
D=257
# variant 1: include photo in the write (target = its own residual r_photo = L - S(e))
for lam in [300, 1000, 3000, 10000]:
    A=np.zeros((D,D)); B=np.zeros((D,256))
    for d in [ACADEMY_DOMAIN]+ROOM_DOMAINS:
        P=feats(Etr[d]); A+=P.T@P; B+=P.T@Rtr[d]
    M=np.linalg.solve(A+lam*np.eye(D),B)
    old,allm,per=ev(M)
    print(f'write ALL incl photo  lam={lam:>6g} old={old:.4f} all={allm:.4f} {per}')
# variant 2: rooms only, but anchor photo to zero correction (target 0 on photo, r on rooms)
for lam in [300, 1000, 3000, 10000]:
    for w in [1.0, 4.0]:
        A=np.zeros((D,D)); B=np.zeros((D,256))
        P=feats(Etr[ACADEMY_DOMAIN]); A+=w*(P.T@P)   # target zero: B gets nothing
        for d in ROOM_DOMAINS:
            P=feats(Etr[d]); A+=P.T@P; B+=P.T@Rtr[d]
        M=np.linalg.solve(A+lam*np.eye(D),B)
        old,allm,per=ev(M)
        print(f'rooms + photo zero-anchor w={w} lam={lam:>6g} old={old:.4f} all={allm:.4f} {per}')
