"""Probe richer closed-form feature bases for the Written Hand (seed 0, val-selected lambda).

Bases:
  eye_penult : Eye penultimate (128x8x8 = 8192) -> random projection to 512
  hand_penult: Slow Hand penultimate (64x8x8 = 4096) -> random projection to 1024
  pixels     : 8x8 average-pooled RGB (192 dims)
All on top of the frozen Slow Hand residual r = L - S(e), cumulative ridge.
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

@torch.no_grad()
def penult_eye(x):
    h=x*2-1
    for i in range(6): h=eye.net[i](h)
    return h.cpu().numpy().astype(np.float32)  # (N,128,8,8)
@torch.no_grad()
def penult_hand(z):
    h=z
    for i in range(6): h=hand.net[i](h)
    return h.cpu().numpy().astype(np.float32)  # (N,64,8,8)

with torch.no_grad():
    Str={d: hand(eye(train[d].to(dev))).flatten(1).cpu().numpy() for d in ALL}
    Ste={d: hand(eye(test[d].to(dev))).flatten(1).cpu().numpy() for d in ALL}
Rtr={d:(Ltr[d].flatten(1).numpy()-Str[d]).astype(np.float64) for d in ALL}
Etr={d: eye(train[d].to(dev)).cpu() for d in ALL}; Ete={d: eye(test[d].to(dev)).cpu() for d in ALL}

# features on train/test
def pooled_rgb(x, k=8):
    x=torch.nn.functional.adaptive_avg_pool2d(x.to(dev), k).cpu().numpy().reshape(len(x),-1).astype(np.float32)
    return x
feats={}
pen_tr={d: penult_eye(train[d].to(dev)) for d in ALL}; pen_te={d: penult_eye(test[d].to(dev)) for d in ALL}
hpen_tr={d: penult_hand(Etr[d].to(dev)) for d in ALL}; hpen_te={d: penult_hand(Ete[d].to(dev)) for d in ALL}
px_tr={d: pooled_rgb(train[d]) for d in ALL}; px_te={d: pooled_rgb(test[d]) for d in ALL}

def flat(A): return A.reshape(len(A),-1)
def zscore_fit(X): return X.mean(0), X.std(0)+1e-6

# eye penult: random projection 8192 -> 512, tanh
rng=np.random.default_rng(777); Re=rng.normal(0,1/math.sqrt(8192),(8192,512)).astype(np.float32); be=rng.normal(0,0.5,(512,)).astype(np.float32)
mu,sd=zscore_fit(flat(pen_tr[ACADEMY_DOMAIN]))
def eye_pen_feats(d, split): X=(flat(pen_tr if split=='tr' else pen_te)[d]) if False else (flat(pen_tr[d]) if split=='tr' else flat(pen_te[d]))
# simpler explicit builders
def mk_eye_proj(d, tr):
    X=flat(pen_tr[d]) if tr else flat(pen_te[d]); Xs=(X-mu)/sd
    return np.concatenate([np.tanh(Xs@Re+be), np.ones((len(Xs),1),np.float32)],1).astype(np.float64)
# hand penult: random projection 4096 -> 1024, tanh
Rh=rng.normal(0,1/math.sqrt(4096),(4096,1024)).astype(np.float32); bh=rng.normal(0,0.5,(1024,)).astype(np.float32)
muh,sdh=zscore_fit(flat(hpen_tr[ACADEMY_DOMAIN]))
def mk_hand_proj(d, tr):
    X=flat(hpen_tr[d]) if tr else flat(hpen_te[d]); Xs=(X-muh)/sdh
    return np.concatenate([np.tanh(Xs@Rh+bh), np.ones((len(Xs),1),np.float32)],1).astype(np.float64)
# pixels 8x8x3
mup,sdp=zscore_fit(px_tr[ACADEMY_DOMAIN])
def mk_pix(d,tr):
    X=px_tr[d] if tr else px_te[d]; Xs=(X-mup)/sdp
    return np.concatenate([Xs, np.ones((len(Xs),1),np.float32)],1).astype(np.float64)

def eval_M(feats_fn, M, add_S=True):
    out={}
    for d in ALL:
        z=feats_fn(d,False)@M
        if add_S: z=z+Ste[d]
        z=torch.from_numpy(z.astype(np.float32)).view(-1,4,8,8)
        rec=render_canvas(ae,z,dev); x=test[d]
        out[d]=float(((rec-x)**2).flatten(1).mean(1).mean().item())
    old=np.mean([out[d] for d in OLD]); allm=np.mean([out[d] for d in ALL])
    return old, allm, {k:round(v,4) for k,v in out.items()}

def sweep(name, feats_fn, D, lams):
    print(f'--- {name} D={D} ---')
    for lam in lams:
        A=np.zeros((D,D)); B=np.zeros((D,256))
        for d in ROOM_DOMAINS:
            P=feats_fn(d,True); A+=P.T@P; B+=P.T@Rtr[d]
        M=np.linalg.solve(A+lam*np.eye(D),B)
        old,allm,per=eval_M(feats_fn,M)
        print(f'  lam={lam:>8g} old={old:.4f} all={allm:.4f} {per}')

sweep('slow_hand_only', None, 0, []) if False else None
base_old=np.mean([float(((render_canvas(ae, torch.from_numpy((Ste[d]).astype(np.float32)).view(-1,4,8,8),dev)-test[d])**2).flatten(1).mean(1).mean().item()) for d in OLD])
base_all=np.mean([float(((render_canvas(ae, torch.from_numpy((Ste[d]).astype(np.float32)).view(-1,4,8,8),dev)-test[d])**2).flatten(1).mean(1).mean().item()) for d in ALL])
print('SLOW HAND ONLY old/all:', round(base_old,4), round(base_all,4))
sweep('eye_penult_proj512', mk_eye_proj, 513, [10,100,1000,3000,10000,30000])
sweep('hand_penult_proj1024', mk_hand_proj, 1025, [10,100,1000,3000,10000,30000])
sweep('pixels_8x8', mk_pix, 193, [10,100,1000,3000,10000])
