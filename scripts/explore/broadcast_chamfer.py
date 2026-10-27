from common import *
tt = atd.load("tactical"); bb = atd.load("broadcast")
P = np.array([105.3,68.0],np.float32)
txy = np.nan_to_num(tt.xy*P, nan=1e4); bxy = bb.xy*P
nb = bb.n_frames; W=125; K=5
tmap = np.full(nb,-1); errs=[]; offs=[]
prev=None
for s in range(0, nb-W, W):
    fr = s + np.linspace(0,W-1,K).astype(int)
    pts = [bxy[f][np.isfinite(bxy[f,:,0])] for f in fr]
    if sum(len(p)>=4 for p in pts) < 4: continue
    cands = np.r_[np.arange(2500,6500,2), np.arange(25000,29000,2)]
    if prev is not None: cands = np.unique(np.r_[np.arange(prev-150,prev+151), cands])
    cost = np.zeros(len(cands)); 
    for f,p in zip(fr,pts):
        if len(p)<4: continue
        a = f+cands; a = np.clip(a,0,len(txy)-1)
        T = txy[a]                                   # (C,46,2)
        d = np.sqrt(((p[None,:,None,:]-T[:,None,:,:])**2).sum(-1)).min(2)   # (C, n_b)
        cost += np.median(d,1)
    j = np.argmin(cost); c = cost[j]/K
    errs.append(c)
    if c < 1.5:   # metres
        tmap[s:s+W] = np.arange(s,s+W)+cands[j]; prev = cands[j]; offs.append((s,cands[j]))
errs=np.array(errs)
print("window chamfer median error (m) pct", np.percentile(errs,[10,25,50,75,90]).round(2))
ok=tmap>=0; print("broadcast frames aligned: %.3f"%ok.mean())
o = np.array(offs); 
print("offset changes (jumps > 10 frames):", int(np.sum(np.abs(np.diff(o[:,1]))>10)), " sample:", o[::40].tolist())
bi=np.flatnonzero(ok); ti=tmap[ok]
both = tt.balon_visible[ti] & bb.balon_visible[bi]
dball = np.hypot(*((tt.balon[ti][both]-bb.balon[bi][both])*P).T)
print("ball dist both-visible (m) pct", np.percentile(dball,[25,50,75,90]).round(2))
HALVES=[(11185,90652),(110808,190198)]
g=np.zeros(tt.n_frames,bool)
for a,b in HALVES: g[a:b]=True
cov=np.zeros(tt.n_frames,bool); cov[ti]=True
bcov=np.zeros(tt.n_frames,bool); bcov[ti[bb.balon_visible[bi]]]=True
miss = g & ~tt.balon_visible
print("graded covered by aligned broadcast: %.3f"%cov[g].mean())
print("of tactical-missing-ball graded frames covered by broadcast: %.3f; broadcast sees ball on %.3f of those"%((miss&cov).sum()/miss.sum(), (miss&bcov).sum()/max(1,(miss&cov).sum())))
print("combined ball vis graded: %.3f vs %.3f"%((tt.balon_visible|bcov)[g].mean(), tt.balon_visible[g].mean()))
np.save("bcast_tmap.npy", tmap)
