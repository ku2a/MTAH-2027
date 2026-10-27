from common import *
tr = atd.load()
bv = tr.balon_visible
HALVES = [(11185,90652),(110808,190198)]
graded = np.zeros(len(bv),bool)
for a,b in HALVES: graded[a:b]=True
print("ball visible on graded: %.4f (%d/%d)"%(bv[graded].mean(), bv[graded].sum(), graded.sum()))
# per 5-minute block
for h,(a,b) in enumerate(HALVES,1):
    row=[]
    for s in range(a,b,7500):
        row.append("%2d"%round(100*bv[s:min(b,s+7500)].mean()))
    print(f"half {h} ball vis % per 5 min:", " ".join(row))
# gap lengths inside graded halves
gaps=[]
for a,b in HALVES:
    m = ~bv[a:b]; d=np.diff(np.r_[0,m.astype(int),0]); st=np.flatnonzero(d==1); en=np.flatnonzero(d==-1)
    gaps += list(en-st)
gaps=np.array(gaps)
print("n gaps", len(gaps))
for lim in [1,5,25,50,125,250,750,1500]:
    print(f"  gaps <= {lim:>5} fr: {np.mean(gaps<=lim):.3f} of gaps,  frames in gaps > {lim}: {gaps[gaps>lim].sum()/graded.sum():.3f} of graded")
print("longest gaps (s):", np.sort(gaps)[-10:]/25)
# players visible
nv = tr.visible.sum(1)
print("players visible graded: mean %.1f  pct"%nv[graded].mean(), np.percentile(nv[graded],[1,5,50,95,99]))
nh = tr.visible[:, tr.es_local].sum(1); na = tr.visible[:, tr.es_visitante].sum(1)
print("home visible mean %.2f, away %.2f; frames home>11: %.3f away>11: %.3f"%(nh[graded].mean(), na[graded].mean(), (nh[graded]>11).mean(), (na[graded]>11).mean()))
# slot tracklets
vis = tr.visible
lens=[]; nseg=[]
for s in range(tr.n_slots):
    d=np.diff(np.r_[0,vis[:,s].astype(int),0]); st=np.flatnonzero(d==1); en=np.flatnonzero(d==-1)
    lens += list(en-st); nseg.append(len(st))
lens=np.array(lens)
print("tracklets:", len(lens), " length pct (s):", np.percentile(lens,[10,50,90,99])/25)
print("per-slot coverage of graded:", np.round(vis[graded].mean(0),2))
# slots with speed always NaN while visible
spd_nan = [(np.isfinite(tr.velocidad[vis[:,s],s]).mean() if vis[:,s].any() else np.nan) for s in range(tr.n_slots)]
print("fraction of visible frames with speed, per slot:", np.round(spd_nan,2))
