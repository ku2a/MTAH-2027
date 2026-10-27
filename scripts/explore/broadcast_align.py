from common import *
tt = atd.load("tactical"); bb = atd.load("broadcast")
hb = pd.read_csv(os.path.join(atd.source_dir("broadcast"), "BAR-ATH_broadcast_homography.csv"))
print("broadcast homography valid %.3f"%hb.valid.mean())
print("broadcast: ball vis %.3f, ball vis | valid H %.3f, players vis | valid %.1f"%(bb.balon_visible.mean(), bb.balon_visible[hb.valid.values==1].mean(), bb.visible[hb.valid.values==1].sum(1).mean()))
# per-frame descriptor: home centroid, away centroid (normalised)
def desc(tr):
    return np.c_[tr.centroide(tr.es_local), tr.centroide(tr.es_visitante)]
dt, db = desc(tt), desc(bb)
# coarse alignment: for broadcast windows of 250 frames, find tactical offset minimising mean distance
W = 250; res=[]
tvalid = np.isfinite(dt).all(1)
for s in range(0, len(db)-W, 2500):
    seg = db[s:s+W]; ok = np.isfinite(seg).all(1)
    if ok.mean() < 0.6: res.append((s,None,None)); continue
    best=(None,1e9)
    # search offsets tactical = s + off
    for off in range(-5000, 60000, 5):
        a = s+off
        if a<0 or a+W>len(dt): continue
        t = dt[a:a+W]; m = ok & tvalid[a:a+W]
        if m.mean()<0.6: continue
        e = np.mean(np.abs(t[m]-seg[m]))
        if e<best[1]: best=(off,e)
    res.append((s,)+best)
for r in res: print(r)
