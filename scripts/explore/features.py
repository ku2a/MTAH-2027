from common import *
tr = atd.load(); gt = gt_codes()
w = slice(LO,HI); g = gt[w]
spd = tr.velocidad
mean_spd = np.nanmean(spd,1)
print("speed field stats (m/s) pct", np.nanpercentile(spd,[1,50,99,99.9]).round(2))
# speed from positions to check units
xy_m = tr.metros(tr.xy); dv = np.hypot(*np.moveaxis(np.diff(xy_m,axis=0),-1,0))*25
both = np.isfinite(dv) & np.isfinite(spd[1:])
print("median ratio speedfield / diff-speed: %.3f   corr %.3f"%(np.median(spd[1:][both]/np.maximum(dv[both],1e-3)), np.corrcoef(spd[1:][both],dv[both])[0,1]))
sm = pd.Series(mean_spd).rolling(25,center=True,min_periods=1).mean().values
for k,n in enumerate("HAD"):
    m = g==k
    print(f"{n}: mean player speed (1s smooth) median {np.nanmedian(sm[w][m]):.2f}  p10 {np.nanpercentile(sm[w][m],10):.2f}  p90 {np.nanpercentile(sm[w][m],90):.2f}")
# nearest-player correctness vs distance, alive frames
near = tr.mas_cercano_al_balon()
tn = np.where(near>=0, tr.equipo[np.clip(near,0,None)], -1)
d = tr.distancia_al_balon(); dmin = np.nanmin(np.where(np.isfinite(d),d,np.inf),1)
alive = (g<2) & (tn[w]>=0)
for lo_,hi_ in [(0,1),(1,2),(2,3),(3,5),(5,10),(10,100)]:
    m = alive & (dmin[w]>=lo_) & (dmin[w]<hi_)
    print(f"dmin [{lo_},{hi_}) m: n={m.sum():>5}  nearest team == GT: {np.mean(tn[w][m]==g[m]):.3f}")
# "last confident touch" rule: hold team of last frame with dmin<1.5m
conf = (dmin<1.5) & (tn>=0)
last = np.full(len(tn), -1); cur=-1
for i in range(len(tn)):
    if conf[i]: cur = tn[i]
    last[i]=cur
m = g<2
print("hold-last-confident(<1.5m) team == GT on alive frames: %.3f"%np.mean(last[w][m]==g[m]))
print("raw nearest team == GT on alive frames with ball: %.3f"%np.mean(tn[w][alive]==g[alive]))
np.save("mean_spd.npy", mean_spd)
