from common import *
gt = gt_codes(); tr = atd.load()
bv = tr.balon_visible
near = tr.mas_cercano_al_balon()
team_near = np.where(near>=0, tr.equipo[np.clip(near,0,None)], -1)
dist = tr.distancia_al_balon(); dmin = np.nanmin(np.where(np.isfinite(dist),dist,np.inf),axis=1)
dmin[~np.isfinite(dmin)] = np.nan
bx, by = tr.balon[:,0], tr.balon[:,1]
# ball speed from positions (m/s)
bm = tr.metros(tr.balon)
bspd = np.r_[np.nan, np.hypot(*np.diff(bm,axis=0).T)*25]
nvis = tr.visible.sum(1)
print(f"{'seg':<4}{'start':>7}{'len':>6} {'ballvis':>8} {'out01':>6} {'near=lab':>9} {'dmin_med':>9} {'spd_med':>8} {'bspdfld':>8} {'nvis':>5}")
for s,e,l in runs(gt):
    sl = slice(s,e); v = bv[sl]
    out = np.mean((bx[sl][v]<0)|(bx[sl][v]>1)|(by[sl][v]<0)|(by[sl][v]>1)) if v.any() else np.nan
    tn = team_near[sl]; lab = {"H":0,"A":1}.get(l)
    agree = np.mean(tn[tn>=0]==lab) if lab is not None and (tn>=0).any() else np.nan
    print(f"{l:<4}{s:>7}{e-s:>6} {v.mean():>8.2f} {out:>6.2f} {agree:>9.2f} {np.nanmedian(dmin[sl]):>9.2f} {np.nanmedian(bspd[sl]):>8.2f} {np.isfinite(tr.balon_velocidad[sl]).mean():>8.2f} {nvis[sl].mean():>5.1f}")
w = slice(LO,HI)
for k,name in [(0,"H"),(1,"A"),(2,"D")]:
    m = gt[w]==k
    print(name, "ball visible %.3f"%bv[w][m].mean(), " dmin median %.2f m"%np.nanmedian(dmin[w][m]))
print("overall ball visible all frames %.3f; graded window %.3f"%(bv.mean(), bv[w].mean()))
print("ball x range", np.nanmin(bx), np.nanmax(bx), " y range", np.nanmin(by), np.nanmax(by))
print("ball out of [0,1] fraction of visible:", np.mean(((bx<0)|(bx>1)|(by<0)|(by>1))[bv]))
print("player x range", np.nanmin(tr.xy[...,0]), np.nanmax(tr.xy[...,0]), "y", np.nanmin(tr.xy[...,1]), np.nanmax(tr.xy[...,1]))
f = np.isfinite(tr.balon_velocidad)
print("ball speed field present: %.3f of frames; when ball visible %.3f; present w/o ball pos: %d"%(f.mean(), f[bv].mean(), (f&~bv).sum()))
print("ball speed field stats", np.nanpercentile(tr.balon_velocidad,[1,50,99]))
both = f & np.isfinite(bspd)
print("corr speed field vs diff-speed:", np.corrcoef(tr.balon_velocidad[both], bspd[both])[0,1], np.median(tr.balon_velocidad[both]/np.maximum(bspd[both],1e-3)))
