from common import *
tr = atd.load(); gt = gt_codes()
N = tr.n_frames
near = tr.mas_cercano_al_balon(); tn = np.where(near>=0, tr.equipo[np.clip(near,0,None)], -1)
d = tr.distancia_al_balon(); dmin = np.nanmin(np.where(np.isfinite(d),d,np.inf),1)
mean_spd = np.load("mean_spd.npy")
HALVES=[(11185,90652),(110808,190198)]
def hold(conf_team):
    out = np.full(N, X, np.int8)
    for a,b in HALVES:
        cur = X
        for i in range(a,b):
            if conf_team[i] >= 0: cur = conf_team[i]
            out[i] = cur
    return out
X=3
def score(name, pred):
    r = pm.evaluate(gt, pred)
    full = pm.possession_stats(pm.fill_abstentions(pred, HALVES), HALVES)
    print(f"{name:<48} macroF1 {r['macro_f1']:.3f}  spellF1 {r['spell_f1_mean']:.3f}  poss(win) {r['n_pred_spells']:>3}/17   full-match poss {full['n_spells']:>4}  mean {full['mean_duration_s']:.1f}s")
for thr in [1.0, 1.5, 2.5]:
    conf = np.where((dmin<thr)&(tn>=0), tn, -1)
    score(f"hold last team with dmin<{thr}m (no D)", hold(conf))
# require persistence: team must be nearest+close for k consecutive frames
for k in [5, 12, 25]:
    conf = np.where((dmin<1.5)&(tn>=0), tn, -1)
    s = pd.Series(conf)
    stable = np.full(N,-1)
    for t_ in (0,1):
        run = s.eq(t_).astype(int).groupby(s.ne(t_).cumsum()).cumsum().values
        stable[run>=k] = t_
    base = hold(stable)
    score(f"hold, need {k} consecutive close frames (no D)", base)
    # add D from low player speed
    sm = pd.Series(mean_spd).rolling(75,center=True,min_periods=1).mean().values
    for vthr in [1.0, 1.3]:
        p = base.copy(); dead = (sm<vthr)
        p[dead & (p!=X)] = 2
        score(f"  + D where 3s mean player speed < {vthr}", p)
