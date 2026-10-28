"""exp-051 part 2 (VD15 / BR10): camera motion as a sensor of possession changes, dead ball and long balls.

Per camera (broadcast "bc", tactical "tc"): pan speed / acceleration of the aim (m/s, m/s^2 on the pitch,
computed inside continuous shots only: no homography gaps, no cuts) and zoom rate (d log zoom / dt).
  1. event-locked means (-5..+5 s) around (i) v4 team changes with the ball visible, (ii) v4 D starts and
     ends, (iii) long balls (provider ball visible and moving > 25 m in < 2 s);
  2. AUC of "v4 team change within +-1 s" from the pan features (live, ball visible), single features and a
     small HGB cross-fitted by halves; the provider ball speed as a reference (it uses the ball);
  3. inside real gaps (>= 2 s, v4 mostly live): does fast panning flag a possession change / a long ball
     across the gap (lab team before vs 3 s after; ball displacement between the gap edges)?
Public window excluded everywhere. Aggregate statistics only.
    uv run python scripts/explore/exp051_camera_motion.py
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from exp051_camlib import CAMS, camera_basics, context, gaps
from rvlib import FPS

HALF_W = 3          # frames each side for the central differences
JUMP = 5.0          # m per frame: a cut between two valid shots
LONG_D, LONG_T = 25.0, 2 * FPS
WIN = 5 * FPS
SHOW = (-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3)


def shot_runs(aim):
    """Run id of continuous shots (finite aim, no jump > JUMP m between frames); -1 elsewhere."""
    ok = np.isfinite(aim[:, 0])
    step = np.r_[np.inf, np.hypot(*np.diff(aim, axis=0).T)]
    new = ok & ~(np.r_[False, ok[:-1]] & (step <= JUMP))
    rid = np.cumsum(new)
    return np.where(ok, rid, -1)


def central_diff(x, rid, k=HALF_W):
    """(x[t+k] - x[t-k]) / (2k / FPS), only when t-k, t, t+k lie in the same shot."""
    n = len(x)
    d = np.full(x.shape, np.nan)
    t = np.arange(k, n - k)
    same = (rid[t] >= 0) & (rid[t - k] == rid[t]) & (rid[t + k] == rid[t])
    d[t[same]] = (x[t[same] + k] - x[t[same] - k]) * FPS / (2 * k)
    return d


def motion(c):
    aim = c["aim"].astype(np.float64)
    rid = shot_runs(aim)
    roll = np.column_stack([pd.Series(aim[:, i]).rolling(5, center=True).mean().values for i in (0, 1)])
    same = (rid >= 0) & (np.roll(rid, 2) == rid) & (np.roll(rid, -2) == rid)
    sm = np.where(same[:, None], roll, aim)
    sm[rid < 0] = np.nan
    v = central_diff(sm, rid)
    speed = np.hypot(*v.T)
    acc = np.hypot(*central_diff(v, rid).T)
    zr = central_diff(np.log(c["zoom"].astype(np.float64)), rid)
    sp_max = pd.Series(speed).rolling(2 * FPS + 1, center=True, min_periods=FPS).max().values
    return dict(speed=speed, acc=acc, zoom_rate=zr, vx=np.abs(v[:, 0]), speed_max1s=sp_max)


def locked(sig, events, n):
    lags = np.arange(-WIN, WIN + 1)
    idx = events[:, None] + lags[None]
    ok = (idx >= 0) & (idx < n)
    vals = np.where(ok, sig[np.clip(idx, 0, n - 1)], np.nan)
    return lags, np.nanmean(vals, 0), vals


def events_of(ctx):
    pred, bv, ok = ctx["pred"], ctx["bv"], (ctx["half"] >= 0) & ~ctx["pub"]
    p0, p1 = pred[:-1], pred[1:]
    t = np.arange(1, len(pred))
    ev = {}
    ev["team change (ball visible)"] = t[np.isin(p0, (0, 1)) & np.isin(p1, (0, 1)) & (p0 != p1) & bv[1:] & ok[1:]]
    ev["D start"] = t[np.isin(p0, (0, 1)) & (p1 == 2) & ok[1:]]
    ev["D end"] = t[(p0 == 2) & np.isin(p1, (0, 1)) & ok[1:]]
    lt = ctx["m"]["lab"]["team"]
    q0, q1 = lt[:-1], lt[1:]
    ev["pseudo-label team change"] = t[(q0 >= 0) & (q1 >= 0) & (q0 != q1) & bv[1:] & ok[1:]]
    b = ctx["ball"]
    vis_run = pd.Series(bv.astype(int)).rolling(LONG_T + 1).sum().shift(-LONG_T).values == LONG_T + 1
    disp = np.full(len(b), np.nan)
    disp[:-LONG_T] = np.hypot(*(b[LONG_T:] - b[:-LONG_T]).T)
    cand = vis_run & (disp > LONG_D) & ok & ctx["live"]
    ev["long ball (>25 m in 2 s)"] = np.flatnonzero(cand & ~np.r_[False, cand[:-1]])
    return ev


def main():
    ctx = context()
    cams = camera_basics(ctx)
    n = ctx["n"]
    mot = {c: motion(cams[c]) for c in CAMS}
    ev = events_of(ctx)
    base = (ctx["half"] >= 0) & ~ctx["pub"] & ctx["live"]
    for c in CAMS:
        print(f"\n[{c}] pan speed in live play: median {np.nanmedian(mot[c]['speed'][base]):.2f} m/s, "
              f"p90 {np.nanpercentile(mot[c]['speed'][base], 90):.2f}; usable {np.isfinite(mot[c]['speed'][base]).mean():.0%} of live frames")
        for sname in ("speed", "acc", "zoom_rate"):
            s = mot[c][sname]
            bmean = np.nanmean(s[base])
            print(f"  {sname} (live mean {bmean:+.3f}); event-locked mean at " + " ".join(f"{x:+g}s" for x in SHOW))
            for en, e in ev.items():
                lags, mu, vals = locked(s, e, n)
                row = " ".join(f"{mu[lags == int(x * FPS)][0]:7.3f}" for x in SHOW)
                core = np.abs(lags) <= 3 * FPS
                pk = lags[core][np.nanargmax(mu[core])] / FPS
                # per-event lag of the local maximum within +-2 s
                w = np.abs(lags) <= 2 * FPS
                vv = vals[:, w]
                good = np.isfinite(vv).sum(1) > FPS
                ev_lag = lags[w][np.nanargmax(np.where(np.isfinite(vv[good]), vv[good], -np.inf), 1)] / FPS
                print(f"    {en:<26} n={len(e):4d} {row} | peak at {pk:+.2f} s, x{np.nanmax(mu[core]) / bmean if sname != 'zoom_rate' else np.nan:.2f} "
                      f"of live mean; per-event max lag p25/50/75 {np.percentile(ev_lag, 25):+.2f}/{np.median(ev_lag):+.2f}/{np.percentile(ev_lag, 75):+.2f} s")

    # 1b) pan speed as a level signal of the dead ball (v4 D vs live, graded, public window excluded)
    gr = (ctx["half"] >= 0) & ~ctx["pub"] & np.isin(ctx["pred"], (0, 1, 2))
    isd = ctx["pred"] == 2
    print("\nAUC of v4 D vs live from the pan level (2 s centred mean; low pan = D)")
    for c in CAMS:
        lvl = pd.Series(mot[c]["speed"]).rolling(2 * FPS + 1, center=True, min_periods=FPS // 2).mean().values
        zl = pd.Series(cams[c]["zoom"].astype(float)).rolling(2 * FPS + 1, center=True, min_periods=FPS // 2).mean().values
        for name, v in (("pan level", -lvl), ("zoom level (m/100px)", zl)):
            mm = gr & np.isfinite(v)
            print(f"  {c} {name:<22} AUC {roc_auc_score(isd[mm], v[mm]):.3f} (coverage of D {np.isfinite(v)[gr & isd].mean():.0%}, live {np.isfinite(v)[gr & ~isd].mean():.0%})")

    # 2) AUC of "team change within +-1 s" (live, ball visible), for the v4 changes and the pseudo-label ones
    m = base & ctx["bv"]
    b = ctx["ball"]
    bsp = np.full(n, np.nan)
    bsp[1:] = np.hypot(*np.diff(b, axis=0).T) * FPS
    bsp_max = pd.Series(np.where(ctx["bv"], np.minimum(bsp, 50), np.nan)).rolling(2 * FPS + 1, center=True, min_periods=FPS).max().values
    for evname in ("team change (ball visible)", "pseudo-label team change"):
        auc_change(ctx, mot, ev[evname], m, bsp_max, evname)

    # 3) inside real gaps with live play
    gap_analysis(ctx, cams, mot)


def auc_change(ctx, mot, events, m, bsp_max, evname):
    n = ctx["n"]
    chg = np.zeros(n, bool)
    for t in events:
        chg[max(t - FPS, 0):t + FPS + 1] = True
    print(f"\nAUC of '{evname} within +-1 s' (live, ball visible; positives {chg[m].mean():.1%} of {m.sum()} frames)")
    feats_all = []
    for c in CAMS:
        for k in ("speed", "acc", "zoom_rate", "speed_max1s"):
            s = mot[c][k]
            s = np.abs(s) if k == "zoom_rate" else s
            mm = m & np.isfinite(s)
            print(f"  {c} {k:<12} AUC {roc_auc_score(chg[mm], s[mm]):.3f} (coverage {mm.sum() / m.sum():.0%})")
        lag_cols = [np.roll(mot[c]["speed"], L) for L in (-FPS, -FPS // 2, 0, FPS // 2, FPS)]
        feats_all += lag_cols + [mot[c]["acc"], np.abs(mot[c]["zoom_rate"]), mot[c]["speed_max1s"]]
    X = np.column_stack(feats_all)
    p = np.full(n, np.nan)
    for h in (0, 1):
        tr = np.flatnonzero(m & (ctx["half"] == h))[::3]
        te = m & (ctx["half"] == 1 - h)
        p[te] = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15, random_state=0).fit(X[tr], chg[tr]).predict_proba(X[te])[:, 1]
    print(f"  HGB on pan / acc / zoom of both cameras (cross-fitted by halves) AUC {roc_auc_score(chg[m], p[m]):.3f}")
    mm = m & np.isfinite(bsp_max)
    print(f"  reference (uses the ball): provider ball max speed in +-1 s AUC {roc_auc_score(chg[mm], bsp_max[mm]):.3f}")


def gap_analysis(ctx, cams, mot):
    n, b = ctx["n"], ctx["ball"]
    lab_team = ctx["m"]["lab"]["team"]
    rows = []
    for a, e in gaps(ctx, min_len=2 * FPS):
        if ctx["pub"][a] or a < 1 or ctx["half"][a] < 0:
            continue
        dead = np.mean(ctx["pred"][a:e] == 2)
        if dead >= 0.5:
            continue
        after = min(e + 3 * FPS, n - 1)
        if ctx["half"][after] != ctx["half"][a]:
            continue
        r = dict(dur=(e - a) / FPS, before=lab_team[a - 1], after=lab_team[after],
                 ball_disp=np.hypot(*(b[e] - b[a - 1])) if ctx["bv"][e] and ctx["bv"][a - 1] else np.nan)
        for c in CAMS:
            s = mot[c]["speed"][a:e]
            aim = cams[c]["aim"][a:e]
            fin = np.flatnonzero(np.isfinite(aim[:, 0]))
            r[f"{c}_cov"] = np.isfinite(s).mean()
            r[f"{c}_max"] = np.nanmax(s) if np.isfinite(s).any() else np.nan
            r[f"{c}_p90"] = np.nanpercentile(s, 90) if np.isfinite(s).any() else np.nan
            r[f"{c}_disp"] = np.hypot(*(aim[fin[-1]] - aim[fin[0]])) if len(fin) > 1 else np.nan
        rows.append(r)
    g = pd.DataFrame(rows)
    g = g[(g.before >= 0) & (g.after >= 0)]
    g["changed"] = g.before != g.after
    g["long"] = g.ball_disp > LONG_D
    print(f"\nReal gaps >= 2 s with v4 mostly live (public window excluded): n={len(g)}, median {g.dur.median():.1f} s; "
          f"team changed across the gap {g.changed.mean():.0%}; ball moved > 25 m between the edges {g.long.mean():.0%}")
    for target in ("changed", "long"):
        print(f"  AUC for '{target}':  duration {roc_auc_score(g[target], g.dur):.3f}")
        for c in CAMS:
            for k in ("max", "p90", "disp"):
                col = g[f"{c}_{k}"]
                ok = col.notna()
                if ok.sum() > 10 and g[target][ok].nunique() == 2:
                    print(f"    {c} pan {k:<5} AUC {roc_auc_score(g[target][ok], col[ok]):.3f} (n={ok.sum()})")
    for c in CAMS:
        ok = g[f"{c}_disp"].notna() & g.ball_disp.notna()
        rho = spearmanr(g[f"{c}_disp"][ok], g.ball_disp[ok])[0]
        print(f"  {c}: Spearman(aim displacement across the gap, ball displacement) {rho:.2f} (n={ok.sum()})")


if __name__ == "__main__":
    main()
