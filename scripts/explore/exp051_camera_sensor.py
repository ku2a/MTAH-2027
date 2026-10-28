"""exp-051 part 1 (BR11 / BR12): the camera as the ball zone -> team in possession, as a ball-free emission.

Per camera (broadcast "bc", tactical "tc"):
  1. calibrated aim: HGB regressor (aim at lags -1/0/+1/+2 s, zoom, centroid and count of in-frame players)
     -> provider ball (m), fitted on one half (live play, ball visible, outside the public window) and
     applied to the other;
  2. possession features around that zone (players of each team within R m, nearest player's team,
     nearest distances, in-frame counts, team of the player nearest the image centre);
  3. small HGB classifier of the pseudo-label lab["team"], cross-fitted by halves.
Evaluation on live (v4) frames with the ball visible, never using the ball as a feature: p_free (cache),
p_cam, and the fusion logit(p_free) + beta * logit(p_cam) with beta fitted on the other half; again on the
5 s before each real gap and after it ends. Then the decode guard vs v4 (and RV2 with --rv2).
    uv run python scripts/explore/exp051_camera_sensor.py [--rv2]
Aggregate statistics only.
"""
import argparse
import os

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from exp051_camlib import CAMS, OUT, PITCH, camera_basics, context, gaps
from rvlib import FPS, decode, poss_per_min

RADII = (5, 10, 15, 20)
LAGS = (-FPS, 0, FPS, 2 * FPS)
NEAR_GAP = 5 * FPS
EPS = 1e-3


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sig(x):
    return 1 / (1 + np.exp(-x))


def shift(a, L):
    """a[t + L] (NaN outside)."""
    out = np.full_like(a, np.nan, dtype=np.float32)
    if L >= 0:
        out[:len(a) - L] = a[L:]
    else:
        out[-L:] = a[:L]
    return out


def calibrate(ctx, c, ok):
    """Calibrated zone (m) per frame, cross-fitted by halves; prints held-out error vs the raw aim."""
    aim, zoom, cen, nin = c["aim"], c["zoom"], c["cen"], c["nin"]
    X = np.column_stack([shift(aim[:, i], L) for L in LAGS for i in (0, 1)]
                        + [zoom, cen[:, 0], cen[:, 1], np.nansum(nin, 1)])
    fit = ctx["bv"] & ctx["live"] & ~ctx["pub"] & ok
    zone = np.full((ctx["n"], 2), np.nan)
    errs = {"raw": [], "linear": [], "hgb": []}
    for h in (0, 1):
        tr = np.flatnonzero(fit & (ctx["half"] == h))[::3]
        te_all = (ctx["half"] == 1 - h) & ok
        te = fit & (ctx["half"] == 1 - h)
        for i in (0, 1):
            reg = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(X[tr], ctx["ball"][tr, i])
            zone[te_all, i] = reg.predict(X[te_all])
        A = np.c_[aim, np.ones(ctx["n"])]
        W = np.linalg.lstsq(A[tr], ctx["ball"][tr], rcond=None)[0]
        b = ctx["ball"][te]
        errs["raw"].append(np.hypot(*(aim[te] - b).T))
        errs["linear"].append(np.hypot(*(A[te] @ W - b).T))
        errs["hgb"].append(np.hypot(*(zone[te] - b).T))
    for k, e in errs.items():
        e = np.concatenate(e)
        print(f"    zone {k:<7} held-out half |err| p50 {np.median(e):5.1f} m  p90 {np.percentile(e, 90):5.1f} m  < 10 m {np.mean(e < 10):.0%}")
    return zone


def side_sign(ctx):
    """+1 where team H plays on the left (mean x of its players < L/2) in that half, else -1."""
    tt, half = ctx["tt"], ctx["half"]
    team = np.asarray(tt.equipo)
    s = np.zeros(ctx["n"], np.float32)
    for h in (0, 1):
        k = np.flatnonzero(half == h)[::25]
        mx = np.nanmean(tt.xy[k][:, team == 0, 0]) * PITCH[0]
        s[half == h] = 1.0 if mx < PITCH[0] / 2 else -1.0
    return s


def zone_features(ctx, c, zone, sign):
    tt = ctx["tt"]
    team = np.asarray(tt.equipo)
    feats = [(zone[:, 0] - PITCH[0] / 2) * sign, np.abs(zone[:, 1] - PITCH[1] / 2), c["zoom"]]
    dmins = []
    for t in (0, 1):
        p = tt.xy[:, team == t].astype(np.float32) * PITCH.astype(np.float32)
        d = np.hypot(p[..., 0] - zone[:, None, 0].astype(np.float32), p[..., 1] - zone[:, None, 1].astype(np.float32))
        cnt = [np.sum(d < R, 1).astype(np.float32) for R in RADII]
        dm = np.nanmin(np.where(np.isfinite(d), d, np.inf), 1)
        dmins.append(np.where(np.isfinite(dm), dm, 60.0))
        feats += cnt
        del p, d
    cH, cA = np.column_stack(feats[3:3 + len(RADII)]), np.column_stack(feats[3 + len(RADII):])
    feats += list((cA - cH).T)
    feats += [dmins[0], dmins[1], dmins[1] - dmins[0], (dmins[1] < dmins[0]).astype(np.float32)]
    nin = c["nin"]
    feats += [nin[:, 0], nin[:, 1], nin[:, 1] - nin[:, 0], np.where(c["near_c_team"] >= 0, c["near_c_team"], np.nan)]
    X = np.column_stack(feats).astype(np.float32)
    X[~np.isfinite(zone[:, 0])] = np.nan
    return X


def cross_fit_team(ctx, X, ok, y, train):
    p = np.full(ctx["n"], np.nan)
    for h in (0, 1):
        tr = np.flatnonzero(train & ok & (ctx["half"] == h))[::5]
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                             random_state=0).fit(X[tr], y[tr])
        te = (ctx["half"] == 1 - h) & ok
        p[te] = clf.predict_proba(X[te])[:, 1]
    return p


def fit_beta(pf, pc, y):
    f = lambda b: log_loss(y, np.clip(sig(logit(pf) + b * logit(pc)), EPS, 1 - EPS), labels=[0, 1])
    return minimize_scalar(f, bounds=(-3, 3), method="bounded").x


def fused(ctx, pf, pc, y, fitmask, mode="beta"):
    """Fusion fitted on the other half; p_free (recalibrated in the stack modes) where p_cam is missing.
    beta:   logit(p_free) + beta * logit(p_cam)                (the form asked for)
    recal:  a * logit(p_free) + c                              (p_free recalibrated, no camera: control)
    stack:  a * logit(p_free) + beta * logit(p_cam) + c        (logistic stacking)"""
    from sklearn.linear_model import LogisticRegression
    out = pf.copy()
    coefs = []
    for h in (0, 1):
        fm = fitmask & (ctx["half"] == 1 - h) & np.isfinite(pc)
        k = (ctx["half"] == h) & np.isfinite(pc)
        if mode == "beta":
            b = fit_beta(pf[fm], pc[fm], y[fm])
            coefs.append(round(b, 2))
            out[k] = sig(logit(pf[k]) + b * logit(pc[k]))
            continue
        cols = (lambda q: np.c_[logit(pf[q])]) if mode == "recal" else (lambda q: np.c_[logit(pf[q]), logit(pc[q])])
        lr = LogisticRegression(C=1e3).fit(cols(fm), y[fm])
        coefs.append(np.round(np.r_[lr.coef_[0], lr.intercept_], 2).tolist())
        out[k] = lr.predict_proba(cols(k))[:, 1]
        if mode == "stack" and kk_any(ctx, h, pc, pf):  # frames without camera: the recalibrated p_free of the same half
            kk = (ctx["half"] == h) & ~np.isfinite(pc) & np.isfinite(pf)
            out[kk] = LogisticRegression(C=1e3).fit(np.c_[logit(pf[fm])], y[fm]).predict_proba(np.c_[logit(pf[kk])])[:, 1]
    return out, coefs


def kk_any(ctx, h, pc, pf):
    return bool(np.any((ctx["half"] == h) & ~np.isfinite(pc) & np.isfinite(pf)))


def metrics(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return roc_auc_score(y, p), log_loss(y, p, labels=[0, 1]), brier_score_loss(y, p)


def report(name, mask, y, probs):
    print(f"  [{name}] n={mask.sum()} (A share {y[mask].mean():.2f})")
    for k, p in probs.items():
        a, ll, br = metrics(y[mask], p[mask])
        print(f"    {k:<22} AUC {a:.3f}  log-loss {ll:.3f}  Brier {br:.3f}")


def near_gap_mask(ctx):
    w = np.zeros(ctx["n"], bool)
    for a, b in gaps(ctx):
        w[max(a - NEAR_GAP, 0):a] = True
        w[b:b + NEAR_GAP] = True
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rv2", action="store_true", help="also run the RV2 guard (minutes)")
    args = ap.parse_args()
    ctx = context()
    cams = camera_basics(ctx)
    m = ctx["m"]
    y = (m["lab"]["team"] == 1).astype(int)
    train = m["lab"]["train"]
    sign = side_sign(ctx)
    pf = m["p_free"].astype(np.float64)
    pcs, oks = {}, {}
    for c in CAMS:
        ok = np.isfinite(cams[c]["aim"][:, 0])
        print(f"\n[{c}] aim usable: graded {ok[ctx['half'] >= 0].mean():.1%}; live gap frames "
              f"{ok[(ctx['half'] >= 0) & ctx['live'] & ~ctx['bv']].mean():.1%}")
        zone = calibrate(ctx, cams[c], ok)
        X = zone_features(ctx, cams[c], zone, sign)
        pcs[c] = cross_fit_team(ctx, X, ok, y, train)
        oks[c] = ok
        np.save(os.path.join(OUT, f"p_cam_{c}.npy"), pcs[c])
        del X
    # both cameras: average of the two logits where both exist, else the available one
    lb = np.where(np.isfinite(pcs["bc"]), logit(np.nan_to_num(pcs["bc"], nan=0.5)), np.nan)
    lt = np.where(np.isfinite(pcs["tc"]), logit(np.nan_to_num(pcs["tc"], nan=0.5)), np.nan)
    pcs["bc+tc"] = sig(np.nanmean(np.column_stack([lb, lt]), 1))

    ev = train & ctx["live"]
    near = near_gap_mask(ctx)
    fus, stk, rec = {}, {}, {}
    for c in ("bc", "tc", "bc+tc"):
        fus[c], b = fused(ctx, pf, pcs[c], y, ev, "beta")
        stk[c], s = fused(ctx, pf, pcs[c], y, ev, "stack")
        rec[c], r = fused(ctx, pf, pcs[c], y, ev, "recal")
        print(f"  {c}: beta (fit on 2nd->1st, 1st->2nd) {b}; stack [a, beta, c] {s}; recal [a, c] {r}")
    for c in ("bc", "tc", "bc+tc"):
        cov = ev & np.isfinite(pcs[c])
        print(f"\n== {c}: coverage of live ball-visible eval frames {cov.sum() / ev.sum():.1%}")
        probs = {"p_free (cache)": pf, "p_free recalibrated": rec[c], f"p_cam {c}": pcs[c],
                 f"fusion beta {c}": fus[c], f"stack {c}": stk[c]}
        report("live, ball visible, camera available", cov, y, probs)
        report("same, <= 5 s around real gaps", cov & near, y, probs)
        for h in (0, 1):
            report(f"half {h + 1} only", cov & (ctx["half"] == h), y, probs)

    # decode guard: replace p_free by the broadcast fusion (decode only uses it where the ball is missing)
    pred0 = ctx["pred"]
    graded = ctx["half"] >= 0
    gap_live = graded & ~ctx["bv"]
    guards = {"beta bc": np.where(np.isfinite(pcs["bc"]), fus["bc"], pf), "recal (control)": rec["bc+tc"],
              "stack bc": np.where(np.isfinite(stk["bc"]), stk["bc"], pf), "stack bc+tc": stk["bc+tc"]}
    for c, pnew in guards.items():
        pnew = np.where(np.isfinite(pnew), pnew, pf)
        np.save(os.path.join(OUT, f"p_free_{c.split()[0]}_{c.split()[1].strip('()')}.npy"), pnew)
        pred = decode(m, m["bv"], p_free=pnew)
        ch = (pred != pred0) & graded
        print(f"\n[guard {c}] frames changed {ch.sum()} ({ch.sum() / graded.sum():.2%} of graded; "
              f"{ch[gap_live].sum() / gap_live.sum():.2%} of ball-missing frames); "
              f"poss/min v4 {poss_per_min(pred0, m['periods']):.2f} -> {poss_per_min(pred, m['periods']):.2f}; "
              f"D share v4 {np.mean(pred0[graded] == 2):.1%} -> {np.mean(pred[graded] == 2):.1%}; "
              f"team flips H<->A among changed {np.mean(np.isin(pred0[ch], (0, 1)) & np.isin(pred[ch], (0, 1))):.0%}")
    if args.rv2:
        del ctx
        import rv02_self_consistency as rv2
        variants = {"v4": {}, "recal": {"p_free": np.load(os.path.join(OUT, "p_free_recal_control.npy"))},
                    "stack_bc+tc": {"p_free": np.load(os.path.join(OUT, "p_free_stack_bc+tc.npy"))}}
        df = rv2.run(variants, "exp051_cam")
        rv2.summarize(df, "v4")


if __name__ == "__main__":
    main()
