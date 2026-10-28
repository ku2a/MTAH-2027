"""RV2: full-match self-consistency validator (no GT), from the v4 cache.

Hide the provider ball on currently visible stretches and score each variant's decode against a
pseudo-GT, per 5-min block (the independent unit of the RV protocol, ideas/revalidation-test-plan.md).

Masks (the real ball AND an injected gap pattern), 5 seeds each:
  random     gap starts uniform over visible frames;
  realistic  gap starts sampled from P(a real gap starts within 1 s | context), a logistic model
             fitted on the real gap starts of this match (ball position / speed, P(dead), visible
             players): real gaps are ~84% dead ball (RV11), random ones ~15%.
  Gap lengths are drawn from the real gap lengths; ~25% of the visible play frames get hidden.
References:
  ref_v4    the v4 decode with the real ball (fixed for every variant);
  ref_self  each variant's own decode with the real ball (pure self-consistency).
Circularity: both references come from the system itself, so RV2 measures robustness to losing
the ball, not correctness; variants that change P_vis are judged by RV3 (Metrica), not here.
    uv run python scripts/explore/rv02_self_consistency.py
"""
import os

import numpy as np
import pandas as pd

import featlib
from rvlib import BLOCK, FPS, ROOT, block_starts, decode, load_build, poss_per_min, spell_f1
from hmm3 import episodes
from mtah_2027 import atd

OUT = os.path.join(ROOT, "out", "explore", "rv02")
os.makedirs(OUT, exist_ok=True)
SEEDS = range(5)
HIDE_FRAC = 0.25
GRADED = ((11185, 90652), (113742, 190198))  # graded halves, 2nd half from its kick-off


def graded_mask(n):
    g = np.zeros(n, bool)
    for a, b in GRADED:
        g[a:b] = True
    return g


def gap_hazard(m, tr):
    """P(a real gap starts within the next second | context) on every frame (logistic, this match)."""
    from sklearn.linear_model import LogisticRegression
    bv, play = m["bv"], m["play"]
    bm = tr.metros(tr.balon)
    L, W = float(atd.CAMPO[0]), float(atd.CAMPO[1])
    bx = pd.Series(bm[:, 0]).ffill().bfill().values
    by = pd.Series(bm[:, 1]).ffill().bfill().values
    sp = np.hypot(np.gradient(bx), np.gradient(by)) * FPS
    sp = pd.Series(sp).rolling(FPS, min_periods=1).mean().values
    nvis = np.isfinite(tr.xy[..., 0]).sum(1)
    pdd = pd.Series(m["p_dead"]).rolling(FPS, min_periods=1, center=True).mean().values
    X = np.column_stack([np.minimum(by, W - by), np.minimum(bx, L - bx), np.minimum(sp, 40), pdd,
                         nvis, np.minimum(np.nan_to_num(m["lab"]["dmin"], nan=30), 30)])
    starts = np.array([a for a, b in episodes(~bv & play) if b - a >= FPS])
    y = np.zeros(len(bv), bool)
    for s in starts:
        y[max(s - FPS, 0):s] = True
    fit = play & bv
    clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X[fit][::5], y[fit][::5])
    h = np.zeros(len(bv))
    h[fit] = clf.predict_proba(X[fit])[:, 1]
    return h


def make_mask(m, hazard, lengths, rng):
    """Real ball AND injected gaps on visible play frames (hazard=None: uniform starts)."""
    bv = m["bv"]
    cand = np.flatnonzero(m["play"] & bv)
    target = HIDE_FRAC * len(cand)
    w = None if hazard is None else hazard[cand] / hazard[cand].sum()
    vis = bv.copy()
    hidden = 0
    while hidden < target:
        s = rng.choice(cand, p=w)
        e = s + int(rng.choice(lengths))
        newly = vis[s:e].sum()
        vis[s:e] = False
        hidden += newly
    return vis


def block_scores(ref, pred, starts, graded):
    out = []
    for s in starts:
        gt = np.full(len(ref), 3, np.int8)
        k = slice(s, s + BLOCK)
        gt[k] = np.where(graded[k], ref[k], 3)
        out.append(spell_f1(gt, pred))
    return np.array(out)


def run(variants, label):
    """variants: name -> dict of overrides for rvlib.decode. Returns long table of per-block scores."""
    m = load_build("v4")
    tr = featlib.load_tracking()
    graded = graded_mask(len(m["bv"])) & m["play"]
    lengths = np.array([b - a for a, b in episodes(~m["bv"] & m["play"]) if b - a >= FPS])
    hz = gap_hazard(m, tr)
    del tr
    starts = [s for s in block_starts(GRADED)]
    ref_v4 = decode(m, m["bv"])
    refs = {k: decode(m, m["bv"], **ov) for k, ov in variants.items()}
    rows = []
    for mode, hazard in (("random", None), ("realistic", hz)):
        for seed in SEEDS:
            vis = make_mask(m, hazard, lengths, np.random.default_rng(seed))
            newly = m["play"] & m["bv"] & ~vis
            for k, ov in variants.items():
                pred = decode(m, vis, **ov)
                for ref_name, ref in (("ref_v4", ref_v4), ("ref_self", refs[k])):
                    sc = block_scores(ref, pred, starts, graded)
                    rows += [dict(mode=mode, seed=seed, variant=k, ref=ref_name, block=i, sf1=v) for i, v in enumerate(sc)]
            print(f"  {mode} seed {seed}: hidden {newly.sum() / (m['play'] & m['bv']).sum():.0%} of visible play, "
                  f"v4 D share in newly hidden {np.mean(ref_v4[newly] == 2):.0%}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, f"{label}.csv"), index=False)
    for k, ov in variants.items():
        print(f"  {k}: {poss_per_min(refs[k], m['periods']):.2f} poss/min with the real ball")
    return df


def summarize(df, base):
    """Per (mode, ref): mean over seeds per block, then median / mean over blocks and block wins vs base."""
    g = df.groupby(["mode", "ref", "variant", "block"]).sf1.mean().unstack("variant")
    print(f"\n{'mode':<10} {'ref':<9} {'variant':<22} {'median':>7} {'mean':>7} {'Δ med':>7} {'wins/losses (blocks)':>22}")
    for (mode, ref), t in g.groupby(level=[0, 1]):
        for k in t.columns:
            d = t[k] - t[base]
            print(f"{mode:<10} {ref:<9} {k:<22} {t[k].median():7.3f} {t[k].mean():7.3f} {d.median():+7.3f} "
                  f"{(d > 1e-9).sum():>10}/{(d < -1e-9).sum():<3} of {len(d)}")


if __name__ == "__main__":
    t7 = np.load(os.path.join(ROOT, "out", "explore", "exp031", "p_free_T7_future.npy"))
    variants = {"v4": {}, "T7_future_pfree": {"p_free": t7}}
    df = run(variants, "baseline")
    summarize(df, "v4")
