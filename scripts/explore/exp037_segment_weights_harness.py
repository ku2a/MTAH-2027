"""exp-037: short-possession sample weights for P_free and P_ball (chosen on Metrica,
exp037_segment_weights_metrica.py) through the exact v4 submission pipeline, on the 19-donor harness
(verification only). P_both, the team temperature and P(dead) stay as in v4; only the two GBMs feeding the
decoder are retrained (out of fold, 5 seeds) with weight clip(sqrt(10 s / pseudo-label run), 0.35, 3).
    OMP_NUM_THREADS=8 uv run python scripts/explore/exp037_segment_weights_harness.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np  # noqa: E402
import featlib  # noqa: E402
import make_submission as ms  # noqa: E402
from common import pm  # noqa: E402
from exp037_segment_weights_metrica import run_weights  # noqa: E402

FPS = 25
STEP = 5


def oof_w(ctx, X, weight, seed):
    """hmmlib.Ctx.oof with sample weights."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    p = np.full(ctx.N, np.nan, np.float32)
    y = ctx.lab["team"]
    sub = np.zeros(ctx.N, bool)
    sub[::STEP] = True
    for k in range(5):
        trn = np.flatnonzero(ctx.lab["train"] & sub & (ctx.fold != k))
        te = np.flatnonzero(ctx.play & (ctx.fold == k))
        clf = HistGradientBoostingClassifier(max_iter=200, random_state=seed)
        clf.fit(X[trn], y[trn], sample_weight=weight[trn])
        p[te] = clf.predict_proba(X[te])[:, 1]
    return p


def main():
    m = ms.build("v4")
    ctx = m["ctx"]
    wt = run_weights(ctx.lab["team"], m["periods"])
    tr = ctx.lab["train"]
    print(f"weight mean on train frames {wt[tr].mean():.2f}, share > 1: {np.mean(wt[tr] > 1):.1%}", flush=True)
    X_free, _ = featlib.load_families(ms.FREE)
    pw_free = np.mean([oof_w(ctx, X_free, wt, s) for s in ms.SEEDS], 0)
    del X_free
    X_ball, _ = featlib.load_families(ms.BALL)
    pw_ball = np.mean([oof_w(ctx, X_ball, wt, s) for s in ms.SEEDS], 0)
    del X_ball
    ctx.scores(pw_free, "ball-free model, weighted")
    ctx.scores(pw_ball, "ball-families-only model, weighted")
    mw = dict(m, p_free=pw_free, p_vis=ms._sigmoid(ms._logit(pw_ball) + ms._logit(pw_free) - ms._logit(ctx.prior)))
    variants = {"v4": lambda v: ms.decode(m, v), "v4 + segment weights": lambda v: ms.decode(mw, v)}
    csv = pm.label_codes(pm.read_label_csv(os.path.join(ROOT, "out", "submission", "submission_v4.csv")))
    print("v4 decode identical to submission_v4.csv:", np.array_equal(variants["v4"](ctx.bv), csv))
    ctx.harness(variants)
    minutes = sum(b - a for a, b in m["periods"]) / FPS / 60
    for k, fn in variants.items():
        pred = fn(ctx.bv)
        f = pm.fill_abstentions(pred.copy(), m["periods"])
        print(f"{k:<22} full match: {len(pm.possession_spells(f, m['periods'])) / minutes:.2f} possessions/min, "
              f"D share {np.mean(pred[ctx.play] == 2):.3f}", flush=True)


if __name__ == "__main__":
    main()
