"""exp-032b: where does the T5_iso gain come from? Ablation on the exp-032 cache (v4 arrays):
temperature alone (0.85 -> 1.0), isotonic on p_free only, on p_vis only, and on both, at
temperatures 0.85 and 1.0. Same out-of-fold isotonic recipe as exp032_calibration_rate.py.
Harness (verification only) with v4 first, plus no-GT possessions/min and short possessions.
    OMP_NUM_THREADS=4 uv run python scripts/explore/exp032b_ablation.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))

import numpy as np  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402

from exp032_calibration_rate import load_or_build_v4  # noqa: E402
from hmmlib import pm, FPS  # noqa: E402
import make_submission as ms  # noqa: E402

m, ctx = load_or_build_v4()
v4 = ms.decode(m, ctx.bv)
csv = pm.label_codes(pm.read_label_csv(os.path.join(ROOT, "out", "submission", "submission_v4.csv")))
print(f"v4 reproduction check: {np.array_equal(v4, csv)}", flush=True)

trn = ctx.lab["train"]
y = (ctx.lab["team"] == 1).astype(float)


def iso_oof(p):
    out = np.full(ctx.N, np.nan, np.float32)
    for k in range(5):
        fit = trn & (ctx.fold != k)
        te = ctx.play & (ctx.fold == k)
        r = IsotonicRegression(out_of_bounds="clip", y_min=1e-3, y_max=1 - 1e-3).fit(p[fit], y[fit])
        out[te] = r.predict(p[te])
    return out


pf_iso, pv_iso = iso_oof(m["p_free"]), iso_oof(m["p_vis"])
cfg = {
    "v4 (raw, T=0.85)": dict(),
    "raw, T=1.0": dict(temp=1.0),
    "iso free, T=0.85": dict(p_free=pf_iso),
    "iso free, T=1.0": dict(p_free=pf_iso, temp=1.0),
    "iso vis, T=0.85": dict(p_vis=pv_iso),
    "iso vis, T=1.0": dict(p_vis=pv_iso, temp=1.0),
    "iso both, T=0.85": dict(p_free=pf_iso, p_vis=pv_iso),
    "iso both, T=1.0 (=T5_iso)": dict(p_free=pf_iso, p_vis=pv_iso, temp=1.0),
}
variants = {k: (lambda v, mm=dict(m, **c): ms.decode(mm, v)) for k, c in cfg.items()}
ctx.harness(variants)

minutes = sum(b - a for a, b in m["periods"]) / FPS / 60
print(f"\n{'variant':<28} {'poss/min':>8} {'<2s %':>6} {'H share':>8} {'diff v4 %':>9}")
for k, fn in variants.items():
    pred = fn(ctx.bv)
    sp = pm.possession_spells(pm.fill_abstentions(pred.copy(), m["periods"]), m["periods"])
    short = np.mean([(b - a) < 2 * FPS for a, b, *_ in sp])
    print(f"{k:<28} {len(sp) / minutes:8.2f} {100 * short:6.1f} {np.mean(pred[ctx.play] == 0):8.3f} "
          f"{100 * np.mean(pred[ctx.play] != v4[ctx.play]):9.2f}", flush=True)
