"""exp-028: v4 submission (ball/shape product of experts) vs v3, both through the EXACT submission
pipeline (make_submission.build/decode), on the 19-donor gap-injection harness (verification only)
and with no-GT sanity numbers. Also checks that decode(real ball) reproduces both CSVs byte-identically.
    uv run python scripts/explore/exp028_v4_harness.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np  # noqa: E402
import make_submission as ms  # noqa: E402
from common import pm  # noqa: E402

FPS = 25
m = ms.build("v4")
ctx = m["ctx"]
m3 = dict(m, p_vis=m["p_both"])
variants = {"v3": lambda v: ms.decode(m3, v), "v4": lambda v: ms.decode(m, v)}
ctx.harness(variants)

minutes = sum(b - a for a, b in m["periods"]) / FPS / 60
play = ctx.play
for k, fn in variants.items():
    pred = fn(ctx.bv)
    f = pm.fill_abstentions(pred.copy(), m["periods"])
    csv = pm.label_codes(pm.read_label_csv(os.path.join(ROOT, "out", "submission", f"submission_{k}.csv")))
    print(f"{k}: {len(pm.possession_spells(f, m['periods'])) / minutes:.2f} possessions/min, "
          f"D share {np.mean(pred[play] == 2):.3f}, H share {np.mean(pred[play] == 0):.3f}; "
          f"identical to submission_{k}.csv: {np.array_equal(pred, csv)}")
d = variants["v3"](ctx.bv) != variants["v4"](ctx.bv)
print(f"frames where v4 differs from v3: {d.sum()} ({d[play].mean():.1%} of play)")
