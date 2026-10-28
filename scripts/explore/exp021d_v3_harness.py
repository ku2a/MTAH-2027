"""exp-021d: gap-injection harness of the EXACT v3 submission pipeline (make_submission.build/decode:
detected periods, whole-half decoding, ball-out extension) vs v2 decoded the same way. The real-ball
row must reproduce the official public scores of the CSVs.
    uv run python scripts/explore/exp021d_v3_harness.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np  # noqa: E402
import make_submission as ms  # noqa: E402
from common import HALVES as OFFICIAL, LO, HI, pm  # noqa: E402

BLOCK, KO2 = 7500, 113742
m = ms.build("v3")
ctx = m["ctx"]
bv = ctx.bv
# donors exactly as the exp-007 harness (official halves), not the detected ones
donors = [s for s in range(LO + BLOCK, OFFICIAL[0][1] - BLOCK + 1, BLOCK)]
donors += [s for s in range(KO2, OFFICIAL[1][1] - BLOCK + 1, BLOCK)]
masks = [bv.copy()]
for s in donors:
    v = bv.copy()
    v[LO:HI] &= bv[s:s + BLOCK]
    masks.append(v)


def v2(vis):
    p = ctx.decode(vis, m["p_both"], m["p_free"], segs=m["periods"], temp=m["temp"])
    (_, end1), (ko2, _) = m["periods"]
    p[end1:ko2] = 2
    return p


res = {}
for name, fn in (("v2 (same pipeline, speed D)", v2), ("v3 submission", lambda v: ms.decode(m, v))):
    r = [pm.evaluate(ctx.gt, fn(v)) for v in masks]
    res[name] = np.array([[x["spell_f1_mean"], x["macro_f1"], x["n_pred_spells"]] for x in r])
r0 = res["v2 (same pipeline, speed D)"][1:, 0]
print(f"\n{'pipeline':<30} {'real ball sF1':>13} {'macroF1':>8} | {'harness sF1':>13} {'Δ v2':>6} {'W/L':>6} {'macroF1':>8} {'spells':>7}")
for k, v in res.items():
    d = v[1:, 0]
    print(f"{k:<30} {v[0, 0]:13.4f} {v[0, 1]:8.4f} | {d.mean():7.3f}±{d.std():.3f} {np.mean(d - r0):+6.3f} "
          f"{np.sum(d > r0):>2}/{np.sum(d < r0):<3} {v[1:, 1].mean():8.3f} {v[1:, 2].mean():7.1f}")
ref = ms.decode(m, bv)
csv = pm.label_codes(pm.read_label_csv(os.path.join(ROOT, "out", "submission", "submission_v3.csv")))
print(f"\ndecode(real ball) identical to submission_v3.csv: {np.array_equal(ref, csv)}")
