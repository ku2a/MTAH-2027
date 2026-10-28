"""exp-029: v5 submission (v4 + mid-flight pseudo-labels, exp-027) vs v4, both through the EXACT
submission pipeline (make_submission.build/decode): 19-donor gap-injection harness (verification only),
no-GT sanity numbers (possessions/min, D share, team temperature, the 136717 case) and byte-identity of
decode(real ball) with both CSVs.
    uv run python scripts/explore/exp029_v5_harness.py [V5_TEMP]   (default: make_submission's no-GT rule)
"""
import gc
import os
import sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np  # noqa: E402
import make_submission as ms  # noqa: E402
from common import pm  # noqa: E402

FPS = 25
CASE = 136717
V5_TEMP = float(sys.argv[1]) if len(sys.argv) > 1 else None
light = {}
for v in ("v4", "v5"):
    m = ms.build(v, temp=V5_TEMP if v == "v5" else None)
    if v == "v4":   # keep only what decode() needs, to stay within memory
        light = dict(periods=m["periods"], p_vis=m["p_vis"], p_free=m["p_free"], temp=m["temp"],
                     p_dead=m["p_dead"], ball_out=m["ball_out"], ctx=SimpleNamespace(prior=m["ctx"].prior))
        del m
        gc.collect()
m5, m4 = m, light
ctx = m5["ctx"]
variants = {"v4": lambda vis: ms.decode(m4, vis), "v5": lambda vis: ms.decode(m5, vis)}
print(f"team temperature v4 {m4['temp']} / v5 {m5['temp']}; prior v4 {m4['ctx'].prior:.3f} / v5 {ctx.prior:.3f}")

minutes = sum(b - a for a, b in m5["periods"]) / FPS / 60
play = ctx.play
for k, fn in variants.items():
    pred = fn(ctx.bv)
    f = pm.fill_abstentions(pred.copy(), m5["periods"])
    path = os.path.join(ROOT, "out", "submission", f"submission_{k}.csv")
    csv = pm.label_codes(pm.read_label_csv(path)) if V5_TEMP is None or k == "v4" else pred
    hit = np.where(pred[CASE:CASE + 15 * FPS] == 0)[0]
    print(f"{k}: {len(pm.possession_spells(f, m5['periods'])) / minutes:.2f} possessions/min, "
          f"D share {np.mean(pred[play] == 2):.3f}, 136717 -> H after {hit[0] / FPS if len(hit) else np.inf:.1f} s; "
          f"identical to submission_{k}.csv: {np.array_equal(pred, csv)}", flush=True)
ctx.harness(variants)
