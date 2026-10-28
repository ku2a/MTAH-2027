"""How far off are v3's transitions, and why does spellF1 still come out high? (read-only, public window)
For each GT transition: distance to the nearest predicted transition with the same destination label.
For each GT possession: best IoU with a predicted possession of the same team.
    uv run python scripts/explore/transition_offsets.py [submission_name]
"""
import os

import numpy as np

from common import ROOT, LO, HI, gt_codes, pm

gt = gt_codes()
import sys
NAME = sys.argv[1] if len(sys.argv) > 1 else "submission_v3"
pred = pm.label_codes(pm.read_label_csv(os.path.join(ROOT, "out", "submission", f"{NAME}.csv")))
pred = pm.fill_abstentions(pred, [(LO, HI)])
runs = [(LO, HI)]
gtt, prt = pm.transitions(gt, runs), pm.transitions(pred, runs)
names = "HADX"
off = []
for f, a, b in gtt:
    cand = [p for p in prt if p[2] == b]
    d = min((p[0] - f for p in cand), key=abs) if cand else None
    off.append((names[a] + "→" + names[b], None if d is None else d / 25))
print(f"GT transitions {len(gtt)}, predicted {len(prt)}")
ab = np.array([abs(d) for _, d in off if d is not None])
for t in (0.5, 1, 2, 3, 5):
    print(f"  |offset| <= {t} s: {np.sum(ab <= t)}/{len(gtt)}")
print("  offsets (s) by transition type: " + ", ".join(f"{k} {d:+.1f}" for k, d in sorted(off, key=lambda x: x[0])))
gs = pm.possession_spells(gt, runs)
ps = pm.possession_spells(pred, runs)
ious = []
for a, b, k in gs:
    best = 0
    for c, d, kk in ps:
        if kk == k:
            inter = min(b, d) - max(a, c)
            if inter > 0:
                best = max(best, inter / (max(b, d) - min(a, c)))
    ious.append(best)
ious = np.array(ious)
print(f"\nGT possessions {len(gs)} (mean {np.mean([b - a for a, b, _ in gs]) / 25:.1f} s); best IoU with a predicted one:")
print("  " + " ".join(f"{x:.2f}" for x in sorted(ious)))
for t in (0.3, 0.5, 0.7):
    print(f"  IoU >= {t}: {np.sum(ious >= t)}/{len(gs)}")
