"""Diagnostic (read-only GT, public window): how do the exp-027 label timings line up with the OFFICIAL GT?
For base / ctrl / release / mid pseudo-labels: frame agreement with the GT on alive frames with the ball
visible, and the offset of each label team switch to the nearest GT team switch (H<->A, within 10 s).
Explains why `mid` helps on Metrica (event GT) but not here. Aggregates only.
    uv run python scripts/explore/label_timing_window.py
"""
import numpy as np

import featlib
from common import LO, HI

FPS = 25
tr = featlib.load_tracking()
lab = featlib.labels(tr)
gt = lab["gt"]
w = np.zeros(len(gt), bool)
w[LO:HI] = True
alive = w & (gt < 2)
vis = lab["ball"]


def switches(codes, mask):
    idx = np.flatnonzero(mask[1:] & mask[:-1] & (codes[1:] != codes[:-1]) & (codes[1:] < 2) & (codes[:-1] < 2)) + 1
    return idx


# GT team switches, allowing an intervening D: the change of team between consecutive alive runs
g = np.where(alive, gt, -1)
gidx = [i for i in range(LO + 1, HI) if g[i] >= 0 and g[i - 1] >= 0 and g[i] != g[i - 1]]
print(f"GT direct H<->A switches in the window: {len(gidx)}")
for mode in ("base", "ctrl", "release", "mid"):
    t = featlib.timed_team_labels(lab["dmin"], lab["near_team"], vis, featlib.PLAY, mode)
    m = alive & vis & (t >= 0)
    sw = switches(t, w & (t >= 0))
    offs = []
    for f in gidx:
        if len(sw):
            d = sw[np.argmin(np.abs(sw - f))] - f
            if abs(d) <= 10 * FPS:
                offs.append(d / FPS)
    offs = np.array(offs)
    print(f"{mode:<8} agreement (alive, ball visible) {np.mean(t[m] == gt[m]):.3f}; label switches in window {len(sw)}; "
          f"offset to GT switch: median {np.median(offs):+.2f}s, |off|<=0.5s {np.mean(np.abs(offs) <= .5):.0%} (n={len(offs)})")
