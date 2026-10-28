"""T6 diagnostic (no GT): how fast do P_free / P_both react to a change of the pseudo-label team?
Event-triggered mean of P(new team) around the exp-003 pseudo-label changes with the ball visible
(+-2 s), outside the public window +-1 min. Reads out/explore/seed_ensemble_oof.npz.
    uv run python scripts/explore/lag_probe.py
"""
import os

import numpy as np

import featlib
from common import LO, HI, ROOT
tr = featlib.load_tracking()
lab = featlib.labels(tr)
team, ball, play = lab["team"], lab["ball"], lab["play"]
z = np.load(os.path.join(ROOT, "out/explore/seed_ensemble_oof.npz"))
pf, pb = z["P_free"], z["P_both"]
FPS = 25; W = 10 * FPS
n = len(team)
ch = np.where((team[1:] != team[:-1]) & (team[1:] >= 0) & (team[:-1] >= 0))[0] + 1
pub = np.zeros(n, bool); pub[LO - 1500:HI + 1500] = True
keep = []
for c in ch:
    a, b = c - W, c + W
    if a < 0 or b >= n or pub[a:b].any() or not play[a:b].all():
        continue
    if not (ball[c - 2*FPS:c + 2*FPS].mean() > 0.8):   # visible around the change (so pseudo-label timing is real)
        continue
    keep.append(c)
keep = np.array(keep)
print("pseudo-label changes used:", len(keep))
def aligned(p):
    out = []
    for c in keep:
        seg = p[c - W:c + W].copy()
        to_a = team[c] == 1
        out.append(seg if to_a else 1 - seg)   # oriented: "P(new team)"
    return np.nanmean(out, 0), np.array(out)
t = (np.arange(2 * W) - W) / FPS
for name, p in (("P_free", pf), ("P_both", pb)):
    m, allp = aligned(p)
    cross = t[np.argmax(m > 0.5)] if (m > 0.5).any() else np.nan
    # per-event first crossing after -5s
    cr = []
    for row in allp:
        idx = np.where((row > 0.5) & (t > -5))[0]
        cr.append(t[idx[0]] if len(idx) else np.nan)
    cr = np.array(cr)
    print(f"{name}: mean curve crosses 0.5 at {cross:+.2f}s; per-event crossing median {np.nanmedian(cr):+.2f}s "
          f"p25 {np.nanpercentile(cr,25):+.2f} p75 {np.nanpercentile(cr,75):+.2f}")
    print("   mean P(new team) at t=-3,-1,0,+1,+2,+3,+5 s:",
          " ".join(f"{m[int((s+10)*FPS)]:.2f}" for s in (-3, -1, 0, 1, 2, 3, 5)))
# global cross-correlation lag P_free vs P_both on play frames outside window
from numpy.fft import rfft, irfft
mask = play & ~pub & np.isfinite(pf) & np.isfinite(pb)
x = np.where(mask, np.log(np.clip(pf,.02,.98)/(1-np.clip(pf,.02,.98))), 0)
y = np.where(mask, np.log(np.clip(pb,.02,.98)/(1-np.clip(pb,.02,.98))), 0)
x -= x[mask].mean()*mask; y -= y[mask].mean()*mask
best = max(range(-125, 126), key=lambda L: np.dot(x[max(0,L):n+min(0,L)], y[max(0,-L):n-max(0,L)]))
print(f"cross-corr: P_free best matches P_both shifted by {best/FPS:+.2f}s (positive = P_free lags)")
