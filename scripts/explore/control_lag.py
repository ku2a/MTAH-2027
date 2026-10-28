"""How long does v3 take to switch team after a visible change of control? (no GT, full match)
For each change of the exp-003 pseudo-label with the ball visible around it (outside the public
window +-1 min): lag from the start of the new team's control (pseudo-label change - 12 frames) to the
first v3 frame with the new team. Split by how the ball arrived (in flight vs slow: tackle/duel/carry)
and, for long lags, what the evidence looked like. Aggregates only.
    uv run python scripts/explore/control_lag.py
"""
import os

import numpy as np

import featlib
from common import LO, HI, ROOT, pm

FPS = 25
tr = featlib.load_tracking()
lab = featlib.labels(tr)
team, ball, play = lab["team"], lab["ball"], lab["play"]
pred = pm.label_codes(pm.read_label_csv(os.path.join(ROOT, "out", "submission", "submission_v3.csv")))
oof = np.load(os.path.join(ROOT, "out", "explore", "seed_ensemble_oof.npz"))
pb, pf = oof["P_both"], oof["P_free"]
bm = tr.metros(tr.balon)
speed = np.r_[0, np.linalg.norm(np.diff(bm, axis=0), axis=1) * FPS]
n = len(team)
pub = np.zeros(n, bool)
pub[LO - 1500:HI + 1500] = True

rows = []
for c in np.where((team[1:] != team[:-1]) & (team[1:] >= 0) & (team[:-1] >= 0))[0] + 1:
    ctrl = c - featlib.CTRL_FRAMES                  # first frame of the new team's control
    a, b = ctrl - 5 * FPS, ctrl + 10 * FPS
    if a < 0 or b >= n or pub[a:b].any() or not play[a:b].all() or ball[ctrl - FPS:ctrl + 2 * FPS].mean() < 0.9:
        continue
    new = team[c]
    if (pred[ctrl - 2 * FPS:ctrl] == 2).any() or (pred[ctrl:ctrl + 3 * FPS] == 2).any():
        continue                                    # stoppages handled apart
    hit = np.where(pred[a:b] == new)[0]
    first = a + hit[hit >= 0][0] if len(hit) else None
    # pred already on the new team just before control -> lag <= 0
    lag = np.nan if first is None else (first - ctrl) / FPS
    if first is not None and pred[ctrl - 1] == new:
        k = ctrl - 1
        while k > a and pred[k - 1] == new:
            k -= 1
        lag = (k - ctrl) / FPS
    s_before = np.nanmedian(speed[ctrl - FPS:ctrl])
    keep_new = np.mean(team[c:c + 5 * FPS] == new)  # does the new team keep it 5 s?
    pnew = pb[ctrl:ctrl + 2 * FPS] if new == 1 else 1 - pb[ctrl:ctrl + 2 * FPS]
    pfree = pf[ctrl:ctrl + 2 * FPS] if new == 1 else 1 - pf[ctrl:ctrl + 2 * FPS]
    w = slice(ctrl, ctrl + 2 * FPS)
    near_new = np.mean((lab["near_team"][w] == new) & (lab["dmin"][w] < featlib.CTRL_DIST))
    rows.append((lag, s_before, keep_new, np.nanmean(pnew), first is None, np.nanmean(pfree), near_new,
                 np.nanmean(pnew[:FPS // 2]), np.nanmean(pnew[-FPS // 2:])))
r = np.array(rows, float)
lag, sb, keep, pnew, never, pfree, near_new, pnew0, pnew2 = r.T
print(f"control changes used: {len(r)} (v3 never switches within 10 s: {int(never.sum())})")
for name, m in (("all", np.ones(len(r), bool)), ("ball in flight (>8 m/s)", sb > 8), ("slow ball (<=8 m/s: tackle/duel/carry)", sb <= 8),
                ("new team keeps it >=80% of next 5 s", keep >= 0.8)):
    l = lag[m & ~never.astype(bool)]
    print(f"{name}: n={m.sum()}  lag median {np.median(l):+.2f}s p75 {np.percentile(l, 75):+.2f}s  "
          f">1 s {np.mean(l > 1):.0%}  >2 s {np.mean(l > 2):.0%}  never {never[m].mean():.0%}")
m = keep >= 0.8
long_, short = m & (lag > 1.5), m & (lag <= 0.5)
print(f"clear changes (kept >=80%): lag >1.5 s n={long_.sum()}, mean P_both(new) over first 2 s {np.nanmean(pnew[long_]):.2f}; "
      f"lag <=0.5 s n={short.sum()}, mean P_both(new) {np.nanmean(pnew[short]):.2f}")
for nm, mm in (("lag >1.5 s", long_), ("lag <=0.5 s", short)):
    print(f"  {nm}: P_free(new) {np.nanmean(pfree[mm]):.2f}; P_both(new) first 0.5 s {np.nanmean(pnew0[mm]):.2f} -> "
          f"at 1.5-2 s {np.nanmean(pnew2[mm]):.2f}; new team within {featlib.CTRL_DIST} m of the ball "
          f"{np.nanmean(near_new[mm]):.0%} of the first 2 s; ball in flight before {np.mean(sb[mm] > 8):.0%}")
