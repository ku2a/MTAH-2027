"""RV11: anatomy of the REAL ball gaps on the full match (no GT), from the v4 cache.

How much of each real gap v4 decodes as dead ball, how many stoppages and possession starts fall in
gaps, and how that compares with gaps placed at random (the exp-007 harness / cyclic masks) - i.e.
whether random-placement validators measure the problem that dominates the real gaps.
    uv run python scripts/explore/rv11_gap_anatomy.py
"""
import os

import numpy as np

from rvlib import BLOCK, FPS, ROOT, block_starts, decode, load_build
from hmm3 import episodes

OUT = os.path.join(ROOT, "out", "explore", "rv11")
m = load_build("v4")
bv = m["bv"]
# statistics on the officially graded live halves only (the detected 2nd half runs to the end of the video)
play = np.zeros(len(bv), bool)
for a, b in ((11185, 90652), (113742, 190198)):  # graded halves, 2nd half from its kick-off (competition/scored-frames.md)
    play[a:b] = True
play &= m["play"]
pred = decode(m, bv)
pd_ = m["p_dead"]
alive = pred < 2


def report(name, gap_mask):
    g = gap_mask & play
    print(f"{name:<34} frames {g.sum():7d} ({g.sum() / play.sum():.1%} of play) | v4 D share {np.mean(pred[g] == 2):.1%} "
          f"| mean P(dead) {np.nanmean(pd_[g]):.3f}")


print(f"play frames {play.sum()}, ball visible {np.mean(bv[play]):.1%}, v4 D share on play {np.mean(pred[play] == 2):.1%}")
print(f"v4 D share where ball visible {np.mean(pred[play & bv] == 2):.1%}")
report("real gaps", ~bv)
# random placement: cyclic shift of the visibility pattern by 3 blocks (hmmlib.self_consistency) and by
# several other offsets; frames newly hidden = visible now, hidden by the shifted pattern
starts = block_starts(m["periods"])
for shift in (1, 3, 7):
    vis_h = bv.copy()
    for i, s in enumerate(starts):
        d = starts[(i + shift) % len(starts)]
        vis_h[s:s + BLOCK] &= bv[d:d + BLOCK]
    report(f"random-placed gaps (shift {shift})", bv & ~vis_h)

# per real gap
gaps = [(a, b) for a, b in episodes(~bv & play) if b - a >= FPS]
n_d = [len(episodes(pred[a:b] == 2)) for a, b in gaps]
dur = np.array([(b - a) / FPS for a, b in gaps])
dfrac = np.array([np.mean(pred[a:b] == 2) for a, b in gaps])
print(f"\nreal gaps >= 1 s: {len(gaps)}, median {np.median(dur):.1f} s")
for lo, hi in ((1, 5), (5, 10), (10, 30), (30, 1e9)):
    k = (dur >= lo) & (dur < hi)
    if k.any():
        print(f"  {lo:>3}-{hi if hi < 1e9 else 'inf':>4} s: n {k.sum():3d} | with >=1 D {np.mean(np.array(n_d)[k] > 0):.0%} "
              f"| mean D frac {dfrac[k].mean():.0%} | frames {sum(b - a for (a, b), kk in zip(gaps, k) if kk) / play.sum():.1%} of play")

# team before / after each gap (last / first non-D label within 2 s outside the gap)
def side(a, b, before):
    seg = pred[max(a - 2 * FPS, 0):a] if before else pred[b:b + 2 * FPS]
    seg = seg[seg < 2]
    return (seg[-1] if before else seg[0]) if len(seg) else -1
ch = [(side(a, b, True), side(a, b, False)) for a, b in gaps]
known = [(x, y) for x, y in ch if x >= 0 and y >= 0]
print(f"team differs before/after gap: {np.mean([x != y for x, y in known]):.0%} of {len(known)} gaps with both sides")
# direct H<->A switches inside gaps (not through D)
sw = np.flatnonzero((pred[1:] < 2) & (pred[:-1] < 2) & (pred[1:] != pred[:-1])) + 1
sw = sw[play[sw]]
print(f"direct H<->A switches: {len(sw)} total, {np.mean(~bv[sw]):.0%} inside gaps")

# possession starts: where do v4 possessions begin?
from common import pm
f = pm.fill_abstentions(pred.copy(), m["periods"])
spells = pm.possession_spells(f, m["periods"])
st = np.array([s[0] for s in spells])
after_d = np.array([s > 0 and pred[s - 1] == 2 for s in st])
in_gap = ~bv[st]
print(f"\npossessions {len(st)} ({len(st) / (play.sum() / FPS / 60):.2f}/min): start after a D {after_d.mean():.0%}; "
      f"start inside a gap {in_gap.mean():.0%}; after a D AND inside a gap {np.mean(after_d & in_gap):.0%}")
stops = [(a, b) for a, b in episodes(pred == 2) if play[a]]
print(f"stoppages {len(stops)}: start inside a gap {np.mean([~bv[a] for a, b in stops]):.0%}, "
      f"end inside a gap {np.mean([~bv[min(b, len(bv) - 1)] for a, b in stops]):.0%}")

# plausibility of the gap D without GT: player speed and visible players by (visible / gap) x (D / alive).
# Reference (public window, eda/ball-vs-gt.md): median player speed 1.20 m/s in D vs 2.05-2.46 in H/A.
import featlib  # noqa: E402
tr = featlib.load_tracking()
v = tr.velocidad
with np.errstate(invalid="ignore"):
    spd = np.nanmean(v, 1)
nvis = np.isfinite(tr.xy[..., 0]).sum(1)
print("\nplausibility (median of per-frame mean player speed, m/s | median visible players):")
for vis_name, vm in (("ball visible", bv), ("ball gap", ~bv)):
    for st_name, sm in (("D", pred == 2), ("alive", alive)):
        k = play & vm & sm
        print(f"  {vis_name:<13} {st_name:<6} n {k.sum():7d} | speed {np.nanmedian(spd[k]):.2f} "
              f"(p25 {np.nanpercentile(spd[k], 25):.2f}, p75 {np.nanpercentile(spd[k], 75):.2f}) | players {np.median(nvis[k]):.0f}")
# P(dead) vs visible players inside real gaps (D-T8 bias)
k = play & ~bv
for lo, hi in ((0, 14), (14, 18), (18, 21), (21, 30)):
    kk = k & (nvis >= lo) & (nvis < hi)
    if kk.sum():
        print(f"  gap frames with {lo}-{hi - 1} players: {kk.sum() / k.sum():.0%} | v4 D {np.mean(pred[kk] == 2):.0%} | speed {np.nanmedian(spd[kk]):.2f}")

# D edges vs gap edges: does v4's stoppage start where the ball disappears, and end where it reappears?
gap_ep = [(a, b) for a, b in episodes(~bv & m["play"]) if b - a >= FPS]
gs = np.array([a for a, b in gap_ep])
ge = np.array([b for a, b in gap_ep])
d_start, d_end = [], []
for a, b in stops:
    j = np.argmin(np.abs(gs - a))
    d_start.append((a - gs[j]) / FPS)
    j = np.argmin(np.abs(ge - b))
    d_end.append((b - ge[j]) / FPS)
d_start, d_end = np.array(d_start), np.array(d_end)
for name, d in (("D start - nearest gap start", d_start), ("D end - nearest gap end", d_end)):
    near = np.abs(d) <= 10
    print(f"{name}: within 10 s for {near.mean():.0%} of {len(d)} stoppages; among those median {np.median(d[near]):+.2f} s, "
          f"p25 {np.percentile(d[near], 25):+.2f}, p75 {np.percentile(d[near], 75):+.2f}, |d|<=1 s {np.mean(np.abs(d[near]) <= 1):.0%}")
