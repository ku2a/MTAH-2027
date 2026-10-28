"""Gap bridging anatomy (no GT): real ball gaps classified by the team at both ends and by D inside.

For every real gap of the tactical ball (>= 1 s, graded halves) take v4's team just before and just
after it, whether v4 puts a D inside, and how many team switches v4 makes inside the gap. Tells how
much of the gap problem is "when does the change happen" versus "who" and how often v4 fragments.
    uv run python scripts/explore/gap_bridge_anatomy.py
"""
import numpy as np

from rvlib import FPS, decode, load_build

m = load_build("v4")
bv = m["bv"]
pred = decode(m, bv)  # 0/1 team, 2 D, 3 X
graded = np.zeros(len(bv), bool)
for a, b in ((11185, 90652), (113742, 190198)):
    graded[a:b] = True


def runs(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def nearest_team(i, step, limit=120 * FPS):
    """First H/A label walking from frame i in direction step (skips D), or -1."""
    for k in range(limit):
        j = i + step * k
        if j < 0 or j >= len(pred):
            break
        if pred[j] in (0, 1):
            return int(pred[j])
    return -1


rows, skipped = [], 0
for s, e in runs(~bv & graded):
    if e - s < FPS or not graded[s - 1] or e >= len(bv) or not graded[e]:
        continue
    before, after = nearest_team(s - 1, -1), nearest_team(e, +1)
    if before < 0 or after < 0:
        skipped += 1
        continue
    seg = pred[s:e]
    teams = seg[seg < 2]
    seq = [before] + [int(t) for t in teams] + [after]
    switches = int(np.sum(np.diff(seq) != 0))
    rows.append((e - s, before != after, bool((seg == 2).any()), switches))

L, diff, hasD, sw = (np.array(c) for c in zip(*rows))
tot = L.sum()
print(f"real gaps >= 1 s with both ends known: {len(L)} ({tot / FPS / 60:.1f} min, {tot / graded.sum():.1%} of graded)")
for name, msk in [("same team, no D", ~diff & ~hasD), ("same team, with D", ~diff & hasD),
                  ("different team, with D", diff & hasD), ("different team, no D", diff & ~hasD)]:
    if msk.sum() == 0:
        continue
    minimal = (sw[msk] == (1 if name.startswith("different") else 0)).mean()
    print(f"  {name:<24} gaps {msk.sum():4d} | frames {L[msk].sum() / tot:5.1%} | median {np.median(L[msk]) / FPS:5.1f} s"
          f" | v4 minimal switches {minimal:5.1%} | v4 switches >= 2 extra: {(sw[msk] >= (3 if name.startswith('different') else 2)).mean():5.1%}")
print(f"gaps where v4 adds switches beyond the minimum: {np.mean(sw > diff.astype(int)):.1%}; extra switches in total {int(np.sum(sw - diff.astype(int)))}")
print(f"skipped (no team within 120 s or gap touching a half edge): {skipped}")
