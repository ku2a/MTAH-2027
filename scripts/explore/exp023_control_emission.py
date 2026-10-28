"""exp-023 (T11): does explicit ball-control evidence fix the late team switches with the ball visible?
v3 = make_submission pipeline. Variants change only the team probability fed to the joint decoder on
ball-visible frames:
  ctrl w      logit(P_both) + w * s(t), s = +1/-1 when the closest player to the ball (< 1.5 m) is A/H
  hold w      same with s = exp-003 pseudo-label (hold last stable control)
  ball+free   product of experts: logit(P_ball) + logit(P_free) - logit(prior), P_ball from ball families only
Checks: no-GT (clear control changes switched > 1.5 s late, possessions/min, D share, the 136717 case)
and the 19-donor harness (verification only: public window, 17 possessions).
    uv run python scripts/explore/exp023_control_emission.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np  # noqa: E402
import featlib  # noqa: E402
import make_submission as ms  # noqa: E402
from common import LO, HI, pm  # noqa: E402

FPS = 25
CASE = 136717
m = ms.build("v3")
ctx = m["ctx"]
bv, lab = ctx.bv, ctx.lab
n = len(bv)
team, play = lab["team"], lab["play"]


def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def sig(x):
    return 1 / (1 + np.exp(-x))


close = (lab["dmin"] < featlib.CTRL_DIST) & (lab["near_team"] >= 0)
s_ctrl = np.where(close, np.where(lab["near_team"] == 1, 1.0, -1.0), 0.0)
s_hold = np.where(team == 1, 1.0, np.where(team == 0, -1.0, 0.0))

X_ball, _ = featlib.load_families(ms.BALL)
X_free, _ = featlib.load_families(ms.FREE)
p_ball = np.mean([ctx.oof(X_ball, seed=s) for s in ms.SEEDS], 0)
del X_ball, X_free
ctx.scores(p_ball, "ball-families-only model")
lp = logit(ctx.prior)


def variant(p_vis):
    def fn(vis):
        mm = dict(m, p_vis=np.where(np.isfinite(p_vis), p_vis, m["p_both"]))
        return ms.decode(mm, vis)
    return fn


variants = {"v3": lambda vis: ms.decode(m, vis)}
for w in (1.0, 2.0, 3.0):
    variants[f"ctrl w={w:g}"] = variant(sig(logit(m["p_both"]) + w * s_ctrl))
for w in (1.0, 2.0):
    variants[f"hold w={w:g}"] = variant(sig(logit(m["p_both"]) + w * s_hold))
variants["ball+free"] = variant(sig(logit(p_ball) + logit(m["p_free"]) - lp))
variants["ball+free + ctrl w=2"] = variant(sig(logit(p_ball) + logit(m["p_free"]) - lp + 2 * s_ctrl))

# clear changes of control with the ball visible, outside the public window +-1 min (as control_lag.py)
pub = np.zeros(n, bool)
pub[LO - 1500:HI + 1500] = True
changes = []
for c in np.where((team[1:] != team[:-1]) & (team[1:] >= 0) & (team[:-1] >= 0))[0] + 1:
    ctrl = c - featlib.CTRL_FRAMES
    a, b = ctrl - 5 * FPS, ctrl + 10 * FPS
    if a < 0 or b >= n or pub[a:b].any() or not play[a:b].all() or bv[ctrl - FPS:ctrl + 2 * FPS].mean() < 0.9:
        continue
    if np.mean(team[c:c + 5 * FPS] == team[c]) >= 0.8:
        changes.append((ctrl, team[c]))
minutes = sum(b - a for a, b in m["periods"]) / FPS / 60


def no_gt(pred):
    late = []
    for ctrl, new in changes:
        if pred[ctrl - 1] == new or (pred[ctrl - 2 * FPS:ctrl + 3 * FPS] == 2).any():
            continue
        hit = np.where(pred[ctrl:ctrl + 10 * FPS] == new)[0]
        late.append(hit[0] / FPS if len(hit) else 10.0)
    late = np.array(late)
    f = pm.fill_abstentions(pred.copy(), m["periods"])
    spells = len(pm.possession_spells(f, m["periods"]))
    hit = np.where(pred[CASE:CASE + 15 * FPS] == 0)[0]
    case = hit[0] / FPS if len(hit) else np.inf
    return np.mean(late > 1.5) * len(late) / len(changes), np.median(late), spells / minutes, np.mean(pred[play] == 2), case


print(f"\nclear control changes (no GT): {len(changes)}")
print(f"{'variant':<24} {'late>1.5s':>9} {'med lag':>8} {'poss/min':>9} {'D share':>8} {'136717 →H':>10}")
preds = {}
for k, fn in variants.items():
    preds[k] = fn(bv)
    late, med, rate, dsh, case = no_gt(preds[k])
    print(f"{k:<24} {late:9.1%} {med:7.2f}s {rate:9.2f} {dsh:8.1%} {case:9.1f}s", flush=True)

print("\nharness (19 donors, public window; verification only)")
ctx.harness(variants)
