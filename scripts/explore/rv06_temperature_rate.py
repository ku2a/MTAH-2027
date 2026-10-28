"""RV6 (part 1, no GT): possession rate of the ACTUAL submission decoder (viterbi3 on P_vis / P_free)
as a function of the team temperature, single and per source (temp_vis on ball-visible frames,
temp_free in the gaps; implemented by scaling the logits so that one viterbi3 temperature applies).
v4 picks 0.85 on the team-only P_both decoder aiming at 3.0/min and lands at ~2/min.
    uv run python scripts/explore/rv06_temperature_rate.py
"""
import numpy as np

from rvlib import decode, load_build, poss_per_min

m = load_build("v4")
bv = m["bv"]
graded = np.zeros(len(bv), bool)
for a, b in ((11185, 90652), (113742, 190198)):
    graded[a:b] = True


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def per_source(tv, tf):
    """P_vis / P_free rescaled around the prior so that viterbi3 at temp 1 applies tv / tf."""
    lp = lg(m["prior"])
    pv = 1 / (1 + np.exp(-(lp + tv * (lg(m["p_vis"]) - lp))))
    pf = 1 / (1 + np.exp(-(lp + tf * (lg(m["p_free"]) - lp))))
    return dict(p_vis=pv, p_free=np.where(np.isfinite(m["p_free"]), pf, np.nan), temp=1.0)


def stats(pred):
    g = graded & m["play"]
    return f"{poss_per_min(pred, m['periods']):.2f} poss/min, D {np.mean(pred[g] == 2):.1%}"


print("single temperature (temp_t of viterbi3):")
for t in (0.4, 0.6, 0.85, 1.0, 1.25, 1.5, 2.0, 3.0):
    print(f"  {t:4.2f}: {stats(decode(m, bv, temp=t))}")
print("per source (temp_vis, temp_free):")
for tv in (0.85, 1.5, 2.5):
    for tf in (0.5, 0.85, 1.5):
        print(f"  ({tv:4.2f}, {tf:4.2f}): {stats(decode(m, bv, **per_source(tv, tf)))}")
