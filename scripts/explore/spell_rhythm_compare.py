"""Possession spells: v4 on BAR-ATH (no GT) vs the official-style GT of the 3 Metrica games.

How many spells per minute and how long; and the recall ceiling that v4's rhythm implies if
BAR-ATH had a Metrica-like GT. Aggregates only.
    uv run python scripts/explore/spell_rhythm_compare.py
"""
import os

import numpy as np

from rvlib import FPS, decode, load_build, pm
from metrica_lib import load_game
from rv03_metrica_official_gt import GIDS, XOUT, official_style_gts

BINS = [0, 2, 5, 10, 30, np.inf]


def describe(name, spells, minutes):
    d = np.array([(b - a) / FPS for a, b, _ in spells])
    hist = np.histogram(d, BINS)[0] / len(d)
    share_time = np.array([d[(d >= lo) & (d < hi)].sum() for lo, hi in zip(BINS[:-1], BINS[1:])]) / d.sum()
    print(f"{name:<22} {len(d) / minutes:4.2f}/min | median {np.median(d):5.1f} s | "
          + " ".join(f"{100 * h:4.0f}%" for h in hist) + " | time share in <5 s: " + f"{100 * share_time[:2].sum():.0f}%")
    return len(d) / minutes


print(f"{'':<22} rhythm   | median      | spells by duration: <2  2-5  5-10 10-30 >30 s")
m = load_build("v4")
pred = decode(m, m["bv"])
periods = [(11185, 90652), (113742, 190198)]
r_v4 = describe("BAR-ATH v4", pm.possession_spells(pred, periods), sum(b - a for a, b in periods) / FPS / 60)

rates = []
for gid in GIDS:
    g = load_game(gid)
    z = np.load(os.path.join(XOUT, f"exp026_game{gid}.npz"))
    per = [tuple(map(int, p)) for p in z["periods"]]
    gts, _ = official_style_gts(g)
    for key in ("cross", "event"):
        c = gts[key].copy()
        play = np.zeros(len(c), bool)
        for a, b in per:
            play[a:b] = True
        c[~play] = 3
        r = describe(f"Metrica g{gid} GT {key}", pm.possession_spells(c, per), sum(b - a for a, b in per) / FPS / 60)
        if key == "cross":
            rates.append(r)
print(f"\nrecall ceiling at v4's rhythm vs Metrica-like GT rhythm: {r_v4 / np.mean(rates):.0%} "
      f"(F1 ceiling with perfect precision: {2 * (r_v4 / np.mean(rates)) / (1 + r_v4 / np.mean(rates)):.2f})")
