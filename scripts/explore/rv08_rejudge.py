"""RV8: re-judge candidates on BAR-ATH with the RV protocol (validator B = Metrica, already run in
exp-042/046; here the BAR-ATH side: RV2 guard and no-GT sanity), from the RV0 caches.

Candidates: v4 (0.85), v5 = v4 with `mid` pseudo-labels (exp-027/029) at 0.85 and 0.4.
Guard (RV2, exp-041): 50% of the visible play hidden, `realistic` gap starts, per 5-min block; for a
variant that changes P_vis the reference is its OWN real-ball output (ref_self), since ref_v4 just
measures distance to v4. Sanity without GT: possessions/min, share of possessions < 2 s, D share,
frames that change vs v4.
    uv run python scripts/explore/rv08_rejudge.py
"""
import os

import numpy as np
import pandas as pd

import featlib
import rv02_self_consistency as rv2
from rvlib import FPS, ROOT, decode, load_build, poss_per_min
from mbr import spells

OUT = os.path.join(ROOT, "out", "explore", "rv08")
os.makedirs(OUT, exist_ok=True)


def sanity(name, m, pred, ref):
    g = rv2.graded_mask(len(pred)) & m["play"]
    short = []
    for a, b in m["periods"]:
        s, e, _ = spells(pred[a:b])
        short += list((e - s) < 2 * FPS)
    print(f"  {name:<14} {poss_per_min(pred, m['periods']):.2f} poss/min | <2 s {np.mean(short):.1%} | "
          f"D {np.mean(pred[g] == 2):.1%} | differs from v4 on {np.mean(pred[g] != ref[g]):.1%} of graded frames", flush=True)


def main():
    m4, m5 = load_build("v4"), load_build("v5")
    print(f"v5 cache: temp chosen by the old rule {m5['temp']}, prior {m5['prior']:.3f}")
    cands = {"v4": (m4, {}), "v5_t085": (m5, {"temp": 0.85}), "v5_t040": (m5, {"temp": 0.4}),
             # rate-matched controls: the guard favours sticky decoders (exp-041)
             "v4_t200": (m4, {"temp": 2.0}), "v4_t300": (m4, {"temp": 3.0})}
    ref4 = decode(m4, m4["bv"])
    print("\nno-GT sanity (real ball):")
    for k, (m, ov) in cands.items():
        sanity(k, m, decode(m, m["bv"], **ov), ref4)

    # RV2 guard: same masks for every candidate (they come from the v4 cache's real ball + hazard)
    tr = featlib.load_tracking()
    hz = rv2.gap_hazard(m4, tr)
    del tr
    lengths = np.array([b - a for a, b in rv2.episodes(~m4["bv"] & m4["play"]) if b - a >= FPS])
    graded = rv2.graded_mask(len(m4["bv"])) & m4["play"]
    starts = rv2.block_starts(rv2.GRADED)
    rv2.HIDE_FRAC = 0.5
    rows = []
    refs = {k: decode(m, m["bv"], **ov) for k, (m, ov) in cands.items()}
    for seed in rv2.SEEDS:
        vis = rv2.make_mask(m4, hz, lengths, np.random.default_rng(seed))
        for k, (m, ov) in cands.items():
            pred = decode(m, vis, **ov)
            for rn, ref in (("ref_self", refs[k]), ("ref_v4", ref4)):
                sc = rv2.block_scores(ref, pred, starts, graded)
                rows += [dict(seed=seed, variant=k, ref=rn, block=i, sf1=v) for i, v in enumerate(sc)]
        print(f"  guard seed {seed} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "guard.csv"), index=False)
    g = df.groupby(["ref", "variant", "block"]).sf1.mean().unstack("variant")
    print("\nRV2 guard (50% hidden, realistic; median over 20 blocks; Δ vs v4 and block W/L):")
    for rn, t in g.groupby(level=0):
        for k in t.columns:
            d = t[k] - t["v4"]
            print(f"  {rn:<9} {k:<10} median {t[k].median():.3f}  Δ med {d.median():+.3f}  W/L {(d > 1e-9).sum()}/{(d < -1e-9).sum()}")


if __name__ == "__main__":
    main()
