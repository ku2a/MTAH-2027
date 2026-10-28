"""exp-034: Harness and full-match sanity evaluation.

Compares:
  - v4 (baseline, tactical-only ball)
  - bc_merged (broadcast ball whenever inside pitch +- 5m)
  - bc_strict (broadcast ball in runs of >= 5 consecutive frames)

Evaluates:
  1. Paired gap-injection harness on the SAME 20 masks (derived from merged ball visibility)
  2. Full-match no-GT sanity (poss/min, D share, H share, D episodes, median length)
  3. Divergence from v4
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import pandas as pd
from common import pm, LO, HI, HALVES
import make_submission as ms
from exp032_calibration_rate import load_or_build_v4

OUT_DIR = os.path.join(ROOT, "out", "explore", "exp034")
CACHE_FILE = os.path.join(OUT_DIR, "v4_merged_cache.npz")
MERGED_BALL_FILE = os.path.join(OUT_DIR, "merged_ball.npz")
FPS = 25
BLOCK = 5 * 60 * FPS
KICKOFF_2H = 113742

def d_episodes_stats(pred_play):
    """Compute number of D episodes and median length in seconds."""
    is_d = (pred_play == 2)
    s = pd.Series(is_d)
    diff = np.diff(np.r_[0, is_d.astype(int), 0])
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    lengths = (ends - starts) / FPS
    if len(lengths) == 0:
        return 0, 0.0
    return len(lengths), float(np.median(lengths))

def main():
    t0 = time.time()
    print("=== Step 4: Loading models & baseline check ===", flush=True)

    # 1. Load baseline v4
    m_v4, ctx_v4 = load_or_build_v4()
    tactical_bv = ctx_v4.bv
    pred_v4 = ms.decode(m_v4, tactical_bv)

    v4_csv_path = os.path.join(ROOT, "out", "submission", "submission_v4.csv")
    csv_labels = pm.label_codes(pm.read_label_csv(v4_csv_path))
    v4_reproduced = np.array_equal(pred_v4, csv_labels)
    print(f"v4 reproduction check: {v4_reproduced}", flush=True)
    if not v4_reproduced:
        print("ERROR: v4 reproduction failed!", flush=True)
        sys.exit(1)

    # 2. Load merged v4
    print("Loading merged v4 cache...", flush=True)
    c = np.load(CACHE_FILE)
    periods_merged = [tuple(int(x) for x in p) for p in c["periods"]]
    prior_merged = float(c["prior"])

    class DummyCtx:
        def __init__(self, prior):
            self.prior = prior

    m_merged = dict(
        ctx=DummyCtx(prior_merged),
        periods=periods_merged,
        p_both=c["p_both"],
        p_free=c["p_free"],
        p_vis=c["p_vis"],
        p_dead=c["p_dead"],
        ball_out=c["ball_out"],
        temp=float(c["temp"]),
    )

    # 3. Load merged ball & strict masks
    z = np.load(MERGED_BALL_FILE)
    merged_vis = np.isfinite(z["balon"][:, 0])
    strict_vis = np.isfinite(z["balon_strict"][:, 0])

    print(f"Ball vis counts: tactical={tactical_bv.sum()}, strict={strict_vis.sum()}, merged={merged_vis.sum()}", flush=True)

    # 4. Build the 20 paired harness masks from merged visibility
    donors = [s for s in range(LO + BLOCK, HALVES[0][1] - BLOCK + 1, BLOCK)]
    donors += [s for s in range(KICKOFF_2H, HALVES[1][1] - BLOCK + 1, BLOCK)]
    masks = []
    for s in [None] + donors:
        v = merged_vis.copy()
        if s is not None:
            v[LO:HI] &= merged_vis[s:s + BLOCK]
        masks.append(v)
    print(f"Generated {len(masks)} harness masks based on merged ball visibility.", flush=True)

    # Native harness for v4 on its own masks
    print("\n--- Native harness for v4 on tactical masks ---", flush=True)
    res_v4_native = ctx_v4.harness({"v4_native": lambda v: ms.decode(m_v4, v)})

    # Variants for the paired comparison
    # Note: v4 cannot see broadcast ball, so its mask is v & tactical_bv
    variants = {
        "v4": lambda v: ms.decode(m_v4, v & tactical_bv),
        "bc_merged": lambda v: ms.decode(m_merged, v),
        "bc_strict": lambda v: ms.decode(m_merged, v & strict_vis),
    }

    print("\n=== Paired Harness Comparison (on the SAME 20 masks from merged vis) ===", flush=True)
    gt = ctx_v4.gt
    res = {}
    for name, fn in variants.items():
        t_var = time.time()
        scores = []
        for v in masks:
            pred = fn(v)
            ev = pm.evaluate(gt, pred)
            scores.append([ev["spell_f1_mean"], ev["macro_f1"], ev["n_pred_spells"]])
        res[name] = np.array(scores)
        print(f"  evaluated {name} across {len(masks)} masks in {time.time() - t_var:.1f}s", flush=True)

    # Print harness table verbatim formatted as Ctx.harness
    ref = "v4"
    r0 = res[ref][1:, 0]
    print(f"\n{'method':<44} {'no gaps':>8} {'donors sF1':>13} {'Δ ref':>7} {'W/L':>6} {'macroF1':>8} {'spells':>7}")
    for k, v in res.items():
        d = v[1:, 0]
        w = np.sum(d > r0)
        l = np.sum(d < r0)
        delta = np.mean(d - r0)
        print(f"{k:<44} {v[0, 0]:8.3f} {d.mean():7.3f}±{d.std():.3f} {delta:+7.3f} "
              f"{w:>2}/{l:<3} {v[1:, 1].mean():8.3f} {v[1:, 2].mean():7.1f}", flush=True)

    # Full-match sanity numbers
    print("\n=== Full-Match No-GT Sanity ===", flush=True)
    periods = m_v4["periods"]
    minutes = sum(b - a for a, b in periods) / FPS / 60
    play = ctx_v4.play

    full_preds = {
        "v4": pred_v4,
        "bc_merged": ms.decode(m_merged, merged_vis),
        "bc_strict": ms.decode(m_merged, strict_vis),
    }

    for name, pred in full_preds.items():
        f = pm.fill_abstentions(pred.copy(), periods)
        spells = pm.possession_spells(f, periods)
        rate = len(spells) / minutes
        d_sh = float(np.mean(pred[play] == 2))
        h_sh = float(np.mean(pred[play] == 0))
        n_d, med_d = d_episodes_stats(pred[play])
        diff_v4 = int(np.sum(pred[play] != pred_v4[play]))
        pct_diff = float(np.mean(pred[play] != pred_v4[play]))
        print(f"{name:<15}: {rate:.2f} poss/min | D share {d_sh:.3f} | H share {h_sh:.3f} | "
              f"D episodes {n_d} (median {med_d:.1f}s) | diff vs v4: {diff_v4} frames ({pct_diff:.2%})", flush=True)

    print(f"\nAll evaluations finished in {time.time() - t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
