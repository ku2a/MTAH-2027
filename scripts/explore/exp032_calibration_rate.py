"""exp-032: Possession rate and calibration instead of temperature (idea T5).

Evaluates:
  1. T5_iso: out-of-fold isotonic calibration (p_free and p_vis) with temp_t = 1.0
  2. T5_iso_rule: same calibrated probabilities, team-only no-GT rule temperature
  3. rate_joint3.0, rate_joint3.5, rate_joint4.0: joint decoder rate target sensitivity
     with v4 probabilities (a-priori Metrica midpoint 3.7 -> closest is 3.5).
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "explore"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

import featlib
from hmmlib import Ctx, pm, FPS
import make_submission as ms

OUT_DIR = os.path.join(ROOT, "out", "explore", "exp032")
CACHE_FILE = os.path.join(OUT_DIR, "v4_cache.npz")
os.makedirs(OUT_DIR, exist_ok=True)


def load_or_build_v4(force_rebuild=False):
    if os.path.exists(CACHE_FILE) and not force_rebuild:
        print(f"Loading v4 cache from {CACHE_FILE}...", flush=True)
        c = np.load(CACHE_FILE)
        periods = [tuple(int(x) for x in p) for p in c["periods"]]
        featlib.PLAY = periods
        featlib.HALVES = periods
        ctx = Ctx()
        m = dict(
            tr=ctx.tr,
            ctx=ctx,
            periods=periods,
            p_both=c["p_both"],
            p_free=c["p_free"],
            p_vis=c["p_vis"],
            temp=float(c["temp"]),
            p_dead=c["p_dead"],
            ball_out=c["ball_out"],
        )
        return m, ctx
    else:
        print("Building v4 model via ms.build('v4')...", flush=True)
        t0 = time.time()
        m = ms.build("v4")
        print(f"ms.build('v4') completed in {time.time() - t0:.1f}s", flush=True)
        np.savez_compressed(
            CACHE_FILE,
            p_free=m["p_free"],
            p_both=m["p_both"],
            p_vis=m["p_vis"],
            p_dead=m["p_dead"],
            ball_out=m["ball_out"],
            temp=np.array(m["temp"]),
            periods=np.array(m["periods"]),
        )
        print(f"Saved v4 cache to {CACHE_FILE}", flush=True)
        return m, m["ctx"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="Force rebuilding v4 models")
    args = ap.parse_args()

    m, ctx = load_or_build_v4(force_rebuild=args.rebuild)

    # 1. Baseline check (Rule 5)
    print("\n=== Baseline check (Rule 5) ===", flush=True)
    v4_pred = ms.decode(m, ctx.bv)
    sub_v4_path = os.path.join(ROOT, "out", "submission", "submission_v4.csv")
    v4_csv = pm.label_codes(pm.read_label_csv(sub_v4_path))
    v4_match = np.array_equal(v4_pred, v4_csv)
    print(f"v4 reproduction check: {v4_match}", flush=True)
    if not v4_match:
        raise RuntimeError("v4 reproduction check failed: decode(m, ctx.bv) != submission_v4.csv")

    # 2. Out-of-fold Isotonic Calibration
    print("\n=== Fitting out-of-fold Isotonic Calibration ===", flush=True)
    # Selection bias note: calibration targets exist only on ball-visible frames (train mask)
    trn_mask = ctx.lab["train"]
    y_team = (ctx.lab["team"] == 1).astype(float)  # 0 for H, 1 for A

    p_free_iso = np.full(ctx.N, np.nan, np.float32)
    p_vis_iso = np.full(ctx.N, np.nan, np.float32)

    for k in range(5):
        fit_trn = trn_mask & (ctx.fold != k)
        held_te = ctx.play & (ctx.fold == k)

        iso_free = IsotonicRegression(out_of_bounds="clip", y_min=1e-3, y_max=1 - 1e-3)
        iso_free.fit(m["p_free"][fit_trn], y_team[fit_trn])
        p_free_iso[held_te] = iso_free.predict(m["p_free"][held_te])

        iso_vis = IsotonicRegression(out_of_bounds="clip", y_min=1e-3, y_max=1 - 1e-3)
        iso_vis.fit(m["p_vis"][fit_trn], y_team[fit_trn])
        p_vis_iso[held_te] = iso_vis.predict(m["p_vis"][held_te])

    # 3. Calibration Diagnostics (Brier score & Reliability tables)
    print("\n=== Calibration Diagnostics (Train frames, out-of-fold) ===", flush=True)
    brier_vis_raw = np.mean((m["p_vis"][trn_mask] - y_team[trn_mask]) ** 2)
    brier_vis_iso = np.mean((p_vis_iso[trn_mask] - y_team[trn_mask]) ** 2)
    brier_free_raw = np.mean((m["p_free"][trn_mask] - y_team[trn_mask]) ** 2)
    brier_free_iso = np.mean((p_free_iso[trn_mask] - y_team[trn_mask]) ** 2)

    print(f"Brier score p_vis:  raw {brier_vis_raw:.5f} -> iso {brier_vis_iso:.5f} (Δ {brier_vis_iso - brier_vis_raw:+.5f})")
    print(f"Brier score p_free: raw {brier_free_raw:.5f} -> iso {brier_free_iso:.5f} (Δ {brier_free_iso - brier_free_raw:+.5f})")

    def print_reliability(p_raw, p_iso, y, mask, name):
        print(f"\nReliability Table: {name} (10 bins on train frames)")
        print(f"{'bin':<12} {'count':>7} | {'raw pred':>8} {'raw emp':>8} | {'iso pred':>8} {'iso emp':>8}")
        bins = np.linspace(0.0, 1.0, 11)
        for i in range(10):
            lo, hi = bins[i], bins[i + 1]
            b_raw = mask & (p_raw >= lo) & (p_raw <= hi if i == 9 else p_raw < hi)
            b_iso = mask & (p_iso >= lo) & (p_iso <= hi if i == 9 else p_iso < hi)
            c_raw = int(np.sum(b_raw))
            c_iso = int(np.sum(b_iso))
            mp_raw = np.mean(p_raw[b_raw]) if c_raw > 0 else np.nan
            me_raw = np.mean(y[b_raw]) if c_raw > 0 else np.nan
            mp_iso = np.mean(p_iso[b_iso]) if c_iso > 0 else np.nan
            me_iso = np.mean(y[b_iso]) if c_iso > 0 else np.nan
            print(f"[{lo:.1f}, {hi:.1f}{']' if i == 9 else ')'} {c_raw:>7} | {mp_raw:>8.3f} {me_raw:>8.3f} | {mp_iso:>8.3f} {me_iso:>8.3f}")

    print_reliability(m["p_vis"], p_vis_iso, y_team, trn_mask, "p_vis (ball-visible model)")
    print_reliability(m["p_free"], p_free_iso, y_team, trn_mask, "p_free (ball-free model)")

    # 4. Define Variant 1: T5_iso (calibrated, temp_t = 1.0)
    m_iso = dict(m, p_vis=p_vis_iso, p_free=p_free_iso, temp=1.0)

    # 5. Define Variant 2: T5_iso_rule (calibrated, temp re-chosen with build's no-GT rule)
    minutes = sum(b - a for a, b in m["periods"]) / FPS / 60

    def rate_team_only(p_v, p_f, t):
        f = pm.fill_abstentions(ctx.decode(ctx.bv, p_v, p_f, segs=m["periods"], temp=t), m["periods"])
        return len(pm.possession_spells(f, m["periods"])) / minutes

    print("\n=== Temperature selection for T5_iso_rule (team-only decoder) ===", flush=True)
    iso_team_rates = {}
    for t in ms.TEMPS:
        r = rate_team_only(p_vis_iso, p_free_iso, t)
        iso_team_rates[t] = r
        print(f"temp {t:4.2f} -> team-only rate {r:5.2f} poss/min")

    temp_iso_rule = min(ms.TEMPS, key=lambda t: abs(iso_team_rates[t] - ms.POSS_PER_MIN))
    print(f"Chosen temp_iso_rule: {temp_iso_rule} (rate {iso_team_rates[temp_iso_rule]:.2f} poss/min vs target {ms.POSS_PER_MIN})", flush=True)
    m_iso_rule = dict(m, p_vis=p_vis_iso, p_free=p_free_iso, temp=temp_iso_rule)

    # 6. Define Variant 3: Rate target sensitivity with v4's probabilities on joint decoder
    print("\n=== Joint decoder temperature grid (v4 probabilities) ===", flush=True)
    GRID_JOINT = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0]

    def rate_joint_dec(t):
        m_tmp = dict(m, temp=t)
        pred = ms.decode(m_tmp, ctx.bv)
        f = pm.fill_abstentions(pred.copy(), m["periods"])
        return len(pm.possession_spells(f, m["periods"])) / minutes

    joint_rates = {}
    for t in GRID_JOINT:
        r = rate_joint_dec(t)
        joint_rates[t] = r
        print(f"temp {t:4.2f} -> joint rate {r:5.2f} poss/min")

    temp_j3_0 = min(GRID_JOINT, key=lambda t: abs(joint_rates[t] - 3.0))
    temp_j3_5 = min(GRID_JOINT, key=lambda t: abs(joint_rates[t] - 3.5))
    temp_j4_0 = min(GRID_JOINT, key=lambda t: abs(joint_rates[t] - 4.0))

    print(f"\nTarget selections on joint decoder:")
    print(f"target 3.0: temp {temp_j3_0} (achieved {joint_rates[temp_j3_0]:.2f} poss/min)")
    print(f"target 3.5: temp {temp_j3_5} (achieved {joint_rates[temp_j3_5]:.2f} poss/min)")
    print(f"target 4.0: temp {temp_j4_0} (achieved {joint_rates[temp_j4_0]:.2f} poss/min)")
    print("A-priori rule from Metrica external data (midpoint 3.7): picks rate_joint3.5 (|3.5 - 3.7| = 0.2 vs |4.0 - 3.7| = 0.3)", flush=True)

    m_j3_0 = dict(m, temp=temp_j3_0)
    m_j3_5 = dict(m, temp=temp_j3_5)
    m_j4_0 = dict(m, temp=temp_j4_0)

    # 7. Gap-injection harness
    print("\n=== Gap-Injection Harness (v4 first as reference) ===", flush=True)
    variants = {
        "v4": lambda v: ms.decode(m, v),
        "T5_iso": lambda v: ms.decode(m_iso, v),
        "T5_iso_rule": lambda v: ms.decode(m_iso_rule, v),
        "rate_joint3.0": lambda v: ms.decode(m_j3_0, v),
        "rate_joint3.5": lambda v: ms.decode(m_j3_5, v),
        "rate_joint4.0": lambda v: ms.decode(m_j4_0, v),
    }
    harness_res = ctx.harness(variants)

    # 8. No-GT Sanity on the full match with the real ball
    print("\n=== No-GT Sanity on the full match (real ball) ===", flush=True)
    print(f"{'variant':<16} {'poss/min':>8} {'D share':>8} {'H share':>8} {'A share':>8} {'n_D':>5} {'med D s':>8} {'<2s poss':>9} {'<2s %':>7} {'diff_v4':>8} {'diff_%':>7}")

    play = ctx.play
    for name, fn in variants.items():
        pred = fn(ctx.bv)
        f = pm.fill_abstentions(pred.copy(), m["periods"])
        spells = pm.possession_spells(f, m["periods"])
        poss_min = len(spells) / minutes
        d_share = np.mean(pred[play] == 2)
        h_share = np.mean(pred[play] == 0)
        a_share = np.mean(pred[play] == 1)

        # D episodes inside periods
        segs = pm.segments(pred, m["periods"])
        d_segs = [s for s in segs if s[2] == 2]
        n_d = len(d_segs)
        d_lens = [(s[1] - s[0]) / FPS for s in d_segs]
        med_d = np.median(d_lens) if d_lens else 0.0

        # Short possessions < 2s (50 frames)
        short_spells = [s for s in spells if (s[1] - s[0]) < 2 * FPS]
        n_short = len(short_spells)
        pct_short = (n_short / len(spells) * 100.0) if spells else 0.0

        # Differing frames from v4
        diff = pred[play] != v4_pred[play]
        n_diff = int(np.sum(diff))
        pct_diff = float(np.mean(diff) * 100.0)

        print(f"{name:<16} {poss_min:8.2f} {d_share:8.3f} {h_share:8.3f} {a_share:8.3f} {n_d:5d} {med_d:8.1f} {n_short:9d} {pct_short:6.1f}% {n_diff:8d} {pct_diff:6.1f}%")

    print("\nExperiment exp-032 completed successfully.", flush=True)


if __name__ == "__main__":
    main()
