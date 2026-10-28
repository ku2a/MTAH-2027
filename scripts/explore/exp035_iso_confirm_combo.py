"""exp-035: Confirm isotonic calibration (T5_iso) on Metrica and combine with T7_future.

Parts:
  Part A: BAR-ATH combination (v4, T5_iso, T7_future, T5_iso+T7)
          - Load v4 cache from out/explore/exp032/v4_cache.npz
          - Verify baseline reproduction of submission_v4.csv (Rule 5)
          - Load T7_future P_free from out/explore/exp031/p_free_T7_future.npy
          - Load p_ball from out/explore/exp031/v4_cache.npz
          - Verify T7_future reproduces exp-031 harness row (+0.016, 12/3)
          - Calibrate T5_iso and T5_iso+T7 with out-of-fold IsotonicRegression
          - Gap-injection harness (19 donors, paired vs v4 and vs T5_iso)
          - Full-match no-GT sanity (real ball)
          - Reliability table (10 bins) of calibrated P_free on train frames
  Part B: Metrica confirmation of calibration (the independent judge)
          - Reuses exp-026 V5 bench setup and cached probabilities
          - Evaluates ball+free vs ball+free iso across 3 games x 5 masks (15 cells)
          - Out-of-fold isotonic calibration on train frames with same 5-fold scheme
          - Reports spellF1 and macroF1 pivot table, mean Δ, W/L count (out of 15)
          - Possessions/min, D share, and lag summary
"""
import gc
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

from common import pm
from featlib import FPS
import featlib
from hmmlib import Ctx
import make_submission as ms
from exp032_calibration_rate import load_or_build_v4

# Metrica imports from exp026
from metrica_lib import PITCH, load_game, possession_codes
from exp026_v5 import (
    barath_inputs,
    dead_probs,
    decode as metrica_decode,
    logit as m_logit,
    pseudo_labels as metrica_pseudo_labels,
    sig as m_sig,
    team_lags as metrica_team_lags,
    BLOCK as METRICA_BLOCK,
    GIDS as METRICA_GIDS,
    OFFSETS as METRICA_OFFSETS,
    TEMP as METRICA_TEMP,
)

OUT_EXP035 = os.path.join(ROOT, "out", "explore", "exp035")
os.makedirs(OUT_EXP035, exist_ok=True)

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# -----------------------------------------------------------------------------
# Part A: BAR-ATH Combination
# -----------------------------------------------------------------------------
def run_part_a():
    log("=" * 70)
    log("PART A: BAR-ATH COMBINATION (cheap, cached)")
    log("=" * 70)

    # 1. Baseline check (Rule 5)
    log("Loading v4 model from exp032 cache...")
    m_v4, ctx = load_or_build_v4()
    # Memory optimization: ctx only needs gt, bv, play, fold, lab; drop tr and F
    if hasattr(ctx, "tr"):
        del ctx.tr
    if hasattr(ctx, "F"):
        del ctx.F
    gc.collect()

    v4_pred = ms.decode(m_v4, ctx.bv)
    sub_v4_path = os.path.join(ROOT, "out", "submission", "submission_v4.csv")
    v4_csv = pm.label_codes(pm.read_label_csv(sub_v4_path))
    v4_match = bool(np.array_equal(v4_pred, v4_csv))
    log(f"v4 reproduction check: {v4_match}")
    if not v4_match:
        raise RuntimeError("FATAL: v4 reproduction check failed: decode(m_v4, ctx.bv) != submission_v4.csv")

    # 2. Load T7_future and p_ball
    t7_path = os.path.join(ROOT, "out", "explore", "exp031", "p_free_T7_future.npy")
    v4_31_path = os.path.join(ROOT, "out", "explore", "exp031", "v4_cache.npz")
    log(f"Loading T7_future P_free from {t7_path}...")
    pf_t7 = np.load(t7_path)

    log(f"Loading p_ball from {v4_31_path}...")
    z31 = np.load(v4_31_path)
    p_ball = z31["p_ball"]
    z31.close()
    del z31
    gc.collect()

    # Compute p_vis for T7_future
    p_vis_t7 = ms._sigmoid(ms._logit(p_ball) + ms._logit(pf_t7) - ms._logit(ctx.prior))
    del p_ball
    gc.collect()

    m_t7_raw = dict(m_v4, p_free=pf_t7, p_vis=p_vis_t7, temp=0.85)

    # 3. Out-of-fold Isotonic Calibration
    log("Fitting out-of-fold Isotonic Regression for T5_iso and T5_iso+T7...")
    trn_mask = ctx.lab["train"]
    y_team = (ctx.lab["team"] == 1).astype(float)

    def iso_oof(p):
        out = np.full(ctx.N, np.nan, np.float32)
        for k in range(5):
            fit = trn_mask & (ctx.fold != k)
            te = ctx.play & (ctx.fold == k)
            r = IsotonicRegression(out_of_bounds="clip", y_min=1e-3, y_max=1 - 1e-3).fit(p[fit], y_team[fit])
            out[te] = r.predict(p[te])
        return out

    p_vis_v4_iso = iso_oof(m_v4["p_vis"])
    p_free_v4_iso = iso_oof(m_v4["p_free"])

    p_vis_t7_iso = iso_oof(p_vis_t7)
    p_free_t7_iso = iso_oof(pf_t7)

    # Reliability table of calibrated P_free on train frames
    log("\n" + "=" * 70)
    log("Reliability Table: T7_future P_free (raw vs iso, 10 bins on train frames)")
    log("=" * 70)
    print(f"{'bin':<12} {'count':>7} | {'raw pred':>8} {'raw emp':>8} | {'iso pred':>8} {'iso emp':>8}")
    bins = np.linspace(0.0, 1.0, 11)
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        b_raw = trn_mask & (pf_t7 >= lo) & (pf_t7 <= hi if i == 9 else pf_t7 < hi)
        b_iso = trn_mask & (p_free_t7_iso >= lo) & (p_free_t7_iso <= hi if i == 9 else p_free_t7_iso < hi)
        c_raw = int(np.sum(b_raw))
        c_iso = int(np.sum(b_iso))
        mp_raw = float(np.mean(pf_t7[b_raw])) if c_raw > 0 else np.nan
        me_raw = float(np.mean(y_team[b_raw])) if c_raw > 0 else np.nan
        mp_iso = float(np.mean(p_free_t7_iso[b_iso])) if c_iso > 0 else np.nan
        me_iso = float(np.mean(y_team[b_iso])) if c_iso > 0 else np.nan
        print(f"[{lo:.1f}, {hi:.1f}{']' if i == 9 else ')'} {c_raw:>7} | {mp_raw:>8.3f} {me_raw:>8.3f} | {mp_iso:>8.3f} {me_iso:>8.3f}")

    # Brier score diagnostics
    brier_f_raw = float(np.mean((pf_t7[trn_mask] - y_team[trn_mask]) ** 2))
    brier_f_iso = float(np.mean((p_free_t7_iso[trn_mask] - y_team[trn_mask]) ** 2))
    brier_v_raw = float(np.mean((p_vis_t7[trn_mask] - y_team[trn_mask]) ** 2))
    brier_v_iso = float(np.mean((p_vis_t7_iso[trn_mask] - y_team[trn_mask]) ** 2))
    log(f"Brier score T7 p_free: raw {brier_f_raw:.5f} -> iso {brier_f_iso:.5f} (Δ {brier_f_iso - brier_f_raw:+.5f})")
    log(f"Brier score T7 p_vis:  raw {brier_v_raw:.5f} -> iso {brier_v_iso:.5f} (Δ {brier_v_iso - brier_v_raw:+.5f})")

    # 4. Define Part A variants (all with temp=0.85)
    m_t5_iso = dict(m_v4, p_vis=p_vis_v4_iso, p_free=p_free_v4_iso, temp=0.85)
    m_combo = dict(m_v4, p_vis=p_vis_t7_iso, p_free=p_free_t7_iso, temp=0.85)

    variants_a = {
        "v4": lambda v: ms.decode(m_v4, v),
        "T5_iso": lambda v: ms.decode(m_t5_iso, v),
        "T7_future": lambda v: ms.decode(m_t7_raw, v),
        "T5_iso+T7": lambda v: ms.decode(m_combo, v),
    }

    # 5. Harness evaluation (v4 first as ref)
    log("\n" + "=" * 70)
    log("BAR-ATH Gap-injection harness (19 donors, paired vs v4)")
    log("=" * 70)
    harness_res = ctx.harness(variants_a, ref="v4")

    # Verify T7_future reproduces exp-031 harness row (+0.016, 12/3)
    d_t7 = harness_res["T7_future"][1:, 0] - harness_res["v4"][1:, 0]
    t7_delta = float(np.mean(d_t7))
    t7_wins = int(np.sum(d_t7 > 0))
    t7_losses = int(np.sum(d_t7 < 0))
    log(f"T7_future check vs v4: Δ={t7_delta:+.3f}, W/L={t7_wins}/{t7_losses}")
    if abs(t7_delta - 0.016) > 0.002 or t7_wins != 12 or t7_losses != 3:
        raise RuntimeError(f"T7_future did not reproduce exp-031 (+0.016, 12/3): got Δ={t7_delta:+.3f}, W/L={t7_wins}/{t7_losses}")
    log("T7_future harness row reproduction confirmed!")

    # Paired comparison vs T5_iso
    log("\n" + "=" * 70)
    log("Paired comparison vs T5_iso (does T7 add on top of calibration?)")
    log("=" * 70)
    r_iso = harness_res["T5_iso"][1:, 0]
    for k in ("T5_iso", "T5_iso+T7"):
        d = harness_res[k][1:, 0]
        delta = float(np.mean(d - r_iso))
        w = int(np.sum(d > r_iso))
        l_cnt = int(np.sum(d < r_iso))
        tie = int(np.sum(d == r_iso))
        print(f"{k:<20} donors sF1 {d.mean():.3f}±{d.std():.3f}  Δ vs T5_iso {delta:+7.3f}  W/L {w:>2}/{l_cnt:<2} (ties {tie})")

    # 6. Full-match no-GT sanity (real ball)
    log("\n" + "=" * 70)
    log("Full-match no-GT sanity (real ball)")
    log("=" * 70)
    minutes = sum(b - a for a, b in m_v4["periods"]) / FPS / 60
    play = ctx.play
    print(f"{'variant':<16} {'poss/min':>8} {'D share':>8} {'H share':>8} {'n_D':>5} {'med D s':>8} {'<2s poss':>9} {'<2s %':>7} {'diff_v4':>8} {'diff_%':>7}")

    preds_a = {}
    sanity_data = []
    for name, fn in variants_a.items():
        pred = fn(ctx.bv)
        preds_a[name] = pred
        f = pm.fill_abstentions(pred.copy(), m_v4["periods"])
        spells = pm.possession_spells(f, m_v4["periods"])
        poss_min = len(spells) / minutes
        d_share = float(np.mean(pred[play] == 2))
        h_share = float(np.mean(pred[play] == 0))

        # D episodes
        segs = pm.segments(pred, m_v4["periods"])
        d_segs = [s for s in segs if s[2] == 2]
        n_d = len(d_segs)
        d_lens = [(s[1] - s[0]) / FPS for s in d_segs]
        med_d = float(np.median(d_lens)) if d_lens else 0.0

        # Short possessions < 2s
        short_spells = [s for s in spells if (s[1] - s[0]) < 2 * FPS]
        n_short = len(short_spells)
        pct_short = (n_short / len(spells) * 100.0) if spells else 0.0

        # Differing frames from v4
        diff = pred[play] != v4_pred[play]
        n_diff = int(np.sum(diff))
        pct_diff = float(np.mean(diff) * 100.0)

        print(f"{name:<16} {poss_min:8.2f} {d_share:8.3f} {h_share:8.3f} {n_d:5d} {med_d:8.1f} {n_short:9d} {pct_short:6.1f}% {n_diff:8d} {pct_diff:6.1f}%")
        sanity_data.append(dict(variant=name, poss_min=poss_min, d_share=d_share, h_share=h_share,
                                n_d=n_d, med_d=med_d, n_short=n_short, pct_short=pct_short,
                                n_diff=n_diff, pct_diff=pct_diff))

    diff_combo_iso = int(np.sum((preds_a["T5_iso+T7"] != preds_a["T5_iso"])[play]))
    pct_combo_iso = float(np.mean((preds_a["T5_iso+T7"] != preds_a["T5_iso"])[play]) * 100.0)
    log(f"\nFrames where T5_iso+T7 differs from T5_iso: {diff_combo_iso} ({pct_combo_iso:.2f}% of play)")

    # Clean up memory from Part A before running Part B
    del m_v4, m_t5_iso, m_t7_raw, m_combo, p_vis_t7, pf_t7, p_vis_v4_iso, p_free_v4_iso, p_vis_t7_iso, p_free_t7_iso
    del preds_a, v4_pred, v4_csv, ctx
    gc.collect()

    return harness_res, sanity_data


# -----------------------------------------------------------------------------
# Part B: Metrica Confirmation of Calibration
# -----------------------------------------------------------------------------
def run_part_b():
    log("\n" + "=" * 70)
    log("PART B: METRICA CONFIRMATION OF CALIBRATION (independent judge)")
    log("=" * 70)

    bar_bv, counts = barath_inputs()
    p_dead = dead_probs(counts)
    log("P(dead) leave-one-match-out ready.")

    res_metrica = []
    lags_metrica = []

    for gid in METRICA_GIDS:
        log(f"Processing Metrica Game {gid}...")
        g = load_game(gid)
        z_path = os.path.join(ROOT, "out", "explore", f"exp026_game{gid}.npz")
        z = np.load(z_path)
        periods = [tuple(map(int, p)) for p in z["periods"]]
        dmin = z["dmin"]
        near_team = z["near_team"]
        z.close()
        del z
        gc.collect()

        n = len(g.period)
        play = np.zeros(n, bool)
        for a, b in periods:
            play[a:b] = True
        gt = possession_codes(g)
        gt[~play] = 3
        native = np.isfinite(g.ball[:, 0])
        team = metrica_pseudo_labels(dmin, near_team, native, periods)
        train = play & native & (team >= 0)
        y = (team == 1).astype(np.int8)
        prior = float(np.mean(y[train]))

        # Reusing exp-026 probability cache
        cache = os.path.join(ROOT, "out", "explore", f"exp026_probs_game{gid}.npz")
        if not os.path.exists(cache):
            raise RuntimeError(f"Missing exp026 cache {cache}!")
        c = np.load(cache)
        p_free = c["p_free"]
        p_both = c["p_both"]
        p_ball = c["p_ball"]
        c.close()
        del c
        log(f"Game {gid}: loaded cached probabilities (p_free, p_both, p_ball).")

        # Pitch & ball_out
        L, W = PITCH
        bx, by = g.ball[:, 0], g.ball[:, 1]
        with np.errstate(invalid="ignore"):
            ball_out = (bx < -ms.OUT_MARGIN) | (bx > L + ms.OUT_MARGIN) | (by < -ms.OUT_MARGIN) | (by > W + ms.OUT_MARGIN)

        # Free game object from memory
        del g, dmin, near_team
        gc.collect()

        # Baseline ball+free
        lp = m_logit(prior)
        p_vis_raw = m_sig(m_logit(p_ball) + m_logit(p_free) - lp)

        # Out-of-fold Isotonic Regression with same folds as exp-026 GBMs
        blocks = np.arange(n) // METRICA_BLOCK
        fold = (np.random.default_rng(0).permutation(blocks.max() + 1) % 5)[blocks]

        p_vis_iso = np.full(n, np.nan, np.float32)
        p_free_iso = np.full(n, np.nan, np.float32)
        y_float = y.astype(float)

        for k in range(5):
            trn_k = train & (fold != k)
            te_k = play & (fold == k)

            iso_v = IsotonicRegression(out_of_bounds="clip", y_min=1e-3, y_max=1 - 1e-3).fit(p_vis_raw[trn_k], y_float[trn_k])
            p_vis_iso[te_k] = iso_v.predict(p_vis_raw[te_k])

            iso_f = IsotonicRegression(out_of_bounds="clip", y_min=1e-3, y_max=1 - 1e-3).fit(p_free[trn_k], y_float[trn_k])
            p_free_iso[te_k] = iso_f.predict(p_free[te_k])

        # Brier score diagnostics on Metrica train frames
        brier_v_raw = float(np.mean((p_vis_raw[train] - y_float[train]) ** 2))
        brier_v_iso = float(np.mean((p_vis_iso[train] - y_float[train]) ** 2))
        brier_f_raw = float(np.mean((p_free[train] - y_float[train]) ** 2))
        brier_f_iso = float(np.mean((p_free_iso[train] - y_float[train]) ** 2))
        log(f"Game {gid} Brier score p_vis:  raw {brier_v_raw:.5f} -> iso {brier_v_iso:.5f} (Δ {brier_v_iso - brier_v_raw:+.5f})")
        log(f"Game {gid} Brier score p_free: raw {brier_f_raw:.5f} -> iso {brier_f_iso:.5f} (Δ {brier_f_iso - brier_f_raw:+.5f})")

        # Masks: native + 4 BAR-ATH donors
        pidx = np.flatnonzero(play)
        masks = {"native": native}
        for o in METRICA_OFFSETS:
            m = native.copy()
            m[pidx] &= bar_bv[(o + np.arange(len(pidx))) % len(bar_bv)]
            masks[f"donor {o // 1000}k"] = m

        gt_minutes = play.sum() / FPS / 60
        runs = pm.valid_runs(gt)

        variants = {
            "ball+free": (p_vis_raw, p_free),
            "ball+free iso": (p_vis_iso, p_free_iso),
        }

        for mk, vis in masks.items():
            for vk, (pv, pf) in variants.items():
                pt = np.where(vis, pv, pf)
                pred = metrica_decode(pt, p_dead[gid], prior, periods, vis, ball_out)
                r = pm.evaluate(gt, pred)
                rate = len(pm.possession_spells(pm.fill_abstentions(pred.copy(), runs), runs)) / gt_minutes
                d_sh = float(np.mean(pred[play] == 2))

                res_metrica.append(dict(
                    game=gid, mask=mk, variant=vk,
                    spellF1=r["spell_f1_mean"], macroF1=r["macro_f1"],
                    poss_per_min=rate, d_share=d_sh,
                ))
                for l_val, v_val in metrica_team_lags(gt, pred, vis, runs):
                    lags_metrica.append(dict(game=gid, mask=mk, variant=vk, lag=l_val, vis=v_val))

            log(f"Game {gid} mask {mk}: " + " | ".join(f"{res_metrica[-2 + i]['variant']}: sF1 {res_metrica[-2 + i]['spellF1']:.3f}" for i in range(2)))

        del p_free, p_both, p_ball, p_vis_raw, p_vis_iso, p_free_iso, pt, pred
        gc.collect()

    df_res = pd.DataFrame(res_metrica)
    df_lags = pd.DataFrame(lags_metrica)

    # Save outputs
    df_res.to_csv(os.path.join(OUT_EXP035, "metrica_results.csv"), index=False)
    df_lags.to_csv(os.path.join(OUT_EXP035, "metrica_lags.csv"), index=False)

    # Report Part B tables
    log("\n" + "=" * 70)
    log("METRICA REPORT: spellF1 by match and mask (15 cells)")
    log("=" * 70)
    piv_sf1 = df_res.pivot_table(index=["game", "mask"], columns="variant", values="spellF1")
    piv_sf1["Δ (iso - raw)"] = piv_sf1["ball+free iso"] - piv_sf1["ball+free"]
    print(piv_sf1.round(4).to_string())

    log("\n" + "=" * 70)
    log("METRICA REPORT: macroF1 by match and mask (15 cells)")
    log("=" * 70)
    piv_mf1 = df_res.pivot_table(index=["game", "mask"], columns="variant", values="macroF1")
    piv_mf1["Δ (iso - raw)"] = piv_mf1["ball+free iso"] - piv_mf1["ball+free"]
    print(piv_mf1.round(4).to_string())

    # Overall summary of 15 cells
    deltas = piv_sf1["Δ (iso - raw)"].values
    mean_delta = float(np.mean(deltas))
    n_improved = int(np.sum(deltas > 1e-6))
    n_worsened = int(np.sum(deltas < -1e-6))
    n_tied = int(np.sum(np.abs(deltas) <= 1e-6))

    log("\n" + "=" * 70)
    log(f"SUMMARY ACROSS ALL 15 CELLS (game x mask):")
    log(f"Mean Δ spellF1 (ball+free iso vs ball+free): {mean_delta:+.4f}")
    log(f"Cells improved: {n_improved} / 15 ({n_improved/15*100:.1f}%)")
    log(f"Cells worsened: {n_worsened} / 15 ({n_worsened/15*100:.1f}%)")
    log(f"Cells tied:     {n_tied} / 15")
    log("=" * 70)

    # Native vs donor breakdown
    for cond, sub in (("native ball (3 cells)", df_res[df_res["mask"] == "native"]),
                      ("BAR-ATH donor masks (12 cells)", df_res[df_res["mask"] != "native"])):
        print(f"\n=== {cond} ===")
        agg = sub.groupby("variant")[["spellF1", "macroF1", "poss_per_min", "d_share"]].mean().round(3)
        ref_sf1 = sub[sub.variant == "ball+free"].set_index(["game", "mask"])["spellF1"]
        iso_sf1 = sub[sub.variant == "ball+free iso"].set_index(["game", "mask"])["spellF1"]
        d = iso_sf1 - ref_sf1
        print(agg.to_string())
        print(f"Δ spellF1 mean: {d.mean():+.4f}, W/L: {int((d > 1e-6).sum())}/{int((d < -1e-6).sum())}")

    # Lag summary
    print("\n=== Lag of GT team changes (pred - GT, s; +-10 s window) ===")
    for cond, sel in (("native", df_lags["mask"] == "native"), ("donors", df_lags["mask"] != "native")):
        for v in ("ball+free", "ball+free iso"):
            for vis_s, vm in (("ball visible", True), ("ball hidden", False)):
                x = df_lags[sel & (df_lags.variant == v) & (df_lags.vis == vm)].lag.values
                if len(x) == 0:
                    continue
                f = x[np.isfinite(x)]
                print(f"  {cond:<7} {v:<14} {vis_s:<13} n={len(x):4d}  found {len(f)/len(x):.0%}  median {np.median(f):+.2f}  "
                      f"|lag|<=1 s {np.mean(np.abs(f) <= 1) * len(f) / len(x):.0%}  <=2 s {np.mean(np.abs(f) <= 2) * len(f) / len(x):.0%}  "
                      f"late>1.5 s {np.mean(f > 1.5) * len(f) / len(x):.0%}")

    return df_res, df_lags, mean_delta, n_improved, n_worsened


def main():
    log("Starting exp-035 full pipeline...")
    harness_res, sanity_a = run_part_a()
    df_res, df_lags, metrica_mean_delta, n_imp, n_worse = run_part_b()
    log("\nExp-035 execution finished successfully.")


if __name__ == "__main__":
    main()
