"""exp-027 (T10): does moving the change of the training pseudo-labels earlier cut the transition lag?
Test bench: exp-026 (V5) on the 3 Metrica matches, variant `ball+free` (the future v4). Only the
training labels of the team GBMs (P_ball, P_free) change; decoder, P(dead) and masks are exp-026's.

Label variants (all derived from the Metrica ball + players, never from events):
  base      exp-003: nearest player < 1.5 m for >= 12 frames, hold the last one -> the label switches
            11 frames after the new team's control starts
  ctrl      the switch moves back to the first frame of the new team's control run
  release   the switch moves back to the frame after the old team's last close frame (< 1.5 m) before the
            new team's control: the whole flight belongs to the new team
  mid       halfway between release and ctrl (what the official GT seems to do, exp-010)
Metrics vs the event-derived GT (which switches at the new team's first owning event, i.e. around the
reception: biased towards `ctrl`): label lag itself, official spellF1 (native ball + BAR-ATH donor masks)
and the decoded transition lag. Aggregates only.
    OMP_NUM_THREADS=6 uv run python scripts/explore/exp027_label_timing.py
"""
import os

import numpy as np
import pandas as pd

import featlib
from common import pm
from exp026_v5 import (FPS, GIDS, OFFSETS, OUT, SEEDS, barath_inputs, dead_probs, decode, log, logit, oof,
                       sig, team_lags)
from metrica_lib import PITCH, load_game, possession_codes
import make_submission as ms

VARIANTS = ("base", "ctrl", "release", "mid")


run_bounds = featlib.run_bounds
timed_labels = featlib.timed_team_labels  # moved to featlib for make_submission (v5)


def main():
    bar_bv, _ = barath_inputs()
    p_dead = dead_probs(None)  # cached by exp-026
    res, lags, lab_lags = [], [], []
    for gid in GIDS:
        g = load_game(gid)
        z = np.load(os.path.join(OUT, f"exp026_game{gid}.npz"))
        periods = [tuple(map(int, p)) for p in z["periods"]]
        n = len(g.period)
        play = np.zeros(n, bool)
        for a, b in periods:
            play[a:b] = True
        gt = possession_codes(g)
        gt[~play] = 3
        native = np.isfinite(g.ball[:, 0])
        runs = pm.valid_runs(gt)
        alive = play & (gt < 2)
        L, W = PITCH
        bx, by = g.ball[:, 0], g.ball[:, 1]
        with np.errstate(invalid="ignore"):
            ball_out = (bx < -ms.OUT_MARGIN) | (bx > L + ms.OUT_MARGIN) | (by < -ms.OUT_MARGIN) | (by > W + ms.OUT_MARGIN)
        pidx = np.flatnonzero(play)
        masks = {"native": native}
        for o in OFFSETS:
            m = native.copy()
            m[pidx] &= bar_bv[(o + np.arange(len(pidx))) % len(bar_bv)]
            masks[f"donor {o // 1000}k"] = m
        gt_minutes = play.sum() / FPS / 60
        for mode in VARIANTS:
            team = timed_labels(z["dmin"], z["near_team"], native, periods, mode)
            if mode == "base":  # must match exp-026's labels
                from exp026_v5 import pseudo_labels
                ref = pseudo_labels(z["dmin"], z["near_team"], native, periods)
                print(f"  game {gid}: base labels identical to exp-026: {np.array_equal(team, ref)} "
                      f"(agreement {np.mean(team == ref):.4f})", flush=True)
            codes = np.where(team >= 0, team, 3).astype(np.int8)
            codes[~play] = 3
            m_ = alive & (team >= 0)
            lab_lags += [dict(game=gid, label=mode, lag=l) for l, _ in team_lags(gt, codes, native, runs)]
            train = play & native & (team >= 0)
            y = (team == 1).astype(np.int8)
            prior = float(np.mean(y[train]))
            cache = os.path.join(OUT, f"exp027_probs_game{gid}_{mode}.npz")
            if mode == "base":
                c = np.load(os.path.join(OUT, f"exp026_probs_game{gid}.npz"))
                p_free, p_ball = c["p_free"], c["p_ball"]
            elif os.path.exists(cache):
                c = np.load(cache)
                p_free, p_ball = c["p_free"], c["p_ball"]
            else:
                p_free = np.mean([oof(z["X_free"], y, train, play, s) for s in SEEDS], 0)
                p_ball = np.mean([oof(z["X_ball"], y, train, play, s) for s in SEEDS], 0)
                np.savez_compressed(cache, p_free=p_free, p_ball=p_ball)
            pv = sig(logit(p_ball) + logit(p_free) - logit(prior))
            print(f"  game {gid} {mode:<8} label acc vs event GT {np.mean(team[m_] == gt[m_]):.3f}; "
                  f"P_ball acc (alive, ball) {np.mean((p_ball[alive & native] > 0.5) == (gt[alive & native] == 1)):.3f}; "
                  f"P_free acc (alive) {np.mean((p_free[alive] > 0.5) == (gt[alive] == 1)):.3f}", flush=True)
            for mk, vis in masks.items():
                pred = decode(np.where(vis, pv, p_free), p_dead[gid], prior, periods, vis, ball_out)
                r = pm.evaluate(gt, pred)
                rate = len(pm.possession_spells(pm.fill_abstentions(pred.copy(), runs), runs)) / gt_minutes
                res.append(dict(game=gid, mask=mk, label=mode, spellF1=r["spell_f1_mean"], macroF1=r["macro_f1"],
                                poss_per_min=rate))
                lags += [dict(game=gid, mask=mk, label=mode, lag=l, vis=v) for l, v in team_lags(gt, pred, vis, runs)]
            log(f"game {gid} {mode}: " + "  ".join(f"{r['mask']} {r['spellF1']:.3f}" for r in res[-len(masks):]))
    df, lg, ll = pd.DataFrame(res), pd.DataFrame(lags), pd.DataFrame(lab_lags)
    df.to_csv(os.path.join(OUT, "exp027_results.csv"), index=False)
    lg.to_csv(os.path.join(OUT, "exp027_lags.csv"), index=False)
    report(df, lg, ll)


def report(df, lg, ll):
    pd.set_option("display.width", 160)
    print("\n=== label timing vs event GT (label change - GT change, s; +-10 s) ===")
    for mode in VARIANTS:
        x = ll[ll.label == mode].lag.values
        f = x[np.isfinite(x)]
        print(f"  {mode:<8} n={len(x)} found {len(f) / len(x):.0%} median {np.median(f):+.2f} "
              f"p25 {np.percentile(f, 25):+.2f} p75 {np.percentile(f, 75):+.2f}")
    print("\n=== spellF1 by match and mask (ball+free) ===")
    print(df.pivot_table(index=["game", "mask"], columns="label", values="spellF1").round(3).to_string())
    for cond, sub in (("native ball", df[df["mask"] == "native"]), ("BAR-ATH donor masks", df[df["mask"] != "native"])):
        print(f"\n=== {cond}: mean over cells (n={len(sub) // len(VARIANTS)}) ===")
        agg = sub.groupby("label")[["spellF1", "macroF1", "poss_per_min"]].mean().round(3)
        ref = sub[sub.label == "base"].set_index(["game", "mask"])["spellF1"]
        for v in agg.index:
            d = sub[sub.label == v].set_index(["game", "mask"])["spellF1"] - ref
            agg.loc[v, "Δ base"] = round(d.mean(), 4)
            agg.loc[v, "W/L"] = f"{int((d > 1e-9).sum())}/{int((d < -1e-9).sum())}"
        print(agg.to_string())
    print("\n=== decoded lag of GT team changes (pred - GT, s; +-10 s) ===")
    for cond, sel in (("native", lg["mask"] == "native"), ("donors", lg["mask"] != "native")):
        for v in VARIANTS:
            for vis_s, vm in (("ball visible", True), ("ball hidden", False)):
                x = lg[sel & (lg.label == v) & (lg.vis == vm)].lag.values
                if len(x) < 50:
                    continue
                f = x[np.isfinite(x)]
                print(f"  {cond:<7} {v:<8} {vis_s:<13} n={len(x):4d} found {len(f) / len(x):.0%} median {np.median(f):+.2f}  "
                      f"|lag|<=1 s {np.mean(np.abs(f) <= 1) * len(f) / len(x):.0%}  late>1.5 s {np.mean(f > 1.5) * len(f) / len(x):.0%}")


if __name__ == "__main__":
    main()
