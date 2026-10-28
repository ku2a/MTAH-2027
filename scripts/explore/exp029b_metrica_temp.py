"""exp-029b: team temperature for the mid-flight labels (v5), decided on Metrica, not on the public window.
exp-027 validated `mid` with the temperature fixed at 0.85; on BAR-ATH the no-GT rule of make_submission
(team-only decoder closest to ~3 possessions/min) picks 0.2 with `mid` and the harness collapses. Sweep the
temperature of the joint decoder (ball+free) for base and mid labels on the 3 Metrica matches (cached
exp-027 probabilities), native ball + 4 BAR-ATH donor masks. Aggregates only.
    OMP_NUM_THREADS=4 uv run python scripts/explore/exp029b_metrica_temp.py
"""
import os

import numpy as np
import pandas as pd

import exp026_v5 as e26
import featlib
from common import pm
from exp026_v5 import FPS, GIDS, OFFSETS, OUT, barath_inputs, dead_probs, logit, sig
from metrica_lib import PITCH, load_game, possession_codes
import make_submission as ms

TEMPS = (0.2, 0.35, 0.5, 0.85, 1.2, 1.6)
LABELS = ("base", "mid")


def main():
    bar_bv, _ = barath_inputs()
    p_dead = dead_probs(None)
    res = []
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
        L, W = PITCH
        bx, by = g.ball[:, 0], g.ball[:, 1]
        with np.errstate(invalid="ignore"):
            ball_out = (bx < -ms.OUT_MARGIN) | (bx > L + ms.OUT_MARGIN) | (by < -ms.OUT_MARGIN) | (by > W + ms.OUT_MARGIN)
        pidx = np.flatnonzero(play)
        masks = {"native": native}
        for o in OFFSETS[:4]:
            m = native.copy()
            m[pidx] &= bar_bv[(o + np.arange(len(pidx))) % len(bar_bv)]
            masks[f"donor {o // 1000}k"] = m
        minutes = play.sum() / FPS / 60
        for mode in LABELS:
            team = featlib.timed_team_labels(z["dmin"], z["near_team"], native, periods, mode)
            train = play & native & (team >= 0)
            prior = float(np.mean(team[train] == 1))
            src = f"exp026_probs_game{gid}.npz" if mode == "base" else f"exp027_probs_game{gid}_{mode}.npz"
            c = np.load(os.path.join(OUT, src))
            pv = sig(logit(c["p_ball"]) + logit(c["p_free"]) - logit(prior))
            for t in TEMPS:
                e26.TEMP = t
                for mk, vis in masks.items():
                    pred = e26.decode(np.where(vis, pv, c["p_free"]), p_dead[gid], prior, periods, vis, ball_out)
                    r = pm.evaluate(gt, pred)
                    rate = len(pm.possession_spells(pm.fill_abstentions(pred.copy(), runs), runs)) / minutes
                    res.append(dict(game=gid, label=mode, temp=t, mask=mk, spellF1=r["spell_f1_mean"],
                                    macroF1=r["macro_f1"], poss_per_min=rate))
                print(f"game {gid} {mode} T={t}: native {res[-len(masks)]['spellF1']:.3f}, "
                      f"donors {np.mean([x['spellF1'] for x in res[-len(masks) + 1:]]):.3f}", flush=True)
    df = pd.DataFrame(res)
    df.to_csv(os.path.join(OUT, "exp029b_results.csv"), index=False)
    df["kind"] = np.where(df["mask"] == "native", "native", "donors")
    out = df.groupby(["label", "temp", "kind"])[["spellF1", "macroF1", "poss_per_min"]].mean().unstack("kind")
    pd.set_option("display.width", 160)
    print("\n=== mean over the 3 Metrica matches (event GT: 3.4-4.0 possessions/min) ===")
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
