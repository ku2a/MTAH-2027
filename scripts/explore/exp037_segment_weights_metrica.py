"""exp-037: short-possession sample weights for the team GBMs (idea from olivers-branch control_models.py:
segment_weights), validated on the 3 public Metrica matches through the exp-026 V5 harness.

Each training frame gets weight clip(sqrt(REF / run length), 0.35, 3), where the run is the maximal run of
its exp-003 pseudo-label (hold-last-control) inside the period: frames of short possessions weigh more, so
the GBM stops treating the frames around a change as noise. P_free and P_ball are retrained out-of-fold
exactly as exp026_v5.oof (3 seeds) with those weights; P(dead), masks and decoder (v4 joint Viterbi, and the
exp-036 HSMM w=4) are unchanged. Compared with the cached unweighted exp-026 probabilities. Aggregates only.
    OMP_NUM_THREADS=8 uv run python scripts/explore/exp037_segment_weights_metrica.py
"""
import os

import numpy as np
import pandas as pd

import exp026_v5 as v5
import exp036_hsmm_metrica as e36
from common import pm
from hmm3 import viterbi3
from hsmm import fit_prior, hsmm3
from metrica_lib import PITCH, load_game, possession_codes
import make_submission as ms

FPS = 25
OUT = v5.OUT
REF = 10 * FPS  # olivers-branch: 50 samples at 5 Hz = 10 s


def run_weights(team, periods):
    w = np.ones(len(team), np.float32)
    for a, b in periods:
        t = team[a:b]
        edges = np.flatnonzero(np.diff(np.r_[-9, t, -9]))
        for s, e in zip(edges[:-1], edges[1:]):
            w[a + s:a + e] = np.clip(np.sqrt(REF / (e - s)), 0.35, 3)
    return w


def oof_w(X, y, train, play, seed, weight):
    from sklearn.ensemble import HistGradientBoostingClassifier
    n = len(y)
    blocks = np.arange(n) // v5.BLOCK
    fold = (np.random.default_rng(0).permutation(blocks.max() + 1) % 5)[blocks]
    sub = np.zeros(n, bool)
    sub[::v5.STEP] = True
    p = np.full(n, np.nan, np.float32)
    for k in range(5):
        trn = np.flatnonzero(train & sub & (fold != k))
        te = np.flatnonzero(play & (fold == k))
        clf = HistGradientBoostingClassifier(max_iter=200, random_state=seed)
        clf.fit(X[trn], y[trn], sample_weight=weight[trn])
        p[te] = clf.predict_proba(X[te])[:, 1]
    return p


def main():
    bar_bv, counts = v5.barath_inputs()
    p_dead = v5.dead_probs(counts)
    games = {}
    for gid in v5.GIDS:
        g = load_game(gid)
        z = np.load(os.path.join(OUT, f"exp026_game{gid}.npz"))
        periods = [tuple(map(int, p)) for p in z["periods"]]
        play = np.zeros(len(g.period), bool)
        for a, b in periods:
            play[a:b] = True
        gt = possession_codes(g)
        gt[~play] = 3
        native = np.isfinite(g.ball[:, 0])
        team = v5.pseudo_labels(z["dmin"], z["near_team"], native, periods)
        train = play & native & (team >= 0)
        y = (team == 1).astype(np.int8)
        prior_t = float(np.mean(y[train]))
        cache = os.path.join(OUT, f"exp037_probs_game{gid}.npz")
        if os.path.exists(cache):
            c = np.load(cache)
            pw_free, pw_ball = c["p_free"], c["p_ball"]
        else:
            wt = run_weights(team, periods)
            print(f"  game {gid}: weight mean on train frames {wt[train].mean():.2f}, "
                  f"share of train frames with weight > 1: {np.mean(wt[train] > 1):.1%}", flush=True)
            pw_free = np.mean([oof_w(z["X_free"], y, train, play, s, wt) for s in v5.SEEDS], 0)
            pw_ball = np.mean([oof_w(z["X_ball"], y, train, play, s, wt) for s in v5.SEEDS], 0)
            np.savez_compressed(cache, p_free=pw_free, p_ball=pw_ball)
        del z
        with np.load(os.path.join(OUT, f"exp026_probs_game{gid}.npz")) as c:
            p_free, p_ball = c["p_free"], c["p_ball"]
        alive = play & (gt < 2)
        for nm, p in (("P_free unweighted", p_free), ("P_free weighted", pw_free)):
            print(f"  game {gid} {nm:<18} acc vs event GT on alive frames {np.mean((p[alive] > 0.5) == (gt[alive] == 1)):.3f}")
        L, W = PITCH
        bx, by = g.ball[:, 0], g.ball[:, 1]
        with np.errstate(invalid="ignore"):
            ball_out = (bx < -ms.OUT_MARGIN) | (bx > L + ms.OUT_MARGIN) | (by < -ms.OUT_MARGIN) | (by > W + ms.OUT_MARGIN)
        lp = v5.logit(prior_t)
        games[gid] = dict(gt=gt, play=play, periods=periods, native=native, prior_t=prior_t, ball_out=ball_out,
                          probs={"unweighted": (p_free, v5.sig(v5.logit(p_ball) + v5.logit(p_free) - lp)),
                                 "weighted": (pw_free, v5.sig(v5.logit(pw_ball) + v5.logit(pw_free) - lp))})
        v5.log(f"game {gid} probabilities ready")
        del g
    res = []
    for gid, G in games.items():
        others = [o for o in v5.GIDS if o != gid]
        prior = fit_prior([games[o]["gt"] for o in others], [games[o]["play"] for o in others])
        pidx = np.flatnonzero(G["play"])
        masks = {"native": G["native"]}
        for o in v5.OFFSETS:
            mk = G["native"].copy()
            mk[pidx] &= bar_bv[(o + np.arange(len(pidx))) % len(bar_bv)]
            masks[f"donor {o // 1000}k"] = mk
        minutes = G["play"].sum() / FPS / 60
        runs_ = pm.valid_runs(G["gt"])
        for mk, vis in masks.items():
            for pk, (pf, pv) in G["probs"].items():
                pt = np.where(vis, pv, pf)
                for dk, (fn, kw) in {"viterbi3": (viterbi3, {}), "hsmm w=4": (hsmm3, dict(prior=prior, w=4.0))}.items():
                    pred = e36.decode(fn, pt, p_dead[gid], G["prior_t"], G["periods"], vis, G["ball_out"], **kw)
                    r = pm.evaluate(G["gt"], pred)
                    rate = len(pm.possession_spells(pm.fill_abstentions(pred.copy(), runs_), runs_)) / minutes
                    res.append(dict(game=gid, mask=mk, variant=f"{pk} + {dk}", spellF1=r["spell_f1_mean"],
                                    macroF1=r["macro_f1"], poss_per_min=rate))
            v5.log(f"game {gid} {mk}: " + "  ".join(f"{x['variant']} {x['spellF1']:.3f}" for x in res[-4:]))
    df = pd.DataFrame(res)
    df.to_csv(os.path.join(OUT, "exp037_metrica.csv"), index=False)
    for cond, sub in (("native ball (3 cells)", df[df["mask"] == "native"]),
                      ("BAR-ATH donor masks (12 cells)", df[df["mask"] != "native"])):
        print(f"\n=== {cond} ===")
        agg = sub.groupby("variant", sort=False)[["spellF1", "macroF1", "poss_per_min"]].mean().round(3)
        ref = sub[sub.variant == "unweighted + viterbi3"].set_index(["game", "mask"])["spellF1"]
        for v in agg.index:
            d = sub[sub.variant == v].set_index(["game", "mask"])["spellF1"] - ref
            agg.loc[v, "Δ v4"] = round(d.mean(), 4)
            agg.loc[v, "W/L"] = f"{int((d > 1e-9).sum())}/{int((d < -1e-9).sum())}"
        print(agg.to_string())


if __name__ == "__main__":
    main()
