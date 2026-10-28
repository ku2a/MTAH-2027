"""exp-036 (T2): hidden semi-Markov decoder (explicit segment durations, from olivers-branch) vs the v4
joint Viterbi, on the 3 public Metrica matches through the exp-026 V5 harness.

Inputs are the exp-026 caches (out/explore/exp026_*.npz): v4 team probability (ball+free on ball-visible
frames, P_free in the gaps), leave-one-match-out P(dead), native ball and 4 BAR-ATH donor masks.
Duration priors and segment transitions are fitted leave-one-match-out on the event-derived codes of the
OTHER two Metrica matches. Same emissions / temperatures / D_PARAMS / ball-out extension as v4: only the
duration model changes. Aggregates only.
    uv run python scripts/explore/exp036_hsmm_metrica.py
"""
import os

import numpy as np
import pandas as pd

import exp026_v5 as v5
import make_submission as ms
from common import pm
from deadlib import extend_only
from hmm3 import viterbi3
from hsmm import fit_prior, hsmm3
from metrica_lib import PITCH, load_game, possession_codes

FPS = 25
OUT = v5.OUT
GIDS = v5.GIDS
VARIANTS = {"v4 viterbi3": None}
# controls: the v4 Viterbi made to switch less (is the HSMM gain only regularisation?)
CONTROLS = {"viterbi3 temp_t=0.7": dict(temp_t=0.7), "viterbi3 temp_t=0.6": dict(temp_t=0.6),
            "viterbi3 poss/min=2": dict(poss_per_min=2.0), "viterbi3 poss/min=1.5": dict(poss_per_min=1.5)}
VARIANTS.update(CONTROLS)
for kind, ws in (("lognormal", (0.5, 1.0, 2.0, 3.0, 4.0, 6.0)), ("empirical", (1.0, 2.0, 3.0))):
    for w in ws:
        VARIANTS[f"hsmm {kind} w={w}"] = (kind, w)


def decode(fn, p_team, p_dead, prior_t, periods, vis, ball_out, **kw):
    """exp026_v5.decode with a pluggable decoder."""
    out = vis & ball_out
    s_ = pd.Series(out)
    out &= s_.groupby(s_.ne(s_.shift()).cumsum()).transform("size").values >= FPS // 2
    pred = np.full(len(vis), 3, np.int8)
    kw = dict(dict(temp_t=v5.TEMP, **ms.D_PARAMS), **kw)
    for a, b in periods:
        first = fn(p_team[a:b], p_dead[a:b], prior_t, ms.PRIOR_D, **kw)
        force = extend_only(out[a:b], first == 2, 5 * FPS)
        pred[a:b] = fn(p_team[a:b], p_dead[a:b], prior_t, ms.PRIOR_D, force_dead=force, **kw)
    return pred


def main():
    bar_bv, counts = v5.barath_inputs()
    p_dead = v5.dead_probs(counts)
    games = {}
    for gid in GIDS:
        g = load_game(gid)
        with np.load(os.path.join(OUT, f"exp026_game{gid}.npz")) as z:
            periods = [tuple(map(int, p)) for p in z["periods"]]
            dmin, near = z["dmin"], z["near_team"]
        play = np.zeros(len(g.period), bool)
        for a, b in periods:
            play[a:b] = True
        gt = possession_codes(g)
        gt[~play] = 3
        native = np.isfinite(g.ball[:, 0])
        team = v5.pseudo_labels(dmin, near, native, periods)
        prior_t = float(np.mean(team[play & native & (team >= 0)] == 1))
        with np.load(os.path.join(OUT, f"exp026_probs_game{gid}.npz")) as c:
            p_free, p_ball = c["p_free"], c["p_ball"]
        L, W = PITCH
        bx, by = g.ball[:, 0], g.ball[:, 1]
        with np.errstate(invalid="ignore"):
            ball_out = (bx < -ms.OUT_MARGIN) | (bx > L + ms.OUT_MARGIN) | (by < -ms.OUT_MARGIN) | (by > W + ms.OUT_MARGIN)
        games[gid] = dict(gt=gt, play=play, periods=periods, native=native, prior_t=prior_t, p_free=p_free,
                          p_vis=v5.sig(v5.logit(p_ball) + v5.logit(p_free) - v5.logit(prior_t)), ball_out=ball_out)
        del g
    res = []
    for gid, G in games.items():
        others = [o for o in GIDS if o != gid]
        priors = {k: fit_prior([games[o]["gt"] for o in others], [games[o]["play"] for o in others], kind=k)
                  for k in ("lognormal", "empirical")}
        st = priors["lognormal"]["stats"]
        print(f"game {gid} prior (other matches): team median {st['team_median_s']:.1f} s (n={st['n_team']}), "
              f"dead median {st['dead_median_s']:.1f} s (n={st['n_dead']}), P(H/A -> other team) {st['p_switch']:.2f}",
              flush=True)
        pidx = np.flatnonzero(G["play"])
        masks = {"native": G["native"]}
        for o in v5.OFFSETS:
            mk = G["native"].copy()
            mk[pidx] &= bar_bv[(o + np.arange(len(pidx))) % len(bar_bv)]
            masks[f"donor {o // 1000}k"] = mk
        minutes = G["play"].sum() / FPS / 60
        runs_ = pm.valid_runs(G["gt"])
        for mk, vis in masks.items():
            pt = np.where(vis, G["p_vis"], G["p_free"])
            for name, spec in VARIANTS.items():
                if spec is None or isinstance(spec, dict):
                    pred = decode(viterbi3, pt, p_dead[gid], G["prior_t"], G["periods"], vis, G["ball_out"],
                                  **(spec or {}))
                else:
                    pred = decode(hsmm3, pt, p_dead[gid], G["prior_t"], G["periods"], vis, G["ball_out"],
                                  prior=priors[spec[0]], w=spec[1])
                r = pm.evaluate(G["gt"], pred)
                rate = len(pm.possession_spells(pm.fill_abstentions(pred.copy(), runs_), runs_)) / minutes
                res.append(dict(game=gid, mask=mk, variant=name, spellF1=r["spell_f1_mean"], macroF1=r["macro_f1"],
                                poss_per_min=rate, d_share=np.mean(pred[G["play"]] == 2)))
            v5.log(f"game {gid} {mk}: " + "  ".join(f"{x['variant'].replace('hsmm ', '')} {x['spellF1']:.3f}"
                                                   for x in res[-len(VARIANTS):]))
        gt_rate = len(pm.possession_spells(G["gt"], runs_)) / minutes
        print(f"  game {gid} GT {gt_rate:.2f} possessions/min, D {np.mean(G['gt'][G['play']] == 2):.1%}", flush=True)
    df = pd.DataFrame(res)
    df.to_csv(os.path.join(OUT, "exp036_metrica.csv"), index=False)
    pd.set_option("display.width", 200)
    for cond, sub in (("native ball (3 cells)", df[df["mask"] == "native"]),
                      ("BAR-ATH donor masks (12 cells)", df[df["mask"] != "native"])):
        print(f"\n=== {cond} ===")
        agg = sub.groupby("variant", sort=False)[["spellF1", "macroF1", "poss_per_min", "d_share"]].mean().round(3)
        ref = sub[sub.variant == "v4 viterbi3"].set_index(["game", "mask"])["spellF1"]
        for v in agg.index:
            d = sub[sub.variant == v].set_index(["game", "mask"])["spellF1"] - ref
            agg.loc[v, "Δ v4"] = round(d.mean(), 4)
            agg.loc[v, "W/L"] = f"{int((d > 1e-9).sum())}/{int((d < -1e-9).sum())}"
        print(agg.to_string())


if __name__ == "__main__":
    main()
