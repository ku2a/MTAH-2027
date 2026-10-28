"""exp-036 (T2): HSMM decoder vs the v4 joint Viterbi on BAR-ATH, through the exact submission inputs
(make_submission.build("v4")) and the 19-donor gap-injection harness (verification only: the variant is
chosen on Metrica, exp036_hsmm_metrica.py). Duration priors and segment transitions are fitted on the
event-derived codes of the 3 Metrica matches. Also prints the full-match possession rate and D share.
    uv run python scripts/explore/exp036_hsmm_harness.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import featlib  # noqa: E402
import make_submission as ms  # noqa: E402
from common import pm  # noqa: E402
from deadlib import extend_only  # noqa: E402
from hmm3 import viterbi3  # noqa: E402
from hsmm import fit_prior, hsmm3  # noqa: E402
from metrica_lib import load_game, possession_codes  # noqa: E402

FPS = 25
SPECS = [("lognormal", 1.0), ("lognormal", 4.0)]  # w=4 chosen on Metrica (exp036_hsmm_metrica.py) before this run


def metrica_priors():
    codes, valid = [], []
    for gid in (1, 2, 3):
        g = load_game(gid)
        with np.load(os.path.join(ROOT, "out", "explore", f"exp026_game{gid}.npz")) as z:
            periods = [tuple(map(int, p)) for p in z["periods"]]
        play = np.zeros(len(g.period), bool)
        for a, b in periods:
            play[a:b] = True
        gt = possession_codes(g)
        gt[~play] = 3
        codes.append(gt)
        valid.append(play)
    return {k: fit_prior(codes, valid, kind=k) for k in ("lognormal", "empirical")}


def decode(m, vis, fn, **extra):
    """make_submission.decode with a pluggable decoder (identical to it for fn=viterbi3)."""
    out = vis & m["ball_out"]
    s_ = pd.Series(out)
    out &= s_.groupby(s_.ne(s_.shift()).cumsum()).transform("size").values >= featlib.FPS // 2
    p_team = np.where(vis, m["p_vis"], m["p_free"])
    pred = np.full(len(vis), 3, np.int8)
    kw = dict(dict(temp_t=m["temp"], **ms.D_PARAMS), **extra)
    for a, b in m["periods"]:
        first = fn(p_team[a:b], m["p_dead"][a:b], m["ctx"].prior, ms.PRIOR_D, **kw)
        force = extend_only(out[a:b], first == 2, 5 * featlib.FPS)
        pred[a:b] = fn(p_team[a:b], m["p_dead"][a:b], m["ctx"].prior, ms.PRIOR_D, force_dead=force, **kw)
    (_, end1), (ko2, _) = m["periods"]
    pred[end1:ko2] = 2
    return pred


def main():
    priors = metrica_priors()
    for k, p in priors.items():
        print(f"Metrica prior ({k}): {p['stats']}")
    m = ms.build("v4")
    ctx = m["ctx"]
    variants = {"v4 viterbi3": lambda v: decode(m, v, viterbi3)}
    variants["viterbi3 temp_t=0.6 (control)"] = lambda v: decode(m, v, viterbi3, temp_t=0.6)
    for kind, w in SPECS:
        variants[f"hsmm {kind} w={w}"] = lambda v, kind=kind, w=w: decode(m, v, hsmm3, prior=priors[kind], w=w)
    csv = pm.label_codes(pm.read_label_csv(os.path.join(ROOT, "out", "submission", "submission_v4.csv")))
    print("decode(real ball) with viterbi3 identical to submission_v4.csv:",
          np.array_equal(variants["v4 viterbi3"](ctx.bv), csv))
    ctx.harness(variants)
    minutes = sum(b - a for a, b in m["periods"]) / FPS / 60
    for k, fn in variants.items():
        pred = fn(ctx.bv)
        f = pm.fill_abstentions(pred.copy(), m["periods"])
        print(f"{k:<26} full match: {len(pm.possession_spells(f, m['periods'])) / minutes:.2f} possessions/min, "
              f"D share {np.mean(pred[ctx.play] == 2):.3f}", flush=True)


if __name__ == "__main__":
    main()
