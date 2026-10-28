"""RV6 part 2 + RV19 (+ RV9): decoder re-tuning on Metrica, the RV validator B (exp-042 bench).

Questions, judged per match (3) and per 5-min block (paired), against the event GT and the
official-style `cross` GT of exp-042, with cached exp-026/027 probabilities (no retraining):
  RV6   which team temperature, per label set (base / mid): joint re-tuning of the decoder;
  RV19  is the HMM posterior calibrated? expected spellF1 (Viterbi path vs posterior samples) against
        the real spellF1, for an emission tempering factor lam (all emissions x lam);
  RV9   MBR decoding (mbr.py) at the lam whose expected spellF1 matches reality, vs Viterbi.
Masks: native ball and 2 BAR-ATH donor masks (offsets 0 and 80k).
    OMP_NUM_THREADS=4 uv run python scripts/explore/rv19_metrica_decoder.py [temps|calib|mbr]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import featlib
import rvlib  # noqa: F401  (puts scripts/ on sys.path)
import make_submission as ms
from deadlib import extend_only
from exp026_v5 import FPS, GIDS, barath_inputs, dead_probs, logit, sig
from hmm3 import viterbi3
from mbr import mbr_decode, spells, spell_f1_fast
from metrica_lib import PITCH, load_game
from rv03_metrica_official_gt import donor_masks, official_style_gts
from rvlib import BLOCK, block_starts, spell_f1

OUT = os.path.join(featlib.OUT, "rv19")
os.makedirs(OUT, exist_ok=True)
MODES = ("base", "mid")
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def bench():
    """Per match: GTs, masks, team probabilities per label mode, P(dead), ball-out, periods."""
    bar_bv, _ = barath_inputs()
    p_dead = dead_probs(None)
    out = {}
    for gid in GIDS:
        g = load_game(gid)
        z = np.load(os.path.join(featlib.OUT, f"exp026_game{gid}.npz"))
        periods = [tuple(map(int, p)) for p in z["periods"]]
        n = len(g.period)
        play = np.zeros(n, bool)
        for a, b in periods:
            play[a:b] = True
        gts, _ = official_style_gts(g)
        gts = {k: np.where(play, gts[k], 3).astype(np.int8) for k in ("event", "cross")}
        native = np.isfinite(g.ball[:, 0])
        donors = donor_masks(native, play, bar_bv)
        masks = {"native": native, **{k: v for i, (k, v) in enumerate(donors.items()) if i in (0, 2)}}
        L, W = PITCH
        with np.errstate(invalid="ignore"):
            bo = (g.ball[:, 0] < -ms.OUT_MARGIN) | (g.ball[:, 0] > L + ms.OUT_MARGIN) | \
                 (g.ball[:, 1] < -ms.OUT_MARGIN) | (g.ball[:, 1] > W + ms.OUT_MARGIN)
        probs = {}
        for mode in MODES:
            team = featlib.timed_team_labels(z["dmin"], z["near_team"], native, periods, mode)
            prior = float(np.mean(team[play & native & (team >= 0)] == 1))
            c = np.load(os.path.join(featlib.OUT, f"exp026_probs_game{gid}.npz" if mode == "base"
                                     else f"exp027_probs_game{gid}_{mode}.npz"))
            probs[mode] = (sig(logit(c["p_ball"]) + logit(c["p_free"]) - logit(prior)), c["p_free"], prior)
        out[gid] = dict(gts=gts, masks=masks, probs=probs, p_dead=p_dead[gid], ball_out=bo, periods=periods, play=play)
        log(f"game {gid} ready")
    return out


def force_mask(vis, ball_out):
    o = vis & ball_out
    s_ = pd.Series(o)
    return o & (s_.groupby(s_.ne(s_.shift()).cumsum()).transform("size").values >= FPS // 2)


def decode(G, mode, vis, temp=0.85, lam=1.0, method="viterbi", k=48, info=None):
    pv, pf, prior = G["probs"][mode]
    p_team = np.where(vis, pv, pf)
    out = force_mask(vis, G["ball_out"])
    pred = np.full(len(vis), 3, np.int8)
    kw = dict(ms.D_PARAMS, temp_t=temp * lam)
    kw["temp_d"] = kw["temp_d"] * lam
    for a, b in G["periods"]:
        first = viterbi3(p_team[a:b], G["p_dead"][a:b], prior, ms.PRIOR_D, **dict(ms.D_PARAMS, temp_t=temp))
        force = extend_only(out[a:b], first == 2, 5 * FPS)
        vit = viterbi3(p_team[a:b], G["p_dead"][a:b], prior, ms.PRIOR_D, force_dead=force, **dict(ms.D_PARAMS, temp_t=temp))
        if method == "viterbi":
            pred[a:b] = vit
            continue
        best, inf = mbr_decode(p_team[a:b], G["p_dead"][a:b], prior, ms.PRIOR_D, force_dead=force, k=k,
                               viterbi_path=vit, return_info=True, seed=a, **kw)
        pred[a:b] = best
        if info is not None:
            info.append(dict(exp_vit=inf["score"][-1], exp_best=inf["score"][inf["best"]],
                             chose_viterbi=inf["best"] == len(inf["score"]) - 1, n_vit=inf["n_spells"][-1],
                             n_best=inf["n_spells"][inf["best"]], n_frames=b - a))
    return pred


def score(G, pred):
    """spellF1 per GT on the match and per 5-min block, plus possessions/min."""
    r = {}
    for gk, gt in G["gts"].items():
        r[gk] = spell_f1(gt, pred)
        blocks = []
        for b0 in block_starts(G["periods"]):
            gb = np.full(len(gt), 3, np.int8)
            gb[b0:b0 + BLOCK] = gt[b0:b0 + BLOCK]
            blocks.append(spell_f1(gb, pred))
        r[gk + "_blocks"] = blocks
    n_sp = sum(len(spells(pred[a:b])[0]) for a, b in G["periods"])
    r["rate"] = n_sp / (G["play"].sum() / FPS / 60)
    return r


def expected_self(G, pred, mode, vis, temp, lam, k=32):
    """Posterior-expected spellF1 of `pred` (mean over posterior samples), per match."""
    from mbr import _model, forward, sample_paths
    pv, pf, prior = G["probs"][mode]
    p_team = np.where(vis, pv, pf)
    vals, w = [], []
    for a, b in G["periods"]:
        args = (p_team[a:b], G["p_dead"][a:b], prior, ms.PRIOR_D, temp * lam, ms.D_PARAMS["temp_d"] * lam, 3.0,
                ms.D_PARAMS["stops_per_min"], ms.D_PARAMS["min_dead_s"], ms.D_PARAMS["mean_dead_s"], ms.D_PARAMS["bias"], None)
        eh, ea, ld, m, t = _model(*args)
        aH, aA, aD = forward(eh, ea, ld, m, t)
        S = sample_paths(aH, aA, aD, m, t, k, np.random.default_rng(a))
        sp = spells(pred[a:b])
        vals.append(np.mean([spell_f1_fast(spells(s), sp) for s in S]))
        w.append(b - a)
    return float(np.average(vals, weights=w))


def run(task):
    B = bench()
    rows = []
    for gid, G in B.items():
        for mk, vis in G["masks"].items():
            for mode in MODES:
                if task == "temps":
                    for temp in (0.4, 0.85, 1.5, 3.0):
                        rows.append(dict(game=gid, mask=mk, mode=mode, temp=temp, **score(G, decode(G, mode, vis, temp))))
                elif task == "calib":
                    pred = decode(G, mode, vis)
                    real = score(G, pred)
                    for lam in (1.0, 0.3, 0.1, 0.05, 0.02):
                        rows.append(dict(game=gid, mask=mk, mode=mode, lam=lam, exp=expected_self(G, pred, mode, vis, 0.85, lam),
                                         real_event=real["event"], real_cross=real["cross"]))
                elif task == "mbr":
                    for lam in LAMS:
                        info = []
                        pred = decode(G, mode, vis, lam=lam, method="mbr", info=info)
                        rows.append(dict(game=gid, mask=mk, mode=mode, lam=lam, **score(G, pred),
                                         exp_vit=np.mean([i["exp_vit"] for i in info]),
                                         chose_vit=np.mean([i["chose_viterbi"] for i in info])))
                    rows.append(dict(game=gid, mask=mk, mode=mode, lam=0.0, **score(G, decode(G, mode, vis))))  # Viterbi ref
                log(f"game {gid} {mk} {mode} done")
    df = pd.DataFrame(rows)
    df.to_pickle(os.path.join(OUT, f"{task}.pkl"))
    return df


LAMS = (0.02, 0.01)

if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "temps"
    df = run(task)
    if task == "calib":
        print(df.groupby(["mode", "lam"])[["exp", "real_event", "real_cross"]].mean().round(3).to_string())
    else:
        key = "temp" if task == "temps" else "lam"
        print(df.groupby(["mode", key])[["event", "cross", "rate"]].mean().round(3).to_string())
