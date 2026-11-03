"""Shared helpers for KD2 (Erlang) and KD4 (constraint-aware Viterbi): a generic graph Viterbi in C
(ctypes), the viterbi3 emissions, the exp-057 / exp-062 decode pipeline with a pluggable decoder, and
the per-match evaluation (spellF1, poss/min, recall by length, fusion rate) with per-point caching.

States are described explicitly (class H/A/D, predecessor edges with log-probabilities, initial log-probs).
Emissions are exactly those of hmm3.viterbi3; only the transition graph changes.
"""
import ctypes
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402

import make_submission as ms  # noqa: E402
from common import pm  # noqa: E402
from deadlib import extend_only  # noqa: E402
from hmm3 import _loglik, viterbi3  # noqa: E402

FPS = 25
OUT = os.path.join(ROOT, "out", "explore", "kd2")
CACHE = os.path.join(OUT, "cache")
TUNE = ("J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9")
DFL_TEST = ("J03WMX", "J03WN1")
METRICA = ("M1", "M2", "M3")
TEMP = 0.85
PPM, MIN_DEAD_S, STOPS = 3.0, 4.0, 1.0

C_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
void viterbi_gen(int n, int S, const double *e, const int *cls, const int *ptr, const int *src,
                 const double *lp, const double *init, int16_t *bp, int *path) {
    double *v = malloc(S * sizeof(double)), *w = malloc(S * sizeof(double)), *t;
    for (int s = 0; s < S; s++) v[s] = init[s] + e[(size_t)cls[s] * n];
    for (int i = 1; i < n; i++) {
        for (int s = 0; s < S; s++) {
            double best = -INFINITY; int arg = 0;
            for (int j = ptr[s]; j < ptr[s + 1]; j++) {
                double c = v[src[j]] + lp[j];
                if (c > best) { best = c; arg = src[j]; }
            }
            w[s] = best + e[(size_t)cls[s] * n + i];
            bp[(size_t)i * S + s] = (int16_t)arg;
        }
        t = v; v = w; w = t;
    }
    int s = 0;
    for (int k = 1; k < S; k++) if (v[k] > v[s]) s = k;
    for (int i = n - 1; i >= 0; i--) { path[i] = s; if (i > 0) s = bp[(size_t)i * S + s]; }
    free(v); free(w);
}
"""


def _lib():
    os.makedirs(OUT, exist_ok=True)
    so = os.path.join(OUT, "viterbi_gen.so")
    c = os.path.join(OUT, "viterbi_gen.c")
    if not os.path.exists(so):
        with open(c, "w") as f:
            f.write(C_SRC)
        subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so, c, "-lm"])
    lib = ctypes.CDLL(so)
    lib.viterbi_gen.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 8
    return lib


_LIB = None


class Graph:
    """cls[s] in {0 H, 1 A, 2 D}; edges (dst, src, logp); init[s] log-prob of starting in s."""

    def __init__(self):
        self.cls, self.init, self.edges = [], [], []

    def add(self, cls, init=-np.inf):
        self.cls.append(cls)
        self.init.append(init)
        return len(self.cls) - 1

    def edge(self, dst, src, p):
        if p > 0:
            self.edges.append((dst, src, float(np.log(p))))

    def finalize(self):
        S = len(self.cls)
        order = sorted(range(len(self.edges)), key=lambda j: self.edges[j][0])  # stable: insertion order per dst
        dst = np.array([self.edges[j][0] for j in order], np.int64)
        self.src = np.array([self.edges[j][1] for j in order], np.int32)
        self.lp = np.array([self.edges[j][2] for j in order], np.float64)
        self.ptr = np.concatenate(([0], np.cumsum(np.bincount(dst, minlength=S)))).astype(np.int32)
        self.cls_a = np.array(self.cls, np.int32)
        self.init_a = np.array(self.init, np.float64)
        self.S = S
        return self


def emissions(p_team, p_dead, prior_t, prior_d, temp_t, temp_d, bias, force_dead):
    """Same arithmetic as hmm3.viterbi3; returns a (3, n) float64 array (H, A, D)."""
    la, lh = _loglik(p_team, prior_t, temp_t)
    ld, ll = _loglik(p_dead, prior_d, temp_d, bias)
    if force_dead is not None:
        ld = np.where(force_dead, 0.0, ld)
        ll = np.where(force_dead, -50.0, ll)
    eh, ea = lh + ll, la + ll
    ld = ld + np.maximum(la, lh)
    return np.ascontiguousarray(np.stack([eh, ea, ld]).astype(np.float64))


def run_graph(g, e):
    global _LIB
    if _LIB is None:
        _LIB = _lib()
    n = e.shape[1]
    bp = np.empty((n, g.S), np.int16)
    path = np.empty(n, np.int32)
    _LIB.viterbi_gen(n, g.S, e.ctypes.data, g.cls_a.ctypes.data, g.ptr.ctypes.data, g.src.ctypes.data,
                     g.lp.ctypes.data, g.init_a.ctypes.data, bp.ctypes.data, path.ctypes.data)
    return g.cls_a[path].astype(np.int8)  # codes 0 H, 1 A, 2 D


def decode_graph(g, p_team, p_dead, prior, periods, vis, ball_out):
    """exp053.decode_cfg with the transition graph `g` in place of viterbi3 (two passes per period)."""
    import pandas as pd
    out = vis & ball_out
    s_ = pd.Series(out)
    out &= s_.groupby(s_.ne(s_.shift()).cumsum()).transform("size").values >= FPS // 2
    pred = np.full(len(vis), 3, np.int8)
    for a, b in periods:
        args = (p_team[a:b], p_dead[a:b], prior, ms.PRIOR_D)
        kw = dict(temp_t=TEMP, temp_d=ms.D_PARAMS["temp_d"], bias=ms.D_PARAMS["bias"])
        first = run_graph(g, emissions(*args, force_dead=None, **kw))
        force = extend_only(out[a:b], first == 2, 5 * FPS)
        pred[a:b] = run_graph(g, emissions(*args, force_dead=force, **kw))
    return pred


def decode_v3(p_team, p_dead, prior, periods, vis, ball_out):
    from exp053_short_spells import decode_cfg
    return decode_cfg(p_team, p_dead, prior, periods, vis, ball_out, TEMP, PPM, MIN_DEAD_S, STOPS)


# ----------------------------------------------------------------------------- match contexts
def prep_dfl(gid):
    import exp068_dfl_judge as ej
    from exp026_v5 import barath_inputs
    from exp057_dfl_judge import donor_masks
    d, z = ej.degraded_match(gid)
    pv, pf, prior = ej.variants(d, z)["v7deg"]
    bv = np.asarray(barath_inputs()[0], bool)
    masks = donor_masks(d["play"], bv)
    units = [dict(name=m, pt=np.where(vis & d["native"], pv, pf).astype(np.float32), vis=np.asarray(vis, bool))
             for m, vis in masks.items()]
    return dict(key=gid, units=units, pdead=d["pdead"]["w8"], prior=float(prior), periods=d["periods"],
                ball_out=d["ball_out"], gt=d["gt"], gt_fill=d["gt_fill"])


def prep_metrica(gid, force=False):
    """Emission inputs of v7deg on one Metrica game (as exp068_metrica_degraded.stage_judge), cached."""
    path = os.path.join(OUT, f"metrica_prep_{gid}.npz")
    if force or not os.path.exists(path):
        import joblib
        import exp026_v5 as e26
        import exp068_metrica_degraded as em
        import rv03_metrica_official_gt as rv03
        from make_submission import OUT_MARGIN
        from metrica_lib import PITCH, load_game
        m = joblib.load(os.path.join(em.MODELS_DIR, "models_deg.pkl"))
        bar_bv = e26.barath_inputs()[0].astype(bool)
        g = load_game(gid)
        play = g.period > 0
        z = np.load(os.path.join(em.EXP026, f"exp026_game{gid}.npz"))
        periods = [tuple(map(int, q)) for q in z["periods"]]
        gts, _ = rv03.official_style_gts(g)
        cross = gts["cross"]
        cross[~play] = 3
        native = np.isfinite(g.ball[:, 0])
        amasks = rv03.aligned_masks(g, native, periods, bar_bv)
        L, W = PITCH
        bx, by = g.ball[:, 0], g.ball[:, 1]
        with np.errstate(invalid="ignore"):
            ball_out = ((bx < -OUT_MARGIN) | (bx > L + OUT_MARGIN) | (by < -OUT_MARGIN) | (by > W + OUT_MARGIN))
        fd = np.load(em.p(f"feat_deg_{gid}.npz"))
        pf7 = em.dfl_predict(m["free"], fd["X_free"])
        pb7 = em.dfl_predict(m["ball"], fd["X_ball"])
        prior7 = float(m["prior"])
        pv = e26.sig(e26.logit(pb7) + e26.logit(pf7) - e26.logit(prior7))
        names = list(amasks)
        np.savez_compressed(path, pv=pv, pf=pf7, prior=prior7, periods=np.array(periods), cross=cross.astype(np.int8),
                            ball_out=ball_out, pdead=np.load(em.p(f"pdead_deg_{gid}.npy")), names=np.array(names),
                            masks=np.stack([np.asarray(amasks[k], bool) for k in names]))
    z = np.load(path)
    pv, pf = z["pv"], z["pf"]
    cross = z["cross"].astype(np.int8)
    periods = [tuple(map(int, q)) for q in z["periods"]]
    runs = pm.valid_runs(cross)
    units = [dict(name=str(n), pt=np.where(v, pv, pf).astype(np.float32), vis=v)
             for n, v in zip(z["names"], z["masks"])]
    return dict(key=f"M{gid}", units=units, pdead=z["pdead"], prior=float(z["prior"]), periods=periods,
                ball_out=z["ball_out"], gt=cross, gt_fill=pm.fill_abstentions(cross.copy(), runs))


def get_ctx(key):
    return prep_metrica(int(key[1:])) if key.startswith("M") else prep_dfl(key)


# ----------------------------------------------------------------------------- scoring
def metrics(ctx, pred, cps):
    import kd1_durations as k1
    import rvlib
    gt, periods = ctx["gt"], ctx["periods"]
    runs = pm.valid_runs(gt)
    minutes = sum(b - a for a, b in periods) / FPS / 60
    filled = pm.fill_abstentions(pred.copy(), runs)
    gs = pm.possession_spells(gt, runs)
    ps = pm.possession_spells(filled, runs)
    hit = np.zeros(len(gs), bool)
    for iou, i, _j in pm.spell_overlaps(gs, ps):
        if iou >= 0.5:
            hit[i] = True
    dur = np.array([b - a for a, b, _ in gs])
    out = dict(sf1=rvlib.spell_f1(gt, pred), poss_pm=len(pm.possession_spells(pred, periods)) / minutes)
    for name, sel in (("lt2", dur < 2 * FPS), ("2to5", (dur >= 2 * FPS) & (dur < 5 * FPS)), ("ge5", dur >= 5 * FPS)):
        out[f"rec_{name}"] = float(hit[sel].mean()) if sel.any() else np.nan
    n_long = n_chg = 0
    for s, e, st, _pi in k1.runs_of(pred, periods):
        if st == pm.D or (e - s) / FPS <= 5:
            continue
        n_long += 1
        n_chg += int(np.searchsorted(cps, e, "left") - np.searchsorted(cps, s, "right") > 0)
    out.update(n_long=n_long, n_chg=n_chg)
    return out


def eval_match(ctx, decoder):
    """Mean over the match's masks; decoder(p_team, ctx, vis) -> codes."""
    import kd1_durations as k1
    cps = k1.change_points(k1.runs_of(ctx["gt_fill"], ctx["periods"]))
    rows = [metrics(ctx, decoder(u["pt"], ctx, u["vis"]), cps) for u in ctx["units"]]
    agg = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0] if k not in ("n_long", "n_chg")}
    agg["n_long"] = int(sum(r["n_long"] for r in rows))
    agg["n_chg"] = int(sum(r["n_chg"] for r in rows))
    return agg


def cached_eval(variant, point, key, make_decoder, ctx_store):
    """Per (variant, point, match) JSON cache. make_decoder() -> decoder; ctx loaded lazily via ctx_store."""
    path = os.path.join(CACHE, f"{variant}__{point}__{key}.json")
    if os.path.exists(path):
        return json.load(open(path))
    if key not in ctx_store:
        ctx_store.clear()  # keep only one match in memory
        ctx_store[key] = get_ctx(key)
    res = eval_match(ctx_store[key], make_decoder())
    json.dump(res, open(path, "w"))
    return res


def graph_decoder(g):
    return lambda pt, ctx, vis: decode_graph(g, pt, ctx["pdead"], ctx["prior"], ctx["periods"], vis, ctx["ball_out"])


def v3_decoder():
    return lambda pt, ctx, vis: decode_v3(pt, ctx["pdead"], ctx["prior"], ctx["periods"], vis, ctx["ball_out"])


def summarize(res_by_key):
    """res_by_key: key -> metrics dict. Returns dict of group means."""
    def mean(keys, m="sf1"):
        return float(np.mean([res_by_key[k][m] for k in keys]))
    groups = dict(tune=TUNE, dfl_test=DFL_TEST, metrica=METRICA, oos5=DFL_TEST + METRICA, dfl7=TUNE + DFL_TEST)
    return {g: mean(k) for g, k in groups.items()}
